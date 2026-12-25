"""Shared selection and matched input metadata."""

import json
import re

from engine.common import digest as digest
from engine.common import text_sha
from rag_compare.ranking import method_scores
from rag_compare.selection import SelectionInfeasible, Unit, select


def view_key(condition):
    evidence = condition.get("evidence_budget")
    nav = condition.get("navigation_budget")
    return (
        condition["method"]
        + "__E"
        + str(evidence if evidence is not None else "NAT")
        + "__N"
        + str(nav if nav is not None else "NONE")
    )


def dependency_graph(units, task, object_literal=None):
    ids = [u["unit_id"] for u in units]
    if len(ids) != len(set(ids)):
        raise ValueError("UNIQUE_ORIGINAL_UNITS_REQUIRED")
    edges = {uid: set() for uid in ids}
    by_source = {}
    for u in units:
        by_source.setdefault(u["source_id"], []).append(u)
    if task == "CHATQA":
        headers = {}
        for a in units:
            edges[a["unit_id"]].update(
                b["unit_id"]
                for b in by_source[a["source_id"]]
                if b.get("header") == "PRELUDE" and b != a
            )
            if a.get("header") not in (None, "PRELUDE", "WHOLE_NOTE"):
                headers.setdefault(a["header"], []).append(a)
        for peers in headers.values():
            for a in peers:
                edges[a["unit_id"]].update(
                    b["unit_id"] for b in peers if b["source_id"] != a["source_id"]
                )
        for a in units:
            refs = set(re.findall(r"\bnote\s*#\s*(\d+)\b", a["text"], re.I))
            for b in units:
                if a != b and (
                    str(b.get("note_num")) in refs
                    or re.search(
                        r"(?<![\w-])" + re.escape(b["source_id"]) + r"(?![\w-])", a["text"]
                    )
                ):
                    edges[a["unit_id"]].add(b["unit_id"])
    elif task == "XCART":
        if object_literal:
            pattern = re.compile(r"(?<!\w)" + re.escape(object_literal) + r"(?!\w)", re.I)
            peers = [u for u in units if pattern.search(u["text"])]
            for a in peers:
                edges[a["unit_id"]].update(b["unit_id"] for b in peers if b != a)
        for a in units:
            edges[a["unit_id"]].update(
                b["unit_id"]
                for b in units
                if a != b
                and re.search(r"(?<![\w-])" + re.escape(b["source_id"]) + r"(?![\w-])", a["text"])
            )
    else:
        raise ValueError("NATIVE_TASK_REQUIRED")
    return edges


def _units(original):
    return [
        Unit(
            u["unit_id"],
            u["source_id"],
            u["text"],
            i,
            {k: v for k, v in u.items() if k not in ("unit_id", "source_id", "text")},
        )
        for i, u in enumerate(original)
    ]


def _ranking_rows(rows):
    return {r["source_id"]: r["score"] for r in rows}


def _all_scores(original, query, lexical, dense, reranker, nav_texts):
    order = [u["unit_id"] for u in original]
    texts = {u["unit_id"]: u["text"] for u in original}
    base = lexical.BM25(texts).rank(query)
    children, parents = lexical.child_units({u["unit_id"]: u for u in original})
    child_rank = lexical.unique_parent_ranking(lexical.BM25(children).rank(query), parents)
    multi = lexical.rrf([base, child_rank])
    scores = method_scores(
        lexical=_ranking_rows(base),
        dense=dense,
        multigranularity=_ranking_rows(multi),
        reranker=reranker,
        order=order,
    )
    scores["I"] = _ranking_rows(lexical.BM25(nav_texts).rank(query))
    return scores


def chatqa_locators(units, selected):
    wanted = set(selected)
    lines = [
        "note #"
        + str(u["note_num"])
        + "; chars "
        + str(u["start_char"])
        + ":"
        + str(u["end_char"])
        + "; "
        + u["header"]
        for u in units
        if u["unit_id"] in wanted
    ]
    return (
        ""
        if not lines
        else "\n\n[Evidence navigation: original literal locations]\n" + "\n".join(lines)
    )


def p2_evidence_block(sources, selected_ids, navigation):
    # Public query/catalog/schema remain in actual complete-input accounting.
    # This canonical block fixes one evidence+navigation meter for all methods.
    return json.dumps(
        {
            "records": [{"source_unit_id": sid, **sources[sid]} for sid in selected_ids],
            "evidence_navigation": navigation,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _result_row(
    task, sample_id, turn_id, spec, result, *, navigation, body, public_sha, mandatory, seed=None
):
    row = {
        "task": task,
        "sample_id": sample_id,
        "turn_id": turn_id,
        **spec,
        "view_key": view_key(spec),
        "status": "READY",
        "selected_units": list(result),
        "source_ids": list(result),
        "navigation": navigation,
        "navigation_units": list(seed or []) if spec["method"] in ("I", "D", "EB_FULL") else [],
        "selection_seed_units": list(seed if seed is not None else result),
        "retained_content_units": list(mandatory),
        "record_text_sha256": text_sha(body),
        "public_input_sha256": public_sha,
        "gold_used": False,
        "PAIR_already_applied": task == "CHATQA",
    }
    return row


def _select_spec(spec, units, scores, edges, vectors, mandatory, render_body, render_nav, count):
    method = spec["method"]
    budget = spec["evidence_budget"]
    if method == "FULL":
        return [u.unit_id for u in units], [], render_body(units), None
    seed_method = "I" if method == "D" else "EB" if method == "EB_FULL" else method

    def render(chosen):
        body = render_body(chosen)
        return body + render_nav(chosen, "I") if seed_method == "I" else body

    # The X-CART renderer counts navigation and record text together.
    if getattr(render_body, "composite_navigation", False):

        def render(chosen):
            return render_body(chosen, seed_method == "I")

    result = select(
        seed_method,
        units,
        scores[seed_method],
        render,
        count,
        budget or 4096,
        edges=edges,
        vectors=vectors,
        mandatory=mandatory,
        mmr_lambda=0.5,
    )
    ids = list(result.selected_ids)
    if method in ("D", "EB_FULL"):
        nav = render_nav(
            [u for u in units if u.unit_id in set(ids)], "I" if method == "D" else "EB_FULL"
        )
        if count(nav) > 4096:
            raise SelectionInfeasible(count(nav), 4096)
        body = render_body(units) + nav
        if getattr(render_body, "composite_navigation", False):
            body = render_body(units, False, nav_ids=ids, nav_kind=method)
        return [u.unit_id for u in units], ids, body, result
    return ids, (ids if method == "I" else []), result.text, result


def chatqa_navigation(sample, units, selected, *, source_root=None):
    from chatqa import views as native

    wanted = set(selected)
    return [
        {"unit_id": u["unit_id"], "note_num": u["note_num"], "anchors": native.anchors(u)}
        for u in units
        if u["unit_id"] in wanted
    ]
