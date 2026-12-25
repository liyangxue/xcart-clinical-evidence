"""Selection and rendering on Unicode character offsets."""

import hashlib
import math

from engine.common import need as need

from .prototype import rrf as rrf

SPAN_VERSION = "original_unicode_sentence_spans_v2"
NEW_CHATQA = ("CR_RRF", "C_LOCAL", "CR_LOCAL")
NEW_XCART = ("CR_RRF",)
LOCAL_METHODS = ("C_LOCAL", "CR_LOCAL")
BUDGET = 4096


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def span_id(span):
    return span["parent_id"] + "@" + str(span["start_char"]) + ":" + str(span["end_char"])


def full_span(parent):
    return dict(
        source_id=parent["source_id"],
        parent_id=parent["unit_id"],
        parent_start=parent["start_char"],
        parent_end=parent["end_char"],
        start_char=parent["start_char"],
        end_char=parent["end_char"],
    )


def normalize_spans(sample, spans, parents):
    """Canonical original-order union; never cross a parent or invent text."""
    by_parent = {p["unit_id"]: p for p in parents}
    notes = {n["source_id"]: n for n in sample["notes"]}
    need(
        len(by_parent) == len(parents) and len(notes) == len(sample["notes"]),
        "UNIQUE_NATIVE_PARENT_AND_NOTE_IDS_REQUIRED",
    )
    own = {}
    for span in spans:
        need(
            set(span)
            == {"source_id", "parent_id", "parent_start", "parent_end", "start_char", "end_char"},
            "EXACT_SPAN_FIELDS_REQUIRED",
        )
        need(span["parent_id"] in by_parent, "KNOWN_NATIVE_PARENT_REQUIRED")
        p = by_parent[span["parent_id"]]
        need(
            (span["source_id"], span["parent_start"], span["parent_end"])
            == (p["source_id"], p["start_char"], p["end_char"]),
            "SPAN_PARENT_IDENTITY_CHANGED",
        )
        a, b = span["start_char"], span["end_char"]
        text = notes[p["source_id"]]["text"]
        need(
            type(a) is int
            and type(b) is int
            and p["start_char"] <= a < b <= p["end_char"] <= len(text),
            "EXACT_UNICODE_SPAN_INSIDE_PARENT_REQUIRED",
        )
        need(text[p["start_char"] : p["end_char"]] == p["text"], "NATIVE_PARENT_SUBSTRING_CHANGED")
        own.setdefault(p["unit_id"], []).append((a, b))
    result = []
    for p in parents:
        merged = []
        for a, b in sorted(own.get(p["unit_id"], [])):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        for a, b in merged:
            span = full_span(p)
            span.update(start_char=a, end_char=b)
            result.append(span)
    return result


def spans_contain(container, required):
    return all(
        any(
            a["parent_id"] == b["parent_id"]
            and a["start_char"] <= b["start_char"]
            and a["end_char"] >= b["end_char"]
            for a in container
        )
        for b in required
    )


def render_spans(sample, spans, parents):
    """Render exact note slices; original native wrappers for whole parents."""
    spans = normalize_spans(sample, spans, parents)
    by_parent = {}
    for span in spans:
        by_parent.setdefault(span["parent_id"], []).append(span)
    parts = []
    for note in sorted(sample["notes"], key=lambda n: n["note_num"]):
        own = [p for p in parents if p["source_id"] == note["source_id"]]
        selected = [p for p in own if p["unit_id"] in by_parent]
        if not selected:
            continue
        complete = len(own) == len(selected) and all(
            by_parent[p["unit_id"]] == [full_span(p)] for p in own
        )
        if complete:
            body = note["text"]
        else:
            sections = []
            for p in selected:
                header = (
                    "[section offsets="
                    + str(p["start_char"])
                    + ":"
                    + str(p["end_char"])
                    + " header="
                    + p["header"]
                    + "]\n"
                )
                selected_spans = by_parent[p["unit_id"]]
                if selected_spans == [full_span(p)]:
                    body_part = p["text"]
                else:
                    body_part = "\n\n".join(
                        "[excerpt offsets="
                        + str(s["start_char"])
                        + ":"
                        + str(s["end_char"])
                        + "]\n"
                        + note["text"][s["start_char"] : s["end_char"]]
                        for s in selected_spans
                    )
                sections.append(header + body_part)
            body = "\n\n".join(sections)
        parts.append(
            "[note #"
            + str(note["note_num"])
            + " start]\n"
            + body
            + "\n[note #"
            + str(note["note_num"])
            + " end]"
        )
    return "\n\n".join(parts)


def render_chatqa_span(sample, row, source_root=None, *, native_units=None):
    """Rebuild the view from the supplied notes and verified character offsets."""
    need(
        row.get("method") in LOCAL_METHODS and row.get("span_renderer_version") == SPAN_VERSION,
        "EXPLICIT_CURRENT_LOCAL_SPAN_RENDERER_REQUIRED",
    )
    if native_units is None:
        from chatqa.views import build_units

        native_units = build_units(sample)
    spans = normalize_spans(sample, row["displayed_spans"], native_units)
    mandatory = normalize_spans(sample, row.get("retained_content_spans", []), native_units)
    need(
        spans == row["displayed_spans"] and spans_contain(spans, mandatory),
        "CANONICAL_SPAN_UNION_AND_PAIR_RETENTION_REQUIRED",
    )
    selected = [
        p["unit_id"] for p in native_units if any(s["parent_id"] == p["unit_id"] for s in spans)
    ]
    need(selected == row["selected_units"], "SPAN_SELECTED_NATIVE_PARENTS_CHANGED")
    body = render_spans(sample, spans, native_units)
    need(text_sha(body) == row["record_text_sha256"], "NATIVE_SPAN_RENDERED_BODY_CHANGED")
    return body


def select_spans(sample, parents, candidates, scores, count, mandatory=(), budget=BUDGET):
    """Rank-first exact final-render admission; mandatory actual spans survive."""
    order = [p["unit_id"] for p in parents]
    need(
        set(scores) == set(order) == set(candidates),
        "FULL_PARENT_CANDIDATE_AND_SCORE_DOMAIN_REQUIRED",
    )
    need(
        all(type(v) in (int, float) and math.isfinite(v) for v in scores.values()),
        "FINITE_PUBLIC_RANK_SCORES_REQUIRED",
    )
    need(type(budget) is int and budget > 0, "POSITIVE_INTEGER_FINAL_BUDGET_REQUIRED")
    selected = normalize_spans(sample, list(mandatory), parents)
    current = count(render_spans(sample, selected, parents))
    if current > budget:
        from rag_compare.selection import SelectionInfeasible

        raise SelectionInfeasible(current, budget)
    positions = {uid: i for i, uid in enumerate(order)}
    decisions = []
    for uid in sorted(order, key=lambda u: (-scores[u], positions[u])):
        proposed = normalize_spans(sample, selected + [candidates[uid]], parents)
        body = render_spans(sample, proposed, parents)
        tokens = count(body)
        accepted = tokens <= budget
        decisions.append(
            dict(
                parent_id=uid,
                accepted=accepted,
                rendered_tokens=tokens,
                reason="WITHIN_FINAL_BUDGET" if accepted else "WHOLE_WINDOW_EXCEEDS_FINAL_BUDGET",
            )
        )
        if accepted:
            selected, current = proposed, tokens
    return selected, render_spans(sample, selected, parents), current, decisions
