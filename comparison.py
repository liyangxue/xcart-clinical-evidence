"""Matched whole-section and trimmed evidence for one conversation."""

from dataclasses import dataclass
from typing import Callable

from chatqa import lexical, views
from chatqa.adapter import validate_sample
from rag_compare.ranking import complete_ranking, fuse
from rag_compare.selection import select
from relevance_anchor_native.api import full_span, text_sha
from relevance_anchor_native.prototype import rrf
from relevance_anchor_native.sentence_window import choose, sentence_spans
from view_tools.fixed_parent_crop import render_chatqa_crop
from view_tools.paired_views import _crop_row
from views_runtime.api import _units

EVIDENCE_LIMIT = 4096


@dataclass(frozen=True)
class Contrast:
    sample_id: str
    turn_id: str
    parents: tuple[str, ...]
    whole: str
    trimmed: str
    whole_tokens: int
    trimmed_tokens: int


def rank_sections(parents, query, dense, reranker=None):
    """Combine complete rankings. All ties use the original section order."""
    texts = {u["unit_id"]: u["text"] for u in parents}
    order = list(texts)
    lex = {r["source_id"]: r["score"] for r in lexical.BM25(texts).rank(query)}
    hybrid = fuse([complete_ranking(d, order) for d in (lex, dense)], order)
    return hybrid if reranker is None else rrf(order, hybrid, reranker)


def windows(sample, parents, query):
    """Score all sentences together, then choose a window within each section."""
    notes = {n["source_id"]: n["text"] for n in sample["notes"]}
    offsets = {u["unit_id"]: sentence_spans(u["text"]) for u in parents}
    sentences = {
        u["unit_id"] + "/s" + str(i): u["text"][a:b]
        for u in parents
        for i, (a, b) in enumerate(offsets[u["unit_id"]])
    }
    scores = {r["source_id"]: r["score"] for r in lexical.BM25(sentences).rank(query)}
    result = {}
    for u in parents:
        uid = u["unit_id"]
        source = u["source_id"]
        values = [scores[uid + "/s" + str(i)] for i in range(len(offsets[uid]))]
        span = choose(notes[source], source, uid, u["start_char"], u["end_char"], values)
        result[uid] = dict(full_span(u), start_char=span.start, end_char=span.end)
    return result


def fixed_sections(sample, scores, count: Callable[[str], int], *, ranking="C"):
    """Return both arms in turn order. Scores come from the same auxiliary pass.

    The published contrast requires a change on every turn. A new cohort
    with unchanged short sections needs a separate no-change rule.
    """
    validate_sample(sample)
    if ranking not in ("C", "CR_RRF"):
        raise ValueError("Use C or CR_RRF for the fixed-section comparison")
    turns = sample["turns"]
    if set(scores) != {t["turn_id"] for t in turns}:
        raise ValueError("One score map per turn is required")
    parents = views.build_units(sample)
    by_id = {u["unit_id"]: u for u in parents}
    units = _units(parents)

    def render(chosen):
        return views.render_units(sample, parents, [u.unit_id for u in chosen])

    previous_ids, previous_spans = [], []
    result = []
    for index, turn in enumerate(turns):
        tid = turn["turn_id"]
        row = scores[tid]
        if (row.get("sample_id"), row.get("turn_id")) != (sample["sample_id"], tid):
            raise ValueError("Retrieval scores belong to a different patient or turn")
        query = views.retrieval_query(sample, index)
        rr = row["rerank_scores"] if ranking == "CR_RRF" else None
        if ranking == "CR_RRF" and not rr:
            raise ValueError("A complete reranker score map is required")
        values = rank_sections(parents, query, row["dense_scores"], rr)
        whole = select("RANK", units, values, render, count, EVIDENCE_LIMIT, mandatory=previous_ids)
        frozen = {
            "selected_units": list(whole.selected_ids),
            "record_text_sha256": text_sha(whole.text),
        }
        cropped = _crop_row(
            sample,
            turn,
            ranking + "_FIXED_PARENT_CROP",
            frozen,
            windows(sample, parents, query),
            parents,
            by_id,
            previous_spans,
            count,
        )
        trimmed = render_chatqa_crop(sample, cropped, native_units=parents)
        result.append(
            Contrast(
                sample["sample_id"],
                tid,
                tuple(whole.selected_ids),
                whole.text,
                trimmed,
                whole.token_count,
                cropped["rendered_evidence_tokens"],
            )
        )
        if turn["turn_type"] == "content":
            previous_ids = list(whole.selected_ids)
            previous_spans = cropped["displayed_spans"]
        else:
            previous_ids, previous_spans = [], []
    return result
