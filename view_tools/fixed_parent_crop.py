"""Render fixed-parent crops as deletions from the frozen native evidence."""

import re
from collections import defaultdict

from relevance_anchor_native.api import (
    full_span,
    need,
    normalize_spans,
    span_id,
    spans_contain,
    text_sha,
)

METHODS = {"C_FIXED_PARENT_CROP": "C", "CR_RRF_FIXED_PARENT_CROP": "CR_RRF"}
VERSION = "xcart_native_fixed_parent_deletion_v1"
_LINE_GAP = re.compile(r"\r?\n(?:[ \t]*\r?\n)?")
_SPACE_GAP = re.compile(r"[ \t]+")


def _delete_between_spans(text, spans):
    parts = []
    previous_end = None
    for span in spans:
        start, end = span["start_char"], span["end_char"]
        if previous_end is not None and start > previous_end:
            gap = text[previous_end:start]
            original_separator = _LINE_GAP.search(gap) or _SPACE_GAP.search(gap)
            if original_separator:
                parts.append(original_separator.group())
            else:
                need(
                    not (text[previous_end - 1].isalnum() and text[start].isalnum()),
                    "CROP_DELETION_WOULD_JOIN_WORDS",
                )
        parts.append(text[start:end])
        previous_end = end
    return "".join(parts)


def render_deletion(sample, spans, parents):
    """Keep the original note/section wrapper branch and delete source text only."""
    by_parent = defaultdict(list)
    for span in normalize_spans(sample, spans, parents):
        by_parent[span["parent_id"]].append(span)
    parts = []
    for note in sorted(sample["notes"], key=lambda row: row["note_num"]):
        own = [parent for parent in parents if parent["source_id"] == note["source_id"]]
        selected = [parent for parent in own if parent["unit_id"] in by_parent]
        if not selected:
            continue
        source_text = note["text"]
        if len(selected) == len(own):
            note_spans = [span for parent in selected for span in by_parent[parent["unit_id"]]]
            body = _delete_between_spans(source_text, note_spans)
        else:
            sections = []
            for parent in selected:
                header = (
                    f"[section offsets={parent['start_char']}:{parent['end_char']} "
                    f"header={parent['header']}]\n"
                )
                body_part = _delete_between_spans(source_text, by_parent[parent["unit_id"]])
                sections.append(header + body_part)
            body = "\n\n".join(sections)
        parts.append(f"[note #{note['note_num']} start]\n{body}\n[note #{note['note_num']} end]")
    return "\n\n".join(parts)


def render_chatqa_crop(sample, row, source_root=None, *, native_units=None):
    """Check the selected sections and reconstruct the trimmed record."""
    method = row.get("method")
    need(
        method in METHODS
        and row.get("span_renderer_version") == VERSION
        and row.get("fixed_parent_method") == METHODS[method]
        and row.get("evidence_budget") == 4096,
        "EXACT_4K_FIXED_PARENT_CROP_REQUIRED",
    )
    if native_units is None:
        from chatqa.views import build_units

        native_units = build_units(sample)
    spans = normalize_spans(sample, row["displayed_spans"], native_units)
    retained = normalize_spans(sample, row["retained_content_spans"], native_units)
    need(
        spans == row["displayed_spans"]
        and retained == row["retained_content_spans"]
        and spans_contain(spans, retained),
        "CROP_CANONICAL_PAIR_SPANS_REQUIRED",
    )
    need(
        [span_id(span) for span in spans] == row["displayed_span_ids"]
        and [span_id(span) for span in retained] == row["retained_content_units"],
        "CROP_SPAN_IDS_CHANGED",
    )
    selected_ids = {span["parent_id"] for span in spans}
    selected = [parent for parent in native_units if parent["unit_id"] in selected_ids]
    need(
        [parent["unit_id"] for parent in selected] == row["selected_units"] == row["source_ids"],
        "CROP_FIXED_PARENTS_CHANGED",
    )
    whole = render_deletion(sample, [full_span(parent) for parent in selected], native_units)
    need(text_sha(whole) == row["fixed_parent_whole_text_sha256"], "CROP_WHOLE_REFERENCE_CHANGED")
    body = render_deletion(sample, spans, native_units)
    need(text_sha(body) == row["record_text_sha256"], "CROP_RENDERED_EVIDENCE_CHANGED")
    return body
