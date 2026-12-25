"""Turn-level fixed-section contrasts."""

from relevance_anchor_native.api import (
    full_span,
    need,
    normalize_spans,
    span_id,
    spans_contain,
    text_sha,
)
from view_tools.fixed_parent_crop import METHODS as CROPS
from view_tools.fixed_parent_crop import VERSION as CROP_VERSION
from view_tools.fixed_parent_crop import render_chatqa_crop, render_deletion
from views_runtime import api as native


def key(method, budget):
    return native.view_key(dict(method=method, evidence_budget=budget, navigation_budget=None))


def _append_span_fields(row, displayed, mandatory, version):
    row.update(
        span_renderer_version=version,
        displayed_spans=displayed,
        retained_content_spans=list(mandatory),
        displayed_span_ids=[span_id(span) for span in displayed],
        span_offset_unit="PYTHON_UNICODE_CODEPOINT",
    )


def _row(sample, turn, method, budget, selected, body, tokens, retained, rejected):
    spec = dict(method=method, evidence_budget=budget, navigation_budget=None)
    identity = native.digest({"sample_id": sample["sample_id"], "public_turn": turn})
    row = native._result_row(
        "CHATQA",
        sample["sample_id"],
        turn["turn_id"],
        spec,
        selected,
        navigation=[],
        body=body,
        public_sha=identity,
        mandatory=retained,
    )
    row.update(
        rendered_evidence_tokens=tokens, rejected_whole_candidates=rejected, dependency_closed=False
    )
    return row


def _crop_row(sample, turn, method, frozen, candidates, parents, by_parent, previous, count):
    selected = frozen["selected_units"]
    mandatory = previous if turn["turn_type"] == "source" else []
    displayed = normalize_spans(sample, [candidates[uid] for uid in selected] + mandatory, parents)
    need(
        {span["parent_id"] for span in displayed} == set(selected)
        and spans_contain(displayed, mandatory),
        "EXACT_FIXED_PARENT_SET_AND_CROP_PAIR_REQUIRED",
    )
    whole = render_deletion(sample, [full_span(by_parent[uid]) for uid in selected], parents)
    need(text_sha(whole) == frozen["record_text_sha256"], "FROZEN_WHOLE_RENDERER_NO_OP_CHANGED")
    body = render_deletion(sample, displayed, parents)
    tokens = count(body)
    need(tokens <= 4096 and body != whole, "FIXED_PARENT_CROP_CAP_OR_INTERVENTION_CHANGED")
    row = _row(
        sample, turn, method, 4096, selected, body, tokens, [span_id(span) for span in mandatory], 0
    )
    row.update(
        fixed_parent_method=CROPS[method],
        fixed_parent_whole_text_sha256=frozen["record_text_sha256"],
    )
    _append_span_fields(row, displayed, mandatory, CROP_VERSION)
    need(
        render_chatqa_crop(sample, row, native_units=parents) == body,
        "FIXED_PARENT_CROP_READBACK_CHANGED",
    )
    return row
