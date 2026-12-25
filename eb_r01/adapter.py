"""Opt-in factorial selection/render binding for the unified native runner.

Old methods continue through their frozen renderer and selector. Six versioned
methods share the renderer and core selector; only score source and graph differ.
"""

import hashlib
import json
from dataclasses import replace

from .render import VERSION as RENDERER_VERSION
from .render import Renderer

FACTORS = {
    "C_R01_RENDERER": ("C", "NONE"),
    "EB_R01_NO_CLOSURE": ("EB", "NONE"),
    "C_LOCAL_R02": ("C", "LOCAL"),
    "EB_LOCAL_R02": ("EB", "LOCAL"),
    "C_GLOBAL_R02": ("C", "GLOBAL"),
    "EB_R01": ("EB", "GLOBAL"),
}
METHODS = tuple(FACTORS)


def method_factors(method):
    if method not in FACTORS:
        raise ValueError("EXACT_OPT_IN_FACTORIAL_METHOD_REQUIRED")
    return FACTORS[method]


def _local_edges_cached(signature):
    """Bounded reuse within one patient's sequential CPU materialization."""
    from .local_graph import build_local_graph

    original = [
        dict(zip(("unit_id", "source_id", "text", "note_num", "header"), row, strict=True))
        for row in signature
    ]
    return {key: frozenset(value) for key, value in build_local_graph(original)[0].items()}


def local_edges(units):
    """Reconstruct public graph input from the existing immutable Unit fields."""
    signature = tuple(
        (
            unit.unit_id,
            unit.source_id,
            unit.text,
            unit.metadata.get("note_num"),
            unit.metadata.get("header"),
        )
        for unit in units
    )
    return _local_edges_cached(signature)


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def select_r01(method, units, scores, renderer, count_tokens, budget, *, edges, mandatory=()):
    if method not in METHODS or not isinstance(renderer, Renderer):
        raise ValueError("EXACT_OPT_IN_R01_METHOD_AND_RENDERER_REQUIRED")
    from .selection import SelectionInfeasible, select

    # The caller supplies the factor's C or EB scores. No model lookup or
    # answer-dependent routing is performed in this adapter.
    _, graph_kind = method_factors(method)
    core = "EB_R01_NO_CLOSURE" if graph_kind == "NONE" else "EB_R01"
    if graph_kind == "LOCAL":
        edges = local_edges(units)
    try:
        result = select(
            core, units, scores, renderer, count_tokens, budget, edges=edges, mandatory=mandatory
        )
    except SelectionInfeasible as exc:
        from rag_compare.selection import SelectionInfeasible as NativeInfeasible

        raise NativeInfeasible(exc.required_tokens, exc.budget) from exc
    return replace(result, method=method)


def row_fields(renderer, selected_ids):
    audit = renderer.audit(selected_ids)
    return {
        "renderer_version": RENDERER_VERSION,
        "renderer_audit": audit,
        "renderer_audit_sha256": _digest(audit),
    }


def render_row(sample, original_units, row):
    """Reconstruct and verify a selected row before model debit or loading."""
    if row.get("method") not in METHODS:
        raise ValueError("EXACT_OPT_IN_R01_ROW_REQUIRED")
    renderer = Renderer(sample, original_units)
    expected = row_fields(renderer, row["selected_units"])
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError("R01_RENDERER_OR_UNIT_RANGE_AUDIT_CHANGED")
    body = renderer.render_ids(row["selected_units"])
    if hashlib.sha256(body.encode()).hexdigest() != row["record_text_sha256"]:
        raise ValueError("R01_RENDERED_RECORD_IDENTITY_CHANGED")
    return body
