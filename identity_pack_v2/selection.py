"""Complete-pool compatibility guard for native whole-note rendering.

Whole-note rendering can cost less than a strict subset because partial notes
need section wrappers.  Validate the public inputs and measure the complete
pool before invoking the unchanged greedy RANK policy.  When the complete
pool is over cap, selection is delegated to that frozen policy without
changing its scores, mandatory set, ordering or result.

The caller supplies a source-bound renderer and an exact final-string token
counter.  This module knows no model, patient, answers or method-specific
ranking; the adapter owns its method whitelist and renderer identity binding.
"""

from math import isfinite
from numbers import Real
from typing import Callable, Mapping, Sequence

from rag_compare.selection import SelectionResult, Unit, select, validate_units


def _validate_scores(scores, ids):
    """Retain the frozen RANK public score domain and numeric semantics."""
    if not isinstance(scores, Mapping) or set(scores) != set(ids):
        raise ValueError("EXACT_SCORE_DOMAIN_REQUIRED")
    for uid in ids:
        value = scores[uid]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("FINITE_PUBLIC_SCORE_REQUIRED")
        try:
            parsed = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("FINITE_PUBLIC_SCORE_REQUIRED") from exc
        if not isfinite(parsed):
            raise ValueError("FINITE_PUBLIC_SCORE_REQUIRED")


def select_rank(
    units: Sequence[Unit],
    scores: Mapping[str, float],
    renderer: Callable[[Sequence[Unit]], str],
    count_tokens: Callable[[str], int],
    budget: int = 4096,
    *,
    mandatory: Sequence[str] = (),
) -> SelectionResult:
    """Admit all validated units if their exact complete rendering fits.

    A complete fit is checked before a costly mandatory-only subset can be
    declared infeasible.  It preserves every unit and records a FULL_FIT
    decision, not a greedy ranking seed.  Otherwise the original RANK selector
    runs unchanged, including its mandatory infeasibility and final-render
    determinism checks.  No units are truncated or synthesized.
    """
    if type(budget) is not int or budget <= 0:
        raise ValueError("POSITIVE_INTEGER_EVIDENCE_BUDGET_REQUIRED")
    ordered = validate_units(units)
    ids = tuple(unit.unit_id for unit in ordered)
    _validate_scores(scores, ids)
    if isinstance(mandatory, (str, bytes)):
        raise ValueError("MANDATORY_ID_COLLECTION_REQUIRED")
    mandatory = tuple(mandatory)
    if (
        any(not isinstance(uid, str) for uid in mandatory)
        or len(set(mandatory)) != len(mandatory)
        or not set(mandatory) <= set(ids)
    ):
        raise ValueError("UNIQUE_PUBLIC_MANDATORY_IDS_REQUIRED")

    def measure():
        text = renderer(ordered)
        if not isinstance(text, str):
            raise ValueError("RENDERED_EVIDENCE_STRING_REQUIRED")
        tokens = count_tokens(text)
        if type(tokens) is not int or tokens < 0:
            raise ValueError("EXACT_NONNEGATIVE_TOKEN_COUNT_REQUIRED")
        return text, tokens

    text, tokens = measure()
    if tokens <= budget:
        if measure() != (text, tokens):
            raise ValueError("NONDETERMINISTIC_RENDER_OR_TOKEN_COUNTER")
        return SelectionResult(
            method="RANK",
            selected_ids=ids,
            text=text,
            token_count=tokens,
            budget=budget,
            mandatory_ids=tuple(uid for uid in ids if uid in mandatory),
            selection_order=(),
            decisions=(
                {
                    "phase": "FULL_FIT",
                    "accepted": True,
                    "full_pool_units": len(ids),
                    "trial_final_render_tokens": tokens,
                },
            ),
            dependency_closed=None,
        )
    return select("RANK", ordered, scores, renderer, count_tokens, budget, mandatory=mandatory)
