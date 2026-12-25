"""CPU-only evidence selectors with one exact, final-render budget meter.

No model, tokenizer, labels or score-producing backend is imported here.  A
caller supplies public units, already-produced scores, a renderer and a token
counter.  The counter must tokenize the *entire* rendered evidence string.

MMR uses average-rank-normalized input relevance, in [0, 1], and maximum
nonnegative cosine redundancy, also in [0, 1].  Its fixed lambda is explicit.
EB and SAME_POOL_NO_CLOSURE use the same greedy marginal-benefit / marginal
rendered-token-cost objective.  The latter removes only dependency closure.
These deterministic greedy selectors make no optimal-knapsack claim.
"""

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Callable, Mapping, Sequence

_FORBIDDEN = frozenset(
    {
        "gold",
        "gold_answer",
        "gold_state",
        "expected",
        "expected_answer",
        "expected_state",
        "answer_key",
        "correct_answer",
        "correct_option",
        "basis",
        "labels",
        "label",
        "trace",
        "authored_response",
    }
)
_RANK_METHODS = frozenset({"RANK", "L", "I", "M", "C", "R", "DENSE"})
_BUNDLE_METHODS = frozenset({"EB", "SAME_POOL_NO_CLOSURE"})


@dataclass(frozen=True)
class Unit:
    unit_id: str
    source_id: str
    text: str
    order: int
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectionResult:
    method: str
    selected_ids: tuple[str, ...]
    text: str
    token_count: int
    budget: int
    mandatory_ids: tuple[str, ...]
    selection_order: tuple[str, ...]
    decisions: tuple[dict[str, Any], ...]
    dependency_closed: bool | None


class SelectionInfeasible(ValueError):
    """Mandatory evidence cannot fit; do not drop it or silently truncate."""

    def __init__(self, required_tokens: int, budget: int):
        self.required_tokens = required_tokens
        self.budget = budget
        super().__init__(f"MANDATORY_EVIDENCE_EXCEEDS_BUDGET:{required_tokens}>{budget}")


def ordered_binary64_sum(values) -> float:
    """Explicit ordered addition, independent of Python's changing sum policy.

    Callers provide canonical source order or vector-coordinate order. CPython
    3.12 changed builtin sum for floats; this loop deliberately fixes the same
    rounded multiply/add sequence on both supported CPU Python versions.
    """
    total = 0.0
    for value in values:
        total += value
    return total


def _reject_gold(value: Any) -> None:
    if isinstance(value, Mapping):
        if any(str(key).casefold() in _FORBIDDEN for key in value):
            raise ValueError("GOLD_OR_EXPECTED_FIELD_IN_PUBLIC_INPUT")
        for item in value.values():
            _reject_gold(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_gold(item)


def _finite_number(value: Any, message: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(message)
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(result):
        raise ValueError(message)
    return result


def _validate_units(units: Sequence[Unit]) -> tuple[Unit, ...]:
    for unit in units:
        if not isinstance(unit, Unit):
            raise ValueError("UNIT_DATACLASS_REQUIRED")
        if (
            not isinstance(unit.unit_id, str)
            or not unit.unit_id
            or not isinstance(unit.source_id, str)
            or not unit.source_id
            or not isinstance(unit.text, str)
            or not unit.text
            or type(unit.order) is not int
            or unit.order < 0
            or not isinstance(unit.metadata, Mapping)
        ):
            raise ValueError("VALID_PUBLIC_UNIT_REQUIRED")
        _reject_gold(unit.metadata)
    if len({u.unit_id for u in units}) != len(units):
        raise ValueError("UNIQUE_UNIT_IDS_REQUIRED")
    if len({u.order for u in units}) != len(units):
        raise ValueError("UNIQUE_ORIGINAL_ORDER_REQUIRED")
    return tuple(sorted(units, key=lambda unit: unit.order))


def validate_units(units: Sequence[Unit]) -> tuple[Unit, ...]:
    """Validate public units for compact selectors or an untruncated FULL view."""
    return _validate_units(tuple(units))


def _graph(
    ids: set[str], edges: Mapping[str, Sequence[str]] | None, *, required: bool
) -> dict[str, frozenset[str]]:
    if edges is None:
        if required:
            raise ValueError("DECLARED_DEPENDENCY_GRAPH_REQUIRED")
        return {uid: frozenset() for uid in ids}
    if not isinstance(edges, Mapping) or set(edges) != ids:
        raise ValueError("EXACT_DEPENDENCY_DOMAIN_REQUIRED")
    result = {}
    for uid, targets in edges.items():
        if isinstance(targets, (str, bytes)):
            raise ValueError("DEPENDENCY_TARGET_COLLECTION_REQUIRED")
        try:
            targets = frozenset(targets)
        except TypeError as exc:
            raise ValueError("DEPENDENCY_TARGET_COLLECTION_REQUIRED") from exc
        if not targets <= ids:
            raise ValueError("DEPENDENCY_OUTSIDE_PUBLIC_UNITS")
        result[uid] = targets
    return result


def _closure(seed: str, edges: Mapping[str, frozenset[str]]) -> set[str]:
    selected: set[str] = set()
    pending = [seed]
    while pending:
        uid = pending.pop()
        if uid not in selected:
            selected.add(uid)
            pending.extend(edges[uid] - selected)
    return selected


def _vectors(
    ids: set[str], values: Mapping[str, Sequence[float]] | None
) -> dict[str, tuple[float, ...]]:
    if not isinstance(values, Mapping) or set(values) != ids:
        raise ValueError("EXACT_MMR_VECTOR_DOMAIN_REQUIRED")
    result = {}
    dimension = None
    for uid, vector in values.items():
        if isinstance(vector, (str, bytes)):
            raise ValueError("FINITE_NONZERO_MMR_VECTOR_REQUIRED")
        try:
            parsed = tuple(_finite_number(x, "FINITE_NONZERO_MMR_VECTOR_REQUIRED") for x in vector)
        except TypeError as exc:
            raise ValueError("FINITE_NONZERO_MMR_VECTOR_REQUIRED") from exc
        if not parsed:
            raise ValueError("FINITE_NONZERO_MMR_VECTOR_REQUIRED")
        if dimension is None:
            dimension = len(parsed)
        if len(parsed) != dimension:
            raise ValueError("MATCHED_MMR_VECTOR_DIMENSION_REQUIRED")
        norm = math.hypot(*parsed)
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("FINITE_NONZERO_MMR_VECTOR_REQUIRED")
        result[uid] = tuple(x / norm for x in parsed)
    return result


def _rank_relevance(ids: tuple[str, ...], scores: Mapping[str, float]) -> dict[str, float]:
    """Average ordinal rank ties; a singleton has relevance one."""
    if len(ids) <= 1:
        return {uid: 1.0 for uid in ids}
    ranked = sorted(ids, key=lambda uid: -scores[uid])
    result = {}
    start = 0
    while start < len(ranked):
        end = start + 1
        while end < len(ranked) and scores[ranked[end]] == scores[ranked[start]]:
            end += 1
        average_zero_rank = (start + end - 1) / 2
        value = 1.0 - average_zero_rank / (len(ranked) - 1)
        for uid in ranked[start:end]:
            result[uid] = value
        start = end
    return result


def select(
    method: str,
    units: Sequence[Unit],
    scores: Mapping[str, float],
    render: Callable[[Sequence[Unit]], str],
    count_tokens: Callable[[str], int],
    budget: int,
    *,
    edges: Mapping[str, Sequence[str]] | None = None,
    vectors: Mapping[str, Sequence[float]] | None = None,
    mandatory: Sequence[str] = (),
    mmr_lambda: float = 0.5,
) -> SelectionResult:
    """Select whole public units using the exact final rendered evidence cost.

    A renderer receives units in original order, both for trials and the final
    result.  Mandatory evidence is preserved; EB also preserves its dependency
    closure.  If that mandatory view exceeds the cap, SelectionInfeasible is
    raised before any optional unit is considered.  Oversize optional units or
    complete bundles are skipped and recorded, never cropped or repaired.

    For EB, marginal cost is the exact candidate view token count minus current
    view tokens, floored at one for a well-defined ratio when tokenization is
    nonadditive or merging reduces cost.  No additive token-cost surrogate is
    used to admit a candidate.  Previously rejected candidates are not retried;
    this is a deterministic greedy packing policy, not an optimum guarantee.
    """
    if method not in _RANK_METHODS | _BUNDLE_METHODS | {"MMR"}:
        raise ValueError("UNSUPPORTED_SELECTION_METHOD")
    if type(budget) is not int or budget <= 0:
        raise ValueError("POSITIVE_INTEGER_EVIDENCE_BUDGET_REQUIRED")
    ordered = validate_units(units)
    ids = tuple(unit.unit_id for unit in ordered)
    domain = set(ids)
    positions = {uid: i for i, uid in enumerate(ids)}
    if not isinstance(scores, Mapping) or set(scores) != domain:
        raise ValueError("EXACT_SCORE_DOMAIN_REQUIRED")
    public_scores = {
        uid: _finite_number(scores[uid], "FINITE_PUBLIC_SCORE_REQUIRED") for uid in ids
    }
    if method in _BUNDLE_METHODS and any(s < 0 for s in public_scores.values()):
        raise ValueError("NONNEGATIVE_BUNDLE_BENEFIT_REQUIRED")
    declared = _graph(domain, edges, required=method == "EB")
    active_edges = declared if method == "EB" else {u: frozenset() for u in ids}
    if isinstance(mandatory, (str, bytes)):
        raise ValueError("MANDATORY_ID_COLLECTION_REQUIRED")
    mandatory = tuple(mandatory)
    if (
        any(not isinstance(uid, str) for uid in mandatory)
        or len(set(mandatory)) != len(mandatory)
        or not set(mandatory) <= domain
    ):
        raise ValueError("UNIQUE_PUBLIC_MANDATORY_IDS_REQUIRED")
    normalized_vectors = _vectors(domain, vectors) if method == "MMR" else {}
    if method == "MMR":
        mmr_lambda = _finite_number(mmr_lambda, "MMR_LAMBDA_IN_UNIT_INTERVAL_REQUIRED")
        if not 0 <= mmr_lambda <= 1:
            raise ValueError("MMR_LAMBDA_IN_UNIT_INTERVAL_REQUIRED")
    relevance = _rank_relevance(ids, public_scores) if method == "MMR" else {}

    def measure(selected_ids: set[str]) -> tuple[str, int]:
        text = render(tuple(u for u in ordered if u.unit_id in selected_ids))
        if not isinstance(text, str):
            raise ValueError("RENDERED_EVIDENCE_STRING_REQUIRED")
        tokens = count_tokens(text)
        if type(tokens) is not int or tokens < 0:
            raise ValueError("EXACT_NONNEGATIVE_TOKEN_COUNT_REQUIRED")
        return text, tokens

    selected = set(mandatory)
    if method == "EB":
        for uid in mandatory:
            selected.update(_closure(uid, active_edges))
    text, tokens = measure(selected)
    if tokens > budget:
        raise SelectionInfeasible(tokens, budget)
    mandatory_ids = tuple(uid for uid in ids if uid in selected)
    decisions: list[dict[str, Any]] = []
    selection_order: list[str] = []
    remaining = domain - selected

    cosine_pairs: dict[tuple[str, str], float] = {}

    def pair_cosine(uid: str, other: str) -> float:
        # Exact memoization only: same normalized operands, same left-to-right
        # sum and multiplication as the original callback. No vector backend,
        # approximation, symmetric reordering or change to selection ties.
        key = (uid, other)
        if key not in cosine_pairs:
            cosine_pairs[key] = ordered_binary64_sum(
                a * b
                for a, b in zip(normalized_vectors[uid], normalized_vectors[other], strict=True)
            )
        return cosine_pairs[key]

    def redundancy(uid: str) -> float:
        if not selected:
            return 0.0
        similarity = max(pair_cosine(uid, other) for other in ids if other in selected)
        return min(1.0, max(0.0, similarity))

    while remaining:
        # Every candidate admitted below is measured as the entire final view.
        if method in _BUNDLE_METHODS:
            candidates = []
            for uid in ids:
                if uid not in remaining:
                    continue
                added = _closure(uid, active_edges) - selected
                trial_text, trial_tokens = measure(selected | added)
                benefit = ordered_binary64_sum(public_scores[v] for v in ids if v in added)
                if not math.isfinite(benefit):
                    raise ValueError("FINITE_AGGREGATE_BUNDLE_BENEFIT_REQUIRED")
                marginal_cost = max(1, trial_tokens - tokens)
                candidates.append(
                    (
                        benefit / marginal_cost,
                        benefit,
                        -positions[uid],
                        uid,
                        added,
                        trial_text,
                        trial_tokens,
                    )
                )
            objective, benefit, _, uid, added, trial_text, trial_tokens = max(candidates)
            details = {
                "objective": objective,
                "marginal_benefit": benefit,
                "bundle_ids": [v for v in ids if v in _closure(uid, active_edges)],
            }
        else:
            if method == "MMR":
                uid = max(
                    (u for u in ids if u in remaining),
                    key=lambda u: (
                        mmr_lambda * relevance[u] - (1 - mmr_lambda) * redundancy(u),
                        public_scores[u],
                        -positions[u],
                    ),
                )
                details = {
                    "rank_relevance": relevance[uid],
                    "cosine_redundancy": redundancy(uid),
                    "mmr_lambda": mmr_lambda,
                }
            else:
                uid = max(
                    (u for u in ids if u in remaining),
                    key=lambda u: (public_scores[u], -positions[u]),
                )
                details = {"public_score": public_scores[uid]}
            added = {uid}
            trial_text, trial_tokens = measure(selected | added)
        remaining.remove(uid)
        accepted = trial_tokens <= budget
        decisions.append(
            {
                "seed_id": uid,
                "added_ids": [v for v in ids if v in added],
                "trial_final_render_tokens": trial_tokens,
                "previous_final_render_tokens": tokens,
                "accepted": accepted,
                "reason": (
                    "ACCEPTED_WHOLE_UNITS"
                    if accepted
                    else "WHOLE_BUNDLE_EXCEEDS_BUDGET"
                    if method in _BUNDLE_METHODS
                    else "WHOLE_UNIT_EXCEEDS_BUDGET"
                ),
                **details,
            }
        )
        if accepted:
            selected.update(added)
            remaining.difference_update(added)
            selection_order.append(uid)
            text, tokens = trial_text, trial_tokens

    closed = all(declared[uid] <= selected for uid in selected)
    if method == "EB" and not closed:
        raise RuntimeError("SELECTOR_INTERNAL_CLOSURE_INVARIANT")
    final_text, final_tokens = measure(selected)
    if final_text != text or final_tokens != tokens:
        raise ValueError("NONDETERMINISTIC_RENDER_OR_TOKEN_COUNTER")
    return SelectionResult(
        method=method,
        selected_ids=tuple(uid for uid in ids if uid in selected),
        text=text,
        token_count=tokens,
        budget=budget,
        mandatory_ids=mandatory_ids,
        selection_order=tuple(selection_order),
        decisions=tuple(decisions),
        dependency_closed=closed if method in _BUNDLE_METHODS else None,
    )
