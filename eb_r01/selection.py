"""Opt-in EB_R01 selectors; only supplied public scores and exact view costs.

Seed priority is descending fused score, then original source order.  Cost is
an admission constraint, never a relevance/cost objective.  The closed arm
admits a seed's entire transitive dependency closure; its paired control changes
only that closure step.  Neither method claims an optimal packing.
"""

import hashlib
import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Callable, Mapping, Sequence

METHODS = frozenset({"EB_R01", "EB_R01_NO_CLOSURE"})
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
    dependency_closed: bool


class SelectionInfeasible(ValueError):
    """Required evidence cannot fit; no dropping, cropping, or fallback."""

    def __init__(self, required_tokens: int, budget: int):
        self.required_tokens = required_tokens
        self.budget = budget
        super().__init__(f"MANDATORY_EVIDENCE_EXCEEDS_BUDGET:{required_tokens}>{budget}")


def _metadata(value: Any, active: set[int] | None = None) -> Any:
    """Copy JSON-like public metadata, rejecting labels and unstable values."""
    active = set() if active is None else active
    if isinstance(value, (Mapping, list, tuple)):
        marker = id(value)
        if marker in active:
            raise ValueError("ACYCLIC_PUBLIC_METADATA_REQUIRED")
        active.add(marker)
        try:
            if isinstance(value, Mapping):
                if any(not isinstance(k, str) for k in value):
                    raise ValueError("STRING_PUBLIC_METADATA_KEYS_REQUIRED")
                if any(k.casefold() in _FORBIDDEN for k in value):
                    raise ValueError("GOLD_OR_EXPECTED_FIELD_IN_PUBLIC_INPUT")
                return {k: _metadata(v, active) for k, v in value.items()}
            items = [_metadata(v, active) for v in value]
            return tuple(items) if isinstance(value, tuple) else items
        finally:
            active.remove(marker)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("FINITE_JSON_PUBLIC_METADATA_REQUIRED")


def validate_units(units: Sequence[Unit]) -> tuple[Unit, ...]:
    """Accept the legacy Unit attributes without importing or changing it.

    Source offsets and source-document hashes are the bound renderer's
    responsibility.  A supplied per-unit text_sha256 must match exact UTF-8.
    """
    result = []
    for unit in units:
        try:
            uid, sid, text, order, metadata = (
                unit.unit_id,
                unit.source_id,
                unit.text,
                unit.order,
                unit.metadata,
            )
        except AttributeError as exc:
            raise ValueError("PUBLIC_UNIT_FIELDS_REQUIRED") from exc
        if (
            not isinstance(uid, str)
            or not uid
            or not isinstance(sid, str)
            or not sid
            or not isinstance(text, str)
            or not text
            or type(order) is not int
            or order < 0
            or not isinstance(metadata, Mapping)
        ):
            raise ValueError("VALID_PUBLIC_UNIT_REQUIRED")
        metadata = _metadata(metadata)
        if (
            "text_sha256" in metadata
            and metadata["text_sha256"] != hashlib.sha256(text.encode("utf-8")).hexdigest()
        ):
            raise ValueError("PUBLIC_UNIT_TEXT_SHA256_MISMATCH")
        result.append(Unit(uid, sid, text, order, metadata))
    if len({u.unit_id for u in result}) != len(result):
        raise ValueError("UNIQUE_UNIT_IDS_REQUIRED")
    if len({u.order for u in result}) != len(result):
        raise ValueError("UNIQUE_ORIGINAL_ORDER_REQUIRED")
    return tuple(sorted(result, key=lambda u: u.order))


def _graph(ids: set[str], edges: Mapping[str, Sequence[str]] | None) -> dict[str, frozenset[str]]:
    if edges is None:
        raise ValueError("DECLARED_DEPENDENCY_GRAPH_REQUIRED")
    if not isinstance(edges, Mapping) or set(edges) != ids:
        raise ValueError("EXACT_DEPENDENCY_DOMAIN_REQUIRED")
    result = {}
    for uid, targets in edges.items():
        if isinstance(targets, (str, bytes, Mapping)):
            raise ValueError("DEPENDENCY_TARGET_COLLECTION_REQUIRED")
        try:
            targets = tuple(targets)
        except TypeError as exc:
            raise ValueError("DEPENDENCY_TARGET_COLLECTION_REQUIRED") from exc
        if any(not isinstance(v, str) for v in targets):
            raise ValueError("PUBLIC_DEPENDENCY_IDS_REQUIRED")
        if len(set(targets)) != len(targets):
            raise ValueError("UNIQUE_DEPENDENCY_TARGETS_REQUIRED")
        if not set(targets) <= ids:
            raise ValueError("DEPENDENCY_OUTSIDE_PUBLIC_UNITS")
        result[uid] = frozenset(targets)
    return result


def _closure(seed: str, graph: Mapping[str, frozenset[str]]) -> set[str]:
    found, pending = set(), [seed]
    while pending:
        uid = pending.pop()
        if uid not in found:
            found.add(uid)
            pending.extend(graph[uid] - found)
    return found


def select(
    method: str,
    units: Sequence[Unit],
    scores: Mapping[str, float],
    render: Callable[[Sequence[Unit]], str],
    count_tokens: Callable[[str], int],
    budget: int,
    *,
    edges: Mapping[str, Sequence[str]] | None = None,
    mandatory: Sequence[str] = (),
) -> SelectionResult:
    """Select whole units under the cost of their complete final rendering.

    All identities, graph edges, scores and mandatory IDs are validated before
    rendering.  If the complete pool fits, it contains all mandatory evidence
    and is returned directly.  This also handles nonadditive renderers where a
    mandatory subset costs more than the complete pool.  Otherwise mandatory
    evidence (closed only in EB_R01) must itself fit before greedy selection.

    selection_order contains accepted greedy seeds, not final source-order IDs.
    The full-fit path has no greedy seeds and one compact decision summary.
    No trial text is stored.  The final render and counter are called afresh and
    must match the admitted view exactly; supplied callbacks must be stable.
    """
    if method not in METHODS:
        raise ValueError("UNSUPPORTED_SELECTION_METHOD")
    if type(budget) is not int or budget <= 0:
        raise ValueError("POSITIVE_INTEGER_EVIDENCE_BUDGET_REQUIRED")
    ordered = validate_units(units)
    ids = tuple(u.unit_id for u in ordered)
    domain = set(ids)
    if not isinstance(scores, Mapping) or set(scores) != domain:
        raise ValueError("EXACT_SCORE_DOMAIN_REQUIRED")
    public_scores = {}
    for uid in ids:
        value = scores[uid]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("FINITE_PUBLIC_SCORE_REQUIRED")
        try:
            value = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("FINITE_PUBLIC_SCORE_REQUIRED") from exc
        if not math.isfinite(value):
            raise ValueError("FINITE_PUBLIC_SCORE_REQUIRED")
        if value < 0:
            raise ValueError("NONNEGATIVE_FUSED_SCORE_REQUIRED")
        public_scores[uid] = value
    graph = _graph(domain, edges)
    if isinstance(mandatory, (str, bytes)):
        raise ValueError("MANDATORY_ID_COLLECTION_REQUIRED")
    try:
        mandatory = tuple(mandatory)
    except TypeError as exc:
        raise ValueError("MANDATORY_ID_COLLECTION_REQUIRED") from exc
    if (
        any(not isinstance(uid, str) for uid in mandatory)
        or len(set(mandatory)) != len(mandatory)
        or not set(mandatory) <= domain
    ):
        raise ValueError("UNIQUE_PUBLIC_MANDATORY_IDS_REQUIRED")
    required = set(mandatory)
    if method == "EB_R01":
        for uid in mandatory:
            required.update(_closure(uid, graph))
    mandatory_ids = tuple(uid for uid in ids if uid in required)

    def measure(selected: set[str]) -> tuple[str, int]:
        text = render(tuple(u for u in ordered if u.unit_id in selected))
        if not isinstance(text, str):
            raise ValueError("RENDERED_EVIDENCE_STRING_REQUIRED")
        tokens = count_tokens(text)
        if type(tokens) is not int or tokens < 0:
            raise ValueError("EXACT_NONNEGATIVE_TOKEN_COUNT_REQUIRED")
        return text, tokens

    full_text, full_tokens = measure(domain)
    decisions: list[dict[str, Any]] = []
    selection_order: list[str] = []
    if full_tokens <= budget:
        selected, text, tokens = set(domain), full_text, full_tokens
        decisions.append(
            {
                "phase": "FULL_FIT",
                "accepted": True,
                "reason": "FULL_EVIDENCE_FITS",
                "selected_unit_count": len(ids),
                "trial_final_render_tokens": full_tokens,
            }
        )
    else:
        selected = set(required)
        text, tokens = measure(selected)
        if tokens > budget:
            raise SelectionInfeasible(tokens, budget)
        # Python's stable sort keeps canonical source-order ties, irrespective
        # of input container order or dependency-set iteration order.
        for uid in sorted(ids, key=lambda key: -public_scores[key]):
            if uid in selected:
                continue
            bundle = _closure(uid, graph) if method == "EB_R01" else {uid}
            added = bundle - selected
            trial_text, trial_tokens = measure(selected | added)
            accepted = trial_tokens <= budget
            decisions.append(
                {
                    "seed_id": uid,
                    "public_score": public_scores[uid],
                    "added_ids": [key for key in ids if key in added],
                    "trial_final_render_tokens": trial_tokens,
                    "previous_final_render_tokens": tokens,
                    "accepted": accepted,
                    "reason": (
                        "ACCEPTED_WHOLE_UNITS"
                        if accepted
                        else "WHOLE_BUNDLE_EXCEEDS_BUDGET"
                        if method == "EB_R01"
                        else "WHOLE_UNIT_EXCEEDS_BUDGET"
                    ),
                }
            )
            if accepted:
                selected.update(added)
                selection_order.append(uid)
                text, tokens = trial_text, trial_tokens

    closed = all(graph[uid] <= selected for uid in selected)
    if method == "EB_R01" and not closed:
        raise RuntimeError("SELECTOR_INTERNAL_CLOSURE_INVARIANT")
    final_text, final_tokens = measure(selected)
    if final_text != text or final_tokens != tokens:
        raise ValueError("NONDETERMINISTIC_RENDER_OR_TOKEN_COUNTER")
    return SelectionResult(
        method,
        tuple(uid for uid in ids if uid in selected),
        text,
        tokens,
        budget,
        mandatory_ids,
        tuple(selection_order),
        tuple(decisions),
        closed,
    )
