"""Reciprocal rank fusion and section offsets."""

import math
from dataclasses import dataclass
from numbers import Real

RRF_K = 60


def rrf(order, left, right):
    """Equal-weight canonical RRF of two full rankings, stable source-order ties."""
    order = tuple(order)
    if not order or len(order) != len(set(order)):
        raise ValueError("NONEMPTY_UNIQUE_PUBLIC_UNIT_ORDER_REQUIRED")
    if set(left) != set(order) or set(right) != set(order):
        raise ValueError("TWO_COMPLETE_SCORE_DOMAINS_REQUIRED")
    for scores in (left, right):
        if any(
            isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            for value in scores.values()
        ):
            raise ValueError("FINITE_REAL_SCORES_REQUIRED")
    positions = {key: index for index, key in enumerate(order)}

    def ranks(scores):
        return {
            key: rank
            for rank, key in enumerate(
                sorted(order, key=lambda key: (-scores[key], positions[key])), start=1
            )
        }

    a, b = ranks(left), ranks(right)
    return {key: 1 / (RRF_K + a[key]) + 1 / (RRF_K + b[key]) for key in order}


@dataclass(frozen=True)
class Excerpt:
    source_id: str
    parent_id: str
    parent_start: int
    parent_end: int
    start: int
    end: int
    text: str
    status: str
