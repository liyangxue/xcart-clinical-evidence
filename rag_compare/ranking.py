"""Rank-based fusion with explicit complete candidate domains."""

import math


def complete_ranking(scores, order):
    if len(order) != len(set(order)) or set(scores) != set(order):
        raise ValueError("EXACT_COMPLETE_SCORE_DOMAIN_REQUIRED")
    if any(type(s) not in (int, float) or not math.isfinite(s) for s in scores.values()):
        raise ValueError("FINITE_NUMERIC_SCORES_REQUIRED")
    positions = {key: i for i, key in enumerate(order)}
    return sorted(order, key=lambda key: (-scores[key], positions[key]))


def fuse(rankings, order, k=60):
    rankings = list(rankings)
    if not rankings or type(k) is not int or k <= 0:
        raise ValueError("NONEMPTY_RANKINGS_AND_POSITIVE_RRF_K_REQUIRED")
    scores = dict.fromkeys(order, 0.0)
    if len(order) != len(scores):
        raise ValueError("UNIQUE_PUBLIC_UNIT_DOMAIN_REQUIRED")
    for ranking in rankings:
        if len(ranking) != len(order) or set(ranking) != set(order):
            raise ValueError("COMPLETE_RANKING_NOT_SOURCE_ORDER_SELECTION_REQUIRED")
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (k + rank)
    return scores


def method_scores(*, lexical, dense, multigranularity, reranker, order):
    ranks = {
        name: complete_ranking(values, order)
        for name, values in [
            ("L", lexical),
            ("DENSE", dense),
            ("M", multigranularity),
            ("R", reranker),
        ]
    }
    hybrid = fuse([ranks["L"], ranks["DENSE"]], order)
    ranks["C"] = complete_ranking(hybrid, order)
    eb = fuse([ranks[name] for name in ("L", "C", "M", "R")], order)
    return {
        "L": dict(lexical),
        "I": dict(lexical),
        "DENSE": dict(dense),
        "MMR": dict(dense),
        "C": hybrid,
        "M": dict(multigranularity),
        "R": dict(reranker),
        "EB": eb,
        "SAME_POOL_NO_CLOSURE": dict(eb),
        "EB_FULL": dict(eb),
        "D": dict(lexical),
    }
