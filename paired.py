"""Patient-level comparisons of matched question pairs."""

import math

from engine.common import need


def cluster_interval(changes, *, seed=20261102, draws=2000):
    """Descriptive paired cluster bootstrap, no method-slot pseudoreplication."""
    import random

    need(type(draws) is int and draws > 0 and type(seed) is int, "EXPLICIT_BOOTSTRAP_PLAN_REQUIRED")
    values = list(changes.values())
    need(
        values and all(type(v) in (int, float) and math.isfinite(v) for v in values),
        "FINITE_CLUSTER_CHANGE_VALUES_REQUIRED",
    )
    rng = random.Random(seed)  # Reproducible bootstrap sampling.
    n = len(values)
    boot = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return {
        "clusters": n,
        "estimate": sum(values) / n,
        "descriptive_95_percentile_interval": [
            boot[int(0.025 * draws)],
            boot[min(draws - 1, int(0.975 * draws))],
        ],
        "bootstrap_seed": seed,
        "draws": draws,
        "p_value": None,
        "independent_sample_is_not_method_or_turn_slots": True,
    }


def compare(samples, gold, whole, trimmed):
    """Contrast two runs on the same patients, returning only aggregate counts."""
    from offline_scoring import evaluate

    baseline = evaluate(samples, gold, whole)
    candidate = evaluate(samples, gold, trimmed)
    changes = {}
    rescued = harmed = 0
    left = baseline["patient_rows"]
    right = candidate["patient_rows"]
    for a, b in zip(left, right, strict=True):
        need(a["sample_id"] == b["sample_id"], "Patient order changed")
        changes[a["sample_id"]] = 100 * (b["joint_accuracy"] - a["joint_accuracy"])
        for p, q in zip(a["pairs"], b["pairs"], strict=True):
            need(p["turn_index"] == q["turn_index"], "Pair order changed")
            rescued += int(q["joint_correct"] and not p["joint_correct"])
            harmed += int(p["joint_correct"] and not q["joint_correct"])
    net = candidate["primary"]["joint_correct"] - baseline["primary"]["joint_correct"]
    need(net == rescued - harmed, "Unmatched pair transitions")
    return {
        "whole": baseline["primary"],
        "trimmed": candidate["primary"],
        "rescued": rescued,
        "harmed": harmed,
        "joint_change": net,
        "patient_mean_change_pp": cluster_interval({k: changes[k] for k in sorted(changes)}),
    }
