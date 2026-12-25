"""CPU-only reuse of frozen embedding and score outputs.

No model/tokenizer import, inference, download or historical-result rewrite is
performed here. Dot products deliberately retain left-to-right binary64
accumulation so existing Python 3.11 scores remain exactly reproducible.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

DIMENSION = 768
MEDCPT_PINS = {
    "C_QUERY": {
        "model_id": "ncbi/MedCPT-Query-Encoder",
        "revision": "d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc",
    },
    "C_ARTICLE": {
        "model_id": "ncbi/MedCPT-Article-Encoder",
        "revision": "d05a736da4bb84ee4057b7f7999485be6ed85465",
    },
}
R_PIN = {
    "model_id": "Qwen/Qwen3-Reranker-0.6B",
    "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
}


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def read_bound_json(path, expected_sha256=None):
    """Read and hash once, rejecting duplicate keys and nonfinite JSON values."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("REGULAR_ASSET_JSON_REQUIRED")
    blob = path.read_bytes()
    actual = hashlib.sha256(blob).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError("ASSET_FILE_IDENTITY_MISMATCH")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    result = json.loads(
        blob,
        object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")),
    )
    return result, {"path": str(path), "sha256": actual, "bytes": len(blob)}


def finite_vector(value, dimension=None):
    if (
        not isinstance(value, (list, tuple))
        or not value
        or (dimension is not None and len(value) != dimension)
    ):
        raise ValueError("NONEMPTY_MATCHED_DIMENSION_REQUIRED")
    if any(
        isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
        for x in value
    ):
        raise ValueError("FINITE_NUMERIC_VECTOR_REQUIRED")
    vector = tuple(float(x) for x in value)
    if not any(x != 0 for x in vector):
        raise ValueError("NONZERO_VECTOR_REQUIRED")
    return vector


def ordered_dot(left, right):
    if len(left) != len(right) or not left:
        raise ValueError("MATCHED_VECTOR_DIMENSIONS_REQUIRED")
    total = 0.0
    for a, b in zip(left, right, strict=True):
        total += a * b
    if not math.isfinite(total):
        raise ValueError("FINITE_DOT_PRODUCT_REQUIRED")
    return total


def normalize(vector):
    vector = finite_vector(vector)
    # hypot avoids squaring overflow. The data qualification still fixes 768D.
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("FINITE_NONZERO_VECTOR_NORM_REQUIRED")
    return tuple(x / norm for x in vector)


def parent_representation(spans):
    """MMR: normalize(mean(normalize(each full original span embedding)))."""
    spans = list(spans)
    if not spans:
        raise ValueError("PARENT_REQUIRES_AT_LEAST_ONE_SPAN")
    size = len(spans[0])
    values = [0.0] * size
    for span in spans:
        checked = finite_vector(span, size)
        for i, value in enumerate(normalize(checked)):
            values[i] += value / len(spans)
    return normalize(values)


def cosine(left, right):
    left, right = normalize(left), normalize(right)
    return max(-1.0, min(1.0, ordered_dot(left, right)))


def dense_parent_scores(query, parent_spans):
    """Pure dense relevance = max original query-dot-span per parent."""
    query = finite_vector(query)
    if not parent_spans:
        raise ValueError("NONEMPTY_PARENT_DOMAIN_REQUIRED")
    scores = {}
    for parent, spans in parent_spans.items():
        if not isinstance(parent, str) or not parent:
            raise ValueError("NAMED_PARENT_REQUIRED")
        spans = list(spans)
        if not spans:
            raise ValueError("PARENT_REQUIRES_AT_LEAST_ONE_SPAN")
        scores[parent] = max(ordered_dot(query, finite_vector(span, len(query))) for span in spans)
    return scores


def ranked_relevance(scores):
    """Tie-aware percentile of dense relevance for the declared MMR variant.

    Relevance and cosine redundancy have comparable fixed numeric ranges.
    Tied scores receive their average ordinal rank. A singleton receives 1;
    an all-tied domain of size >1 receives .5.
    This is an explicit MMR adaptation, not an exact original-paper replica.
    """
    if not scores or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        for v in scores.values()
    ):
        raise ValueError("FINITE_NONEMPTY_SCORE_DOMAIN_REQUIRED")
    if len(scores) == 1:
        return {key: 1.0 for key in scores}
    ordered = sorted(scores.values(), reverse=True)
    ranks = {}
    for value in set(ordered):
        positions = [i + 1 for i, candidate in enumerate(ordered) if candidate == value]
        mean_rank = (positions[0] + positions[-1]) / 2
        ranks[value] = 1 - (mean_rank - 1) / (len(scores) - 1)
    return {key: ranks[value] for key, value in scores.items()}


def require_pins(pins):
    if not isinstance(pins, dict) or any(
        _pin_identity(pins.get(k)) != (v["model_id"], v["revision"]) for k, v in MEDCPT_PINS.items()
    ):
        raise ValueError("FIXED_MEDCPT_PINS_REQUIRED")


def _pin_identity(pin):
    """Two exact historical schemas, no fuzzy model-name or revision aliases."""
    if not isinstance(pin, dict):
        return None
    if set(pin) == {"model_id", "revision"}:
        return pin["model_id"], pin["revision"]
    if set(pin) == {"repository", "revision"}:
        return pin["repository"], pin["revision"]
    return None


def require_r_pin(pins):
    if not isinstance(pins, dict):
        raise ValueError("FIXED_RERANKER_PIN_REQUIRED")
    names = set(pins) & {"R", "R_RERANKER"}
    if len(names) != 1 or _pin_identity(pins[next(iter(names))]) != (
        R_PIN["model_id"],
        R_PIN["revision"],
    ):
        raise ValueError("FIXED_RERANKER_PIN_REQUIRED")


def _unique_items(rows):
    values = {}
    for row in rows:
        key = row.get("item_id")
        if not isinstance(key, str) or not key or key in values:
            raise ValueError("UNIQUE_NAMED_ASSET_ITEMS_REQUIRED")
        values[key] = row
    return values


def validate_chatqa_receipt(plan, receipt, kind, *, dimension=DIMENSION):
    """Validate full ID/input binding, pins and values; return reusable values."""
    if kind not in ("C", "R"):
        raise ValueError("C_OR_R_REQUIRED")
    require_pins(plan.get("model_pins"))
    if kind == "R":
        require_r_pin(plan["model_pins"])
    if (
        receipt.get("kind") != kind
        or receipt.get("status") != "COMPLETE"
        or receipt.get("evidence_kind") != "REAL_USER_EXECUTED_MODEL_FORWARDS"
        or receipt.get("plan_sha256") != digest(plan)
        or receipt.get("model_pins") != plan.get("model_pins")
        or receipt.get("automatic_retries") != 0
        or receipt.get("physical_generations") != 0
        or receipt.get("truncation") is not False
    ):
        raise ValueError("FROZEN_COMPLETE_RECEIPT_BINDING_REQUIRED")
    expected = _unique_items(
        plan["query_items"] + plan["article_items"] if kind == "C" else plan["reranker_items"]
    )
    rows = _unique_items(receipt.get("embeddings" if kind == "C" else "scores", []))
    if set(rows) != set(expected) or receipt.get("model_forward_calls") != len(expected):
        raise ValueError("EXACT_ASSET_COVERAGE_REQUIRED")
    result = {}
    for key, row in rows.items():
        if row.get("input_sha256") != expected[key]["input_sha256"]:
            raise ValueError("ASSET_INPUT_IDENTITY_MISMATCH")
        if kind == "C":
            result[key] = finite_vector(row.get("embedding"), dimension)
        else:
            score = row.get("score")
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("FINITE_YES_PROBABILITY_REQUIRED")
            result[key] = float(score)
    return result


def chatqa_parent_vectors(plan, values, sample_id):
    """Return named parents in public source order; never use it as score rank."""
    result = {}
    for row in plan["parent_units"][sample_id]:
        uid = row["unit_id"]
        span_ids = plan["unit_article_span_map"][uid]
        if not span_ids or len(span_ids) != len(set(span_ids)):
            raise ValueError("UNIQUE_NONEMPTY_PARENT_SPANS_REQUIRED")
        try:
            result[uid] = [values[key] for key in span_ids]
        except KeyError as exc:
            raise ValueError("MISSING_PARENT_SPAN_VECTOR") from exc
    return result


def build_ranking_inputs(plan, c_values, r_values, sample_id, turn_id):
    """One public ChatQA turn: dense scores, MMR vectors and R parent scores.

    Caller validates receipts once with validate_chatqa_receipt, then reuses the
    returned value maps. No source-order list is treated as relevance rank.
    """
    matches = [
        row
        for row in plan["turn_query_map"]
        if row["sample_id"] == sample_id and row["turn_id"] == turn_id
    ]
    if len(matches) != 1:
        raise ValueError("ONE_PUBLIC_TURN_QUERY_BINDING_REQUIRED")
    qid = matches[0]["query_item_id"]
    spans = chatqa_parent_vectors(plan, c_values, sample_id)
    dense = dense_parent_scores(c_values[qid], spans)
    rerank = {}
    for row in plan["reranker_items"]:
        if row["sample_id"] == sample_id and row["query_item_id"] == qid:
            uid = row["unit_id"]
            value = r_values[row["item_id"]]
            rerank[uid] = max(rerank.get(uid, -math.inf), value)
    if set(rerank) != set(spans):
        raise ValueError("RERANK_PARENT_COVERAGE_REQUIRED")
    return {
        "sample_id": sample_id,
        "turn_id": turn_id,
        "query_item_id": qid,
        "dense_scores": dense,
        "mmr_relevance": ranked_relevance(dense),
        "parent_vectors": {uid: parent_representation(values) for uid, values in spans.items()},
        "rerank_scores": rerank,
    }
