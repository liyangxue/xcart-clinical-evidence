"""Keep evidence, complete input, joint context and batch costs distinct.

The caller supplies an already verified tokenizer. This module never opens model
assets, invokes a forward, downloads anything, or estimates input from evidence.
"""

import hashlib
import json
from dataclasses import asdict, dataclass


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class RequestLimits:
    input_cap: int
    output_reserve: int
    context_cap: int

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in asdict(self).values()):
            raise ValueError("POSITIVE_INTEGER_REQUEST_LIMITS_REQUIRED")
        if self.output_reserve >= self.context_cap:
            raise ValueError("OUTPUT_RESERVE_MUST_LEAVE_INPUT_SPACE")


@dataclass(frozen=True)
class RequestMeasurement:
    evidence_reference_tokens: int
    complete_input_tokens: int
    output_reserve: int
    reserved_context_tokens: int
    messages_sha256: str
    model_profile_sha256: str
    selected_text_sha256: str


def measure_request(
    *,
    messages,
    record_text,
    reference_tokenizer,
    model_tokenizer,
    model_profile,
    limits,
    evidence_cap=None,
):
    """Actual complete chat measured once immediately before a future call.

    ``evidence_cap=None`` means a natural-cost full-context condition. It does
    not waive full-chat or combined-context limits. History is part of messages.
    """
    if (
        not isinstance(record_text, str)
        or not isinstance(messages, list)
        or not messages
        or not isinstance(limits, RequestLimits)
    ):
        raise ValueError("COMPLETE_MESSAGES_AND_FINAL_RECORD_REQUIRED")
    if any(
        not isinstance(row, dict)
        or set(row) != {"role", "content"}
        or row["role"] not in {"system", "user", "assistant"}
        or not isinstance(row["content"], str)
        for row in messages
    ):
        raise ValueError("NATIVE_TEXT_CHAT_MESSAGES_REQUIRED")
    if not record_text or not any(
        record_text in row["content"] for row in messages if row["role"] == "user"
    ):
        raise ValueError("MEASURED_RECORD_MUST_APPEAR_IN_ACTUAL_USER_INPUT")
    if model_profile.get("adapter") is not None:
        raise ValueError("FROZEN_UNADAPTED_BASE_PROFILE_REQUIRED")
    evidence = len(reference_tokenizer.encode(record_text, add_special_tokens=False))
    if evidence_cap is not None:
        if type(evidence_cap) is not int or evidence_cap <= 0:
            raise ValueError("POSITIVE_FINAL_EVIDENCE_CAP_REQUIRED")
        if evidence > evidence_cap:
            raise ValueError("FINAL_RENDERED_EVIDENCE_CAP_EXCEEDED")
    tokens = model_tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        **model_profile.get("chat_template_kwargs", {}),
    )
    if not isinstance(tokens, list) or not tokens or any(type(t) is not int for t in tokens):
        raise ValueError("REAL_COMPLETE_CHAT_TOKEN_ID_LIST_REQUIRED")
    actual = len(tokens)
    if actual > limits.input_cap:
        raise ValueError("ACTUAL_COMPLETE_INPUT_CAP_EXCEEDED")
    if actual + limits.output_reserve > limits.context_cap:
        raise ValueError("ACTUAL_INPUT_PLUS_OUTPUT_RESERVE_EXCEEDS_CONTEXT")
    return RequestMeasurement(
        evidence,
        actual,
        limits.output_reserve,
        actual + limits.output_reserve,
        digest(messages),
        digest(model_profile),
        hashlib.sha256(record_text.encode()).hexdigest(),
    )


def aggregate_costs(receipts):
    """Descriptive aggregation only, never permission to reissue a missing call.

    Failed calls with a partial output report a lower bound. Missing input/output
    costs are counted as unknown instead of silently contributing zero.
    """
    seen = set()
    out = dict(
        physical_calls=0,
        physical_calls_unknown=0,
        debited_permits=0,
        input_tokens_known=0,
        output_tokens_known=0,
        input_unknown_calls=0,
        output_unknown_calls=0,
        output_lower_bound_calls=0,
        resource_forwards=0,
        auxiliary_forwards=0,
    )
    by_category = {
        name: dict(
            permits=0,
            confirmed_executions=0,
            execution_unknown=0,
            input_tokens_known=0,
            output_tokens_known=0,
            input_unknown_permits=0,
            output_unknown_permits=0,
            output_lower_bound_permits=0,
        )
        for name in ("FINAL_GENERATION", "RESOURCE_GATE", "AUXILIARY_FORWARD")
    }
    for row in receipts:
        key = row["permit_id"]
        if key in seen:
            raise ValueError("DUPLICATE_PERMIT_COST_RECEIPT")
        seen.add(key)
        category = row["category"]
        if category not in {"FINAL_GENERATION", "RESOURCE_GATE", "AUXILIARY_FORWARD"}:
            raise ValueError("EXPLICIT_MODEL_WORK_CATEGORY_REQUIRED")
        bucket = by_category[category]
        bucket["permits"] += 1
        out["debited_permits"] += 1
        state = row.get("state", "IN_FLIGHT_UNKNOWN")
        if state not in {"COMPLETED", "FAILED", "RAW_DURABLE", "IN_FLIGHT_UNKNOWN"}:
            raise ValueError("EXPLICIT_DEBITED_EXECUTION_STATE_REQUIRED")
        if state == "IN_FLIGHT_UNKNOWN":
            bucket["execution_unknown"] += 1
            if category == "FINAL_GENERATION":
                out["physical_calls_unknown"] += 1
        else:
            bucket["confirmed_executions"] += 1
        if category == "RESOURCE_GATE" and state != "IN_FLIGHT_UNKNOWN":
            out["resource_forwards"] += 1
        elif category == "AUXILIARY_FORWARD" and state != "IN_FLIGHT_UNKNOWN":
            out["auxiliary_forwards"] += 1
        elif category == "FINAL_GENERATION" and state != "IN_FLIGHT_UNKNOWN":
            out["physical_calls"] += 1
        for field, target in (("input_tokens", "input"), ("output_tokens", "output")):
            value = row.get(field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("NONNEGATIVE_OR_UNKNOWN_TOKEN_COST_REQUIRED")
            if value is None or state == "IN_FLIGHT_UNKNOWN":
                out[target + "_unknown_calls"] += 1
                bucket[target + "_unknown_permits"] += 1
            else:
                out[target + "_tokens_known"] += value
                bucket[target + "_tokens_known"] += value
        if row.get("output_cost_status") == "LOWER_BOUND" and state != "IN_FLIGHT_UNKNOWN":
            out["output_lower_bound_calls"] += 1
            bucket["output_lower_bound_permits"] += 1
    out["token_total_scope"] = "ALL_MODEL_WORK_NOT_FORMAL_GENERATIONS_ONLY"
    out["by_category"] = by_category
    out["permission_to_reissue"] = False
    return out
