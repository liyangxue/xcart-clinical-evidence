"""Score one tokenized retrieval item with a preloaded encoder or reranker."""

import math
import time

from chatqa.auxiliary import R_INSTRUCTION, r_pair
from chatqa.common import digest
from runtime.assets import exception_details

AUTHORED = "AUTHORED_CPU_CONTROL"
REAL = "REAL_USER_EXECUTED_MODEL_FORWARDS"


def context(document, plan):
    notes = {note["source_id"]: note for sample in document["samples"] for note in sample["notes"]}
    units = {u["unit_id"]: u for values in plan["parent_units"].values() for u in values}
    queries = {q["item_id"]: q for q in plan["query_items"]}
    return notes, units, queries


def input_text(component, item, ctx):
    notes, units, queries = ctx
    if component == "C_QUERY":
        value = item["query_text"]
        if digest(value) != item["input_sha256"]:
            raise ValueError("QUERY_PUBLIC_INPUT_HASH_CHANGED")
        return value, None
    unit = units[item["unit_id"]]
    if item["sample_id"] != unit["sample_id"]:
        raise ValueError("AUXILIARY_SAMPLE_UNIT_MISMATCH")
    start, end = item["source_start_char"], item["source_end_char"]
    if not unit["start_char"] <= start < end <= unit["end_char"]:
        raise ValueError("AUXILIARY_EXACT_SPAN_OUTSIDE_PARENT")
    text = notes[unit["source_id"]]["text"][start:end]
    if text != unit["text"][start - unit["start_char"] : end - unit["start_char"]]:
        raise ValueError("AUXILIARY_SPAN_DIFFERS_FROM_VISIBLE_SOURCE")
    if component == "C_ARTICLE":
        if digest(["", text]) != item["input_sha256"]:
            raise ValueError("ARTICLE_EMPTY_TITLE_FULL_SPAN_HASH_CHANGED")
        return "", text
    query = queries[item["query_item_id"]]["query_text"]
    value = r_pair(query, text)
    if digest(value) != item["input_sha256"]:
        raise ValueError("R_FULL_TEMPLATE_QUERY_SPAN_HASH_CHANGED")
    return value, (query, text)


def tokenize_item(component, item, tokenizer, ctx):
    text, pair = input_text(component, item, ctx)
    if component == "C_ARTICLE":
        encoded = tokenizer(
            text,
            text_pair=pair,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=True,
        )
    elif component == "C_QUERY":
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=True,
        )
    else:
        if (
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": R_INSTRUCTION},
                    {"role": "query", "content": pair[0]},
                    {"role": "document", "content": pair[1]},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
            != text
        ):
            raise ValueError("R_OFFICIAL_TEMPLATE_CHANGED")
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_attention_mask=True,
        )
    result = {
        name: list(encoded[name])
        for name in ("input_ids", "attention_mask", "token_type_ids")
        if name in encoded
    }
    ids = result.get("input_ids")
    cap = 32768 if component == "R" else 512
    if (
        not ids
        or len(ids) != item["input_tokens"]
        or len(ids) > cap
        or digest(ids) != item["input_token_ids_sha256"]
        or result.get("attention_mask") != [1] * len(ids)
        or any(type(i) is not int or i < 0 for i in ids)
    ):
        raise ValueError("AUXILIARY_COMPLETE_TOKEN_INPUT_CHANGED_OR_EXCEEDS_CAP")
    if component == "C_ARTICLE" and tokenizer.num_special_tokens_to_add(pair=True) != 3:
        raise ValueError("ARTICLE_PAIRED_SPECIAL_TOKEN_CONTRACT_CHANGED")
    return {**item, **result}


def validate_span_coverage(plan):
    units = {u["unit_id"]: u for rows in plan["parent_units"].values() for u in rows}
    article = {row["item_id"]: row for row in plan["article_items"]}
    if len(article) != len(plan["article_items"]) or set(plan["unit_article_span_map"]) != set(
        units
    ):
        raise ValueError("ARTICLE_SPAN_ID_OR_PARENT_COVERAGE_CHANGED")
    seen = set()
    for uid, ids in plan["unit_article_span_map"].items():
        cursor = units[uid]["start_char"]
        for iid in ids:
            if iid in seen or iid not in article:
                raise ValueError("ARTICLE_SPAN_DUPLICATE_OR_MISSING")
            row = article[iid]
            if (
                row["unit_id"] != uid
                or row["source_start_char"] != cursor
                or row["source_end_char"] <= cursor
            ):
                raise ValueError("ARTICLE_SPAN_GAP_OR_OVERLAP")
            cursor = row["source_end_char"]
            seen.add(iid)
        if cursor != units[uid]["end_char"]:
            raise ValueError("ARTICLE_PARENT_TAIL_MISSING")
    if seen != set(article):
        raise ValueError("UNOWNED_ARTICLE_SPAN")
    query_usage = {}
    for row in plan["turn_query_map"]:
        query_usage.setdefault(row["sample_id"], set()).add(row["query_item_id"])
    groups = {}
    ids = set()
    for row in plan["reranker_items"]:
        if row["item_id"] in ids:
            raise ValueError("DUPLICATE_R_FORWARD_SLOT")
        ids.add(row["item_id"])
        groups.setdefault((row["sample_id"], row["query_item_id"], row["unit_id"]), []).append(row)
    expected = {
        (sid, qid, unit["unit_id"])
        for sid, queries in query_usage.items()
        for qid in queries
        for unit in plan["parent_units"][sid]
    }
    if set(groups) != expected:
        raise ValueError("R_QUERY_PARENT_CARTESIAN_COVERAGE_CHANGED")
    for (_, _, uid), rows in groups.items():
        cursor = units[uid]["start_char"]
        for row in sorted(rows, key=lambda r: r["source_start_char"]):
            if row["source_start_char"] != cursor or row["source_end_char"] <= cursor:
                raise ValueError("R_SPAN_GAP_OR_OVERLAP")
            cursor = row["source_end_char"]
        if cursor != units[uid]["end_char"]:
            raise ValueError("R_SPAN_PARENT_TAIL_MISSING")


def validate_forward(component, value):
    if component not in ("R", "C_QUERY", "C_ARTICLE") or value.get("evidence_kind") not in {
        REAL,
        AUTHORED,
    }:
        raise ValueError("Unknown retrieval component or run type")
    if value.get("failure"):
        raise ValueError("AUXILIARY_FORWARD_INFRASTRUCTURE_FAILURE")
    if value.get("component") != component or value.get("physical_generations") != 0:
        raise ValueError("AUXILIARY_FORWARD_IDENTITY_CHANGED")
    if (
        value.get("evidence_kind") == REAL
        and value.get("forward_calls") != 1
        or value.get("evidence_kind") == AUTHORED
        and value.get("forward_calls") != 0
    ):
        raise ValueError("AUXILIARY_REAL_ENTERED_OR_AUTHORED_ZERO_FORWARD_TELEMETRY_REQUIRED")
    if component != "R":
        vector = value.get("vector")
        if (
            not isinstance(vector, list)
            or len(vector) != 768
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in vector)
            or not any(v != 0 for v in vector)
        ):
            raise ValueError("FINITE_NONZERO_RAW_CLS_768_VECTOR_REQUIRED")
    else:
        if value.get("yes_token_id") != 9693 or value.get("no_token_id") != 2152:
            raise ValueError("R_SINGLE_YES_NO_IDS_CHANGED")
        if (
            any(
                type(value.get(k)) not in (int, float) or not math.isfinite(value[k])
                for k in ("score", "yes_logit", "no_logit")
            )
            or not 0 <= value["score"] <= 1
        ):
            raise ValueError("FINITE_R_TWO_LOGIT_PROBABILITY_REQUIRED")
        shift = max(value["yes_logit"], value["no_logit"])
        yes, no = math.exp(value["yes_logit"] - shift), math.exp(value["no_logit"] - shift)
        if abs(value["score"] - yes / (yes + no)) > 1e-6:
            raise ValueError("R_TWO_LOGIT_SOFTMAX_CHANGED")
    if (
        type(value.get("elapsed_seconds")) not in (int, float)
        or not math.isfinite(value["elapsed_seconds"])
        or value["elapsed_seconds"] < 0
    ):
        raise ValueError("FORWARD_ELAPSED_TIME_REQUIRED")
    return value


class RetrievalForward:
    def __init__(self, component, model):
        import torch

        if component not in ("C_QUERY", "C_ARTICLE", "R"):
            raise ValueError("Unknown retrieval component")
        self.component = component
        self.model = model.eval()
        self.torch = torch

    def __call__(self, row):
        torch = self.torch
        began = time.perf_counter()
        entered = False
        failure = None
        value = {}
        try:
            inputs = {
                key: torch.tensor([row[key]], dtype=torch.long, device="cuda:0")
                for key in ("input_ids", "attention_mask", "token_type_ids")
                if key in row
            }
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                if self.component == "R":
                    entered = True
                    output = self.model(
                        **inputs, return_dict=True, use_cache=False, logits_to_keep=1
                    )
                    if list(output.logits.shape[:2]) != [1, 1] or output.logits.shape[-1] <= 9693:
                        raise ValueError("R_LAST_POSITION_LOGIT_SHAPE_CHANGED")
                    logits = output.logits[0, -1, [2152, 9693]].float()
                    value = {
                        "score": torch.softmax(logits, dim=-1)[1].item(),
                        "no_logit": logits[0].item(),
                        "yes_logit": logits[1].item(),
                        "yes_token_id": 9693,
                        "no_token_id": 2152,
                    }
                else:
                    entered = True
                    output = self.model(**inputs, return_dict=True)
                    if list(output.last_hidden_state.shape) != [1, len(row["input_ids"]), 768]:
                        raise ValueError("C_LAST_HIDDEN_STATE_CLS_SHAPE_CHANGED")
                    value = {"vector": output.last_hidden_state[0, 0].float().cpu().tolist()}
            torch.cuda.synchronize()
        except Exception as exc:
            failure = exception_details(exc)
        return validate_forward(
            self.component,
            {
                **value,
                "evidence_kind": REAL,
                "component": self.component,
                "elapsed_seconds": time.perf_counter() - began,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "physical_generations": 0,
                "forward_calls": int(entered),
                "forward_entry_state": "ENTERED" if entered else "NOT_ENTERED",
                "failure": failure,
            },
        )
