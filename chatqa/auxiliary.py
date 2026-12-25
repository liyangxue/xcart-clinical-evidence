"""Plan MedCPT and reranker inputs with explicit character and token bounds."""

import hashlib
from collections import defaultdict
from pathlib import Path

from .views import build_units, digest, reject_gold, retrieval_query, rules

PINS = {
    "C_QUERY": ("ncbi/MedCPT-Query-Encoder", "d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc"),
    "C_ARTICLE": ("ncbi/MedCPT-Article-Encoder", "d05a736da4bb84ee4057b7f7999485be6ed85465"),
    "R_RERANKER": ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473"),
}
R_INSTRUCTION = (
    "Given a clinical question about discharge summaries, retrieve original note sections "
    "that may provide evidence needed to answer the question, including relevant context "
    "and conflicting information."
)
R_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".'
)
R_PREFIX = "<|im_start|>system\n" + R_SYSTEM + "<|im_end|>\n<|im_start|>user\n"
R_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def r_pair(query, text):
    return (
        R_PREFIX
        + "<Instruct>: "
        + R_INSTRUCTION
        + "\n<Query>: "
        + query
        + "\n<Document>: "
        + text
        + R_SUFFIX
    )


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(tokenizer, text, *, pair=False):
    result = (
        tokenizer(
            "",
            text,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_offsets_mapping=True,
        )
        if pair
        else tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_offsets_mapping=True,
        )
    )
    ids = list(result["input_ids"])
    return {
        "input_tokens": len(ids),
        "input_token_ids_sha256": digest(ids),
        "offset_mapping": [list(pair) for pair in result["offset_mapping"]],
        "sequence_ids": result.sequence_ids(),
    }


def article_spans(text, tokenizer, limit=512):
    """Exact contiguous character coverage; each empty-title pair fully reencoded."""
    if not text or tokenizer.num_special_tokens_to_add(pair=True) != 3:
        raise ValueError("NONEMPTY_TEXT_AND_PINNED_PAIR_SPECIALS_REQUIRED")
    full = encoded(tokenizer, text, pair=True)
    if full["input_tokens"] <= limit:
        return [{"start_char": 0, "end_char": len(text), "text": text, **full}]
    ends = sorted(
        {
            end
            for (start, end), seq in zip(full["offset_mapping"], full["sequence_ids"], strict=True)
            if seq == 1 and 0 <= start < end <= len(text)
        }
    )
    cursor, rows = 0, []
    while cursor < len(text):
        remaining = [end for end in ends if end > cursor]
        candidates = (
            ([len(text)] + list(reversed(remaining)))
            if len(remaining) <= limit - 3
            else list(reversed(remaining[: limit - 3]))
        )
        selected = None
        for end in dict.fromkeys(candidates):
            if end <= cursor:
                continue
            tokens = encoded(tokenizer, text[cursor:end], pair=True)
            if tokens["input_tokens"] <= limit:
                selected = {
                    "start_char": cursor,
                    "end_char": end,
                    "text": text[cursor:end],
                    **tokens,
                }
                break
        if selected is None:
            raise ValueError("NO_LEGAL_FULL_TEXT_ARTICLE_SPAN")
        rows.append(selected)
        cursor = selected["end_char"]
    if "".join(row["text"] for row in rows) != text:
        raise ValueError("ARTICLE_SPANS_DO_NOT_RECONSTRUCT_PARENT")
    return rows


def r_spans(query, text, tokenizer, limit):
    """Usually one complete section; split only by exact source offsets if needed."""

    def encode(value):
        ids = list(tokenizer.encode(value, add_special_tokens=False))
        return {"input_tokens": len(ids), "input_token_ids_sha256": digest(ids)}

    full = encode(r_pair(query, text))
    if full["input_tokens"] <= limit:
        return [{"start_char": 0, "end_char": len(text), **full}]
    # Greedy exact boundaries from the actual document tokenizer, with complete
    # query/prefix/suffix reencoding for every proposed span; no truncation flag.
    tokens = tokenizer(
        text, add_special_tokens=False, truncation=False, return_offsets_mapping=True
    )
    ends = sorted({end for start, end in tokens["offset_mapping"] if 0 <= start < end <= len(text)})
    empty = encode(r_pair(query, ""))["input_tokens"]
    if empty >= limit:
        raise ValueError("R_QUERY_PREFIX_ALONE_EXCEEDS_CAPACITY")
    content_budget = max(1, limit - empty - 8)
    rows, cursor = [], 0
    while cursor < len(text):
        remaining = [end for end in ends if end > cursor]
        candidates = (
            ([len(text)] + list(reversed(remaining)))
            if len(remaining) <= content_budget
            else list(reversed(remaining[:content_budget]))
        )
        selected = None
        for end in dict.fromkeys(candidates):
            actual = encode(r_pair(query, text[cursor:end]))
            if end > cursor and actual["input_tokens"] <= limit:
                selected = {"start_char": cursor, "end_char": end, **actual}
                break
        if selected is None:
            raise ValueError("NO_LEGAL_R_EXACT_SPAN")
        rows.append(selected)
        cursor = selected["end_char"]
    if cursor != len(text):
        raise ValueError("R_SPAN_TAIL_MISSING")
    return rows


def yes_no_ids(tokenizer):
    result = {}
    for text in ("yes", "no"):
        tid = tokenizer.convert_tokens_to_ids(text)
        if (
            not isinstance(tid, int)
            or tid in tokenizer.all_special_ids
            or tid == tokenizer.unk_token_id
            or tokenizer.encode(text, add_special_tokens=False) != [tid]
            or tokenizer.decode(
                [tid], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            != text
        ):
            raise ValueError("R_YES_NO_MUST_BE_DISTINCT_SINGLE_NORMAL_TOKENS")
        result[text] = tid
    if result["yes"] == result["no"]:
        raise ValueError("R_YES_NO_COLLISION")
    return result


def BM25_for_units(units):
    from .lexical import BM25

    return BM25({row["unit_id"]: row["text"] for row in units})


def build_auxiliary_plan(document, tokenizers):
    """Plans all shared forwards; invokes tokenizers only, never forward/generate."""
    reject_gold(document)
    from .adapter import validate_sample

    seen = set()
    patients = set()
    for sample in document["samples"]:
        validate_sample(sample)
        ids = {n["source_id"] for n in sample["notes"]}
        if sample["sample_id"] in patients or seen & ids:
            raise ValueError("Use unique sample and source identifiers across the corpus")
        patients.add(sample["sample_id"])
        seen.update(ids)
    config = rules()
    query_items, article_items, r_items, turn_query_map, unit_span_map = {}, [], [], [], {}
    query_usage = defaultdict(set)
    all_units = {}
    lexical = {}
    source_coverage = []
    r_template_equal = True
    for sample in document["samples"]:
        units = build_units(sample)
        all_units[sample["sample_id"]] = units
        bm25 = BM25_for_units(units)
        for unit in units:
            spans = article_spans(
                unit["text"], tokenizers["C_ARTICLE"], config["article_max_tokens"]
            )
            unit_span_map[unit["unit_id"]] = []
            cursor = 0
            for index, span in enumerate(spans):
                if span["start_char"] != cursor or span["end_char"] <= cursor:
                    raise ValueError("ARTICLE_SPAN_GAP_OR_OVERLAP")
                cursor = span["end_char"]
                iid = unit["unit_id"] + "::A" + format(index, "04d")
                article_items.append(
                    {
                        "item_id": iid,
                        "unit_id": unit["unit_id"],
                        "sample_id": sample["sample_id"],
                        "source_start_char": unit["start_char"] + span["start_char"],
                        "source_end_char": unit["start_char"] + span["end_char"],
                        "input_sha256": digest(["", span["text"]]),
                        "input_tokens": span["input_tokens"],
                        "input_token_ids_sha256": span["input_token_ids_sha256"],
                    }
                )
                unit_span_map[unit["unit_id"]].append(iid)
            if cursor != len(unit["text"]):
                raise ValueError("ARTICLE_PARENT_TAIL_MISSING")
            source_coverage.append(
                {"unit_id": unit["unit_id"], "full_character_roundtrip": True, "spans": len(spans)}
            )
        for index, turn in enumerate(sample["turns"]):
            text = retrieval_query(sample, index)
            qid = "Q-" + hashlib.sha256(text.encode()).hexdigest()
            if qid not in query_items:
                tokens = encoded(tokenizers["C_QUERY"], text)
                if tokens["input_tokens"] > config["aux_query_max_tokens"]:
                    raise ValueError("C_COMPLETE_QUERY_EXCEEDS_512_NO_TRUNCATION")
                query_items[qid] = {
                    "item_id": qid,
                    "query_text": text,
                    "input_sha256": digest(text),
                    "input_tokens": tokens["input_tokens"],
                    "input_token_ids_sha256": tokens["input_token_ids_sha256"],
                }
            query_usage[sample["sample_id"]].add(qid)
            turn_query_map.append(
                {"sample_id": sample["sample_id"], "turn_id": turn["turn_id"], "query_item_id": qid}
            )
            lexical[sample["sample_id"] + "::" + turn["turn_id"]] = bm25.rank(text)
    # Query encodings are shared for identical answer-free strings. Article
    # spans are encoded once per named source span. R scores once per distinct
    # sample/query/unit/span request, shared across the two final models.
    for sample in document["samples"]:
        for qid in sorted(query_usage[sample["sample_id"]]):
            query = query_items[qid]["query_text"]
            for unit in all_units[sample["sample_id"]]:
                spans = r_spans(
                    query,
                    unit["text"],
                    tokenizers["R_RERANKER"],
                    config["reranker_max_input_tokens"],
                )
                for index, span in enumerate(spans):
                    text = unit["text"][span["start_char"] : span["end_char"]]
                    rendered = r_pair(query, text)
                    template = tokenizers["R_RERANKER"].apply_chat_template(
                        [
                            {"role": "system", "content": R_INSTRUCTION},
                            {"role": "query", "content": query},
                            {"role": "document", "content": text},
                        ],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    r_template_equal = r_template_equal and template == rendered
                    r_items.append(
                        {
                            "item_id": sample["sample_id"]
                            + "::"
                            + qid
                            + "::"
                            + unit["unit_id"]
                            + "::R"
                            + format(index, "04d"),
                            "sample_id": sample["sample_id"],
                            "query_item_id": qid,
                            "unit_id": unit["unit_id"],
                            "source_start_char": unit["start_char"] + span["start_char"],
                            "source_end_char": unit["start_char"] + span["end_char"],
                            "input_sha256": digest(rendered),
                            "input_tokens": span["input_tokens"],
                            "input_token_ids_sha256": span["input_token_ids_sha256"],
                        }
                    )
    if not r_template_equal:
        raise ValueError("R_OFFICIAL_CHAT_TEMPLATE_DISAGREES_WITH_PINNED_FORMAT")
    return {
        "version": "chatqa_shared_auxiliary_forward_plan_v1",
        "source_document_sha256": digest(document),
        "model_pins": {k: {"repository": v[0], "revision": v[1]} for k, v in PINS.items()},
        "query_items": list(query_items.values()),
        "article_items": article_items,
        "reranker_items": r_items,
        "turn_query_map": turn_query_map,
        "unit_article_span_map": unit_span_map,
        "lexical_rankings": lexical,
        "parent_units": all_units,
        "article_roundtrip_coverage": source_coverage,
        "R_yes_no_token_ids": yes_no_ids(tokenizers["R_RERANKER"]),
        "R_official_template_equal": r_template_equal,
        "R_instruction": R_INSTRUCTION,
        "R_prefix": R_PREFIX,
        "R_suffix": R_SUFFIX,
        "forward_caps": {
            "C_QUERY": len(query_items),
            "C_ARTICLE": len(article_items),
            "R": len(r_items),
        },
        "data_input_tokens": {
            "C_QUERY": sum(i["input_tokens"] for i in query_items.values()),
            "C_ARTICLE": sum(i["input_tokens"] for i in article_items),
            "R": sum(i["input_tokens"] for i in r_items),
        },
        "input_token_max": {
            "C_QUERY": max((i["input_tokens"] for i in query_items.values()), default=0),
            "C_ARTICLE": max((i["input_tokens"] for i in article_items), default=0),
            "R": max((i["input_tokens"] for i in r_items), default=0),
        },
        "microbatch": 1,
        "output_tokens": 0,
        "truncation": False,
        "model_loads_executed": 0,
        "forwards_executed": 0,
        "generations_executed": 0,
        "resource_gate_forward_cap_separate": 3,
        "resource_gate_forwards_executed": 0,
        "status": "CPU_TOKENIZER_PREPARED_REAL_SCORES_NOT_RUN",
        "production_C_R_views": "NOT_MATERIALIZED",
    }
