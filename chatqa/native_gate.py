"""Finite native-MCQ tokenizer/LMFE gate. No model factory or forward exists here."""

import logging
import time
from contextlib import contextmanager

from .common import digest

LEGAL = ("A", "B", "C", "D", "E")
NEGATIVE = ("", "F", "a", "AA", " A", "A\n", '{"answer":"A"}', "A: explanation")


@contextmanager
def reject_lmfe_fallback():
    events = []

    class Capture(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.ERROR:
                events.append(record.levelname)

    logger = logging.getLogger("lmformatenforcer")
    handler = Capture()
    logger.addHandler(handler)
    try:
        yield events
        if events:
            raise ValueError("LMFE_ERROR_OR_FALLBACK_FORBIDDEN")
    finally:
        logger.removeHandler(handler)


def vocabulary_for(tokenizer):
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data,
    )

    return build_token_enforcer_tokenizer_data(tokenizer)


def prefix_for(vocabulary, primary_eos, official_eos):
    from lmformatenforcer import RegexParser
    from lmformatenforcer.integrations.transformers import (
        build_transformers_prefix_allowed_tokens_fn,
    )

    if primary_eos not in official_eos or len(official_eos) != len(set(official_eos)):
        raise ValueError("COMPLETE_OFFICIAL_EOS_REQUIRED")
    underlying = build_transformers_prefix_allowed_tokens_fn(vocabulary, RegexParser("[ABCDE]"))

    def callback(batch_id, input_ids):
        begin_cpu, begin_wall = time.process_time(), time.perf_counter()
        result = set(underlying(batch_id, input_ids))
        complete = primary_eos in result
        result.difference_update(official_eos)
        if complete:
            result.update(official_eos)
        if time.process_time() - begin_cpu > 0.5 or time.perf_counter() - begin_wall > 2:
            raise ValueError("FINITE_MCQ_CALLBACK_CPU_OR_WALL_BUDGET_EXCEEDED")
        if not result:
            raise ValueError("EMPTY_MCQ_ALLOWED_TOKEN_SET")
        return sorted(result)

    return callback


def check_chat(tokenizer, vocabulary, input_ids, official_eos):
    """Actual complete prompt then all five legal choices and fixed negatives."""
    import torch
    from lmformatenforcer import RegexParser

    started = time.perf_counter()
    callback = prefix_for(vocabulary, tokenizer.eos_token_id, official_eos)

    def tensor(ids):
        return torch.tensor(ids, dtype=torch.long)

    checks = []
    with reject_lmfe_fallback():
        beginning = callback(0, tensor(input_ids))
        if set(beginning) & set(official_eos):
            raise ValueError("EOS_FORBIDDEN_BEFORE_CHOICE")
        legal_root = set()
        for text in LEGAL:
            suffix = list(tokenizer.encode(text, add_special_tokens=False))
            if not suffix:
                raise ValueError("NONEMPTY_LEGAL_CHOICE_TOKENS_REQUIRED")
            ids = list(input_ids)
            for token in suffix:
                if token not in callback(0, tensor(ids)):
                    raise ValueError("LEGAL_MCQ_TOKEN_PREFIX_REJECTED")
                ids.append(token)
            final = callback(0, tensor(ids))
            if set(final) != set(official_eos):
                raise ValueError("COMPLETE_CHOICE_MUST_ALLOW_ONLY_ALL_OFFICIAL_EOS")
            if len(suffix) + 1 > 16:
                raise ValueError("SEALED_NEW_NATIVE_OUTPUT_CAP_EXCEEDED")
            legal_root.add(suffix[0])
            checks.append(
                {
                    "text": text,
                    "expected": True,
                    "accepted": True,
                    "tokens_including_EOS": len(suffix) + 1,
                    "all_official_EOS": True,
                }
            )
        if set(beginning) != legal_root:
            raise ValueError("ROOT_MUST_ALLOW_ONLY_THE_FIVE_CHOICE_TOKEN_PREFIXES")
        for text in NEGATIVE:
            parser, accepted = RegexParser("[ABCDE]"), True
            for char in text:
                if char not in parser.get_allowed_characters():
                    accepted = False
                    break
                parser = parser.add_character(char)
            char_accepted = accepted and parser.can_end()
            ids, token_accepted = list(input_ids), True
            for token in tokenizer.encode(text, add_special_tokens=False):
                if token not in callback(0, tensor(ids)):
                    token_accepted = False
                    break
                ids.append(token)
            token_accepted = token_accepted and set(official_eos) <= set(callback(0, tensor(ids)))
            if char_accepted or token_accepted:
                raise ValueError("INVALID_MCQ_OUTPUT_ACCEPTED")
            checks.append({"text": text, "expected": False, "accepted": False})
    return {
        "status": "PASS_REAL_CPU_NATIVE_CHAT_FINITE_MCQ_PREFIX_AND_EOS",
        "input_tokens": len(input_ids),
        "input_ids_sha256": digest(input_ids),
        "legal_checks": 5,
        "negative_checks": len(NEGATIVE),
        "checks": checks,
        "official_eos": list(official_eos),
        "root_choices_sha256": digest(beginning),
        "elapsed_seconds": time.perf_counter() - started,
        "weights_loaded": 0,
        "forwards": 0,
        "physical_generations": 0,
        "CUDA_environment_or_capacity_gate": "NOT_RUN",
    }
