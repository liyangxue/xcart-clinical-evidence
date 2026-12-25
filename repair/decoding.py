"""Exact finite MCQ language, certified by the frozen real LMFE gate.

Runtime copies at most two generated token IDs, never the prompt. It still
checks the complete immutable prompt on the tensor's device on every call.
"""

import hashlib
import json
import math
import time
from dataclasses import dataclass

VERSION = "mcq_finite_suffix_trace_v1"
CPU_LIMIT = 0.5
WALL_LIMIT = 2.0
NEGATIVE = ("", "F", "a", "AA", " A", "A\n", '{"answer":"A"}', "A: explanation")


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


class MCQCallbackError(ValueError):
    pass


@dataclass(frozen=True)
class Domain:
    choices: tuple
    eos: tuple
    primary_eos: int
    certificate_sha256: str


def certify_domain(tokenizer, official_eos, checked):
    """Reuse, rather than rerun, the existing complete actual-chat LMFE gate."""
    eos = list(official_eos)
    if (
        not eos
        or len(eos) != len(set(eos))
        or any(type(x) is not int or x < 0 for x in eos)
        or tokenizer.eos_token_id not in eos
    ):
        raise MCQCallbackError("EXACT_OFFICIAL_EOS_REQUIRED")
    leaves = [list(tokenizer.encode(c, add_special_tokens=False)) for c in "ABCDE"]
    if (
        any(len(x) != 1 or type(x[0]) is not int or x[0] < 0 for x in leaves)
        or len({x[0] for x in leaves}) != 5
    ):
        raise MCQCallbackError("EXACT_FIVE_SINGLE_TOKEN_CHOICES_REQUIRED")
    choices = [x[0] for x in leaves]
    if set(choices) & set(eos):
        raise MCQCallbackError("CHOICE_EOS_OVERLAP_FORBIDDEN")
    if any(
        tokenizer.decode([token], skip_special_tokens=False) != text
        for text, token in zip("ABCDE", choices, strict=True)
    ):
        raise MCQCallbackError("EXACT_SINGLE_LETTER_DECODE_REQUIRED")
    if (
        checked.get("status") != "PASS_REAL_CPU_NATIVE_CHAT_FINITE_MCQ_PREFIX_AND_EOS"
        or checked.get("legal_checks") != 5
        or checked.get("negative_checks") != 8
        or checked.get("official_eos") != eos
        or checked.get("root_choices_sha256") != digest(sorted(choices))
        or checked.get("weights_loaded") != 0
        or checked.get("forwards") != 0
        or checked.get("physical_generations") != 0
    ):
        raise MCQCallbackError("REAL_LMFE_ROOT_LEAF_NEGATIVE_EOS_PROOF_REQUIRED")
    checks = checked.get("checks", [])
    positive = [x for x in checks if x.get("expected") is True]
    negative = [x for x in checks if x.get("expected") is False]
    if (
        len(positive) != 5
        or {x.get("text") for x in positive} != set("ABCDE")
        or any(
            x.get("accepted") is not True
            or x.get("tokens_including_EOS") != 2
            or x.get("all_official_EOS") is not True
            for x in positive
        )
        or len(negative) != 8
        or {x.get("text") for x in negative} != set(NEGATIVE)
        or any(x.get("accepted") is not False for x in negative)
    ):
        raise MCQCallbackError("COMPLETE_UNCHANGED_FINITE_LANGUAGE_PROOF_REQUIRED")
    return {
        "version": VERSION,
        "evidence_kind": "REAL_EXISTING_TOKENIZER_LMFE_ZERO_GENERATION",
        "choices": choices,
        "official_eos": eos,
        "primary_eos": tokenizer.eos_token_id,
        "lmfe_check_sha256": digest(checked),
        "complete_prompt_input_ids_sha256": checked["input_ids_sha256"],
        "cpu_limit_seconds": CPU_LIMIT,
        "wall_limit_seconds": WALL_LIMIT,
        "language": "ONE_EXACT_A_TO_E_THEN_ONE_OFFICIAL_EOS",
        "model_loads": 0,
        "forwards": 0,
        "generations": 0,
    }


def domain_from_certificate(cert):
    if (
        cert.get("version") != VERSION
        or cert.get("evidence_kind") != "REAL_EXISTING_TOKENIZER_LMFE_ZERO_GENERATION"
    ):
        raise MCQCallbackError("CURRENT_REAL_FINITE_DOMAIN_CERTIFICATE_REQUIRED")
    choices, eos = cert.get("choices"), cert.get("official_eos")
    if (
        not isinstance(choices, list)
        or len(choices) != 5
        or len(set(choices)) != 5
        or not isinstance(eos, list)
        or not eos
        or len(set(eos)) != len(eos)
        or any(type(x) is not int or x < 0 for x in choices + eos)
        or set(choices) & set(eos)
        or cert.get("primary_eos") not in eos
        or cert.get("cpu_limit_seconds") != CPU_LIMIT
        or cert.get("wall_limit_seconds") != WALL_LIMIT
    ):
        raise MCQCallbackError("FINITE_DOMAIN_CHANGED")
    return Domain(tuple(choices), tuple(eos), cert["primary_eos"], digest(cert))


class Clock:
    def sample(self):
        return {
            "cpu": time.process_time(),
            "wall": time.perf_counter(),
            "thread": time.thread_time(),
        }


def delta(start, end):
    value = {key: end[key] - start[key] for key in ("cpu", "wall", "thread")}
    if any(not math.isfinite(x) or x < 0 for x in value.values()):
        raise MCQCallbackError("NONFINITE_OR_REVERSED_CALLBACK_CLOCK")
    return value


class FiniteMCQCallback:
    def __init__(self, domain, prompt_ids, reference_tensor, torch_module, *, clock=None):
        self.domain = domain
        self.torch = torch_module
        self.clock = clock or Clock()
        if (
            not prompt_ids
            or any(type(v) is not int or v < 0 for v in prompt_ids)
            or reference_tensor.ndim != 1
            or reference_tensor.dtype != torch_module.long
            or reference_tensor.shape[0] != len(prompt_ids)
        ):
            raise MCQCallbackError("ONE_DIMENSIONAL_LONG_EXACT_PROMPT_REQUIRED")
        expected = torch_module.tensor(
            prompt_ids, dtype=torch_module.long, device=reference_tensor.device
        )
        if not torch_module.equal(reference_tensor, expected):
            raise MCQCallbackError("REFERENCE_PROMPT_DIFFERS_FROM_ACTUAL_IDS")
        # Independent storage: mutation of generate inputs cannot rewrite the
        # reference used to detect a poisoned prefix at the next callback.
        self.reference = reference_tensor.detach().clone()
        self.prompt_length = len(prompt_ids)
        self.prompt_sha256 = digest(prompt_ids)
        self.events = []
        self.last_suffix = []
        self.total_calls = 0
        self.full_prompt_host_materializations = 0
        self.suffix_host_tokens = 0

    def snapshot(self):
        return {
            "version": VERSION,
            "certificate_sha256": self.domain.certificate_sha256,
            "prompt_input_ids_sha256": self.prompt_sha256,
            "prompt_tokens": self.prompt_length,
            "limits": {"process_cpu_seconds": CPU_LIMIT, "wall_seconds": WALL_LIMIT},
            "budget_scope": "FINITE_CONSTRAINT_AFTER_DEVICE_VALIDATION_AND_BOUNDED_SUFFIX_TRANSFER",
            "device_validation_and_transfer_elapsed_recorded_separately": True,
            "clocks": {
                "cpu": "process_time_including_other_process_threads",
                "wall": "perf_counter",
                "thread": "thread_time_diagnostic_only",
            },
            "events": list(self.events),
            "full_prompt_host_materializations": self.full_prompt_host_materializations,
            "total_callback_calls": self.total_calls,
            "trace_events_dropped": max(0, self.total_calls - 16),
            "bounded_suffix_host_tokens": self.suffix_host_tokens,
            "trace_storage": "IN_RAW_PAYLOAD_BEFORE_EXISTING_JOURNAL_FSYNC",
            "per_token_fsync": False,
            "gpu_kernel_time_measured": False,
        }

    def _allowed(self, length, values):
        if length == 0:
            return sorted(self.domain.choices)
        if length == 1 and values[0] in self.domain.choices:
            return sorted(self.domain.eos)
        raise MCQCallbackError("INVALID_EXTRA_OR_POST_EOS_MCQ_SUFFIX")

    def __call__(self, batch_id, tokens):
        self.total_calls += 1
        start = self.clock.sample()
        row = {"ordinal": self.total_calls, "stages": {}, "result": "FAILED"}
        current = "structure"
        phase_start = start
        error = None
        result = None
        budget_start = None

        def stage(name, function):
            nonlocal current, phase_start
            current = name
            phase_start = self.clock.sample()
            value = function()
            row["stages"][name] = delta(phase_start, self.clock.sample())
            return value

        try:

            def structure():
                if (
                    type(batch_id) is not int
                    or batch_id != 0
                    or tokens.ndim != 1
                    or tokens.dtype != self.torch.long
                    or tokens.device != self.reference.device
                    or self.total_calls > 16
                ):
                    raise MCQCallbackError("SINGLE_BATCH_LONG_TENSOR_AND_BOUNDED_TRACE_REQUIRED")
                length = tokens.shape[0] - self.prompt_length
                row["suffix_length"] = length
                if length < 0:
                    raise MCQCallbackError("SHORTENED_PROMPT_FORBIDDEN")
                return length

            length = stage("structure", structure)

            def prefix():
                if not self.torch.equal(tokens[: self.prompt_length], self.reference):
                    raise MCQCallbackError("ACTUAL_FULL_PROMPT_PREFIX_CHANGED")

            stage("device_prompt_identity", prefix)

            def suffix():
                # Retain a bounded observed prefix even for illegal long tails;
                # never copy the full input prompt or an unbounded output.
                values = tokens[self.prompt_length : self.prompt_length + 2].detach().cpu().tolist()
                self.last_suffix = list(values)
                self.suffix_host_tokens += len(values)
                return values

            values = stage("bounded_suffix_transfer", suffix)
            # Measure the token constraint separately from waiting for CUDA.
            budget_start = self.clock.sample()
            result = stage("finite_domain_and_official_eos", lambda: self._allowed(length, values))
            row["allowed_tokens_sha256"] = digest(result)
            row["allowed_token_count"] = len(result)
            row["result"] = "ALLOWED"
        except Exception as exc:
            error = exc
            try:
                if current not in row["stages"]:
                    row["stages"][current] = delta(phase_start, self.clock.sample())
            except Exception as timing_error:
                row["timing_error"] = type(timing_error).__name__
            row["failure"] = {
                "type": type(exc).__name__,
                "code": str(exc) if isinstance(exc, MCQCallbackError) else "BACKEND_FAILURE",
            }
        try:
            ended = self.clock.sample()
            row["elapsed"] = delta(start, ended)
            row["budget_elapsed"] = delta(budget_start, ended) if budget_start is not None else None
            row["cpu_exceeded"] = (
                row["budget_elapsed"] is not None and row["budget_elapsed"]["cpu"] > CPU_LIMIT
            )
            row["wall_exceeded"] = (
                row["budget_elapsed"] is not None and row["budget_elapsed"]["wall"] > WALL_LIMIT
            )
            row["budget_status"] = "NOT_ENTERED" if budget_start is None else "WITHIN_LIMIT"
            if row["cpu_exceeded"] or row["wall_exceeded"]:
                row["budget_status"] = "LIMIT_EXCEEDED"
                row["result"] = "FAILED_BUDGET"
                row["budget_error"] = "FINITE_MCQ_CALLBACK_CPU_OR_WALL_BUDGET_EXCEEDED"
                if error is None:
                    error = MCQCallbackError(row["budget_error"])
        except Exception as exc:
            row["result"] = "FAILED_CLOCK"
            row["budget_status"] = "INVALID_CLOCK"
            row["clock_failure"] = {
                "type": type(exc).__name__,
                "code": str(exc) if isinstance(exc, MCQCallbackError) else "BACKEND_FAILURE",
            }
            if error is None:
                error = exc
        if len(self.events) < 16:
            self.events.append(row)
        else:
            self.events[-1] = row
        if error is not None:
            raise error
        return result
