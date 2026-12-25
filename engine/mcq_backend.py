"""Single-turn decoding and token accounting."""

import time
from datetime import datetime, timezone

from repair.decoding import FiniteMCQCallback, domain_from_certificate


def generate(self, messages, ids, identity):
    """Decode one letter and the end token from a validated prompt."""
    from chatqa.common import digest
    from chatqa.native_gate import reject_lmfe_fallback
    from runtime.assets import exception_details, need

    torch = self.torch
    started = datetime.now(timezone.utc).isoformat()
    began = time.perf_counter()
    entered = False
    failure = None
    callback = None
    output_tokens = []
    secondary = []
    raw = ""
    raw_special = ""
    returned_sequence_observed = False
    returned = None
    try:
        domain = domain_from_certificate(self.gate["finite_mcq_domain"])
        inputs = torch.tensor([ids], dtype=torch.long, device="cuda")
        callback = FiniteMCQCallback(domain, ids, inputs[0], torch)
        torch.manual_seed(20261027)
        torch.cuda.manual_seed_all(20261027)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with reject_lmfe_fallback(), torch.inference_mode():
            entered = True
            output = self.model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=16,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                use_cache=True,
                logits_to_keep=1,
                prefix_allowed_tokens_fn=callback,
                eos_token_id=self.gate["official_eos"],
                pad_token_id=self.tokenizer.pad_token_id
                if self.tokenizer.pad_token_id is not None
                else self.tokenizer.eos_token_id,
            )
        returned = output[0].detach().cpu().tolist()
        returned_sequence_observed = True
        output_tokens = returned[len(ids) :]
        need(returned[: len(ids)] == ids, "RETURNED_SEQUENCE_INPUT_PREFIX_CHANGED")
        need(
            len(output_tokens) == 2
            and output_tokens[0] in domain.choices
            and output_tokens[1] in domain.eos,
            "EXACT_FINITE_MCQ_LETTER_AND_OFFICIAL_EOS_REQUIRED",
        )
        torch.cuda.synchronize()
    except Exception as exc:
        failure = exception_details(exc)
        if callback is not None and not returned_sequence_observed:
            output_tokens = list(callback.last_suffix)
    # Decode and telemetry are guarded too: a secondary serialization error
    # cannot discard the entered flag, observed prefix or timing trace.
    for special, name in ((True, "raw_output"), (False, "raw_with_special_tokens")):
        try:
            value = self.tokenizer.decode(output_tokens, skip_special_tokens=special)
            if special:
                raw = value
            else:
                raw_special = value
        except Exception as exc:
            details = exception_details(exc)
            secondary.append({"stage": name, "failure": details})
            if failure is None:
                failure = details
    memory = {}
    for name, function in (
        ("gpu_peak_allocated_bytes", torch.cuda.max_memory_allocated),
        ("gpu_peak_reserved_bytes", torch.cuda.max_memory_reserved),
    ):
        try:
            memory[name] = function()
        except Exception as exc:
            memory[name] = None
            secondary.append({"stage": name, "failure": exception_details(exc)})
    trace = (
        {"version": "mcq_finite_suffix_trace_v1", "status": "CALLBACK_NOT_CONSTRUCTED"}
        if callback is None
        else callback.snapshot()
    )
    return {
        "returned_input_prefix_verified": bool(
            returned is not None and returned[: len(ids)] == ids
        ),
        "attempt": 1,
        "identity": identity,
        "model_identity": self.identity,
        "instance_id": self.instance_id,
        "messages_sha256": digest(messages),
        "input_ids_sha256": digest(ids),
        "input_token_ids_storage": "SHA256_AND_RECONSTRUCTABLE_FIXED_SOURCE_OWN_HISTORY",
        "output_token_ids": output_tokens,
        "input_tokens": len(ids),
        "output_tokens": len(output_tokens),
        "raw_output": raw,
        "raw_with_special_tokens": raw_special,
        "finish_reason": "INFRASTRUCTURE_FAILURE" if failure else "EOS",
        "physical_generations": int(entered),
        "failure": failure,
        "secondary_packaging_errors": secondary,
        "callback_trace": trace,
        "callback_version": "mcq_finite_suffix_trace_v1",
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - began,
        **memory,
        "returned_sequence_observed": returned_sequence_observed,
        "token_count_status": "EXACT_RETURNED_SEQUENCE"
        if returned_sequence_observed
        else "OBSERVED_PREFIX_LOWER_BOUND",
    }
