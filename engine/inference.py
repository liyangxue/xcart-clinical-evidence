"""Local-only reader adapter. All weights must already exist on the host."""

from pathlib import Path
from types import SimpleNamespace

from chatqa.adapter import build_messages, get_task, parse_answer
from chatqa.native_gate import vocabulary_for
from engine import mcq_backend
from engine.checks import (
    CONTEXT_LIMIT,
    INPUT_CAP,
    OUTPUT_CAP,
    finite_chat_certificate,
    tokenize,
)
from engine.common import need
from engine.tokenizer_compat import load_runtime_tokenizer
from reader_match.efficient_attention import register


def prepare(model_key, snapshot):
    """Open the pinned local tokenizer. The first turn validates the answer domain."""
    profile = get_task().profile(model_key)
    root = Path(snapshot).expanduser().absolute()
    need(
        root.is_dir() and root.name == profile["revision"],
        "Use the pinned Hugging Face snapshot directory",
    )
    profile["local_model_path"] = str(root)
    tok, eos = load_runtime_tokenizer(profile)
    if "official_eos" in profile:
        need(profile["official_eos"] == eos, "Unexpected end tokens")
    task = SimpleNamespace(
        task="CHATQA",
        condition={"model": model_key},
        profile=profile,
        input_cap=INPUT_CAP,
        output_cap=OUTPUT_CAP,
        context_limit=CONTEXT_LIMIT,
    )
    return task, tok, eos, vocabulary_for(tok)


def run_arm(sample, views, arm, prepared):
    """Run one condition in memory, with a fresh history and no retry."""
    import torch
    from transformers import AutoModelForCausalLM

    need(arm in ("whole", "trimmed"), "Choose one matched arm")
    task, tok, eos, vocabulary = prepared
    need(
        [v.turn_id for v in views] == [turn["turn_id"] for turn in sample["turns"]],
        "Turn order changed",
    )
    need(all(v.sample_id == sample["sample_id"] for v in views), "Mismatched conversation")
    history = []
    outputs = {}
    profile = task.profile
    backend = None
    for i, v in enumerate(views):
        messages = build_messages(sample, i, history, getattr(v, arm))
        ids, _ = tokenize(task, tok, messages)
        _, certificate = finite_chat_certificate(task, tok, vocabulary, ids, eos)
        if backend is None:
            need(torch.cuda.is_available(), "CUDA is required")
            register()
            torch.manual_seed(20261027)
            torch.cuda.manual_seed_all(20261027)
            model = AutoModelForCausalLM.from_pretrained(
                profile["local_model_path"],
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=torch.float16,
                attn_implementation=profile["attention"],
                low_cpu_mem_usage=True,
            )
            need(
                not getattr(model, "peft_config", None)
                and not getattr(model, "is_quantized", False),
                "Use unadapted weights",
            )
            model.eval().to("cuda:0")
            backend = SimpleNamespace(
                model=model,
                torch=torch,
                tokenizer=tok,
                identity=profile["model_id"],
                instance_id=profile["revision"],
            )
        backend.gate = {"finite_mcq_domain": certificate, "official_eos": eos}
        record = mcq_backend.generate(backend, messages, ids, {"turn_id": v.turn_id})
        if record["failure"] or parse_answer(record["raw_output"]) is None:
            outputs[v.turn_id] = {"execution_category": "FAILED", "raw_output": None}
            break
        history.append(record["raw_output"])
        outputs[v.turn_id] = {
            "execution_category": "VALID_OUTPUT",
            "raw_output": history[-1],
            "input_tokens": record["input_tokens"],
            "output_tokens": record["output_tokens"],
        }
    return {sample["sample_id"]: outputs}
