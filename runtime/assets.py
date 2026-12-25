from pathlib import Path

from chatqa.common import read


def need(condition, code):
    if not condition:
        raise ValueError(code)


def exception_details(exc):
    """Avoid logging text or token IDs from an exception raised on private inputs."""
    return {"type": type(exc).__name__}


def load_runtime_tokenizer(profile):
    """Caller must first bind real assets/environment; no model class imported."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        profile["local_model_path"], local_files_only=True, trust_remote_code=False, use_fast=True
    )
    eos = read(Path(profile["local_model_path"]) / "generation_config.json")["eos_token_id"]
    eos = [eos] if type(eos) is int else eos
    need(
        isinstance(eos, list)
        and eos
        and all(type(i) is int for i in eos)
        and len(set(eos)) == len(eos)
        and tokenizer.eos_token_id in eos,
        "COMPLETE_OFFICIAL_EOS_DOMAIN_REQUIRED",
    )
    return tokenizer, eos
