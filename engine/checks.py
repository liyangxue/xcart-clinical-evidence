from pathlib import Path

from .common import need, read
from .tokenizer_compat import mcq_contract

PINS = {
    "MISTRAL7B": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "model_type": "mistral",
        "architectures": ["MistralForCausalLM"],
        "max_position_embeddings": 32768,
        "attention_multiplier": None,
        "official_eos": [2],
        "chat_template_kwargs": {},
        "native_chat_boundary": "MISTRAL_FINAL_USER_INSTRUCTION",
    },
    "GRANITE8B": {
        "model_id": "ibm-granite/granite-3.3-8b-instruct",
        "revision": "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
        "model_type": "granite",
        "architectures": ["GraniteForCausalLM"],
        "max_position_embeddings": 131072,
        "attention_multiplier": 0.0078125,
        "official_eos": [0],
        "chat_template_kwargs": {"thinking": False},
        "native_chat_boundary": "GRANITE_ASSISTANT_ROLE",
    },
}
INPUT_CAP = 32752
OUTPUT_CAP = 16
CONTEXT_LIMIT = INPUT_CAP + OUTPUT_CAP
XCART_INPUT_CAP = 32768
XCART_OUTPUT_CAP = 3072
TASK_LIMITS = {"CHATQA": (INPUT_CAP, OUTPUT_CAP), "XCART": (XCART_INPUT_CAP, XCART_OUTPUT_CAP)}


def pinned_context_limit(task, pin):
    if task.task == "CHATQA":
        return min(CONTEXT_LIMIT, pin["max_position_embeddings"])
    if task.task == "XCART":
        return pin["max_position_embeddings"]
    raise ValueError("EXACT_NATIVE_READER_TASK_REQUIRED")


def profile_pin(task):
    model = task.condition.get("model")
    pin = PINS.get(model)
    profile = task.profile
    need(
        task.task in TASK_LIMITS
        and pin is not None
        and all(
            profile.get(key) == pin[key]
            for key in (
                "model_id",
                "revision",
                "official_eos",
                "chat_template_kwargs",
                "native_chat_boundary",
            )
        )
        and (task.input_cap, task.output_cap) == TASK_LIMITS[task.task],
        "EXACT_TASK_READER_PROFILE_AND_DECLARED_CAPS_REQUIRED",
    )
    need(
        task.context_limit == pinned_context_limit(task, pin)
        or (task.task == "XCART" and task.context_limit is None),
        "EXACT_PINNED_NATIVE_CONTEXT_LIMIT_REQUIRED",
    )
    return pin


def verify_native_chat(task, tokenizer, messages, rendered, ids):
    pin = profile_pin(task)
    if task.task == "XCART":
        need(len(messages) == 2, "XCART_FROZEN_SYSTEM_AND_SINGLE_USER_CHAT_REQUIRED")
    expected_roles = ["system", "user"] + ["assistant", "user"] * ((len(messages) - 2) // 2)
    need(
        [message.get("role") for message in messages] == expected_roles
        and all(isinstance(message.get("content"), str) for message in messages)
        and messages[0]["content"],
        "FROZEN_SYSTEM_AND_ALTERNATING_NATIVE_ROLES_REQUIRED",
    )
    system = messages[0]["content"]
    need(tokenizer.is_fast is True, "EXACT_FAST_TOKENIZER_REQUIRED")
    if pin["native_chat_boundary"] == "MISTRAL_FINAL_USER_INSTRUCTION":
        expected_suffix = "[INST] " + system + "\n\n" + messages[-1]["content"] + "[/INST]"
        need(
            rendered.startswith("<s>[INST] ")
            and rendered.endswith(expected_suffix)
            and ids
            and tokenizer.bos_token_id == ids[0] == 1
            and ids.count(1) == 1,
            "EXACT_MISTRAL_BOS_AND_FINAL_SYSTEM_USER_INSTRUCTION_REQUIRED",
        )
    else:
        expected_prefix = "<|start_of_role|>system<|end_of_role|>" + system + "<|end_of_text|>\n"
        expected_suffix = (
            "<|start_of_role|>user<|end_of_role|>"
            + messages[-1]["content"]
            + "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
        )
        need(
            rendered.startswith(expected_prefix)
            and rendered.endswith(expected_suffix)
            and tokenizer.bos_token_id == 0
            and ids
            and ids[0] != 0,
            "EXACT_GRANITE_SYSTEM_AND_ASSISTANT_ROLE_BOUNDARY_REQUIRED",
        )
    return pin


def finite_chat_certificate(task, tokenizer, vocabulary, ids, eos):
    from chatqa.native_gate import check_chat
    from repair.decoding import certify_domain

    tokenizer, vocabulary = mcq_contract(task.profile, tokenizer, vocabulary, ids)
    checked = check_chat(tokenizer, vocabulary, ids, eos)
    return checked, certify_domain(tokenizer, eos, checked)


def actual_capacity(input_ids, *, task_input_cap, output_reserve, effective_context_limit):
    """JIT exact request check; context limit is supplied by the real gate.

    Do not infer effective capacity from model size or silently change an
    approved input/output cap. This function neither tokenizes nor truncates.
    """
    if (
        not isinstance(input_ids, (list, tuple))
        or not input_ids
        or any(type(i) is not int or i < 0 for i in input_ids)
    ):
        raise ValueError("NONEMPTY_EXACT_INPUT_TOKEN_IDS_REQUIRED")
    if any(
        type(v) is not int or v < 1
        for v in (task_input_cap, output_reserve, effective_context_limit)
    ):
        raise ValueError("EXPLICIT_POSITIVE_BOUND_CAPACITIES_REQUIRED")
    if len(input_ids) > task_input_cap or len(input_ids) + output_reserve > effective_context_limit:
        raise ValueError("ACTUAL_REQUEST_CAPACITY_EXCEEDED_NO_TRUNCATION_NO_DEBIT")
    return {
        "input_tokens": len(input_ids),
        "output_reserve": output_reserve,
        "effective_context_limit": effective_context_limit,
        "truncated": False,
    }


def tokenize(task, tokenizer, messages):
    need(task.task in TASK_LIMITS, "EXACT_NATIVE_READER_TASK_REQUIRED")
    profile = task.profile
    ids = list(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            **profile.get("chat_template_kwargs", {}),
        )
    )
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **profile.get("chat_template_kwargs", {}),
    )
    need(
        ids == tokenizer(rendered, add_special_tokens=False)["input_ids"],
        "FULL_NATIVE_CHAT_RENDER_TOKEN_MISMATCH",
    )
    if task.condition["model"] in PINS:
        pin = verify_native_chat(task, tokenizer, messages, rendered, ids)
        limit = pinned_context_limit(task, pin)
    else:
        suffix = (
            "<|im_start|>assistant\n"
            if profile["model_id"].startswith("Qwen/")
            else "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        need(rendered.endswith(suffix), "NATIVE_ASSISTANT_GENERATION_BOUNDARY_REQUIRED")
        if profile["model_id"].startswith("meta-llama/"):
            need(
                ids[0] == tokenizer.bos_token_id and ids.count(tokenizer.bos_token_id) == 1,
                "EXACT_ONE_LLAMA_BOS",
            )
        limit = (
            task.context_limit
            or read(Path(profile["local_model_path"]) / "config.json")["max_position_embeddings"]
        )
    capacity = actual_capacity(
        ids,
        task_input_cap=task.input_cap,
        output_reserve=task.output_cap,
        effective_context_limit=limit,
    )
    return ids, capacity
