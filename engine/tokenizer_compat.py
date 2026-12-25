"""Fixed Mistral fast tokenizer and native A–E continuation token mapping."""

from functools import lru_cache
from pathlib import Path

from .common import need, read, sha

MISTRAL = ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71")
TOKENIZER_FILES = {
    "config.json": "affafc6478ec0fd07a32f0ca57aa2fc57743f4d17d6730f86a96ac24d1507f99",
    "generation_config.json": "b4669f1b8f4185324bd9b12a69e85a1ad2289bc48111ef739cfaaea3bba6b0a9",
    "special_tokens_map.json": "6fa06efa2785e450051989a6f8fb4416b10149ded485ddd3f127a40734f5cfd0",
    "tokenizer.json": "e553af6fff7d7ad76e830608b218c5c0b0822998d5a1a96099a74cd3c1cb1a49",
    "tokenizer_config.json": "0533dec9cfe319163801b6618d0f3ec9cfa126b6288e3df5deca6e32acb09cd2",
}


def is_mistral(profile):
    return profile.get("model_id") == MISTRAL[0]


def load_runtime_tokenizer(profile):
    if not is_mistral(profile):
        from runtime.assets import load_runtime_tokenizer as frozen_load

        return frozen_load(profile)

    from transformers import LlamaTokenizerFast

    need(
        (profile["model_id"], profile["revision"]) == MISTRAL
        and profile["local_files_only"] is True
        and profile["trust_remote_code"] is False,
        "EXACT_LOCAL_MISTRAL_FAST_PROFILE_REQUIRED",
    )
    root = Path(profile["local_model_path"])
    need(root.is_dir(), "EXISTING_MISTRAL_TOKENIZER_DIRECTORY_REQUIRED")
    for name, expected in TOKENIZER_FILES.items():
        need(sha(root / name) == expected, "FIXED_MISTRAL_FAST_TOKENIZER_FILE_CHANGED:" + name)
    config = read(root / "tokenizer_config.json")
    need(
        config["tokenizer_class"] == "LlamaTokenizer" and config["add_prefix_space"] is True,
        "EXPECTED_MISTRAL_SLOW_CONVERSION_TRIGGER_REQUIRED",
    )
    tokenizer = LlamaTokenizerFast.from_pretrained(
        root,
        tokenizer_file=str(root / "tokenizer.json"),
        add_prefix_space=None,
        from_slow=False,
        local_files_only=True,
    )
    eos = read(root / "generation_config.json")["eos_token_id"]
    need(
        type(eos) is int
        and eos == tokenizer.eos_token_id == 2
        and tokenizer.is_fast
        and tokenizer.chat_template == config["chat_template"],
        "PINNED_MISTRAL_NATIVE_FAST_TEMPLATE_AND_EOS_REQUIRED",
    )
    return tokenizer, [eos]


class ContinuationChoices:
    """Token interface for the finite MCQ certificate and its controls only."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos_token_id = tokenizer.eos_token_id
        self.ids = {letter: tokenizer.convert_tokens_to_ids(letter) for letter in "ABCDE"}
        need(
            len(set(self.ids.values())) == 5
            and not set(self.ids.values()) & set(tokenizer.all_special_ids),
            "EXACT_MISTRAL_FIVE_NON_SPECIAL_CHOICE_IDS_REQUIRED",
        )
        self.boundary = tokenizer.convert_tokens_to_ids("[/INST]")
        for letter, token in self.ids.items():
            need(
                tokenizer.decode([token]) == letter
                and tokenizer.decode([self.boundary, token]) == "[/INST]" + letter,
                "EXACT_MISTRAL_BARE_LETTER_CONTINUATION_REQUIRED",
            )

    def encode(self, text, *, add_special_tokens):
        if not add_special_tokens and text in self.ids:
            return [self.ids[text]]
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, tokens, **kwargs):
        return self.tokenizer.decode(tokens, **kwargs)


def mcq_contract(profile, tokenizer, vocabulary, input_ids):
    """Keep the common five-choice domain, selecting bare tokens for Mistral."""
    if not is_mistral(profile):
        return tokenizer, vocabulary
    choices, reduced_vocabulary = _mistral_mcq_vocabulary(tokenizer, vocabulary)
    need(
        input_ids and input_ids[-1] == choices.boundary,
        "MISTRAL_MCQ_REQUIRES_FINAL_INSTRUCTION_BOUNDARY",
    )
    return choices, reduced_vocabulary


@lru_cache(maxsize=1)
def _mistral_mcq_vocabulary(tokenizer, vocabulary):
    from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData

    choices = ContinuationChoices(tokenizer)
    canonical = set(choices.ids.values())
    tokens = [entry for entry in vocabulary.regular_tokens if entry[0] in canonical]
    need(
        {entry[0]: entry[1] for entry in tokens}
        == {token: letter for letter, token in choices.ids.items()},
        "MISTRAL_MCQ_ACTUAL_LMFE_CONTINUATION_TOKENS_REQUIRED",
    )
    return choices, TokenEnforcerTokenizerData(
        tokens,
        vocabulary.decoder,
        vocabulary.eos_token_id,
        vocabulary.use_bitmask,
        vocabulary.vocab_size,
    )
