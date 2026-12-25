"""Multiple-choice prompts and history shared by the four readers.

Each turn replaces the record block with its own evidence. Only the previous
questions and answers from the same conversation remain in the history.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path

LETTERS = ("A", "B", "C", "D", "E")
INVALID_HISTORY = "INVALID_OUTPUT"
TASK_NAME = "ehrnote_chatqa_mcq"
_FORBIDDEN = {
    "correct_answer",
    "gold",
    "gold_answer",
    "expected",
    "expected_state",
    "expected_answer",
    "labels",
    "label",
    "trace",
    "basis",
    "answers",
}
_SAMPLE_FIELDS = {"sample_id", "category", "note_count", "notes", "turns"}
_NOTE_FIELDS = {"source_id", "note_num", "chartdate", "storetime", "text", "text_sha256"}
_TURN_FIELDS = {"turn_id", "turn_order", "turn_index", "turn_type", "question", "options"}
_BLOCK = re.compile(r"\A\[Discharge Summaries\][ \t]*\r?\n\{discharge summaries\}[ \t]*\r?\n\s*")
_TEMPLATE_FIELD = re.compile(r"\{discharge summaries\}|\{question\}|\{choice_[abcde]\}")


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def reject_gold(value):
    """Inspect keys, never infer truth from text or search answer strings."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str) or key.lower() in _FORBIDDEN:
                raise ValueError("GOLD_OR_NONPUBLIC_KEYS_FORBIDDEN_IN_TASK_INPUT")
            reject_gold(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            reject_gold(child)


def validate_turn(turn):
    reject_gold(turn)
    if not isinstance(turn, dict) or set(turn) != _TURN_FIELDS:
        raise ValueError("EXACT_PUBLIC_TURN_FIELDS_REQUIRED")
    if (
        not isinstance(turn["turn_id"], str)
        or not re.fullmatch(r"T[0-9]{3,}", turn["turn_id"])
        or type(turn["turn_order"]) is not int
        or turn["turn_order"] < 1
        or type(turn["turn_index"]) is not int
        or turn["turn_index"] < 1
        or turn["turn_type"] not in ("content", "source")
        or not isinstance(turn["question"], str)
        or not turn["question"]
    ):
        raise ValueError("PUBLIC_TURN_ID_ORDER_TYPE_OR_QUESTION_INVALID")
    options = turn["options"]
    if (
        not isinstance(options, dict)
        or set(options) != set(LETTERS)
        or any(not isinstance(options[letter], str) or not options[letter] for letter in LETTERS)
    ):
        raise ValueError("EXACT_FIVE_NONEMPTY_PUBLIC_OPTIONS_REQUIRED")
    # Duplicate option text is intentionally allowed and remains unchanged.
    return turn


def validate_sample(sample):
    reject_gold(sample)
    if not isinstance(sample, dict) or set(sample) != _SAMPLE_FIELDS:
        raise ValueError("EXACT_PUBLIC_SAMPLE_FIELDS_REQUIRED")
    if (
        not isinstance(sample["sample_id"], str)
        or not sample["sample_id"]
        or not isinstance(sample["category"], str)
        or not sample["category"]
        or type(sample["note_count"]) is not int
        or sample["note_count"] not in range(1, 6)
        or not isinstance(sample["notes"], list)
        or len(sample["notes"]) != sample["note_count"]
        or not isinstance(sample["turns"], list)
        or not sample["turns"]
        or len(sample["turns"]) % 2
    ):
        raise ValueError("WHOLE_PUBLIC_PATIENT_CONVERSATION_REQUIRED")
    note_numbers, source_ids = [], []
    for note in sample["notes"]:
        if not isinstance(note, dict) or set(note) != _NOTE_FIELDS:
            raise ValueError("EXACT_PUBLIC_NOTE_FIELDS_REQUIRED")
        if (
            type(note["note_num"]) is not int
            or not isinstance(note["source_id"], str)
            or not note["source_id"]
            or not isinstance(note["text"], str)
            or not note["text"]
            or any(
                not isinstance(note[key], str) for key in ("chartdate", "storetime", "text_sha256")
            )
            or hashlib.sha256(note["text"].encode()).hexdigest() != note["text_sha256"]
        ):
            raise ValueError("PUBLIC_NOTE_ID_OR_UNCHANGED_TEXT_HASH_INVALID")
        note_numbers.append(note["note_num"])
        source_ids.append(note["source_id"])
    if note_numbers != list(range(1, sample["note_count"] + 1)) or len(set(source_ids)) != len(
        source_ids
    ):
        raise ValueError("ORIGINAL_CONTIGUOUS_NOTE_ORDER_REQUIRED")
    ids = []
    for index, turn in enumerate(sample["turns"]):
        validate_turn(turn)
        if (
            turn["turn_order"] != index + 1
            or turn["turn_index"] != index // 2 + 1
            or turn["turn_type"] != ("content" if index % 2 == 0 else "source")
        ):
            raise ValueError("COMPLETE_ALTERNATING_ORDERED_CONTENT_SOURCE_PAIRS_REQUIRED")
        ids.append(turn["turn_id"])
    if len(set(ids)) != len(ids):
        raise ValueError("UNIQUE_TURN_IDS_REQUIRED")
    return sample


def parse_answer(raw_output):
    """Accept exactly one uppercase choice from A to E."""
    return raw_output if isinstance(raw_output, str) and raw_output in LETTERS else None


def history_assistant(turn, raw_output):
    validate_turn(turn)
    letter = parse_answer(raw_output)
    return f"{letter}: {turn['options'][letter]}" if letter is not None else INVALID_HISTORY


def history_candidates(turn):
    """All possible public prior outputs, plus the fixed invalid-output marker."""
    validate_turn(turn)
    return [f"{letter}: {turn['options'][letter]}" for letter in LETTERS] + [INVALID_HISTORY]


def full_record_text(sample):
    validate_sample(sample)
    return "\n\n".join(
        f"[note #{note['note_num']} start]\n{note['text']}\n[note #{note['note_num']} end]"
        for note in sample["notes"]
    )


def _configuration(config_root=None, root=None):
    if config_root is not None and root is not None:
        raise ValueError("ONE_CONFIGURATION_ROOT_ONLY")
    selected = config_root if config_root is not None else root
    base = Path(selected).resolve() if selected is not None else Path(__file__).resolve().parents[1]
    # Both an explicit candidate root and its config directory are supported.
    directory = base if (base / "PROTOCOL.json").is_file() else base / "config"
    protocol = json.loads((directory / "PROTOCOL.json").read_text())
    if (
        protocol.get("version") != "xcart_chatqa_native_mcq_multiturn_v1"
        or protocol.get("native_output") != "EXACT_SINGLE_UPPERCASE_LETTER_A_TO_E"
        or protocol.get("invalid_history_marker") != INVALID_HISTORY
        or protocol.get("gold_allowed_in_generation") is not False
        or protocol.get("repair_retries") != 0
    ):
        raise ValueError("SEALED_NATIVE_MCQ_HISTORY_PROTOCOL_REQUIRED")
    system = (directory / "SYSTEM.txt").read_text()
    template = (directory / "MCQ_TEMPLATE.txt").read_text()
    if not _BLOCK.match(template) or set(_TEMPLATE_FIELD.findall(template)) != {
        "{discharge summaries}",
        "{question}",
        "{choice_a}",
        "{choice_b}",
        "{choice_c}",
        "{choice_d}",
        "{choice_e}",
    }:
        raise ValueError("PINNED_MCQ_TEMPLATE_PLACEHOLDERS_REQUIRED")
    return protocol, system, template


def build_current_user(turn, record_text=None, *, config_root=None, root=None):
    validate_turn(turn)
    _, _, template = _configuration(config_root, root)
    if record_text is None:
        template = _BLOCK.sub("", template).strip()
    elif not isinstance(record_text, str):
        raise TypeError("RECORD_VIEW_MUST_BE_TEXT")
    values = {"{discharge summaries}": record_text or "", "{question}": turn["question"]}
    values.update(
        {"{choice_" + letter.lower() + "}": turn["options"][letter] for letter in LETTERS}
    )
    # One pass through the trusted template: braces in record text are not
    # subsequently re-substituted, preserving original clinical bytes.
    return _TEMPLATE_FIELD.sub(lambda match: values[match.group(0)], template)


def build_messages(
    sample, turn_index, history_outputs, record_text, *, config_root=None, root=None
):
    validate_sample(sample)
    if type(turn_index) is not int or not 0 <= turn_index < len(sample["turns"]):
        raise ValueError("EXACT_CURRENT_TURN_INDEX_REQUIRED")
    if not isinstance(history_outputs, (list, tuple)) or len(history_outputs) != turn_index:
        raise ValueError("ALL_OWN_PRIOR_OUTPUTS_EXACTLY_ONCE_REQUIRED")
    if not isinstance(record_text, str):
        raise TypeError("CURRENT_RECORD_VIEW_REQUIRED")
    _, system, _ = _configuration(config_root, root)
    messages = [{"role": "system", "content": system}]
    for index in range(turn_index):
        prior = sample["turns"][index]
        parts = [f"[Discharge Summaries]\n{record_text}"] if index == 0 else []
        parts.append("Question: " + prior["question"])
        messages.extend(
            [
                {"role": "user", "content": "\n\n".join(parts)},
                {"role": "assistant", "content": history_assistant(prior, history_outputs[index])},
            ]
        )
    messages.append(
        {
            "role": "user",
            "content": build_current_user(
                sample["turns"][turn_index],
                record_text if turn_index == 0 else None,
                config_root=config_root,
                root=root,
            ),
        }
    )
    return messages


class NativeMCQTask:
    """Task registry object. The model-specific choice is only a profile lookup."""

    name = TASK_NAME
    version = "xcart_chatqa_native_mcq_multiturn_v1"
    methods = ("FULL", "L", "I", "D", "M", "C", "R")

    def __init__(self, config_root=None):
        self.root = (
            Path(config_root).resolve()
            if config_root is not None
            else Path(__file__).resolve().parents[1]
        )
        _configuration(self.root)

    def profile(self, model):
        directory = self.root if (self.root / "PROTOCOL.json").is_file() else self.root / "config"
        protocol, _, _ = _configuration(directory)
        if model not in protocol["models"]:
            raise ValueError("FIXED_MODEL_PROFILE_REQUIRED")
        profile = json.loads((directory / "profiles" / (model + ".json")).read_text())
        if (
            profile.get("adapter") is not None
            or profile.get("local_files_only") is not True
            or profile.get("trust_remote_code") is not False
        ):
            raise ValueError("FROZEN_READ_ONLY_UNADAPTED_MODEL_PROFILE_REQUIRED")
        return profile

    def messages(self, sample, turn_index, history_outputs, record_text):
        return build_messages(
            sample, turn_index, history_outputs, record_text, config_root=self.root
        )

    parse = staticmethod(parse_answer)


def get_task(name=TASK_NAME, *, config_root=None):
    if name != TASK_NAME:
        raise ValueError("REGISTERED_NATIVE_MCQ_TASK_REQUIRED")
    return NativeMCQTask(config_root)
