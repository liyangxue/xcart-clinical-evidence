"""Partition notes and render selected sections in chart order."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("FULL", "L", "I", "D", "M", "C", "R")
CPU_METHODS = METHODS[:5]
FORBIDDEN_KEYS = {
    "correct_answer",
    "gold",
    "expected",
    "expected_answer",
    "expected_state",
    "answer_key",
    "trace",
    "label",
    "labels",
    "basis",
}


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def rules():
    return json.loads((ROOT / "config/VIEWS.json").read_text())


def reject_gold(value):
    if isinstance(value, dict):
        if any(str(key).casefold() in FORBIDDEN_KEYS for key in value):
            raise ValueError("GOLD_OR_EXPECTED_FIELD_IN_PUBLIC_INPUT")
        for child in value.values():
            reject_gold(child)
    elif isinstance(value, list):
        for child in value:
            reject_gold(child)


def build_units(sample):
    """Partition every original note into contiguous, reversible section parents."""
    reject_gold(sample)
    policy = rules()
    header_re = re.compile(policy["header_regex"])
    excluded = set(policy["header_exclude"])
    result = []
    for note in sorted(sample["notes"], key=lambda row: row["note_num"]):
        text = note["text"]
        if not isinstance(text, str) or not text:
            raise ValueError("NONEMPTY_ORIGINAL_NOTE_REQUIRED")
        expected_hash = note.get("text_sha256")
        if expected_hash is not None and expected_hash != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError("ORIGINAL_NOTE_TEXT_HASH_CHANGED")
        matches = [
            match
            for match in header_re.finditer(text)
            if match.group(0).split(":", 1)[0].strip() not in excluded
        ]
        headers = {match.start(): match.group(0).split(":", 1)[0].strip() for match in matches}
        boundaries = sorted(set([0] + list(headers) + [len(text)]))
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:], strict=False)):
            if start == end:
                continue
            unit = {
                "unit_id": note["source_id"] + "#s" + format(index, "04d"),
                "sample_id": sample["sample_id"],
                "source_id": note["source_id"],
                "note_num": note["note_num"],
                "chartdate": note["chartdate"],
                "start_char": start,
                "end_char": end,
                "header": headers.get(start, "PRELUDE" if matches else "WHOLE_NOTE"),
                "text": text[start:end],
            }
            unit["text_sha256"] = hashlib.sha256(unit["text"].encode()).hexdigest()
            result.append(unit)
        own = [row for row in result if row["source_id"] == note["source_id"]]
        if (
            "".join(row["text"] for row in own) != text
            or own[0]["start_char"] != 0
            or own[-1]["end_char"] != len(text)
        ):
            raise ValueError("SECTION_PARTITION_LOST_OR_CHANGED_CHARACTERS")
    return result


def retrieval_query(sample, turn_index):
    """Frozen shared query: first content + current + paired content, deduplicated."""
    reject_gold(sample)
    turns = sample["turns"]
    turn = turns[turn_index]
    first = next(row for row in turns if row["turn_type"] == "content")
    pieces = [first["question"], turn["question"]]
    if turn["turn_type"] == "source":
        paired = [
            row
            for row in turns[:turn_index]
            if row["turn_type"] == "content" and row["turn_index"] == turn["turn_index"]
        ]
        if len(paired) != 1:
            raise ValueError("ONE_PRECEDING_PAIRED_CONTENT_REQUIRED")
        pieces.append(paired[0]["question"])
    return "\n".join(dict.fromkeys(pieces))


def anchors(unit):
    rows = [
        {
            "role": "DOCUMENT_CHARTDATE",
            "value": unit["chartdate"],
            "note_num": unit["note_num"],
            "metadata_field": "chartdate",
        }
    ]
    if unit["header"] not in ("PRELUDE", "WHOLE_NOTE"):
        rows.append(
            {
                "role": "SECTION_HEADER_LITERAL",
                "quote": unit["header"],
                "start_char": unit["start_char"],
                "end_char": unit["start_char"] + len(unit["header"]),
            }
        )
    for match in re.finditer(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", unit["text"]):
        rows.append(
            {
                "role": "UNINTERPRETED_LITERAL_DATE",
                "quote": match.group(0),
                "start_char": unit["start_char"] + match.start(),
                "end_char": unit["start_char"] + match.end(),
            }
        )
    return rows


def full_record_text(sample):
    return "\n\n".join(
        "[note #"
        + str(note["note_num"])
        + " start]\n"
        + note["text"]
        + "\n[note #"
        + str(note["note_num"])
        + " end]"
        for note in sorted(sample["notes"], key=lambda row: row["note_num"])
    )


def render_units(sample, units, selected_ids):
    selected = set(selected_ids)
    if len(selected) != len(selected_ids) or not selected <= {row["unit_id"] for row in units}:
        raise ValueError("UNIQUE_KNOWN_PARENT_UNITS_REQUIRED")
    parts = []
    for note in sorted(sample["notes"], key=lambda row: row["note_num"]):
        own = [row for row in units if row["source_id"] == note["source_id"]]
        chosen = [row for row in own if row["unit_id"] in selected]
        if not chosen:
            continue
        if len(own) == len(chosen):
            text = note["text"]
        else:
            text = "\n\n".join(
                "[section offsets="
                + str(row["start_char"])
                + ":"
                + str(row["end_char"])
                + " header="
                + row["header"]
                + "]\n"
                + row["text"]
                for row in chosen
            )
        parts.append(
            "[note #"
            + str(note["note_num"])
            + " start]\n"
            + text
            + "\n[note #"
            + str(note["note_num"])
            + " end]"
        )
    return "\n\n".join(parts)


def navigation_text(navigation):
    if not navigation:
        return ""
    return "\n\n[Evidence Navigation: document metadata and literal locations only]\n" + json.dumps(
        navigation, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
