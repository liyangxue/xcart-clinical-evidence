"""Remove provably redundant native section-title wrappers from source views."""

import hashlib
import json
import re
from collections import defaultdict

_OPENING_HEADER = re.compile(r"(?P<header>[A-Za-z][A-Za-z0-9 /()_-]{0,78}):[ \t]*")
_SYNTHETIC_HEADERS = frozenset({"PRELUDE", "WHOLE_NOTE"})


def _title_field(header):
    return " header=" + json.dumps(header, ensure_ascii=False)


def _literal_opening_title(text, position=0):
    match = _OPENING_HEADER.match(text, position)
    if match is None or match.group("header") in _SYNTHETIC_HEADERS:
        return None
    return match.group("header")


def restore_native(text, header_offsets):
    """Restore title fields by reading the literal raw heading after each wrapper."""
    parts = []
    cursor = 0
    previous_offset = -1
    for offset in header_offsets:
        if (
            type(offset) is not int
            or offset <= previous_offset
            or text[offset : offset + 2] != "]\n"
        ):
            raise ValueError("INVALID_COMPACT_TITLE_RESTORE_OFFSET")
        header = _literal_opening_title(text, offset + 2)
        if header is None:
            raise ValueError("MISSING_LITERAL_TITLE_AT_RESTORE_OFFSET")
        parts.extend((text[cursor:offset], _title_field(header)))
        cursor = offset
        previous_offset = offset
    parts.append(text[cursor:])
    return "".join(parts)


class CompactRenderer:
    """Use the frozen renderer as the equality oracle on every inspected view."""

    def __init__(self, sample, original_units, native_renderer):
        self.native = native_renderer
        self.order = tuple(native_renderer.unit_ids)
        self.units = {unit["unit_id"]: dict(unit) for unit in original_units}
        if (
            len(self.units) != len(original_units)
            or len(self.order) != len(self.units)
            or set(self.order) != set(self.units)
        ):
            raise ValueError("FROZEN_UNIT_FRAME_REQUIRED")
        by_source = defaultdict(list)
        for uid in self.order:
            by_source[self.units[uid]["source_id"]].append(uid)
        self.notes = tuple(
            (note["note_num"], note["chartdate"], note["text"], tuple(by_source[note["source_id"]]))
            for note in sorted(sample["notes"], key=lambda value: value["note_num"])
        )
        self.compactable = frozenset(
            uid
            for uid, unit in self.units.items()
            if _literal_opening_title(unit["text"]) == unit["header"]
        )

    def inspect(self, ids):
        if isinstance(ids, (str, bytes)):
            raise ValueError("UNIT_ID_SEQUENCE_REQUIRED")
        ids = tuple(ids)
        native_text = self.native.render_ids(ids)
        chosen = set(ids)
        parts = []
        restore_offsets = []
        length = 0
        first_note = True

        def emit(piece):
            nonlocal length
            parts.append(piece)
            length += len(piece)

        for number, date, text, own in self.notes:
            visible = tuple(uid for uid in own if uid in chosen)
            if not visible:
                continue
            if not first_note:
                emit("\n\n")
            first_note = False
            emit(f"[note #{number} start]\n")
            if len(visible) == len(own):
                emit(text)
            else:
                emit("[chartdate=" + json.dumps(date, ensure_ascii=False) + "]\n")
                for index, uid in enumerate(visible):
                    if index:
                        emit("\n\n")
                    unit = self.units[uid]
                    emit(f"[section offsets={unit['start_char']}:{unit['end_char']}")
                    if uid in self.compactable:
                        restore_offsets.append(length)
                    else:
                        emit(_title_field(unit["header"]))
                    emit("]\n")
                    emit(unit["text"])
            emit(f"\n[note #{number} end]")

        compact = "".join(parts)
        if restore_native(compact, restore_offsets) != native_text:
            raise ValueError("FROZEN_NATIVE_RENDER_ROUNDTRIP_CHANGED")
        return {
            "text": compact,
            "native_text": native_text,
            "removed_duplicate_headers": len(restore_offsets),
            "restore_header_offsets": tuple(restore_offsets),
            "selected_units": tuple(uid for uid in self.order if uid in chosen),
        }

    def render_ids(self, ids):
        return self.inspect(ids)["text"]


def supplement_slice(unit, start_char, end_char):
    """Bind a supplement to an exact Unicode-character range in its parent note."""
    start, end, text = unit["start_char"], unit["end_char"], unit["text"]
    if (
        type(start_char) is not int
        or type(end_char) is not int
        or type(start) is not int
        or type(end) is not int
        or not isinstance(text, str)
        or not 0 <= start <= start_char < end_char <= end
        or len(text) != end - start
        or hashlib.sha256(text.encode()).hexdigest() != unit["text_sha256"]
    ):
        raise ValueError("EXACT_LITERAL_SUPPLEMENT_RANGE_REQUIRED")
    return text[start_char - start : end_char - start]


def append_supplement(text, unit, start_char, end_char):
    """Append one exact slice with its own provenance and no changes to the prefix."""
    if not isinstance(text, str):
        raise ValueError("ORIGINAL_COMPACT_EVIDENCE_STRING_REQUIRED")
    literal = supplement_slice(unit, start_char, end_char)
    number, date, title = unit["note_num"], unit["chartdate"], unit["header"]
    if (
        type(number) is not int
        or number < 1
        or not isinstance(date, str)
        or not date
        or not isinstance(title, str)
        or not title
    ):
        raise ValueError("ORIGINAL_SUPPLEMENT_PROVENANCE_REQUIRED")
    prefix = "\n\n" if text else ""
    metadata = (
        f"[source supplement note #{number} chartdate="
        + json.dumps(date, ensure_ascii=False)
        + _title_field(title)
        + f" offsets={start_char}:{end_char}]\n"
    )
    return text + prefix + metadata + literal + "\n[/source supplement]"
