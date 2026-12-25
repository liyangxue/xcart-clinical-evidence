"""Versioned, lossless ChatQA range rendering; no tokenizer or model imports.

``Renderer(sample, original_units)`` validates and copies the native partition
once.  Pass selector Unit objects to the instance, or IDs to ``render_ids``.
``audit`` returns an independent JSON-compatible unit/range sidecar.  Offsets
are Python character offsets, matching native ChatQA; byte offsets are also
recorded in the sidecar.  A complete note keeps its exact native wrapper/body.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

VERSION = "chatqa_lossless_adjacent_ranges_v1"


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _string(value, code, *, empty=False):
    if not isinstance(value, str) or (not value and not empty):
        raise ValueError(code)
    return value


@dataclass(frozen=True)
class _Note:
    source_id: str
    note_num: int
    chartdate: str
    text: str
    text_sha256: str
    units: tuple


@dataclass(frozen=True)
class _Unit:
    unit_id: str
    sample_id: str
    source_id: str
    note_num: int
    chartdate: str
    start_char: int
    end_char: int
    header: str
    text: str
    text_sha256: str


_META_FIELDS = (
    "sample_id",
    "note_num",
    "chartdate",
    "start_char",
    "end_char",
    "header",
    "text_sha256",
)


class Renderer:
    """Immutable source binding with cached source-order subset rendering.

    The original native dictionaries must partition every note without gaps or
    overlap. Selected objects must match their bound text, source, order and
    native metadata; an ID alone is accepted only by the explicit ID API.
    The renderer adds no navigation. Callers meter the complete final string.
    """

    __slots__ = ("_sample_id", "_notes", "_units", "_ids", "_order")

    def __init__(self, sample, units):
        if not isinstance(sample, Mapping):
            raise ValueError("PUBLIC_SAMPLE_MAPPING_REQUIRED")
        sample_id = _string(sample.get("sample_id"), "SAMPLE_ID_REQUIRED")
        raw_notes = sample.get("notes")
        if not isinstance(raw_notes, (list, tuple)) or not raw_notes:
            raise ValueError("NONEMPTY_ORIGINAL_NOTES_REQUIRED")
        notes, note_numbers = {}, set()
        for raw in raw_notes:
            if not isinstance(raw, Mapping):
                raise ValueError("ORIGINAL_NOTE_MAPPING_REQUIRED")
            source_id = _string(raw.get("source_id"), "SOURCE_ID_REQUIRED")
            number = raw.get("note_num")
            if not _integer(number) or number < 1:
                raise ValueError("POSITIVE_INTEGER_NOTE_NUM_REQUIRED")
            if source_id in notes or number in note_numbers:
                raise ValueError("UNIQUE_NOTE_NUMBER_AND_SOURCE_REQUIRED")
            text = _string(raw.get("text"), "NONEMPTY_ORIGINAL_NOTE_REQUIRED")
            chartdate = _string(raw.get("chartdate"), "DOCUMENT_CHARTDATE_REQUIRED")
            text_hash = _sha(text)
            if "text_sha256" in raw and raw["text_sha256"] != text_hash:
                raise ValueError("ORIGINAL_NOTE_TEXT_HASH_CHANGED")
            notes[source_id] = (number, chartdate, text, text_hash)
            note_numbers.add(number)
        bound, own = {}, {source: [] for source in notes}
        for raw in units:
            if not isinstance(raw, Mapping):
                raise ValueError("ORIGINAL_UNIT_MAPPING_REQUIRED")
            uid = _string(raw.get("unit_id"), "UNIT_ID_REQUIRED")
            source = _string(raw.get("source_id"), "UNIT_SOURCE_ID_REQUIRED")
            if uid in bound:
                raise ValueError("UNIQUE_UNIT_IDS_REQUIRED")
            if source not in notes:
                raise ValueError("UNIT_SOURCE_NOT_IN_SAMPLE")
            number, chartdate, text, _ = notes[source]
            if (
                raw.get("sample_id") != sample_id
                or raw.get("note_num") != number
                or raw.get("chartdate") != chartdate
                or not _integer(raw.get("note_num"))
            ):
                raise ValueError("UNIT_NOTE_IDENTITY_CHANGED")
            start, end = raw.get("start_char"), raw.get("end_char")
            if not (_integer(start) and _integer(end) and 0 <= start < end <= len(text)):
                raise ValueError("VALID_ORIGINAL_CHARACTER_OFFSETS_REQUIRED")
            unit_text = _string(raw.get("text"), "NONEMPTY_UNIT_TEXT_REQUIRED")
            if unit_text != text[start:end]:
                raise ValueError("UNIT_TEXT_NOT_LITERAL_SOURCE_RANGE")
            text_hash = _sha(unit_text)
            if raw.get("text_sha256") != text_hash:
                raise ValueError("UNIT_TEXT_HASH_CHANGED_OR_MISSING")
            header = _string(raw.get("header"), "ORIGINAL_HEADER_REQUIRED")
            if header not in ("PRELUDE", "WHOLE_NOTE") and not unit_text.startswith(header):
                raise ValueError("HEADER_NOT_LITERAL_AT_UNIT_START")
            unit = _Unit(
                uid, sample_id, source, number, chartdate, start, end, header, unit_text, text_hash
            )
            bound[uid] = unit
            own[source].append(unit)
        ordered_notes, ordered_ids = [], []
        for source, (number, chartdate, text, text_hash) in sorted(
            notes.items(), key=lambda item: item[1][0]
        ):
            parts = tuple(sorted(own[source], key=lambda unit: unit.start_char))
            cursor = 0
            for unit in parts:
                if unit.start_char != cursor:
                    raise ValueError("SECTION_PARTITION_GAP_OR_OVERLAP")
                cursor = unit.end_char
            if cursor != len(text):
                raise ValueError("SECTION_PARTITION_INCOMPLETE")
            ordered_notes.append(_Note(source, number, chartdate, text, text_hash, parts))
            ordered_ids.extend(unit.unit_id for unit in parts)
        object.__setattr__(self, "_sample_id", sample_id)
        object.__setattr__(self, "_notes", tuple(ordered_notes))
        object.__setattr__(self, "_units", MappingProxyType(bound))
        object.__setattr__(self, "_ids", tuple(ordered_ids))
        object.__setattr__(
            self, "_order", MappingProxyType({uid: order for order, uid in enumerate(ordered_ids)})
        )

    def __setattr__(self, name, value):
        raise AttributeError("Renderer source binding is immutable")

    @property
    def unit_ids(self):
        return self._ids

    def _selected(self, selected_ids):
        if isinstance(selected_ids, (str, bytes)):
            raise ValueError("UNIT_ID_SEQUENCE_REQUIRED")
        ids = tuple(selected_ids)
        if any(not isinstance(uid, str) for uid in ids):
            raise ValueError("STRING_UNIT_IDS_REQUIRED")
        selected = set(ids)
        if len(selected) != len(ids) or not selected <= self._units.keys():
            raise ValueError("UNIQUE_KNOWN_PARENT_UNITS_REQUIRED")
        return tuple(sorted(ids, key=self._order.__getitem__))

    def __call__(self, chosen):
        """Render selector objects after checking their bound source identity."""
        ids = []
        for candidate in chosen:
            if isinstance(candidate, Mapping):
                uid = candidate.get("unit_id")
                metadata = candidate
                source, text = candidate.get("source_id"), candidate.get("text")
                order = candidate.get(
                    "order", self._order.get(uid) if isinstance(uid, str) else None
                )
            else:
                uid = getattr(candidate, "unit_id", None)
                metadata = getattr(candidate, "metadata", None)
                source, text = (
                    getattr(candidate, "source_id", None),
                    getattr(candidate, "text", None),
                )
                order = getattr(candidate, "order", None)
            if not isinstance(uid, str) or uid not in self._units:
                raise ValueError("SELECTED_UNIT_NOT_IN_BOUND_PARTITION")
            unit = self._units[uid]
            if (
                source != unit.source_id
                or text != unit.text
                or not _integer(order)
                or order != self._order[uid]
                or not isinstance(metadata, Mapping)
                or any(metadata.get(key) != getattr(unit, key) for key in _META_FIELDS)
                or any(
                    key in metadata and metadata[key] != value
                    for key, value in (
                        ("unit_id", uid),
                        ("source_id", unit.source_id),
                        ("text", unit.text),
                        ("order", self._order[uid]),
                    )
                )
                or any(
                    key in metadata and not _integer(metadata[key])
                    for key in ("note_num", "start_char", "end_char")
                )
            ):
                raise ValueError("SELECTED_UNIT_IDENTITY_CHANGED")
            ids.append(uid)
        return self.render_ids(ids)

    def render_ids(self, selected_ids):
        return self._render(self._selected(selected_ids))

    def _runs(self, note, selected):
        runs = []
        for unit in note.units:
            if unit.unit_id not in selected:
                continue
            if runs and runs[-1][-1].end_char == unit.start_char:
                runs[-1].append(unit)
            else:
                runs.append([unit])
        return runs

    def _render(self, ids):
        selected, rendered = set(ids), []
        for note in self._notes:
            runs = self._runs(note, selected)
            if not runs:
                continue
            if (
                len(runs) == 1
                and runs[0][0].start_char == 0
                and runs[0][-1].end_char == len(note.text)
            ):
                body = note.text
            else:
                chunks = [
                    "[source="
                    + json.dumps(note.source_id, ensure_ascii=False)
                    + " date="
                    + json.dumps(note.chartdate, ensure_ascii=False)
                    + "]"
                ]
                cursor = 0
                for run in runs:
                    start, end = run[0].start_char, run[-1].end_char
                    if start > cursor:
                        chunks.append("[omitted offsets=" + str(cursor) + ":" + str(start) + "]")
                    chunks.append(
                        "[range offsets="
                        + str(start)
                        + ":"
                        + str(end)
                        + "]\n"
                        + note.text[start:end]
                    )
                    cursor = end
                if cursor < len(note.text):
                    chunks.append(
                        "[omitted offsets=" + str(cursor) + ":" + str(len(note.text)) + "]"
                    )
                body = "\n".join(chunks)
            rendered.append(
                "[note #"
                + str(note.note_num)
                + " start]\n"
                + body
                + "\n[note #"
                + str(note.note_num)
                + " end]"
            )
        return "\n\n".join(rendered)

    def audit(self, selected_ids):
        """Fresh sidecar; no source body duplication, one mapping per unit."""
        ids = self._selected(selected_ids)
        selected, note_rows, mapping = set(ids), [], []
        for note in self._notes:
            runs = self._runs(note, selected)
            if not runs:
                continue
            ranges, gaps, cursor = [], [], 0
            for run_index, run in enumerate(runs):
                start, end = run[0].start_char, run[-1].end_char
                if start > cursor:
                    gaps.append({"start_char": cursor, "end_char": start})
                range_id = note.source_id + "#r" + format(run_index, "04d")
                ranges.append(
                    {
                        "range_id": range_id,
                        "start_char": start,
                        "end_char": end,
                        "start_byte": len(note.text[:start].encode("utf-8")),
                        "end_byte": len(note.text[:end].encode("utf-8")),
                        "text_sha256": _sha(note.text[start:end]),
                        "unit_ids": [unit.unit_id for unit in run],
                    }
                )
                for unit in run:
                    mapping.append(
                        {
                            "unit_id": unit.unit_id,
                            "range_id": range_id,
                            "source_id": unit.source_id,
                            "note_num": unit.note_num,
                            "start_char": unit.start_char,
                            "end_char": unit.end_char,
                            "range_relative_start_char": unit.start_char - start,
                            "range_relative_end_char": unit.end_char - start,
                            "text_sha256": unit.text_sha256,
                        }
                    )
                cursor = end
            if cursor < len(note.text):
                gaps.append({"start_char": cursor, "end_char": len(note.text)})
            note_rows.append(
                {
                    "source_id": note.source_id,
                    "note_num": note.note_num,
                    "chartdate": note.chartdate,
                    "source_text_sha256": note.text_sha256,
                    "source_chars": len(note.text),
                    "ranges": ranges,
                    "omitted_ranges": gaps,
                    "native_complete_note": not gaps,
                }
            )
        rendered = self._render(ids)
        return {
            "renderer_version": VERSION,
            "sample_id": self._sample_id,
            "offset_unit": "UNICODE_CODE_POINT",
            "selected_unit_ids": list(ids),
            "omitted_unit_ids": [uid for uid in self._ids if uid not in selected],
            "notes": note_rows,
            "unit_to_range": mapping,
            "rendered_text_sha256": _sha(rendered),
            "rendered_chars": len(rendered),
            "source_characters_preserved": sum(len(self._units[uid].text) for uid in ids),
            "all_units_selected": ids == self._ids,
        }


def render_chatqa(sample, units, selected_ids):
    """One-off ID API; reuse Renderer for repeated budget trials."""
    return Renderer(sample, units).render_ids(selected_ids)


def audit_chatqa(sample, units, selected_ids):
    return Renderer(sample, units).audit(selected_ids)
