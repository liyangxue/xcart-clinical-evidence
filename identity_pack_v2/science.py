"""One public-source renderer and exact meter for four unchanged rankings.

Partial notes retain the native per-section boundary/offset/header presentation.
Whole notes retain the exact original native wrapper and body, without added
date metadata. Partial notes keep NI01 presentation unchanged. Document dates
remain literal metadata in the offline audit, not clinical event dates.
No answer, clinical relation, guessed parent hierarchy or dependency is added.
"""

import hashlib
import json
from collections.abc import Mapping
from types import MappingProxyType

from eb_r01.render import Renderer as FrozenPartitionValidator
from engine.common import digest
from rag_compare.ranking import complete_ranking, fuse

from .selection import select_rank

VERSION = "chatqa_native_section_identity_v2_fullfit_native_complete"
METHODS = ("C_NI02", "CR_NI02", "LCM_NI02", "EB_NI02")
FACTORS = {"C_NI02": "C", "CR_NI02": "CR", "LCM_NI02": "LCM", "EB_NI02": "EB"}
_PRIVATE = {
    "gold",
    "gold_answer",
    "correct_answer",
    "expected",
    "expected_answer",
    "expected_state",
    "answer_key",
    "answers",
    "labels",
    "label",
    "basis",
    "trace",
    "authored_response",
    "gold_state",
    "correct_option",
    "expected_output",
    "authored_initial_answer",
}


def reject_private(value):
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) or k.casefold() in _PRIVATE for k in value):
            raise ValueError("GOLD_OR_NONPUBLIC_FIELD_IN_IDENTITY_INPUT")
        for v in value.values():
            reject_private(v)
    elif isinstance(value, (tuple, list)):
        for v in value:
            reject_private(v)


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Renderer:
    __slots__ = ("_units", "_ids", "_order", "_notes", "_sample_id")

    def __init__(self, sample, original_units):
        reject_private(sample)
        reject_private(original_units)
        checked = FrozenPartitionValidator(sample, original_units)
        ids = checked.unit_ids
        raw = {u["unit_id"]: MappingProxyType(dict(u)) for u in original_units}
        notes = []
        for note in sorted(sample["notes"], key=lambda n: n["note_num"]):
            own = tuple(uid for uid in ids if raw[uid]["source_id"] == note["source_id"])
            notes.append(
                (note["source_id"], note["note_num"], note["chartdate"], note["text"], own)
            )
        object.__setattr__(self, "_units", MappingProxyType(raw))
        object.__setattr__(self, "_ids", tuple(ids))
        object.__setattr__(self, "_order", MappingProxyType({uid: i for i, uid in enumerate(ids)}))
        object.__setattr__(self, "_notes", tuple(notes))
        object.__setattr__(self, "_sample_id", sample["sample_id"])

    def __setattr__(self, *_):
        raise AttributeError("IMMUTABLE_NATIVE_IDENTITY_SOURCE_BINDING")

    @property
    def unit_ids(self):
        return self._ids

    def _selected(self, ids):
        if isinstance(ids, (str, bytes)):
            raise ValueError("UNIT_ID_SEQUENCE_REQUIRED")
        ids = tuple(ids)
        if (
            any(not isinstance(uid, str) for uid in ids)
            or len(ids) != len(set(ids))
            or not set(ids) <= set(self._ids)
        ):
            raise ValueError("UNIQUE_KNOWN_LITERAL_UNITS_REQUIRED")
        return tuple(sorted(ids, key=self._order.__getitem__))

    def __call__(self, chosen):
        ids = []
        for u in chosen:
            expected = self._units.get(u.unit_id)
            if expected is None:
                raise ValueError("FOREIGN_SELECTED_UNIT")
            reject_private(u.metadata)
            if (
                u.source_id != expected["source_id"]
                or u.text != expected["text"]
                or type(u.order) is not int
                or u.order != self._order[u.unit_id]
                or any(
                    type(u.metadata.get(key)) is not int
                    for key in ("note_num", "start_char", "end_char")
                )
                or any(
                    key in u.metadata and u.metadata[key] != value
                    for key, value in (
                        ("unit_id", u.unit_id),
                        ("source_id", u.source_id),
                        ("text", u.text),
                        ("order", u.order),
                    )
                )
                or ("order" in u.metadata and type(u.metadata["order"]) is not int)
                or any(
                    u.metadata.get(key) != expected[key]
                    for key in (
                        "sample_id",
                        "note_num",
                        "chartdate",
                        "header",
                        "start_char",
                        "end_char",
                        "text_sha256",
                    )
                )
            ):
                raise ValueError("SELECTED_LITERAL_UNIT_IDENTITY_CHANGED")
            ids.append(u.unit_id)
        return self.render_ids(ids)

    def render_ids(self, ids):
        return self._render(self._selected(ids))

    def _render(self, ids):
        selected = set(ids)
        parts = []
        for _source, number, date, text, own in self._notes:
            chosen = [uid for uid in own if uid in selected]
            if not chosen:
                continue
            if len(chosen) == len(own):
                body = text
            else:
                sections = []
                for uid in chosen:
                    u = self._units[uid]
                    sections.append(
                        "[section offsets="
                        + str(u["start_char"])
                        + ":"
                        + str(u["end_char"])
                        + " header="
                        + json.dumps(u["header"], ensure_ascii=False)
                        + "]\n"
                        + u["text"]
                    )
                body = "\n\n".join(sections)
            date_line = (
                ""
                if len(chosen) == len(own)
                else "[chartdate=" + json.dumps(date, ensure_ascii=False) + "]\n"
            )
            parts.append(
                "[note #"
                + str(number)
                + " start]\n"
                + date_line
                + body
                + "\n[note #"
                + str(number)
                + " end]"
            )
        return "\n\n".join(parts)

    def audit(self, ids):
        ids = self._selected(ids)
        selected = set(ids)
        mapping = []
        notes = []
        for source, number, date, text, own in self._notes:
            chosen = [uid for uid in own if uid in selected]
            if not chosen:
                continue
            notes.append(
                {
                    "source_id": source,
                    "note_num": number,
                    "chartdate": date,
                    "source_text_sha256": text_sha(text),
                    "native_complete_note": len(chosen) == len(own),
                }
            )
            for uid in chosen:
                u = self._units[uid]
                mapping.append(
                    {
                        key: u[key]
                        for key in (
                            "unit_id",
                            "source_id",
                            "note_num",
                            "chartdate",
                            "header",
                            "start_char",
                            "end_char",
                            "text_sha256",
                        )
                    }
                )
        body = self._render(ids)
        source_chars = sum(len(self._units[uid]["text"]) for uid in ids)
        return {
            "renderer_version": VERSION,
            "sample_id": self._sample_id,
            "offset_unit": "UNICODE_CODE_POINT",
            "date_semantics": "LITERAL_DOCUMENT_CHARTDATE_NOT_EVENT_DATE",
            "selected_unit_ids": list(ids),
            "omitted_unit_ids": [uid for uid in self._ids if uid not in selected],
            "notes": notes,
            "unit_identity": mapping,
            "rendered_text_sha256": text_sha(body),
            "rendered_chars": len(body),
            "source_characters_preserved": source_chars,
            "non_source_wrapper_characters": len(body) - source_chars,
            "source_order_preserved": True,
            "no_clinical_hierarchy_inferred": True,
            "complete_note_policy": "EXACT_NATIVE_WRAPPER_AND_BODY",
            "partial_note_policy": "NI01_BYTE_IDENTICAL_NO_INFERRED_PARENT",
            "ownership_sidecar_in_prompt": False,
        }


def row_fields(renderer, ids):
    audit = renderer.audit(ids)
    return {
        "renderer_version": VERSION,
        "renderer_audit": audit,
        "renderer_audit_sha256": digest(audit),
    }


def method_scores(method, scores, order):
    if method not in METHODS:
        raise ValueError("EXACT_NATIVE_IDENTITY_METHOD_REQUIRED")
    factor = FACTORS[method]
    if factor in ("C", "EB"):
        complete_ranking(scores[factor], order)
        return dict(scores[factor])
    channels = ("C", "R") if factor == "CR" else ("L", "C", "M")
    return fuse([complete_ranking(scores[name], order) for name in channels], order, k=60)


def select_view(method, units, scores, renderer, count_tokens, budget=4096, *, mandatory=()):
    if method not in METHODS or not isinstance(renderer, Renderer):
        raise ValueError("EXACT_NATIVE_IDENTITY_RENDERER_AND_METHOD_REQUIRED")
    return select_rank(units, scores, renderer, count_tokens, budget, mandatory=mandatory)


def render_row(sample, original_units, row):
    if row.get("method") not in METHODS:
        raise ValueError("EXACT_NATIVE_IDENTITY_ROW_REQUIRED")
    renderer = Renderer(sample, original_units)
    expected = row_fields(renderer, row["selected_units"])
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError("NATIVE_IDENTITY_AUDIT_CHANGED")
    body = renderer.render_ids(row["selected_units"])
    if text_sha(body) != row["record_text_sha256"]:
        raise ValueError("NATIVE_IDENTITY_BODY_CHANGED")
    return body
