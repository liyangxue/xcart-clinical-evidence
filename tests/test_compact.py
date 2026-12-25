import hashlib
import unittest

from identity_pack_v2.science import Renderer
from supplements.compact import CompactRenderer, append_supplement, restore_native


def fixture():
    sample_id = "AUTHORED_SAMPLE"
    notes = []
    units = []
    definitions = (
        (
            ("PRELUDE", "Introduction.\n"),
            ("HISTORY", "HISTORY: no café; literal wrapper ]\n"),
            ("PLAN", "PLAN : follow up.\n"),
        ),
        (("WHOLE_NOTE", "Entire second note.\n"),),
    )
    for number, sections in enumerate(definitions, 1):
        source = f"AUTHORED_NOTE_{number}"
        date = f"2011-01-0{number}"
        notes.append(
            {
                "source_id": source,
                "note_num": number,
                "chartdate": date,
                "text": "".join(text for _, text in sections),
            }
        )
        offset = 0
        for index, (title, text) in enumerate(sections):
            units.append(
                {
                    "unit_id": f"{source}:{index}",
                    "sample_id": sample_id,
                    "source_id": source,
                    "note_num": number,
                    "chartdate": date,
                    "start_char": offset,
                    "end_char": offset + len(text),
                    "header": title,
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
            )
            offset += len(text)
    sample = {"sample_id": sample_id, "notes": notes}
    native = Renderer(sample, units)
    return units, native, CompactRenderer(sample, units, native)


class CompactRendererTests(unittest.TestCase):
    def test_compact_literal_title_and_roundtrip(self):
        units, native, compact = fixture()
        ids = [units[index]["unit_id"] for index in (3, 2, 1)]
        view = compact.inspect(ids)
        self.assertEqual(view["removed_duplicate_headers"], 1)
        self.assertNotIn('header="HISTORY"', view["text"])
        self.assertIn(units[1]["text"], view["text"])
        self.assertIn('header="PLAN"', view["text"])
        self.assertIn(units[3]["text"], view["text"])
        self.assertEqual(
            restore_native(view["text"], view["restore_header_offsets"]), native.render_ids(ids)
        )

    def test_complete_note_keeps_native_wrapper(self):
        units, native, compact = fixture()
        ids = [unit["unit_id"] for unit in units]
        view = compact.inspect(ids)
        self.assertEqual(view["removed_duplicate_headers"], 0)
        self.assertEqual(view["text"], native.render_ids(ids))

    def test_synthetic_title_keeps_metadata(self):
        units, native, compact = fixture()
        ids = [units[0]["unit_id"]]
        self.assertEqual(compact.render_ids(ids), native.render_ids(ids))

    def test_supplement_has_exact_unicode_range_and_provenance(self):
        units, _, _ = fixture()
        unit = units[1]
        offset = unit["start_char"] + unit["text"].index("café")
        rendered = append_supplement("kept", unit, offset, offset + len("café"))
        self.assertTrue(rendered.startswith("kept\n\n"))
        self.assertIn(f'header="HISTORY" offsets={offset}:{offset + 4}]\ncafé\n', rendered)
        with self.assertRaisesRegex(ValueError, "EXACT_LITERAL_SUPPLEMENT_RANGE_REQUIRED"):
            append_supplement("kept", unit, unit["start_char"] - 1, offset)

    def test_supplement_rejects_modified_source(self):
        units, _, _ = fixture()
        unit = dict(units[1], text=units[1]["text"].replace("café", "cake"))
        with self.assertRaisesRegex(ValueError, "EXACT_LITERAL_SUPPLEMENT_RANGE_REQUIRED"):
            append_supplement("kept", unit, unit["start_char"], unit["end_char"])


if __name__ == "__main__":
    unittest.main()
