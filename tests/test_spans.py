import unittest

from supplements.spans import (
    build_pool,
    choose,
    prepare_query,
    sentence_ranges,
    span_identity,
)


def unit(uid, body, start=0, sample_id="patient"):
    return {
        "unit_id": uid,
        "source_id": "note-1",
        "sample_id": sample_id,
        "note_num": 1,
        "chartdate": "2026-01-01",
        "header": "HPI",
        "start_char": start,
        "end_char": start + len(body),
        "text": body,
    }


class SpanPoolTests(unittest.TestCase):
    def setUp(self):
        self.units = (
            unit("existing", "Nausea continued.", 21),
            unit("first", "Nausea history was reviewed.", 60),
            unit("second", "Nausea was discussed. However, she denied nausea.", 100),
        )
        self.query = "Which record supports nausea?"

    def test_public_pool_uses_same_exact_original_spans(self):
        prepared = prepare_query(self.units, self.query)
        pool = build_pool(self.units, ("existing",), self.query, prepared=prepared)
        self.assertEqual({row["unit_id"] for row in pool}, {"first", "second"})
        originals = {row["unit_id"]: row for row in self.units}
        for span in pool:
            original = originals[span["unit_id"]]
            offset = original["start_char"]
            self.assertEqual(
                span["text"],
                original["text"][span["start_char"] - offset : span["end_char"] - offset],
            )
        rank = choose(pool, {"first": 2.0, "second": 1.0}, fits=lambda _: True)
        qualifier = choose(
            pool,
            {"first": 2.0, "second": 1.0},
            fits=lambda _: True,
            qualify=True,
        )
        self.assertEqual(rank["unit_id"], "first")
        self.assertEqual(qualifier["unit_id"], "second")
        self.assertNotEqual(span_identity(rank), span_identity(qualifier))
        self.assertEqual(qualifier["text"], "Nausea was discussed. However, she denied nausea.")
        self.assertIn(("nausea", "EXPLICIT_CUE", "nausea", "NEGATIVE"), qualifier["new_qualifiers"])

    def test_baseline_literal_duplicates_do_not_qualify(self):
        units = (
            unit("one", "She denied nausea."),
            unit("two", "He denied nausea.", 80),
        )
        pool = build_pool(units, ("one",), self.query)
        self.assertFalse(pool[0]["new_qualifiers"])
        self.assertIsNone(choose(pool, {"two": 1}, fits=lambda _: True, qualify=True))

    def test_clinical_scope_is_conservative(self):
        sentence = "Dr. Lee recorded creatinine 1.5 mg/dl. The patient recovered."
        self.assertEqual(
            tuple(sentence[start:end] for start, end in sentence_ranges(sentence)),
            ("Dr. Lee recorded creatinine 1.5 mg/dl.", "The patient recovered."),
        )
        units = (unit("one", "HPI: However, she denied nausea."),)
        self.assertFalse(build_pool(units, (), self.query))

    def test_omitted_parent_gate_and_full_render_fits(self):
        with self.assertRaisesRegex(ValueError, "CANDIDATE_MUST_BE_AN_OMITTED"):
            build_pool(self.units, ("existing",), self.query, candidate_parent_ids=("existing",))
        pool = build_pool(self.units, ("existing",), self.query, candidate_parent_ids=("second",))
        self.assertTrue(pool)
        self.assertTrue(all(row["unit_id"] == "second" for row in pool))
        self.assertIsNone(choose(pool, {"second": 1}, fits=lambda _: False))

    def test_cross_patient_and_changed_range_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "EXACT_ONE_PATIENT"):
            prepare_query(
                (self.units[0], unit("foreign", "Other text.", sample_id="other")), self.query
            )
        broken = {**self.units[0], "end_char": 999}
        with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_SECTION_CHARACTER_RANGE"):
            prepare_query((broken,), self.query)


if __name__ == "__main__":
    unittest.main()
