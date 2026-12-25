import unittest

from supplements.pair_local import build_pair_pool, prepare_pair_query
from supplements.spans import choose

SOURCE = "Which section supports the previous answer?"


def unit(uid, text, start=0, patient="P", header="HPI"):
    return {
        "unit_id": uid,
        "sample_id": patient,
        "source_id": "note-1",
        "note_num": 1,
        "chartdate": "2026-01-01",
        "header": header,
        "start_char": start,
        "end_char": start + len(text),
        "text": text,
    }


class PairLocalControls(unittest.TestCase):
    def pool(self, units, paired, prior=(), source=SOURCE):
        prepared = prepare_pair_query(units, paired, source, prior)
        result = build_pair_pool(
            prepared,
            ("old",),
            candidate_parent_ids=tuple(u["unit_id"] for u in units[1:]),
        )
        return prepared, result

    def test_current_question_excludes_first_question_and_source_boilerplate(self):
        units = (
            unit("old", "History was reviewed."),
            unit("first_only", "Nausea continued."),
            unit("source_only", "Hypertension continued."),
            unit("scope_only", "During the admission, the patient was advised."),
            unit("current", "No edema during the admission."),
        )
        query, pool = self.pool(
            units,
            "Was there edema during the admission?",
            ("What explained the nausea?",),
            source="Which section discusses hypertension?",
        )
        self.assertEqual(query.resolution, "DIRECT")
        self.assertEqual(query.context.anchors, {"edema"})
        self.assertEqual({row["unit_id"] for row in pool}, {"current"})

    def test_generic_question_and_unrelated_prior_return_empty_pool(self):
        units = (
            unit("old", "Initial review."),
            unit("other", "During the patient's admission there was further evaluation."),
        )
        prepared, pool = self.pool(
            units,
            "What further evaluation happened during the patient's admission?",
            ("Which MRI study was performed?",),
        )
        self.assertEqual(prepared.resolution, "UNRESOLVED_OR_GENERIC")
        self.assertEqual(pool, ())
        prepared, pool = self.pool(units, "What did the tests show during hospitalization?")
        self.assertEqual(prepared.resolution, "UNRESOLVED_OR_GENERIC")
        self.assertEqual(pool, ())

    def test_unique_explicit_prior_modality_is_resolved(self):
        units = (
            unit("old", "Initial review."),
            unit("mri", "The MRI showed no edema."),
            unit("ct", "The CT showed no edema."),
        )
        prepared, pool = self.pool(
            units,
            "What did that study reveal?",
            ("Why was the MRI performed?",),
        )
        self.assertEqual(prepared.resolution, "EXPLICIT_PRIOR_TOPIC")
        self.assertEqual(prepared.context.anchors, {"mri"})
        self.assertEqual({row["unit_id"] for row in pool}, {"mri"})

    def test_multiple_or_unstated_referents_abstain(self):
        units = (unit("old", "Initial review."), unit("other", "The MRI showed no edema."))
        for previous in (
            ("What did the MRI and CT show?",),
            ("What did the MRI reveal after a urine test?",),
            ("What test was performed to investigate edema?",),
            ("What did the MRI show?", "What happened next?"),
        ):
            with self.subTest(previous=previous):
                prepared, pool = self.pool(units, "What did that study reveal?", previous)
                self.assertEqual(prepared.resolution, "UNRESOLVED_OR_GENERIC")
                self.assertEqual(pool, ())

    def test_named_treatment_role_resolves_without_answer_input(self):
        units = (
            unit("old", "Initial review."),
            unit("a", "Warfarin was withheld."),
            unit("b", "Heparin was withheld."),
        )
        prepared, pool = self.pool(
            units,
            "Why was that therapy stopped?",
            ("When was warfarin therapy started?",),
        )
        self.assertEqual(prepared.resolution, "EXPLICIT_PRIOR_TOPIC")
        self.assertEqual({row["unit_id"] for row in pool}, {"a"})
        with self.assertRaisesRegex(ValueError, "PUBLIC_PRIOR_QUESTIONS_REQUIRED"):
            prepare_pair_query(units, "Why was that therapy stopped?", SOURCE, ({"A": "Warfarin"},))

    def test_literal_scope_and_unicode_offsets_are_preserved(self):
        exact = "DVT was previously suspected. However, no DVT was seen on 2026-01-04 (contrôle)."
        units = (unit("old", "Initial review."), unit("source", "HPI: " + exact, start=41))
        _, pool = self.pool(units, "What was documented about DVT?")
        self.assertEqual(len(pool), 1)
        span = pool[0]
        self.assertEqual(span["text"], "HPI: " + exact)
        self.assertEqual(span["start_char"], 41)
        self.assertEqual(span["end_char"], 41 + len("HPI: " + exact))
        self.assertIn("no DVT was seen on 2026-01-04", span["text"])

    def test_duplicate_selected_text_is_rejected_but_negative_is_not_equated(self):
        units = (
            unit("old", "HPI: Edema persisted. Additional narrative."),
            unit("duplicate", "Exam: Edema persisted.", header="Exam"),
            unit("negative", "Exam: No edema persisted.", header="Exam"),
        )
        _, pool = self.pool(units, "Did edema persist?")
        self.assertEqual({row["unit_id"] for row in pool}, {"negative"})

    def test_header_alone_does_not_supply_relevance(self):
        units = (
            unit("old", "Initial review."),
            unit("other", "Edema: Seen today.", header="Edema"),
        )
        _, pool = self.pool(units, "What happened to the edema?")
        self.assertEqual(pool, ())

    def test_parent_order_and_exact_fit_are_preserved(self):
        units = (
            unit("old", "Initial review."),
            unit("high", "No edema. Documented left ankle edema during the visit."),
            unit("low", "Left ankle edema progressed."),
        )
        _, pool = self.pool(units, "Was left ankle edema reported?")
        self.assertEqual(len([row for row in pool if row["unit_id"] == "high"]), 2)
        score = {"high": 2, "low": 1}
        self.assertEqual(choose(pool, score, fits=lambda _: True)["unit_id"], "high")
        selected = choose(pool, score, fits=lambda row: len(row["text"]) < 12)
        self.assertEqual(selected["text"], "No edema.")
        self.assertIsNone(choose(pool, score, fits=lambda _: False))

    def test_foreign_patient_repeated_or_retained_parent_cannot_be_added(self):
        units = (unit("old", "Initial review."), unit("other", "No edema."))
        context = prepare_pair_query(units, "Did edema persist?", SOURCE)
        for omitted in (("old",), ("other", "other"), ("missing",)):
            with self.subTest(omitted=omitted):
                with self.assertRaisesRegex(ValueError, "UNIQUE_OMITTED_ORIGINAL"):
                    build_pair_pool(context, ("old",), candidate_parent_ids=omitted)
        with self.assertRaisesRegex(ValueError, "EXACT_ONE_PATIENT"):
            prepare_pair_query(
                units + (unit("foreign", "No edema.", patient="Q"),), "Did edema persist?", SOURCE
            )


if __name__ == "__main__":
    unittest.main()
