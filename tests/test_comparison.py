"""Fictional examples. No patient or model files are required."""

import unittest
from copy import deepcopy
from types import SimpleNamespace

from chatqa.adapter import build_messages, get_task, validate_sample
from chatqa.views import build_units
from comparison import fixed_sections
from engine.checks import actual_capacity, profile_pin
from engine.common import parse_json
from example import answers, example
from offline_scoring import evaluate
from paired import compare
from rag_compare.ranking import complete_ranking, fuse
from rag_compare.selection import SelectionInfeasible, Unit, select
from reader_match.records import eligible_sources
from relevance_anchor_native.sentence_window import choose
from xcart import prepare_request, strict_state_equal


class FixedSectionTests(unittest.TestCase):
    def setUp(self):
        self.sample, self.scores = example()
        self.gold = {"samples": [{"sample_id": "example", "answers": {"T001": "C", "T002": "A"}}]}

    def test_matched_sections_and_source_retention(self):
        original = deepcopy(self.sample)
        ids = tuple(u["unit_id"] for u in build_units(self.sample))
        for rank in ("C", "CR_RRF"):
            content, source = fixed_sections(self.sample, self.scores, len, ranking=rank)
            self.assertEqual(content.parents, ids)
            self.assertEqual(source.parents, ids)
            self.assertLess(content.trimmed_tokens, content.whole_tokens)
            self.assertNotIn("First red", content.trimmed)
            self.assertIn("Third green", content.trimmed)
            self.assertIn("Third green", source.trimmed)
            self.assertIn("Sixth violet", source.trimmed)
            self.assertEqual(content.whole, source.whole)
        self.assertEqual(original, self.sample)

    def test_foreign_patient_scores(self):
        self.scores["T001"]["sample_id"] = "other"
        with self.assertRaises(ValueError):
            fixed_sections(self.sample, self.scores, len)

    def test_no_reference_in_inference(self):
        self.sample["turns"][0]["gold"] = "C"
        with self.assertRaises(ValueError):
            validate_sample(self.sample)

    def test_current_evidence_and_own_prior_answer(self):
        messages = build_messages(self.sample, 1, ["B"], "CURRENT EVIDENCE")
        self.assertEqual([r["role"] for r in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[2]["content"], "B: second")
        self.assertEqual(str(messages).count("CURRENT EVIDENCE"), 1)
        self.assertNotIn("First red", str(messages))
        with self.assertRaises(ValueError):
            build_messages(self.sample, 1, [], "record")

    def test_failure_and_absence_stay_in_denominator(self):
        with self.assertRaises(ValueError):
            evaluate(
                [self.sample],
                self.gold,
                answers("C", {"execution_category": "INVALID_OUTPUT", "raw_output": "A"}),
            )
        for status in ["FAILED", "NOT_RUN"]:
            result = evaluate(
                [self.sample],
                self.gold,
                answers("C", {"execution_category": status, "raw_output": "A"}),
            )
            self.assertEqual(result["primary"]["joint_correct"], 0)
            self.assertEqual(result["primary"]["joint_denominator"], 1)
        self.assertEqual(evaluate([self.sample], self.gold, {})["primary"]["joint_correct"], 0)

    def test_strict_letter_and_joint_transition(self):
        a, b = answers("C", "A"), answers("C", " A")
        r = compare([self.sample], self.gold, a, b)
        self.assertEqual((r["joint_change"], r["rescued"], r["harmed"]), (-1, 0, 1))
        self.assertEqual(compare([self.sample], self.gold, b, a)["rescued"], 1)
        self.assertEqual(r["patient_mean_change_pp"]["estimate"], -100)

    def test_empty_or_nonfinite_rankings(self):
        with self.assertRaises(ValueError):
            complete_ranking({"x": float("nan")}, ["x"])
        with self.assertRaises(ValueError):
            fuse(iter([]), ["x"])
        with self.assertRaises(ValueError):
            fuse([["x", "x"]], ["x", "y"])
        self.assertEqual(complete_ranking({"x": 1, "y": 1}, ["y", "x"]), ["y", "x"])

    def test_short_section_no_change(self):
        self.assertEqual(choose("Intro. Two.", "n", "s", 0, 11, [0, 1]).text, "Intro. Two.")

    def test_budgets_and_no_silent_backfill(self):
        units = [Unit("a", "x", "aaaa", 0), Unit("b", "x", "b", 1)]

        def render(rows):
            return "|".join(u.text for u in rows)

        for cap in (4, 5):
            ans = select("C", units, {"a": 2, "b": 1}, render, len, cap)
            self.assertEqual(ans.selected_ids, ("a",))
        with self.assertRaises(SelectionInfeasible):
            select("C", units, {"a": 2, "b": 1}, render, len, 3, mandatory=["a"])
        with self.assertRaises(ValueError):
            actual_capacity(
                [1, 2, 3], task_input_cap=3, output_reserve=2, effective_context_limit=4
            )

    def test_reader_profiles(self):
        for name in ("MISTRAL7B", "GRANITE8B", "LLAMA31_8B", "QWEN3_4B"):
            profile = get_task().profile(name)
            self.assertEqual(len(profile["revision"]), 40)
            if name in ("MISTRAL7B", "GRANITE8B"):
                task = SimpleNamespace(
                    task="CHATQA",
                    profile=profile,
                    condition={"model": name},
                    input_cap=32752,
                    output_cap=16,
                    context_limit=32768,
                )
                self.assertEqual(profile_pin(task)["revision"], profile["revision"])


class QueryDateTests(unittest.TestCase):
    def test_query_cutoff_and_foreign_record(self):
        cutoff = "2000-01-01T00:00:00Z"
        record = {
            "patient_id": "example",
            "source_available_time": cutoff,
            "text": "Example record.",
        }
        notes = {
            "a": record,
            "b": dict(record, patient_id="other"),
            "c": dict(record, source_available_time="2000-01-02T00:00:00Z"),
        }
        self.assertEqual(list(eligible_sources(notes, "example", cutoff)), ["a"])
        query = {
            "scope": {"patient_id": "example"},
            "as_known_at": cutoff,
            "valid_at": cutoff,
            "query_id": "example",
            "query_mode": "set",
            "dimension": "insurance_coverage",
        }
        with self.assertRaises(ValueError):
            prepare_request(query, notes, [])
        messages, schema = prepare_request(query, {"a": record}, [])
        self.assertEqual(messages[0]["role"], "system")
        self.assertTrue(schema["$defs"]["answer"]["properties"]["supporting_ids"]["uniqueItems"])
        self.assertIn("Example record.", messages[1]["content"])

    def test_strict_state(self):
        state = {
            "dimension": "dimension",
            "knowledge_state": "unknown",
            "values": [],
            "alternatives": [],
            "uncertainty_reason": "unspecified",
        }
        self.assertTrue(strict_state_equal(state, state))
        self.assertFalse(strict_state_equal(dict(state, uncertainty_reason="missing"), state))
        self.assertFalse(strict_state_equal({}, state))
        with self.assertRaises(ValueError):
            parse_json('{"value":1,"value":2}')
