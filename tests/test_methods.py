"""Numerical and input-boundary checks with invented records."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from audit import intersection, sentence_index
from chatqa import views
from chatqa.auxiliary import PINS
from comparison import fixed_sections, rank_sections
from example import example
from paired import cluster_interval
from rag_compare.assets import MEDCPT_PINS
from rag_compare.budget import RequestLimits, measure_request
from rag_compare.ranking import method_scores
from relevance_anchor_native.prototype import rrf
from relevance_anchor_native.sentence_window import sentence_spans
from runtime.auxiliary import AUTHORED, validate_forward


class MethodTests(unittest.TestCase):
    def test_two_stage_rank_fusion(self):
        sample, _ = example()
        parents = views.build_units(sample)
        order = [p["unit_id"] for p in parents]
        dense = dict.fromkeys(order, 0.0)
        rerank = dict(zip(order, range(len(order)), strict=True))
        query = "green"
        lexical = {order[0]: 1.0, order[1]: 0.0}
        scores = method_scores(
            lexical=lexical, dense=dense, multigranularity=lexical, reranker=rerank, order=order
        )
        hybrid = rank_sections(parents, query, dense)
        self.assertEqual(hybrid, scores["C"])
        self.assertEqual(hybrid[order[0]], 2 / 61)
        self.assertEqual(rank_sections(parents, query, dense, rerank), rrf(order, hybrid, rerank))
        with self.assertRaises(ValueError):
            rank_sections(parents, query, dense, {order[1]: 1})

    def test_offsets_are_half_open(self):
        sample, _ = example()
        sections = views.build_units(sample)
        sentences = sentence_index(views, sample, [p["unit_id"] for p in sections], sentence_spans)
        self.assertTrue(sentences)
        for s in sentences:
            self.assertEqual(sample["notes"][0]["text"][s["start"] : s["end"]], s["text"])
            self.assertEqual(intersection(s, {s["parent_id"]: [(s["end"], s["end"] + 1)]}), [])
            self.assertEqual(
                intersection(s, {s["parent_id"]: [(s["start"], s["end"])]}),
                [[s["start"], s["end"]]],
            )

    def test_reranker_score_must_match_both_logits(self):
        row = dict(
            component="R",
            evidence_kind=AUTHORED,
            forward_calls=0,
            physical_generations=0,
            elapsed_seconds=0.0,
            no_logit=0.0,
            yes_logit=0.0,
            score=0.5,
            yes_token_id=9693,
            no_token_id=2152,
        )
        self.assertEqual(validate_forward("R", row)["score"], 0.5)
        for change in [dict(score=0.51), dict(yes_token_id=2152), dict(forward_calls=1)]:
            with self.assertRaises(ValueError):
                validate_forward("R", dict(row, **change))

    def test_embedding_revisions(self):
        for key, pin in MEDCPT_PINS.items():
            self.assertEqual(PINS[key], (pin["model_id"], pin["revision"]))

    def test_input_and_evidence_are_different_measures(self):
        counter = SimpleNamespace(
            encode=lambda text, **kwargs: list(range(len(text))),
            apply_chat_template=lambda messages, **kwargs: list(range(15)),
        )
        args = dict(
            messages=[{"role": "user", "content": "Read: note"}],
            record_text="note",
            reference_tokenizer=counter,
            model_tokenizer=counter,
            model_profile={},
            limits=RequestLimits(15, 2, 17),
            evidence_cap=4,
        )
        item = measure_request(**args)
        self.assertEqual(
            (
                item.evidence_reference_tokens,
                item.complete_input_tokens,
                item.reserved_context_tokens,
            ),
            (4, 15, 17),
        )
        for change in [
            dict(evidence_cap=3),
            dict(limits=RequestLimits(15, 2, 16)),
            dict(record_text="new"),
        ]:
            with self.assertRaises(ValueError):
                measure_request(**dict(args, **change))

    def test_fixed_reference_limits(self):
        sample, scores = example()
        with self.assertRaises(ValueError):
            fixed_sections(sample, scores, len, ranking="FULL")
        with self.assertRaises(ValueError):
            fixed_sections(sample, {}, len)
        for key in ("QWEN3_4B", "LLAMA31_8B", "GRANITE8B", "MISTRAL7B"):
            profile = json.loads(
                (
                    Path(__file__).resolve().parents[1] / "config" / "profiles" / f"{key}.json"
                ).read_text()
            )
            self.assertRegex(profile["revision"], r"^[0-9a-f]{40}$")
            self.assertNotIn("local_model_path", profile)

    def test_bootstrap_is_reproducible(self):
        d = {"x": -1.0, "y": 0.0, "z": 2.0}
        self.assertEqual(cluster_interval(d), cluster_interval(d))
        with self.assertRaises(ValueError):
            cluster_interval({"x": float("nan")})
