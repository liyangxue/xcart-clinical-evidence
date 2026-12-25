"""Offline-only original-letter MCQ scoring and declared exact-text diagnostics.

Gold is an explicit separate argument. This module is not imported by the
adapter, history renderer or session engine, and never runs a model/judge.
"""

from __future__ import annotations

from collections import Counter

from chatqa.adapter import LETTERS, digest, parse_answer, validate_sample


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def evaluate(samples, gold_document, outputs):
    """Outputs are {sample_id: {turn_id: raw_string_or_telemetry_dict}}.

    Missing/failed/invalid predictions stay in the fixed turn denominator.
    Only completed exact A-E can match. Original gold is never changed.
    """
    inputs_before = digest({"samples": samples, "gold": gold_document, "outputs": outputs})
    if not isinstance(samples, list) or not samples:
        raise ValueError("NONEMPTY_FIXED_PUBLIC_COHORT_REQUIRED")
    for sample in samples:
        validate_sample(sample)
    identifiers = [sample["sample_id"] for sample in samples]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("UNIQUE_PATIENT_CONVERSATIONS_REQUIRED")
    gold_rows = gold_document.get("samples") if isinstance(gold_document, dict) else None
    if not isinstance(gold_rows, list):
        raise ValueError("EXPLICIT_SEPARATE_GOLD_SAMPLES_REQUIRED")
    gold = {row["sample_id"]: row["answers"] for row in gold_rows}
    if len(gold) != len(gold_rows) or set(gold) != set(identifiers):
        raise ValueError("EXACT_FIXED_GOLD_COHORT_REQUIRED")
    if not isinstance(outputs, dict) or set(outputs) - set(identifiers):
        raise ValueError("FOREIGN_OUTPUT_PATIENT_FORBIDDEN")
    rows, patient_rows = [], []
    for sample in samples:
        sid = sample["sample_id"]
        turns = sample["turns"]
        if set(gold[sid]) != {turn["turn_id"] for turn in turns} or any(
            letter not in LETTERS for letter in gold[sid].values()
        ):
            raise ValueError("EXACT_ORIGINAL_GOLD_TURN_LABELS_REQUIRED")
        patient_outputs = outputs.get(sid, {})
        if not isinstance(patient_outputs, dict) or set(patient_outputs) - set(gold[sid]):
            raise ValueError("FOREIGN_OUTPUT_TURN_FORBIDDEN")
        sample_rows = []
        prior_wrong, first_error = 0, None
        for turn in turns:
            tid, index = turn["turn_id"], turn["turn_order"]
            supplied = patient_outputs.get(tid)
            if isinstance(supplied, dict):
                status = supplied.get("execution_category", "COMPLETED")
                raw = supplied.get("raw_output")
            else:
                status, raw = ("NOT_RUN" if tid not in patient_outputs else "COMPLETED"), supplied
            if status == "INVALID_OUTPUT" and parse_answer(raw) is not None:
                raise ValueError("Output marked invalid contains a valid answer letter")
            completed = status in ("COMPLETED", "VALID_OUTPUT", "INVALID_OUTPUT")
            predicted = parse_answer(raw) if completed else None
            category = "VALID_OUTPUT" if predicted else "INVALID_OUTPUT" if completed else status
            correct_letter = gold[sid][tid]
            strict = completed and predicted == correct_letter
            equivalent = bool(
                completed
                and predicted is not None
                and turn["options"][predicted] == turn["options"][correct_letter]
            )
            ambiguous = (
                sum(value == turn["options"][correct_letter] for value in turn["options"].values())
                > 1
            )
            row = {
                "sample_id": sid,
                "turn_id": tid,
                "turn_order": index,
                "turn_index": turn["turn_index"],
                "turn_type": turn["turn_type"],
                "execution_category": category,
                "predicted_letter": predicted,
                "expected_letter": correct_letter,
                "strict_letter_correct": bool(strict),
                "exact_choice_text_equivalent_diagnostic": equivalent,
                "duplicate_correct_choice_text_registered": ambiguous,
                "prior_incorrect_or_unexecuted_turns": prior_wrong,
                "after_prior_error": bool(prior_wrong),
            }
            if not strict:
                prior_wrong += 1
                if first_error is None:
                    first_error = index
            rows.append(row)
            sample_rows.append(row)
        content = [row for row in sample_rows if row["turn_type"] == "content"]
        source = [row for row in sample_rows if row["turn_type"] == "source"]
        pairs = []
        for content_row, source_row in zip(content, source, strict=True):
            if content_row["turn_index"] != source_row["turn_index"]:
                raise ValueError("COMPLETE_ORIGINAL_CONTENT_SOURCE_PAIR_REQUIRED")
            pairs.append(
                {
                    "turn_index": content_row["turn_index"],
                    "content_correct": content_row["strict_letter_correct"],
                    "source_correct": source_row["strict_letter_correct"],
                    "joint_correct": content_row["strict_letter_correct"]
                    and source_row["strict_letter_correct"],
                    "source_text_equivalent_diagnostic": source_row[
                        "exact_choice_text_equivalent_diagnostic"
                    ],
                }
            )
        patient_rows.append(
            {
                "sample_id": sid,
                "category": sample["category"],
                "note_count": sample["note_count"],
                "turns": len(sample_rows),
                "pairs": pairs,
                "content_correct": sum(row["strict_letter_correct"] for row in content),
                "source_correct": sum(row["strict_letter_correct"] for row in source),
                "joint_correct": sum(pair["joint_correct"] for pair in pairs),
                "content_accuracy": _ratio(
                    sum(row["strict_letter_correct"] for row in content), len(content)
                ),
                "source_accuracy": _ratio(
                    sum(row["strict_letter_correct"] for row in source), len(source)
                ),
                "joint_accuracy": _ratio(sum(pair["joint_correct"] for pair in pairs), len(pairs)),
                "all_content_correct": all(row["strict_letter_correct"] for row in content),
                "all_source_correct": all(row["strict_letter_correct"] for row in source),
                "whole_conversation_correct": all(
                    row["strict_letter_correct"] for row in sample_rows
                ),
                "first_incorrect_or_unexecuted_turn": first_error,
                "incorrect_or_unexecuted_turns": prior_wrong,
            }
        )
    content_rows = [row for row in rows if row["turn_type"] == "content"]
    source_rows = [row for row in rows if row["turn_type"] == "source"]
    pairs = [pair for patient in patient_rows for pair in patient["pairs"]]
    correct_content_pairs = [pair for pair in pairs if pair["content_correct"]]
    incorrect_content_pairs = [pair for pair in pairs if not pair["content_correct"]]
    after_error = [row for row in rows if row["after_prior_error"]]
    report = {
        "status": "OFFLINE_NATIVE_MCQ_FIXED_DENOMINATOR_NOT_CLINICAL_RELABEL",
        "patients": len(samples),
        "turns": len(rows),
        "content_source_pairs": len(pairs),
        "primary": {
            "content_correct": sum(row["strict_letter_correct"] for row in content_rows),
            "content_denominator": len(content_rows),
            "source_correct": sum(row["strict_letter_correct"] for row in source_rows),
            "source_denominator": len(source_rows),
            "joint_correct": sum(pair["joint_correct"] for pair in pairs),
            "joint_denominator": len(pairs),
        },
        "conditional_source_given_content_correct": {
            "correct": sum(pair["source_correct"] for pair in correct_content_pairs),
            "denominator": len(correct_content_pairs),
            "accuracy": _ratio(
                sum(pair["source_correct"] for pair in correct_content_pairs),
                len(correct_content_pairs),
            ),
        },
        "source_correct_while_content_wrong": sum(
            pair["source_correct"] for pair in incorrect_content_pairs
        ),
        "after_prior_error": {
            "turns": len(after_error),
            "correct": sum(row["strict_letter_correct"] for row in after_error),
        },
        "execution_counts": dict(Counter(row["execution_category"] for row in rows)),
        "sample_level_mean": {
            kind: sum(patient[kind + "_accuracy"] for patient in patient_rows) / len(patient_rows)
            for kind in ("content", "source", "joint")
        },
        "sample_level_all_correct": {
            "content": sum(patient["all_content_correct"] for patient in patient_rows),
            "source": sum(patient["all_source_correct"] for patient in patient_rows),
            "conversation": sum(patient["whole_conversation_correct"] for patient in patient_rows),
            "denominator": len(patient_rows),
        },
        "known_ambiguity_diagnostic": {
            "registered_turns": sum(
                row["duplicate_correct_choice_text_registered"] for row in rows
            ),
            "strict_correct_on_registered": sum(
                row["strict_letter_correct"]
                for row in rows
                if row["duplicate_correct_choice_text_registered"]
            ),
            "exact_text_correct_on_registered": sum(
                row["exact_choice_text_equivalent_diagnostic"]
                for row in rows
                if row["duplicate_correct_choice_text_registered"]
            ),
            "main_gold_modified": False,
            "normalization_or_semantic_judge_used": False,
        },
        "rows": rows,
        "patient_rows": patient_rows,
        "gold_sha256": digest(gold_document),
        "public_inputs_sha256": digest(samples),
        "model_loads": 0,
        "forwards": 0,
        "generations": 0,
        "teacher_or_judge_calls": 0,
    }
    if inputs_before != digest({"samples": samples, "gold": gold_document, "outputs": outputs}):
        raise ValueError("OFFLINE_INPUTS_MUTATED")
    report["input_bytes_or_objects_unchanged"] = True
    return report
