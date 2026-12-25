"""Outcome-stratified selection and sentence visibility for the exploratory audit."""

import hashlib
import re


def require(check, reason):
    if not check:
        raise ValueError(reason)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def method(ranker, arm):
    return ranker + ("_FIXED_PARENT_CROP" if arm == "clip" else "")


def cell(model, ranker, arm):
    return f"CHATQA--{model}--PAIR--{method(ranker, arm)}--E4096--NNONE"


def pair_rows(analysis, model, ranker, arm):
    rows = analysis["chatqa_scores"][cell(model, ranker, arm)]["rows"]
    patients = {}
    for row in rows:
        patients.setdefault(row["sample_id"], []).append(row)
    pairs = {}
    for patient, turns in patients.items():
        ordered = sorted(turns, key=lambda row: row["turn_order"])
        require(len(ordered) % 2 == 0, "Complete patient pairs required")
        for content, source in zip(ordered[::2], ordered[1::2], strict=True):
            require(
                content["turn_type"] == "content"
                and source["turn_type"] == "source"
                and source["turn_order"] == content["turn_order"] + 1,
                "Adjacent native content/source pair required",
            )
            key = (patient, content["turn_id"], source["turn_id"])
            require(key not in pairs, "Duplicate pair")
            pairs[key] = (content, source)
    require(len(patients) == 40 and len(pairs) == 341, "Frozen cohort size changed")
    return pairs


def hash_fields(*fields):
    return sha("\x1f".join(fields).encode())


def labels(protocol, model, ranker, patient, turn_id):
    swapped = int(hash_fields(protocol["seed"], model, ranker, patient, turn_id), 16) & 1
    return {"A": "clip" if swapped else "whole", "B": "whole" if swapped else "clip"}


def select(protocol, scored):
    selected = []
    eligibility = []
    for model in protocol["models"]:
        for ranker in protocol["rankers"]:
            whole = pair_rows(scored["whole"], model, ranker, "whole")
            clip = pair_rows(scored["clip"], model, ranker, "clip")
            require(whole.keys() == clip.keys(), "Frozen pair identities differ")
            candidates = {stratum: [] for stratum in protocol["strata_in_selection_order"]}
            for key, whole_rows in whole.items():
                clip_rows = clip[key]
                require(
                    [r["expected_letter"] for r in whole_rows]
                    == [r["expected_letter"] for r in clip_rows],
                    "Endpoint labels differ",
                )
                a = tuple(row["strict_letter_correct"] for row in whole_rows)
                b = tuple(row["strict_letter_correct"] for row in clip_rows)
                if whole_rows[0]["turn_order"] == 1 and a[0] and not b[0]:
                    candidates["first_content_harm"].append(key)
                category = {
                    (True, False): "joint_harm",
                    (False, True): "joint_rescue",
                    (True, True): "joint_both_correct",
                    (False, False): "joint_both_wrong",
                }[all(a), all(b)]
                candidates[category].append(key)
            used_patients, used_keys = set(), set()
            for stratum, eligible in candidates.items():
                ranked = sorted(
                    (hash_fields(protocol["seed"], model, ranker, stratum, *key), key)
                    for key in eligible
                    if key not in used_keys
                )
                unused = [candidate for candidate in ranked if candidate[1][0] not in used_patients]
                choices = unused or ranked
                detail = {
                    "model": model,
                    "ranker": ranker,
                    "stratum": stratum,
                    "eligible": len(eligible),
                    "status": "EMPTY" if not choices else "SELECTED",
                }
                if choices:
                    hash_key, key = choices[0]
                    detail["audit_id"] = f"CQ{len(selected) + 1:02}"
                    used_keys.add(key)
                    used_patients.add(key[0])
                    selected.append(
                        {
                            **detail,
                            "sample_id": key[0],
                            "content_turn_id": key[1],
                            "source_turn_id": key[2],
                            "rank_sha256": hash_key,
                            "patient_repeat_fallback": not bool(unused),
                        }
                    )
                eligibility.append(detail)
    return selected, eligibility


def sentence_index(native, sample, selected, sentence_spans):
    """Split on source line boundaries, then apply the frozen source sentence splitter."""
    units = {row["unit_id"]: row for row in native.build_units(sample)}
    output = []
    for unit_id in selected:
        unit = units[unit_id]
        for line in re.finditer(r"[^\r\n]+", unit["text"]):
            if not line.group().strip():
                continue
            for start, end in sentence_spans(line.group()):
                sentence = line.group()[start:end]
                left = unit["start_char"] + line.start() + start
                right = unit["start_char"] + line.start() + end
                require(
                    unit["text"][left - unit["start_char"] : right - unit["start_char"]]
                    == sentence,
                    "Sentence does not match native source coordinates",
                )
                output.append(
                    {
                        "sentence_id": f"S{len(output) + 1:03}",
                        "source_id": unit["source_id"],
                        "parent_id": unit_id,
                        "note_num": unit["note_num"],
                        "date": unit["chartdate"],
                        "header": unit["header"],
                        "start": left,
                        "end": right,
                        "sha256": sha(sentence.encode()),
                        "text": sentence,
                    }
                )
    return output


def intervals(row, arm, units):
    if arm == "clip":
        return {
            key: [
                (span["start_char"], span["end_char"])
                for span in row["displayed_spans"]
                if span["parent_id"] == key
            ]
            for key in row["selected_units"]
        }
    return {
        key: [(units[key]["start_char"], units[key]["end_char"])] for key in row["selected_units"]
    }


def intersection(sentence, span_map):
    return [
        [max(start, sentence["start"]), min(end, sentence["end"])]
        for start, end in span_map.get(sentence["parent_id"], ())
        if max(start, sentence["start"]) < min(end, sentence["end"])
    ]
