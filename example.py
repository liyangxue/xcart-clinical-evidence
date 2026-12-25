"""Run a two-turn example with artificial text and hand-assigned scores."""

import hashlib
import json

from chatqa.views import build_units
from comparison import fixed_sections
from paired import compare


def example():
    text = (
        "Notebook: First red line. Second blue line. Third green line. Fourth amber line. "
        "Fifth cyan line. Sixth violet line. Seventh grey line.\n"
        "Appendix: A small square. A dark circle. A thin mark. Four pages. Two rows."
    )
    sample = {
        "sample_id": "example",
        "category": "stationery",
        "note_count": 1,
        "notes": [
            {
                "note_num": 1,
                "chartdate": "2000-01-01",
                "storetime": "2000-01-02",
                "source_id": "example-note",
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        ],
        "turns": [],
    }
    for i, (role, question) in enumerate(
        [
            ("content", "Which line is green?"),
            ("source", "Which part mentions the sixth violet line?"),
        ],
        1,
    ):
        sample["turns"].append(
            dict(
                turn_id=f"T{i:03}",
                turn_order=i,
                turn_index=1,
                turn_type=role,
                question=question,
                options=dict(
                    zip(
                        "ABCDE",
                        ["first", "second", "third", "fourth", "fifth"]
                        if role == "content"
                        else ["Notebook", "Appendix", "Both", "Neither", "Unclear"],
                        strict=True,
                    )
                ),
            )
        )
    ids = [u["unit_id"] for u in build_units(sample)]
    scores = {
        turn["turn_id"]: {
            "sample_id": "example",
            "turn_id": turn["turn_id"],
            "dense_scores": {k: i for i, k in enumerate(ids)},
            "rerank_scores": {k: -i for i, k in enumerate(ids)},
        }
        for turn in sample["turns"]
    }
    return sample, scores


def answers(content, source):
    return {"example": {"T001": content, "T002": source}}


def main():
    sample, scores = example()
    for ranking in ("C", "CR_RRF"):
        for turn in fixed_sections(sample, scores, len, ranking=ranking):
            print(ranking, turn.turn_id, turn.parents)
            print("Whole", turn.whole)
            print("Trimmed", turn.trimmed)
    gold = {"samples": [{"sample_id": "example", "answers": {"T001": "C", "T002": "A"}}]}
    result = compare([sample], gold, answers("C", "A"), answers("C", "B"))
    print("Illustrative answers only")
    print(json.dumps({k: v for k, v in result.items() if k != "patient_mean_change_pp"}, indent=2))


if __name__ == "__main__":
    main()
