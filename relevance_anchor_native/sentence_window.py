"""Find an original sentence and its immediate neighbors within a section."""

import re

from .prototype import Excerpt

ABBREVIATIONS = frozenset(
    (
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "fig",
        "no",
        "q.d",
        "b.i.d",
        "t.i.d",
        "p.o",
        "u.s",
    )
)


def sentence_spans(text):
    if not isinstance(text, str) or not text:
        raise ValueError("NONEMPTY_ORIGINAL_STRING_REQUIRED")
    spans = []
    start = 0
    for match in re.finditer(r'[.!?]\s+(?=[A-Z0-9"(\[])', text):
        punctuation = match.start()
        if text[punctuation] == ".":
            word = re.search(r"([A-Za-z][A-Za-z.]*)\.$", text[: punctuation + 1])
            token = word.group(1).casefold() if word else ""
            if token in ABBREVIATIONS or len(token) == 1 or "." in token:
                continue
        if text[start : punctuation + 1].strip():
            spans.append((start, punctuation + 1))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def choose(source_text, source_id, parent_id, parent_start, parent_end, scores):
    if not (
        type(parent_start) is int
        and type(parent_end) is int
        and 0 <= parent_start < parent_end <= len(source_text)
    ):
        raise ValueError("EXACT_PARENT_CHARACTER_RANGE_REQUIRED")
    text = source_text[parent_start:parent_end]
    spans = sentence_spans(text)
    if len(scores) != len(spans):
        raise ValueError("EXACT_PUBLIC_SENTENCE_SCORE_COUNT_REQUIRED")
    import math

    if any(type(score) not in (int, float) or not math.isfinite(score) for score in scores):
        raise ValueError("FINITE_PUBLIC_SENTENCE_SCORES_REQUIRED")
    if len(spans) <= 3 or max(scores) <= 0:
        a, b, status = parent_start, parent_end, "WHOLE_PARENT_FALLBACK"
    else:
        best = max(range(len(spans)), key=lambda index: (scores[index], -index))
        a = parent_start + spans[max(0, best - 1)][0]
        b = parent_start + spans[min(len(spans) - 1, best + 1)][1]
        status = "QUERY_LOCAL_COMPLETE_SENTENCE_WINDOW"
    return Excerpt(source_id, parent_id, parent_start, parent_end, a, b, source_text[a:b], status)
