"""One gold-free original-span pool for ranking and qualifier prioritization."""

import math
import re
from dataclasses import dataclass, field

POLICY_ID = "source_supplement_exact_sentence_pool_v1"
_ABBREVIATIONS = frozenset(
    "dr mr mrs ms prof sr jr st vs etc fig no qd bid tid po us e.g i.e mg ml".split()
)
_SENTENCE_BOUNDARY = re.compile(r'[.!?]["”’\x27)]*\s+(?=[A-Z0-9"“(\[])')
_FINAL_WORD = re.compile(r"([A-Za-z][A-Za-z.]*)\.$")
_DEPENDENT_START = re.compile(
    r"^(?:however\b|nevertheless\b|otherwise\b|therefore\b|thereafter\b|"
    r"then\b|instead\b|in that case\b|this\b|these\b|it\b|they\b)",
    re.I,
)
_TYPED_FAMILIES = frozenset(
    ("EXPLICIT_CUE", "EXPLICIT_DATE_FIELD", "LOCAL_EVENT_DATE", "NUMBER_WITH_UNIT")
)


def _features():
    from . import features

    return features


def _trim(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def sentence_ranges(text):
    """Return contiguous, exact sentence ranges, merging ambiguous boundaries."""
    if not isinstance(text, str) or not text:
        raise ValueError("NONEMPTY_ORIGINAL_SECTION_TEXT_REQUIRED")
    result = []
    start = 0
    for match in _SENTENCE_BOUNDARY.finditer(text):
        punctuation = match.start()
        if text[punctuation] == ".":
            word = _FINAL_WORD.search(text, max(0, punctuation - 40), punctuation + 1)
            token = word.group(1).casefold() if word else ""
            if token in _ABBREVIATIONS or len(token) == 1 or "." in token:
                continue
        stop = match.end()
        first, last = _trim(text, start, stop)
        section = text[first:last]
        if section.count("(") > section.count(")") or section.count("[") > section.count("]"):
            continue
        if first < last:
            result.append((first, last))
        start = stop
    first, last = _trim(text, start, len(text))
    if first < last:
        result.append((first, last))
    return tuple(result)


def _explicit_field_qualifier(value):
    features = _features()
    if features.NUMBER.search(value) or features.DATE.search(value):
        return True
    return any(cue in value.split() for cue in features.CUE_CLASSES)


def _witness_signature(witness):
    family = witness["family"]
    if family not in _TYPED_FAMILIES and (
        family != "EXPLICIT_FIELD" or not _explicit_field_qualifier(witness["value"])
    ):
        return None
    return tuple(witness[key] for key in ("anchor", "family", "label", "value"))


def _check_unit(unit):
    required = (
        "unit_id",
        "source_id",
        "sample_id",
        "note_num",
        "chartdate",
        "header",
        "start_char",
        "end_char",
        "text",
    )
    if any(key not in unit for key in required):
        raise ValueError("EXACT_ORIGINAL_SECTION_IDENTITY_REQUIRED")
    start, end, text = (unit[key] for key in ("start_char", "end_char", "text"))
    if not (
        type(start) is int
        and type(end) is int
        and 0 <= start < end
        and isinstance(text, str)
        and len(text) == end - start
    ):
        raise ValueError("EXACT_ORIGINAL_SECTION_CHARACTER_RANGE_REQUIRED")


@dataclass
class _QueryEvidence:
    units: dict
    query: str
    anchors: frozenset
    witness_cache: dict = field(default_factory=dict)
    window_cache: dict = field(default_factory=dict)

    def witnesses(self, uid):
        if uid not in self.witness_cache:
            text = self.units[uid]["text"]
            signatures = []
            if self.anchors.intersection(_features().normalized_words(text)):
                for witness in _features().extract_witnesses(text, self.query):
                    signature = _witness_signature(witness)
                    if signature is not None:
                        scope = _trim(
                            text, witness["clause_start_char"], witness["clause_end_char"]
                        )
                        signatures.append((signature, *scope))
            self.witness_cache[uid] = tuple(signatures)
        return self.witness_cache[uid]

    def windows(self, uid):
        if uid not in self.window_cache:
            unit = self.units[uid]
            text = unit["text"]
            witnesses = self.witnesses(uid)
            windows = []
            seen = set()
            sentences = sentence_ranges(text)
            for index, (start, end) in enumerate(sentences):
                clause = text[start:end]
                title = unit["header"] + ":"
                content = (
                    clause[len(title) :].lstrip()
                    if not index and clause.startswith(title)
                    else clause
                )
                anchors = self.anchors.intersection(_features().normalized_words(content))
                if not anchors:
                    continue
                if _DEPENDENT_START.match(content):
                    if not index:
                        continue
                    start = sentences[index - 1][0]
                if index + 1 < len(sentences):
                    next_start, next_end = sentences[index + 1]
                    if _DEPENDENT_START.match(text[next_start:next_end]):
                        end = next_end
                if (start, end) in seen:
                    continue
                seen.add((start, end))
                qualifiers = tuple(
                    sorted(
                        {signature for signature, lo, hi in witnesses if start <= lo <= hi <= end}
                    )
                )
                windows.append(
                    {
                        **{
                            key: unit[key]
                            for key in (
                                "unit_id",
                                "source_id",
                                "sample_id",
                                "note_num",
                                "chartdate",
                                "header",
                            )
                        },
                        "start_char": unit["start_char"] + start,
                        "end_char": unit["start_char"] + end,
                        "text": text[start:end],
                        "qualifiers": qualifiers,
                        "query_anchor_count": len(anchors),
                    }
                )
            self.window_cache[uid] = tuple(windows)
        return self.window_cache[uid]


def prepare_query(units, query):
    """Bind one patient's unchanged public sections and one public query."""
    by_id = {}
    patients = set()
    for unit in units:
        _check_unit(unit)
        uid = unit["unit_id"]
        if uid in by_id:
            raise ValueError("DUPLICATE_ORIGINAL_SECTION")
        by_id[uid] = unit
        patients.add(unit["sample_id"])
    if len(patients) != 1:
        raise ValueError("EXACT_ONE_PATIENT_SPAN_DOMAIN_REQUIRED")
    return _QueryEvidence(by_id, query, _features().query_anchors(query))


def _rank_key(span):
    return (
        -span["query_anchor_count"],
        len(span["text"]),
        span["start_char"],
        span["end_char"],
    )


def _qualifier_key(span):
    return -len(span["new_qualifiers"]), *_rank_key(span)


def build_pool(
    units, baseline_ids, query, *, token_count=None, prepared=None, candidate_parent_ids=None
):
    """Expose at most the rank-favored and qualifier-favored spans per omitted section.

    The shared pool is created before selecting a ranking arm. A candidate can
    carry only an explicit query-bound literal qualifier absent from the complete
    baseline, never an inferred absence or a reference-answer-derived label.
    """
    context = prepared if prepared is not None else prepare_query(units, query)
    if context.query != query:
        raise ValueError("PREPARED_SPAN_QUERY_CHANGED")
    known = set(baseline_ids)
    if not known <= context.units.keys():
        raise ValueError("BASELINE_SECTION_OUTSIDE_ORIGINAL_PATIENT")
    eligible = context.units.keys() - known
    if candidate_parent_ids is not None:
        candidates = set(candidate_parent_ids)
        if not candidates <= eligible:
            raise ValueError("CANDIDATE_MUST_BE_AN_OMITTED_ORIGINAL_SECTION")
        eligible = candidates
    if not eligible or not context.anchors:
        return ()
    existing = {signature for uid in known for signature, _, _ in context.witnesses(uid)}
    pool = []
    for uid in context.units:
        if uid not in eligible:
            continue
        windows = context.windows(uid)
        if not windows:
            continue
        rows = [
            {
                **window,
                "new_qualifiers": tuple(q for q in window["qualifiers"] if q not in existing),
            }
            for window in windows
        ]
        rank_span = min(rows, key=_rank_key)
        qualified = [row for row in rows if row["new_qualifiers"]]
        qualified_span = min(qualified, key=_qualifier_key) if qualified else rank_span
        pool.append(rank_span)
        if qualified_span != rank_span:
            pool.append(qualified_span)
    if token_count is not None:
        for span in pool:
            span["raw_tokens"] = token_count(span["text"])
    return tuple(pool)


def span_identity(span):
    return span["unit_id"], span["start_char"], span["end_char"]


def choose(pool, parent_scores, *, fits, qualify=False, parent_order=None):
    """Pick one fitting span using a frozen parent score and stable public ties."""
    candidates = [row for row in pool if not qualify or row["new_qualifiers"]]
    if not candidates:
        return None
    order = parent_scores if parent_order is None else parent_order
    position = {uid: index for index, uid in enumerate(order)}
    for row in candidates:
        uid = row["unit_id"]
        score = parent_scores.get(uid)
        if type(score) not in (int, float) or not math.isfinite(score) or uid not in position:
            raise ValueError("FINITE_FROZEN_PARENT_SCORE_REQUIRED")

    def sort_key(row):
        uid = row["unit_id"]
        parent_key = (-parent_scores[uid], position[uid])
        if qualify:
            return -len(row["new_qualifiers"]), *parent_key, *_rank_key(row)
        return *parent_key, *_rank_key(row)

    return next((row for row in sorted(candidates, key=sort_key) if fits(row)), None)
