"""Conservative query-local literal witnesses, never clinical truth labels.

Only explicit key/value or immediately local concept/quantity/cue bindings
are compared. Unknown scope falls back to ordinary semantic coverage. IDs,
whole-document dates and text hashes never become grouping features.
"""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation

VERSION = "query_bound_literal_witnesses_v3"
STOP = frozenset(
    "a an the and or of to in on at by with for from as is are was were be been being this that these those it its what which when where why how did does do has have had who whose patient patients note notes source sources section sections record records question following according mentioned documented recorded clinical archive archived narrative observation observations account object context mode query values value known requested concept code codes reference treatment course history".split()
)
DATE_WORDS = frozenset(
    {
        "date",
        "time",
        "calendar",
        "chartdate",
        "calendardate",
        "document",
        "available",
        "availability",
    }
)
IDENTIFIER_WORDS = frozenset({"id", "mrn", "patient", "source", "note", "name", "identifier"})
WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-\'][A-Za-z0-9]+)*")
CLAUSE = re.compile(r"[.!?](?=\s|$)|[;\n]+")
NUMBER = re.compile(
    r"(?<![\w.])(?P<number>[+-]?\d+(?:\.\d+)?)\s*(?P<unit>mg/dl|g/dl|mmol/l|meq/l|mcg|mg|kg|ml|mmhg|cm|mm|cgy|gy|bpm|fractions?|fx|%)(?!\w)",
    re.I,
)
DATE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b")
KEY_VALUE = re.compile(r"^\s*(?P<key>[A-Za-z][A-Za-z0-9 _/-]{0,65}):\s*(?P<value>[^\n]+?)\s*$")
CUE_CLASSES = {
    "NEGATIVE": (
        r"not\s+present",
        r"negative\s+for",
        r"absence\s+of",
        r"no",
        r"not",
        r"denies",
        r"denied",
        r"without",
        r"absent",
    ),
    "UNCERTAIN": (
        r"possible",
        r"possibly",
        r"suspected",
        r"uncertain",
        r"indeterminate",
        r"unclear",
    ),
    "EXPLICIT_UNKNOWN": (r"unknown",),
    "EXPLICIT_POSITIVE": (r"positive\s+for", r"present", r"confirmed"),
    "CONDITIONAL_IF": (r"if",),
    "CONDITIONAL_UNLESS": (r"unless",),
    "CONDITIONAL_CONTINGENT": (r"contingent\s+on",),
}
CUE_PATTERNS = {
    name: re.compile(r"\b(?:" + "|".join(words) + r")\b", re.I)
    for name, words in CUE_CLASSES.items()
}
ALL_CUES = re.compile(
    r"\b(?:" + "|".join(word for values in CUE_CLASSES.values() for word in values) + r")\b", re.I
)
AMBIGUOUS_NEGATED_CUE = re.compile(
    r"\bnot\s+(?:possible|possibly|suspected|uncertain|unknown|indeterminate|unclear|confirmed|no|without|absent|negative\s+for)\b",
    re.I,
)
BOUNDARY = re.compile(r"\b(?:and|or|but|however|although|whereas|while)\b|[,;:]", re.I)


def normalized_words(text):
    """Case/camel/underscore normalization shared by query and explicit keys."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ")
    return tuple(w.group().casefold() for w in WORD.finditer(text))


def query_anchors(query):
    if not isinstance(query, str):
        raise ValueError("PUBLIC_QUERY_STRING_REQUIRED")
    return frozenset(
        w for w in normalized_words(query) if len(w) > 1 and w not in STOP and w not in DATE_WORDS
    )


def _number(text):
    try:
        value = Decimal(text)
        if value == 0:
            return "0"
        return format(value.normalize(), "f")
    except InvalidOperation as exc:
        raise ValueError("EXPLICIT_FINITE_DECIMAL_REQUIRED") from exc


def _unit(text):
    value = text.casefold()
    return {"fraction": "fraction", "fractions": "fraction", "fx": "fraction"}.get(value, value)


def _normalize_value(text):
    value = " ".join(text.casefold().split()).rstrip(".!?")
    number = NUMBER.fullmatch(value)
    if number:
        return _number(number["number"]) + " " + _unit(number["unit"])
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
        return _number(value)
    # A negated uncertainty/confirmation is not the corresponding affirmative
    # cue. Preserve it literally for explicit fields; narrative scope below
    # remains unclassified instead of manufacturing a positive value.
    if AMBIGUOUS_NEGATED_CUE.search(value):
        return value
    for canonical, pattern in CUE_PATTERNS.items():
        value = pattern.sub(canonical, value)
    return value


def _clauses(text):
    # Decimal dots are retained; boundaries must be punctuation followed by
    # whitespace, semicolon or newline. Empty separators are never evidence.
    start = 0
    for separator in CLAUSE.finditer(text):
        end = separator.start()
        if text[start:end].strip():
            yield start, end, text[start:end]
        start = separator.end()
    if text[start:].strip():
        yield start, len(text), text[start:]


def _near_anchor(clause, start, end, anchors, *, cue=False):
    """Nearest explicit query term, not arbitrary co-occurrence on a line.

    A preceding concept may be up to three raw words from a quantity. A cue
    must immediately precede the concept with at most one modifier, or follow
    it immediately. Conjunctions/punctuation end scope. No absence inference.
    """
    matches = list(WORD.finditer(clause))
    before = [m for m in matches if m.end() <= start]
    after = [m for m in matches if m.start() >= end]
    limit = 2 if cue else 3
    # Prefix cues bind forward, quantities bind to their local preceding label.
    directions = (
        [("after", after[:limit]), ("before", before[-1:])]
        if cue
        else [("before", before[-limit:]), ("after", after[:1])]
    )
    for direction, candidates in directions:
        # English local noun phrases normally put the head last (chest pain).
        # Prefer the last available query term within this bounded phrase so
        # prefix "no chest pain" and suffix "chest pain present" share pain.
        candidates = list(reversed(candidates)) if cue or direction == "before" else candidates
        for word in candidates:
            if word.group().casefold() not in anchors:
                continue
            left, right = (end, word.start()) if direction == "after" else (word.end(), start)
            between = clause[left:right]
            if BOUNDARY.search(between):
                continue
            # Stop a quantity binding through another number, key, or sentence.
            if re.search(r"\d|[.!?]", between):
                continue
            return word.group().casefold(), word.start(), word.end()
    return None


def extract_witnesses(text, query):
    if not isinstance(text, str) or not text:
        raise ValueError("NONEMPTY_ORIGINAL_UNIT_TEXT_REQUIRED")
    anchors = query_anchors(query)
    witnesses = []

    def add(anchor, family, label, value, start, end, cstart, cend, astart=None, aend=None):
        witnesses.append(
            {
                "anchor": anchor,
                "family": family,
                "label": label,
                "value": value,
                "start_char": start,
                "end_char": end,
                "quote": text[start:end],
                "clause_start_char": cstart,
                "clause_end_char": cend,
                "anchor_start_char": astart,
                "anchor_end_char": aend,
            }
        )

    for cstart, cend, clause in _clauses(text):
        kv = KEY_VALUE.fullmatch(clause)
        if kv:
            key_words = normalized_words(kv["key"])
            own = sorted(set(key_words) & anchors)
            # Dates/IDs cannot become surrogate source identity. An event-date
            # key must carry an additional explicit query concept (e.g surgery).
            unsafe = bool(set(key_words) & IDENTIFIER_WORDS)
            is_date = bool(set(key_words) & DATE_WORDS) or bool(DATE.fullmatch(kv["value"].strip()))
            own = [a for a in own if a not in DATE_WORDS]
            if not unsafe and own:
                label = "_".join(key_words)
                value = _normalize_value(kv["value"])
                if value:
                    for anchor in own:
                        add(
                            anchor,
                            "EXPLICIT_DATE_FIELD" if is_date else "EXPLICIT_FIELD",
                            label,
                            value,
                            cstart + kv.start("value"),
                            cstart + kv.end("value"),
                            cstart,
                            cend,
                        )
            # A key/value has explicit field scope. Never reuse arbitrary
            # neighbouring fields/cues/numbers as independent concept bindings.
            continue
        for match in NUMBER.finditer(clause):
            bound = _near_anchor(clause, match.start(), match.end(), anchors)
            if bound:
                anchor, astart, aend = bound
                unit = _unit(match["unit"])
                add(
                    anchor,
                    "NUMBER_WITH_UNIT",
                    anchor + ":" + unit,
                    _number(match["number"]) + " " + unit,
                    cstart + match.start(),
                    cstart + match.end(),
                    cstart,
                    cend,
                    cstart + astart,
                    cstart + aend,
                )
        for match in DATE.finditer(clause):
            bound = _near_anchor(clause, match.start(), match.end(), anchors)
            if bound:
                anchor, astart, aend = bound
                add(
                    anchor,
                    "LOCAL_EVENT_DATE",
                    anchor,
                    match.group(),
                    cstart + match.start(),
                    cstart + match.end(),
                    cstart,
                    cend,
                    cstart + astart,
                    cstart + aend,
                )
        ambiguous = tuple(AMBIGUOUS_NEGATED_CUE.finditer(clause))
        for canonical, pattern in CUE_PATTERNS.items():
            for match in pattern.finditer(clause):
                if any(a.start() <= match.start() and match.end() <= a.end() for a in ambiguous):
                    continue
                # An inner positive cue in "not present" must not survive as
                # EXPLICIT_POSITIVE. Its complete NEGATIVE phrase is handled
                # above. Other immediately nested cue scopes are unknown.
                if re.search(r"\b(?:not|no|without)\s+$", clause[: match.start()], re.I):
                    continue
                if match.group().casefold() != "not present":
                    inside = ALL_CUES.search(clause, match.end())
                    if inside and not clause[match.end() : inside.start()].strip():
                        continue
                bound = _near_anchor(clause, match.start(), match.end(), anchors, cue=True)
                if bound:
                    anchor, astart, aend = bound
                    add(
                        anchor,
                        "EXPLICIT_CUE",
                        anchor,
                        canonical,
                        cstart + match.start(),
                        cstart + match.end(),
                        cstart,
                        cend,
                        cstart + astart,
                        cstart + aend,
                    )
    # Every witness is an exact slice; repeated literal witnesses add no votes.
    unique = {}
    for row in witnesses:
        if text[row["start_char"] : row["end_char"]] != row["quote"]:
            raise RuntimeError("LITERAL_WITNESS_OFFSET_INVARIANT")
        key = tuple(
            row.get(k) for k in ("anchor", "family", "label", "value", "start_char", "end_char")
        )
        unique[key] = row
    return tuple(unique.values())


def witness_groups(witnesses):
    groups = defaultdict(set)
    for witness in witnesses:
        groups[(witness["anchor"], witness["family"], witness["label"])].add(witness["value"])
    return dict(groups)


def compare_groups(left, right):
    comparable = []
    different = []
    for key in sorted(set(left) & set(right)):
        a, b = left[key], right[key]
        if a and b:
            comparable.append(key)
            if a.isdisjoint(b):
                different.append(
                    {
                        "anchor": key[0],
                        "family": key[1],
                        "label": key[2],
                        "left_values": sorted(a),
                        "right_values": sorted(b),
                    }
                )
    return comparable, different


def rules():
    return {
        "version": VERSION,
        "stop_words": sorted(STOP),
        "date_words": sorted(DATE_WORDS),
        "identifier_words": sorted(IDENTIFIER_WORDS),
        "cue_classes": {k: list(v) for k, v in CUE_CLASSES.items()},
        "number_regex": NUMBER.pattern,
        "date_regex": DATE.pattern,
        "key_value_regex": KEY_VALUE.pattern,
        "clause_regex": CLAUSE.pattern,
        "scope": "EXPLICIT_QUERY_KEY_OR_NEAREST_LOCAL_CONCEPT;NO_LINE_GLOBAL_BINDING",
        "unknown": "ORDINARY_COVERAGE_NOT_POSITIVE_NOT_UNIQUE",
        "meaning": "LITERAL_DIFFERENCE_NOT_CLINICAL_TRUTH_OR_CONTRADICTION",
    }
