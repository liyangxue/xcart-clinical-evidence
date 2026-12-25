"""Small standard BM25 index and fixed RRF, implemented with the standard library."""

import math
import re
from collections import Counter

K1 = 1.2
B = 0.75
RRF_K = 60


def terms(text):
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


class BM25:
    def __init__(self, documents):
        self.documents = dict(documents)
        self.tokens = {key: terms(text) for key, text in self.documents.items()}
        self.counts = {key: Counter(tokens) for key, tokens in self.tokens.items()}
        self.average_length = (
            sum(map(len, self.tokens.values())) / len(self.tokens) if self.tokens else 0.0
        )
        self.df = Counter(t for tokens in self.tokens.values() for t in set(tokens))

    def rank(self, query):
        query_terms = set(terms(query))
        n = len(self.tokens)

        def score(key):
            length = len(self.tokens[key])
            ratio = length / self.average_length if self.average_length else 0
            total = 0.0
            for term in sorted(query_terms):
                frequency = self.counts[key][term]
                if not frequency:
                    continue
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                total += idf * frequency * (K1 + 1) / (frequency + K1 * (1 - B + B * ratio))
            return total

        rows = [{"source_id": key, "score": score(key)} for key in self.documents]
        return sorted(rows, key=lambda row: (-row["score"], row["source_id"]))


def unique_parent_ranking(unit_ranking, unit_parents):
    """The first unit hit establishes a parent's rank; duplicates get no votes."""
    seen, out = set(), []
    for row in unit_ranking:
        parent = unit_parents[row["source_id"]]
        if parent not in seen:
            seen.add(parent)
            out.append({"source_id": parent, "score": row["score"]})
    return out


def rrf(rankings):
    scores = Counter()
    for ranking in rankings:
        for rank, row in enumerate(ranking, 1):
            scores[row["source_id"]] += 1 / (RRF_K + rank)
    return [
        {"source_id": key, "score": value}
        for key, value in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    ]


def child_units(sources):
    """Nonoverlapping sentence/paragraph spans only; text and negation preserved."""
    units, parents = {}, {}
    for sid, source in sorted(sources.items()):
        text = source["text"]
        spans = []
        start = 0
        for boundary in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n\s*\n", text):
            if boundary.start() > start:
                spans.append((start, boundary.start()))
            start = boundary.end()
        if start < len(text):
            spans.append((start, len(text)))
        if not spans:
            spans = [(0, len(text))]
        for index, (start, end) in enumerate(spans):
            uid = f"{sid}#u{index:04d}"
            units[uid] = text[start:end]
            parents[uid] = sid
    return units, parents
