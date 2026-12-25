"""Public local graph for the single graph intervention in the factorial runtime.

Keep the original own-note PRELUDE and literal-reference rules. Equal section
titles across notes never create a hard dependency by themselves. Such units
remain in the unchanged ordinary ranking pool. No scores, answers, dates, or
model-specific settings are accepted here.
"""

import re
from collections import Counter

VERSION = "chatqa_local_dependency_r02_v1"


def build_local_graph(units):
    if not isinstance(units, (list, tuple)):
        raise ValueError("PUBLIC_UNIT_SEQUENCE_REQUIRED")
    ids = [u.get("unit_id") for u in units]
    if any(not isinstance(uid, str) or not uid for uid in ids) or len(set(ids)) != len(ids):
        raise ValueError("UNIQUE_PUBLIC_UNIT_IDS_REQUIRED")
    by_source = {}
    source_notes = {}
    note_sources = {}
    for unit in units:
        sid, text, note = unit.get("source_id"), unit.get("text"), unit.get("note_num")
        if (
            not isinstance(sid, str)
            or not sid
            or not isinstance(text, str)
            or not text
            or type(note) is not int
            or note <= 0
        ):
            raise ValueError("PUBLIC_SOURCE_TEXT_NOTE_REQUIRED")
        if sid in source_notes and source_notes[sid] != note:
            raise ValueError("ONE_NOTE_NUMBER_PER_SOURCE_REQUIRED")
        if note in note_sources and note_sources[note] != sid:
            raise ValueError("ONE_SOURCE_PER_NOTE_NUMBER_REQUIRED")
        source_notes[sid] = note
        note_sources[note] = sid
        by_source.setdefault(sid, []).append(unit)
    edges = {uid: set() for uid in ids}
    evidence = {}
    for a in units:
        for b in by_source[a["source_id"]]:
            if b.get("header") == "PRELUDE" and b != a:
                pair = a["unit_id"], b["unit_id"]
                edges[pair[0]].add(pair[1])
                evidence.setdefault(pair, set()).add("OWN_NOTE_PRELUDE")
        refs = set(re.findall(r"\bnote\s*#\s*(\d+)\b", a["text"], re.I))
        for b in units:
            if a == b:
                continue
            if str(b["note_num"]) in refs or re.search(
                r"(?<![\w-])" + re.escape(b["source_id"]) + r"(?![\w-])", a["text"]
            ):
                pair = a["unit_id"], b["unit_id"]
                edges[pair[0]].add(pair[1])
                evidence.setdefault(pair, set()).add("EXISTING_LITERAL_REFERENCE_RULE")
    counts = Counter(kind for kinds in evidence.values() for kind in kinds)
    return edges, {
        "version": VERSION,
        "units": len(units),
        "hard_edges": sum(map(len, edges.values())),
        "typed_edge_counts": dict(counts),
        "cross_note_same_title_alone_is_hard_dependency": False,
        "ordinary_candidate_pool_unchanged": True,
        "ranking_scores_changed": False,
        "graph_means_clinical_entailment": False,
        "edge_evidence": [
            {"from": a, "to": b, "rule": sorted(kinds)}
            for (a, b), kinds in sorted(evidence.items())
        ],
    }
