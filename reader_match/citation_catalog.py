"""Unlabelled exact source segments, built only from eligible original records."""

from copy import deepcopy


def catalog(records):
    result = {}
    for source in records:
        text, source_id = source["text"], source["source_unit_id"]
        # Whole-record addresses are permitted by the source-ID contract.
        # They avoid a second sentence catalog dominating long-context input.
        # The full original source/query hash binds their version; no clinical
        # relevance, label, polarity, object or temporal interpretation occurs.
        if text:
            if source_id in result:
                raise ValueError("Duplicate citation source address")
            result[source_id] = {
                "source_unit_id": source_id,
                "start_char": 0,
                "end_char": len(text),
                "quote": text,
            }
    return result


def copy_citations(ids, inventory):
    return [deepcopy(inventory[key]) for key in ids]
