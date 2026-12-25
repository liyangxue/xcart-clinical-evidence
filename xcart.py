"""Exact query-date state scoring after output validation."""

import json


def canonical_group(rows):
    return sorted({tuple(r) for r in rows}, key=lambda r: json.dumps(r, ensure_ascii=False))


def strict_state_equal(actual, expected):
    """Only set ordering/identical duplicates ignored. Never rewrite model content."""
    if not isinstance(actual, dict):
        return False
    keys = {"dimension", "knowledge_state", "values", "alternatives", "uncertainty_reason"}
    if not keys <= set(actual):
        return False

    def norm(state):
        def group(vs):
            if not isinstance(vs, list):
                raise ValueError("values must be array")
            rows = []
            for v in vs:
                if not isinstance(v, dict) or set(v) != {"code", "name", "polarity"}:
                    raise ValueError("invalid value tuple")
                if v["polarity"] not in {"present", "absent"}:
                    raise ValueError("invalid polarity")
                rows.append((v["code"], v["name"], v["polarity"]))
            return tuple(canonical_group(rows))

        return (
            state["dimension"],
            state["knowledge_state"],
            group(state["values"]),
            frozenset(group(a) for a in state["alternatives"]),
            state["uncertainty_reason"],
        )

    try:
        return norm(actual) == norm(expected)
    except (TypeError, KeyError, ValueError):
        return False


def prepare_request(query, selected_sources, navigation):
    """Prepare the original structured request from independently selected records."""
    from pathlib import Path
    from types import SimpleNamespace

    from engine.common import read
    from reader_match.records import messages, payload, schema

    cfg = Path(__file__).parent / "config"
    contract = SimpleNamespace(
        schema=read(cfg / "interface.schema.json"), fields=read(cfg / "fields.json")
    )
    data = payload(selected_sources, query)
    if len(data["records"]) != len(selected_sources):
        raise ValueError("A selected source belongs to another patient or is not yet available")
    data["evidence_navigation"] = navigation
    response_schema = schema(contract, query, selected_sources)
    user = json.dumps(data, ensure_ascii=False, sort_keys=True)
    return messages((cfg / "xcart_system.txt").read_text(), user, response_schema), response_schema
