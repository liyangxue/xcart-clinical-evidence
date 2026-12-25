"""Query-date eligibility, evidence addresses and constrained answer schema."""

import json
from copy import deepcopy
from datetime import datetime

WIRE_VERSION = "raw_qa_wire_v2"


def _instant(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("An instant requires a UTC offset")
    return result


def eligible_sources(sources: dict, patient_id: str, as_known_at: str) -> dict:
    cutoff = _instant(as_known_at)
    allowed = {
        "patient_id",
        "text",
        "source_available_time",
        "document_version_id",
        "normalized_document_type",
        "source_author_role",
        "document_status",
        "parent_document_version_id",
        "available_time_semantics",
        "unit_sequence",
    }
    for source in sources.values():
        if (
            not {"patient_id", "text", "source_available_time"} <= source.keys()
            or source.keys() - allowed
        ):
            raise ValueError("Source interface contains missing or unsupported fields")
        if not all(
            isinstance(source[key], str) for key in ("patient_id", "text", "source_available_time")
        ):
            raise ValueError("Source identity, text and available time must be strings")
        _instant(source["source_available_time"])
    return dict(
        sorted(
            (
                (key, source)
                for key, source in sources.items()
                if source["patient_id"] == patient_id
                and _instant(source["source_available_time"]) <= cutoff
            ),
            key=lambda item: (_instant(item[1]["source_available_time"]), item[0]),
        )
    )


def payload(sources, query):

    allowed = eligible_sources(sources, query["scope"]["patient_id"], query["as_known_at"])
    records = [{"source_unit_id": k, **deepcopy(v)} for k, v in allowed.items()]
    from .citation_catalog import catalog

    # Original text is present once in records. Addresses refer to that text;
    # duplicating every quote here needlessly doubles the context budget.
    inventory = catalog(records)
    return {
        "original_query": deepcopy(query),
        "records": records,
        "wire_version": WIRE_VERSION,
        "evidence_catalog": {
            key: {k: v for k, v in item.items() if k != "quote"} for key, item in inventory.items()
        },
    }


def schema(contract, query, sources=None):
    definitions = deepcopy(contract.schema["$defs"])
    # LMFE 0.11.3 cannot decode an enum mixing null and strings. This is
    # the same value domain, shared by generation, preflight and saved replay.
    reasons = definitions["state"]["properties"]["uncertainty_reason"]["enum"]
    definitions["state"]["properties"]["uncertainty_reason"] = {
        "anyOf": [{"type": "null"}, {"enum": [v for v in reasons if v is not None]}]
    }
    value = definitions["value"]
    canonical = deepcopy(value)
    canonical["properties"].update(
        code={
            "enum": [
                code
                for code in contract.fields[query["dimension"]]["codes"]
                if code != "other_named"
            ]
        },
        name={"type": "null"},
    )
    named = deepcopy(value)
    named["properties"].update(
        code={"enum": ["other_named"]}, name={"type": "string", "pattern": r"[\s\S]*\S[\s\S]*"}
    )
    definitions["value"] = (
        {"anyOf": [canonical, named]}
        if "other_named" in contract.fields[query["dimension"]]["codes"]
        else canonical
    )
    if query["query_mode"] == "membership":
        requested = query["requested_concept"]
        member = deepcopy(value)
        member["properties"].update(
            code={"enum": [requested["code"]]},
            name={"type": "null"} if requested["name"] is None else {"enum": [requested["name"]]},
        )
        definitions["value"] = member
    states = []
    for knowledge in ("active_supported", "unknown", "uncertain", "conflicted"):
        branch = deepcopy(definitions["state"])
        props = branch["properties"]
        props["dimension"] = {"enum": [query["dimension"]]}
        props["knowledge_state"] = {"enum": [knowledge]}
        if knowledge == "active_supported":
            props["values"]["minItems"] = 1
            props["alternatives"]["maxItems"] = 0
            props["uncertainty_reason"] = {"type": "null"}
        else:
            props["uncertainty_reason"] = {"enum": [v for v in reasons if v is not None]}
            if knowledge == "unknown":
                props["values"]["maxItems"] = props["alternatives"]["maxItems"] = 0
            if knowledge == "conflicted":
                props["alternatives"]["minItems"] = 2
        states.append(branch)
    definitions["state"] = {"anyOf": states}
    definitions["answer"]["properties"]["query_id"] = {"enum": [query["query_id"]]}
    if sources is not None:
        inventory = payload(sources, query)["evidence_catalog"]
        evidence = {
            "type": "array",
            "items": {"enum": list(inventory)} if inventory else {"type": "null"},
            **({"maxItems": 0} if not inventory else {}),
            "uniqueItems": True,
        }
        answer = definitions["answer"]
        for key in ("supporting_evidence", "opposing_evidence"):
            del answer["properties"][key]
        answer["properties"].update(
            supporting_ids=deepcopy(evidence), opposing_ids=deepcopy(evidence)
        )
        answer["required"] = list(answer["properties"])
    return {
        "$id": "urn:xcart:p2:raw-qa:2",
        "type": "object",
        "$defs": definitions,
        "properties": {"answer": {"$ref": "#/$defs/answer"}},
        "required": ["answer"],
        "additionalProperties": False,
    }


def messages(system_prompt, user_prompt, schema):
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": user_prompt
            + "\n\nREQUIRED JSON SCHEMA\n"
            + json.dumps(schema, ensure_ascii=False, sort_keys=True),
        },
    ]
