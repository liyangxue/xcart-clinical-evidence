import hashlib
import json
from pathlib import Path


def need(value, code):
    if not value:
        raise ValueError(code)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def text_sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_json(text):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            need(k not in result, "DUPLICATE_JSON_KEY")
            result[k] = v
        return result

    return json.loads(
        text,
        object_pairs_hook=unique,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")),
    )


def read(path):
    return parse_json(Path(path).read_text())
