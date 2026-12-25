"""Process-local, incremental uniqueItems support for pinned LMFE 0.11.3.

No saved output is repaired. Repeated completed JSON items are excluded from
the character language before the vocabulary trie can admit a closing token.
Each upstream anyOf branch retains its own array/prefix state. This module
does not change site-packages and does not claim all JSONSchema keywords are
implemented by LMFE.
"""

import json
import re
from contextvars import ContextVar
from copy import deepcopy
from decimal import Decimal
from functools import lru_cache
from importlib.metadata import version
from itertools import permutations, product
from math import ceil, floor


class UnsupportedUniqueSchema(ValueError):
    """A uniqueItems application that this compatibility layer cannot enforce."""


_installed = False
_PREFIX = "_xcart_unique_prefix"
_INCOMING = "_xcart_unique_incoming_prefix"
_ENDS = frozenset('"}], \t\r\nel')
_MISSING = object()
_EXCLUSIONS = "_xcart_unique_new_item_exclusions"
_UNIQUE_CONTEXT = "_xcart_unique_context"
_RAW_MODE = ContextVar("xcart_unique_raw_mode", default=False)
_INFINITE = object()
_LARGE = object()
_NUMBER_COMPLETE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")
_NUMBER_PREFIX = re.compile(
    r"(?:-?|-?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?[eE][+-]?[0-9]*)\Z"
)


def _small_semantic_domain(node, root, limit=128, refs=()):
    """Exact small finite domains, or a proved infinite/at-least-limit domain."""
    if "$ref" in node:
        ref = node["$ref"]
        if ref in refs:
            raise UnsupportedUniqueSchema("UNIQUE_RECURSIVE_DOMAIN_NOT_QUALIFIED")
        parts = ref[2:].split("/")
        return _small_semantic_domain(root[parts[0]][parts[1]], root, limit, refs + (ref,))
    if "const" in node:
        from jsonschema import Draft202012Validator

        return (node["const"],) if Draft202012Validator(node).is_valid(node["const"]) else ()
    if "enum" in node:
        from jsonschema import Draft202012Validator

        validator = Draft202012Validator(node)
        values = {}
        for value in node["enum"]:
            if validator.is_valid(value):
                values[_json_key(value)] = value
        return tuple(values.values()) if len(values) <= limit else _LARGE
    if "anyOf" in node:
        values, large = {}, False
        for branch in node["anyOf"]:
            domain = _small_semantic_domain(branch, root, limit, refs)
            if domain is _INFINITE:
                return _INFINITE
            if domain is _LARGE:
                large = True
                continue
            for value in domain:
                values[_json_key(value)] = value
        return _LARGE if large or len(values) > limit else tuple(values.values())
    kind = node.get("type")
    if kind == "null":
        return (None,)
    if kind == "boolean":
        return (False, True)
    if kind in ("integer", "number"):
        low = Decimal(str(node["minimum"])) if "minimum" in node else None
        high = Decimal(str(node["maximum"])) if "maximum" in node else None
        low_open = high_open = False
        if "exclusiveMinimum" in node:
            value = Decimal(str(node["exclusiveMinimum"]))
            if low is None or value >= low:
                low, low_open = value, True
        if "exclusiveMaximum" in node:
            value = Decimal(str(node["exclusiveMaximum"]))
            if high is None or value <= high:
                high, high_open = value, True
        if (
            low is not None
            and high is not None
            and (low > high or low == high and (low_open or high_open))
        ):
            return ()
        step = Decimal(str(node["multipleOf"])) if "multipleOf" in node else None
        if step is not None and step <= 0:
            raise UnsupportedUniqueSchema("UNIQUE_INVALID_NUMERIC_MULTIPLE")
        if kind == "integer":
            if step is not None and step != step.to_integral_value():
                raise UnsupportedUniqueSchema(
                    "UNIQUE_NONINTEGER_MULTIPLE_INTEGER_DOMAIN_NOT_QUALIFIED"
                )
            step = step or Decimal(1)
        if step is None:
            return (low,) if low is not None and low == high else _INFINITE
        if low is None or high is None:
            return _INFINITE
        first, last = ceil(low / step), floor(high / step)
        if low_open and first * step == low:
            first += 1
        if high_open and last * step == high:
            last -= 1
        count = max(0, last - first + 1)
        return _LARGE if count > limit else tuple(Decimal(i) * step for i in range(first, last + 1))
    if kind == "string":
        minimum, maximum = node.get("minLength", 0), node.get("maxLength")
        pattern = node.get("pattern")
        if pattern is not None and pattern.strip("^$") != r"[\s\S]*\S[\s\S]*":
            raise UnsupportedUniqueSchema("UNIQUE_PATTERN_DOMAIN_NOT_QUALIFIED")
        if maximum is not None and (minimum > maximum or maximum == 0 and pattern is not None):
            return ()
        if maximum == 0:
            return ("",)
        return _INFINITE if maximum is None else _LARGE
    if kind == "object":
        props, required = node.get("properties", {}), set(node.get("required", []))
        if not required.issubset(props):
            raise UnsupportedUniqueSchema("UNIQUE_REQUIRED_PROPERTY_DOMAIN_NOT_QUALIFIED")
        domains = []
        for name, child in props.items():
            domain = _small_semantic_domain(child, root, limit, refs)
            if domain in (_INFINITE, _LARGE):
                if name in required:
                    domains.append((name, domain))
                else:
                    domains.append((name, domain))
            else:
                if name not in required:
                    domain = (_MISSING,) + domain
                if not domain:
                    return ()
                domains.append((name, domain))
        if node.get("additionalProperties", True) is not False:
            return _INFINITE
        if any(domain is _INFINITE for _, domain in domains):
            return _INFINITE
        if any(domain is _LARGE for _, domain in domains):
            return _LARGE
        values = []
        for row in product(*(domain for _, domain in domains)):
            values.append(
                {
                    name: value
                    for (name, _), value in zip(domains, row, strict=True)
                    if value is not _MISSING
                }
            )
            if len(values) > limit:
                return _LARGE
        return tuple(values)
    if kind == "array":
        minimum, maximum = node.get("minItems", 0), node.get("maxItems")
        if maximum is not None and minimum > maximum:
            return ()
        if maximum == 0:
            return ([],) if minimum == 0 else ()
        items = _small_semantic_domain(node.get("items", {}), root, limit, refs)
        if items is _INFINITE:
            return _INFINITE
        if items is _LARGE:
            if minimum > limit:
                raise UnsupportedUniqueSchema("UNIQUE_FINITE_DOMAIN_CARDINALITY_BUDGET")
            return _LARGE
        if not items:
            return ([],) if minimum == 0 else ()
        if node.get("uniqueItems"):
            maximum = min(len(items), maximum) if maximum is not None else len(items)
        elif maximum is None:
            return _INFINITE
        if minimum > maximum:
            return ()
        values = []
        for length in range(minimum, maximum + 1):
            iterator = (
                permutations(items, length)
                if node.get("uniqueItems")
                else product(items, repeat=length)
            )
            for row in iterator:
                values.append(list(row))
                if len(values) > limit:
                    return _LARGE
        return tuple(values)
    if not node:
        return _INFINITE  # unconstrained JSON value language
    raise UnsupportedUniqueSchema("UNIQUE_ITEM_DOMAIN_NOT_QUALIFIED")


@lru_cache(maxsize=128)
def _end_candidates(allowed):
    # A bounded handful of C-level string membership checks, not a Python
    # iteration over the tokenizer's full Unicode alphabet at every trie node.
    return tuple(character for character in _ENDS if character in allowed)


def validate_unique_schema(schema):
    """Reject unsupported uniqueItems applications rather than dropping them.

    Supported: explicit type=array nodes with homogeneous dict items, nested
    anywhere in ordinary object/array/anyOf/local-$ref schemas. A local
    ref may point to an array. Parent-level uniqueItems combined on the same
    node with a union/ref/allOf, tuple/prefixItems, or an unspecified/list type
    requires a separate compiler and fails explicitly here.
    """
    if not isinstance(schema, dict):
        raise UnsupportedUniqueSchema("ROOT_SCHEMA_OBJECT_REQUIRED")

    def schema_children(node):
        if not isinstance(node, dict):
            return
        for key in ["properties", "$defs", "definitions", "patternProperties", "dependentSchemas"]:
            yield from node.get(key, {}).values()
        for key in [
            "items",
            "additionalProperties",
            "contains",
            "not",
            "if",
            "then",
            "else",
            "propertyNames",
        ]:
            if isinstance(node.get(key), dict):
                yield node[key]
        for key in ["anyOf", "oneOf", "allOf", "prefixItems"]:
            if isinstance(node.get(key), list):
                yield from node[key]

    def has_applicable_unique(node):
        return isinstance(node, dict) and (
            (
                node.get("uniqueItems") is True
                and node.get("type")
                not in ("object", "string", "number", "integer", "boolean", "null")
            )
            or any(has_applicable_unique(child) for child in schema_children(node))
        )

    unique_present = has_applicable_unique(schema)

    def walk(node, path):
        if isinstance(node, list):
            for i, child in enumerate(node):
                walk(child, path + "/" + str(i))
            return
        if not isinstance(node, dict):
            return
        if unique_present and "const" in node:
            raise UnsupportedUniqueSchema("UNIQUE_CONST_RUNTIME_NOT_QUALIFIED:" + path)
        if unique_present and "enum" in node:
            if not node["enum"]:
                raise UnsupportedUniqueSchema("UNIQUE_EXPLICIT_EMPTY_ENUM_NOT_QUALIFIED:" + path)
            if node.get("type") not in (None, "string"):
                raise UnsupportedUniqueSchema("UNIQUE_TYPED_NONSTRING_ENUM_NOT_QUALIFIED:" + path)
            if not all(isinstance(value, str) for value in node["enum"]):
                raise UnsupportedUniqueSchema("UNIQUE_NONSTRING_ENUM_RUNTIME_NOT_QUALIFIED:" + path)
        # These upstream constructs do not expose a reliable array-applicability
        # branch here. Conservatively reject their combination with uniqueness
        # anywhere in this schema, rather than claim unsupported semantics.
        if unique_present and (
            any(
                key in node
                for key in [
                    "oneOf",
                    "allOf",
                    "not",
                    "if",
                    "then",
                    "else",
                    "contains",
                    "propertyNames",
                    "patternProperties",
                    "dependentSchemas",
                    "unevaluatedItems",
                    "unevaluatedProperties",
                ]
            )
            or isinstance(node.get("additionalProperties"), dict)
        ):
            raise UnsupportedUniqueSchema("UNIQUE_WITH_UNSUPPORTED_APPLICABILITY_KEYWORD:" + path)
        if node.get("uniqueItems") is True:
            kind = node.get("type")
            if kind in ("object", "string", "number", "integer", "boolean", "null"):
                pass  # JSONSchema array keywords do not apply to these types.
            elif kind != "array" or any(k in node for k in ["anyOf", "oneOf", "allOf", "$ref"]):
                raise UnsupportedUniqueSchema(
                    "UNIQUE_REQUIRES_EXPLICIT_ARRAY_WITHOUT_SIBLING_COMBINATOR:" + path
                )
            elif any(k in node for k in ["prefixItems", "additionalItems", "unevaluatedItems"]):
                raise UnsupportedUniqueSchema(
                    "UNIQUE_TUPLE_OR_UNEVALUATED_ITEMS_UNSUPPORTED:" + path
                )
            elif "items" in node and not isinstance(node["items"], dict):
                raise UnsupportedUniqueSchema(
                    "UNIQUE_HOMOGENEOUS_OBJECT_ITEMS_SCHEMA_REQUIRED:" + path
                )
            elif kind == "array":
                domain = _small_semantic_domain(node.get("items", {}), schema)
                minimum = node.get("minItems", 0)
                if domain is not _INFINITE and domain is not _LARGE and not domain:
                    raise UnsupportedUniqueSchema("UNIQUE_EMPTY_ITEM_DOMAIN_NOT_QUALIFIED:" + path)
                if domain is _LARGE and minimum > 128:
                    raise UnsupportedUniqueSchema("UNIQUE_FINITE_DOMAIN_CARDINALITY_BUDGET:" + path)
                if domain is not _INFINITE and domain is not _LARGE and minimum > len(domain):
                    raise UnsupportedUniqueSchema(
                        "UNIQUE_ARRAY_MINITEMS_EXCEEDS_ITEM_CARDINALITY:" + path
                    )
        if "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not (
                ref.startswith("#/$defs/") or ref.startswith("#/definitions/")
            ):
                raise UnsupportedUniqueSchema("ONLY_PINNED_LOCAL_DEFINITION_REFS_SUPPORTED:" + path)
            parts = ref[2:].split("/")
            if len(parts) != 2 or any("~" in part for part in parts):
                raise UnsupportedUniqueSchema("PINNED_REF_POINTER_FORM_UNSUPPORTED:" + path)
            if not isinstance(schema.get(parts[0]), dict) or parts[1] not in schema[parts[0]]:
                raise UnsupportedUniqueSchema("LOCAL_REF_TARGET_MISSING:" + path)
            if unique_present and any(
                key not in ["$ref", "$defs", "definitions", "$schema", "title", "description"]
                for key in node
            ):
                raise UnsupportedUniqueSchema("UNIQUE_REF_SIBLING_ASSERTIONS_NOT_QUALIFIED:" + path)
        # Walk schema-bearing fields only: enum/const/example JSON data are not
        # themselves schemas and must never be interpreted as instructions.
        for key in ["properties", "$defs", "definitions", "patternProperties", "dependentSchemas"]:
            for name, child in node.get(key, {}).items():
                walk(child, path + "/" + key + "/" + name)
        for key in [
            "items",
            "additionalProperties",
            "contains",
            "not",
            "if",
            "then",
            "else",
            "propertyNames",
        ]:
            if isinstance(node.get(key), dict):
                walk(node[key], path + "/" + key)
        for key in ["anyOf", "oneOf", "allOf", "prefixItems"]:
            if isinstance(node.get(key), list):
                walk(node[key], path + "/" + key)

    walk(schema, "#")


def _json_key(value):
    """JSONSchema equality: numbers mathematical; booleans are not numbers."""
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, Decimal):
        return ("number", value)
    if isinstance(value, (int, float)):
        return ("number", Decimal(str(value)))
    if isinstance(value, str):
        return ("string", value)
    if isinstance(value, list):
        return ("array", tuple(_json_key(v) for v in value))
    if isinstance(value, dict):
        return ("object", tuple(sorted((key, _json_key(v)) for key, v in value.items())))
    raise ValueError("NON_JSON_VALUE_IN_UNIQUE_COMPARISON")


def _reject_constant(value):
    raise ValueError("NONSTANDARD_JSON_NUMBER:" + value)


_JSON = json.JSONDecoder(parse_int=Decimal, parse_float=Decimal, parse_constant=_reject_constant)


@lru_cache(maxsize=2048)
def _has_completed_duplicate(fragment):
    """Inspect completed immediate items of one still-active JSON array.

    A number at the unfinished end can extend (1 -> 10) and is committed only
    by a delimiter. Quoted values/containers/literals have an unambiguous end.
    The caller tests a candidate next character before allowing that character.
    """
    if not fragment.startswith("["):
        raise ValueError("UNIQUE_ARRAY_START_IDENTITY_LOST")
    seen = set()
    pos = 1
    while True:
        while pos < len(fragment) and fragment[pos] in " \t\r\n":
            pos += 1
        if pos >= len(fragment) or fragment[pos] == "]":
            return False
        start = pos
        try:
            value, end = _JSON.raw_decode(fragment, pos)
        except json.JSONDecodeError:
            return False
        # JSONDecoder accepts a complete numeric prefix of an unfinished
        # exponent, e.g. '1' in '1e'. That is not a committed item.
        if end < len(fragment) and fragment[end] not in ",] \t\r\n":
            return False
        if end == len(fragment) and fragment[start] not in '"[{tfn':
            return False
        key = _json_key(value)
        if key in seen:
            return True
        seen.add(key)
        pos = end
        while pos < len(fragment) and fragment[pos] in " \t\r\n":
            pos += 1
        if pos >= len(fragment) or fragment[pos] == "]":
            return False
        if fragment[pos] != ",":
            return False
        pos += 1


@lru_cache(maxsize=2048)
def _completed_item(fragment):
    """Decode only the current immediate item, never all earlier array items."""
    fragment = fragment.lstrip(" \t\r\n")
    if not fragment:
        return _MISSING
    try:
        value, end = _JSON.raw_decode(fragment)
    except json.JSONDecodeError:
        return _MISSING
    if end < len(fragment) and fragment[end] not in ",] \t\r\n":
        return _MISSING
    if end == len(fragment) and fragment[0] not in '"[{tfn':
        return _MISSING
    return value


def install_unique_items_compat(schema=None):
    """Install once per process; validate every supplied schema before use.

    Call from the common parser factory after its existing maxItems=0 adapter.
    A later plain JsonSchemaParser with a custom config uses these same hooks.
    """
    global _installed
    if version("lm-format-enforcer") != "0.11.3":
        raise RuntimeError("UNIQUE_ADAPTER_REQUIRES_LMFE_0_11_3")
    if schema is not None:
        validate_unique_schema(schema)
    if _installed:
        return
    import lmformatenforcer.jsonschemaparser as module
    from lmformatenforcer.characterlevelparser import CharacterLevelParser, UnionParser

    List = module.ListParsingState
    Json = module.JsonSchemaParser
    original_get_parser = module.get_parser
    original_allowed = Json.get_allowed_characters
    original_add = Json.add_character
    original_shortcut = Json.shortcut_key
    original_number_allowed = module.NumberParsingState.get_allowed_characters

    class EmptyLanguageParser(CharacterLevelParser):
        """A genuinely empty item language, not an optional/finished item."""

        def get_allowed_characters(self):
            return ""

        def add_character(self, character):
            raise ValueError("EMPTY_UNIQUE_ITEM_LANGUAGE")

        def can_end(self):
            return False

    def has_active_unique(parser):
        pending, seen = [parser], set()
        while pending:
            node = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, UniqueListParsingState) and not node.seen_list_closer:
                return True
            pending.extend(getattr(node, "object_stack", ()))
            pending.extend(getattr(node, "parsers", ()))
        return False

    def number_allowed(state):
        allowed = original_number_allowed(state)
        active = state.root.context.active_parser
        if not getattr(state.root.context, _UNIQUE_CONTEXT, False) and not has_active_unique(
            active
        ):
            return allowed
        prefix = state.parsed_string.strip(" \t\r\n")
        return "".join(
            character
            for character in allowed
            if (
                (not prefix or _NUMBER_COMPLETE.fullmatch(prefix))
                if character in " \t\r\n"
                else _NUMBER_PREFIX.fullmatch(prefix + character)
            )
        )

    class UniqueListParsingState(List):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            setattr(self.root.context, _UNIQUE_CONTEXT, True)
            self.unique_array_start = None
            self.unique_item_start = None
            self.unique_seen_values = ()
            self.unique_seen_keys = frozenset()

        def _clone(self):
            # Upstream's base clone hardcodes ListParsingState, so preserve the
            # subclass and its immutable branch-local offset explicitly.
            cloned = type(self)(self.root, self.list_member_type, self.min_items, self.max_items)
            cloned.__dict__.update(self.__dict__)
            return cloned

        def add_character(self, character):
            context = self.root.context
            incoming = getattr(context, _INCOMING, None)
            seen_values, seen_keys = self.unique_seen_values, self.unique_seen_keys
            if character in ",]" and self.seen_list_opener and not self.seen_list_closer:
                if not isinstance(incoming, str) or self.unique_item_start is None:
                    raise RuntimeError("UNIQUE_ITEM_BOUNDARY_PREFIX_NOT_BOUND")
                item_text = incoming[self.unique_item_start : -1].strip()
                if item_text:
                    try:
                        value = _JSON.decode(item_text)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(
                            "UNIQUE_ITEM_BOUNDARY_INVALID_JSON:"
                            + repr(
                                {
                                    "character": character,
                                    "array_start": self.unique_array_start,
                                    "item_start": self.unique_item_start,
                                    "item_text": item_text,
                                    "incoming": incoming,
                                    "list_closer": self.seen_list_closer,
                                    "stack": [
                                        type(p).__name__ for p in context.active_parser.object_stack
                                    ],
                                }
                            )
                        ) from exc
                    key = _json_key(value)
                    if key in seen_keys:
                        raise ValueError("DUPLICATE_UNIQUE_ARRAY_ITEM_CHARACTER_FORBIDDEN")
                    seen_values = seen_values + (value,)
                    seen_keys = seen_keys | {key}
            previous_exclusions = getattr(context, _EXCLUSIONS, _MISSING)
            if character in "[," and not self.seen_list_closer:
                setattr(context, _EXCLUSIONS, seen_values)
            try:
                updated = super().add_character(character)
            finally:
                if previous_exclusions is _MISSING:
                    if hasattr(context, _EXCLUSIONS):
                        delattr(context, _EXCLUSIONS)
                else:
                    setattr(context, _EXCLUSIONS, previous_exclusions)
            if character == "[" and not self.seen_list_opener:
                if not isinstance(incoming, str) or not incoming.endswith("["):
                    raise RuntimeError("UNIQUE_ARRAY_OPEN_PREFIX_NOT_BOUND")
                updated.unique_array_start = len(incoming) - 1
                updated.unique_item_start = len(incoming)
            elif character == "," and not self.seen_list_closer:
                updated.num_items_seen = len(seen_values)
                updated.unique_seen_values = seen_values
                updated.unique_seen_keys = frozenset(seen_keys)
                updated.unique_item_start = len(incoming)
            return updated

    def get_parser(parsing_state, value_schema):
        supplied_fields = (
            getattr(value_schema, "model_fields_set", set()) if value_schema is not None else set()
        )
        enum_supplied = "enum" in supplied_fields
        if enum_supplied and value_schema.enum == []:
            return EmptyLanguageParser(parsing_state.config)
        exclusions = getattr(parsing_state.context, _EXCLUSIONS, ())
        if value_schema is not None and exclusions:
            keys = {_json_key(value) for value in exclusions}
            if value_schema.extras and "const" in value_schema.extras:
                if _json_key(value_schema.extras["const"]) in keys:
                    return EmptyLanguageParser(parsing_state.config)
            elif enum_supplied:
                remaining = [value for value in value_schema.enum if _json_key(value) not in keys]
                if not remaining:
                    return EmptyLanguageParser(parsing_state.config)
                if len(remaining) != len(value_schema.enum):
                    value_schema = deepcopy(value_schema)
                    value_schema.enum = remaining
            elif value_schema.type == "boolean" and not (value_schema.anyOf or value_schema.ref):
                remaining = [value for value in [True, False] if _json_key(value) not in keys]
                if not remaining:
                    return EmptyLanguageParser(parsing_state.config)
                return module.StringParsingState(
                    parsing_state,
                    ["true" if value else "false" for value in remaining],
                    require_opening_quote=False,
                    require_closing_quote=False,
                )
            elif value_schema.type == "null" and _json_key(None) in keys:
                return EmptyLanguageParser(parsing_state.config)
        if value_schema is not None and value_schema.uniqueItems is True:
            if value_schema.type == "array":
                if (
                    value_schema.anyOf
                    or value_schema.oneOf
                    or value_schema.allOf
                    or value_schema.ref
                ):
                    raise UnsupportedUniqueSchema("UNIQUE_ARRAY_SIBLING_COMBINATOR_UNSUPPORTED")
                result = UniqueListParsingState(
                    parsing_state,
                    value_schema.items or Json.ANY_JSON_OBJECT_SCHEMA,
                    value_schema.minItems,
                    value_schema.maxItems,
                )
                return result
            if value_schema.type not in (
                "object",
                "string",
                "number",
                "integer",
                "boolean",
                "null",
            ):
                raise UnsupportedUniqueSchema("UNIQUE_ARRAY_TYPE_APPLICATION_UNSUPPORTED")
        result = original_get_parser(parsing_state, value_schema)

        def has_unique_state(parser):
            if isinstance(parser, UniqueListParsingState):
                return True
            if isinstance(parser, UnionParser):
                return any(has_unique_state(p) for p in parser.parsers)
            if isinstance(parser, Json):
                return any(has_unique_state(p) for p in getattr(parser, "object_stack", []))
            return False

        active = parsing_state.context.active_parser
        unique_context = has_unique_state(result) or has_unique_state(active)
        if (
            unique_context
            and isinstance(result, UnionParser)
            and any(isinstance(p, List) for p in result.parsers)
        ):
            # Upstream List.add_character('[') pushes its first item before
            # JsonSchemaParser's late union fork. Multiple array alternatives
            # would otherwise mutate the same stack and lose branch isolation.
            # Fork each array alternative *before* it consumes the opener.
            # Parent stacks still enforce their own outer unique arrays.
            isolated = []
            for option in result.parsers:
                if isinstance(option, (List, module.ObjectParsingState)):
                    branch = Json(parsing_state.context, parsing_state.config, [option])
                    prefix = getattr(parsing_state.context, _INCOMING, getattr(active, _PREFIX, ""))
                    setattr(branch, _PREFIX, prefix)
                    isolated.append(branch)
                else:
                    isolated.append(option)
            return UnionParser(isolated)
        return result

    def candidate_item_value(parser, state, index, character):
        prefix = getattr(parser, _PREFIX, "") + character
        tail = parser.object_stack[index + 1 :]
        open_strings = [
            i
            for i, p in enumerate(tail)
            if isinstance(p, module.StringParsingState)
            and p.seen_opening_quote
            and not p.seen_closing_quote
        ]
        if open_strings:
            string_index = open_strings[-1]
            if any(isinstance(p, (List, module.ObjectParsingState)) for p in tail[:string_index]):
                return _MISSING
            if character != '"':
                return _MISSING
        return _completed_item(prefix[state.unique_item_start :])

    def duplicate_if_added(parser, character):
        if character not in _ENDS:
            return False
        for index, state in enumerate(parser.object_stack):
            if (
                isinstance(state, UniqueListParsingState)
                and state.unique_array_start is not None
                and not state.seen_list_closer
                and state.unique_seen_keys
            ):
                # A still-open string inside an object/container cannot close
                # that unique array's immediate item with any current character.
                # This skips full JSON parsing at every broad-name trie node.
                value = candidate_item_value(parser, state, index, character)
                if value is not _MISSING and _json_key(value) in state.unique_seen_keys:
                    return True
        return False

    def get_allowed_characters(parser):
        previous_active = parser.context.active_parser
        try:
            allowed = original_allowed(parser)
            if not any(
                isinstance(s, UniqueListParsingState)
                and s.unique_array_start is not None
                and not s.seen_list_closer
                for s in parser.object_stack
            ):
                return allowed
            forbidden = tuple(
                char for char in _end_candidates(allowed) if duplicate_if_added(parser, char)
            )
            for character in forbidden:
                allowed = allowed.replace(character, "")
            if not _RAW_MODE.get():
                offsets = tuple(
                    s.unique_array_start
                    for index, s in enumerate(parser.object_stack)
                    if isinstance(s, UniqueListParsingState)
                    and s.unique_array_start is not None
                    and not s.seen_list_closer
                    and (
                        s.unique_seen_keys
                        or "," in allowed
                        and candidate_item_value(parser, s, index, ",") is not _MISSING
                    )
                )
                if offsets:
                    from .decoder_viability import filter_live_characters

                    allowed = filter_live_characters(
                        parser, allowed, offsets, raw_allowed=raw_allowed, raw_add=raw_add
                    )
            return allowed
        finally:
            # Nested array union branches share the upstream context object,
            # but must not leave their own stack as the enclosing active one.
            parser.context.active_parser = previous_active

    def shortcut_key(parser):
        # LMFE's freetext cache admits tokens ending in a quote without walking
        # the quote transition. Such tokens must pass the uniqueness guard.
        # Keep upstream's shortcut outside an active unique array branch.
        if any(
            isinstance(s, UniqueListParsingState)
            and s.unique_array_start is not None
            and not s.seen_list_closer
            for s in parser.object_stack
        ):
            return None
        return original_shortcut(parser)

    def assign_prefix(parser, prefix):
        if isinstance(parser, Json):
            setattr(parser, _PREFIX, prefix)
        elif isinstance(parser, UnionParser):
            for option in parser.parsers:
                assign_prefix(option, prefix)

    def raw_allowed(parser):
        token = _RAW_MODE.set(True)
        try:
            return parser.get_allowed_characters()
        finally:
            _RAW_MODE.reset(token)

    def raw_add(parser, character):
        token = _RAW_MODE.set(True)
        try:
            return parser.add_character(character)
        finally:
            _RAW_MODE.reset(token)

    def add_character(parser, character):
        if duplicate_if_added(parser, character):
            raise ValueError("DUPLICATE_UNIQUE_ARRAY_ITEM_CHARACTER_FORBIDDEN")
        prefix = getattr(parser, _PREFIX, "") + character
        context = parser.context
        previous = getattr(context, _INCOMING, _MISSING)
        previous_active = context.active_parser
        setattr(context, _INCOMING, prefix)
        try:
            result = original_add(parser, character)
            assign_prefix(result, prefix)
            return result
        finally:
            context.active_parser = previous_active
            if previous is _MISSING:
                delattr(context, _INCOMING)
            else:
                setattr(context, _INCOMING, previous)

    module.get_parser = get_parser
    Json.get_allowed_characters = get_allowed_characters
    Json.add_character = add_character
    Json.shortcut_key = shortcut_key
    module.NumberParsingState.get_allowed_characters = number_allowed
    _installed = True
