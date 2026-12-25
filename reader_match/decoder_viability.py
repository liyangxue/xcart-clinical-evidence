"""Bounded coaccessibility for unique-array suffixes, with explicit UNKNOWN.

Only raw character transitions are consulted. A successful probe must close
the outermost requested array, not merely commit the current item. Budget
exhaustion raises; it is never interpreted as an invalid character.
"""

import re
import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from itertools import permutations, product

MAX_PROBE_NODES = 4096
MAX_PROBE_DEPTH = 512
MAX_PROBE_CPU_SECONDS = 0.5
# Original 2-second elapsed threshold remains diagnostic. CPU work is still
# bounded independently; a separate absolute watchdog tolerates short external
# waits during decoding.
MAX_PROBE_WALL_SECONDS = 2.0
MAX_PROBE_WALL_WATCHDOG_SECONDS = 5.0
BUDGET_POLICY_ID = "xcart_cpu_work_absolute_wall_watchdog_v1"
MAX_CACHE_ENTRIES = 256
_CACHE = OrderedDict()
_STATS = {
    "probes": 0,
    "nodes": 0,
    "cache_hits": 0,
    "unknowns": 0,
    "dfs_searches": 0,
    "hint_attempts": 0,
    "hint_hits": 0,
    "hint_misses": 0,
    "elapsed_diagnostic_overruns": 0,
    "residual_checks": 0,
    "residual_dead": 0,
    "residual_unsupported": 0,
}
MAX_WITNESS_HINTS = 64
MAX_WITNESSES_PER_KEY = 2
MAX_FINITE_DOMAIN = 128
_WITNESS_SCOPE = ContextVar("xcart_callback_witness_hints", default=None)
_HINT_LEXEME = re.compile(r'"(?:\\[\s\S]|[^"\\])*(?:"|\\?\Z)|[ \t\r\n]+')

_MISSING = object()
_DETAILED_TRACE = ContextVar("xcart_detailed_viability_trace", default=False)
_UNKNOWN_SCOPE = ContextVar("xcart_viability_unknown_scope", default=None)
_WS = " \t\r\n"
# Consume an entire complete/incomplete JSON string as one lexical token.
# Escaped characters have disjoint alternatives from ordinary string text,
# including a final pending backslash. Only brackets outside those strings
# affect the array depth. This is the same quote/escape automaton as below,
# executed by the C regexp engine rather than once per historical character.
_STRUCTURAL_TOKEN = re.compile(r'"(?:\\[\s\S]|[^"\\])*(?:"|\\?\Z)|[\[\]{}]')


class _WitnessScope:
    __slots__ = ("hints", "started_cpu", "started_wall", "before", "counts")

    def __init__(self):
        self.hints = OrderedDict()
        self.started_cpu, self.started_wall = time.process_time(), time.monotonic()
        self.before = {key: _STATS[key] for key in _STATS if isinstance(_STATS[key], int)}
        self.counts = {key: 0 for key in self.before}


@contextmanager
def capture_witness_hints():
    """Positive character suffixes live only inside one token callback.

    The key is an index for suggestions, never a state-equivalence claim. A
    separately built or subsequent callback starts empty, including after an
    exception. Nested callbacks have their own hints and restore their parent.
    """
    scope = _WitnessScope()
    token = _WITNESS_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _STATS["last_callback_trace"] = {
            "cpu_seconds": time.process_time() - scope.started_cpu,
            "wall_seconds": time.monotonic() - scope.started_wall,
            "hint_entries": len(scope.hints),
            **scope.counts,
        }
        scope.hints.clear()
        _WITNESS_SCOPE.reset(token)


def _bump(key, amount=1):
    _STATS[key] += amount
    scope = _WITNESS_SCOPE.get()
    if scope is not None:
        scope.counts[key] = scope.counts.get(key, 0) + amount


def _check_budget(budget, *, node=False, depth=None):
    # Hints, finite-domain work and DFS share this one original filter budget.
    cpu = time.process_time() - budget["cpu_started"]
    wall = time.monotonic() - budget["wall_started"]
    if budget["nodes"] > MAX_PROBE_NODES or node and budget["nodes"] >= MAX_PROBE_NODES:
        raise _budget_unknown("NODE", budget, cpu_seconds=cpu, wall_seconds=wall)
    if cpu > MAX_PROBE_CPU_SECONDS:
        raise _budget_unknown("CPU", budget, cpu_seconds=cpu, wall_seconds=wall)
    if wall > MAX_PROBE_WALL_WATCHDOG_SECONDS:
        raise _budget_unknown("WALL_WATCHDOG", budget, cpu_seconds=cpu, wall_seconds=wall)
    if depth is not None and depth > MAX_PROBE_DEPTH:
        raise _budget_unknown("DEPTH", budget, cpu_seconds=cpu, wall_seconds=wall)
    if node:
        budget["nodes"] += 1
        _bump("nodes")


def _hint_key(parser, offset, raw_allowed, raw_add):
    prefix = getattr(parser, "_xcart_unique_prefix", None)
    if prefix is None:
        return None
    # Remove only lexical whitespace outside strings; retain all string bytes,
    # escapes and histories. Even a collision must pass raw replay below.
    compact = _HINT_LEXEME.sub(lambda m: m.group() if m.group().startswith('"') else "", prefix)
    return (
        getattr(getattr(parser, "context", None), "model_class", None).__class__,
        id(getattr(getattr(parser, "context", None), "model_class", None)),
        _config_key(parser),
        offset,
        compact,
        raw_allowed,
        raw_add,
    )


def _remember_witness(key, suffix):
    scope = _WITNESS_SCOPE.get()
    if scope is None or key is None or not isinstance(suffix, str) or len(suffix) > MAX_PROBE_DEPTH:
        return
    rows = scope.hints.get(key, ())
    scope.hints[key] = (suffix,) + tuple(row for row in rows if row != suffix)[
        : MAX_WITNESSES_PER_KEY - 1
    ]
    scope.hints.move_to_end(key)
    while len(scope.hints) > MAX_WITNESS_HINTS:
        scope.hints.popitem(last=False)


def _validate_witness(start, offset, suffix, raw_allowed, raw_add, budget):
    """Return True only for an actual outer-target closure; otherwise miss.

    No failed suggestion can return False/dead. Raw transitions retain their
    full context snapshots. Every visited state consumes the original budget.
    """
    if not isinstance(suffix, str) or len(suffix) > MAX_PROBE_DEPTH:
        return None
    node, closure = start, None
    detailed = budget.get("detailed_trace", False)
    try:
        for depth in range(len(suffix) + 1):
            _check_budget(budget, node=True, depth=depth)
            if closure is None:
                closed, closure = (
                    _phase_call(budget, "hint_closure", _closure_state, node, offset)
                    if detailed
                    else _closure_state(node, offset)
                )
            else:
                closed = any(cursor[-1] is True for cursor in closure.values())
            _check_budget(budget)
            if closed:
                # Recorded witnesses end exactly at this target closure. A
                # polluted suggestion with trailing bytes is only a miss.
                return True if depth == len(suffix) else None
            if depth == len(suffix):
                return None
            character = suffix[depth]
            allowed = (
                _phase_call(
                    budget,
                    "hint_raw_allowed",
                    _hint_call,
                    budget,
                    "hint_raw_allowed",
                    raw_allowed,
                    node,
                )
                if detailed
                else _hint_call(budget, "hint_raw_allowed", raw_allowed, node)
            )
            _check_budget(budget)
            if character not in allowed:
                return None
            child = (
                _phase_call(
                    budget,
                    "hint_raw_add",
                    _hint_call,
                    budget,
                    "hint_raw_add",
                    raw_add,
                    node,
                    character,
                )
                if detailed
                else _hint_call(budget, "hint_raw_add", raw_add, node, character)
            )
            _check_budget(budget)
            _, closure = (
                _phase_call(
                    budget, "hint_closure", _closure_state, child, offset, closure, character
                )
                if detailed
                else _closure_state(child, offset, closure, character)
            )
            _check_budget(budget)
            node = child
        return None
    except ViabilityUnknown:
        raise
    except Exception:
        return None


class _FiniteUnsupported(Exception):
    pass


def _explicit_schema(model, budget, depth=0, root=None, refs=()):
    """Extract only explicit pinned JsonSchemaObject fields, without defaults.

    Unknown combinators/numbers/patterns are deliberately unsupported. The
    finite certificate never assumes upstream's dropped keywords make a schema
    finite. Annotation-only fields have no effect on the enumerated language.
    """
    _check_budget(budget, node=True, depth=depth)
    fields = getattr(model, "model_fields_set", None)
    if getattr(model, "ref", None) is not None:
        ref = model.ref
        if (
            not isinstance(ref, str)
            or ref in refs
            or root is None
            or not ref.startswith(("#/$defs/", "#/definitions/"))
            or len(ref[2:].split("/")) != 2
            or "~" in ref
            or fields - {"ref", "extras", "title", "description"}
            or model.extras
        ):
            raise _FiniteUnsupported()
        parts = ref[2:].split("/")
        definitions = getattr(root, "extras", {}).get(parts[0], {})
        target = definitions.get(parts[1])
        if not isinstance(target, dict):
            raise _FiniteUnsupported()
        # Resolve exactly the same pinned local definition as the raw parser.
        from lmformatenforcer.external.jsonschemaobject import JsonSchemaObject

        return _explicit_schema(JsonSchemaObject(**target), budget, depth + 1, root, refs + (ref,))
    if fields is None or not isinstance(fields, set):
        raise _FiniteUnsupported()
    annotations = {"title", "description", "$schema", "$id", "id", "examples", "example", "default"}
    supported = {
        "type",
        "enum",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "uniqueItems",
        "minItems",
        "maxItems",
        "extras",
    }
    if fields - supported - annotations or getattr(model, "extras", {}):
        raise _FiniteUnsupported()
    result = {}
    for name in fields - annotations - {"extras"}:
        value = getattr(model, name)
        if name == "properties":
            if not isinstance(value, dict):
                raise _FiniteUnsupported()
            result[name] = {
                key: _explicit_schema(child, budget, depth + 1, root, refs)
                for key, child in value.items()
            }
        elif name == "items":
            result[name] = _explicit_schema(value, budget, depth + 1, root, refs)
        else:
            result[name] = value
    if (
        "type" not in result
        and isinstance(result.get("enum"), list)
        and result["enum"]
        and all(isinstance(v, str) for v in result["enum"])
    ):
        result["type"] = "string"  # Pinned enum-only parser has a string domain.
    if not isinstance(result.get("type"), str):
        raise _FiniteUnsupported()
    return result


def _finite_domain(schema, budget, depth=0):
    """Complete bounded domain for a deliberately small explicit schema subset."""
    from .decoder_unique import _json_key

    _check_budget(budget, node=True, depth=depth)
    kind = schema["type"]
    common = {"type"}
    if kind == "string":
        if set(schema) - common - {"enum"} or not isinstance(schema.get("enum"), list):
            raise _FiniteUnsupported()
        values = schema["enum"]
        if not values or any(not isinstance(value, str) for value in values):
            raise _FiniteUnsupported()
    elif kind == "null":
        if set(schema) - common:
            raise _FiniteUnsupported()
        values = [None]
    elif kind == "boolean":
        if set(schema) - common:
            raise _FiniteUnsupported()
        values = [False, True]
    elif kind == "object":
        if (
            set(schema) - common - {"properties", "required", "additionalProperties"}
            or schema.get("additionalProperties") is not False
            or not isinstance(schema.get("properties"), dict)
            or not isinstance(schema.get("required", []), list)
        ):
            raise _FiniteUnsupported()
        properties = schema["properties"]
        required = set(schema.get("required", []))
        if not required.issubset(properties):
            raise _FiniteUnsupported()
        domains = []
        for key, child in properties.items():
            if not isinstance(key, str):
                raise _FiniteUnsupported()
            domain = _finite_domain(child, budget, depth + 1)
            domains.append((key, domain if key in required else (_MISSING,) + domain))
        values = (
            {
                key: value
                for (key, _), value in zip(domains, row, strict=True)
                if value is not _MISSING
            }
            for row in product(*(domain for _, domain in domains))
        )
    elif kind == "array":
        if (
            set(schema) - common - {"items", "uniqueItems", "minItems", "maxItems"}
            or not isinstance(schema.get("items"), dict)
            or schema.get("uniqueItems", False) not in (True, False)
        ):
            raise _FiniteUnsupported()
        items = _finite_domain(schema["items"], budget, depth + 1)
        minimum = schema.get("minItems", 0)
        maximum = schema.get("maxItems")
        if (
            type(minimum) is not int
            or minimum < 0
            or (maximum is not None and (type(maximum) is not int or maximum < 0))
        ):
            raise _FiniteUnsupported()
        if schema.get("uniqueItems"):
            maximum = min(len(items), maximum) if maximum is not None else len(items)
        if maximum is None or maximum > MAX_FINITE_DOMAIN or minimum > MAX_FINITE_DOMAIN:
            raise _FiniteUnsupported()
        values = (
            list(row)
            for length in range(minimum, maximum + 1)
            for row in (
                permutations(items, length)
                if schema.get("uniqueItems")
                else product(items, repeat=length)
            )
        )
    else:
        raise _FiniteUnsupported()
    result = {}
    for value in values:
        _check_budget(budget, node=True, depth=depth)
        result[_json_key(value)] = value
        if len(result) > MAX_FINITE_DOMAIN:
            raise _FiniteUnsupported()
    return tuple(result.values())


def _finite_residual_dead(start, offset, budget):
    """Prove dead only at a direct nested unique-array item boundary.

    Enumerate the complete current-array semantic domain, retain its completed
    item prefix (array order matters), and compare every residual with the
    outer array's exact unique history (object key order does not matter).
    Anything outside these applicability checks returns None to the old DFS.
    """
    from .decoder_unique import _JSON, _json_key

    _bump("residual_checks")
    try:
        _check_budget(budget, node=True)
        # A union needs a proof for every live branch; this small certificate
        # intentionally provides none. The old search retains branch handling.
        if any(hasattr(node, "parsers") for node in _nodes(start)):
            raise _FiniteUnsupported()
        stack = getattr(start, "object_stack", ())
        matches = [
            i
            for i, state in enumerate(stack)
            if getattr(state, "unique_array_start", None) == offset and not state.seen_list_closer
        ]
        if len(matches) != 1 or matches[0] + 1 >= len(stack):
            raise _FiniteUnsupported()
        index = matches[0]
        parent, current = stack[index : index + 2]
        if (
            not hasattr(current, "unique_seen_values")
            or not current.seen_list_opener
            or current.seen_list_closer
            or current.unique_array_start is None
        ):
            raise _FiniteUnsupported()
        prefix = getattr(start, "_xcart_unique_prefix", None)
        if (
            not isinstance(prefix, str)
            or not isinstance(parent.unique_item_start, int)
            or prefix[parent.unique_item_start : current.unique_array_start].strip(_WS)
        ):
            raise _FiniteUnsupported()
        fragment = prefix[current.unique_array_start :]
        # A partial item/escape is not a completed-item boundary. Completed
        # escaped spellings also conservatively use the old raw DFS.
        if not fragment.startswith("[") or "\\" in fragment:
            raise _FiniteUnsupported()
        position, completed, trailing_comma = 1, [], False
        while True:
            _check_budget(budget, node=True)
            while position < len(fragment) and fragment[position] in _WS:
                position += 1
            if position == len(fragment):
                break
            value, end = _JSON.raw_decode(fragment, position)
            if end == len(fragment) or fragment[end] not in ", \t\r\n":
                raise _FiniteUnsupported()
            position = end
            while position < len(fragment) and fragment[position] in _WS:
                position += 1
            if position >= len(fragment) or fragment[position] != ",":
                raise _FiniteUnsupported()
            completed.append(value)
            position += 1
            trailing_comma = True
        keys = tuple(_json_key(value) for value in completed)
        if (
            tuple(_json_key(value) for value in current.unique_seen_values) != keys
            or current.unique_seen_keys != frozenset(keys)
            or len(keys) != len(set(keys))
            or parent.unique_seen_keys
            != frozenset(_json_key(value) for value in parent.unique_seen_values)
        ):
            raise _FiniteUnsupported()
        root = getattr(getattr(start, "context", None), "model_class", None)
        schema = _explicit_schema(parent.list_member_type, budget, root=root)
        if (
            schema.get("type") != "array"
            or schema.get("uniqueItems") is not True
            or schema.get("minItems") != current.min_items
            or schema.get("maxItems") != current.max_items
            or schema.get("items") != _explicit_schema(current.list_member_type, budget, root=root)
        ):
            raise _FiniteUnsupported()
        domain = _finite_domain(schema, budget)
        for value in domain:
            _check_budget(budget, node=True)
            candidate_keys = tuple(_json_key(item) for item in value)
            if (
                candidate_keys[: len(keys)] == keys
                and len(value) >= len(keys) + int(trailing_comma)
                and _json_key(value) not in parent.unique_seen_keys
            ):
                _check_budget(budget)
                return None  # Semantic possibility is not a positive witness.
        _check_budget(budget)
        _bump("residual_dead")
        return True
    except ViabilityUnknown:
        raise
    except Exception:
        _bump("residual_unsupported")
        return None


class _UnknownScope:
    __slots__ = ("first", "parent")

    def __init__(self, parent):
        self.first = None
        self.parent = parent

    def record(self, error):
        scope = self
        while scope is not None:
            if scope.first is None:
                scope.first = error
            scope = scope.parent

    def check(self):
        if self.first is not None:
            raise self.first


@contextmanager
def capture_viability_unknown():
    """Keep the first UNKNOWN sticky only within one guarded callback.

    Upstream LMFE can catch parser exceptions and return an EOS sentinel,
    including a DEBUG-only catch in _apply_new_characters. A normal callback
    return must check this scope before using its token set. Nested callbacks
    mark their active parents too; a fresh top-level call has no old failure.
    """
    scope = _UnknownScope(_UNKNOWN_SCOPE.get())
    token = _UNKNOWN_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _UNKNOWN_SCOPE.reset(token)


@contextmanager
def detailed_viability_trace():
    """Opt in to per-node CPU diagnostics, without changing any limit.

    Production records coarse phases and every failure by default. Detailed
    raw/closure clocks are for CPU replay, because timing every searched
    character adds avoidable work to an actual generation callback.
    """
    token = _DETAILED_TRACE.set(True)
    try:
        yield
    finally:
        _DETAILED_TRACE.reset(token)


def _phase_call(budget, phase, function, *args):
    """Measure bounded proof phases; nested phase totals are inclusive.

    No text, parser, or completion is retained. The final snapshot includes
    the currently active phase when a budget check interrupts its call.
    """
    cpu = time.process_time()
    wall = time.monotonic()
    frame = (phase, cpu, wall)
    budget["active_phases"].append(frame)
    try:
        return function(*args)
    except BaseException:
        budget.setdefault("first_failed_phase", phase)
        raise
    finally:
        elapsed_cpu = max(0.0, time.process_time() - cpu)
        elapsed_wall = max(0.0, time.monotonic() - wall)
        budget["active_phases"].pop()
        row = budget["phases"].setdefault(phase, [0.0, 0.0, 0])
        row[0] += elapsed_cpu
        row[1] += elapsed_wall
        row[2] += 1
        budget["last_completed_phase"] = phase


def _trace(budget, status, reason_code=None, *, cpu_seconds=None, wall_seconds=None):
    if cpu_seconds is None:
        cpu_seconds = max(0.0, time.process_time() - budget["cpu_started"])
    if wall_seconds is None:
        wall_seconds = max(0.0, time.monotonic() - budget["wall_started"])
    phases = {key: list(row) for key, row in budget.get("phases", {}).items()}
    for name, cpu, wall in budget.get("active_phases", ()):
        row = phases.setdefault(name, [0.0, 0.0, 0])
        row[0] += max(0.0, time.process_time() - cpu)
        row[1] += max(0.0, time.monotonic() - wall)
        row[2] += 1
    return {
        "status": status,
        "reason_code": reason_code,
        "nodes": budget["nodes"],
        "cpu_seconds": cpu_seconds,
        "wall_seconds": wall_seconds,
        # This is a clock difference, not proof of scheduler/OS causation.
        "off_cpu_estimate_seconds": max(0.0, wall_seconds - cpu_seconds),
        "phase_cpu_seconds": {key: row[0] for key, row in phases.items()},
        "phase_wall_seconds": {key: row[1] for key, row in phases.items()},
        "phase_calls": {key: row[2] for key, row in phases.items()},
        "phase_totals_are_inclusive": True,
        "active_phase_stack": [frame[0] for frame in budget.get("active_phases", ())],
        "first_failed_phase": budget.get("first_failed_phase"),
        "last_completed_phase": budget.get("last_completed_phase"),
        "last_primitive_call": budget.get("last_primitive_call"),
        "last_primitive_stage": budget.get("last_primitive_stage"),
        "first_failed_primitive": budget.get("first_failed_primitive"),
        "detailed_phase_trace": budget.get("detailed_trace", False),
        "node_limit": MAX_PROBE_NODES,
        "depth_limit": MAX_PROBE_DEPTH,
        "cpu_seconds_limit": MAX_PROBE_CPU_SECONDS,
        "wall_seconds_limit": MAX_PROBE_WALL_WATCHDOG_SECONDS,
        "wall_diagnostic_seconds": MAX_PROBE_WALL_SECONDS,
        "wall_diagnostic_exceeded": wall_seconds > MAX_PROBE_WALL_SECONDS,
        "resource_policy_id": BUDGET_POLICY_ID,
    }


class ViabilityUnknown(RuntimeError):
    """Cannot establish viability inside fixed work/watchdog bounds; stop."""

    def __init__(self, *args):
        super().__init__(*args)
        scope = _UNKNOWN_SCOPE.get()
        if scope is not None:
            scope.record(self)


def _budget_unknown(kind, budget, *, cpu_seconds=None, wall_seconds=None):
    if cpu_seconds is None:
        cpu_seconds = time.process_time() - budget["cpu_started"]
    if wall_seconds is None:
        wall_seconds = time.monotonic() - budget["wall_started"]
    reason = "VIABILITY_" + kind + "_BUDGET_EXCEEDED"
    resources = _trace(
        budget, "UNKNOWN", reason, cpu_seconds=cpu_seconds, wall_seconds=wall_seconds
    )
    error = ViabilityUnknown(
        reason
        + ":nodes="
        + str(resources["nodes"])
        + ":cpu_seconds="
        + format(cpu_seconds, ".9f")
        + ":wall_seconds="
        + format(wall_seconds, ".9f")
    )
    error.reason_code, error.resources = reason, resources
    return error


def _nodes(parser):
    seen = set()
    pending = [parser]
    while pending:
        node = pending.pop()
        node_id = id(node)
        if node_id in seen:
            continue
        seen.add(node_id)
        yield node
        branches = getattr(node, "parsers", ())
        stack = getattr(node, "object_stack", ())
        if branches:
            pending.extend(branches)
        if stack:
            pending.extend(stack)


def _snapshot_contexts(parser):
    # A typical native stack shares one context across all its frames. Keep
    # that context in a local identity check and allocate the deduplication
    # map only for foreign contexts. Visit every reachable frame on each raw
    # call, including union branches with their own mutable context.
    primary = None
    primary_snapshot = ()
    foreign = None
    seen = set()
    pending = [parser]
    while pending:
        node = pending.pop()
        node_id = id(node)
        if node_id in seen:
            continue
        seen.add(node_id)
        context = getattr(node, "context", _MISSING)
        if context is _MISSING:
            context = getattr(getattr(node, "root", None), "context", None)
        if context is not None and context is not primary:
            if primary is None:
                primary = context
                primary_snapshot = (
                    (
                        context,
                        getattr(context, "active_parser", _MISSING),
                        getattr(context, "_xcart_unique_incoming_prefix", _MISSING),
                    ),
                )
            else:
                if foreign is None:
                    foreign = {}
                context_id = id(context)
                if context_id not in foreign:
                    foreign[context_id] = (
                        context,
                        getattr(context, "active_parser", _MISSING),
                        getattr(context, "_xcart_unique_incoming_prefix", _MISSING),
                    )
        branches = getattr(node, "parsers", ())
        stack = getattr(node, "object_stack", ())
        if branches:
            pending.extend(branches)
        if stack:
            pending.extend(stack)
    return primary_snapshot if foreign is None else primary_snapshot + tuple(foreign.values())


def _restore_contexts(saved):
    for context, active, incoming in saved:
        if active is _MISSING:
            if hasattr(context, "active_parser"):
                del context.active_parser
        else:
            context.active_parser = active
        if incoming is _MISSING:
            if hasattr(context, "_xcart_unique_incoming_prefix"):
                del context._xcart_unique_incoming_prefix
        else:
            context._xcart_unique_incoming_prefix = incoming


@contextmanager
def _contexts(parser):
    saved = _snapshot_contexts(parser)
    try:
        yield
    finally:
        _restore_contexts(saved)


def _hint_call(budget, phase, function, parser, *args):
    return _call(function, parser, *args, budget=budget, phase=phase)


def _check_primitive_watchdog(budget, phase, stage):
    if time.monotonic() - budget["wall_started"] <= MAX_PROBE_WALL_WATCHDOG_SECONDS:
        return
    # This records where the clock crossed the limit. It does not establish
    # whether a primitive was running or the process was suspended meanwhile.
    budget.setdefault(
        "first_failed_primitive",
        {
            "call": phase,
            "stage": stage,
            "exception_type": "ViabilityUnknown",
            "observed_at": "AFTER_PRIMITIVE",
        },
    )
    _check_budget(budget)


def _call(function, parser, *args, budget=None, phase=None):
    # Raw transitions are the hot path. The direct try/finally has the same
    # snapshot/restore contract without allocating a contextmanager generator
    # for every allowed-character query and every searched character.
    # The watchdog samples each tracked stage boundary. Detailed inclusive
    # timing remains opt-in. Keep the untracked raw call path unchanged.
    if budget is None:
        saved = _snapshot_contexts(parser)
        try:
            return function(parser, *args)
        finally:
            _restore_contexts(saved)
    detailed = budget is not None and budget.get("detailed_trace", False)
    budget["last_primitive_call"] = phase
    budget["last_primitive_stage"] = "context_snapshot"
    saved = (
        _phase_call(budget, phase + ".context_snapshot", _snapshot_contexts, parser)
        if detailed
        else _snapshot_contexts(parser)
    )
    _check_primitive_watchdog(budget, phase, "context_snapshot")
    succeeded = False
    try:
        budget["last_primitive_stage"] = "raw"
        result = (
            _phase_call(budget, phase + ".raw", function, parser, *args)
            if detailed
            else function(parser, *args)
        )
        _check_primitive_watchdog(budget, phase, "raw")
        succeeded = True
        return result
    except Exception as exc:
        budget.setdefault(
            "first_failed_primitive",
            {
                "call": phase,
                "stage": budget["last_primitive_stage"],
                "exception_type": type(exc).__name__,
            },
        )
        raise
    finally:
        budget["last_primitive_stage"] = "context_restore"
        if detailed:
            _phase_call(budget, phase + ".context_restore", _restore_contexts, saved)
        else:
            _restore_contexts(saved)
        if succeeded:
            _check_primitive_watchdog(budget, phase, "context_restore")


def _tops(parser):
    branches = getattr(parser, "parsers", None)
    if branches is not None:
        for branch in branches:
            yield from _tops(branch)
    elif getattr(parser, "object_stack", None):
        top = parser.object_stack[-1]
        if hasattr(top, "parsers") or hasattr(top, "object_stack"):
            yield from _tops(top)
        else:
            yield top
    else:
        yield parser


def _open_string(state):
    return (
        hasattr(state, "seen_opening_quote")
        and state.seen_opening_quote
        and not state.seen_closing_quote
        and getattr(state, "require_closing_quote", True)
    )


def _unbounded_string(state):
    if (
        not _open_string(state)
        or getattr(state, "allowed_strings", None)
        or getattr(state, "max_length", None) is not None
    ):
        return False
    pattern = getattr(state, "pattern", None)
    if pattern:
        pattern = pattern.removeprefix("^").removesuffix("$")
        if pattern != r"[\s\S]*\S[\s\S]*":
            return False
    return True


def _can_close_quote(state):
    # In a pending JSON escape, a raw quote is string content rather than the
    # closing delimiter. It must not trigger a whole-array suffix probe.
    return _open_string(state) and not getattr(state, "escape_mode", "")


def _free_string(state):
    # Fresh-closing symmetry is valid only at a complete decoded boundary.
    return _unbounded_string(state) and _can_close_quote(state)


def _probe_candidates(parser, allowed):
    tops = list(_tops(parser))
    unbounded = [top for top in tops if _unbounded_string(top)]
    if not unbounded:
        return tuple(dict.fromkeys(allowed))
    if len(tops) == 1:
        # The open primitive cannot end; all current raw characters come from
        # this string state. Every legal escape/body continuation can still be
        # extended to a fresh value. Only its actual delimiter needs a proof.
        return ('"',) if _can_close_quote(tops[0]) and '"' in allowed else ()
    # A union needs a real accepting branch for the current character. In
    # particular, a Unicode-escape branch does not make another finite branch's
    # closing quote live. This less common path preserves branch membership.
    extendable = set()
    for top in unbounded:
        body = set(top.get_allowed_characters())
        if _can_close_quote(top):
            body.discard('"')
        extendable.update(body)
    return tuple(c for c in dict.fromkeys(allowed) if c not in extendable)


def _closed_at(prefix, offset):
    if offset >= len(prefix) or prefix[offset] != "[":
        raise ViabilityUnknown("VIABILITY_ARRAY_PREFIX_IDENTITY_LOST")
    depth = 0
    for match in _STRUCTURAL_TOKEN.finditer(prefix, offset):
        c = match.group()[0]
        if c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if depth == 0:
                return c == "]"
    return False


def _target_closed(parser, offset):
    prefixes = [
        node._xcart_unique_prefix
        for node in _nodes(parser)
        if hasattr(node, "_xcart_unique_prefix")
    ]
    if not prefixes:
        raise ViabilityUnknown("VIABILITY_RAW_PREFIX_REQUIRED")
    relevant = [prefix for prefix in prefixes if offset < len(prefix) and prefix[offset] == "["]
    if not relevant:
        raise ViabilityUnknown("VIABILITY_ARRAY_PREFIX_IDENTITY_LOST")
    return any(_closed_at(prefix, offset) for prefix in relevant)


def _advance_closure(cursor, characters):
    """Exact JSON quote/escape and bracket automaton, with resumable state.

    Only structural closure is cached, never whether a parser character is
    allowed or whether a completion exists. The immutable cursor belongs to
    one DFS path; a sibling receives its parent's cursor, not its sibling's.
    """
    depth, quoted, escaped, closed = cursor
    if closed is not None:
        return cursor
    for character in characters:
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character in "[{":
            depth += 1
        elif character in "]}":
            depth -= 1
            if depth == 0:
                return (depth, quoted, escaped, character == "]")
    return (depth, quoted, escaped, None)


def _closure_state(parser, offset, parent=None, character=None):
    """Return closure and a path-local exact-prefix cursor for every branch.

    Raw transitions normally append exactly one character. Validate that fact
    against each actual parser prefix before reusing a cursor. Unusual union
    branches or a different historical prefix get an independent full scan.
    No schema/config/history-independent semantic memo is introduced.
    """
    expected = (
        {} if parent is None else {prefix + character: cursor for prefix, cursor in parent.items()}
    )
    result = {}
    found_prefix = False
    # Each searched raw character comes through here. Collect relevant
    # distinct prefixes and their cursors in one complete graph traversal,
    # without allocating two intermediate sets or fetching an attribute twice.
    # Every actual union branch is still visited; no topology/history memo is
    # used, and an unfamiliar branch always gets its own full-prefix scan.
    for node in _nodes(parser):
        prefix = getattr(node, "_xcart_unique_prefix", _MISSING)
        if prefix is _MISSING:
            continue
        found_prefix = True
        if prefix in result or offset >= len(prefix) or prefix[offset] != "[":
            continue
        cursor = expected.get(prefix)
        if cursor is None:
            cursor = _advance_closure((0, False, False, None), prefix[offset:])
        else:
            cursor = _advance_closure(cursor, character)
        result[prefix] = cursor
    if not found_prefix:
        raise ViabilityUnknown("VIABILITY_RAW_PREFIX_REQUIRED")
    if not result:
        raise ViabilityUnknown("VIABILITY_ARRAY_PREFIX_IDENTITY_LOST")
    return any(cursor[-1] is True for cursor in result.values()), result


def _config_key(parser):
    config = getattr(parser, "config", None)
    return tuple(
        getattr(config, key, None)
        for key in (
            "alphabet",
            "max_json_array_length",
            "max_consecutive_whitespaces",
            "force_json_field_order",
        )
    )


def _fresh_closing_key(parser, offsets):
    """Exact symmetry only for a fresh unbounded string's closing quote.

    Supported schemas have no cross-field conditionals. If this decoded field
    differs from that projection in every forbidden item, its spelling cannot
    affect equality. Keep all other prefix/context/history/config in the key.
    """
    stack = getattr(parser, "object_stack", ())
    if (
        not stack
        or not _free_string(stack[-1])
        or not hasattr(stack[-1], "escape_mode")
        or not hasattr(stack[-1], "has_nonwhite")
    ):
        return None
    current = stack[-1]
    prefix = getattr(parser, "_xcart_unique_prefix", None)
    if prefix is None:
        return None
    histories = []
    for offset in offsets:
        matches = [
            (i, state)
            for i, state in enumerate(stack)
            if getattr(state, "unique_array_start", None) == offset
        ]
        if len(matches) != 1:
            return None
        index, state = matches[0]
        path = []
        for frame in stack[index + 1 : -1]:
            if hasattr(frame, "existing_keys"):
                if getattr(
                    getattr(frame, "current_stage", None), "value", ""
                ) != "ParsingValue" or not isinstance(frame.current_key, str):
                    return None
                path.append(frame.current_key)
            elif hasattr(frame, "num_items_seen"):
                path.append(frame.num_items_seen)
            else:
                return None
        values = getattr(state, "unique_seen_values", ())
        for value in values:
            for part in path:
                try:
                    value = value[part]
                except (KeyError, IndexError, TypeError):
                    value = _MISSING
                    break
            if isinstance(value, str) and value == current.parsed_string:
                return None
        histories.append((offset, getattr(state, "unique_seen_keys", frozenset())))
    # We already know this is inside a legal open JSON string. Find its latest
    # unescaped quote backwards, rather than scanning a long whole-document
    # prefix in Python at each vocabulary-trie node.
    opening = prefix.rfind('"')
    while opening >= 0:
        backslashes = 0
        before = opening - 1
        while before >= 0 and prefix[before] == "\\":
            backslashes += 1
            before -= 1
        if backslashes % 2 == 0:
            break
        opening = prefix.rfind('"', 0, opening)
    if opening < 0:
        return None
    return (
        "fresh_unbounded_string_closure",
        getattr(parser, "context", None),
        prefix[: opening + 1],
        tuple(histories),
        _config_key(parser),
        getattr(current, "min_length", None),
        current.has_nonwhite if hasattr(current, "has_nonwhite") else bool(current.parsed_string),
    )


@lru_cache(maxsize=512)
def _ordered_characters(chars, inside_string):
    unique = set(chars)
    if not inside_string:
        unique.difference_update(_WS)  # Structural whitespace cannot create a completion.
    preferred = (
        '"A1B02X3Y4Z56789]}{},:.-+truefalsn\\u'
        if inside_string
        else ']}"{},:A1B02X3Y4Z56789.-+truefalsn\\u'
    )
    ordered = [c for c in dict.fromkeys(preferred) if c in unique]
    unique.difference_update(ordered)
    return tuple(ordered + sorted(unique))


def _ordered(chars, inside_string):
    # Preserve the exact old sequence, but do not construct/sort a potentially
    # huge Unicode tail before trying its short preferred prefix. A concrete
    # witness often finishes there. Only exhausting that prefix pays for the
    # old complete ordering; it remains bounded/memoized and branch-local.
    preferred = (
        '"A1B02X3Y4Z56789]}{},:.-+truefalsn\\u'
        if inside_string
        else ']}"{},:A1B02X3Y4Z56789.-+truefalsn\\u'
    )
    preferred = tuple(dict.fromkeys(preferred))
    for c in preferred:
        if c in chars:
            yield c
    for c in _ordered_characters(chars, inside_string):
        if c not in preferred:
            yield c


def _probe_number_characters(parser, chars):
    # Existential-search quotient only: extending a zero coefficient's
    # exponent never changes its JSON numerical value. Keep one initial digit
    # spelling and then only non-digit continuations. Actual runtime characters
    # are not removed by this normalization; their own probes find the same
    # semantic completion, if one exists.
    tops = list(_tops(parser))
    exponent_parts = []
    for top in tops:
        if not hasattr(top, "allow_floating_point") or not getattr(top, "seen_exponent", False):
            return chars
        match = re.fullmatch(r"-?0(?:\.0+)?[eE]([+-]?\d*)", top.parsed_string)
        if match is None:
            return chars
        exponent_parts.append(match.group(1).lstrip("+-"))
    if not tops:
        return chars
    if all(part for part in exponent_parts):
        return "".join(c for c in chars if c not in "0123456789")
    if all(not part for part in exponent_parts):
        return "".join(c for c in chars if c not in "123456789")
    return chars


def _probe(start, offset, raw_allowed, raw_add, budget):
    _bump("probes")
    detailed = budget.get("detailed_trace", False)
    _check_budget(budget)
    hint_key = _hint_key(start, offset, raw_allowed, raw_add)
    scope = _WITNESS_SCOPE.get()
    if scope is not None and hint_key in scope.hints:
        for suffix in scope.hints[hint_key]:
            _bump("hint_attempts")
            if (
                _phase_call(
                    budget,
                    "hint_validation",
                    _validate_witness,
                    start,
                    offset,
                    suffix,
                    raw_allowed,
                    raw_add,
                    budget,
                )
                is True
            ):
                _bump("hint_hits")
                return True
            _bump("hint_misses")
    if _phase_call(budget, "finite_residual", _finite_residual_dead, start, offset, budget) is True:
        return False
    _bump("dfs_searches")
    # Iterators make the complete search lazy; a large string alphabet is not
    # eagerly expanded before a short concrete completion witness is tried.
    stack = [(start, 0, None, None, "")]
    depth_unknown = False
    while stack:
        cpu_seconds = time.process_time() - budget["cpu_started"]
        wall_seconds = time.monotonic() - budget["wall_started"]
        if budget["nodes"] >= MAX_PROBE_NODES:
            raise _budget_unknown(
                "NODE", budget, cpu_seconds=cpu_seconds, wall_seconds=wall_seconds
            )
        if cpu_seconds > MAX_PROBE_CPU_SECONDS:
            raise _budget_unknown("CPU", budget, cpu_seconds=cpu_seconds, wall_seconds=wall_seconds)
        if wall_seconds > MAX_PROBE_WALL_WATCHDOG_SECONDS:
            raise _budget_unknown(
                "WALL_WATCHDOG", budget, cpu_seconds=cpu_seconds, wall_seconds=wall_seconds
            )
        node, depth, choices, closure, incoming = stack[-1]
        if choices is None:
            budget["nodes"] += 1
            _bump("nodes")
            if closure is None:
                closed, closure = (
                    _phase_call(budget, "probe_closure", _closure_state, node, offset)
                    if detailed
                    else _closure_state(node, offset)
                )
            else:
                closed = any(cursor[-1] is True for cursor in closure.values())
            if closed:
                _check_budget(budget)
                _remember_witness(hint_key, "".join(frame[4] for frame in stack[1:]))
                return True
            if depth >= MAX_PROBE_DEPTH:
                # One infinite branch must not hide a finite witness in a
                # sibling. Defer its UNKNOWN while exploring other branches;
                # if none succeeds, it still forbids a False/dead conclusion.
                depth_unknown = True
                stack.pop()
                continue
            raw_chars = _call(raw_allowed, node, budget=budget, phase="probe_raw_allowed")
            chars = _probe_number_characters(node, raw_chars)
            choices = _ordered(chars, any(_open_string(top) for top in _tops(node)))
            stack[-1] = (node, depth, choices, closure, incoming)
        try:
            c = next(choices)
        except StopIteration:
            stack.pop()
            continue
        child = _call(raw_add, node, c, budget=budget, phase="probe_raw_add")
        _, child_closure = (
            _phase_call(budget, "probe_closure", _closure_state, child, offset, closure, c)
            if detailed
            else _closure_state(child, offset, closure, c)
        )
        stack.append((child, depth + 1, None, child_closure, c))
    if depth_unknown:
        raise _budget_unknown("DEPTH", budget)
    return False


def _remember(key, value):
    _CACHE[key] = value
    _CACHE.move_to_end(key)
    while len(_CACHE) > MAX_CACHE_ENTRIES:
        _CACHE.popitem(last=False)


def _cache_key(parser, offsets, character, raw_allowed, raw_add):
    symmetry = _fresh_closing_key(parser, offsets) if character == '"' else None
    return (
        symmetry if symmetry is not None else parser,
        _config_key(parser),
        offsets,
        character,
        raw_allowed,
        raw_add,
    )


def filter_live_characters(parser, allowed, target_array_offsets, *, raw_allowed, raw_add):
    offsets = tuple(sorted(set(target_array_offsets)))
    if not offsets or not allowed:
        return allowed
    if any(type(offset) is not int or offset < 0 for offset in offsets):
        raise ViabilityUnknown("VIABILITY_INVALID_TARGET_OFFSET")
    budget = {
        "nodes": 0,
        "cpu_started": time.process_time(),
        "wall_started": time.monotonic(),
        "phases": {},
        "active_phases": [],
        "detailed_trace": _DETAILED_TRACE.get(),
    }
    status = "PASS"
    reason = None
    try:
        # Legal unbounded escape/body characters may still become a fresh value.
        # A real unescaped closing quote must prove the whole target closure.
        candidates = _phase_call(budget, "candidate_setup", _probe_candidates, parser, allowed)
        rejected = set()
        saved = _phase_call(budget, "context_snapshot", _snapshot_contexts, parser)
        try:
            for c in candidates:
                if c in _WS and not any(_open_string(top) for top in _tops(parser)):
                    continue
                key = _phase_call(
                    budget, "cache_key", _cache_key, parser, offsets, c, raw_allowed, raw_add
                )
                # Negative answers are bound to the actual immutable parser
                # identity. Only an existing qualified positive symmetry key
                # may be read for a different fresh-string spelling.
                exact_key = (parser, _config_key(parser), offsets, c, raw_allowed, raw_add)
                cached_key = exact_key if exact_key in _CACHE else key
                if cached_key in _CACHE and (cached_key == exact_key or _CACHE[cached_key] is True):
                    _bump("cache_hits")
                    live = _CACHE[cached_key]
                    _CACHE.move_to_end(cached_key)
                else:
                    child = _phase_call(budget, "initial_transition", _call, raw_add, parser, c)
                    live = _phase_call(
                        budget,
                        "witness_search",
                        _probe,
                        child,
                        offsets[0],
                        raw_allowed,
                        raw_add,
                        budget,
                    )
                    _remember(key if live else exact_key, live)
                if not live:
                    rejected.add(c)
        finally:
            _phase_call(budget, "context_restore", _restore_contexts, saved)
        _check_budget(budget)
        return allowed if not rejected else "".join(c for c in allowed if c not in rejected)
    except ViabilityUnknown as exc:
        _bump("unknowns")
        status = "UNKNOWN"
        reason = getattr(exc, "reason_code", str(exc).split(":", 1)[0])
        exc.reason_code = reason
        exc.resources = _trace(budget, status, reason)
        scope = _UNKNOWN_SCOPE.get()
        if scope is not None:
            scope.record(exc)
        raise
    except Exception as exc:
        _bump("unknowns")
        status = "UNKNOWN"
        reason = "VIABILITY_RAW_TRANSITION_FAILED"
        error = ViabilityUnknown(reason + ":" + type(exc).__name__)
        error.reason_code = reason
        error.resources = _trace(budget, status, reason)
        raise error from exc
    finally:
        trace = _trace(budget, status, reason)
        if trace["wall_diagnostic_exceeded"]:
            _bump("elapsed_diagnostic_overruns")
        _STATS["last_trace"] = trace


def viability_stats():
    return {
        **_STATS,
        "cache_entries": len(_CACHE),
        "cache_limit": MAX_CACHE_ENTRIES,
        "node_limit": MAX_PROBE_NODES,
        "depth_limit": MAX_PROBE_DEPTH,
        "cpu_seconds_limit": MAX_PROBE_CPU_SECONDS,
        "wall_seconds_limit": MAX_PROBE_WALL_WATCHDOG_SECONDS,
        "wall_diagnostic_seconds": MAX_PROBE_WALL_SECONDS,
        "resource_policy_id": BUDGET_POLICY_ID,
    }
