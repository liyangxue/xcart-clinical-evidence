"""Shared explicit parser settings; schema maxItems always remains authoritative.

LMFE 0.11.3's default max_json_array_length=20 silently limits arrays whose
schema has no maximum. Zero disables that fallback (upstream ListParsingState),
while preserving explicit schema maxima and the existing pinned empty fix.
The physical generation's 3072-token cap is unchanged.
"""

import time


def make_parser(schema, policy):
    from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser
    from lmformatenforcer.characterlevelparser import COMPLETE_ALPHABET

    from .decoder import make_json_schema_parser

    # Install the pinned empty-array, string and unique-item compatibility
    # adapters. The returned default-configuration parser is never used.
    make_json_schema_parser(schema)
    expected = {
        "max_json_array_length": 0,
        "max_consecutive_whitespaces": 12,
        "force_json_field_order": False,
        "alphabet_policy": "ACTUAL_TOKENIZER_ALPHABET",
    }
    if policy != expected:
        raise ValueError("SEALED_EXPLICIT_SHARED_PARSER_POLICY_REQUIRED")
    return JsonSchemaParser(
        schema,
        config=CharacterLevelParserConfig(
            alphabet=COMPLETE_ALPHABET,
            max_json_array_length=0,
            max_consecutive_whitespaces=12,
            force_json_field_order=False,
        ),
    )


def build_prefix(tokenizer_or_vocabulary, schema, policy):
    """Restore the bound policy after upstream TokenEnforcer resets config.

    LMFE 0.11.3 TokenEnforcer.__init__ replaces parser.config with a new default
    configuration to inject the tokenizer alphabet. Restore the three explicit
    settings before the first prefix call, retaining that actual alphabet. This
    wrapper is shared by live generation and the full-token gate.
    """
    from lmformatenforcer.integrations.transformers import (
        build_transformers_prefix_allowed_tokens_fn,
    )

    parser = make_parser(schema, policy)
    callback = build_transformers_prefix_allowed_tokens_fn(tokenizer_or_vocabulary, parser)
    enforcer = callback.token_enforcer
    if enforcer.root_parser is not parser or enforcer.prefix_states:
        raise RuntimeError("PINNED_TOKEN_ENFORCER_INITIALIZATION_CHANGED")
    configuration = parser.config
    configuration.max_json_array_length = policy["max_json_array_length"]
    configuration.max_consecutive_whitespaces = policy["max_consecutive_whitespaces"]
    configuration.force_json_field_order = policy["force_json_field_order"]
    parser.config = configuration
    if parser.config.max_json_array_length != 0:
        raise RuntimeError("BOUND_ARRAY_POLICY_NOT_APPLIED_TO_ACTUAL_TOKEN_ENFORCER")
    from .decoder_viability import (
        ViabilityUnknown,
        capture_viability_unknown,
        capture_witness_hints,
    )

    poisoned = None
    counters = (
        "probes",
        "nodes",
        "cache_hits",
        "unknowns",
        "dfs_searches",
        "hint_attempts",
        "hint_hits",
        "hint_misses",
        "residual_checks",
        "residual_dead",
        "residual_unsupported",
        "elapsed_diagnostic_overruns",
    )
    metrics = {
        "calls": 0,
        "failed_callbacks": 0,
        "unknown_callbacks": 0,
        "total_cpu_seconds": 0.0,
        "total_wall_seconds": 0.0,
        "max_cpu_seconds": 0.0,
        "max_wall_seconds": 0.0,
        **{name: 0 for name in counters},
    }

    def checked_callback(*args, **kwargs):
        # LMFE may catch an internal parser UNKNOWN and return an EOS sentinel
        # without an ERROR log. Preserve the original failure independently of
        # logging; it must never become an allowed token or a completed call.
        nonlocal poisoned
        cpu, wall = time.process_time(), time.monotonic()
        unknown_scope = witness_scope = None
        try:
            with capture_viability_unknown() as scope, capture_witness_hints() as hints:
                unknown_scope, witness_scope = scope, hints
                try:
                    if poisoned is not None:
                        scope.record(poisoned)
                        scope.check()
                    allowed = callback(*args, **kwargs)
                    scope.check()
                    return allowed
                except Exception as exc:
                    if isinstance(exc, ViabilityUnknown):
                        scope.record(exc)
                    if scope.first is not None:
                        # LMFE may already have cached ForceStop/EOS for this
                        # failed parser. This callback can never be reused safely.
                        # A separately built callback has its own fresh identity.
                        poisoned = scope.first
                    raise
        except BaseException:
            metrics["failed_callbacks"] += 1
            raise
        finally:
            elapsed_cpu, elapsed_wall = time.process_time() - cpu, time.monotonic() - wall
            metrics["calls"] += 1
            metrics["total_cpu_seconds"] += elapsed_cpu
            metrics["total_wall_seconds"] += elapsed_wall
            metrics["max_cpu_seconds"] = max(metrics["max_cpu_seconds"], elapsed_cpu)
            metrics["max_wall_seconds"] = max(metrics["max_wall_seconds"], elapsed_wall)
            metrics["unknown_callbacks"] += int(
                unknown_scope is not None and unknown_scope.first is not None
            )
            if witness_scope is not None:
                for name in counters:
                    metrics[name] += witness_scope.counts.get(name, 0)

    checked_callback.token_enforcer = enforcer
    # Small callback-owned cumulative receipt; no text/token paths are kept.
    checked_callback.decoder_callback_metrics = metrics
    return checked_callback
