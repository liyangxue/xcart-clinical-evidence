"""Pinned project compatibility, shared by generation and preflight.

The installed package is untouched. Schema language and independent output
validation remain authoritative; process-local adapters add missing guards.
"""

from importlib.metadata import version

_installed = False


def make_json_schema_parser(schema):
    """Return the production parser, installing the narrow pinned fix once."""
    global _installed
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.characterlevelparser import ForceStopParser
    from lmformatenforcer.jsonschemaparser import (
        ListParsingState,
        PrimitiveParsingState,
    )

    if not _installed:
        if version("lm-format-enforcer") != "0.11.3":
            raise RuntimeError("JSON decoder compatibility requires lm-format-enforcer 0.11.3")
        original = ListParsingState.add_character

        def add_character(state, character):
            if character != "[" or state.max_items != 0:
                return original(state, character)
            if state.min_items is not None and state.min_items > 0:
                raise ValueError("Array schema has minItems greater than maxItems=0")
            # Clone using the upstream implementation, without pushing an item.
            updated = PrimitiveParsingState.add_character(state, character)
            updated.seen_list_opener = True
            updated.root.context.active_parser.object_stack.append(
                ForceStopParser(allow_whitespace=True)
            )
            return updated

        # Upstream recursively constructs parser states internally. This explicit
        # process-local adapter covers those states too; site-packages is untouched.
        ListParsingState.add_character = add_character
        _installed = True
    from .decoder_names import install_name_compat
    from .decoder_unique import install_unique_items_compat

    install_name_compat()
    install_unique_items_compat(schema)
    return JsonSchemaParser(schema)
