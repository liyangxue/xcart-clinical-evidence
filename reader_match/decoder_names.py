"""LMFE 0.11.3 exact trie traversal and public nonwhite-string compatibility.

Patterned JSON names disable the upstream free-text shortcut. The upstream
collector repeatedly intersects each tiny trie-node child set with a large
Unicode *string*, scanning that string at every node. This adapter only changes
the representation of character membership. It never caches allowed tokens by
parser state, edits a schema, or removes vocabulary. A separate narrow parser
branch implements the unchanged public nonwhite pattern over decoded JSON
strings, repairing upstream rejection of schema-valid escaped spellings.

For the exact unbounded public nonwhite-string state, a vocabulary-only index
also caches suffixes containing solely raw body characters. Every quote,
backslash, control and subsequent cross-field path still uses the complete
parser. This does not reuse the upstream quote-ending freetext cache.
"""

from functools import lru_cache
from importlib.metadata import version

_installed = False
_original_collector = None
_original_string_allowed = None
_original_get_parser = None
_original_json_allowed = None
MAX_PLAIN_INDEX_NODES = 1_000_000
MAX_PLAIN_INDEX_TOKEN_REFS = 8_000_000
MAX_PLAIN_INDEX_CHILD_REFS = 1_000_000
MAX_PLAIN_INDEX_BODY_DOMAINS = 4
_PLAIN_INDEX_ATTRIBUTE = "_xcart_exact_plain_body_index_v3"


class PlainBodyIndexLimit(RuntimeError):
    """A vocabulary index cannot be built within its explicit capacity."""


def _plain_character(character):
    return len(character) == 1 and ord(character) >= 0x20 and character not in '"\\'


@lru_cache(maxsize=512)
def _valid_plain_body_domain(domain):
    """Pure frozenset qualification; reuse its result, never parser decisions."""
    return all(_plain_character(character) for character in domain)


# Exact built-in tuples let CPython naturally untrack leaf rows containing
# only token integers, empty child tuples and a bool. A slots instance stays
# GC-tracked even for that immutable payload; hundreds of thousands of such
# live rows made full-heap collection dominate unrelated viability calls.
# Keep the same payload, trie identity, traversal and all capacity limits.
_ROW_TOKENS, _ROW_RISKY, _ROW_HAS_TOKENS = range(3)


class _PlainBodyIndex:
    """One trie/body-domain identity; bounded postorder, no parser cache."""

    def __init__(
        self, tree, eos_ids, body_domain, *, node_budget, token_ref_budget, child_ref_budget
    ):
        self.root = tree.root
        self.eos_ids = eos_ids
        self.body_domain = body_domain
        self.rows = {}
        self.token_refs = self.child_refs = 0
        pending, order, seen = [tree.root], [], set()
        while pending:
            node = pending.pop()
            if node in seen:
                raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_REQUIRES_ACYCLIC_NONSHARED_TRIE")
            seen.add(node)
            order.append(node)
            if len(order) > node_budget:
                raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_NODE_CAP_EXCEEDED")
            if any(token in eos_ids for token in node.tokens):
                raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_EOS_IN_REGULAR_TRIE_NOT_QUALIFIED")
            self.child_refs += len(node.children)
            if self.child_refs > child_ref_budget:
                raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_CHILD_REFERENCE_CAP_EXCEEDED")
            pending.extend(node.children.values())
        for node in reversed(order):
            values, risky, has_tokens = list(node.tokens), [], bool(node.tokens)
            if self.token_refs + len(values) > token_ref_budget:
                raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_TOKEN_REFERENCE_CAP_EXCEEDED")
            for character, child in node.children.items():
                child_row = self.rows[child]
                has_tokens = has_tokens or child_row[_ROW_HAS_TOKENS]
                if character in body_domain:
                    if (
                        self.token_refs + len(values) + len(child_row[_ROW_TOKENS])
                        > token_ref_budget
                    ):
                        raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_TOKEN_REFERENCE_CAP_EXCEEDED")
                    values.extend(child_row[_ROW_TOKENS])
                    if child_row[_ROW_RISKY]:
                        risky.append((character, child))
                elif child_row[_ROW_HAS_TOKENS]:
                    risky.append((character, child))
            self.token_refs += len(values)
            if self.token_refs > token_ref_budget:
                raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_TOKEN_REFERENCE_CAP_EXCEEDED")
            self.rows[node] = (tuple(values), tuple(risky), has_tokens)
        self.node_count = len(order)


class _PlainBodyIndexCache:
    """Capacity limits apply to the sum across every retained body domain."""

    def __init__(self, tree, eos_ids):
        self.root, self.eos_ids = tree.root, eos_ids
        self.domains = {}
        self.nodes = self.token_refs = self.child_refs = 0

    def get(self, tree, domain):
        if domain not in self.domains:
            if len(self.domains) >= MAX_PLAIN_INDEX_BODY_DOMAINS:
                raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_BODY_DOMAIN_CAP_EXCEEDED")
            index = _PlainBodyIndex(
                tree,
                self.eos_ids,
                domain,
                node_budget=MAX_PLAIN_INDEX_NODES - self.nodes,
                token_ref_budget=MAX_PLAIN_INDEX_TOKEN_REFS - self.token_refs,
                child_ref_budget=MAX_PLAIN_INDEX_CHILD_REFS - self.child_refs,
            )
            self.nodes += index.node_count
            self.token_refs += index.token_refs
            self.child_refs += index.child_refs
            self.domains[domain] = index
        return self.domains[domain]


def _plain_body_index(enforcer, domain=None):
    tree = enforcer.tokenizer_tree
    if domain is None:
        domain = _actual_plain_body_domain(enforcer.root_parser.get_allowed_characters())
    if not isinstance(domain, frozenset) or not _valid_plain_body_domain(domain):
        raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_INVALID_BODY_DOMAIN")
    eos = enforcer.eos_token_id
    eos_ids = frozenset(eos if isinstance(eos, (list, tuple)) else [eos])
    cached = getattr(tree, _PLAIN_INDEX_ATTRIBUTE, None)
    if cached is None:
        cached = _PlainBodyIndexCache(tree, eos_ids)
    if (
        not isinstance(cached, _PlainBodyIndexCache)
        or cached.root is not tree.root
        or cached.eos_ids != eos_ids
    ):
        raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_TREE_IDENTITY_MISMATCH")
    index = cached.get(tree, domain)
    # Publish only after the first complete successful domain build. Existing
    # domains remain intact if a later new domain exceeds the aggregate cap.
    setattr(tree, _PLAIN_INDEX_ATTRIBUTE, cached)
    return index


def _plain_body_state(parser):
    from lmformatenforcer import JsonSchemaParser

    if type(parser) is not JsonSchemaParser or not parser.object_stack:
        return False
    state = parser.object_stack[-1]
    return (
        type(state) is _NonwhiteJsonStringState
        and state.seen_opening_quote
        and not state.seen_closing_quote
        and not state.escape_mode
        and state.max_length is None
        and not state.allowed_strings
        and _is_public_nonwhite_pattern(state.pattern)
    )


@lru_cache(maxsize=512)
def _character_membership(characters):
    # Equal character strings imply exactly equal membership, independent of
    # parser/schema/state. Cache is bounded; no parser or token list is retained.
    return frozenset(characters)


@lru_cache(maxsize=512)
def _actual_plain_body_domain(allowed_characters):
    return frozenset(character for character in allowed_characters if _plain_character(character))


@lru_cache(maxsize=512)
def _pattern_characters(characters, can_end):
    # Exactly StringParsingState's upstream pattern branch, including its
    # existing treatment of backslashes. This does not add escape support or
    # repair JSON language issues; those remain with the unchanged parser.
    allowed = characters.replace('"', "").replace("\\", "")
    if can_end:
        allowed += '"'
    return allowed


def _collect_allowed_tokens_reference(enforcer, parser, tree_node, allowed_tokens, shortcut_key):
    """Complete slow semantic reference, retained for independent mini tries."""
    allowed_tokens.extend(tree_node.tokens)
    allowed_characters = parser.get_allowed_characters()
    membership = _character_membership(allowed_characters)
    # Upstream's set(children).intersection(large_string) scans large_string.
    # This computes the identical set by testing each existing child instead.
    characters_to_explore = {c for c in tree_node.children if c in membership}

    if isinstance(shortcut_key, tuple) and shortcut_key[0] == "json_freetext":
        if len(shortcut_key) != 4:
            raise ValueError("Unexpected decoder shortcut key")
        _, cur_len, min_len, max_len = shortcut_key
        cache = enforcer.tokenizer_tree.json_freetext_tokens
        min_remaining = min(cache.max_token_len, max(0, min_len - cur_len))
        max_allowed_len = min(cache.max_token_len, max_len - cur_len)
        allowed_tokens.extend(
            cache.lookup_allowed_tokens(min_remaining, max_allowed_len).allowed_tokens
        )
        characters_to_explore = characters_to_explore.intersection(['"'])

    for character in characters_to_explore:
        next_parser = parser.add_character(character)
        _collect_allowed_tokens_reference(
            enforcer, next_parser, tree_node.children[character], allowed_tokens, None
        )


def _collect_allowed_tokens(enforcer, parser, tree_node, allowed_tokens, shortcut_key):
    return _collect_exact(
        enforcer,
        parser,
        tree_node,
        allowed_tokens,
        shortcut_key,
        covered_plain=False,
        fast_disabled=False,
    )


def _collect_exact(
    enforcer, parser, tree_node, allowed_tokens, shortcut_key, *, covered_plain, fast_disabled
):
    membership = None
    if not fast_disabled and _plain_body_state(parser):
        # The current parser remains authoritative, including guards and its
        # actual root configuration. Cache only the lexical vocabulary subset;
        # every domain has its own exact lexical suffix subset.
        allowed_characters = parser.get_allowed_characters()
        membership = _character_membership(allowed_characters)
        index = _plain_body_index(enforcer, _actual_plain_body_domain(allowed_characters))
        try:
            row = index.rows[tree_node]
        except KeyError as exc:
            raise PlainBodyIndexLimit("PLAIN_BODY_INDEX_NODE_IDENTITY_MISMATCH") from exc
        if not covered_plain:
            allowed_tokens.extend(row[_ROW_TOKENS])
        if not row[_ROW_RISKY]:
            return
        for character, child in row[_ROW_RISKY]:
            if character in membership:
                next_parser = parser.add_character(character)
                plain = character in index.body_domain
                _collect_exact(
                    enforcer,
                    next_parser,
                    child,
                    allowed_tokens,
                    None,
                    covered_plain=plain,
                    fast_disabled=not plain,
                )
        return

    if not covered_plain:
        allowed_tokens.extend(tree_node.tokens)
    if membership is None:
        membership = _character_membership(parser.get_allowed_characters())
    characters_to_explore = {c for c in tree_node.children if c in membership}
    if isinstance(shortcut_key, tuple) and shortcut_key[0] == "json_freetext":
        # Preserve the upstream behavior outside the exact custom-name path.
        if len(shortcut_key) != 4:
            raise ValueError("Unexpected decoder shortcut key")
        _, cur_len, min_len, max_len = shortcut_key
        cache = enforcer.tokenizer_tree.json_freetext_tokens
        min_remaining = min(cache.max_token_len, max(0, min_len - cur_len))
        max_allowed_len = min(cache.max_token_len, max_len - cur_len)
        allowed_tokens.extend(
            cache.lookup_allowed_tokens(min_remaining, max_allowed_len).allowed_tokens
        )
        characters_to_explore = characters_to_explore.intersection(['"'])
    for character in characters_to_explore:
        next_parser = parser.add_character(character)
        _collect_exact(
            enforcer,
            next_parser,
            tree_node.children[character],
            allowed_tokens,
            None,
            covered_plain=covered_plain and _plain_character(character),
            fast_disabled=fast_disabled,
        )


def _string_allowed_characters(state):
    if state.seen_opening_quote and not state.seen_closing_quote and state.regex_parser:
        return _pattern_characters(
            state.regex_parser.get_allowed_characters(), state.regex_parser.can_end()
        )
    return _original_string_allowed(state)


def _is_public_nonwhite_pattern(pattern):
    if not isinstance(pattern, str):
        return False
    if pattern.startswith("^"):
        pattern = pattern[1:]
    if pattern.endswith("$"):
        pattern = pattern[:-1]
    return pattern == r"[\s\S]*\S[\s\S]*"


@lru_cache(maxsize=512)
def _body_characters(alphabet, may_append, may_escape, may_close):
    chars = "".join(c for c in alphabet if ord(c) >= 0x20 and c not in '"\\') if may_append else ""
    if may_escape:
        chars += "\\"
    if may_close:
        chars += '"'
    return chars


def _name_parser_type():
    from lmformatenforcer.consts import WHITESPACE_CHARACTERS
    from lmformatenforcer.jsonschemaparser import StringParsingState

    class NonwhiteJsonStringState(StringParsingState):
        """JSON source spelling -> decoded Unicode string -> nonwhite predicate.

        This special case is selected by the public pattern, never a field/value.
        It handles its own escapes, so no global escape stack is pushed.
        """

        def __init__(self, root, value_schema):
            super().__init__(root, None, True, True)
            self.pattern = value_schema.pattern
            self.min_length, self.max_length = value_schema.minLength, value_schema.maxLength
            self.regex_parser = True  # Explicitly prevents upstream json_freetext shortcut.
            self.escape_mode = ""
            self.hex_prefix = ""
            self.has_nonwhite = False
            self.last_unicode_high = False

        def _clone(self):
            clone = object.__new__(type(self))
            clone.__dict__ = self.__dict__.copy()
            return clone

        def _may_append(self):
            return self.max_length is None or len(self.parsed_string) < self.max_length

        def _append_decoded(self, character, from_unicode_escape=False):
            if (
                from_unicode_escape
                and self.last_unicode_high
                and 0xDC00 <= ord(character) <= 0xDFFF
            ):
                high = ord(self.parsed_string[-1])
                scalar = 0x10000 + ((high - 0xD800) << 10) + ord(character) - 0xDC00
                self.parsed_string = self.parsed_string[:-1] + chr(scalar)
            else:
                self.parsed_string += character
            self.last_unicode_high = from_unicode_escape and 0xD800 <= ord(character) <= 0xDBFF
            self.has_nonwhite = self.has_nonwhite or not character.isspace()

        def _can_close(self):
            return (
                self.has_nonwhite
                and not self.escape_mode
                and (self.min_length is None or len(self.parsed_string) >= self.min_length)
                and (self.max_length is None or len(self.parsed_string) <= self.max_length)
            )

        def _hex_choices(self):
            # At maxLength only an adjacent escaped low surrogate can leave the
            # decoded Unicode length unchanged. Prefix interval filtering keeps
            # those legal completions without permitting an extra scalar.
            if self._may_append():
                return "0123456789abcdefABCDEF"
            if not self.last_unicode_high:
                return ""
            choices = []
            for c in "0123456789abcdefABCDEF":
                prefix = self.hex_prefix + c
                low = int(prefix + "0" * (4 - len(prefix)), 16)
                high = int(prefix + "f" * (4 - len(prefix)), 16)
                if low <= 0xDFFF and high >= 0xDC00:
                    choices.append(c)
            return "".join(choices)

        def get_allowed_characters(self):
            if not self.seen_opening_quote:
                return '"' + WHITESPACE_CHARACTERS
            if self.seen_closing_quote:
                return WHITESPACE_CHARACTERS
            if self.escape_mode == "slash":
                return (
                    '"\\/bfnrtu' if self._may_append() else ("u" if self.last_unicode_high else "")
                )
            if self.escape_mode == "unicode":
                return self._hex_choices()
            return _body_characters(
                self.root.config.alphabet,
                self._may_append(),
                self._may_append() or self.last_unicode_high,
                self._can_close(),
            )

        def add_character(self, c):
            if c not in self.get_allowed_characters():
                raise ValueError("Character violates JSON nonwhite string schema")
            new = self._clone()
            if not new.seen_opening_quote:
                if c == '"':
                    new.seen_opening_quote = True
                return new
            if new.seen_closing_quote:
                return new
            if new.escape_mode == "unicode":
                new.hex_prefix += c
                if len(new.hex_prefix) == 4:
                    new._append_decoded(chr(int(new.hex_prefix, 16)), True)
                    new.escape_mode, new.hex_prefix = "", ""
            elif new.escape_mode == "slash":
                if c == "u":
                    new.escape_mode, new.hex_prefix = "unicode", ""
                else:
                    new._append_decoded(
                        {
                            '"': '"',
                            "\\": "\\",
                            "/": "/",
                            "b": "\b",
                            "f": "\f",
                            "n": "\n",
                            "r": "\r",
                            "t": "\t",
                        }[c]
                    )
                    new.escape_mode = ""
            elif c == "\\":
                new.escape_mode = "slash"
            elif c == '"':
                new.seen_closing_quote = True
            else:
                new._append_decoded(c)
            return new

    return NonwhiteJsonStringState


_NonwhiteJsonStringState = None


def _get_parser(root, value_schema):
    supplied_fields = getattr(value_schema, "model_fields_set", set())
    if (
        value_schema.type == "string"
        and _is_public_nonwhite_pattern(value_schema.pattern)
        and not value_schema.enum
        and "enum" not in supplied_fields
        and not (value_schema.extras and "const" in value_schema.extras)
    ):
        return _NonwhiteJsonStringState(root, value_schema)
    return _original_get_parser(root, value_schema)


def _json_allowed_characters(parser):
    if parser.object_stack and isinstance(parser.object_stack[-1], _NonwhiteJsonStringState):
        current = parser.object_stack[-1]
        if current.seen_opening_quote and not current.seen_closing_quote:
            # Structural JSON whitespace limits do not constrain whitespace
            # inside a schema-valid string. The string parser handles raw JSON
            # controls and decoded nonwhite/min/max itself.
            return current.get_allowed_characters()
    return _original_json_allowed(parser)


def install_name_compat():
    """Install narrow process-local compatibility; never write site-packages.

    Invoke before creating TokenEnforcer instances. It also covers parsers
    recursively/configurationally created later by JsonSchemaParser factories.
    """
    global _installed, _original_collector, _original_string_allowed
    global _original_get_parser, _original_json_allowed, _NonwhiteJsonStringState
    if _installed:
        return
    if version("lm-format-enforcer") != "0.11.3":
        raise RuntimeError("Name traversal compatibility requires lm-format-enforcer 0.11.3")
    from lmformatenforcer import jsonschemaparser
    from lmformatenforcer.jsonschemaparser import JsonSchemaParser, StringParsingState
    from lmformatenforcer.tokenenforcer import TokenEnforcer

    _original_collector = TokenEnforcer._collect_allowed_tokens
    _original_string_allowed = StringParsingState.get_allowed_characters
    _original_get_parser = jsonschemaparser.get_parser
    _original_json_allowed = JsonSchemaParser.get_allowed_characters
    _NonwhiteJsonStringState = _name_parser_type()
    TokenEnforcer._collect_allowed_tokens = _collect_allowed_tokens
    StringParsingState.get_allowed_characters = _string_allowed_characters
    jsonschemaparser.get_parser = _get_parser
    JsonSchemaParser.get_allowed_characters = _json_allowed_characters
    _installed = True


def name_compat_cache_info():
    return {
        "installed": _installed,
        "character_membership": _character_membership.cache_info()._asdict(),
        "pattern_characters": _pattern_characters.cache_info()._asdict(),
        "nonwhite_body_characters": _body_characters.cache_info()._asdict(),
        "public_nonwhite_pattern_json_escape_compatibility": True,
        "arbitrary_other_patterns_escape_compatibility_claimed": False,
        "allowed_tokens_cached_by_parser_state": False,
        "plain_body_tokens_cached_by_vocabulary_node_identity": True,
        "plain_body_index_caps": {
            "nodes": MAX_PLAIN_INDEX_NODES,
            "token_references": MAX_PLAIN_INDEX_TOKEN_REFS,
            "child_references": MAX_PLAIN_INDEX_CHILD_REFS,
            "body_domain_memos": MAX_PLAIN_INDEX_BODY_DOMAINS,
        },
        "actual_plain_body_domains": _actual_plain_body_domain.cache_info()._asdict(),
        "plain_body_domain_validation": _valid_plain_body_domain.cache_info()._asdict(),
        "vocabulary_removed": 0,
    }
