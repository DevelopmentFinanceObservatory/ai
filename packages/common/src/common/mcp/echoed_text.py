"""Text from a caller or a data row, made safe to quote in what a model reads.

A refusal or a digest interpolates such a value into text a model reads, so
every service quotes it through `truncate_value`, the one guard at that boundary.
"""

from __future__ import annotations

import unicodedata

MAX_LABEL_CHARS = 200
# The cap of a problem's `detail`, whole sentences whose last often says what to change.
MAX_DETAIL_CHARS = 1_000


def escape_control_chars(value: str) -> str:
    """`value`, with every Unicode category `Cc` (control) or `Cf` (format)
    character replaced by its `\\uXXXX` escape. `dfo_frame_grammar` places no
    character restriction on a role/entity value beyond rejecting lone UTF-16
    surrogates, so a raw newline, carriage return, or escape/bidi-override
    character can reach here verbatim. Escaping them keeps a digest's brackets
    (`[...]`, `role=value`) and a refusal message's own line structure real
    delimiters, which a value cannot break out of or use to forge a line that
    reads as a directive. Every other codepoint, including any non-ASCII
    letter, passes through unchanged."""
    return "".join(
        f"\\u{ord(char):04x}" if unicodedata.category(char) in ("Cc", "Cf") else char
        for char in value
    )


def truncate_value(value: str, *, limit: int = MAX_LABEL_CHARS) -> str:
    """`value`, escaped (`escape_control_chars`) and then capped to `limit`
    characters. A role, unit, facet, or entity-label value read
    straight off an input row, or an id a caller typed, carries no length
    ceiling before it reaches here. Escaping runs first, since an escaped control
    character is six characters, so capping first and escaping the kept slice
    would let a value crafted to exploit that ordering render far past
    `limit` once escaped."""
    value = escape_control_chars(value)
    if len(value) <= limit:
        return value
    return value[:limit] + "...(truncated)"


def quoted_value(value: str, *, cap: bool = True) -> str:
    """`value` in double quotes, its own quotes and backslashes escaped as JSON
    escapes them, so a quote inside cannot close the quotation early, and its control
    characters escaped (`escape_control_chars`): `a"b` reads `"a\\"b"`. It is capped
    inside the quotes (`truncate_value`) unless `cap` is false, for text quoted whole,
    such as a user's question in a record."""
    inner = value.replace("\\", "\\\\").replace('"', '\\"')
    shown = truncate_value(inner) if cap else escape_control_chars(inner)
    return f'"{shown}"'


_FENCE_CHARS = frozenset("«»\u2039\u203a《》≪≫⟪⟫〈〉⟨⟩\u276e\u276f❰❱\uff1c\uff1e")
_LINE_BREAKS = frozenset("\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029")


def fenced_value(value: str, *, limit: int = MAX_LABEL_CHARS) -> str:
    """Quote an untrusted label or caller-authored value on a single line, capped to
    `limit` characters (`truncate_value`)."""
    content = "".join(
        char
        for char in value
        if char not in _FENCE_CHARS
        and char not in _LINE_BREAKS
        and not any(part in _FENCE_CHARS for part in unicodedata.normalize("NFKC", char))
    )
    return f"«{truncate_value(content, limit=limit)}»"


def capped_text(value: str, *, limit: int = MAX_LABEL_CHARS) -> str:
    """`value` capped to `limit` characters (`truncate_value`). A value that is one fence
    (`fenced_value`) is capped inside it, so the fence still closes."""
    fenced = value.startswith("«") and value.endswith("»")
    return fenced_value(value, limit=limit) if fenced else truncate_value(value, limit=limit)
