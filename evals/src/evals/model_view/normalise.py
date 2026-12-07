"""Stable placeholders for the values that change from one capture to the next.

Two captures of the same server diff on substance only when component ids, content
versions, write tokens, timestamps and retention dates read the same in both. Each
volatile id becomes `<prefix>_<n>`, numbered by first appearance within a capture, so
the first component a capture writes reads `cmp_<1>` in every capture. `spec_` ids are
content hashes of a definition and stay verbatim: a changed one is a changed answer.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

# Ids that differ on every write, numbered per capture.
_NUMBERED = re.compile(
    r"\b(?P<prefix>cmp|cmw|cv|ocv)_(?P<body>[A-Za-z0-9_-]{8,128})",
)
# A chart write token of any length, which a capture never keeps.
_WRITE_TOKEN = re.compile(r"\b(?P<prefix>cmw)_(?P<body>[A-Za-z0-9_-]{1,128})")
_TIMESTAMP = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b",
)
# JSON keys whose values change on every call whatever they hold.
VOLATILE_KEYS = frozenset(
    {"held_until", "expires_at", "created_at", "updated_at", "issued_at", "write_token"}
)
# The same keys inside text: a JSON member, or a `key: value` line.
_KEYED = re.compile(
    rf'(?P<json>"(?P<jkey>{"|".join(sorted(VOLATILE_KEYS))})"\s*:\s*)"[^"]*"'
    rf"|(?m:^(?P<line>(?P<lkey>{'|'.join(sorted(VOLATILE_KEYS))}):[ \t]*)\S.*$)"
)


class Placeholders:
    """The numbering of one capture's volatile ids."""

    def __init__(self) -> None:
        self._seen: dict[str, str] = {}
        self._counts: dict[str, int] = {}

    def text(self, value: str) -> str:
        """`value` with every volatile id, keyed value and timestamp replaced."""
        value = _KEYED.sub(_keyed, value)
        value = _NUMBERED.sub(self._number, value)
        value = _WRITE_TOKEN.sub(self._number, value)
        return _TIMESTAMP.sub("<timestamp>", value)

    def data(self, value: Any) -> Any:
        """`value`, a JSON value, with `VOLATILE_KEYS` values and every string normalised."""
        if isinstance(value, Mapping):
            return {
                key: f"<{key}>" if key in VOLATILE_KEYS else self.data(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.data(item) for item in value]
        if isinstance(value, str):
            return self.text(value)
        return value

    def redact(self, value: Any) -> Any:
        """`value`, a JSON value, with each chart write token masked: the value of a
        `write_token` key, and every `cmw_` id in a string, numbered as `text` does."""
        if isinstance(value, Mapping):
            return {
                key: "<write_token>" if key == "write_token" else self.redact(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.redact(item) for item in value]
        if isinstance(value, str):
            return _WRITE_TOKEN.sub(self._number, value)
        return value

    def _number(self, match: re.Match[str]) -> str:
        token = match.group(0)
        if token not in self._seen:
            prefix = match.group("prefix")
            self._counts[prefix] = self._counts.get(prefix, 0) + 1
            self._seen[token] = f"{prefix}_<{self._counts[prefix]}>"
        return self._seen[token]


def _keyed(match: re.Match[str]) -> str:
    if match.group("json") is not None:
        return f'{match.group("json")}"<{match.group("jkey")}>"'
    return f"{match.group('line')}<{match.group('lkey')}>"
