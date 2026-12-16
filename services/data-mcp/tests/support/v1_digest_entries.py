"""The search digest's entries for each recorded v1 envelope, as v1's digest read them.

`tests/fixtures/v1_digest_entries.json` maps each valid pair's v2 file name in
`tests/fixtures-v2/manifest.json` to the `DigestEntries` v1's resolve-envelope reader
gathered from the pair's v1 envelope. data-mcp no longer reads v1 envelopes, so the digest
equality tests compare `collect_v2` with these recorded entries.

The file encodes a dataclass or `HeldBack` as an object whose `$` member names its class,
beside its fields; a tuple as a list; and every other value as itself.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from common.apis.held_back import HeldBack
from data_mcp.search import digest

_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "v1_digest_entries.json"


def _decode(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_decode(item) for item in value)
    if not isinstance(value, dict):
        return value
    fields = {key: _decode(item) for key, item in value.items() if key != "$"}
    name = value.get("$")
    if name is None:
        return fields
    if name == "HeldBack":
        return HeldBack(**fields)
    return getattr(digest, name)(**fields)


@cache
def _recorded() -> dict[str, Any]:
    return json.loads(_PATH.read_text())


def names() -> frozenset[str]:
    """The v2 file names whose v1 entries are recorded."""
    return frozenset(_recorded())


def v1_entries(name: str) -> digest.DigestEntries:
    """The entries v1's digest gathered from the v1 envelope of the pair whose v2 file is
    `name`."""
    return _decode(_recorded()[name])
