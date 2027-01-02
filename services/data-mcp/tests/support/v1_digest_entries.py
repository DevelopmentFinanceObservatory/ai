"""The search digest's entries for each recorded v1 envelope, as v1's digest read them.

`tests/fixtures/v1_digest_entries.json` maps each valid pair's v2 file name in
`tests/fixtures-v2/manifest.json` to the `DigestEntries` v1's resolve-envelope reader
gathered from the pair's v1 envelope. data-mcp no longer reads v1 envelopes, so the digest
equality tests compare `collect_v2` with these recorded entries.

The file encodes a dataclass or `HeldBack` as an object whose `$` member names its class,
beside its fields; a tuple as a list; and every other value as itself. A recorded member
the digest class has no field for (scope entries, facet value lines, ambiguous source
wordings, the no-data gate) is left out when decoding. A no-data entry's `gap`, which v1
does not state, is read from its `reason`.
"""

from __future__ import annotations

import dataclasses
import json
from functools import cache
from pathlib import Path
from typing import Any

from common.apis.held_back import HeldBack
from common.mcp.search_gap import part_gap
from data_mcp.search import digest

_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "v1_digest_entries.json"


def _decode(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_decode(item) for item in value)
    if not isinstance(value, dict):
        return value
    name = value.get("$")
    if name is None:
        return {key: _decode(item) for key, item in value.items()}
    members = {key: item for key, item in value.items() if key != "$"}
    if name == "HeldBack":
        return HeldBack(**{key: _decode(item) for key, item in members.items()})
    cls = getattr(digest, name)
    held = {field.name for field in dataclasses.fields(cls)}
    entry = cls(**{key: _decode(item) for key, item in members.items() if key in held})
    if isinstance(entry, digest.NoDataEntry):
        return dataclasses.replace(entry, gap=part_gap(entry.reason))
    return entry


@cache
def _recorded() -> dict[str, Any]:
    return json.loads(_PATH.read_text())


def names() -> frozenset[str]:
    """The v2 file names whose v1 entries are recorded."""
    return frozenset(_recorded())


def v1_entries(name: str) -> digest.DigestEntries:
    """The entries v1's digest gathered from the v1 envelope of the pair whose v2 file is
    `name`, with version 1's `provider` scope axis under its `/v2` name."""
    entries: digest.DigestEntries = _decode(_recorded()[name])
    for part in entries.parts:
        for choice in getattr(part.body, "scope_choices", ()):
            if choice.axis == "provider":
                object.__setattr__(choice, "axis", "flow_scope")
    return entries
