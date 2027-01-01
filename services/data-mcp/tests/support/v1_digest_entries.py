"""Recorded in `tests/fixtures/v1_digest_entries.json`, since data-mcp does not read v1 envelopes.
An object's `$` member names its class, and a tuple is a list. A recorded member the digest class
has no field for is left out.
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
    return frozenset(_recorded())


def v1_entries(name: str) -> digest.DigestEntries:
    """Version 1's `provider` scope axis goes under its `/v2` name."""
    entries: digest.DigestEntries = _decode(_recorded()[name])
    for part in entries.parts:
        for choice in getattr(part.body, "scope_choices", ()):
            if choice.axis == "provider":
                object.__setattr__(choice, "axis", "flow_scope")
    return entries
