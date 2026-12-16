"""The years an identity document asks for, read and written alike for both versions.

A version 1 identity states them under `requested_window` as
`{"kind", "start_year", "end_year", "include"}`. A version 2 identity (dfo-apis
`contract/identity-v2/definition.schema.json`, `"identity_version": 2`) states them under
`window` as `{"kind", "from", "to", "include"}`, with `from` and `to` null or left out
for a kind other than `range`. Every reader in this repository takes the version 1 form,
so `identity_window` answers it for either version, and `with_window` writes a window of
that form back in the identity's own. `without_window` is the identity less its years,
what one dataset over two windows shares, and `same_window` compares an identity's years
with a window.

A version 2 window reads as dfo-apis reads it: an identity stating none asks for every
year (`{"kind": "all"}`), and its `include` is read sorted with no repeats, an empty one
as none, the canonical form of the contract. A version 1 window reads as it is stated,
since its spec_id hashes `include` in the order written.

No module but this one names either member.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# The member each version states its years under.
V1_WINDOW_KEY = "requested_window"
V2_WINDOW_KEY = "window"

# A version 1 window's year members and the version 2 members they map to.
_YEARS = (("start_year", "from"), ("end_year", "to"))

# What a version 2 identity stating no window asks for (dfo-apis `engine_definition`).
_V2_DEFAULT_WINDOW = {"kind": "all"}


def is_version_2(identity: Mapping[str, Any]) -> bool:
    """Whether `identity` states `"identity_version": 2`, as
    `data_mcp.definitions.identity.identity_version` reads it."""
    version = identity.get("identity_version")
    return type(version) is int and version == 2


def window_key(identity: Mapping[str, Any]) -> str:
    """The member `identity` states its years under."""
    return V2_WINDOW_KEY if is_version_2(identity) else V1_WINDOW_KEY


def _canonical_include(window: dict[str, Any]) -> dict[str, Any]:
    """`window` with its `include` sorted and without repeats, and none for an empty one."""
    include = window.pop("include", None)
    if isinstance(include, list | tuple) and include:
        window["include"] = sorted(set(include))
    elif include is not None and not isinstance(include, list | tuple):
        window["include"] = include
    return window


def identity_window(identity: Mapping[str, Any]) -> dict[str, Any] | None:
    """The years `identity` asks for, in the version 1 form. `None` when a version 1
    identity states none, or either states them as no object."""
    if not is_version_2(identity):
        stated = identity.get(V1_WINDOW_KEY)
        return dict(stated) if isinstance(stated, Mapping) else None
    stated = identity.get(V2_WINDOW_KEY, _V2_DEFAULT_WINDOW)
    if not isinstance(stated, Mapping):
        return None
    window = {key: value for key, value in stated.items() if key not in ("from", "to")}
    for v1, v2 in _YEARS:
        if stated.get(v2) is not None:
            window[v1] = stated[v2]
    return _canonical_include(window)


def same_window(identity: Mapping[str, Any], window: Mapping[str, Any]) -> bool:
    """Whether `identity` asks for `window`, a window of the version 1 form: as written
    for a version 1 identity, in the canonical form for a version 2 one."""
    stated = identity_window(identity)
    if not is_version_2(identity):
        return stated == dict(window)
    return stated == _canonical_include(dict(window))


def without_window(identity: Mapping[str, Any]) -> dict[str, Any]:
    """`identity` less its years, in either version: what a dataset and every copy of
    it over another window share."""
    key = window_key(identity)
    return {k: v for k, v in identity.items() if k != key}


def with_window(identity: Mapping[str, Any], window: Mapping[str, Any] | None) -> dict[str, Any]:
    """`identity` asking for `window`, a window of the version 1 form, in place of its own
    years, written in the identity's own form. `None` drops its years."""
    key = window_key(identity)
    edited = without_window(identity)
    if window is None:
        return edited
    if not is_version_2(identity):
        edited[key] = dict(window)
        return edited
    stated = {k: v for k, v in window.items() if k not in ("start_year", "end_year")}
    for v1, v2 in _YEARS:
        if window.get(v1) is not None:
            stated[v2] = window[v1]
    edited[key] = stated
    return edited
