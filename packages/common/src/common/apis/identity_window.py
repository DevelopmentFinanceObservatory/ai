"""The years an identity document asks for, read and written alike for both versions.

A version 1 identity states them under `requested_window` as
`{"kind", "start_year", "end_year", "include"}`. A version 2 identity (dfo-apis
`contract/identity-v2/definition.schema.json`, `"identity_version": 2`) states them under
`window` as `{"kind", "from", "to", "include"}`, with `from` and `to` null or left out
for a kind other than `range`. Every reader in this repository takes the version 1 form,
so `identity_window` answers it for either version, and `with_window` writes a window of
that form back in the identity's own.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# The member each version states its years under.
V1_WINDOW_KEY = "requested_window"
V2_WINDOW_KEY = "window"

# A version 1 window's year members and the version 2 members they map to.
_YEARS = (("start_year", "from"), ("end_year", "to"))


def is_version_2(identity: Mapping[str, Any]) -> bool:
    """Whether `identity` states `"identity_version": 2`, as
    `data_mcp.definitions.identity.identity_version` reads it."""
    version = identity.get("identity_version")
    return type(version) is int and version == 2


def window_key(identity: Mapping[str, Any]) -> str:
    """The member `identity` states its years under."""
    return V2_WINDOW_KEY if is_version_2(identity) else V1_WINDOW_KEY


def identity_window(identity: Mapping[str, Any]) -> dict[str, Any] | None:
    """The years `identity` asks for, in the version 1 form, or `None` when it states
    none or states them as no object."""
    stated = identity.get(window_key(identity))
    if not isinstance(stated, Mapping):
        return None
    if not is_version_2(identity):
        return dict(stated)
    window = {key: value for key, value in stated.items() if key not in ("from", "to")}
    for v1, v2 in _YEARS:
        if stated.get(v2) is not None:
            window[v1] = stated[v2]
    return window


def with_window(identity: Mapping[str, Any], window: Mapping[str, Any] | None) -> dict[str, Any]:
    """`identity` asking for `window`, a window of the version 1 form, in place of its own
    years, written in the identity's own form. `None` drops its years."""
    key = window_key(identity)
    edited = {k: v for k, v in identity.items() if k != key}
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
