"""The `/v2` names of the scope axis version 1 of the API calls `provider`."""

from __future__ import annotations

FLOW_SCOPE = "flow_scope"
VERSION_1_FLOW_SCOPE = "provider"
_VERSION_1_OPTIONS = frozenset(
    f"{VERSION_1_FLOW_SCOPE}:{option}"
    for option in ("bilateral", "inclusive", "contributions", "multilateral")
)


def scope_axis(axis: str) -> str:
    """The `/v2` name of the scope axis version 1 calls `axis`."""
    return FLOW_SCOPE if axis == VERSION_1_FLOW_SCOPE else axis


def scope_option(text: str) -> str:
    """The `/v2` id of the scope option `text` is the version 1 id of, else `text`."""
    if text not in _VERSION_1_OPTIONS:
        return text
    return text.replace(VERSION_1_FLOW_SCOPE, FLOW_SCOPE, 1)
