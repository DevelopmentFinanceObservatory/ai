"""The roles a `/v2` definition states, and the words a calculation over its dataset names
them by.

A stored definition binds a role under `roles` or opens it under `open_roles`. A step of a
calculation names a role by the word of its side of a flow, `provider` or `recipient`, or as
`place`. `get_data` posts a sum by those words (`data_mcp.get_data.asked`), and the harness
reads them back to tell the sum it asked for
(`harness.pipeline.evidence.source_checks.reads_as_asked`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES

# The word a calculation names a role by, by the side of a flow it is on or as a place.
ROLE_WORDS = {"origin": "provider", "destination": "recipient", "place": "place"}

# The names a caller may give a role beside the ones the frame columns and definitions use.
_SAID = {"donor": "origin", "place": "place", "country": "place"}


def axis_of(role: str) -> str | None:
    """The side of a flow `role` is on, or `place`, by any name a frame, a definition or a
    caller gives it."""
    return IDENTITY_KEY_AXES.get(role) or _SAID.get(role)


def word_of(role: str) -> str:
    """The word a calculation names `role` by."""
    axis = axis_of(role)
    return role if axis is None else ROLE_WORDS[axis]


def open_roles(definition: Mapping[str, Any]) -> tuple[str, ...]:
    """The roles `definition` opens, in its own order."""
    return tuple(definition.get("open_roles") or ())


def stated_roles(definition: Mapping[str, Any]) -> list[str]:
    """The roles `definition` binds or opens, by its own names."""
    return [*(definition.get("roles") or {}), *open_roles(definition)]


def kept_apart(definition: Mapping[str, Any]) -> tuple[str, ...]:
    """The words of the roles a sum of the dataset with `definition` keeps apart: each one the
    definition binds or opens. Empty where it states none."""
    return tuple(sorted({word_of(role) for role in stated_roles(definition)}))
