"""The roles a `/v2` definition states, and the words a calculation over its dataset names them by.

`get_data` posts a sum by those words, and the harness reads them back to tell the sum it asked for.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES

ROLE_WORDS = {"origin": "provider", "destination": "recipient", "place": "place"}

# Names a caller may give a role that no frame column or definition uses.
_SAID = {"donor": "origin", "place": "place", "country": "place"}


def axis_of(role: str) -> str | None:
    """`None` for a name that is no role's."""
    return IDENTITY_KEY_AXES.get(role) or _SAID.get(role)


def word_of(role: str) -> str:
    axis = axis_of(role)
    return role if axis is None else ROLE_WORDS[axis]


def open_roles(definition: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(definition.get("open_roles") or ())


def stated_roles(definition: Mapping[str, Any]) -> list[str]:
    return [*(definition.get("roles") or {}), *open_roles(definition)]


def kept_apart(definition: Mapping[str, Any]) -> tuple[str, ...]:
    """The words of the roles a sum of the dataset keeps apart."""
    return tuple(sorted({word_of(role) for role in stated_roles(definition)}))
