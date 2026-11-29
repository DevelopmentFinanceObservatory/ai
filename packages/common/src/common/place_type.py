"""The axis each key of a spec identity's `entities` names, and the role columns of a
frame's columns (`role_columns`).

The rest of the place vocabulary (levels, party kinds and classes, enrichment columns) is
`dfo_analysis_engine.place_type`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Literal

from dfo_analysis_engine.place_type import PLACE_ROLE, enrichment_role

__all__ = ["IDENTITY_KEY_AXES", "IdentityAxis", "role_columns"]

# The axis an identity's `entities` binds its refs on: a flow's giving side (`origin`), its
# receiving side (`destination`), or the place a series is about (`place`).
IdentityAxis = Literal["origin", "destination", "place"]

# The axis each key of a spec identity's `entities` names. Search keys an identity by the axis
# labels and `observationAbout`. The mint keeps a caller's role spelling, a graph role that
# dfo-apis's `dfo_platform.roles.ROLE_AXES` places on a flow axis. dfo-apis declares role names
# open, so a key outside this table is an axis of its own (`compiler.sources.identity_side`).
_IDENTITY_KEY_AXES: dict[str, IdentityAxis] = {
    PLACE_ROLE: "place",
    "origin": "origin",
    "destination": "destination",
    "provider": "origin",
    "creditor": "origin",
    "source": "origin",
    "financingProvider": "origin",
    "recipient": "destination",
    "debtor": "destination",
    "target": "destination",
    "financingRecipient": "destination",
}
IDENTITY_KEY_AXES: Mapping[str, IdentityAxis] = MappingProxyType(_IDENTITY_KEY_AXES)


def role_columns(columns: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """The role columns among a frame's `columns`, in their order, each with the
    enrichment columns of it that `columns` holds. An enrichment column
    (`dfo_analysis_engine.place_type.enrichment_role`) of another column in `columns`
    is no role column."""
    roles = set(columns)
    described = {column: enrichment_role(column, roles=roles) for column in columns}
    return {
        column: tuple(other for other, role in described.items() if role == column)
        for column, role in described.items()
        if role is None
    }
