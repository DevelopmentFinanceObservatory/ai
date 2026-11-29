"""The axis each key of a spec identity's `entities` names, and the role columns of a
frame's columns (`role_columns`) and what they settle of a pooling verdict
(`pooling_refused_by_columns`).

The rest of the place vocabulary (levels, party kinds and classes, enrichment columns) is
`dfo_analysis_engine.place_type`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType
from typing import Literal

from dfo_analysis_engine.place_type import (
    PARTY_ROLES,
    PLACE_ROLE,
    enrichment_role,
    kind_column,
    type_column,
)

__all__ = ["IDENTITY_KEY_AXES", "IdentityAxis", "pooling_refused_by_columns", "role_columns"]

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


def pooling_refused_by_columns(role: str, columns: Collection[str]) -> bool | None:
    """Whether the verb layer refuses `place_levels_mixed` when it pools or ranks two or
    more of `role`'s values, as far as a frame's `columns` settle it, or `None` when the
    verdict turns on the cells of `role`'s enrichment columns.

    The rule is dfo-apis' (`dfo_analysis_engine.engine.common`): a flow party role
    (`PARTY_ROLES`) without its kind column (`kind_column`) refuses, since no sum or rank
    across its parties is known to keep a total apart from the parties it holds, and any
    other role without its type column (`type_column`) passes, since no level check
    reads it."""
    if role in PARTY_ROLES:
        return True if kind_column(role) not in columns else None
    return False if type_column(role) not in columns else None
