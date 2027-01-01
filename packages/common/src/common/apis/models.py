from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FramePair:
    """A stored frame, named by a dataset (`spec_`) or derived (`ops_`) id and its version."""

    spec_id: str
    content_version: str

    def as_json(self) -> dict[str, str]:
        return {"spec_id": self.spec_id, "content_version": self.content_version}


@dataclass(frozen=True)
class PlaceListing:
    """`partial` says a read was cut, so that asking again can list others."""

    items: list[dict[str, Any]]
    more: bool
    partial: bool


@dataclass(frozen=True)
class StatedScopeEntry:
    axis: str
    option_id: str
    words: str


@dataclass(frozen=True)
class StatedScopeReading:
    """What one text states of its scope, as Search's reader reads it.

    `sums_providers` says the provider entry sums the bilateral and multilateral lines with no
    imputed share. `mentions` has both options of a text that names two, which has no provider
    entry.
    """

    entries: tuple[StatedScopeEntry, ...]
    total: bool
    sums_providers: bool
    mentions: tuple[str, ...]
    named_years: tuple[int, ...] = ()
    projection: bool = False
