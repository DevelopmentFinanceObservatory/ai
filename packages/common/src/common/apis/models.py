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
    """The places route 7 lists for a role: its `items`, whether `more` were listed than
    were read, and whether a read behind them was cut (`partial`), so that asking again can
    list others."""

    items: list[dict[str, Any]]
    more: bool
    partial: bool


@dataclass(frozen=True)
class StatedScopeEntry:
    """One scope option a text states (`StatedScopeReading.entries`): its axis, its
    option and the words of the text it was read from."""

    axis: str
    option_id: str
    words: str


@dataclass(frozen=True)
class StatedScopeReading:
    """What one text states of its scope, as Search's reader reads it
    (`read_stated_scopes`).

    `entries` hold one option per axis the text states one option on. `total` says the
    text asks for a total. `sums_providers` says its provider entry sums the bilateral
    and multilateral lines naming no imputed share ("bilateral plus multilateral"),
    which a dataset reads as its own summing option (`flow_scope:contributions` on DAC1).
    `mentions` are the provider options the text names, in order of first mention,
    both options of a text naming two, which therefore has no provider entry,
    included. `named_years` are the calendar years the text names, ascending.
    `projection` says the text asks about the future or about projections. A
    reading from an apis that predates both fields has `()` and `False`."""

    entries: tuple[StatedScopeEntry, ...]
    total: bool
    sums_providers: bool
    mentions: tuple[str, ...]
    named_years: tuple[int, ...] = ()
    projection: bool = False
