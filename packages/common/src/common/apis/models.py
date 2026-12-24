from __future__ import annotations

from collections.abc import Mapping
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
class RenderingName:
    """The row dfo-apis keeps naming a frame pair `{spec_id, frame_version}`, written when
    a mint listed the file the frame is read from (`read_rendering_name`), answered only
    while that file is still the servable file its dataset version links.

    `content_version` is the dataset version the file is linked under. `rendering` holds
    the members the name was computed from: `columns`, `groupby` and a true
    `without_party_totals`, each absent when unset. `artifact_digest` and
    `enrichment_stamp` are the ones the name holds. `artifact_rendering` is the whole
    rendering the version store records for the link of that file, an incomplete
    rendering's `metadata` marker included. A version's own pair names no file, so its
    `rendering` is empty and the other three are `None`."""

    spec_id: str
    frame_version: str
    content_version: str
    rendering: Mapping[str, Any]
    artifact_digest: str | None
    enrichment_stamp: str | None
    artifact_rendering: Mapping[str, Any] | None


@dataclass(frozen=True)
class Current:
    """The head stands and `frame` is the named frame's rendering of it."""

    frame: FramePair


@dataclass(frozen=True)
class Moved:
    """The named frame is stale, and `frame` is the current frame of the same rendering."""

    frame: FramePair


@dataclass(frozen=True)
class Pending:
    """A rebuild over the inline budget is queued as `operation_id`."""

    operation_id: str
    retry_after_s: float


type RefreshResult = Current | Moved | Pending


@dataclass(frozen=True)
class ComponentRead:
    """A component revision as apis stores it. `frame_ref` is the stored
    intent's frame, `None` for a revision with no frame. `body` is the answer
    untouched."""

    frame_ref: FramePair | None
    body: dict[str, Any]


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
    which a dataset reads as its own summing option (`provider:contributions` on DAC1).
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
