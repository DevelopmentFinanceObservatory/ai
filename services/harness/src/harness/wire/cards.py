"""Studio wire card types: fact summaries, layout hints, card metadata and the composition manifest."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import Field

from harness.wire.base import Attribution, Unit, _WireModel


class ComponentType(StrEnum):
    """Closed per catalogue release. A type the renderer does not know
    renders as the unsupported state for its own block."""

    STAT_CARD = "stat_card"
    LINE_CHART = "line_chart"
    BAR_CHART = "bar_chart"
    SCATTER_CHART = "scatter_chart"
    TABLE = "table"
    NOTE_USER = "note_user"
    NOTE_NARRATION = "note_narration"
    SOURCE_CARD = "source_card"


# ---------------------------------------------------------------------------
# fact_summary -- the bounded set of facts narration may cite
# ---------------------------------------------------------------------------


class Window(_WireModel):
    start: str
    end: str


class SeriesChange(_WireModel):
    from_period: str
    to_period: str
    absolute: float | None = None
    percent: float | None = None


class FactSeries(_WireModel):
    id: str
    label: str
    point_count: int = Field(ge=0)
    coordinates: dict[str, str] | None = None
    first: float | None = None
    first_period: str | None = None
    last: float | None = None
    last_period: str | None = None
    change: SeriesChange | None = None


class SeriesTruncated(_WireModel):
    showing: int = Field(ge=0)
    total: int = Field(ge=0)


class AppliedDefault(_WireModel):
    """A choice the platform made where the card's intent left one open: a
    bar chart that listed no values draws every value of its one varying
    dimension. `pointer` is the JSON Pointer to the intent field the default
    fills; `detail` says what was chosen and how to narrow it."""

    pointer: str
    detail: str


class FactSummary(_WireModel):
    """What the chat chip and the More Info panel render, and the only facts
    narration may cite. Closed on purpose: anything repeated on every
    response stacks near-identical copies in the model's context, only the
    newest of them true."""

    component_id: str
    revision: int = Field(ge=1)
    series: list[FactSeries]
    attribution: Attribution
    window: Window | None = None
    unit: Unit | None = None
    series_truncated: SeriesTruncated | None = None
    countries: list[str] | None = None
    defaults: list[AppliedDefault] = Field(default_factory=list)
    # Set on a `component.created` or `component.revised` frame alone, from
    # the platform's write reply (`STREAM_PERIOD_KEY`): whether the card's
    # span stays as published or moves with newer data, the first and last
    # period of the window the card draws, in the frame's grain, that grain,
    # and for a window of the latest N periods that count. Absent where the
    # reply stated none, and on every stored card.
    period_mode: Literal["fixed", "rolling"] | None = None
    period_start: str | None = None
    period_end: str | None = None
    latest_periods: int | None = Field(default=None, ge=1)
    period_grain: Literal["year", "month", "day"] | None = None


# ---------------------------------------------------------------------------
# Composition -- the server-owned canvas state
# ---------------------------------------------------------------------------


class LayoutHintType(StrEnum):
    ROW = "row"
    COMPARISON = "comparison"


class LayoutHint(_WireModel):
    """Flat visual grouping over contiguous member blocks. `comparison`
    additionally aligns scales and units across members and is refused over
    members whose units are not comparable."""

    type: LayoutHintType
    members: list[str] = Field(min_length=2)


class CompositionActor(StrEnum):
    USER = "user"
    MODEL = "model"


class CardMeta(_WireModel):
    """Presentation-only card fields the platform intent cannot hold
    (Edit Card's subtitle/description/axis labels/style). Owned by the
    harness manifest; never sent to the platform."""

    subtitle: str | None = None
    description: str | None = None
    x_label: str | None = None
    y_label: str | None = None
    # Deliberately open (like the component payload): style is a
    # client-defined, unversioned extension bag the harness stores verbatim
    # and never interprets.
    style: dict[str, Any] | None = None


class CompositionBlock(_WireModel):
    component_id: str
    revision: int = Field(ge=1)
    type: ComponentType
    title: str
    pinned: bool | None = None
    meta: CardMeta | None = None


class CompositionCounts(_WireModel):
    """Server-computed so the All / Stats / Tables / Charts filter chips
    cannot disagree with the manifest they filter."""

    all: int = Field(ge=0)
    stats: int = Field(ge=0)
    charts: int = Field(ge=0)
    tables: int = Field(ge=0)
    notes: int = Field(ge=0)


class CompositionManifest(_WireModel):
    """The authoritative canvas state. The front end holds no layout state of
    its own; every structural change mints a revision stamped with its
    actor."""

    composition_id: str
    revision: int = Field(ge=1)
    actor: CompositionActor
    blocks: list[CompositionBlock]
    counts: CompositionCounts
    layout_hints: list[LayoutHint] | None = None


# ---------------------------------------------------------------------------
# Requests -- discriminated on `kind`
# ---------------------------------------------------------------------------


class ComponentRefIntent(StrEnum):
    FOLLOW_UP = "follow_up"
    EDIT = "edit"


class ComponentRef(_WireModel):
    """Card context for "Ask follow up" and agent-driven "Edit Card", so the
    harness can scope the turn to one card."""

    component_id: str
    revision: int = Field(ge=1)
    intent: ComponentRefIntent
