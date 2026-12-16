"""The chart-intent parity rows and the frame and request builders that read them."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from harness.cards.charts.binding import enriched_member

from .chart_parity import (
    COMMITMENTS_BY_DONOR,
    EXPORT_CREDITS_BY_DONOR,
    KENYA_BY_DONOR,
    LIFE_EXPECTANCY_BY_PLACE,
    Held,
    Surfaces,
)

type FrameName = Literal[
    "open",
    "closed",
    "rolling",
    "fixed",
    "share",
    "commitments",
    "export_credits",
    "life_expectancy",
]


type Recipe = Literal["trend", "ranked_bar", "headline", "table"]


_TYPE = {
    "trend": "line_chart",
    "ranked_bar": "bar_chart",
    "headline": "stat_card",
    "table": "table",
}


_TITLE = "Aid by donor"


_LATEST_PERIODS = 4


_RELATIVE = {
    "start": {"anchor": "latest", "offset": 1 - _LATEST_PERIODS},
    "end": {"anchor": "latest", "offset": 0},
}


_LISTED = ("country/FRA", "country/GBR", "country/USA")


# Ten donors to Kenya, more than a line draws (the release's `MAX_LINE_CHART_SERIES`, 8).
_OVER_LINE_CAP = (
    *_LISTED,
    "country/CAN",
    "country/DEU",
    "country/DNK",
    "country/JPN",
    "country/NLD",
    "country/NOR",
    "country/SWE",
)


# The `code` of an outcome that wrote its card.
_WRITTEN = None


@dataclass(frozen=True, kw_only=True)
class Divergence:
    """How a row diverges today: for each field of `chart_parity.Outcome`, the
    (Studio, `/mcp`) values it holds, and the rule that closes it."""

    reason: str
    pairs: Mapping[str, tuple[Any, Any]]


@dataclass(frozen=True, kw_only=True)
class Row:
    frame: FrameName
    recipe: Recipe
    # "all" leaves the compared dimension unbound; "listed" shows `_LISTED`, "one"
    # the first of them, and "over" `_OVER_LINE_CAP`.
    show: Literal["all", "listed", "one", "over"] = "listed"
    relative: bool = False
    # The code both surfaces agree on: `_WRITTEN` for a card written.
    expect: str | None = _WRITTEN
    divergence: Divergence | None = field(default=None, compare=False)


async def held_frame(s: Surfaces, name: FrameName) -> Held:
    match name:
        case "open" | "closed":
            return await s.fetched(KENYA_BY_DONOR, every_year=name == "open")
        case "rolling" | "fixed":
            root = await s.fetched(KENYA_BY_DONOR, every_year=True)
            return await s.growth(root, rolling=name == "rolling")
        case "share":
            return await s.share(await s.fetched(KENYA_BY_DONOR))
        case "commitments":
            return await s.fetched(COMMITMENTS_BY_DONOR)
        case "export_credits":
            return await s.fetched(EXPORT_CREDITS_BY_DONOR)
        case "life_expectancy":
            return await s.fetched(LIFE_EXPECTANCY_BY_PLACE)


def _compared(view: Mapping[str, Any]) -> Mapping[str, Any]:
    """The view's one dimension holding several values, which every row compares, so
    Studio's select states the compare `/mcp`'s `compare` names. An enrichment column
    describing its members (`enriched_member`) compares nothing."""
    [compared] = [
        d for d in view["dimensions"] if d["total_count"] > 1 and enriched_member(d["name"]) is None
    ]
    return compared


def _shown(row: Row) -> list[str] | None:
    match row.show:
        case "all":
            return None
        case "listed":
            return list(_LISTED)
        case "one":
            return [_LISTED[0]]
        case "over":
            return list(_OVER_LINE_CAP)


def requests(row: Row, held: Held) -> tuple[dict[str, Any], dict[str, Any]]:
    """`row` as Studio's `Chart` and as `/mcp`'s `chart` arguments: the same request."""
    compared = _compared(held.view)
    shown = _shown(row)
    # Studio names its compare as the one plural dimension its select leaves open or
    # lists, so the select binds the frame's StatVar as Studio's model does.
    [stat_var] = next(d for d in held.view["dimensions"] if d["name"] == "stat_var")["values"]
    select: dict[str, Any] = {"stat_var": stat_var}
    if shown is not None:
        select[compared["name"]] = shown[0] if row.recipe == "headline" else shown
    studio = {
        "type": _TYPE[row.recipe],
        "title": _TITLE,
        "select_json": json.dumps(select),
        "latest_periods": _LATEST_PERIODS if row.relative else None,
        "order_by_value": row.recipe == "ranked_bar",
    }
    mcp: dict[str, Any] = {"recipe": row.recipe, "compare": compared["name"], "title": _TITLE}
    if shown is not None:
        mcp["show"] = shown
    if row.relative:
        mcp["window"] = _RELATIVE
    return studio, mcp


ROWS: dict[str, Row] = {
    "open-trend-listed": Row(frame="open", recipe="trend"),
    "open-trend-listed-relative": Row(frame="open", recipe="trend", relative=True),
    "open-trend-all": Row(frame="open", recipe="trend", show="all"),
    "open-trend-all-relative": Row(
        frame="open", recipe="trend", show="all", relative=True, expect="show_over_cap"
    ),
    "open-trend-over": Row(frame="open", recipe="trend", show="over", expect="show_over_cap"),
    "open-bar-listed": Row(frame="open", recipe="ranked_bar"),
    "open-bar-all": Row(frame="open", recipe="ranked_bar", show="all"),
    "open-bar-all-relative": Row(
        frame="open", recipe="ranked_bar", show="all", relative=True, expect="show_over_cap"
    ),
    # France's 2023 net ODA to Kenya is not positive, so neither card states a change.
    "open-headline-one": Row(frame="open", recipe="headline", show="one"),
    # Both cards state the change between the window's ends, counted from the latest.
    "open-headline-one-relative": Row(frame="open", recipe="headline", show="one", relative=True),
    "open-table-listed": Row(frame="open", recipe="table"),
    "open-table-all": Row(frame="open", recipe="table", show="all"),
    "closed-trend-listed-relative": Row(
        frame="closed", recipe="trend", relative=True, expect="relative_period_on_closed_window"
    ),
    "closed-bar-listed": Row(frame="closed", recipe="ranked_bar"),
    # Every row of a growth frame covers one span (2021/2024 here, 2019/2022 on
    # `fixed`), which no line draws, so both surfaces refuse its type before any cap.
    "rolling-trend-all": Row(
        frame="rolling", recipe="trend", show="all", expect="frame_holds_one_span"
    ),
    "rolling-bar-all": Row(
        frame="rolling", recipe="ranked_bar", show="all", expect="show_over_cap"
    ),
    "fixed-bar-listed": Row(frame="fixed", recipe="ranked_bar"),
    "fixed-trend-listed": Row(frame="fixed", recipe="trend", expect="frame_holds_one_span"),
    # The latest four periods of a frame of one span reach the span, so each surface
    # writes the card with no window, the card `fixed-bar-listed` writes.
    "fixed-bar-listed-relative": Row(frame="fixed", recipe="ranked_bar", relative=True),
    # The kinds of a derived frame's members are not read, so its typed role is not cut,
    # and both surfaces refuse it before the write once its rows count more members
    # than it draws.
    "fixed-bar-all": Row(frame="fixed", recipe="ranked_bar", show="all", expect="show_over_cap"),
    "fixed-headline-one": Row(frame="fixed", recipe="headline", show="one"),
    # No window and, over one period, no change: the card `fixed-headline-one` writes.
    "fixed-headline-one-relative": Row(frame="fixed", recipe="headline", show="one", relative=True),
    # A ratio in `Percent` over several years: both cards state one change.
    "share-headline-one": Row(frame="share", recipe="headline", show="one"),
    "commitments-bar-all": Row(frame="commitments", recipe="ranked_bar", show="all"),
    "commitments-trend-all": Row(frame="commitments", recipe="trend", show="all"),
    "export_credits-bar-all": Row(frame="export_credits", recipe="ranked_bar", show="all"),
    "export_credits-trend-all": Row(frame="export_credits", recipe="trend", show="all"),
    "life_expectancy-bar-all": Row(frame="life_expectancy", recipe="ranked_bar", show="all"),
    "life_expectancy-trend-all": Row(frame="life_expectancy", recipe="trend", show="all"),
}


# Why a row fails today on /v2, as the open defects that close it name it.
# Studio reads a fetched frame's rows by the file name dfo-apis' version 1 route
# `GET /api/datasets/{spec_id}/renderings/{content_version}` gives
# (`harness.cards.charts.rows.read_frame` through `record_lookup`), which answers 404
# for a /v2 version, so an unbound select over a cap has no ranking to cut it by.
UNREAD_V2_ROWS = (
    "Studio names a /v2 version's file through dfo-apis' version 1 renderings route, which "
    "answers 404 for it, so its rows are unread and an unbound select over a cap is not cut"
)
# dfo-apis' analysis door (`POST /api/datasets/analysis`, `/analysis/anchor`) reads
# version 1 snapshots only, so growth, share and the rolling anchor over a /v2 version
# answer `snapshot_not_found`.
ANALYSIS_READS_NO_V2_VERSION = (
    "dfo-apis' analysis door reads version 1 snapshots only and answers snapshot_not_found "
    "for a /v2 version, so no growth, share or rolling anchor is derived from it"
)
# A card stating a relative period reads its frame's window from data-mcp's definition
# store (`harness.cards.rolling.cards.RollingCards`), which holds no /v2 dataset, such as
# route 5's copy over every year.
WINDOW_UNREAD_ON_V2 = (
    "a card stating a relative period reads its frame's window from data-mcp's definition "
    "store, which holds no /v2 dataset, so it is refused frame_unavailable"
)
# Each row that fails today, with the defect that closes it.
FAILING: dict[str, str] = {
    "open-trend-listed-relative": WINDOW_UNREAD_ON_V2,
    "open-headline-one-relative": WINDOW_UNREAD_ON_V2,
    "closed-trend-listed-relative": WINDOW_UNREAD_ON_V2,
    **dict.fromkeys(
        (
            "open-trend-all",
            "open-bar-all",
            "open-table-all",
            "commitments-bar-all",
            "commitments-trend-all",
            "export_credits-bar-all",
            "export_credits-trend-all",
            "life_expectancy-bar-all",
            "life_expectancy-trend-all",
        ),
        UNREAD_V2_ROWS,
    ),
    **dict.fromkeys(
        (
            "rolling-trend-all",
            "rolling-bar-all",
            "fixed-bar-listed",
            "fixed-trend-listed",
            "fixed-bar-listed-relative",
            "fixed-bar-all",
            "fixed-headline-one",
            "fixed-headline-one-relative",
            "share-headline-one",
        ),
        ANALYSIS_READS_NO_V2_VERSION,
    ),
}
