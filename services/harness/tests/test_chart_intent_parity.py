"""Studio's `make_charts` and `/mcp`'s `chart` decide the same card for the same request.

Each row states one request on one frame, the same for both surfaces: a recipe, the
members of the frame's one plural dimension it shows (all of them, a listed few, or more
than a line draws), and a window (every period, or the latest four). Studio runs
`fetch` and `make_charts` through its `McpExecutor`, `/mcp` its `chart` tool through the
combined server, both in process and end to end (`chart_parity.Surfaces`), and only
dfo-apis' HTTP replies are replayed, from `fixtures/chart_parity_replies.json`
(`chart_parity_platform`). A row compares what each surface had dfo-apis store
(`chart_parity.Outcome`): the one accepted `write_component` intent, on its frame, type,
select as the series it draws, window, order and change, or the code it refused with.
An agreeing row asserts the code it expects (`Row.expect`, `_WRITTEN` for a card
written) and then that both outcomes are equal.

The frames are dev's, minted through Studio's `fetch`, and `/mcp` charts the pair Studio's
frame is served under:

- `open`: DAC2a net ODA to Kenya from every provider over every year (143 providers,
  1960 to 2024), and `closed`, the same spec over the window its definition closes at
  2022 (133 providers, 2015 to 2022);
- `rolling`: the growth of each provider in `open` over the three periods to the
  latest, a rolling frame, and `fixed`, their growth from 2019 to 2022;
- `commitments` and `export_credits`: commitments (57 providers) and export credits
  (30 providers) by donor, where two providers alone hold the newest period;
- `life_expectancy`: life expectancy at 1,917 places of mixed levels (countries and
  Eurostat NUTS regions).

A row that diverges today states, for each field that differs, the (Studio, `/mcp`) pair
it expects (`Divergence.pairs`), and asserts those pairs exactly and every other field
equal. It is then marked xfail with the rule that closes it, so a change to either
surface's rule fails it until the row is moved to agreement.

Rows on a rolling frame that narrow its members are absent: they replay the frame's
recipe, which sends dfo-apis the datasets principal, and recording did not hold dev's.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Literal

import pytest

from .chart_parity import (
    COMMITMENTS_BY_DONOR,
    EXPORT_CREDITS_BY_DONOR,
    KENYA_BY_DONOR,
    LIFE_EXPECTANCY_BY_PLACE,
    Held,
    Outcome,
    Surfaces,
    surfaces,
)
from .chart_parity_platform import Platform, platform

__all__ = ["platform"]

type FrameName = Literal[
    "open", "closed", "rolling", "fixed", "commitments", "export_credits", "life_expectancy"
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
# Ten donors to Kenya, more than a line draws (`model_facing_limits.MAX_LINE_CHART_SERIES`, 8).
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


async def _frame(s: Surfaces, name: FrameName) -> Held:
    match name:
        case "open":
            return await s.fetched(KENYA_BY_DONOR, every_year=True)
        case "closed":
            return await s.fetched(KENYA_BY_DONOR)
        case "rolling" | "fixed":
            root = await s.fetched(KENYA_BY_DONOR, every_year=True)
            return await s.growth(root, rolling=name == "rolling")
        case "commitments":
            return await s.fetched(COMMITMENTS_BY_DONOR)
        case "export_credits":
            return await s.fetched(EXPORT_CREDITS_BY_DONOR)
        case "life_expectancy":
            return await s.fetched(LIFE_EXPECTANCY_BY_PLACE)


def _compared(view: Mapping[str, Any]) -> Mapping[str, Any]:
    """The view's one dimension holding several values, which every row compares, so
    Studio's select states the compare `/mcp`'s `compare` names."""
    [compared] = [d for d in view["dimensions"] if d["total_count"] > 1]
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


def _requests(row: Row, held: Held) -> tuple[dict[str, Any], dict[str, Any]]:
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


# Why a row diverges.
_HEADLINE_CHANGE = (
    "the requests differ: /mcp's headline asks for a change beside its value, and Studio's "
    "Chart states none; a basis counted from the latest is written as asked."
)


def _diverges(reason: str, **pairs: tuple[Any, Any]) -> Divergence:
    return Divergence(reason=reason, pairs=pairs)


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
    "open-headline-one-relative": Row(
        frame="open",
        recipe="headline",
        show="one",
        relative=True,
        divergence=_diverges(
            _HEADLINE_CHANGE,
            change=(
                None,
                {
                    "derivation": "percent_change",
                    "basis": [
                        {"anchor": "latest", "offset": -3},
                        {"anchor": "latest", "offset": 0},
                    ],
                },
            ),
        ),
    ),
    "open-table-listed": Row(frame="open", recipe="table"),
    "open-table-all": Row(frame="open", recipe="table", show="all"),
    "closed-trend-listed-relative": Row(
        frame="closed", recipe="trend", relative=True, expect="relative_period_on_closed_window"
    ),
    "closed-bar-listed": Row(frame="closed", recipe="ranked_bar"),
    "rolling-trend-all": Row(frame="rolling", recipe="trend", show="all", expect="show_over_cap"),
    "rolling-bar-all": Row(
        frame="rolling", recipe="ranked_bar", show="all", expect="show_over_cap"
    ),
    "fixed-bar-listed": Row(frame="fixed", recipe="ranked_bar"),
    # The kinds of a derived frame's members are not read, so its typed role is not cut,
    # and both surfaces refuse it before the write once its rows count more members
    # than it draws.
    "fixed-bar-all": Row(frame="fixed", recipe="ranked_bar", show="all", expect="show_over_cap"),
    "fixed-headline-one": Row(frame="fixed", recipe="headline", show="one"),
    "commitments-bar-all": Row(frame="commitments", recipe="ranked_bar", show="all"),
    "commitments-trend-all": Row(frame="commitments", recipe="trend", show="all"),
    "export_credits-bar-all": Row(frame="export_credits", recipe="ranked_bar", show="all"),
    "export_credits-trend-all": Row(frame="export_credits", recipe="trend", show="all"),
    "life_expectancy-bar-all": Row(frame="life_expectancy", recipe="ranked_bar", show="all"),
    "life_expectancy-trend-all": Row(frame="life_expectancy", recipe="trend", show="all"),
}


# Rows whose replies were recorded before the harness counted a chart against dfo-apis'
# limits: they lack the derived-file reads the count makes, and dfo-apis refused them
# `resource_exhausted` where the count now refuses them first. `record_chart_parity.py`
# re-records them against dev; strict, so a re-record that makes them pass fails until
# the mark is removed.
_RECORDED_BEFORE_THE_COUNT = pytest.mark.xfail(
    strict=True,
    reason="replies recorded before the chart count; re-record against dev with "
    "tests/record_chart_parity.py",
)
_MARKS: Mapping[str, pytest.MarkDecorator] = {
    "rolling-trend-all": _RECORDED_BEFORE_THE_COUNT,
    "rolling-bar-all": _RECORDED_BEFORE_THE_COUNT,
}


def _rows() -> Iterator[Any]:
    for row_id, row in ROWS.items():
        marks = [_MARKS[row_id]] if row_id in _MARKS else []
        yield pytest.param(row, id=row_id, marks=marks)


@pytest.mark.parametrize("row", list(_rows()))
async def test_studio_and_mcp_store_the_same_card(row: Row, platform: Platform) -> None:
    async with surfaces(platform) as s:
        held = await _frame(s, row.frame)
        studio_request, mcp_request = _requests(row, held)
        studio = await s.studio_chart(held, studio_request)
        mcp = await s.mcp_chart(held, mcp_request)
    if row.divergence is None:
        assert studio.code == row.expect
        assert mcp == studio
        return
    pairs = dict(row.divergence.pairs)
    assert {name: (studio.get(name), mcp.get(name)) for name in pairs} == pairs
    agreed = [f.name for f in fields(Outcome) if f.name not in pairs]
    assert [studio.get(name) for name in agreed] == [mcp.get(name) for name in agreed]
    pytest.xfail(row.divergence.reason)
