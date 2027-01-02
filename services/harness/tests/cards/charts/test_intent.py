"""`harness.cards.charts.intent.decide` on Studio's side, over the frames the parity test
charts (`test_chart_intent_parity`), one test for each rule the two surfaces are to
share (`chart_parity`'s divergences): an unbound select over the cap is cut, a
listed select over the cap is refused, an unbound select over the cap on a period
that moves is refused before the write, and a headline states no change.
Each test pins the card Studio decides, so a change to one of these rules changes
its test here. A revise is decided by `harness.studio.edit.decide`.

The frames' rows are read as Studio reads them (`harness.tools.charts._decided`, which
runs each read `decide` asks for), with dfo-apis' replies replayed."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from dfo_frame_grammar import Frame
from harness.cards.charts import facts as facts_
from harness.cards.charts import intent as chart_intent
from harness.cards.charts import read_protocol
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.binding import (
    FrameColumns,
    SeriesCount,
    chart_draws,
    count_series,
    cut_dimension_of,
    kept_points,
    over_limits,
    series_bound,
    window_periods,
)
from harness.cards.charts.facts import (
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    Order,
    Placement,
    Reads,
    latest_window,
    series_unit,
)
from harness.cards.charts.intent import decide
from harness.cards.charts.revise import (
    CLEARED,
    Edit,
    frame_moves_periods,
    revise_patch,
    revised_change,
    revised_request,
    same_select,
)
from harness.cards.charts.rows import HeldUnit, PlacementFacts, PlacementQuery
from harness.pipeline.contracts import HarnessCode
from harness.tools import charts
from harness.turn.slots.frames import frame_as_held
from harness.turn.slots.keys import ORCHESTRATOR_FRAMES_SLOT
from presentation_mcp.assembler.contract import ChartLimits
from testkit.harness.chart_limits import LIMITS

from ...support.cards.chart_intent_parity import (
    ROWS,
    held_frame,
    requests,
)
from ...support.cards.chart_parity import surfaces
from ...support.cards.chart_parity_platform import Platform, platform

__all__ = ["platform"]

_LARGEST_FIRST_2024 = {"by": "value", "direction": "descending", "period": "2024"}


async def _studio_decision(
    row_id: str, platform: Platform
) -> tuple[ChartIntent | ChartRefusal | Reads | None, dict[str, Any], dict[str, Any]]:
    """What `decide` gives Studio's chart of parity row `row_id`, read as
    `make_charts` reads it, with the select Studio's chart states and its frame's view."""
    row = ROWS[row_id]
    async with surfaces(platform) as s:
        held = await held_frame(s, row.frame)
        studio, _ = requests(row, held)
        chart = charts.Chart.model_validate({"frame": held.frame, **studio})
        frame = frame_as_held(ORCHESTRATOR_FRAMES_SLOT.read(s.call.state)[held.frame])
        select = json.loads(chart.select_json)
        decided = await charts._decided(
            chart,
            charts._chart_request(chart, select),
            frame,
            s.call.state,
            s.studio,
        )
    return decided, select, held.view


async def _studio_decides(
    row_id: str, platform: Platform
) -> tuple[ChartIntent, dict[str, Any], dict[str, Any]]:
    decided, select, view = await _studio_decision(row_id, platform)
    assert isinstance(decided, ChartIntent), decided
    return decided, select, view


async def _studio_refuses(row_id: str, platform: Platform) -> dict[str, Any]:
    """The refusal `decide` gives Studio's chart of parity row `row_id`, with no
    write sent to dfo-apis."""
    decided, _, _ = await _studio_decision(row_id, platform)
    assert isinstance(decided, ChartRefusal), decided
    writes = [e for e in platform.exchanges if e.method == "POST" and "components" in e.path]
    assert writes == []
    return decided.refusal


async def test_an_unbound_select_over_the_cap_is_cut_and_ordered_at_the_cut(
    platform: Platform,
) -> None:
    """Kenya's donors on a line chart are cut to the eight largest at the frame's newest
    year, which most of them hold, and ordered there."""
    decided, _, view = await _studio_decides("open-trend-all", platform)
    newest = view["coverage"][-1]

    assert decided.cut is not None
    assert (len(decided.select["financingProvider"]), decided.cut.period) == (8, newest)
    assert decided.order == {"by": "value", "direction": "descending", "period": newest}


async def test_a_listed_select_over_the_cap_is_refused_naming_the_cap(
    platform: Platform,
) -> None:
    """Ten listed donors on a line chart, which draws eight, are refused
    `show_over_cap` before any write, naming the dimension and the cap."""
    refusal = await _studio_refuses("open-trend-over", platform)

    assert refusal["code"] == "show_over_cap"
    assert (refusal["fix"]["dimension"], refusal["fix"]["cap"]) == ("financingProvider", 8)


async def test_an_unbound_select_over_the_cap_on_a_moving_period_is_refused(
    platform: Platform,
) -> None:
    """A chart of the latest four periods over Kenya's 143 donors is refused
    `show_over_cap` before any write, since no pick made today would follow it."""
    refusal = await _studio_refuses("open-trend-all-relative", platform)

    assert refusal["code"] == "show_over_cap"
    assert refusal["fix"]["dimension"] == "financingProvider"


async def test_a_headline_of_one_period_states_no_change(platform: Platform) -> None:
    """Studio's stat card of one donor states its value and no change on a frame of one
    period, whatever its figures."""
    decided, select, view = await _studio_decides("fixed-headline-one", platform)

    assert len(set(view["coverage"])) == 1
    assert (decided.select, decided.change, decided.order) == (select, None, None)


def test_a_request_holds_each_listed_value_once_in_first_seen_order() -> None:
    """Studio's select lists and `/mcp`'s `show` drop a repeated value, as the platform
    stores a select, so its schema's item bound and the distinct-value caps agree."""
    studio = ChartRequest(type="table", select={"donor": ["b", "a", "b"], "unit": "USD"})
    public = ChartRequest(type="table", compare="donor", show=("b", "a", "b", "a"))

    assert studio.select == {"donor": ["b", "a"], "unit": "USD"}
    assert public.show == ("b", "a")


def test_a_read_comes_before_any_choice_the_rows_decide() -> None:
    """An empty select is decided from its frame's rows, so `decide` asks for a
    read of them, naming the selects to try, and reads none itself."""
    view = {
        "dimensions": [
            {"name": "financingProvider", "values": ["a", "b"], "plural": True, "total_count": 2}
        ],
        "coverage": ["2020", "2024"],
    }
    request = ChartRequest(type="bar_chart", select={})

    decided = decide(request, view, ChartFacts(rolls=False), Placement(), limits=LIMITS)

    assert isinstance(decided, Reads)
    assert decided.query.candidates


@pytest.mark.parametrize(
    ("window", "period"),
    [
        pytest.param({"start": "2018", "end": "2022"}, "2018 to 2022", id="both-ends"),
        pytest.param({"start": "2022", "end": "2022"}, "2022", id="one-period"),
        pytest.param({"end": "2022"}, None, id="end-alone"),
        pytest.param({"start": "2018"}, None, id="start-alone"),
    ],
)
def test_a_window_with_one_end_states_no_period(window: dict[str, Any], period: str | None) -> None:
    """A line chart states the periods its window names, both ends or one period; a
    window naming one end leaves the other to the frame, so the chart states none."""
    view = {
        "dimensions": [{"name": "stat_var", "values": ["dcid:aid"], "total_count": 1}],
        "coverage": ["2015", "2024"],
    }
    request = ChartRequest(type="line_chart", select={"stat_var": "dcid:aid"}, window=window)

    decided = decide(request, view, ChartFacts(rolls=False), Placement(), limits=LIMITS)

    assert isinstance(decided, ChartIntent)
    assert (decided.period, decided.window) == (period, window)


_HEADLINE_SELECT = {"financingProvider": "a"}


@pytest.mark.parametrize(
    ("coverage", "window", "values", "dropped"),
    [
        pytest.param(
            ["2022", "2022"],
            {"start": "2021", "end": "2022"},
            {"2022": 2.0},
            "one_period",
            id="one-period-coverage",
        ),
        pytest.param(
            ["2015", "2022"],
            {"start": "2019", "end": "2022"},
            {"2021": 1.0, "2022": 2.0},
            "not_held",
            id="start-not-held",
        ),
        pytest.param(
            ["2015", "2022"],
            {"start": "2021", "end": "2022"},
            {"2021": -1.0, "2022": 2.0},
            "not_positive",
            id="not-positive",
        ),
        pytest.param(
            ["2015", "2022"],
            {"start": "2021", "end": "2022"},
            {"2021": 1.0, "2022": 2.0},
            None,
            id="held",
        ),
        pytest.param(
            ["2015", "2022"],
            latest_window(3),
            {"2021": -1.0, "2022": 2.0},
            None,
            id="latest-window-written-as-asked",
        ),
        pytest.param(
            ["2015", "2022"],
            latest_window(1),
            {"2021": 1.0, "2022": 2.0},
            "one_period",
            id="latest-period-alone",
        ),
        pytest.param(
            ["2022", "2022"], None, {"2022": 2.0}, "one_period", id="follows-the-latest-year"
        ),
        pytest.param(
            ["2022", "2022"],
            latest_window(3),
            {"2022": 2.0},
            "one_period",
            id="latest-window-over-one-period",
        ),
    ],
)
def test_a_headline_states_why_its_change_is_dropped(
    coverage: list[str],
    window: dict[str, Any] | None,
    values: dict[str, float],
    dropped: str | None,
) -> None:
    """A stat card asked for the change over a window of years records why it states
    none: a frame of one period, a basis start the series holds no value at, or a
    first value that is not positive. One over a window counted from the latest, as
    Studio's `latest_periods` writes, states the window's ends as its basis, which
    move with the data and are written as asked, whatever the rows hold today; a
    window of the latest period alone has ends of one period, and states none. So does any
    card on a frame of one period, one that follows the latest year (no `window`) included."""
    view = {
        "dimensions": [
            {"name": "financingProvider", "values": ["a", "b"], "plural": True, "total_count": 2}
        ],
        "coverage": coverage,
    }
    request = ChartRequest(
        type="stat_card",
        select=_HEADLINE_SELECT,
        window=window,
        change={"derivation": "percent_change"},
    )
    key = json.dumps(_HEADLINE_SELECT, sort_keys=True)
    read = PlacementFacts(select=_HEADLINE_SELECT, periods={key: "2022"}, values={key: values})

    decided = decide(
        request,
        view,
        ChartFacts(rolls=window is None),
        Placement(facts=read, read=True),
        limits=LIMITS,
    )

    assert isinstance(decided, ChartIntent)
    assert decided.change_dropped == dropped
    assert (decided.change is None) is (dropped is not None)
    if decided.change is not None:
        assert window is not None
        assert decided.change["basis"] == list(window.values())


@pytest.mark.parametrize("periods", [1, 5])
@pytest.mark.parametrize(
    ("type_", "select", "period"),
    [
        ("stat_card", _HEADLINE_SELECT, "latest year"),
        ("bar_chart", {**_HEADLINE_SELECT, "financingProvider": ["a", "b"]}, "latest year"),
        ("line_chart", _HEADLINE_SELECT, None),
    ],
)
def test_a_card_of_one_value_states_its_one_year_over_a_window_of_several(
    type_: Any, select: dict[str, Any], period: str | None, periods: int
) -> None:
    """A stat card and a bar per member hold the latest year's value, so neither is titled
    by the count of years in its window, as a line of them is."""
    view = {
        "dimensions": [
            {"name": "financingProvider", "values": ["a", "b"], "plural": True, "total_count": 2}
        ],
        "coverage": ["2015", "2022"],
        "period_grain": "year",
    }
    request = ChartRequest(type=type_, select=select, window=latest_window(periods))

    decided = decide(request, view, ChartFacts(rolls=False), Placement(), limits=LIMITS)

    assert isinstance(decided, ChartIntent), decided
    several = "latest year" if periods == 1 else f"last {periods} years"
    assert decided.period == (period or several)
    assert decided.window == latest_window(periods)


_COMPOSED = '{"denominator":{"stat_var":"dcid:Count_Person"},"numerator":"USDollar"}'


@pytest.mark.parametrize(
    ("unit", "ratio"),
    [
        pytest.param("Percent", True, id="percent"),
        pytest.param("dcid:Percent", True, id="dcid-percent"),
        pytest.param("SDG_PERCENT", True, id="sdg-percent"),
        pytest.param("RelativeChange", True, id="relative-change"),
        pytest.param("USD", False, id="usd"),
        pytest.param("CurrencyUSD", False, id="currency-usd"),
        pytest.param(None, False, id="none"),
        pytest.param("USD/constant/2023", False, id="converted-as-text"),
        pytest.param(_COMPOSED, False, id="composed"),
        pytest.param("undata/UNIT_MEASURE-RATIO_COUNT_PER_1000_COUNT_LIVEBIRTHS", False, id="rate"),
    ],
)
def test_a_ratio_unit_is_one_the_unit_registry_reads_as_a_percent(
    unit: str | None, ratio: bool
) -> None:
    """A ratio unit is one the spec-kit registry reads as `Percent` or `RelativeChange`,
    a `dcid:` prefix dropped. A currency, a converted unit as the view renders it, a
    composed unit, a rate and no unit at all are not."""
    assert facts_.ratio_unit(unit) is ratio


def _unit_dimension(values: list[str], **extra: Any) -> dict[str, Any]:
    return {"name": "unit", "values": values, "total_count": len(values), **extra}


@pytest.mark.parametrize(
    ("select", "dimensions", "unit"),
    [
        pytest.param(
            {"unit": "Percent"},
            [_unit_dimension(["CurrencyUSD", "Percent"])],
            "Percent",
            id="named-by-the-select",
        ),
        pytest.param(
            {"unit": ["SDG_PERCENT"]},
            [_unit_dimension(["SDG_PERCENT", "USD"])],
            "SDG_PERCENT",
            id="listed-once-by-the-select",
        ),
        pytest.param({}, [_unit_dimension(["SDG_PERCENT"])], "SDG_PERCENT", id="one-value"),
        pytest.param({}, [_unit_dimension(["Percent", "USD"])], None, id="several-values"),
        pytest.param(
            {},
            [{"name": "unit", "values": ["Percent"], "total_count": 2, "truncated": True}],
            None,
            id="truncated",
        ),
        pytest.param({}, [], None, id="no-unit-dimension"),
        pytest.param(
            {}, [_unit_dimension(["Percent"], holds_null=True)], None, id="one-value-beside-null"
        ),
        pytest.param(
            {"unit": "Percent"},
            [_unit_dimension(["Percent"], holds_null=True)],
            "Percent",
            id="named-beside-null",
        ),
    ],
)
def test_a_series_unit_is_read_from_the_select_else_the_views_one_unit(
    select: dict[str, Any], dimensions: list[dict[str, Any]], unit: str | None
) -> None:
    """A series' unit is the one its select names, else the one value of the view's
    `unit` dimension, and unknown when the view lists several, cuts the list short, or
    holds rows of no unit beside its one value, which dfo-apis counts outside it."""
    assert series_unit({"dimensions": dimensions}, select) == unit


@pytest.mark.parametrize(
    ("derivation", "dropped"),
    [("difference", None), (None, None), ("percent_change", "not_positive")],
    ids=["difference", "absent", "percent-change"],
)
def test_a_zero_first_value_drops_only_a_percent_change(
    derivation: str | None, dropped: str | None
) -> None:
    """A share of zero in the first year has a defined difference, so only a percent
    change, which divides by it, is dropped as `not_positive`."""
    values = {"2021": 0.0, "2022": 1.5}

    assert facts_._basis_dropped(["2021", "2022"], values, derivation) == dropped


@pytest.mark.parametrize(
    ("unit", "asked", "values", "derivation"),
    [
        pytest.param(
            "Percent", "percent_change", {"2021": 0.33, "2022": 0.37}, "difference", id="share"
        ),
        pytest.param(
            "SDG_PERCENT",
            "percent_change",
            {"2021": 12.0, "2022": 13.0},
            "difference",
            id="sdg-percent",
        ),
        pytest.param(
            "RelativeChange",
            "percent_change",
            {"2021": 0.02, "2022": 0.05},
            "difference",
            id="several-period-growth",
        ),
        pytest.param(
            "Percent",
            "percent_change",
            {"2021": 0.0, "2022": 0.4},
            "difference",
            id="share-from-zero",
        ),
        pytest.param(
            "USD/constant/2023",
            "percent_change",
            {"2021": 1.0, "2022": 2.0},
            "percent_change",
            id="converted-unit-as-text",
        ),
        pytest.param(
            "CurrencyUSD",
            "percent_change",
            {"2021": 1.0, "2022": 2.0},
            "percent_change",
            id="currency",
        ),
        pytest.param(
            _COMPOSED, "percent_change", {"2021": 1.0, "2022": 2.0}, "percent_change", id="composed"
        ),
        pytest.param(
            "undata/UNIT_MEASURE-RATIO_COUNT_PER_1000_COUNT_LIVEBIRTHS",
            "percent_change",
            {"2021": 1.0, "2022": 2.0},
            "percent_change",
            id="rate",
        ),
        pytest.param(
            None, "percent_change", {"2021": 0.33, "2022": 0.37}, "percent_change", id="no-unit"
        ),
    ],
)
def test_a_headline_on_a_series_in_a_percent_unit_states_a_difference(
    unit: str | None, asked: str, values: dict[str, float], derivation: str
) -> None:
    """A headline's change on a series whose unit is a ratio (`ratio_unit`), a share, an
    `SDG_PERCENT` series or a growth series of several periods, is a `difference`,
    stated in percentage points, whatever derivation was asked or stored, and holds from
    a first value of zero. A currency, a converted unit the view renders as text, a
    composed unit, a rate and a series of no known unit keep the percent change."""
    dimensions: list[dict[str, Any]] = [
        {"name": "financingProvider", "values": ["a", "b"], "plural": True, "total_count": 2}
    ]
    if unit is not None:
        dimensions.append(_unit_dimension([unit]))
    view = {"dimensions": dimensions, "coverage": ["2015", "2022"]}
    request = ChartRequest(
        type="stat_card",
        select=_HEADLINE_SELECT,
        window={"start": "2021", "end": "2022"},
        change={"derivation": asked, "basis": ["2021", "2022"]},
    )
    key = json.dumps(_HEADLINE_SELECT, sort_keys=True)
    read = PlacementFacts(select=_HEADLINE_SELECT, periods={key: "2022"}, values={key: values})

    decided = decide(
        request, view, ChartFacts(rolls=False), Placement(facts=read, read=True), limits=LIMITS
    )

    assert isinstance(decided, ChartIntent), decided
    assert decided.change == {"derivation": derivation, "basis": ["2021", "2022"]}


@pytest.mark.parametrize(
    ("units", "held", "values", "derivation", "dropped"),
    [
        pytest.param(
            ["CurrencyUSD", "Percent"],
            HeldUnit("Percent"),
            {"2021": 0.33, "2022": 0.37},
            "difference",
            None,
            id="share-on-a-view-of-several-units",
        ),
        pytest.param(
            ["Percent"],
            HeldUnit(None),
            {"2021": 0.33, "2022": 0.37},
            "percent_change",
            None,
            id="rows-of-no-unit-on-a-view-of-one",
        ),
        pytest.param(
            ["CurrencyUSD", "Percent"],
            HeldUnit("CurrencyUSD"),
            {"2021": 1.0, "2022": 2.0},
            "percent_change",
            None,
            id="currency-on-a-view-of-several-units",
        ),
        pytest.param(["Percent"], None, {}, "difference", "unread", id="unread-rows-read-the-view"),
    ],
)
def test_a_headlines_change_is_stated_in_the_unit_of_the_rows_it_binds(
    units: list[str],
    held: HeldUnit | None,
    values: dict[str, float],
    derivation: str,
    dropped: str | None,
) -> None:
    """The unit a headline's change is stated in is the one its read rows hold, whatever
    units the view lists: a share bound on a frame that also holds a currency states a
    difference, and rows holding no unit keep the percent change. Over rows that went
    unread the view's unit decides, and the change asked for keeps that derivation
    (`ChartIntent.asked_change`) for a revise that keeps the stored change."""
    view = {
        "dimensions": [
            {"name": "financingProvider", "values": ["a", "b"], "plural": True, "total_count": 2},
            _unit_dimension(units, plural=len(units) > 1),
        ],
        "coverage": ["2015", "2022"],
    }
    request = ChartRequest(
        type="stat_card",
        select=_HEADLINE_SELECT,
        window={"start": "2021", "end": "2022"},
        change={"derivation": "percent_change", "basis": ["2021", "2022"]},
    )
    key = json.dumps(_HEADLINE_SELECT, sort_keys=True)
    read = PlacementFacts(
        select=_HEADLINE_SELECT,
        periods={key: "2022"},
        values={key: values} if values else {},
        units={key: held} if held is not None else {},
    )

    decided = decide(
        request, view, ChartFacts(rolls=False), Placement(facts=read, read=True), limits=LIMITS
    )

    assert isinstance(decided, ChartIntent), decided
    stated = {"derivation": derivation, "basis": ["2021", "2022"]}
    assert decided.asked_change == stated
    assert decided.change == (None if dropped else stated)
    assert decided.change_dropped == dropped


@pytest.mark.parametrize(
    ("held", "derivation"),
    [
        pytest.param(HeldUnit("Percent"), "difference", id="share-rows"),
        pytest.param(HeldUnit("CurrencyUSD"), "percent_change", id="currency-rows"),
        pytest.param(None, "percent_change", id="rows-unread-view-of-several-units"),
    ],
)
def test_a_rolling_headlines_change_is_stated_in_the_unit_of_rows_read(
    held: HeldUnit | None, derivation: str
) -> None:
    """A headline on a rolling frame counts its basis from the latest, so it reads no
    values; where its rows are read for another reason their unit still decides the
    change, and only over unread rows does the view, here listing several units, leave
    the percent change asked for."""
    view = {
        "dimensions": [
            {"name": "financingProvider", "values": ["a"], "total_count": 1},
            _unit_dimension(["CurrencyUSD", "Percent"], plural=True),
        ],
        "coverage": ["2015", "2022"],
        "rolling": True,
    }
    request = ChartRequest(
        type="stat_card", select=_HEADLINE_SELECT, change={"derivation": "percent_change"}
    )
    key = json.dumps(_HEADLINE_SELECT, sort_keys=True)
    read = None if held is None else PlacementFacts(select=_HEADLINE_SELECT, units={key: held})

    decided = decide(
        request,
        view,
        ChartFacts(rolls=True),
        Placement(facts=read, read=held is not None),
        limits=LIMITS,
    )

    assert isinstance(decided, ChartIntent), decided
    assert decided.change is not None
    assert decided.change["derivation"] == derivation


_GUARD_SELECT = {
    "stat_var": "dcid:aid",
    "financingProvider": "donor/01",
    "financingRecipient": "country/KEN",
}


@pytest.mark.parametrize(
    "window",
    [
        None,
        {"start": "2023", "end": "2024"},
        {"start": "2023"},
        {"end": "2024"},
        latest_window(2),
        {"start": "2023", "end": {"anchor": "latest", "offset": 0}},
    ],
    ids=["none", "labels", "start-label", "end-label", "latest", "label-to-latest"],
)
@pytest.mark.parametrize("rolls", [False, True], ids=["fixed", "rolls"])
@pytest.mark.parametrize(
    "basis",
    [None, ["2023", "2024"], list(latest_window(2).values())],
    ids=["no-basis", "label-basis", "latest-basis"],
)
async def test_a_headline_given_its_rows_never_drops_its_change_unread(
    window: dict[str, Any] | None, rolls: bool, basis: list[Any] | None
) -> None:
    """A guard over every window shape, frame and basis: a stat card asked for a
    change on a frame whose rows hold both basis periods reads what its basis
    needs, so its change is never dropped as `unread`."""
    change: dict[str, Any] = {"derivation": "percent_change"}
    if basis is not None:
        change["basis"] = basis
    request = ChartRequest(type="stat_card", select=_GUARD_SELECT, window=window, change=change)

    decided, _ = await _decided_over(
        request, _aid_view(1, 1), _aid_rows([("donor/01", "country/KEN")]), rolls=rolls
    )

    assert isinstance(decided, ChartIntent), decided
    assert decided.change_dropped != "unread"


class _Reader:
    """A `RowReader` over held rows, counting the reads it runs."""

    def __init__(self, held: Any = None) -> None:
        self.held = held
        self.reads = 0

    async def rows(self, query: Any) -> Any:
        self.reads += 1
        return None if self.held is None else frame_rows._placement(self.held, query=query)

    async def kinds(self) -> Any:
        return None


async def test_the_driver_runs_two_reads_then_refuses(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A decision that keeps asking for reads gets two, then is refused
    `reads_exhausted` with the placement fault, logged at ERROR naming its frame."""

    def asks_again(*_: Any, **__: Any) -> Reads:
        return Reads(query=PlacementQuery(type="line_chart", select={}, view={}))

    monkeypatch.setattr(read_protocol, "decide", asks_again)
    reader = _Reader()

    with caplog.at_level(logging.ERROR, logger=read_protocol.__name__):
        decided, _ = await read_protocol.decide_with_reads(
            ChartRequest(type="line_chart", select={}),
            {},
            ChartFacts(rolls=False),
            Placement(),
            reader=reader,
            frame_ref={"spec_id": "spec_x"},
            limits=LIMITS,
        )

    assert isinstance(decided, ChartRefusal)
    assert (decided.rule, decided.refusal["code"]) == ("reads_exhausted", "chart_not_drawn")
    assert reader.reads == read_protocol.MOST_READS
    assert ["spec_x" in record.getMessage() for record in caplog.records] == [True]


_PROVIDERS = [f"donor/{n:02d}" for n in range(30)]
_PROVIDER_VIEW = {
    "dimensions": [
        {"name": "stat_var", "values": ["dcid:aid"], "total_count": 1},
        {"name": "financingProvider", "values": _PROVIDERS, "total_count": 30},
    ],
    "coverage": ["2023", "2024"],
    "series_count": 30,
}


def _held_providers() -> Any:
    frame = Frame.build(
        role_keys=["financingProvider", "financingProvider_party_kind"],
        rows=[
            {
                "stat_var": "dcid:aid",
                "financingProvider": provider,
                "financingProvider_party_kind": "party",
                "time_period": period,
                "value": float(n + 1),
                "unit": "USDollar",
            }
            for n, provider in enumerate(_PROVIDERS)
            for period in ("2023", "2024")
        ],
    )
    return frame_rows.FrameRows(frame=FrameColumns(frame), rank_positions=False)


@pytest.mark.parametrize("type_", ["line_chart", "bar_chart", "table"])
async def test_a_compare_and_its_studio_select_decide_the_same_card(type_: str) -> None:
    """On a frame of one plural dimension over every cap, Studio's request (the StatVar
    bound, the providers left open) and `/mcp`'s (the providers named as compare, no
    `show`) give the same cut, window, order and period."""
    ordered = type_ == "bar_chart"
    order = Order("descending") if ordered else None
    studio = ChartRequest(type=type_, select={"stat_var": "dcid:aid"}, order=order)
    mcp = ChartRequest(type=type_, compare="financingProvider", order=order)

    cards = []
    for request in (studio, mcp):
        decided, _ = await read_protocol.decide_with_reads(
            request,
            _PROVIDER_VIEW,
            ChartFacts(rolls=False),
            Placement(),
            reader=_Reader(_held_providers()),
            frame_ref={},
            limits=LIMITS,
        )
        assert isinstance(decided, ChartIntent), decided
        cards.append(decided)

    first, second = cards
    assert first.cut is not None
    assert (first.cut, first.window, first.order, first.period, first.select) == (
        second.cut,
        second.window,
        second.order,
        second.period,
        second.select,
    )


_FOUR_VIEW = {
    "dimensions": [
        {"name": "stat_var", "values": ["dcid:aid"], "total_count": 1},
        {"name": "financingProvider", "values": _PROVIDERS[:4], "total_count": 4},
    ],
    "coverage": ["2023", "2024"],
    "series_count": 4,
}
_TEN_VIEW = {
    "dimensions": [
        {"name": "stat_var", "values": ["dcid:aid"], "total_count": 1},
        {"name": "financingProvider", "values": _PROVIDERS[:10], "total_count": 10},
    ],
    "coverage": ["2023", "2024"],
    "series_count": 10,
}
_TEN_ALONE = {
    "dimensions": [{"name": "financingProvider", "values": _PROVIDERS[:10], "total_count": 10}],
    "coverage": ["2023", "2024"],
    "series_count": 10,
}


@pytest.mark.parametrize(
    ("request_", "view", "select", "outcome"),
    [
        pytest.param(
            ChartRequest(type="line_chart", compare="financingProvider", show=("donor/01",)),
            _TEN_VIEW,
            {"financingProvider": ["donor/01"]},
            "listed",
            id="show",
        ),
        pytest.param(
            ChartRequest(type="stat_card", compare="financingProvider"),
            _TEN_VIEW,
            None,
            "headline_unshown",
            id="headline-unshown",
        ),
        pytest.param(
            ChartRequest(type="line_chart", compare="financingProvider"),
            _FOUR_VIEW,
            {"financingProvider": _PROVIDERS[:4]},
            "every",
            id="fits-whole",
        ),
        pytest.param(
            ChartRequest(type="line_chart", compare="financingProvider"),
            _TEN_VIEW,
            {"stat_var": "dcid:aid"},
            "every",
            id="unbound-beside-the-stat-var",
        ),
        pytest.param(
            ChartRequest(type="line_chart", compare="financingProvider"),
            _TEN_ALONE,
            None,
            "compare_unbindable",
            id="nothing-to-bind",
        ),
    ],
)
def test_a_compare_binds_by_its_branch_and_says_why_its_members_are_drawn(
    request_: ChartRequest, view: dict[str, Any], select: Any, outcome: str
) -> None:
    """`decide` binds a compare and its `show` by `bound_select`'s branches, and the
    card says why it draws its members: as listed, every member, or refused. The
    frame's rows were read and gave nothing, so ten providers, past the lines a line
    chart draws, are written as asked."""
    decided = decide(request_, view, ChartFacts(rolls=False), Placement(read=True), limits=LIMITS)

    if select is None:
        assert isinstance(decided, ChartRefusal)
        assert decided.rule == outcome
    else:
        assert isinstance(decided, ChartIntent), decided
        assert (decided.select, decided.members) == (select, outcome)


@pytest.mark.parametrize(("rolls", "cuts"), [(False, True), (True, False)])
def test_a_show_over_the_cap_says_whether_leaving_it_out_cuts(rolls: bool, cuts: bool) -> None:
    """A `show` naming ten donors on a trend is refused; leaving it out would cut the
    providers to the largest on a frame that does not roll, and not on one that does."""
    request = ChartRequest(
        type="line_chart", compare="financingProvider", show=tuple(_PROVIDERS[:10])
    )

    decided = decide(request, _PROVIDER_VIEW, ChartFacts(rolls=rolls), Placement(), limits=LIMITS)

    assert isinstance(decided, ChartRefusal)
    assert (decided.rule, decided.cuts_without_show) == ("listed_over_cap", cuts)


def _derived_view(name: str) -> dict[str, Any]:
    """dfo-apis' view of a frame analysis-mcp derived from Kenya's aid by provider: its
    growth over a fixed or a rolling span, or its ranking at one year
    (`fixtures/cards/derived_frame_views.json`)."""
    views = Path(__file__).parents[2] / "fixtures" / "cards" / "derived_frame_views.json"
    return json.loads(views.read_text())[name]


def test_a_headline_beside_member_enrichment_columns_is_not_refused_for_its_shape() -> None:
    """dev's view of a ranked frame of 24 providers marks their party class and type
    plural. Those describe a provider and split no series, so a headline of one
    provider is not refused `select_shape` for leaving them unbound."""
    view = _derived_view("ranked_at_one_year")
    request = ChartRequest(
        type="stat_card", compare="financingProvider", show=("EuropeanUnionInstitutions",)
    )

    decided = decide(request, view, ChartFacts(rolls=False), Placement(), limits=LIMITS)

    assert not isinstance(decided, ChartRefusal), decided


@pytest.mark.parametrize(("derived", "cuts"), [(False, True), (True, False)])
def test_a_list_on_a_derived_frame_needing_kinds_offers_no_cut(derived: bool, cuts: bool) -> None:
    """Leaving out a list of providers, a role whose members need their kinds, cuts on
    a frame whose kinds are read; a derived frame's are not, so it offers none."""
    request = ChartRequest(
        type="line_chart", compare="financingProvider", show=tuple(_PROVIDERS[:10])
    )
    view = {
        **_PROVIDER_VIEW,
        "dimensions": [
            *_PROVIDER_VIEW["dimensions"][:1],
            {"name": "financingProvider", "values": _PROVIDERS, "total_count": 30},
        ],
    }

    decided = decide(
        request, view, ChartFacts(rolls=False, reads_kinds=not derived), Placement(), limits=LIMITS
    )

    assert isinstance(decided, ChartRefusal)
    assert decided.cuts_without_show is cuts


def test_a_dimension_listing_its_values_without_a_count_is_counted_by_them() -> None:
    """A view entry with no `total_count` counts the values it lists, so a compare of
    thirty listed providers is cut and a line of them is bounded past what it draws."""
    view = {"dimensions": [{"name": "financingProvider", "values": _PROVIDERS}]}

    assert cut_dimension_of(select={}, view=view, compare="financingProvider") == (
        "financingProvider",
        30,
    )
    assert series_bound(select={}, view=view) > LIMITS.line_chart_series


@pytest.mark.parametrize(
    ("column", "cuts"),
    [
        ("financingProvider_party_kind", True),
        ("financingProvider_type", True),
        ("financingProvider_party_class", False),
        ("financingProvider_party_whole", False),
    ],
)
def test_a_list_on_a_derived_frame_whose_rows_carry_kinds_offers_the_cut(
    column: str, cuts: bool
) -> None:
    """A derived frame's cut reads no kinds, but one whose view lists the providers'
    own kind or type column ranks by it, so leaving the list out may cut. A party's
    class or whole column ranks nothing, so it offers no cut."""
    request = ChartRequest(
        type="line_chart", compare="financingProvider", show=tuple(_PROVIDERS[:10])
    )
    view = {
        **_PROVIDER_VIEW,
        "dimensions": [
            *_PROVIDER_VIEW["dimensions"],
            {"name": column, "values": ["party"], "total_count": 1},
        ],
    }

    decided = decide(
        request, view, ChartFacts(rolls=False, reads_kinds=False), Placement(), limits=LIMITS
    )

    assert isinstance(decided, ChartRefusal)
    assert decided.cuts_without_show is cuts


class _RollsReader(_Reader):
    """`_Reader` that also answers whether the frame rolls, counting the answers."""

    def __init__(self, held: Any = None, *, rolls: bool = False) -> None:
        super().__init__(held)
        self.answer = rolls
        self.rolls_read = 0
        self.kinds_read = 0

    async def kinds(self) -> Any:
        self.kinds_read += 1
        return {}

    async def rolls(self) -> bool:
        self.rolls_read += 1
        return self.answer


async def test_a_decision_asking_whether_the_frame_rolls_again_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whether the frame rolls is read once. A decision that asks again after the
    answer is a fault: refused `reads_exhausted`, with one read run."""
    monkeypatch.setattr(read_protocol, "decide", lambda *_, **__: facts_.ReadsRolls())
    reader = _RollsReader()

    decided, _ = await read_protocol.decide_with_reads(
        ChartRequest(type="line_chart", select={}),
        {},
        ChartFacts(),
        Placement(),
        reader=reader,
        frame_ref={},
        limits=LIMITS,
    )

    assert isinstance(decided, ChartRefusal)
    assert decided.rule == "reads_exhausted"
    assert reader.rolls_read == 1


async def test_whether_the_frame_rolls_is_kept_through_the_reads_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decision asking whether the frame rolls, then for its rows, then for its
    members' kinds, reads whether it rolls once: each later read keeps the answer."""
    query = PlacementQuery(type="line_chart", select={}, view={})
    seen: list[Any] = []

    def asks(request: Any, view: Any, facts: Any, placement: Placement, **_: Any) -> Any:
        seen.append(placement.rolls)
        if placement.rolls is None:
            return facts_.ReadsRolls()
        if not placement.read:
            return Reads(query=query)
        if not placement.kinds_tried:
            return Reads(query=query, kinds=True)
        return ChartRefusal(refusal={"code": "x"}, rule="select_shape")

    monkeypatch.setattr(read_protocol, "decide", asks)
    reader = _RollsReader(rolls=True)

    decided, placement = await read_protocol.decide_with_reads(
        ChartRequest(type="line_chart", select={}),
        {},
        ChartFacts(),
        Placement(),
        reader=reader,
        frame_ref={},
        limits=LIMITS,
    )

    assert isinstance(decided, ChartRefusal), decided
    assert reader.rolls_read == 1
    assert seen == [None, True, True, True]
    assert placement.rolls is True


_GRID_VIEWS = [_PROVIDER_VIEW, _FOUR_VIEW, _TEN_VIEW, _TEN_ALONE]
_GRID_REQUESTS = [
    ChartRequest(type=type_, compare="financingProvider", show=show, window=window, change=change)
    for type_ in ("line_chart", "bar_chart", "table", "stat_card")
    for show in (None, ("donor/01",), tuple(_PROVIDERS[:10]))
    for window in (None, {"start": "2023", "end": "2024"}, latest_window(2))
    for change in ((None, {"derivation": "percent_change"}) if type_ == "stat_card" else (None,))
] + [
    ChartRequest(type=type_, select={"stat_var": "dcid:aid"}, window=window)
    for type_ in ("line_chart", "bar_chart", "table")
    for window in (None, latest_window(3))
]


@pytest.mark.parametrize("view", _GRID_VIEWS, ids=["thirty", "four", "ten", "ten-alone"])
@pytest.mark.parametrize("placement", [Placement(), Placement(read=True)], ids=["unread", "read"])
def test_a_decision_with_rolls_unread_asks_or_does_not_depend_on_them(
    view: dict[str, Any], placement: Placement
) -> None:
    """Over a grid of requests, a decision made before whether the frame rolls is read
    either asks for it or is the decision made under either answer, so no rule acts
    on an unread value."""
    for request in _GRID_REQUESTS:
        unread = decide(request, view, ChartFacts(), placement, limits=LIMITS)
        if isinstance(unread, facts_.ReadsRolls):
            continue
        rolling = decide(request, view, ChartFacts(rolls=True), placement, limits=LIMITS)
        fixed = decide(request, view, ChartFacts(rolls=False), placement, limits=LIMITS)
        assert unread == rolling == fixed, request


def _aid_rows(pairs: list[tuple[str, str]], *, periods: tuple[str, ...] = ("2023", "2024")) -> Any:
    """Held rows of aid from each provider to each recipient `pairs` names, at
    each of `periods`, the provider's value its number."""
    frame = Frame.build(
        role_keys=["financingProvider", "financingRecipient", "financingProvider_party_kind"],
        rows=[
            {
                "stat_var": "dcid:aid",
                "financingProvider": provider,
                "financingRecipient": recipient,
                "financingProvider_party_kind": "party",
                "time_period": period,
                "value": float(int(provider[-2:]) + 1),
                "unit": "USDollar",
            }
            for provider, recipient in pairs
            for period in periods
        ],
    )
    return frame_rows.FrameRows(frame=FrameColumns(frame), rank_positions=False)


def _aid_view(providers: int, recipients: int, **view: Any) -> dict[str, Any]:
    return {
        "dimensions": [
            {"name": "stat_var", "values": ["dcid:aid"], "plural": False, "total_count": 1},
            {"name": "financingProvider", "values": [], "plural": True, "total_count": providers},
            {
                "name": "financingRecipient",
                "values": [],
                "plural": recipients > 1,
                "total_count": recipients,
            },
        ],
        "coverage": ["2023", "2024"],
        **view,
    }


async def _decided_over(
    request: ChartRequest,
    view: dict[str, Any],
    held: Any,
    *,
    rolls: bool = False,
    derived: bool = False,
    limits: Any = LIMITS,
) -> tuple[Any, _Reader]:
    reader = _Reader(held)
    decided, _ = await read_protocol.decide_with_reads(
        request,
        view,
        ChartFacts(rolls=rolls, reads_kinds=not derived),
        Placement(),
        reader=reader,
        frame_ref={},
        limits=limits,
    )
    return decided, reader


_KENYA = {"financingRecipient": "country/KEN"}


async def test_a_select_over_the_estimate_but_within_the_limit_is_drawn_whole() -> None:
    """The view counts thirty providers, past the 24 bars a bar chart draws, but
    only fifteen give to Kenya: the rows count fifteen series, so the bar chart
    is drawn whole, uncut."""
    pairs = [(f"donor/{n:02d}", "country/KEN" if n < 15 else "country/ETH") for n in range(30)]
    request = ChartRequest(type="bar_chart", select=_KENYA)

    decided, reader = await _decided_over(request, _aid_view(30, 2), _aid_rows(pairs))

    assert isinstance(decided, ChartIntent), decided
    assert (decided.select, decided.cut, decided.members) == (_KENYA, None, "every")
    assert reader.reads == 1


async def test_the_caps_are_the_tables() -> None:
    """A table stating five lines a line chart draws cuts a line chart of thirty
    providers to the five largest."""
    limits = dataclasses.replace(LIMITS, line_chart_series=5)
    request = ChartRequest(type="line_chart", select={"stat_var": "dcid:aid"})

    decided, _ = await _decided_over(request, _PROVIDER_VIEW, _held_providers(), limits=limits)

    assert isinstance(decided, ChartIntent), decided
    assert decided.cut is not None
    assert decided.select["financingProvider"] == [f"donor/{n:02d}" for n in range(29, 24, -1)]


_TWELVE = [f"donor/{n:02d}" for n in range(12)]
_THREE_BY_TWELVE = [
    (provider, recipient)
    for provider in _TWELVE
    for recipient in ("country/KEN", "country/ETH", "country/GHA")
]


@pytest.mark.parametrize(
    ("providers", "compare", "count", "kept"),
    [
        (None, None, 36, None),
        (_TWELVE[:6], None, 18, "financingProvider"),
        (None, "financingProvider", 36, "financingProvider"),
    ],
    ids=["unbound", "providers-listed", "providers-compared"],
)
async def test_an_unranked_chart_over_two_dimensions_is_refused_with_their_counts(
    providers: list[str] | None, compare: str | None, count: int, kept: str | None
) -> None:
    """Three recipients by twelve providers on a line chart multiply past its
    eight lines, and no one ranking cuts both, so it is refused before the write
    `chart_over_limit`, with each dimension's count from the rows and the one
    kept as the series: the dimension the select lists, or the compare the
    caller names."""
    select: dict[str, Any] = {} if compare else {"stat_var": "dcid:aid"}
    if providers is not None:
        select["financingProvider"] = providers
    request = ChartRequest(type="line_chart", select=select, compare=compare)

    decided, _ = await _decided_over(request, _aid_view(12, 3), _aid_rows(_THREE_BY_TWELVE))

    assert isinstance(decided, ChartRefusal), decided
    assert (decided.rule, decided.refusal["code"]) == ("over_limit", "chart_over_limit")
    assert decided.refusal["fix"] == {
        "limit": "MAX_LINE_CHART_SERIES",
        "count": count,
        "cap": 8,
        "dimensions": {"financingRecipient": 3, "financingProvider": len(providers or _TWELVE)},
        "kept": kept,
    }


async def test_a_window_past_the_points_limit_is_refused_before_the_write() -> None:
    """A line chart of one series over a day frame of 600 days draws 600 points,
    past the 500 one series draws, so it is refused `chart_over_limit` before
    the write."""
    view = {
        "dimensions": [{"name": "stat_var", "values": ["dcid:aid"], "total_count": 1}],
        "period_grain": "day",
        "coverage": ["2022-01-01", "2023-08-23"],
    }
    request = ChartRequest(type="line_chart", select={"stat_var": "dcid:aid"})

    decided = decide(request, view, ChartFacts(rolls=False), Placement(), limits=LIMITS)

    assert isinstance(decided, ChartRefusal), decided
    assert (decided.rule, decided.refusal["code"]) == ("points_over_limit", "chart_over_limit")
    assert decided.refusal["fix"] == {"limit": "MAX_POINTS_PER_SERIES", "count": 600, "cap": 500}


async def test_a_moving_chart_counted_within_the_cap_is_drawn() -> None:
    """A line chart on a rolling frame whose view counts twelve providers has its
    rows counted: six give to Kenya, within its eight lines, so it is drawn
    uncut rather than refused for a pick that would not follow its period."""
    pairs = [(f"donor/{n:02d}", "country/KEN" if n < 6 else "country/ETH") for n in range(12)]
    request = ChartRequest(type="line_chart", select=_KENYA)

    decided, reader = await _decided_over(request, _aid_view(12, 2), _aid_rows(pairs), rolls=True)

    assert isinstance(decided, ChartIntent), decided
    assert (decided.select, decided.cut) == (_KENYA, None)
    assert reader.reads == 1


_FACETS = frozenset({"unit", "measurementMethod", "provenance"})


def _built(rows: list[dict[str, Any]], roles: list[str]) -> Any:
    frame = Frame.build(role_keys=roles, rows=rows)
    return frame_rows.FrameRows(frame=FrameColumns(frame), rank_positions=False)


def _dim(name: str, count: int, *, plural: bool | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "values": [],
        "plural": count > 1 if plural is None else plural,
        "total_count": count,
    }


def _continued() -> tuple[Any, dict[str, Any]]:
    """Six providers' aid to Kenya, observed to 2020 and estimated after, each
    estimate continuing its provider's series, so the view counts six series
    and marks the method `plural: false`, as dfo-apis describes a continuation."""
    rows = [
        {
            "stat_var": "dcid:aid",
            "financingProvider": f"donor/{number:02d}",
            "financingRecipient": "country/KEN",
            "time_period": str(year),
            "value": float(number + 1),
            "unit": "USDollar",
            "measurementMethod": "obs" if year <= 2020 else "est",
        }
        for number in range(6)
        for year in range(2018, 2023)
    ]
    view = {
        "dimensions": [
            _dim("stat_var", 1),
            _dim("financingProvider", 6),
            _dim("financingRecipient", 1),
            _dim("unit", 1),
            _dim("measurementMethod", 2, plural=False),
        ],
        "coverage": ["2018", "2022"],
        "series_count": 6,
    }
    return _built(rows, ["financingProvider", "financingRecipient"]), view


def _class(number: int, period: str, *, changes: int) -> str:
    """A provider's party class: official for an odd number, and for provider
    `changes`, private in 2023 and official from 2024."""
    if number == changes:
        return "official" if period == "2024" else "private"
    return "official" if number % 2 else "private"


def _monthly(*, enriched: bool = False, changes: int = 0) -> tuple[Any, dict[str, Any]]:
    """Thirty providers' aid to Kenya by month over 2023 and 2024; `enriched`,
    by year, with each provider's party class and kind, enrichment columns the
    view lists as dimensions, as dfo-apis serves an enriched frame's view.
    Provider `changes`, the smallest unless named, is classed private in 2023
    and official in 2024, so its rows hold two keys."""
    periods = (
        ["2023", "2024"]
        if enriched
        else [f"{year}-{month:02d}" for year in (2023, 2024) for month in range(1, 13)]
    )
    enrichment = ["financingProvider_party_class", "financingProvider_party_kind"]
    rows = [
        {
            "stat_var": "dcid:aid",
            "financingProvider": f"donor/{number:02d}",
            "financingRecipient": "country/KEN",
            "time_period": period,
            "value": float(number + 1),
            "unit": "USDollar",
            **(
                dict(
                    zip(enrichment, (_class(number, period, changes=changes), "party"), strict=True)
                )
                if enriched
                else {"financingProvider_party_kind": "party"}
            ),
        }
        for number in range(30)
        for period in periods
    ]
    listed = [_dim(enrichment[0], 2), _dim(enrichment[1], 1)] if enriched else []
    view = {
        "dimensions": [
            _dim("stat_var", 1),
            _dim("financingProvider", 30),
            *listed,
            _dim("financingRecipient", 1),
            _dim("unit", 1),
        ],
        "period_grain": "year" if enriched else "month",
        "coverage": [periods[0], periods[-1]],
        # dfo-apis counts the first provider's two classes as two series.
        "series_count": 31 if enriched else 30,
    }
    roles = ["financingProvider", *enrichment, "financingRecipient"]
    if not enriched:
        roles.remove(enrichment[0])
    return _built(rows, roles), view


def _days() -> tuple[Any, dict[str, Any]]:
    """One series of daily values over 2,100 days."""
    first = date(2018, 1, 1)
    rows = [
        {
            "stat_var": "dcid:aid",
            "financingProvider": "donor/00",
            "time_period": (first + timedelta(days=day)).isoformat(),
            "value": 1.0,
            "unit": "USDollar",
        }
        for day in range(2_100)
    ]
    view = {
        "dimensions": [_dim("stat_var", 1), _dim("financingProvider", 1)],
        "period_grain": "day",
        "coverage": [first.isoformat(), (first + timedelta(days=2_099)).isoformat()],
        "series_count": 1,
    }
    return _built(rows, ["financingProvider"]), view


def _days_with_invalid_days() -> tuple[Any, dict[str, Any]]:
    """Six donors' daily values over the 400 calendar days from 2023-01-01,
    and on 2023-02-29, 2023-02-30 and 2023-02-31, days the calendar lacks
    that the frame holds, so dfo-apis counts 403 periods (`count_periods`)."""
    first = date(2023, 1, 1)
    days = [(first + timedelta(days=day)).isoformat() for day in range(400)]
    rows = [
        {
            "stat_var": "dcid:aid",
            "financingProvider": f"donor/{number:02d}",
            "time_period": period,
            "value": float(number + 1),
            "unit": "USDollar",
        }
        for number in range(6)
        for period in [*days, "2023-02-29", "2023-02-30", "2023-02-31"]
    ]
    view = {
        "dimensions": [_dim("stat_var", 1), _dim("financingProvider", 6)],
        "period_grain": "day",
        "coverage": [days[0], days[-1]],
        "series_count": 6,
    }
    return _built(rows, ["financingProvider"]), view


_SIX_DONORS = [f"donor/{number:02d}" for number in range(6)]


@pytest.mark.parametrize(
    "request_",
    [
        ChartRequest(
            type="table", select={"stat_var": "dcid:aid", "financingProvider": _SIX_DONORS[:5]}
        ),
        ChartRequest(
            type="table", select={"stat_var": "dcid:aid", "financingProvider": _SIX_DONORS}
        ),
        ChartRequest(type="table", compare="financingProvider", show=_SIX_DONORS),
    ],
    ids=["select-lists-five", "select-lists-six", "show-names-six"],
)
async def test_a_day_table_refused_for_its_rows_states_a_cap_that_passes(
    request_: ChartRequest,
) -> None:
    """A table of donors over a day frame's 400 calendar days and the three
    days the calendar lacks that it holds draws 403 periods of each, so four
    donors fit 2,000 rows. The view counts 400 days, at which five fit, so a
    list of five or six, in the select or in `show`, is checked against the
    cap only once the rows are read, and is refused stating four. The table
    rewritten with the four donors that cap allows is written."""
    held, view = _days_with_invalid_days()

    refused, _ = await _decided_over(request_, view, held)

    assert isinstance(refused, ChartRefusal), refused
    cap = refused.refusal["fix"]["cap"]
    assert cap == 4
    if request_.show is not None:
        rewritten = dataclasses.replace(request_, show=list(request_.show)[:cap])
    else:
        listed = request_.select["financingProvider"][:cap]
        rewritten = dataclasses.replace(
            request_, select={**request_.select, "financingProvider": listed}
        )
    decided, _ = await _decided_over(rewritten, view, held)
    assert isinstance(decided, ChartIntent), decided
    assert decided.cut is None


def _seven_hundred_days() -> tuple[Any, dict[str, Any]]:
    """Three donors' daily values over the 700 calendar days from 2022-01-01,
    and on 2022-02-29, 2022-02-30, 2022-02-31 and 2022-04-31, days the
    calendar lacks that the frame holds."""
    first = date(2022, 1, 1)
    days = [(first + timedelta(days=day)).isoformat() for day in range(700)]
    rows = [
        {
            "stat_var": "dcid:aid",
            "financingProvider": f"donor/{number:02d}",
            "time_period": period,
            "value": float(number + 1),
            "unit": "USDollar",
        }
        for number in range(3)
        for period in [*days, "2022-02-29", "2022-02-30", "2022-02-31", "2022-04-31"]
    ]
    view = {
        "dimensions": [_dim("stat_var", 1), _dim("financingProvider", 3)],
        "period_grain": "day",
        "coverage": [days[0], days[-1]],
        "series_count": 3,
    }
    return _built(rows, ["financingProvider"]), view


class _CountingReader(_Reader):
    """A `_Reader` that also answers whether the frame rolls, counting those reads."""

    def __init__(self, held: Any) -> None:
        super().__init__(held)
        self.rolls_reads = 0

    async def rolls(self) -> bool:
        self.rolls_reads += 1
        return False

    @property
    def refusals(self) -> tuple[type[Exception], ...]:
        return ()


_DAY_ONE = "2022-01-01"


@pytest.mark.parametrize(
    ("request_", "outcome", "reads"),
    [
        pytest.param(
            ChartRequest(type="line_chart", window={"start": _DAY_ONE, "end": "2023-05-13"}),
            ("points_over_limit", 502),
            (1, None),
            id="498-calendar-days-and-four-held-read-and-counted",
        ),
        pytest.param(
            ChartRequest(type="line_chart", window={"start": _DAY_ONE, "end": "2023-08-23"}),
            ("points_over_limit", 600),
            (0, None),
            id="600-calendar-days-refused-unread-at-least",
        ),
        pytest.param(
            ChartRequest(type="line_chart", window={"start": _DAY_ONE, "end": "2022-01-30"}),
            ("written", None),
            (0, None),
            id="30-days-within-every-limit-unread",
        ),
        pytest.param(
            ChartRequest(type="line_chart", window=latest_window(1)),
            ("written", None),
            (0, 0),
            id="latest-day-unread",
        ),
    ],
)
async def test_a_day_chart_reads_its_rows_only_when_held_days_could_pass_a_limit(
    request_: ChartRequest, outcome: tuple[str, int | None], reads: tuple[int, int | None]
) -> None:
    """On a frame holding four days the calendar lacks, a window's periods are
    read from its rows only when the most it can count, every such day held,
    passes 500 while the view's calendar count does not. 498 calendar days
    count 502 once read and are refused. 600 calendar days are past 500
    whatever the frame holds, so they are refused unread, stating at least
    600. Thirty days cannot reach a limit, and a window counted from the
    latest never reads for held days, nor whether the frame rolls."""
    held, view = _seven_hundred_days()
    request_ = dataclasses.replace(request_, select={"stat_var": "dcid:aid"})
    reader = _CountingReader(held)

    decided, _ = await read_protocol.decide_with_reads(
        request_,
        view,
        ChartFacts(rolls=None, reads_kinds=True),
        Placement(),
        reader=reader,
        frame_ref={},
        limits=LIMITS,
    )

    kind, count = outcome
    if kind == "written":
        assert isinstance(decided, ChartIntent), decided
    else:
        assert isinstance(decided, ChartRefusal), decided
        assert (decided.rule, decided.refusal["fix"]["count"]) == (kind, count)
        unread = reads[0] == 0
        assert ("at least" in decided.refusal["message"]) is unread
    rows, rolls = reads
    assert reader.reads == rows
    if rolls is not None:
        assert reader.rolls_reads == rolls


def _deflated() -> tuple[Any, dict[str, Any]]:
    """Thirty donors' aid in 2023, in constant 2024 dollars deflated on the
    donor's basis, a unit cell dfo-apis keys `USD/constant/2024/donor`."""
    unit = {"currency": "USD", "prices": "constant", "base_year": 2024, "deflation_basis": "donor"}
    rows = [
        {
            "stat_var": "dcid:aid",
            "donor": f"donor/{number:02d}",
            "time_period": "2023",
            "value": float(number + 1),
            "unit": unit,
        }
        for number in range(30)
    ]
    view = {
        "dimensions": [_dim("stat_var", 1), _dim("donor", 30), _dim("unit", 1)],
        "period_grain": "year",
        "coverage": ["2023", "2023"],
        "series_count": 30,
    }
    return _built(rows, ["donor"]), view


def _derived_monthly() -> tuple[Any, dict[str, Any]]:
    """Twenty donors' aid by month over 2015 to 2024 on a derived frame
    that keeps every series in each period (`selects_per_period` false)."""
    rows = [
        {
            "stat_var": "dcid:aid",
            "donor": f"donor/{number:02d}",
            "time_period": f"{year}-{month:02d}",
            "value": float(number + 1),
        }
        for number in range(20)
        for year in range(2015, 2025)
        for month in range(1, 13)
    ]
    view = {
        "dimensions": [_dim("stat_var", 1), _dim("donor", 20)],
        "period_grain": "month",
        "coverage": ["2015-01", "2024-12"],
        "series_count": 20,
        "selects_per_period": False,
    }
    return _built(rows, ["donor"]), view


def _top_five_each_year() -> tuple[Any, dict[str, Any]]:
    """A derived frame keeping the five largest of thirty donors in each of
    100 years (`selects_per_period`), a different five each year."""
    rows = [
        {
            "stat_var": "dcid:aid",
            "donor": f"donor/{(year * 5 + rank) % 30:02d}",
            "time_period": str(1925 + year),
            "value": float(5 - rank),
        }
        for year in range(100)
        for rank in range(5)
    ]
    view = {
        "dimensions": [_dim("stat_var", 1), _dim("donor", 30)],
        "period_grain": "year",
        "coverage": ["1925", "2024"],
        "series_count": 30,
        "selects_per_period": True,
    }
    return _built(rows, ["donor"]), view


def _regions() -> tuple[Any, dict[str, Any]]:
    """Thirty donors' aid over 2020 to 2024, each donor in one of five regions,
    a column the view lists that each donor determines."""
    rows = [
        {
            "stat_var": "dcid:aid",
            "donor": f"donor/{number:02d}",
            "region": f"region/{number % 5}",
            "time_period": str(year),
            "value": float(number + 1),
        }
        for number in range(30)
        for year in range(2020, 2025)
    ]
    view = {
        "dimensions": [_dim("stat_var", 1), _dim("donor", 30), _dim("region", 5)],
        "period_grain": "year",
        "coverage": ["2020", "2024"],
        "series_count": 30,
    }
    return _built(rows, ["donor", "region"]), view


def _reporting_organisations() -> tuple[Any, dict[str, Any]]:
    """Thirty recipients over 2023 and 2024, the reporting organisation one in
    2023 and another in 2024 on every row, a column the view lists no
    dimension for, as dfo-analysis-engine writes it on an analysis output."""
    rows = [
        {
            "stat_var": "dcid:aid",
            "recipient": f"country/C{number:02d}",
            "time_period": period,
            "value": float(number + 1),
            "reporting_organisation": organisation,
        }
        for number in range(30)
        for period, organisation in (("2023", "org/North"), ("2024", "org/South"))
    ]
    view = {
        "dimensions": [_dim("stat_var", 1), _dim("recipient", 30)],
        "period_grain": "year",
        "coverage": ["2023", "2024"],
        "series_count": 30,
    }
    return _built(rows, ["recipient"]), view


def _paired(*, view_order: tuple[str, str]) -> tuple[Any, dict[str, Any]]:
    """Thirty series keyed by two columns paired one to one, `aaa` before
    `zzz` in the frame, the view listing them in `view_order`."""
    rows = [
        {
            "stat_var": "dcid:aid",
            "aaa": f"a/{number:02d}",
            "zzz": f"z/{number:02d}",
            "time_period": period,
            "value": float(number + 1),
        }
        for number in range(30)
        for period in ("2023", "2024")
    ]
    view = {
        "dimensions": [
            {**_dim("stat_var", 1), "values": ["dcid:aid"]},
            *(_dim(name, 30) for name in view_order),
        ],
        "period_grain": "year",
        "coverage": ["2023", "2024"],
        "series_count": 30,
    }
    return _built(rows, ["aaa", "zzz"]), view


def _top_ten_each_month() -> tuple[Any, dict[str, Any]]:
    """A derived frame keeping ten recipients in each of 240 months
    (`selects_per_period`), the same ten every month."""
    months = [f"{year}-{month:02d}" for year in range(2005, 2025) for month in range(1, 13)]
    rows = [
        {
            "stat_var": "dcid:aid",
            "recipient": f"country/C{number:02d}",
            "time_period": period,
            "value": float(number + 1),
        }
        for number in range(10)
        for period in months
    ]
    view = {
        "dimensions": [_dim("stat_var", 1), _dim("recipient", 10)],
        "period_grain": "month",
        "coverage": [months[0], months[-1]],
        "series_count": 10,
        "selects_per_period": True,
    }
    return _built(rows, ["recipient"]), view


def _pairs() -> tuple[Any, dict[str, Any]]:
    return _aid_rows(_THREE_BY_TWELVE), {**_aid_view(12, 3), "series_count": 36}


def _two_selections(*, first: int, first_ends: str) -> tuple[Any, dict[str, Any]]:
    """A derived frame keeping a selection in each of 120 months
    (`selects_per_period`) for two StatVars: `first` donors of `dcid:aid`
    through `first_ends`, and sixteen others of `dcid:loans` through
    2023-12."""
    months = [f"{year}-{month:02d}" for year in range(2014, 2024) for month in range(1, 13)]
    rows = [
        {
            "stat_var": stat_var,
            "donor": f"donor/{number:02d}",
            "time_period": period,
            "value": float(number + 1),
        }
        for stat_var, numbers, last in (
            ("dcid:aid", range(first), first_ends),
            ("dcid:loans", range(first, first + 16), months[-1]),
        )
        for number in numbers
        for period in months
        if period <= last
    ]
    view = {
        "dimensions": [_dim("stat_var", 2), _dim("donor", first + 16)],
        "period_grain": "month",
        "coverage": [months[0], months[-1]],
        "series_count": first + 16,
        "selects_per_period": True,
    }
    return _built(rows, ["donor"]), view


def _ten_recipients_monthly() -> tuple[Any, dict[str, Any]]:
    """Ten recipients' monthly values over the 300 months of 2000 to 2024."""
    months = [f"{year}-{month:02d}" for year in range(2000, 2025) for month in range(1, 13)]
    rows = [
        {
            "stat_var": "dcid:aid",
            "recipient": f"country/C{number:02d}",
            "time_period": period,
            "value": float(100 - number),
        }
        for number in range(10)
        for period in months
    ]
    view = {
        "dimensions": [_dim("stat_var", 1), _dim("recipient", 10)],
        "period_grain": "month",
        "coverage": [months[0], months[-1]],
        "series_count": 10,
    }
    return _built(rows, ["recipient"]), view


_GRID_FRAMES = {
    "continued": _continued,
    "monthly": _monthly,
    "enriched": functools.partial(_monthly, enriched=True),
    "enriched-largest-changes": functools.partial(_monthly, enriched=True, changes=29),
    "days": _days,
    "pairs": _pairs,
    "deflated": _deflated,
    "derived-monthly": _derived_monthly,
    "top-five-each-year": _top_five_each_year,
    "regions": _regions,
    "reporting-organisations": _reporting_organisations,
    "paired": functools.partial(_paired, view_order=("aaa", "zzz")),
    "paired-view-reversed": functools.partial(_paired, view_order=("zzz", "aaa")),
    "top-ten-each-month": _top_ten_each_month,
    "two-selections": functools.partial(_two_selections, first=20, first_ends="2023-12"),
    "first-selection-ends-early": functools.partial(
        _two_selections, first=24, first_ends="2021-12"
    ),
    "ten-recipients-monthly": _ten_recipients_monthly,
    "seven-hundred-days": _seven_hundred_days,
}


def _cells(held: Any, name: str) -> list[Any]:
    """The distinct cells of `name` among `held`'s rows, as a select spells them."""
    frame = held.frame
    return list(dict.fromkeys(frame.texts(name).cells))


def _grid(held: Any, view: dict[str, Any]) -> list[dict[str, Any]]:
    """Every select that leaves each dimension of `view` unbound, binds it to
    one value, or lists every value its rows hold."""
    options = []
    for dim in view["dimensions"]:
        cells = _cells(held, dim["name"])
        options.append([None, cells[0], *([cells] if len(cells) > 1 else [])])
    names = [dim["name"] for dim in view["dimensions"]]
    return [
        {name: value for name, value in zip(names, choice, strict=True) if value is not None}
        for choice in itertools.product(*options)
    ]


def _resolved(held: Any, select: dict[str, Any], view: dict[str, Any]) -> int:
    """The series `select` resolves to as dfo-apis resolves them, written out
    from its rule: one for each distinct key, over every row matching the
    select, of every dimension the view lists, a facet only when the select
    binds it, by each row's own cell."""
    frame = held.frame
    keys = [
        dim["name"]
        for dim in view["dimensions"]
        if dim["name"] not in _FACETS or dim["name"] in select
    ]
    columns = {name: frame.texts(name) for name in {*keys, *select}}
    cells = {
        name: [text.cells[code] for code in text.codes.to_pylist()]
        for name, text in columns.items()
    }
    matching = [
        row
        for row in range(frame.num_rows)
        if all(
            cells[name][row] in value if isinstance(value, list) else cells[name][row] == value
            for name, value in select.items()
        )
    ]
    return len({tuple(cells[name][row] for name in keys) for row in matching})


@pytest.mark.parametrize("frame", list(_GRID_FRAMES))
def test_the_bound_is_never_below_the_series_dfo_apis_resolves(frame: str) -> None:
    """Over every select of a grid on each frame, a continued series and an
    enrichment column among them, the rows count the series dfo-apis resolves,
    and the read-skip bound (`series_bound`) is never below them: listing both
    methods of a continued series keys each method's rows apart."""
    held, view = _GRID_FRAMES[frame]()
    for select in _grid(held, view):
        resolved = _resolved(held, select, view)
        assert count_series(held.frame, select=select, view=view).series == resolved, select
        assert series_bound(select=select, view=view) >= resolved, select


def test_a_column_its_members_determine_multiplies_no_series() -> None:
    """Each of five providers holds one party class, two classes between them,
    so the class keys no more series than the providers do, and the series
    multiply over the providers alone."""
    held, view = _monthly(enriched=True)
    select = {"financingProvider": [f"donor/{number:02d}" for number in range(1, 6)]}

    count = count_series(held.frame, select=select, view=view)

    assert count.series == 5
    assert count.multiplying == {"financingProvider": 5}


def test_a_cut_ranks_its_members_without_a_column_they_determine() -> None:
    """Thirty donors, each in one of five regions, are cut to the 24 largest:
    the region each donor determines is left out of the ranking's key, as it is
    left out of the dimensions the series multiply over, so the rows rank."""
    held, view = _regions()

    cut = frame_rows.plan_cut(
        held,
        type_="bar_chart",
        select={"stat_var": "dcid:aid"},
        dimension="donor",
        view=view,
        kinds=None,
        limits=LIMITS,
        periods=None,
    )

    assert isinstance(cut, frame_rows.Narrowed)
    assert cut.cut is not None
    assert cut.select["donor"] == [f"donor/{number:02d}" for number in range(29, 5, -1)]


@pytest.mark.parametrize(
    ("classes", "dimension"),
    [(None, ("financingProvider", 30)), (["official", "private"], None)],
    ids=["class-unbound", "class-listed"],
)
def test_an_enrichment_column_multiplies_only_when_listed(
    classes: list[str] | None, dimension: tuple[str, int] | None
) -> None:
    """On the view, a provider's party class is determined by the provider, so
    left unbound it multiplies nothing and the providers are the one dimension
    a cut lists; listed, it multiplies them, and no one dimension is cut."""
    _, view = _monthly(enriched=True)
    select: dict[str, Any] = {"stat_var": "dcid:aid"}
    if classes is not None:
        select["financingProvider_party_class"] = classes

    assert cut_dimension_of(select=select, view=view) == dimension


_GRID_WINDOWS: dict[str, list[dict[str, Any] | None]] = {
    "continued": [None],
    "monthly": [None, {"start": "2015-01", "end": "2024-12"}],
    "enriched": [None],
    "enriched-largest-changes": [None],
    "days": [None],
    "pairs": [None],
    "deflated": [None],
    "derived-monthly": [None, {"start": "1990-01", "end": "2024-12"}],
    "top-five-each-year": [None],
    "regions": [None],
    "reporting-organisations": [None],
    "paired": [None],
    "paired-view-reversed": [None],
    "top-ten-each-month": [None],
    "two-selections": [None],
    "first-selection-ends-early": [None],
    "ten-recipients-monthly": [None],
    "seven-hundred-days": [None],
}


@pytest.mark.parametrize("frame", list(_GRID_FRAMES))
async def test_every_chart_decided_after_a_count_is_within_the_limits(frame: str) -> None:
    """Over every select of a grid on each frame, for each chart type, every
    card `decide` writes, recounted with the select and window it writes, is
    within the limits, and every refusal of several multiplying dimensions
    names them (`fix.dimensions`). A table on a frame keeping a selection in
    each period is recounted by the points it keeps (`kept_points`)."""
    held, view = _GRID_FRAMES[frame]()
    for select, type_, window in itertools.product(
        _grid(held, view), ("line_chart", "bar_chart", "table"), _GRID_WINDOWS[frame]
    ):
        request = ChartRequest(type=type_, select=select, window=window)
        decided, _ = await _decided_over(request, view, held)
        if isinstance(decided, ChartRefusal):
            if decided.rule == "over_limit":
                assert decided.refusal["fix"]["dimensions"], (select, type_)
            continue
        assert isinstance(decided, ChartIntent), decided
        series = count_series(held.frame, select=decided.select, view=view).series
        periods = window_periods(decided.window, view)
        rows = series * periods if type_ == "table" and periods is not None else None
        if type_ == "table" and view.get("selects_per_period"):
            kept = kept_points(
                held.frame, select=decided.select, view=view, window=decided.window or {}
            )
            rows = None if kept is None else sum(kept.values())
        counted = SeriesCount(series=series, rows=rows)
        assert over_limits(type_, counted, LIMITS) is None, (select, type_, window, counted)
        assert periods is None or periods <= LIMITS.points_per_series, (select, type_)


_KEN_MONTHS = {"start": "2015-01", "end": "2024-12"}


@pytest.mark.parametrize(
    ("frame", "request_", "outcome"),
    [
        pytest.param(
            "monthly",
            ChartRequest(type="table", select={"stat_var": "dcid:aid"}, window=_KEN_MONTHS),
            ("cut", 16),
            id="table-window-wider-than-coverage",
        ),
        pytest.param(
            "continued",
            ChartRequest(
                type="line_chart",
                select={"stat_var": "dcid:aid", "measurementMethod": ["obs", "est"]},
            ),
            ("over_limit", 12),
            id="both-methods-of-a-continued-series",
        ),
        pytest.param(
            "days",
            ChartRequest(type="table", select={"stat_var": "dcid:aid"}),
            ("points_over_limit", 2_100),
            id="one-series-day-table-over-points-and-rows",
        ),
        pytest.param(
            "enriched",
            ChartRequest(type="bar_chart", select={"stat_var": "dcid:aid"}),
            ("cut", 24),
            id="enrichment-column-multiplies-nothing",
        ),
        pytest.param(
            "enriched-largest-changes",
            ChartRequest(type="bar_chart", select={"stat_var": "dcid:aid"}),
            ("cut", 23),
            id="largest-member-changes-class",
        ),
        pytest.param(
            "enriched",
            ChartRequest(
                type="bar_chart",
                select={
                    "stat_var": "dcid:aid",
                    "financingProvider_party_class": ["official", "private"],
                },
            ),
            ("over_limit", 31),
            id="enrichment-column-listed",
        ),
        pytest.param(
            "deflated",
            ChartRequest(
                type="bar_chart", select={"stat_var": "dcid:aid", "unit": "USD/constant/2024"}
            ),
            ("cut", 24),
            id="unit-key-naming-no-deflation-basis",
        ),
        pytest.param(
            "deflated",
            ChartRequest(type="bar_chart", select={"stat_var": "dcid:aid", "unit": "EUR/current"}),
            ("matches_no_row", None),
            id="unit-key-the-frame-holds-no-row-of",
        ),
        pytest.param(
            "derived-monthly",
            ChartRequest(
                type="table",
                select={"stat_var": "dcid:aid"},
                window={"start": "1990-01", "end": "2024-12"},
            ),
            ("cut", 4),
            id="derived-table-over-many-months",
        ),
        pytest.param(
            "top-five-each-year",
            ChartRequest(
                type="table",
                select={
                    "stat_var": "dcid:aid",
                    "donor": [f"donor/{number:02d}" for number in range(24)],
                },
            ),
            ("written", 24),
            id="table-on-a-frame-selecting-per-period",
        ),
        pytest.param(
            "regions",
            ChartRequest(type="bar_chart", select={"stat_var": "dcid:aid"}),
            ("cut", 24),
            id="column-each-member-determines",
        ),
        pytest.param(
            "reporting-organisations",
            ChartRequest(type="line_chart", select={"stat_var": "dcid:aid"}),
            ("cut", 8),
            id="column-the-view-lists-no-dimension-for",
        ),
        pytest.param(
            "paired",
            ChartRequest(type="line_chart", select={}, compare="zzz"),
            ("cut", 8),
            id="compare-on-the-later-of-a-one-to-one-pair",
        ),
        pytest.param(
            "paired-view-reversed",
            ChartRequest(type="line_chart", select={"stat_var": "dcid:aid"}),
            ("cut", 8),
            id="view-lists-a-one-to-one-pair-against-frame-order",
        ),
        pytest.param(
            "top-ten-each-month",
            ChartRequest(type="table", select={"stat_var": "dcid:aid"}),
            ("cut", 8),
            id="table-keeping-points-past-the-rows",
        ),
        pytest.param(
            "two-selections",
            ChartRequest(type="table", select={"stat_var": "dcid:aid"}, window=latest_window(12)),
            ("written", None),
            id="table-of-latest-periods-keeping-points-in-them",
        ),
        pytest.param(
            "first-selection-ends-early",
            ChartRequest(
                type="table",
                select={"stat_var": "dcid:aid"},
                window={
                    "start": {"anchor": "latest", "offset": -99},
                    "end": {"anchor": "latest", "offset": 0},
                },
            ),
            ("over_limit", 2_400),
            id="relative-window-anchored-at-the-selection",
        ),
        pytest.param(
            "ten-recipients-monthly",
            ChartRequest(
                type="table",
                select={"stat_var": "dcid:aid"},
                window={"start": "2000-01", "end": {"anchor": "latest", "offset": 0}},
            ),
            ("moving_over_cap", None),
            id="label-start-to-latest-end-counted",
        ),
        pytest.param(
            "ten-recipients-monthly",
            ChartRequest(
                type="table",
                select={"stat_var": "dcid:aid"},
                window={"start": {"anchor": "latest", "offset": -179}, "end": "2024-12"},
            ),
            ("written", None),
            id="latest-start-to-label-end-counted",
        ),
        pytest.param(
            "seven-hundred-days",
            ChartRequest(
                type="line_chart",
                select={"stat_var": "dcid:aid"},
                window={"start": "2022-01-01", "end": {"anchor": "latest", "offset": 0}},
            ),
            ("points_over_limit", 704),
            id="day-label-start-to-latest-end-counted",
        ),
        pytest.param(
            "seven-hundred-days",
            ChartRequest(
                type="line_chart", select={"stat_var": "dcid:aid"}, window=latest_window(600)
            ),
            ("written", None),
            id="latest-days-past-offset-zero-left-to-dfo-apis",
        ),
    ],
)
async def test_a_chart_is_cut_or_refused_by_the_limit_dfo_apis_names(
    frame: str, request_: ChartRequest, outcome: tuple[str, int | None]
) -> None:
    """A table whose window is wider than its frame's coverage is cut to the
    providers that fit 2,000 rows over the window's 120 months, sixteen. Both
    methods of a continued series key twelve series, so a line chart of them
    is counted and refused. A one-series table over 2,100 days is past both
    the 500 points and the 2,000 rows, and is refused for the points, as
    dfo-apis checks them first. A bar chart over thirty providers, each with
    its party class, is cut on the providers, the class they determine
    multiplying nothing; when the largest provider changes class it holds two
    series, so the cut keeps the 23 providers that resolve to 24; a select
    listing the class multiplies the providers by it and is refused.

    A unit key naming no deflation basis binds the frame's one basis, as
    dfo-apis binds it, so the thirty donors are counted and cut to 24; a unit
    key binding no cell matches no row, and is refused before the write. On a
    derived frame keeping every series in each period, a table over 420 months
    counts its rows and is cut to the four donors that fit 2,000 rows. On a
    frame keeping five donors in each year, dfo-apis counts a table's rows by
    the points kept, so a table listing 24 donors over 100 years is held by
    the series limit alone and written as listed. A bar chart of thirty donors,
    each in one of five regions, which the view counts as two plural
    dimensions, is cut on the donors, the one dimension its rows show
    multiplying the series. A column the view lists no dimension for, varying
    by period, keys no series, so thirty recipients are cut to eight lines. Two
    columns paired one to one are cut on whichever the compare, or the view's
    order, names first. A table on a frame keeping ten recipients in each of
    240 months keeps 2,400 points, past the 2,000 rows, so it is cut to the
    eight that keep 1,920. A window from a label to the latest month, or from
    a month counted from the latest to a label, is resolved at the selected
    series' newest month and counted: 300 months of ten recipients is 3,000
    rows, refused with the six that fit, since a window that moves is never
    cut, and 180 months is 1,800 rows, written. A day window from a label to
    the latest day counts its 700 calendar days and the four days the
    calendar lacks that the frame holds, 704 points, and is refused. dfo-apis
    moves a day by offset 0 only, so a window of the latest 600 days is
    written as asked and left to dfo-apis to refuse. A table of the latest twelve months of a selection
    of twenty donors keeps 240 points of those months and is written as
    asked. A window counted from the latest is anchored at the newest month
    the selected donors hold, 2021-12, two years before the frame's last, so
    the last 100 months keep 2,400 points, and the table, whose window moves
    with the data and so is never cut, is refused for its rows."""
    held, view = _GRID_FRAMES[frame]()

    decided, _ = await _decided_over(
        request_,
        view,
        held,
        derived=frame
        in {
            "derived-monthly",
            "top-five-each-year",
            "top-ten-each-month",
            "two-selections",
            "first-selection-ends-early",
        },
    )

    kind, count = outcome
    if kind == "written":
        assert isinstance(decided, ChartIntent), decided
        assert (decided.select, decided.cut) == (request_.select, None)
        return
    if kind == "cut":
        assert isinstance(decided, ChartIntent), decided
        assert decided.cut is not None
        assert len(decided.cut.members) == count
        return
    assert isinstance(decided, ChartRefusal), decided
    assert decided.rule == kind
    assert decided.refusal["fix"].get("count") == count


_TEN_NAMED = [f"country/C{number:02d}" for number in range(10)]
_WINDOW_240 = {"start": "2005-01", "end": "2024-12"}
_AID = {"stat_var": "dcid:aid"}


@pytest.mark.parametrize(
    ("request_", "outcome"),
    [
        pytest.param(
            ChartRequest(
                type="table", select={**_AID, "recipient": _TEN_NAMED}, window=_WINDOW_240
            ),
            ("listed_over_cap", None),
            id="table-select-listing-ten",
        ),
        pytest.param(
            ChartRequest(
                type="table", compare="recipient", show=tuple(_TEN_NAMED), window=_WINDOW_240
            ),
            ("listed_over_cap", None),
            id="compare-and-show-ten",
        ),
        pytest.param(
            ChartRequest(
                type="line_chart", select={**_AID, "recipient": _TEN_NAMED}, window=_WINDOW_240
            ),
            ("listed_over_cap", None),
            id="line-chart-listing-ten",
        ),
        pytest.param(
            ChartRequest(type="table", select=_AID, window=_WINDOW_240),
            ("cut", 8),
            id="open-dimension-is-cut",
        ),
    ],
)
async def test_a_chart_naming_its_members_past_a_limit_is_refused_and_an_open_one_cut(
    request_: ChartRequest, outcome: tuple[str, int | None]
) -> None:
    """Ten recipients over 240 months keep 2,400 rows, past a table's 2,000 and a line
    chart's eight lines. A caller who names the ten is refused, whichever form names
    them; one who leaves the recipients open has them cut to eight."""
    held, view = _ten_recipients_monthly()

    decided, _ = await _decided_over(request_, view, held)

    kind, count = outcome
    if kind == "cut":
        assert isinstance(decided, ChartIntent), decided
        assert decided.cut is not None
        assert len(decided.cut.members) == count
        return
    assert isinstance(decided, ChartRefusal), decided
    assert decided.rule == kind


# dfo-apis' count vectors: frames, chart requests over them and what dfo-apis counted
# and answered for each, copied from dfo-apis (`copied_from` in the file).
_VECTORS = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "chart_count_vectors.json").read_text()
)
_VECTOR_FRAMES = {one["name"]: one for one in _VECTORS["frames"]}
# The chart limits dfo-apis counted the vectors against.
_VECTOR_LIMITS = ChartLimits.from_mapping(_VECTORS["limits"])

# The cell a null role cell is built with, then set to null: `Frame.build` refuses
# a null role cell, which a stored frame can hold.
_NULL_ROLE = "__null__"


def _vector_frame(vector: dict[str, Any]) -> Any:
    """The vector frame's rows as Studio reads them, a null role cell kept null."""
    rows = [
        {name: cell for name, cell in zip(vector["columns"], row, strict=True) if name != "status"}
        for row in vector["rows"]
    ]
    nulled = {role for row in rows for role in vector["role_keys"] if row.get(role) is None}
    built = Frame.build(
        role_keys=vector["role_keys"],
        rows=[
            {
                name: _NULL_ROLE if name in nulled and cell is None else cell
                for name, cell in row.items()
            }
            for row in rows
        ],
    )
    table = built.table
    for name in nulled:
        index = table.schema.get_field_index(name)
        cells = table.column(index)
        held = pc.if_else(pc.equal(cells, _NULL_ROLE), pa.nulls(len(cells), cells.type), cells)
        table = table.set_column(index, table.schema.field(index), held)
    frame = Frame.from_table(columns=built.columns, table=table)
    return frame_rows.FrameRows(frame=FrameColumns(frame), rank_positions=False)


@pytest.mark.parametrize("vector", _VECTORS["requests"], ids=lambda vector: vector["case"])
async def test_the_harness_counts_every_dfo_apis_vector(vector: dict[str, Any]) -> None:
    """Each of dfo-apis' count vectors, decided by Studio on the vector's frame:
    the series the select resolves to, the periods its window spans and a table's
    rows equal dfo-apis' counts wherever dfo-apis binds the select, and the outcome
    matches its answer. A select
    dfo-apis accepts is written as asked. One it refuses for a chart limit is
    refused before the write for that limit at that cap, or cut to fit it. One it
    refuses for its binding, such as a value or window that holds no row, is
    written as asked, and the platform's refusal reaches the caller. On a frame
    whose view states `selects_per_period` a table's rows are the points the
    selection kept."""
    frame = _VECTOR_FRAMES[vector["frame"]]
    view, held = frame["view"], _vector_frame(frame)
    request = ChartRequest(type=vector["type"], select=vector["select"], window=vector["window"])
    query = PlacementQuery(
        type=request.type,
        select=request.select,
        view=view,
        limits=_VECTOR_LIMITS,
        table_periods=chart_intent._table_periods(request, view),
        kept_window=chart_intent._kept_window(request, view),
        recount=chart_intent._recount_window(request, view),
    )
    count = frame_rows._placement(held, query=query).count_at(request.select)
    assert count is not None
    decided, _ = await _decided_over(request, view, held, limits=_VECTOR_LIMITS)

    outcome = vector["outcome"]
    if outcome.get("error") != "binding_invalid":
        assert (count.series, count.rows) == (vector["series"], vector["rows"])
    # A window the rows count again (`_recount_window`) states its periods on
    # the count; one with an end counted from the latest needs its anchor.
    observed = [str(cell) for cell in held.frame.periods().cells if cell is not None]
    periods = count.periods
    if periods is None:
        periods = window_periods(request.window, view, observed=observed)
    assert periods == vector["periods"]
    if outcome["accepted"] or outcome["limit"] is None:
        assert isinstance(decided, ChartIntent)
        assert (decided.select, decided.cut) == (request.select, None)
    elif isinstance(decided, ChartIntent):
        assert decided.cut is not None
        cut = count_series(held.frame, select=decided.select, view=view).series
        drawn = cut * vector["periods"] if outcome["limit"] == "MAX_TABLE_ROWS" else cut
        assert drawn <= outcome["cap"]
    else:
        assert isinstance(decided, ChartRefusal)
        fix = decided.refusal["fix"]
        if "limit" in fix:
            assert (fix["limit"], fix["cap"]) == (outcome["limit"], outcome["cap"])
        else:
            # A select the rows rank no members of is refused for the series
            # the chart draws, which a table's rows limit gives over its periods.
            assert decided.refusal["code"] == HarnessCode.SHOW_OVER_CAP
            if outcome["limit"] == "MAX_TABLE_ROWS":
                assert fix["cap"] == chart_draws(
                    type_=request.type, periods=vector["periods"], limits=_VECTOR_LIMITS
                )
            else:
                assert outcome["limit"] in {"MAX_LINE_CHART_SERIES", "MAX_SERIES_PER_COMPONENT"}
                assert fix["cap"] == outcome["cap"]


# ----------------------------------------------------------------------------
# Revises: `revised_request` over a stored intent and an `Edit`


def _stored_of(type_: str, decided: ChartIntent) -> dict[str, Any]:
    """The intent the platform stores for the card `decided`, each member it leaves
    out absent, as `harness.public_mcp.tools.chart.revise.intent_of` writes it."""
    stored: dict[str, Any] = {"type": type_, "select": decided.select}
    for key in ("window", "order", "change"):
        if (value := getattr(decided, key)) is not None:
            stored[key] = value
    return stored


def _order_of(stored: dict[str, Any]) -> Order | None:
    order = stored.get("order")
    return None if order is None else Order(order["direction"], order.get("period"))


@pytest.mark.parametrize("frame", list(_GRID_FRAMES))
async def test_a_revise_restating_what_it_wrote_writes_it_again(frame: str) -> None:
    """Over every select of the grid, each chart type, each window and each order a
    create can ask for, a revise restating the written window, order or select writes
    the same select, window and order: a revise loses no field it keeps (a direction,
    an order's period) and invents none (a window, a period on an order that had
    none). A restated cut is a listed select by design, so the cut itself is not
    compared."""
    held, view = _GRID_FRAMES[frame]()
    orders = (None, Order("descending"), Order("ascending"))
    for select, type_, window, order in itertools.product(
        _grid(held, view), ("line_chart", "bar_chart", "table"), _GRID_WINDOWS[frame], orders
    ):
        created = ChartRequest(type=type_, select=select, window=window, order=order)
        decided, _ = await _decided_over(created, view, held)
        if not isinstance(decided, ChartIntent):
            continue
        stored = _stored_of(type_, decided)
        edits = (
            Edit(window=stored.get("window", CLEARED)),
            Edit(order=_order_of(stored) or CLEARED),
            Edit(select=decided.select),
        )
        for edit in edits:
            request = revised_request(stored, edit, view)
            assert request is not None, edit
            revised, _ = await _decided_over(request, view, held)
            assert isinstance(revised, ChartIntent), (select, type_, window, order, edit, revised)
            case = (select, type_, window, order, edit)
            assert same_select(revised.select, decided.select), case
            assert (revised.window, revised.order) == (decided.window, decided.order), case


_STORED_LINE = {
    "type": "line_chart",
    "frame_ref": {"spec_id": "spec_a", "content_version": "v1"},
    "select": {"financingProvider": _PROVIDERS[:3]},
    "window": {"start": "2023", "end": "2024"},
    "order": {"by": "value", "direction": "descending", "period": "2023"},
    "title": "Aid",
}


async def test_the_stored_line_the_revise_tests_read_is_one_decide_writes() -> None:
    """`_STORED_LINE`, the stored intent the revise tests below read, is the card a
    create of three listed providers over 2023 to 2024, ordered at 2023, writes."""
    request = ChartRequest(
        type="line_chart",
        compare="financingProvider",
        show=tuple(_PROVIDERS[:3]),
        window=_STORED_LINE["window"],
        order=_PERIOD_2023,
    )

    decided, _ = await _decided_over(request, _PROVIDER_VIEW, _held_providers())

    assert isinstance(decided, ChartIntent), decided
    stored = {**_STORED_LINE}
    assert _stored_of("line_chart", decided) == {
        key: stored[key] for key in ("type", "select", "window", "order")
    }


@pytest.mark.parametrize(
    "edit",
    [Edit(), Edit(type="line_chart")],
    ids=["title-only", "restated-type"],
)
def test_an_edit_naming_nothing_the_chart_draws_gives_no_request(edit: Edit) -> None:
    """A revise of the title alone, and one restating the stored type, name nothing
    the chart draws, so no request is decided and no frame is read."""
    assert revised_request(_STORED_LINE, edit, _PROVIDER_VIEW) is None


_PERIOD_2023 = Order("descending", "2023")
_OTHER_SELECT = {"financingProvider": [_PROVIDERS[0], _PROVIDERS[5]]}


@pytest.mark.parametrize(
    ("stored", "edit", "asked", "written"),
    [
        pytest.param(
            _STORED_LINE,
            Edit(window=_STORED_LINE["window"]),
            _PERIOD_2023,
            {"by": "value", "direction": "descending", "period": "2023"},
            id="unchanged-kept",
        ),
        pytest.param(
            _STORED_LINE,
            Edit(select=_OTHER_SELECT),
            Order("descending"),
            {"by": "value", "direction": "descending"},
            id="select-changed",
        ),
        pytest.param(
            _STORED_LINE,
            Edit(window={"start": "2024", "end": "2024"}),
            Order("descending"),
            {"by": "value", "direction": "descending"},
            id="window-changed",
        ),
        pytest.param(
            _STORED_LINE,
            Edit(
                new_frame=True,
                select=_STORED_LINE["select"],
                window=_STORED_LINE["window"],
                order=_PERIOD_2023,
            ),
            Order("descending"),
            {"by": "value", "direction": "descending"},
            id="new-frame-restating-select-and-window",
        ),
        pytest.param(
            _STORED_LINE,
            Edit(
                type="table",
                select=_STORED_LINE["select"],
                window=_STORED_LINE["window"],
                order=_PERIOD_2023,
            ),
            _PERIOD_2023,
            {"by": "value", "direction": "descending", "period": "2023"},
            id="new-type-restating-select-and-window",
        ),
        pytest.param(
            _STORED_LINE,
            Edit(type="table", select=_STORED_LINE["select"], order=_PERIOD_2023),
            Order("descending"),
            {"by": "value", "direction": "descending"},
            id="new-type-with-another-window",
        ),
        pytest.param(
            {**_STORED_LINE, "type": "bar_chart", "window": {"start": "2024", "end": "2024"}},
            Edit(order=Order("descending", "2024")),
            Order("descending", "2024"),
            {"by": "value", "direction": "descending"},
            id="bar-never",
        ),
        pytest.param(
            _STORED_LINE,
            Edit(select=_OTHER_SELECT, order=Order("ascending", "2024")),
            Order("ascending", "2024"),
            {"by": "value", "direction": "ascending", "period": "2024"},
            id="own-period-stands",
        ),
        pytest.param(
            _STORED_LINE,
            Edit(select=_OTHER_SELECT, order=_PERIOD_2023),
            Order("descending"),
            {"by": "value", "direction": "descending"},
            id="named-period-equal-to-stored-drops",
        ),
        pytest.param(
            {**_STORED_LINE, "window": {}},
            Edit(window=CLEARED),
            _PERIOD_2023,
            {"by": "value", "direction": "descending", "period": "2023"},
            id="end-less-stored-window-is-none",
        ),
    ],
)
async def test_a_stored_orders_period_is_kept_only_beside_the_select_window_and_frame_it_ranked(
    stored: dict[str, Any], edit: Edit, asked: Order, written: dict[str, str]
) -> None:
    """The order's period is the stored one only beside the select, window and frame it
    ranked; a period the edit names afresh stands, and one equal to the stored period
    counts as stored. A bar chart writes no period whatever it is asked."""
    request = revised_request(stored, edit, _PROVIDER_VIEW)

    assert request is not None
    assert request.order == asked
    decided, _ = await _decided_over(request, _PROVIDER_VIEW, _held_providers())
    assert isinstance(decided, ChartIntent), decided
    assert decided.order == written


def test_a_compare_with_no_show_drops_the_stored_period() -> None:
    """A compare named with no show leaves its dimension to be cut or listed afresh, so
    the stored order's period, ranked over the stored members, drops."""
    request = revised_request(_STORED_LINE, Edit(compare="financingProvider"), _PROVIDER_VIEW)

    assert request is not None
    assert (request.select, request.compare, request.show) == ({}, "financingProvider", None)
    assert request.order == Order("descending")


_RANKED_DONORS = [f"donor/{n:02d}" for n in range(30)]


def _ranked_years(*, late: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Thirty donors over 2015 to 2023, the last donors largest to 2022 and the first
    largest in 2023, and `late`, when given, a donor holding values to 2020 alone."""
    rows = [
        {
            "stat_var": "dcid:aid",
            "donor": donor,
            "time_period": str(year),
            "value": float(100 - n if year == 2023 else n + 1),
        }
        for n, donor in enumerate(_RANKED_DONORS)
        for year in range(2015, 2024)
    ]
    if late is not None:
        rows += [
            {"stat_var": "dcid:aid", "donor": late, "time_period": str(year), "value": 1.0}
            for year in range(2015, 2021)
        ]
    donors = [*_RANKED_DONORS, *([late] if late else [])]
    view = {
        "dimensions": [
            {"name": "stat_var", "values": ["dcid:aid"], "plural": False, "total_count": 1},
            {"name": "donor", "values": donors, "plural": True, "total_count": len(donors)},
        ],
        "period_grain": "year",
        "coverage": ["2015", "2023"],
        "series_count": len(donors),
    }
    return _built(rows, ["donor"]), view


async def test_a_window_revise_keeps_the_members_ranked_in_the_old_window() -> None:
    """Thirty donors on a line chart are cut to the eight largest at 2023. A revise of
    the window to end in 2022 keeps those eight; the same revise naming the compare
    with no show ranks them afresh at 2022, eight others."""
    held, view = _ranked_years()
    created, _ = await _decided_over(
        ChartRequest(type="line_chart", select={"stat_var": "dcid:aid"}), view, held
    )
    assert isinstance(created, ChartIntent), created
    assert created.cut is not None and created.cut.period == "2023"
    stored = _stored_of("line_chart", created)
    window = {"start": "2015", "end": "2022"}

    kept = revised_request(stored, Edit(window=window), view)
    reranked = revised_request(stored, Edit(window=window, compare="donor"), view)

    assert kept is not None and reranked is not None
    kept_card, _ = await _decided_over(kept, view, held)
    reranked_card, _ = await _decided_over(reranked, view, held)
    assert isinstance(kept_card, ChartIntent) and isinstance(reranked_card, ChartIntent)
    assert same_select(kept_card.select, created.select)
    assert sorted(reranked_card.select["donor"]) == _RANKED_DONORS[22:]
    assert kept_card.window == reranked_card.window == window


@pytest.mark.parametrize("late", [False, True], ids=["each-holds-the-pin", "one-ends-early"])
async def test_a_pinned_bar_keeps_its_pin_on_a_members_revise(late: bool) -> None:
    """A ranked bar of five listed donors is pinned at its drawn period, 2023. A revise
    naming other members keeps the pin; a member holding no value at the pin is
    written, its bar empty there."""
    held, view = _ranked_years(late="donor/late" if late else None)
    created, _ = await _decided_over(
        ChartRequest(
            type="bar_chart",
            select={"donor": _RANKED_DONORS[:5]},
            order=Order("descending"),
        ),
        view,
        held,
    )
    assert isinstance(created, ChartIntent), created
    assert created.window == {"start": "2023", "end": "2023"}
    show = (*_RANKED_DONORS[5:9], "donor/late" if late else _RANKED_DONORS[9])

    request = revised_request(
        _stored_of("bar_chart", created), Edit(compare="donor", show=show), view
    )

    assert request is not None
    decided, _ = await _decided_over(request, view, held)
    assert isinstance(decided, ChartIntent), decided
    assert decided.window == created.window
    assert sorted(decided.select["donor"]) == sorted(show)


@pytest.mark.parametrize(
    ("type_", "select", "order", "written"),
    [
        pytest.param(
            "line_chart",
            {"financingProvider": _PROVIDERS[:3]},
            Order("ascending", "2023"),
            {"by": "value", "direction": "ascending", "period": "2023"},
            id="line-keeps-the-period",
        ),
        pytest.param(
            "table",
            {"financingProvider": _PROVIDERS[:3]},
            Order("descending", "2023"),
            {"by": "value", "direction": "descending", "period": "2023"},
            id="table-keeps-the-period",
        ),
        pytest.param(
            "table",
            {"financingProvider": _PROVIDERS[:3]},
            Order("ascending"),
            {"by": "value", "direction": "ascending"},
            id="table-without-a-period",
        ),
        pytest.param(
            "bar_chart",
            {"financingProvider": _PROVIDERS[:3]},
            Order("ascending", "2023"),
            {"by": "value", "direction": "ascending"},
            id="bar-drops-the-period",
        ),
        pytest.param(
            "stat_card",
            {"financingProvider": _PROVIDERS[0]},
            Order("descending", "2023"),
            None,
            id="stat-card-writes-none",
        ),
        pytest.param(
            "line_chart",
            {"stat_var": "dcid:aid"},
            Order("ascending", "2023"),
            {"by": "value", "direction": "ascending", "period": "2024"},
            id="cut-as-asked-at-the-cut",
        ),
        pytest.param(
            "line_chart",
            {"stat_var": "dcid:aid"},
            None,
            {"by": "value", "direction": "descending", "period": "2024"},
            id="cut-unasked-descending-at-the-cut",
        ),
        pytest.param(
            "line_chart", {"financingProvider": _PROVIDERS[:3]}, None, None, id="none-asked"
        ),
        pytest.param(
            "line_chart",
            {"financingProvider": _PROVIDERS[:3]},
            facts_.UNORDERED,
            None,
            id="no-order-asked-for",
        ),
    ],
)
async def test_the_order_a_request_states_is_the_order_a_card_writes(
    type_: str, select: dict[str, Any], order: Order | None, written: dict[str, str] | None
) -> None:
    """A line chart or table writes the order it is asked for, period included; a bar
    chart drops the period, which its window pins; a stat card writes none; a cut
    writes the direction it is asked for, else descending, at the period it ranked at."""
    request = ChartRequest(type=type_, select=select, order=order)

    decided, _ = await _decided_over(request, _PROVIDER_VIEW, _held_providers())

    assert isinstance(decided, ChartIntent), decided
    assert decided.order == written


async def test_a_show_restating_a_cuts_members_keeps_its_select_and_period() -> None:
    """A line chart comparing thirty providers is cut to the eight largest at 2024 and
    written with the StatVar bound beside them. A revise whose show names the same eight
    keeps every other key of the stored select, so it selects what is stored and keeps
    the order's period; a show naming others drops it."""
    held = _held_providers()
    created, _ = await _decided_over(
        ChartRequest(type="line_chart", compare="financingProvider"), _PROVIDER_VIEW, held
    )
    assert isinstance(created, ChartIntent), created
    stored = _stored_of("line_chart", created)
    members = tuple(created.select["financingProvider"])
    assert set(stored["select"]) == {"stat_var", "financingProvider"}

    same = revised_request(stored, Edit(compare="financingProvider", show=members), _PROVIDER_VIEW)
    other = revised_request(
        stored, Edit(compare="financingProvider", show=members[:3]), _PROVIDER_VIEW
    )

    assert same is not None and other is not None
    revised, _ = await _decided_over(same, _PROVIDER_VIEW, held)
    assert isinstance(revised, ChartIntent), revised
    assert same_select(revised.select, stored["select"])
    assert revised.order == stored["order"] == _LARGEST_FIRST_2024
    assert other.order == Order("descending")
    assert other.select == {"stat_var": "dcid:aid", "financingProvider": list(members[:3])}


# dev's views of the two growth frames the parity test charts, every row of each
# covering one span: `fixed` (2019/2022) and `rolling` (2021/2024), whose span moves.
_FIXED_SPAN = "growth_over_a_fixed_span"
_ROLLING_SPAN = "growth_over_a_rolling_span"
_SPAN_AID = "dcid:Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"
_THREE_DONORS = {
    "stat_var": _SPAN_AID,
    "financingProvider": ["country/FRA", "country/GBR", "country/USA"],
}
_FRANCE = {"stat_var": _SPAN_AID, "financingProvider": "country/FRA"}
_PERCENT = {"derivation": "percent_change"}
_SPAN_ROWS = {
    "line": (_FIXED_SPAN, ChartRequest(type="line_chart", select=_THREE_DONORS)),
    "one-series-bar": (_FIXED_SPAN, ChartRequest(type="bar_chart", select=_FRANCE)),
    "latest-four": (
        _FIXED_SPAN,
        ChartRequest(type="bar_chart", select=_THREE_DONORS, window=latest_window(4)),
    ),
    "latest-four-rolling": (
        _ROLLING_SPAN,
        ChartRequest(type="bar_chart", select=_THREE_DONORS, window=latest_window(4)),
    ),
    "latest-one": (
        _FIXED_SPAN,
        ChartRequest(type="bar_chart", select=_THREE_DONORS, window=latest_window(1)),
    ),
    "one-series-bar-inside-labels": (
        _FIXED_SPAN,
        ChartRequest(type="bar_chart", select=_FRANCE, window={"start": "2021", "end": "2022"}),
    ),
    "ends-before-latest": (
        _FIXED_SPAN,
        ChartRequest(
            type="bar_chart",
            select=_THREE_DONORS,
            window={
                "start": {"anchor": "latest", "offset": -3},
                "end": {"anchor": "latest", "offset": -1},
            },
        ),
    ),
    "covering-labels": (
        _FIXED_SPAN,
        ChartRequest(
            type="bar_chart", select=_THREE_DONORS, window={"start": "2015", "end": "2024"}
        ),
    ),
    "the-span": (
        _FIXED_SPAN,
        ChartRequest(
            type="bar_chart",
            select=_THREE_DONORS,
            window={"start": "2019/2022", "end": "2019/2022"},
        ),
    ),
    "inside-labels": (
        _FIXED_SPAN,
        ChartRequest(
            type="bar_chart", select=_THREE_DONORS, window={"start": "2021", "end": "2022"}
        ),
    ),
    "start-only": (
        _FIXED_SPAN,
        ChartRequest(type="bar_chart", select=_THREE_DONORS, window={"start": "2020"}),
    ),
    "rolling-headline": (
        _ROLLING_SPAN,
        ChartRequest(type="stat_card", select=_FRANCE, change=_PERCENT),
    ),
    "relative-basis": (
        _FIXED_SPAN,
        ChartRequest(
            type="stat_card",
            select=_FRANCE,
            change={
                **_PERCENT,
                "basis": [{"anchor": "latest", "offset": -1}, {"anchor": "latest"}],
            },
        ),
    ),
    "table-ranked-at-a-year": (
        _FIXED_SPAN,
        ChartRequest(type="table", select=_THREE_DONORS, order=Order("descending", "2022")),
    ),
}


@pytest.mark.parametrize(
    ("row", "refused", "written"),
    [
        pytest.param("line", "type", None, id="line"),
        pytest.param("one-series-bar", "type", None, id="one-series-bar"),
        pytest.param(
            "one-series-bar-inside-labels", "type", None, id="one-series-bar-inside-labels"
        ),
        pytest.param("ends-before-latest", "window", None, id="ends-before-latest"),
        pytest.param("inside-labels", "window", None, id="inside-labels"),
        pytest.param("start-only", "window", None, id="start-only"),
        pytest.param("latest-four", None, ("2019 to 2022", "one_span", None), id="latest-four"),
        pytest.param("latest-four-rolling", None, (None, "one_span", None), id="latest-rolling"),
        pytest.param("covering-labels", None, ("2019 to 2022", "one_span", None), id="covering"),
        pytest.param("the-span", None, ("2019 to 2022", None, None), id="the-span"),
        pytest.param("latest-one", None, ("2019 to 2022", None, None), id="latest-one"),
        pytest.param("rolling-headline", None, (None, None, "one_period"), id="rolling-headline"),
        pytest.param(
            "relative-basis", None, ("2019 to 2022", None, "one_period"), id="relative-basis"
        ),
    ],
)
def test_a_frame_of_one_span_draws_that_span_or_refuses_before_the_write(
    row: str, refused: str | None, written: tuple[str | None, str | None, str | None] | None
) -> None:
    """Every row of a growth frame covers one span, which dfo-apis binds as the frame's
    one period. A line chart, and a bar chart of one series, cannot draw it and are
    refused naming the type, which offers other types than the one refused. A window holding the whole span is written as none, and
    marked dropped when it named other periods; the card states the span, except on a
    frame that rolls, whose span moves. A window holding only part of it, or none, is
    refused naming the window. A headline's change is dropped, whatever basis it
    states and whether the frame rolls."""
    key, request = _SPAN_ROWS[row]
    rolls = key == _ROLLING_SPAN

    decided = decide(
        request, _derived_view(key), ChartFacts(rolls=rolls), Placement(), limits=LIMITS
    )

    if refused is not None:
        assert isinstance(decided, ChartRefusal), decided
        assert decided.rule == "one_span"
        assert decided.refusal["code"] == HarnessCode.FRAME_HOLDS_ONE_SPAN
        assert decided.refusal["fix"]["argument"] == refused
        if refused == "type":
            assert request.type not in decided.refusal["fix"]["types"]
        return
    assert isinstance(decided, ChartIntent), decided
    assert written is not None
    assert decided.window is None
    assert (decided.period, decided.window_dropped, decided.change_dropped) == written
    assert decided.change is None


def test_an_order_on_a_frame_of_one_span_states_no_period() -> None:
    """A table ranked at 2022 on a frame of the one period 2019/2022 is ranked at the
    span, the one period dfo-apis ranks at there, so its order states none."""
    key, request = _SPAN_ROWS["table-ranked-at-a-year"]

    decided = decide(
        request, _derived_view(key), ChartFacts(rolls=False), Placement(), limits=LIMITS
    )

    assert isinstance(decided, ChartIntent), decided
    assert decided.order == {"by": "value", "direction": "descending"}


@pytest.mark.parametrize(
    ("view", "types"),
    [
        pytest.param(_FIXED_SPAN, ["bar_chart", "table", "stat_card"], id="compares-providers"),
        pytest.param(None, ["table", "stat_card"], id="one-series"),
    ],
)
def test_a_line_on_a_frame_of_one_span_is_offered_a_bar_only_with_members_to_compare(
    view: str | None, types: list[str]
) -> None:
    """dfo-apis offers a bar chart for a frame of one span only when it has members to
    compare, so the refusal of a line chart offers one only when the view holds a
    dimension of several members that is no facet."""
    held = (
        _derived_view(view)
        if view is not None
        else {
            "dimensions": [{"name": "stat_var", "values": [_SPAN_AID], "plural": False}],
            "coverage": ["2019/2022", "2019/2022"],
        }
    )

    decided = decide(
        ChartRequest(type="line_chart", select={"stat_var": _SPAN_AID}),
        held,
        ChartFacts(rolls=False),
        Placement(),
        limits=LIMITS,
    )

    assert isinstance(decided, ChartRefusal), decided
    assert decided.refusal["fix"]["types"] == types


async def test_a_bar_listing_no_dimension_on_a_frame_of_one_span_is_refused_once_it_counts_one() -> (
    None
):
    """A bar chart binding Kenya and listing no provider could draw one bar for each of
    three providers, so the view's bound leaves it open; its rows hold one provider
    giving to Kenya, which dfo-apis draws as one bar of its one period and refuses. The
    rows are read for the count, and the chart is refused before the write."""
    span = ("2019/2022",)
    pairs = [("donor/00", "country/KEN"), ("donor/01", "country/ETH"), ("donor/02", "country/ETH")]
    view = _aid_view(3, 2, coverage=["2019/2022", "2019/2022"])
    request = ChartRequest(type="bar_chart", select=_KENYA)

    decided, reader = await _decided_over(request, view, _aid_rows(pairs, periods=span))

    assert isinstance(decided, ChartRefusal), decided
    assert decided.refusal["fix"]["argument"] == "type"
    assert reader.reads == 1


# The patch a revise writes: `revise_patch` of a decided intent over the stored one


_STORED_HEADLINE = {
    "type": "stat_card",
    "title": "Aid",
    "select": {"financingProvider": ["country/FRA"]},
    "window": {"start": "2020", "end": "2023"},
    "change": {"derivation": "percent_change", "basis": ["2020", "2023"]},
}
_WINDOWLESS_HEADLINE = {**_STORED_HEADLINE, "window": None}
_WINDOWLESS_RELATIVE_HEADLINE = {
    **_WINDOWLESS_HEADLINE,
    "change": {
        "derivation": "percent_change",
        "basis": [{"anchor": "latest", "offset": -1}, {"anchor": "latest", "offset": 0}],
    },
}
_BY_LABEL = {**_STORED_LINE, "order": {"by": "label", "direction": "ascending"}}


@pytest.mark.parametrize(
    ("stored", "intent", "kwargs", "patch"),
    [
        pytest.param(
            _BY_LABEL,
            {**_BY_LABEL, "select": _OTHER_SELECT, "order": None},
            {},
            {"select": _OTHER_SELECT},
            id="unstated-order-stays",
        ),
        pytest.param(
            _BY_LABEL,
            {**_BY_LABEL, "order": None},
            {"order_named": True},
            {"order": None},
            id="named-order-clears-it",
        ),
        pytest.param(
            _STORED_HEADLINE,
            {**_STORED_HEADLINE, "title": "Aid from France", "change": None},
            {"asked_change": _STORED_HEADLINE["change"], "change_dropped": "unread"},
            {"title": "Aid from France"},
            id="unread-change-over-the-stored-card-stays",
        ),
        pytest.param(
            _STORED_HEADLINE,
            {**_STORED_HEADLINE, "title": "Aid from France", "change": None},
            {"asked_change": {"derivation": "percent_change"}, "change_dropped": "unread"},
            {"title": "Aid from France"},
            id="unread-derived-change-over-the-stored-card-stays",
        ),
        pytest.param(
            _STORED_HEADLINE,
            {**_STORED_HEADLINE, "title": "Aid from France", "change": None},
            {"asked_change": {"derivation": "difference"}, "change_dropped": "unread"},
            {
                "title": "Aid from France",
                "change": {"derivation": "difference", "basis": ["2020", "2023"]},
            },
            id="unread-change-on-a-share-stays-as-a-difference",
        ),
        pytest.param(
            _STORED_HEADLINE,
            {
                **_STORED_HEADLINE,
                "select": {"financingProvider": ["country/DEU"]},
                "change": None,
            },
            {"asked_change": _STORED_HEADLINE["change"], "change_dropped": "unread"},
            {"select": {"financingProvider": ["country/DEU"]}},
            id="unread-change-over-other-members-stays",
        ),
        pytest.param(
            _STORED_HEADLINE,
            {**_STORED_HEADLINE, "window": {"start": "2021", "end": "2023"}, "change": None},
            {"asked_change": {"derivation": "percent_change"}, "change_dropped": "unread"},
            {"window": {"start": "2021", "end": "2023"}, "change": None},
            id="unread-change-over-a-new-window-drops",
        ),
        pytest.param(
            _STORED_HEADLINE,
            {**_STORED_HEADLINE, "change": None},
            {
                "asked_change": {"derivation": "percent_change", "basis": ["2021", "2023"]},
                "change_dropped": "unread",
            },
            {"change": None},
            id="unread-fresh-basis-drops",
        ),
        pytest.param(
            _STORED_HEADLINE,
            {**_STORED_HEADLINE, "change": None},
            {"asked_change": _STORED_HEADLINE["change"], "change_dropped": "not_held"},
            {"change": None},
            id="change-not-held-drops",
        ),
        pytest.param(
            _STORED_HEADLINE,
            {**_STORED_HEADLINE, "change": None},
            {
                "asked_change": _STORED_HEADLINE["change"],
                "change_dropped": "unread",
                "periods_moved": True,
            },
            {"change": None},
            id="unread-change-over-moved-periods-drops",
        ),
        pytest.param(
            {**_BY_LABEL, "order": {**_BY_LABEL["order"], "period": "2019"}},
            {**_BY_LABEL, "order": None},
            {"periods_moved": True},
            {"order": _BY_LABEL["order"]},
            id="unstated-order-over-moved-periods-loses-its-period",
        ),
    ],
)
def test_a_revise_patch_keeps_what_the_revise_could_not_state_or_read(
    stored: dict[str, Any], intent: dict[str, Any], kwargs: dict[str, Any], patch: dict[str, Any]
) -> None:
    """A revise patches each field its decided intent changes, null for one it drops,
    except two it keeps as stored: an order an `Order` cannot state when the revise
    names no order, and a change dropped only because the rows went unread over the
    stored window and basis, whatever members the revise draws, which the platform
    checked when it was written, unless the frame's periods moved. The kept change takes
    the derivation asked for, a difference on a series in a ratio unit."""
    written = {key: value for key, value in intent.items() if value is not None}
    options = {"order_named": False, "asked_change": None, "change_dropped": None, **kwargs}

    assert revise_patch(written, stored, **options) == patch


@pytest.mark.parametrize(
    ("window", "periods_moved", "change"),
    [
        pytest.param(None, False, _STORED_HEADLINE["change"], id="cleared-window-keeps-basis"),
        pytest.param(None, True, {"derivation": "percent_change"}, id="moved-periods-drop-basis"),
        pytest.param(
            _STORED_HEADLINE["window"],
            True,
            {"derivation": "percent_change"},
            id="moved-periods-under-the-same-window-drop-basis",
        ),
    ],
)
def test_a_revised_change_drops_its_basis_when_the_periods_it_compares_may_go(
    window: dict[str, str] | None, periods_moved: bool, change: dict[str, Any]
) -> None:
    """A revise keeps the stored change, and drops its basis for `decide` to work out
    again over a new window, or over a frame whose periods moved, whatever its window
    says."""
    assert (
        revised_change(
            _STORED_HEADLINE["change"],
            stored=_STORED_HEADLINE,
            window=window,
            periods_moved=periods_moved,
        )
        == change
    )


@pytest.mark.parametrize(
    ("stored", "coverage", "moved"),
    [
        pytest.param(_STORED_HEADLINE, ["2015", "2023"], False, id="basis-and-window-held"),
        pytest.param(_STORED_HEADLINE, ["2021", "2024"], True, id="basis-start-not-held"),
        pytest.param(_STORED_HEADLINE, ["2020-Q1", "2023-Q4"], False, id="held-at-a-finer-grain"),
        pytest.param(_STORED_HEADLINE, None, True, id="no-coverage-stated"),
        pytest.param(
            {
                **_STORED_HEADLINE,
                "window": None,
                "change": {
                    "derivation": "percent_change",
                    "basis": [
                        {"anchor": "latest", "offset": -1},
                        {"anchor": "latest", "offset": 0},
                    ],
                },
            },
            ["2022", "2022"],
            False,
            id="basis-counted-from-the-latest",
        ),
        pytest.param(
            {**_BY_LABEL, "order": {**_BY_LABEL["order"], "period": "2019"}},
            ["2020", "2024"],
            True,
            id="order-period-not-held",
        ),
        pytest.param({"type": "line_chart", "select": {}}, None, False, id="no-period-stated"),
    ],
)
def test_a_frame_moves_periods_when_its_coverage_may_not_hold_one_the_chart_states(
    stored: dict[str, Any], coverage: list[str] | None, moved: bool
) -> None:
    """A chart drawn again on another frame under its stored window keeps the periods
    it states only where the frame's coverage holds each of them: its change's basis,
    its window's ends and the period its order ranks at. A view stating no coverage
    holds none."""
    view = {"coverage": coverage} if coverage is not None else {}
    window = stored.get("window")
    assert frame_moves_periods(stored, view, window=window, new_frame=True) is moved


@pytest.mark.parametrize(
    ("stored", "window", "new_frame", "moved"),
    [
        pytest.param(_STORED_HEADLINE, None, True, True, id="new-frame-no-window"),
        pytest.param(
            _STORED_HEADLINE,
            {"start": "2021", "end": "2023"},
            True,
            True,
            id="new-frame-other-window",
        ),
        pytest.param(
            _STORED_HEADLINE,
            {"start": "2020", "end": "2023"},
            True,
            False,
            id="new-frame-stored-window",
        ),
        pytest.param(_STORED_HEADLINE, None, False, False, id="in-place-cleared-window"),
        pytest.param(
            _WINDOWLESS_HEADLINE, None, True, True, id="new-frame-fixed-basis-stored-no-window"
        ),
        pytest.param(
            _WINDOWLESS_RELATIVE_HEADLINE,
            None,
            True,
            False,
            id="new-frame-relative-basis-stored-no-window",
        ),
        pytest.param(
            _WINDOWLESS_HEADLINE, None, False, False, id="in-place-fixed-basis-stored-no-window"
        ),
    ],
)
def test_a_new_frame_moves_periods_under_any_window_but_the_stored_one(
    stored: dict[str, Any], window: dict[str, str] | None, new_frame: bool, moved: bool
) -> None:
    """A headline's basis was worked out over its stored window, so on another frame
    it stands only under that window, even where the frame's coverage holds every
    period the headline states. A request naming no window over a card stored with
    none moves a basis of fixed periods too, and keeps one counted from the latest.
    In place, a window the revise states is `revised_change`'s to judge, and a
    cleared one keeps the basis."""
    view = {"coverage": ["2015", "2023"]}
    assert frame_moves_periods(stored, view, window=window, new_frame=new_frame) is moved
