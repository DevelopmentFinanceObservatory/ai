"""`decide` on Studio's side, over the frames the parity test charts, with dfo-apis' replies
replayed.
"""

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
    decided, _, _ = await _studio_decision(row_id, platform)
    assert isinstance(decided, ChartRefusal), decided
    writes = [e for e in platform.exchanges if e.method == "POST" and "components" in e.path]
    assert writes == []
    return decided.refusal


async def test_an_unbound_select_over_the_cap_is_cut_and_ordered_at_the_cut(
    platform: Platform,
) -> None:
    decided, _, view = await _studio_decides("open-trend-all", platform)
    newest = view["coverage"][-1]

    assert decided.cut is not None
    assert (len(decided.select["financingProvider"]), decided.cut.period) == (8, newest)
    assert decided.order == {"by": "value", "direction": "descending", "period": newest}


async def test_a_listed_select_over_the_cap_is_refused_naming_the_cap(
    platform: Platform,
) -> None:
    refusal = await _studio_refuses("open-trend-over", platform)

    assert refusal["code"] == "show_over_cap"
    assert (refusal["fix"]["dimension"], refusal["fix"]["cap"]) == ("financingProvider", 8)


async def test_an_unbound_select_over_the_cap_on_a_moving_period_is_refused(
    platform: Platform,
) -> None:
    """No pick made today would follow the period."""
    refusal = await _studio_refuses("open-trend-all-relative", platform)

    assert refusal["code"] == "show_over_cap"
    assert refusal["fix"]["dimension"] == "financingProvider"


async def test_a_headline_of_one_period_states_no_change(platform: Platform) -> None:
    decided, select, view = await _studio_decides("fixed-headline-one", platform)

    assert len(set(view["coverage"])) == 1
    assert (decided.select, decided.change, decided.order) == (select, None, None)


def test_a_request_holds_each_listed_value_once_in_first_seen_order() -> None:
    """The platform stores a select without repeats, so its schema's item bound and the
    distinct-value caps agree.
    """
    studio = ChartRequest(type="table", select={"donor": ["b", "a", "b"], "unit": "USD"})
    public = ChartRequest(type="table", compare="donor", show=("b", "a", "b", "a"))

    assert studio.select == {"donor": ["b", "a"], "unit": "USD"}
    assert public.show == ("b", "a")


def test_a_read_comes_before_any_choice_the_rows_decide() -> None:
    """`decide` asks for a read, naming the selects to try, and reads nothing itself."""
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
    """A window counted from the latest states its ends as the basis whatever the rows have today,
    since they move with the data. A window of one period, or a frame of one, has no change to
    state.
    """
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
    """`ratio_unit` follows the spec-kit registry: `Percent` or `RelativeChange`, a `dcid:` prefix
    dropped.
    """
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
    """The unit is unknown when the view lists several, cuts the list short, or has rows of no unit
    beside its one value, which dfo-apis counts outside it.
    """
    assert series_unit({"dimensions": dimensions}, select) == unit


@pytest.mark.parametrize(
    ("derivation", "dropped"),
    [("difference", None), (None, None), ("percent_change", "not_positive")],
    ids=["difference", "absent", "percent-change"],
)
def test_a_zero_first_value_drops_only_a_percent_change(
    derivation: str | None, dropped: str | None
) -> None:
    """Only a percent change divides by the first value."""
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
    """The difference is in percentage points, and is stated from a first value of zero too,
    whatever derivation was asked or stored.
    """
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
    """The view may list units the headline does not bind. Over unread rows the view's unit decides,
    and `asked_change` keeps the derivation asked for, for a revise that keeps the stored change.
    """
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
    """The rows were read and gave nothing, so ten providers, past what a line chart draws, are
    written as asked.
    """
    decided = decide(request_, view, ChartFacts(rolls=False), Placement(read=True), limits=LIMITS)

    if select is None:
        assert isinstance(decided, ChartRefusal)
        assert decided.rule == outcome
    else:
        assert isinstance(decided, ChartIntent), decided
        assert (decided.select, decided.members) == (select, outcome)


@pytest.mark.parametrize(("rolls", "cuts"), [(False, True), (True, False)])
def test_a_show_over_the_cap_says_whether_leaving_it_out_cuts(rolls: bool, cuts: bool) -> None:
    request = ChartRequest(
        type="line_chart", compare="financingProvider", show=tuple(_PROVIDERS[:10])
    )

    decided = decide(request, _PROVIDER_VIEW, ChartFacts(rolls=rolls), Placement(), limits=LIMITS)

    assert isinstance(decided, ChartRefusal)
    assert (decided.rule, decided.cuts_without_show) == ("listed_over_cap", cuts)


def _derived_view(name: str) -> dict[str, Any]:
    views = Path(__file__).parents[2] / "fixtures" / "cards" / "derived_frame_views.json"
    return json.loads(views.read_text())[name]


def test_a_headline_beside_member_enrichment_columns_is_not_refused_for_its_shape() -> None:
    """The plural party class and type describe a provider and split no series."""
    view = _derived_view("ranked_at_one_year")
    request = ChartRequest(
        type="stat_card", compare="financingProvider", show=("EuropeanUnionInstitutions",)
    )

    decided = decide(request, view, ChartFacts(rolls=False), Placement(), limits=LIMITS)

    assert not isinstance(decided, ChartRefusal), decided


@pytest.mark.parametrize(("derived", "cuts"), [(False, True), (True, False)])
def test_a_list_on_a_derived_frame_needing_kinds_offers_no_cut(derived: bool, cuts: bool) -> None:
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
    """An entry with no `total_count`."""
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
    """The cut ranks by the view's provider kind or type column. A party's class or whole column
    ranks nothing.
    """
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
    """No rule may act on an unread value, over a grid of requests."""
    for request in _GRID_REQUESTS:
        unread = decide(request, view, ChartFacts(), placement, limits=LIMITS)
        if isinstance(unread, facts_.ReadsRolls):
            continue
        rolling = decide(request, view, ChartFacts(rolls=True), placement, limits=LIMITS)
        fixed = decide(request, view, ChartFacts(rolls=False), placement, limits=LIMITS)
        assert unread == rolling == fixed, request


def _aid_rows(pairs: list[tuple[str, str]], *, periods: tuple[str, ...] = ("2023", "2024")) -> Any:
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
    """The view counts thirty providers, past the 24 bars, but the rows count fifteen giving to
    Kenya.
    """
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
    """No one ranking cuts both dimensions. The one kept as the series is the one the select lists,
    or the compare the caller names.
    """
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
    """The view counts twelve providers, but the rows count six giving to Kenya."""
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
    if number == changes:
        return "official" if period == "2024" else "private"
    return "official" if number % 2 else "private"


def _monthly(*, enriched: bool = False, changes: int = 0) -> tuple[Any, dict[str, Any]]:
    """Provider `changes`, the smallest unless named, changes party class between the years, so its
    rows have two keys.
    """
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
    """The rows have 403 periods, so four donors fit 2,000 rows. The view counts 400 days, at which
    five fit, so the cap is known only once the rows are read.
    """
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
    """The rows are read only when the days the calendar lacks could take the count past 500 and the
    calendar count alone does not.

    498 calendar days count 502 once read. 600 are refused unread, stating at least 600. A window
    counted from the latest never reads for them.
    """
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
    """A unit cell deflated on the donor's basis, which dfo-apis keys `USD/constant/2024/donor`."""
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
    frame = held.frame
    return list(dict.fromkeys(frame.texts(name).cells))


def _grid(held: Any, view: dict[str, Any]) -> list[dict[str, Any]]:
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
    """dfo-apis' rule written out: one series for each distinct key of every dimension the view
    lists, a facet only when the select binds it.
    """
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
    """Listing both methods of a continued series keys each method's rows apart."""
    held, view = _GRID_FRAMES[frame]()
    for select in _grid(held, view):
        resolved = _resolved(held, select, view)
        assert count_series(held.frame, select=select, view=view).series == resolved, select
        assert series_bound(select=select, view=view) >= resolved, select


def test_a_column_its_members_determine_multiplies_no_series() -> None:
    held, view = _monthly(enriched=True)
    select = {"financingProvider": [f"donor/{number:02d}" for number in range(1, 6)]}

    count = count_series(held.frame, select=select, view=view)

    assert count.series == 5
    assert count.multiplying == {"financingProvider": 5}


def test_a_cut_ranks_its_members_without_a_column_they_determine() -> None:
    """The region each donor determines is left out of the ranking's key, or no rows would rank."""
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
    """Left unbound, a provider's class multiplies nothing. Listed, it multiplies the providers, and
    no one dimension is cut.
    """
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
    """dfo-apis checks the 500 points before the 2,000 rows. A unit key naming no deflation basis
    binds the frame's one basis. A window that moves is never cut, only refused.

    A provider that changes class has two series, so a cut to 24 series keeps 23 providers.

    On a frame keeping a selection in each period, a table's rows are the points kept. A window
    counted from the latest is anchored at the newest month the selected donors have, 2021-12.

    dfo-apis moves a day by offset 0 only, so a window of the latest 600 days is left to it to
    refuse.
    """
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


_VECTORS = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "chart_count_vectors.json").read_text()
)
_VECTOR_FRAMES = {one["name"]: one for one in _VECTORS["frames"]}
_VECTOR_LIMITS = ChartLimits.from_mapping(_VECTORS["limits"])

# `Frame.build` refuses a null role cell, which a stored frame can have, so the cell is set to null
# after.
_NULL_ROLE = "__null__"


def _vector_frame(vector: dict[str, Any]) -> Any:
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
    """A select dfo-apis refuses for its binding, such as a value or window with no row, is written
    as asked, and the platform's refusal reaches the caller. One it refuses for a chart limit is
    refused or cut before the write.
    """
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
            # A select whose members the rows do not rank is refused for the series the chart draws.
            assert decided.refusal["code"] == HarnessCode.SHOW_OVER_CAP
            if outcome["limit"] == "MAX_TABLE_ROWS":
                assert fix["cap"] == chart_draws(
                    type_=request.type, periods=vector["periods"], limits=_VECTOR_LIMITS
                )
            else:
                assert outcome["limit"] in {"MAX_LINE_CHART_SERIES", "MAX_SERIES_PER_COMPONENT"}
                assert fix["cap"] == outcome["cap"]


def _stored_of(type_: str, decided: ChartIntent) -> dict[str, Any]:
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
    """A period the edit names afresh stands, and one equal to the stored period counts as stored. A
    bar chart writes none.
    """
    request = revised_request(stored, edit, _PROVIDER_VIEW)

    assert request is not None
    assert request.order == asked
    decided, _ = await _decided_over(request, _PROVIDER_VIEW, _held_providers())
    assert isinstance(decided, ChartIntent), decided
    assert decided.order == written


def test_a_compare_with_no_show_drops_the_stored_period() -> None:
    request = revised_request(_STORED_LINE, Edit(compare="financingProvider"), _PROVIDER_VIEW)

    assert request is not None
    assert (request.select, request.compare, request.show) == ({}, "financingProvider", None)
    assert request.order == Order("descending")


_RANKED_DONORS = [f"donor/{n:02d}" for n in range(30)]


def _ranked_years(*, late: str | None = None) -> tuple[Any, dict[str, Any]]:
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
    """Naming the compare with no show ranks the members afresh at 2022, which gives eight others."""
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
    request = ChartRequest(type=type_, select=select, order=order)

    decided, _ = await _decided_over(request, _PROVIDER_VIEW, _held_providers())

    assert isinstance(decided, ChartIntent), decided
    assert decided.order == written


async def test_a_show_restating_a_cuts_members_keeps_its_select_and_period() -> None:
    """A show naming the cut's eight members selects what is stored. One naming others drops the
    period.
    """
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
    """dfo-apis binds the span as the frame's one period. A window over the whole span is written as
    none, and one over part of it is refused. The card states the span except on a frame that
    rolls.
    """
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
    """dfo-apis offers a bar chart for a frame of one span only when it has members to compare."""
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
    """The view's bound allows three providers, but the rows have one giving to Kenya, which
    dfo-apis refuses as one bar of one period.
    """
    span = ("2019/2022",)
    pairs = [("donor/00", "country/KEN"), ("donor/01", "country/ETH"), ("donor/02", "country/ETH")]
    view = _aid_view(3, 2, coverage=["2019/2022", "2019/2022"])
    request = ChartRequest(type="bar_chart", select=_KENYA)

    decided, reader = await _decided_over(request, view, _aid_rows(pairs, periods=span))

    assert isinstance(decided, ChartRefusal), decided
    assert decided.refusal["fix"]["argument"] == "type"
    assert reader.reads == 1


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
    """The platform checked the stored change when it was written, so a change dropped only because
    rows went unread is kept unless the frame's periods moved. An order no `Order` can state is
    kept too.
    """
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
    """`decide` works the basis out again over the new window or frame."""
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
    """A chart drawn on another frame keeps its stated periods only where that frame's coverage has
    each of them. A view stating no coverage has none.
    """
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
    """A headline's basis was worked out over its stored window, so on another frame it stands only
    under that window. In place, a stated window is `revised_change`'s to judge.
    """
    view = {"coverage": ["2015", "2023"]}
    assert frame_moves_periods(stored, view, window=window, new_frame=new_frame) is moved
