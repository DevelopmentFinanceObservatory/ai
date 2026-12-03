"""`harness.chart_intent.decide` on Studio's side, over the frames the parity test
charts (`test_chart_intent_parity`), one test for each rule the two surfaces are to
share (`chart_parity`'s divergences): an unbound select over the cap is cut, a
listed select over the cap is refused, an unbound select over the cap on a period
that moves is refused before the write, and a headline states no change.
Each test pins the card Studio decides, so a change to one of these rules changes
its test here. A revise is decided by `harness.studio_edit`.

The frames' rows are read as Studio reads them (`orchestrator_tools._decided`, which
runs each read `decide` asks for), with dfo-apis' replies replayed."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from dfo_frame_grammar import Frame
from harness import chart_intent, frame_rows, orchestrator_tools
from harness.chart_binding import FrameColumns, cut_dimension_of, over_series_limit
from harness.chart_intent import (
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    Placement,
    Reads,
    decide,
    latest_window,
)
from harness.frame_rows import PlacementFacts, PlacementQuery
from harness.graph.state import ORCHESTRATOR_FRAMES_KEY, stored_mapping

from .chart_parity import surfaces
from .chart_parity_platform import Platform, platform
from .test_chart_intent_parity import ROWS, _frame, _requests

__all__ = ["platform"]

_LARGEST_FIRST_2024 = {"by": "value", "direction": "descending", "period": "2024"}


async def _studio_decision(
    row_id: str, platform: Platform
) -> tuple[ChartIntent | ChartRefusal | Reads | None, dict[str, Any]]:
    """What `decide` gives Studio's chart of parity row `row_id`, read as
    `make_charts` reads it, with the select Studio's chart states."""
    row = ROWS[row_id]
    async with surfaces(platform) as s:
        held = await _frame(s, row.frame)
        studio, _ = _requests(row, held)
        chart = orchestrator_tools.Chart.model_validate({"frame": held.frame, **studio})
        frame = stored_mapping(s.call.state, ORCHESTRATOR_FRAMES_KEY)[held.frame]
        select = json.loads(chart.select_json)
        decided, _ = await orchestrator_tools._decided(
            chart,
            orchestrator_tools._chart_request(chart, select),
            frame,
            s.call.state,
            s.studio,
            placement=Placement(),
        )
    return decided, select


async def _studio_decides(row_id: str, platform: Platform) -> tuple[ChartIntent, dict[str, Any]]:
    decided, select = await _studio_decision(row_id, platform)
    assert isinstance(decided, ChartIntent), decided
    return decided, select


async def _studio_refuses(row_id: str, platform: Platform) -> dict[str, Any]:
    """The refusal `decide` gives Studio's chart of parity row `row_id`, with no
    write sent to dfo-apis."""
    decided, _ = await _studio_decision(row_id, platform)
    assert isinstance(decided, ChartRefusal), decided
    writes = [e for e in platform.exchanges if e.method == "POST" and "components" in e.path]
    assert writes == []
    return decided.refusal


async def test_an_unbound_select_over_the_cap_is_cut_and_ordered_at_the_cut(
    platform: Platform,
) -> None:
    """Kenya's 143 donors on a line chart are cut to the eight largest
    at 2024, the period most of them hold, and ordered there."""
    decided, _ = await _studio_decides("open-trend-all", platform)

    assert decided.cut is not None
    assert (len(decided.select["financingProvider"]), decided.cut.period) == (8, "2024")
    assert decided.order == _LARGEST_FIRST_2024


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


async def test_a_headline_states_no_change(platform: Platform) -> None:
    """Studio's stat card of one donor states its value and
    no change."""
    decided, select = await _studio_decides("open-headline-one", platform)

    assert (decided.select, decided.change, decided.order) == (select, None, None)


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

    decided = decide(request, view, ChartFacts(rolls=False), Placement())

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

    decided = decide(request, view, ChartFacts(rolls=False), Placement())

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
    ],
)
def test_a_headline_states_why_its_change_is_dropped(
    coverage: list[str], window: dict[str, str], values: dict[str, float], dropped: str | None
) -> None:
    """A stat card asked for the change over a window of years records why it states
    none: a frame of one period, a basis start the series holds no value at, or a
    first value that is not positive."""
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

    decided = decide(request, view, ChartFacts(rolls=False), Placement(facts=read, read=True))

    assert isinstance(decided, ChartIntent)
    assert decided.change_dropped == dropped
    assert (decided.change is None) is (dropped is not None)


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

    monkeypatch.setattr(chart_intent, "decide", asks_again)
    reader = _Reader()

    with caplog.at_level(logging.ERROR, logger=chart_intent.__name__):
        decided, _ = await chart_intent.decide_with_reads(
            ChartRequest(type="line_chart", select={}),
            {},
            ChartFacts(rolls=False),
            Placement(),
            reader=reader,
            frame_ref={"spec_id": "spec_x"},
        )

    assert isinstance(decided, ChartRefusal)
    assert (decided.rule, decided.refusal["code"]) == ("reads_exhausted", "chart_not_drawn")
    assert reader.reads == chart_intent.MOST_READS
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
    studio = ChartRequest(type=type_, select={"stat_var": "dcid:aid"}, order_by_value=ordered)
    mcp = ChartRequest(type=type_, compare="financingProvider", order_by_value=ordered)

    cards = []
    for request in (studio, mcp):
        decided, _ = await chart_intent.decide_with_reads(
            request,
            _PROVIDER_VIEW,
            ChartFacts(rolls=False),
            Placement(),
            reader=_Reader(_held_providers()),
            frame_ref={},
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
    card says why it draws its members: as listed, every member, or refused."""
    decided = decide(request_, view, ChartFacts(rolls=False), Placement())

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

    decided = decide(request, _PROVIDER_VIEW, ChartFacts(rolls=rolls), Placement())

    assert isinstance(decided, ChartRefusal)
    assert (decided.rule, decided.cuts_without_show) == ("listed_over_cap", cuts)


def _recorded_view(key_prefix: str) -> dict[str, Any]:
    """The first view dev gave for the frame whose `describe` request starts with
    `key_prefix`, from the parity recordings."""
    replies = json.loads(
        (Path(__file__).parent / "fixtures" / "chart_parity_replies.json").read_text()
    )
    [key] = [key for key in replies if key.startswith(key_prefix)]
    return replies[key][0]["json"]


def test_a_headline_beside_member_enrichment_columns_is_not_refused_for_its_shape() -> None:
    """dev's view of a ranked frame of 24 providers marks their party class and type
    plural. Those describe a provider and split no series, so a headline of one
    provider is not refused `select_shape` for leaving them unbound."""
    view = _recorded_view("GET /api/presentation/frames/ops_0ad07fd1b167dbd2696b103417587cdb/")
    request = ChartRequest(
        type="stat_card", compare="financingProvider", show=("EuropeanUnionInstitutions",)
    )

    decided = decide(request, view, ChartFacts(rolls=False), Placement())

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

    decided = decide(request, view, ChartFacts(rolls=False, derived=derived), Placement())

    assert isinstance(decided, ChartRefusal)
    assert decided.cuts_without_show is cuts


def test_a_dimension_listing_its_values_without_a_count_is_counted_by_them() -> None:
    """A view entry with no `total_count` counts the values it lists, so a compare of
    thirty listed providers is cut and a line of them is over the series estimate."""
    view = {"dimensions": [{"name": "financingProvider", "values": _PROVIDERS}]}

    assert cut_dimension_of(select={}, view=view, compare="financingProvider") == (
        "financingProvider",
        30,
    )
    assert over_series_limit(type_="line_chart", select={}, view=view)


def test_a_list_on_a_derived_frame_whose_rows_carry_kinds_offers_the_cut() -> None:
    """A derived frame's cut reads no kinds, but one whose view lists the providers'
    own kind column ranks by it, so leaving the list out may cut."""
    request = ChartRequest(
        type="line_chart", compare="financingProvider", show=tuple(_PROVIDERS[:10])
    )
    view = {
        **_PROVIDER_VIEW,
        "dimensions": [
            *_PROVIDER_VIEW["dimensions"],
            {"name": "financingProvider_party_kind", "values": ["party"], "total_count": 1},
        ],
    }

    decided = decide(request, view, ChartFacts(rolls=False, derived=True), Placement())

    assert isinstance(decided, ChartRefusal)
    assert decided.cuts_without_show is True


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
    monkeypatch.setattr(chart_intent, "decide", lambda *_, **__: chart_intent.ReadsRolls())
    reader = _RollsReader()

    decided, _ = await chart_intent.decide_with_reads(
        ChartRequest(type="line_chart", select={}),
        {},
        ChartFacts(),
        Placement(),
        reader=reader,
        frame_ref={},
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
            return chart_intent.ReadsRolls()
        if not placement.read:
            return Reads(query=query)
        if not placement.kinds_tried:
            return Reads(query=query, kinds=True)
        return ChartRefusal(refusal={"code": "x"}, rule="select_shape")

    monkeypatch.setattr(chart_intent, "decide", asks)
    reader = _RollsReader(rolls=True)

    decided, placement = await chart_intent.decide_with_reads(
        ChartRequest(type="line_chart", select={}),
        {},
        ChartFacts(),
        Placement(),
        reader=reader,
        frame_ref={},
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
    ChartRequest(type=type_, select={"stat_var": "dcid:aid"}, latest_periods=latest)
    for type_ in ("line_chart", "bar_chart", "table")
    for latest in (None, 3)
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
        unread = decide(request, view, ChartFacts(), placement)
        if isinstance(unread, chart_intent.ReadsRolls):
            continue
        rolling = decide(request, view, ChartFacts(rolls=True), placement)
        fixed = decide(request, view, ChartFacts(rolls=False), placement)
        assert unread == rolling == fixed, request
