"""`harness.cards.charts.rows`: one read of a frame gives a chart's placement facts,
and every read runs inside a span stating what it read."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pytest
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import StoreUnread
from dfo_frame_grammar import Frame
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.binding import FrameColumns, every_series_selects
from harness.cards.charts.rows import (
    FRAME_READ_SPAN,
    FrameRows,
    FrameUnread,
    Narrowed,
    PlacementFacts,
    PlacementQuery,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from testkit.harness.chart_limits import LIMITS

_PROVIDER, _KIND = "financingProvider", "financingProvider_party_kind"
_REF = {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "a" * 32}


def _frame(providers: int, *, earlier: int = 0) -> Frame:
    """`providers` providers' aid to Kenya, each provider's 2024 value its
    number and 2023 value its reverse, and `earlier` providers more holding
    only a 2015 value."""
    held = [(number, period) for number in range(providers) for period in ("2023", "2024")]
    held += [(number, "2015") for number in range(providers, providers + earlier)]
    return Frame.build(
        role_keys=[_PROVIDER, "financingRecipient", _KIND],
        rows=[
            {
                "stat_var": "dcid:aid",
                _PROVIDER: f"donor/{number:02d}",
                "financingRecipient": "country/KEN",
                _KIND: "party",
                "time_period": period,
                "value": float(number if period == "2024" else 100 - number),
                "unit": "USDollar",
            }
            for number, period in held
        ],
    )


# A view counting thirty providers; a bar chart draws 24 of them.
_VIEW: dict[str, Any] = {
    "dimensions": [
        {"name": "stat_var", "values": ["dcid:aid"], "plural": False, "total_count": 1},
        {"name": _PROVIDER, "values": [], "plural": True, "total_count": 30},
        {
            "name": "financingRecipient",
            "values": ["country/KEN"],
            "plural": False,
            "total_count": 1,
        },
    ],
    "period_grain": "year",
    "coverage": ["2023", "2024"],
}


class _Store:
    """The frame store, holding `frame` under every pair when `held`, with a
    row count unless `uncounted`, and counting its opens."""

    def __init__(self, frame: Frame, *, held: bool = True, uncounted: bool = False) -> None:
        self.frame = frame
        self.held = held
        self.uncounted = uncounted
        self.opens = 0

    async def open(self, ref: Any) -> SimpleNamespace | None:
        self.opens += 1
        if not self.held:
            return None
        frame = self.frame

        async def read(*, max_rows: int) -> tuple[Frame, Any]:
            return frame, None

        return SimpleNamespace(num_rows=None if self.uncounted else frame.num_rows, read=read)


@pytest.mark.parametrize(
    ("providers", "cuts", "whole"),
    [(30, True, False), (20, True, True), (30, False, False)],
    ids=["cut", "whole-cut", "moving-period"],
)
async def test_one_read_gives_the_covering_select_the_cut_and_each_written_period(
    monkeypatch: pytest.MonkeyPatch, providers: int, cuts: bool, whole: bool
) -> None:
    """An empty select's covering select, its cut to the bars a bar chart
    draws and the period of each select it may write uncut at one period come
    from one open of the frame, as the passes give them over the same rows.
    Thirty providers are counted, over the 24 bars: the whole cut's frame holds
    ten of them only in 2015, before the window of 2023 to 2024, so a cut
    inside the window lists every provider it holds, twenty, states no cut,
    and its select's period is read; a cut that leaves members out states its
    own. The covering select, which lists no dimension, so a bar chart draws
    it at every period, has none read. A chart whose period moves with the
    data is not cut."""
    frame = _frame(providers, earlier=30 - providers)
    store = _Store(frame)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: store)
    candidates = tuple(every_series_selects(type_="bar_chart", view=_VIEW))
    within = {"window": ("2023", "2024")} if whole else {}
    query = PlacementQuery(
        type="bar_chart",
        select={},
        view=_VIEW,
        candidates=candidates,
        cuts=cuts,
        periods=True,
        limits=LIMITS,
        **within,
    )

    facts = await frame_rows.placement_facts(_REF, query)

    held = FrameRows(frame=FrameColumns(frame), rank_positions=False)
    select = frame_rows.covering_selects(held, selects=candidates)[0]
    cut = frame_rows.plan_cut(
        held,
        type_="bar_chart",
        select=select,
        dimension=_PROVIDER,
        view=_VIEW,
        kinds=None,
        limits=LIMITS,
        periods=2,
        within=query.window,
    )
    assert store.opens == 1
    assert isinstance(facts, PlacementFacts)
    assert facts.series == 30
    assert isinstance(cut, Narrowed)
    assert (cut.cut is None) is whole
    assert len(cut.select[_PROVIDER]) == (20 if whole else 24)
    assert (facts.select, facts.dimension, facts.cut) == (
        select,
        (_PROVIDER, 30) if cuts else None,
        cut if cuts else None,
    )
    assert not frame_rows.drawn_at_one("bar_chart", select)
    assert facts.period_at(cut.select) == (
        frame_rows.drawn_period(held, select=cut.select, view=_VIEW, within=query.window)
        if cuts and whole
        else None
    )
    assert len(facts.periods) == (1 if cuts and whole else 0)


@pytest.mark.parametrize(
    ("held", "rows", "outcome"),
    [(True, 60, "read"), (False, 0, "not_held")],
    ids=["read", "not-held"],
)
async def test_a_frame_read_is_one_span_stating_its_kind_rows_and_outcome(
    monkeypatch: pytest.MonkeyPatch,
    exported_spans: InMemorySpanExporter,
    held: bool,
    rows: int,
    outcome: str,
) -> None:
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: _Store(_frame(30), held=held))

    read = await frame_rows.read_frame(_REF, lambda frame: frame.frame.num_rows)

    assert read == (rows if held else FrameUnread(reason="not_held"))
    (span,) = [span for span in exported_spans.get_finished_spans() if span.name == FRAME_READ_SPAN]
    attributes = dict(span.attributes or {})
    assert isinstance(attributes.pop("dfo.frame.read_s"), float)
    assert attributes == {
        "dfo.frame.kind": "stored",
        "dfo.frame.rows": rows,
        "dfo.frame.outcome": outcome,
    }


async def test_a_pair_left_unread_is_skipped_inside_its_own_span(
    monkeypatch: pytest.MonkeyPatch, exported_spans: InMemorySpanExporter
) -> None:
    """A frame stating no row count is left unread for the block, so a second
    read opens nothing and its span says it was skipped."""
    store = _Store(_frame(30), uncounted=True)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: store)

    with frame_rows.frame_reads_once():
        reads = [await frame_rows.read_frame(_REF, lambda frame: frame) for _ in range(2)]

    assert reads == [FrameUnread(reason="uncounted"), FrameUnread(reason="skipped")]
    assert store.opens == 1
    spans = [span for span in exported_spans.get_finished_spans() if span.name == FRAME_READ_SPAN]
    assert [(span.attributes or {}).get("dfo.frame.outcome") for span in spans] == [
        "uncounted",
        "skipped",
    ]


def _by_period(values: dict[str, dict[str, float]], *, unvalued: bool = False) -> Frame:
    """Each provider's aid to Kenya at each period `values` gives it; with `unvalued`,
    a second unit's row beside each, holding no value, as a stored frame may."""
    rows: list[dict[str, Any]] = [
        {
            "stat_var": "dcid:aid",
            _PROVIDER: provider,
            "financingRecipient": "country/KEN",
            _KIND: "party",
            "time_period": period,
            "value": value,
            "unit": unit,
        }
        for provider, by_period in values.items()
        for period, value in by_period.items()
        # The unvalued unit's rows sort after the valued ones, as a repeat is met.
        for unit in (("EUR", "USDollar") if unvalued else ("USDollar",))
    ]
    frame = Frame.build(role_keys=[_PROVIDER, "financingRecipient", _KIND], rows=rows)
    if not unvalued:
        return frame
    table = frame.table
    index = table.schema.get_field_index("value")
    units = table.column("unit").to_pylist()
    cells = [
        None if "USDollar" in str(unit) else value
        for unit, value in zip(units, table.column("value").to_pylist(), strict=True)
    ]
    table = table.set_column(index, table.schema.field(index), pa.array(cells, pa.float64()))
    return Frame.from_table(columns=frame.columns, table=table)


_MONTHS = [f"{year}-{month:02d}" for year in (2023, 2024) for month in range(1, 13)]


@pytest.mark.parametrize(
    ("periods", "within", "at"),
    [
        pytest.param(_MONTHS, ("2024", "2024"), "2024-12", id="months-in-a-year-window"),
        pytest.param(_MONTHS, ("2023-Q2", "2023-Q3"), "2023-09", id="months-in-a-quarter-window"),
        pytest.param(
            ["2024-12-30", "2024-12-31", "2025-01-01"],
            ("2023", "2024"),
            "2024-12-31",
            id="days-in-a-year-window",
        ),
    ],
)
def test_a_window_of_years_or_quarters_holds_every_period_of_its_ends(
    periods: list[str], within: tuple[str, str], at: str
) -> None:
    """A window is read at its own grain: a year window holds each month or day of its
    years, so the drawn period and the cut are the latest inside it, at the frame's own
    grain. Ten providers hold every period; the later a provider's number, the larger
    its value inside the window, and the smaller outside it."""
    inside = [period for period in periods if period <= at and period >= periods[0]]
    values = {
        f"donor/{number:02d}": {
            period: float(number + 1 if period in inside else 100 - number) for period in periods
        }
        for number in range(10)
    }
    held = FrameRows(frame=FrameColumns(_by_period(values)), rank_positions=False)

    cut = frame_rows.plan_cut(
        held,
        type_="line_chart",
        select={},
        dimension=_PROVIDER,
        view=_VIEW,
        kinds=None,
        limits=LIMITS,
        periods=None,
        within=within,
    )

    assert frame_rows.drawn_period(held, select={}, view=_VIEW, within=within) == at
    assert isinstance(cut, Narrowed)
    assert cut.cut is not None
    assert cut.cut.period == at
    assert sorted(cut.select[_PROVIDER]) == [f"donor/{number:02d}" for number in range(2, 10)]


@pytest.mark.parametrize(
    ("within", "span"),
    [
        (None, ("2008", "2017")),
        (("2010", "2025"), ("2010", "2017")),
        (("2018", "2025"), None),
    ],
)
def test_a_series_spans_the_periods_it_holds_inside_the_window(
    within: tuple[str, str] | None, span: tuple[str, str] | None
) -> None:
    values = {
        "donor/01": {str(year): 1.0 for year in range(2008, 2018)},
        "donor/02": {str(year): 1.0 for year in range(2018, 2026)},
    }
    held = FrameRows(frame=FrameColumns(_by_period(values)), rank_positions=False)

    assert frame_rows.drawn_span(held, select={_PROVIDER: "donor/01"}, within=within) == span


def test_a_series_value_beside_a_row_holding_none_at_its_period_is_read() -> None:
    """A row with no value at a period, beside the series' valued row there, leaves the
    series' values whole: only two valued rows at one period give no series."""
    held = FrameRows(
        frame=FrameColumns(_by_period({"donor/01": {"2023": 4.0, "2024": 5.0}}, unvalued=True)),
        rank_positions=False,
    )

    assert frame_rows.series_values(held, select={_PROVIDER: "donor/01"}) == {
        "2023": 4.0,
        "2024": 5.0,
    }


@pytest.mark.parametrize(
    ("unvalued", "select", "unit", "reads_values"),
    [
        pytest.param(False, {_PROVIDER: "donor/01"}, "USDollar", True, id="one-unit"),
        pytest.param(True, {_PROVIDER: "donor/01"}, "EUR", True, id="the-valued-rows-unit"),
        pytest.param(False, {_PROVIDER: "donor/09"}, None, True, id="no-rows"),
        pytest.param(
            False, {_PROVIDER: "donor/01"}, "USDollar", False, id="rows-read-for-no-values"
        ),
    ],
)
def test_a_stat_cards_read_rows_carry_the_unit_they_hold(
    unvalued: bool, select: dict[str, Any], unit: str | None, reads_values: bool
) -> None:
    """A placement that reads a stat card's rows reads the unit cell its valued rows
    hold, whether or not it reads the values, so the change is judged in the unit of
    the series it binds, not the view's list of units, a basis counted from the latest
    included; a row of another unit holding no value is left out, as `series_values`
    leaves it out."""
    values = {"donor/01": {"2023": 4.0, "2024": 5.0}, "donor/02": {"2024": 1.0}}
    held = FrameRows(
        frame=FrameColumns(_by_period(values, unvalued=unvalued)), rank_positions=False
    )

    facts = frame_rows._placement(
        held,
        query=PlacementQuery(
            type="stat_card",
            select=select,
            view=_VIEW,
            periods=reads_values,
            values=reads_values,
        ),
    )

    assert facts.unit_at(select) == frame_rows.HeldUnit(unit)


def test_a_fiscal_span_no_grain_reads_is_placed_in_its_window_as_text() -> None:
    """A fiscal span such as `2019/20` spells no period `period_days` reads, so it is
    compared with the window's ends as text, as apis orders labels, and kept inside a
    window of fiscal spans."""
    frame = _by_period({"donor/01": {"2019": 1.0, "2020": 2.0, "2021": 3.0}})
    table = frame.table
    index = table.schema.get_field_index("time_period")
    spans = {"2019": "2018/19", "2020": "2019/20", "2021": "2020/21"}
    cells = [spans[str(cell)] for cell in table.column(index).to_pylist()]
    table = table.set_column(index, table.schema.field(index), pa.array(cells, pa.string()))
    held = FrameRows(
        frame=FrameColumns(Frame.from_table(columns=frame.columns, table=table)),
        rank_positions=False,
    )

    within = ("2018/19", "2019/20")
    assert frame_rows.drawn_period(held, select={}, view=_VIEW, within=within) == "2019/20"


def test_a_cut_is_tried_along_the_one_dimension_the_rows_count_multiplying() -> None:
    """Thirty StatVars, each of one of three recipients, on a trend, which the view
    counts as two plural dimensions. Each StatVar determines its recipient, so the
    rows count the StatVars as the one dimension multiplying the series: with the
    compare named the read cuts along it, and with none the count names it. The
    ranking leaves the recipient out of its key, as the count leaves it out of the
    dimensions the series multiply over, and both cuts list the eight largest
    StatVars."""
    stat_vars = [f"dcid:Var{n:02d}" for n in range(30)]
    frame = Frame.build(
        role_keys=[_PROVIDER, "financingRecipient"],
        rows=[
            {
                "stat_var": stat_var,
                _PROVIDER: "country/DEU",
                "financingRecipient": f"country/R{n % 3}",
                "time_period": "2022",
                "value": float(n + 1),
                "unit": "USDollar",
            }
            for n, stat_var in enumerate(stat_vars)
        ],
    )
    view = {
        "dimensions": [
            {"name": "stat_var", "values": stat_vars, "total_count": 30},
            {"name": "financingRecipient", "values": [], "total_count": 3},
            {"name": _PROVIDER, "values": ["country/DEU"], "total_count": 1},
        ],
        "series_count": 30,
    }
    held = FrameRows(frame=FrameColumns(frame), rank_positions=False)
    select = {_PROVIDER: "country/DEU"}

    named = frame_rows._placement(
        held,
        query=PlacementQuery(
            type="line_chart", select=select, view=view, compare="stat_var", limits=LIMITS
        ),
    )
    unnamed = frame_rows._placement(
        held, query=PlacementQuery(type="line_chart", select=select, view=view, limits=LIMITS)
    )

    assert named.dimension == unnamed.dimension == ("stat_var", 30)
    assert isinstance(named.cut, frame_rows.Narrowed)
    assert named.cut.select["stat_var"] == stat_vars[:21:-1]
    assert unnamed.cut == named.cut


def _rows_frame(rows: list[dict[str, Any]]) -> FrameRows:
    """A frame of `rows`, whose provider cell may be None, read column by column."""
    sample = Frame.build(
        role_keys=[_PROVIDER, "financingRecipient"],
        rows=[
            {
                "stat_var": "dcid:aid",
                _PROVIDER: "donor/00",
                "financingRecipient": "country/KEN",
                "time_period": "2024",
                "value": 1.0,
                "unit": "USDollar",
                "reporting_organisation": "OECD",
            }
        ],
    )
    schema = sample.table.schema
    table = pa.table(
        {
            name: pa.array([row.get(name) for row in rows], schema.field(name).type)
            for name in sample.columns
        },
        schema=schema,
    )
    frame = Frame.from_table(columns=sample.columns, table=table)
    return FrameRows(frame=FrameColumns(frame), rank_positions=False)


def _aid(provider: str | None, period: str, unit: str, organisation: str) -> dict[str, Any]:
    return {
        "stat_var": "dcid:aid",
        _PROVIDER: provider,
        "financingRecipient": "country/KEN",
        "time_period": period,
        "value": 1.0,
        "unit": {"ref": unit, "request": None, "composed": None},
        "measurementMethod": None,
        "provenance": None,
        "reporting_organisation": organisation,
        "status": None,
    }


# donor/01 reports in two units, donor/02 under two reporting organisations,
# donor/03 only before the window, and one row names no provider.
_COUNTED_ROWS = [
    _aid("donor/01", "2023", "dcid:USDollar", "OECD"),
    _aid("donor/01", "2024", "dcid:USDollar", "OECD"),
    _aid("donor/01", "2024", "dcid:EUR", "OECD"),
    _aid("donor/02", "2023", "dcid:USDollar", "OECD"),
    _aid("donor/02", "2023", "dcid:USDollar", "IATI"),
    _aid("donor/03", "2010", "dcid:USDollar", "OECD"),
    _aid(None, "2024", "dcid:USDollar", "OECD"),
]


@pytest.mark.parametrize(
    ("units", "series", "dimensions"),
    [
        # The unit is left unbound: it keys no series.
        (None, 4, {_PROVIDER: 4}),
        # A unit list keys a series for each unit a provider holds.
        (["dcid:USDollar", "dcid:EUR"], 5, {_PROVIDER: 4, "unit": 2}),
    ],
    ids=["unit-unbound", "unit-listed"],
)
def test_series_are_counted_as_dfo_apis_resolves_them(
    units: list[str] | None, series: int, dimensions: dict[str, int]
) -> None:
    """A select's series are its rows' distinct keys, as dfo-apis resolves them:
    every row matching its coordinates counts, inside the window or not, a null
    provider is a series of its own, a facet keys a series only when the select
    binds it, and a reporting organisation keys none. A table's rows are its
    series times the periods its window draws."""
    held = _rows_frame(_COUNTED_ROWS)
    select: dict[str, Any] = {"financingRecipient": "country/KEN"}
    if units is not None:
        select["unit"] = units
    view = {
        "dimensions": [
            {"name": _PROVIDER, "values": [], "plural": True, "total_count": 3},
            {"name": "unit", "values": [], "plural": True, "total_count": 2},
        ],
        "coverage": ["2010", "2024"],
    }
    query = PlacementQuery(
        type="table",
        select=select,
        view=view,
        window=("2023", "2024"),
        limits=LIMITS,
        table_periods=2,
    )

    facts = frame_rows._placement(held, query=query)

    count = facts.count_at(select)
    assert count is not None
    assert (facts.series, facts.rows) == (series, series * 2)
    assert count.multiplying == dimensions


_THIRTY = [f"donor/{number:02d}" for number in range(30)]


_PARTIES = dict.fromkeys(_THIRTY, "party")
# The largest provider, which the dataset did not type.
_LARGEST_UNTYPED = {**_PARTIES, "donor/29": "untyped"}


@pytest.mark.parametrize(
    ("own", "kinds", "early", "outcome"),
    [
        (None, _PARTIES, False, ("cut", 0)),
        (None, _LARGEST_UNTYPED, False, ("cut", 1)),
        (_LARGEST_UNTYPED, None, False, ("cut", 1)),
        (None, {member: _PARTIES[member] for member in _THIRTY[1:]}, False, "kinds_needed"),
        ({**_PARTIES, "donor/29": None}, None, False, "kinds_needed"),
        ({**_PARTIES, "donor/29": None}, {"donor/29": "untyped"}, False, ("cut", 1)),
        (None, None, False, "kinds_needed"),
        (_PARTIES, None, True, ("cut", 0)),
        (None, _PARTIES, True, ("cut", 0)),
    ],
    ids=[
        "kinds-read",
        "read-untyped",
        "own-untyped",
        "read-left-out",
        "own-cell-missing",
        "own-cell-missing-read",
        "none-read",
        "own-unkinded-outside-window",
        "read-unkinded-outside-window",
    ],
)
def test_a_typed_role_is_cut_only_when_every_member_it_ranks_has_a_kind(
    own: dict[str, str | None] | None,
    kinds: dict[str, str] | None,
    early: bool,
    outcome: tuple[str, int] | str,
) -> None:
    """A cut of thirty providers to a bar chart's 24 in 2024 ranks by their kinds: the
    rows' own cells, and the kinds read for the members those hold no cell for. An
    `untyped` member, the largest here, is of another kind: it is left out and counted.
    A member neither gives a cell for is refused `kinds_needed`. Only the members of
    the rows ranked count: one holding a value only in 2015, outside the window, needs
    no kind."""
    held = [(number, member, "2024") for number, member in enumerate(_THIRTY)]
    if early:
        held.append((99, "donor/99", "2015"))
    frame = Frame.build(
        role_keys=[_PROVIDER, *([_KIND] if own else [])],
        rows=[
            {
                "stat_var": "dcid:aid",
                _PROVIDER: member,
                **({_KIND: own.get(member) or "-"} if own else {}),
                "time_period": period,
                "value": float(number),
                "unit": "USDollar",
            }
            for number, member, period in held
        ],
    )
    if own:
        # A member with no cell holds a null one, which `Frame.build` refuses.
        table = frame.table
        index = table.schema.get_field_index(_KIND)
        cells = [None if cell == "-" else cell for cell in table.column(_KIND).to_pylist()]
        table = table.set_column(index, table.schema.field(index), pa.array(cells, pa.string()))
        frame = Frame.from_table(columns=frame.columns, table=table)

    cut = frame_rows.plan_cut(
        FrameRows(frame=FrameColumns(frame), rank_positions=False),
        type_="bar_chart",
        select={},
        dimension=_PROVIDER,
        view=_VIEW,
        kinds=kinds,
        limits=LIMITS,
        periods=1,
        within=("2023", "2024"),
    )

    if isinstance(outcome, str):
        assert cut == frame_rows.Unranked(outcome)
        return
    assert isinstance(cut, Narrowed), cut
    largest = 28 if outcome[1] else 29
    assert cut.select[_PROVIDER] == [f"donor/{n:02d}" for n in range(largest, largest - 24, -1)]
    assert cut.cut is not None
    assert cut.cut.other_kinds == outcome[1]


def _kinds_frame(kinds: dict[str, str]) -> Frame:
    """Aid to Kenya in 2024 from each provider of `kinds`, its party kind beside it."""
    return Frame.build(
        role_keys=[_PROVIDER, "financingRecipient", _KIND],
        rows=[
            {
                "stat_var": "dcid:aid",
                _PROVIDER: provider,
                "financingRecipient": "country/KEN",
                _KIND: kind,
                "time_period": "2024",
                "value": 1.0,
                "unit": "USDollar",
            }
            for provider, kind in kinds.items()
        ],
    )


class _PairStore:
    """The frame store, holding each frame of `frames` under its `content_version`."""

    def __init__(self, frames: dict[str, Frame]) -> None:
        self.frames = frames

    async def open(self, ref: Any) -> SimpleNamespace | None:
        frame = self.frames.get(ref.content_version)
        if frame is None:
            return None

        async def read(*, max_rows: int) -> tuple[Frame, Any]:
            return frame, None

        return SimpleNamespace(num_rows=frame.num_rows, read=read)


_SERVED = {"spec_id": _REF["spec_id"], "content_version": "cv_" + "c" * 32}
_KINDS = {_PROVIDER: {"donor/00": "party", "donor/01": "total"}}


_VERSION = "cv_" + "d" * 32


@pytest.mark.parametrize(
    ("spec_id", "version", "served", "sent", "kinds"),
    [
        (_REF["spec_id"], None, [_SERVED], ["cv_" + "b" * 32], _KINDS),
        (_REF["spec_id"], _VERSION, [_SERVED], [_VERSION], _KINDS),
        ("ops_" + "a" * 32, None, [_SERVED], [], None),
        (_REF["spec_id"], None, None, ["cv_" + "b" * 32], None),
    ],
    ids=["dataset", "rendering", "derived", "refused"],
)
async def test_a_dataset_frames_kinds_are_read_from_its_dataset(
    monkeypatch: pytest.MonkeyPatch,
    spec_id: str,
    version: str | None,
    served: list[dict[str, Any]] | None,
    sent: list[str],
    kinds: dict[str, dict[str, str]] | None,
) -> None:
    """A dataset frame's kinds are read from the version it holds, with the places'
    types, and the served frame's cells: by the frame's own pair, or for a rendering
    (`common.materialisation.frame_name.frame_ref_for`) by the pair of the version the
    store's trace names it read from. A derived frame sends nothing; a refused read
    gives no kinds."""
    frames = {_SERVED["content_version"]: _kinds_frame(_KINDS[_PROVIDER])}
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: _PairStore(frames))

    async def stored_dataset(spec_id: str, content_version: str, *, logger: Any) -> FrameRef | None:
        return None if version is None else FrameRef(spec_id=spec_id, content_version=version)

    monkeypatch.setattr(frame_rows, "stored_dataset", stored_dataset)
    asked: list[dict[str, Any]] = []

    async def read(ask: frame_rows.KindAsk) -> list[dict[str, Any]] | None:
        asked.append(ask)
        return served

    ref = {"spec_id": spec_id, "content_version": "cv_" + "b" * 32}
    got = await frame_rows.member_kinds(ref, read)

    assert got == kinds
    assert asked == [
        frame_rows.KindAsk(
            frame_rows.VERSION_TYPES_TOOL,
            {"frame_ref": {"spec_id": spec_id, "content_version": one}},
        )
        for one in sent
    ]


async def test_a_kinds_read_whose_version_the_store_cannot_tell_for_now_is_unread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed read of the store's trace (`StoreUnread`) is a kinds read to repeat."""

    async def stored_dataset(spec_id: str, content_version: str, *, logger: Any) -> StoreUnread:
        return StoreUnread()

    monkeypatch.setattr(frame_rows, "stored_dataset", stored_dataset)

    async def read(ask: frame_rows.KindAsk) -> list[dict[str, Any]] | None:
        raise AssertionError(ask)

    with pytest.raises(frame_rows.KindsUnread):
        await frame_rows.member_kinds(_REF, read)
