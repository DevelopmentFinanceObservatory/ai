"""`harness.frame_rows`: one read of a frame gives a chart's placement facts,
and every read runs inside a span stating what it read."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame
from harness import frame_rows
from harness.chart_binding import FrameColumns, every_series_selects
from harness.frame_rows import (
    FRAME_READ_SPAN,
    FrameRows,
    FrameUnread,
    Narrowed,
    PlacementFacts,
    PlacementQuery,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_PROVIDER, _KIND = "financingProvider", "financingProvider_party_kind"
_REF = {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "a" * 32}


def _frame(providers: int) -> Frame:
    """`providers` providers' aid to Kenya, each provider's 2024 value its
    number and 2023 value its reverse."""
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
            for number in range(providers)
            for period in ("2023", "2024")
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
    from one open of the frame, as the passes give them over the same rows. A
    cut that lists every provider the rows hold (twenty of the thirty the view
    counts) states no cut, and its select's period is read; a cut that leaves
    members out states its own. The covering select and the empty select,
    which list no dimension, so a bar chart draws them at every period, have
    none read. A chart whose period moves with the data is
    not cut."""
    frame = _frame(providers)
    store = _Store(frame)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: store)
    candidates = tuple(every_series_selects(type_="bar_chart", view=_VIEW))
    query = PlacementQuery(
        type="bar_chart", select={}, view=_VIEW, candidates=candidates, cuts=cuts, periods=True
    )

    facts = await frame_rows.placement_facts(_REF, query)

    held = FrameRows(frame=FrameColumns(frame), rank_positions=False)
    select = frame_rows.covering_selects(held, selects=candidates)[0]
    cut = frame_rows.plan_cut(
        held, type_="bar_chart", select=select, dimension=_PROVIDER, view=_VIEW, kinds=None
    )
    assert store.opens == 1
    assert isinstance(facts, PlacementFacts)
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
        frame_rows.drawn_period(held, select=cut.select) if cuts and whole else None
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
        within=within,
    )

    assert frame_rows.drawn_period(held, select={}, within=within) == at
    assert isinstance(cut, Narrowed)
    assert cut.cut is not None
    assert cut.cut.period == at
    assert sorted(cut.select[_PROVIDER]) == [f"donor/{number:02d}" for number in range(2, 10)]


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

    assert frame_rows.drawn_period(held, select={}, within=("2018/19", "2019/20")) == "2019/20"


def test_a_cut_along_a_named_compare_is_tried_beside_another_plural_dimension() -> None:
    """Thirty StatVars, each of one of three recipients, compared on a trend: with the
    compare named, the read tries the cut along it, though the recipients multiply the
    series too; with no compare, no one dimension multiplies and none is tried. The
    ranking reads members whose rows share every other coordinate, so this frame, whose
    recipients differ by StatVar, gives no ranking."""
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
        query=PlacementQuery(type="line_chart", select=select, view=view, compare="stat_var"),
    )
    unnamed = frame_rows._placement(
        held, query=PlacementQuery(type="line_chart", select=select, view=view)
    )

    assert (named.dimension, unnamed.dimension) == (("stat_var", 30), None)
    assert (named.cut, unnamed.cut) == (frame_rows.Unranked("not_ranked"), None)
