"""`harness.frame_rows`: one read of a frame gives a chart's placement facts,
and every read runs inside a span stating what it read."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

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
