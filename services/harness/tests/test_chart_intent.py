"""`harness.chart_intent.decide` on Studio's side, over the frames the parity test
charts (`test_chart_intent_parity`), one test for each rule the two surfaces are to
share (`chart_parity`'s divergences): an unbound select over the cap is cut, a
listed select over the cap is cut to its largest members, an unbound select over
the cap on a period that moves is written uncut, and a headline states no change.
Each test pins the card Studio decides, so a change to one of these rules changes
its test here. A revise is decided by `harness.studio_edit`.

The frames' rows are read as Studio reads them (`orchestrator_tools._decided`, which
runs each read `decide` asks for), with dfo-apis' replies replayed."""

from __future__ import annotations

import json
from typing import Any

from harness import orchestrator_tools
from harness.chart_intent import (
    ChartFacts,
    ChartIntent,
    ChartRequest,
    Placement,
    Reads,
    decide,
    latest_window,
)
from harness.graph.state import ORCHESTRATOR_FRAMES_KEY, stored_mapping

from .chart_parity import surfaces
from .chart_parity_platform import Platform, platform
from .test_chart_intent_parity import ROWS, _frame, _requests

__all__ = ["platform"]

_LARGEST_FIRST_2024 = {"by": "value", "direction": "descending", "period": "2024"}


async def _studio_decides(row_id: str, platform: Platform) -> tuple[ChartIntent, dict[str, Any]]:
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
    assert isinstance(decided, ChartIntent), decided
    return decided, select


async def test_an_unbound_select_over_the_cap_is_cut_and_ordered_at_the_cut(
    platform: Platform,
) -> None:
    """Kenya's 143 donors on a line chart are cut to the eight largest
    at 2024, the period most of them hold, and ordered there."""
    decided, _ = await _studio_decides("open-trend-all", platform)

    assert decided.cut is not None
    assert (len(decided.select["financingProvider"]), decided.cut.period) == (8, "2024")
    assert decided.order == _LARGEST_FIRST_2024


async def test_a_listed_select_over_the_cap_is_cut_to_the_largest_listed(
    platform: Platform,
) -> None:
    """Ten listed donors on a line chart are cut to the eight largest of them,
    where the shared rule refuses naming the cap."""
    decided, select = await _studio_decides("open-trend-over", platform)

    listed = set(select["financingProvider"])
    drawn = decided.select["financingProvider"]
    assert set(drawn) < listed
    assert sorted(drawn) == [
        "country/CAN",
        "country/DEU",
        "country/DNK",
        "country/FRA",
        "country/GBR",
        "country/JPN",
        "country/SWE",
        "country/USA",
    ]
    assert decided.order == _LARGEST_FIRST_2024


async def test_an_unbound_select_over_the_cap_on_a_moving_period_is_written_uncut(
    platform: Platform,
) -> None:
    """A chart of the latest four periods is not cut, since a pick made today
    would not follow it, and its select is written as asked, where the shared rule
    refuses before the write."""
    decided, select = await _studio_decides("open-trend-all-relative", platform)

    assert (decided.select, decided.cut, decided.order) == (select, None, None)
    assert decided.window == latest_window(4)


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
