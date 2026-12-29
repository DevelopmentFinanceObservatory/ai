"""What `make_charts` says of a card cut by a ranking of another value than it draws."""

from __future__ import annotations

import json

import pytest
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from dfo_frame_grammar import Frame
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.cuts import CardRecord
from harness.cards.frames.ranking import PlanRanking
from harness.turn.slots.frames import frame_id_for, register_frames

from ..support.runner_frames import hold_root
from .test_orchestrator_tools import FakeExecutor, _intents, _tools

pytestmark = pytest.mark.usefixtures("native_readers")

_DRAWN = {"spec_id": "spec_" + "d" * 32, "content_version": "cv_" + "d" * 32}
_RANKED = {"spec_id": "spec_" + "e" * 32, "content_version": "cv_" + "e" * 32}


def _frame(values: dict[str, dict[str, float]]) -> Frame:
    """Each member's 2024 value in each unit `values` gives."""
    return Frame.build(
        role_keys=["financingProvider", "financingProvider_party_kind"],
        rows=[
            {
                "stat_var": "dcid:aid",
                "financingProvider": member,
                "financingProvider_party_kind": "party",
                "time_period": "2024",
                "value": value,
                "unit": unit,
            }
            for unit, by_member in values.items()
            for member, value in by_member.items()
        ],
    )


async def test_charts_of_a_ranked_frame_keep_and_order_its_members_by_the_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan ranks 53 providers by the change of their aid, lowest first, and joins the
    percent change beside it. The one that fell the most has the highest percent change. A
    chart of either value keeps the members the ranking puts first, and the one of the
    other value says so. A chart asked for largest first keeps the highest, and only its
    card records an order its user chose."""
    members = [f"donor/{number:02d}" for number in range(53)]
    change = {member: float(number - 15) for number, member in enumerate(members)}
    percent = {member: float(20 - number) for number, member in enumerate(members)}
    store = InMemoryMaterialisationStore()
    for pair, values in (
        (_DRAWN, {"USDollar": change, "Percent": percent}),
        (_RANKED, {"USDollar": change}),
    ):
        ref = FrameRef(**pair)
        trace = MaterialisationTrace(
            upstream_trace={"graph_revision": "rev_test", "facets": []}, **pair
        )
        await hold_root(store, ref, frame=_frame(values), trace=trace)

    async def ranking(ref: FrameRef) -> PlanRanking:
        assert ref == FrameRef(**_DRAWN)
        return PlanRanking(
            column="provider",
            direction="ascending",
            ranked_column="provider",
            ranked_frame=FrameRef(**_RANKED),
        )

    monkeypatch.setattr(frame_rows, "plan_ranking", ranking)
    view = {
        "dimensions": [
            {"name": "stat_var", "values": ["dcid:aid"], "plural": False, "total_count": 1},
            {"name": "financingProvider", "values": members, "plural": True, "total_count": 53},
            {"name": "unit", "values": ["USDollar", "Percent"], "plural": True, "total_count": 2},
        ],
        "period_grain": "year",
        "coverage": ["2024", "2024"],
    }
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    register_frames(ctx.state, [(_DRAWN, view, None)])
    chart = {"frame": frame_id_for(_DRAWN), "type": "bar_chart", "title": "Change"}
    dollars, percents = ({"select_json": json.dumps({"unit": u})} for u in ("USDollar", "Percent"))
    asked = [dollars, percents, {**dollars, "order": "largest_first"}]

    set_store(store)
    try:
        result = await tools["make_charts"]([chart | one for one in asked], ctx)
    finally:
        set_store(None)

    intents = _intents(executor)
    assert [intent["title"] for intent in intents] == [
        "Change (24 lowest of 53 in 2024)",
        "Change (24 of 53 in 2024, ranked by another measure)",
        "Change (24 highest of 53 in 2024)",
    ], result
    assert [intent["order"]["direction"] for intent in intents] == [
        "ascending",
        "ascending",
        "descending",
    ]
    lowest, other, largest = (intent["select"]["financingProvider"] for intent in intents)
    assert lowest == other == members[:24]
    assert largest == members[:28:-1]
    records = [
        CardRecord.from_json(card.get("record"))
        for card in ctx.state["orchestrator:drawn_cards"]["drawn"].values()
    ]
    assert [record.chosen_order for record in records] == [None, None, "descending"]
    notes = [one["note"] for one in result["charts"]]
    assert "24 lowest" in notes[0]
    assert "ranks another value than this card shows, lowest first" in notes[1]
    assert "24 highest" in notes[2]
