"""How `chart` keeps and orders the members of a frame whose plan ranks them, and what it
answers when the ranking or the frame's record cannot be read."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from common.apis.errors import LiveApisError
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.cuts import NO_RECORD, CardRecord
from harness.cards.frames.ranking import PlanRanking
from harness.public_mcp.ops.executor import OpResult
from harness.public_mcp.tools.chart.run import run_chart
from harness.studio.edit import decide

from .test_chart import (
    _MEMBERS,
    _WROTE,
    CAPS,
    DEU,
    GBR,
    Hold,
    _Answers,
    _growing,
    _NoCalls,
    _view,
    _write_of,
)
from .test_chart import held as held  # noqa: PLC0414 -- register the shared fixture

pytestmark = pytest.mark.usefixtures("native_readers")

_CAP = CAPS["ranked_bar"]
_OVER = _MEMBERS[: _CAP + 6]


def _plan(monkeypatch: pytest.MonkeyPatch, answer: PlanRanking | Exception | None) -> None:
    """`answer` as the ranking dfo-apis' definitions state for the frame `DEU`."""

    async def plan_ranking(frame: FrameRef) -> PlanRanking | None:
        assert frame == FrameRef(**DEU)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(frame_rows, "plan_ranking", plan_ranking)


async def _ranked_bar(members: list[str], **arguments: Any) -> tuple[OpResult, _Answers]:
    executor = _Answers(
        describe_frame=[_view(members, coverage=["2022", "2022"])], write_component=[_WROTE]
    )
    return await run_chart(
        {"frame_ref": DEU, "recipe": "ranked_bar", **arguments}, executor
    ), executor


@pytest.mark.parametrize("members", [_OVER, _MEMBERS[:5]], ids=["over-the-cap", "under-the-cap"])
@pytest.mark.parametrize("direction", ["ascending", "descending", None])
async def test_a_ranked_bar_keeps_and_orders_the_members_its_plan_puts_first(
    held: Hold, monkeypatch: pytest.MonkeyPatch, direction: Any, members: list[str]
) -> None:
    """The largest are drawn first for a plan that ranks none."""
    await held(DEU, _growing(members, ["2022"]))
    _plan(
        monkeypatch,
        direction and PlanRanking(column="provider", direction=direction, ranked_column="provider"),
    )

    result, executor = await _ranked_bar(members)

    assert result.ok, result.text
    intent = _write_of(executor)["intent"]
    assert intent["order"]["direction"] == (direction or "descending")
    if members is _OVER:
        lowest = direction == "ascending"
        kept = members[:_CAP] if lowest else members[-_CAP:]
        assert sorted(intent["select"]["financingProvider"]) == kept
        words = f"the {_CAP} {'smallest' if lowest else 'largest'} of the {len(members)}"
        assert words in result.text


async def test_a_bar_of_another_value_keeps_the_members_its_plans_values_rank_first(
    held: Hold, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan ranked the lowest of the values another version holds, and this frame holds
    values that run the other way. The members come from that version, and the bars are in
    its direction."""
    ranked = _growing(_OVER, ["2022"])
    drawn = {member: {"2022": 100.0 - number} for number, member in enumerate(_OVER)}
    await held(GBR, ranked)
    await held(DEU, drawn)
    _plan(
        monkeypatch,
        PlanRanking(
            column="provider",
            direction="ascending",
            ranked_column="provider",
            ranked_frame=FrameRef(**GBR),
        ),
    )

    result, executor = await _ranked_bar(_OVER, title="Change")

    assert result.ok, result.text
    intent = _write_of(executor)["intent"]
    assert sorted(intent["select"]["financingProvider"]) == _OVER[:_CAP]
    assert intent["order"]["direction"] == "ascending"
    assert intent["title"] == (
        f"Change ({_CAP} of {len(_OVER)} in 2022, ranked by another measure)"
    )


@pytest.mark.parametrize("retryable", [True, False], ids=["for-now", "for-good"])
async def test_a_ranking_that_cannot_be_read_refuses_only_where_a_repeat_can_read_it(
    held: Hold, monkeypatch: pytest.MonkeyPatch, retryable: bool
) -> None:
    """A chart drawn while the ranking is unread could keep other members, so it is refused
    to be drawn again. A definition that is gone leaves no ranking, and the largest are
    drawn first."""
    await held(DEU, _growing(_OVER, ["2022"]))
    status, code = (503, "service_unavailable") if retryable else (404, "dataset_unknown")
    _plan(
        monkeypatch,
        LiveApisError(status=status, code=code, detail="unread", retryable=retryable),
    )

    result, executor = await _ranked_bar(_OVER)

    if retryable:
        assert result.refusal is not None
        assert (result.refusal["code"], result.refusal["retry_mode"]) == (
            "service_unavailable",
            "retry_after_delay",
        )
        assert "write_component" not in executor.tools()
    else:
        assert result.ok, result.text
        assert _write_of(executor)["intent"]["order"]["direction"] == "descending"


class _UnreadStore(InMemoryMaterialisationStore):
    """A store whose backend fails every read of a mint record."""

    async def get_mint_record(self, ref: FrameRef) -> Any:
        raise OSError("the store is down")


async def test_a_chart_of_a_frame_whose_record_went_unread_calls_no_child() -> None:
    set_store(_UnreadStore())
    executor = _Answers()
    arguments: Mapping[str, Any] = {"frame_ref": DEU, "recipe": "ranked_bar"}
    try:
        result = await run_chart(arguments, executor)
    finally:
        set_store(None)

    assert result.refusal is not None
    assert (result.refusal["code"], result.refusal["retry_mode"]) == (
        "service_unavailable",
        "retry_after_delay",
    )
    assert executor.calls == []


async def test_a_user_who_removes_a_charts_order_gets_none_until_they_pick_one(
    held: Hold, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Studio records the choice, so a later change of the chart's type names no order
    either, though the plan ranks its members."""
    members = _MEMBERS[:5]
    await held(DEU, _growing(members, ["2022"]))
    _plan(
        monkeypatch,
        PlanRanking(column="provider", direction="ascending", ranked_column="provider"),
    )
    _, executor = await _ranked_bar(members)
    stored = _write_of(executor)["intent"]
    view = _view(members, coverage=["2022", "2022"]).structured_content

    async def edited(
        card: dict[str, Any], change: dict[str, Any], record: CardRecord
    ) -> decide.EditDecided:
        retyped = "type" in change
        draft = {**card, **change} if retyped else change
        edit = await decide.decided_edit(
            _NoCalls(),  # ty: ignore[invalid-argument-type] -- an edit that makes no call
            component_id="cmp_1",
            stored=card,
            edit=decide.drafted_edit(
                card,
                patch=None if retyped else draft,
                recreate=draft if retyped else None,
                record=record,
            ),
            drafted=draft,
            recreate=retyped,
            viewed={"outcome": "ok", "view": view},
            write_deadline_s=60.0,
            record=record,
        )
        assert isinstance(edit, decide.EditDecided), edit
        return edit

    removed = await edited(stored, {"order": None}, NO_RECORD)
    assert "order" not in removed.written
    assert removed.record.chosen_order == "unordered"

    retyped = await edited(
        removed.written, {"type": "table"}, CardRecord.from_json(removed.record.as_json())
    )
    assert "order" not in retyped.written
    assert retyped.record.chosen_order == "unordered"
