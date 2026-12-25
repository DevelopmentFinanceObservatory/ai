"""The plan card opens with what the plan could not put in the prices the user asked for."""

from __future__ import annotations

import pytest
from harness.pipeline.surface.context import current_user_message
from harness.turn.node import Next

from ...support.agents.minimal_planner import _Turn
from ...support.agents.planner_entry import MALAWI, MALAWI_PROGRAM


@pytest.mark.parametrize(
    ("words", "told"),
    [("in constant 1950 US dollars", True), ("in current US dollars", False)],
)
async def test_the_card_says_which_prices_asked_for_the_plan_is_not_in(
    words: str, told: bool
) -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    token = current_user_message.set(f"{turn.task.question} {words}")
    try:
        done = await turn.run()
    finally:
        current_user_message.reset(token)

    assert isinstance(done, Next) and done.label == "ok", done
    assert ("1950" in done.output.get("refusal_note", "")) is told
