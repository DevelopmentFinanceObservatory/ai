"""The orchestrator's `plan` tool, which hands the question to the planner."""

from __future__ import annotations

from types import FunctionType
from typing import TYPE_CHECKING, Any

from harness.tools.asks import (
    AskedOutput,
    LeftOutPart,
    ask_breakdowns,
    asks_across_years,
    asks_refusal,
    breakdowns_missing,
    parts_left_out,
    pend,
)
from harness.tools.budgets import spend
from harness.tools.call import OrchestratorCall
from harness.turn.slots.asks import PendingPlan
from harness.turn.slots.keys import (
    ORCHESTRATOR_GIVEN_BACK_ASKS_SLOT,
)

if TYPE_CHECKING:
    from harness.tools.build import ToolContext


def build_plan(ctx: ToolContext) -> FunctionType:
    """The orchestrator's `plan` tool over `ctx`."""

    def plan(
        brief: str,
        asks: list[AskedOutput],
        left_out: list[LeftOutPart],
        call: OrchestratorCall,
    ) -> dict[str, Any]:
        """Hand a question to the planner, which builds a plan that
        constructs the answer from the data. The user approves the plan
        before it runs.

        `brief` is the whole question in full: every measure and place, and
        the period the user named. When the user named none, say so, with
        the year you chose if you chose one. The years a source holds are
        not the question's period. `asks` lists each output the user asked
        for, one per entry, in the user's terms: a number, a ranking, a
        chart, a comparison; at least one and at most six, each one short line. One figure
        the user asked for across several years is an ask of its own that
        sets `across_years`: "the total between 2010 and the latest" is one
        cumulative number beside the yearly figures. A view added to help
        read the answer is not an ask. The planner answers or declines each
        ask, so an output left off the list can drop out of the plan
        unnoticed.
        Each ask is `{"text", "by", "over", "across_years"}`. Every party a
        search this turn held open goes in some ask's `by` or `over`, and the
        plan keeps the parties each ask lists in `by` together in one output.
        `left_out` lists each part of the user's question no ask covers, such
        as one search found no data for, and is empty when the asks cover the
        whole question. The plan card tells the user of each before they
        approve. A search you made to explore is no part of the question.
        End your turn after calling it; the plan's result comes back as this
        call's result.
        """
        pinned = ORCHESTRATOR_GIVEN_BACK_ASKS_SLOT.read(call.state)
        if pinned and pinned.get("asks"):
            # The call `plan_done` gave back after a stop may change the brief
            # only, so the plan keeps the stopped plan's asks in the words the
            # user asked them in, and the asks sent here are not read. The parts
            # the stopped plan's call left out stand too.
            spent = spend(call, "plan")
            if spent:
                return spent
            return pend(call, PendingPlan.model_validate({**pinned, "brief": brief}))
        texts = [ask.text for ask in asks]
        refused = asks_refusal(texts) or breakdowns_missing(call, asks)
        if refused:
            return refused
        spent = spend(call, "plan")
        if spent:
            return spent
        return pend(
            call,
            PendingPlan(
                brief=brief,
                asks=[text.strip() for text in texts],
                ask_breakdowns=ask_breakdowns(asks),
                asks_across_years=asks_across_years(asks),
                left_out=parts_left_out(call.state, left_out),
            ),
        )

    return plan
