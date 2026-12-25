"""Turn budgets: the tools' call budgets and the pending action a hand-off records."""

from __future__ import annotations

from typing import Annotated, Any

from data_mcp.search.tool import MAX_PARTS
from pydantic import Field, TypeAdapter

from harness.turn.slots.asks import PendingAsk, PendingPlan
from harness.turn.slots.keys import (
    APPLY_CHOICE_SLOT,
    ORCHESTRATOR_CALLS_SLOT,
    ORCHESTRATOR_PENDING_SLOT,
)

_PENDING_ACTION = TypeAdapter(Annotated[PendingAsk | PendingPlan, Field(discriminator="kind")])


# Calls one turn may make of each of the orchestrator's tools
# (`harness.tools.build`). `search` counts every resolver call, `fetch`
# every dataset read; a plan is one per turn, a plan that failed gives it
# back once (`plan_done`) for a brief that avoids the failure, and each answer
# of the user to `ask_user` gives it back (`give_plan_for_answer`), so the choice
# they made can be carried out. `make_charts` counts
# the calls that drew at least one chart, `make_charts_failed` the calls that
# drew none since a frame last reached the turn. A registration that adds a
# frame id clears it (`register_frames`). Each clear costs a spent `fetch` or
# a plan hand-back (at most 4: the first, the one after a failure, and one for
# each of the 2 `ask_user` calls), so a turn makes at most 3 x (1 + 6 + 4) = 33
# calls that draw nothing.
# `invalid_arguments` counts the calls of any tool refused for malformed
# arguments, which spend nothing of the tool's own budget.
BUDGETS = {
    # The first search and its repairs.
    "search": MAX_PARTS + 2,
    "fetch": 6,
    "make_charts": 5,
    "make_charts_failed": 3,
    "ask_user": 2,
    "plan": 1,
    "get_skill": 2,
    # `get_skill` with a `path`: a file a skill links, or the next page of a long one.
    "get_skill_file": 4,
    # The catalogue of what DFO holds, one retry, and one dataset's documentation.
    "sources": 3,
    "recall": 3,
    # recall(part="canvas") with no component: the canvas listing.
    "recall_canvas": 2,
    "remove_cards": 3,
    "invalid_arguments": 3,
}
# The download surface fetches one dataset and never plans.
DOWNLOAD_BUDGETS = {**BUDGETS, "fetch": 1, "plan": 0}
# A turn applying a chip answers from the data `seed` fetched for it, so it
# neither searches nor plans.
APPLY_CHOICE_BUDGETS = {**BUDGETS, "search": 0, "plan": 0}


def turn_budgets(state: Any) -> dict[str, int]:
    """The calls this turn may make of each orchestrator tool:
    `APPLY_CHOICE_BUDGETS` on a turn applying a chip
    (`APPLY_CHOICE_STATE_KEY`), `DOWNLOAD_BUDGETS` on the download surface,
    `BUDGETS` otherwise. `state` is the turn's state."""
    if APPLY_CHOICE_SLOT.read(state):
        return APPLY_CHOICE_BUDGETS
    return DOWNLOAD_BUDGETS if state.get("surface") == "download" else BUDGETS


def count_call(state: Any, tool: str) -> None:
    """Count one more of `tool`'s calls this turn (`ORCHESTRATOR_CALLS_KEY`),
    reading the counts afresh. Synchronous, so no other tool call runs
    between a check of a budget and the change."""
    calls = dict(ORCHESTRATOR_CALLS_SLOT.read(state))
    calls[tool] = int(calls.get(tool, 0)) + 1
    ORCHESTRATOR_CALLS_SLOT.write(state, calls)


def give_plan_for_answer(state: Any) -> None:
    """Give the turn's plan call back for an answer of the user to `ask_user`. The
    answer is a new word of the user, and may settle on what only a plan carries out,
    after a plan already ran. `ask_user`'s own budget bounds how often. A turn whose
    budget allows no plan (`turn_budgets`) still makes none."""
    calls = dict(ORCHESTRATOR_CALLS_SLOT.read(state))
    if calls.get("plan"):
        ORCHESTRATOR_CALLS_SLOT.write(state, {**calls, "plan": 0})


def pending_action(state: Any) -> PendingAsk | PendingPlan | None:
    """The one action the agent's run recorded (`ORCHESTRATOR_PENDING_KEY`),
    or None. `state` is the turn's state."""
    raw = ORCHESTRATOR_PENDING_SLOT.read(state)
    return _PENDING_ACTION.validate_python(raw) if raw else None
