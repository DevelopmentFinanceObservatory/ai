"""The tools' call budgets, and the pending action a hand-off records."""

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


# Calls one turn may make of each orchestrator tool. A failed plan gives its call back once.
#
# `make_charts_failed` counts the calls that drew nothing since a frame last reached the turn. Each
# clear costs a spent `fetch` or a plan hand-back, so a turn makes at most 33 such calls.
# `invalid_arguments` counts refused malformed calls, which spend nothing of the tool's budget.
BUDGETS = {
    # The first search and its repairs.
    "search": MAX_PARTS + 2,
    "fetch": 6,
    "make_charts": 5,
    "make_charts_failed": 3,
    "ask_user": 2,
    "plan": 1,
    "get_skill": 2,
    # A file a skill links, or the next page of a long one.
    "get_skill_file": 4,
    # The catalogue, one retry, and one dataset's documentation.
    "sources": 3,
    "recall": 3,
    # The canvas listing.
    "recall_canvas": 2,
    "remove_cards": 3,
    "invalid_arguments": 3,
}
DOWNLOAD_BUDGETS = {**BUDGETS, "fetch": 1, "plan": 0}
# A chip's data is fetched by `seed`, so such a turn neither searches nor plans.
APPLY_CHOICE_BUDGETS = {**BUDGETS, "search": 0, "plan": 0}


def turn_budgets(state: Any) -> dict[str, int]:
    if APPLY_CHOICE_SLOT.read(state):
        return APPLY_CHOICE_BUDGETS
    return DOWNLOAD_BUDGETS if state.get("surface") == "download" else BUDGETS


def count_call(state: Any, tool: str) -> None:
    """Synchronous, so that no other tool call runs between a check of a budget and the change."""
    calls = dict(ORCHESTRATOR_CALLS_SLOT.read(state))
    calls[tool] = int(calls.get(tool, 0)) + 1
    ORCHESTRATOR_CALLS_SLOT.write(state, calls)


def give_plan_for_answer(state: Any) -> None:
    """Give the turn's plan call back for an answer of the user to `ask_user`, which may settle on
    what only a plan can do. `ask_user`'s budget bounds how often.
    """
    calls = dict(ORCHESTRATOR_CALLS_SLOT.read(state))
    if calls.get("plan"):
        ORCHESTRATOR_CALLS_SLOT.write(state, {**calls, "plan": 0})


def pending_action(state: Any) -> PendingAsk | PendingPlan | None:
    raw = ORCHESTRATOR_PENDING_SLOT.read(state)
    return _PENDING_ACTION.validate_python(raw) if raw else None
