"""Planner-node test builders: the planner entry runner, streamed replies and question parts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from google.genai import types
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.planner.prompt.declaration import PLAN_NAME
from harness.agents.planner.session import session_steps
from harness.agents.planner.translate.tool import Translate
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.store import AgentRecord
from testkit.harness.scripted_genai import (
    Reply,
    Request,
    ScriptedGenai,
    call_part,
    reply,
    text_part,
    thought_part,
    usage_metadata,
)
from testkit.harness.turn_driver import numbered_call_ids as _numbered_call_ids

from .planner_host import PlannerHarness, ask_call, served_planner

# The planner model the tests name.
MODEL = "gemini-3.8-flash"


# Gemini signs the first function call of a response it thought before.
SIGNED = b"scripted-signature"


USAGE = usage_metadata(prompt=120, cached=40, candidates=9, thoughts=4)


QUESTION = "kenya debt"


# A program the server refuses: it reads a spec no reading holds.
UNREAD = {"steps": [{"id": "x", "op": "read", "spec": "spec_" + "0" * 32}]}


_TEXT = "No plan."


def refused_plan(id: str, *, signature: bytes | None = SIGNED) -> types.Part:
    """A `plan` call the server refuses."""
    return call_part(PLAN_NAME, UNREAD, id=id, signature=signature)


def ask_part(id: str) -> types.Part:
    """The planner's `ask_user` call putting one question to the user."""
    return ask_call("Which source did you mean?", id=id)


def texts(count: int = 2) -> list[Reply]:
    """The replies of a model that answers in text alone, which the planner sends
    again once before it ends the run."""
    return [reply(text_part(_TEXT), usage=USAGE) for _ in range(count)]


@dataclass
class Entry:
    """What an entry's runs answered, sent and left: the turn's transcript and state."""

    outputs: list[dict[str, Any] | None]
    requests: list[Request]
    records: list[AgentRecord]
    state: dict[str, Any]
    # The events the entry's runs emitted.
    emitted: list[Any]


async def run_planner_entry(
    replies: Sequence[Reply],
    runs: Sequence[Mapping[str, Any]] = ({},),
    *,
    budget: Callable[[], TurnBudget] | None = None,
    translate: Translate | None = None,
    surface: ToolSurface | None = None,
    then: Callable[[PlannerAdapter, PlannerHarness], Any] | None = None,
) -> Entry:
    """Run `runs` in one turn on one adapter of the served planner, the call ids the
    planner's model draws numbered (`_numbered_call_ids`)."""
    scripted = ScriptedGenai(replies)
    adapter = served_planner(scripted, translate=translate, surface=surface)
    harness = PlannerHarness()
    outputs: list[dict[str, Any] | None] = []
    with _numbered_call_ids():
        for arguments in runs:
            kwargs = {"question": QUESTION, "readings": [], **arguments}
            token = current_turn_budget.set(budget() if budget is not None else None)
            try:
                outputs.append(await harness.run(adapter, **kwargs))
            finally:
                current_turn_budget.reset(token)
        if then is not None:
            outputs.append(await then(adapter, harness))
    return Entry(
        outputs=outputs,
        requests=scripted.requests,
        records=await harness.records(),
        state=dict(await harness.state()),
        emitted=harness.emitted,
    )


def steps(records: Sequence[AgentRecord]) -> list[dict[str, Any]]:
    """The steps `session_steps` reads from `records`, each by its fields."""
    return [step._asdict() for step in session_steps(records)]


# Replies streamed over several chunks, as Gemini streams every call.
STREAMED = {
    "thought-then-signed-call": Reply(
        chunks=[
            [thought_part("Weighing the debt sources.", signature=None)],
            [call_part(PLAN_NAME, UNREAD, id="p1", signature=SIGNED)],
            [],
        ],
        usage=USAGE,
    ),
    "text-over-three-chunks": Reply(
        chunks=[
            [text_part("I will ")],
            [text_part("plan ")],
            [text_part("the debt.")],
            [call_part(PLAN_NAME, UNREAD, id="p1", signature=SIGNED)],
        ],
        usage=USAGE,
    ),
    "thoughts-text-and-call": Reply(
        chunks=[
            [thought_part("Weighing the sources", signature=SIGNED)],
            [thought_part(" and the years.", signature=None)],
            [text_part("Planning ")],
            [text_part("now.")],
            [call_part(PLAN_NAME, UNREAD, id="p1")],
            [],
        ],
        usage=USAGE,
    ),
}
