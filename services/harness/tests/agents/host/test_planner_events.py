"""The records the planner stores equal the conversation's stored expectation.

Each conversation runs on one script of a scripted google-genai client, through
the served planner (`tests.support.agents.planner_host.served_planner`) as `tests.test_planner_node`
runs it. The planner serves the real `ask_user` and `get_skill`, and a `plan` call
the server refuses. Each stored turn is then checked against the conversation's
stored expectation (`tests.support.agents.planner_expectations`) on what its readers read: what
`session_steps` reads from the turn's transcript, and its state.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import pytest
from google.genai import types
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.planner.call import Step
from harness.agents.planner.prompt.declaration import PLAN_NAME
from harness.agents.planner.session import ASKED_CALL_ID, PLANNER_ASK_PAUSE, session_steps
from harness.agents.planner.tools import ASK_ACCEPTED
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSurface
from harness.plan.texts import PLANNER_ASK
from harness.turn import transcript
from harness.turn.store import AgentRecord
from testkit.harness.scripted_genai import (
    Reply,
    ScriptedGenai,
    call_part,
    reply,
    text_part,
    thought_part,
    usage_metadata,
)

from ...support.agents.planner_expectations import expect, expectation_name
from ...support.agents.planner_host import PlannerHarness, ask_call, planner_calls, served_planner
from ...support.agents.planner_node import (
    steps,
)
from ...support.agents.session_events import (
    model_response,
    one_answer,
    tool_answers,
    tool_call,
    turn_pause,
    user_answer,
)

_QUESTION = "How much aid did Ghana receive?"
_USAGE = usage_metadata(prompt=120, cached=40, candidates=9, thoughts=4)
# A program the server refuses: it reads a spec no reading holds.
_UNREAD = {"steps": [{"id": "x", "op": "read", "spec": "spec_" + "0" * 32}]}


# --- The tools the planner serves ----------------------------------------------------


@dataclass
class _Skills:
    """A tool surface serving `get_skill`: each page's text, after its delay. It
    lists no tools, so a translation the adapter runs finds no schema."""

    delays: Mapping[str, float]
    # Set when a call of the page `stuck` begins, which then waits for ever.
    started: asyncio.Event = field(default_factory=asyncio.Event)

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: Any, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        del op, on_progress
        skill = str(arguments["skill_id"])
        if skill == "stuck":
            self.started.set()
            await asyncio.Event().wait()
        await asyncio.sleep(self.delays.get(skill, 0.0))
        return ToolCallResult(is_error=False, text=f"The {skill} page.")


# --- One conversation -------------------------------------------------


@dataclass
class _Stored:
    """The turn an entry left, as the turn loop stores it."""

    records: list[AgentRecord]
    state: dict[str, Any]


async def _conversation(adapter: PlannerAdapter, *, stop: asyncio.Event | None = None) -> _Stored:
    """Run one planner entry of `adapter` in a turn of its own, and read the
    stored turn. With `stop`, the entry is cancelled once it is set, as the
    hanging tool sets it."""
    harness = PlannerHarness()
    entry = harness.run(adapter, message=_QUESTION, question=_QUESTION, readings=[])
    if stop is not None:
        running = asyncio.create_task(entry)
        await asyncio.wait_for(stop.wait(), timeout=5)
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running
    else:
        await entry
    return _Stored(records=await harness.records(), state=dict(await harness.state()))


async def _on(
    replies: Sequence[Reply],
    *,
    delays: Mapping[str, float] | None = None,
    stop: bool = False,
) -> _Stored:
    """The entry on `replies` through the served planner over a surface that serves
    `get_skill`. With `stop`, a read of the page `stuck` hangs and the entry is
    cancelled once it has begun."""
    scripted = ScriptedGenai(replies)
    surface = cast(ToolSurface, _Skills(delays or {}))
    adapter = served_planner(scripted, surface=surface)
    started = cast(_Skills, surface).started if stop else None
    return await _conversation(adapter, stop=started)


# --- What is compared ------------------------------------------------------------------


async def _assert_expected(request: pytest.FixtureRequest, stored: _Stored) -> None:
    """Assert that `stored` equals the stored expectation of the test `request` runs.
    The expectation's `events`, the session's own, and `frames`, Studio's of them,
    are not read."""
    expect(
        expectation_name(request),
        {"steps": steps(stored.records), "state": stored.state},
        unread=("events", "frames"),
    )


def _planner_records(stored: _Stored) -> list[AgentRecord]:
    return [record for record in stored.records if record.agent == "planner"]


# --- The conversations ----------------------------------------------------------------


def _ask(id: str) -> types.Part:
    return ask_call("Which donor do you mean?", id=id)


def _refused_plan(id: str, **args: Any) -> types.Part:
    return call_part(PLAN_NAME, {**_UNREAD, **args}, id=id)


def _skill(id: str, skill_id: str) -> types.Part:
    return call_part("get_skill", {"skill_id": skill_id}, id=id)


def _text() -> Reply:
    return reply(text_part("No plan answers this."), usage=_USAGE)


_CONVERSATIONS: dict[str, list[Reply]] = {
    "refused-plan": [reply(_refused_plan("p1"), usage=_USAGE), _text(), _text()],
    "accepted-ask": [reply(_ask("a1"), usage=_USAGE)],
    "skill-then-ask": [
        reply(_skill("s1", "oda-dac2a"), usage=_USAGE),
        reply(_ask("a1"), usage=_USAGE),
    ],
    "ask-beside-plan": [reply(_ask("a1"), _refused_plan("p1"))],
    "text-and-no-call": [_text(), _text()],
    "thought-parts": [
        reply(
            thought_part("Unsigned summary.", signature=None),
            text_part("Planning."),
            thought_part("Signed.", signature=b"sig-1"),
            _ask("a1"),
            usage=_USAGE,
        )
    ],
}


@pytest.mark.parametrize("conversation", list(_CONVERSATIONS))
async def test_a_conversation_stores_the_session_its_readers_read(
    conversation: str, request: pytest.FixtureRequest
) -> None:
    stored = await _on(_CONVERSATIONS[conversation])

    assert _planner_records(stored), "the planner stored no record"
    await _assert_expected(request, stored)


async def test_a_thought_only_response_is_stored_as_one_event(
    request: pytest.FixtureRequest,
) -> None:
    stored = await _on(
        [
            reply(thought_part("Only thinking.", signature=None)),
            reply(thought_part("Only thinking.", signature=None)),
        ]
    )

    await _assert_expected(request, stored)
    assert len(_planner_records(stored)) == 2


async def test_a_stop_while_calls_run_stores_nothing_of_their_response() -> None:
    """A Stop while one call of a response hangs closes the turn as the last
    boundary stored it: neither that call's writes nor those of the call beside
    it that answered, nor the response before them, nor any record of the run."""
    stored = await _on(
        [
            reply(_skill("s1", "oda-dac2a")),
            reply(_skill("s2", "oda-dac2a"), _skill("h1", "stuck")),
        ],
        stop=True,
    )

    assert _planner_records(stored) == []
    assert stored.state == {}


# The id a call without one is read under, in place of the random part drawn for it.
_DRAWN_CALL_ID = "adk-<drawn>"


async def test_calls_without_ids_get_ids_starting_adk(request: pytest.FixtureRequest) -> None:
    """Gemini may send a call without an id. The planner's model
    (`harness.agents.models.gemini_wire`) gives it one starting `adk-`, so the stored turn
    differs between runs only in the random part of the id, which is read as
    `_DRAWN_CALL_ID`."""
    stored = await _on([reply(call_part("ask_user", _ask("a1").function_call.args))])  # type: ignore[union-attr]

    (drawn,) = _call_ids(stored)
    assert drawn.startswith("adk-")
    renamed = [_renamed(record, drawn, _DRAWN_CALL_ID) for record in stored.records]
    state = json.loads(json.dumps(stored.state).replace(drawn, _DRAWN_CALL_ID))
    await _assert_expected(request, _Stored(records=renamed, state=state))


def _call_ids(stored: _Stored) -> list[str]:
    return [call.get("id") or "" for call in planner_calls(stored.records)]


def _renamed(record: AgentRecord, old: str, new: str) -> AgentRecord:
    body = json.loads(json.dumps(record.body).replace(old, new))
    return AgentRecord(agent=record.agent, kind=record.kind, body=body)


def test_the_answer_to_a_planner_pause_answers_the_ask_the_pause_names() -> None:
    """Two accepted asks precede the pause, which put the first to the user,
    as the pause on a re-offered stored ask does: the answer is the first
    call's, whichever ask came last."""
    first = {"message": "Which source did you mean?"}
    picked = one_answer({"spec_id": "oda"})
    later = {"message": "Which year did you mean?"}
    records = [
        transcript.user_message(_QUESTION),
        model_response(tool_call("a1", PLANNER_ASK, first), tool_call("a2", PLANNER_ASK, later)),
        tool_answers(("a1", PLANNER_ASK, ASK_ACCEPTED), ("a2", PLANNER_ASK, ASK_ACCEPTED)),
        turn_pause(PLANNER_ASK_PAUSE, "int_1", {**first, ASKED_CALL_ID: "a1"}),
        user_answer("int_1", picked),
    ]

    *_, answered = session_steps(records)

    assert answered == Step("answer", "a1", first, {"result": picked}, record=4)
