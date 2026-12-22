"""`POST /api/studio/resume` and `GET /api/studio/state`.

A client that leaves a running turn takes the drive with it: the stream's
owner cancels the segment, the closing write clears the lease, and the turn
stays open at its cursor. These tests leave a turn that way over the ASGI
interface, as a browser closing the page does, then read the conversation's
state and carry the turn on with `/resume`.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.moves import jev as jev_
from common.service.logging import JSON_FIELDS
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from google.genai import types
from harness.cards.units.moves import unit_move
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult
from harness.studio.routes import claim as claim_module
from harness.studio.routes import reads as reads_module
from harness.studio.routes import turn as turn_module
from harness.studio.routes.reads import _conversation_read, _read_status
from harness.studio.routes.resume import _answer_again, _carried_answer, _resume_refusal
from harness.studio.session_title import SESSION_TITLE_LOG
from harness.turn.conversation.pending import PendingInterrupt
from harness.turn.conversation.state import ConversationState, cut_words
from harness.turn.conversation.store.standing import (
    SegmentClose,
    Standing,
    StoredConversation,
    TurnMoved,
    TurnStanding,
    record_status,
    turn_standing,
)
from harness.turn.conversation.store.store import StudioStore
from harness.turn.segment import SEGMENT_TTL_S
from harness.turn.store import TurnStatus, TurnStore
from harness.wire.cards import CompositionManifest
from harness.wire.frames import TURN_INDEX_HEADER, MessageComplete
from harness.wire.requests import MAX_INTERRUPT_TEXT_CHARS, TextAnswer
from harness.wire.units import ApplyUnit, UnitChoice, UnitPrices
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.scripted import ScriptedPlannerModel, ScriptedSurface
from testkit.harness.scripted_tools import (
    CannedSearch,
    ask_user_call,
    chart,
    definite_envelope,
    fetch_call,
    make_charts_call,
    plan_call,
    search_call,
)
from testkit.harness.studio_routes import (
    AUTH,
    frame_for,
    orchestrator_app,
    stream,
    studio_client,
    turn_body,
)
from testkit.harness.turn_driver import CONVERSATION

from ...support.jev import Answer, is_about_the_title, title_scores
from ...support.studio.store_clock import StoreClock
from ...support.studio.studio_resume import (
    DEADLINE_S,
    decoded_frames,
    leave_once,
    post_then_leave,
    resume_body,
)

WIRE_FIXTURES = Path(__file__).parents[2] / "wire_fixtures" / "studio"

# The principal `AUTH`'s bearer token resolves to.
PRINCIPAL = "u_" + hashlib.sha256(b"test-token").hexdigest()[:16]


def _text(text: str) -> types.Part:
    return types.Part.from_text(text=text)


class _HangOnce:
    """A search that hangs on its first call, as a slow upstream does while
    the client leaves, and refuses any later one."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        if self.entered.is_set():
            raise AssertionError("the resumed turn searched again")
        self.entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class _StepHangsOnce(ScriptedSurface):
    """`ScriptedSurface`, but the first plan step's call hangs until the
    client leaves; every later call answers as `ScriptedSurface` does."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if not self.entered.is_set():
            self.entered.set()
            await asyncio.Event().wait()
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


async def _state(client: httpx2.AsyncClient, **params: Any) -> httpx2.Response:
    return await client.get(
        "/api/studio/state",
        params={"conversation_id": CONVERSATION, **params},
        headers=AUTH,
    )


def _events(frames: list[dict[str, Any]]) -> list[str]:
    return [frame["event"] for frame in frames]


async def test_a_resume_carries_a_turn_its_client_left_on_to_its_pause(
    pg_engine: AsyncEngine,
) -> None:
    """The client leaves while the turn's first search hangs. The turn stays
    running with no lease, and the state read says so. `/resume` runs the
    node at the cursor again and the turn reaches its plan card, which the
    state read then returns as the open pause, with the frames it was sent
    as."""
    searching = _HangOnce()
    app, _ = orchestrator_app(
        search_call("aid to Kenya"), plan_call("q with forks"), resolver=searching, engine=pg_engine
    )

    left = await leave_once(app, "/api/studio/turn", turn_body("q with forks"), searching.entered)
    assert "plan.proposed" not in _events(left)

    async with studio_client(app) as client:
        before = await _state(client, since=0)
        assert before.status_code == 200
        assert before.json()["turn"] == {
            "index": 1,
            "status": "running",
            "trace_id": before.json()["turn"]["trace_id"],
            "user_message": "q with forks",
            "lease_live": False,
        }
        assert "pause" not in before.json()

        resumed = await stream(client, "/api/studio/resume", resume_body(1))
        assert _events(resumed)[-1] == "plan.proposed"
        plan = resumed[-1]

        after = (await _state(client, since=0)).json()

    assert after["turn"]["status"] == "paused"
    assert after["turn"]["trace_id"] == before.json()["turn"]["trace_id"]
    assert after["pause"]["interrupt_id"] == plan["interrupt_id"]
    assert after["pause"]["kind"] == "plan"
    assert after["pause"]["frames"][-1] == plan
    assert after["closed_since"] == []


async def test_a_resume_drops_the_answer_its_departed_client_left_resuming(
    pg_engine: AsyncEngine,
) -> None:
    """The client approves the plan and leaves while its first step runs,
    which keeps the answered entry resuming. `/resume` marks it under its
    own segment, so the turn's close drops it, and the turn's reply reaches
    the state read."""
    surface = _StepHangsOnce()
    app, _ = orchestrator_app(
        plan_call("q with forks"),
        _text("Planned and run."),
        tool_surface=surface,
        engine=pg_engine,
    )
    async with studio_client(app) as client:
        first = await stream(client, "/api/studio/turn", turn_body("q with forks"))
    plan = first[-1]
    assert plan["event"] == "plan.proposed"

    await leave_once(
        app,
        "/api/studio/interrupt",
        {
            "kind": "interrupt.response",
            "schema_version": 1,
            "conversation_id": CONVERSATION,
            "interrupt_id": plan["interrupt_id"],
            "decision": "approve",
        },
        surface.entered,
    )

    async with studio_client(app) as client:
        resumed = await stream(client, "/api/studio/resume", resume_body(1))
        read = (await _state(client, since=0)).json()

    assert _events(resumed)[-1] == "done"
    assert read["turn"]["status"] == "done"
    assert read["closed_since"][0]["reply"].startswith("Planned and run.")
    stored = await StudioStore(pg_engine).load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert stored.pending == {}


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "unrecorded"])
async def test_an_approval_the_turn_took_before_its_client_left_reaches_the_page(
    pg_engine: AsyncEngine, recorded: bool
) -> None:
    """The client approves the plan and leaves once its first step runs,
    after the `approve` node took the approval, so the page may never have
    read `plan.approved`. The state read's open turn carries it, `/resume`
    sends it once, and the read's closed turn carries it, each as the
    approved card stated it. A turn whose departed segment stored no
    `plan.approved` (`unrecorded`, as when its instance died before its
    closing write) has it rebuilt from the answered card, since the cursor
    shows the approval taken."""
    surface = _StepHangsOnce()
    app, _ = orchestrator_app(
        plan_call("q with forks"),
        _text("Planned and run."),
        tool_surface=surface,
        engine=pg_engine,
    )
    async with studio_client(app) as client:
        plan = (await stream(client, "/api/studio/turn", turn_body("q with forks")))[-1]
    assert plan["event"] == "plan.proposed"
    await leave_once(app, "/api/studio/interrupt", _approve(plan["interrupt_id"]), surface.entered)
    if not recorded:
        async with pg_engine.begin() as conn:
            await conn.execute(
                text("UPDATE conversations SET turn_state = turn_state - 'turn_approved'")
            )
        app.state.studio.store.evict(PRINCIPAL, CONVERSATION)

    async with studio_client(app) as client:
        before = (await _state(client)).json()
        resumed = await stream(client, "/api/studio/resume", resume_body(1))
        read = (await _state(client, since=0)).json()

    assert [frame["revision"] for frame in before["turn"].get("approved", [])] == (
        [plan["revision"]] if recorded else []
    )
    approved = [frame for frame in resumed if frame["event"] == "plan.approved"]
    assert [frame["revision"] for frame in approved] == [plan["revision"]]
    assert _events(resumed).index("plan.approved") == 0
    assert _events(resumed)[-1] == "done"
    (closed,) = read["closed_since"]
    assert [
        {key: value for key, value in frame.items() if key != "seq"} for frame in closed["approved"]
    ] == [{key: value for key, value in approved[0].items() if key != "seq"}]


async def test_the_state_read_shows_a_live_lease_and_resume_waits_for_it(
    pg_engine: AsyncEngine,
) -> None:
    """While a segment holds the turn, the state read says the lease is live
    and for how long, and `/resume` is refused as busy with a retry time."""
    searching = _HangOnce()
    app, _ = orchestrator_app(search_call("aid to Kenya"), resolver=searching, engine=pg_engine)
    leave = asyncio.Event()
    posting = asyncio.ensure_future(
        post_then_leave(app, "/api/studio/turn", turn_body("aid to Kenya"), leave)
    )
    try:
        await asyncio.wait_for(searching.entered.wait(), timeout=DEADLINE_S)
        async with studio_client(app) as client:
            read = (await _state(client)).json()
            busy = await client.post("/api/studio/resume", json=resume_body(1), headers=AUTH)
    finally:
        leave.set()
        await posting

    assert read["turn"]["status"] == "running"
    assert read["turn"]["lease_live"] is True
    assert read["turn"]["retry_after_seconds"] > 0
    assert busy.status_code == 409
    assert busy.json()["error"] == "transient_unavailable"


async def test_closed_since_returns_the_turns_after_the_one_the_client_holds(
    pg_engine: AsyncEngine,
) -> None:
    """Each closed turn after `since` comes back with its message and reply,
    oldest first, at most three, beside `closed_total`. A page that reads
    again from the last turn it got until it holds `closed_total` gets every
    turn once, in order."""
    replies = ("One.", "Two.", "Three.", "Four.", "Five.", "Six.", "Seven.")
    messages = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh")
    app, _ = orchestrator_app(*(_text(reply) for reply in replies), engine=pg_engine)
    async with studio_client(app) as client:
        for message in messages:
            await stream(client, "/api/studio/turn", turn_body(message))
        since_one = (await _state(client, since=1)).json()
        since_six = (await _state(client, since=6)).json()
        unnamed = (await _state(client)).json()
        paged: list[dict[str, Any]] = []
        reads = 0
        while True:
            read = (await _state(client, since=len(paged))).json()
            reads += 1
            paged.extend(read["closed_since"])
            if len(paged) >= read["closed_total"]:
                break

    assert [
        (turn["turn_index"], turn["user_message"], turn["reply"])
        for turn in since_one["closed_since"]
    ] == [(2, "second", "Two."), (3, "third", "Three."), (4, "fourth", "Four.")]
    assert [turn["turn_index"] for turn in since_six["closed_since"]] == [7]
    assert since_one["turn"]["status"] == "done"
    assert since_one["turn"]["index"] == 7
    assert unnamed["closed_since"] == []
    assert unnamed["closed_total"] == since_one["closed_total"] == 7
    assert [(turn["turn_index"], turn["reply"]) for turn in paged] == list(
        zip(range(1, 8), replies, strict=True)
    )
    assert reads == 3


@pytest.mark.parametrize("route", ["state", "resume"])
async def test_an_unknown_conversation_is_not_found(pg_engine: AsyncEngine, route: str) -> None:
    app, _ = orchestrator_app(engine=pg_engine)
    async with studio_client(app) as client:
        if route == "state":
            response = await _state(client)
        else:
            response = await client.post("/api/studio/resume", json=resume_body(1), headers=AUTH)

    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


@pytest.mark.parametrize(
    ("script", "turn_index"),
    [
        pytest.param((_text("Done."),), 1, id="closed-turn"),
        pytest.param((_text("Done."),), 2, id="no-such-turn"),
        pytest.param((plan_call("q with forks"),), 1, id="paused-turn"),
    ],
)
async def test_a_resume_of_a_turn_that_is_not_open_and_running_is_refused(
    pg_engine: AsyncEngine, script: tuple[types.Part, ...], turn_index: int
) -> None:
    app, _ = orchestrator_app(*script, engine=pg_engine)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("q with forks"))
        refused = await client.post(
            "/api/studio/resume", json=resume_body(turn_index), headers=AUTH
        )
        read = (await _state(client)).json()

    assert refused.status_code == 409
    assert refused.json()["error"] == "edit_conflict"
    assert refused.json()["pointer"] == "/turn_index"
    assert read["turn"]["lease_live"] is False


async def test_a_resume_sends_the_approved_plan_its_departed_client_never_got(
    pg_engine: AsyncEngine,
) -> None:
    """The client approves the plan and leaves once the turn accepted the
    answer, before the `approve` node took it, so no `plan.approved` went
    out. `/resume` runs that node and sends the approved plan once."""
    app, _ = orchestrator_app(
        plan_call("q with forks"),
        _text("Planned and run."),
        tool_surface=ScriptedSurface(),
        engine=pg_engine,
    )
    async with studio_client(app) as client:
        first = await stream(client, "/api/studio/turn", turn_body("q with forks"))
    plan = first[-1]
    assert plan["event"] == "plan.proposed"

    turns = app.state.studio.turns
    accepted = asyncio.Event()
    record_answer = turns.record_answer

    async def accept_then_hang(*args: Any, **kwargs: Any) -> Any:
        cursor = await record_answer(*args, **kwargs)
        accepted.set()
        await asyncio.Event().wait()
        return cursor

    turns.record_answer = accept_then_hang
    left = await leave_once(
        app,
        "/api/studio/interrupt",
        {
            "kind": "interrupt.response",
            "schema_version": 1,
            "conversation_id": CONVERSATION,
            "interrupt_id": plan["interrupt_id"],
            "decision": "approve",
        },
        accepted,
    )
    turns.record_answer = record_answer
    assert "plan.approved" not in _events(left)

    async with studio_client(app) as client:
        resumed = await stream(client, "/api/studio/resume", resume_body(1))

    assert _events(resumed).count("plan.approved") == 1
    assert next(f for f in resumed if f["event"] == "plan.approved")["revision"] == plan["revision"]
    assert _events(resumed)[-1] == "done"


async def test_a_resume_carries_on_an_answer_its_client_left_before_the_turn_took_it(
    pg_engine: AsyncEngine,
) -> None:
    """The client approves and leaves after `/interrupt` recorded the answer
    and before the turn accepted it, so the cursor still stands paused with
    its only entry resuming. The state read shows the turn running with no
    lease and no pause to answer, and `/resume` carries the answer on as a
    retry of it would."""
    app, _ = orchestrator_app(
        plan_call("q with forks"),
        _text("Planned and run."),
        tool_surface=ScriptedSurface(),
        engine=pg_engine,
    )
    async with studio_client(app) as client:
        first = await stream(client, "/api/studio/turn", turn_body("q with forks"))
    plan = first[-1]
    assert plan["event"] == "plan.proposed"

    turns = app.state.studio.turns
    reached = asyncio.Event()
    record_answer = turns.record_answer

    async def hang_before_accepting(*args: Any, **kwargs: Any) -> Any:
        reached.set()
        await asyncio.Event().wait()
        return await record_answer(*args, **kwargs)

    turns.record_answer = hang_before_accepting
    await leave_once(
        app,
        "/api/studio/interrupt",
        {
            "kind": "interrupt.response",
            "schema_version": 1,
            "conversation_id": CONVERSATION,
            "interrupt_id": plan["interrupt_id"],
            "decision": "approve",
        },
        reached,
    )
    turns.record_answer = record_answer

    async with studio_client(app) as client:
        read = (await _state(client)).json()
        resumed = await stream(client, "/api/studio/resume", resume_body(1))

    assert read["turn"]["status"] == "running"
    assert read["turn"]["lease_live"] is False
    assert "pause" not in read
    assert _events(resumed).count("plan.approved") == 1
    assert _events(resumed)[-1] == "done"


def _entry(interrupt_id: str, *, answered: bool = False, framed: bool = True) -> PendingInterrupt:
    """A plan pause's entry, holding the frame it was sent as unless it is
    one stored before entries kept their frames (`framed` false)."""
    return PendingInterrupt(
        adk_id=interrupt_id,
        kind="plan",
        resuming_segment="seg_left" if answered else None,
        answer={"decision": "approve", "payload": None} if answered else None,
        frames=(MessageComplete(event="message.complete", seq=0, text="The plan."),)
        if framed
        else (),
    )


# Each state the read can report, and what the page then does: `resume` for
# `running` with no live lease, `wait` for a live lease, `answer` the pause,
# or `append` the closed turn.
_READ_TABLE = [
    pytest.param(TurnStatus.RUNNING, None, (), False, None, "running", "resume", id="left-running"),
    pytest.param(TurnStatus.RUNNING, None, (), False, 30.0, "running", "wait", id="segment-live"),
    pytest.param(
        TurnStatus.PAUSED,
        "int_1",
        (_entry("int_1"),),
        False,
        None,
        "paused",
        "answer",
        id="paused-awaiting",
    ),
    pytest.param(
        TurnStatus.PAUSED,
        "int_1",
        (_entry("int_1", answered=True),),
        False,
        None,
        "running",
        "resume",
        id="paused-answer-left",
    ),
    pytest.param(
        TurnStatus.PAUSED,
        "int_1",
        (_entry("int_1", framed=False),),
        False,
        None,
        "running",
        "resume",
        id="paused-entry-without-frames",
    ),
    pytest.param(
        TurnStatus.PAUSED,
        "int_1",
        (),
        False,
        None,
        "running",
        "resume",
        id="paused-entry-never-stored",
    ),
    pytest.param(
        TurnStatus.PAUSED,
        "int_2",
        (_entry("int_1", answered=True), _entry("int_2")),
        False,
        None,
        "paused",
        "answer",
        id="paused-again-after-an-answer-left",
    ),
    pytest.param(
        TurnStatus.PAUSED,
        "int_2",
        (_entry("int_1", answered=True),),
        False,
        None,
        "running",
        "resume",
        id="paused-again-entry-never-stored",
    ),
    pytest.param(
        TurnStatus.DONE, None, (), False, 30.0, "running", "wait", id="closed-record-unwritten"
    ),
    pytest.param(TurnStatus.DONE, None, (), True, None, "done", "append", id="closed-recorded"),
    pytest.param(None, None, (), False, 30.0, "running", "wait", id="edit-card-live"),
    pytest.param(None, None, (), False, None, "abandoned", "append", id="edit-card-left"),
]


@pytest.mark.parametrize(
    ("cursor", "pause_id", "pending", "recorded", "lease_seconds", "status", "action"),
    _READ_TABLE,
)
def test_every_state_the_read_reports_has_one_page_action(
    cursor: TurnStatus | None,
    pause_id: str | None,
    pending: tuple[PendingInterrupt, ...],
    recorded: bool,
    lease_seconds: float | None,
    status: str,
    action: str,
) -> None:
    """The contract's table of page actions, over every state the read
    reports: a `running` turn with no live lease is resumed, a live lease is
    waited out, a `paused` turn carries the pause to answer, and a closed
    turn is in `closed_since`."""
    state = ConversationState(conversation_id=CONVERSATION, turn_index=1, trace_id="tr_1")
    if recorded:
        state.close_turn(final_text="Done.")
    elif cursor is None and lease_seconds is None:
        state.turn.recorded = False
    state.pending = {entry.adk_id: entry for entry in pending}
    stored = StoredConversation(
        state=state, turn_status=cursor, lease_seconds=lease_seconds, pause_id=pause_id
    )

    read = _conversation_read(stored, since=0)

    assert read.turn is not None
    assert read.turn.status.value == status
    match action:
        case "resume":
            assert not read.turn.lease_live and read.pause is None
        case "wait":
            assert read.turn.lease_live and read.turn.retry_after_seconds
        case "answer":
            assert read.pause is not None and read.pause.interrupt_id == pause_id
        case "append":
            assert not read.turn.lease_live
            assert [turn.turn_index for turn in read.closed_since] == ([1] if recorded else [])


async def test_a_resume_sends_a_pause_whose_entry_was_never_stored(pg_engine: AsyncEngine) -> None:
    """The turn pauses on its plan card and the closing write that stores the
    card's entry saves nothing. Once the lease lapses, the read reports the
    turn running with no pause, and `/resume` sends the pause again from the
    cursor, after which the read shows it to answer."""
    clock = await StoreClock.start(pg_engine)
    store = StudioStore(pg_engine, **clock.store_kwargs)
    app, _ = orchestrator_app(plan_call("q with forks"), store=store)
    close_segment = store.close_segment
    failed = False

    async def fail_once(*args: Any, **kwargs: Any) -> SegmentClose:
        nonlocal failed
        if not failed:
            failed = True
            return SegmentClose.FAILED
        return await close_segment(*args, **kwargs)

    store.close_segment = fail_once  # type: ignore[method-assign]
    async with studio_client(app) as client:
        first = await stream(client, "/api/studio/turn", turn_body("q with forks"))
        assert first[-1]["event"] == "error"
        await clock.advance(SEGMENT_TTL_S + 1)
        before = (await _state(client)).json()
        resumed = await stream(client, "/api/studio/resume", resume_body(1))
        after = (await _state(client)).json()

    assert before["turn"]["status"] == "running"
    assert before["turn"]["lease_live"] is False
    assert "pause" not in before
    assert _events(resumed)[-1] == "plan.proposed"
    assert after["turn"]["status"] == "paused"
    assert after["pause"]["interrupt_id"] == resumed[-1]["interrupt_id"]


async def test_a_pause_stored_without_its_frames_is_sent_again_on_resume(
    pg_engine: AsyncEngine,
) -> None:
    """A pause whose entry was stored before entries kept their frames gives
    the page no card to draw. The read reports the turn running with no
    pause, and `/resume` translates the pause again from the cursor and
    stores its frames, after which the read shows it to answer."""
    app, _ = orchestrator_app(plan_call("q with forks"), engine=pg_engine)
    async with studio_client(app) as client:
        plan = (await stream(client, "/api/studio/turn", turn_body("q with forks")))[-1]
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE conversations SET turn_state = jsonb_set(turn_state, '{pending}', "
                "(SELECT jsonb_object_agg(key, value - 'frames') "
                "FROM jsonb_each(turn_state -> 'pending')))"
            )
        )
    app.state.studio.store.evict(PRINCIPAL, CONVERSATION)

    async with studio_client(app) as client:
        before = (await _state(client)).json()
        resumed = await stream(client, "/api/studio/resume", resume_body(1))
        after = (await _state(client)).json()

    assert before["turn"]["status"] == "running"
    assert before["turn"]["lease_live"] is False
    assert "pause" not in before
    assert _events(resumed)[-1] == "plan.proposed"
    assert resumed[-1]["interrupt_id"] == plan["interrupt_id"]
    assert after["turn"]["status"] == "paused"
    assert after["pause"]["frames"][-1] == resumed[-1]


async def test_a_closed_turn_carries_the_cards_it_made(pg_engine: AsyncEngine) -> None:
    """A page that never got a turn's frames draws its cards from the state
    read: each card the turn made comes with its stored type, title, revision
    and fact summary."""
    app, _ = orchestrator_app(
        search_call("life expectancy in Kenya"),
        fetch_call(),
        make_charts_call(chart(frame_for(), title="Life expectancy in Kenya")),
        _text("Here is the card."),
        resolver=CannedSearch(definite_envelope()),
        engine=pg_engine,
    )
    async with studio_client(app) as client:
        frames = await stream(client, "/api/studio/turn", turn_body("life expectancy in Kenya"))
        read = (await _state(client, since=0)).json()

    created = next(frame for frame in frames if frame["event"] == "component.created")
    (block,) = frames[-1]["composition"]["blocks"]
    (closed,) = read["closed_since"]
    assert closed["component_ids"] == [created["component_id"]]
    (card,) = closed["cards"]
    assert card == {
        "component_id": created["component_id"],
        "type": created["type"],
        "title": block["title"],
        "revision": created["revision"],
        "fact_summary": created["fact_summary"],
    }


@pytest.mark.parametrize(
    ("record", "status"),
    [
        pytest.param({"error": None}, TurnStatus.DONE, id="clean"),
        pytest.param({"error": "cancelled"}, TurnStatus.CANCELLED, id="stopped"),
        pytest.param({"error": "abandoned"}, TurnStatus.ABANDONED, id="abandoned"),
        pytest.param({"error": "state_not_saved"}, TurnStatus.FAILED, id="unsaved"),
        pytest.param({"error": "capability_unavailable"}, TurnStatus.FAILED, id="failed"),
    ],
)
def test_a_closed_turn_reads_the_status_its_record_states(
    record: dict[str, Any], status: TurnStatus
) -> None:
    assert record_status(record) is status


# The pause's entry, by how it stands against the cursor's pause `int_1`.
_ENTRIES: dict[str, tuple[PendingInterrupt, ...]] = {
    "no-entry": (),
    "awaiting": (_entry("int_1"),),
    "answer-left": (_entry("int_1", answered=True),),
    "unframed": (_entry("int_1", framed=False),),
    "other-pause": (_entry("int_0", answered=True),),
}

_CLOSED_DONE = TurnStanding(Standing.CLOSED, TurnStatus.DONE)

# Where an unrecorded turn with no live lease stands, by its cursor and the
# pause's entry. A recorded turn with no live lease stands closed as its
# record states, and a live lease holds any turn.
_UNRECORDED_UNHELD: dict[tuple[TurnStatus | None, str], TurnStanding] = {
    **{(None, entry): TurnStanding(Standing.CLOSED, TurnStatus.ABANDONED) for entry in _ENTRIES},
    **{(TurnStatus.RUNNING, entry): TurnStanding(Standing.RESUMABLE) for entry in _ENTRIES},
    (TurnStatus.PAUSED, "no-entry"): TurnStanding(Standing.REPLAY),
    (TurnStatus.PAUSED, "awaiting"): TurnStanding(Standing.AWAITING_ANSWER),
    (TurnStatus.PAUSED, "answer-left"): TurnStanding(Standing.CARRY),
    (TurnStatus.PAUSED, "unframed"): TurnStanding(Standing.REPLAY),
    (TurnStatus.PAUSED, "other-pause"): TurnStanding(Standing.REPLAY),
    **{(TurnStatus.DONE, entry): _CLOSED_DONE for entry in _ENTRIES},
    **{
        (TurnStatus.FAILED, entry): TurnStanding(Standing.CLOSED, TurnStatus.FAILED)
        for entry in _ENTRIES
    },
    **{
        (TurnStatus.CANCELLED, entry): TurnStanding(Standing.CLOSED, TurnStatus.CANCELLED)
        for entry in _ENTRIES
    },
    **{
        (TurnStatus.ABANDONED, entry): TurnStanding(Standing.CLOSED, TurnStatus.ABANDONED)
        for entry in _ENTRIES
    },
}


def _standing_cells() -> list[Any]:
    cells = []
    for cursor, recorded, lease, entry in itertools.product(
        [None, *TurnStatus], [False, True], [False, True], _ENTRIES
    ):
        if lease:
            expected = TurnStanding(Standing.HELD)
        elif recorded:
            # The record states the turn failed, whatever the cursor says.
            expected = TurnStanding(Standing.CLOSED, TurnStatus.FAILED)
        else:
            expected = _UNRECORDED_UNHELD[cursor, entry]
        label = cursor.value if cursor is not None else "no-cursor"
        cells.append(
            pytest.param(
                cursor,
                recorded,
                lease,
                entry,
                expected,
                id=f"{label}-{'recorded' if recorded else 'open'}-"
                f"{'lease' if lease else 'unheld'}-{entry}",
            )
        )
    return cells


_STANDING_CELLS = _standing_cells()


def test_the_standing_table_covers_every_cell() -> None:
    assert len(_STANDING_CELLS) == 7 * 2 * 2 * 5


@pytest.mark.parametrize(("cursor", "recorded", "lease", "entry", "expected"), _STANDING_CELLS)
def test_every_turn_the_store_can_hold_has_one_standing(
    cursor: TurnStatus | None,
    recorded: bool,
    lease: bool,
    entry: str,
    expected: TurnStanding,
) -> None:
    """`turn_standing` over the product of the cursor's status, whether the
    turn is recorded, whether a lease is live, and the pause's entry. The
    state read and `/resume` both map the standing, so the read's status and
    the resume's answer agree on every cell: `running` is resumed or waited
    out, and `paused` or a closed status refuses the resume."""
    state = ConversationState(conversation_id=CONVERSATION, turn_index=1, trace_id="tr_1")
    if recorded:
        state.close_turn(final_text="", error="capability_unavailable")
    state.pending = {pending.adk_id: pending for pending in _ENTRIES[entry]}

    standing = turn_standing(
        cursor_status=cursor,
        pause_id="int_1" if cursor is TurnStatus.PAUSED else None,
        lease_live=lease,
        state=state,
    )

    assert standing == expected
    refused = _resume_refusal(standing, 1) is not None
    assert refused == (
        _read_status(standing).value != "running" or standing.standing is Standing.CARRY
    )


class _BrokenSurface(ScriptedSurface):
    """A tool surface whose every call fails, as a lost analysis-mcp does."""

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        raise RuntimeError("analysis-mcp went away")


def _approve(interrupt_id: str) -> dict[str, Any]:
    return {
        "kind": "interrupt.response",
        "schema_version": 1,
        "conversation_id": CONVERSATION,
        "interrupt_id": interrupt_id,
        "decision": "approve",
    }


async def _nothing() -> None:
    return None


type _Setup = Callable[[AsyncEngine], Awaitable[tuple[FastAPI, Callable[[], Awaitable[None]]]]]


async def _closed_done(engine: AsyncEngine) -> tuple[FastAPI, Callable[[], Awaitable[None]]]:
    app, _ = orchestrator_app(_text("Done."), engine=engine)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("hi"))
    return app, _nothing


async def _recorded_over_an_open_cursor(
    engine: AsyncEngine,
) -> tuple[FastAPI, Callable[[], Awaitable[None]]]:
    """A row holding a turn recorded `failed` with its cursor left running,
    which `load` closes as the record states."""
    app, _ = orchestrator_app(
        plan_call("q with forks"), tool_surface=_BrokenSurface(), engine=engine
    )
    async with studio_client(app) as client:
        plan = (await stream(client, "/api/studio/turn", turn_body("q with forks")))[-1]
        failed = await stream(client, "/api/studio/interrupt", _approve(plan["interrupt_id"]))
    assert failed[-1]["event"] == "error"
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE turn_cursors SET status = 'running', error = NULL"))
    return app, _nothing


async def _held(engine: AsyncEngine) -> tuple[FastAPI, Callable[[], Awaitable[None]]]:
    searching = _HangOnce()
    app, _ = orchestrator_app(search_call("aid to Kenya"), resolver=searching, engine=engine)
    leave = asyncio.Event()
    posting = asyncio.ensure_future(
        post_then_leave(app, "/api/studio/turn", turn_body("aid to Kenya"), leave)
    )
    await asyncio.wait_for(searching.entered.wait(), timeout=DEADLINE_S)

    async def release() -> None:
        leave.set()
        await posting

    return app, release


async def _left_running(engine: AsyncEngine) -> tuple[FastAPI, Callable[[], Awaitable[None]]]:
    searching = _HangOnce()
    app, _ = orchestrator_app(
        search_call("aid to Kenya"), plan_call("q with forks"), resolver=searching, engine=engine
    )
    await leave_once(app, "/api/studio/turn", turn_body("q with forks"), searching.entered)
    return app, _nothing


async def _awaiting_answer(engine: AsyncEngine) -> tuple[FastAPI, Callable[[], Awaitable[None]]]:
    app, _ = orchestrator_app(plan_call("q with forks"), engine=engine)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("q with forks"))
    return app, _nothing


async def _answer_left(engine: AsyncEngine) -> tuple[FastAPI, Callable[[], Awaitable[None]]]:
    app, _ = orchestrator_app(
        plan_call("q with forks"),
        _text("Planned and run."),
        tool_surface=ScriptedSurface(),
        engine=engine,
    )
    async with studio_client(app) as client:
        plan = (await stream(client, "/api/studio/turn", turn_body("q with forks")))[-1]
    turns = app.state.studio.turns
    reached = asyncio.Event()
    record_answer = turns.record_answer

    async def hang_before_accepting(*args: Any, **kwargs: Any) -> Any:
        reached.set()
        await asyncio.Event().wait()
        return await record_answer(*args, **kwargs)

    turns.record_answer = hang_before_accepting
    await leave_once(app, "/api/studio/interrupt", _approve(plan["interrupt_id"]), reached)
    turns.record_answer = record_answer
    return app, _nothing


async def _pause_never_stored(engine: AsyncEngine) -> tuple[FastAPI, Callable[[], Awaitable[None]]]:
    clock = await StoreClock.start(engine)
    store = StudioStore(engine, **clock.store_kwargs)
    app, _ = orchestrator_app(plan_call("q with forks"), store=store)
    close_segment = store.close_segment
    failed = False

    async def fail_once(*args: Any, **kwargs: Any) -> SegmentClose:
        nonlocal failed
        if not failed:
            failed = True
            return SegmentClose.FAILED
        return await close_segment(*args, **kwargs)

    store.close_segment = fail_once  # type: ignore[method-assign]
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("q with forks"))
    await clock.advance(SEGMENT_TTL_S + 1)
    return app, _nothing


@pytest.mark.parametrize(
    ("setup", "standing", "status", "lease_live", "resumed"),
    [
        pytest.param(_closed_done, Standing.CLOSED, "done", False, "edit_conflict", id="closed"),
        pytest.param(
            _recorded_over_an_open_cursor,
            Standing.CLOSED,
            "failed",
            False,
            "edit_conflict",
            id="closed-by-record-over-an-open-cursor",
        ),
        pytest.param(_held, Standing.HELD, "running", True, "transient_unavailable", id="held"),
        pytest.param(
            _left_running, Standing.RESUMABLE, "running", False, "plan.proposed", id="resumable"
        ),
        pytest.param(
            _awaiting_answer,
            Standing.AWAITING_ANSWER,
            "paused",
            False,
            "edit_conflict",
            id="awaiting-answer",
        ),
        pytest.param(_answer_left, Standing.CARRY, "running", False, "done", id="carry"),
        pytest.param(
            _pause_never_stored, Standing.REPLAY, "running", False, "plan.proposed", id="replay"
        ),
    ],
)
async def test_the_state_read_and_resume_agree_on_each_standing(
    pg_engine: AsyncEngine,
    setup: _Setup,
    standing: Standing,
    status: str,
    lease_live: bool,
    resumed: str,
) -> None:
    """Through the real store and routes, a turn of each standing reads the
    status the contract's table gives it, and `/resume` answers what that
    status tells the page to expect: a stream for `running` with no live
    lease, a retry for a live lease, and `edit_conflict` for `paused` or a
    closed turn. A turn recorded with its cursor left open reads closed as
    its record states, and the resume's load closes the cursor so."""
    app, release = await setup(pg_engine)
    try:
        stored = await app.state.studio.store.peek(PRINCIPAL, CONVERSATION)
        assert stored is not None
        found = turn_standing(
            cursor_status=stored.turn_status,
            pause_id=stored.pause_id,
            lease_live=stored.lease_seconds is not None,
            state=stored.state,
        )
        async with studio_client(app) as client:
            read = (await _state(client)).json()
            response = await client.post("/api/studio/resume", json=resume_body(1), headers=AUTH)
    finally:
        await release()

    assert found.standing is standing
    assert read["turn"]["status"] == status
    assert read["turn"]["lease_live"] is lease_live
    if response.status_code == 200:
        assert _events(decoded_frames([response.content]))[-1] == resumed
    else:
        assert response.status_code == 409
        assert response.json()["error"] == resumed
    if standing is Standing.CLOSED:
        assert await TurnStore(pg_engine).open_cursor(PRINCIPAL, CONVERSATION) is None


async def test_a_closing_write_that_records_a_failed_turn_closes_its_cursor(
    pg_engine: AsyncEngine,
) -> None:
    """A segment records its turn failed with the turn's cursor still open,
    as a node whose own close could not be written leaves it. The closing
    write that commits the record closes the cursor `failed` in the same
    transaction, with the record's code as its error."""
    app, _ = orchestrator_app(plan_call("q with forks"), engine=pg_engine)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("q with forks"))
    store = StudioStore(pg_engine)
    conversation = await store.load(PRINCIPAL, CONVERSATION)
    assert conversation is not None
    segment_id = store.claim_segment(PRINCIPAL, CONVERSATION)
    await store.save(PRINCIPAL, CONVERSATION)
    conversation.close_turn(final_text="", error="capability_unavailable")

    closed = await store.close_segment(PRINCIPAL, CONVERSATION, segment_id)

    assert closed is SegmentClose.SAVED
    async with pg_engine.connect() as conn:
        rows = (await conn.execute(text("SELECT status, error FROM turn_cursors"))).all()
    assert [tuple(row) for row in rows] == [("failed", {"code": "capability_unavailable"})]


async def test_every_stream_names_the_turn_it_carries(pg_engine: AsyncEngine) -> None:
    """`/turn`, `/interrupt` and `/resume` each answer with the index of the
    turn the stream carries in the turn index header, the `turn.index` a
    state read gives that turn."""
    searching = _HangOnce()
    app, _ = orchestrator_app(
        _text("One."),
        plan_call("q with forks"),
        _text("Planned and run."),
        search_call("aid to Kenya"),
        plan_call("q with forks"),
        resolver=searching,
        tool_surface=ScriptedSurface(),
        engine=pg_engine,
    )

    async def posted(client: httpx2.AsyncClient, path: str, body: Mapping[str, Any]) -> Any:
        response = await client.post(path, json=body, headers=AUTH)
        assert response.status_code == 200
        return response.headers[TURN_INDEX_HEADER], decoded_frames([response.content])

    async with studio_client(app) as client:
        first, _ = await posted(client, "/api/studio/turn", turn_body("first"))
        second, plan = await posted(client, "/api/studio/turn", turn_body("q with forks"))
        answered, _ = await posted(
            client, "/api/studio/interrupt", _approve(plan[-1]["interrupt_id"])
        )
    await leave_once(app, "/api/studio/turn", turn_body("q with forks"), searching.entered)
    async with studio_client(app) as client:
        resumed, frames = await posted(client, "/api/studio/resume", resume_body(3))
        read = (await _state(client)).json()

    assert (first, second, answered, resumed) == ("1", "2", "2", "3")
    assert _events(frames)[-1] == "plan.proposed"
    assert read["turn"]["index"] == 3


async def test_a_stop_records_its_turn_cancelled_only_with_the_cursor_closed(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Stop on a paused turn no segment holds saves the turn's record
    `cancelled` and closes its cursor in one transaction. When the close of
    the cursor fails, the record is not stored either, so the turn stays
    open, record and cursor, for the retried Stop, which closes both."""
    app, _ = orchestrator_app(plan_call("q with forks"), engine=pg_engine)
    real_stop = claim_module.stop_turn_on

    async def close_fails(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("the cursor's close failed")

    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("q with forks"))
        for module in (turn_module, claim_module):
            monkeypatch.setattr(module, "stop_turn_on", close_fails)
        failed = await client.post("/api/studio/cancel", json=_CANCEL, headers=AUTH)
        after_failure = await StudioStore(pg_engine).load(PRINCIPAL, CONVERSATION)
        cursors_after_failure = await _cursor_statuses(pg_engine)
        for module in (turn_module, claim_module):
            monkeypatch.setattr(module, "stop_turn_on", real_stop)
        stopped = await client.post("/api/studio/cancel", json=_CANCEL, headers=AUTH)

    assert failed.status_code == 503
    assert after_failure is not None and after_failure.turns == []
    assert cursors_after_failure == ["paused"]
    assert stopped.status_code == 204
    stored = await StudioStore(pg_engine).load(PRINCIPAL, CONVERSATION)
    assert stored is not None and [turn["error"] for turn in stored.turns] == ["cancelled"]
    assert await _cursor_statuses(pg_engine) == ["cancelled"]


_CANCEL = {"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION}


async def test_a_stop_naming_an_earlier_turn_leaves_the_latest_one_open(
    pg_engine: AsyncEngine,
) -> None:
    """A Stop names the turn its page ran (`turn_index`). Sent once turn 2
    has paused on its plan, a Stop for turn 1 stops nothing: the route
    answers 200 `turn_moved` naming turn 2, and turn 2 stays paused. A Stop
    for turn 2 closes it `cancelled`."""
    app, _ = orchestrator_app(_text("One."), plan_call("q with forks"), engine=pg_engine)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("first"))
        await stream(client, "/api/studio/turn", turn_body("q with forks"))
        skipped = await client.post(
            "/api/studio/cancel", json={**_CANCEL, "turn_index": 1}, headers=AUTH
        )
        kept = (await _state(client)).json()["turn"]
        stopped = await client.post(
            "/api/studio/cancel", json={**_CANCEL, "turn_index": 2}, headers=AUTH
        )
        ended = (await _state(client)).json()["turn"]

    assert (skipped.status_code, skipped.json()) == (200, {"code": "turn_moved", "turn_index": 2})
    assert (kept["index"], kept["status"]) == (2, "paused")
    assert stopped.status_code == 204
    assert (ended["index"], ended["status"]) == (2, "cancelled")


@pytest.mark.parametrize("ending", ["done", "paused", "failed", "stopped"])
async def test_a_title_is_sent_and_stored_however_the_turn_ends(
    pg_engine: AsyncEngine,
    jev: Callable[[Answer], Any],
    caplog: pytest.LogCaptureFixture,
    ending: str,
) -> None:
    """The next instance reads the title from the conversation's row, and its
    turn, which stays on the topic, keeps it and writes none."""
    caplog.set_level(logging.INFO, logger="harness.studio.session_title")
    jev(title_scores(moved=0.0))
    written = asyncio.Event()
    asked: list[str] = []

    async def write_title(question: str, earlier: Any, title: str | None) -> str:
        asked.append(question)
        return "Health aid to Kenya"

    async def step(request: Any) -> Any:
        while not _title_outcomes(caplog):
            await asyncio.sleep(0.01)
        written.set()
        match ending:
            case "paused":
                return ask_user_call("Which?", "A", "B")
            case "failed":
                raise ValueError("refused")
            case "stopped":
                await asyncio.Event().wait()
        return _text("Done.")

    app, _ = orchestrator_app(step, engine=pg_engine, write_title=write_title)
    async with studio_client(app) as client:
        turn = asyncio.create_task(stream(client, "/api/studio/turn", turn_body("Health aid?")))
        if ending == "stopped":
            await asyncio.wait_for(written.wait(), timeout=5)
            stopped = await client.post("/api/studio/cancel", json=_CANCEL, headers=AUTH)
            assert stopped.status_code == 204
        frames = await asyncio.wait_for(turn, timeout=10)

    assert [f["title"] for f in frames if f["event"] == "session.title"] == ["Health aid to Kenya"]
    assert frames[-1]["event"] == {"done": "done", "paused": "elicitation.request"}.get(
        ending, "error"
    )
    other, _ = orchestrator_app(_text("More."), engine=pg_engine, write_title=write_title)
    async with studio_client(other) as client:
        assert (await _state(client)).json()["title"] == "Health aid to Kenya"
        following = await stream(client, "/api/studio/turn", turn_body("And Uganda?"))
        assert (await _state(client)).json()["title"] == "Health aid to Kenya"
    assert "session.title" not in _events(following)
    assert asked == ["Health aid?"]


def _title_outcomes(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        getattr(record, JSON_FIELDS)["outcome"]
        for record in caplog.records
        if record.getMessage() == SESSION_TITLE_LOG
    ]


@pytest.mark.parametrize("titled", [True, False], ids=["after its title", "before any title"])
async def test_a_turn_carried_on_after_its_client_left_is_titled_once(
    pg_engine: AsyncEngine,
    jev: Callable[[Answer], Any],
    caplog: pytest.LogCaptureFixture,
    titled: bool,
) -> None:
    """The resumed segment reads the title as stored. When the turn wrote it,
    the segment neither writes one nor asks whether to."""
    jev(title_scores())
    caplog.set_level(logging.INFO, logger="harness.studio.session_title")
    asked: list[str] = []
    writing = asyncio.Event()

    async def write_title(question: str, earlier: Any, title: str | None) -> str:
        asked.append(question)
        writing.set()
        if not titled and len(asked) == 1:
            await asyncio.Event().wait()
        return f"Title {len(asked)}"

    async def once_writing(request: Any) -> Any:
        await writing.wait()
        return search_call("aid to Kenya")

    async def once_titled(request: Any) -> Any:
        while len(_title_outcomes(caplog)) < (1 if titled else 2):
            await asyncio.sleep(0.01)
        return _text("Done.")

    searching = _HangOnce()
    app, _ = orchestrator_app(
        once_writing, once_titled, resolver=searching, engine=pg_engine, write_title=write_title
    )
    await leave_once(app, "/api/studio/turn", turn_body("aid to Kenya"), searching.entered)
    async with studio_client(app) as client:
        stored = (await _state(client)).json().get("title")
        left = await StudioStore(pg_engine).load(PRINCIPAL, CONVERSATION)
        # The check's verdict is stored whether or not its title was written.
        assert left is not None
        assert left.title_questions == [{"turn": 1, "words": "aid to Kenya"}]
        resumed = await asyncio.wait_for(
            stream(client, "/api/studio/resume", resume_body(1)), timeout=10
        )
        title = (await _state(client)).json()["title"]

    assert resumed[-1]["event"] == "done"
    sent = [f["title"] for f in resumed if f["event"] == "session.title"]
    if titled:
        assert (stored, sent, title) == ("Title 1", [], "Title 1")
        assert _title_outcomes(caplog) == ["written"]
    else:
        assert (stored, sent, title) == (None, ["Title 2"], "Title 2")
        assert _title_outcomes(caplog) == ["late", "written"]


async def test_a_title_still_being_written_ends_with_its_segment(
    pg_engine: AsyncEngine, jev: Callable[[Answer], Any], caplog: pytest.LogCaptureFixture
) -> None:
    jev(title_scores())
    caplog.set_level(logging.INFO, logger="harness.studio.session_title")
    writing, cut = asyncio.Event(), asyncio.Event()

    async def write_title(question: str, earlier: Any, title: str | None) -> str:
        writing.set()
        try:
            await asyncio.Event().wait()
        finally:
            cut.set()
        return "Too late"

    async def once_writing(request: Any) -> Any:
        await writing.wait()
        return _text("Done.")

    app, _ = orchestrator_app(once_writing, engine=pg_engine, write_title=write_title)
    async with studio_client(app) as client:
        frames = await stream(client, "/api/studio/turn", turn_body("Health aid?"))

    assert cut.is_set()
    assert frames[-1]["event"] == "done"
    assert "session.title" not in _events(frames)
    assert _title_outcomes(caplog) == ["late"]


async def _until_logged(caplog: pytest.LogCaptureFixture, count: int = 1) -> None:
    async with asyncio.timeout(DEADLINE_S):
        while len(_title_outcomes(caplog)) < count:
            await asyncio.sleep(0.01)


async def test_a_turn_left_while_it_plans_is_titled_by_the_segment_that_carries_it_on(
    pg_engine: AsyncEngine, jev: Callable[[Answer], Any], caplog: pytest.LogCaptureFixture
) -> None:
    """The client leaves before Jev answers, and the resumed segment opens at the
    planner, past the agent's first run."""
    caplog.set_level(logging.INFO, logger="harness.studio.session_title")
    planning, answering = asyncio.Event(), asyncio.Event()
    scores = title_scores()
    asked: list[str] = []

    async def answer(request: httpx2.Request) -> httpx2.Response:
        await answering.wait()
        response = scores(request)
        assert isinstance(response, httpx2.Response)
        return response

    async def write_title(question: str, earlier: Any, title: str | None) -> str:
        asked.append(question)
        return "Health aid to Kenya"

    class Planner(ScriptedPlannerModel):
        async def __call__(self, **kwargs: Any) -> dict[str, Any]:
            if not planning.is_set():
                planning.set()
                await asyncio.Event().wait()
            await _until_logged(caplog, 2)
            return await super().__call__(**kwargs)

    jev(answer)
    app, model = orchestrator_app(
        plan_call("health aid"), planner=Planner(), engine=pg_engine, write_title=write_title
    )
    await leave_once(app, "/api/studio/turn", turn_body("Health aid?"), planning)
    answering.set()
    async with studio_client(app) as client:
        resumed = await stream(client, "/api/studio/resume", resume_body(1))

    assert resumed[-1]["event"] == "plan.proposed"
    assert [f["title"] for f in resumed if f["event"] == "session.title"] == ["Health aid to Kenya"]
    assert asked == ["Health aid?"]
    assert len(model.requests) == 1
    assert _title_outcomes(caplog) == ["late", "written"]


@pytest.mark.parametrize("declared", [True, False], ids=["declared", "not declared"])
async def test_a_turn_an_instance_without_titles_began_is_carried_on_with_its_own_question(
    pg_engine: AsyncEngine,
    jev: Callable[[Answer], Any],
    caplog: pytest.LogCaptureFixture,
    declared: bool,
) -> None:
    """That instance moved the row on a turn and left the title's keys as they were.
    One that did not know `session_title` stored the client's list without it."""
    caplog.set_level(logging.INFO, logger="harness.studio.session_title")
    jev(title_scores())
    asked: list[tuple[str, list[str], str | None]] = []

    async def write_title(question: str, earlier: Any, title: str | None) -> str:
        asked.append((question, list(earlier), title))
        return f"Title {len(asked)}"

    async def once_titled(request: Any) -> Any:
        await _until_logged(caplog)
        return _text("Done.")

    first, _ = orchestrator_app(once_titled, engine=pg_engine, write_title=write_title)
    async with studio_client(first) as client:
        await stream(client, "/api/studio/turn", turn_body("Health aid?"))
    searching = _HangOnce()
    without, _ = orchestrator_app(search_call("debt"), resolver=searching, engine=pg_engine)
    features = [*(["session_title"] if declared else []), "unit_question"]
    second = {**turn_body("Debt of Ghana?"), "client_features": features}
    await leave_once(without, "/api/studio/turn", second, searching.entered)

    async def carried_on(request: Any) -> Any:
        if declared:
            await _until_logged(caplog, 2)
        return _text("Done.")

    last, _ = orchestrator_app(carried_on, engine=pg_engine, write_title=write_title)
    async with studio_client(last) as client:
        resumed = await stream(client, "/api/studio/resume", resume_body(2))
        title = (await _state(client)).json().get("title")

    sent = [f["title"] for f in resumed if f["event"] == "session.title"]
    assert resumed[-1]["event"] == "done"
    assert (sent, title) == ((["Title 2"], "Title 2") if declared else ([], None))
    assert asked[1:] == ([("Debt of Ghana?", ["Health aid?"], "Title 1")] if declared else [])


async def test_a_title_reads_no_recap_and_no_clarification(
    pg_engine: AsyncEngine, jev: Callable[[Answer], Any], caplog: pytest.LogCaptureFixture
) -> None:
    """The first turn opens with a recap and asks the user a question, and the second
    is an ordinary follow-up."""
    caplog.set_level(logging.INFO, logger="harness.studio.session_title")
    bodies = jev(title_scores())
    asked: list[Any] = []

    async def write_title(question: str, earlier: Any, title: str | None) -> str:
        asked.append((question, list(earlier), title))
        return f"Title {len(asked)}"

    async def ask(request: Any) -> Any:
        await _until_logged(caplog)
        return ask_user_call("Which CLARIFICATION?", "Health", "Water")

    async def follow_up(request: Any) -> Any:
        await _until_logged(caplog, 2)
        return _text("Done.")

    long = "x" * 5000
    typed = [f"Question {number}?" for number in range(11)] + [long]
    opening = {
        **turn_body("User: Aid? Assistant: A RECAP. And now?"),
        "authored": {"message": "And now?", "earlier": typed},
    }
    app, _ = orchestrator_app(
        ask, _text("Done."), follow_up, engine=pg_engine, write_title=write_title
    )
    async with studio_client(app) as client:
        frames = await stream(client, "/api/studio/turn", opening)
        answered = await stream(
            client,
            "/api/studio/interrupt",
            {
                "kind": "interrupt.response",
                "schema_version": 1,
                "conversation_id": CONVERSATION,
                "interrupt_id": frames[-1]["interrupt_id"],
                "decision": "answer",
                "answers": {"q1": {"kind": "text", "text": "A TYPED ANSWER"}},
            },
        )
        await stream(client, "/api/studio/turn", turn_body("And Uganda?"))

    assert "session.title" not in _events(answered)
    cut = cut_words(long)
    assert asked == [
        ("And now?", [*typed[2:11], cut], None),
        ("And Uganda?", [*typed[3:11], cut, "And now?"], "Title 1"),
    ]
    sent = json.dumps([body for body in bodies if is_about_the_title(body)])
    assert "And Uganda?" in sent
    assert not any(words in sent for words in ("RECAP", "CLARIFICATION", "TYPED ANSWER", long))


async def test_a_seeded_turns_title_does_not_wait_for_the_seeds(
    pg_engine: AsyncEngine, jev: Callable[[Answer], Any], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="harness.studio.session_title")
    jev(title_scores())
    looked_up: list[str] = []

    class Definitions(ScriptedSurface):
        async def call_tool(self, *, op: str, **kwargs: Any) -> ToolCallResult:
            await _until_logged(caplog)
            looked_up.append(op)
            return ToolCallResult(is_error=True, text="unavailable")

    async def write_title(question: str, earlier: Any, title: str | None) -> str:
        return "Health aid to Kenya"

    app, _ = orchestrator_app(
        _text("Done."),
        definition_surface=Definitions(),
        engine=pg_engine,
        write_title=write_title,
    )
    seeded = json.loads((WIRE_FIXTURES / "request-11-turn-seeded.json").read_text())
    async with studio_client(app) as client:
        frames = await stream(
            client,
            "/api/studio/turn",
            {**turn_body("Health aid?"), "seed_spec": seeded["seed_spec"]},
        )

    assert looked_up
    assert _title_outcomes(caplog) == ["written"]
    assert "session.title" in _events(frames)


async def test_a_client_that_declares_no_session_title_costs_no_request_and_gets_none(
    pg_engine: AsyncEngine, jev: Callable[[Answer], Any], caplog: pytest.LogCaptureFixture
) -> None:
    """A title an earlier client's turn was given stays out of its state read."""
    caplog.set_level(logging.INFO, logger="harness.studio.session_title")
    bodies = jev(title_scores())

    async def write_title(question: str, earlier: Any, title: str | None) -> str:
        return "Health aid to Kenya"

    async def once_titled(request: Any) -> Any:
        await _until_logged(caplog)
        return _text("Done.")

    app, _ = orchestrator_app(once_titled, engine=pg_engine, write_title=write_title)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("Health aid?"))
        assert (await _state(client)).json()["title"] == "Health aid to Kenya"
        bodies.clear()
        frames = await stream(
            client, "/api/studio/turn", {**turn_body("Debt?"), "client_features": []}
        )
        state = (await _state(client)).json()

    assert not any(is_about_the_title(body) for body in bodies)
    assert "session.title" not in _events(frames)
    assert "title" not in state


async def test_an_edit_card_turn_starts_no_title_and_adds_no_question(
    pg_engine: AsyncEngine, jev: Callable[[Answer], Any], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="harness.studio.session_title")
    bodies = jev(title_scores())

    async def write_title(question: str, earlier: Any, title: str | None) -> str:
        return "Health aid to Kenya"

    async def once_titled(request: Any) -> Any:
        await _until_logged(caplog)
        return _text("Done.")

    app, _ = orchestrator_app(once_titled, engine=pg_engine, write_title=write_title)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("Health aid?"))
        bodies.clear()
        card = {"component_id": "cmp_unknown", "revision": 1, "intent": "edit"}
        await stream(
            client, "/api/studio/turn", {**turn_body("Make it a bar chart"), "component_ref": card}
        )

    stored = await StudioStore(pg_engine).load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert (stored.turn_index, stored.title_turn) == (2, 1)
    assert [entry["words"] for entry in stored.title_questions] == ["Health aid?"]
    assert bodies == []


async def test_a_stalled_title_leaves_the_card_prediction_its_place(
    pg_engine: AsyncEngine, jev: Callable[[Answer], Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jev_, "JEV_MAX_IN_FLIGHT", 1)

    async def stalls(request: httpx2.Request) -> httpx2.Response:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    bodies = jev(stalls)

    async def write_title(question: str, earlier: Any, title: str | None) -> str:
        raise AssertionError("Jev never answered")

    async def once_asked(request: Any) -> Any:
        await asyncio.sleep(0.05)
        return _text("Done.")

    app, _ = orchestrator_app(once_asked, engine=pg_engine, write_title=write_title)
    async with studio_client(app) as client:
        frames = await stream(client, "/api/studio/turn", turn_body("Health aid?"))

    assert frames[-1]["event"] == "done"
    assert sorted(is_about_the_title(body) for body in bodies) == [False, True]


async def test_a_stop_naming_an_earlier_turn_leaves_a_streaming_turn_running(
    pg_engine: AsyncEngine,
) -> None:
    """Another instance streams turn 2 under a live lease. A Stop for turn 1
    stops nothing and is answered 200 `turn_moved` naming turn 2, and no
    Stop is live. A Stop for turn 2 is recorded on the lease."""
    app, _ = orchestrator_app(_text("One."), engine=pg_engine)
    other = StudioStore(pg_engine)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("first"))
        await other.load(PRINCIPAL, CONVERSATION)
        work = other.draft(PRINCIPAL, CONVERSATION)
        work.begin_turn()
        other.claim_segment(PRINCIPAL, CONVERSATION, work)
        await other.save(PRINCIPAL, CONVERSATION, work)
        skipped = await client.post(
            "/api/studio/cancel", json={**_CANCEL, "turn_index": 1}, headers=AUTH
        )
        live_after_skip = await other.stop_live(PRINCIPAL, CONVERSATION)
        stopped = await client.post(
            "/api/studio/cancel", json={**_CANCEL, "turn_index": 2}, headers=AUTH
        )

    assert (skipped.status_code, skipped.json()) == (200, {"code": "turn_moved", "turn_index": 2})
    assert live_after_skip is False
    assert stopped.status_code == 204
    assert await other.stop_live(PRINCIPAL, CONVERSATION) is True


@pytest.mark.parametrize(
    ("taken", "closed"),
    [
        pytest.param(False, "cancelled", id="stop-names-the-turn"),
        pytest.param(True, "abandoned", id="stop-its-scope-took"),
    ],
)
async def test_a_stop_landing_between_a_claim_and_its_next_turn_cancels_the_turn_it_names(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, taken: bool, closed: str
) -> None:
    """Turn 1 is paused on its plan, with no lease, when a `/turn` claims the
    lease for turn 2. A Stop naming turn 1 lands on that lease before the
    claim's save begins turn 2, so it is recorded naming turn 1. The save
    then closes turn 1 `cancelled`, cursor and record, and turn 2's model
    reads it so, and turn 2 runs to its answer. A Stop turn 1's `StopScope`
    already answered (its cursor's `stop_taken_id`), as a re-offered plan
    records one, is spent, and turn 1 closes `abandoned` as with no Stop."""
    app, _ = orchestrator_app(plan_call("q with forks"), _text("Two."), engine=pg_engine)
    store: StudioStore = app.state.studio.store
    claim = store.claim_turn_lease
    stops: list[bool] = []

    async def claim_then_stop(*args: Any, **kwargs: Any) -> Any:
        lease = await claim(*args, **kwargs)
        stopper = StudioStore(pg_engine)
        stops.append(await stopper.request_cancel(PRINCIPAL, CONVERSATION, turn_index=1))
        if taken:
            async with pg_engine.begin() as conn:
                await conn.execute(
                    text(
                        "UPDATE turn_cursors SET stop_taken_id = "
                        "(SELECT stop_id FROM conversations) WHERE turn_index = 1"
                    )
                )
        return lease

    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("q with forks"))
        monkeypatch.setattr(store, "claim_turn_lease", claim_then_stop)
        second = await stream(client, "/api/studio/turn", turn_body("second"))

    assert stops == [True]
    assert _events(second)[-1] == "done"
    stored = await StudioStore(pg_engine).load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert [turn.get("error") for turn in stored.turns] == [closed, None]
    assert await _cursor_statuses(pg_engine) == [closed, "done"]
    async with pg_engine.connect() as conn:
        inputs = (
            await conn.execute(text("SELECT inputs FROM turn_cursors WHERE turn_index = 2"))
        ).scalar_one()
    (read,) = json.loads(inputs["conversation_digest"])["turns"][:1]
    assert read["error"] == closed


def _stored_state(
    cards: list[dict[str, Any]], *, entry: dict[str, Any], on_canvas: bool = True
) -> ConversationState:
    """A conversation holding one card, `cmp_new`, stored as `entry`, whose
    turns' records name it as `cards` gives, one record a turn."""
    state = ConversationState(conversation_id=CONVERSATION, trace_id="tr_1")
    state.components = {"cmp_new": {"type": "line_chart", "title": "Aid", "revision": 1, **entry}}
    state.turns = [{"user": "q", "assistant": "a", "cards": [card]} for card in cards]
    blocks = (
        [{"component_id": "cmp_new", "revision": 1, "type": "line_chart", "title": "Aid"}]
        if on_canvas
        else []
    )
    state.composition = CompositionManifest.model_validate(
        {
            "composition_id": "cmp_comp",
            "revision": 1,
            "actor": "model",
            "blocks": blocks,
            "counts": {
                "all": len(blocks),
                "stats": 0,
                "charts": len(blocks),
                "tables": 0,
                "notes": 0,
            },
        }
    )
    return state


def _converted_block() -> dict[str, Any]:
    """A Search block served in current US dollars that converts into both
    of their price bases."""
    years = {"start_year": 2000, "end_year": 2023}
    usd = {
        "code": "USD",
        "noun": "US dollars",
        "current_years": years,
        "constant_years": years,
        "base_year_min": 2000,
        "base_year_max": 2023,
    }
    return {
        "resolved": {
            "unit_conversion": {"currencies": [usd]},
            "facets": {"unit": {"currency": "USD"}},
        }
    }


def test_a_stored_card_on_the_canvas_offers_its_unit_change() -> None:
    """The control for the test below: the same card on the canvas, its
    spec's block readable, offers its units from current US dollars."""
    state = _stored_state(
        [{"component_id": "cmp_new", "action": "created"}],
        entry={"unit_card": {"spec_id": "spec_1", "args": {}}},
    )
    state.turn.specs = {"spec_1": _converted_block()}

    (card,) = reads_module._closed_turn(1, state).cards

    assert card.unit_change is not None
    assert card.unit_change.spec_id == "spec_1"
    assert card.unit_change.offer.start == UnitChoice(currency="USD", prices=UnitPrices.CURRENT)


def test_a_card_names_the_card_it_replaced_only_on_the_turn_that_swapped_it() -> None:
    """A card a unit change swapped in names the old card on the turn that
    swapped it. A later turn that revised it lists it at its current
    revision with no `replaces`, so a page does not swap it in again."""
    state = _stored_state(
        [
            {"component_id": "cmp_new", "action": "recreated"},
            {"component_id": "cmp_new", "action": "revised"},
        ],
        entry={"replaces": "cmp_old"},
    )

    swapped, revised = (reads_module._closed_turn(index, state) for index in (1, 2))

    assert [card.replaces for card in swapped.cards] == ["cmp_old"]
    assert [card.replaces for card in revised.cards] == [None]


_CURRENT_USD = {"currency": "USD", "prices": "current"}


@pytest.mark.parametrize(
    ("block", "on_canvas"),
    [
        pytest.param({"definition": "unreadable"}, True, id="unreadable-block"),
        pytest.param(None, False, id="off-the-canvas"),
    ],
)
def test_a_stored_card_offers_no_unit_change_it_cannot_make(
    block: dict[str, Any] | None, on_canvas: bool
) -> None:
    """A stored card whose spec's block cannot be read gives the card with
    no `unit_change`, and `apply_unit` refuses it `unit_not_offered`. One off
    the canvas gives none either, and `apply_unit` refuses it
    `scope_choice_stale`."""
    state = _stored_state(
        [{"component_id": "cmp_new", "action": "created"}],
        entry={"unit_card": {"spec_id": "spec_1", "args": {}}},
        on_canvas=on_canvas,
    )
    state.turn.specs = {"spec_1": block if block is not None else _converted_block()}

    (card,) = reads_module._closed_turn(1, state).cards
    pick = ApplyUnit(component_id="cmp_new", spec_id="spec_1", turn=1, unit=_CURRENT_USD)

    assert (card.component_id, card.unit_change) == ("cmp_new", None)
    # A block that reads but converts no unit.
    state.turn.specs = {"spec_1": {"definition": {"spec_id": "spec_1", "identity": {}}}}
    moved = unit_move(
        state.composition,
        state.components,
        state.turn.specs,
        state.turns,
        state.turn.readings,
        pick,
    )
    assert moved[0] == ("unit_not_offered" if on_canvas else "scope_choice_stale")


async def _cursor_statuses(engine: AsyncEngine) -> list[str]:
    async with engine.connect() as conn:
        return list(
            (await conn.execute(text("SELECT status FROM turn_cursors ORDER BY id"))).scalars()
        )


@pytest.mark.parametrize(
    ("status", "error", "answered"),
    [
        pytest.param(404, "not_found", "edit_conflict", id="answer-no-longer-pending"),
        pytest.param(422, "invalid_argument", "edit_conflict", id="answer-refused"),
        pytest.param(409, "edit_conflict", "edit_conflict", id="plan-revision-stale"),
        pytest.param(409, "transient_unavailable", "transient_unavailable", id="busy"),
    ],
)
def test_a_carried_answers_refusal_is_the_resumes_own(
    status: int, error: str, answered: str
) -> None:
    """`/resume` delegates a carried answer to the `/interrupt` retry. A
    refusal of that retry other than a busy lease is the resume's own 409
    `edit_conflict` on `/turn_index`, which tells the page to read again."""
    refused = JSONResponse(content={"error": error, "retry": "do_not_retry"}, status_code=status)

    response = _carried_answer(refused, 1)

    body = json.loads(bytes(response.body))
    assert body["error"] == answered
    if answered == "edit_conflict":
        assert response.status_code == 409
        assert body["pointer"] == "/turn_index"


_PAST_THE_CAP = "w" * (MAX_INTERRUPT_TEXT_CHARS + 1)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"decision": "amend", "payload": _PAST_THE_CAP}, id="amendment"),
        pytest.param(
            {"decision": "answer", "answers": {"q1": {"kind": "text", "text": _PAST_THE_CAP}}},
            id="text-answer",
        ),
    ],
)
def test_a_carried_answer_stored_past_the_word_cap_is_carried_whole(answer: dict[str, Any]) -> None:
    """The cap on a request's own words (`MAX_INTERRUPT_TEXT_CHARS`) holds for new
    input only: an answer `/interrupt` stored past the cap is rebuilt for `/resume`
    in full."""
    pending = PendingInterrupt(
        adk_id="int_1", kind="plan", resuming_segment="seg_left", answer=answer
    )

    carried = _answer_again(CONVERSATION, "int_1", pending)

    given = (carried.answers or {}).get("q1")
    words = given.text if isinstance(given, TextAnswer) else carried.payload
    assert words == _PAST_THE_CAP


async def test_a_follow_up_sent_from_two_pages_begins_one_turn(pg_engine: AsyncEngine) -> None:
    """Two pages each send the question turn 1 handed back, both naming turn 1
    as the turn it follows (`after_turn`). The first begins turn 2; the second
    finds the latest turn moved and is refused 409 `edit_conflict` with
    `constraint_id` `turn_moved`, beginning no turn."""
    app, _ = orchestrator_app(_text("One."), _text("Two."), _text("Three."), engine=pg_engine)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("first"))
        follow_up = {**turn_body("what was Kenya's ODA in 2023?"), "after_turn": 1}
        first = await stream(client, "/api/studio/turn", follow_up)
        second = await client.post("/api/studio/turn", json=follow_up, headers=AUTH)
        read = (await _state(client)).json()

    assert _events(first)[-1] == "done"
    assert second.status_code == 409
    refused = second.json()
    assert (refused["error"], refused["constraint_id"], refused["pointer"]) == (
        "edit_conflict",
        "turn_moved",
        "/after_turn",
    )
    assert read["closed_total"] == 2
    assert read["turn"]["index"] == 2


async def test_the_after_turn_check_reads_the_row_under_the_claims_lock(
    pg_engine: AsyncEngine,
) -> None:
    """An instance that loaded the conversation at turn 1 claims a turn after
    turn 1 once another instance has begun and ended turn 2. Its loaded copy
    still says turn 1, and the claim, which reads the row under its lock, is
    refused `TurnMoved` naming turn 2."""
    app, _ = orchestrator_app(_text("One."), _text("Two."), engine=pg_engine)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("first"))
    stale = StudioStore(pg_engine)
    loaded = await stale.load(PRINCIPAL, CONVERSATION)
    assert loaded is not None and loaded.turn_index == 1
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", {**turn_body("second"), "after_turn": 1})

    with pytest.raises(TurnMoved) as moved:
        await stale.claim_turn_lease(PRINCIPAL, CONVERSATION, after_turn=1)

    assert moved.value.latest == 2
