"""Runs Studio turns through the turn loop (`harness.turn`) for tests.

`TurnDriver` stands for one harness instance on a test database. Two drivers on one engine are two
instances, so a test can pause a turn on one and answer it on the other.
"""

from __future__ import annotations

import contextlib
import itertools
import json
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from typing import Any
from unittest import mock

from harness.agents.models import gemini_wire
from harness.agents.models.gemini_model import gemini_model
from harness.turn import transcript as entries
from harness.turn.budget import TurnBudget
from harness.turn.conversation.store.store import StudioStore
from harness.turn.events import Paused, TurnEvent
from harness.turn.loop import Answer, Graph, Outcome, run_segment
from harness.turn.store import AgentRecord, Cursor, TurnStore
from pydantic_ai.models.google import GoogleModel
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from testkit.harness.scripted_genai import Request, ScriptedGenai, Step

PRINCIPAL = "user-1"
CONVERSATION = "conv_01test0000"
MODEL = "gemini-test"
# Short enough that a Stop reaches a running node within a test's patience.
HEARTBEAT_S = 0.02


@dataclass
class ScriptedModels:
    orchestrator: ScriptedGenai
    planner: ScriptedGenai

    def orchestrator_model(self, *, budget: TurnBudget | None = None) -> GoogleModel:
        return gemini_model(
            MODEL,
            client=self.orchestrator.client,
            budget=budget,
            role="orchestrator",
            passes_text=True,
        )

    def planner_model(self, *, budget: TurnBudget | None = None) -> GoogleModel:
        return gemini_model(MODEL, client=self.planner.client, budget=budget, role="planner")


def scripted_models(
    *, orchestrator: Sequence[Step] = (), planner: Sequence[Step] = ()
) -> ScriptedModels:
    return ScriptedModels(orchestrator=ScriptedGenai(orchestrator), planner=ScriptedGenai(planner))


@contextlib.contextmanager
def numbered_call_ids() -> Generator[None]:
    """Number the ids given to calls the model sent without one, so each call has the same id every
    time a test runs.
    """
    counter = itertools.count(1)

    def numbered() -> str:
        return f"{gemini_wire.CLIENT_CALL_ID_PREFIX}{next(counter)}"

    with mock.patch.object(gemini_wire, "client_call_id", numbered):
        yield


def request_text(request: Request) -> str:
    lines: list[str] = []
    for content in request.content_list:
        for part in content.parts or []:
            if part.function_response is not None:
                lines.append(json.dumps(part.function_response.response, sort_keys=True))
            elif part.text:
                lines.append(part.text)
    return "\n".join(lines)


def unconnected_store() -> StudioStore:
    """A `StudioStore` with no database, for a test that reads only its in-process state. A read or
    write through it fails at once: port 1 on the loopback refuses the connection, and a 1 s
    connect timeout bounds the attempt where it does not.
    """
    return StudioStore(
        create_async_engine(
            "postgresql+asyncpg://unconnected@127.0.0.1:1/none", connect_args={"timeout": 1}
        ),
    )


@dataclass(frozen=True)
class SegmentRun:
    outcome: Outcome
    cursor: Cursor
    events: list[TurnEvent] = field(default_factory=list)

    @property
    def pause(self) -> Paused:
        assert self.outcome is Outcome.PAUSED, self.outcome
        last = self.events[-1]
        assert isinstance(last, Paused), last
        return last


class TurnDriver:
    def __init__(
        self,
        engine: AsyncEngine,
        *,
        graph: Graph,
        principal: str = PRINCIPAL,
        conversation_id: str = CONVERSATION,
        heartbeat_seconds: float = HEARTBEAT_S,
        store_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.graph = graph
        self.principal = principal
        self.conversation_id = conversation_id
        self.heartbeat_seconds = heartbeat_seconds
        self.observe: Callable[[TurnEvent], None] | None = None
        self.turns = TurnStore(engine)
        self.studio = StudioStore(engine, **(store_kwargs or {}))

    async def turn(
        self,
        message: str,
        *,
        turn_index: int = 1,
        inputs: dict[str, Any] | None = None,
        state: dict[str, Any] | None = None,
    ) -> SegmentRun:
        segment_id = await self._claim()
        cursor = await self.turns.open_turn(
            self.principal,
            self.conversation_id,
            segment_id=segment_id,
            turn_index=turn_index,
            node=self.graph.start,
            inputs={"message": message, **(inputs or {})},
            state=state or {},
            records=[entries.user_message(message)],
        )
        return await self._run(cursor, segment_id, answer=None)

    async def answer(self, value: dict[str, Any], *, to: Paused) -> SegmentRun:
        segment_id = await self._claim()
        cursor = await self.open_cursor()
        answer = Answer(interrupt_id=to.interrupt_id, round=to.round, value=value)
        return await self._run(cursor, segment_id, answer=answer)

    async def stop(self) -> bool:
        return await self.studio.request_cancel(self.principal, self.conversation_id)

    async def open_cursor(self) -> Cursor:
        cursor = await self.turns.open_cursor(self.principal, self.conversation_id)
        assert cursor is not None, "the conversation has no open turn"
        return cursor

    async def records(self, cursor: Cursor) -> list[AgentRecord]:
        return await self.turns.records(cursor)

    async def _claim(self) -> str:
        if await self.studio.load(self.principal, self.conversation_id) is None:
            await self.studio.create(self.principal, self.conversation_id)
        segment_id = self.studio.claim_segment(self.principal, self.conversation_id)
        await self.studio.save(self.principal, self.conversation_id)
        return segment_id

    async def _run(self, cursor: Cursor, segment_id: str, *, answer: Answer | None) -> SegmentRun:
        events: list[TurnEvent] = []

        def emit(event: TurnEvent) -> None:
            events.append(event)
            if self.observe is not None:
                self.observe(event)

        try:
            segment = await run_segment(
                self.turns,
                self.studio,
                cursor,
                principal=self.principal,
                conversation_id=self.conversation_id,
                segment_id=segment_id,
                graph=self.graph,
                emit=emit,
                answer=answer,
                heartbeat_seconds=self.heartbeat_seconds,
            )
        finally:
            await self.studio.drop_lease(self.principal, self.conversation_id, segment_id)
        assert segment.outcome is not None
        return SegmentRun(outcome=segment.outcome, cursor=segment.cursor, events=events)
