"""One entry of the `orchestrate` node on its own, for the tests of what it asks
Jev beside the agent's first model call.

`run_entry` runs the node over a scripted Gemini client, and `jev` answers
Jev's calls through `httpx2.MockTransport`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx2
import pytest
from common.moves import jev as jev_
from common.moves.jev import JevSettings
from harness.agents.host.events import SessionTitled
from harness.graph.nodes.orchestrate import orchestrate_node
from harness.graph.nodes.session_title import TitleSlot, WriteTitle, current_title_slot
from harness.pipeline.surface.context import current_user_message
from harness.turn.node import NodeCtx, StopScope, TurnKey
from harness.turn.transcript import Transcript
from testkit.harness.scripted_genai import Reply, Request, Step, reply, text_part
from testkit.harness.scripted_tools import scripted_orchestrator
from testkit.harness.turn_driver import scripted_models

from .graph_turns import no_carried

QUESTION = "How has aid to Kenya changed since 2015?"


type Answer = Callable[[httpx2.Request], httpx2.Response | Awaitable[httpx2.Response]]


@pytest.fixture
def jev(monkeypatch: pytest.MonkeyPatch) -> Callable[[Answer], list[dict[str, Any]]]:
    """Called with a function, set a Jev key, answer Jev's calls with it, and return
    the bodies Jev was sent."""

    def answering(answer: Answer) -> list[dict[str, Any]]:
        jev_.jev_settings.set(JevSettings(dfo_jev_api_key="k"))
        bodies: list[dict[str, Any]] = []

        async def handle(request: httpx2.Request) -> httpx2.Response:
            bodies.append(json.loads(request.content))
            answered = answer(request)
            return answered if isinstance(answered, httpx2.Response) else await answered

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))

        async def shared() -> httpx2.AsyncClient:
            return client

        monkeypatch.setattr(jev_, "_shared_client", shared)
        return bodies

    return answering


def title_scores(**scores: float) -> Answer:
    """Jev answering each question about a session's title with its score in
    `scores`, by default those of a fit question that has moved to a new topic and
    of a good title. The score of an earlier question ends in its field's name. Any
    other request fails."""
    given = {"hostile": 0.0, "chat": 0.0, "order": 0.0, "moved": 1.0, "measure": 1.0}
    given |= {"hostile_title": 0.0, "names_topic": 1.0, "invented": 0.0, **scores}

    def answer(request: httpx2.Request) -> httpx2.Response:
        asked = json.loads(request.content)["questions"]
        known = {q: given.get(q, 0.0) for q in asked if q in given or "_earlier_query_" in q}
        if asked.keys() != known.keys():
            return httpx2.Response(500, request=request)
        return httpx2.Response(
            200, json={"answers": {q: {"noul": score} for q, score in known.items()}}
        )

    return answer


async def once_jev_ended(request: Request) -> Reply:
    """The agent's reply, held until every Jev exchange has ended and been read."""
    del request
    await asyncio.gather(*jev_._exchanges, return_exceptions=True)
    await asyncio.sleep(0)
    return REPLY


REPLY = reply(text_part("Aid to Kenya rose."))


async def run_entry(
    step: Step,
    *,
    node_input: dict[str, Any] | None = None,
    events: list[Any] | None = None,
    state: dict[str, Any] | None = None,
    words: str | None = QUESTION,
    write_title: WriteTitle | None = None,
    slot: TitleSlot | None = None,
    **inputs: Any,
) -> list[Any]:
    """The events of one `orchestrate` entry on `QUESTION`, of which the user wrote
    `words`, the model answering with `step`. They go to `events` as they come when
    it is given, and the entry reads and writes `state`. `write_title` writes the
    session's title, none by default, in `slot`, that of an untitled session by
    default. Each title emitted counts as sent."""
    heard: list[Any] = [] if events is None else events
    title_slot = slot or TitleSlot(None, written=False)

    def emit(event: Any) -> None:
        heard.append(event)
        if isinstance(event, SessionTitled):
            title_slot.mark_sent()

    models = scripted_models(orchestrator=[step])
    node = orchestrate_node(
        orchestrator=scripted_orchestrator(),
        model=models.orchestrator_model,
        carried=no_carried,
        write_title=write_title,
    )
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": QUESTION, **inputs},
        state={} if state is None else state,
        transcript=Transcript(),
        emit=emit,
        stop=StopScope(),
    )
    token = current_user_message.set(words)
    slot_token = current_title_slot.set(title_slot)
    try:
        await node.run(ctx, node_input)
    finally:
        current_title_slot.reset(slot_token)
        current_user_message.reset(token)
    return heard


def everything_logged(caplog: pytest.LogCaptureFixture) -> str:
    """Every record's message, arguments, traceback and extra fields."""
    return caplog.text + repr([vars(record) for record in caplog.records])
