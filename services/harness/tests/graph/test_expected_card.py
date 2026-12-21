"""The size of the first card a turn is likely to draw: the rule on Jev's
scores, and the `orchestrate` node asking Jev beside the agent's first model call.

The node runs on its own, over a scripted Gemini client and a Jev reached through
`httpx2.MockTransport`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx2
import pytest
from common.moves import jev as jev_
from common.moves.jev import JevSettings
from common.service.logging import JSON_FIELDS
from google.genai import types
from harness.agents.host.events import AgentStatus, CardExpected
from harness.graph.nodes.expected_card import (
    EXPECTED_CARD_LOG,
    QUESTIONS,
    _log_no_key,
    expected_card,
)
from harness.graph.nodes.orchestrate import orchestrate_node
from harness.pipeline.surface.context import current_user_message
from harness.turn.node import NodeCtx, StopScope, TurnKey
from harness.turn.transcript import Transcript
from testkit.harness.scripted_genai import Reply, Request, Step, reply, text_part
from testkit.harness.scripted_tools import ask_user_call, plan_call, scripted_orchestrator
from testkit.harness.turn_driver import scripted_models

from ..support.graph.graph_turns import no_carried

QUESTION = "How has aid to Kenya changed since 2015?"
TREND = {"nothing_drawn": 0.1, "line_chart": 0.9, "bar_chart": 0.2, "stat_card": 0.3}

type Answer = Callable[[httpx2.Request], httpx2.Response | Awaitable[httpx2.Response]]


def _scores(*, nothing: float, line: float, bar: float, stat: float) -> dict[str, float]:
    return {"nothing_drawn": nothing, "line_chart": line, "bar_chart": bar, "stat_card": stat}


@pytest.mark.parametrize(
    ("scores", "size"),
    [
        (_scores(nothing=0.73, line=0.9, bar=0.1, stat=0.1), None),
        (_scores(nothing=0.729, line=0.9, bar=0.1, stat=0.1), "chart"),
        (_scores(nothing=0.1, line=0.2, bar=0.9, stat=0.8), "chart"),
        (_scores(nothing=0.1, line=0.2, bar=0.3, stat=0.4), "key_number"),
    ],
    ids=["nothing at the threshold", "line", "bar", "key number"],
)
def test_the_scores_give_one_size_or_none(scores: dict[str, float], size: str | None) -> None:
    assert expected_card(scores) == size


def _scored(request: httpx2.Request) -> httpx2.Response:
    del request
    return httpx2.Response(200, json={"answers": {k: {"noul": v} for k, v in TREND.items()}})


def _down(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("no route", request=request)


def _malformed(request: httpx2.Request) -> httpx2.Response:
    del request
    return httpx2.Response(200, json={"answers": {"line_chart": {"noul": 0.9}}})


async def _hangs(request: httpx2.Request) -> httpx2.Response:
    await asyncio.Event().wait()
    return _scored(request)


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


async def _once_jev_ended(request: Request) -> Reply:
    """The agent's reply, held until every Jev exchange has ended and been read."""
    del request
    await asyncio.gather(*jev_._exchanges, return_exceptions=True)
    await asyncio.sleep(0)
    return _REPLY


_REPLY = reply(text_part("Aid to Kenya rose."))


async def _run(
    step: Step,
    *,
    node_input: dict[str, Any] | None = None,
    events: list[Any] | None = None,
    state: dict[str, Any] | None = None,
    words: str = QUESTION,
    **inputs: Any,
) -> list[Any]:
    """The events of one `orchestrate` entry on `QUESTION`, of which the user wrote
    `words`, the model answering with `step`. They go to `events` as they come when
    it is given, and the entry reads and writes `state`."""
    heard: list[Any] = [] if events is None else events
    models = scripted_models(orchestrator=[step])
    node = orchestrate_node(
        orchestrator=scripted_orchestrator(),
        model=models.orchestrator_model,
        carried=no_carried,
    )
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": QUESTION, **inputs},
        state={} if state is None else state,
        transcript=Transcript(),
        emit=heard.append,
        stop=StopScope(),
    )
    token = current_user_message.set(words)
    try:
        await node.run(ctx, node_input)
    finally:
        current_user_message.reset(token)
    return heard


def _logged(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [
        getattr(record, JSON_FIELDS)
        for record in caplog.records
        if record.getMessage() == EXPECTED_CARD_LOG
    ]


def _everything_logged(caplog: pytest.LogCaptureFixture) -> str:
    """Every record's message, arguments, traceback and extra fields."""
    return caplog.text + repr([vars(record) for record in caplog.records])


@pytest.fixture(autouse=True)
def _fresh_log(caplog: pytest.LogCaptureFixture) -> None:
    _log_no_key.cache_clear()
    caplog.set_level(logging.INFO, logger="harness.graph.nodes.expected_card")


async def test_the_size_arrives_before_the_runs_first_event(
    jev: Callable[[Answer], list[dict[str, Any]]], caplog: pytest.LogCaptureFixture
) -> None:
    bodies = jev(_scored)

    events = await _run(_once_jev_ended)

    assert events[:2] == [AgentStatus(text="Reading your question"), CardExpected("chart")]
    assert events.count(CardExpected("chart")) == 1
    [body] = bodies
    assert body["state"] == {"user_query": QUESTION}
    assert body["questions"] == QUESTIONS
    [line] = _logged(caplog)
    assert (line["size"], line["reason"], line["scores"]) == ("chart", None, TREND)
    assert line["earlier_questions"] == 0
    assert "Kenya" not in _everything_logged(caplog)


@pytest.mark.parametrize(
    ("answer", "step", "reason"),
    [
        (_down, _once_jev_ended, "error"),
        (_malformed, _once_jev_ended, "error"),
        (_hangs, _REPLY, None),
    ],
    ids=["down", "malformed", "hanging"],
)
async def test_without_jevs_answer_the_turns_events_are_unchanged(
    jev: Callable[[Answer], list[dict[str, Any]]],
    caplog: pytest.LogCaptureFixture,
    answer: Answer,
    step: Step,
    reason: str | None,
) -> None:
    """A hanging Jev has written no line yet when the run ends."""
    unset = await _run(_REPLY)
    assert await _run(_REPLY) == unset
    # Two turns without a key write one line.
    assert [line["reason"] for line in _logged(caplog)] == ["no_key"]
    caplog.clear()
    jev(answer)

    async with asyncio.timeout(3):
        events = await _run(step)

    assert events == unset
    assert [line["reason"] for line in _logged(caplog)] == ([] if reason is None else [reason])
    assert "Kenya" not in _everything_logged(caplog)


async def test_a_fault_in_starting_jev_leaves_the_turn_unchanged(
    jev: Callable[[Answer], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise ValueError(f"cannot send {QUESTION}")

    unset = await _run(_REPLY)
    caplog.clear()
    jev(_scored)
    monkeypatch.setattr("harness.graph.nodes.expected_card.start_nouls", broken)

    assert await _run(_REPLY) == unset
    assert [line["reason"] for line in _logged(caplog)] == ["error"]
    assert "Kenya" not in _everything_logged(caplog)


async def test_a_turn_past_the_shared_cap_asks_nothing_and_says_so(
    jev: Callable[[Answer], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bodies = jev(_scored)
    monkeypatch.setattr(jev_, "JEV_MAX_IN_FLIGHT", 0)

    events = await _run(_once_jev_ended)

    assert bodies == []
    assert not any(isinstance(event, CardExpected) for event in events)
    assert [line["reason"] for line in _logged(caplog)] == ["in_flight_cap"]


async def test_a_chip_whose_message_the_harness_wrote_asks_nothing(
    jev: Callable[[Answer], list[dict[str, Any]]], caplog: pytest.LogCaptureFixture
) -> None:
    bodies = jev(_scored)

    events = await _run(_once_jev_ended, words="", earlier_questions=["Aid to Kenya?"])

    assert bodies == []
    assert not any(isinstance(event, CardExpected) for event in events)
    assert [line["reason"] for line in _logged(caplog)] == ["no_words"]


@pytest.mark.parametrize("stopped", [False, True], ids=["answered", "stopped"])
async def test_an_answer_after_the_first_event_or_a_stop_emits_nothing(
    jev: Callable[[Answer], list[dict[str, Any]]],
    caplog: pytest.LogCaptureFixture,
    stopped: bool,
) -> None:
    release, model_called = asyncio.Event(), asyncio.Event()

    async def late(request: httpx2.Request) -> httpx2.Response:
        await release.wait()
        return _scored(request)

    async def step(request: Request) -> Reply:
        del request
        model_called.set()
        if stopped:
            await asyncio.Event().wait()
        return _REPLY

    jev(late)
    events: list[Any] = []
    run = asyncio.create_task(_run(step, events=events))
    await model_called.wait()
    if stopped:
        run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    [exchange] = jev_._exchanges
    release.set()
    await exchange
    await asyncio.sleep(0)

    assert not any(isinstance(event, CardExpected) for event in events)
    [line] = _logged(caplog)
    assert (line["size"], line["reason"], line["scores"]) == (None, "late", TREND)


@pytest.mark.parametrize(
    ("inputs", "node_input"),
    [
        ({"canvas_digest": '{"cards_on_canvas": 1}'}, None),
        ({}, {"answers": None, "status": "Reading your data", "text": "The user brought GDP."}),
    ],
    ids=["cards on the canvas", "datasets from Search"],
)
async def test_a_first_question_is_asked_as_worded_whatever_the_turn_opens_with(
    jev: Callable[[Answer], list[dict[str, Any]]],
    inputs: dict[str, Any],
    node_input: dict[str, Any] | None,
) -> None:
    bodies = jev(_scored)

    events = await _run(_once_jev_ended, node_input=node_input, **inputs)

    assert events[1] == CardExpected("chart")
    [body] = bodies
    assert (body["questions"], body["state"]) == (QUESTIONS, {"user_query": QUESTION})


async def test_a_follow_up_tells_jev_to_read_it_with_the_earlier_questions(
    jev: Callable[[Answer], list[dict[str, Any]]], caplog: pytest.LogCaptureFixture
) -> None:
    bodies = jev(_scored)
    earlier = ["Aid to Kenya?", "And to Uganda?"]

    events = await _run(_once_jev_ended, earlier_questions=earlier)

    assert events[1] == CardExpected("chart")
    [body] = bodies
    assert body["state"] == {"user_query": QUESTION, "earlier_questions": earlier}
    for name, asked in body["questions"].items():
        plain = QUESTIONS[name]
        assert asked["instructions"] == (
            f"{plain['instructions']} Read `user_query` with `earlier_questions`."
        )
        assert asked["criteria"] == plain["criteria"]
    [line] = _logged(caplog)
    assert line["earlier_questions"] == 2
    assert "Kenya" not in _everything_logged(caplog)


@pytest.mark.parametrize(
    ("answers", "hand_off"),
    [
        ("ask_user", ask_user_call("Which?", "A", "B")),
        ("plan", plan_call("rank donors", "the top 5")),
    ],
)
async def test_a_run_that_reads_the_answer_to_its_own_call_does_not_ask_jev_again(
    jev: Callable[[Answer], list[dict[str, Any]]], answers: str, hand_off: types.Part
) -> None:
    bodies = jev(_scored)
    state: dict[str, Any] = {}
    await _run(reply(hand_off), state=state)
    await asyncio.gather(*jev_._exchanges)
    assert len(bodies) == 1

    resumed = await _run(
        _once_jev_ended,
        node_input={"answers": answers, "status": "Reading the answer", "text": "It is done."},
        state=state,
    )

    assert len(bodies) == 1
    assert not any(isinstance(event, CardExpected) for event in resumed)
