"""The session's title: when a turn asks for one, what Jev and the model are
sent, and that nothing in the turn waits for either or hears of their faults.

The `orchestrate` node runs on its own (`support.graph.orchestrate_entry`) with a
scripted title writer.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from typing import Any

import httpx2
import pytest
from common.moves import jev as jev_
from common.service.lifecycle import LIFECYCLE
from common.service.logging import JSON_FIELDS
from google.genai import errors, types
from harness.agents.host.events import SessionTitled
from harness.graph.nodes.expected_card import QUESTIONS
from harness.graph.nodes.session_title import SESSION_TITLE_LOG, TITLE_QUESTIONS
from testkit.harness.scripted_genai import Reply, Request, reply
from testkit.harness.scripted_tools import ask_user_call, plan_call

from ..support.graph.orchestrate_entry import (
    QUESTION,
    REPLY,
    Answer,
    everything_logged,
    run_entry,
)

TITLE = "Health aid to Kenya"
STORED = "Remittances to Ghana"


class Writer:
    """A title writer that answers `TITLE`, or raises `fault`, once `release` is set."""

    def __init__(self, title: str | None = TITLE, *, fault: Exception | None = None) -> None:
        self.asked: list[tuple[str, list[str]]] = []
        self.release = asyncio.Event()
        self.release.set()
        self._title, self._fault = title, fault

    async def __call__(self, question: str, earlier: Sequence[str]) -> str | None:
        self.asked.append((question, list(earlier)))
        await self.release.wait()
        if self._fault is not None:
            raise self._fault
        return self._title


async def _settled() -> None:
    """Wait for every Jev exchange and title still running."""
    while running := [task for task in LIFECYCLE._kept if not task.done()]:
        await asyncio.wait(running)
    await asyncio.sleep(0)


async def _once_settled(request: Request) -> Reply:
    """The agent's reply, held until the title has been written or given up."""
    del request
    await _settled()
    return REPLY


def _scores(*, moved: float, measure: float) -> Answer:
    """Jev answering the title's request with these scores and failing any other."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        if b"session_title" not in request.content:
            return httpx2.Response(500, request=request)
        nouls = {"moved": {"noul": moved}, "measure": {"noul": measure}}
        return httpx2.Response(200, json={"answers": nouls})

    return answer


def _down(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(503, request=request)


def _titles(events: list[Any]) -> list[str]:
    return [event.title for event in events if isinstance(event, SessionTitled)]


def _logged(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [
        getattr(record, JSON_FIELDS)
        for record in caplog.records
        if record.getMessage() == SESSION_TITLE_LOG
    ]


@pytest.fixture(autouse=True)
def _info_log(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="harness.graph.nodes.session_title")


@pytest.mark.parametrize("earlier", [[], ["Aid to Uganda?"]], ids=["first turn", "still untitled"])
async def test_a_session_with_no_title_gets_one_without_a_jev_key(
    caplog: pytest.LogCaptureFixture, earlier: list[str]
) -> None:
    writer = Writer()

    events = await run_entry(_once_settled, write_title=writer, earlier_questions=earlier)

    assert _titles(events) == [TITLE]
    assert writer.asked == [(QUESTION, earlier)]
    [line] = _logged(caplog)
    assert (line["outcome"], line["had_title"], line["earlier_questions"]) == (
        "written",
        False,
        len(earlier),
    )
    logged = everything_logged(caplog)
    assert TITLE not in logged and QUESTION not in logged


@pytest.mark.parametrize(
    ("moved", "measure", "rewritten"),
    [(0.5, 0.9, True), (0.49, 0.5, False), (0.1, 0.49, True)],
    ids=["moved", "still fits", "names no measure"],
)
async def test_a_stored_title_is_rewritten_when_the_topic_moved_or_it_names_no_measure(
    jev: Callable[[Answer], list[dict[str, Any]]],
    caplog: pytest.LogCaptureFixture,
    moved: float,
    measure: float,
    rewritten: bool,
) -> None:
    bodies, writer = jev(_scores(moved=moved, measure=measure)), Writer()
    earlier = ["Remittances to Ghana?"]

    events = await run_entry(
        _once_settled, write_title=writer, session_title=STORED, earlier_questions=earlier
    )

    assert _titles(events) == ([TITLE] if rewritten else [])
    assert writer.asked == ([(QUESTION, earlier)] if rewritten else [])
    # The title has a request of its own, so the cards' is what it is without one.
    cards, title = bodies
    assert cards["state"] == {"user_query": QUESTION, "earlier_questions": earlier}
    assert list(cards["questions"]) == list(QUESTIONS)
    assert title["questions"] == TITLE_QUESTIONS
    assert title["state"] == {
        "session_title": STORED,
        "user_query": QUESTION,
        "earlier_questions": earlier,
    }
    [line] = _logged(caplog)
    assert (line["outcome"], line["scores"]) == (
        "written" if rewritten else "kept",
        {"moved": moved, "measure": measure},
    )
    logged = everything_logged(caplog)
    assert not any(text in logged for text in (TITLE, STORED, QUESTION))


@pytest.mark.parametrize("title", [None, STORED], ids=["untitled", "titled"])
@pytest.mark.parametrize("case", ["chip", "no words", "resumed", "titles off"])
async def test_a_turn_with_no_new_question_or_no_title_model_asks_nothing(
    jev: Callable[[Answer], list[dict[str, Any]]],
    caplog: pytest.LogCaptureFixture,
    case: str,
    title: str | None,
) -> None:
    writer = Writer()
    entry: dict[str, Any] = {"write_title": writer}
    match case:
        case "chip":
            entry["words"] = ""
        case "no words":
            entry["words"] = None
        case "titles off":
            entry["write_title"] = None
        case "resumed":
            entry["state"] = {}
            await run_entry(reply(ask_user_call("Which?", "A", "B")), state=entry["state"])
            entry["node_input"] = {"answers": "ask_user", "status": "Reading", "text": "A."}
    bodies = jev(_scores(moved=1.0, measure=0.0))

    events = await run_entry(_once_settled, session_title=title, **entry)

    assert _titles(events) == []
    assert writer.asked == []
    assert not any("session_title" in body["state"] for body in bodies)
    assert _logged(caplog) == []


@pytest.mark.parametrize(
    "hand_off",
    [ask_user_call("Which?", "A", "B"), plan_call("rank donors", "the top 5")],
    ids=["ask", "plan"],
)
async def test_a_title_written_after_the_run_handed_off_is_still_emitted(
    hand_off: types.Part,
) -> None:
    writer = Writer()
    writer.release.clear()
    events: list[Any] = []

    async with asyncio.timeout(3):
        await run_entry(reply(hand_off), events=events, write_title=writer)
        assert _titles(events) == []
        writer.release.set()
        await _settled()

    assert _titles(events) == [TITLE]


_LIMITED = errors.ClientError(429, {"error": {"message": f"quota for {QUESTION}"}})


@pytest.mark.parametrize(
    ("writer", "outcome", "status"),
    [
        (lambda: Writer(fault=_LIMITED), "model_error", 429),
        (lambda: Writer(fault=TimeoutError(QUESTION)), "model_error", None),
        (lambda: Writer(None), "unusable", None),
    ],
    ids=["rate limited", "timed out", "no usable title"],
)
async def test_a_failing_model_leaves_the_turns_events_unchanged(
    caplog: pytest.LogCaptureFixture,
    writer: Callable[[], Writer],
    outcome: str,
    status: int | None,
) -> None:
    unset = await run_entry(REPLY)

    assert await run_entry(_once_settled, write_title=writer()) == unset
    [line] = _logged(caplog)
    assert (line["outcome"], line.get("status")) == (outcome, status)
    assert QUESTION not in everything_logged(caplog)


async def test_a_slow_model_holds_up_nothing() -> None:
    unset = await run_entry(REPLY)
    writer = Writer()
    writer.release.clear()

    async with asyncio.timeout(3):
        events = await run_entry(REPLY, write_title=writer)

    assert events == unset
    writer.release.set()
    await _settled()


@pytest.mark.parametrize("case", ["no_key", "in_flight_cap", "jev_error"])
async def test_without_jevs_answer_a_stored_title_is_kept(
    jev: Callable[[Answer], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    unset = await run_entry(REPLY)
    if case != "no_key":
        jev(_down)
    if case == "in_flight_cap":
        monkeypatch.setattr(jev_, "JEV_MAX_IN_FLIGHT", 0)
    writer = Writer()

    events = await run_entry(_once_settled, write_title=writer, session_title=STORED)

    assert events == unset
    assert writer.asked == []
    assert [line["outcome"] for line in _logged(caplog)] == [case]


async def test_a_fault_in_starting_the_title_leaves_the_turn_unchanged(
    jev: Callable[[Answer], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise ValueError(f"cannot send {QUESTION}")

    unset = await run_entry(REPLY)
    jev(_down)
    monkeypatch.setattr("harness.graph.nodes.session_title.start_questions", broken)

    assert await run_entry(REPLY, write_title=Writer(), session_title=STORED) == unset
    assert [line["outcome"] for line in _logged(caplog)] == ["error"]
    assert QUESTION not in everything_logged(caplog)
