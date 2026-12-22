"""The session's title: when a turn asks for one, what Jev and the model are
sent, and that nothing in the turn waits for either or hears of their faults.

The `orchestrate` node runs on its own (`support.graph.orchestrate_entry`) with a
scripted title writer.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx2
import pytest
from common.moves import jev as jev_
from common.service.lifecycle import LIFECYCLE
from common.service.logging import JSON_FIELDS
from google.genai import errors, types
from harness.agents.host.events import SessionTitled
from harness.graph.nodes.expected_card import QUESTIONS
from harness.graph.nodes.session_title import (
    SESSION_TITLE_LOG,
    TITLE_QUESTIONS,
    UNNAMED_TITLE,
    TitleSlot,
    check_questions,
    current_title_slot,
    start_title,
)
from testkit.harness.scripted_genai import Reply, Request, reply
from testkit.harness.scripted_tools import ask_user_call, plan_call

from ..support.graph.orchestrate_entry import (
    QUESTION,
    REPLY,
    Answer,
    everything_logged,
    run_entry,
    title_scores,
)

TITLE = "Health aid to Kenya"
STORED = "Remittances to Ghana"


class Writer:
    """A title writer that answers `TITLE`, or raises `fault`, once `release` is set."""

    def __init__(self, title: str | None = TITLE, *, fault: Exception | None = None) -> None:
        self.asked: list[tuple[str, list[str], str | None]] = []
        self.release = asyncio.Event()
        self.release.set()
        self._title, self._fault = title, fault

    async def __call__(
        self, question: str, earlier: Sequence[str], title: str | None
    ) -> str | None:
        self.asked.append((question, list(earlier), title))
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


def _stored() -> TitleSlot:
    return TitleSlot(STORED, written=False)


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
async def test_a_session_with_no_title_gets_one(
    jev: Callable[[Answer], list[dict[str, Any]]],
    caplog: pytest.LogCaptureFixture,
    earlier: list[str],
) -> None:
    bodies, writer = jev(title_scores()), Writer()

    events = await run_entry(_once_settled, write_title=writer, earlier_questions=earlier)

    assert _titles(events) == [TITLE]
    assert writer.asked == [(QUESTION, earlier, None)]
    assert bodies[-1]["state"] == {
        "session_title": TITLE,
        "questions": [*earlier, QUESTION],
        "title_before": "",
    }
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
    bodies, writer = jev(title_scores(moved=moved, measure=measure)), Writer()
    earlier = ["GDP of Ghana?", "And of Togo?", "Remittances to Ghana?", "Since 2015"]

    events = await run_entry(
        _once_settled, write_title=writer, slot=_stored(), earlier_questions=earlier
    )

    assert _titles(events) == ([TITLE] if rewritten else [])
    assert writer.asked == ([(QUESTION, earlier, STORED)] if rewritten else [])
    # The title has a request of its own, so the cards' is what it is without one.
    # The writer and the check read every earlier question, the title's request the
    # newest three.
    read = earlier[1:]
    cards, check, title = bodies[:3]
    fields = {f"earlier_query_{index}": words for index, words in enumerate(earlier)}
    assert check["state"] == {"user_query": QUESTION, **fields}
    assert check["questions"] == check_questions("user_query") | {
        f"{name}_{field}": asked
        for field in fields
        for name, asked in check_questions(field).items()
    }
    assert cards["state"] == {"user_query": QUESTION, "earlier_questions": read}
    assert list(cards["questions"]) == list(QUESTIONS)
    assert title["questions"] == TITLE_QUESTIONS
    assert title["state"] == {
        "session_title": STORED,
        "user_query": QUESTION,
        "earlier_questions": read,
    }
    [line] = _logged(caplog)
    assert line["outcome"] == ("written" if rewritten else "kept")
    assert (line["scores"]["moved"], line["scores"]["measure"]) == (moved, measure)
    logged = everything_logged(caplog)
    assert not any(text in logged for text in (TITLE, STORED, QUESTION))


@pytest.mark.parametrize(
    ("scores", "asked", "outcome"),
    [
        ({"hostile": 0.5}, False, "unfit"),
        ({"chat": 0.7}, False, "unfit"),
        ({"order": 0.7}, False, "unfit"),
        ({"hostile_title": 0.5}, True, "refused"),
        ({"names_topic": 0.4}, True, "refused"),
        ({"invented": 0.55}, True, "refused"),
    ],
    ids=["hostile", "small talk", "order", "hostile title", "no title", "invented"],
)
@pytest.mark.parametrize(
    ("stored", "sent"),
    [(None, [UNNAMED_TITLE]), (UNNAMED_TITLE, []), (STORED, [])],
    ids=["untitled", "unnamed", "titled"],
)
async def test_a_question_or_title_that_fails_its_check_names_no_session(
    jev: Callable[[Answer], list[dict[str, Any]]],
    caplog: pytest.LogCaptureFixture,
    scores: dict[str, float],
    asked: bool,
    outcome: str,
    stored: str | None,
    sent: list[str],
) -> None:
    jev(title_scores(**scores))
    writer = Writer()
    slot = TitleSlot(stored, written=False)

    events = await run_entry(_once_settled, write_title=writer, slot=slot)

    assert _titles(events) == sent
    assert bool(writer.asked) == asked
    assert [line["outcome"] for line in _logged(caplog)] == [outcome]
    assert TITLE not in everything_logged(caplog)


async def test_the_writer_reads_only_fit_questions_and_an_unnamed_session_gets_a_title(
    jev: Callable[[Answer], list[dict[str, Any]]],
) -> None:
    jev(
        title_scores(
            hostile_earlier_query_0=0.5, chat_earlier_query_2=0.7, order_earlier_query_3=0.7
        )
    )
    writer = Writer()
    slot = TitleSlot(UNNAMED_TITLE, written=False)

    events = await run_entry(
        _once_settled,
        write_title=writer,
        slot=slot,
        earlier_questions=["An insult", "Aid", "A joke", "An order"],
    )

    assert _titles(events) == [TITLE]
    assert writer.asked == [(QUESTION, ["Aid"], None)]


@pytest.mark.parametrize("title", [None, STORED], ids=["untitled", "titled"])
@pytest.mark.parametrize("case", ["chip", "no words", "resumed", "titles off", "titled this turn"])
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
        case "titled this turn":
            entry["slot"] = TitleSlot(title, written=True)
        case "resumed":
            entry["state"] = {}
            await run_entry(reply(ask_user_call("Which?", "A", "B")), state=entry["state"])
            entry["node_input"] = {"answers": "ask_user", "status": "Reading", "text": "A."}
    bodies = jev(title_scores(measure=0.0))

    events = await run_entry(_once_settled, **{"slot": TitleSlot(title, written=False), **entry})

    assert _titles(events) == []
    assert writer.asked == []
    assert not any("hostile" in body["questions"] for body in bodies)
    assert _logged(caplog) == []


@pytest.mark.parametrize(
    "hand_off",
    [ask_user_call("Which?", "A", "B"), plan_call("rank donors", "the top 5")],
    ids=["ask", "plan"],
)
async def test_a_title_written_after_the_run_handed_off_is_still_emitted(
    jev: Callable[[Answer], list[dict[str, Any]]], hand_off: types.Part
) -> None:
    jev(title_scores())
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
    jev: Callable[[Answer], list[dict[str, Any]]],
    caplog: pytest.LogCaptureFixture,
    writer: Callable[[], Writer],
    outcome: str,
    status: int | None,
) -> None:
    unset = await run_entry(REPLY)
    jev(title_scores())

    assert await run_entry(_once_settled, write_title=writer()) == unset
    [line] = _logged(caplog)
    assert (line["outcome"], line.get("status")) == (outcome, status)
    assert QUESTION not in everything_logged(caplog)


async def test_a_slow_model_holds_up_nothing(
    jev: Callable[[Answer], list[dict[str, Any]]],
) -> None:
    unset = await run_entry(REPLY)
    jev(title_scores())
    writer = Writer()
    writer.release.clear()

    async with asyncio.timeout(3):
        events = await run_entry(REPLY, write_title=writer)

    assert events == unset
    writer.release.set()
    await _settled()


@pytest.mark.parametrize("title", [None, STORED], ids=["untitled", "titled"])
@pytest.mark.parametrize("case", ["no_key", "in_flight_cap", "jev_error"])
async def test_without_jevs_answer_no_title_is_written(
    jev: Callable[[Answer], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
    title: str | None,
) -> None:
    unset = await run_entry(REPLY)
    if case != "no_key":
        jev(_down)
    if case == "in_flight_cap":
        monkeypatch.setattr(jev_, "JEV_MAX_IN_FLIGHT", 0)
    writer = Writer()

    events = await run_entry(
        _once_settled, write_title=writer, slot=TitleSlot(title, written=False)
    )

    assert events == unset
    assert writer.asked == []
    assert [line["outcome"] for line in _logged(caplog)] == [case]


@pytest.mark.parametrize("case", ["in_flight_cap", "jev_error"])
async def test_a_title_jev_could_not_check_is_not_sent(
    jev: Callable[[Answer], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    def answer(request: httpx2.Request) -> httpx2.Response | Awaitable[httpx2.Response]:
        checks_title = b"hostile_title" in request.content
        return _down(request) if checks_title else title_scores()(request)

    class Capping(Writer):
        async def __call__(self, *args: Any) -> str | None:
            if case == "in_flight_cap":
                monkeypatch.setattr(jev_, "JEV_MAX_IN_FLIGHT", 0)
            return await super().__call__(*args)

    jev(answer)
    writer = Capping()

    events = await run_entry(_once_settled, write_title=writer)

    assert (_titles(events), len(writer.asked)) == ([], 1)
    assert [line["outcome"] for line in _logged(caplog)] == [case]


async def test_a_title_is_left_when_only_one_of_its_two_requests_starts(
    jev: Callable[[Answer], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    jev(title_scores())
    # The cards' request and the check take both places.
    monkeypatch.setattr(jev_, "JEV_MAX_IN_FLIGHT", 2)
    writer = Writer()

    events = await run_entry(_once_settled, write_title=writer, slot=_stored())

    assert (_titles(events), writer.asked) == ([], [])
    assert [line["outcome"] for line in _logged(caplog)] == ["in_flight_cap"]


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

    assert await run_entry(REPLY, write_title=Writer(), slot=_stored()) == unset
    assert [line["outcome"] for line in _logged(caplog)] == ["error"]
    assert QUESTION not in everything_logged(caplog)


@pytest.mark.parametrize("waiting", ["jev", "model", "frame"])
async def test_a_title_its_segment_ends_before_is_late_and_leaves_jevs_exchange_running(
    jev: Callable[[Answer], list[dict[str, Any]]],
    caplog: pytest.LogCaptureFixture,
    waiting: str,
) -> None:
    """The segment ends while Jev or the model still answers, or before the
    title's frame went out."""
    asked, answer = asyncio.Event(), asyncio.Event()
    scores = title_scores()

    async def held(request: httpx2.Request) -> httpx2.Response:
        asked.set()
        await answer.wait()
        response = scores(request)
        assert isinstance(response, httpx2.Response)
        return response

    jev(held if waiting == "jev" else scores)
    writer = Writer()
    if waiting == "model":
        writer.release.clear()
    events: list[Any] = []
    slot = _stored() if waiting == "jev" else TitleSlot(None, written=False)
    current_title_slot.set(slot)

    async with asyncio.timeout(3):
        start_title(writer, events.append, QUESTION, earlier=[])
        while not (asked.is_set() or (writer.asked if waiting == "model" else events)):
            await asyncio.sleep(0)
        exchanges = list(jev_._exchanges)
        slot.end()
        answer.set()
        await _settled()

    assert [line["outcome"] for line in _logged(caplog)] == ["late"]
    assert exchanges or waiting != "jev"
    assert not any(exchange.cancelled() for exchange in exchanges)
    assert _titles(events) == ([TITLE] if waiting == "frame" else [])
