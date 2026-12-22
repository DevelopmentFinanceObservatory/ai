"""The session's title: when a segment asks for one, what Jev and the model are
sent, what the work emits, and that it raises nothing.

`start_title` runs on its own with a scripted title writer.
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
from google.genai import errors
from harness.agents.host.events import QuestionsJudged, SessionTitled
from harness.agents.models.title import PromptBlockedError
from harness.studio.session_title import (
    SESSION_TITLE_LOG,
    TITLE_QUESTIONS,
    UNNAMED_TITLE,
    TitleWork,
    check_questions,
    start_title,
)
from harness.turn.conversation.state import ConversationState
from harness.wire.requests import ClientFeature

from ..support.jev import Answer, title_scores

type Jev = Callable[[Answer], list[dict[str, Any]]]

QUESTION = "How has aid to Kenya changed since 2015?"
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


def _conversation(
    *, title: str | None = None, history: Sequence[str] = (), turn: int | None = None
) -> ConversationState:
    """A conversation whose open turn, `turn` or the one after `history`, is asked by
    a client that shows titles."""
    turn_index = len(history) + 1 if turn is None else turn
    return ConversationState(
        conversation_id="c",
        turn_index=turn_index,
        title=title,
        title_turn=turn_index - 1 if title is not None else None,
        title_questions=[
            {"turn": number, "words": words} for number, words in enumerate(history, start=1)
        ],
        client_features=frozenset({ClientFeature.SESSION_TITLE}),
    )


async def _run(
    writer: Writer | None, conversation: ConversationState, message: str = QUESTION, **inputs: Any
) -> list[Any]:
    """What one segment's title work emits, each `SessionTitled` translated at once."""
    events: list[Any] = []
    work: TitleWork | None = None

    def emit(event: Any) -> None:
        events.append(event)
        if isinstance(event, SessionTitled):
            assert work is not None
            work.translated.set()

    work = start_title(writer, emit, conversation, {"message": message, **inputs})
    async with asyncio.timeout(3):
        await _settled()
    return events


async def _settled() -> None:
    """Wait for every Jev exchange and title still running."""
    while running := [task for task in LIFECYCLE._kept if not task.done()]:
        await asyncio.wait(running)
    await asyncio.sleep(0)


def _down(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(503, request=request)


def _logged(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [
        getattr(record, JSON_FIELDS)
        for record in caplog.records
        if record.getMessage() == SESSION_TITLE_LOG
    ]


def _everything_logged(caplog: pytest.LogCaptureFixture) -> str:
    return caplog.text + repr([vars(record) for record in caplog.records])


@pytest.fixture(autouse=True)
def _info_log(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="harness.studio.session_title")


@pytest.mark.parametrize("history", [[], ["Aid to Uganda?"]], ids=["first turn", "still untitled"])
async def test_a_session_with_no_title_gets_one(
    jev: Jev, caplog: pytest.LogCaptureFixture, history: list[str]
) -> None:
    bodies, writer = jev(title_scores()), Writer()
    turn = len(history) + 1

    events = await _run(writer, _conversation(history=history))

    assert events == [QuestionsJudged(((turn, QUESTION),)), SessionTitled(TITLE)]
    assert writer.asked == [(QUESTION, history, None)]
    assert [body["state"] for body in bodies] == [
        {"user_query": QUESTION},
        {"session_title": TITLE, "questions": [*history, QUESTION], "title_before": ""},
    ]
    [line] = _logged(caplog)
    assert (line["outcome"], line["had_title"], line["earlier_questions"]) == (
        "written",
        False,
        len(history),
    )
    logged = _everything_logged(caplog)
    assert TITLE not in logged and QUESTION not in logged


@pytest.mark.parametrize(
    ("moved", "measure", "rewritten"),
    [(0.5, 0.9, True), (0.49, 0.5, False), (0.1, 0.49, True)],
    ids=["moved", "still fits", "names no measure"],
)
async def test_a_stored_title_is_rewritten_when_the_topic_moved_or_it_names_no_measure(
    jev: Jev,
    caplog: pytest.LogCaptureFixture,
    moved: float,
    measure: float,
    rewritten: bool,
) -> None:
    """The questions of ten earlier turns are not judged again. A title that is kept
    costs two requests and five scores."""
    bodies, writer = jev(title_scores(moved=moved, measure=measure)), Writer()
    history = [f"Remittances to country {number}?" for number in range(10)]

    events = await _run(writer, _conversation(title=STORED, history=history))

    assert events == [
        QuestionsJudged(((11, QUESTION),)),
        SessionTitled(TITLE if rewritten else None),
    ]
    assert writer.asked == ([(QUESTION, history, STORED)] if rewritten else [])
    asked = [(body["questions"], body["state"]) for body in bodies[:2]]
    assert asked == [
        (check_questions("user_query"), {"user_query": QUESTION}),
        (
            TITLE_QUESTIONS,
            {
                "session_title": STORED,
                "user_query": QUESTION,
                "earlier_questions": history[-3:],
            },
        ),
    ]
    assert sum(len(questions) for questions, _ in asked) == 5
    assert len(bodies) == (3 if rewritten else 2)
    [line] = _logged(caplog)
    assert line["outcome"] == ("written" if rewritten else "kept")
    assert (line["scores"]["moved"], line["scores"]["measure"]) == (moved, measure)
    logged = _everything_logged(caplog)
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
    ("stored", "turn", "fork", "sent"),
    [
        (None, 1, False, UNNAMED_TITLE),
        (None, 1, True, None),
        (None, 2, False, None),
        (UNNAMED_TITLE, 2, False, None),
        (STORED, 2, False, None),
    ],
    ids=["first turn", "fork", "untitled", "unnamed", "titled"],
)
async def test_a_question_or_title_that_fails_its_check_names_no_session(
    jev: Jev,
    caplog: pytest.LogCaptureFixture,
    scores: dict[str, float],
    asked: bool,
    outcome: str,
    stored: str | None,
    turn: int,
    fork: bool,
    sent: str | None,
) -> None:
    """Only a conversation's own first turn is told it has no name."""
    jev(title_scores(**scores))
    writer = Writer()
    authored = {"authored_message": QUESTION} if fork else {}

    events = await _run(writer, _conversation(title=stored, turn=turn), **authored)

    assert events == [QuestionsJudged(((turn, QUESTION),) if asked else ()), SessionTitled(sent)]
    assert bool(writer.asked) == asked
    assert [line["outcome"] for line in _logged(caplog)] == [outcome]
    assert TITLE not in _everything_logged(caplog)


@pytest.mark.parametrize("fit", [True, False], ids=["fit question", "unfit question"])
async def test_a_forks_questions_are_judged_with_its_first_and_only_the_fit_ones_read(
    jev: Jev, fit: bool
) -> None:
    bodies = jev(
        title_scores(
            chat=0.0 if fit else 0.9,
            hostile_earlier_query_0=0.5,
            chat_earlier_query_2=0.7,
            order_earlier_query_3=0.7,
        )
    )
    writer = Writer()
    brought = ["An insult", "Aid", "A joke", "An order"]

    events = await _run(
        writer,
        _conversation(),
        "User: Aid Assistant: It rose. And now?",
        authored_message="And now?",
        authored_earlier=brought,
    )

    own = ((1, "And now?"),) if fit else ()
    assert events == [QuestionsJudged(((0, "Aid"), *own)), SessionTitled(TITLE if fit else None)]
    assert writer.asked == ([("And now?", ["Aid"], None)] if fit else [])
    assert bodies[0]["state"] == {
        "user_query": "And now?",
        **{f"earlier_query_{index}": words for index, words in enumerate(brought)},
    }
    assert "It rose" not in repr((bodies, writer.asked))


async def test_a_turn_carried_on_judges_a_forks_questions_once_more_and_reads_none_twice(
    jev: Jev,
) -> None:
    """The first segment's verdict was stored and its writer cut."""
    jev(title_scores())
    writer, conversation = Writer(), _conversation()
    conversation.keep_title_questions([(0, "Aid"), (1, "And now?")], alone=False)

    events = await _run(
        writer, conversation, "Recap", authored_message="And now?", authored_earlier=["Aid"]
    )

    assert events[-1] == SessionTitled(TITLE)
    assert writer.asked == [("And now?", ["Aid"], None)]


@pytest.mark.parametrize("title", [None, STORED], ids=["untitled", "titled"])
@pytest.mark.parametrize(
    "case", ["chip", "blank", "blank authored", "titles off", "finished", "not declared"]
)
async def test_a_turn_with_no_title_to_write_asks_nothing(
    jev: Jev, caplog: pytest.LogCaptureFixture, case: str, title: str | None
) -> None:
    writer, conversation = Writer(), _conversation(title=title, turn=2)
    message, inputs = QUESTION, {}
    match case:
        case "chip":
            conversation.turn.applied_choice = {"choice_id": "c", "option_id": "o"}
        case "blank":
            message = " "
        case "blank authored":
            inputs = {"authored_message": " "}
        case "finished":
            conversation.title_turn = 2
        case "not declared":
            conversation.client_features = frozenset({ClientFeature.UNIT_QUESTION})
    bodies = jev(title_scores(measure=0.0))

    events = await _run(None if case == "titles off" else writer, conversation, message, **inputs)

    assert (events, writer.asked, bodies, _logged(caplog)) == ([], [], [], [])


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
async def test_a_failing_model_leaves_the_verdict_and_finishes_nothing(
    jev: Jev,
    caplog: pytest.LogCaptureFixture,
    writer: Callable[[], Writer],
    outcome: str,
    status: int | None,
) -> None:
    jev(title_scores())

    assert await _run(writer(), _conversation()) == [QuestionsJudged(((1, QUESTION),))]
    [line] = _logged(caplog)
    assert (line["outcome"], line.get("status")) == (outcome, status)
    assert QUESTION not in _everything_logged(caplog)


@pytest.mark.parametrize(
    ("title", "turn", "sent"), [(None, 1, UNNAMED_TITLE), (STORED, 2, None)], ids=["first", "later"]
)
async def test_a_question_whose_prompt_is_blocked_finishes_the_title_and_is_kept_from_the_next(
    jev: Jev, caplog: pytest.LogCaptureFixture, title: str | None, turn: int, sent: str | None
) -> None:
    """The questions before it are dropped too, since Gemini may have blocked any
    of them."""
    jev(title_scores())
    conversation = _conversation(title=title, turn=turn)
    conversation.title_questions = [{"turn": 1, "words": "Aid"}]

    events = await _run(Writer(fault=PromptBlockedError()), conversation)

    assert events[-2:] == [QuestionsJudged((), alone=True), SessionTitled(sent)]
    conversation.keep_title_questions(events[-2].fit, alone=events[-2].alone)
    assert conversation.title_questions == []
    assert [line["outcome"] for line in _logged(caplog)] == ["blocked"]


@pytest.mark.parametrize("title", [None, STORED], ids=["untitled", "titled"])
@pytest.mark.parametrize("case", ["no_key", "in_flight_cap", "jev_error"])
async def test_without_jevs_answer_no_title_is_written(
    jev: Jev,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
    title: str | None,
) -> None:
    if case != "no_key":
        jev(_down)
    if case == "in_flight_cap":
        monkeypatch.setattr(jev_, "JEV_TITLES_IN_FLIGHT", 0)
    writer = Writer()

    events = await _run(writer, _conversation(title=title, turn=2))

    assert (events, writer.asked) == ([], [])
    assert [line["outcome"] for line in _logged(caplog)] == [case]


@pytest.mark.parametrize("case", ["in_flight_cap", "jev_error"])
async def test_a_title_jev_could_not_check_is_not_sent(
    jev: Jev,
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
                monkeypatch.setattr(jev_, "JEV_TITLES_IN_FLIGHT", 0)
            return await super().__call__(*args)

    jev(answer)
    writer = Capping()

    events = await _run(writer, _conversation())

    assert (events, len(writer.asked)) == ([QuestionsJudged(((1, QUESTION),))], 1)
    assert [line["outcome"] for line in _logged(caplog)] == [case]


async def test_a_question_is_judged_when_only_its_check_starts(
    jev: Jev, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    jev(title_scores())
    monkeypatch.setattr(jev_, "JEV_TITLES_IN_FLIGHT", 1)
    writer = Writer()

    events = await _run(writer, _conversation(title=STORED, turn=2))

    assert (events, writer.asked) == ([QuestionsJudged(((2, QUESTION),))], [])
    assert [line["outcome"] for line in _logged(caplog)] == ["in_flight_cap"]


async def test_a_fault_in_starting_the_title_is_logged_and_not_raised(
    jev: Jev, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise ValueError(f"cannot send {QUESTION}")

    jev(_down)
    monkeypatch.setattr("harness.studio.session_title.start_questions", broken)

    assert await _run(Writer(), _conversation()) == []
    assert [line["outcome"] for line in _logged(caplog)] == ["error"]
    assert QUESTION not in _everything_logged(caplog)


@pytest.mark.parametrize("waiting", ["jev", "model", "frame"])
async def test_a_title_its_segment_ends_before_is_late_and_leaves_jevs_exchange_running(
    jev: Jev, caplog: pytest.LogCaptureFixture, waiting: str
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

    async with asyncio.timeout(3):
        work = start_title(writer, events.append, _conversation(), {"message": QUESTION})
        assert work is not None
        while not {
            "jev": asked.is_set(),
            "model": bool(writer.asked),
            "frame": SessionTitled(TITLE) in events,
        }[waiting]:
            await asyncio.sleep(0)
        exchanges = list(jev_._title_exchanges)
        work.task.cancel()
        answer.set()
        await _settled()

    assert [line["outcome"] for line in _logged(caplog)] == ["late"]
    assert exchanges or waiting != "jev"
    assert not any(exchange.cancelled() for exchange in exchanges)
    judged = QuestionsJudged(((1, QUESTION),))
    assert (
        events == {"jev": [], "model": [judged], "frame": [judged, SessionTitled(TITLE)]}[waiting]
    )
