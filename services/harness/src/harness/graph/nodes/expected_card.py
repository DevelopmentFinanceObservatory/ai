"""The cards a turn is likely to draw, guessed by Jev beside the agent's first model call.

Nothing waits for Jev, and an answer that is late, failed, malformed or missing emits nothing. Jev
reads only words the user wrote, so a turn without any, as when the user clicks a chip, asks
nothing.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Final, Literal

import httpx2
from common.moves.jev import JevAnswers, JevQuestion, jev_settings, start_questions
from common.service.logging import JSON_FIELDS

from harness.agents.host.events import CardsExpected
from harness.turn.conversation.state import cut_words
from harness.wire.frames import ExpectedCard

logger = logging.getLogger(__name__)

EXPECTED_CARD_LOG: Final = "expected card"

FIGURES_THRESHOLD: Final = 0.5

# At this score the question is about figures already on the canvas, so no card is expected.
ABOUT_SHOWN_THRESHOLD: Final = 0.7

NAMED_THRESHOLD: Final = 0.5

# Turns that draw three or more cards score like those that draw two, so no more than two are
# expected.
SEVERAL_THRESHOLD: Final = 0.85

# On a tie the earlier one is expected.
_KINDS: Final = ("line_chart", "bar_chart", "stat_card")

_NAMED: Final[Mapping[str, Literal["line_chart", "bar_chart", "stat_card", "table"]]] = {
    "line": "line_chart",
    "bar": "bar_chart",
    "number": "stat_card",
    "table": "table",
}

# The thresholds were set on this wording and the pinned model (`common.moves.jev.JEV_MODEL`), so a
# change to either needs them measured again.
QUESTIONS: Final[Mapping[str, JevQuestion]] = {
    "figures": {
        "type": "noul",
        "instructions": "Would `user_query` be answered with figures from a data set?",
        "criteria": {
            "true": (
                "It asks about amounts, trends, rankings or comparisons, asks for data on a "
                "topic, or only names a topic, place or donor that data describes."
            ),
            "false": (
                "It asks which data sets exist, what a term means, for advice, or for "
                "something else that is not a figure."
            ),
        },
    },
    "about_shown": {
        "type": "noul",
        "instructions": "Does `user_query` ask for an explanation of figures already shown?",
        "criteria": {
            "true": (
                "It asks why, what something means, or for the source of a figure given earlier."
            ),
            "false": "It asks for figures, or for a chart to be drawn or changed.",
        },
    },
    "named": {
        "type": "choice",
        "instructions": "Which kind of display does `user_query` name?",
        "criteria": {
            "line": "A line chart or a time series.",
            "bar": "A bar chart.",
            "number": "A single number.",
            "table": "A table.",
            "none": "No kind of display is named.",
        },
    },
    "line_chart": {
        "type": "noul",
        "instructions": (
            "Would a good answer to `user_query` show one measure over time as a line chart?"
        ),
        "criteria": {
            "true": "It asks about a trend, a series by year, or change over a period.",
            "false": "It asks for one figure, a ranking, or something that is not data.",
        },
    },
    "bar_chart": {
        "type": "noul",
        "instructions": (
            "Would a good answer to `user_query` split one measure across places, donors or "
            "sectors at one point in time, as bars?"
        ),
        "criteria": {
            "true": (
                "It compares several places, donors or sectors in one year or in total, "
                "or ranks them."
            ),
            "false": (
                "It asks about one place over time, one figure, or something that is not data."
            ),
        },
    },
    "stat_card": {
        "type": "noul",
        "instructions": "Would a good answer to `user_query` be one number for one place?",
        "criteria": {
            "true": (
                "It asks how much, what the latest value is, or for one total for one place "
                "or one donor."
            ),
            "false": (
                "It asks for a trend, a comparison across places or something that is not data."
            ),
        },
    },
    "several": {
        "type": "noul",
        "instructions": (
            "Would a good answer to `user_query` need two or more separate charts or numbers?"
        ),
        "criteria": {
            "true": "It asks for different measures, or for a broad overview of a topic.",
            "false": "It asks for one measure, even for several places or years.",
        },
    },
}

EARLIER_QUESTIONS: Final = 3

_WITH_EARLIER: Final = " Read `user_query` with `earlier_questions`."

type Unsent = Literal["no_key", "no_words", "in_flight_cap", "error", "late", "nothing_drawn"]


def card_request(
    question: str, earlier: Sequence[str]
) -> tuple[Mapping[str, JevQuestion], dict[str, object]]:
    question = cut_words(question)
    if not earlier:
        return QUESTIONS, {"user_query": question}
    asked: dict[str, JevQuestion] = {
        name: {**plain, "instructions": f"{plain['instructions']}{_WITH_EARLIER}"}
        for name, plain in QUESTIONS.items()
    }
    return asked, {"user_query": question, "earlier_questions": list(earlier)}


def expected_cards(answers: JevAnswers) -> tuple[ExpectedCard, ...]:
    """The cards `answers` point to: none when the message asks for no figures or about those shown,
    else one or two of one kind, since a turn that draws several cards mostly draws one kind.
    """
    nouls, named = answers.nouls, answers.choices["named"]
    if nouls["figures"] < FIGURES_THRESHOLD or nouls["about_shown"] >= ABOUT_SHOWN_THRESHOLD:
        return ()
    display = max(_NAMED, key=lambda option: named[option])
    if named[display] >= NAMED_THRESHOLD:
        card = ExpectedCard(type=_NAMED[display])
    else:
        card = ExpectedCard(type=max(_KINDS, key=lambda kind: nouls[kind]))
    return (card,) * (2 if nouls["several"] >= SEVERAL_THRESHOLD else 1)


class CardWatch:
    """One `orchestrate` entry's wait for Jev's guess, which emits at most once and not after
    `close`.
    """

    def __init__(self, emit: Callable[[CardsExpected], None]) -> None:
        self._emit = emit
        self._closed = False
        self._earlier: int | None = None

    def ask(self, words: str | None, *, earlier: Sequence[str]) -> None:
        """Start asking Jev and return at once. Raises nothing."""
        started = time.monotonic()
        try:
            if jev_settings().dfo_jev_api_key is None:
                _log_no_key()
                return
            self._earlier = len(earlier)
            if words is None or not words.strip():
                _log(unsent="no_words", earlier=self._earlier)
                return
            questions, state = card_request(words, earlier)
            answer = start_questions(questions, state=state)
            if answer is None:
                _log(unsent="in_flight_cap", earlier=self._earlier)
                return
            answer.add_done_callback(lambda done: self._answered(done, started=started))
        # The guess is an extra on the turn, so no fault in it reaches the turn.
        except Exception as exc:
            _log(unsent="error", error=type(exc).__name__, earlier=self._earlier)

    def close(self) -> None:
        """Drop an answer still to come. The exchange runs on to its limit, since cancelling it
        would close Jev's pooled connection.
        """
        self._closed = True

    def _answered(self, done: asyncio.Task[JevAnswers], *, started: float) -> None:
        jev_ms = round((time.monotonic() - started) * 1000, 1)
        answers: JevAnswers | None = None
        log = functools.partial(_log, earlier=self._earlier, jev_ms=jev_ms)
        try:
            answers = done.result()
            cards = expected_cards(answers)
            if self._closed:
                log(unsent="late", answers=answers)
            elif not cards:
                log(unsent="nothing_drawn", answers=answers)
            else:
                self._emit(CardsExpected(cards))
                log(cards=cards, answers=answers)
        # `CancelledError` is how the shutdown ends the exchange.
        except (Exception, asyncio.CancelledError) as exc:
            status = exc.response.status_code if isinstance(exc, httpx2.HTTPStatusError) else None
            log(unsent="error", error=type(exc).__name__, status=status, answers=answers)


@functools.cache
def _log_no_key() -> None:
    """Once per process, since a missing key is the same for every turn."""
    _log(unsent="no_key")


def _log(
    *,
    cards: Sequence[ExpectedCard] = (),
    unsent: Unsent | None = None,
    error: str | None = None,
    status: int | None = None,
    earlier: int | None = None,
    jev_ms: float | None = None,
    answers: JevAnswers | None = None,
) -> None:
    """Write the turn's one line. No question's text is logged."""
    fields: dict[str, object] = {
        "cards": [card.type for card in cards] or None,
        "reason": unsent,
        "earlier_questions": earlier,
        "jev_ms": jev_ms,
        "scores": None if answers is None else _rounded(answers),
    }
    if error is not None:
        fields["error"] = error
    if status is not None:
        fields["status"] = status
    logger.info(EXPECTED_CARD_LOG, extra={JSON_FIELDS: fields})


def _rounded(answers: JevAnswers) -> dict[str, object]:
    nouls = {name: round(score, 3) for name, score in answers.nouls.items()}
    choices = {
        name: {option: round(p, 3) for option, p in options.items()}
        for name, options in answers.choices.items()
    }
    return {**nouls, **choices}
