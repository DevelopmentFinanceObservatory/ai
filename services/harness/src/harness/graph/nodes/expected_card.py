"""The size of the first card a turn is likely to draw, guessed by Jev beside
the agent's first model call.

`orchestrate` asks through a `CardWatch`, which emits `CardExpected` when Jev
answers before the agent's run has its first event. Nothing waits for Jev. An
answer that is late, failed, malformed or missing emits nothing.

Jev reads only words the user wrote, this turn's
(`harness.pipeline.surface.context.current_user_message`, the words its
searches send) and those of the turns before it. A turn with none, as when the
user clicks a chip, asks nothing, since its message is the harness's own. Each
user turn writes one `EXPECTED_CARD_LOG` line, except that without a key only
the process's first does.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Final, Literal

from common.moves.jev import jev_settings, start_nouls
from common.service.logging import JSON_FIELDS

from harness.agents.host.events import CardExpected
from harness.wire.frames import ExpectedCard

logger = logging.getLogger(__name__)

EXPECTED_CARD_LOG: Final = "expected card"

# At this `nothing_drawn` score or above, no card is expected.
NOTHING_DRAWN_THRESHOLD: Final = 0.73

# What Jev is asked about the user's message, which it reads as `user_query`.
# `NOTHING_DRAWN_THRESHOLD` was set on this wording and the pinned model
# (`common.moves.jev.JEV_MODEL`), so a change to either needs the threshold
# measured again.
QUESTIONS: Final[Mapping[str, Mapping[str, object]]] = {
    "nothing_drawn": {
        "type": "noul",
        "instructions": "Is `user_query` a request that needs no chart or figure at all?",
        "criteria": {
            "true": (
                "It asks what data exists, how something is defined, asks for advice, "
                "or is off topic."
            ),
            "false": "It asks for figures about places, donors or indicators.",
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
}

# How many of the user's earlier questions Jev reads with a follow-up.
EARLIER_QUESTIONS: Final = 3

# What each question's instructions end with on a follow-up.
_WITH_EARLIER: Final = " Read `user_query` with `earlier_questions`."

# Why a turn sent no size.
type Unsent = Literal["no_key", "no_words", "in_flight_cap", "error", "late", "nothing_drawn"]


def card_request(
    question: str, earlier: Sequence[str]
) -> tuple[Mapping[str, Mapping[str, object]], dict[str, object]]:
    """The questions and state Jev is sent for `question`. With no `earlier`
    questions they are `QUESTIONS` about `user_query` alone. With some, each
    question is told to read `user_query` with them."""
    if not earlier:
        return QUESTIONS, {"user_query": question}
    asked = {
        name: {**noul, "instructions": f"{noul['instructions']}{_WITH_EARLIER}"}
        for name, noul in QUESTIONS.items()
    }
    return asked, {"user_query": question, "earlier_questions": list(earlier)}


def expected_card(scores: Mapping[str, float]) -> ExpectedCard | None:
    """The size `scores`, one for each of `QUESTIONS`, point to, or None when the
    question likely draws nothing. A key number needs `stat_card` above both
    chart kinds."""
    if scores["nothing_drawn"] >= NOTHING_DRAWN_THRESHOLD:
        return None
    if scores["stat_card"] > max(scores["line_chart"], scores["bar_chart"]):
        return "key_number"
    return "chart"


class CardWatch:
    """One `orchestrate` entry's wait for Jev's guess, which emits through
    `emit` at most once and not after `close`."""

    def __init__(self, emit: Callable[[CardExpected], None]) -> None:
        self._emit = emit
        self._closed = False
        # How many earlier questions Jev was sent, for the log.
        self._earlier: int | None = None

    def ask(self, words: str | None, *, earlier: Sequence[str]) -> None:
        """Start asking Jev about the user's `words`, read with their `earlier`
        ones, and return at once. Raises nothing."""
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
            answer = start_nouls(questions, state=state)
            if answer is None:
                _log(unsent="in_flight_cap", earlier=self._earlier)
                return
            answer.add_done_callback(lambda done: self._answered(done, started=started))
        # The guess is an extra on the turn, so no fault in it reaches the turn.
        except Exception as exc:
            _log(unsent="error", error=type(exc).__name__, earlier=self._earlier)

    def close(self) -> None:
        """Drop an answer still to come. The exchange runs on to its own limit,
        since cancelling it would close Jev's pooled connection."""
        self._closed = True

    def _answered(self, done: asyncio.Task[dict[str, float]], *, started: float) -> None:
        jev_ms = round((time.monotonic() - started) * 1000, 1)
        scores: dict[str, float] | None = None
        log = functools.partial(_log, earlier=self._earlier, jev_ms=jev_ms)
        try:
            scores = done.result()
            size = expected_card(scores)
            if self._closed:
                log(unsent="late", scores=scores)
            elif size is None:
                log(unsent="nothing_drawn", scores=scores)
            else:
                self._emit(CardExpected(size))
                log(size=size, scores=scores)
        # `CancelledError` is how the shutdown ends the exchange.
        except (Exception, asyncio.CancelledError) as exc:
            log(unsent="error", error=type(exc).__name__, scores=scores)


@functools.cache
def _log_no_key() -> None:
    """Log once per process that no key is set, since that holds for every turn."""
    _log(unsent="no_key")


def _log(
    *,
    size: ExpectedCard | None = None,
    unsent: Unsent | None = None,
    error: str | None = None,
    earlier: int | None = None,
    jev_ms: float | None = None,
    scores: Mapping[str, float] | None = None,
) -> None:
    """Write the turn's one line: the size sent or why none was, how many earlier
    questions Jev read, its latency and its scores. No question's text is logged."""
    fields: dict[str, object] = {
        "size": size,
        "reason": unsent,
        "earlier_questions": earlier,
        "jev_ms": jev_ms,
        "scores": None if scores is None else {k: round(v, 3) for k, v in scores.items()},
    }
    if error is not None:
        fields["error"] = error
    logger.info(EXPECTED_CARD_LOG, extra={JSON_FIELDS: fields})
