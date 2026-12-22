"""The title of a Studio session, written beside the agent's first model call.

`orchestrate` calls `start_title` on a turn's first run. A session with no
title gets one at once. For one that has a title, Jev is asked whether the
user has moved to a topic it does not cover and whether it names a measure at
all, and a new one is written when either says so (`needs_title`). The title
goes out as `SessionTitled`, which the Studio translator sends and stores.

Nothing waits for Jev or the model, and no fault in either reaches the turn:
the session keeps the title it has, and one still without a title tries again
on its next turn. The work outlives the node, so a title written while the
turn plans or asks still arrives. One written after the segment ended is
dropped. Each turn that asks for a title writes one `SESSION_TITLE_LOG` line,
which holds no question and no title.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Final

import httpx2
from common.moves.jev import JevAnswers, JevQuestion, jev_settings, start_questions
from common.service.lifecycle import LIFECYCLE
from common.service.logging import JSON_FIELDS
from google.genai import errors

from harness.agents.host.events import SessionTitled
from harness.turn.conversation.state import cut_words

logger = logging.getLogger(__name__)

SESSION_TITLE_LOG: Final = "session title"

# Writes a title from the latest question and the earlier ones, `None` when the
# model gave none it can use (`harness.agents.models.title.TitleWriter`).
type WriteTitle = Callable[[str, Sequence[str]], Awaitable[str | None]]

# At this `moved` score or above, the title is written again. On 44 recorded
# follow-ups it found 7 of 9 changes of topic and raised no false alarm.
MOVED_THRESHOLD: Final = 0.5

# Below this `measure` score, the title is written again, since it names no
# measure. Eleven broad titles scored 0.29 or less and 105 specific ones 0.71
# or more.
MEASURE_THRESHOLD: Final = 0.5

# What Jev is asked about the title. The request is apart from the one for the
# cards to expect, since questions added to that one change its answers. The
# thresholds were set on this wording and the pinned model
# (`common.moves.jev.JEV_MODEL`), so a change to either needs them measured
# again.
TITLE_QUESTIONS: Final[Mapping[str, JevQuestion]] = {
    "moved": {
        "type": "noul",
        "instructions": ("Has `user_query` moved to a topic that `session_title` does not cover?"),
        "criteria": {
            "true": (
                "It asks about a different measure, place or subject from the one the title names."
            ),
            "false": (
                "It stays on the title's topic, or asks to change, explain, redraw or correct "
                "what was shown."
            ),
        },
    },
    "measure": {
        "type": "noul",
        "instructions": (
            "Does `session_title` name a specific measure or topic, such as health spending, "
            "debt or exports?"
        ),
        "criteria": {
            "true": "It says what is measured or discussed, with or without a place.",
            "false": (
                "It names only a place, or says only data, statistics or indicators in general."
            ),
        },
    },
}


def needs_title(answers: JevAnswers) -> bool:
    """Whether `answers`, one for each of `TITLE_QUESTIONS`, ask for a new title."""
    nouls = answers.nouls
    return nouls["moved"] >= MOVED_THRESHOLD or nouls["measure"] < MEASURE_THRESHOLD


def start_title(
    write: WriteTitle | None,
    emit: Callable[[SessionTitled], None],
    words: str | None,
    *,
    title: str | None,
    earlier: Sequence[str],
) -> None:
    """Start the session's title for the user's `words`, read with their
    `earlier` ones, and return at once. `title` is the one it has. Does nothing
    without `write` or words of the user's. Raises nothing."""
    if write is None or words is None or not words.strip():
        return
    line: dict[str, object] = {"had_title": title is not None, "earlier_questions": len(earlier)}
    try:
        question = cut_words(words)
        judged: asyncio.Task[JevAnswers] | None = None
        if title is not None:
            if jev_settings().dfo_jev_api_key is None:
                _log(line, outcome="no_key")
                return
            state: dict[str, object] = {"session_title": title, "user_query": question}
            if earlier:
                state["earlier_questions"] = list(earlier)
            judged = start_questions(TITLE_QUESTIONS, state=state)
            if judged is None:
                _log(line, outcome="in_flight_cap")
                return
        LIFECYCLE.keep(
            asyncio.ensure_future(_titled(write, emit, question, earlier, judged=judged, line=line))
        )
    # The title is an extra on the turn, so no fault in it reaches the turn.
    except Exception as exc:
        _log(line, outcome="error", error=type(exc).__name__)


async def _titled(
    write: WriteTitle,
    emit: Callable[[SessionTitled], None],
    question: str,
    earlier: Sequence[str],
    *,
    judged: asyncio.Task[JevAnswers] | None,
    line: dict[str, object],
) -> None:
    """Emit a new title, once `judged`, when given, asks for one, and write the
    turn's log line. Raises only the cancellation that ends it at shutdown."""
    started = time.monotonic()
    outcome = "jev_error"
    try:
        if judged is not None:
            answers = await judged
            line["jev_ms"] = _ms_since(started)
            line["scores"] = {name: round(score, 3) for name, score in answers.nouls.items()}
            if not needs_title(answers):
                outcome = "kept"
                return
        outcome = "model_error"
        title = await write(question, earlier)
        if title is None:
            outcome = "unusable"
            return
        emit(SessionTitled(title))
        outcome = "written"
    except Exception as exc:
        line["error"] = type(exc).__name__
        if isinstance(exc, httpx2.HTTPStatusError):
            line["status"] = exc.response.status_code
        elif isinstance(exc, errors.APIError):
            line["status"] = exc.code
    finally:
        _log(line, outcome=outcome, ms=_ms_since(started))


def _ms_since(started: float) -> float:
    return round((time.monotonic() - started) * 1000, 1)


def _log(line: Mapping[str, object], *, outcome: str, **fields: object) -> None:
    """Write the turn's one line: `outcome`, `written` or why no title was, the
    time taken, Jev's part of it and its two scores, and an error's type and
    HTTP status."""
    logger.info(SESSION_TITLE_LOG, extra={JSON_FIELDS: {"outcome": outcome, **line, **fields}})
