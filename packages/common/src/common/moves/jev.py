"""Jev's order for the moves of the `Next:` line (`common.moves.rules`).

`next_line(moves, goal=..., body=...)` asks Jev to reorder the moves for the user's
`goal` first, within `JEV_TIMEOUT_S` or what the call's deadline leaves if less, and
falls back to the tier-one order when the goal is blank, no key is set
(`DFO_JEV_API_KEY`), the deadline leaves under `JEV_MIN_WAIT_S`, or Jev errors, answers
malformed, or runs out of time. Either way the set of moves is the same and only their
order differs. The goal text is sent to Jev and written nowhere else, logs included.
The logs name the two orders tier one (the fixed order) and tier two (Jev's order). Jev
scores each move as a noul, its probability that the move answers the goal.

`start_questions` asks Jev a caller's own questions, yes/no (noul) or choice, over the
same client, key, pinned model and exchange limit. Those about a session's title have an
in-flight cap of their own.
"""

from __future__ import annotations

import asyncio
import logging
import time
import weakref
from collections.abc import AsyncGenerator, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

import httpx2
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from common.moves.rules import CHART, NEXT_LINE_LOG, normalise_goal, tier_one_line
from common.service.call_limit import CallDeadline
from common.service.flight import wait_within
from common.service.lifecycle import LIFECYCLE
from common.service.logging import JSON_FIELDS
from common.service.settings import SettingsAccessor, blank_is_unset

if TYPE_CHECKING:
    from common.moves.rules import Fallback, Move

logger = logging.getLogger(__name__)
JEV_TIMEOUT_S = 0.4
# Jev answers in 0.17 s at the median and 0.21 s at the 95th percentile, so a wait
# shorter than this mostly ends in a timeout, and the line skips Jev.
JEV_MIN_WAIT_S = 0.2
JEV_URL = "https://api.typesafe.ai/v1/systemone"
# How long one Jev exchange may run, connection setup included. The line waits at most
# `JEV_TIMEOUT_S` for the answer; an exchange it stops waiting for runs on to this
# limit, so a cold call's new connection lands in the pool for the next call. Cancelling
# the exchange instead closes the connection, since the answer is still owed on it.
JEV_EXCHANGE_LIMIT_S = 5.0
# The most Jev exchanges one process keeps outstanding, shared by the `Next:` line and
# the cards a Studio turn is likely to draw (`harness.graph.nodes.expected_card`). Past
# it a line takes the fixed order and a turn asks nothing. Jev answers in about 0.2 s, so
# 16 serves some 80 exchanges a second, far past what one instance asks for, and bounds
# the exchanges a slow Jev leaves running for `JEV_EXCHANGE_LIMIT_S` to 16 connections.
JEV_MAX_IN_FLIGHT = 16
# The most exchanges about session titles (`harness.studio.session_title`), counted
# apart, so titles waiting on a slow Jev take none of the line's and the cards' places.
JEV_TITLES_IN_FLIGHT = 8
# How long an idle connection to Jev stays open. Public traffic can leave minutes between
# calls, and a new connection's TCP and TLS handshakes spend much of `JEV_TIMEOUT_S`.
JEV_KEEPALIVE_S = 120.0
# A pinned version, so a Jev release does not change the order a line takes or the
# scores `start_questions`' callers hold to a threshold.
JEV_MODEL = "jev-1.14.0"
_USER_AGENT = "dfo-ai-next-moves/1"
# The clock every latency reads; a test replaces it to move time without waiting.
_clock = time.monotonic

# What each verb does, as Jev reads it in the question about that verb.
_DESCRIPTIONS = {
    "filter": "keep only rows matching entity, time or value conditions",
    "aggregate": (
        "sum, mean, min, max or count over groups or the whole frame, "
        "for example the total from all donors"
    ),
    "rank": "order entities by a value over a window and keep the top or bottom few",
    "share_of": "express each entity as a share of a whole",
    "growth": "change or growth rate between two periods for each entity",
    "compare": "set two entities or two periods side by side with their differences",
    CHART: ("draw this frame as a chart or table (trend line, ranked bar, table, headline figure)"),
}


class JevSettings(BaseSettings):
    """The Jev key, from `DFO_JEV_API_KEY`. Unset or blank, Jev is not asked. The
    `Next:` line is tier one and `start_questions` starts nothing."""

    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", case_sensitive=False, hide_input_in_errors=True
    )

    dfo_jev_api_key: SecretStr | None = None

    _blank_key_is_unset = field_validator("dfo_jev_api_key", mode="before")(blank_is_unset)


# The process's `JevSettings`, read once.
jev_settings = SettingsAccessor(JevSettings)


class JevQuestion(TypedDict):
    """One question as Jev's request states it. A noul's `criteria` say what `true` and
    `false` mean. A choice's name its options and say what each means, and Jev reads an
    option by its name too."""

    type: Literal["noul", "choice"]
    instructions: str
    criteria: NotRequired[Mapping[str, str]]


@dataclass(frozen=True, kw_only=True)
class JevAnswers:
    """Jev's answers by question id: each noul's score, and the probability of each
    option of each choice."""

    nouls: Mapping[str, float]
    choices: Mapping[str, Mapping[str, float]] = field(default_factory=dict)


async def next_line(
    moves: Sequence[Move],
    *,
    goal: str | None,
    body: str,
    tool: str,
    client: httpx2.AsyncClient | None = None,
    settings: JevSettings | None = None,
    timeout_s: float = JEV_TIMEOUT_S,
    deadline: CallDeadline | None = None,
) -> str | None:
    """The `Next:` line for `moves`, ordered by Jev for `goal` when it can be: the line
    `start_next_line` starts, awaited at once. The arguments are `start_next_line`'s."""
    pending = await start_next_line(
        moves,
        goal=goal,
        body=body,
        tool=tool,
        client=client,
        settings=settings,
        timeout_s=timeout_s,
        deadline=deadline,
    )
    return await pending.line()


async def start_next_line(
    moves: Sequence[Move],
    *,
    goal: str | None,
    body: str,
    tool: str,
    client: httpx2.AsyncClient | None = None,
    settings: JevSettings | None = None,
    timeout_s: float = JEV_TIMEOUT_S,
    deadline: CallDeadline | None = None,
) -> PendingLine:
    """Start the `Next:` line for `moves`: ask Jev for its order now, so the exchange
    runs while the caller finishes its own work, and render the line when the caller
    awaits `PendingLine.line`. The wait for Jev's answer counts from this call.

    Jev is not asked for a blank goal, without a key, for one move, when the deadline
    leaves under `JEV_MIN_WAIT_S`, or while `JEV_MAX_IN_FLIGHT` exchanges are
    outstanding in the process. Every Jev failure gives `tier_one_line(moves)`.

    Args:
        moves: `valid_moves`' answer for the frame, as the endpoint offers them.
        goal: The caller's `goal` argument, as sent.
        body: The digest the line follows, which Jev reads as the frame.
        tool: The tool the line belongs to, for the log.
        client: The client Jev is called through; the process's shared one when
            `None`.
        settings: Where the Jev key comes from; `jev_settings()` when `None`.
        timeout_s: How long the line waits for Jev's answer. The exchange itself runs
            on to `JEV_EXCHANGE_LIMIT_S`, so its connection stays pooled.
        deadline: The call's deadline. Jev waits at most what it leaves, and is not
            asked when that is under `JEV_MIN_WAIT_S`. `None` for a call with none.
    """
    question = normalise_goal(goal)
    pending = PendingLine(
        moves=tuple(moves),
        tool=tool,
        question=question,
        goal_chars=0 if goal is None else len(goal.strip()),
    )
    if not moves:
        return pending
    key = (settings or jev_settings()).dfo_jev_api_key
    if question is None:
        pending.fallback = "no_goal"
    elif key is None:
        pending.fallback = "no_key"
    elif len(moves) < 2:
        pending.fallback = "one_move"
    elif (wait_s := _jev_wait_s(timeout_s, deadline)) is None:
        pending.fallback = "deadline"
    elif len(_exchanges) >= JEV_MAX_IN_FLIGHT:
        pending.fallback = "in_flight_cap"
    else:
        pending.started = _clock()
        pending.wait_until = pending.started + wait_s
        try:
            pending.exchange = exchange = _in_background(
                _jev_answers(
                    client or await _shared_client(),
                    key=key.get_secret_value(),
                    request=jev_request(moves, question=question, body=body),
                    nouls=[move.verb for move in moves],
                    choices={},
                    timeout_s=JEV_EXCHANGE_LIMIT_S,
                    connect=pending.connect,
                )
            )
            exchange.add_done_callback(pending._mark_finished)
        # The line is advice on a call that already succeeded, so any exception from
        # Jev gives tier one and reaches no caller.
        except Exception as exc:
            pending.fallback, pending.error = "error", type(exc).__name__
    return pending


def start_questions(
    questions: Mapping[str, JevQuestion],
    *,
    state: Mapping[str, object],
    for_title: bool = False,
) -> asyncio.Task[JevAnswers] | None:
    """Start one Jev exchange asking `questions` about `state`, and return the task that
    ends with the answer to each, or `None`, asking nothing, without a key
    (`jev_settings`) or while the process is at its limit of outstanding exchanges,
    `JEV_TITLES_IN_FLIGHT` for those started `for_title` and `JEV_MAX_IN_FLIGHT` for the rest.

    The exchange runs on to `JEV_EXCHANGE_LIMIT_S` whether or not the caller waits.
    Leave it running when its answer is not wanted, since a cancel closes its pooled
    connection. The task raises whatever the exchange raised.

    Args:
        questions: Each question by its id. A choice needs its `criteria`.
        state: What the questions ask about. It is sent to Jev and logged nowhere.
        for_title: Whether the questions are about a session's title.
    """
    key = jev_settings().dfo_jev_api_key
    running, most = (
        (_title_exchanges, JEV_TITLES_IN_FLIGHT) if for_title else (_exchanges, JEV_MAX_IN_FLIGHT)
    )
    if key is None or len(running) >= most:
        return None
    secret = key.get_secret_value()
    nouls = [name for name, asked in questions.items() if asked["type"] == "noul"]
    choices = {
        name: list(asked["criteria"])
        for name, asked in questions.items()
        if asked["type"] == "choice"
    }

    async def exchange() -> JevAnswers:
        return await _jev_answers(
            await _shared_client(),
            key=secret,
            request={"model": JEV_MODEL, "state": state, "questions": questions},
            nouls=nouls,
            choices=choices,
            timeout_s=JEV_EXCHANGE_LIMIT_S,
            connect=_ConnectTimer(),
        )

    return _in_background(exchange(), running=running)


def _new_connect_timer() -> _ConnectTimer:
    return _ConnectTimer()


@dataclass(kw_only=True)
class PendingLine:
    """A `Next:` line `start_next_line` started, with the Jev exchange it runs, if any.

    `line` renders it once, writing one `NEXT_LINE_LOG` line with `tool`, whether a goal
    came and its length, the tier that rendered, the reason when that was tier one,
    Jev's latency, the part of it spent opening a connection (`connect_ms`, `None` when
    the call reused one), and on tier two the highest score Jev gave a move
    (`top_score`). No moves give no line and no log."""

    moves: tuple[Move, ...]
    tool: str
    question: str | None
    goal_chars: int
    fallback: Fallback | None = None
    error: str | None = None
    exchange: asyncio.Task[JevAnswers] | None = None
    started: float | None = None
    wait_until: float | None = None
    finished: float | None = None
    connect: _ConnectTimer = field(default_factory=_new_connect_timer)

    def _mark_finished(self, _exchange: asyncio.Task[JevAnswers]) -> None:
        """Record when the exchange ended, whether or not its caller was waiting."""
        self.finished = _clock()

    async def abandon(self) -> None:
        """End a line whose call ended before it rendered: cancel the Jev exchange, so
        its in-flight slot frees, and write the log line as `line` does, with fallback
        `abandoned` and no Jev latency."""
        if self.exchange is not None:
            self.exchange.cancel()
            self.exchange = None
        self.fallback = "abandoned"
        await self.line()

    async def line(self) -> str | None:
        """The line: Jev's order when its answer comes by the wait's end, else the
        fixed order."""
        if not self.moves:
            return None
        ordered: Sequence[Move] = self.moves
        fallback, error = self.fallback, self.error
        status: int | None = None
        jev_ms: float | None = None
        top_score: float | None = None
        if self.exchange is not None and self.started is not None:
            assert self.wait_until is not None
            try:
                left = max(self.wait_until - _clock(), 0.0)
                scores = (await wait_within(self.exchange, left)).nouls
            except (TimeoutError, httpx2.TimeoutException):
                fallback = "timeout"
            except _MalformedAnswerError:
                fallback = "malformed"
            except httpx2.HTTPStatusError as exc:
                fallback, error = "error", type(exc).__name__
                status = exc.response.status_code
            # The line is advice on a call that already succeeded, so any exception
            # from Jev gives tier one and reaches no caller. So does the shutdown ending
            # the exchange, which `wait_within` raises as `FlightClosedError`.
            except Exception as exc:
                fallback, error = "error", type(exc).__name__
            else:
                # An answer that finished after the wait's end came too late to use, even
                # when the caller rendered before it was collected.
                if self.finished is not None and self.finished > self.wait_until:
                    fallback = "timeout"
                else:
                    ordered = sorted(self.moves, key=lambda move: -scores[move.verb])
                    top_score = round(max(scores.values()), 3)
            # The exchange's own length, from its start to when it ended; one still
            # running is cut at the end of the wait. A caller that renders late does not
            # stretch it.
            ended = self.finished if self.finished is not None else min(_clock(), self.wait_until)
            jev_ms = round((ended - self.started) * 1000, 1)
        fields: dict[str, object] = {
            "tool": self.tool,
            "goal_present": self.question is not None,
            "goal_chars": self.goal_chars,
            "tier": 1 if fallback else 2,
            "fallback": fallback,
            "jev_ms": jev_ms,
            "connect_ms": self.connect.ms(),
            "moves": len(self.moves),
            "top_score": top_score,
        }
        if error is not None:
            fields["error"] = error
        if status is not None:
            fields["status"] = status
        logger.info(NEXT_LINE_LOG, extra={JSON_FIELDS: fields})
        return tier_one_line(ordered)


def jev_request(moves: Sequence[Move], *, question: str, body: str) -> dict[str, object]:
    """The Jev body: one noul question per verb, the user's question and the digest
    as state. Several complete calls of one verb share one question and so one score,
    and keep their tier-one order among themselves."""
    return {
        "model": JEV_MODEL,
        "state": {"user_question": question, "frame_digest": body},
        "questions": {
            move.verb: {
                "type": "noul",
                "instructions": (
                    f"Is `{move.verb}` ({_DESCRIPTIONS[move.verb]}) one of the most useful "
                    "next operations to run on this frame to answer the user's question?"
                ),
                "criteria": {
                    "true": (
                        "The user's wording asks for it, or it is the natural next step "
                        "toward the answer."
                    ),
                    "false": (
                        "It does not help answer this question, or the frame cannot support it."
                    ),
                },
            }
            for move in moves
        },
    }


def _jev_wait_s(timeout_s: float, deadline: CallDeadline | None) -> float | None:
    """`timeout_s`, cut to what `deadline` leaves, or `None` when `deadline` leaves
    under `JEV_MIN_WAIT_S`."""
    if deadline is None:
        return timeout_s
    remaining = deadline.remaining()
    return min(timeout_s, remaining) if remaining >= JEV_MIN_WAIT_S else None


class _ConnectTimer:
    """How long a request spent opening its connection, read from httpcore's trace
    events: from `connect_tcp` starting to the TLS handshake, or the TCP connect
    without one, completing. A request that reused a connection sends neither."""

    def __init__(self) -> None:
        self._started: float | None = None
        self._ended: float | None = None

    async def trace(self, event: str, _info: Mapping[str, object]) -> None:
        if event == "connection.connect_tcp.started":
            self._started = _clock()
        elif event in ("connection.connect_tcp.complete", "connection.start_tls.complete"):
            self._ended = _clock()

    def ms(self) -> float | None:
        """The connect time in milliseconds, up to now for one still open, or `None`
        when no connection was opened."""
        if self._started is None:
            return None
        return round(((self._ended or _clock()) - self._started) * 1000, 1)


class _MalformedAnswerError(Exception):
    """Jev answered without a score for every noul and every option of a choice."""


def _score(value: object) -> float:
    """`value` as a score. Only a JSON number from 0 to 1 is one, and `true` is not."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
        raise _MalformedAnswerError
    return float(value)


# Every running Jev exchange, held so none is collected mid-flight. `JEV_MAX_IN_FLIGHT`
# counts the first set and `JEV_TITLES_IN_FLIGHT` the second.
_exchanges: set[asyncio.Task[JevAnswers]] = set()
_title_exchanges: set[asyncio.Task[JevAnswers]] = set()


def _in_background(
    exchange: Coroutine[object, object, JevAnswers],
    *,
    running: set[asyncio.Task[JevAnswers]] = _exchanges,
) -> asyncio.Task[JevAnswers]:
    """`exchange` as a task that runs to its end whether or not its caller waits, one of
    `running` until it ends. The process lifecycle keeps it too, so the shutdown ends it
    before the Jev client closes."""
    task = LIFECYCLE.keep(asyncio.ensure_future(exchange))
    running.add(task)
    task.add_done_callback(running.discard)
    task.add_done_callback(_read_outcome)
    return task


def _read_outcome(task: asyncio.Task[JevAnswers]) -> None:
    """Mark an outcome no caller read as read."""
    if not task.cancelled():
        task.exception()


async def _jev_answers(
    client: httpx2.AsyncClient,
    *,
    key: str,
    request: dict[str, object],
    nouls: Sequence[str],
    choices: Mapping[str, Sequence[str]],
    timeout_s: float,
    connect: _ConnectTimer,
) -> JevAnswers:
    """Post `request` and read the score of each of `nouls` and the probability of each
    option `choices` lists by question."""
    # httpx's timeout restarts for each chunk read, so a trickling answer outlasts it;
    # `asyncio.timeout` bounds the whole exchange.
    async with asyncio.timeout(timeout_s):
        response = await client.post(
            JEV_URL,
            json=request,
            headers={"Authorization": f"Bearer {key}", "User-Agent": _USER_AGENT},
            timeout=timeout_s,
            extensions={"trace": connect.trace},
        )
    response.raise_for_status()
    try:
        answers = response.json()["answers"]
        return JevAnswers(
            nouls={name: _score(answers[name]["noul"]) for name in nouls},
            choices={
                name: {option: _score(answers[name]["probabilities"][option]) for option in options}
                for name, options in choices.items()
            },
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise _MalformedAnswerError from exc


async def _closed_at_shutdown(client: httpx2.AsyncClient) -> AsyncGenerator[None]:
    """An async generator that closes `client` and drops its `_clients` entry when it
    is finalised. Started on a loop, it is one of the generators that loop's
    `shutdown_asyncgens` closes, which `asyncio.run` calls before it closes the loop.
    The generator holds its loop's finaliser hook, so the entry must go with it. It
    closes the entry of the loop it started on, which a finaliser running elsewhere
    cannot ask for."""
    loop = asyncio.get_running_loop()
    try:
        yield
    finally:
        if _clients.get(loop) is client:
            del _clients[loop]
        await client.aclose()


# Each loop's client. The entry is weak in its loop, so a loop closed without shutting
# down its generators takes its entry with it. The client's pooled connections hold the
# loop, so `_closed_at_shutdown` drops the entry when it closes the client.
_clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx2.AsyncClient] = (
    weakref.WeakKeyDictionary()
)
# The attribute of a loop that holds the generator closing its client. The generator
# holds the loop, so it lives and dies with the loop, in no table of its own.
_CLOSER = "_jev_client_closer"


async def _shared_client() -> httpx2.AsyncClient:
    """One client per event loop, so calls reuse its connections to Jev for
    `JEV_KEEPALIVE_S`. The loop's shutdown closes it (`_closed_at_shutdown`), and a
    server's lifespan closes it first (`aclose_jev_client`)."""
    loop = asyncio.get_running_loop()
    if (client := _clients.get(loop)) is None:
        client = httpx2.AsyncClient(limits=httpx2.Limits(keepalive_expiry=JEV_KEEPALIVE_S))
        closer = _closed_at_shutdown(client)
        await anext(closer)
        setattr(loop, _CLOSER, closer)
        _clients[loop] = client
    return client


async def aclose_jev_client() -> None:
    """Close the running event loop's Jev client, if it made one. A server's lifespan
    calls it on shutdown; a later call makes a new client."""
    loop = asyncio.get_running_loop()
    if (closer := getattr(loop, _CLOSER, None)) is not None:
        delattr(loop, _CLOSER)
        await closer.aclose()
