"""Jev's order for the moves of the `Next:` line, and other questions put to Jev.

A failure of Jev changes only the order of the moves, never which are offered. The goal text is sent
to Jev and written nowhere else, logs included. The logs call the fixed order tier one and Jev's
order tier two.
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
# A shorter wait mostly ends in a timeout.
JEV_MIN_WAIT_S = 0.2
JEV_URL = "https://api.typesafe.ai/v1/systemone"
# How long one exchange may run, past the line's wait, so that a cold call's new connection lands in
# the pool for the next call. Cancelling the exchange closes the connection instead.
JEV_EXCHANGE_LIMIT_S = 5.0
# Bounds the connections a slow Jev leaves open. Past it a line takes the fixed order.
JEV_MAX_IN_FLIGHT = 16
# Counted apart, so titles waiting on a slow Jev take none of the line's places.
JEV_TITLES_IN_FLIGHT = 8
# Calls can be minutes apart, and a new connection's handshakes spend much of `JEV_TIMEOUT_S`.
JEV_KEEPALIVE_S = 120.0
# Pinned, since callers of `start_questions` hold its scores to a threshold.
JEV_MODEL = "jev-1.14.0"
_USER_AGENT = "dfo-ai-next-moves/1"
_clock = time.monotonic

_DESCRIPTIONS = {
    "filter": "keep only rows matching entity, time or value conditions",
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
    """Each noul's score, and the probability of each option of each choice, by question id."""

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
    """Ask Jev for its order now, so the exchange runs while the caller finishes its work.

    The wait for the answer counts from this call and ends at `timeout_s` or the deadline, whichever
    is first. Every Jev failure gives `tier_one_line(moves)`. `body` is the digest the line follows,
    and `tool` is for the log alone.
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
        # The line is advice on a call that already succeeded, so no exception reaches the caller.
        except Exception as exc:
            pending.fallback, pending.error = "error", type(exc).__name__
    return pending


def start_questions(
    questions: Mapping[str, JevQuestion],
    *,
    state: Mapping[str, object],
    for_title: bool = False,
) -> asyncio.Task[JevAnswers] | None:
    """`None`, asking nothing, without a key or at the limit of outstanding exchanges.

    Leave the task running when its answer is not wanted, since a cancel closes its pooled
    connection. It raises whatever the exchange raised. `state` is sent to Jev and logged nowhere.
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
    """A `Next:` line that is under way. `line` renders it once and writes one `NEXT_LINE_LOG` line."""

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
        self.finished = _clock()

    async def abandon(self) -> None:
        """For a call that ended before the line rendered: frees the in-flight slot and logs."""
        if self.exchange is not None:
            self.exchange.cancel()
            self.exchange = None
        self.fallback = "abandoned"
        await self.line()

    async def line(self) -> str | None:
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
            # The line is advice on a call that already succeeded, so no exception reaches the
            # caller.
            except Exception as exc:
                fallback, error = "error", type(exc).__name__
            else:
                # Too late to use, even when the caller rendered before it was collected.
                if self.finished is not None and self.finished > self.wait_until:
                    fallback = "timeout"
                else:
                    ordered = sorted(self.moves, key=lambda move: -scores[move.verb])
                    top_score = round(max(scores.values()), 3)
            # A caller that renders late does not stretch the latency.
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
    """`None` when `deadline` leaves under `JEV_MIN_WAIT_S`."""
    if deadline is None:
        return timeout_s
    remaining = deadline.remaining()
    return min(timeout_s, remaining) if remaining >= JEV_MIN_WAIT_S else None


class _ConnectTimer:
    """A request that reused a connection sends neither of the trace events this reads."""

    def __init__(self) -> None:
        self._started: float | None = None
        self._ended: float | None = None

    async def trace(self, event: str, _info: Mapping[str, object]) -> None:
        if event == "connection.connect_tcp.started":
            self._started = _clock()
        elif event in ("connection.connect_tcp.complete", "connection.start_tls.complete"):
            self._ended = _clock()

    def ms(self) -> float | None:
        """`None` when no connection was opened."""
        if self._started is None:
            return None
        return round(((self._ended or _clock()) - self._started) * 1000, 1)


class _MalformedAnswerError(Exception):
    """Jev answered without a score for every noul and every option of a choice."""


def _score(value: object) -> float:
    """Only a JSON number from 0 to 1 is a score, and `true` is not."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
        raise _MalformedAnswerError
    return float(value)


# Referenced here so that no task is collected mid-flight.
_exchanges: set[asyncio.Task[JevAnswers]] = set()
_title_exchanges: set[asyncio.Task[JevAnswers]] = set()


def _in_background(
    exchange: Coroutine[object, object, JevAnswers],
    *,
    running: set[asyncio.Task[JevAnswers]] = _exchanges,
) -> asyncio.Task[JevAnswers]:
    """Kept by the process lifecycle too, so the shutdown ends it before the client closes."""
    task = LIFECYCLE.keep(asyncio.ensure_future(exchange))
    running.add(task)
    task.add_done_callback(running.discard)
    task.add_done_callback(_read_outcome)
    return task


def _read_outcome(task: asyncio.Task[JevAnswers]) -> None:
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
    # httpx's timeout restarts for each chunk read, so a trickling answer outlasts it.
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
    """Closes `client` and drops its `_clients` entry as its loop shuts down.

    It references its loop, so the entry must go with it. A finaliser may run elsewhere, so the loop
    is fixed here.
    """
    loop = asyncio.get_running_loop()
    try:
        yield
    finally:
        if _clients.get(loop) is client:
            del _clients[loop]
        await client.aclose()


# Weak in the loop, so a loop closed without shutting down its generators takes its entry with it.
_clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx2.AsyncClient] = (
    weakref.WeakKeyDictionary()
)
_CLOSER = "_jev_client_closer"


async def _shared_client() -> httpx2.AsyncClient:
    """One client per event loop, since its pooled connections belong to the loop."""
    loop = asyncio.get_running_loop()
    if (client := _clients.get(loop)) is None:
        client = httpx2.AsyncClient(limits=httpx2.Limits(keepalive_expiry=JEV_KEEPALIVE_S))
        closer = _closed_at_shutdown(client)
        await anext(closer)
        setattr(loop, _CLOSER, closer)
        _clients[loop] = client
    return client


async def aclose_jev_client() -> None:
    """A later call makes a new client."""
    loop = asyncio.get_running_loop()
    if (closer := getattr(loop, _CLOSER, None)) is not None:
        delattr(loop, _CLOSER)
        await closer.aclose()
