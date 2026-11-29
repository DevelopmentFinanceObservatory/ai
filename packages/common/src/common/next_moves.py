"""The `Next:` line data-mcp and analysis-mcp append to a frame's digest.

One module builds the moves for both services, so the two digests cannot disagree
about which moves a frame admits or how each one is written.

`valid_moves(facts)` takes what a service knows about the frame it just produced
(`FrameFacts`) and returns the moves the verb layer would run on it, in the tier-one
order: the complete calls `rank` and `growth`, then the verbs offered
by name in catalogue order (`aggregate`, `compare`, `share_of`, `filter`), then
`write_component` by name. A move is a complete call only when
the facts fill every argument it needs; the rest carry no arguments and are named
after `also:`. A move whose validity the facts cannot establish is left out.

`tier_one_line(moves)` renders the line from that order: up to three complete calls,
then `also:` and every other move by name. `next_line(moves, goal=..., body=...)`
asks Jev to reorder the moves for the user's `goal` first, within `JEV_TIMEOUT_S` or
what the call's deadline leaves if less, and falls back to the tier-one line when the
goal is blank, no key is set (`DFO_JEV_API_KEY`), the deadline leaves under
`JEV_MIN_WAIT_S`, or Jev errors, answers malformed, or runs out of time. Either
way the set of moves is the same and only their order differs. The goal text is sent to
Jev and written nowhere else, logs included. The logs name the two orders tier one
(the fixed order) and tier two (Jev's order). Jev scores each move as a noul, its
probability that the move answers the goal.

Every call renders as `verb(name=<JSON>, ...)`, each value compact JSON, so a
caller can parse a call back into the arguments it sends.

`join` is never offered: it needs a second frame, and only the planner knows which
other frames a conversation holds.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import AsyncGenerator, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Literal

import httpx2
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from common.call_limit import CallDeadline
from common.logging import JSON_FIELDS
from common.materialisation import FrameRef
from common.move_facts import calendar_year

logger = logging.getLogger(__name__)

# How the line begins. Studio's hand-back drops lines starting with it.
NEXT_LINE_PREFIX = "Next: "
# The message of the one log line `next_line` writes per call.
NEXT_LINE_LOG = "next_line"

# How `get_data` and every frame-producing verb describe their `goal` parameter.
GOAL_DESCRIPTION = "What the user wants to find out."
# A goal longer than this is cut to it before Jev reads it.
GOAL_MAX_CHARS = 300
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
# The most Jev exchanges one process keeps outstanding; a call past it takes the fixed
# order. Jev answers in about 0.2 s, so 16 serves some 80 lines a second, far past what
# one instance renders, and bounds the exchanges a slow Jev leaves running for
# `JEV_EXCHANGE_LIMIT_S` to 16 connections.
JEV_MAX_IN_FLIGHT = 16
# How long an idle connection to Jev stays open. Public traffic can leave minutes between
# calls, and a new connection's TCP and TLS handshakes spend much of `JEV_TIMEOUT_S`.
JEV_KEEPALIVE_S = 120.0
# A pinned version, so a Jev release does not change the order a line takes.
JEV_MODEL = "jev-1.14.0"
_USER_AGENT = "dfo-ai-next-moves/1"

# The most complete calls one line renders.
MAX_CALLS = 3
# The rank call's `limit`.
RANK_LIMIT = 10

_SEPARATOR = " · "

# The order of the public tool list, which the moves offered by name follow.
_CATALOGUE = ("aggregate", "compare", "growth", "rank", "share_of", "filter")
_CHART = "write_component"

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
    _CHART: (
        "draw this frame as a chart or table (trend line, ranked bar, table, headline figure)"
    ),
}

type Fallback = Literal[
    "no_goal",
    "no_key",
    "one_move",
    "deadline",
    "in_flight_cap",
    "timeout",
    "error",
    "malformed",
]


class JevSettings(BaseSettings):
    """The Jev key, from `DFO_JEV_API_KEY`. Unset or blank means tier one only."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    dfo_jev_api_key: SecretStr | None = None

    @field_validator("dfo_jev_api_key", mode="before")
    @classmethod
    def _blank_key_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


@cache
def jev_settings() -> JevSettings:
    """The process's `JevSettings`, read once."""
    return JevSettings()


@dataclass(frozen=True, kw_only=True)
class RoleFacts:
    """One role column of a frame.

    Attributes:
        column: The column name a verb argument names, such as `financingProvider`.
        count: How many distinct values the frame holds in the column, from a complete
            count. `None` when only a capped or partial count is known.
        mixed_place_levels: Whether the column's places sit at several levels
            (`place_levels_mixed`). `None` when unknown, which blocks the verbs that
            refusal guards.
    """

    column: str
    count: int | None
    mixed_place_levels: bool | None


@dataclass(frozen=True, kw_only=True)
class FrameFacts:
    """What a service knows about the frame its call produced.

    Attributes:
        frame_ref: The frame's `{spec_id, content_version}` pair.
        rows: The frame's row count. A frame of no rows admits no move.
        roles: Every role column of the frame, in the frame's column order. The first
            with more than one value is the one `rank` ranks.
        first_year: The earliest calendar year the rows hold, as four digits, which a
            `growth` call starts in. `None` when the rows carry spans, a finer grain, or
            an unknown period.
        last_year: The latest calendar year the rows hold that its source has finished
            reporting and has not projected, which a `rank` or `growth` call ends in.
            `None` when unknown, under the same rule as `first_year`.
        growth_end_years: The years in which some entity, one value of every role,
            holds rows as it does in `first_year`, so a `growth` from `first_year` to
            one of them has both endpoints for that entity. `None` when unknown.
        period_count: How many distinct periods the rows hold, complete or not, or a
            lower bound on it above one. `None` when unknown.
        unit_count: How many distinct units the values carry.
        stat_var_count: How many distinct StatVars the rows carry.
        composed_unit: Whether the values carry a composed unit, as a quotient result
            does (`composed_unit_sum_unsupported`).
        ordinal: Whether the values are rank positions, as a per-period rank result's
            are (`derived_input_ordinal`).
        dimensionless: Whether the values are shares, as a share result's per-cent
            values are.
        additive: Whether the values add up across rows, as a sum's do. A mean's, a
            minimum's or a maximum's do not.
        facets_uniform: Whether every row shares one provenance and one
            measurementMethod (`facet_heterogeneous`).

    Every fact that guards a move has no default: a caller that cannot establish one
    passes `None`, which blocks the moves it guards.
    """

    frame_ref: FrameRef
    rows: int
    roles: tuple[RoleFacts, ...] = ()
    first_year: str | None = None
    last_year: str | None = None
    growth_end_years: frozenset[str] | None
    period_count: int | None
    unit_count: int | None
    stat_var_count: int | None
    composed_unit: bool | None
    ordinal: bool | None
    dimensionless: bool | None
    additive: bool | None
    facets_uniform: bool | None


@dataclass(frozen=True)
class Move:
    """One move on a frame: a verb, and its arguments when the facts fill them all.

    Attributes:
        verb: The public tool name.
        arguments: The call's arguments in the order they render. `None` for a move
            offered by name only.
    """

    verb: str
    arguments: Mapping[str, object] | None = field(default=None, compare=False)

    @property
    def complete(self) -> bool:
        return self.arguments is not None

    def render(self) -> str:
        """The call as `verb(name=<JSON>, ...)`, or the bare verb for a named move."""
        if self.arguments is None:
            return self.verb
        args = ", ".join(f"{name}={_json(value)}" for name, value in self.arguments.items())
        return f"{self.verb}({args})"


def valid_moves(facts: FrameFacts) -> tuple[Move, ...]:
    """The moves the verb layer runs on the frame `facts` describe, in tier-one order.

    Validity: `rank` needs a role with more than one value and a `last_year`,
    `aggregate` a role with more than one value whose places are known to sit at one
    level, or more than one period, `growth` a `first_year` before its `last_year`,
    `compare` a role with more than one value or more than one period; `filter`,
    `share_of` and `write_component` need only rows. On top of that the verb-layer
    refusals apply: mixed place levels block `rank` and `share_of`, and an `aggregate`
    across the role, since the engine refuses one that pools it (`pooled_roles`) and
    passes one grouped by it; a composed unit
    blocks the sums (`rank`, `aggregate`) and `share_of`; rank positions block `rank`,
    `aggregate` and `share_of`, and `growth` runs on them as `change="absolute"`; more
    than one unit blocks `rank`, `growth`, `aggregate` and `share_of`, and so do more
    than one StatVar and more than one facet, since each would sum or compare
    different measures; shares block `aggregate` and `share_of`, since a sum or share
    of shares means nothing, and `growth` runs on them as `change="absolute"`; values
    that do not add up, such as means, block `aggregate` and `share_of` for the same
    reason. A fact
    left unknown blocks what it guards.

    No complete call sums. `rank` is a complete call only when its ranked role is the
    only role with more than one value and every role count is known: each entity
    then holds one row a year, and the rank's `aggregation="sum"` adds nothing.
    `growth` is a complete call only when `last_year` is among `growth_end_years`, so
    some entity has rows in both endpoint years, and is otherwise named. `aggregate`
    is only named, since its sum would add rows across entities or periods.
    """
    if facts.rows <= 0:
        return ()
    ref = facts.frame_ref.model_dump(mode="json")
    plural = [role for role in facts.roles if role.count is not None and role.count > 1]
    counts_known = all(role.count is not None for role in facts.roles)
    first, last = _year(facts.first_year), _year(facts.last_year)
    multi_year = first is not None and last is not None and first < last
    # Periods to aggregate or compare across, whether or not their source finished them.
    multi_period = facts.period_count is not None and facts.period_count > 1
    # One measure in one unit: what summing or comparing values across rows needs.
    one_unit = facts.unit_count == 1 and facts.stat_var_count == 1 and facts.facets_uniform is True
    # One place alone passes whatever its level, so a role of one value never mixes.
    mixed = [r for r in facts.roles if r.mixed_place_levels is not False and r.count != 1]
    ordinal = facts.ordinal is not False
    summable = one_unit and facts.composed_unit is False and not ordinal
    shares = facts.dimensionless is not False
    # A sum or share of the values means something only when they add up.
    adds_up = summable and not shares and facts.additive is True

    complete: list[Move] = []
    named: dict[str, Move] = {}
    # The rank's sum must add nothing: each entity holds one row a year, which holds
    # when the ranked role is the only one known to vary.
    rank_sums_nothing = len(plural) == 1 and counts_known
    if rank_sums_nothing and summable and not mixed and last is not None:
        complete.append(
            Move(
                "rank",
                {
                    "frame_ref": ref,
                    "rank_by": [plural[0].column],
                    "aggregation": "sum",
                    "window_start": last,
                    "window_end": last,
                    "limit": RANK_LIMIT,
                },
            )
        )
    elif len(plural) > 1 and summable and not mixed and last is not None:
        # Valid, but its sum would add rows across the other roles: named only.
        named["rank"] = Move("rank")
    # A complete growth needs an entity with rows in both endpoint years; without one
    # it is offered by name for the caller to pick a window.
    ends_known = facts.growth_end_years is not None and last in facts.growth_end_years
    if multi_year and one_unit and counts_known and not ends_known:
        named["growth"] = Move("growth")
    if multi_year and one_unit and counts_known and ends_known:
        arguments: dict[str, object] = {
            "frame_ref": ref,
            "window_start": first,
            "window_end": last,
        }
        if plural:
            arguments["entity_by"] = [role.column for role in plural]
        if ordinal or shares:
            arguments["change"] = "absolute"
        complete.append(Move("growth", arguments))
    # An aggregate is only named. Its sum would add rows across entities or periods, and
    # the facts do not say the measure adds up.
    # An aggregate grouped by every role that may mix sums across the rest, or across
    # periods, so it needs one of those to sum across.
    poolable = [role for role in plural if role.mixed_place_levels is False]
    if (poolable or multi_period) and adds_up:
        named["aggregate"] = Move("aggregate")
    named[_CHART] = Move(_CHART)
    if plural or multi_period:
        named["compare"] = Move("compare")
    if adds_up and not mixed:
        named["share_of"] = Move("share_of")
    named["filter"] = Move("filter")
    return (*complete, *(named[verb] for verb in (*_CATALOGUE, _CHART) if verb in named))


def tier_one_line(moves: Sequence[Move]) -> str | None:
    """The `Next:` line over `moves` in their given order: the first `MAX_CALLS`
    complete calls, then `also:` and every other move by name. `None` when there
    are no moves."""
    if not moves:
        return None
    calls = [move for move in moves if move.complete][:MAX_CALLS]
    rest = [move.verb for move in moves if move not in calls]
    parts = [move.render() for move in calls]
    if rest:
        parts.append(f"also: {', '.join(rest)}" if calls else ", ".join(rest))
    return NEXT_LINE_PREFIX + _SEPARATOR.join(parts)


def normalise_goal(goal: str | None) -> str | None:
    """`goal` stripped and cut to `GOAL_MAX_CHARS`; `None` when absent or blank."""
    if goal is None:
        return None
    goal = goal.strip()[:GOAL_MAX_CHARS].strip()
    return goal or None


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
        moves: `valid_moves`' answer for the frame.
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
        pending.started = time.monotonic()
        pending.wait_until = pending.started + wait_s
        try:
            pending.exchange = exchange = _in_background(
                _jev_scores(
                    client or await _shared_client(),
                    key=key.get_secret_value(),
                    request=jev_request(moves, question=question, body=body),
                    verbs=[move.verb for move in moves],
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


def _new_connect_timer() -> _ConnectTimer:
    return _ConnectTimer()


@dataclass(kw_only=True)
class PendingLine:
    """A `Next:` line `start_next_line` started, with the Jev exchange it runs, if any.

    `line` renders it once, writing one `NEXT_LINE_LOG` line with `tool`, whether a goal
    came and its length, the tier that rendered, the reason when that was tier one,
    Jev's latency, the part of it spent opening a connection (`connect_ms`, `None`
    when the call reused one), and on tier two the highest score Jev gave a move. No
    moves give no line and no log."""

    moves: tuple[Move, ...]
    tool: str
    question: str | None
    goal_chars: int
    fallback: Fallback | None = None
    error: str | None = None
    exchange: asyncio.Task[dict[str, float]] | None = None
    started: float | None = None
    wait_until: float | None = None
    finished: float | None = None
    connect: _ConnectTimer = field(default_factory=_new_connect_timer)

    def _mark_finished(self, _exchange: asyncio.Task[dict[str, float]]) -> None:
        """Record when the exchange ended, whether or not its caller was waiting."""
        self.finished = time.monotonic()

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
                left = max(self.wait_until - time.monotonic(), 0.0)
                scores = await _answer_within(self.exchange, left)
            except (TimeoutError, httpx2.TimeoutException):
                fallback = "timeout"
            except _MalformedAnswerError:
                fallback = "malformed"
            except httpx2.HTTPStatusError as exc:
                fallback, error = "error", type(exc).__name__
                status = exc.response.status_code
            # The line is advice on a call that already succeeded, so any exception
            # from Jev gives tier one and reaches no caller.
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
            ended = (
                self.finished
                if self.finished is not None
                else min(time.monotonic(), self.wait_until)
            )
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
    """The Jev body: one noul question per move, the user's question and the digest
    as state."""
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
            self._started = time.monotonic()
        elif event in ("connection.connect_tcp.complete", "connection.start_tls.complete"):
            self._ended = time.monotonic()

    def ms(self) -> float | None:
        """The connect time in milliseconds, up to now for one still open, or `None`
        when no connection was opened."""
        if self._started is None:
            return None
        return round(((self._ended or time.monotonic()) - self._started) * 1000, 1)


class _MalformedAnswerError(Exception):
    """Jev answered without a score for every move."""


# Every running Jev exchange, held so none is collected mid-flight; `JEV_MAX_IN_FLIGHT` counts them.
_exchanges: set[asyncio.Task[dict[str, float]]] = set()


def _in_background(
    exchange: Coroutine[object, object, dict[str, float]],
) -> asyncio.Task[dict[str, float]]:
    """`exchange` as a task that runs to its end whether or not its caller waits."""
    task = asyncio.ensure_future(exchange)
    _exchanges.add(task)
    task.add_done_callback(_settled)
    return task


async def _answer_within(
    exchange: asyncio.Task[dict[str, float]], wait_s: float
) -> dict[str, float]:
    """`exchange`'s scores, or `TimeoutError` after `wait_s`, leaving it running."""
    async with asyncio.timeout(wait_s):
        return await asyncio.shield(exchange)


def _settled(task: asyncio.Task[dict[str, float]]) -> None:
    """Drop a finished exchange, marking an outcome no caller read as read."""
    _exchanges.discard(task)
    if not task.cancelled():
        task.exception()


async def _jev_scores(
    client: httpx2.AsyncClient,
    *,
    key: str,
    request: dict[str, object],
    verbs: Sequence[str],
    timeout_s: float,
    connect: _ConnectTimer,
) -> dict[str, float]:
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
        scores = {verb: float(answers[verb]["noul"]) for verb in verbs}
    except (ValueError, KeyError, TypeError) as exc:
        raise _MalformedAnswerError from exc
    if not all(math.isfinite(score) for score in scores.values()):
        raise _MalformedAnswerError
    return scores


async def _closed_at_shutdown(client: httpx2.AsyncClient) -> AsyncGenerator[None]:
    """An async generator that closes `client` and drops its `_clients` entry when it
    is finalised. Started on a loop, it is one of the generators that loop's
    `shutdown_asyncgens` closes, which `asyncio.run` calls before it closes the loop.
    The generator holds its loop's finaliser hook, so the entry must go with it."""
    try:
        yield
    finally:
        loop = asyncio.get_running_loop()
        if (entry := _clients.get(loop)) is not None and entry[0] is client:
            del _clients[loop]
        await client.aclose()


# Each loop's client with the generator that closes it at the loop's shutdown. The
# client's pooled connections and the generator both hold the loop, so the entry goes
# when either closes the client, and the loop with it.
_clients: dict[asyncio.AbstractEventLoop, tuple[httpx2.AsyncClient, AsyncGenerator[None]]] = {}


async def _shared_client() -> httpx2.AsyncClient:
    """One client per event loop, so calls reuse its connections to Jev for
    `JEV_KEEPALIVE_S`. The loop's shutdown closes it (`_closed_at_shutdown`), and a
    server's lifespan closes it first (`aclose_jev_client`)."""
    loop = asyncio.get_running_loop()
    if (entry := _clients.get(loop)) is None:
        client = httpx2.AsyncClient(limits=httpx2.Limits(keepalive_expiry=JEV_KEEPALIVE_S))
        closer = _closed_at_shutdown(client)
        await anext(closer)
        entry = _clients[loop] = (client, closer)
    return entry[0]


async def aclose_jev_client() -> None:
    """Close the running event loop's Jev client, if it made one. A server's lifespan
    calls it on shutdown; a later call makes a new client."""
    entry = _clients.pop(asyncio.get_running_loop(), None)
    if entry is not None:
        await entry[1].aclose()


def _year(value: str | None) -> str | None:
    return value if value is not None and calendar_year(value) else None


def _json(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
