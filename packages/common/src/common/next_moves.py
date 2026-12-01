"""The `Next:` line a public endpoint appends to a frame's digest.

One module builds the moves for data-mcp and analysis-mcp and renders them for every
endpoint, so no two results disagree about which moves a frame admits or how each one
is written.

`valid_moves(facts)` takes what a service knows about the frame it just produced
(`FrameFacts`: its reference, its row count and the move facts dfo-apis states over it,
`common.move_facts.MoveFacts`) and returns the moves the verb layer would run on it, in
the tier-one order: the complete calls, which are the `rank` and `growth` calls the
engine checked and states with every argument, then the verbs offered by name in
catalogue order (`aggregate`, `compare`, `share_of`, `filter`, with `rank` named only
when a stated rank runs but cannot be completed), then `write_component` by name.
`growth` appears only as complete calls. A move whose validity the facts cannot
establish is left out.

A service puts the moves in its result's `_meta` under `MOVES_META_KEY`
(`moves_meta`), `{frame_ref, moves: [{op, arguments}], facts, digest}` with `arguments`
`null` for a move offered by name, `facts` the move facts the moves were read from, left
out when dfo-apis states none, and `digest` the digest Jev reads, left out when Jev reads
the result's text, and writes no line. The server an outside client calls renders the
line (`harness.next_line`), so each endpoint offers the moves in its own vocabulary:
`project(moves, operations)` writes each move under the name the endpoint's catalogue
gives its operation (`Operation`) and checks each complete call against that
operation's input schema, read as JSON as a caller parses the call back. A call that
fails it is dropped with one warning and its operation is named in its place, `growth`
included. An operation the catalogue lacks is not offered.

`tier_one_line(moves)` renders the line in the order given: every move up to the
`MAX_CALLS`-th complete call in its own form, a call when complete and the bare name
otherwise, then `also:` and every other move by name. `next_line(moves, goal=...,
body=...)` asks Jev to reorder the moves for the user's `goal` first, within
`JEV_TIMEOUT_S` or what the call's deadline leaves if less, and falls back to the
tier-one order when the goal is blank, no key is set (`DFO_JEV_API_KEY`), the deadline
leaves under `JEV_MIN_WAIT_S`, or Jev errors, answers malformed, or runs out of time.
Either way the set of moves is the same and only their order differs. The goal text is
sent to Jev and written nowhere else, logs included. The logs name the two orders tier
one (the fixed order) and tier two (Jev's order). Jev scores each move as a noul, its
probability that the move answers the goal.

Every call renders as `name(argument=<JSON>, ...)`, each value compact JSON, so a
caller can parse a call back into the arguments it sends.

A service that reads cell labels after its digest renders hands its moves, with the
digest as it stands before the labels, to the server rendering the line before the read
starts (`moves_taker`, `MovesTaker.take`), so Jev ranks them during the read. The
server installs its taker around a call that enters a mounted child (`taking_moves`);
a call with no taker, such as a `run_steps` step, gets none.

`join` is never offered: it needs a second frame, and only the planner knows which
other frames a conversation holds.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import math
import time
import weakref
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Coroutine,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from typing import Annotated, Any, Literal

import httpx2
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from common.call_limit import CallDeadline
from common.logging import JSON_FIELDS
from common.materialisation import FrameRef
from common.move_facts import MoveFacts, MoveRole, StatedCall

logger = logging.getLogger(__name__)

# How the line begins. Studio's hand-back drops lines starting with it.
NEXT_LINE_PREFIX = "Next: "
# The message of the one log line `next_line` writes per call.
NEXT_LINE_LOG = "next_line"
# The endpoint at `/mcp/`. Its `next_line` log lines name no endpoint, so a line without
# a `surface` field reads as `/mcp/`, and carry no `offered` or `scores`.
MCP_SURFACE = "mcp"
# The `_meta` key a service's result carries its frame's moves under (`moves_meta`).
MOVES_META_KEY = "org.one.dfo/moves"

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
# The clock every latency reads; a test replaces it to move time without waiting.
_clock = time.monotonic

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
    "abandoned",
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
class FrameFacts:
    """What a service knows about the frame its call produced.

    Attributes:
        frame_ref: The frame's `{spec_id, content_version}` pair.
        rows: The frame's row count. A frame of no rows admits no move.
        move_facts: The move facts dfo-apis states over the frame, `None` when it states
            none, which leaves only the moves its rows allow.
    """

    frame_ref: FrameRef
    rows: int
    move_facts: MoveFacts | None


@dataclass(frozen=True)
class Move:
    """One move on a frame: an operation, and its arguments when the facts fill them all.

    Attributes:
        verb: The operation, which `valid_moves` names by its analysis verb or
            `write_component`.
        arguments: The call's arguments in the order they render. `None` for a move
            offered by name only.
        name: The name the line writes the move under (`project`); the operation when
            `None`.
    """

    verb: str
    arguments: Mapping[str, object] | None = field(default=None, compare=False)
    name: str | None = field(default=None, compare=False)

    @property
    def complete(self) -> bool:
        return self.arguments is not None

    @property
    def label(self) -> str:
        """The name the line writes the move under."""
        return self.verb if self.name is None else self.name

    def render(self) -> str:
        """The call as `name(argument=<JSON>, ...)`, or the bare name for a named move."""
        if self.arguments is None:
            return self.label
        args = ", ".join(f"{name}={_json(value)}" for name, value in self.arguments.items())
        return f"{self.label}({args})"


def valid_moves(facts: FrameFacts) -> tuple[Move, ...]:
    """The moves the verb layer runs on the frame `facts` describe, in tier-one order.

    A frame of no rows admits no move, and `filter` and `write_component` need only rows.
    Every other move reads the frame's move facts, so a frame with none admits only
    those two.

    `rank` and `growth` come from the calls the engine states (`MoveFacts.calls`), each
    checked over the frame with its exact arguments; a call that refuses is left out.
    No complete call sums: a `rank` is a complete call, with `limit` added, only when
    its ranked role is the only role holding more than one value and the frame holds one
    StatVar in one unit with uniform facets, so each entity holds one row in the year it
    ranks and any `aggregation` it states adds nothing. A `rank` that runs on a role of
    several values otherwise is named. A `growth` that runs is a complete call.

    The other verbs are named from the stated facts. A sum or share of the values means
    something only when they add up: one StatVar in one unit with uniform facets, no
    composed unit, no rank positions, no shares, and values stated additive across
    entities. `aggregate` needs that and something to sum across: more than one period,
    or an `aggregate` sum the engine says runs (`sum_all`, or a role's `sum_over`) that
    pools a role holding more than one value. `share_of` needs the values to add up and
    the sum over every role (`sum_all`) to run. `compare` needs a role holding more than
    one value or more than one period. A fact left unknown blocks what it guards.

    Unchecked facts (`MoveFacts.checked` false), of a frame past the engine's cap, state
    no calls and no sum's verdict, so the line holds no complete call, and `aggregate`
    and `share_of` are named from the stated roles, periods and measure alone: `aggregate`
    when the values add up and a role holds more than one value or the frame more than
    one period, `share_of` when they add up.
    """
    if facts.rows <= 0:
        return ()
    named = {"filter": Move("filter"), _CHART: Move(_CHART)}
    stated = facts.move_facts
    if stated is None:
        return _in_order((), named)
    roles = stated.roles
    plural = [role for role in roles or () if role.count > 1]
    multi_period = stated.periods.count is not None and stated.periods.count > 1
    one_measure = stated.units == 1 and stated.stat_vars == 1 and stated.facets_uniform is True
    adds_up = (
        one_measure
        and stated.composed_unit is False
        and stated.ordinal is False
        and stated.dimensionless is False
        and stated.additive_across_entities is True
    )

    ref = facts.frame_ref.model_dump(mode="json")
    complete: list[Move] = []
    runs = [call for call in stated.stated_calls if call.code is None]
    ranks = [call for call in runs if call.verb == "rank" and _ranks_plural(call, roles, plural)]
    if ranks and len(plural) == 1 and one_measure:
        complete.append(Move("rank", {"frame_ref": ref, **ranks[0].arguments, "limit": RANK_LIMIT}))
    elif ranks:
        named["rank"] = Move("rank")
    complete.extend(
        Move("growth", {"frame_ref": ref, **call.arguments})
        for call in runs
        if call.verb == "growth"
    )

    # Unchecked facts give no sum's verdict, so the sums are named from the facts alone.
    checked = stated.checked is True
    pools = _pooling_sum_runs(stated, plural) if checked else bool(plural)
    if adds_up and (multi_period or pools):
        named["aggregate"] = Move("aggregate")
    if plural or multi_period:
        named["compare"] = Move("compare")
    if adds_up and (stated.sum_all is None or not checked):
        named["share_of"] = Move("share_of")
    return _in_order(complete, named)


@dataclass(frozen=True, kw_only=True)
class Operation:
    """How one endpoint offers an operation.

    Attributes:
        name: The name the endpoint's line writes the operation under.
        schema: The input schema a complete call of it must pass, as the endpoint lists it.
    """

    name: str
    schema: Mapping[str, Any]


def identity_operations(schemas: Mapping[str, Mapping[str, Any]]) -> dict[str, Operation]:
    """The catalogue of an endpoint that lists each operation as a tool of its own name:
    every listed tool, by name, with its listed input schema."""
    return {name: Operation(name=name, schema=schema) for name, schema in schemas.items()}


def project(moves: Sequence[Move], operations: Mapping[str, Operation]) -> tuple[Move, ...]:
    """`moves` as the endpoint whose catalogue is `operations` offers them: each move
    named as its operation's `Operation.name`, and each complete call checked against
    its operation's input schema, read as JSON as a caller parses the call back. A call
    that fails it is dropped with one warning, and its operation is named, in catalogue
    order after the calls that pass. A move whose operation `operations` lacks is left
    out, since the endpoint cannot run it."""
    complete: list[Move] = []
    named: dict[str, Move] = {}
    for move in moves:
        operation = operations.get(move.verb)
        if operation is None:
            continue
        if move.arguments is None:
            named[move.verb] = Move(move.verb, name=operation.name)
            continue
        error = _schema_error(move.arguments, operation.schema)
        if error is None:
            complete.append(Move(move.verb, move.arguments, name=operation.name))
        else:
            logger.warning(
                "a stated %s call fails its %s schema (%s); named",
                move.verb,
                operation.name,
                error,
            )
            named.setdefault(move.verb, Move(move.verb, name=operation.name))
    return _in_order(complete, named)


class OfferedMove(BaseModel):
    """One move as a service's result `_meta` carries it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: str
    arguments: dict[str, Any] | None


class FrameMoves(BaseModel):
    """The `_meta` value under `MOVES_META_KEY`: the frame a result produced, the moves
    it admits, in tier-one order, `facts`, the move facts dfo-apis states over the
    frame, which the moves were read from, `None` when it states none, and `digest`,
    the digest Jev reads for the line, `None` when Jev reads the result's own text.
    `facts` lets a later call in the same process, such as a `run_steps` macro over an
    earlier step's frame, read them without asking dfo-apis again. `digest` is the
    digest as it stood before the service read its cell labels or added sentences
    ahead of it, which is the text Jev reads whether the line starts during that read
    (`MovesTaker`) or after the call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_ref: FrameRef
    moves: tuple[OfferedMove, ...]
    facts: Annotated[MoveFacts | None, Field(exclude_if=lambda facts: facts is None)] = None
    digest: Annotated[str | None, Field(exclude_if=lambda digest: digest is None)] = None

    def offered(self) -> tuple[Move, ...]:
        """The moves as `valid_moves` returned them."""
        return tuple(Move(move.op, move.arguments) for move in self.moves)


def moves_meta(facts: FrameFacts, *, digest: str | None = None) -> dict[str, Any]:
    """The `_meta` entry naming the moves the frame `facts` describe admit
    (`valid_moves`), for the server an outside client calls to render as its line, with
    the move facts they were read from (`FrameMoves.facts`) and `digest`, the digest
    Jev reads for the line (`FrameMoves.digest`)."""
    frame_moves = FrameMoves(
        frame_ref=facts.frame_ref,
        moves=tuple(
            OfferedMove(
                op=move.verb,
                arguments=None if move.arguments is None else dict(move.arguments),
            )
            for move in valid_moves(facts)
        ),
        facts=facts.move_facts,
        digest=digest,
    )
    return {MOVES_META_KEY: frame_moves.model_dump(mode="json")}


def frame_moves(meta: Mapping[str, Any] | None) -> FrameMoves | None:
    """The moves a result's `_meta` carries (`moves_meta`), or `None` when it carries
    none.

    Raises:
        ValidationError: The entry does not hold the shape `moves_meta` writes.
    """
    if meta is None or (value := meta.get(MOVES_META_KEY)) is None:
        return None
    return FrameMoves.model_validate(value)


@dataclass(frozen=True, kw_only=True)
class MovesTaker:
    """How the server rendering a call's `Next:` line takes the call's moves before the
    call returns, so the line can start, and Jev rank the moves, while the service
    finishes its digest.

    Attributes:
        asks_jev: Whether the line asks Jev for its order (`asks_jev`). A service renders
            a digest only for Jev to read, such as `get_data`'s label-free one, only
            when this or `take_early` is set.
        take: Starts the line from a `moves_meta` entry carrying `digest`. The server
            takes the first entry of a call and ignores any later one, and an entry
            without a `digest` leaves the line to start once the call returns.
        take_early: Whether the server takes the moves before the call returns even
            when the line does not ask Jev, because the moves it offers wait on a read
            it starts when it takes them.
    """

    asks_jev: bool
    take: Callable[[Mapping[str, Any]], Awaitable[None]]
    take_early: bool = False


_moves_taker: contextvars.ContextVar[MovesTaker | None] = contextvars.ContextVar(
    "next_moves_taker", default=None
)


def moves_taker() -> MovesTaker | None:
    """The taker of the server rendering this call's line (`taking_moves`), else `None`."""
    return _moves_taker.get()


@contextmanager
def taking_moves(taker: MovesTaker) -> Iterator[None]:
    """Run the block with `taker` as the call's `moves_taker`."""
    token = _moves_taker.set(taker)
    try:
        yield
    finally:
        _moves_taker.reset(token)


def asks_jev(goal: str | None) -> bool:
    """Whether a line for `goal` asks Jev for its order: a goal that is not blank and a
    Jev key (`start_next_line`). The line's other conditions, such as the deadline,
    are read when it starts.

    Raises:
        ValidationError: The Jev settings cannot be read.
    """
    return normalise_goal(goal) is not None and jev_settings().dfo_jev_api_key is not None


def _schema_error(arguments: Mapping[str, object], schema: Mapping[str, Any]) -> str | None:
    """Where `arguments`, read as JSON, first fail `schema` and the keyword they fail,
    such as `rank_by: type`; `None` when they pass."""
    for error in Draft202012Validator(schema).iter_errors(json.loads(_json(arguments))):
        return f"{'/'.join(map(str, error.absolute_path)) or '/'}: {error.validator}"
    return None


def _ranks_plural(
    call: StatedCall, roles: tuple[MoveRole, ...] | None, plural: Sequence[MoveRole]
) -> bool:
    """Whether the stated `rank` ranks a role holding more than one value, or any role
    when the role counts are unknown. `rank_by` is one column or a list of them
    (`StatedCall` drops a rank whose `rank_by` is neither)."""
    if roles is None:
        return True
    rank_by = call.arguments.get("rank_by")
    columns = [rank_by] if isinstance(rank_by, str) else rank_by
    if not isinstance(columns, list):
        return False
    return any(role.column in columns for role in plural)


def _pooling_sum_runs(stated: MoveFacts, plural: Sequence[MoveRole]) -> bool:
    """Whether an `aggregate` sum the engine says runs pools a role holding more than one
    value: the sum over every role (`sum_all`) when any role holds several, or the sum
    grouped by a role (`sum_over`) when another role holds several."""
    if plural and stated.sum_all is None:
        return True
    return any(
        role.sum_over is None and any(other.column != role.column for other in plural)
        for role in stated.roles or ()
    )


def _in_order(complete: Sequence[Move], named: Mapping[str, Move]) -> tuple[Move, ...]:
    """The complete calls in the order given, then the named moves in catalogue order."""
    return (*complete, *(named[verb] for verb in (*_CATALOGUE, _CHART) if verb in named))


def tier_one_line(moves: Sequence[Move]) -> str | None:
    """The `Next:` line over `moves`, keeping their order, so the move a ranker puts first
    leads the line. Every move up to and including the `MAX_CALLS`-th complete call, or
    the last complete call when there are fewer, renders in its own form: a call when
    complete, the bare verb otherwise. `also:` and every later move by name follow. With
    no complete call, every move is named. `None` when there are no moves."""
    if not moves:
        return None
    calls = [index for index, move in enumerate(moves) if move.complete][:MAX_CALLS]
    head = moves[: calls[-1] + 1] if calls else ()
    parts = [move.render() if index in calls else move.label for index, move in enumerate(head)]
    rest = [move.label for move in moves[len(head) :]]
    if rest:
        parts.append(f"also: {', '.join(rest)}" if head else ", ".join(rest))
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
    surface: str,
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
        surface=surface,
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
    surface: str,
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
        moves: `valid_moves`' answer for the frame, as the endpoint offers them
            (`project`).
        goal: The caller's `goal` argument, as sent.
        body: The digest the line follows, which Jev reads as the frame.
        tool: The tool the line belongs to, for the log.
        surface: The endpoint the line is rendered for, for the log; `MCP_SURFACE`
            for `/mcp/`.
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
        surface=surface,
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
    Jev's latency, the part of it spent opening a connection (`connect_ms`, `None` when
    the call reused one), and on tier two the highest score Jev gave a move
    (`top_score`). A line of an endpoint other than `/mcp/` (`MCP_SURFACE`) adds the
    endpoint (`surface`), the moves' names in the order the line offers them
    (`offered`), and on tier two Jev's score for each of them in that order (`scores`).
    No moves give no line and no log."""

    moves: tuple[Move, ...]
    tool: str
    surface: str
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
        offered_scores: list[float] | None = None
        if self.exchange is not None and self.started is not None:
            assert self.wait_until is not None
            try:
                left = max(self.wait_until - _clock(), 0.0)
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
                    offered_scores = [round(scores[move.verb], 3) for move in ordered]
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
        if self.surface != MCP_SURFACE:
            fields["surface"] = self.surface
            fields["offered"] = [move.label for move in ordered]
            fields["scores"] = offered_scores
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


def _json(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
