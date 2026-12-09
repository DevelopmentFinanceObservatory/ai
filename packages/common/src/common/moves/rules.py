"""The `Next:` line the public endpoint appends to a frame's digest.

One module builds the moves for data-mcp and analysis-mcp and renders the line, so no
two results disagree about which moves a frame admits or how each one is written.

`valid_moves(facts)` takes what a service knows about the frame it just produced
(`FrameFacts`: its reference, its row count and the move facts dfo-apis states over it,
`common.apis.move_facts.MoveFacts`) and returns the moves the verb layer would run on it, in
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
line (`harness.public_mcp.server.next_line`), offering each move as the operation it serves that
runs it
(`Move.name`).

`tier_one_line(moves)` renders the line in the order given: every move up to the
`MAX_CALLS`-th complete call in its own form, a call when complete and the bare name
otherwise, then `also:` and every other move by name.

Every call renders as `name(argument=<JSON>, ...)`, each value compact JSON, so a
caller can parse a call back into the arguments it sends.

A service that reads cell labels after its digest renders hands its moves, with the
digest as it stands before the labels, to the server rendering the line before the read
starts (`moves_taker`, `MovesTaker.take`), so Jev ranks them, and the server reads what
it offers them from, during the read. The
server installs its taker around a call that enters a mounted child (`taking_moves`);
a call with no taker, such as a `run_steps` step, gets none.

`join` is never offered: it needs a second frame, and only the planner knows which
other frames a conversation holds.
"""

from __future__ import annotations

import contextvars
import json
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from common.apis.move_facts import MoveFacts, MoveRole, StatedCall
from common.materialisation.frame_ref import FrameRef
from common.mcp.meta_keys import MOVES_META_KEY

# How the line begins. Studio's hand-back drops lines starting with it.
NEXT_LINE_PREFIX = "Next: "
# The message of the one log line `next_line` writes per call.
NEXT_LINE_LOG = "next_line"

# How `get_data` and every frame-producing verb describe their `goal` parameter.
GOAL_DESCRIPTION = "What the user wants to find out."
# A goal longer than this is cut to it before Jev reads it.
GOAL_MAX_CHARS = 300

# The most complete calls one line renders.
MAX_CALLS = 3
# The rank call's `limit`.
RANK_LIMIT = 10

_SEPARATOR = " · "

# The order of the public tool list, which the moves offered by name follow.
_CATALOGUE = ("aggregate", "compare", "growth", "rank", "share_of", "filter")
CHART = "write_component"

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


@dataclass(frozen=True, kw_only=True)
class FrameFacts:
    """What a service knows about the frame its call produced.

    Attributes:
        frame_ref: The frame's `{spec_id, content_version}` pair.
        rows: The frame's row count. A frame of one row or none admits no move.
        move_facts: The move facts dfo-apis states over the frame, `None` when it states
            none, which leaves only the moves its rows allow.
        summarised: The result's text states every series' first, latest, lowest and
            highest values and its change over the frame's periods, so a `growth` over
            all of them and a `rank` over the last one would only restate it.
        kept_by_limit: The frame holds the entities a rank kept under its limit, so a
            sum or share over them would read as one over every entity.
    """

    frame_ref: FrameRef
    rows: int
    move_facts: MoveFacts | None
    summarised: bool = False
    kept_by_limit: bool = False


@dataclass(frozen=True)
class Move:
    """One move on a frame: an operation, and its arguments when the facts fill them all.

    Attributes:
        verb: The operation, which `valid_moves` names by its analysis verb or
            `write_component`.
        arguments: The call's arguments in the order they render. `None` for a move
            offered by name only.
        name: The name the line writes the move under, the operation the endpoint
            offers it as; the verb when `None`.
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

    A frame of one row or none admits no move. A frame of two or more rows admits
    `filter` and `write_component` whatever its move facts hold, and every other move
    reads those facts, so such a frame with none admits only those two.

    `rank` and `growth` come from the calls the engine states (`MoveFacts.calls`), each
    checked over the frame with its exact arguments; a call that refuses is left out.
    No complete call sums: a `rank` is a complete call, with `limit` added, only when
    its ranked role is the only role holding more than one value and the frame holds one
    StatVar in one unit with uniform facets, so each entity holds one row in the year it
    ranks and any `aggregation` it states adds nothing. Its `limit` is `RANK_LIMIT`, or
    the ranked role's count when that is smaller. A `rank` that runs on a role of
    several values otherwise is named. The first stated `growth` that runs is a complete
    call, and the engine states its preferred change first, so the line offers one
    growth. On a `summarised` frame a complete `growth` from the first period to the
    last, and a complete `rank` over the last period alone, are left out.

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
    one period, `share_of` when they add up. A `kept_by_limit` frame offers neither
    `aggregate` nor `share_of`.
    """
    if facts.rows <= 1:
        return ()
    named = {"filter": Move("filter"), CHART: Move(CHART)}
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
        rank = ranks[0].arguments
        if not (facts.summarised and _over_last_period(rank, stated)):
            limit = min(RANK_LIMIT, plural[0].count)
            complete.append(Move("rank", {"frame_ref": ref, **rank, "limit": limit}))
    elif ranks:
        named["rank"] = Move("rank")
    # The facts state one growth a change, the preferred first; one growth is offered.
    growth = next(
        (
            call
            for call in runs
            if call.verb == "growth"
            and not (facts.summarised and _over_every_period(call.arguments, stated))
        ),
        None,
    )
    if growth is not None:
        complete.append(Move("growth", {"frame_ref": ref, **growth.arguments}))

    # Unchecked facts give no sum's verdict, so the sums are named from the facts alone.
    checked = stated.checked is True
    pools = _pooling_sum_runs(stated, plural) if checked else bool(plural)
    sums = adds_up and not facts.kept_by_limit
    if sums and (multi_period or pools):
        named["aggregate"] = Move("aggregate")
    if plural or multi_period:
        named["compare"] = Move("compare")
    if sums and (stated.sum_all is None or not checked):
        named["share_of"] = Move("share_of")
    return _in_order(complete, named)


def _over_last_period(arguments: Mapping[str, Any], stated: MoveFacts) -> bool:
    """Whether a stated call's window is the frame's last period alone."""
    last = stated.periods.last
    return last is not None and _window(arguments) == (last, last)


def _over_every_period(arguments: Mapping[str, Any], stated: MoveFacts) -> bool:
    """Whether a stated call's window runs from the frame's first period to its last."""
    periods = stated.periods
    return periods.first is not None and _window(arguments) == (periods.first, periods.last)


def _window(arguments: Mapping[str, Any]) -> tuple[object, object]:
    return arguments.get("window_start"), arguments.get("window_end")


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
        take: Starts the line from a `moves_meta` entry carrying `digest`. The server
            takes the first entry of a call and ignores any later one, and an entry
            without a `digest` leaves the line to start once the call returns.
    """

    take: Callable[[Mapping[str, Any]], Awaitable[None]]


_moves_taker: contextvars.ContextVar[MovesTaker | None] = contextvars.ContextVar(
    "next_moves_taker", default=None
)


def moves_taker() -> MovesTaker | None:
    """The taker of the server rendering this call's line (`taking_moves`), else `None`."""
    return _moves_taker.get()


@contextmanager
def taking_moves(taker: MovesTaker) -> Generator[None]:
    """Run the block with `taker` as the call's `moves_taker`."""
    token = _moves_taker.set(taker)
    try:
        yield
    finally:
        _moves_taker.reset(token)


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
    return (*complete, *(named[verb] for verb in (*_CATALOGUE, CHART) if verb in named))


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


def _json(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
