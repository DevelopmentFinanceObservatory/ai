"""The `Next:` line the public endpoint appends to a frame's digest.

One module builds the moves for data-mcp and analysis-mcp and renders the line, so no
two results disagree about which moves a frame admits or how each one is written.

`valid_moves(facts)` takes what a service knows about the frame it just produced
(`FrameFacts`: its reference and its row count) and returns the moves the frame's rows
allow, by name, in the tier-one order: `filter`, then `write_component`. Whether a
calculation runs over the frame is dfo-apis' judgement, made when it is asked for, so no
calculation is offered.

A service puts the moves in its result's `_meta` under `MOVES_META_KEY`
(`moves_meta`), `{frame_ref, moves: [{op, arguments}], digest}` with `arguments`
`null` for a move offered by name and `digest` the digest Jev reads, left out when Jev
reads the result's text, and writes no line. The server an outside client calls renders the
line (`harness.public_mcp.server.next_line`), offering each move as the operation it serves that
runs it (`Move.name`).

`tier_one_line(moves)` renders the line in the order given: every move up to the
`MAX_CALLS`-th complete call in its own form, a call when complete and the bare name
otherwise, then `also:` and every other move by name.

Every call renders as `name(argument=<JSON>, ...)`, each value compact JSON, so a
caller can parse a call back into the arguments it sends.

A service that reads cell labels after its digest renders hands its moves, with the
digest as it stands before the labels, to the server rendering the line before the read
starts (`moves_taker`, `MovesTaker.take`), so Jev ranks them during the read. The
server installs its taker around a call that enters a mounted child (`taking_moves`);
a call with no taker, such as a `run_steps` step, gets none.
"""

from __future__ import annotations

import contextvars
import json
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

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

_SEPARATOR = " · "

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
    """

    frame_ref: FrameRef
    rows: int


@dataclass(frozen=True)
class Move:
    """One move on a frame: an operation, and its arguments when they are all filled.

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
    """The moves the rows of the frame `facts` describe allow, in tier-one order: none for
    a frame of one row or none, else `filter` and `write_component`, by name."""
    if facts.rows <= 1:
        return ()
    return (Move("filter"), Move(CHART))


class OfferedMove(BaseModel):
    """One move as a service's result `_meta` carries it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: str
    arguments: dict[str, Any] | None


class FrameMoves(BaseModel):
    """The `_meta` value under `MOVES_META_KEY`: the frame a result produced, the moves
    it admits, in tier-one order, and `digest`, the digest Jev reads for the line,
    `None` when Jev reads the result's own text. `digest` is the
    digest as it stood before the service read its cell labels or added sentences
    ahead of it, which is the text Jev reads whether the line starts during that read
    (`MovesTaker`) or after the call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_ref: FrameRef
    moves: tuple[OfferedMove, ...]
    digest: Annotated[str | None, Field(exclude_if=lambda digest: digest is None)] = None

    def offered(self) -> tuple[Move, ...]:
        """The moves as `valid_moves` returned them."""
        return tuple(Move(move.op, move.arguments) for move in self.moves)


def moves_meta(facts: FrameFacts, *, digest: str | None = None) -> dict[str, Any]:
    """The `_meta` entry naming the moves the frame `facts` describe admit
    (`valid_moves`), for the server an outside client calls to render as its line, with
    `digest`, the digest Jev reads for the line (`FrameMoves.digest`)."""
    frame_moves = FrameMoves(
        frame_ref=facts.frame_ref,
        moves=tuple(
            OfferedMove(
                op=move.verb,
                arguments=None if move.arguments is None else dict(move.arguments),
            )
            for move in valid_moves(facts)
        ),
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
