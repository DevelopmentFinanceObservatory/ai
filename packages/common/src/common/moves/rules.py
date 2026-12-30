"""The `Next:` line the public endpoint appends to a frame's digest.

One module builds the moves for data-mcp and analysis-mcp and renders the line, so no
two results disagree about which moves a frame admits or how each one is written.

`valid_moves(facts)` takes what a service knows about the frame it just produced
(`FrameFacts`: its reference and its row count) and returns the moves the frame's rows
allow, by name, in the tier-one order: `filter`, then `write_component`. Whether a
calculation runs over the frame is dfo-apis' judgement, made when it is asked for, so no
calculation is offered.

A service puts the moves in its result's `_meta` under `MOVES_META_KEY`
(`moves_meta`), `{frame_ref, moves: [{op}], digest}` with `digest` the digest Jev reads,
left out when Jev reads the result's text, and writes no line. The server an outside client
calls renders the line (`harness.public_mcp.server.next_line`), offering each move as the
operation it serves that runs it (`Move.name`).

`tier_one_line(moves)` renders the line, naming the moves in the order given.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    """One move on a frame: an operation, offered by name.

    Attributes:
        verb: The operation, which `valid_moves` names by its analysis verb or
            `write_component`.
        name: The name the line writes the move under, the operation the endpoint
            offers it as; the verb when `None`.
    """

    verb: str
    name: str | None = field(default=None, compare=False)

    @property
    def label(self) -> str:
        """The name the line writes the move under."""
        return self.verb if self.name is None else self.name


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


class FrameMoves(BaseModel):
    """The `_meta` value under `MOVES_META_KEY`: the frame a result produced, the moves
    it admits, in tier-one order, and `digest`, the digest Jev reads for the line,
    `None` when Jev reads the result's own text. `digest` is the digest as it stood
    before the service read its cell labels or added sentences ahead of it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_ref: FrameRef
    moves: tuple[OfferedMove, ...]
    digest: Annotated[str | None, Field(exclude_if=lambda digest: digest is None)] = None

    def offered(self) -> tuple[Move, ...]:
        """The moves as `valid_moves` returned them."""
        return tuple(Move(move.op) for move in self.moves)


def moves_meta(facts: FrameFacts, *, digest: str | None = None) -> dict[str, Any]:
    """The `_meta` entry naming the moves the frame `facts` describe admit
    (`valid_moves`), for the server an outside client calls to render as its line, with
    `digest`, the digest Jev reads for the line (`FrameMoves.digest`)."""
    frame_moves = FrameMoves(
        frame_ref=facts.frame_ref,
        moves=tuple(OfferedMove(op=move.verb) for move in valid_moves(facts)),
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


def tier_one_line(moves: Sequence[Move]) -> str | None:
    """The `Next:` line naming `moves` in their order, so the move a ranker puts first
    leads the line. `None` when there are no moves."""
    if not moves:
        return None
    return NEXT_LINE_PREFIX + ", ".join(move.label for move in moves)


def normalise_goal(goal: str | None) -> str | None:
    """`goal` stripped and cut to `GOAL_MAX_CHARS`; `None` when absent or blank."""
    if goal is None:
        return None
    goal = goal.strip()[:GOAL_MAX_CHARS].strip()
    return goal or None
