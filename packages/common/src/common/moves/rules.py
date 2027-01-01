"""The moves a frame admits, and the `Next:` line that names them.

A service puts the moves in `_meta` and writes no line: the server an outside client calls renders
it, naming each move as the operation it serves. No calculation is offered, since whether one runs
over the frame is dfo-apis' judgement when it is asked.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from common.materialisation.frame_ref import FrameRef
from common.mcp.meta_keys import MOVES_META_KEY

# Studio's hand-back drops lines starting with it.
NEXT_LINE_PREFIX = "Next: "
NEXT_LINE_LOG = "next_line"

GOAL_DESCRIPTION = "What the user wants to find out."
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
    frame_ref: FrameRef
    rows: int


@dataclass(frozen=True)
class Move:
    """`name` is what the endpoint serves the operation as, where that differs from `verb`."""

    verb: str
    name: str | None = field(default=None, compare=False)

    @property
    def label(self) -> str:
        return self.verb if self.name is None else self.name


def valid_moves(facts: FrameFacts) -> tuple[Move, ...]:
    """None for a frame of one row or none."""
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
        return tuple(Move(move.op) for move in self.moves)


def moves_meta(facts: FrameFacts, *, digest: str | None = None) -> dict[str, Any]:
    """`digest` is the text Jev reads, left out when that is the result's text."""
    frame_moves = FrameMoves(
        frame_ref=facts.frame_ref,
        moves=tuple(OfferedMove(op=move.verb) for move in valid_moves(facts)),
        digest=digest,
    )
    return {MOVES_META_KEY: frame_moves.model_dump(mode="json")}


def frame_moves(meta: Mapping[str, Any] | None) -> FrameMoves | None:
    """Raises `ValidationError` for an entry of another shape."""
    if meta is None or (value := meta.get(MOVES_META_KEY)) is None:
        return None
    return FrameMoves.model_validate(value)


def tier_one_line(moves: Sequence[Move]) -> str | None:
    if not moves:
        return None
    return NEXT_LINE_PREFIX + ", ".join(move.label for move in moves)


def normalise_goal(goal: str | None) -> str | None:
    if goal is None:
        return None
    goal = goal.strip()[:GOAL_MAX_CHARS].strip()
    return goal or None
