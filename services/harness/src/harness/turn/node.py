"""The node API of the turn loop.

A node returns where the turn goes next: `Next` or `Pause`. A node that pauses also has a `resume`
function, called with the user's answer in place of `run`, so the work before its pause runs once.

A node writes to the store only through the loop, at its boundary. Changes to `ctx.state` and
`ctx.transcript` since the last boundary die with the process, and the node then runs again from its
start.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from harness.turn.events import TurnEvent
from harness.turn.transcript import Transcript


@dataclass(frozen=True)
class TurnKey:
    principal: str
    conversation_id: str
    turn_index: int


@dataclass(frozen=True)
class Next:
    label: str
    output: Any = None


@dataclass(frozen=True)
class Pause:
    """The loop mints the interrupt id the client answers."""

    kind: Literal["ask", "planner_ask", "approve"]
    payload: dict[str, Any]
    message: str = ""


class StopScope:
    """The work a node runs under a Stop that ends only that work, such as a plan-card switch.

    The first Stop while the scope is open sets the event and keeps the Stop's id (`taken`), which
    the turn's next pause write records. Any other Stop ends the turn. The loop marks that
    (`mark_turn_stopped`) before it cancels the node, so that its work can tell a Stop from a client
    that left or a lost lease, which leave the turn for a later segment.
    """

    def __init__(self) -> None:
        self._event: asyncio.Event | None = None
        self._turn_stopped = False
        self.taken: str | None = None

    @contextlib.asynccontextmanager
    async def open(self) -> AsyncGenerator[asyncio.Event]:
        """Open the scope for the block. The event is set on a Stop."""
        self._event = asyncio.Event()
        try:
            yield self._event
        finally:
            self._event = None

    @property
    def armed(self) -> bool:
        return self._event is not None and not self._event.is_set()

    def take(self, stop_id: str) -> bool:
        """Stop the open scope's work. Returns `False`, and changes nothing, when the scope was not
        armed: the Stop is then the turn's.
        """
        if self._event is None or self._event.is_set():
            return False
        self._event.set()
        self.taken = stop_id
        return True

    def mark_turn_stopped(self) -> None:
        self._turn_stopped = True

    @property
    def turn_stopped(self) -> bool:
        """Whether a Stop ended the turn. A cancellation with this unset comes from a client that
        left or a lost lease.
        """
        return self._turn_stopped


@dataclass
class NodeCtx[E]:
    """What a node reads and writes. `state`, which includes the turn's spec blocks, is a copy the
    node may change. `after_commit` registers work that must follow the boundary's write, such as
    acknowledging what a hand-back delivered.
    """

    key: TurnKey
    inputs: dict[str, Any]
    state: dict[str, Any]
    transcript: Transcript
    emit: Callable[[E | TurnEvent], None]
    stop: StopScope
    committed: list[Callable[[], Awaitable[None]]] = field(default_factory=list)

    def after_commit(self, work: Callable[[], Awaitable[None]]) -> None:
        self.committed.append(work)


type Run[E] = Callable[[NodeCtx[E], Any], Awaitable[Next | Pause]]
type Resume[E] = Callable[[NodeCtx[E], Any, dict[str, Any]], Awaitable[Next | Pause]]


@dataclass(frozen=True)
class Node[E]:
    """One node: `run` on entry with the node's input, and, for a node that
    pauses, `resume` with the same input and the user's answer.

    A node that holds the turn's `StopScope` open names in `stop_edges` the
    edges it may leave on once its scope took a Stop. Each must lead to a
    node that pauses (`Graph` checks), whose pause records the Stop taken;
    leaving any other way closes the turn `cancelled`
    (`harness.turn.loop.drive`)."""

    run: Run[E]
    resume: Resume[E] | None = None
    stop_edges: frozenset[str] = frozenset()
