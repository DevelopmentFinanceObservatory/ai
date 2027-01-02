"""The turn loop: run the node at a turn's cursor and those its edges lead to, until the turn pauses
or ends.

Each boundary is one write of the cursor, the state and the transcript. Only after it commits does
the loop run `after_commit` work and emit the event, so a client never sees a step the store does
not have. After a crash the next segment runs the node at the cursor from its start.

A write that raised may have committed, so it is read back before the turn is closed. Only
`WriteNotEncoded` never committed. A turn is not carried across a graph change.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, override

from common.service.lifecycle import LIFECYCLE

from harness.pipeline.surface.context import ledger_conversation_id
from harness.pipeline.surface.tool_surface import transient
from harness.turn import transcript as entries
from harness.turn.conversation.store.store import StudioStore
from harness.turn.events import NodeDone, Paused, TurnEvent, TurnFailed, pause_state
from harness.turn.node import Next, Node, NodeCtx, Pause, StopScope, TurnKey
from harness.turn.segment import HEARTBEAT_INTERVAL_S, SegmentLost, wire_id
from harness.turn.store import (
    CLOSED,
    Cursor,
    CursorStale,
    OwedAnswer,
    PauseNotOpen,
    SegmentLineage,
    TurnStatus,
    TurnStore,
    WriteNotEncoded,
    finish_on,
    require_open_pause,
)
from harness.turn.transcript import Transcript

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncConnection

logger = logging.getLogger(__name__)

END = "end"


class TurnExpired(Exception):  # noqa: N818 -- names the turn's state, as the cursor does
    """The cursor names a node the running graph lacks, or is paused at a node with no `resume`."""


class TurnAbandoned(Exception):  # noqa: N818 -- names the turn's state, as the cursor does
    """The conversation's next turn opened while this one was open."""


class NoEdge(Exception):  # noqa: N818 -- names the missing edge
    """A node returned an edge label its graph has no edge for."""


@dataclass(frozen=True)
class Graph[E]:
    """The nodes by name, and the edges by `(node, label)`.

    Every edge in a node's `Node.stop_edges` must reach a node that pauses, because that node's
    pause records the Stop its `StopScope` took. `E` is the type of the events the nodes emit.
    """

    start: str
    nodes: Mapping[str, Node[E]]
    edges: Mapping[tuple[str, str], str]

    def __post_init__(self) -> None:
        if self.start not in self.nodes:
            raise ValueError(f"start node {self.start!r} is not a node")
        for (source, label), target in self.edges.items():
            if source not in self.nodes or (target != END and target not in self.nodes):
                raise ValueError(f"edge {source!r} -{label}-> {target!r} joins an unknown node")
        for name, node in self.nodes.items():
            for label in node.stop_edges:
                target = self.edges.get((name, label))
                if target is None or target == END or self.nodes[target].resume is None:
                    raise ValueError(
                        f"stop edge {name!r} -{label}-> {target!r} reaches no node that pauses"
                    )


class Outcome(StrEnum):
    """How a segment ended: the turn's closing status, `paused`, `lost`
    when another instance took the conversation's lease, or `unclosed` when
    a node failed and the turn's close could not be written, which leaves
    the turn running or paused as last written."""

    PAUSED = "paused"
    UNCLOSED = "unclosed"
    DONE = TurnStatus.DONE.value
    FAILED = TurnStatus.FAILED.value
    ABANDONED = TurnStatus.ABANDONED.value
    CANCELLED = TurnStatus.CANCELLED.value
    LOST = "lost"


@dataclass(frozen=True)
class Answer:
    """`request` is the answer as the client sent it, which the turn records beside it."""

    interrupt_id: str
    round: int
    value: dict[str, Any]
    request: dict[str, Any] | None = None


@dataclass
class _Owed:
    """The works a node asked to run after its commit, each run at most once. A crash between the
    commit and the works loses them.
    """

    ctx: NodeCtx[Any]
    node: str
    started: int = 0

    async def run(self) -> None:
        """Run, in order, each work that has not started. A failure is logged and the next work
        runs.
        """
        works = self.ctx.committed
        while self.started < len(works):
            work = works[self.started]
            self.started += 1
            try:
                await work()
            except Exception:
                logger.exception("turn node %s: work after its commit failed", self.node)


@dataclass(frozen=True)
class _Writing:
    """A boundary write in progress from the cursor at `version`, the event that reports it, and the
    work its commit is owed.
    """

    reports: Paused | NodeDone
    version: int
    following: str | None
    segment_id: str
    owed: _Owed = field(compare=False, hash=False)

    def committed(self, stored: Cursor) -> bool:
        """Whether `stored` has this write. A write another segment made at the same version, after
        a lost lease, is not this one.
        """
        if stored.version != self.version + 1 or stored.written_by != self.segment_id:
            return False
        if isinstance(self.reports, Paused):
            return (
                stored.status is TurnStatus.PAUSED
                and stored.pause is not None
                and stored.pause.interrupt_id == self.reports.interrupt_id
            )
        if self.following == END:
            return stored.status is TurnStatus.DONE
        return stored.status is TurnStatus.RUNNING and stored.node == self.following


@dataclass
class Segment:
    """One run of the loop under one lease. `outcome` is `None` while it runs, and `writing` is the
    boundary write not yet reported.
    """

    cursor: Cursor
    outcome: Outcome | None = None
    writing: _Writing | None = None
    paused: Callable[[Cursor], None] | None = None
    # The round of the last pause given to `paused`.
    _noted: int | None = field(default=None, repr=False)

    def note_pause(self, stored: Cursor) -> None:
        """Give `stored` to `paused`, once per pause, since both the write's commit and a read back
        can report it. A cursor that is not paused is ignored, and a failure is logged.
        """
        if self.paused is None or stored.status is not TurnStatus.PAUSED or stored.pause is None:
            return
        if self._noted == stored.pause.round:
            return
        self._noted = stored.pause.round
        try:
            self.paused(stored)
        except Exception:
            logger.exception("turn %s: the pause's own work failed", stored.turn_index)


# The attributes that name the MCP call whose pinned timeout an exception hit.
_TIMEOUT_ATTRIBUTES = ("timeout_tool", "timeout_key")


def failure(node: str, error: Exception) -> dict[str, Any]:
    """The record of `error` a closed turn keeps. It must have what the Studio error frame reads off
    the exception, so that a reader with no exception words the same frame.
    """
    recorded: dict[str, Any] = {
        "node": node,
        "type": type(error).__name__,
        "message": str(error),
        "transient": transient(error),
    }
    refusal = getattr(error, "refusal", None)
    if isinstance(refusal, Mapping) and refusal:
        recorded["refusal"] = dict(refusal)
    for name in _TIMEOUT_ATTRIBUTES:
        value = getattr(error, name, None)
        if isinstance(value, str):
            recorded[name] = value
    return recorded


async def _close_on_error(
    store: TurnStore,
    segment: Segment,
    *,
    key: TurnKey,
    segment_id: str,
    status: TurnStatus,
    node: str,
    error: Exception,
    emit: Callable[[TurnEvent], None],
) -> Segment:
    """Close the turn on `error` at `node` and report `error`.

    A close that raised may have committed, so the turn is read back. A turn another write closed
    keeps its stored outcome, and `error` is reported all the same, since the node failed. A turn
    still open or unreadable is left for a Stop or the next turn to close, and the segment ends
    `unclosed`.
    """
    try:
        segment.cursor = await _step(
            store.finish(
                segment.cursor, segment_id=segment_id, status=status, error=failure(node, error)
            )
        )
    except _NOT_THE_TURNS:
        raise
    except WriteNotEncoded as exc:
        logger.error(
            "turn %s: closing the turn %s at node %s failed", key, status, node, exc_info=exc
        )
        segment.outcome = Outcome.UNCLOSED
        emit(TurnFailed(node=node, error=error))
        return segment
    except Exception as exc:
        landed, stored = await _read_back(
            store,
            segment.cursor,
            key=key,
            what=f"closing the turn {status.value} at node {node}",
            error=exc,
            holds=_closes(segment.cursor, segment_id=segment_id, status=status),
        )
        if stored is not None:
            segment.cursor = stored
        if landed is _Landed.CLOSED:
            assert stored is not None
            segment.outcome = Outcome(stored.status.value)
            emit(TurnFailed(node=node, error=error))
            return segment
        if landed is not _Landed.COMMITTED:
            segment.outcome = Outcome.UNCLOSED
            emit(TurnFailed(node=node, error=error))
            return segment
    segment.outcome = Outcome(status.value)
    emit(TurnFailed(node=node, error=error))
    return segment


async def _close_on_taken_stop(
    store: TurnStore, segment: Segment, *, key: TurnKey, segment_id: str
) -> Segment:
    """Close the turn `cancelled` on the Stop its `StopScope` took, whose pause never came. The
    node's outcome is not written. A turn still open after a failed close is left with the Stop
    live, for the segment's closing write to close.
    """
    try:
        segment.cursor = await _step(
            store.finish(segment.cursor, segment_id=segment_id, status=TurnStatus.CANCELLED)
        )
    except _NOT_THE_TURNS:
        raise
    except Exception as exc:
        _, stored = await _read_back(
            store,
            segment.cursor,
            key=key,
            what="closing the turn on the Stop its scope took",
            error=exc,
            holds=_closes(segment.cursor, segment_id=segment_id, status=TurnStatus.CANCELLED),
        )
        if stored is None:
            segment.outcome = Outcome.UNCLOSED
            return segment
        segment.cursor = stored
        segment.outcome = (
            Outcome(stored.status.value) if stored.status in CLOSED else Outcome.UNCLOSED
        )
        return segment
    segment.outcome = Outcome.CANCELLED
    return segment


class _Landed(StrEnum):
    """What a write that raised left in the store, as its read back found it
    (`_read_back`)."""

    COMMITTED = "committed"
    NOT_COMMITTED = "not committed"
    CLOSED = "closed by another write"
    MOVED = "moved by another write"
    UNREADABLE = "unreadable"


async def _read_back(
    store: TurnStore,
    before: Cursor,
    *,
    key: TurnKey,
    what: str,
    error: Exception,
    holds: Callable[[Cursor], bool],
    then: Callable[[Cursor], Awaitable[None]] | None = None,
    reraising: bool = False,
) -> tuple[_Landed, Cursor | None]:
    """Read the turn back after the write `what` raised `error`, once any write in flight has
    settled, and say what the write left. `stored` is `None` when it cannot be read.

    `then` runs in the same step as the read when `holds` finds the write, so that work a commit is
    owed runs even when a cut became pending during the read.
    """
    logger.warning("turn %s: %s raised %r; reading the turn back", key, what, error)

    async def read() -> Cursor:
        stored = await store.settled_turn(before.id)
        if then is not None and holds(stored):
            await then(stored)
        return stored

    try:
        stored = await _step(read())
    except Exception:
        logger.exception("turn %s: the turn cannot be read back after %s failed", key, what)
        if not reraising:
            logger.error("turn %s: %s failed: the turn is unreadable", key, what, exc_info=error)
        return _Landed.UNREADABLE, None
    if holds(stored):
        logger.warning("turn %s: %s committed; its acknowledgement was lost", key, what)
        return _Landed.COMMITTED, stored
    if stored.version == before.version:
        landed = _Landed.NOT_COMMITTED
    elif stored.status in CLOSED:
        landed = _Landed.CLOSED
    else:
        landed = _Landed.MOVED
    logger.log(
        logging.WARNING if reraising else logging.ERROR,
        "turn %s: %s failed: the turn is %s (version %d, %s, by %s)",
        key,
        what,
        landed.value,
        stored.version,
        stored.status.value,
        stored.written_by,
        exc_info=None if reraising else error,
    )
    return landed, stored


def _closes(before: Cursor, *, segment_id: str, status: TurnStatus) -> Callable[[Cursor], bool]:
    """Whether a stored turn has the close `segment_id` wrote from `before`."""

    def holds(stored: Cursor) -> bool:
        return (
            stored.version == before.version + 1
            and stored.written_by == segment_id
            and stored.status is status
        )

    return holds


# The longest that owed work may run after its segment was cut, and its tasks.
OWED_WORK_TIMEOUT_S = 30.0
OWED_WORK: set[asyncio.Task[None]] = set()


def pending_owed_work() -> frozenset[asyncio.Task[None]]:
    """The running owed-work tasks of cut segments, for the app's shutdown to wait on."""
    return frozenset(OWED_WORK)


def _start_owed(owed: _Owed, key: TurnKey) -> None:
    """Run the works of `owed` not yet started in a separate, bounded task. The process lifecycle
    keeps it too, since the shutdown must wait for it before it closes the clients it calls.
    """

    async def bounded() -> None:
        async with asyncio.timeout(OWED_WORK_TIMEOUT_S):
            await owed.run()

    task = LIFECYCLE.keep(
        asyncio.create_task(bounded(), name=f"owed work of turn {key} node {owed.node}")
    )
    OWED_WORK.add(task)

    def ended(done: asyncio.Task[None]) -> None:
        OWED_WORK.discard(done)
        if done.cancelled():
            logger.error("turn %s: the owed work of node %s was cancelled", key, owed.node)
        elif (error := done.exception()) is not None:
            logger.error("turn %s: the owed work of node %s failed", key, owed.node, exc_info=error)

    task.add_done_callback(ended)


async def _commit_boundary(
    store: TurnStore,
    cursor: Cursor,
    *,
    segment_id: str,
    node: str,
    node_input: Any,
    result: Next | Pause,
    following: str | None,
    interrupt_id: str,
    ctx: NodeCtx[Any],
    segment: Segment,
    lineage: SegmentLineage | None,
) -> Cursor:
    """Write the boundary after `node`, then run the work its commit is owed. `drive` awaits both as
    one step, so a write that caught a cut and returned still runs that work before the cut is
    raised again.
    """
    written = await _write_boundary(
        store,
        cursor,
        segment_id=segment_id,
        node=node,
        node_input=node_input,
        result=result,
        following=following,
        interrupt_id=interrupt_id,
        ctx=ctx,
        lineage=lineage,
        paused=segment.note_pause,
    )
    segment.cursor = written
    assert segment.writing is not None
    await segment.writing.owed.run()
    return written


async def _after_failed_write(
    store: TurnStore,
    segment: Segment,
    *,
    key: TurnKey,
    segment_id: str,
    node: str,
    error: Exception,
    emit: Callable[[TurnEvent], None],
) -> bool:
    """Settle `segment` after its boundary write raised `error`. Returns `True` when the turn has
    the write, for `drive` to report the boundary and go on.

    A turn still at the version the write started from is closed `failed`. One another writer closed
    takes the stored outcome and reports nothing, since the node did not fail. One that cannot be
    read, or that another write moved, ends the segment `unclosed`, also when this write landed
    first.

    The lineage generations the write stored are not recorded on `SegmentLineage`, so the next write
    writes those rows again at the same generations.
    """
    writing = segment.writing
    assert writing is not None

    async def close_failed() -> bool:
        await _close_on_error(
            store,
            segment,
            key=key,
            segment_id=segment_id,
            status=TurnStatus.FAILED,
            node=node,
            error=error,
            emit=emit,
        )
        return False

    if isinstance(error, WriteNotEncoded):
        logger.error("turn %s: the write after node %s failed", key, node, exc_info=error)
        segment.writing = None
        return await close_failed()

    async def committed(stored: Cursor) -> None:
        segment.cursor = stored
        segment.note_pause(stored)
        await writing.owed.run()

    landed, stored = await _read_back(
        store,
        segment.cursor,
        key=key,
        what=f"the write after node {node}",
        error=error,
        holds=writing.committed,
        then=committed,
    )
    if landed is _Landed.COMMITTED:
        return True
    segment.writing = None
    if stored is not None:
        segment.cursor = stored
    if landed is _Landed.NOT_COMMITTED:
        return await close_failed()
    if landed is _Landed.CLOSED:
        assert stored is not None
        segment.outcome = Outcome(stored.status.value)
        return False
    segment.outcome = Outcome.UNCLOSED
    emit(TurnFailed(node=node, error=error))
    return False


def _following(graph: Graph[Any], node: str, result: Next | Pause) -> str | None:
    if isinstance(result, Pause):
        return None
    following = graph.edges.get((node, result.label))
    if following is None:
        raise NoEdge(f"node {node!r} has no edge {result.label!r}")
    return following


def _lineage_scope(key: TurnKey) -> str:
    return ledger_conversation_id(key.principal, key.conversation_id)


# The turn belongs to another writer, or the answer named no open pause. These pass up and close
# nothing.
_NOT_THE_TURNS = (SegmentLost, CursorStale, PauseNotOpen)


async def _write_boundary(
    store: TurnStore,
    cursor: Cursor,
    *,
    segment_id: str,
    node: str,
    node_input: Any,
    result: Next | Pause,
    following: str | None,
    interrupt_id: str,
    ctx: NodeCtx[Any],
    lineage: SegmentLineage | None,
    paused: Callable[[Cursor], None],
) -> Cursor:
    """The write that records `node`'s `result`. A pause also records the Stop the turn's
    `StopScope` took, which ends that Stop.
    """
    if isinstance(result, Pause):
        ctx.transcript.append(
            entries.pause(
                kind=result.kind,
                interrupt_id=interrupt_id,
                round=cursor.round + 1,
                payload=result.payload,
                message=result.message,
            )
        )
        return await store.pause(
            cursor,
            segment_id=segment_id,
            node=node,
            node_input=node_input,
            kind=result.kind,
            interrupt_id=interrupt_id,
            payload=result.payload,
            state=ctx.state,
            records=ctx.transcript.take(),
            stop_taken_id=ctx.stop.taken,
            lineage=lineage,
            committed=paused,
        )
    if following == END:
        return await store.finish(
            cursor,
            segment_id=segment_id,
            status=TurnStatus.DONE,
            state=ctx.state,
            records=ctx.transcript.take(),
        )
    assert following is not None
    return await store.advance(
        cursor,
        segment_id=segment_id,
        node=following,
        node_input=result.output,
        state=ctx.state,
        records=ctx.transcript.take(),
        lineage=lineage,
    )


type _Close = Callable[[TurnStatus, str, Exception], Awaitable[Segment]]


class _Stops(Exception):  # noqa: N818 -- carries how the segment ends, not an error kind
    """The turn cannot go on."""

    async def end(
        self, segment: Segment, *, node: str, emit: Callable[[TurnEvent], None], close: _Close
    ) -> Segment:
        raise NotImplementedError


class _Closes(_Stops):
    def __init__(self, status: TurnStatus, error: Exception) -> None:
        super().__init__(str(error))
        self.status = status
        self.error = error

    @override
    async def end(
        self, segment: Segment, *, node: str, emit: Callable[[TurnEvent], None], close: _Close
    ) -> Segment:
        return await close(self.status, node, self.error)


class _Ends(_Stops):
    """The turn as stored must not be closed here. `error`, when given, is reported."""

    def __init__(self, outcome: Outcome, error: Exception | None) -> None:
        super().__init__(outcome.value)
        self.outcome = outcome
        self.error = error

    @override
    async def end(
        self, segment: Segment, *, node: str, emit: Callable[[TurnEvent], None], close: _Close
    ) -> Segment:
        segment.outcome = self.outcome
        if self.error is not None:
            emit(TurnFailed(node=node, error=self.error))
        return segment


async def _enter[E](
    store: TurnStore,
    segment: Segment,
    transcript: Transcript,
    *,
    key: TurnKey,
    graph: Graph[E],
    segment_id: str,
    answer: Answer | None,
) -> tuple[Node[E], dict[str, Any] | None]:
    """The node at the cursor and the answer it owes its `resume`, if any. Whether the graph can run
    the node is checked before `answer` is accepted, so a turn that expires stores no answer.

    Raises `PauseNotOpen` when `answer` names a pause the turn does not have open, `_Closes` when
    the turn must close, and `_Ends` when accepting the answer failed and the stored turn must not
    be closed.
    """
    cursor = segment.cursor
    node = cursor.node
    if answer is not None:
        require_open_pause(cursor, interrupt_id=answer.interrupt_id, round=answer.round)
    resuming = answer is not None or cursor.owed is not None
    target = graph.nodes.get(node)
    if target is None or (resuming and target.resume is None):
        expired = TurnExpired(
            f"the running graph cannot {'resume' if resuming else 'run'} {node!r}"
        )
        logger.warning("turn %s expired: %s", key, expired)
        raise _Closes(TurnStatus.ABANDONED, expired)

    owed: dict[str, Any] | None = None
    if answer is not None:
        transcript.append(
            entries.answer(interrupt_id=answer.interrupt_id, round=answer.round, value=answer.value)
        )
        try:
            segment.cursor = await _step(
                store.record_answer(
                    cursor,
                    segment_id=segment_id,
                    interrupt_id=answer.interrupt_id,
                    round=answer.round,
                    answer=answer.value,
                    request=answer.request,
                    records=transcript.take(),
                )
            )
        except _NOT_THE_TURNS:
            raise
        except Exception as exc:
            _settle_answer(
                await _answer_read_back(
                    store, cursor, key=key, segment_id=segment_id, answer=answer, error=exc
                ),
                segment,
                error=exc,
            )
        owed = answer.value
    elif cursor.owed is not None:
        owed = await _step(
            store.answer(cursor, interrupt_id=cursor.owed.interrupt_id, round=cursor.owed.round)
        )
        if owed is None:
            missing = RuntimeError(
                f"turn {cursor.turn_index} owes {node!r} the answer to "
                f"{cursor.owed.interrupt_id!r} round {cursor.owed.round}, which is not stored"
            )
            logger.error("turn %s: %s", key, missing)
            raise _Closes(TurnStatus.FAILED, missing)
    return target, owed


async def _answer_read_back(
    store: TurnStore,
    before: Cursor,
    *,
    key: TurnKey,
    segment_id: str,
    answer: Answer,
    error: Exception,
) -> tuple[_Landed, Cursor | None]:
    """The read back after accepting `answer` raised `error`. An answer JSON cannot encode never
    committed and is not read back.
    """
    if isinstance(error, WriteNotEncoded):
        logger.error("turn %s: accepting the answer failed", key, exc_info=error)
        return _Landed.NOT_COMMITTED, None
    owed = OwedAnswer(interrupt_id=answer.interrupt_id, round=answer.round)

    def holds(stored: Cursor) -> bool:
        return (
            stored.version == before.version + 1
            and stored.written_by == segment_id
            and stored.status is TurnStatus.RUNNING
            and stored.owed == owed
        )

    return await _read_back(
        store, before, key=key, what="accepting the answer", error=error, holds=holds
    )


def _settle_answer(
    read_back: tuple[_Landed, Cursor | None], segment: Segment, *, error: Exception
) -> None:
    """Return for an accepted answer, or raise how the segment ends. A turn another write closed
    reports nothing, since no node failed.
    """
    landed, stored = read_back
    if stored is not None:
        segment.cursor = stored
    match landed:
        case _Landed.COMMITTED:
            return
        case _Landed.NOT_COMMITTED:
            raise _Closes(TurnStatus.FAILED, error) from error
        case _Landed.CLOSED:
            assert stored is not None
            raise _Ends(Outcome(stored.status.value), None)
    raise _Ends(Outcome.UNCLOSED, error)


async def _step[T](step: Awaitable[T]) -> T:
    """Await one step of `drive`, then raise any cancellation the task was sent. A step that caught
    the cut and went on therefore neither writes, closes nor moves the turn on.
    """
    try:
        result = await step
    except Exception as exc:
        _raise_pending_cut(exc)
        raise
    _raise_pending_cut(None)
    return result


def _raise_pending_cut(error: Exception | None) -> None:
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError from error


async def drive[E](
    store: TurnStore,
    segment: Segment,
    *,
    key: TurnKey,
    graph: Graph[E],
    segment_id: str,
    emit: Callable[[E | TurnEvent], None],
    stop: StopScope,
    answer: Answer | None = None,
) -> Segment:
    """Run the turn from `segment.cursor` until it pauses or ends. Claim the lease before reading
    the cursor, since no node runs on a cursor another write has moved.

    A Stop the `StopScope` took must be recorded by a pause of the node that took it, or of the node
    one of its stop edges leads to. A turn that goes another way closes `cancelled` in place of that
    node's write.

    Raises `ValueError` for a paused cursor with no `answer`, `PauseNotOpen`, `SegmentLost`, and
    `CursorStale` when another writer moved the cursor or closed the turn.
    """
    cursor = segment.cursor
    if cursor.status in CLOSED:
        raise CursorStale(f"turn {cursor.turn_index} is {cursor.status.value}")
    if cursor.status is TurnStatus.PAUSED and answer is None:
        raise ValueError(f"turn {cursor.turn_index} is paused and needs an answer")
    cursor, stored = await _step(store.load(cursor))
    segment.cursor = cursor
    transcript = Transcript(stored)
    node, node_input = cursor.node, cursor.node_input

    async def close(status: TurnStatus, node: str, error: Exception) -> Segment:
        return await _close_on_error(
            store,
            segment,
            key=key,
            segment_id=segment_id,
            status=status,
            node=node,
            error=error,
            emit=emit,
        )

    try:
        target, owed = await _enter(
            store, segment, transcript, key=key, graph=graph, segment_id=segment_id, answer=answer
        )
    except _Stops as stopping:
        return await stopping.end(segment, node=node, emit=emit, close=close)
    cursor = segment.cursor
    # Made before any await, so that the segment's kept frames stop being exempt from the provenance
    # store's bound however the segment ends, also on a cut during the restore.
    lineage = store.start_segment(lineage_scope=_lineage_scope(key))
    try:
        await _step(store.restore_frame_lineage(cursor, lineage))
        while True:
            # The node works on a copy, so that the cursor keeps the state as stored until a write.
            ctx = NodeCtx[E](
                key=key,
                inputs=cursor.inputs,
                state=copy.deepcopy(cursor.state),
                transcript=transcript,
                emit=emit,
                stop=stop,
            )
            taken_before = stop.taken
            try:
                if owed is not None and target.resume is not None:
                    result = await _step(target.resume(ctx, node_input, owed))
                else:
                    result = await _step(target.run(ctx, node_input))
                following = _following(graph, node, result)
            except Exception as exc:
                logger.exception("turn %s: node %s failed", key, node)
                return await close(TurnStatus.FAILED, node, exc)
            owed = None
            if (
                stop.taken is not None
                and not isinstance(result, Pause)
                and (
                    stop.taken == taken_before
                    or following == END
                    or result.label not in target.stop_edges
                )
            ):
                # The Stop must be recorded by a pause of the node that took it or of the node one
                # of its stop edges leads to.
                return await _close_on_taken_stop(store, segment, key=key, segment_id=segment_id)

            interrupt_id = wire_id("int")
            segment.writing = _Writing(
                reports=Paused(
                    kind=result.kind,
                    interrupt_id=interrupt_id,
                    round=cursor.round + 1,
                    payload=result.payload,
                    message=result.message,
                    state=pause_state(ctx.state),
                )
                if isinstance(result, Pause)
                else NodeDone(node=node, label=result.label, output=result.output),
                version=cursor.version,
                following=following,
                segment_id=segment_id,
                owed=_Owed(ctx, node),
            )
            # A cut that lands from the write on is settled on the turn as stored.
            try:
                cursor = segment.cursor = await _step(
                    _commit_boundary(
                        store,
                        cursor,
                        segment_id=segment_id,
                        node=node,
                        node_input=node_input,
                        result=result,
                        following=following,
                        interrupt_id=interrupt_id,
                        ctx=ctx,
                        segment=segment,
                        lineage=lineage,
                    )
                )
            except _NOT_THE_TURNS:
                raise
            except Exception as exc:
                if not await _after_failed_write(
                    store,
                    segment,
                    key=key,
                    segment_id=segment_id,
                    node=node,
                    error=exc,
                    emit=emit,
                ):
                    return segment
                cursor = segment.cursor

            writing = segment.writing
            assert writing is not None
            if isinstance(writing.reports, Paused):
                segment.outcome = Outcome.PAUSED
                emit(writing.reports)
                segment.writing = None
                return segment
            emit(writing.reports)
            segment.writing = None
            if following == END:
                segment.outcome = Outcome.DONE
                return segment
            assert following is not None
            # The next node takes its input as stored, as a rerun reads it back.
            node, node_input, target = following, cursor.node_input, graph.nodes[following]

    finally:
        store.end_segment(lineage)


async def stop_turn(store: TurnStore, cursor: Cursor, *, segment_id: str) -> Cursor:
    """Close an open turn no segment runs as `cancelled`, without running its node. `segment_id` is
    the lease the caller claimed. An answer to its dropped pause is refused.

    Raises:
        SegmentLost: `segment_id` is not the conversation's lease.
        CursorStale: another writer moved the cursor, or closed the turn.
    """
    return await store.finish(cursor, segment_id=segment_id, status=TurnStatus.CANCELLED)


async def stop_turn_on(
    conn: AsyncConnection, cursor: Cursor, *, segment_id: str, now: datetime
) -> Cursor:
    """`stop_turn` in the caller's transaction, so that the record of the turn commits only with the
    cursor closed.
    """
    return await finish_on(
        conn, cursor, segment_id=segment_id, status=TurnStatus.CANCELLED, now=now
    )


async def reject(store: TurnStore, cursor: Cursor, *, segment_id: str, answer: Answer) -> Cursor:
    """Close the paused turn `done` on the user's reject, without running its node.

    Raises:
        PauseNotOpen: `answer` names a pause the turn does not have open.
        SegmentLost: `segment_id` is not the conversation's lease.
        CursorStale: another writer moved the cursor, or closed the turn.
    """
    require_open_pause(cursor, interrupt_id=answer.interrupt_id, round=answer.round)
    return await store.finish(
        cursor,
        segment_id=segment_id,
        status=TurnStatus.DONE,
        records=[
            entries.answer(interrupt_id=answer.interrupt_id, round=answer.round, value=answer.value)
        ],
    )


def _abandoned(cursor: Cursor) -> dict[str, Any]:
    left = TurnAbandoned(
        f"turn {cursor.turn_index} was left {cursor.status.value} at {cursor.node!r} "
        "when the next turn opened"
    )
    return failure(cursor.node, left)


async def abandon_on(conn: AsyncConnection, cursor: Cursor, *, segment_id: str) -> Cursor:
    """Close the open turn `abandoned` without running its node, in the transaction that begins the
    conversation's next turn.

    Raises:
        SegmentLost: `segment_id` is not the conversation's lease.
        CursorStale: another writer moved the cursor, or closed the turn.
    """
    return await finish_on(
        conn,
        cursor,
        segment_id=segment_id,
        status=TurnStatus.ABANDONED,
        # Read only by a close `cancelled`.
        now=datetime.now(UTC),
        error=_abandoned(cursor),
    )


async def _next_beat(seconds: float, renew_now: asyncio.Event | None) -> None:
    """Wait `seconds`, or until `renew_now` is set, which it clears."""
    if renew_now is None:
        await asyncio.sleep(seconds)
        return
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(renew_now.wait(), seconds)
    renew_now.clear()


async def _settle(
    store: TurnStore,
    segment: Segment,
    *,
    key: TurnKey,
    cut_by: Outcome,
    segment_id: str,
    emit: Callable[[TurnEvent], None],
) -> None:
    """Set `segment`'s cursor and outcome after a Stop or a lost lease cut its node off. A boundary
    write may have committed, so the turn is read back first.

    A Stop closes any open turn `cancelled`, a pause the segment wrote included. After a lost lease,
    a turn still running is left to the instance that has the lease. A committed boundary the cut
    kept `drive` from reporting is reported here.

    Owed work that had not started runs in a separate task, so that a Stop's close does not wait. A
    write that a later segment moved past is not found committed, so its owed work is dropped.
    """
    try:
        stored = await store.settled_turn(segment.cursor.id)
    except Exception:
        # The write's acknowledgement still tells the turn as written.
        if segment.writing is None or not segment.writing.committed(segment.cursor):
            raise
        logger.exception(
            "turn %s: reading the turn back after the cut failed; settling on the cursor "
            "the write acknowledged",
            key,
        )
        stored = segment.cursor
    writing, segment.writing = segment.writing, None
    reported = writing.reports if writing is not None and writing.committed(stored) else None
    if isinstance(reported, Paused):
        # The pause committed, whatever cut came after it.
        segment.note_pause(stored)
    # A Stop closes a pause it cut, so the pause's owed work (early mints) would be for a question
    # no one can answer.
    if reported is not None and not (isinstance(reported, Paused) and cut_by is Outcome.CANCELLED):
        assert writing is not None
        _start_owed(writing.owed, key)
    if isinstance(reported, NodeDone):
        emit(reported)
    if stored.status in CLOSED:
        segment.cursor, segment.outcome = stored, Outcome(stored.status.value)
        return
    if cut_by is Outcome.LOST and stored.status is TurnStatus.PAUSED:
        segment.cursor, segment.outcome = stored, Outcome.PAUSED
        if isinstance(reported, Paused):
            emit(reported)
        return
    segment.cursor, segment.outcome = stored, cut_by
    if cut_by is not Outcome.CANCELLED:
        return
    try:
        segment.cursor = await store.finish(
            stored, segment_id=segment_id, status=TurnStatus.CANCELLED
        )
    except _NOT_THE_TURNS:
        raise
    except Exception as exc:
        landed, closed = await _read_back(
            store,
            stored,
            key=key,
            what="closing the stopped turn",
            error=exc,
            reraising=True,
            holds=_closes(stored, segment_id=segment_id, status=TurnStatus.CANCELLED),
        )
        if closed is None or closed.status not in CLOSED:
            raise
        # `_read_back` left the traceback to a caller that raises again.
        logger.log(
            logging.WARNING if landed is _Landed.COMMITTED else logging.ERROR,
            "turn %s: closing the stopped turn failed; the turn is %s",
            key,
            landed.value,
            exc_info=exc,
        )
        segment.cursor, segment.outcome = closed, Outcome(closed.status.value)


async def run_segment[E](
    store: TurnStore,
    lease: StudioStore,
    cursor: Cursor,
    *,
    principal: str,
    conversation_id: str,
    segment_id: str,
    graph: Graph[E],
    emit: Callable[[E | TurnEvent], None],
    answer: Answer | None = None,
    heartbeat_seconds: float = HEARTBEAT_INTERVAL_S,
    renew_now: asyncio.Event | None = None,
    paused: Callable[[Cursor], None] | None = None,
) -> Segment:
    """`drive` the turn under the lease `segment_id`, renewing it. Read `cursor` after claiming the
    lease. `paused` hears each pause the segment commits, once, and must not await.

    A Stop met while a `StopScope` is armed ends only that scope's work. Any other Stop cancels the
    node and closes the turn `cancelled`. A lease lost or not renewed by its deadline ends the
    segment `lost`, without writing the cursor. The scope is marked only on a Stop, since after a
    lost lease or a client that left the work is kept for a later segment.

    Raises what `drive` raises, except `SegmentLost`.
    """
    segment = Segment(cursor=cursor, paused=paused)
    stop = StopScope()
    key = TurnKey(principal, conversation_id, cursor.turn_index)
    task = asyncio.create_task(
        drive(
            store,
            segment,
            key=key,
            graph=graph,
            segment_id=segment_id,
            emit=emit,
            stop=stop,
            answer=answer,
        )
    )
    # Why the heartbeat cancelled the node, when it did.
    ended: list[Outcome] = []

    def end(outcome: Outcome) -> None:
        if outcome is Outcome.CANCELLED:
            stop.mark_turn_stopped()
        if task.cancel():
            ended.append(outcome)

    async def heartbeat() -> None:
        while True:
            await _next_beat(heartbeat_seconds, renew_now)
            try:
                renewal = await lease.renew(principal, conversation_id, segment_id)
            except Exception:
                logger.exception("turn %s: lease renewal failed", key)
                if lease.now() < lease.lease_deadline(principal, conversation_id):
                    continue
                end(Outcome.LOST)
                return
            if not renewal.held:
                end(Outcome.LOST)
                return
            if renewal.stop_id is None or renewal.stop_id == stop.taken:
                continue
            if stop.take(renewal.stop_id):
                continue
            if task.done():
                # The turn's last write landed before this renewal read the Stop, so the segment's
                # closing write acts on it.
                return
            end(Outcome.CANCELLED)
            return

    beat = asyncio.create_task(heartbeat())
    try:
        return await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if not ended or (current is not None and current.cancelling()):
            raise
        segment.outcome = Outcome.LOST
        try:
            await _settle(
                store, segment, key=key, cut_by=ended[0], segment_id=segment_id, emit=emit
            )
        except SegmentLost:
            segment.outcome = Outcome.LOST
        except Exception:
            # A lease lost to failing renewals usually means the database is unreachable, so the
            # read can fail too. The segment is lost.
            if ended[0] is not Outcome.LOST:
                raise
            logger.exception("turn %s: reading the turn after losing the lease failed", key)
        return segment
    except SegmentLost:
        segment.outcome = Outcome.LOST
        return segment
    finally:
        beat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await beat
