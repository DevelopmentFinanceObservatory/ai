"""A Studio stream's owner: one per claimed segment, a task no request cancels.

Only the owner changes the conversation. The one exception is `remove_cards`, whose result the model
reads in the same call, so it writes the canvas through `StudioStore.change_canvas`.

The ending frame goes out after the owner's one closing write, so a client never reads a pause or
`done` the store does not have. A copy whose write did not commit is forgotten, so the next request
reads the row.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine, Hashable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Protocol

from common.mcp.refusal import RetryMode
from common.telemetry.tracing import (
    EventLevel,
    end_turn_segment,
    flush_telemetry,
    start_turn_segment,
    use_turn_segment,
)
from pydantic import BaseModel

from harness.cards.plan_card.sentences import failure_sentence
from harness.studio.stream.relay import Channel, StudioStream
from harness.studio.translate.fatal import STREAM_RETRY_AFTER_S
from harness.studio.translate.recording import SEGMENT_LOST_DETAIL
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.standing import SegmentClose
from harness.turn.loop import Outcome, pending_owed_work
from harness.turn.segment import DatabaseUnavailable, SegmentLost
from harness.wire.base import ErrorCode, ToolError
from harness.wire.frames import (
    TURN_INDEX_HEADER,
    ActivityStep,
    Done,
    ElicitationRequest,
    ErrorFrame,
    PlanProposed,
    StepStatus,
)

logger = logging.getLogger(__name__)

# Inside Cloud Run's 10 s between SIGTERM and SIGKILL. A closing write is bounded at 5 s up to its
# COMMIT, but a slow COMMIT can outlast this wait. SIGKILL then cuts the owner, and the lease lapses
# by its TTL.
SHUTDOWN_WAIT_S = 7.0


class Finish(StrEnum):
    """How a segment's work ended: the turn loop's outcome
    (`harness.turn.loop.Outcome`), or `left` when the owner cancelled the
    work because the client had left."""

    PAUSED = Outcome.PAUSED.value
    DONE = Outcome.DONE.value
    FAILED = Outcome.FAILED.value
    CANCELLED = Outcome.CANCELLED.value
    UNCLOSED = Outcome.UNCLOSED.value
    LOST = Outcome.LOST.value
    ABANDONED = Outcome.ABANDONED.value
    LEFT = "left"


class Status(StrEnum):
    """How a stream ended, as its segment's span states it: the turn
    `paused`, was `done`, `failed` on a node's error, was `cancelled` by a
    Stop, or failed with its close unwritten (`unclosed`); the client
    `left`; the lease was `lost`; or the closing write did not commit, so a
    pause or `done` went `unsaved`."""

    DONE = "done"
    PAUSED = "paused"
    FAILED = "failed"
    UNCLOSED = "unclosed"
    CANCELLED = "cancelled"
    LEFT = "left"
    LOST = "lost"
    UNSAVED = "unsaved"


_LEVELS: Final[dict[Status, EventLevel]] = {
    Status.DONE: "DEFAULT",
    Status.PAUSED: "DEFAULT",
    Status.FAILED: "ERROR",
    Status.UNCLOSED: "ERROR",
    Status.UNSAVED: "ERROR",
    Status.CANCELLED: "WARNING",
    Status.LEFT: "WARNING",
    Status.LOST: "WARNING",
}

# Every `error` frame is stream-fatal.
type EndingFrame = PlanProposed | ElicitationRequest | Done | ErrorFrame
_ENDING_FRAMES: Final = (PlanProposed, ElicitationRequest, Done, ErrorFrame)

_FINISH_FRAMES: Final[dict[Finish, tuple[type[BaseModel], ...]]] = {
    Finish.PAUSED: (PlanProposed, ElicitationRequest),
    Finish.DONE: (Done,),
    Finish.FAILED: (ErrorFrame,),
    Finish.UNCLOSED: (ErrorFrame,),
}


@dataclass(frozen=True)
class WorkEnd:
    finish: Finish
    frame: EndingFrame | None = None


@dataclass(frozen=True)
class Ending:
    """`frame` is `None` for a client that left, and has `seq` 0 when `ending` built it, for the
    owner to number.
    """

    frame: EndingFrame | None
    status: Status
    saved: bool


def _cancelled_frame() -> ErrorFrame:
    return ErrorFrame(
        event="error",
        seq=0,
        error=ToolError(
            error=ErrorCode.CANCELLED,
            retry=RetryMode.DO_NOT_RETRY,
            detail=failure_sentence(ErrorCode.CANCELLED, RetryMode.DO_NOT_RETRY),
        ),
    )


def _transient_frame() -> ErrorFrame:
    """For a stream whose turn is left as stored. The client retries after a delay."""
    return ErrorFrame(
        event="error",
        seq=0,
        error=ToolError(
            error=ErrorCode.TRANSIENT_UNAVAILABLE,
            retry=RetryMode.RETRY_AFTER_DELAY,
            detail=SEGMENT_LOST_DETAIL,
            retry_after_seconds=STREAM_RETRY_AFTER_S,
        ),
    )


class _Frame(StrEnum):
    """Which frame an ending sends: the work's own, a new `cancelled` or
    transient one, or none."""

    HELD = "held"
    CANCELLED = "cancelled"
    TRANSIENT = "transient"
    NONE = "none"


def _row(
    saved: tuple[_Frame, Status],
    stopped: tuple[_Frame, Status],
    lost: tuple[_Frame, Status],
    failed: tuple[_Frame, Status],
) -> dict[SegmentClose, tuple[_Frame, Status]]:
    return {
        SegmentClose.SAVED: saved,
        SegmentClose.STOPPED: stopped,
        SegmentClose.LOST: lost,
        SegmentClose.FAILED: failed,
    }


# By the work's finish and the closing write's result.
_ENDINGS: Final[dict[tuple[Finish, SegmentClose], tuple[_Frame, Status]]] = {
    (finish, close): cell
    for finish, row in {
        Finish.PAUSED: _row(
            (_Frame.HELD, Status.PAUSED),
            (_Frame.CANCELLED, Status.CANCELLED),
            (_Frame.TRANSIENT, Status.LOST),
            (_Frame.TRANSIENT, Status.UNSAVED),
        ),
        Finish.DONE: _row(
            (_Frame.HELD, Status.DONE),
            (_Frame.HELD, Status.DONE),
            (_Frame.TRANSIENT, Status.LOST),
            (_Frame.TRANSIENT, Status.UNSAVED),
        ),
        Finish.FAILED: _row(
            (_Frame.HELD, Status.FAILED),
            (_Frame.HELD, Status.FAILED),
            (_Frame.HELD, Status.FAILED),
            (_Frame.HELD, Status.FAILED),
        ),
        Finish.CANCELLED: _row(
            (_Frame.CANCELLED, Status.CANCELLED),
            (_Frame.CANCELLED, Status.CANCELLED),
            (_Frame.CANCELLED, Status.CANCELLED),
            (_Frame.CANCELLED, Status.CANCELLED),
        ),
        Finish.UNCLOSED: _row(
            (_Frame.HELD, Status.UNCLOSED),
            (_Frame.CANCELLED, Status.CANCELLED),
            (_Frame.TRANSIENT, Status.LOST),
            (_Frame.HELD, Status.UNCLOSED),
        ),
        Finish.LEFT: _row(
            (_Frame.NONE, Status.LEFT),
            (_Frame.NONE, Status.CANCELLED),
            (_Frame.NONE, Status.LOST),
            (_Frame.NONE, Status.LEFT),
        ),
    }.items()
    for close, cell in row.items()
}


def ending(work: WorkEnd, close: SegmentClose | None) -> Ending:
    """How a stream ends, from how its work ended and its closing write's result, `None` only for
    `lost` or `abandoned` work.

    A `stopped` close reads as `saved` for work that ended `done` or `failed`, since a closed turn
    voids its Stop. A `cancelled` frame goes out whether or not the close committed, since the next
    claimant then closes the turn.
    """
    if work.finish in (Finish.LOST, Finish.ABANDONED):
        return Ending(_transient_frame(), Status.LOST, saved=False)
    if close is None:
        raise ValueError(f"work that ended {work.finish} makes a closing write")
    frame, status = _ENDINGS[work.finish, close]
    built = {
        _Frame.HELD: work.frame,
        _Frame.CANCELLED: _cancelled_frame(),
        _Frame.TRANSIENT: _transient_frame(),
        _Frame.NONE: None,
    }[frame]
    return Ending(built, status, saved=close in (SegmentClose.SAVED, SegmentClose.STOPPED))


class Emit[E](Protocol):
    """An event with a `key` replaces a waiting one with the same key, so a stream that falls behind
    translates only the latest.
    """

    def __call__(self, event: E, /, *, key: Hashable | None = None) -> None: ...


class Work[E, R](Protocol):
    """A segment's work. `drive` runs in a separate task and writes no conversation state beyond a
    card write whose result its model reads. The owner's task runs the rest, and calls `end` only
    once every emitted event is translated.
    """

    def begin(self) -> None:
        """Runs before the drive."""
        ...

    async def drive(self, emit: Emit[E]) -> R:
        """Cancelling its task stops the segment with the turn's `StopScope` unmarked."""
        ...

    async def frames(self, event: E) -> list[BaseModel]:
        """The numbered frames of `event`, with the state it changes written."""
        ...

    async def end(self, result: R) -> tuple[Outcome, list[BaseModel]]:
        """How the segment ended, and the frames that close it. A turn that pauses, ends or fails
        must have sent its ending frame, here or earlier.
        """
        ...

    def owed(self) -> list[BaseModel]:
        """The frames the work still owes, taken once and sent before the ending frame."""
        ...

    def fatal(self, error: BaseException) -> ErrorFrame:
        """The stream-fatal frame for work that raised `error` or sent no ending frame. It records
        the turn failed.
        """
        ...

    def close(self) -> None:
        """Called however the work ended."""
        ...


class SegmentStore(Protocol):
    async def close_segment(
        self, principal: str, conversation_id: str, segment_id: str
    ) -> SegmentClose: ...

    def evict(self, principal: str, conversation_id: str) -> None: ...


class _OpenLines:
    """The Activity lines a stream opened and has not closed. Studio shows a line as pending until a
    frame on its `step_id` has a `duration_ms`, and a stream that ends on an error sends none, so
    the owner closes them.
    """

    def __init__(self) -> None:
        self._open: dict[str, tuple[ActivityStep, float]] = {}

    def __len__(self) -> int:
        return len(self._open)

    def observe(self, frame: BaseModel) -> None:
        if not isinstance(frame, ActivityStep):
            return
        if frame.duration_ms is None and frame.status in (StepStatus.RUNNING, StepStatus.PENDING):
            self._open.setdefault(frame.step_id, (frame, time.monotonic()))
        else:
            self._open.pop(frame.step_id, None)

    def close(self, *, detail: str, seq: Iterator[int]) -> list[ActivityStep]:
        now = time.monotonic()
        return [
            ActivityStep(
                event="activity.step",
                seq=next(seq),
                step_id=step_id,
                label=opened.label,
                status=StepStatus.FAILED,
                tool=opened.tool,
                detail=detail,
                duration_ms=int((now - started) * 1000),
            )
            for step_id, (opened, started) in self._open.items()
        ]


class Events[E]:
    """The one queue from a drive to its owner, in order, by key."""

    def __init__(self) -> None:
        self._waiting: OrderedDict[Hashable, E] = OrderedDict()
        self._arrived = asyncio.Event()

    def __bool__(self) -> bool:
        return bool(self._waiting)

    def put(self, event: E, /, *, key: Hashable | None = None) -> None:
        # A waiting event under `key` is replaced in its place.
        self._waiting[object() if key is None else key] = event
        self._arrived.set()

    def take(self) -> E:
        """The queue must not be empty."""
        return self._waiting.popitem(last=False)[1]

    def arrived(self) -> Coroutine[Any, Any, bool]:
        """Wait for an event after the last `take` that emptied the queue."""
        if not self._waiting:
            self._arrived.clear()
        return self._arrived.wait()


class LockHold:
    """One request's hold on its conversation's lock. `release` acts once, so a request that let go
    never releases the lock another took since.
    """

    def __init__(self, lock: asyncio.Lock) -> None:
        self.lock = lock
        self.held = True

    def release(self) -> None:
        if self.held:
            self.held = False
            self.lock.release()


class _Gone:
    """The client left while the drive runs."""


class _Ended:
    """The drive ended and every event it emitted is taken."""


_GONE: Final = _Gone()
_ENDED: Final = _Ended()


class _Owner[E, R]:
    def __init__(
        self,
        work: Work[E, R],
        *,
        store: SegmentStore,
        conversation: ConversationState,
        principal: str,
        conversation_id: str,
        segment_id: str,
        channel: Channel,
        gone: asyncio.Event,
    ) -> None:
        self._work = work
        self._store = store
        self._conversation = conversation
        self._principal = principal
        self._conversation_id = conversation_id
        self._segment_id = segment_id
        self._channel = channel
        self._gone = gone
        self._events: Events[E] = Events()
        self._task: asyncio.Task[R] | None = None
        self._held: EndingFrame | None = None
        # Whether the number the work gave the held frame is still unsent.
        self._held_last = False
        self._lines = _OpenLines()
        self._first_seq = conversation.seq

    async def run(self) -> Ending:
        try:
            finish = await self._work_to_end()
            await self._settle()
            close = await self._close(finish)
            return ending(WorkEnd(finish, self._held), close)
        except Exception:
            # A fault in the owner leaves no frame to trust and the closing write's outcome unknown.
            logger.exception(
                "studio stream: the owner of conversation %s segment %s failed",
                self._conversation_id,
                self._segment_id,
            )
            if self._task is not None and not self._task.done():
                await self._stop(self._task)
            # The transient frame goes out in every case, so a failure here is only logged.
            try:
                await self._settle()
            except Exception:
                logger.exception(
                    "studio stream: conversation %s segment %s's owed frames could not be sent",
                    self._conversation_id,
                    self._segment_id,
                )
            self._first_seq = self._conversation.seq
            return Ending(_transient_frame(), Status.UNCLOSED, saved=False)
        finally:
            self._work.close()

    async def _settle(self) -> None:
        """Send the frames the work still owes, however it ended. A lost segment sends them too,
        since the removal they report is process state the instance that took the lease cannot
        report.
        """
        await self._take(self._work.owed())

    async def _work_to_end(self) -> Finish:
        """Translate the drive's events until it ends, the client leaves, or the lease is found
        lost. Those emitted before a client left are still translated, so the closing write
        stores the state they leave. A lost lease drops them, since no write of this segment's
        can land.
        """
        try:
            self._work.begin()
        except Exception as error:
            return self._failed(error)
        self._task = task = asyncio.create_task(self._work.drive(self._events.put))
        cut: Finish | None = None
        try:
            while cut is None:
                event = await self._next()
                if isinstance(event, _Ended):
                    return await self._ended(task)
                if isinstance(event, _Gone):
                    cut = Finish.LEFT
                else:
                    await self._take(await self._work.frames(event))
            await self._stop(task)
            await self._translate_left()
            return cut if task.cancelled() else await self._ended(task)
        except (SegmentLost, DatabaseUnavailable) as lost:
            # A card write another instance's takeover fenced out, or one that could not reach the
            # database in time.
            logger.warning(
                "studio stream: a card write ended conversation %s segment %s (trace_id=%s): %s",
                self._conversation_id,
                self._segment_id,
                self._conversation.trace_id,
                lost,
            )
            await self._stop(task)
            return Finish.LOST
        except Exception as error:
            await self._stop(task)
            return self._failed(error)

    @staticmethod
    async def _stop(task: asyncio.Task[Any]) -> None:
        task.cancel()
        await asyncio.wait({task})

    async def _next(self) -> E | _Gone | _Ended:
        """The one place the owner reads the client-gone flag."""
        assert self._task is not None
        while True:
            if self._gone.is_set() and not self._task.done():
                return _GONE
            if self._events:
                return self._events.take()
            if self._task.done():
                return _ENDED
            arrived = asyncio.ensure_future(self._events.arrived())
            left = asyncio.ensure_future(self._gone.wait())
            try:
                await asyncio.wait({arrived, left, self._task}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                arrived.cancel()
                left.cancel()

    async def _translate_left(self) -> None:
        """Translate, unsaved, the events emitted before the owner stopped the drive."""
        while self._events:
            await self._take(await self._work.frames(self._events.take()))

    async def _take(self, frames: list[BaseModel]) -> None:
        """Hold the work's ending frame and put every other frame on the channel."""
        for frame in frames:
            if isinstance(frame, _ENDING_FRAMES):
                if self._held is None:
                    self._held = frame
                    self._held_last = True
                else:
                    logger.error(
                        "studio stream: conversation %s segment %s sent a second ending frame "
                        "(%s); it is dropped",
                        self._conversation_id,
                        self._segment_id,
                        frame.event,
                    )
                continue
            self._lines.observe(frame)
            self._channel.put_nowait(frame)
            self._held_last = False

    async def _ended(self, task: asyncio.Task[R]) -> Finish:
        """A drive that raised, or work without the ending frame its outcome needs, ends `unclosed`
        on the fatal frame.
        """
        if task.cancelled():
            return self._failed(asyncio.CancelledError())
        outcome, frames = await self._work.end(task.result())
        await self._take(frames)
        finish = Finish(outcome.value)
        needed = _FINISH_FRAMES.get(finish)
        if needed is None or isinstance(self._held, needed):
            return finish
        return self._failed(RuntimeError(f"the segment ended {finish} with no ending frame for it"))

    def _failed(self, error: BaseException) -> Finish:
        logger.error(
            "studio stream: conversation %s segment %s's work failed (trace_id=%s)",
            self._conversation_id,
            self._segment_id,
            self._conversation.trace_id,
            exc_info=error,
        )
        self._held = self._work.fatal(error)
        self._held_last = True
        return Finish.UNCLOSED

    async def _close(self, finish: Finish) -> SegmentClose | None:
        """The segment's closing write, or `None` for work whose lease is another's. A client that
        left keeps the pending entries resuming under the segment, for a retry of the same
        answer. The write stores `seq` past every number the closing frames can take.
        """
        conversation = self._conversation
        held = self._held
        self._first_seq = held.seq if held is not None and self._held_last else conversation.seq
        if finish in (Finish.LOST, Finish.ABANDONED):
            return None
        if finish is Finish.CANCELLED:
            try:
                conversation.close_turn(
                    final_text=conversation.turn.final_text, error=ErrorCode.CANCELLED.value
                )
            except Exception:
                # The closing write still runs: it clears the lease and, while the Stop is live,
                # closes the record `cancelled`.
                logger.exception(
                    "studio stream: conversation %s's cancelled close could not be built",
                    self._conversation_id,
                )
        if finish is not Finish.LEFT:
            conversation.drop_resuming(self._segment_id)
        conversation.seq = max(conversation.seq, self._first_seq + len(self._lines) + 1)
        try:
            return await self._store.close_segment(
                self._principal, self._conversation_id, self._segment_id
            )
        except Exception:
            logger.exception(
                "studio stream: conversation %s segment %s's closing write raised",
                self._conversation_id,
                self._segment_id,
            )
            return SegmentClose.FAILED

    def closing_frames(self, end: Ending) -> list[BaseModel]:
        """A `failed` line for every open Activity line before an `error` frame, then the ending
        frame.
        """
        frame = end.frame
        if frame is None:
            return []
        seq = itertools.count(self._first_seq)
        lines: list[BaseModel] = []
        if isinstance(frame, ErrorFrame):
            lines.extend(self._lines.close(detail=frame.error.detail, seq=seq))
        update: dict[str, Any] = {"seq": next(seq)}
        if isinstance(frame, Done):
            update["composition"] = self._conversation.composition
        return [*lines, frame.model_copy(update=update)]


async def own_segment[E, R](
    work: Work[E, R],
    *,
    store: SegmentStore,
    conversation: ConversationState,
    principal: str,
    conversation_id: str,
    segment_id: str,
    channel: Channel,
    gone: asyncio.Event,
    hold: LockHold,
    settle: Callable[[], Awaitable[bool]] | None = None,
) -> None:
    """Own the segment to its end, putting its frames on `channel`. Raises nothing. `settle` runs
    after the channel ends and keeps the request open, and so its CPU, for work the segment
    started. When it returns `True` the spans are exported again.
    """
    owner = _Owner(
        work,
        store=store,
        conversation=conversation,
        principal=principal,
        conversation_id=conversation_id,
        segment_id=segment_id,
        channel=channel,
        gone=gone,
    )
    usage = conversation.turn.usage
    span = start_turn_segment(
        conversation.trace_id,
        session_id=conversation_id,
        user_id=usage.user_id,
        tags=usage.tags,
        trace_metadata=usage.trace_metadata,
    )
    end = Ending(None, Status.UNCLOSED, saved=False)
    frames: list[BaseModel] = []
    try:
        with use_turn_segment(span):
            end = await owner.run()
        frames = owner.closing_frames(end)
        if not end.saved:
            store.evict(principal, conversation_id)
    except Exception:
        logger.exception(
            "studio stream: conversation %s segment %s could not end its stream",
            conversation_id,
            segment_id,
        )
    finally:
        hold.release()
        for frame in frames:
            channel.put_nowait(frame)
        channel.put_nowait(None)
        end_turn_segment(
            span,
            status=end.status.value,
            level=_LEVELS[end.status],
            attributes={
                "dfo.saved": str(end.saved).lower(),
                "dfo.client_gone": str(gone.is_set()).lower(),
            },
        )
        await flush_telemetry()
    if settle is not None:
        try:
            if await settle():
                await flush_telemetry()
        except Exception:
            logger.exception("studio stream: conversation %s's settle failed", conversation_id)


class LiveOwners:
    """Kept so the shutdown can wait for them, since the event loop's teardown would cancel one in
    its closing write.
    """

    def __init__(self) -> None:
        self._running: set[asyncio.Task[None]] = set()

    def start(self, owner: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(owner)
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        return task

    async def wait(self, *, timeout: float = SHUTDOWN_WAIT_S) -> None:
        """Wait for every running owner and the owed work of a committed write, and log those that
        outlast `timeout`.
        """
        # An owner settling a cut starts owed work as it ends, so that is read once the owners are
        # done.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        running: set[asyncio.Task[Any]] = set()
        if self._running:
            _, running = await asyncio.wait(set(self._running), timeout=timeout)
        owed = pending_owed_work()
        if owed:
            _, late = await asyncio.wait(owed, timeout=max(0.0, deadline - loop.time()))
            running |= late
        if running:
            logger.error(
                "studio stream: %d stream owner(s) or owed work still running at shutdown "
                "after %ss",
                len(running),
                timeout,
            )


def open_stream[E, R](
    work: Work[E, R],
    *,
    owners: LiveOwners,
    store: SegmentStore,
    conversation: ConversationState,
    principal: str,
    conversation_id: str,
    segment_id: str,
    hold: LockHold,
    settle: Callable[[], Awaitable[bool]] | None = None,
) -> StudioStream:
    """Start the owner of a claimed segment and return the response that relays it. The caller must
    not let go of the lease or `hold` once this returns.
    """
    channel: Channel = asyncio.Queue()
    gone = asyncio.Event()
    owner = owners.start(
        own_segment(
            work,
            store=store,
            conversation=conversation,
            principal=principal,
            conversation_id=conversation_id,
            segment_id=segment_id,
            channel=channel,
            gone=gone,
            hold=hold,
            settle=settle,
        )
    )
    return StudioStream(
        channel=channel,
        owner=owner,
        gone=gone,
        headers={TURN_INDEX_HEADER: str(conversation.turn_index)},
    )
