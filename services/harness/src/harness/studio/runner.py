"""The Studio runner: `StudioRunner` and the segment, reject and edit work each stream runs."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import (
    suppress,
)
from typing import Any, Literal

from pydantic import BaseModel

from harness.agents.host.events import GraphEvent, SessionTitled, StepProgress
from harness.cards.frames.provenance import ProvenanceStore
from harness.cards.units.place_options import PlaceOptionsReader, places_offered
from harness.pipeline.early_mint import EarlyMints
from harness.pipeline.surface.context import current_conversation_id
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.settings import HistorySettings
from harness.studio.clients.early_load import current_early_loads
from harness.studio.edit.events import (
    CardSwap,
    ChangeRecorded,
    EditClosed,
    EditEvent,
    EditFailed,
    edit_event_frames,
)
from harness.studio.session_title import TitleWork, WriteTitle, start_title
from harness.studio.stream.stream import Emit, LiveOwners
from harness.studio.translate.fatal import closed_on_reply, recorded_fatal, stream_fatal
from harness.studio.translate.recording import (
    RecordingExecutor,
    RecordingSurface,
    current_segment,
)
from harness.studio.translate.translator import (
    EventRecords,
    RecordMarks,
    SegmentEvent,
    Translator,
)
from harness.turn.budget import ModelSwitched, current_turn_budget
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.store import StudioStore
from harness.turn.conversation.store.turn_lines import write_pause_line
from harness.turn.conversation.store.writes import keep_turn_records, set_aside_question
from harness.turn.conversation.withdrawals import IsWithdrawn
from harness.turn.events import Paused, TurnEvent, TurnFailed, pause_state
from harness.turn.executor import Executor
from harness.turn.ledger import StudioRunLedger
from harness.turn.loop import Answer, Graph, Outcome, Segment, run_segment
from harness.turn.segment import HEARTBEAT_INTERVAL_S
from harness.turn.store import Cursor, TurnStore
from harness.wire.frames import ErrorFrame, PlanApproved, PlanProposed

logger = logging.getLogger("harness.studio")


class StudioRunner:
    """Runs the segments of Studio turns on the turn loop.

    `turns` must be on the database `store` keeps conversations in. With no `run_ledger`, `execute`
    admits every run, and with one `/interrupt` admits it in the save that records the approval.
    `model_name` must name the model the graph's factory builds, since a `full` turn takes over only
    a conversation that model wrote.
    """

    def __init__(
        self,
        *,
        create_graph: Callable[[RecordingExecutor, RecordingSurface | None], Graph[GraphEvent]],
        executor: Executor,
        store: StudioStore,
        turns: TurnStore,
        tool_surface: ToolSurface | None = None,
        edit_model: Any | None = None,
        provenance: ProvenanceStore | None = None,
        early_mints: EarlyMints | None = None,
        heartbeat_seconds: float = HEARTBEAT_INTERVAL_S,
        run_ledger: StudioRunLedger | None = None,
        place_options: PlaceOptionsReader | None = None,
        is_withdrawn: IsWithdrawn | None = None,
        history: HistorySettings,
        model_name: str,
        write_title: WriteTitle | None = None,
    ) -> None:
        self.history = history
        self.model_name = model_name
        self.write_title = write_title
        self.edit_model = edit_model
        # `None` offers no change of places.
        self.place_options = place_options
        # `None` skips the check whether data an earlier turn used was withdrawn.
        self.is_withdrawn = is_withdrawn
        # The bare surface, so a card change's reads stay off the Activity feed.
        self.definition_surface = tool_surface
        # Where a change of a card on a sum writes the new sum's lineage.
        self.provenance = provenance
        self.run_ledger = run_ledger
        self.early_mints = early_mints
        self.store = store
        self.turns = turns
        self.heartbeat_seconds = heartbeat_seconds
        self.owners = LiveOwners()
        # It keeps a create's write token on the conversations this runner reads and writes.
        self.recorder = RecordingExecutor(executor, store=self.store)
        self.surface_recorder = (
            RecordingSurface(tool_surface, provenance=provenance)
            if tool_surface is not None
            else None
        )
        self.graph = create_graph(self.recorder, self.surface_recorder)

    async def _heartbeat(
        self,
        principal: str,
        conversation_id: str,
        segment_id: str,
        renew_now: asyncio.Event,
    ) -> Literal[Outcome.CANCELLED, Outcome.LOST]:
        """Renew the lease of a stream that runs no segment of the turn loop, and return why the
        stream must stop. A renewal that raises is retried until the lease's deadline, when this
        instance can no longer be trusted to own it.
        """
        while True:
            with suppress(TimeoutError):
                await asyncio.wait_for(renew_now.wait(), self.heartbeat_seconds)
            renew_now.clear()
            try:
                renewal = await self.store.renew(principal, conversation_id, segment_id)
            except Exception:
                logger.exception(
                    "studio segment heartbeat: conversation %s segment %s renewal failed",
                    conversation_id,
                    segment_id,
                )
                if self.store.now() < self.store.lease_deadline(principal, conversation_id):
                    continue
                return Outcome.LOST
            if not renewal.held:
                return Outcome.LOST
            if renewal.stop_id is not None:
                return Outcome.CANCELLED


# An event, marked with the calls recorded before it.
type _MarkedEvent = tuple[SegmentEvent, RecordMarks]


def event_key(event: SegmentEvent) -> tuple[str, str] | None:
    """A progress report replaces a waiting one of the same step, so a stream that falls behind
    shows where each step is now.
    """
    return ("progress", event.step_id) if isinstance(event, StepProgress) else None


class SegmentWork:
    """One segment of the turn at `cursor`, run under a claimed `segment_id`.

    `answer` is `None` when a retry carries on a running turn. With `replay`, no node runs and the
    pause the cursor has is sent. A taken Stop whose close could not be written ends the work
    `cancelled`, and the owner's closing write closes the turn. Cancelling the drive leaves the
    cursor for the next request to carry on.
    """

    def __init__(
        self,
        runner: StudioRunner,
        *,
        principal: str,
        conversation: ConversationState,
        cursor: Cursor,
        segment_id: str,
        answer: Answer | None = None,
        approving: PlanProposed | None = None,
        restored: Sequence[PlanApproved] = (),
        replay: bool = False,
        hold_removals: bool = False,
    ) -> None:
        self._runner = runner
        self._principal = principal
        self._conversation = conversation
        self._cursor = cursor
        self._segment_id = segment_id
        self._answer = answer
        self._replay = replay
        self._restored = tuple(restored)
        # The route must have made the budget current before it built the work.
        self._budget = current_turn_budget.get()
        self._early_loads = current_early_loads.get()
        self._title: TitleWork | None = None
        self._translator = Translator(
            conversation=conversation,
            recorder=runner.recorder,
            surface_recorder=runner.surface_recorder,
            approving=approving,
            restored=restored,
            places=places_offered(runner.place_options),
            hold_removals=hold_removals,
        )
        # The drive's half of the translation, which reads nothing else.
        self._marks = EventRecords(runner.recorder, runner.surface_recorder)
        self._renew_now = asyncio.Event()
        self._failed = False

    def begin(self) -> None:
        """Drops a conversation an earlier turn left in process for `full` history."""
        self._conversation.renew_now = self._renew_now
        _open_recorders(self._runner)
        self._conversation.turn.carried = None
        keep_turn_records(self._conversation, self._cursor.state)
        for approved in self._restored:
            self._conversation.record_approved(approved)

    async def drive(self, emit: Emit[_MarkedEvent]) -> Segment:
        """Run the segment, emitting each event marked with the calls recorded before it. Nothing
        waits for the session's title.
        """
        runner, marks = self._runner, self._marks

        def recorded(event: GraphEvent | TurnEvent | ModelSwitched) -> None:
            emit(marks.recorded(event), key=event_key(event))

        if self._replay:
            # As the segment that wrote it emitted it, with no node run.
            pause = self._cursor.pause
            assert pause is not None
            recorded(
                Paused(
                    kind=pause.kind,
                    interrupt_id=pause.interrupt_id,
                    round=pause.round,
                    payload=pause.payload,
                    state=pause_state(self._cursor.state),
                )
            )
            return Segment(cursor=self._cursor, outcome=Outcome.PAUSED)
        if self._budget is not None:
            self._budget.listener = recorded
        self._title = start_title(
            runner.write_title, recorded, self._conversation, self._cursor.inputs
        )
        return await run_segment(
            runner.turns,
            runner.store,
            self._cursor,
            principal=self._principal,
            conversation_id=self._conversation.conversation_id,
            segment_id=self._segment_id,
            graph=runner.graph,
            emit=recorded,
            answer=self._answer,
            heartbeat_seconds=runner.heartbeat_seconds,
            renew_now=self._renew_now,
            paused=self._paused,
        )

    def _paused(self, cursor: Cursor) -> None:
        """Write the turn's pause line once its write committed. The turn's records are kept first,
        so the line names a chain reset the orchestrator met as it opened.
        """
        keep_turn_records(self._conversation, cursor.state)
        write_pause_line(self._conversation.conversation_id, self._conversation)

    async def frames(self, event: _MarkedEvent) -> list[BaseModel]:
        taken, marks = event
        self._failed = self._failed or isinstance(taken, TurnFailed)
        frames = await self._translator.translate_recorded(taken, marks)
        # A paused segment translates nothing more, so its title is not stored.
        if (
            self._title is not None
            and isinstance(taken, SessionTitled)
            and self._conversation.title_turn == self._conversation.turn_index
        ):
            self._title.translated.set()
        return frames

    async def end(self, result: Segment) -> tuple[Outcome, list[BaseModel]]:
        """The owner has taken every event it will, so a title still to come ends here."""
        self._end_title()
        segment = result
        conversation = self._conversation
        keep_turn_records(conversation, segment.cursor.state)
        outcome = segment.outcome
        assert outcome is not None
        match outcome:
            case Outcome.DONE:
                return outcome, await self._translator.finish(
                    new_question=set_aside_question(segment.cursor)
                )
            case Outcome.PAUSED:
                return outcome, await self._translator.finish()
            case Outcome.FAILED if not self._failed:
                return outcome, [recorded_fatal(conversation, segment.cursor.error or {})]
            case Outcome.UNCLOSED if not self._failed:
                return Outcome.CANCELLED, []
            case Outcome.ABANDONED if self._failed:
                return Outcome.FAILED, []
        return outcome, []

    def owed(self) -> list[BaseModel]:
        """The canvas update of a removal no frame reported, on a stream with `hold_removals`."""
        return [*self._translator.release_removal()]

    def fatal(self, error: BaseException) -> ErrorFrame:
        """The stream-fatal frame for `error`, which records the turn failed on it."""
        if not isinstance(error, Exception):
            error = RuntimeError("the segment's frames were cancelled")
        return stream_fatal(self._conversation, error)

    def close(self) -> None:
        if self._early_loads is not None:
            self._early_loads.close()
        self._end_title()
        _close_work(self._conversation, self._renew_now, self._runner)

    def _end_title(self) -> None:
        if self._title is not None:
            self._title.task.cancel()


class RejectWork:
    """`begin` records the turn closed on its reply, so a client that leaves before the first frame
    still leaves it recorded.
    """

    REPLY = "Plan rejected."

    def __init__(self, conversation: ConversationState) -> None:
        self._conversation = conversation
        self._frames: list[BaseModel] = []

    def begin(self) -> None:
        self._frames = [*closed_on_reply(self._conversation, self.REPLY, suggestions=False)]

    async def drive(self, emit: Emit[None]) -> None:
        return None

    async def frames(self, event: None) -> list[BaseModel]:
        raise AssertionError("the rejection emits no events")

    async def end(self, result: None) -> tuple[Outcome, list[BaseModel]]:
        return Outcome.DONE, self._frames

    def owed(self) -> list[BaseModel]:
        return []

    def fatal(self, error: BaseException) -> ErrorFrame:
        if not isinstance(error, Exception):
            error = RuntimeError("the rejection's frames were cancelled")
        return stream_fatal(self._conversation, error)

    def close(self) -> None:
        return None


class EditWork:
    """The work of an Edit Card stream or a card's change in place, beside a heartbeat that renews
    the lease.

    A Stop read first ends the work `cancelled`, and a lost lease or a fenced card write ends it
    `lost`. An ending the edit emitted before the heartbeat stopped it stands.
    """

    def __init__(
        self,
        runner: StudioRunner,
        *,
        principal: str,
        conversation: ConversationState,
        segment_id: str,
        events: Callable[[], AsyncIterator[EditEvent]],
    ) -> None:
        self._runner = runner
        self._principal = principal
        self._conversation = conversation
        self._segment_id = segment_id
        self._events = events
        self._renew_now = asyncio.Event()

    def begin(self) -> None:
        self._conversation.renew_now = self._renew_now
        _open_recorders(self._runner)

    async def drive(self, emit: Emit[EditEvent]) -> Outcome:
        runner, conversation = self._runner, self._conversation
        ended: EditEvent | None = None

        async def edit() -> None:
            nonlocal ended
            async for event in self._events():
                emit(event)
                if isinstance(event, (EditClosed, EditFailed, ChangeRecorded)) or (
                    isinstance(event, CardSwap) and event.closes
                ):
                    ended = event

        editing = asyncio.create_task(edit())
        heartbeat = asyncio.create_task(
            runner._heartbeat(
                self._principal, conversation.conversation_id, self._segment_id, self._renew_now
            )
        )
        try:
            await asyncio.wait({editing, heartbeat}, return_when=asyncio.FIRST_COMPLETED)
            if not editing.done():
                editing.cancel()
                await asyncio.wait({editing})
            if ended is not None:
                return Outcome.FAILED if isinstance(ended, EditFailed) else Outcome.DONE
            if editing.cancelled():
                return heartbeat.result()
            editing.result()
            raise RuntimeError("the edit ended with no ending frame")
        finally:
            editing.cancel()
            heartbeat.cancel()
            await asyncio.wait({editing, heartbeat})

    async def frames(self, event: EditEvent) -> list[BaseModel]:
        return await edit_event_frames(
            event, conversation=self._conversation, store=self._runner.store
        )

    async def end(self, result: Outcome) -> tuple[Outcome, list[BaseModel]]:
        """The events gave the frames already."""
        return result, []

    def owed(self) -> list[BaseModel]:
        return []

    def fatal(self, error: BaseException) -> ErrorFrame:
        """Records the turn failed on `error`."""
        if not isinstance(error, Exception):
            error = RuntimeError("the edit's frames were cancelled")
        return stream_fatal(self._conversation, error)

    def close(self) -> None:
        _close_work(self._conversation, self._renew_now, self._runner)


def _open_recorders(runner: StudioRunner) -> None:
    """Call it before the owner starts the drive's task, since that task and all it spawns copy the
    segment's token.
    """
    segment = object()
    current_segment.set(segment)
    conversation = current_conversation_id.get()
    runner.recorder.open_segment(conversation, segment)
    if runner.surface_recorder is not None:
        runner.surface_recorder.open_segment(conversation, segment)


def _close_work(
    conversation: ConversationState, renew_now: asyncio.Event, runner: StudioRunner
) -> None:
    """No event of the segment is left to drain the recorders, so they are emptied."""
    if conversation.renew_now is renew_now:
        conversation.renew_now = None
    runner.recorder.release(current_conversation_id.get())
    if runner.surface_recorder is not None:
        runner.surface_recorder.release(current_conversation_id.get())
