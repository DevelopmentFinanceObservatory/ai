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

    `create_graph` is called once with the recording executor and the
    recording surface already wrapped around the injected ones, so every
    turn runs on one graph while every executor call and every plan-step
    tool call is observed. `tool_surface` is `None` for a caller that has
    no `ToolSurface` to give it (a test that does not exercise plan steps);
    `create_graph` gets `None` through in that case, and the graph's
    `execute` node is what refuses loudly if it is ever reached. `turns`
    holds each turn's cursor (`harness.turn.store`), on the database
    `store` keeps conversations in. `early_mints` is the graph's own
    (`harness.pipeline.early_mint`): a segment's response waits for the calls of the
    card it offered before it closes, while the request still has CPU
    (the owner's `settle`). A stream renews the conversation's lease every
    `heartbeat_seconds`. `owners` holds the owners of the streams running on
    this instance (`harness.studio_stream`), which the app's lifespan
    shutdown waits for before it closes the database. `run_ledger` is the
    graph's ledger, through which `/interrupt` admits an approved plan's run
    in the save that records the approval
    (`harness.turn.ledger.StudioRunLedger.admit_with_approval`); with none, `execute`
    admits every run. `history` is the process's `STUDIO_HISTORY` setting, read
    once at startup, from which each turn's begin fixes its history arm
    (`ConversationState.begin_turn`). `model_name` names the orchestrator's
    model, as the graph's model factory builds it, which a `full` turn's
    carried conversation must have been written by. `write_title` writes the
    session's title beside a segment (`harness.studio.session_title`); with
    `None` none is written.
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
        # What a drawn card reads the places its roles can change to through
        # (`harness.cards.units.place_options`); `None` offers no change of places.
        self.place_options = place_options
        # What a follow-up asks whether data an earlier turn used was withdrawn
        # (`harness.turn.conversation.withdrawals`); `None` asks nothing.
        self.is_withdrawn = is_withdrawn
        # The bare surface a card's unit change re-reads its spec through
        # (`harness.studio.edit.change.change_events`), off the Activity feed.
        self.definition_surface = tool_surface
        # Where a card's change on a sum writes the new sum's lineage
        # (`harness.studio.edit.change.change_events`), the store the executor reads.
        self.provenance = provenance
        self.run_ledger = run_ledger
        self.early_mints = early_mints
        self.store = store
        self.turns = turns
        self.heartbeat_seconds = heartbeat_seconds
        self.owners = LiveOwners()
        # `RecordingExecutor` binds the store, to keep a create's write
        # token (`harness.studio.translate.translator`) on the same conversations the
        # rest of this runner reads and writes.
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
        """Renew `segment_id`'s lease every `heartbeat_seconds`, or at once
        when `renew_now` is set, for a stream that runs no segment of the
        turn loop (the Edit Card stream, `EditWork`), and return why the
        stream must stop: a renewal reported a Stop from any instance
        (`cancelled`), or found another instance's claim in its place
        (`lost`).

        A renewal that raises is retried every interval until the lease's
        deadline (`StudioStore.lease_deadline`, on this instance's own
        clock), and the stream then stops as lost: an instance this deaf to
        its own renewal cannot be trusted to still own the lease. The store's
        writes stop retrying at the same deadline (`DatabaseUnavailable`).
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


# An event of a segment's drive, marked with the calls recorded before it.
type _MarkedEvent = tuple[SegmentEvent, RecordMarks]


def event_key(event: SegmentEvent) -> tuple[str, str] | None:
    """The key a segment's event waits for its owner under (`Emit`): a plan
    step's progress report replaces a waiting report of the same step, so a
    stream that falls behind the run shows where each step is now."""
    return ("progress", event.step_id) if isinstance(event, StepProgress) else None


class SegmentWork:
    """The work of a claimed segment that runs the turn loop, for its owner
    (`harness.studio.stream.stream.Work`): one segment of the turn at `cursor`
    (`harness.turn.loop.run_segment`) under `segment_id`, whose events the
    owner translates into wire frames (`Translator`). `/turn` opens the turn
    and runs its first segment; `/interrupt` gives `answer`, the answer to
    the turn's open pause (`None` when a retry carries on a running turn),
    and `approving`, the plan card a first answer approves, which
    `plan.approved` states once the graph takes the approval, and
    `restored`, the `plan.approved` frames of approvals the turn took on an
    earlier segment, which it records on the turn (`record_approved`) and
    sends before its first frame. With
    `replay`, the segment runs no node: it emits the pause the paused
    cursor holds and ends `paused` (`_replay_pause`).

    While it runs, `conversation.renew_now` is the segment's, so a Stop
    posted on this instance reaches its heartbeat at once
    (`harness.turn.conversation.state.renew_lease_now`). A segment that pauses or ends
    closes on `Translator.finish`'s frames, with the turn's records as its
    cursor stores them (`keep_turn_records`). A turn that failed ends on the
    translator's frame for its `TurnFailed` event, or on one worded from the
    error the cursor records when the close committed with no event
    (`recorded_fatal`). A taken Stop whose close could not be written
    (`unclosed` with no `TurnFailed`) leaves the turn open with that Stop
    live, so the work ends `cancelled` and the owner's closing write closes
    the turn. A turn another instance abandoned ends `abandoned`. One this
    segment closed `abandoned` on a node's failure ends `failed` on that
    failure's frame. Cancelling the drive cancels the segment, which leaves
    the cursor as last written and its runs unfinished, for the next request
    to carry on. A step the executor finished after the last translated
    event belongs to this segment, so the recorders are emptied however it
    ends."""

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
        # The request's budget, which the route made current before it built
        # the work (`harness.studio.routes.segment.set_turn_context`).
        self._budget = current_turn_budget.get()
        # The segment's early loads, made current beside the budget.
        self._early_loads = current_early_loads.get()
        # The work on the session's title, once `drive` has started one.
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
        # The drive's half of the translation: it marks each event with the
        # calls recorded before it, and reads nothing else.
        self._marks = EventRecords(runner.recorder, runner.surface_recorder)
        self._renew_now = asyncio.Event()
        # Whether a `TurnFailed` event was translated.
        self._failed = False

    def begin(self) -> None:
        """Make the segment's `renew_now` the conversation's, and keep the
        turn's records so far, for a segment that resumes a turn another
        instance began. The turn carries only a conversation this segment's
        orchestrator closes on (`Translator`), so one an earlier turn left
        in process is dropped."""
        self._conversation.renew_now = self._renew_now
        _open_recorders(self._runner)
        self._conversation.turn.carried = None
        keep_turn_records(self._conversation, self._cursor.state)
        for approved in self._restored:
            self._conversation.record_approved(approved)

    async def drive(self, emit: Emit[_MarkedEvent]) -> Segment:
        """Run the segment, emitting each event marked with the calls
        recorded before it (`EventRecords`). A plan step's progress report
        replaces one of the same step that is waiting. The request's budget
        emits its switch to the fallback model the same way
        (`harness.turn.budget.TurnBudget.listener`), from the node's task as
        the model call opens, so the status line says so before the fallback
        model answers. The session's title is started ahead of the first node,
        and nothing waits for it (`start_title`)."""
        runner, marks = self._runner, self._marks

        def recorded(event: GraphEvent | TurnEvent | ModelSwitched) -> None:
            emit(marks.recorded(event), key=event_key(event))

        if self._replay:
            # The pause the cursor holds, as the segment that wrote it
            # emitted it, with no node run.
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
        """Write the `studio.turn` line and `turn.pause` outcome of the pause
        `cursor` holds, once its write committed (`run_segment`'s `paused`):
        a line exists exactly when the cursor stores the pause, whatever cut
        or failed closing write follows it. The turn's records are kept from
        the paused state first, so the line names a chain reset the
        orchestrator met as it opened (`keep_turn_records`)."""
        keep_turn_records(self._conversation, cursor.state)
        write_pause_line(self._conversation.conversation_id, self._conversation)

    async def frames(self, event: _MarkedEvent) -> list[BaseModel]:
        """The frames of one event `drive` emitted."""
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
        """How the segment `drive` returned ended, and its closing frames. The
        owner has taken every event it will, so a title still to come ends here."""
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
        """The canvas update of a removal no frame reported, held by the
        translator or marked on the conversation, on a stream with
        `hold_removals`, and nothing on any other (`Translator.release_removal`)."""
        return [*self._translator.release_removal()]

    def fatal(self, error: BaseException) -> ErrorFrame:
        """The stream-fatal frame for `error` (`stream_fatal`), which
        records the turn failed on it. A cancellation of the work's own is a
        fault of the segment's frames."""
        if not isinstance(error, Exception):
            error = RuntimeError("the segment's frames were cancelled")
        return stream_fatal(self._conversation, error)

    def close(self) -> None:
        """Cancel the early loads still running, let go of `renew_now`, empty the
        recorders, and end a title still to come, which a segment cut short never
        ended."""
        if self._early_loads is not None:
            self._early_loads.close()
        self._end_title()
        _close_work(self._conversation, self._renew_now, self._runner)

    def _end_title(self) -> None:
        if self._title is not None:
            self._title.task.cancel()


class RejectWork:
    """The work of an `/interrupt` that declines the plan, for its owner
    (`harness.studio.stream.stream.Work`). The route closed the turn's cursor
    before the stream (`harness.turn.loop.reject`); `begin`, which the owner
    runs before anything else, records the turn closed on its reply, so a
    client that leaves before the first frame still leaves it recorded.
    The stream then sends that reply and `done`. Nothing was computed, so
    its drive runs nothing."""

    REPLY = "Plan rejected."

    def __init__(self, conversation: ConversationState) -> None:
        self._conversation = conversation
        self._frames: list[BaseModel] = []

    def begin(self) -> None:
        """Record the turn closed on its reply."""
        self._frames = [*closed_on_reply(self._conversation, self.REPLY, suggestions=False)]

    async def drive(self, emit: Emit[None]) -> None:
        return None

    async def frames(self, event: None) -> list[BaseModel]:
        raise AssertionError("the rejection emits no events")

    async def end(self, result: None) -> tuple[Outcome, list[BaseModel]]:
        """`done`, with the reply's frames."""
        return Outcome.DONE, self._frames

    def owed(self) -> list[BaseModel]:
        return []

    def fatal(self, error: BaseException) -> ErrorFrame:
        """The stream-fatal frame for `error` (`stream_fatal`)."""
        if not isinstance(error, Exception):
            error = RuntimeError("the rejection's frames were cancelled")
        return stream_fatal(self._conversation, error)

    def close(self) -> None:
        return None


class EditWork:
    """The work of an Edit Card stream, for its owner
    (`harness.studio.stream.stream.Work`): the card edit's calls
    (`harness.studio.edit.swap.edit_events`) under `segment_id`, which runs no
    turn loop, beside a heartbeat that renews the lease
    (`StudioRunner._heartbeat`), and the owner's frames of the edit's events
    (`harness.studio.edit.events.edit_event_frames`). While it runs,
    `conversation.renew_now` is the heartbeat's, so a Stop posted on this
    instance reaches it at once.

    A card's change in place (`harness.studio.edit.change.change_events`) runs as this
    work too, `events` giving its events in place of the edit's.

    The edit ends on its reply and `done`, a card swap
    (`harness.studio.edit.events.CardSwap`) carrying its reply, the
    `harness.studio.edit.events.ChangeRecorded` that follows a swap that does not
    close it, or on a stream-fatal `error`
    frame that records the turn failed, and the work ends `done` or
    `failed`. A heartbeat that reads a Stop first cancels the edit and the
    work ends `cancelled`. One that finds the lease another's, or cannot
    renew it before the lease's deadline, ends it `lost`, as does a card
    write fenced out by another instance's takeover or unable to reach the
    database (`StudioStore.change_canvas`). An ending the edit emitted
    before the heartbeat stopped it stands."""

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
        """Make the heartbeat's `renew_now` the conversation's, and start the
        recorders' segment."""
        self._conversation.renew_now = self._renew_now
        _open_recorders(self._runner)

    async def drive(self, emit: Emit[EditEvent]) -> Outcome:
        """Run the edit's calls, emitting each event, beside the heartbeat,
        and return how the edit ended."""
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
        """The frames of one event the edit emitted."""
        return await edit_event_frames(
            event, conversation=self._conversation, store=self._runner.store
        )

    async def end(self, result: Outcome) -> tuple[Outcome, list[BaseModel]]:
        """How the edit ended; its frames are the events' own."""
        return result, []

    def owed(self) -> list[BaseModel]:
        return []

    def fatal(self, error: BaseException) -> ErrorFrame:
        """The stream-fatal frame for `error` (`stream_fatal`), which
        records the turn failed on it."""
        if not isinstance(error, Exception):
            error = RuntimeError("the edit's frames were cancelled")
        return stream_fatal(self._conversation, error)

    def close(self) -> None:
        """Let go of `renew_now` and empty the recorders."""
        _close_work(self._conversation, self._renew_now, self._runner)


def _open_recorders(runner: StudioRunner) -> None:
    """Start the conversation's segment on the recorders, under a token of its own
    that the task running the work carries (`harness.studio.translate.recording.current_segment`)
    and every task it spawns copies, so a call is recorded only while its segment runs
    (`harness.studio.translate.recording._Records`). Called in the work's `begin`, before the
    owner starts the drive's task."""
    segment = object()
    current_segment.set(segment)
    conversation = current_conversation_id.get()
    runner.recorder.open_segment(conversation, segment)
    if runner.surface_recorder is not None:
        runner.surface_recorder.open_segment(conversation, segment)


def _close_work(
    conversation: ConversationState, renew_now: asyncio.Event, runner: StudioRunner
) -> None:
    """Let go of a work's `renew_now`, when the conversation still holds it,
    and empty the recorders of the calls its stream did not translate,
    their counts included, since no event of the segment is left to drain
    (`harness.studio.translate.recording._Records.forget`)."""
    if conversation.renew_now is renew_now:
        conversation.renew_now = None
    runner.recorder.release(current_conversation_id.get())
    if runner.surface_recorder is not None:
        runner.surface_recorder.release(current_conversation_id.get())
