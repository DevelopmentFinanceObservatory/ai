"""The turn's events and executor records, projected onto the v1 wire frames.

The graph's nodes make their calls without an event, so the recorders capture each call, and each
event takes the calls recorded before it. A stream that falls behind then still shows each call
where it happened.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, TypedDict

from common.mcp.refusal import RetryMode
from google.genai import types
from pydantic import ValidationError

from harness.agents.host.events import (
    AgentStatus,
    CardsExpected,
    GraphEvent,
    PlannerStarted,
    QuestionsJudged,
    SeedWritten,
    SessionTitled,
    StepProgress,
    StepSettled,
)
from harness.agents.orchestrator.run import ModelResponded, TextDelta, ToolsAnswered
from harness.agents.planner.prompt.declaration import NOT_RUN, PLAN_NAME
from harness.agents.planner.pydantic_run import PlannerAnswers, PlannerResponse
from harness.agents.planner.tools import PROPOSE_PLAN
from harness.cards.charts.binding import MAX_CHARTS_PER_CALL
from harness.cards.charts.cuts import NO_RECORD, CardRecord
from harness.cards.frames.provenance import CardLineage
from harness.cards.plan_card import display as plan_display
from harness.cards.units.card import (
    ConversationBlocks,
    SummedFrame,
    UnitCard,
    encoded,
    read_summed_frame,
    unit_card,
)
from harness.cards.units.changes import card_changes, card_unit_change, kept_card
from harness.graph.nodes.orchestrate import HAND_OFF_EDGES
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.surface.context import current_conversation_id, current_conversation_key
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.state.plan_slots import PLAN_SLOT
from harness.studio.translate.closing import closing_frames
from harness.studio.translate.details import (
    CHART_TYPES,
    LINE_DETAIL_CAP,
    MODEL_SWITCH_LABEL,
    MODEL_SWITCH_NOTE,
    READING_ABOUT_DFO,
    READING_CANVAS,
    READING_DFO_HOLDINGS,
    READING_LABELS,
    READING_STAGES,
    STEP_DETAIL_CAP,
    UNSHOWN_RECORDED_TOOLS,
    WORKING_ON_PLAN,
    WORKING_OUT_NEXT_STEP,
    answer_failure,
    asked_charts,
    asks_correction,
    asks_detail,
    charts_to_correct,
    cut_at_word,
    data_phrase,
    is_canvas_listing,
    plan_approved,
    plan_step_detail,
    search_limits,
    step_label,
    tool_call_label,
)
from harness.studio.translate.fatal import failure_detail, stream_fatal
from harness.studio.translate.pauses import pause_frames
from harness.studio.translate.reading import call_detail, call_outcome, looking_at, measure_of
from harness.studio.translate.recording import (
    ExecutorRecord,
    RecordingExecutor,
    RecordingSurface,
    failed_detail,
    record_detail,
    record_label,
    refused_detail,
    settled_detail,
)
from harness.studio.translate.retries import (
    CorrectionKey,
    FailedStep,
    RetryLedger,
    correction_key,
    retry_key,
)
from harness.tools.call import HANDED_OFF
from harness.tools.charts import card_records, left_out_cards
from harness.turn.budget import ModelSwitched
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.state import (
    land_component as state_land_component,
)
from harness.turn.conversation.store.writes import keep_turn_records
from harness.turn.events import NodeDone, Paused, TurnEvent, TurnFailed
from harness.turn.slots.keys import (
    APPROVE_PAUSE,
    ORCHESTRATOR_PLAN_FAILED_STATUS,
    ORCHESTRATOR_PLAN_RAN_STATUS,
)
from harness.wire.frames import (
    ActivityStep,
    ComingCard,
    ComponentCreated,
    CompositionUpdated,
    ExpectedCard,
    MessageDelta,
    PlanApproved,
    PlanLink,
    PlanProposed,
    SessionTitle,
    StepProduced,
    StepStatus,
    component_created,
    log_unreadable_card,
)

logger = logging.getLogger(__name__)

# How long a drain waits for the recipes of the sums its cards rest on. A card whose read misses it
# offers no years, places or unit change for as long as it stays on the canvas, since no later read
# builds its `UnitCard`.
SUMMED_READ_DEADLINE_S = 4.0

# The skill's id and description are written for the model and stay off the wire.
_READING_NOTE = "reading a method note"

# Generic, since the recorded plan is not yet the one being checked.
_CHECKING = "Checking the plan against the data"

# A refusal's message names plan fields, so only its code reaches the wire.
_REWORKING = "Reworking the draft"
_REWORK_REASONS = {
    ProblemCode.INVALID_PLAN: "a step didn't fit the plan's rules",
    ProblemCode.INVALID_ARGUMENTS: "a step didn't fit the plan's rules",
    ProblemCode.OPERATION_UNSUPPORTED: "a step asked for something the tools can't do",
    ProblemCode.PLAN_NOT_DRAFT: "the draft was out of date",
}

# Covers the executor's start, until the plan's first step reports.
_STARTING_PLAN = "Starting the plan"


@dataclass
class _StatusLine:
    """`note` shows in place of `detail` while a skill read runs beside the line."""

    step_id: str
    label: str
    started: float
    detail: str | None
    note: str | None = None


type SegmentEvent = GraphEvent | TurnEvent | ModelSwitched

# The two recorders' counts when an event was emitted, `None` for an event that takes no records.
type RecordMarks = tuple[int, int | None] | None


class EventRecords:
    """Marks each event with the recorders' counts in the segment's task. It must read nothing else,
    since the stream's owner does the rest.
    """

    def __init__(
        self, recorder: RecordingExecutor, surface_recorder: RecordingSurface | None = None
    ) -> None:
        self._recorder = recorder
        self._surface_recorder = surface_recorder

    def recorded(self, event: SegmentEvent) -> tuple[SegmentEvent, RecordMarks]:
        if isinstance(event, StepProgress | CardsExpected | QuestionsJudged | SessionTitled):
            return event, None
        conversation = current_conversation_id.get()
        surface = self._surface_recorder
        return event, (
            self._recorder.count(conversation),
            surface.count(conversation) if surface is not None else None,
        )


class _PlanStepIds(TypedDict, total=False):
    """The members of an `activity.step` line that tie it to a plan step
    (`Translator._plan_step`)."""

    plan_version_id: str
    plan_step_id: str


class Translator:
    """One turn segment's translation of its events into wire frames, run in the stream owner's
    task.

    `paused` tells the route the stream must end without `done`. A refusal that asks for a corrected
    call is settled by any later call of the tool that completes, and any other failure by the same
    call made again. Text before a tool call is interim, and thought text never shows.
    """

    def __init__(
        self,
        *,
        conversation: ConversationState,
        recorder: RecordingExecutor,
        surface_recorder: RecordingSurface | None = None,
        approving: PlanProposed | None = None,
        restored: Sequence[PlanApproved] = (),
        places: bool = False,
        hold_removals: bool = False,
    ) -> None:
        self._conversation = conversation
        # Whether a removal's update waits for the next drawing line.
        self._hold_removals = hold_removals
        self._recorder = recorder
        self._surface_recorder = surface_recorder
        self._places = places
        # As the latest answered tools' state has them, by card id.
        self._records: Mapping[str, CardRecord] = {}
        # Who each card's values leave out, by card id.
        self._left_out: dict[str, str] = {}
        # Stated in `plan.approved` only once the `approve` node takes the approval.
        self._approving = approving
        # Approvals an earlier segment took, sent again under fresh `seq`s.
        self._restored = list(restored)
        # Each step keeps the wire id of its first frame, so its later frames update the same line.
        self._wire_step_ids: dict[str, str] = {}
        # The label each line opened with, which its closing frame must repeat.
        self._line_labels: dict[str, str] = {}
        self._final_text = ""
        # The text streamed beside the agent's calls, the reply of a turn its cards answer.
        self._narration: list[str] = []
        self.paused = False
        # A replan for a pick on the plan card keeps the planner decisions' labels.
        self._pick_replan = False
        self._status: _StatusLine | None = None
        self._answer_step: str | None = None
        self._answer_detail: str | None = None
        # By step id: wire step id, label, tool and the time of the first report.
        self._running_plan_steps: dict[str, tuple[str, str, str, float]] = {}
        self._streamed_text = False
        # By call id: wire step id, label, arguments, start and running detail.
        self._open_calls: dict[str, tuple[str, str, dict[str, Any], float, str | None]] = {}
        # Calls that show only if they fail.
        self._quiet_calls: dict[str, tuple[str, dict[str, Any]]] = {}
        self._retries = RetryLedger()
        # The agent's tool calls so far, and each open call's place among them.
        self._calls = 0
        self._call_order: dict[str, int] = {}
        self._unanswered: list[tuple[str, str]] = []
        self._sent_revision = 0
        # The placeholder id of each announced chart entry, by (call id, entry index).
        self._coming: dict[tuple[str, int], str] = {}
        # Whether a removal waits for the next drawing line, so the canvas never shows empty while
        # its replacements are drawn.
        self._removal_held = False

    async def translate_recorded(self, event: SegmentEvent, marks: RecordMarks) -> list[Any]:
        records = [] if marks is None else self._take_records(marks)
        return [*self._take_restored(), *await self._translate(event, records)]

    def _take_restored(self) -> list[PlanApproved]:
        """Numbered now, and none after the first call."""
        restored, self._restored = self._restored, []
        return [
            frame.model_copy(update={"seq": self._conversation.next_seq()}) for frame in restored
        ]

    async def _translate(self, event: SegmentEvent, records: list[ExecutorRecord]) -> list[Any]:
        if self.paused:
            return []
        match event:
            case StepProgress():
                # The step endings that follow the run take the records.
                return [*self._close_starting(), self._running_step(event)]
            case TurnFailed(error=error):
                # Calls finished since the last event show before the turn's error.
                frames = await self._record_frames(records)
                closing = self._close_running_steps("")
                fatal = stream_fatal(self._conversation, error)
                detail = fatal.error.detail
                return [
                    *frames,
                    *(frame.model_copy(update={"detail": detail}) for frame in closing),
                    fatal,
                ]
            case ToolsAnswered(answers=answers, state=state):
                keep_turn_records(self._conversation, state)
                self._records = card_records(state)
                self._left_out = left_out_cards(state)
                return await self._agent_answers(self._answered(answers), records)
            case NodeDone(node="orchestrate", label="answered", output=dict() as carried):
                # Handed on only once the write that closed the turn committed.
                self._conversation.turn.carried = carried
            case NodeDone(node="orchestrate", label=label) if label in HAND_OFF_EDGES.values():
                # The response made the hand-off call alone, so no `ToolsAnswered` came.
                return await self._agent_answers(self._answered(()), records)
            case PlannerAnswers(state=state) | SeedWritten(state=state):
                keep_turn_records(self._conversation, state)
        frames: list[Any] = await self._record_frames(records)
        match event:
            case AgentStatus():
                frames.extend(self._agent_status(event))
            case CardsExpected(cards=cards):
                frames.extend(self._cards_expected(cards))
            case QuestionsJudged(fit=fit, alone=alone):
                self._conversation.keep_title_questions(fit, alone=alone)
            case SessionTitled(title=title):
                # The segment's closing write stores both.
                self._conversation.title_turn = self._conversation.turn_index
                if title is not None:
                    self._conversation.title = title
                    frames.append(
                        SessionTitle(
                            event="session.title", seq=self._conversation.next_seq(), title=title
                        )
                    )
            case TextDelta(text=text):
                frames.extend(self._agent_text(text))
            case ModelResponded(parts=parts):
                frames.extend(self._agent_response(parts))
                frames.extend(self._end_switch_note())
            case ModelSwitched():
                frames.extend(self._model_switched())
            case _:
                frames.extend(self._plan_path_frames(event))
        return frames

    def _plan_path_frames(self, event: SegmentEvent) -> list[Any]:
        frames: list[Any] = []
        match event:
            case Paused():
                frames.extend(self._close_status())
                if event.kind == APPROVE_PAUSE:
                    frames.extend(self._recover(retry_key("plan", {}), _PLAN_MADE))
                frames.extend(self._interrupt_frames(event))
            case PlannerResponse(parts=parts):
                calls = [part.function_call for part in parts if part.function_call is not None]
                runs = _running_plan_call([call.name or "" for call in calls])
                for place, call in enumerate(calls):
                    # A plan write after the response's first is refused unrun, so it opens no line.
                    if call.name in _PLAN_CALLS and place != runs:
                        continue
                    frames.extend(self._planner_call_status(call.name or ""))
                frames.extend(self._end_switch_note())
            case PlannerAnswers(answers=answers, state=state, ended=ended):
                runs = _running_plan_call([answer.name or "" for answer in answers])
                for place, answer in enumerate(answers):
                    if answer.name == PROPOSE_PLAN:
                        frames.extend(
                            self._proposal_answered(answer.response or {}, PLAN_SLOT.read(state))
                        )
                    elif answer.name == PLAN_NAME and place == runs:
                        response = answer.response or {}
                        frames.extend(
                            # No rework follows a `plan` call that did not run, or one that failed as
                            # the run ended.
                            self._close_status()
                            if response.get("outcome") == NOT_RUN
                            or (ended and response.get("outcome") != Outcome.OK.value)
                            else self._proposal_answered(
                                _minimal_plan_answer(response), PLAN_SLOT.read(state)
                            )
                        )
                if any(answer.name in _SKILL_READS for answer in answers):
                    frames.extend(self._end_note())
            case PlannerStarted(revising=revising, pick=pick):
                # The new draft may reuse the requirement ids the choice ids are built from, so
                # earlier labels do not describe its choices. A pick's replan can leave the plan
                # unchanged, so it drops them only once it lands.
                self._pick_replan = pick
                if not pick:
                    self._conversation.turn.choice_baseline = {}
                frames.extend(
                    self._open_status("Revising the plan" if revising else WORKING_ON_PLAN)
                )
            case StepSettled():
                frames.extend(self._settled(event))
            case NodeDone(node=node, label=label, output=output) if isinstance(output, dict):
                frames.extend(self._node_done(node, label, output))
        if isinstance(event, NodeDone) and event.node == "seed":
            # A run `seed` carried on gave its steps lines whose ids the turn's plan may reuse.
            self._wire_step_ids.clear()
            self._line_labels.clear()
        return frames

    def _node_done(self, node: str, label: str, output: dict[str, Any]) -> list[Any]:
        frames: list[Any] = []
        if node == "approve" and label == "approved":
            if self._approving is not None:
                approved = plan_approved(
                    self._approving,
                    seq=self._conversation.next_seq(),
                    baseline=self._conversation.turn.choice_baseline,
                )
                self._conversation.record_approved(approved)
                frames.append(approved)
                self._approving = None
            frames.extend(self._recover(retry_key("plan", {}), _PLAN_MADE))
            frames.extend(self._open_status(_STARTING_PLAN))
        elif node == "planner":
            if label == "ok":
                # A drafted plan may reuse the scope choice ids. A planner decision's row is named
                # by its slot and labels, so a pick's replan keeps those.
                self._conversation.turn.choice_baseline = (
                    {
                        choice_id: choice_label
                        for choice_id, choice_label in (
                            self._conversation.turn.choice_baseline.items()
                        )
                        if choice_id.startswith(plan_display.DECISION_CHOICE_PREFIX)
                    }
                    if self._pick_replan
                    else {}
                )
            frames.extend(self._close_status())
        elif node == "execute":
            # Every ending of the run came before this event, so a line still running has none.
            frames.extend(self._close_unrecorded_steps(output))
            if label == "ok":
                frames.extend(
                    self._open_status(ORCHESTRATOR_PLAN_RAN_STATUS, detail=self._answer_detail)
                )
            # A replan's steps may reuse these ids, and each must open a new line.
            self._answer_step = self._answer_detail = None
            self._wire_step_ids.clear()
            self._line_labels.clear()
        return frames

    def _plan_of(self, record: ExecutorRecord) -> PlanLink | None:
        """`None` for a card whose plan the turn approved no card of, as a frame registered in an
        earlier turn has.
        """
        step = record.plan_step
        if record.tool != "write_component" or step is None:
            return None
        approved = next(
            (
                kept
                for kept in self._conversation.turn.approved
                if kept.get("revision") == step.revision
            ),
            None,
        )
        if approved is None:
            return None
        return PlanLink(plan_version_id=approved["plan_version_id"], plan_step_id=step.step_id)

    def _plan_step(self, step: str | None) -> _PlanStepIds:
        """The card step and plan id of a line running plan step `step`, empty for a step the card
        shows in no row.
        """
        plan_version_id = self._conversation.plan_version_ids.get(
            self._conversation.latest_plan_version
        )
        if step is None or plan_version_id is None or self._surface_recorder is None:
            return {}
        card_step = self._surface_recorder.card_step(current_conversation_id.get(), step)
        if card_step is None:
            return {}
        return {"plan_version_id": plan_version_id, "plan_step_id": card_step}

    def _planner_call_status(self, name: str) -> list[ActivityStep]:
        """`propose_plan` opens the checking line, since the tool translates the plan before it
        answers.
        """
        if name in (PROPOSE_PLAN, PLAN_NAME):
            return self._open_status(_CHECKING)
        if name in _SKILL_READS:
            return self._note_status(_READING_NOTE)
        return []

    def _proposal_answered(self, answer: dict[str, Any], recorded: object) -> list[ActivityStep]:
        """The line change a `propose_plan` response makes. A refusal's message names plan fields
        and never reaches the wire. A call refused for following another plan write opened no
        line, so its answer changes none.
        """
        outcome = answer.get("outcome")
        if answer.get("code") == ProblemCode.PLAN_WRITE_REPEATED:
            return []
        if outcome == Outcome.OK:
            detail = (
                data_phrase(PlannerPlan.model_validate_json(recorded))
                if isinstance(recorded, str)
                else None
            )
            return self._close_status(detail=detail)
        return self._open_status(_REWORKING, detail=_REWORK_REASONS.get(answer.get("code") or ""))

    def _open_status(self, label: str, *, detail: str | None = None) -> list[ActivityStep]:
        if self._status is not None and self._status.label == label:
            return []
        frames = self._close_status()
        seq = self._conversation.next_seq()
        step_id = self._wire_step_id(None, seq=seq)
        self._status = _StatusLine(step_id, label, time.monotonic(), detail)
        frames.append(
            ActivityStep(
                event="activity.step",
                seq=seq,
                step_id=step_id,
                label=label,
                status=StepStatus.RUNNING,
                detail=detail,
            )
        )
        return frames

    def _close_starting(self) -> list[ActivityStep]:
        if self._status is not None and self._status.label == _STARTING_PLAN:
            return self._close_status()
        return []

    def _close_status(self, *, detail: str | None = None) -> list[ActivityStep]:
        """The `duration_ms` is what tells Studio the line is done."""
        if self._status is None:
            return []
        line, self._status = self._status, None
        return [
            ActivityStep(
                event="activity.step",
                seq=self._conversation.next_seq(),
                step_id=line.step_id,
                label=line.label,
                status=StepStatus.COMPLETE,
                duration_ms=int((time.monotonic() - line.started) * 1000),
                detail=detail,
            )
        ]

    def _note_status(self, note: str) -> list[ActivityStep]:
        """Show `note` in place of the open line's detail. No frame when it shows already."""
        if self._status is None or self._status.note == note:
            return []
        self._status.note = note
        return [self._status_frame(note)]

    def _end_note(self) -> list[ActivityStep]:
        """A line that opened with no detail gets an empty one, since Studio keeps the earlier
        detail when a frame has none.
        """
        if self._status is None or self._status.note is None:
            return []
        self._status.note = None
        return [self._status_frame(self._status.detail or "")]

    def _cards_expected(self, cards: Sequence[ExpectedCard]) -> list[ActivityStep]:
        """The frame repeats the line's note or detail, since Studio blanks a line's summary when a
        frame has none.
        """
        if self._status is None:
            return []
        shown = self._status.detail if self._status.note is None else self._status.note
        return [self._status_frame(shown, expected_cards=list(cards))]

    def _model_switched(self) -> list[ActivityStep]:
        if self._status is None:
            return self._open_status(MODEL_SWITCH_LABEL)
        return self._note_status(MODEL_SWITCH_NOTE)

    def _end_switch_note(self) -> list[ActivityStep]:
        if self._status is None:
            return []
        if self._status.label == MODEL_SWITCH_LABEL:
            return self._close_status()
        if self._status.note != MODEL_SWITCH_NOTE:
            return []
        return self._end_note()

    def _status_frame(
        self, detail: str | None, *, expected_cards: list[ExpectedCard] | None = None
    ) -> ActivityStep:
        assert self._status is not None
        return ActivityStep(
            event="activity.step",
            seq=self._conversation.next_seq(),
            step_id=self._status.step_id,
            label=self._status.label,
            status=StepStatus.RUNNING,
            detail=detail,
            expected_cards=expected_cards,
        )

    def _wire_step_id(self, step: str | None, *, seq: int) -> str:
        """The wire `step_id` for `step`, minted from the `seq` of its first frame. Studio matches
        lines by `step_id` alone across a turn's segments, and `seq` is unique in the turn, since
        it restarts only at `begin_turn`.
        """
        if step is not None and step in self._wire_step_ids:
            return self._wire_step_ids[step]
        wire_id = f"s{seq}"
        if step is not None:
            self._wire_step_ids[step] = wire_id
        return wire_id

    def _running_step(self, progress: StepProgress) -> ActivityStep:
        """The Activity feed names a line from its first frame, so the label is kept for the closing
        one.
        """
        tool = progress.tool
        step = progress.step_id
        if progress.gives_answer is True:
            self._answer_step = step
        seq = self._conversation.next_seq()
        plan_labels = (
            self._surface_recorder.step_labels(current_conversation_id.get())
            if self._surface_recorder is not None
            else {}
        )
        step_id = self._wire_step_id(step, seq=seq)
        label = self._line_labels.setdefault(step, step_label(progress.verb, plan_labels.get(step)))
        self._running_plan_steps.setdefault(step, (step_id, label, tool, time.monotonic()))
        return ActivityStep(
            event="activity.step",
            seq=seq,
            step_id=step_id,
            label=label,
            status=StepStatus.RUNNING,
            tool=tool or None,
            detail=plan_step_detail(progress),
            **self._plan_step(step),
        )

    def _close_unrecorded_steps(self, output: Mapping[str, Any]) -> list[ActivityStep]:
        """A `failed` frame for each plan step the run recorded no ending for. With no line running
        it words nothing, since a code-less sentence logs as a gap in the sentence tables.
        """
        if not self._running_plan_steps:
            return []
        run = output.get("run")
        code = run.get("code") if isinstance(run, Mapping) else None
        return self._close_running_steps(
            failure_detail({"code": code, "retry_mode": RetryMode.DO_NOT_RETRY.value})
        )

    def _close_running_steps(self, detail: str) -> list[ActivityStep]:
        now = time.monotonic()
        frames = [
            self._step(
                step_id,
                label,
                StepStatus.FAILED,
                tool=tool or None,
                detail=detail,
                duration_ms=int((now - started) * 1000),
                **self._plan_step(plan_step),
            )
            for plan_step, (step_id, label, tool, started) in self._running_plan_steps.items()
        ]
        self._running_plan_steps.clear()
        return frames

    def _settled(self, event: StepSettled) -> list[ActivityStep]:
        """The frame closing a plan step's line, once. A complete step with neither a line nor a
        result ran earlier and sends nothing. The step's wire id is dropped, so a later run
        reusing its id opens a new line.
        """
        step = event.step_id
        opened = self._running_plan_steps.pop(step, None)
        if event.complete and opened is None and event.result is None:
            return []
        frames = self._close_starting()
        plan_labels = (
            self._surface_recorder.step_labels(current_conversation_id.get())
            if self._surface_recorder is not None
            else {}
        )
        if step == self._answer_step:
            answer_label = plan_labels.get(step)
            self._answer_detail = (
                cut_at_word(answer_label, LINE_DETAIL_CAP)
                if event.complete and answer_label
                else None
            )
        if event.duration_ms is not None:
            duration_ms = event.duration_ms
        elif opened is not None:
            duration_ms = int((time.monotonic() - opened[3]) * 1000)
        else:
            duration_ms = 0
        seq = self._conversation.next_seq()
        frames.append(
            ActivityStep(
                event="activity.step",
                seq=seq,
                step_id=self._wire_step_id(step, seq=seq),
                label=self._line_labels.setdefault(
                    step, step_label(event.verb, plan_labels.get(step))
                ),
                status=StepStatus.COMPLETE if event.complete else StepStatus.FAILED,
                tool=event.tool or None,
                duration_ms=duration_ms,
                detail=settled_detail(event) if event.complete else failed_detail(event),
                **self._plan_step(step),
            )
        )
        self._wire_step_ids.pop(step, None)
        self._line_labels.pop(step, None)
        return frames

    async def _drain_recorder(self) -> list[Any]:
        return await self._record_frames(self._take_records())

    def _take_records(self, marks: tuple[int, int | None] | None = None) -> list[ExecutorRecord]:
        """Every call recorded since the last drain, or those before `marks`."""
        conversation = current_conversation_id.get()
        executor_mark, surface_mark = marks if marks is not None else (None, None)
        records = list(self._recorder.drain(conversation, executor_mark))
        if self._surface_recorder is not None:
            # Every event takes the records before it, so in practice only one of the two has
            # records.
            records = [*self._surface_recorder.drain(conversation, surface_mark), *records]
        return records

    async def _record_frames(self, records: list[ExecutorRecord]) -> list[Any]:
        """Frames for `records`, after the update for a removal since the last drain. A removal
        stays owed until the batch is built in full, since a landing write that raises discards
        the batch.
        """
        removal = self._conversation.take_unreported_removal()
        try:
            return await self._drained_frames(records, removal=removal)
        except BaseException:
            if removal and not self._hold_removals:
                self._conversation.mark_removal_unreported()
            raise

    async def _drained_frames(self, records: list[ExecutorRecord], *, removal: bool) -> list[Any]:
        """`removal` is whether the drain took a removal no frame reported."""
        plan_labels = (
            self._surface_recorder.step_labels(current_conversation_id.get())
            if self._surface_recorder is not None
            else {}
        )
        frames: list[Any] = self._close_starting() if records else []
        # The removal stays held until every write below returned, since one that raises discards
        # these frames.
        if removal:
            if self._hold_removals:
                self._removal_held = True
            else:
                frames.extend(self._composition_update())
        releases = any(
            record.land and isinstance(record.result.get("component"), dict) for record in records
        )
        if releases:
            frames.extend(self._held_removal())
        totals = await self._summed_frames(records)
        for record in records:
            if self._unshown(record):
                continue
            seq = self._conversation.next_seq()
            step_id = self._wire_step_id(record.step_id, seq=seq)
            refused = record.result.get("outcome") == "refusal"
            component = record.result.get("component")
            created: ComponentCreated | None = None
            if isinstance(component, dict):
                # `McpExecutor` refuses a card that fails this contract. A bare executor's is logged
                # and left off.
                plan = self._plan_of(record)
                placeholder = (
                    self._coming.pop(record.chart_entry, None)
                    if record.chart_entry is not None
                    else None
                )
                try:
                    created = component_created(
                        component, step_id=step_id, plan=plan, placeholder_id=placeholder
                    )
                except ValidationError as fault:
                    log_unreadable_card(
                        logger, component, fault, where="record_frames", frame=step_id
                    )
            frames.append(
                ActivityStep(
                    event="activity.step",
                    seq=seq,
                    step_id=step_id,
                    label=record_label(record, plan_labels),
                    status=StepStatus.FAILED if refused else StepStatus.COMPLETE,
                    tool=record.tool,
                    duration_ms=record.duration_ms,
                    detail=refused_detail(record) if refused else record_detail(record),
                    produced=(
                        StepProduced(
                            component_id=component["component_id"],
                            revision=component["revision"],
                        )
                        if isinstance(component, dict) and created is not None
                        else None
                    ),
                    **self._plan_step(record.step_id),
                )
            )
            if isinstance(component, dict) and created is not None:
                # The route refuses a change of a card off the canvas.
                lands = record.land and self._conversation.auto_add
                card = (
                    self._changeable_card(
                        component,
                        record.card_lineage,
                        created=created,
                        intent=record.args.get("intent"),
                        total=totals.get(id(record)),
                    )
                    if lands
                    else None
                )
                frames.extend(
                    await self._component_frames(
                        component,
                        land=record.land,
                        intent=record.args.get("intent"),
                        created=created,
                        write_token=record.write_token,
                        card_lineage=record.card_lineage,
                        unit_card=card,
                        plan=plan,
                        part=record.part,
                    )
                )
        if releases:
            self._removal_held = False
        return frames

    async def _summed_frames(
        self, records: Sequence[ExecutorRecord]
    ) -> dict[int, SummedFrame | None]:
        """The sum each landing card rests on, by the record's `id`. A read past the shared deadline
        reads as no sum.
        """
        if not self._conversation.auto_add:
            return {}
        reads = {
            id(record): asyncio.ensure_future(read_summed_frame(record.card_lineage))
            for record in records
            if record.land and isinstance(record.result.get("component"), dict)
        }
        if not reads:
            return {}
        _, late = await asyncio.wait(reads.values(), timeout=SUMMED_READ_DEADLINE_S)
        for read in late:
            read.cancel()
        if late:
            await asyncio.gather(*late, return_exceptions=True)
            logger.warning(
                "studio stream: %d of %d sum reads missed the %.1f s deadline, so "
                "their cards offer no change",
                len(late),
                len(reads),
                SUMMED_READ_DEADLINE_S,
            )
        return {key: None if read in late else read.result() for key, read in reads.items()}

    def _record_of(self, component: Mapping[str, Any]) -> CardRecord:
        return self._records.get(str(component.get("component_id")), NO_RECORD)

    def _changeable_card(
        self,
        component: dict[str, Any],
        lineage: CardLineage | None,
        *,
        created: ComponentCreated,
        intent: Any = None,
        total: SummedFrame | None = None,
    ) -> UnitCard | None:
        """The `UnitCard` of a card that can change. A card cut to its largest members is kept too,
        so a revise reads it as cut.
        """
        c = self._conversation
        blocks = ConversationBlocks(c.turn.specs, c.turns, definitions=c.held_definition)
        card = unit_card(component, lineage, blocks, total=total)
        if card is None:
            return None
        card = replace(card, left_out=self._left_out.get(str(component.get("component_id"))))
        block = blocks.get(card.spec_id)
        card = encoded(
            card,
            block,
            intent=intent,
            cut=self._record_of(component).title is not None,
            component=component,
        )
        currencies = c.held_currencies()
        created.unit_change = card_unit_change(card, block, currencies=currencies)
        fact_summary = component.get("fact_summary")
        created.card_changes = card_changes(
            card, block, fact_summary=fact_summary, places=self._places
        )
        kept = kept_card(card, block, fact_summary=fact_summary, currencies=currencies)
        return card if kept else None

    async def _component_frames(
        self,
        component: dict[str, Any],
        *,
        land: bool,
        created: ComponentCreated,
        intent: dict[str, Any] | None = None,
        write_token: str | None = None,
        card_lineage: CardLineage | None = None,
        unit_card: UnitCard | None = None,
        plan: PlanLink | None = None,
        part: str | None = None,
    ) -> list[Any]:
        """Frames for `component`, whose `component.created` is `created`.

        With `land`, the block is written before its frames go out. A held card, or a bare
        executor's, sends `component.created` alone, and a card that does not land keeps its token
        for the closing write and stores no lineage.
        """
        created.seq = self._conversation.next_seq()
        if not land:
            if write_token:
                self._conversation.write_tokens[created.component_id] = write_token
            return [created]
        landed = await self._land(
            component,
            intent=intent,
            write_token=write_token,
            card_lineage=card_lineage,
            unit_card=unit_card,
            plan=plan,
            part=part,
        )
        if landed != "created":
            return [created]
        # Read with no await since the landing, so this is the manifest it wrote.
        return [created, *self._composition_update()]

    async def _land(
        self,
        component: dict[str, Any],
        *,
        intent: dict[str, Any] | None,
        write_token: str | None,
        card_lineage: CardLineage | None = None,
        unit_card: UnitCard | None = None,
        plan: PlanLink | None = None,
        part: str | None = None,
    ) -> Literal["created", "held"]:
        """Land the card inside the store's card write, so its block, entry, write token and lineage
        commit together.
        """
        key = current_conversation_key.get()
        assert key is not None, "a card lands only inside a conversation's stream"

        def land(work: ConversationState) -> Literal["created", "held"]:
            if write_token:
                work.write_tokens = {
                    **work.write_tokens,
                    str(component["component_id"]): write_token,
                }
            return state_land_component(
                work,
                component,
                intent=intent,
                unit_card=unit_card.as_json() if unit_card is not None else None,
                lineage=card_lineage,
                plan=plan,
                part=part,
                record=self._record_of(component),
            )

        return await self._recorder.store.change_canvas(
            *key, land, lineage=card_lineage, landed=lambda landed: landed == "created"
        )

    def _release_removal(self) -> list[CompositionUpdated]:
        """One `composition.updated` for every removal held. It has the live canvas, since the
        client renders every update and an older manifest would undo a `/composition` edit on
        screen.
        """
        frames = self._held_removal()
        self._removal_held = False
        return frames

    def _held_removal(self) -> list[CompositionUpdated]:
        """The same frame, leaving the removal held."""
        return self._composition_update() if self._removal_held else []

    def release_removal(self) -> list[CompositionUpdated]:
        """What a stream with `hold_removals` still owes as the segment ends. Without it, an
        unreported removal stays marked for the turn's next stream.
        """
        if not self._hold_removals:
            return []
        if self._conversation.take_unreported_removal():
            self._removal_held = True
        return self._release_removal()

    def _composition_update(self) -> list[CompositionUpdated]:
        """The `composition.updated` frame for the stored manifest. A revision below one already
        sent did not come from the store, so it is logged and not sent, since a client renders
        every update.
        """
        manifest = self._conversation.composition
        if manifest is None:
            return []
        if manifest.revision < self._sent_revision:
            logger.error(
                "composition.updated withheld: revision %d is below revision %d, which "
                "this stream already sent",
                manifest.revision,
                self._sent_revision,
            )
            return []
        self._sent_revision = manifest.revision
        return [
            CompositionUpdated(
                event="composition.updated", seq=self._conversation.next_seq(), manifest=manifest
            )
        ]

    def _interrupt_frames(self, pause: Paused) -> list[Any]:
        self.paused = True
        return pause_frames(self._conversation, pause, surface_recorder=self._surface_recorder)

    def _step(
        self, step_id: str | None, label: str, status: StepStatus, **extra: Any
    ) -> ActivityStep:
        """With no `step_id`, a fresh one is minted from the frame's `seq`."""
        seq = self._conversation.next_seq()
        return ActivityStep(
            event="activity.step",
            seq=seq,
            step_id=step_id or self._wire_step_id(None, seq=seq),
            label=label,
            status=status,
            **extra,
        )

    def _failed_step(
        self,
        key: tuple[str, str],
        frame: ActivityStep,
        *,
        correction: CorrectionKey | None = None,
    ) -> ActivityStep:
        """Keep a failed step for the same call to recover, or for any later call under
        `correction`.
        """
        step = (frame.step_id, frame.label, frame.tool)
        if correction is not None:
            self._retries.uncorrected.setdefault(correction, []).append((self._calls, step))
        else:
            self._retries.failed.setdefault(key, []).append(step)
        return frame

    def _recover(
        self, *keys: tuple[str, str], corrected: Sequence[FailedStep] = ()
    ) -> list[ActivityStep]:
        """Studio keeps a step's latest status, so the failed line settles instead of standing
        beside the answer.
        """
        steps = [*corrected, *(step for key in keys for step in self._retries.failed.pop(key, []))]
        return [
            self._step(step_id, label, StepStatus.COMPLETE, tool=tool, detail=_RECOVERED)
            for step_id, label, tool in steps
        ]

    def _unshown(self, record: ExecutorRecord) -> bool:
        """A refused write sent once more, or a call that was not refused and that an agent tool's
        line already stands for.
        """
        if record.superseded:
            return True
        return (
            record.step_id is None
            and record.tool in UNSHOWN_RECORDED_TOOLS
            and record.result.get("outcome") != "refusal"
        )

    def _agent_status(self, event: AgentStatus) -> list[ActivityStep]:
        """A plan hand-back with no plan shows the failed step first."""
        self._final_text = ""
        self._narration = []
        self._unanswered = []
        frames: list[ActivityStep] = []
        if event.text == ORCHESTRATOR_PLAN_FAILED_STATUS:
            frames.extend(self._close_status())
            failure = event.failure if isinstance(event.failure, Mapping) else {}
            detail = failure_detail({key: failure.get(key) for key in ("code", "fix")})
            frames.append(
                self._failed_step(
                    _PLAN_MADE, self._step(None, _PLAN_FAILED, StepStatus.FAILED, detail=detail)
                )
            )
        # A plan hand-back keeps the line the execute node's end opened.
        frames.extend(self._open_status(event.text))
        return frames

    def _agent_text(self, text: str) -> list[Any]:
        """A held removal's update never goes out between deltas."""
        if not text:
            return []
        frames: list[Any] = [*self._close_status(), *self._narration_break()]
        self._streamed_text = True
        self._final_text += text
        frames.append(
            MessageDelta(event="message.delta", seq=self._conversation.next_seq(), text=text)
        )
        return frames

    def _narration_break(self) -> list[MessageDelta]:
        """Keeps the deltas adding up to the narration `closing_frames` joins."""
        if self._streamed_text or self._final_text or not self._narration:
            return []
        return [MessageDelta(event="message.delta", seq=self._conversation.next_seq(), text="\n\n")]

    def _agent_response(self, parts: Sequence[types.Part]) -> list[Any]:
        frames: list[Any] = []
        text = "".join(part.text or "" for part in parts if part.text and not part.thought)
        if text and not self._streamed_text:
            frames.extend(self._close_status())
            frames.extend(self._narration_break())
            self._final_text += text
            frames.append(
                MessageDelta(event="message.delta", seq=self._conversation.next_seq(), text=text)
            )
        self._streamed_text = False
        calls = [part.function_call for part in parts if part.function_call is not None]
        self._unanswered = [(call.id or "", call.name or "") for call in calls]
        if calls:
            if self._final_text.strip():
                self._narration.append(self._final_text)
            self._final_text = ""
            # A skill read shows no step, so the line it ran under keeps running with a note.
            if any(call.name not in _SKILL_READS for call in calls):
                frames.extend(self._close_status())
            else:
                frames.extend(self._note_status(_READING_NOTE))
        for call in calls:
            name = call.name or ""
            args = call.args or {}
            self._calls += 1
            self._call_order[call.id or ""] = self._calls
            if name in _QUIET_CALLS:
                self._quiet_calls[call.id or ""] = (name, args)
                continue
            measure = (
                measure_of(self._conversation, args.get("spec_id")) if name == "fetch" else None
            )
            label = tool_call_label(name, args, measure)
            detail = call_detail(name, args, retries=self._retries, calls=self._calls)
            frame = self._step(None, label, StepStatus.RUNNING, tool=name, detail=detail)
            self._open_calls[call.id or frame.step_id] = (
                frame.step_id,
                label,
                args,
                time.monotonic(),
                detail,
            )
            frames.append(frame)
            if name == "make_charts":
                frame.coming = self._announce(call.id, frame.step_id, args) or None
                # A line that announces no card leaves it held, since no placeholder would fill the
                # gap.
                if frame.coming:
                    frames.extend(self._release_removal())
        return frames

    def _announce(
        self, call_id: str | None, step_id: str, args: Mapping[str, Any]
    ) -> list[ComingCard]:
        """An entry whose type or title does not read is left out with its index kept, and so is
        every entry of a call with no id, whose cards no record ties to it.
        """
        if not call_id:
            return []
        coming = []
        for index, chart in enumerate(asked_charts(args)[:MAX_CHARTS_PER_CALL]):
            if not isinstance(chart, Mapping):
                continue
            kind, title = chart.get("type"), chart.get("title")
            # The arguments are the model's, read before the tool validates them.
            if not isinstance(kind, str) or kind not in CHART_TYPES or not isinstance(title, str):
                continue
            placeholder = f"{step_id}.{index}"
            self._coming[(call_id, index)] = placeholder
            coming.append(ComingCard(placeholder_id=placeholder, type=kind, title=title))
        return coming

    def _answered(self, answers: Sequence[types.FunctionResponse]) -> list[types.FunctionResponse]:
        """The answers of the latest response's calls, in call order. Pydantic AI answers every call
        but a deferred one, and a call is deferred only on a hand-off it recorded, so that record
        stands for its answer. An answer to no call of the response is the hand-back a resumed
        run opens on.
        """
        by_id = {answer.id or "": answer for answer in answers}
        responses = []
        for call_id, name in self._unanswered:
            if call_id in by_id:
                responses.append(by_id[call_id])
            elif name in HAND_OFF_EDGES:
                responses.append(
                    types.FunctionResponse(
                        id=call_id, name=name, response={HANDED_OFF: HAND_OFF_EDGES[name]}
                    )
                )
        self._unanswered = []
        return responses

    async def _agent_answers(
        self, responses: list[types.FunctionResponse], records: list[ExecutorRecord]
    ) -> list[Any]:
        frames: list[Any] = await self._record_frames(records)
        # (tool, arguments, result, failed, the call's running detail unless its step failed).
        read: list[tuple[str, dict[str, Any], dict[str, Any], bool, str | None]] = []
        planned: str | None = None
        handed_off: str | None = None
        for response in responses:
            # A refused or failed hand-off leaves the model to answer, and that text shows.
            answer = response.response or {}
            if answer.get(HANDED_OFF):
                handed_off = str(answer[HANDED_OFF])
            # A failure's reason is written for the model, so its line shows its code's sentence.
            failed = "error" in answer or "refusal" in answer
            order = self._call_order.pop(response.id or "", 0)
            quiet = self._quiet_calls.pop(response.id or "", None)
            if quiet is not None:
                name, args = quiet
                if name == "plan" and not failed:
                    planned = asks_detail(args)
                if failed and asks_correction(answer):
                    self._retries.held.setdefault(correction_key(name, args), []).append(
                        (self._calls, answer_failure(answer))
                    )
                elif failed:
                    frames.append(
                        self._failed_step(
                            retry_key(name, args),
                            self._step(
                                None,
                                tool_call_label(name, {}),
                                StepStatus.FAILED,
                                tool=name,
                                detail=answer_failure(answer),
                            ),
                        )
                    )
                else:
                    corrected = self._retries.corrected(correction_key(name, args), order)
                    frames.extend(self._recover(retry_key(name, args), corrected=corrected))
                continue
            opened = self._open_calls.get(response.id or "")
            if opened is None:
                continue
            if response.name == "make_charts":
                # The placeholders no card named end with the line.
                self._coming = {
                    key: value for key, value in self._coming.items() if key[0] != response.id
                }
            step_id, label, args, started, running = opened
            if failed:
                status, detail = StepStatus.FAILED, answer_failure(answer)
            else:
                status, detail = call_outcome(response.name or "", args, answer)
            # Studio closes a `pending` line only on a frame with a duration.
            timed = (
                {"duration_ms": int((time.monotonic() - started) * 1000)}
                if status is StepStatus.PENDING
                else {}
            )
            frame = self._step(step_id, label, status, tool=response.name, detail=detail, **timed)
            key = retry_key(response.name or "", args)
            charted = response.name == "make_charts"
            to_correct = charts_to_correct(args, answer) if charted else frozenset()
            if status is StepStatus.FAILED and to_correct:
                self._retries.unredrawn.append(
                    (self._calls, to_correct, (step_id, label, response.name))
                )
                frames.append(frame)
            elif status is StepStatus.FAILED:
                correction = correction_key(response.name or "", args)
                frames.append(
                    self._failed_step(
                        key, frame, correction=correction if asks_correction(answer) else None
                    )
                )
            else:
                frames.append(frame)
                if status is StepStatus.COMPLETE:
                    corrected = self._retries.corrected(
                        correction_key(response.name or "", args), order
                    )
                    if charted:
                        corrected += self._retries.redrawn(args, order)
                    frames.extend(self._recover(key, corrected=corrected))
            if response.name in READING_STAGES:
                kept = None if status is StepStatus.FAILED else running
                read.append((response.name or "", args, answer, failed, kept))
        if not responses:
            return frames
        if handed_off == "plan":
            # The planner node opens this same line, which keeps it running through the hand-off.
            frames.extend(self._open_status(WORKING_ON_PLAN, detail=planned))
        elif handed_off is None:
            responded = {response.name or "" for response in responses}
            frames.extend(self._reading_status(read, records, responded))
        frames.extend(self._end_note())
        return frames

    def _reading_status(
        self,
        read: list[tuple[str, dict[str, Any], dict[str, Any], bool, str | None]],
        records: list[ExecutorRecord],
        responded: set[str],
    ) -> list[ActivityStep]:
        """The status line the agent's next model call runs under. A batch of skill reads alone
        opens none.
        """
        names = {name for name, *_ in read}
        stage = next((stage for stage in READING_STAGES if stage in names), None)
        if stage is None:
            if "explain_dfo" in responded:
                return self._open_status(READING_ABOUT_DFO)
            if "sources" in responded:
                return self._open_status(READING_DFO_HOLDINGS)
            if responded - _SKILL_READS:
                return self._open_status(WORKING_OUT_NEXT_STEP)
            return []
        results = [
            (args, answer, failed) for name, args, answer, failed, _ in read if name == stage
        ]
        if stage == "make_charts":
            label = READING_LABELS[stage]
            detail = next(
                (running for name, *_, running in read if name == stage and running), None
            )
        elif stage == "fetch":
            label, detail = looking_at(
                self._conversation, results, records, surface_recorder=self._surface_recorder
            )
        elif stage == "search":
            label = READING_LABELS[stage]
            limits = (search_limits(answer) for _, answer, failed in results if not failed)
            detail = "; ".join(limit for limit in limits if limit)
        elif stage == "recall" and all(is_canvas_listing(stage, args) for args, *_ in results):
            label, detail = READING_CANVAS, None
        else:
            label, detail = READING_LABELS[stage], None
        return self._open_status(label, detail=detail[:STEP_DETAIL_CAP] if detail else None)

    async def finish(self, *, new_question: str | None = None) -> list[Any]:
        """Frames that close a segment that ran to the end of its events.

        The code's notes follow an answer as a last `message.delta`, so the deltas add up to
        `message.complete`. The turn record keeps them apart, so a later turn's model reads the
        answer alone. A turn whose agent closed with no text after drawing cards is answered by its
        cards, with the text streamed beside its calls as the reply.

        `new_question` is the user's words on a plan card when the planner read them as a different
        question, for the client to send as the next turn.
        """
        frames: list[Any] = [
            *self._take_restored(),
            *await self._drain_recorder(),
            *self._close_status(),
        ]
        # A held refusal no later call corrected is a failed step after all.
        frames.extend(
            self._step(None, tool_call_label(tool, {}), StepStatus.FAILED, tool=tool, detail=detail)
            for (tool, _), held in self._retries.held.items()
            for _, detail in held
        )
        self._retries.held.clear()
        if self.paused:
            return frames
        closing, self._final_text = closing_frames(
            self._conversation,
            final_text=self._final_text,
            narration=self._narration,
            new_question=new_question,
        )
        return [*frames, *closing]


_PLAN_FAILED = "No plan could be made"

_RECOVERED = "This worked on a later try."
# A later plan made recovers a hand-back with no plan.
_PLAN_MADE = ("plan", "made")


# Calls that show only when they fail.
_QUIET_CALLS = frozenset({"plan", "get_skill"})
_SKILL_READS = frozenset({"get_skill"})
# No planner sends `propose_plan` or `reject_plan`. They stay so a stored conversation with them
# reads.
_PLAN_CALLS = frozenset({PROPOSE_PLAN, "reject_plan", PLAN_NAME})


def _running_plan_call(names: Sequence[str]) -> int | None:
    """The place, among one response's calls, of the plan call that runs."""
    return next((place for place, name in enumerate(names) if name in _PLAN_CALLS), None)


def _minimal_plan_answer(answer: Mapping[str, Any]) -> dict[str, Any]:
    """With the code of the first problem it lists when it states none."""
    problems = answer.get("problems") or ()
    first = problems[0] if problems and isinstance(problems[0], Mapping) else {}
    return {"outcome": answer.get("outcome"), "code": answer.get("code") or first.get("code")}
