"""The turn's events and executor records, projected onto the v1 wire frames.

The translator reads the events a turn segment emits
(`harness.turn.loop.run_segment`'s `emit`): the loop's own
(`harness.turn.events`: a node done, the turn paused, the turn failed) and
the graph's nodes' (`harness.graph.events`). A pause carries its kind and
payload, which is everything `plan.proposed` / `elicitation.request` need,
and the wire interrupt id the loop minted for it.

Tool-call progress (`activity.step`, `component.created`) comes from the
`_RecordingExecutor` wrapper around the injected executor and the
`_RecordingSurface` wrapper around the tool surface: the graph's nodes make
their calls in-node, so the recorders capture each call as it happens. Each
event the segment emits takes the calls recorded before it
(`_EventRecords`, `_Translator.translate_recorded`), so a stream that falls
behind the segment shows each call where it happened. A result carrying a `"component"` member becomes a
`component.created` frame and a composition update.

While a plan step runs, `execute` emits the executor's report of the
step's start and each progress report the call sends (`StepProgress`),
which becomes a `running` `activity.step` whose `detail` gives the step's
place on the plan card and then the report's message or the card row's
description (`_plan_step_detail`). A stream that falls behind keeps only
each step's latest report. A plan step keeps one wire `step_id` from its
first report to its final `complete` or `failed` frame, so the Activity
feed holds one line per step and updates it in place. A step whose line is
still running when the execute node finishes, with no record to close it,
closes there as failed.

The planner node has no such recorder: its work happens inside a
`PlannerModel`'s own model round trips, not through the tool surface. It
emits each model response as it arrives and each response's answers once
they are in (`PlannerResponse`, `PlannerAnswers`), so each call it makes
becomes a status line ("Checking the plan against the data", "Reworking the
draft", ...) the moment it happens, after the "Working on a plan" line the
node opens as a draft starts (`PlannerStarted`). One status line runs at a
time; the next one, the plan card, a pause or the segment's end completes
it.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, cast, get_args

from common.mcp_telemetry import WRITE_TOKEN_KEY
from common.period_note import period_note
from common.refusal import refusal_code
from common.telemetry import record_event, record_span
from compiler.arguments import step_verb
from compiler.surface import (
    ProgressCallback,
    ToolCallResult,
    ToolSchema,
    ToolSurface,
    ToolSurfaceUnavailableError,
    transient,
)
from data_mcp.catalogue_counts import COUNTS_UNAVAILABLE
from executor.artifacts import declared_ranked_before_limit
from executor.outcomes import RefusalKind
from executor.run import RESULT_RECEIVED, current_step_id
from google.genai import types
from orchestrator.run import ModelResponded, TextDelta, ToolsAnswered
from planner.minimal.declaration import NOT_RUN, PLAN_NAME
from planner.phrasing import entities_phrase
from planner.plan import PLAN_STATE_KEY, DatasetRequirement, Decision
from planner.plan import Plan as PlannerPlan
from planner.pydantic_agent import PlannerAnswers, PlannerResponse
from planner.tool_results import Outcome, ProblemCode
from planner.tools import PROPOSE_PLAN
from pydantic import ValidationError
from submission.service import SEARCH_DEFAULT_RATIONALE

from harness import plan_display
from harness.card_unit import (
    ConversationBlocks,
    SummedFrame,
    UnitCard,
    card_changes,
    card_unit_change,
    encoded,
    kept_card,
    read_summed_frame,
    unit_card,
)
from harness.chart_binding import MAX_CHARTS_PER_CALL
from harness.conversation import current_conversation_id, current_conversation_key
from harness.fatal_codes import stated_refusal, wire_error
from harness.graph.events import AgentStatus, GraphEvent, PlannerStarted, StepProgress
from harness.graph.interfaces import Executor
from harness.graph.orchestrate import HAND_OFF_EDGES
from harness.graph.state import (
    APPROVE_PAUSE,
    ORCHESTRATOR_PLAN_FAILED_STATUS,
    ORCHESTRATOR_PLAN_RAN_STATUS,
    PlanStepRef,
    card_unit_offers,
)
from harness.graph.switch import APPLY_CHOICE_STEP_TOOL
from harness.mcp_client import _manifest_summary
from harness.orchestrator_tools import HANDED_OFF, current_chart_entry, cut_cards
from harness.provenance import (
    CARD_FRAME_KEY,
    CARD_LINEAGE_KEY,
    CardLineage,
    ProvenanceStore,
    manifest_with_stat_vars,
    retrieval_frame_ref,
)
from harness.scope_choices import REASON_COPY
from harness.seeds import SEED_STEP_TOOL, SEEDS_STEP_ID
from harness.sentences import DROPPED_REASON, MAX_SENTENCE_CHARS, failure_sentence
from harness.studio_state import (
    SET_ASIDE_REPLY,
    ConversationState,
    _PendingChoice,
    _PendingInterrupt,
    _PendingOption,
    _PendingQuestion,
    _wire_id,
)
from harness.studio_state import (
    land_component as state_land_component,
)
from harness.studio_store import StudioStore, keep_turn_records
from harness.switch_outcome import offered_slots
from harness.tool_contracts import HarnessCode, harness_refusal
from harness.turn.events import NodeDone, Paused, TurnEvent, TurnFailed
from harness.turn_records import (
    basis_line,
    chip_kept,
    held_back_line,
    loose_match_notes,
    projection_chip,
    scope_chips,
)
from harness.unit_offer import (
    offers_another_unit,
    row_units,
    unit_option_id,
    unit_words,
    whole_unit_options,
    whole_units,
)
from harness.wire import (
    ActivityStep,
    ApplyChoiceSuggestion,
    ClientFeature,
    ComingCard,
    ComponentCreated,
    CompositionUpdated,
    Done,
    ElicitationInput,
    ElicitationOption,
    ElicitationQuestion,
    ElicitationRequest,
    ErrorCode,
    ErrorFrame,
    MessageComplete,
    MessageDelta,
    PlanAction,
    PlanApproved,
    PlanApprovedChoice,
    PlanApprovedStep,
    PlanAsk,
    PlanDecision,
    PlanDecisionOption,
    PlanLink,
    PlanMoved,
    PlanOperation,
    PlanProposed,
    PlanRequirement,
    PlanStep,
    PlanSwitchFailed,
    PlanVersioned,
    RetryMode,
    StepProduced,
    StepStatus,
    Suggestions,
    ToolError,
    UnitOffer,
    component_created,
    log_unreadable_card,
)

logger = logging.getLogger(__name__)

# How long a drain waits, in all, for the recipes of the sums its landing
# cards rest on (`read_summed_frame`), read together. A recorded read of a
# derived frame's manifest took 0.14 to 0.95 s. A card whose read misses it
# is stored and sent as resting on no sum, with no `UnitCard`, so it offers
# no years, places or unit change for as long as it stays on the canvas, since
# no later read builds one.
SUMMED_READ_DEADLINE_S = 4.0

# The bound on a recorded refusal's `message` and on a running line's detail.
# Large enough to hold a real over_ceiling/member_cardinality refusal whole,
# including the advice sentence at the end that says scope cannot narrow it.
_STEP_DETAIL_CAP = 400

# The bound on every running detail the harness composes (a plan step's
# `_plan_step_detail`, the asks a plan is drafted for, the charts being
# drawn, the words a search looks for, the label of the step that gives a
# plan's answer). The chat's status line shows about 43 characters of it on
# one line, so each detail leads with its point.
_LINE_DETAIL_CAP = 110

# The bound on the facts a `sources` read or a catalogue search shows as a
# step's detail, which the Studio UI renders and the turn stores. Facts are
# kept whole, the counts sentence and the named dataset's first.
_FACTS_DETAIL_CAP = 1200
_FACT_SEPARATOR = " \u00b7 "

# What a running status line shows while a skill read runs beside it, for
# the agent's and the planner's reads alike. The skill's id and description
# are written for the model and stay off the wire.
_READING_NOTE = "reading a method note"


# The graph's planner states `resolved_by` as planner_default/user
# (`planner.plan.ResolvedBy`); the wire vocabulary is default/user.
_RESOLVED_BY_TO_WIRE = {"planner_default": "default", "user": "user"}

# The line a `propose_plan` call opens and its response closes. The call
# runs the translation (`planner.tools.propose_and_translate`), so
# the line's duration covers it. The label stays generic: a call's arguments
# are a patch on the recorded plan, so they name only the datasets the patch
# changes, and the recorded plan is not yet the one being checked. The
# closing frame's `detail` names the recorded plan's data (`_data_phrase`),
# which Studio shows as the line's summary.
_CHECKING = "Checking the plan against the data"

# The line a refused `propose_plan` opens while the planner redrafts, and the
# Activity detail for the refusal's code. The refusal's own message names
# plan fields, so only the code reaches the wire, and a code not listed
# here leaves the line without a detail.
_REWORKING = "Reworking the draft"
_REWORK_REASONS = {
    ProblemCode.INVALID_PLAN: "a step didn't fit the plan's rules",
    ProblemCode.INVALID_ARGUMENTS: "a step didn't fit the plan's rules",
    ProblemCode.OPERATION_UNSUPPORTED: "a step asked for something the tools can't do",
    ProblemCode.PLAN_NOT_DRAFT: "the draft was out of date",
}

# The line from the planner's start, or the agent's hand-off to it, until
# its first call.
_WORKING_ON_PLAN = "Working on a plan"

# The line from an approved plan's `approve` event until its first step
# reports, which covers the executor's start.
_STARTING_PLAN = "Starting the plan"

# The Activity feed's labels for a tool's calls, by the verb an analysis call
# computes (`compiler.arguments.step_verb`) and by name for any other tool, so a
# `compare` adding its sides reads as `sum_of`. A plan step's line takes the
# plan's own label for that step instead (`_RecordingSurface.step_labels`); this
# is the fallback when the plan named none, such as a plan proposed before step
# labels were kept.
_TOOL_LABELS = {
    "get_data": "Fetching data",
    "aggregate": "Combining values",
    "compare": "Comparing",
    "growth": "Calculating growth",
    "rank": "Ranking",
    "share_of": "Calculating shares",
    "quotient_of": "Dividing values",
    "sum_of": "Adding values",
    "filter": "Filtering data",
    "join": "Joining data",
    "resolve_anchor": "Finding the latest year",
    "describe_frame": "Checking data",
    "describe_component": "Reading a card",
    "write_component": "Adding a chart",
    SEED_STEP_TOOL: "Receive the datasets from Search",
    APPLY_CHOICE_STEP_TOOL: "Count your choice",
}
# A tool with no label above is never shown by its machine name.
_UNNAMED_TOOL_LABEL = "Working on your request"

# What a failed seed step says in place of its code's sentence. A seed is
# taken before the agent runs, and a turn that keeps none starts from the
# question with no word of the datasets the user brought: this line is where
# the user learns it.
_SEEDS_UNUSED = (
    "The datasets from Search could not be used, so the answer starts from your question"
)
_SEED_UNUSED = "This Search result was left out"


def failure_detail(failure: Mapping[str, Any]) -> str:
    """The sentence a user reads for `failure`, a refusal or a tool's failed
    answer: the one `harness.sentences.failure_sentence` gives its `code`,
    `retry_mode` and `fix`. Its `message`, which is written for the model,
    stays out of the sentence."""
    fix = failure.get("fix")
    return failure_sentence(
        failure.get("code"), failure.get("retry_mode"), fix if isinstance(fix, Mapping) else None
    )


def _timeout_refusal(conversation: ConversationState, *, tool: str, key: str) -> dict[str, Any]:
    """A synthetic refusal, in the same `{code, retry_mode, fix}` shape a
    real one carries, for an MCP call that hit its pinned timeout
    (`mcp_client._raise_call_tool_error` tags the exception with `timeout_tool`/
    `timeout_key`). `key` identifies the call itself -- tool plus its own
    arguments -- not just the tool: the first time THIS call times out in
    the conversation it is a genuine transient failure, worth the pinned
    wait, and so is a DIFFERENT call to the same tool timing out (that is
    evidence the service itself is slow). Only a repeat of the exact same
    call means the wait already bought nothing, so this says that instead
    of advising the same delay again.

    A `write_component` timeout is never advised a retry: the call was sent,
    so the platform may have stored the component, and repeating it can
    store a second draft."""
    repeat = key in conversation.timed_out_calls
    conversation.timed_out_calls.add(key)
    if tool == "write_component":
        return harness_refusal(
            code=HarnessCode.WRITE_UNCONFIRMED,
            message="write_component timed out after it was sent, so the component may exist",
        )
    return {
        "code": ErrorCode.TRANSIENT_UNAVAILABLE.value,
        "retry_mode": (RetryMode.DO_NOT_RETRY if repeat else RetryMode.RETRY_AFTER_DELAY).value,
        "fix": None,
        "message": f"{tool} timed out again; the earlier wait did not help"
        if repeat
        else f"{tool} timed out",
    }


# How long a client waits before retrying a stream that ended on a fault a
# retry may outlast: a stream-fatal frame of mode `retry_after_delay`.
STREAM_RETRY_AFTER_S = 30


def _stream_fatal(conversation: ConversationState, exc: Exception) -> ErrorFrame:
    """The stream-fatal error frame for `exc`, the error a turn ended on
    (`_fatal_frame`): the refusal it states, the MCP call whose pinned
    timeout it hit (`timeout_tool`/`timeout_key`, set by
    `mcp_client._raise_call_tool_error`), and whether a later attempt may not meet it
    (`compiler.surface.transient`)."""
    timeout_tool = getattr(exc, "timeout_tool", None)
    return _fatal_frame(
        conversation,
        refusal=getattr(exc, "refusal", None),
        timeout_tool=timeout_tool,
        timeout_key=getattr(exc, "timeout_key", None) or timeout_tool,
        transient=transient(exc),
    )


def closed_on_reply(
    conversation: ConversationState,
    text: str,
    *,
    suggestions: bool,
    say: bool = True,
    user_display: str | None = None,
    held_line: str | None = None,
) -> list[MessageComplete | Suggestions | Done]:
    """Record the turn closed on `text`, its reply, and return the frames
    that close its stream, numbered: `message.complete`, an empty
    `suggestions` when `suggestions`, and `done`. For a turn that runs no
    agent, such as an Edit Card or a declined plan. A reply that is not `say`
    is recorded and sent as no `message.complete`: the stream shows no text,
    and a state read gives the reply as empty. `user_display` is the line a
    state read shows as the user's message (`ConversationState.close_turn`).
    `held_line` (`harness.turn_records.held_back_line`) follows `text` in
    `message.complete` and is recorded under its own key, so a later turn's
    model reads `text` alone as the reply."""
    conversation.turn_final_text = text
    conversation.close_turn(
        final_text=text, held_line=held_line, reply_shown=say, user_display=user_display
    )
    frames: list[MessageComplete | Suggestions | Done] = []
    if say:
        shown = f"{text}\n\n{held_line}" if held_line else text
        frames.append(
            MessageComplete(event="message.complete", seq=conversation.next_seq(), text=shown)
        )
    if suggestions:
        frames.append(Suggestions(event="suggestions", seq=conversation.next_seq(), items=[]))
    frames.append(
        Done(
            event="done",
            seq=conversation.next_seq(),
            trace_id=conversation.trace_id,
            composition=conversation.composition,
        )
    )
    return frames


def recorded_fatal(conversation: ConversationState, error: Mapping[str, Any]) -> ErrorFrame:
    """The stream-fatal error frame for a turn that closed on the error its
    cursor records (`harness.turn.loop.failure`), the frame `_stream_fatal`
    gives the exception it was recorded from."""
    timeout_tool = error.get("timeout_tool")
    return _fatal_frame(
        conversation,
        refusal=error.get("refusal"),
        timeout_tool=timeout_tool,
        timeout_key=error.get("timeout_key") or timeout_tool,
        transient=bool(error.get("transient")),
    )


def _fatal_frame(
    conversation: ConversationState,
    *,
    refusal: Mapping[str, Any] | None,
    timeout_tool: str | None,
    timeout_key: str | None,
    transient: bool,
) -> ErrorFrame:
    """A stream-fatal error frame. A resolver refusal keeps its real code
    when the wire grammar knows it (e.g. `capability_unavailable` on an
    identity-reproduction failure); a timed-out MCP call (`timeout_tool`,
    `timeout_key`) becomes its own synthetic refusal so a repeat of the
    exact same call stops being told to wait, and reaches the wire as
    `transient_unavailable` whatever its own code.

    A code the wire grammar has no member for, e.g.
    `executor.outcomes.RefusalKind.SURFACE_CHANGED`, which fires when a
    plan step's tool has changed since the plan was compiled, still
    honours the refusal's own `retry_mode` rather than defaulting to a
    transient one: `retry_after_delay` (or no `retry_mode` at all, for a
    `transient` error) becomes `transient_unavailable`, anything else
    becomes `capability_unavailable`, the closest true member, so a
    do-not-retry refusal is never told to the user as a reason to retry.

    An error that states no refusal reads as `internal_error`, not to be
    retried, unless it is `transient`, which reads as `raised` and
    `retry_after_delay`.

    The frame's `detail`, which Studio shows as the reply, is the sentence
    for the refusal's own code under the retry mode the frame states
    (`failure_detail`). The refusal's `fix.detail` and `message` are written
    for a model or an operator and stay in the log the caller writes, as the
    turn's trace id does. The conversation's record of the turn closes on
    the frame's code and detail, also when the turn's own close could not
    be written. The record holds the error the user saw, and whatever
    closes the turn later leaves it as it is.
    """
    if timeout_tool is not None:
        refusal = _timeout_refusal(conversation, tool=timeout_tool, key=timeout_key or timeout_tool)
    else:
        refusal = stated_refusal(refusal, transient=transient)
    error_code, retry = wire_error(refusal, timed_out=timeout_tool is not None)
    stated = refusal if refusal.get("code") else {**refusal, "code": HarnessCode.RAISED.value}
    detail = failure_detail({**stated, "retry_mode": retry.value})
    conversation.close_turn(
        final_text=conversation.turn_final_text or detail, error=error_code.value
    )
    return ErrorFrame(
        event="error",
        seq=conversation.next_seq(),
        error=ToolError(
            error=error_code,
            retry=retry,
            detail=detail,
            retry_after_seconds=STREAM_RETRY_AFTER_S
            if retry is RetryMode.RETRY_AFTER_DELAY
            else None,
        ),
    )


# What a user reads when a stream ends with its turn left as stored: the
# lease is another instance's, or its closing write did not commit
# (`harness.studio_stream`).
SEGMENT_LOST_DETAIL = failure_sentence(ErrorCode.TRANSIENT_UNAVAILABLE, RetryMode.RETRY_AFTER_DELAY)


# The arguments a call record leaves out: the write token, a grant the
# platform issued, and the card's frame, the executor's own hint that it
# strips before sending (`harness.mcp_client.McpExecutor`).
_UNRECORDED_ARGS = frozenset({WRITE_TOKEN_KEY, CARD_FRAME_KEY})


@dataclass
class _ExecutorRecord:
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]
    duration_ms: int
    # Which conversation's turn made the call (the request-scoped identity,
    # captured at call time). The wrapper is per-runner and SHARED across
    # conversations, whose turns run concurrently. An untagged queue let
    # one conversation's translator drain another's records.
    conversation: str
    # The step this record is for, read off `executor.run.current_step_id`
    # at call time: a plan step's id, or `None` for a call outside a plan,
    # such as an orchestrator tool's. Lets `_RecordingSurface.mark_step_failed`
    # find and amend the one record a step's post-call validation refused,
    # by identity rather than by position, and lets the translator give a
    # step's final frame the wire id its progress frames already used.
    step_id: str | None = None
    # Stamped by `_RecordingExecutor.land_component` right after the write
    # it belongs to returns (`make_charts`, `harness.orchestrator_tools`), for
    # a write the executor returned as drawn (`McpExecutor` refuses a stored
    # card it cannot read). Not a decision; the landing happens later, at
    # drain time, when
    # `_component_frames` reads it. `False` (its default) for every record
    # that never became a `land_component` call: a plan-step surface record,
    # or a write whose component failed validation.
    land: bool = False
    # The write token a create returned, taken off its result before anyone
    # reads it (`_RecordingExecutor._take_write_token`), for the stream's
    # owner to keep in the conversation with the card.
    write_token: str | None = None
    # The lineage of the frame a drawn card rests on, taken off its result
    # with the write token, which the card's write commits with the card.
    card_lineage: CardLineage | None = None
    # The `make_charts` call and chart entry a write drew, read off
    # `harness.orchestrator_tools.current_chart_entry` at call time; `None`
    # for a call outside `make_charts`.
    chart_entry: tuple[str, int] | None = None
    # Stamped with `land`: the plan step whose result the frame the card
    # draws was registered as, None for a frame registered outside a plan's
    # hand-back or one two steps gave (`harness.graph.state.frame_plan_ref`).
    plan_step: PlanStepRef | None = None


# The token of the segment the running task's calls belong to (`_Records.open`).
current_segment: ContextVar[object | None] = ContextVar("studio_segment", default=None)
# `_Records.append`'s mark for a record written with no segment check. Its one caller
# is `_RecordingSurface.mark_step_failed`, which closes a step that recorded no
# result. `harness.graph.execute._mark_masked_step_failed` calls it synchronously
# inside the execute node, which runs in its turn's segment: a cancelled node ends
# before the stream's owner closes the segment.
_IN_SEGMENT = object()


class _Records:
    """Records by conversation, in the order their calls finished: an
    append-only queue that the task running a segment fills and that the
    segment's stream owner alone drains (`take`). `count` is how many records
    a conversation has had appended, which an event carries
    (`_EventRecords`), so that the owner takes exactly the records made
    before it. The counts never start afresh while the segment's stream
    owner runs: an event still queued holds a count from before any drain,
    so a count reused after a drain emptied the queue would hand that
    event a record made after it. Once the owner ends, no event of the
    segment is left to drain, and `forget` drops the conversation's records
    and counts.

    A call is recorded under the segment it was made in: `open` starts a
    conversation's segment with a token of its own, which the task running it,
    and every task it spawns, carries (`current_segment`), and `forget` ends
    it. A call made under a token that is not the conversation's running one,
    such as a read an ended segment left running, or under none, is dropped on
    `append`, so it reaches no other segment's drain."""

    def __init__(self) -> None:
        self.items: list[_ExecutorRecord] = []
        self._appended: dict[str, int] = {}
        self._taken: dict[str, int] = {}
        # Each conversation's running segment, a token `open` makes and `forget` ends.
        self._segments: dict[str, object] = {}

    def open(self, conversation: str, segment: object) -> None:
        """Start `segment`, the token of the conversation's segment that begins."""
        self._segments[conversation] = segment

    def running(self, conversation: str) -> object | None:
        """The token of the conversation's running segment, None when none runs."""
        return self._segments.get(conversation)

    def append(self, record: _ExecutorRecord, *, segment: object = _IN_SEGMENT) -> None:
        """Append `record`, made under the token `segment`, unless that is not the
        conversation's running segment. A record appended with `_IN_SEGMENT` is not
        checked."""
        conversation = record.conversation
        if segment is not _IN_SEGMENT and (
            segment is None or self.running(conversation) is not segment
        ):
            logger.debug(
                "dropped a %s record of conversation %r made outside its running segment",
                record.tool,
                conversation,
            )
            return
        self.items.append(record)
        self._appended[conversation] = self._appended.get(conversation, 0) + 1

    def count(self, conversation: str) -> int:
        return self._appended.get(conversation, 0)

    def forget(self, conversation: str) -> None:
        """Drop this conversation's records and counts, and end its segment."""
        self.items = [record for record in self.items if record.conversation != conversation]
        self._appended.pop(conversation, None)
        self._taken.pop(conversation, None)
        self._segments.pop(conversation, None)

    def take(self, conversation: str, upto: int | None = None) -> list[_ExecutorRecord]:
        """This conversation's records, preserving order: every one, or the
        ones appended before its `upto`th."""
        mine = [record for record in self.items if record.conversation == conversation]
        taken = self._taken.get(conversation, 0)
        count = len(mine) if upto is None else max(0, min(len(mine), upto - taken))
        took = mine[:count]
        kept = {id(record) for record in mine[count:]}
        self.items = [
            record
            for record in self.items
            if record.conversation != conversation or id(record) in kept
        ]
        self._taken[conversation] = taken + count
        return took


def _raised_refusal(exc: BaseException) -> dict[str, Any]:
    """The refusal a failed step shows for a call that raised, with the
    exception's class and text as its message, or `cancelled` for one stopped
    mid-flight."""
    if isinstance(exc, asyncio.CancelledError):
        return {
            "code": ErrorCode.CANCELLED.value,
            "retry_mode": "do_not_retry",
            "fix": None,
            "message": "the call was stopped before it returned",
        }
    return {
        "code": HarnessCode.RAISED.value,
        "retry_mode": "retry_after_delay",
        "fix": None,
        "message": f"{type(exc).__name__}: {exc}"[:_STEP_DETAIL_CAP],
    }


class _RecordingExecutor:
    """Wraps the injected executor so every call becomes wire progress.

    The graph's nodes make their calls in-node and report no call as an
    event, so per-call progress comes from here. The wrapper is per-runner
    (the graph closes over it) while turns of DIFFERENT conversations run
    concurrently, so every record is tagged with the conversation that made
    it and drained by tag. Within one conversation the lock serialises turns
    and the graph runs nodes sequentially.

    `store` is where the translator writes the cards a drain lands.
    """

    def __init__(self, executor: Executor, *, store: StudioStore) -> None:
        self._executor = executor
        self._store = store
        self._records = _Records()

    @property
    def store(self) -> StudioStore:
        return self._store

    def land_component(
        self, component: dict[str, Any], *, plan_step: PlanStepRef | None = None
    ) -> None:
        """The synchronous stamping capability `make_charts` calls right after
        `write_component` returns, with no `await` in between. Stamps `land`
        onto this call's own recorded write (matched by identity: the record
        whose result carries this exact `component` object) so
        `_component_frames` can perform the landing later, at drain time.
        `plan_step`, the plan step the card's frame was registered from
        (`harness.graph.state.frame_plan_ref`), is stamped beside it.
        Never touches the conversation itself; a component with no matching
        record (this capability called directly, not through `__call__`
        first) leaves nothing to stamp and is silently a no-op."""
        if (record := self._record_for(component)) is not None:
            record.land = True
            record.plan_step = plan_step

    def _record_for(self, component: dict[str, Any]) -> _ExecutorRecord | None:
        """The latest record whose result carries this exact `component`
        object, matched by identity, or `None`."""
        for record in reversed(self._records.items):
            if record.result.get("component") is component:
                return record
        return None

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """Run the call and record it; a call that raises is recorded as failed, then re-raised.

        `BaseException`, so a call cancelled mid-flight (a sibling `seed`
        mint stopped by another's failure) closes its step too.
        """
        started = time.monotonic()
        segment = current_segment.get()
        try:
            result = await self._executor(tool=tool, args=args, on_progress=on_progress)
        except BaseException as exc:
            self._record(
                tool,
                args,
                {"outcome": "refusal", "refusal": _raised_refusal(exc)},
                started=started,
                segment=segment,
            )
            raise
        token = self._take_write_token(tool=tool, args=args, result=result)
        lineage = result.pop(CARD_LINEAGE_KEY, None)
        self._record(
            tool,
            args,
            result,
            started=started,
            write_token=token,
            card_lineage=lineage,
            segment=segment,
        )
        return result

    def record_step(
        self, *, tool: str, args: dict[str, Any], result: dict[str, Any], step_id: str
    ) -> None:
        """Record step `step_id`, work the caller did without calling the executor, with `result`.

        An optional capability `harness.graph`'s `seed` node probes for with
        `getattr`, as `make_charts` probes for `land_component`: the node
        resolves the seeds through data-mcp, off the executor, and refuses the
        ones it cannot use, and each of those still shows as a step.
        """
        self._record(
            tool,
            args,
            result,
            started=time.monotonic(),
            step_id=step_id,
            segment=current_segment.get(),
        )

    def _record(
        self,
        tool: str,
        args: dict[str, Any],
        result: dict[str, Any],
        *,
        started: float,
        step_id: str | None = None,
        write_token: str | None = None,
        card_lineage: CardLineage | None = None,
        segment: object | None,
    ) -> None:
        """Record one call; its step is `step_id`, or the current step when that is `None`.
        A call that began in `segment`, ended since (`_Records.forget`), is dropped."""
        self._records.append(
            _ExecutorRecord(
                tool=tool,
                args={key: value for key, value in args.items() if key not in _UNRECORDED_ARGS},
                result=result,
                duration_ms=int((time.monotonic() - started) * 1000),
                conversation=current_conversation_id.get(),
                step_id=step_id if step_id is not None else current_step_id.get(),
                write_token=write_token,
                card_lineage=card_lineage,
                chart_entry=current_chart_entry.get(),
            ),
            segment=segment,
        )

    def _take_write_token(
        self, *, tool: str, args: dict[str, Any], result: dict[str, Any]
    ) -> str | None:
        """Move a create's write token off `result`, before the record, the
        graph or the Edit Card route can read the result, into the call's
        record (`_ExecutorRecord.write_token`). The token is the grant
        `harness.studio_edit` needs to revise that component. The stream's
        owner keeps it in the conversation with the card. A successful
        create that returns no token is logged at error level, since that
        card is rebuilt as a new card on its next edit."""
        token = result.pop(WRITE_TOKEN_KEY, None)
        component = result.get("component")
        if not isinstance(component, dict):
            return None
        if not token:
            if tool == "write_component" and "component_id" not in args:
                logger.error(
                    "write_component created component_id=%r in conversation=%r with no "
                    "write token; its next edit will rebuild it as a new card",
                    component.get("component_id"),
                    current_conversation_id.get(),
                )
            return None
        return str(token)

    def write_token(self, component: dict[str, Any]) -> str | None:
        """The write token of the recorded write that returned `component`
        (matched by identity, as `land_component` matches), read without
        taking the record."""
        record = self._record_for(component)
        return record.write_token if record is not None else None

    def card_lineage(self, component: dict[str, Any]) -> CardLineage | None:
        """The frame lineage of the recorded write that returned `component`
        (matched by identity, as `write_token` matches)."""
        record = self._record_for(component)
        return record.card_lineage if record is not None else None

    def count(self, conversation: str) -> int:
        """How many records this conversation has had appended (`_Records`)."""
        return self._records.count(conversation)

    def drain(self, conversation: str, upto: int | None = None) -> list[_ExecutorRecord]:
        """Take (only) this conversation's records, preserving order: every
        one, or those appended before its `upto`th (`_Records.take`)."""
        return self._records.take(conversation, upto)

    def open_segment(self, conversation: str, segment: object) -> None:
        """Start the conversation's segment `segment` (`_Records.open`)."""
        self._records.open(conversation, segment)

    def release(self, conversation: str) -> None:
        """Drop this conversation's records and counts once its segment's
        stream owner has ended, and end the segment (`_Records.forget`)."""
        self._records.forget(conversation)


def _surface_call_outcome(tool: str, result: ToolCallResult) -> dict[str, Any]:
    """A `ToolCallResult` in the outcome grammar `_Translator._drain_recorder` reads.

    A successful `get_data` call's summary is its manifest's one line, the
    one a direct fetch shows (`harness.mcp_client._manifest_summary`), beside
    the `period_note` of its coverage (`common.period_note.period_note`)
    when there is one, as a direct fetch states it. Any other successful
    call has no summary, since its plan step's label already says what it
    did, and states the `rows` its result holds when its structured content
    counts them, as an analysis verb's does, with the `ranked_before_limit`
    of a limited ranking. The digest text is written for the model and names
    dcids and dimension keys, so it never becomes the summary.

    A refusal carries `code`, `retry_mode`, `fix` and `message`, read off
    `structured_content`, the machine-readable half of the result. The digest
    text serves only as the last-resort `message` for a refusal that carries
    no structured body at all (a fastmcp argument-validation error, which
    fails before the tool itself runs and so states nothing but the exception
    text). The refusal omits `origin` and `advice`, so it reads as
    unattributed; `McpExecutor._refusal_outcome` states both.
    """
    body: dict[str, Any] = result.structured_content or {}
    if not result.is_error and tool == "get_data":
        note = period_note(body.get("coverage") or {})
        return {
            "outcome": "ok",
            "frame_refs": [],
            "summary": _manifest_summary(body),
            **({"period_note": note} if note else {}),
        }
    if not result.is_error:
        counted: dict[str, int] = {}
        if isinstance(body.get("rows"), int):
            counted["rows"] = body["rows"]
        if (ranked := declared_ranked_before_limit(body)) is not None:
            counted["ranked_before_limit"] = ranked
        return {"outcome": "ok", "frame_refs": [], "summary": None, **counted}
    return {
        "outcome": "refusal",
        "refusal": {
            "code": refusal_code(body) or HarnessCode.UNSPECIFIED.value,
            "retry_mode": str(body.get("retry_mode") or "do_not_retry"),
            "fix": body.get("fix") if isinstance(body.get("fix"), dict) else None,
            "message": str(body.get("message") or result.text),
        },
    }


class _RecordingSurface:
    """Wraps a `ToolSurface` so every plan step becomes wire progress.

    Mirrors `_RecordingExecutor`: the `execute` node runs
    `executor.run.execute_approved_plan` against this wrapper instead of the
    bare `ToolSurface`, timing each `call_tool` and tagging the record with
    the conversation that made it, the same discipline `_RecordingExecutor`
    uses for the scripted `Executor`. `list_tools` passes straight
    through; only calls are wire progress.

    Two things beyond timing:

    - A `get_data` step's manifest is written into `provenance`
      (`harness.provenance.ProvenanceStore`), the same store
      `harness.mcp_client.McpExecutor._get_data` writes on the direct-fetch
      path, so a component assembled from a plan step's frame carries real
      provenance instead of being withheld for want of a manifest.
    - A call's own record is written the moment the call returns, before
      `executor.run._Run`'s post-call checks (shape, evidence, frame) can
      run on it, so a call that succeeded but was refused afterward would
      otherwise read "complete" forever. A call cut off by its step's
      budget never returns and writes no record at all. `mark_step_failed`
      lets the `execute` node correct the first and record the second once
      it has read the run's real outcome (`harness.graph`'s `execute` node
      looks it up via `getattr`).
    """

    def __init__(self, surface: ToolSurface, *, provenance: ProvenanceStore | None = None) -> None:
        self._surface = surface
        self._provenance = provenance
        self._records = _Records()
        # The latest approved plan's workflow step order, by conversation
        # (this wrapper is per-runner and shared across conversations, the
        # same reason `_records` is conversation-tagged). Read by
        # `_Translator._drain_recorder` to sort a wave's records back into
        # plan order before numbering them.
        self._step_order: dict[str, list[str]] = {}
        # The same plan's label for each step, by conversation: the Activity
        # feed names a plan step's line with it.
        self._step_labels: dict[str, dict[str, str]] = {}
        # The plan card's step each workflow step runs for, by conversation
        # (`plan_display.card_steps`). An Activity line names it as its plan step.
        self._card_steps: dict[str, dict[str, str]] = {}
        # When each plan step's call in flight started, by (conversation,
        # step id). A call that returns or fails takes its entry with it
        # (`_record`); a cancelled one leaves it for `mark_step_failed`.
        self._in_flight: dict[tuple[str, str], float] = {}

    async def list_tools(self) -> list[ToolSchema]:
        return await self._surface.list_tools()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        started = time.monotonic()
        segment = current_segment.get()
        step_id = current_step_id.get()
        if step_id is not None:
            self._in_flight[(current_conversation_id.get(), step_id)] = started
        try:
            result = await self._surface.call_tool(
                op=op, arguments=arguments, on_progress=on_progress
            )
        except ToolSurfaceUnavailableError as exc:
            # The call never reached the server, or its answer never came
            # back: with no `ToolCallResult` there is nothing for
            # `_surface_call_outcome` to read, but the attempt still
            # belongs on the Activity feed -- otherwise a transport failure
            # shows nothing at all while the executor retries or stops.
            self._record(
                op,
                arguments,
                {
                    "outcome": "refusal",
                    "refusal": {
                        "code": RefusalKind.TRANSPORT_FAILED.value,
                        "retry_mode": "retry_after_delay" if exc.retryable else "do_not_retry",
                        "fix": None,
                        "message": str(exc)[:_STEP_DETAIL_CAP],
                    },
                },
                started=started,
                segment=segment,
            )
            raise
        if self._provenance is not None and op == "get_data" and not result.is_error:
            manifest = await manifest_with_stat_vars(dict(result.structured_content or {}))
            result = result.model_copy(update={"structured_content": manifest})
            self._remember_manifest(manifest, requested_spec_id=arguments.get("spec_id"))
        self._record(
            op,
            arguments,
            _surface_call_outcome(op, result),
            started=started,
            segment=segment,
        )
        return result

    def _record(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        result: dict[str, Any],
        *,
        started: float,
        segment: object | None,
    ) -> None:
        """Record one finished call, which is no longer in flight, unless it began in
        `segment`, ended since (`_Records.forget`)."""
        conversation = current_conversation_id.get()
        step_id = current_step_id.get()
        if step_id is not None:
            self._in_flight.pop((conversation, step_id), None)
        self._records.append(
            _ExecutorRecord(
                tool=tool,
                args=dict(arguments),
                result=result,
                duration_ms=int((time.monotonic() - started) * 1000),
                conversation=conversation,
                step_id=step_id,
            ),
            segment=segment,
        )

    def _remember_manifest(
        self, manifest: dict[str, Any], *, requested_spec_id: Any = None
    ) -> None:
        """Write a successful `get_data` step's manifest into `provenance`,
        with the spec_id the step asked for when it is known.

        Through `ProvenanceStore.put_retrieval`, as `harness.mcp_client.McpExecutor
        ._get_data` writes it, so the two writers agree on where a manifest lives
        regardless of which path retrieved it.
        """
        assert self._provenance is not None  # guarded by the caller
        self._provenance.put_retrieval(
            conversation=current_conversation_id.get(),
            manifest=manifest,
            requested_spec_id=requested_spec_id if isinstance(requested_spec_id, str) else None,
        )

    async def restore_retrievals(self, results: Sequence[Mapping[str, Any]]) -> None:
        """Write each `get_data` result in `results` into `provenance` as
        `call_tool` writes a step's own, its long StatVar list read back
        first. A run carried on from its record (`harness.graph.resume`)
        passes the results it sealed its inputs from
        (`executor.ledger.RunLedger.retrievals`), so its frames rest on the
        same lineage as a run that never left its turn. A no-op when
        `provenance` was never given, and for a result whose lineage
        `provenance` already holds, as a run computed in this process does."""
        if self._provenance is None:
            return
        conversation = current_conversation_id.get()
        for result in results:
            held = self._provenance.get(conversation=conversation, **retrieval_frame_ref(result))
            if held is not None:
                continue
            self._remember_manifest(await manifest_with_stat_vars(dict(result)))

    def mark_step_failed(self, *, step_id: str, tool: str, code: str, detail: str) -> None:
        """Make `step_id`'s last record read failed.

        Amends the step's own complete record when it has one. Finds it by
        (conversation, step_id) -- read off `executor.run.current_step_id`
        at record time -- rather than by position, since the failing step's
        raw call is not always the most recently recorded one (a terminal
        step's `_answer_frame` check runs only after every step in the
        workflow has already made its own call).

        Otherwise records a failed call to `tool` when the step's last call
        never returned (its budget ran out mid-call) or the step recorded
        nothing at all, so the step's line still closes on the Activity
        feed. A step whose own last call already failed is left untouched:
        its last record already reads "refusal".

        `code` is the caller's own diagnosis of what refused the step
        (`harness.graph.execute._failed_step`'s `code`: a tool's own code when one
        called it, the specific `EvidenceIssueCode` when `check_evidence`
        raised it, `outcome.refusal.value` otherwise) -- never a fixed
        string, so the step's record names the actual check that fired
        instead of one generic label for every masked failure.
        """
        conversation = current_conversation_id.get()
        failed = {
            "outcome": "refusal",
            "refusal": {
                "code": code,
                "retry_mode": "do_not_retry",
                "fix": None,
                "message": detail[:_STEP_DETAIL_CAP],
            },
        }
        records = [
            record
            for record in self._records.items
            if record.conversation == conversation and record.step_id == step_id
        ]
        # The latest complete record is the step's own call; an earlier one
        # can be a call made for it (a rolling group's anchor lookup).
        for record in reversed(records):
            if record.result.get("outcome") == "ok":
                record.result = failed
                return
        started = self._in_flight.pop((conversation, step_id), None)
        if started is None and records:
            return
        self._records.append(
            _ExecutorRecord(
                tool=tool,
                args={},
                result=failed,
                duration_ms=int((time.monotonic() - started) * 1000) if started is not None else 0,
                conversation=conversation,
                step_id=step_id,
            )
        )

    def link_evidence(
        self,
        *,
        frame_ref: Mapping[str, str | None],
        evidence_frame_refs: Sequence[Mapping[str, str | None]],
        stat_var_count: int | None,
        carried_frame_refs: Sequence[Mapping[str, str | None]],
        summed_frame_refs: Sequence[Sequence[Mapping[str, str | None]]] = (),
        summed_reads: Sequence[Mapping[str, Any]] = (),
        warnings: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """Write `frame_ref`'s lineage from the retrieval frames in `evidence_frame_refs`.

        A terminal frame is usually a transform's (`aggregate`, `join`, ...),
        which mints its own `ops_` frame identity (`analysis_mcp.tool_pipeline`),
        distinct from the `spec_` one `_remember_manifest` wrote each
        retrieval's manifest under. Without this, `provenance.get` on the
        terminal frame's own key would find nothing. `evidence_frame_refs`
        names every retrieval the terminal frame rests on, in workflow order;
        the lineage written under `frame_ref` holds them all
        (`ProvenanceStore.alias`), beside `stat_var_count`, the distinct
        StatVars the terminal step declared its frame carries (`None` for a
        retrieval whose `get_data` call did not read the frame), counting a
        summed family ref from a retrieval in `carried_frame_refs` as the
        StatVars it sums, and each ref a `sum_of`, `quotient_of` or
        `share_of` wrote for its own result that the frame carries as the
        distinct StatVars of its entry in `summed_frame_refs`, the
        retrievals under that verb's sides. `summed_reads` names each
        retrieval in `carried_frame_refs`, by its frame pair, that reaches the
        frame only through an analysis call that added up its StatVars, with
        how many it added (`harness.graph.answer._carried_parts`), and counts
        it as that many. `warnings` are the warnings the terminal step's
        answer raised, held with the lineage so the frame's card states them
        whether or not its derived manifest reads back
        (`harness.mcp_client.McpExecutor._assemble_component`). Called once
        per terminal frame from
        `harness.graph.answer.link_evidence_to_terminal_frames`.

        A no-op when `provenance` was never given. All-or-nothing: when any
        retrieval's manifest was never recorded (its tool was not `get_data`,
        it ran through a different `_RecordingSurface`, or the store evicted
        it), nothing is written, a warning names the frame, and the card for
        that frame stays withheld rather than citing fewer sources than it
        rests on.
        """
        if self._provenance is None:
            return
        linked = self._provenance.alias(
            conversation=current_conversation_id.get(),
            spec_id=frame_ref.get("spec_id"),
            content_version=frame_ref.get("content_version"),
            sources=[
                (ref.get("spec_id"), ref.get("content_version")) for ref in evidence_frame_refs
            ],
            stat_var_count=stat_var_count,
            carried=[
                (ref.get("spec_id"), ref.get("content_version")) for ref in carried_frame_refs
            ],
            summed=[
                [(ref.get("spec_id"), ref.get("content_version")) for ref in under]
                for under in summed_frame_refs
            ],
            summed_reads={
                (read["spec_id"], read["content_version"]): read["count"] for read in summed_reads
            },
            warnings=warnings,
        )
        if not linked:
            logger.warning(
                "provenance: no lineage written for frame spec_id=%r content_version=%r; "
                "a retrieval frame it rests on has no recorded manifest (%s)",
                frame_ref.get("spec_id"),
                frame_ref.get("content_version"),
                ", ".join(str(ref.get("spec_id")) for ref in evidence_frame_refs) or "none named",
            )

    def retrieval_manifest(self, *, frame_ref: Mapping[str, str | None]) -> dict[str, Any] | None:
        """The `get_data` result recorded for the retrieval that minted
        `frame_ref`, or `None` when it was never recorded. Read by
        `harness.graph`'s `execute` node via `getattr`, like `link_evidence`.
        """
        if self._provenance is None:
            return None
        lineage = self._provenance.get(
            conversation=current_conversation_id.get(),
            spec_id=frame_ref.get("spec_id"),
            content_version=frame_ref.get("content_version"),
        )
        return lineage[0].manifest if lineage is not None else None

    def drain(self, conversation: str, upto: int | None = None) -> list[_ExecutorRecord]:
        """Take (only) this conversation's records, preserving order: every
        one, or those appended before its `upto`th (`_Records.take`). Taking
        every one also forgets its calls still in flight, whose run has
        ended."""
        if upto is None:
            self._in_flight = {
                key: started for key, started in self._in_flight.items() if key[0] != conversation
            }
        return self._records.take(conversation, upto)

    def open_segment(self, conversation: str, segment: object) -> None:
        """Start the conversation's segment `segment` (`_Records.open`)."""
        self._records.open(conversation, segment)

    def release(self, conversation: str) -> None:
        """Drop this conversation's records, counts and calls still in
        flight once its segment's stream owner has ended, and end the
        segment (`_Records.forget`)."""
        self._in_flight = {
            key: started for key, started in self._in_flight.items() if key[0] != conversation
        }
        self._records.forget(conversation)

    def count(self, conversation: str) -> int:
        """How many records this conversation has had appended (`_Records`)."""
        return self._records.count(conversation)

    def set_step_order(
        self,
        conversation: str,
        order: Sequence[str],
        labels: Mapping[str, str] | None = None,
        card_steps: Mapping[str, str] | None = None,
    ) -> None:
        """Remember `conversation`'s latest approved plan's workflow step order.

        Called from `_Translator._interrupt_frames` when it builds the
        `plan.proposed` frame. A workflow's own steps run as concurrent
        waves (`executor.run._Run.execute`), so two independent steps can
        finish, and get recorded, in the opposite order the plan lists
        them; `step_order` lets `_drain_recorder` put them back. `labels`
        are the plan's own label for each step, by step id, and `card_steps`
        the card step each workflow step runs for (`card_step`).
        """
        self._step_order[conversation] = list(order)
        self._step_labels[conversation] = dict(labels or {})
        self._card_steps[conversation] = dict(card_steps or {})

    def step_order(self, conversation: str) -> list[str]:
        """`conversation`'s latest plan step order, or `[]` if none was set."""
        return self._step_order.get(conversation, [])

    def step_labels(self, conversation: str) -> dict[str, str]:
        """`conversation`'s latest plan step labels by step id, or `{}`."""
        return self._step_labels.get(conversation, {})

    def card_step(self, conversation: str, step: str) -> str | None:
        """The step of `conversation`'s latest plan card that workflow step
        `step` runs for (`plan_display.card_steps`), or None for a step the
        card shows in no row. A plan whose card steps were not kept names
        the steps it holds labels for, the card's own."""
        card_steps = self._card_steps.get(conversation)
        if card_steps:
            return card_steps.get(step)
        return step if step in self.step_labels(conversation) else None


# ---------------------------------------------------------------------------
# Turn events -> wire frames
# ---------------------------------------------------------------------------


def _facts(*facts: Any) -> str | None:
    """A completed step's detail: each of `facts` its result states, in
    order, or `None` when it states none. The Studio eval's grounding check
    reads a reply's numbers against it."""
    return " \u00b7 ".join(str(fact) for fact in facts if fact)[:_STEP_DETAIL_CAP] or None


def _rows_held(record: _ExecutorRecord) -> str | None:
    """How many rows the result of a recorded call other than a retrieval
    holds, when it counts them. A ranking's rows are the ones it keeps, of
    the entries it ranked when a limit cut them. A retrieval's summary
    states its own observations."""
    rows = record.result.get("rows")
    if record.tool == "get_data" or not isinstance(rows, int):
        return None
    ranked = declared_ranked_before_limit(record.result)
    total = rows if ranked is None else ranked
    counted = f"{rows:,}" if ranked is None else f"{rows:,} of {ranked:,}"
    counted += " row" if total == 1 else " rows"
    return (
        f"The ranking keeps {counted}." if record.tool == "rank" else f"The result holds {counted}."
    )


def _record_detail(record: _ExecutorRecord) -> str | None:
    """A successful recorded call's result: its one-line summary, the period
    note of a retrieval that carries one, and the rows an analysis result
    holds. A card's line names its kind and title already (`_record_label`),
    so it carries none."""
    if record.tool == "write_component":
        return None
    result = record.result
    return _facts(result.get("summary"), result.get("period_note"), _rows_held(record))


def _refused_detail(record: _ExecutorRecord) -> str:
    """A failed recorded call's line: a seed step's plain sentence, else the
    sentence for its refusal's code."""
    if record.tool == SEED_STEP_TOOL:
        return _SEEDS_UNUSED if record.step_id == SEEDS_STEP_ID else _SEED_UNUSED
    refusal = record.result.get("refusal")
    if record.tool == APPLY_CHOICE_STEP_TOOL and isinstance(refusal, Mapping):
        # The note a plan card's switch shows (`harness.graph.switch`).
        return str(refusal.get("message"))
    return failure_detail(refusal if isinstance(refusal, Mapping) else {})


def _answer_refusal(answer: Mapping[str, Any]) -> Mapping[str, Any]:
    """The refusal of an agent tool's failed answer. A tool states its `code`
    and `retry_mode` beside its `error` or `refusal` prose, or inside a
    `refusal` that is a refusal body."""
    refusal = answer.get("refusal")
    return refusal if isinstance(refusal, Mapping) else answer


def _answer_failure(answer: Mapping[str, Any]) -> str:
    """The line of an agent tool's failed answer."""
    return failure_detail(_answer_refusal(answer))


def _asks_correction(answer: Mapping[str, Any]) -> bool:
    """Whether a failed answer's refusal asks the model to correct its call."""
    return _answer_refusal(answer).get("retry_mode") == RetryMode.CORRECT_AND_RETRY


type _ChartKey = tuple[str, str]


def _chart_key(chart: Mapping[Any, Any]) -> _ChartKey:
    """What makes a chart asked of `make_charts` the same chart asked again:
    its frame and its type. A corrected chart keeps both and changes its title
    or select."""
    return (str(chart.get("frame")), str(chart.get("type")))


# The types a `make_charts` chart can be, as a `ComingCard` states them.
_CHART_TYPES = frozenset(get_args(ComingCard.model_fields["type"].annotation))


def _asked_charts(args: Mapping[str, Any]) -> list[Any]:
    """The entries of a `make_charts` call's `charts`; none when it is not a list."""
    asked = args.get("charts")
    return asked if isinstance(asked, list) else []


def _listed_charts(args: Mapping[str, Any]) -> frozenset[_ChartKey]:
    """The `_chart_key` of each chart a `make_charts` call asked for."""
    return frozenset(
        _chart_key(chart) for chart in _asked_charts(args) if isinstance(chart, Mapping)
    )


def _charts_to_correct(args: Mapping[str, Any], answer: Mapping[str, Any]) -> frozenset[_ChartKey]:
    """The `_chart_key` of each chart a failed `make_charts` call refused, when
    every refusal asks the model to correct the chart and no chart was left
    past the per-call limit; empty otherwise. `make_charts` answers one entry
    a chart, in the order asked."""
    asked, charts = args.get("charts"), answer.get("charts")
    if not isinstance(asked, list) or not isinstance(charts, list) or answer.get("not_drawn"):
        return frozenset()
    refused: set[_ChartKey] = set()
    for chart, entry in zip(asked, charts, strict=False):
        if not isinstance(entry, Mapping) or "error" not in entry:
            continue
        asks = entry.get("retry_mode") == RetryMode.CORRECT_AND_RETRY
        if not isinstance(chart, Mapping) or not asks:
            return frozenset()
        refused.add(_chart_key(chart))
    return frozenset(refused)


def _step_label(verb: str, plan_label: str | None = None) -> str:
    """The plan's label for a step, else the label of the `verb` it computes, the
    tool's name for a tool that is no verb (`_TOOL_LABELS`)."""
    return plan_label or _TOOL_LABELS.get(verb, _UNNAMED_TOOL_LABEL)


def _record_label(record: _ExecutorRecord, plan_labels: Mapping[str, str]) -> str:
    """A recorded call's Activity line: a card's kind and title for a write
    (its summary reads `line_chart: <title>`), else the plan's label for
    its step, else the label of the verb its arguments compute."""
    if record.tool == "write_component":
        kind, _, title = str(record.result.get("summary") or "").partition(": ")
        if title:
            return f"{kind.replace('_', ' ').capitalize()}: {title}"
    return _step_label(step_verb(record.tool, record.args), plan_labels.get(record.step_id or ""))


def _data_phrase(plan: PlannerPlan) -> str | None:
    """The plan's data for the checking line's summary, naming its first
    dataset that is no whole (`whole_of`): "health spending per person for
    Kenya and Uganda", with "and N more" for the rest. A whole states no
    entities of its own, so it is named first only in a plan of wholes alone,
    by its measure. None for a plan with no dataset."""
    datasets = [r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)]
    if not datasets:
        return None
    first = next((r for r in datasets if r.whole_of is None), datasets[0])
    named = entities_phrase(first.entities, across=first.across)
    phrase = f"{first.measure} for {named}" if named else first.measure
    return f"{phrase} and {len(datasets) - 1} more" if len(datasets) > 1 else phrase


def _choice_members(
    decision: Decision | None,
    plan: PlannerPlan,
    named: Callable[[str], str],
    unit_offers: Mapping[str, UnitOffer],
    offered: Collection[str] | None = None,
) -> dict[str, Any]:
    """The `PlanDecision` members a switchable decision of `plan` adds: the id
    of its row, its active option and each option with its label and status.

    A decision whose slot `unit_offers` holds, a unit question's whole unit
    (`harness.graph.state.unit_row_offers`), takes `plan_display.
    decision_choice_id` and that offer as `unit` (`_unit_members`).

    A scope decision's row takes `plan_display.choice_id`, and each option
    the status Search gave it, its years and why it is limited
    (`REASON_COPY`). A planner decision the card can switch
    (`plan_display.switchable_decision`) takes `plan_display.
    decision_choice_id`, and each option `plan_display.decision_option_id`,
    its label in the card's words (`named`) and status "available", the
    chosen one active. The row of how pinned sources' flows are counted
    (`plan_display.count_choice_id`) takes that id, and each count it offers
    (`plan_display.count_options`) the id `plan_display.decision_option_id`
    gives its label, with status "available", since Search offered each
    beside every source of the row. Empty for any other decision.
    """
    if decision is None:
        return {}
    if (offer := unit_offers.get(decision.slot)) is not None:
        return _unit_members(decision, offer)
    if (row := plan_display.count_choice_id(plan, decision)) is not None:
        return {
            "choice_id": row,
            "active_option_id": plan_display.decision_option_id(decision.chosen),
            "options": [
                PlanDecisionOption(
                    option_id=plan_display.decision_option_id(option),
                    label=named(option),
                    status="available",
                )
                for option in plan_display.count_options(plan, decision)
            ],
        }
    if decision.scope is not None:
        return {
            "choice_id": plan_display.choice_id(plan, decision),
            "active_option_id": decision.active_option_id,
            "options": [
                PlanDecisionOption(
                    option_id=state.option_id,
                    label=label,
                    status=state.status,
                    reason=REASON_COPY.get(state.code) if state.code is not None else None,
                    years=list(state.years) if state.years is not None else None,
                )
                for label, state in zip(decision.options, decision.scope.options, strict=True)
            ],
        }
    if not plan_display.switchable_decision(decision, offered=offered):
        return {}
    return {
        "choice_id": plan_display.decision_choice_id(decision),
        "active_option_id": plan_display.decision_option_id(decision.chosen),
        "options": [
            PlanDecisionOption(
                option_id=plan_display.decision_option_id(option),
                label=named(option),
                status="available",
            )
            for option in decision.options
        ],
    }


def _decision_kind(
    decision: Decision | None, plan: PlannerPlan, unit_offers: Mapping[str, UnitOffer]
) -> str | None:
    """What `decision` settles (`harness.wire.DecisionKind`): `unit` for a unit
    question's row and a decision fixing the unit or its price basis, `count`
    for the row of how pinned sources' flows are counted, a scope choice's
    axis, `window` for a decision fixing the period or its first or last year,
    `places` for one fixing the places; `None` for any other."""
    if decision is None:
        return None
    fixes = decision.fixes
    kinds = (
        (decision.slot in unit_offers, "unit"),
        (plan_display.count_choice_id(plan, decision) is not None, "count"),
        (decision.scope is not None, decision.scope.axis if decision.scope else None),
        (fixes is not None and (fixes.unit is not None or fixes.prices is not None), "unit"),
        (
            fixes is not None
            and (
                fixes.period is not None
                or fixes.window_start is not None
                or fixes.window_end is not None
            ),
            "window",
        ),
        (fixes is not None and fixes.entities is not None, "places"),
    )
    return next((kind for holds, kind in kinds if holds), None)


def _unit_members(decision: Decision, offer: UnitOffer) -> dict[str, Any]:
    """The `PlanDecision` members of the row stating a unit question's whole
    unit `decision`: its row id, `offer` as `unit`, and as options the whole
    units a client that renders no unit picker switches between
    (`row_units`), each labelled in words (`unit_words`), status
    "available", the offer's start active. Its `chosen` is the start in
    those words and its `alternatives` every option's label, so the row
    reads as its options do."""
    units = row_units(offer)
    start = unit_option_id(offer.start)
    return {
        "chosen": unit_words(offer.start, offer),
        "alternatives": [unit_words(unit, offer) for unit in units.values()],
        "choice_id": plan_display.decision_choice_id(decision),
        "active_option_id": start,
        "options": [
            PlanDecisionOption(
                option_id=option_id, label=unit_words(unit, offer), status="available"
            )
            for option_id, unit in units.items()
        ],
        "unit": offer,
    }


def _search_default(decision: Decision | None) -> bool:
    """Whether `decision` states a scope choice Search's default settled and gives
    only that as its reason (`submission.service.SEARCH_DEFAULT_RATIONALE`), which the
    card leaves off. A row reading the card's line where the figure and the user's
    words part (`DecisionScope.line`) keeps its reason."""
    return (
        decision is not None
        and decision.scope is not None
        and decision.scope.provenance == "default"
        and not decision.scope.line
        and decision.rationale == SEARCH_DEFAULT_RATIONALE
    )


def _switchable(decisions: Sequence[PlanDecision]) -> dict[str, _PendingChoice]:
    """The choices of the card's `decisions` a switch may name, by choice id:
    scope choices and switchable planner decisions (`_choice_members`).

    A choice is switchable when an option other than its active one is
    available or partial, or, for a row offering a unit (`PlanDecision.unit`),
    when its offer holds a unit other than the one it is in
    (`harness.unit_offer.offers_another_unit`), which a switch names by
    `unit` though its options list it not. The plan card lists
    `PlanAction.SWITCH` only when one is, and `/interrupt` checks a switch
    against what is kept.
    """
    choices: dict[str, _PendingChoice] = {}
    for decision in decisions:
        if decision.choice_id is None or decision.options is None:
            continue
        assert decision.active_option_id is not None
        if not any(
            option.status != "unavailable" and option.option_id != decision.active_option_id
            for option in decision.options
        ) and (decision.unit is None or not offers_another_unit(decision.unit)):
            continue
        choices[decision.choice_id] = _PendingChoice(
            active=decision.active_option_id,
            options={
                option.option_id: _PendingOption(label=option.label, status=option.status)
                for option in decision.options
            },
        )
    return choices


def held_labels(card: PlanProposed) -> dict[str, str]:
    """The label of the option each switchable choice of `card` holds, by choice id; the
    option's id where the choice lists no option by that id."""
    return {
        decision.choice_id: next(
            (
                option.label
                for option in decision.options or ()
                if option.option_id == decision.active_option_id
            ),
            decision.active_option_id or "",
        )
        for decision in card.decisions or ()
        if decision.choice_id is not None
    }


def plan_approved(
    card: PlanProposed,
    *,
    seq: int,
    baseline: Mapping[str, str],
) -> PlanApproved:
    """The `plan.approved` frame for the plan card the user approved.

    Built from the card, so it states what the user saw: its title, summary,
    step labels and caveats, and for each decision with a `choice_id`, scope
    choices and planner decisions (`decision/<slot>`) alike, that id, the
    short name (`PlanDecision.question`) and the label of the option it
    held. A choice holding another label than the one `baseline` keeps for
    its choice id, the label on the card the turn's first switch of it was
    made from (`ConversationState.turn_choice_baseline`), carries that label
    as `changed_from`, whether the user switched it or a switch moved it.
    """
    labels = held_labels(card)
    choices = [
        PlanApprovedChoice(
            choice_id=decision.choice_id,
            question=decision.question,
            chosen=labels[decision.choice_id],
            changed_from=held
            if (held := baseline.get(decision.choice_id)) != labels[decision.choice_id]
            else None,
            step_ids=decision.step_ids,
            kind=decision.kind,
        )
        for decision in card.decisions or ()
        if decision.choice_id is not None
    ]
    return PlanApproved(
        event="plan.approved",
        seq=seq,
        plan_version_id=card.plan_version_id,
        version=card.version,
        revision=card.revision,
        title=card.title,
        summary=card.summary,
        steps=[
            PlanApprovedStep(id=step.id, label=step.label, gives_answer=step.gives_answer)
            for step in card.steps
        ],
        choices=choices,
        caveats=card.caveats,
    )


def _caveats(plan: PlannerPlan) -> list[str]:
    """The reason of each decision of `plan` that qualifies the answer
    (`Decision.caveat`), such as a share whose sides count different
    providers, in plan order and as the card words it
    (`plan_display.card_decision_text`), each sentence once."""
    return list(
        dict.fromkeys(
            plan_display.card_decision_text(decision.rationale, plan, decision=decision)
            for decision in plan.decisions
            if decision.caveat is not None
        )
    )


def _switch_failed(payload: Mapping[str, Any]) -> PlanSwitchFailed | None:
    """The switch that did not apply, on a plan the `switch` node offers
    again unchanged (`harness.graph.switch`): the choice and option the user
    picked, the refusal's code, the sentence saying why it failed and
    whether the same switch can succeed if asked again. `None` on any other
    plan."""
    failed = payload.get("switch_failed")
    return PlanSwitchFailed.model_validate(failed) if failed else None


def _plan_from_payload(payload: dict[str, Any]) -> PlannerPlan:
    """The planner node's payload as a `planner.plan.Plan`. The planner
    node itself validates a model-drafted plan (`harness.graph.planning`'s `planner` node
    raises on a draft the adapter could not validate), so this only ever sees
    a plan already known good.

    `refusal_note` is the one field a `"pending_refusal"`-routed payload,
    or an `"ok"` draft made over a plan the node could not read, carries
    beside a normal `"ok"` one's own `summary`/`revision` (`harness.graph.planning`'s
    `planner` node): the payload still needs to say why the user is seeing
    a plan again, and `Plan`'s schema has no field for that. `restarted`
    marks an `"ok"` draft made over a plan the node could not read, whose version
    counts from 1 again; `_interrupt_frames` reads it to start a new line of
    plan version ids. `new_plan` marks a first draft, which starts a new line
    of plan version ids and a new `plan.proposed` card when an earlier plan
    card is in the turn. `moved` rides on a plan the `switch` node offers
    (`harness.graph.switch`): the other scope choices the switch moved;
    `switch_failed` on one it offers again after a switch that did not
    apply (`_switch_failed`).
    """
    fields = {
        key: value
        for key, value in payload.items()
        if key
        not in (
            "summary",
            "revision",
            "refusal_note",
            "restarted",
            "new_plan",
            "moved",
            "switch_failed",
        )
    }
    return PlannerPlan.model_validate(fields)


def _asked_question(
    question: Mapping[str, Any], *, skippable: bool, features: frozenset[ClientFeature]
) -> ElicitationQuestion:
    """One question of the `ask` node's pause as the frame asks it: a unit
    question, whose entry carries `unit` (`harness.graph.state.ask_questions`),
    with its offer and no options or free text; any other with its candidates
    as options, and room for the user's own words; a `multi_select` one lets
    the user tick several.

    A client that declared no `unit_question` feature gets the unit question
    as a `single_select` over the offer's whole units (`whole_units`), keeping
    the offer and no free text; one that declared no `multi_select` gets a
    `multi_select` question as a `single_select` (`ConversationState.client_features`).
    """
    if unit := question.get("unit"):
        offer = UnitOffer.model_validate(unit["offer"])
        if ClientFeature.UNIT_QUESTION in features:
            return ElicitationQuestion(
                id=str(question["id"]),
                question=str(question["question"]),
                input=ElicitationInput.UNIT,
                allow_free_text=False,
                skippable=skippable,
                unit=offer,
            )
        return ElicitationQuestion(
            id=str(question["id"]),
            question=str(question["question"]),
            input=ElicitationInput.SINGLE_SELECT,
            options=[
                ElicitationOption(id=option_id, label=unit_words(choice, offer))
                for option_id, choice in whole_units(offer).items()
            ],
            allow_free_text=False,
            skippable=skippable,
        )
    multi = bool(question.get("multi_select")) and ClientFeature.MULTI_SELECT in features
    return ElicitationQuestion(
        id=str(question["id"]),
        question=str(question["question"]),
        input=ElicitationInput.MULTI_SELECT if multi else ElicitationInput.SINGLE_SELECT,
        options=[
            ElicitationOption(id=str(candidate["spec_id"]), label=str(candidate["label"]))
            for candidate in question["candidates"]
        ],
        allow_free_text=True,
        skippable=skippable,
    )


def _kept_question(asked: ElicitationQuestion, entry: Mapping[str, Any] | None) -> _PendingQuestion:
    """`asked` as `/interrupt` checks its answer, `entry` the `ask` node's
    question it was built from (`None` for the planner's ask). A unit question
    keeps its offer, and one sent in another form than its own keeps that form
    as `native_input`, which turns its `option` answer back into a unit or a
    one-item `options` answer (`harness.studio._resume_answer`)."""
    offer = entry.get("unit") if entry is not None else None
    if offer:
        native: ElicitationInput | None = ElicitationInput.UNIT
    elif entry is not None and entry.get("multi_select"):
        native = ElicitationInput.MULTI_SELECT
    else:
        native = None
    unit = UnitOffer.model_validate(offer["offer"]) if offer else None
    return _PendingQuestion(
        id=asked.id,
        question=asked.question,
        # A unit question sent as one lists its whole units, which a page that was
        # sent it as a pick answers with (`harness.studio._answer_kinds`).
        options=dict[str, str | None](whole_unit_options(unit))
        if unit is not None and asked.input is ElicitationInput.UNIT
        else {option.id: option.label for option in asked.options or ()},
        skippable=asked.skippable,
        input=asked.input,
        unit=unit,
        native_input=None if asked.input is native else native,
    )


def _planner_question(args: dict[str, Any]) -> ElicitationQuestion:
    """The planner's ask as the frame's one question, `q1`. Its call's
    arguments, which its tool accepted (`planner.tools.ask_refusal`) and
    the planner node's pause carries as its `payload`, are the question directly:
    `message`, `candidates`, `options`, `recommended_spec_id` and `rationale`.
    `options` are fixed choices that are no source, such as whether to add
    two datasets (`submission.service.COMBINATION_OPTIONS`). The planner reads
    only a pick of one, so they take no free text."""
    candidates = args.get("candidates") or []
    fixed = args.get("options") or []
    recommended_spec_id = args.get("recommended_spec_id")
    options = [
        ElicitationOption(
            id=str(candidate.get("spec_id", "")),
            label=str(candidate.get("label", candidate.get("spec_id", ""))),
            recommended=bool(recommended_spec_id)
            and str(candidate.get("spec_id", "")) == recommended_spec_id,
        )
        for candidate in candidates
    ] + [ElicitationOption(id=str(option["id"]), label=str(option["label"])) for option in fixed]
    return ElicitationQuestion(
        id="q1",
        question=str(args.get("message", "Which reading did you mean?")),
        input=ElicitationInput.SINGLE_SELECT,
        options=options,
        allow_free_text=not fixed,
        rationale=(
            str(args["rationale"])
            if args.get("rationale") and any(option.recommended for option in options)
            else None
        ),
    )


@dataclass
class _StatusLine:
    """The running status line: its wire id, label and monotonic start, the
    `detail` it opened with, and the `note` a running frame shows in place of
    that detail while a skill read runs beside the line (`_Translator._note_status`)."""

    step_id: str
    label: str
    started: float
    detail: str | None
    note: str | None = None


# The events a turn segment emits: the loop's own and the graph's nodes'.
type SegmentEvent = GraphEvent | TurnEvent

# How many records each recorder held for the conversation when an event was
# emitted, the executor's and the surface's (`None` with no surface), or
# `None` for an event that takes no records.
type RecordMarks = tuple[int, int | None] | None


class _EventRecords:
    """The half of a segment's translation that runs in the task running
    the segment. It marks each event with how many calls the recorders
    held for the conversation as it was emitted (`RecordMarks`), and reads
    nothing else. The stream's owner takes those calls when it translates
    the event (`_Translator.translate_recorded`)."""

    def __init__(
        self, recorder: _RecordingExecutor, surface_recorder: _RecordingSurface | None = None
    ) -> None:
        self._recorder = recorder
        self._surface_recorder = surface_recorder

    def recorded(self, event: SegmentEvent) -> tuple[SegmentEvent, RecordMarks]:
        """`event` with its marks: none for a plan step's progress report,
        which takes no calls (`_Translator._translate`)."""
        if isinstance(event, StepProgress):
            return event, None
        conversation = current_conversation_id.get()
        surface = self._surface_recorder
        return event, (
            self._recorder.count(conversation),
            surface.count(conversation) if surface is not None else None,
        )


class _Translator:
    """One turn segment's translation of its events into wire frames.

    Stateful over the segment: `paused` is set when a pausing frame
    (plan.proposed / elicitation.request) is emitted, which tells the route
    the stream must end without `done` (contract delta 1).

    It runs in the stream owner's task. Each event the segment emits
    arrives marked with how many calls the recorders held as it was emitted
    (`_EventRecords`), and the translator takes those calls and translates
    them, then the event, in order (`translate_recorded`). The agent's tool
    calls run through the recording executor and surface, so their steps and
    cards arrive as the records each event took (`_record_frames`). The plan
    path's events (the planner's status lines, the executor's step progress,
    the approval and clarify pauses) go to `_plan_path_frames`. On top of
    those, the agent's own events stream as they happen:

    - one running status line (an `activity.step` with no `tool`) whenever
      the agent works and no tool step runs. After a batch of tool results
      it names what the model reads ("Reading what the search found",
      "Looking at <measure>, <years>", "Going over the charts", "Reading
      the earlier turn", "Going over the notes on DFO"), with the limits those
      results state as `detail`, and "Working out the next step" after a
      refused hand-off; a batch that mixes tools is named by its latest
      stage. A successful plan hand-off opens "Working on a plan", with
      what the plan is for as `detail` (`_asks_detail`), a
      successful ask hands over to the question, and neither opens a
      reading line. The line completes, with `duration_ms`, when anything else
      happens: a tool call, answer text, a hand-off, the segment's end. A skill
      read, the agent's or the planner's, keeps it running and shows
      `_READING_NOTE` as its detail until the read is answered. Thought text
      never shows;
    - each tool call, as an `activity.step` labelled from its arguments the
      moment the model makes it, with what it works on as `detail`
      (`_call_detail`), completed when the tool returns. A
      hand-off to the planner and a skill read show only when they fail:
      the planner's own lines follow a hand-off, and a skill read is
      background, not progress. A refusal of one that asks the model to
      correct the call is held until the segment ends, and shows then
      only if no later call of the tool completed;
    - answer text, as `message.delta` chunks, the last model call's text
      being the turn's `message.complete`: text before a tool call is
      interim, and a run ends on its hand-off to the user or the planner,
      so no text of it sits above the question or the plan card;
    - an orchestrator node's own status line ("Reading your question") as a
      running step until the next thing happens; a plan hand-back shows a
      failed step and then "Reading why no plan was made" when the planner
      made no plan, and "Reading the plan's results" when the plan ran,
      opened at the execute node's result so it covers `plan_done` too, with
      the plan's label for the step that gives the answer as `detail`;
    - a `complete` frame on a failed step's own wire id once a later try of
      the same step succeeds (`_retry_key`): the same tool with the same
      arguments, a later hand-off the planner takes for a failed hand-off,
      and a plan made, ready for approval, for either plan failure. A
      refusal whose `retry_mode` is `correct_and_retry` asks the model to
      change the call, so any later call of the tool that completes settles
      that step whatever its arguments; one that fails leaves it waiting.
    """

    def __init__(
        self,
        *,
        conversation: ConversationState,
        recorder: _RecordingExecutor,
        surface_recorder: _RecordingSurface | None = None,
        approving: PlanProposed | None = None,
        restored: Sequence[PlanApproved] = (),
        places: bool = False,
        hold_removals: bool = False,
    ) -> None:
        self._conversation = conversation
        # Whether the request asked to hold a removal's update until the next
        # drawing line (`TurnRequest.hold_removals`).
        self._hold_removals = hold_removals
        self._recorder = recorder
        self._surface_recorder = surface_recorder
        # Whether a card offers a change of the places its roles bind, which
        # Search's places door serves (`harness.place_options`).
        self._places = places
        # The cards `make_charts` cut to their largest members, by id, as
        # the latest answered tools' state names them (`cut_cards`).
        self._cut: frozenset[str] = frozenset()
        # The plan card the user approved on this segment's first answer to
        # its interrupt; `plan.approved` states it once the `approve` node
        # takes the approval, and only then.
        self._approving = approving
        # The `plan.approved` frames of approvals the turn took on an earlier
        # segment, which this segment sends again, under fresh `seq`s, before
        # its first frame of its own (`_take_restored`).
        self._restored = list(restored)
        # The wire `step_id` each step (`_ExecutorRecord.step_id`) was given
        # at its first frame, so its later frames update the same line.
        self._wire_step_ids: dict[str, str] = {}
        # The label each step's line opened with, beside its wire id, which every
        # later frame of the line reads: a call that never returned is recorded
        # with no arguments (`_RecordingSurface.mark_step_failed`), so its own
        # label could name another verb than the line's.
        self._line_labels: dict[str, str] = {}
        self._final_text = ""
        # The text each response of the agent's run streamed beside its calls,
        # which stands as the reply of a turn whose cards answer it (`finish`).
        self._narration: list[str] = []
        self.paused = False
        # Whether the planner's latest entry replans for a pick on the plan
        # card (`PlannerStarted.pick`). Its drafted plan keeps the planner
        # decisions' labels (`_node_done`).
        self._pick_replan = False
        # The running status line.
        self._status: _StatusLine | None = None
        # The step of the running plan that gives its answer, by the step id
        # its progress reports carry, and that step's plan label once its
        # record shows it succeeded.
        self._answer_step: str | None = None
        self._answer_detail: str | None = None
        # Each plan step whose line a progress report opened and no record
        # has closed yet, by step id: its wire step id, label, tool and the
        # monotonic time of its first report.
        self._running_plan_steps: dict[str, tuple[str, str, str, float]] = {}
        # Each search part a result this segment offered a search with the
        # user's words for (`retry_with_text`), as `_part_key` reads it.
        self._offered_text: set[str] = set()
        self._streamed_text = False
        # Each open call's wire step id, label, arguments, monotonic start
        # and running detail, by call id.
        self._open_calls: dict[str, tuple[str, str, dict[str, Any], float, str | None]] = {}
        # Calls that show only if they fail, by call id: the tool's name and
        # arguments.
        self._quiet_calls: dict[str, tuple[str, dict[str, Any]]] = {}
        # The failed steps a later try can still recover, by `_retry_key`:
        # each one's wire step id, label and tool.
        self._failed: dict[tuple[str, str], list[_FailedStep]] = {}
        # Failed steps whose refusal asked for a corrected call, by
        # `_correction_key`, each with the number of calls made before it: a
        # later call under the same key that completes corrects them.
        self._uncorrected: dict[_CorrectionKey, list[tuple[int, _FailedStep]]] = {}
        # Failed `make_charts` steps whose refused charts each asked for a
        # corrected chart, each with the number of calls made before it and
        # the `_chart_key` of those charts: a later call that completes and
        # asks for every one of them again corrects it.
        self._unredrawn: list[tuple[int, frozenset[_ChartKey], _FailedStep]] = []
        # Quiet calls refused as ones to correct, by `_correction_key`, each
        # with the number of calls made before it and its failure sentence:
        # shown at the segment's end unless a later call under the key
        # completes.
        self._held: dict[_CorrectionKey, list[tuple[int, str]]] = {}
        # The number of agent tool calls made so far, and each open call's
        # place among them, by call id.
        self._calls = 0
        self._call_order: dict[str, int] = {}
        # The calls of the agent's latest model response that no
        # `ToolsAnswered` has answered yet, as (call id, tool), in call order.
        self._unanswered: list[tuple[str, str]] = []
        # The highest composition revision this stream has sent.
        self._sent_revision = 0
        # The placeholder id of each chart entry a running `make_charts` line
        # announced (`ActivityStep.coming`), by (call id, entry index), until
        # a card names it or the line closes.
        self._coming: dict[tuple[str, int], str] = {}
        # Whether a `remove_cards` changed the canvas and its
        # `composition.updated` is held, to go out beside the next drawing
        # line so the canvas never shows empty while the cards replacing the
        # removed ones are drawn (`_release_removal`). Only a request with
        # `hold_removals` holds one. One still held when the segment ends goes
        # out before its ending frame, whatever that is. The stream's owner
        # asks for it (`release_removal`).
        self._removal_held = False

    async def translate_recorded(self, event: SegmentEvent, marks: RecordMarks) -> list[Any]:
        """The frames of `event`, emitted with `marks` (`_EventRecords`):
        those of the calls recorded before it, then its own."""
        records = [] if marks is None else self._take_records(marks)
        return [*self._take_restored(), *await self._translate(event, records)]

    def _take_restored(self) -> list[PlanApproved]:
        """The restored `plan.approved` frames not yet sent, numbered now,
        and none after the first call."""
        restored, self._restored = self._restored, []
        return [
            frame.model_copy(update={"seq": self._conversation.next_seq()}) for frame in restored
        ]

    async def _translate(self, event: SegmentEvent, records: list[_ExecutorRecord]) -> list[Any]:
        """The frames of `event`: those of `records`, the calls recorded
        before it, then its own."""
        # A paused segment ends on its pause frame.
        if self.paused:
            return []
        match event:
            case StepProgress():
                # Mid-run, the run's records wait for the execute node's
                # end. A report can arrive after the call it describes has
                # returned and been recorded, so taking records here could
                # close a step's line before this frame reopens it. Also,
                # `harness.graph.execute` may amend a finished step's
                # record (`_RecordingSurface.mark_step_failed`) once the
                # whole run is over.
                return [*self._close_starting(), self._running_step(event)]
            case TurnFailed(error=error):
                # The calls the failed node finished since the last event,
                # a plan step's among them, show before the turn's error.
                return [
                    *await self._record_frames(records),
                    _stream_fatal(self._conversation, error),
                ]
            case ToolsAnswered(answers=answers, state=state):
                keep_turn_records(self._conversation, state)
                self._cut = cut_cards(state)
                return await self._agent_answers(self._answered(answers), records)
            case NodeDone(node="orchestrate", label="answered", output=dict() as carried):
                # A `full` turn's conversation as its run closed on the reply
                # (`harness.graph.orchestrate.carried_record`), handed on once
                # the write that closed the turn committed.
                self._conversation.turn_carried = carried
            case NodeDone(node="orchestrate", label=label) if label in HAND_OFF_EDGES.values():
                # A hand-off no `ToolsAnswered` drew: the response made the
                # hand-off call alone.
                return await self._agent_answers(self._answered(()), records)
            case PlannerAnswers(state=state):
                keep_turn_records(self._conversation, state)
        frames: list[Any] = await self._record_frames(records)
        match event:
            case AgentStatus():
                frames.extend(self._agent_status(event))
            case TextDelta(text=text):
                frames.extend(self._agent_text(text))
            case ModelResponded(parts=parts):
                frames.extend(self._agent_response(parts))
            case _:
                frames.extend(self._plan_path_frames(event))
        return frames

    def _plan_path_frames(self, event: SegmentEvent) -> list[Any]:
        """Frames for an event of the plan path: the planner's status lines,
        a node's end, the approval and clarify pauses."""
        frames: list[Any] = []
        match event:
            case Paused():
                frames.extend(self._close_status())
                if event.kind == APPROVE_PAUSE:
                    frames.extend(self._recover(_retry_key("plan", {}), _PLAN_MADE))
                frames.extend(self._interrupt_frames(event))
            case PlannerResponse(parts=parts):
                calls = [part.function_call for part in parts if part.function_call is not None]
                runs = _running_plan_call([call.name or "" for call in calls])
                for place, call in enumerate(calls):
                    # A plan write after the response's first is refused
                    # unrun, so it opens no line.
                    if call.name in _PLAN_CALLS and place != runs:
                        continue
                    frames.extend(self._planner_call_status(call.name or ""))
            case PlannerAnswers(answers=answers, state=state, ended=ended):
                runs = _running_plan_call([answer.name or "" for answer in answers])
                for place, answer in enumerate(answers):
                    if answer.name == PROPOSE_PLAN:
                        frames.extend(
                            self._proposal_answered(
                                answer.response or {}, state.get(PLAN_STATE_KEY)
                            )
                        )
                    elif answer.name == PLAN_NAME and place == runs:
                        response = answer.response or {}
                        frames.extend(
                            # A `plan` call answered after the run ended ran nothing,
                            # and one whose answer ended the run is followed by no
                            # rework: either way its line completes.
                            self._close_status()
                            if response.get("outcome") == NOT_RUN
                            or (ended and response.get("outcome") != Outcome.OK.value)
                            else self._proposal_answered(
                                _minimal_plan_answer(response), state.get(PLAN_STATE_KEY)
                            )
                        )
                if any(answer.name in _SKILL_READS for answer in answers):
                    # The skill read is over and the planner's next model call starts.
                    frames.extend(self._end_note())
            case PlannerStarted(revising=revising, pick=pick):
                # The planner drafts the plan again, an amendment's or an
                # execute replan's, and may reuse the requirement ids the
                # choice ids are built from, so no earlier card's labels
                # describe its choices. A pick's replan that raises, is
                # stopped or is refused leaves the plan unchanged, so it drops
                # them only once it lands, and then only the scope choices'
                # (`_node_done`).
                self._pick_replan = pick
                if not pick:
                    self._conversation.turn_choice_baseline = {}
                frames.extend(
                    self._open_status("Revising the plan" if revising else _WORKING_ON_PLAN)
                )
            case NodeDone(node=node, label=label, output=output) if isinstance(output, dict):
                frames.extend(self._node_done(node, label, output))
        return frames

    def _node_done(self, node: str, label: str, output: dict[str, Any]) -> list[Any]:
        """Frames for node `node` finishing on edge `label` with `output`."""
        frames: list[Any] = []
        if node == "approve" and label == "approved":
            if self._approving is not None:
                approved = plan_approved(
                    self._approving,
                    seq=self._conversation.next_seq(),
                    baseline=self._conversation.turn_choice_baseline,
                )
                self._conversation.record_approved(approved)
                frames.append(approved)
                self._approving = None
            frames.extend(self._recover(_retry_key("plan", {}), _PLAN_MADE))
            frames.extend(self._open_status(_STARTING_PLAN))
        elif node == "planner":
            if label == "ok":
                # A drafted plan, whose requirement ids, and so its scope
                # choice ids, may be reused. A planner decision's row is
                # named by its slot and its options by their labels, so a
                # pick's replan keeps those rows' labels, and the row the
                # user switched names the label it was switched from.
                self._conversation.turn_choice_baseline = (
                    {
                        choice_id: choice_label
                        for choice_id, choice_label in (
                            self._conversation.turn_choice_baseline.items()
                        )
                        if choice_id.startswith(plan_display.DECISION_CHOICE_PREFIX)
                    }
                    if self._pick_replan
                    else {}
                )
            frames.extend(self._close_status())
        elif node == "execute":
            # The run's records came with this event, so a line still
            # running belongs to a step that recorded nothing.
            frames.extend(self._close_unrecorded_steps(output))
            if label == "ok":
                # The plan ran. `plan_done` describes its frames, then the
                # agent reads them under the label of the step that gives
                # the answer.
                frames.extend(
                    self._open_status(ORCHESTRATOR_PLAN_RAN_STATUS, detail=self._answer_detail)
                )
            # A replan runs a plan of its own, whose steps may reuse these
            # ids, so each of its steps opens a line of its own.
            self._answer_step = self._answer_detail = None
            self._wire_step_ids.clear()
            self._line_labels.clear()
        return frames

    def _plan_of(self, record: _ExecutorRecord) -> PlanLink | None:
        """The plan step whose frame the card `record` wrote draws, as
        `make_charts` read it off the frame's registration
        (`_ExecutorRecord.plan_step`): the wire id of the approved plan of its
        revision (`ConversationState.turn_approved`) and the step's id. `None`
        for a card on a frame of no plan step, and for one whose plan the turn
        approved no card of, as a frame registered in an earlier turn has."""
        step = record.plan_step
        if record.tool != "write_component" or step is None:
            return None
        approved = next(
            (
                kept
                for kept in self._conversation.turn_approved
                if kept.get("revision") == step.revision
            ),
            None,
        )
        if approved is None:
            return None
        return PlanLink(plan_version_id=approved["plan_version_id"], plan_step_id=step.step_id)

    def _plan_step(self, step: str | None) -> dict[str, str]:
        """The members of an `activity.step` line running plan step `step`:
        the card step it runs for (`_RecordingSurface.card_step`) and the
        wire id of the plan running it, the turn's latest card, since every
        run follows the approval of the card the turn showed last. Empty for
        a line outside a plan, for one whose plan the conversation gave no
        card, and for a step the card shows in no row."""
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
        """The status line for one of the planner's own calls. A
        `propose_plan` call opens the checking line, since the tool translates
        the plan it records before it answers. A skill read notes itself on
        the current line until its answer comes (`_note_status`), and any
        other call leaves that line running as it is."""
        if name in (PROPOSE_PLAN, PLAN_NAME):
            return self._open_status(_CHECKING)
        if name in _SKILL_READS:
            return self._note_status(_READING_NOTE)
        return []

    def _proposal_answered(self, answer: dict[str, Any], recorded: object) -> list[ActivityStep]:
        """The line change a `propose_plan` response makes: an accepted
        proposal (`ok`) completes the checking line with the
        data of the plan it recorded as `detail` (`recorded` is the plan's
        JSON from the response's state delta), and a refused one (it recorded
        nothing, so ran no translation) makes the planner's redraft a separate
        "Reworking the draft" line. The refusal's code shows in plain words;
        its message, which names plan fields, never reaches the wire. A call
        refused for following another plan write in its response
        (`ProblemCode.PLAN_WRITE_REPEATED`) opened no line
        (`_plan_path_frames`), so its answer changes none."""
        outcome = answer.get("outcome")
        if answer.get("code") == ProblemCode.PLAN_WRITE_REPEATED:
            return []
        if outcome == Outcome.OK:
            detail = (
                _data_phrase(PlannerPlan.model_validate_json(recorded))
                if isinstance(recorded, str)
                else None
            )
            return self._close_status(detail=detail)
        return self._open_status(_REWORKING, detail=_REWORK_REASONS.get(answer.get("code") or ""))

    def _open_status(self, label: str, *, detail: str | None = None) -> list[ActivityStep]:
        """Start a `running` status line for `label`, completing the one
        before it. The same label again keeps its line running."""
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
        """Complete "Starting the plan" ahead of the plan's first step frame."""
        if self._status is not None and self._status.label == _STARTING_PLAN:
            return self._close_status()
        return []

    def _close_status(self, *, detail: str | None = None) -> list[ActivityStep]:
        """Complete the running status line, if there is one. The
        `duration_ms` is what tells Studio the line is done; `detail` is the
        summary Studio shows for it."""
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
        """A `running` frame on the open status line showing `note` as its
        detail, which the chat's line takes in place of the line's own; none
        when no status line is open or it shows `note` already."""
        if self._status is None or self._status.note == note:
            return []
        self._status.note = note
        return [self._status_frame(note)]

    def _end_note(self) -> list[ActivityStep]:
        """A `running` frame giving the open status line its own detail back
        once the work its note named is over; none when it shows no note.

        A line that opened with no detail gets an empty one, since Studio keeps
        a running line's earlier detail when a frame carries none."""
        if self._status is None or self._status.note is None:
            return []
        self._status.note = None
        return [self._status_frame(self._status.detail or "")]

    def _status_frame(self, detail: str) -> ActivityStep:
        assert self._status is not None
        return ActivityStep(
            event="activity.step",
            seq=self._conversation.next_seq(),
            step_id=self._status.step_id,
            label=self._status.label,
            status=StepStatus.RUNNING,
            detail=detail,
        )

    def _wire_step_id(self, step: str | None, *, seq: int) -> str:
        """The wire `step_id` for `step`, minted from `seq`, the `seq` of its
        first frame; a fresh one for `None`.

        Studio resumes a paused turn into the same Activity entry and matches
        its lines by `step_id` alone, so an id must be unique across every
        segment of the turn. `seq` is: `ConversationState.seq` restarts only
        at `begin_turn`, and a resumed segment continues it.
        """
        if step is not None and step in self._wire_step_ids:
            return self._wire_step_ids[step]
        wire_id = f"s{seq}"
        if step is not None:
            self._wire_step_ids[step] = wire_id
        return wire_id

    def _line_label(self, record: _ExecutorRecord, plan_labels: Mapping[str, str]) -> str:
        """`record`'s Activity label: the label its step's line opened with, which a
        plan step's first frame sets (`_line_labels`), else its own (`_record_label`)."""
        label = _record_label(record, plan_labels)
        if record.step_id is None:
            return label
        return self._line_labels.setdefault(record.step_id, label)

    def _running_step(self, progress: StepProgress) -> ActivityStep:
        """A step's progress report as a `running` frame on the step's own
        wire id, with `_plan_step_detail` as `detail`. The label matches the
        one the step's final frame carries (`_record_frames`), since the
        Activity feed names a line from its first frame."""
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
        label = self._line_labels.setdefault(
            step, _step_label(progress.verb, plan_labels.get(step))
        )
        self._running_plan_steps.setdefault(step, (step_id, label, tool, time.monotonic()))
        return ActivityStep(
            event="activity.step",
            seq=seq,
            step_id=step_id,
            label=label,
            status=StepStatus.RUNNING,
            tool=tool or None,
            detail=_plan_step_detail(progress),
            **self._plan_step(step),
        )

    def _close_unrecorded_steps(self, output: Mapping[str, Any]) -> list[ActivityStep]:
        """A `failed` frame for each plan step whose line is still running
        at the execute node's output, timed from its first report: the run
        ended with no record of the step, as when the ledger could not record
        it. The detail is the sentence for the code the output's `run`
        states, read as a step that did not finish is read
        (`_RecordingSurface.mark_step_failed`), and the generic one when it
        states none."""
        run = output.get("run")
        code = run.get("code") if isinstance(run, Mapping) else None
        now = time.monotonic()
        frames = [
            self._step(
                step_id,
                label,
                StepStatus.FAILED,
                tool=tool or None,
                detail=failure_detail({"code": code, "retry_mode": RetryMode.DO_NOT_RETRY.value}),
                duration_ms=int((now - started) * 1000),
                **self._plan_step(plan_step),
            )
            for plan_step, (step_id, label, tool, started) in self._running_plan_steps.items()
        ]
        self._running_plan_steps.clear()
        return frames

    async def _drain_recorder(self) -> list[Any]:
        """Frames for every call recorded since the last drain."""
        return await self._record_frames(self._take_records())

    def _take_records(self, marks: tuple[int, int | None] | None = None) -> list[_ExecutorRecord]:
        """The calls recorded since the last drain, plan steps first: every
        one, or those recorded before `marks` (`_EventRecords`)."""
        conversation = current_conversation_id.get()
        executor_mark, surface_mark = marks if marks is not None else (None, None)
        records = list(self._recorder.drain(conversation, executor_mark))
        if self._surface_recorder is not None:
            # Plan steps (the surface) precede the executor's own calls
            # within any one segment, so this ordering matches
            # what actually ran; the two never both hold records at once in
            # practice, since every event takes the records before it. A
            # wave's steps finish, and get recorded, in whatever order the
            # event loop schedules them (`executor.run._Run.execute` gathers
            # a wave concurrently), so the surface's own records are
            # stable-sorted into the latest plan's step order before
            # numbering; a record whose `step_id` that order does not name
            # sorts after every named one, in the order it was recorded.
            surface_records = self._surface_recorder.drain(conversation, surface_mark)
            order = self._surface_recorder.step_order(conversation)
            position = {step_id: index for index, step_id in enumerate(order)}
            surface_records = sorted(
                surface_records, key=lambda record: position.get(record.step_id, len(order))
            )
            records = [*surface_records, *records]
        return records

    async def _record_frames(self, records: list[_ExecutorRecord]) -> list[Any]:
        """Frames for `records`, after one `composition.updated` for each
        removal since the last drain. Every record of one step, retries
        included, shares that step's wire id.

        A removal this drain takes stays owed until the batch is built in
        full. A landing write that raises discards the batch
        (`harness.studio_stream._Owner`), so on a stream without
        `hold_removals` the removal is marked on the conversation again and
        the next drain reports it. A stream with `hold_removals` keeps it
        held (`_removal_held`), and settlement owes it (`release_removal`)."""
        removal = self._conversation.take_unreported_removal()
        try:
            return await self._drained_frames(records, removal=removal)
        except BaseException:
            if removal and not self._hold_removals:
                self._conversation.mark_removal_unreported()
            raise

    async def _drained_frames(self, records: list[_ExecutorRecord], *, removal: bool) -> list[Any]:
        """The frames `_record_frames` builds, with `removal` saying whether
        that drain took a removal no frame reported."""
        plan_labels = (
            self._surface_recorder.step_labels(current_conversation_id.get())
            if self._surface_recorder is not None
            else {}
        )
        frames: list[Any] = self._close_starting() if records else []
        # A removal changed the canvas as its tool ran. Its frame goes out
        # here, ahead of these records' frames. With `hold_removals` it is
        # held until the next drawing line (`_agent_response`) or the
        # segment's end (`release_removal`), unless a card these records drew
        # lands, before which it goes out. It stays held until every write
        # below returned, since a landing write that raises discards these
        # frames and settlement then owes the removal (`release_removal`).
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
                # `McpExecutor` refuses a card that fails this contract
                # (`stored_card_unreadable`). A bare executor's card is logged
                # and left off the wire here.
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
            if record.step_id is not None:
                self._running_plan_steps.pop(record.step_id, None)
                if record.step_id == self._answer_step:
                    # The step's latest record decides: a retry that
                    # succeeded follows its failed attempt, and
                    # `mark_step_failed` amends the latest complete record.
                    label = plan_labels.get(record.step_id)
                    self._answer_detail = (
                        None if refused or not label else _cut_at_word(label, _LINE_DETAIL_CAP)
                    )
            frames.append(
                ActivityStep(
                    event="activity.step",
                    seq=seq,
                    step_id=step_id,
                    label=self._line_label(record, plan_labels),
                    status=StepStatus.FAILED if refused else StepStatus.COMPLETE,
                    tool=record.tool,
                    duration_ms=record.duration_ms,
                    detail=_refused_detail(record) if refused else _record_detail(record),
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
                # Only a card that lands a block can change unit: the route
                # refuses a card off the canvas (`harness.card_unit.unit_move`).
                lands = record.land and self._conversation.auto_add
                card = (
                    self._changeable_card(
                        component,
                        record.card_lineage,
                        created=created,
                        intent=record.args.get("intent"),
                        # A card on a sum of one retrieval changes as one on
                        # the retrieval's frame does (`harness.card_unit`).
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
                    )
                )
        if releases:
            self._removal_held = False
        return frames

    async def _summed_frames(
        self, records: Sequence[_ExecutorRecord]
    ) -> dict[int, SummedFrame | None]:
        """The sum each card of `records` that lands a block rests on, by the
        record's `id`, read together within `SUMMED_READ_DEADLINE_S`. A read
        that misses the deadline is cancelled and its card reads as resting
        on no sum (`read_summed_frame` answers `None` for most cards at once)."""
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

    def _changeable_card(
        self,
        component: dict[str, Any],
        lineage: CardLineage | None,
        *,
        created: ComponentCreated,
        intent: Any = None,
        total: SummedFrame | None = None,
    ) -> UnitCard | None:
        """The `UnitCard` of `component` when it can change, with its
        `unit_change` and `card_changes` set on `created`: a card drawing one
        retrieval's own frame, or `total`, the sum of it the card's frame is,
        of a spec whose Search block, this turn's or one an earlier turn
        kept, converts its unit, offers other years, or binds places, or a
        card cut to its largest members, kept so a revise reads it as cut
        (`harness.card_unit.kept_card`). The encoding is the one `intent`, the card's
        written intent, fixes (`harness.card_unit.encoded`)."""
        c = self._conversation
        blocks = ConversationBlocks(c.turn_specs, c.turns)
        card = unit_card(component, lineage, blocks, total=total)
        if card is None:
            return None
        block = blocks.get(card.spec_id)
        card = encoded(
            card,
            block,
            intent=intent,
            cut=str(component.get("component_id")) in self._cut,
            component=component,
        )
        created.unit_change = card_unit_change(card, block)
        fact_summary = component.get("fact_summary")
        created.card_changes = card_changes(
            card, block, fact_summary=fact_summary, places=self._places
        )
        return card if kept_card(card, block, fact_summary=fact_summary) else None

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
    ) -> list[Any]:
        """Frames for `component`, which passed the `component.created` wire
        contract (`created` is the frame `_record_frames` built from it).
        A component stamped `land=True`
        (`_RecordingExecutor.land_component`, called by `make_charts` right
        after the write returned) is landed. Its block is appended to the
        canvas as stored, and written, before its frames go out, and the
        `intent` it was written from is kept with it
        (`harness.studio_state.land_component`). `land=False` with a valid
        component (a bare executor with no `land_component` capability at
        all) means no block exists to report, so only `component.created`
        goes out. `land=True` against an `auto_add=False` conversation
        resolves to `"held"` inside `harness.studio_state.land_component`
        itself, also only `component.created`, and writes the card's entry
        with no block. The card's `write_token` is kept with it, in its
        write, and its `card_lineage` commits in that write, as does its
        `unit_card` and `plan` with its entry. A card that does not land keeps its token
        in the conversation for the closing write, and stores no lineage."""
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
    ) -> Literal["created", "held"]:
        """`harness.studio_state.land_component` on the current
        conversation, inside the store's card write
        (`StudioStore.change_canvas`), which hands it the canvas as stored
        and commits the block it appends with the card's digest entry, turn
        line, write token and frame lineage (`card_lineage`). A held card
        appends no block, and its entry, line and token commit the same way,
        with no lineage."""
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
            )

        return await self._recorder.store.change_canvas(
            *key, land, lineage=card_lineage, landed=lambda landed: landed == "created"
        )

    def _release_removal(self) -> list[CompositionUpdated]:
        """The held removal's `composition.updated`, once, or none when none
        is held. It carries the live canvas, the latest one this instance
        wrote, rather than the one the removal wrote: a `/composition` edit
        may have written a newer revision on top of the removal since
        (`StudioStore.mutate_composition`), and the client renders every
        update, so an older one would undo that edit on screen. One frame
        stands for every removal held. It stays held until its frame is
        built, so an owner whose first take of what the work owes raises
        (`harness.studio_stream._Owner.run`) still finds it on the retry."""
        frames = self._held_removal()
        self._removal_held = False
        return frames

    def _held_removal(self) -> list[CompositionUpdated]:
        """The held removal's `composition.updated`, or none when none is
        held, leaving it held (`_release_removal`)."""
        return self._composition_update() if self._removal_held else []

    def release_removal(self) -> list[CompositionUpdated]:
        """What a stream with `hold_removals` still owes as the segment ends:
        one `composition.updated` for every removal no frame has reported,
        the one this translator holds and one the conversation marked that no
        drain took yet (`ConversationState.take_unreported_removal`), as when
        the drive raised or its lease went before the removal's answer was
        translated. Taking it clears both, so no later stream of the turn
        sends it again. The work's `owed` hands it to the stream's owner
        (`harness.studio_stream.Work.owed`).

        A stream without `hold_removals` owes nothing. A removal whose answer
        its drive never reached stays marked on the conversation, and the
        next stream of the turn reports it at its first drain, held to that
        stream's next drawing line when that stream holds removals."""
        if not self._hold_removals:
            return []
        if self._conversation.take_unreported_removal():
            self._removal_held = True
        return self._release_removal()

    def _composition_update(self) -> list[CompositionUpdated]:
        """The `composition.updated` frame for the conversation's stored
        manifest, or none when it stores none.

        The manifest is read from the conversation the store holds
        (`StudioStore.current`), which every writer assigns to, so its
        revision never falls along a stream. A manifest below a revision this
        stream already sent shows a read that did not come from the store: it
        is logged and not sent, since a client renders every update.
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
        """The frame of `pause`, under the wire interrupt id the turn loop
        minted for it: the plan card for an `approve` pause, the questions
        for any other. A pause the conversation already holds, which a
        stream whose client never read it translated, is sent as that stream
        sent it (`_PendingInterrupt.frames`).

        Every wire model either branch below returns is `extra="forbid"`,
        so building one is real work that can raise. Both branches write
        `conversation.pending[wire_id]` only after every model they are
        about to return has already been built successfully: written any
        earlier, a raise mid-construction would register an interrupt the
        client was never shown, an orphan nothing can ever answer (the
        mirrored rule on delete, at `harness.studio`'s `/interrupt` route,
        keeps a record from being lost the same way)."""
        conversation = self._conversation
        payload = pause.payload
        wire_id = pause.interrupt_id
        self.paused = True
        shown = conversation.pending.get(wire_id)
        if shown is not None and shown.frames:
            # A stream whose client never read this pause translated it and
            # stored what it sent: the replay of the pause
            # (`harness.studio._replay_pause`) sends the same frames, the
            # lineage as that stream left it, under fresh `seq`s.
            return [
                frame.model_copy(update={"seq": conversation.next_seq()}) for frame in shown.frames
            ]
        if pause.kind == APPROVE_PAUSE:
            frames: list[Any] = []
            note = payload.get("refusal_note")
            if isinstance(note, str) and note:
                # `harness.graph.planning`'s `planner` node sets this in three cases. Its
                # `"pending_refusal"` route (BUDGET_EXHAUSTED, or
                # QUESTION_FIXED on an entry with no amendment to hand back
                # as a new question), a refused amendment that still has a
                # `PENDING_APPROVAL` plan on record re-offered unmodified,
                # carries the refusal's sentence: the plan card below says
                # what is still approvable, and this says why the user is
                # seeing it again rather than the change they just asked
                # for. An `"ok"` draft made over a plan the node could not
                # read says so (`UNREADABLE_PLAN_NOTE`). The first draft
                # after an approved plan stopped and `plan_done` gave the
                # plan call back names the step it stopped at and why
                # (`ORCHESTRATOR_RETRY_NOTE_KEY`). Any other `"ok"` draft
                # carries no `refusal_note` and gets no message here.
                frames.append(
                    MessageDelta(event="message.delta", seq=conversation.next_seq(), text=note)
                )
                frames.append(
                    MessageComplete(
                        event="message.complete", seq=conversation.next_seq(), text=note
                    )
                )
            version = int(payload.get("version", 1))
            latest = conversation.latest_plan_version
            restarted_from: str | None = None
            # A first draft made after an earlier plan card in the turn. That
            # card is settled, so this one supersedes nothing, its version ids
            # are its own, and the card says it starts a plan. The turn's
            # first card has no earlier lineage to part from.
            new_plan = bool(payload.get("new_plan")) and latest is not None
            if new_plan:
                conversation.start_plan_lineage()
                latest = None
            elif payload.get("restarted"):
                # `harness.graph.planning`'s `planner` node drafted this plan from the
                # start, over a plan it could not read, so its version
                # counts from 1 on a line of its own. The ids given out so
                # far name versions of the plan it replaces: they are
                # forgotten, and the last card shown is superseded below.
                if latest is not None:
                    restarted_from = conversation.plan_version_ids[latest]
                conversation.plan_version_ids.clear()
                conversation.latest_plan_version = latest = None
            if latest is not None and version < latest:
                # An amendment or a replan raises the version (see plan.py's
                # `Plan.amend`), and a plan drafted over an unreadable one
                # arrives `restarted` and is handled above. A lower version
                # arriving here is a bug elsewhere, not a real re-offer, so
                # this plan gets a fresh wire id rather than `setdefault`
                # handing back the stale one already given out for that
                # version number, and `latest_plan_version` does not move
                # backwards.
                logger.error(
                    "studio plan version regressed: version=%s < latest_plan_version=%s",
                    version,
                    latest,
                )
                plan_version_id = _wire_id("plan")
                conversation.plan_version_ids[version] = plan_version_id
            else:
                plan_version_id = conversation.plan_version_ids.setdefault(
                    version, _wire_id("plan")
                )
                supersedes = (
                    conversation.plan_version_ids[latest]
                    if latest is not None and version > latest
                    else restarted_from
                )
                if supersedes is not None:
                    frames.append(
                        PlanVersioned(
                            event="plan.versioned",
                            seq=conversation.next_seq(),
                            plan_version_id=plan_version_id,
                            version=version,
                            supersedes=supersedes,
                        )
                    )
                conversation.latest_plan_version = version
            plan = _plan_from_payload(payload)
            unit_offers = card_unit_offers(pause.state, payload.get("revision"))
            # The planner decisions whose switch the server applies, read by a dry run
            # of each, whose time the plan card's span carries.
            started = time.perf_counter()
            switches = offered_slots(pause.state, plan)
            record_span(
                "plan.card",
                {
                    "dfo.plan_version": plan.version,
                    "dfo.switches_offered": len(switches),
                    "dfo.switch_dry_run_ms": round((time.perf_counter() - started) * 1000, 3),
                },
            )
            questions = plan_display.card_questions(plan)
            by_slot = {decision.slot: decision for decision in plan.decisions}
            named = functools.partial(plan_display.card_decision_text, plan=plan)
            option_named = functools.partial(plan_display.card_choice_text, plan=plan)
            revision = payload.get("revision")
            steps = [
                PlanStep(
                    id=str(row["id"]),
                    label=str(row["label"]),
                    description=str(row["description"]),
                    args=cast("dict[str, Any] | None", row["args"]),
                    gives_answer=bool(row["gives_answer"]),
                )
                for row in plan_display.card_rows(plan)
            ]
            # `plan.workflow.steps`' own ids are what `executor.run.
            # current_step_id` sets and `_ExecutorRecord.step_id` carries
            # (`plan_display.card_rows` reads the same ids off the same
            # steps to build `steps` above); the fallback covers a plan
            # whose workflow this payload's `_plan_from_payload` parse
            # somehow left unset. Recorded on the pending interrupt below so
            # `/interrupt` can restore it on whichever instance resumes the
            # turn, even a different one than the one that built this frame.
            step_order = (
                [step.id for step in plan.workflow.steps]
                if plan.workflow is not None
                else [step.id for step in steps]
            )
            step_labels = {step.id: step.label for step in steps}
            card_steps = plan_display.card_steps(plan)
            if self._surface_recorder is not None:
                self._surface_recorder.set_step_order(
                    current_conversation_id.get(), step_order, step_labels, card_steps
                )
            # A requirement cites only the card's rows: a caveat it cites
            # reaches the card as a caveat alone.
            requirements = [
                PlanRequirement.model_validate(row).model_copy(
                    update={
                        "decision_ids": [
                            slot
                            for slot in cast("list[str]", row["decision_ids"])
                            if slot in questions
                        ]
                    }
                )
                for row in plan_display.requirement_rows(plan)
            ]
            operations = [
                PlanOperation(**cast("dict[str, Any]", row))
                for row in plan_display.operation_rows(plan)
            ]
            asks = [
                PlanAsk(
                    ask=str(row["ask"]),
                    answered_by=cast("list[str]", row["answered_by"]),
                    declined=DROPPED_REASON
                    if row["dropped"]
                    else cast("str | None", row["reason"]),
                    not_computed=cast("str | None", row["not_computed"])
                    if row["answered_by"]
                    else None,
                )
                for row in plan_display.ask_rows(plan)
            ]
            decision_steps = plan_display.decision_steps(plan)
            decisions = [
                PlanDecision.model_validate(
                    {
                        "id": decision.get("slot", f"d{index + 1}"),
                        "question": questions[decision.get("slot", "")],
                        "chosen": option_named(
                            decision.get("chosen", ""), decision=held, options=offered
                        ),
                        "alternatives": (
                            [
                                option_named(option, decision=held, options=offered)
                                for option in decision["options"]
                            ]
                            if decision.get("options") is not None
                            else None
                        ),
                        # A reason saying only that Search's default holds says nothing.
                        "reason": ""
                        if _search_default(held)
                        else named(decision.get("rationale", ""), decision=held),
                        "resolved_by": _RESOLVED_BY_TO_WIRE.get(
                            decision.get("resolved_by", ""), "default"
                        ),
                        "step_ids": decision_steps.get(decision["slot"]),
                        "kind": _decision_kind(held, plan, unit_offers),
                        # A unit row words its choice and alternatives as its options.
                        **_choice_members(
                            held,
                            plan,
                            functools.partial(option_named, decision=held, options=offered),
                            unit_offers,
                            switches,
                        ),
                    }
                )
                for index, decision in enumerate(payload.get("decisions", []))
                if decision.get("slot") in questions
                for held in [by_slot.get(decision["slot"])]
                for offered in [decision.get("options") or ()]
            ]
            choices = _switchable(decisions)
            card = PlanProposed(
                event="plan.proposed",
                seq=conversation.next_seq(),
                interrupt_id=wire_id,
                plan_version_id=plan_version_id,
                version=version,
                title=plan_display.card_title(plan),
                summary=plan_display.card_summary(plan),
                steps=steps,
                decisions=decisions,
                actions=[
                    PlanAction.APPROVE,
                    PlanAction.AMEND,
                    PlanAction.REJECT,
                    *([PlanAction.SWITCH] if choices else []),
                ],
                revision=revision,
                requirements=requirements,
                operations=operations,
                asks=asks or None,
                moved=[PlanMoved.model_validate(moved) for moved in payload["moved"]]
                if payload.get("moved")
                else None,
                switch_failed=_switch_failed(payload),
                caveats=_caveats(plan),
                new_plan=True if new_plan else None,
            )
            frames.append(card)
            conversation.pending[wire_id] = _PendingInterrupt(
                adk_id=wire_id,
                kind="plan",
                plan_version=version,
                plan_revision=revision,
                step_order=tuple(step_order),
                step_labels=step_labels,
                card_steps=card_steps,
                choices=choices,
                card=card,
                frames=tuple(frames),
            )
            return frames
        # The graph's own `ask` node pauses with a `payload` that carries one
        # to three `questions`, each with its `candidates`. A lone question
        # is dismissed with the whole pause. Each of several may be left to
        # the agent. The planner node's pause on the planner's ask carries
        # the ask call's arguments as `payload`, one question
        # (`_planner_question`).
        asked = payload.get("questions")
        if asked:
            several = len(asked) > 1
            questions = [
                _asked_question(question, skippable=several, features=conversation.client_features)
                for question in asked
            ]
            skippable = not several
        else:
            questions = [_planner_question(payload)]
            skippable = True
        frame = ElicitationRequest(
            event="elicitation.request",
            seq=conversation.next_seq(),
            interrupt_id=wire_id,
            questions=questions,
            skippable=skippable,
        )
        conversation.pending[wire_id] = _PendingInterrupt(
            adk_id=wire_id,
            kind="elicitation",
            questions=tuple(
                _kept_question(question, entry)
                for question, entry in zip(questions, asked or [None], strict=True)
            ),
            skippable=skippable,
            frames=(frame,),
        )
        return [frame]

    def _step(
        self, step_id: str | None, label: str, status: StepStatus, **extra: Any
    ) -> ActivityStep:
        """A step frame; with no `step_id`, a fresh one minted from the frame's
        own seq, unique across every segment of the turn (`_wire_step_id`)."""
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
        correction: _CorrectionKey | None = None,
    ) -> ActivityStep:
        """`frame`, a failed step, kept under `key` for a later try to
        recover, or under `correction` for any later call under the same
        `_correction_key` when its refusal asked the model to correct the
        call."""
        step = (frame.step_id, frame.label, frame.tool)
        if correction is not None:
            self._uncorrected.setdefault(correction, []).append((self._calls, step))
        else:
            self._failed.setdefault(key, []).append(step)
        return frame

    def _corrected(self, correction: _CorrectionKey, order: int) -> list[_FailedStep]:
        """The shown steps awaiting correction under `correction` that a
        completed call, the `order`th made, corrects (`_take_corrected`), and
        the held refusals it corrects dropped."""
        _take_corrected(self._held, correction, order)
        return _take_corrected(self._uncorrected, correction, order)

    def _redrawn(self, args: Mapping[str, Any], order: int) -> list[_FailedStep]:
        """The failed `make_charts` steps that a completed call of it, the
        `order`th made with `args`, corrects: those refused before it was made
        whose refused charts it asks for again, every one."""
        corrected = self._redraws(_listed_charts(args), order)
        self._unredrawn = [entry for entry in self._unredrawn if entry[2] not in corrected]
        return corrected

    def _redraws(self, listed: frozenset[_ChartKey], order: int) -> list[_FailedStep]:
        """The failed `make_charts` steps a call, the `order`th made, asking
        for the charts `listed` draws again: those refused before it was made
        whose refused charts are all among `listed`."""
        return [step for before, keys, step in self._unredrawn if before < order and keys <= listed]

    def _recover(
        self, *keys: tuple[str, str], corrected: Sequence[_FailedStep] = ()
    ) -> list[ActivityStep]:
        """A `complete` frame on each failed step kept under `keys`, and on
        each in `corrected`, which a later try just made good. Studio keeps a
        step's latest status, so the failed line settles instead of standing
        beside the answer."""
        steps = [*corrected, *(step for key in keys for step in self._failed.pop(key, []))]
        return [
            self._step(step_id, label, StepStatus.COMPLETE, tool=tool, detail=_RECOVERED)
            for step_id, label, tool in steps
        ]

    def _unshown(self, record: _ExecutorRecord) -> bool:
        """A successful call no plan step made, to a tool whose work an
        agent tool call's own line already stands for: the data a fetch
        retrieved and checked, a skill it read, or a card `make_charts` read
        back. Failures always show."""
        return (
            record.step_id is None
            and record.tool in _UNSHOWN_RECORDED_TOOLS
            and record.result.get("outcome") != "refusal"
        )

    def _agent_status(self, event: AgentStatus) -> list[ActivityStep]:
        """An agent run starts under the status line `event` names: whatever
        the agent wrote before was interim. A plan hand-back with no plan
        shows the failed step first."""
        self._final_text = ""
        self._narration = []
        self._unanswered = []
        frames: list[ActivityStep] = []
        if event.text == ORCHESTRATOR_PLAN_FAILED_STATUS:
            frames.extend(self._close_status())
            code = event.failure.get("code") if isinstance(event.failure, Mapping) else None
            detail = failure_detail({"code": code})
            frames.append(
                self._failed_step(
                    _PLAN_MADE, self._step(None, _PLAN_FAILED, StepStatus.FAILED, detail=detail)
                )
            )
        # The agent reads the planner's answer under its own line. A plan
        # hand-back's status is the line the execute node's end opened,
        # which keeps running.
        frames.extend(self._open_status(event.text))
        return frames

    def _agent_text(self, text: str) -> list[Any]:
        """Answer text as the model streams it. A held removal's update
        waits for a drawing line or the segment's end, so it never goes
        out between deltas."""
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
        """The paragraph break a response's first text streams after the text an
        earlier response streamed beside its calls, so the deltas add up to the
        narration `finish` joins."""
        if self._streamed_text or self._final_text or not self._narration:
            return []
        return [MessageDelta(event="message.delta", seq=self._conversation.next_seq(), text="\n\n")]

    def _agent_response(self, parts: Sequence[types.Part]) -> list[Any]:
        """A finished model response: its text, unless it streamed already,
        and a running step for each call it makes."""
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
            # A skill read shows no step, so the line it ran under keeps
            # running and notes the read until its answer comes.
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
            measure = self._measure(args.get("spec_id")) if name == "fetch" else None
            label = _tool_call_label(name, args, measure)
            detail = self._call_detail(name, args)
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
                # The held removal goes out beside the first line that
                # announces a card to replace the removed ones. A line that
                # announces none leaves it held, since no placeholder would
                # fill the gap.
                if frame.coming:
                    frames.extend(self._release_removal())
        # A response that draws nothing releases nothing. The held removal waits
        # for a later drawing line or the segment's end (`release_removal`).
        return frames

    def _announce(
        self, call_id: str | None, step_id: str, args: Mapping[str, Any]
    ) -> list[ComingCard]:
        """The `ComingCard` of each chart a `make_charts` call with `args`
        asks for, up to the `MAX_CHARTS_PER_CALL` it draws, each kept by its
        call and entry index for the card that fills it (`_coming`). An entry
        whose type or title does not read is left out, its index kept, and so
        is every entry of a call with no id, whose cards no record ties to it."""
        if not call_id:
            return []
        coming = []
        for index, chart in enumerate(_asked_charts(args)[:MAX_CHARTS_PER_CALL]):
            if not isinstance(chart, Mapping):
                continue
            kind, title = chart.get("type"), chart.get("title")
            # The arguments are the model's, read before the tool validates
            # them, so a type of any other kind is left to that check.
            if not isinstance(kind, str) or kind not in _CHART_TYPES or not isinstance(title, str):
                continue
            placeholder = f"{step_id}.{index}"
            self._coming[(call_id, index)] = placeholder
            coming.append(ComingCard(placeholder_id=placeholder, type=kind, title=title))
        return coming

    def _answered(self, answers: Sequence[types.FunctionResponse]) -> list[types.FunctionResponse]:
        """The answers of the agent's latest response's calls, in call order:
        each of `answers` that answers one, and, for a hand-off call none of
        them answers, the record of its hand-off.

        Pydantic AI answers every call of a response but a deferred one, and
        the agent's tools defer a call only on a hand-off they recorded
        (`orchestrator.agent`), so such a call handed off, and the run ends
        on it.
        An answer to no call of the response is the hand-back a resumed run
        opens on, which its status line shows (`_agent_status`)."""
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
        self, responses: list[types.FunctionResponse], records: list[_ExecutorRecord]
    ) -> list[Any]:
        """The frames of `records`, the calls the answered tools made, then
        each of `responses` closing its call's step, then the status line the
        agent's next model call runs under."""
        frames: list[Any] = await self._record_frames(records)
        # What the agent's next model call reads: (tool, arguments, result,
        # failed, the call's running detail unless its step failed) for each
        # response a status line can name.
        read: list[tuple[str, dict[str, Any], dict[str, Any], bool, str | None]] = []
        # The asks of a plan hand-off this batch answered, and the kind of
        # hand-off ("plan", "ask") the agent's tools recorded.
        planned: str | None = None
        handed_off: str | None = None
        for response in responses:
            # A hand-off counts once the tool recorded it; a refused or
            # failed one leaves the model to answer, and that text shows.
            answer = response.response or {}
            if answer.get(HANDED_OFF):
                handed_off = str(answer[HANDED_OFF])
            # A failure's reason is written for the model, so its line
            # shows the sentence for its code.
            failed = "error" in answer or "refusal" in answer
            order = self._call_order.pop(response.id or "", 0)
            quiet = self._quiet_calls.pop(response.id or "", None)
            if quiet is not None:
                name, args = quiet
                if name == "plan" and not failed:
                    planned = _asks_detail(args)
                if failed and _asks_correction(answer):
                    self._held.setdefault(_correction_key(name, args), []).append(
                        (self._calls, _answer_failure(answer))
                    )
                elif failed:
                    frames.append(
                        self._failed_step(
                            _retry_key(name, args),
                            self._step(
                                None,
                                _tool_call_label(name, {}),
                                StepStatus.FAILED,
                                tool=name,
                                detail=_answer_failure(answer),
                            ),
                        )
                    )
                else:
                    corrected = self._corrected(_correction_key(name, args), order)
                    frames.extend(self._recover(_retry_key(name, args), corrected=corrected))
                continue
            opened = self._open_calls.get(response.id or "")
            if opened is None:
                continue
            if response.name == "make_charts":
                # The line closes, and its placeholders no card named end with it.
                self._coming = {
                    key: value for key, value in self._coming.items() if key[0] != response.id
                }
            step_id, label, args, started, running = opened
            if failed:
                status, detail = StepStatus.FAILED, _answer_failure(answer)
            else:
                status, detail = self._outcome(response.name or "", args, answer)
                if response.name == "search":
                    self._offered_text |= _offered_text(args, answer)
            # Studio closes a `pending` line only on a frame with a duration;
            # every other status closes it by itself.
            timed = (
                {"duration_ms": int((time.monotonic() - started) * 1000)}
                if status is StepStatus.PENDING
                else {}
            )
            frame = self._step(step_id, label, status, tool=response.name, detail=detail, **timed)
            key = _retry_key(response.name or "", args)
            charted = response.name == "make_charts"
            to_correct = _charts_to_correct(args, answer) if charted else frozenset()
            if status is StepStatus.FAILED and to_correct:
                self._unredrawn.append((self._calls, to_correct, (step_id, label, response.name)))
                frames.append(frame)
            elif status is StepStatus.FAILED:
                correction = _correction_key(response.name or "", args)
                frames.append(
                    self._failed_step(
                        key, frame, correction=correction if _asks_correction(answer) else None
                    )
                )
            else:
                frames.append(frame)
                if status is StepStatus.COMPLETE:
                    corrected = self._corrected(_correction_key(response.name or "", args), order)
                    if charted:
                        corrected += self._redrawn(args, order)
                    frames.extend(self._recover(key, corrected=corrected))
            if response.name in _READING_STAGES:
                kept = None if status is StepStatus.FAILED else running
                read.append((response.name or "", args, answer, failed, kept))
        if not responses:
            return frames
        if handed_off == "plan":
            # The planner node opens this same line as it starts, which
            # keeps this one running through the hand-off.
            frames.extend(self._open_status(_WORKING_ON_PLAN, detail=planned))
        elif handed_off is None:
            responded = {response.name or "" for response in responses}
            frames.extend(self._reading_status(read, records, responded))
        # A skill read the line noted is over: the agent's next model call starts.
        frames.extend(self._end_note())
        return frames

    def _call_detail(self, name: str, args: dict[str, Any]) -> str | None:
        """The running detail of an agent tool call, from its arguments, cut
        at a word to `_LINE_DETAIL_CAP`: the words a search looks for, led by
        `again: ` when it sends the user's words for one part an earlier
        result offered that search for (`_searches_part_again`), and the
        charts a `make_charts` call draws (`_charts_detail`)."""
        if name == "search":
            searched = _searched_for(args)
            if not searched:
                return None
            again = _searches_part_again(args, offered=self._offered_text)
            return _cut_at_word(f"again: {searched}" if again else searched, _LINE_DETAIL_CAP)
        if name == "make_charts":
            listed = _listed_charts(args)
            again = bool(listed) and bool(self._redraws(listed, self._calls))
            return _charts_detail(args, again=again)
        return None

    def _reading_status(
        self,
        read: list[tuple[str, dict[str, Any], dict[str, Any], bool, str | None]],
        records: list[_ExecutorRecord],
        responded: set[str],
    ) -> list[ActivityStep]:
        """The status line the agent's next model call runs under, naming
        what it reads: the batch's latest stage (`_READING_STAGES`), with the
        limits its results state as `detail`. A batch with no reading stage
        reads about DFO after `explain_dfo`, the datasets DFO holds after
        `sources`, and otherwise, after a refused
        hand-off, works out the next step; a batch of skill reads alone opens
        none, so the line it ran under keeps running. `records` are the calls
        the batch's tools made, drained with its responses; `responded` names
        every tool the batch answered. The charts line carries what the first
        `make_charts` call that succeeded drew, as that call's line did, and
        no detail when every one failed."""
        names = {name for name, *_ in read}
        stage = next((stage for stage in _READING_STAGES if stage in names), None)
        if stage is None:
            if "explain_dfo" in responded:
                return self._open_status(_READING_ABOUT_DFO)
            if "sources" in responded:
                return self._open_status(_READING_DFO_HOLDINGS)
            if responded - _SKILL_READS:
                return self._open_status(_WORKING_OUT_NEXT_STEP)
            return []
        results = [
            (args, answer, failed) for name, args, answer, failed, _ in read if name == stage
        ]
        if stage == "make_charts":
            label = _READING_LABELS[stage]
            detail = next(
                (running for name, *_, running in read if name == stage and running), None
            )
        elif stage == "fetch":
            label, detail = self._looking_at(results, records)
        elif stage == "search":
            label = _READING_LABELS[stage]
            limits = (_search_limits(answer) for _, answer, failed in results if not failed)
            detail = "; ".join(limit for limit in limits if limit)
        elif stage == "recall" and all(_is_canvas_listing(stage, args) for args, *_ in results):
            label, detail = _READING_CANVAS, None
        else:
            label, detail = _READING_LABELS[stage], None
        return self._open_status(label, detail=detail[:_STEP_DETAIL_CAP] if detail else None)

    def _looking_at(
        self,
        fetched: list[tuple[dict[str, Any], dict[str, Any], bool]],
        records: list[_ExecutorRecord],
    ) -> tuple[str, str | None]:
        """The line and detail for a batch of fetches. One fetch names its
        measure, and the years its data covers when its retrieval states
        them, with its summary as detail; several list each measure and
        summary in the detail."""
        if len(fetched) == 1:
            args, answer, failed = fetched[0]
            measure = None if failed else self._measure(args.get("spec_id"))
            if measure is None:
                return _LOOKING_AT_DATA, None
            years = self._fetched_years(records).get(str(args.get("spec_id")))
            label = f"Looking at {measure}, {years}" if years else f"Looking at {measure}"
            summary = answer.get("summary")
            return label, str(summary) if summary else None
        lines = []
        for args, answer, failed in fetched:
            if failed:
                continue
            pieces = (self._measure(args.get("spec_id")), answer.get("summary"))
            lines.append(": ".join(str(piece) for piece in pieces if piece))
        return _LOOKING_AT_DATA, "; ".join(line for line in lines if line) or None

    def _fetched_years(self, records: list[_ExecutorRecord]) -> dict[str, str]:
        """The years each fetch's retrieval in `records` covers, such as 2000-2023,
        by spec_id, read off the manifest the retrieval recorded. Empty with
        no surface recorder to read manifests through."""
        if self._surface_recorder is None:
            return {}
        years: dict[str, str] = {}
        for record in records:
            if (
                record.tool != "get_data"
                or record.step_id is not None
                or record.result.get("outcome") != "ok"
            ):
                continue
            for ref in record.result.get("frame_refs") or []:
                manifest = self._surface_recorder.retrieval_manifest(frame_ref=ref) or {}
                window = (manifest.get("coverage") or {}).get("window") or {}
                start, end = window.get("start_year"), window.get("end_year")
                if isinstance(start, int) and isinstance(end, int):
                    years[str(record.args.get("spec_id"))] = _year_span(start, end)
        return years

    def _outcome(
        self, name: str, args: dict[str, Any], answer: dict[str, Any]
    ) -> tuple[StepStatus, str | None]:
        """A call that returned no error or refusal: its status and detail."""
        if name == "search":
            return StepStatus.COMPLETE, _search_detail(_searched_for(args), answer)
        if name == "fetch":
            return StepStatus.COMPLETE, _facts(answer.get("summary"), answer.get("period_note"))
        if name == "make_charts":
            return _charts_outcome(args, answer)
        if name == "explain_dfo":
            return StepStatus.COMPLETE, _explain_detail(answer)
        if name == "sources":
            return StepStatus.COMPLETE, _sources_detail(answer)
        return StepStatus.COMPLETE, None

    def _measure(self, spec_id: Any) -> str | None:
        """The measure a search in this conversation returned `spec_id` for,
        in the question's words: from this turn's readings, which a resumed
        segment keeps, then earlier turns', newest first."""
        turns = [self._conversation.turn_readings] + [
            turn.get("readings") or [] for turn in reversed(self._conversation.turns)
        ]
        for readings in turns:
            for reading in reversed(readings):
                offered = [reading.get("spec_id")] + [
                    candidate.get("spec_id") for candidate in reading.get("candidates") or []
                ]
                if spec_id in offered and reading.get("text"):
                    return str(reading["text"])
        return None

    def _block_of(self, spec_id: str) -> dict[str, Any] | None:
        """The spec block of `spec_id`: this turn's, else an earlier turn's."""
        return self._conversation.turn_specs.get(spec_id) or self._conversation.earlier_block(
            spec_id
        )

    def _record_chips(self, chips: list[ApplyChoiceSuggestion]) -> None:
        """Record the turn's chip events in telemetry, each a `scope_choice.*` event.

        `applied` or `not_applied` for a turn asked to apply a chip
        (`ConversationState.turn_applied_choice`), by whether the `seed` node
        applied it; `kept` or `reversed` when the turn before applied one, by
        whether this turn moved its choice back
        (`harness.turn_records.chip_kept`); and `chips_shown` when the answer
        offers `chips`.
        """
        asked = self._conversation.turn_applied_choice
        if asked:
            outcome = "applied" if asked.get("spec_id") else "not_applied"
            logger.info("scope choice %s: choice_id=%s", outcome, asked.get("choice_id"))
            record_event(
                f"scope_choice.{outcome}",
                level="DEFAULT",
                metadata={key: str(value) for key, value in asked.items()},
            )
        self._record_chip_kept()
        if chips:
            logger.info("scope chips shown: %d", len(chips))
            record_event(
                "scope_choice.chips_shown",
                level="DEFAULT",
                metadata={
                    "count": len(chips),
                    "choice_ids": ",".join(dict.fromkeys(chip.choice_id for chip in chips)),
                    "option_ids": ",".join(chip.option_id for chip in chips),
                },
            )

    def _record_chip_kept(self) -> None:
        """Record whether this turn kept the chip the turn before it applied
        (`harness.turn_records.chip_kept`), as `scope_choice.kept` or
        `scope_choice.reversed`. Nothing when that turn applied none."""
        turns = self._conversation.turns
        applied = turns[-1].get("applied_choice") if turns else None
        if not applied or not applied.get("spec_id"):
            return
        kept = chip_kept(applied, self._conversation.turn_readings)
        outcome = "kept" if kept else "reversed"
        logger.info("scope choice %s: choice_id=%s", outcome, applied.get("choice_id"))
        record_event(
            f"scope_choice.{outcome}",
            level="DEFAULT",
            metadata={
                "choice_id": str(applied.get("choice_id")),
                "option_id": str(applied.get("option_id")),
            },
        )

    async def finish(self, *, new_question: str | None = None) -> list[Any]:
        """Frames that close a segment that ran to the end of its events. A
        segment that did not pause closes the turn on the agent's answer,
        followed by one sentence for each loose match the turn used
        (`harness.turn_records.loose_match_notes`), the line on how its
        figures were counted (`harness.turn_records.basis_line`) and the
        sentences on the partial and projected years its cards drew or left
        out (`harness.turn_records.held_back_line`), sent as a last
        `message.delta` so the deltas still add up to the `message.complete`
        text and the stored turn keeps them. The turn record keeps the notes
        and the lines apart from the answer (`ConversationState.close_turn`),
        so a later turn's model reads the answer alone, with no text of the
        code's own to restate. An answered turn's chips are the one that asks
        for the projected years a card left out
        (`harness.turn_records.projection_chip`), then its scope chips.

        A turn whose agent closed with no text, or with whitespace, after the turn
        drew cards is answered by its cards. Its reply is the text the agent
        streamed beside its calls, each response's own paragraph, followed by the
        same notes, line and chips; a turn with none of these sends no
        `message.complete`. Its record keeps the cards as the answer a later turn's
        model reads (`ConversationState.cards_answer`) and the narration as the reply a
        reload shows.

        `new_question` is the user's words a turn ended on when the planner
        read them, typed on the plan card, as a different question
        (`harness.graph.state.NEW_QUESTION_KEY`). The turn's record says it
        ended so (`studio_state.NEW_QUESTION`), and `done` carries the words
        for the client to send as the next turn."""
        frames: list[Any] = [
            *self._take_restored(),
            *await self._drain_recorder(),
            *self._close_status(),
        ]
        # A held refusal no later call corrected is a failed step after all.
        frames.extend(
            self._step(
                None, _tool_call_label(tool, {}), StepStatus.FAILED, tool=tool, detail=detail
            )
            for (tool, _), held in self._held.items()
            for _, detail in held
        )
        self._held.clear()
        if self.paused:
            return frames
        set_aside = bool(new_question)
        if new_question:
            # The planner ended the turn before the agent answered: the reply
            # says the plan was set aside, for a client that does not read
            # `done.new_question`.
            self._final_text = SET_ASIDE_REPLY
        if not self._final_text.strip():
            self._final_text = ""
        # A turn whose cards answer it, the agent closing with no text, shows the
        # user what it streamed beside its calls, and closes with the same notes,
        # line and chips as one with text. Its record keeps the cards as its answer
        # (`cards_answer`), for a later turn's model, and the narration as what a
        # reload shows (`shown_answer`).
        shown_cards = bool(self._conversation.turn_cards_shown()) and not set_aside
        answer, shown = self._final_text, None
        if not self._final_text and shown_cards:
            shown = self._final_text = "\n\n".join(self._narration)
            answer = self._conversation.cards_answer()
        notes, basis, held = None, None, None
        # A set-aside turn's reply is the code's own, with no figures to note.
        answered = (bool(self._final_text) or shown_cards) and not set_aside
        if answered or self._final_text:
            notes = (
                None
                if not answered
                else " ".join(
                    loose_match_notes(
                        self._conversation.turn_readings,
                        specs=self._conversation.turn_specs,
                        plans=self._conversation.turn_plans,
                    )
                )
                or None
            )
            basis = (
                basis_line(
                    self._conversation.turn_readings,
                    specs=self._conversation.turn_specs,
                    plans=self._conversation.turn_plans,
                )
                if answered
                else None
            )
            held = (
                held_back_line(
                    self._conversation.turn_cards_shown(),
                    projection_asked=self._conversation.turn_projection_asked,
                )
                if answered
                else None
            )
            blocks = [block for block in (notes, basis, held) if block]
            closing = (
                "".join(f"\n\n{block}" for block in blocks)
                if self._final_text
                else "\n\n".join(blocks)
            )
            if closing:
                self._final_text += closing
                frames.append(
                    MessageDelta(
                        event="message.delta", seq=self._conversation.next_seq(), text=closing
                    )
                )
        if self._final_text:
            self._conversation.turn_final_text = self._final_text
            frames.append(
                MessageComplete(
                    event="message.complete",
                    seq=self._conversation.next_seq(),
                    text=self._final_text,
                )
            )
        # `close_turn` below appends this turn's record, so its number is the
        # count of records before it, plus one.
        turn = len(self._conversation.turns) + 1
        chips = (
            [
                ApplyChoiceSuggestion(kind="apply_choice", turn=turn, **chip._asdict())
                for chip in scope_chips(
                    self._conversation.turn_readings, specs=self._conversation.turn_specs
                )
            ]
            if answered
            else []
        )
        self._record_chips(chips)
        projection = (
            projection_chip(
                self._conversation.turn_cards_shown(),
                block_of=self._block_of,
                projection_asked=self._conversation.turn_projection_asked,
            )
            if answered
            else None
        )
        self._conversation.close_turn(
            final_text=answer,
            match_notes=notes,
            basis_line=basis,
            held_line=held,
            new_question=new_question,
            shown_answer=shown,
        )
        frames.append(
            Suggestions(
                event="suggestions",
                seq=self._conversation.next_seq(),
                items=[*([projection] if projection is not None else []), *chips],
            )
        )
        frames.append(
            Done(
                event="done",
                seq=self._conversation.next_seq(),
                trace_id=self._conversation.trace_id,
                composition=self._conversation.composition,
                new_question=new_question or None,
            )
        )
        return frames


# The step a plan hand-back with no plan shows, detailed by the sentence the
# failure table has for the refusal's code. The closing message says what
# could not be calculated.
_PLAN_FAILED = "No plan could be made"

# The `detail` of a failed step a later try of the same step made good.
_RECOVERED = "This worked on a later try."
# The key of a plan hand-back with no plan, which a later plan made recovers.
_PLAN_MADE = ("plan", "made")


# A failed step a later try can recover: its wire step id, label and tool.
type _FailedStep = tuple[str, str, str | None]


type _CorrectionKey = tuple[str, bool]


def _correction_key(name: str, args: Mapping[str, Any]) -> _CorrectionKey:
    """What a later completed call must share with a refused one to correct it:
    the tool, and for `get_skill` whether the call reads a file, given a `path`,
    or a skill's first page. A null `path` reads the first page, as an absent
    one does."""
    return (name, name == "get_skill" and args.get("path") is not None)


def _take_corrected[T](
    queue: dict[_CorrectionKey, list[tuple[int, T]]], key: _CorrectionKey, order: int
) -> list[T]:
    """The entries `queue` holds under `key` that a completed call, the
    `order`th made, corrects, taken out of it: those refused before it was
    made. A call made beside a refused one, in the same batch, corrects
    nothing."""
    queued = queue.pop(key, [])
    if kept := [entry for entry in queued if entry[0] >= order]:
        queue[key] = kept
    return [entry for before, entry in queued if before < order]


def _retry_key(name: str, args: Mapping[str, Any]) -> tuple[str, str]:
    """What makes a later call the same step tried again: the same tool with
    the same arguments. A plan hand-off is keyed by its tool alone, since a
    turn plans one question and the agent rewords its brief on a retry."""
    if name == "plan":
        return (name, "")
    return (name, json.dumps(args, sort_keys=True, default=str))


# Agent tools whose calls show only when they fail.
_QUIET_CALLS = frozenset({"plan", "get_skill"})
_SKILL_READS = frozenset({"get_skill"})
# The calls that write a plan: the served planner's `plan`
# (`planner.minimal.declaration.PLAN_NAME`), and `propose_plan` and `reject_plan`,
# which no planner sends now and which stay here so a conversation stored with them
# still reads. Each response runs its first and refuses the rest unrun.
_PLAN_CALLS = frozenset({PROPOSE_PLAN, "reject_plan", PLAN_NAME})


def _running_plan_call(names: Sequence[str]) -> int | None:
    """The place, among one response's call `names` in order, of the plan call that
    runs (`_PLAN_CALLS`), or `None` when there is none."""
    return next((place for place, name in enumerate(names) if name in _PLAN_CALLS), None)


def _minimal_plan_answer(answer: Mapping[str, Any]) -> dict[str, Any]:
    """The minimal planner's answer to a `plan` call as a `propose_plan` answer reads
    to `_proposal_answered`: its outcome, and the code of the first problem it lists
    when it states none of its own (`planner.minimal.agent`)."""
    problems = answer.get("problems") or ()
    first = problems[0] if problems and isinstance(problems[0], Mapping) else {}
    return {"outcome": answer.get("outcome"), "code": answer.get("code") or first.get("code")}


# The tools whose results the agent's next model call reads under a status
# line, latest stage first: a batch that mixes them is named by the first.
_READING_STAGES = ("make_charts", "fetch", "search", "recall")
_READING_LABELS = {
    "make_charts": "Going over the charts",
    "search": "Reading what the search found",
    "recall": "Reading the earlier turn",
}
_LOOKING_AT_DATA = "Looking at the data"
_READING_CANVAS = "Going over your canvas"
_READING_ABOUT_DFO = "Going over the notes on DFO"
_READING_DFO_HOLDINGS = "Going over the datasets DFO holds"
_WORKING_OUT_NEXT_STEP = "Working out the next step"
# Recorded calls an agent tool makes on its own behalf (`fetch` retrieves
# and checks its data, a skill read goes through the surface, `make_charts`
# reads back a card on the canvas), shown only when they fail.
_UNSHOWN_RECORDED_TOOLS = frozenset(
    {"get_data", "describe_frame", "describe_component", "get_skill"}
)

_ORCHESTRATOR_TOOL_LABELS = {
    "search": "Searching for data",
    "fetch": "Fetching data",
    "ask_user": "Asking you a question",
    "plan": _WORKING_ON_PLAN,
    "explain_dfo": "Reading about DFO",
    "sources": "Checking the datasets DFO holds",
    "recall": "Looking back at an earlier turn",
    "remove_cards": "Removing cards from the canvas",
    "get_skill": "Reading background notes",
}


def _tool_call_label(name: str, args: dict[str, Any], measure: str | None = None) -> str:
    """A status line for one of the orchestrator's tool calls, from its
    arguments; a fetch names `measure`, what a search said its spec_id reads
    as."""
    if name == "fetch" and measure:
        return f"Fetching {measure}"
    if name == "make_charts":
        count = len(_asked_charts(args))
        return f"Making {count} chart{'s' if count != 1 else ''}"
    if _is_canvas_listing(name, args):
        return "Looking at your canvas"
    return _ORCHESTRATOR_TOOL_LABELS.get(name) or _step_label(name)


def _is_canvas_listing(name: str, args: dict[str, Any]) -> bool:
    """A `recall` of the whole canvas, not of an earlier turn or one card."""
    return name == "recall" and args.get("part") == "canvas" and not args.get("component_id")


def _searched_for(args: dict[str, Any]) -> str | None:
    """What a `search` call looked for: the `text` it sent, otherwise each
    part's `variable` with its entities' texts in brackets when it has any
    ("ODA (Kenya), ODA (Uganda)"), each rendering once, joined by ", ". It is None
    when the call names neither.

    The arguments are the model's, read before any validation, so a value of
    the wrong shape counts as absent."""
    text = args.get("text")
    if isinstance(text, str) and text.strip():
        return text
    parts = args.get("parts")
    if not isinstance(parts, list):
        return None
    rendered = [
        _searched_part(variable, part.get("entities"))
        for part in parts
        if isinstance(part, Mapping)
        and isinstance(variable := part.get("variable"), str)
        and variable.strip()
    ]
    return ", ".join(dict.fromkeys(rendered)) or None


def _searched_part(variable: str, entities: object) -> str:
    """`variable` with the texts of `entities` that are mappings with a text in brackets."""
    texts = [
        entity_text
        for entity in (entities if isinstance(entities, list) else ())
        if isinstance(entity, Mapping)
        and isinstance(entity_text := entity.get("text"), str)
        and entity_text.strip()
    ]
    return f"{variable} ({', '.join(texts)})" if texts else variable


def _searches_part_again(args: Mapping[str, Any], *, offered: set[str]) -> bool:
    """Whether a `search` call sends the user's words for one part an earlier
    result `offered` that search for: `text` beside exactly one part
    (`harness.orchestrator_tools.RETRY_WITH_TEXT`), whose `_part_key` is
    among `offered`."""
    text, parts = args.get("text"), args.get("parts")
    if not (isinstance(text, str) and text.strip() and isinstance(parts, list) and len(parts) == 1):
        return False
    return _part_key(parts[0]) in offered


def _offered_text(args: Mapping[str, Any], answer: Mapping[str, Any]) -> set[str]:
    """The `_part_key` of each part a parsed `search` call sent whose result
    offers a search with the user's words (`retry_with_text`).

    `search` answers parts in the order asked, so a result names the part at
    its own position when the counts agree. When they do not, a result that
    offers the search for any part offers it for every part the call sent."""
    sent = args.get("parts")
    found = answer.get("parts")
    if not isinstance(sent, list) or not isinstance(found, list):
        return set()
    offered = [isinstance(part, Mapping) and "retry_with_text" in part for part in found]
    if len(sent) != len(found):
        offered = [any(offered)] * len(sent)
    keys = (_part_key(part) for part, due in zip(sent, offered, strict=True) if due)
    return {key for key in keys if key is not None}


def _part_key(part: object) -> str | None:
    """A search part as the user reads it (`_searched_part`), in lower case
    with each run of whitespace one space; None for a part with no
    `variable`. A part sent again unchanged has the same key."""
    if not isinstance(part, Mapping):
        return None
    variable = part.get("variable")
    if not isinstance(variable, str) or not variable.strip():
        return None
    return " ".join(_searched_part(variable, part.get("entities")).lower().split())


def _first_and_more(first: str, *, more: int) -> str:
    """`first`, then `+<more> more` when `more` is above zero, joined with
    " · ". `first` is cut at a word (`_cut_at_word`) so that the whole, the
    count included, fits in `_LINE_DETAIL_CAP`."""
    tail = f" \u00b7 +{more} more" if more > 0 else ""
    return f"{_cut_at_word(first, _LINE_DETAIL_CAP - len(tail))}{tail}"


def _texts(items: object, key: str) -> list[str]:
    """The non-blank string under `key` of each mapping in `items`, stripped,
    in order; empty when `items` is not a list. The model's arguments are
    read before any validation, so a value of the wrong shape counts as
    absent."""
    texts = (
        item.get(key)
        for item in (items if isinstance(items, list) else ())
        if isinstance(item, Mapping)
    )
    return [text.strip() for text in texts if isinstance(text, str) and text.strip()]


def _asks_detail(args: Mapping[str, Any]) -> str | None:
    """What a plan is drafted for, from the agent's `plan` call: the first
    output its `asks` name, and how many more it names."""
    asks = _texts(args.get("asks"), "text")
    return _first_and_more(asks[0], more=len(asks) - 1) if asks else None


def _charts_detail(args: Mapping[str, Any], *, again: bool) -> str | None:
    """What a `make_charts` call draws: the title of the first chart it asks
    for, or of the first chart that states one when that chart has none, and
    how many more entries its `charts` holds, led by `again: ` when it draws
    charts a refusal asked to correct earlier on the same stream
    (`_Translator._unredrawn`); a redraw after the turn paused for a question
    to the user is not led by it."""
    charts = _asked_charts(args)
    titles = _texts(charts, "title")
    if not titles:
        return None
    lead = "again: " if again else ""
    return _first_and_more(f"{lead}{titles[0]}", more=len(charts) - 1)


def _search_detail(searched: str | None, answer: dict[str, Any]) -> str | None:
    """A search's result in words: what it looked for, what it found (a definite
    part by the measure it resolved to), and what it did not find with the
    reason Search gave."""
    found: list[str] = []
    missed: list[str] = []
    for part in answer.get("parts") or []:
        variable = str(part.get("variable") or "a measure")
        status = part.get("status")
        if status == "definite":
            found.append(str(part.get("resolved") or variable))
        elif status == "candidates":
            found.append(f"{variable} (more than one reading)")
        elif status == "no_data":
            missed.append(f"no data for {variable}")
        elif status == "unsupported":
            missed.append(f"no supported dataset for {variable}")
        else:
            missed.append(f"no match for {variable}")
    outcome = []
    if found:
        outcome.append("Found " + ", ".join(found))
    outcome.extend(missed)
    if not answer.get("parts") and answer.get("kind") not in (None, "resolution"):
        outcome.append(str(answer["kind"]))
    words = "; ".join(outcome)
    text = " · ".join(str(piece) for piece in (searched, words) if piece)
    text = text[:_STEP_DETAIL_CAP]
    if answer.get("kind") == "catalogue":
        read = _named_source_facts(answer.get("sources"))
        return _capped_facts([text, *read.counts, *read.named, *read.listing])
    return text or None


def _search_limits(answer: dict[str, Any]) -> str | None:
    """What a search result says limits the answer, in the words it already
    holds: each found measure's years, the parts with more than one reading,
    and the parts with no data. Codes, ids and the resolver's warnings,
    which can name dcids, stay out."""
    limits: list[str] = []
    for part in answer.get("parts") or []:
        variable = str(part.get("variable") or "a measure")
        status = part.get("status")
        if status == "definite":
            window = part.get("window") or {}
            start, end = window.get("start"), window.get("end")
            if isinstance(start, int) and isinstance(end, int):
                limits.append(f"{part.get('resolved') or variable}, {_year_span(start, end)}")
        elif status == "candidates":
            count = len(part.get("candidates") or [])
            limits.append(f"{variable}: {count} possible readings")
        elif status == "no_data":
            limits.append(f"no data for {variable}")
        elif status == "unsupported":
            limits.append(f"no supported dataset for {variable}")
    return "; ".join(limits) or None


def _year_span(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}\u2013{end}"


# A line of a `sources` digest that states facts a reply may quote: the counts
# sentence, a dataset's heading, a dataset's `Coverage:` line, or a catalogue
# line `- label [ref] (years; cadence; licence)`.
_DOCUMENT_HEADING = re.compile(r"^# (?P<label>.+?) \[[^\]]+\]\s*$")
# How a named publisher's summary heading opens (`data_mcp.sources_tool._publisher_summary`).
_PUBLISHER_HEADING = "Datasets DFO holds from "
# The facts run to the last `)` before the line end or the ` -- ` that opens a
# description, so a licence holding its own parentheses stays whole.
_CATALOGUE_LINE = re.compile(r"^- (?P<label>.+?) \[[^\]]+\](?: \((?P<facts>.*?)\))?(?: -- .*)?$")


class _DocumentFacts(NamedTuple):
    """The facts of one `sources` digest, in the order a capped detail keeps
    them: the counts sentence, the dataset's own facts (heading and
    `Coverage:` line), then the catalogue's listing lines."""

    counts: list[str]
    named: list[str]
    listing: list[str]


def _document_facts(text: object) -> _DocumentFacts:
    """The facts a `sources` digest (`data_mcp.sources_tool`) states for a
    reply to quote: its counts sentence, each dataset's label, and its
    years and other parenthesised facts or `Coverage:` line. Descriptions,
    methodology and notes stay out, so the grounding check reads the figures
    the model may cite."""
    facts = _DocumentFacts([], [], [])
    for line in str(text or "").splitlines():
        if line.startswith("DFO holds "):
            facts.counts.append(line)
        elif line.startswith("Coverage:"):
            facts.named.append(line)
        elif heading := _DOCUMENT_HEADING.match(line):
            # A named publisher's heading names no dataset.
            if not heading["label"].startswith(_PUBLISHER_HEADING):
                facts.named.append(heading["label"])
        elif entry := _CATALOGUE_LINE.match(line):
            facts.listing.append(
                f"{entry['label']} ({entry['facts']})" if entry["facts"] else entry["label"]
            )
    return facts


def _named_source_facts(named: object) -> _DocumentFacts:
    """The `_document_facts` of each source a catalogue answer names, each
    source's label first, the groups of all sources joined. A document heading that
    repeats the label is left out. A source with no `documentation` or
    `datasets` (unlisted, or refused) adds nothing, its label included."""
    facts = _DocumentFacts([], [], [])
    for source in named if isinstance(named, list) else ():
        if not isinstance(source, Mapping):
            continue
        text = source.get("documentation") or source.get("datasets")
        if not text:
            continue
        read = _document_facts(text)
        label = str(source.get("label") or "")
        if label:
            facts.named.append(label)
        facts.counts.extend(read.counts)
        facts.named.extend(fact for fact in read.named if fact != label)
        facts.listing.extend(read.listing)
    return facts


def _capped_facts(facts: Sequence[str]) -> str | None:
    """`facts` joined by " \u00b7 ", the whole facts that fit in
    `_FACTS_DETAIL_CAP` characters and none cut. A first fact that alone
    exceeds the cap is cut at a word."""
    kept: list[str] = []
    length = 0
    for fact in filter(None, facts):
        length += len(fact) + (len(_FACT_SEPARATOR) if kept else 0)
        if length > _FACTS_DETAIL_CAP:
            if not kept:
                return _cut_at_word(fact, _FACTS_DETAIL_CAP)
            break
        kept.append(fact)
    return _FACT_SEPARATOR.join(kept) or None


def _sources_detail(answer: dict[str, Any]) -> str | None:
    """The facts a `sources` answer states, shown where the user and the Studio
    eval's grounding check read a step's facts (`_document_facts`), the counts
    sentence and the dataset's own facts ahead of the catalogue's listing, cut
    at a whole fact to `_FACTS_DETAIL_CAP`; `None` when it states none."""
    read = _document_facts(answer.get("catalogue") or answer.get("documentation"))
    return _capped_facts([*read.counts, *read.named, *read.listing])


def _explain_detail(answer: dict[str, Any]) -> str | None:
    """The catalogue counts an `explain_dfo` answer carries, shown where the
    user and the Studio eval's grounding check read a step's facts, or
    `None` when it carries none."""
    counts = answer.get("counts")
    return None if counts in (None, COUNTS_UNAVAILABLE) else str(counts)


def _plan_step_detail(progress: StepProgress) -> str | None:
    """A plan step's running detail: the report's message then `step <i> of
    <n>`, or, when the report has no message, `step <i> of <n>` then the card
    row's description, joined with " · " and cut at a word to
    `_LINE_DETAIL_CAP`. A message leads because the chat shows only the
    detail's opening and a message counts the seconds a dataset has taken.

    The executor's `RESULT_RECEIVED` says only that the call returned, so on
    a step with a place on the card it counts as no message and the
    description shows. A step with no place on the card
    (`harness.graph.execute._card_places`) shows the message alone, that one
    included. Every running frame of the step carries the whole detail,
    since a stream that falls behind keeps only a step's latest report
    (`harness.studio_stream.Emit`). A field of the wrong type counts as
    absent.
    """
    message = progress.message
    message = message.strip() if isinstance(message, str) else ""
    message = message or None
    position, count = progress.position, progress.count
    if not (type(position) is int and type(count) is int and 1 <= position <= count):
        return _cut_at_word(message, _LINE_DETAIL_CAP) if message else None
    place = f"step {position} of {count}"
    room = _LINE_DETAIL_CAP - len(place) - len(" \u00b7 ")
    if message and message != RESULT_RECEIVED:
        return f"{_cut_at_word(message, room)} \u00b7 {place}"
    description = progress.description
    described = description.strip().removesuffix(".") if isinstance(description, str) else ""
    return f"{place} \u00b7 {_cut_at_word(described, room)}" if described else place


def _cut_at_word(text: str, cap: int) -> str:
    """`text` when it fits in `cap` characters, else its longest run of whole
    words that fits with a closing "…", or as much of its first word as fits
    with the "…" when that word alone is longer. Empty only for empty `text`
    or a `cap` below one."""
    if len(text) <= cap:
        return text
    if cap < 1:
        return ""
    head = text[:cap]
    words = head.rsplit(" ", 1)[0].rstrip(" ,;:.") if " " in head else ""
    return f"{words or text[: cap - 1]}\u2026"


def _cut_sentence(cut: Mapping[str, Any]) -> str:
    """What a cut card draws and omits, from the counts its result
    states in `holds.cut` (`harness.reply_figures.card_holds`): how many
    members it draws of how many with a value at its period, then how many
    were left out as totals, unallocated amounts or other levels and how many
    for having no value there, each named only when it is more than none."""
    left_out = [
        f"{count:,} {what}"
        for count, what in (
            (cut.get("other_kinds"), "totals, unallocated amounts or other levels"),
            (cut.get("unvalued"), "with no value"),
        )
        if count
    ]
    drawn = (
        f"The chart shows the {cut['drawn']:,} largest of {cut['with_a_value']:,} "
        f"with a value in {cut['period']}"
    )
    return f"{drawn} and omits {' and '.join(left_out)}." if left_out else f"{drawn}."


def _charts_outcome(args: dict[str, Any], answer: dict[str, Any]) -> tuple[StepStatus, str | None]:
    """A make_charts result's status: failed when any chart asked for was not
    drawn, either refused or past the per-call limit.

    A call that drew every chart states what each cut card leaves out
    (`_cut_sentence`), one sentence a card in the order drawn, and nothing
    when no card was cut.

    A failed call's detail gives each reason once, as the sentence for the
    chart's code, then the titles it holds for, reasons in the order their
    first chart was asked: "The card could not be drawn as asked: Aid by
    donor; Aid by sector". A refusal's own message is written for the model,
    so it stays out. The first reason leads because the Activity log shows a
    detail's first `MAX_SENTENCE_CHARS` characters, and the detail is cut to
    that many here so the cut falls in a title."""
    asked = args.get("charts") or []
    charts = answer.get("charts") or []
    refused = [chart for chart in charts if "error" in chart]
    if not refused and not answer.get("not_drawn"):
        cuts = ((chart.get("holds") or {}).get("cut") for chart in charts)
        return StepStatus.COMPLETE, _facts(" ".join(_cut_sentence(cut) for cut in cuts if cut))
    reasons: dict[str, list[Any]] = {}
    for chart in refused:
        reasons.setdefault(failure_detail(chart), []).append(chart)
    if answer.get("not_drawn"):
        past = harness_refusal(code=HarnessCode.CHART_NOT_DRAWN, message=str(answer["not_drawn"]))
        reasons.setdefault(failure_detail(past), []).extend(asked[len(charts) :])
    titles = {
        sentence: [str(c["title"]) for c in held if isinstance(c, Mapping) and c.get("title")]
        for sentence, held in reasons.items()
    }
    detail = "; ".join(
        f"{sentence.removesuffix('.')}: {'; '.join(named)}" if named else sentence.removesuffix(".")
        for sentence, named in titles.items()
    )
    detail = " ".join(detail.split())
    if len(detail) > MAX_SENTENCE_CHARS:
        detail = detail[: MAX_SENTENCE_CHARS - 1] + "\u2026"
    return StepStatus.FAILED, detail
