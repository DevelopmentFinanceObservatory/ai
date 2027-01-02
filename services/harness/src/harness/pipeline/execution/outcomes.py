"""What a run produces: accepted evidence, a choice for the planner, or a refusal.

Every outcome carries the plan revision it ran, so a reader can tie it to
exactly what was approved, and the id of the run the ledger recorded it under
(`harness.pipeline.execution.ledger`), `None` only for a refusal made before admission. Every
refusal says which step or requirement it is about and what the tool or the
check said.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Any, Literal, NamedTuple, overload

from common.materialisation.frame_ref import FrameRef
from common.reading.one_year import OneYearChange
from pydantic import Field, JsonValue, TypeAdapter

from harness.pipeline.evidence.check import errors
from harness.pipeline.execution.classify import (
    OPERATOR_GATED_CODES,
    Disposition,
    ExecutorCode,
    ToolFailure,
    classify_refusal,
    is_harness_fault,
)
from harness.pipeline.surface.capabilities import ToolCapability
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.plan.terms.records import (
    EvidenceIssue,
    EvidenceIssueCode,
    Identifier,
    Period,
    SpecId,
    StrictModel,
)
from harness.plan.terms.workflow import ToolId, Workflow

logger = logging.getLogger(__name__)


class RefusalKind(StrEnum):
    """Why a run stopped."""

    NOT_APPROVED = "not_approved"
    STALE_REVISION = "stale_revision"
    SURFACE_CHANGED = "surface_changed"
    TRANSPORT_FAILED = "transport_failed"
    BINDING_INVALID = "binding_invalid"
    STEP_REFUSED = "step_refused"
    STEP_RESULT_UNUSABLE = "step_result_unusable"
    REQUIREMENT_UNMET = "requirement_unmet"
    EMPTY_ANSWER = "empty_answer"
    SHAPE_MISMATCH = "shape_mismatch"
    COLUMN_UNBOUND = "column_unbound"
    ROLLING_WINDOW_OUTSIDE_DATASET = "rolling_window_outside_dataset"
    ROLLING_ANCHOR_BEHIND_PLAN = "rolling_anchor_behind_plan"
    AUTHORISATION_EXPIRED = "authorisation_expired"
    MANIFEST_OUTSIDE_AUTHORISATION = "manifest_outside_authorisation"
    AUTHORISATION_MISMATCH = "authorisation_mismatch"
    RUN_ABANDONED = "run_abandoned"


class LeftOutSeries(StrictModel):
    """One series counted for the newest period that holds no value at it.

    `root` indexes the populations `resolve_anchor` was sent, in their
    canonical order, and `coordinates` is the series' value in each of its
    columns.
    """

    root: int
    coordinates: dict[str, str]


class AnchorResult(StrictModel):
    """The newest period the calls of a run counted their rolling years from.

    `period` is the year the calls counted from, as their answers state it
    (`harness.pipeline.execution.artifacts.declared_latest_year`). `steps` are the
    steps called (`harness.pipeline.compilation.rolling.calculations`), or, for a period
    read before a run, the rolling steps of one group (`AnchorGroup.steps`). `roots` are the
    retrieval steps the years were counted over, and `populations` the series of the
    group's retrievals its steps read, spelled the way the retrieved frames spell their columns
    (`harness.pipeline.surface.frame_columns.bound_populations`). `anchor_key` and
    `left_out` are set only on a stored outcome whose run resolved the period by a
    call of its own: the key of that resolution and the series with no value at it.
    """

    anchor_key: str | None = None
    period: str
    left_out: tuple[LeftOutSeries, ...] = ()
    steps: tuple[str, ...] = ()
    roots: tuple[str, ...] = ()
    populations: tuple[JsonValue, ...] = ()


class SummedRead(StrictModel):
    """A root an analysis call read summed over more than one StatVar, and how
    many StatVars the sum added (`analysis_mcp.summary.result.StatVarsSummed`).

    dfo-apis names the root by the version it rendered for the sum, so
    `spec_id` is the dataset's and `content_version` that rendering's, which no
    retrieval holds (`harness.graph.answer._summed_input`).
    """

    spec_id: SpecId
    content_version: str
    count: int = Field(ge=1)


class AnalysisWarning(StrictModel):
    """A warning an analysis call's answer raised (`analysis_mcp.summary.result.AnalysisWarning`):
    its `code`, `severity` and `message`, kept as the call
    stated them, a code this harness does not name included.
    `reporters_summed` says a value adds the rows of two or more reporting
    organisations whose accounts may overlap. `leave_out_notes` says what the reader of a
    sum that leaves members out must know, one for each sum. `one_year_members` says a change rests on
    members with a figure in one of its two years alone, and `changes` are the facts of each
    (`common.reading.one_year`), which the answer's notes word again under the plan's names."""

    code: str
    severity: str
    message: str
    changes: tuple[OneYearChange, ...] = Field(default=(), exclude_if=lambda held: not held)


def unique_warnings(warnings: Iterable[AnalysisWarning]) -> tuple[AnalysisWarning, ...]:
    """`warnings` with each code and message kept once, at its first place. One code can
    state several things, as `members_left_out` does for each reason a member is left out, and `leave_out_notes`
    for each sum."""
    kept: dict[tuple[str, str], AnalysisWarning] = {}
    for warning in warnings:
        kept.setdefault((warning.code, warning.message), warning)
    return tuple(kept.values())


# A run of list lines in a step's digest, `[start, end)` indexes into its
# `splitlines()` (`harness.pipeline.execution.artifacts.declared_list_lines`).
type ListLines = tuple[int, int]


class StepRecord(StrictModel):
    """One step that ran: what it called, how many attempts it took, what it produced.

    `row_count`, `role_keys` and `stat_var_count` are the row count, the
    frame's role columns and the distinct StatVars a successful call
    declared in its own `structured_content`, or `None` when it declared
    none. `get_data`, whose structured result is a `Manifest`, declares no
    `rows`, and declares `role_keys` and `stat_var_count` whenever it read
    the frame. `dropped_key_count` and `right_dropped_key_count` are how many
    keys of its first and second input the call declared it left out of its
    result (`harness.pipeline.execution.artifacts.declared_dropped_key_counts`): the numerator
    keys a keyed `quotient_of` or `share_of` found nothing to divide by,
    each side's entities a `join` matched in no period, and each side's
    members a `compare` or `sum_of` with `on` found no partner or shared
    period for. Both are 0 for every other call, and
    `right_dropped_key_count` for every call but a `join` or a paired
    `compare` or `sum_of`.
    `ranked_before_limit` is how many entries a `rank` call ranked before its
    `limit` cut them (`harness.pipeline.execution.artifacts.declared_ranked_before_limit`),
    `None` when the call set no limit.
    `stat_vars_summed` is each root the call read summed over several StatVars
    (`harness.pipeline.execution.artifacts.declared_stat_vars_summed`), which the frame's own
    `stat_var_count` of one does not show. A stored outcome leaves it out,
    since a harness that predates it validates the outcome with
    `extra="forbid"`, and the ledger keeps it beside the outcome
    (`summed_reads`, `harness.pipeline.execution.ledger.RunRecord.stat_vars_summed`).
    `warnings` are the warnings the call's answer raised
    (`harness.pipeline.execution.artifacts.declared_warnings`), after the `DATASET_MOVED` ones
    of the steps it reads, each code and message once. A stored outcome leaves them out for
    the same reason and the ledger keeps them beside it
    (`step_warnings`, `harness.pipeline.execution.ledger.RunRecord.warnings`).
    `list_lines` are the runs of list lines a digest declares, of `get_data` one per series
    line with its estimates sentence, and of a `/v2` calculation one per row or series
    (`harness.pipeline.execution.artifacts.declared_list_lines`). A hand-back drops them before any other line
    (`harness.graph.nodes.plan_done._hand_back_text`), and they are `None` when the
    result declared none.
    A stored outcome leaves them out for the same reason, and the ledger keeps them
    beside it (`step_list_lines`, `harness.pipeline.execution.ledger.RunRecord.list_lines`).

    `frame_ref` is the pair later steps read the frame by. `manifest_ref` is
    the pair of the version a `get_data` step read, when its `frame_ref` differs
    from it (a frame read with its places' types, `Retrieved.version_ref`), and
    `None` otherwise.
    """

    step_id: Identifier
    tool: ToolId
    attempts: int
    frame_ref: FrameRef
    manifest_ref: FrameRef | None = None
    digest: str
    list_lines: tuple[ListLines, ...] | None = Field(default=None, exclude=True)
    row_count: int | None = None
    role_keys: tuple[str, ...] | None = None
    stat_var_count: int | None = None
    dropped_key_count: int = Field(default=0, ge=0)
    right_dropped_key_count: int = Field(default=0, ge=0)
    ranked_before_limit: int | None = Field(default=None, ge=0)
    stat_vars_summed: tuple[SummedRead, ...] = Field(default=(), exclude=True)
    warnings: tuple[AnalysisWarning, ...] = Field(default=(), exclude=True)

    @property
    def presented_ref(self) -> FrameRef:
        """The pair the frame is described and drawn by: the one apis serves."""
        return self.manifest_ref or self.frame_ref


class EvidenceRecord(StrictModel):
    """One requirement's evidence: the frame that carries it and what the checks found.

    `gaps` holds the findings the requirement accepts -- years missing under
    `report_gaps`, a named entity the retrieval left out, a unit the source
    did not state -- so an answer built on this evidence can say what it
    rests on.
    """

    requirement_id: Identifier
    step_id: Identifier
    frame_ref: FrameRef
    spec_id: SpecId
    stat_vars: tuple[str, ...]
    window: Period | None
    gaps: tuple[EvidenceIssue, ...]
    citation: str


class Accepted(StrictModel):
    """Every step ran and every requirement is met.

    `anchors` holds each newest period the run's rolling steps were written
    from, one for each call that counted one
    (`harness.pipeline.compilation.rolling.calculations`), with calls over the same series
    and year sharing one. Empty when no step rolls.
    """

    kind: Literal["accepted"] = "accepted"
    revision: str
    run_id: str | None = None
    evidence: tuple[EvidenceRecord, ...]
    steps: tuple[StepRecord, ...]
    results: dict[str, FrameRef]
    anchors: tuple[AnchorResult, ...] = ()


class MethodChoiceNeeded(StrictModel):
    """A tool refused with a choice only the planner can make with the user.

    `candidates` is whatever the refusal offered to choose from, verbatim.
    `also_stopped` names the run's other stops, in the order met, when this one
    is the first and so the one a run raises (`harness.pipeline.execution.run.Run.execute`).
    `completed` and `evidence` hold the steps that finished and the evidence
    their retrievals recorded, in the plan's own step order.
    `answers` holds, by step id, each finished terminal step's frame that
    passed the answer check an accepted run applies (`harness.pipeline.execution.run.Run.
    _answer_refusal`) and, when derived, is published with its replay recipe
    (`harness.pipeline.execution.completion.published_answers`). `anchors`
    holds the newest period of each group of rolling steps the run resolved.
    """

    kind: Literal["method_choice_needed"] = "method_choice_needed"
    revision: str
    run_id: str | None = None
    step_id: Identifier
    tool: ToolId
    code: str
    candidates: JsonValue
    refusal: ToolFailure
    completed: tuple[StepRecord, ...]
    evidence: tuple[EvidenceRecord, ...] = ()
    answers: dict[str, FrameRef] = Field(default_factory=dict)
    anchors: tuple[AnchorResult, ...] = ()
    also_stopped: tuple[MethodChoiceNeeded | Refused | RediscoveryNeeded, ...] = ()


class Refused(StrictModel):
    """The run stopped: what stopped it, where, and what was said.

    `also_stopped` names the run's other stops, in the order met, when this one
    is the first and so the one a run raises (`harness.pipeline.execution.run.Run.execute`).
    `completed` and `evidence` hold the steps that finished and the evidence
    their retrievals recorded, in the plan's own step order.
    `answers` holds, by step id, each finished terminal step's frame that
    passed the answer check an accepted run applies (`harness.pipeline.execution.run.Run.
    _answer_refusal`) and, when derived, is published with its replay recipe
    (`harness.pipeline.execution.completion.published_answers`). `anchors`
    holds the newest period of each group of rolling steps the run resolved.

    `spec_id` names the source a `REQUIREMENT_UNMET` stop read, when the
    requirement has a binding, as a `RediscoveryNeeded` does. Other stops leave
    it unset. A replan avoids the source of a `Refused` stop only when an error
    finding says its unit is unverified and found no unit text
    (`harness.agents.host.answers._SOURCE_FAULT_CODES`).

    `retryable` says whether a later attempt can get past a
    `TRANSPORT_FAILED` stop: `False` when the tool surface reported a failure
    no retry changes (`harness.pipeline.surface.tool_surface.ToolSurfaceUnavailableError`), such as
    a server it does not cover. It is `True` for every other stop.
    """

    kind: Literal["refused"] = "refused"
    revision: str
    run_id: str | None = None
    refusal: RefusalKind
    detail: str
    retryable: bool = True
    step_id: Identifier | None = None
    requirement_id: Identifier | None = None
    # Left out of a dump while unset, so a stored refusal reads as before.
    spec_id: SpecId | None = Field(default=None, exclude_if=lambda spec_id: spec_id is None)
    payload: ToolFailure | None = None
    issues: tuple[EvidenceIssue, ...] = ()
    completed: tuple[StepRecord, ...] = ()
    evidence: tuple[EvidenceRecord, ...] = ()
    answers: dict[str, FrameRef] = Field(default_factory=dict)
    anchors: tuple[AnchorResult, ...] = ()
    also_stopped: tuple[MethodChoiceNeeded | Refused | RediscoveryNeeded, ...] = ()


class RediscoveryNeeded(StrictModel):
    """A retrieval's source needs discovering again; a bare retry would only repeat the refusal.

    Discovering the source again is the translator's job under a new plan
    revision, not a retry this loop can make on its own. `requirement_id`
    and `spec_id` name the requirement and the source the step was approved
    to retrieve, read off its `EvidenceBinding`; a step without one has
    nothing to rediscover, so its refusal comes back as `Refused` instead,
    after one more call when that call can get past it
    (`harness.pipeline.execution.classify.repost_recovers`).
    `also_stopped` names the run's other stops, in the order met, when this one
    is the first and so the one a run raises (`harness.pipeline.execution.run.Run.execute`).
    `completed` and `evidence` hold the steps that finished and the evidence
    their retrievals recorded, in the plan's own step order.
    `answers` holds, by step id, each finished terminal step's frame that
    passed the answer check an accepted run applies (`harness.pipeline.execution.run.Run.
    _answer_refusal`) and, when derived, is published with its replay recipe
    (`harness.pipeline.execution.completion.published_answers`). `anchors`
    holds the newest period of each group of rolling steps the run resolved.
    """

    kind: Literal["rediscovery_needed"] = "rediscovery_needed"
    revision: str
    run_id: str | None = None
    step_id: Identifier
    tool: ToolId
    requirement_id: Identifier
    spec_id: SpecId
    refusal: ToolFailure
    completed: tuple[StepRecord, ...]
    evidence: tuple[EvidenceRecord, ...] = ()
    answers: dict[str, FrameRef] = Field(default_factory=dict)
    anchors: tuple[AnchorResult, ...] = ()
    also_stopped: tuple[MethodChoiceNeeded | Refused | RediscoveryNeeded, ...] = ()


MethodChoiceNeeded.model_rebuild()
Refused.model_rebuild()
RediscoveryNeeded.model_rebuild()

RunOutcome = Annotated[
    Accepted | MethodChoiceNeeded | Refused | RediscoveryNeeded, Field(discriminator="kind")
]

_OUTCOME_ADAPTER: TypeAdapter[Any] = TypeAdapter(RunOutcome)


def outcome_from_json(
    raw: JsonValue,
) -> Accepted | MethodChoiceNeeded | Refused | RediscoveryNeeded:
    """The outcome a run record holds (`harness.pipeline.execution.ledger.RunRecord.outcome`)."""
    return _OUTCOME_ADAPTER.validate_python(raw)


def summed_reads(
    outcome: Accepted | MethodChoiceNeeded | Refused | RediscoveryNeeded,
) -> dict[str, tuple[SummedRead, ...]]:
    """The roots each finished step of `outcome`'s run read summed
    (`StepRecord.stat_vars_summed`), by step id, for every step that read one.
    A stored outcome leaves them out, so the ledger keeps them beside it
    (`harness.pipeline.execution.ledger.RunRecord.stat_vars_summed`)."""
    steps = outcome.steps if isinstance(outcome, Accepted) else outcome.completed
    return {step.step_id: step.stat_vars_summed for step in steps if step.stat_vars_summed}


def with_summed_reads[Outcome: Accepted | MethodChoiceNeeded | Refused | RediscoveryNeeded](
    outcome: Outcome, reads: Mapping[str, tuple[SummedRead, ...]]
) -> Outcome:
    """`outcome` with each finished step's summed reads put back from `reads`
    (`summed_reads`)."""
    if not reads:
        return outcome
    name = "steps" if isinstance(outcome, Accepted) else "completed"
    steps: tuple[StepRecord, ...] = getattr(outcome, name)
    return outcome.model_copy(
        update={
            name: tuple(
                step.model_copy(update={"stat_vars_summed": reads.get(step.step_id, ())})
                for step in steps
            )
        }
    )


def step_warnings(
    outcome: Accepted | MethodChoiceNeeded | Refused | RediscoveryNeeded,
) -> dict[str, tuple[AnalysisWarning, ...]]:
    """The warnings each finished step of `outcome`'s run raised
    (`StepRecord.warnings`), by step id, for every step that raised one. A
    stored outcome leaves them out, so the ledger keeps them beside it
    (`harness.pipeline.execution.ledger.RunRecord.warnings`)."""
    steps = outcome.steps if isinstance(outcome, Accepted) else outcome.completed
    return {step.step_id: step.warnings for step in steps if step.warnings}


def with_step_warnings[Outcome: Accepted | MethodChoiceNeeded | Refused | RediscoveryNeeded](
    outcome: Outcome, warnings: Mapping[str, tuple[AnalysisWarning, ...]]
) -> Outcome:
    """`outcome` with each finished step's warnings put back from `warnings`
    (`step_warnings`)."""
    if not warnings:
        return outcome
    name = "steps" if isinstance(outcome, Accepted) else "completed"
    steps: tuple[StepRecord, ...] = getattr(outcome, name)
    return outcome.model_copy(
        update={
            name: tuple(
                step.model_copy(update={"warnings": warnings.get(step.step_id, ())})
                for step in steps
            )
        }
    )


def step_list_lines(
    outcome: Accepted | MethodChoiceNeeded | Refused | RediscoveryNeeded,
) -> dict[str, tuple[ListLines, ...]]:
    """The runs of list lines each finished step of `outcome`'s run declared
    (`StepRecord.list_lines`), by step id, for every step that declared them, an
    empty declaration included. A stored outcome leaves them out, so the ledger keeps
    them beside it (`harness.pipeline.execution.ledger.RunRecord.list_lines`)."""
    steps = outcome.steps if isinstance(outcome, Accepted) else outcome.completed
    return {step.step_id: step.list_lines for step in steps if step.list_lines is not None}


def with_step_list_lines[Outcome: Accepted | MethodChoiceNeeded | Refused | RediscoveryNeeded](
    outcome: Outcome, list_lines: Mapping[str, tuple[ListLines, ...]]
) -> Outcome:
    """`outcome` with each finished step's list lines put back from `list_lines`
    (`step_list_lines`)."""
    if not list_lines:
        return outcome
    name = "steps" if isinstance(outcome, Accepted) else "completed"
    steps: tuple[StepRecord, ...] = getattr(outcome, name)
    return outcome.model_copy(
        update={
            name: tuple(
                step.model_copy(update={"list_lines": list_lines.get(step.step_id)})
                for step in steps
            )
        }
    )


# What the orchestrator is told of a stop no tool refused and no evidence check
# explains, by its kind. `Refused.detail` stays out of the hand-back, since it
# can quote an exception, the ledger's failure reason or literal spec ids, and
# is logged instead.
STOP_MESSAGES: dict[RefusalKind, str] = {
    RefusalKind.NOT_APPROVED: "the calculation was not approved",
    RefusalKind.STALE_REVISION: "the calculation changed after it was approved",
    RefusalKind.SURFACE_CHANGED: "a tool the calculation uses changed after it was approved",
    RefusalKind.TRANSPORT_FAILED: "a data service could not be reached in time",
    RefusalKind.BINDING_INVALID: "a step's input could not be passed on to the next step",
    RefusalKind.STEP_REFUSED: "a tool refused the step",
    RefusalKind.STEP_RESULT_UNUSABLE: "a step returned a result that could not be used",
    RefusalKind.REQUIREMENT_UNMET: "the data retrieved does not meet what the calculation asked for",
    RefusalKind.EMPTY_ANSWER: "the step's result holds no rows",
    RefusalKind.SHAPE_MISMATCH: "a step's result does not have the shape the calculation expects",
    RefusalKind.COLUMN_UNBOUND: "a step names a column its input does not have",
    RefusalKind.ROLLING_WINDOW_OUTSIDE_DATASET: (
        "the latest period asked for falls outside the dataset"
    ),
    RefusalKind.ROLLING_ANCHOR_BEHIND_PLAN: (
        "the latest year the data holds is before the one the plan counted from"
    ),
    RefusalKind.AUTHORISATION_EXPIRED: "the approval has expired, so the plan needs approving again",
    RefusalKind.MANIFEST_OUTSIDE_AUTHORISATION: "the run read data the approval does not cover",
    RefusalKind.AUTHORISATION_MISMATCH: "the approval names other work than the run",
    RefusalKind.RUN_ABANDONED: "the run failed before it came to a result",
}


# What the orchestrator is told of a transport stop no later attempt can get
# past (`Refused.retryable`), which it reads as the system fault it is.
PERMANENT_TRANSPORT_MESSAGE = "a data service this step needs is not available"


class StopCause(StrEnum):
    """The cause of a refused run's stop, which decides where a caller outside the run routes it."""

    # A later try can get past it.
    TRANSIENT = "transient"
    # The compiler or the run wrote something wrong, or a server failed of
    # itself, so nothing the user asked for is wrong.
    HARNESS = "harness"
    # A fact of the data or of the plan, which the user decides on.
    DATA = "data"


# The cause of a stop no tool refused, by its kind. The approval, revision and
# ledger kinds are the run's own state, so a stop on one is no fact of the data.
# A stop a tool refused is told by its refusal (`stop_cause`).
STOP_CAUSES: dict[RefusalKind, StopCause] = {
    RefusalKind.NOT_APPROVED: StopCause.HARNESS,
    RefusalKind.STALE_REVISION: StopCause.HARNESS,
    RefusalKind.SURFACE_CHANGED: StopCause.HARNESS,
    RefusalKind.TRANSPORT_FAILED: StopCause.TRANSIENT,
    RefusalKind.BINDING_INVALID: StopCause.HARNESS,
    RefusalKind.STEP_REFUSED: StopCause.HARNESS,
    RefusalKind.STEP_RESULT_UNUSABLE: StopCause.HARNESS,
    RefusalKind.REQUIREMENT_UNMET: StopCause.DATA,
    RefusalKind.EMPTY_ANSWER: StopCause.DATA,
    RefusalKind.SHAPE_MISMATCH: StopCause.HARNESS,
    RefusalKind.COLUMN_UNBOUND: StopCause.HARNESS,
    RefusalKind.ROLLING_WINDOW_OUTSIDE_DATASET: StopCause.DATA,
    RefusalKind.ROLLING_ANCHOR_BEHIND_PLAN: StopCause.DATA,
    RefusalKind.AUTHORISATION_EXPIRED: StopCause.HARNESS,
    RefusalKind.MANIFEST_OUTSIDE_AUTHORISATION: StopCause.HARNESS,
    RefusalKind.AUTHORISATION_MISMATCH: StopCause.HARNESS,
    RefusalKind.RUN_ABANDONED: StopCause.HARNESS,
}


# The refusals about the run itself: the approval no longer covers its calls or
# its data, or the tools are not the ones it was compiled against.
WHOLE_RUN_REFUSALS = frozenset(
    {
        RefusalKind.AUTHORISATION_EXPIRED,
        RefusalKind.MANIFEST_OUTSIDE_AUTHORISATION,
        RefusalKind.SURFACE_CHANGED,
    }
)


def ends_the_run(stop: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> bool:
    """Whether `stop` ends the run once its wave is over: it names no step, or it is about the
    run itself (`WHOLE_RUN_REFUSALS`)."""
    return stop.step_id is None or (
        isinstance(stop, Refused) and stop.refusal in WHOLE_RUN_REFUSALS
    )


def permanent_transport_stop(outcome: Refused) -> bool:
    """Whether `outcome` is a transport stop no later attempt can get past."""
    return outcome.refusal is RefusalKind.TRANSPORT_FAILED and not outcome.retryable


def stop_cause(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> StopCause:
    """Whose `outcome`'s stop is.

    A method choice and a source to discover again are the data's, which a
    plan settles with the user. A stop carrying a tool's refusal is transient
    when the tool says waiting helps (`classify_refusal`) or when only an
    operator's step clears it (`OPERATOR_GATED_CODES`), the harness's when
    the code says the harness wrote the call wrong or a server failed of
    itself (`is_harness_fault`), and the data's otherwise. A transport stop
    is transient when a later attempt can get past it (`Refused.retryable`)
    and the harness's when none can. Any other stop is told by its kind
    (`STOP_CAUSES`).
    """
    if not isinstance(outcome, Refused):
        return StopCause.DATA
    failure = outcome.payload
    if failure is None:
        if permanent_transport_stop(outcome):
            return StopCause.HARNESS
        return STOP_CAUSES[outcome.refusal]
    if failure.code in OPERATOR_GATED_CODES or classify_refusal(failure) is Disposition.RETRY_LATER:
        return StopCause.TRANSIENT
    if is_harness_fault(failure):
        return StopCause.HARNESS
    return StopCause.DATA


# What the user can do about a run the evidence check stopped, one sentence
# written for the end user, by the code of its first error (`failed_step`). A
# run's `entity_missing` names a party the approved source does not resolve
# on a side it binds, so the name is the user's to correct. A name on a side
# it leaves open is refused before approval
# (`harness.pipeline.evidence.entities.named_on_open_axes`), so asking without the names would
# answer another question. `entity_no_series` has no remedy, since the
# source resolves the name and the retrieval holds no series for it.
ISSUE_REMEDIES: dict[EvidenceIssueCode, str] = {
    EvidenceIssueCode.ENTITY_MISSING: "Ask again with each name as the data lists it",
}


def failed_step(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> dict[str, Any]:
    """The step a stopped run failed at, as its caller is told it: `step_id`, `tool`, `code` and `message`.

    `code` is the run's own: a tool's code when one refused, the specific
    `EvidenceIssueCode` when the evidence check did, `rediscovery_needed` for
    a source to discover again, and the stop's kind otherwise. A `remedy`
    says what the user can do: a tool's own (`_refused_step`), or the one
    `ISSUE_REMEDIES` gives the evidence check's first error. A stop on a
    tool's refusal also carries that refusal's `retry_mode` and `fix`, which
    word the user's sentence for it (`harness.cards.plan_card.sentences.failure_sentence`),
    and the `disposition` `classify_refusal` gave it. Every stop carries its
    `cause` (`stop_cause`).

    `wave_remedy` is the most severe remedy (`stop_remedy`) of the stop and
    of each stop in `outcome.also_stopped`, so it is a new plan only when a new
    plan gets past every stop, and `remedy` reads it. The step
    named is the stop that decides it, the first of the most severe, so the
    step, the code, the user's words and the remedy all name one stop, the
    stop itself whenever it is among them.
    """
    stops = [stop_step(stop) for stop in (outcome, *outcome.also_stopped)]
    remedies = [stop_remedy(stop) for stop in stops]
    severity = list(Remedy)
    deciding = max(range(len(stops)), key=lambda index: severity.index(remedies[index]))
    return {**stops[deciding], "wave_remedy": remedies[deciding].value}


def stop_step(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> dict[str, Any]:
    """The step `outcome` itself stopped at, without the run's other stops or
    remedy."""
    return {**_stopped_at(outcome), "cause": stop_cause(outcome).value}


def _stopped_at(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> dict[str, Any]:
    """`failed_step` without its `cause` and its `wave_remedy`."""
    if isinstance(outcome, MethodChoiceNeeded):
        return {
            "step_id": outcome.step_id,
            "tool": outcome.tool.name,
            "code": outcome.code,
            "message": outcome.refusal.message,
            **_refusal_terms(outcome.refusal),
        }
    if isinstance(outcome, RediscoveryNeeded):
        return {
            "step_id": outcome.step_id,
            "tool": outcome.tool.name,
            "code": outcome.kind,
            "message": outcome.refusal.message
            or f"the source for requirement {outcome.requirement_id!r} needs discovering again",
            **_refusal_terms(outcome.refusal),
        }
    # `payload`, set on every `STEP_REFUSED` stop, carries the tool's own
    # `code` and `message` from its `ToolFailure`. `outcome.detail` wraps the
    # tool's text ("'aggregate' refused: ...") only when the call left one,
    # since `_refused` falls back to `failure.code` with no `result.text`
    # (`harness.pipeline.execution.run.Run._stopped_by_refusal`). A `Refused` raised for any
    # other reason (`EMPTY_ANSWER`, `SHAPE_MISMATCH`, ...) has no tool call
    # to report and is told by its kind (`STOP_MESSAGES`), unless it carries
    # `issues` (the `REQUIREMENT_UNMET` stops of `harness.pipeline.execution.run.Run`'s
    # `_check_evidence` and `_left_out_narrowing_stop` are their only
    # source). `outcome.detail` there is generic, naming no sub-check of
    # `check_evidence` and no expected or actual value, so the specific
    # `EvidenceIssueCode` and its own expected/actual detail lead instead.
    if outcome.payload is not None:
        return _refused_step(step_id=outcome.step_id, failure=outcome.payload)
    if outcome.issues:
        failing = errors(list(outcome.issues)) or list(outcome.issues)
        failed: dict[str, Any] = {
            "step_id": outcome.step_id,
            "tool": None,
            "code": failing[0].code.value,
            "message": "; ".join(issue.detail for issue in failing),
        }
        if (remedy := ISSUE_REMEDIES.get(failing[0].code)) is not None:
            failed["remedy"] = remedy
        return failed
    if permanent_transport_stop(outcome):
        return {
            "step_id": outcome.step_id,
            "tool": None,
            "code": ExecutorCode.INTERNAL_ERROR.value,
            "message": PERMANENT_TRANSPORT_MESSAGE,
        }
    return {
        "step_id": outcome.step_id,
        "tool": None,
        "code": outcome.refusal.value,
        "message": STOP_MESSAGES[outcome.refusal],
    }


def _refusal_terms(failure: ToolFailure) -> dict[str, Any]:
    """`failure`'s `retry_mode`, its `fix` and its disposition (`classify_refusal`),
    as `failed_step` carries them."""
    return {
        "retry_mode": failure.retry_mode,
        "fix": dict(failure.fix),
        "disposition": classify_refusal(failure).value,
    }


def _refused_step(*, step_id: str | None, failure: ToolFailure) -> dict[str, Any]:
    """`failed_step` for a step the tool itself refused.

    A tool's `fix` can carry its own `remedy`, one sentence written for the
    end user, where the rest of `fix` holds code/detail prose for a retrying
    caller. `data_mcp.refusals.refusal` sets one for an `over_ceiling` on
    `member_cardinality` and for the `member_not_resolvable` a mint apis
    refuses. `plan_done` hands it to the orchestrator under `failed_step`.
    """
    failed: dict[str, Any] = {
        "step_id": step_id,
        "tool": None,
        "code": failure.code,
        "message": failure.message,
        **_refusal_terms(failure),
    }
    remedy = failure.fix.get("remedy")
    if isinstance(remedy, str) and remedy:
        failed["remedy"] = remedy
    return failed


class StepEnding(NamedTuple):
    """How one step of a run ended, as `harness.pipeline.execution.run.Run` saw it end, or as
    its outcome states it (`step_endings`).

    `status` is `finished` for a step whose call answered and whose result
    every check passed, a terminal step only once its frame stands as an
    answer; `cut_off` for a step whose call its budget cut before it
    returned; `refused` for any other step that stopped. `duration_ms` is the
    step's last call's, from its start to its answer or its cut, and `None`
    for a step that made no call of its own and for an ending only the
    outcome states.

    A finished step carries its last call's answer as `result`, the answer of
    the tool `called`. A step that did not finish carries the terms its
    user's sentence reads (`harness.cards.plan_card.sentences.failure_sentence`): its own
    last call's refusal as `result`, when that refusal is what stopped it,
    else `terms`, the `code`, `retry_mode` and `fix` of its stop
    (`stop_terms`) or of a call the transport failed.
    """

    step_id: str
    status: Literal["finished", "refused", "cut_off"]
    duration_ms: int | None = None
    called: str | None = None
    result: ToolCallResult | None = None
    terms: Mapping[str, Any] | None = None


class AnswerCheck(NamedTuple):
    """What decides whether a terminal step's frame stands as an answer
    (`answer_refusal`): whether its tool declares an output schema, which
    promises a row count, and whether its capability counts an empty result
    as an answer (`ToolCapability.empty_is_an_answer`, `True` on `filter`
    alone)."""

    output_schema_declared: bool
    empty_is_an_answer: bool


def answer_checks(
    workflow: Workflow, capabilities: Sequence[ToolCapability]
) -> dict[str, AnswerCheck]:
    """Each terminal step of `workflow`'s `AnswerCheck`, by step id, under
    `capabilities`, the run's capability table. A tool with no row there has
    no empty result that is an answer."""
    empty_answers = {
        capability.tool for capability in capabilities if capability.empty_is_an_answer
    }
    return {
        step.id: AnswerCheck(
            output_schema_declared=step.output_schema_hash is not None,
            empty_is_an_answer=step.tool in empty_answers,
        )
        for step in workflow.steps
        if step.id in workflow.terminal_steps
    }


def answer_refusal(record: StepRecord, check: AnswerCheck) -> RefusalKind | None:
    """Why finished terminal step `record`'s frame does not stand as an
    answer under `check`: `STEP_RESULT_UNUSABLE` when its call declared no
    row count where its tool's output schema promises one, `EMPTY_ANSWER`
    when it declared zero rows from a tool whose empty result is not an
    answer. `None` when the frame stands. The run refuses by it as each
    terminal step finishes (`harness.pipeline.execution.run.Run._answer_refusal`), and
    `step_endings` reads it back from the outcome, so both end the step
    alike."""
    if check.output_schema_declared and record.row_count is None:
        return RefusalKind.STEP_RESULT_UNUSABLE
    if record.row_count == 0 and not check.empty_is_an_answer:
        return RefusalKind.EMPTY_ANSWER
    return None


def _code_terms(code: str) -> dict[str, Any]:
    """The terms of a stop told by its `code` alone, read as `do_not_retry`."""
    return {"code": code, "retry_mode": "do_not_retry", "fix": None}


@overload
def step_endings(
    recorded: Mapping[str, StepEnding],
    outcome: None,
    *,
    checks: Mapping[str, AnswerCheck] | None = None,
) -> tuple[StepEnding, ...]: ...


@overload
def step_endings(
    recorded: Mapping[str, StepEnding],
    outcome: Accepted | MethodChoiceNeeded | Refused | RediscoveryNeeded,
    *,
    checks: Mapping[str, AnswerCheck],
) -> tuple[StepEnding, ...]: ...


def step_endings(
    recorded: Mapping[str, StepEnding],
    outcome: Accepted | MethodChoiceNeeded | Refused | RediscoveryNeeded | None,
    *,
    checks: Mapping[str, AnswerCheck] | None = None,
) -> tuple[StepEnding, ...]:
    """Each step's ending: the one the run recorded (`recorded`, by step id),
    else the one `outcome` states.

    A run read back from the ledger, or one another caller drove, records
    none here, so its outcome states them: each stop of the run, the outcome
    itself and each of `also_stopped`, refuses the step it names with its
    own terms (`stop_terms`), the first stop naming a step deciding. Each
    terminal step the stopped run finished whose frame does not stand
    (`answer_refusal` under its `checks` entry, `answer_checks` of the
    plan's workflow) is refused with the code of its own answer check,
    whatever stop ended the run. Each other step the run finished
    (`Accepted.steps`, or a stop's `completed`) is finished. A step none of
    these names has no ending. With no `outcome`, as when the run raised,
    only the recorded endings stand, and `checks` is required otherwise.
    """
    endings = dict(recorded)
    if outcome is None:
        return tuple(endings.values())
    if checks is None:
        raise TypeError("step_endings needs the terminal steps' answer checks with an outcome")
    if isinstance(outcome, Accepted):
        finished = outcome.steps
    else:
        finished = outcome.completed
        for stop in (outcome, *outcome.also_stopped):
            if stop.step_id is not None and stop.step_id not in endings:
                endings[stop.step_id] = StepEnding(stop.step_id, "refused", terms=stop_terms(stop))
        for record in finished:
            check = checks.get(record.step_id)
            kind = None if check is None else answer_refusal(record, check)
            if kind is not None:
                endings.setdefault(
                    record.step_id,
                    StepEnding(record.step_id, "refused", terms=_code_terms(kind.value)),
                )
    for record in finished:
        endings.setdefault(record.step_id, StepEnding(record.step_id, "finished"))
    return tuple(endings.values())


def stop_terms(stop: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> dict[str, Any]:
    """The `code`, `retry_mode` and `fix` the stop `stop` states of its step.

    A stop carrying a tool's refusal, or a payload the executor wrote for the
    user, is told by that `ToolFailure`'s terms. Any other stop is told by its
    `stop_step` code, read as `do_not_retry`; a transport stop no attempt
    gets past reads `internal_error` there.
    """
    failure = stop.payload if isinstance(stop, Refused) else stop.refusal
    if failure is not None:
        return {"code": failure.code, "retry_mode": failure.retry_mode, "fix": dict(failure.fix)}
    return _code_terms(stop_step(stop)["code"])


class Remedy(StrEnum):
    """What gets past a stopped run's failure (`remedy`). The members run from
    least to most severe, and a run's remedy is its most severe stop's
    (`failed_step`)."""

    # A plan drafted afresh, from another brief or approved again.
    REPLAN = "replan"
    # The same plan can run once a service recovers.
    WAIT = "wait"
    # The user accepts a fact of the data or changes the question.
    USER = "user"
    # The fault is the system's, and nothing the user or a plan does gets past it.
    SYSTEM = "system"


# The stops of the harness's own that are approvals a changed plan or tool
# surface made stale, or that expired. A plan drafted and approved afresh gets
# past each, so they are the harness's stops that a new plan remedies.
LAPSED_APPROVAL_KINDS = frozenset(
    {
        RefusalKind.NOT_APPROVED,
        RefusalKind.STALE_REVISION,
        RefusalKind.SURFACE_CHANGED,
        RefusalKind.AUTHORISATION_EXPIRED,
    }
)

# What gets past a stop of the data's that no disposition settles, by its
# `failed_step` code: a tool's code, the executor's own, a stop's kind or an
# evidence finding. `remedy` reads it after the cause and the disposition, and
# `tests/pipeline/execution/test_outcomes.py` keeps its keys equal to the codes that
# reach it, so a new code is placed on purpose.
#
# `REPLAN` is a failure a plan drafted from another brief avoids, reading
# another source, spec, scope, frame or method. `USER` is a fact of the data
# the user accepts or changes the question for, a tool no workflow step calls,
# or a stop no other brief changes this turn.
_DATA_STOP_REMEDY: dict[str, Remedy] = {
    # data-mcp: a facet, node, spec or family a different spec avoids.
    "facet_not_available": Remedy.REPLAN,
    "default_facet_undefined": Remedy.REPLAN,
    "node_not_held": Remedy.REPLAN,
    "spec_not_exportable": Remedy.REPLAN,
    "member_not_resolvable": Remedy.REPLAN,
    "rollup_not_summable": Remedy.REPLAN,
    # A member-cardinality or candidate-window ceiling is fixed by the spec's
    # own definition, so the user narrows the topic or names a breakdown. A
    # ceiling a narrower request avoids is a method choice.
    "over_ceiling": Remedy.USER,
    "capability_unavailable": Remedy.USER,
    # Every plan needs the same allowance, which a guest widens by signing in.
    "allowance_exhausted": Remedy.USER,
    # A frame of an earlier kind beside a stored dataset version, or a recorded
    # retrieval its dataset no longer answers. A plan's retrievals read the data anew.
    "derived_dataset_unavailable": Remedy.REPLAN,
    "entity_not_found": Remedy.USER,
    # A definition the platform refused to register, or a refusal of the
    # request under a code the server does not map, which another spec or
    # request may avoid. A service's own failure is the harness's
    # (`is_upstream_fault`).
    "upstream_error": Remedy.REPLAN,
    # Tools no workflow step calls (`harness.pipeline.surface.capabilities.EXCLUDED_TOOLS`).
    "skill_not_found": Remedy.USER,
    "skill_resource_not_found": Remedy.USER,
    # analysis-mcp: a frame, unit, join or method a different plan avoids.
    "stat_var_unresolved": Remedy.REPLAN,
    "several_members": Remedy.REPLAN,
    "frame_too_large": Remedy.REPLAN,
    "calculation_too_long": Remedy.REPLAN,
    # A narrower scope gets past a frame data-mcp minted that failed its
    # integrity check, since it mints another content version. Any other
    # stored frame that fails is the store's fault (`is_store_fault`).
    "frame_integrity_failed": Remedy.REPLAN,
    "non_finite_result": Remedy.REPLAN,
    "frame_not_held": Remedy.REPLAN,
    "frame_expired": Remedy.REPLAN,
    "version_expired": Remedy.REPLAN,
    "version_replaced": Remedy.REPLAN,
    "snapshot_revoked": Remedy.REPLAN,
    "version_withdrawn": Remedy.REPLAN,
    "mixed_time_grain": Remedy.REPLAN,
    "filter_unit_conversion_unsupported": Remedy.REPLAN,
    "join_output_collision": Remedy.REPLAN,
    "derived_input_unusable": Remedy.REPLAN,
    "derived_input_unrecoverable": Remedy.REPLAN,
    "derived_input_ordinal": Remedy.REPLAN,
    "rolling_reanchor_unavailable": Remedy.REPLAN,
    "quotient_of_side_unit_unsupported": Remedy.REPLAN,
    # What to leave out is the user's to change: the data holds it in no row of its own.
    "left_out_member_absent": Remedy.USER,
    "left_out_group_without_members": Remedy.USER,
    "left_out_member_held": Remedy.USER,
    "rendering_not_recorded": Remedy.REPLAN,
    "rolling_grain_unsupported": Remedy.REPLAN,
    # No year half of the series hold, or a pairing whose sides share no key.
    "rolling_anchor_unresolved": Remedy.USER,
    # A period that starts after the latest year of the data, for the user to move.
    "period_ends_before_it_starts": Remedy.USER,
    # Amounts counted twice. The total or its parts, and one year or the change between
    # years, are different figures, so the user says which.
    "series_counted_twice": Remedy.USER,
    "stock_added_over_years": Remedy.USER,
    # The question stands, and a plan with a whole that includes the part answers it, as one
    # does for the compiler's `share_part_outside_whole`. dfo-apis checks that plan too.
    "share_of_itself": Remedy.REPLAN,
    "share_part_outside": Remedy.REPLAN,
    # The average of the rates, or the ratio of the two totals, is another plan.
    "composed_unit_sum_unsupported": Remedy.REPLAN,
    # The executor's own stops on the data a plan read. Each holds for any plan
    # over the same data, and its refusal tells the user what to ask instead:
    # the latest year the series reach, a later start, or the family read apart.
    "rolling_anchor_behind_plan": Remedy.USER,
    "rolling_window_outside_dataset": Remedy.USER,
    "rolling_pair_unmatched": Remedy.USER,
    "family_not_summed": Remedy.USER,
    # The run's own stops on what it retrieved.
    "requirement_unmet": Remedy.REPLAN,
    "empty_answer": Remedy.REPLAN,
    # The evidence check's findings on what a retrieval holds, which another
    # source, scope or reading avoids.
    "no_data_at_source": Remedy.REPLAN,
    "data_unverified": Remedy.REPLAN,
    "identity_unverified": Remedy.REPLAN,
    "entity_unverified": Remedy.REPLAN,
    "entity_role_ambiguous": Remedy.REPLAN,
    "entity_role_mismatch": Remedy.REPLAN,
    "entity_role_unverified": Remedy.REPLAN,
    "group_read_as_total": Remedy.REPLAN,
    "group_read_as_entity": Remedy.REPLAN,
    "open_axis_unresolved": Remedy.REPLAN,
    "scope_entities_unbound": Remedy.REPLAN,
    "scope_entities_wider": Remedy.REPLAN,
    "unit_mismatch": Remedy.REPLAN,
    "unit_unverified": Remedy.REPLAN,
    "unit_price_basis_mismatch": Remedy.REPLAN,
    "unit_price_basis_unverified": Remedy.REPLAN,
    "source_mismatch": Remedy.REPLAN,
    "source_unverified": Remedy.REPLAN,
    "source_drift": Remedy.REPLAN,
    "rows_empty": Remedy.REPLAN,
    "coverage_gaps": Remedy.REPLAN,
    "grain_ambiguous": Remedy.REPLAN,
    # The findings no other brief changes this turn: the user's name as the
    # data lists it, a named party with no series, a period the data does not
    # reach or confirm, a family the turn approves again as it was, a rebound
    # binding every search meets, and a manifest that read another pin or
    # states no statistics.
    "entity_missing": Remedy.USER,
    "entity_no_series": Remedy.USER,
    "window_short": Remedy.USER,
    "scope_window_short": Remedy.USER,
    "period_unverified": Remedy.USER,
    "stat_var_family_moved": Remedy.USER,
    "stat_var_membership_drift": Remedy.USER,
    "source_pin_mismatch": Remedy.USER,
    "statistics_unavailable": Remedy.USER,
    # No check reports these as a failure.
    "source_substituted": Remedy.USER,
    "sum_overlap_undecided": Remedy.USER,
    "unit_matches": Remedy.USER,
}


def remedy(failed: Mapping[str, object]) -> Remedy:
    """What gets past the stopped run `failed`, its `failed_step`, names: the
    `wave_remedy` it carries. A failed step that carries none is the system's.

    `REPLAN`: a plan drafted afresh, so the turn's plan call is given back once.
    `WAIT`: a service did not answer, so no plan is given back and the user is
    told to try again shortly. `USER`: the user accepts a fact of the data or
    changes the question. `SYSTEM`: the fault is the system's, and the user is
    not asked to change the question.
    """
    stated = failed.get("wave_remedy")
    return Remedy(stated) if isinstance(stated, str) and stated in set(Remedy) else Remedy.SYSTEM


def stop_remedy(failed: Mapping[str, object]) -> Remedy:
    """What gets past one stop, `failed` as `failed_step` states it alone.

    Read in order: a transient stop waits, and a stop of the harness's own is
    the system's, except an approval a fresh plan gets past
    (`LAPSED_APPROVAL_KINDS`). A data stop a method choice or a rediscovery
    settles (`Disposition`) is re-planned. Any other is decided by its code
    (`_DATA_STOP_REMEDY`), and an unplaced code is the user's, which asks for
    no second approval. A stop with no cause is the system's.
    """
    cause = failed.get("cause")
    code = failed.get("code")
    if cause == StopCause.TRANSIENT:
        return Remedy.WAIT
    if cause == StopCause.HARNESS:
        return Remedy.REPLAN if code in LAPSED_APPROVAL_KINDS else Remedy.SYSTEM
    if cause != StopCause.DATA:
        return Remedy.SYSTEM
    if failed.get("disposition") in (Disposition.METHOD_CHOICE, Disposition.REDISCOVER):
        return Remedy.REPLAN
    placed = _DATA_STOP_REMEDY.get(code) if isinstance(code, str) else None
    if placed is None:
        logger.warning("no remedy placed for the data stop %r", code)
        return Remedy.USER
    return placed
