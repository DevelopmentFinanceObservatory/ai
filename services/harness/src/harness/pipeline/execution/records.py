from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
from common.reading.breakdown_labels import Cell
from common.service.call_limit import CallDeadline
from dfo_frame_grammar import shift_period

from harness.pipeline.compilation.rolling import AnchorGroup, calculations, rolling_bounds
from harness.pipeline.execution.classify import (
    BACKOFF_SECONDS,
    MAX_ATTEMPTS_PER_STEP,
    MAX_RETRY_AFTER_SECONDS,
    Jitter,
)
from harness.pipeline.execution.completion import ResultPublisher
from harness.pipeline.execution.ledger import SourcePolicy
from harness.pipeline.execution.outcomes import (
    AnchorResult,
    MethodChoiceNeeded,
    RediscoveryNeeded,
    Refused,
    StepEnding,
)
from harness.pipeline.surface.capabilities import ToolCapability
from harness.pipeline.surface.retrieved import Retrieved
from harness.pipeline.surface.tool_surface import ProgressReport, ToolCallResult, ToolSurface
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.terms.records import EvidenceIssue, StrictModel
from harness.plan.terms.workflow import Workflow, WorkflowStep

# The part of a step budget reserved for the evidence check after the last attempt.
EVIDENCE_ALLOWANCE_S = 30.0


def step_budget_s(call_timeout_s: float, *, evidence: bool) -> float:
    """The budget for one step: `MAX_ATTEMPTS_PER_STEP` calls at their full timeout, the longest
    delay before each retry, and `EVIDENCE_ALLOWANCE_S` when its result is checked as evidence.
    """
    delays = sum(
        max(MAX_RETRY_AFTER_SECONDS, BACKOFF_SECONDS * 2**attempt)
        for attempt in range(MAX_ATTEMPTS_PER_STEP - 1)
    )
    allowance = EVIDENCE_ALLOWANCE_S if evidence else 0.0
    return MAX_ATTEMPTS_PER_STEP * call_timeout_s + delays + allowance


# Set around the step's `_call`, retries included. A recorder of a served turn reads it to leave a
# plan step's calls out of its records, since the step's ending reports them.
current_step_id: ContextVar[str | None] = ContextVar("executor_current_step_id", default=None)

# What remains of the running step's budget, set for the calls and the evidence check alike, so a
# `FetchSeriesStats` can bound its deadline by it. `None` when the step's tool pins no call timeout.
current_step_deadline: ContextVar[CallDeadline | None] = ContextVar(
    "executor_current_step_deadline", default=None
)

Sleep = Callable[[float], Awaitable[None]]

# The per-series statistics of the frame a retrieval read, in `SERIES_STATISTICS_ARROW_SCHEMA`.
# Injectable for a caller whose tool surface is virtualised.
FetchSeriesStats = Callable[[Retrieved], Awaitable[pa.Table | None]]

# The names of some series entities, each a `(role, dcid)` cell without the `dcid:` marker; a cell
# it names none for is absent. One that raises or runs past its deadline names nothing.
LabelRefs = Callable[[Retrieved, Sequence[Cell]], Awaitable[Mapping[Cell, str]]]


# Takes each progress report with its step's id, since a wave's steps run concurrently. It runs on
# the event loop, so it must return promptly.
type StepProgressCallback = Callable[[str, ProgressReport], None]

# Takes each step's ending as the step ends, at most once in a run. When the run then raises, a
# caller learns of these steps only here. It runs on the event loop, so it must return promptly.
type StepEndedCallback = Callable[[StepEnding], None]

# Whether a cancellation ends the run, which is then recorded failed. `False` leaves the run
# unfinished for a later call to carry on. The caller that cancels decides: a turn's Stop ends the
# run, a client that left does not.
type CancelEndsRun = Callable[[], bool]


# What stopped one step, or the whole run when it names no step.
type Stop = MethodChoiceNeeded | Refused | RediscoveryNeeded


class Stopped(Exception):  # noqa: N818 -- a control-flow signal carrying an outcome, not an error
    """Takes a stop out of the step or the step loop it was met in: `outcome` is the first and
    `siblings` the rest, in the order met.
    """

    def __init__(self, outcome: Stop, *, siblings: tuple[Stop, ...] = ()) -> None:
        super().__init__(outcome.kind)
        self.outcome = outcome
        self.siblings = siblings


@dataclass(frozen=True, slots=True)
class CallEnd:
    """A step's call that returned, or that the transport failed, which has `terms` for its user's
    sentence and no `result`.
    """

    called: str
    duration_ms: int
    result: ToolCallResult | None = None
    terms: Mapping[str, Any] | None = None

    @property
    def refused(self) -> bool:
        return self.result is None or self.result.is_error


def ms_since(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def dependency_waves(workflow: Workflow) -> list[tuple[WorkflowStep, ...]]:
    """Group the steps a run calls into levels whose steps do not depend on each other, each level
    reading only the frames of those before it.

    A step computed inside the call of another, and called for no frame, is in no level.
    """
    steps_by_id = {step.id: step for step in workflow.steps}
    held = calculations(workflow)
    level_of: dict[str, int] = {}

    def level(step_id: str) -> int:
        if step_id in level_of:
            return level_of[step_id]
        step = steps_by_id.get(step_id)
        assert step is not None, (
            f"a binding names step {step_id!r}, which the workflow does not hold"
        )
        after = [
            binding.from_step
            for each in (step_id, *held[step_id])
            for binding in steps_by_id[each].bindings.values()
            if binding.from_step not in held[step_id]
        ]
        computed = 1 + max(level(earlier) for earlier in after) if after else 0
        level_of[step_id] = computed
        return computed

    waves: dict[int, list[WorkflowStep]] = {}
    for step_id in held:
        waves.setdefault(level(step_id), []).append(steps_by_id[step_id])
    return [tuple(waves[index]) for index in sorted(waves)]


class Submission(StrictModel):
    """What a run executes, stored with it at admission so a run a restart
    left unfinished can be carried on from it.

    `revision` names the work in every outcome: a plan's revision, or, for a
    stored run admitted under a `RequestAuthorisation`, its workflow's digest.
    `requirements` are the dataset requirements the workflow's retrievals are
    checked against as evidence.
    """

    revision: str
    workflow: Workflow
    requirements: tuple[DatasetRequirement, ...]

    def source_policy(self) -> SourcePolicy:
        return SourcePolicy(sources=tuple(source.spec_id for source in self.workflow.sources))


@dataclass(frozen=True, kw_only=True)
class Runtime:
    surface: ToolSurface
    capabilities: Sequence[ToolCapability]
    sleep: Sleep
    jitter: Jitter
    max_concurrent_steps: int
    fetch_series_stats: FetchSeriesStats
    label_refs: LabelRefs
    on_progress: StepProgressCallback | None
    on_step_ended: StepEndedCallback | None
    publisher: ResultPublisher | None
    cancel_ends_run: CancelEndsRun


class LeftOutEntity(StrictModel):
    """One entity a retrieval left out, by the role and ref its approved source
    resolved it to, with its finding (`harness.pipeline.evidence.entities.left_out_entities`)."""

    role: str
    ref: str
    issue: EvidenceIssue


class HeldAnchor(StrictModel):
    """What a read of one group of rolling steps found, kept so a later read of the
    same group can stand on it without running its retrievals again.

    `key` is `Run._group_key`: the group's population, and the tool and arguments of
    each step the read ran, with each retrieval's approved source and requirement,
    so it names the same calls and checks whatever the steps are called. `result` is
    the period the read found, and `left_out` the entities each retrieval left
    out, in the order of the group's `roots`, which the check of the steps
    narrowing to them reads (`Run._left_out_narrowing_stops`).
    """

    key: str
    result: AnchorResult
    left_out: tuple[tuple[LeftOutEntity, ...], ...]


@dataclass(frozen=True, slots=True)
class AnchorRead:
    """The newest period one group of a workflow's rolling steps stands on, read before a run.

    `planned` is the newest period the steps' literals state, and `result` the earliest period the
    group's calls count from, or the stop its run would meet. `held` is the read as a later
    `read_anchors` may be handed it, `None` when the group stopped.
    """

    steps: tuple[str, ...]
    planned: str
    result: AnchorResult | MethodChoiceNeeded | Refused | RediscoveryNeeded
    held: HeldAnchor | None = None

    @property
    def behind(self) -> bool:
        return isinstance(self.result, AnchorResult) and self.result.period < self.planned


def planned_anchor(group: AnchorGroup, steps_by_id: Mapping[str, WorkflowStep]) -> str:
    """The newest period the rolling literals of `group` state. Periods of one grain order by their
    spelling, so the largest stands for the group.
    """
    return max(
        shift_period(bound.period, -bound.offset)
        for step_id in group.steps
        for bound in rolling_bounds(steps_by_id[step_id].args)
    )
