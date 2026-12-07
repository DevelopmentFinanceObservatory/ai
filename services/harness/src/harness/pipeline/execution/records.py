"""`Submission`, `Runtime`, the anchor records and the step-budget helpers."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
from common.reading.breakdown_labels import Cell
from common.service.call_limit import CallDeadline
from data_mcp.get_data.manifest import Manifest
from dfo_frame_grammar import shift_period

from harness.pipeline.compilation.rolling import AnchorGroup, anchor_groups, rolling_bounds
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
from harness.pipeline.surface.frame_columns import FrameColumns
from harness.pipeline.surface.tool_surface import ProgressReport, ToolCallResult, ToolSurface
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.terms.records import EvidenceIssue, StrictModel
from harness.plan.terms.workflow import Workflow, WorkflowStep

# The part of a step budget reserved for the evidence check after the last
# attempt: `fetch_series_statistics_table` signs the artifact's URL and GETs it
# under a deadline of its own -- what remains of the step budget when the
# check starts, capped at this many seconds (`default_fetch_series_stats`).
EVIDENCE_ALLOWANCE_S = 30.0


def step_budget_s(call_timeout_s: float, *, evidence: bool) -> float:
    """The absolute budget for one step whose every call times out at `call_timeout_s`.

    `MAX_ATTEMPTS_PER_STEP` calls at their full timeout, the longest delay
    `jittered_retry_delay` can ask for before each retry (a wait capped at
    `MAX_RETRY_AFTER_SECONDS`, or the doubling backoff when that is longer),
    and `EVIDENCE_ALLOWANCE_S` when the step's result is checked as evidence.
    For `get_data`, `3 * 180 + 2 * 30 + 30 = 630` seconds.
    """
    delays = sum(
        max(MAX_RETRY_AFTER_SECONDS, BACKOFF_SECONDS * 2**attempt)
        for attempt in range(MAX_ATTEMPTS_PER_STEP - 1)
    )
    allowance = EVIDENCE_ALLOWANCE_S if evidence else 0.0
    return MAX_ATTEMPTS_PER_STEP * call_timeout_s + delays + allowance


# The id of the plan step whose tool call is in flight: set around the step's
# own `_call` in `_run_step` (retries included), and around the
# `resolve_anchor` call a group of rolling steps makes under its first step
# (`_resolve_anchor`). This module has no notion of "recording" or
# "conversation" -- a caller-side recorder for a served turn
# (`evals.planner_entry.record._RecordingSurface`) reads it to leave a plan
# step's calls out of its own records, since the step's ending reports them
# (`StepEndedCallback`), the same way it reads `harness.pipeline.surface.context.
# current_conversation_id`, without this module importing anything from the
# harness layer.
current_step_id: ContextVar[str | None] = ContextVar("executor_current_step_id", default=None)

# What remains of the running step's own budget, set for the whole of
# `_run_step`'s body -- calls and evidence check alike, unlike `current_step_id`
# above, which only covers `_call`. `default_fetch_series_stats` reads this
# to bound `fetch_series_statistics_table`'s own deadline without `FetchSeriesStats`
# naming a budget every injected implementation (`testkit.harness.scripted_plan
# .scripted_fetch_series_stats` among them) would otherwise have to accept
# and ignore. `None` when the step's tool pins no call timeout, the same
# case `_budget_s` answers `None` for.
current_step_deadline: ContextVar[CallDeadline | None] = ContextVar(
    "executor_current_step_deadline", default=None
)

Sleep = Callable[[float], Awaitable[None]]

# `evidence_from_manifest`'s `series_stats` argument, resolved for one manifest. Injectable
# so a caller whose tool surface is itself fully virtualised -- `testkit.harness.scripted`'s
# deterministic mode states "no upstream" as its whole point -- can answer this from its own
# canned data instead of `fetch_series_statistics_table`'s real signed-URL fetch, the same way it
# already supplies its own `surface`/`executor`/`resolver` in place of the real ones.
FetchSeriesStats = Callable[[Manifest], Awaitable[pa.Table | None]]

# The names the graph gives some series entities, each a `(role, dcid)` cell, the dcid
# without its `dcid:` marker (`harness.pipeline.evidence.series.unlabelled_series_cells`); a cell it
# names none for is absent. Injectable as `FetchSeriesStats` is. One that raises or runs past its
# deadline names nothing (`_series_labels`).
LabelRefs = Callable[[Sequence[Cell]], Awaitable[Mapping[Cell, str]]]


# What `execute_approved_plan` hands each progress report to, with the id of
# the plan step it describes: a wave's steps run concurrently, so a report
# means nothing without its step. `_Run._run_step` reports a step's start,
# `ProgressReport(progress=0)` with no message, once its arguments resolve.
# `_Run._call` binds the step id and passes the result to
# `ToolSurface.call_tool` as that call's `on_progress`, and reports its own
# retries through the same binding. It runs on the event loop, so it must
# return promptly.
type StepProgressCallback = Callable[[str, ProgressReport], None]

# What a run hands each step's ending to as the step ends (`_Run._end`): its
# call answered and its result stood, its tool or a check refused it, or its
# budget cut its call off (`harness.pipeline.execution.outcomes.StepEnding`). A step ends at
# most once in a run. A run that then stops or raises has still ended these
# steps, and a caller with no outcome to read learns of them only here. It
# runs on the event loop, so it must return promptly.
type StepEndedCallback = Callable[[StepEnding], None]

# Read when a run's computation is cancelled: whether the cancellation ends
# the run, which is then recorded failed (`cancelled`). `False` leaves the run
# unfinished, as a process that died mid-run does, for a later call to carry
# on. The caller that cancels decides, so it answers from what it knew when it
# cancelled: a turn's Stop ends the run, a client that left does not.
type CancelEndsRun = Callable[[], bool]


class Stopped(Exception):  # noqa: N818 -- a control-flow signal carrying an outcome, not an error
    """Carries the outcome that ends a run out of the step loop.

    `siblings` holds the other stops the same wave produced, wave order,
    when `outcome` is the wave's first and so the one a run raises
    (`_Run.execute`); empty for every stop that is not a wave's first.
    """

    def __init__(
        self,
        outcome: MethodChoiceNeeded | Refused | RediscoveryNeeded,
        *,
        siblings: tuple[MethodChoiceNeeded | Refused | RediscoveryNeeded, ...] = (),
    ) -> None:
        super().__init__(outcome.kind)
        self.outcome = outcome
        self.siblings = siblings


@dataclass(frozen=True, slots=True)
class CallEnd:
    """A step's call that returned, or that the transport failed: the tool
    `called`, how long the call took, and its `result`, or for a transport
    failure the `terms` its user's sentence reads (`StepEnding`)."""

    called: str
    duration_ms: int
    result: ToolCallResult | None = None
    terms: Mapping[str, Any] | None = None

    @property
    def refused(self) -> bool:
        """Whether the tool refused the call or the transport failed it."""
        return self.result is None or self.result.is_error


def ms_since(started: float) -> int:
    """The whole milliseconds since `started`, a `time.monotonic()` reading."""
    return int((time.monotonic() - started) * 1000)


@dataclass(frozen=True, slots=True)
class Anchored:
    """The newest period of one group of rolling steps, as the run resolved it.

    `columns` holds the columns of each retrieved frame of the group, by the
    `spec_id` its retrieval was approved for, which the population of each of
    the group's steps is spelled against.
    """

    result: AnchorResult
    columns: dict[str, list[FrameColumns | None]]


def dependency_waves(workflow: Workflow) -> list[tuple[WorkflowStep, ...]]:
    """Group `workflow`'s steps into the dependency levels their bindings state.

    Level 0 holds every step with no frame binding; level `n` holds every
    step whose bindings all name a step in a level below `n`. Steps that
    share a level carry no dependency between them and are safe to run
    concurrently; within a level, steps keep the order `workflow.steps`
    gives them.

    A rolling step also runs after every retrieval of its group
    (`harness.pipeline.compilation.rolling.anchor_groups`), the ones it binds no frame from
    included, since the newest period its years are written from is taken over
    all of them.
    """
    steps_by_id = {step.id: step for step in workflow.steps}
    roots = {step_id: group.roots for group in anchor_groups(workflow) for step_id in group.steps}
    level_of: dict[str, int] = {}

    def level(step_id: str) -> int:
        if step_id in level_of:
            return level_of[step_id]
        step = steps_by_id.get(step_id)
        assert step is not None, (
            f"a binding names step {step_id!r}, which the workflow does not hold"
        )
        after = [binding.from_step for binding in step.bindings.values()]
        after.extend(roots.get(step_id, ()))
        computed = 1 + max(level(earlier) for earlier in after) if after else 0
        level_of[step_id] = computed
        return computed

    waves: dict[int, list[WorkflowStep]] = {}
    for step in workflow.steps:
        waves.setdefault(level(step.id), []).append(step)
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
        """The policy naming every source the workflow retrieves, at its latest version."""
        return SourcePolicy(sources=tuple(source.spec_id for source in self.workflow.sources))


@dataclass(frozen=True, kw_only=True)
class Runtime:
    """What every run of one call shares: where it dispatches, how it waits,
    and where it publishes."""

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

    `key` is `_Run._group_key`: the group's population, and each retrieval's
    tool, arguments, approved source and requirement, so it names the same
    calls and checks whatever the steps are called. `result` is what
    `resolve_anchor` answered, and `left_out` the entities each retrieval left
    out, in the order of the group's `roots`, which the check of the steps
    narrowing to them reads (`_Run._check_left_out_narrowings`).
    """

    key: str
    result: AnchorResult
    left_out: tuple[tuple[LeftOutEntity, ...], ...]


@dataclass(frozen=True, slots=True)
class AnchorRead:
    """The newest period one group of a workflow's rolling steps stands on, read before a run.

    `steps` are the group's rolling steps (`harness.pipeline.compilation.rolling.AnchorGroup`),
    `planned` the newest period their literals state (`planned_anchor`) and
    `result` what `resolve_anchor` answered over the group's retrievals, or
    the stop its run would meet on one of them or on `resolve_anchor`.
    `held` is the read as a later `read_anchors` may be handed it, `None`
    when the group stopped.
    """

    steps: tuple[str, ...]
    planned: str
    result: AnchorResult | MethodChoiceNeeded | Refused | RediscoveryNeeded
    held: HeldAnchor | None = None

    @property
    def behind(self) -> bool:
        """Whether the newest period resolved is before the one the plan states."""
        return isinstance(self.result, AnchorResult) and self.result.period < self.planned


def planned_anchor(group: AnchorGroup, steps_by_id: Mapping[str, WorkflowStep]) -> str:
    """The newest period the rolling literals of `group` state.

    A rolling literal less its offset is the newest period the plan was
    checked against, one for the whole group
    (`harness.plan.model.requirements.check_rolling_years_agree`). Periods of one grain order
    by their spelling, so the largest stands for the group.
    """
    return max(
        shift_period(bound.period, -bound.offset)
        for step_id in group.steps
        for bound in rolling_bounds(steps_by_id[step_id].args)
    )
