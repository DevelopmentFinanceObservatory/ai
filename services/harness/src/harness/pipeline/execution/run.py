"""Run an authorised workflow wave by wave, and check what comes back.

A wave runs every step to completion, and a stop ends only the steps that rest on it unless it is
about the whole run, so a run that surfaces two stale sources lets one replan fix both. The executor
never corrects a call, because a corrected call is a different plan.

A source is the one a step's `EvidenceBinding` names, never one looked up by the `spec_id` the tool
returned. Role columns are spelled in the approved source's vocabulary in a plan and in the
dataset's in a frame, so each step's arguments are respelled before its call. Results are checked on
`structured_content`, never on the digest prose.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncGenerator, Iterable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from typing import cast

from common.apis.derive import DATASET_MOVED
from common.materialisation.frame_ref import FrameRef
from common.reading.breakdown_labels import Cell
from common.service.call_limit import CallDeadline
from dfo_frame_grammar import shift_period
from pydantic import JsonValue

from harness.pipeline.compilation.rolling import (
    AnchorGroup,
    RollingBound,
    anchor_groups,
    calculations,
    called_for,
    is_paired,
    is_rolling,
    relative_arguments,
    rolling_bounds,
)
from harness.pipeline.compilation.state import sources_named_by_parts, wholes_on_their_sources
from harness.pipeline.evidence.check import check_evidence, errors
from harness.pipeline.evidence.entities import left_out_entities
from harness.pipeline.evidence.series import (
    evidence_from_retrieved,
    unlabelled_series_cells,
    with_series_labels,
)
from harness.pipeline.evidence.source_checks import asked_breakdown
from harness.pipeline.execution.artifacts import (
    ArtifactError,
    declared_dropped_key_counts,
    declared_latest_year,
    declared_list_lines,
    declared_ranked_before_limit,
    declared_shape,
    declared_stat_vars_summed,
    declared_warnings,
    extract_frame_ref,
    holds_the_keys,
    read_retrieval,
    retrieved_frame_columns,
)
from harness.pipeline.execution.classify import (
    MAX_ATTEMPTS_PER_STEP,
    Disposition,
    ExecutorCode,
    ToolFailure,
    candidates_of,
    classify_refusal,
    delay_before_retry,
    jittered_retry_delay,
    parse_tool_failure,
    repost_recovers,
)
from harness.pipeline.execution.ledger import (
    Attempt,
    AuthorisationExpiredError,
    LedgerUnavailableError,
    ManifestEntry,
    ManifestOutsideAuthorisationError,
    RunChange,
    RunLedger,
    Seal,
    record_change,
)
from harness.pipeline.execution.outcomes import (
    Accepted,
    AnalysisWarning,
    AnchorResult,
    EvidenceRecord,
    MethodChoiceNeeded,
    RediscoveryNeeded,
    RefusalKind,
    Refused,
    StepEnding,
    StepRecord,
    StopCause,
    answer_checks,
    answer_refusal,
    ends_the_run,
    stop_cause,
    stop_terms,
    unique_warnings,
)
from harness.pipeline.execution.records import (
    AnchorRead,
    CallEnd,
    HeldAnchor,
    LabelRefs,
    LeftOutEntity,
    Runtime,
    Stop,
    Stopped,
    Submission,
    current_step_deadline,
    current_step_id,
    dependency_waves,
    ms_since,
    planned_anchor,
    step_budget_s,
)
from harness.pipeline.execution.statistics import (
    EVIDENCE_DEADLINE_MARGIN_S,
    LABEL_ALLOWANCE_S,
    LABELLED_REFS,
    RESULT_RECEIVED,
    StatisticsUnreachableError,
    StatisticsUnusableError,
)
from harness.pipeline.surface.arguments import literal_argument_errors
from harness.pipeline.surface.capabilities import CALCULATE, Extract
from harness.pipeline.surface.frame_columns import (
    FRAME_PARAMETER,
    FrameColumns,
    UnboundColumnError,
    bound_arguments,
    bound_populations,
    bound_role_keys,
    bound_stat_var_count,
    entity_narrowings,
)
from harness.pipeline.surface.retrieved import Retrieved
from harness.pipeline.surface.tool_surface import (
    ProgressCallback,
    ProgressReport,
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
    UnhashableSchemaError,
    deliver_progress,
    note_spec_use,
    schema_matches_pin,
    step_budget,
)
from harness.plan.model.requirements import DatasetRequirement, reached
from harness.plan.terms.records import EvidenceIssue, Severity
from harness.plan.terms.workflow import (
    ArtifactKind,
    EvidenceBinding,
    SelectedSource,
    ToolId,
    WorkflowStep,
)

logger = logging.getLogger(__name__)

# What the user reads when a retrieval asked to sum its family of `StatVar`s returns them unsummed.
_FAMILY_NOT_SUMMED_MESSAGE = (
    "The data service returned this measure's component series side by side and did "
    "not add them up, so there is no total to report."
)
_FAMILY_NOT_SUMMED_REMEDY = (
    "Ask for the component series separately, or ask for the total again later."
)

_NO_PAIR = frozenset(
    {
        "compare_no_key_matched",
        "comparison_periods_disjoint",
        "quotient_of_no_key_matched",
        "rolling_anchor_unresolved",
        "share_of_key_unmatched",
        "sum_of_no_key_matched",
    }
)
_GET_DATA = ToolId(server="data-mcp", name="get_data")

# How long a call to any tool but `get_data`, which reports its own progress, runs before its step
# says it is still computing, and between two such reports.
STILL_COMPUTING_EVERY_S = 5.0

_YEARS_PAST_THRESHOLD = {"gte": 0, "eq": 0, "gt": 1}
_WINDOW_START = "window_start"


def _first_year_kept(bound: RollingBound) -> int | None:
    if bound.op is None:
        return int(bound.period) if bound.bound == _WINDOW_START else None
    past = _YEARS_PAST_THRESHOLD.get(bound.op)
    return None if past is None else int(bound.period) + past


async def _series_labels(
    label_refs: LabelRefs, retrieved: Retrieved, cells: Sequence[Cell]
) -> Mapping[Cell, str]:
    """The names `label_refs` gives `cells`, or none where it fails or outruns its deadline.

    A name only labels a series in an answer's notes, so the step goes on without it. The deadline
    ends before the step's budget does.
    """
    allowance_s = LABEL_ALLOWANCE_S
    if (step_deadline := current_step_deadline.get()) is not None:
        allowance_s = min(step_deadline.remaining() - EVIDENCE_DEADLINE_MARGIN_S, allowance_s)
    if allowance_s <= 0:
        return {}
    # Whatever an injected dependency raises, only the names go unread, so the catch is broad.
    try:
        async with asyncio.timeout(allowance_s):
            return await label_refs(retrieved, cells)
    except Exception as exc:
        logger.warning("executor: could not read names for %d entity refs: %r", len(cells), exc)
        return {}


@asynccontextmanager
async def _still_computing(
    on_progress: ProgressCallback | None, attempt: int
) -> AsyncGenerator[None]:
    """Report every `STILL_COMPUTING_EVERY_S` that the call is still computing. `on_progress` is
    `None` for `get_data`, which reports its wait itself.
    """

    async def report(heard: ProgressCallback) -> None:
        started = time.monotonic()
        while True:
            await asyncio.sleep(STILL_COMPUTING_EVERY_S)
            taken = time.monotonic() - started
            deliver_progress(
                heard,
                ProgressReport(
                    progress=attempt + 1,
                    total=MAX_ATTEMPTS_PER_STEP,
                    message=f"Still computing ({taken:.0f}s)",
                ),
            )

    if on_progress is None:
        yield
        return
    reporting = asyncio.create_task(report(on_progress))
    try:
        yield
    finally:
        reporting.cancel()


def _as_sent(calls: Iterable[tuple[ToolId, dict[str, JsonValue]]]) -> dict[str, JsonValue]:
    return {"calls": [{"tool": tool.name, "arguments": sent} for tool, sent in calls]}


class Run:
    """One run's working state. A read made before any run is admitted has no `run_id` and no
    `ledger`, and records nothing.
    """

    def __init__(
        self,
        submission: Submission,
        *,
        run_id: str | None,
        ledger: RunLedger | None,
        runtime: Runtime,
    ) -> None:
        workflow = submission.workflow
        self.workflow = workflow
        self.run_id = run_id
        self.ledger = ledger
        self.surface = runtime.surface
        self.sleep = runtime.sleep
        self.jitter = runtime.jitter
        self.fetch_series_stats = runtime.fetch_series_stats
        self.label_refs = runtime.label_refs
        self.on_progress = runtime.on_progress
        self.on_step_ended = runtime.on_step_ended
        self.endings: dict[str, StepEnding] = {}
        # The monotonic start of each step's call that has not returned. A call its budget cuts off
        # leaves its entry.
        self.calling: dict[str, float] = {}
        self.last_calls: dict[str, CallEnd] = {}
        self.concurrency = asyncio.Semaphore(runtime.max_concurrent_steps)
        self.revision = submission.revision
        self.capabilities = {c.tool: c for c in runtime.capabilities}
        self.answer_checks = answer_checks(workflow, runtime.capabilities)
        self.requirements = {r.id: r for r in submission.requirements}
        self.sources = {s.spec_id: s for s in workflow.sources}
        self.evidence_bindings: dict[str, EvidenceBinding] = {
            b.step_id: b for b in workflow.evidence_bindings
        }
        # The source each step was compiled from, so two retrievals of one `spec_id` each keep their
        # requirement's reading of it. A whole's has its part's name facts, as compile read it.
        named = sources_named_by_parts(
            self.requirements,
            {
                b.requirement_id: workflow.source_of(b.step_id) or self.sources[b.spec_id]
                for b in workflow.evidence_bindings
            },
        )
        self.approved_source: dict[str, SelectedSource] = {
            b.step_id: named[b.requirement_id] for b in workflow.evidence_bindings
        }
        self.retrieved: dict[str, DatasetRequirement] = wholes_on_their_sources(
            self.requirements,
            {b.requirement_id: self.approved_source[b.step_id] for b in workflow.evidence_bindings},
            summed=(),
        )
        self.steps_by_id: dict[str, WorkflowStep] = {s.id: s for s in workflow.steps}
        self.left_out: dict[str, dict[tuple[str, str], EvidenceIssue]] = {}
        self.frames: dict[str, FrameRef] = {}
        self.row_counts: dict[str, int | None] = {}
        self.stat_var_counts: dict[str, int | None] = {}
        self.dropped_key_counts: dict[str, tuple[int, int]] = {}
        self.ranked_before_limit: dict[str, int | None] = {}
        # Per step: the role keys its result declared, and the columns of the retrieval it rests on,
        # which the plan's role columns bind to.
        self.role_keys: dict[str, tuple[str, ...] | None] = {}
        self.columns: dict[str, FrameColumns | None] = {}
        # Keyed by step id, since a wave's steps finish in any order and are read back in the
        # plan's.
        self.records: dict[str, StepRecord] = {}
        self.evidence_by_step: dict[str, EvidenceRecord] = {}
        self.stops: dict[str, Stop] = {}
        self.narrowed: frozenset[str] = frozenset()
        # The groups of rolling steps the plan states one newest period for; the steps called, each
        # with those computed inside its call; and the year each call with a rolling step counted
        # from.
        self.anchor_groups = anchor_groups(workflow)
        self.calculations = calculations(workflow)
        self.years: dict[str, str] = {}
        self.inputs: dict[str, ManifestEntry] = {}
        self.retrievals: dict[str, JsonValue] = {}
        self.sealed = False

    async def execute(self) -> Accepted:
        """Run every step that does not rest on a stopped one, wave by wave.

        Raises:
            Stopped: some step stopped. It has every stop, in the order met, and is
                raised early only after a wave that met a stop about the whole run.
        """
        schemas = await self._surface_as_compiled()
        for wave in dependency_waves(self.workflow):
            runnable = self._runnable(wave)
            # Every retrieval reads no frame, so it runs in the first wave, and a derived step runs
            # only over a finished one, so the seal is never empty.
            if not self.sealed and not all(self._retrieves(s) for s in runnable):
                try:
                    await self._seal()
                except Stopped as stopped:
                    raise self._ended(stopped.outcome) from None
                narrowings = self._left_out_narrowing_stops()
                self.narrowed = frozenset(narrowings)
                self._stop(narrowings)
                runnable = self._runnable(wave)
            self._stop(await self._run_wave(runnable, schemas))
        # A retrieval's frame can be an answer with no derived step to run, and only the seal checks
        # what it read against the approval.
        if not self.sealed and self.records:
            try:
                await self._seal()
            except Stopped as stopped:
                raise self._ended(stopped.outcome) from None
        answers, refused = self._answers(
            step_id
            for step_id in self.workflow.terminal_steps
            if not self._rests_on_a_stop(step_id)
        )
        self._stop(refused)
        if self.stops:
            raise self._stopped(self.stops.values())
        return Accepted(
            revision=self.revision,
            run_id=self.run_id,
            evidence=self._evidence_so_far(),
            steps=self._completed_so_far(),
            results=answers,
            anchors=self._anchors_so_far(),
        )

    def _runnable(self, wave: Sequence[WorkflowStep]) -> tuple[WorkflowStep, ...]:
        return tuple(step for step in wave if not self._rests_on_a_stop(step.id))

    def _rests_on_a_stop(self, step_id: str) -> bool:
        """Whether a call that gives a frame the call of step `step_id` rests on stopped, its call
        included, or a step it reaches reads only entities a retrieval left out.

        A call computes some of the steps it reads itself, so it can run when such a step's call
        stopped. A terminal id the workflow has no step for rests on nothing: `_answer_refusal`
        refuses it.
        """
        return step_id in self.steps_by_id and not (
            called_for(self.workflow, step_id).isdisjoint(self.stops)
            and self._under(step_id).isdisjoint(self.narrowed)
        )

    def _under(self, step_id: str) -> frozenset[str]:
        under = {step_id}
        for binding in self.steps_by_id[step_id].bindings.values():
            under |= self._under(binding.from_step)
        return frozenset(under)

    def _stop(self, stops: Mapping[str, Stop]) -> None:
        for step_id, stop in stops.items():
            self.stops.setdefault(step_id, stop)
        if any(ends_the_run(stop) for stop in stops.values()):
            raise self._ended()

    def _ended(self, *stops: Stop) -> Stopped:
        """What the run raises for a stop about the whole run: every stop met, those naming no step
        last, and one for each finished terminal step whose frame does not stand.
        """
        _, refused = self._answers(s for s in self.workflow.terminal_steps if s in self.records)
        for step_id, stop in refused.items():
            self.stops.setdefault(step_id, stop)
        met = (*self.stops.values(), *stops)
        return self._stopped(sorted(met, key=lambda stop: stop.step_id is None))

    def _stopped(self, stops: Iterable[Stop]) -> Stopped:
        first, *rest = (self._restamped(stop) for stop in stops)
        return Stopped(first, siblings=tuple(rest))

    async def read_anchors(self, *, held: Mapping[str, HeldAnchor]) -> tuple[AnchorRead, ...]:
        """Make the calls each anchor group's year rests on, and read the year.

        The period is not checked against the plan's, which the caller does. A step that stops stops
        only the groups resting on it. With no retrieval stopped, a step reading only entities they
        left out stops the whole read, as it stops that step in the run.

        A group whose calls found no rows is left out: its run answers that no row matched. So is
        one whose derived step dfo-apis is still computing or did not answer: its run waits for it
        again. A held group resting on a retrieval that ran for another group and stopped reads as
        that stop.
        """
        keys = {group.steps: self._group_key(group) for group in self.anchor_groups}
        standing = {steps: held[key] for steps, key in keys.items() if key in held}
        needed = {
            step.id
            for group in self.anchor_groups
            if group.steps not in standing
            for step in self._read_for(group)
        }
        schemas = await self._surface_as_compiled() if needed else {}
        for group in self.anchor_groups:
            if (anchor := standing.get(group.steps)) is not None:
                for root, left_out in zip(group.roots, anchor.left_out, strict=True):
                    if root not in needed:
                        self.left_out[root] = {
                            (entity.role, entity.ref): entity.issue for entity in left_out
                        }
        stops: dict[str, Stop] = {}

        async def run_due(wave: Sequence[WorkflowStep]) -> None:
            due = tuple(
                step
                for step in wave
                if step.id in needed and called_for(self.workflow, step.id).isdisjoint(stops)
            )
            met = await self._run_wave(due, schemas, check_years=False)
            if any(stop.step_id is None for stop in met.values()):
                raise self._stopped(met.values())
            for step_id, stop in met.items():
                stops[step_id] = self._restamped(stop)

        waves = dependency_waves(self.workflow)
        await run_due([step for wave in waves for step in wave if self._retrieves(step)])
        await self._seal()
        # The run meets a retrieval's stop before this check, which it makes once its retrievals
        # return.
        if not stops and (narrowings := self._left_out_narrowing_stops()):
            raise self._stopped(narrowings.values())
        for wave in waves:
            await run_due([step for step in wave if not self._retrieves(step)])
        read: list[AnchorRead] = []
        for group in self.anchor_groups:
            planned = planned_anchor(group, self.steps_by_id)
            stop = next((stops[s.id] for s in self._read_for(group) if s.id in stops), None)
            if stop is not None:
                if stop.step_id in group.roots or stop_cause(stop) is not StopCause.TRANSIENT:
                    read.append(AnchorRead(group.steps, planned, stop))
            elif (anchor := standing.get(group.steps)) is not None:
                result = anchor.result.model_copy(
                    update={"steps": group.steps, "roots": group.roots}
                )
                read.append(AnchorRead(group.steps, planned, result, anchor))
            elif years := [self.years[c] for c in self._counting(group) if c in self.years]:
                result = self._anchor_result(
                    group, period=min(years), steps=group.steps, roots=group.roots
                )
                kept = HeldAnchor(
                    key=keys[group.steps], result=result, left_out=self._left_out_of(group)
                )
                read.append(AnchorRead(group.steps, planned, result, kept))
        return tuple(read)

    def _read_for(self, group: AnchorGroup) -> tuple[WorkflowStep, ...]:
        under = set[str]().union(
            *(called_for(self.workflow, step_id) for step_id in self._counting(group))
        )
        return tuple(step for step in self.workflow.steps if step.id in under)

    def _counting(self, group: AnchorGroup) -> tuple[str, ...]:
        return tuple(
            step_id
            for step_id, held in self.calculations.items()
            if not {step_id, *held}.isdisjoint(group.steps)
        )

    def _steps_under(self, step_id: str) -> set[str]:
        reads = {
            step.id: [binding.from_step for binding in step.bindings.values()]
            for step in self.workflow.steps
        }
        return reached(step_id, reads) - {step_id}

    def _group_key(self, group: AnchorGroup) -> str:
        """What `group`'s read rests on, hashed. A binding names its step by position and a rolling
        step's years count as their offsets, so a group compiled again from the same plan, or
        restated from another year, keeps its key.
        """
        counting = self._counting(group)
        under = set(counting).union(*map(self._steps_under, counting))
        steps = [step for step in self.workflow.steps if step.id in under]
        position = {step.id: index for index, step in enumerate(steps)}
        run: list[JsonValue] = []
        for step in steps:
            stated: dict[str, JsonValue] = {
                "tool": [step.tool.server, step.tool.name],
                "args": relative_arguments(step.args) if is_rolling(step) else step.args,
                "reads": {name: position[b.from_step] for name, b in step.bindings.items()},
            }
            if (binding := self.evidence_bindings.get(step.id)) is not None:
                requirement = self.requirements[binding.requirement_id]
                stated["source"] = self.approved_source[step.id].model_dump(mode="json")
                stated["requirement"] = requirement.model_dump(mode="json")
            run.append(stated)
        stated_whole = json.dumps(
            {
                "population": list(group.population),
                "steps": run,
                "calls": [position[step_id] for step_id in counting],
            },
            sort_keys=True,
        )
        return hashlib.sha256(stated_whole.encode()).hexdigest()

    def _left_out_of(self, group: AnchorGroup) -> tuple[tuple[LeftOutEntity, ...], ...]:
        return tuple(
            tuple(
                LeftOutEntity(role=role, ref=ref, issue=issue)
                for (role, ref), issue in self.left_out.get(root, {}).items()
            )
            for root in group.roots
        )

    async def _run_wave(
        self,
        wave: Sequence[WorkflowStep],
        schemas: Mapping[str, ToolSchema],
        *,
        check_years: bool = True,
    ) -> dict[str, Stop]:
        """Run every step of `wave` to completion, and return the stop of each that stopped, in the
        wave's step order.
        """
        # With `return_exceptions=True` a defect in one step does not abandon the others in flight.
        # A `CancelledError` is captured the same way and raised below: either this task was
        # cancelled, or the step leaked one, which `_drive` records as a defect. Each task copies
        # the context, so `current_step_id` stays with its step.
        outcomes = await asyncio.gather(
            *(
                self._attempt(step, schemas[step.tool.name], check_year=check_years)
                for step in wave
            ),
            return_exceptions=True,
        )
        stops: dict[str, Stop] = {}
        for step, outcome in zip(wave, outcomes, strict=True):
            # `_attempt` returns `Stopped`, an exception, so it is read off before the check below
            # that raises anything else.
            if isinstance(outcome, Stopped):
                stops[step.id] = outcome.outcome
                continue
            if isinstance(outcome, BaseException):
                raise outcome
            record, evidence = outcome
            self.records[record.step_id] = record
            if evidence is not None:
                self.evidence_by_step[record.step_id] = evidence
        return stops

    async def _record(self, change: RunChange, *, step_id: str | None = None) -> None:
        if self.ledger is None or self.run_id is None:
            return
        try:
            await record_change(self.ledger, self.run_id, change)
        except AuthorisationExpiredError as exc:
            raise self._refused(
                RefusalKind.AUTHORISATION_EXPIRED, str(exc), step_id=step_id
            ) from exc
        except ManifestOutsideAuthorisationError as exc:
            raise self._refused(RefusalKind.MANIFEST_OUTSIDE_AUTHORISATION, str(exc)) from exc

    def _retrieves(self, step: WorkflowStep) -> bool:
        capability = self.capabilities.get(step.tool)
        return capability is not None and any(
            output.extract is Extract.FRAME_REF_FROM_MANIFEST for output in capability.outputs
        )

    async def _seal(self) -> None:
        """Seal the inputs the finished retrievals read. What a stopped retrieval read feeds no
        figure, so it is left out.
        """
        await self._record(
            Seal(
                tuple(read for step, read in self.inputs.items() if step in self.records),
                retrievals=tuple(
                    result for step, result in self.retrievals.items() if step in self.records
                ),
            )
        )
        self.sealed = True

    async def _attempt(
        self, step: WorkflowStep, schema: ToolSchema, *, check_year: bool
    ) -> tuple[StepRecord, EvidenceRecord | None] | Stopped:
        """Run one step and end it, returning its `Stopped` rather than raising it, so a wave's
        successes are recorded even when a sibling refuses.

        The steps computed only inside its call end with it.
        """
        async with self.concurrency:
            try:
                finished = await self._run_step(step, schema)
                if check_year and (off_plan := self._off_plan(step)) is not None:
                    raise off_plan
            except Stopped as stopped:
                for step_id in (step.id, *self._only_inside(step)):
                    self._end(self._stopped_ending(step_id, stopped.outcome))
                return stopped
            except LedgerUnavailableError:
                # The run raises with no outcome, so a step its tool refused before the ledger
                # failed ends on that refusal here.
                last = self.last_calls.get(step.id)
                if last is not None and last.refused:
                    self._end(self._refused_call_ending(step.id, last))
                raise
        self._end_returned(step.id, finished[0])
        for step_id in self._only_inside(step):
            self._end(self._finished_ending(step_id))
        return finished

    def _only_inside(self, step: WorkflowStep) -> list[str]:
        return [
            step_id
            for step_id in self.calculations[step.id]
            if step_id not in self.calculations and step_id not in self.endings
        ]

    def _end_returned(self, step_id: str, record: StepRecord) -> None:
        refusal = (
            self._answer_refusal(step_id, record)
            if step_id in self.workflow.terminal_steps
            else None
        )
        if refusal is not None:
            self._end(self._stopped_ending(step_id, refusal.outcome))
        else:
            self._end(self._finished_ending(step_id))

    def end_stopped(self, stopped: Stopped) -> None:
        for outcome in (stopped.outcome, *stopped.siblings):
            step_id = outcome.step_id
            if step_id is not None and step_id not in self.endings:
                self._end(self._stopped_ending(step_id, outcome))

    def _end(self, ending: StepEnding) -> None:
        self.endings[ending.step_id] = ending
        if self.on_step_ended is not None:
            self.on_step_ended(ending)

    def _finished_ending(self, step_id: str) -> StepEnding:
        last = self.last_calls.get(step_id)
        if last is None:
            return StepEnding(step_id, "finished")
        return StepEnding(
            step_id,
            "finished",
            duration_ms=last.duration_ms,
            called=last.called,
            result=last.result,
        )

    def _stopped_ending(self, step_id: str, stop: Stop) -> StepEnding:
        """Step `step_id`'s ending on `stop`.

        A call the budget cut is `cut_off`, and told by the stop. A step whose last call was refused
        or failed on the transport is told by that call. Any other step is told by the stop, and so
        is any step whose stop states an internal error of the run.
        """
        terms = stop_terms(stop)
        started = self.calling.get(step_id)
        if started is not None:
            return StepEnding(step_id, "cut_off", duration_ms=ms_since(started), terms=terms)
        last = self.last_calls.get(step_id)
        if last is None:
            return StepEnding(step_id, "refused", terms=terms)
        if last.refused and terms["code"] != ExecutorCode.INTERNAL_ERROR:
            return self._refused_call_ending(step_id, last)
        return StepEnding(step_id, "refused", duration_ms=last.duration_ms, terms=terms)

    @staticmethod
    def _refused_call_ending(step_id: str, last: CallEnd) -> StepEnding:
        return StepEnding(
            step_id,
            "refused",
            duration_ms=last.duration_ms,
            called=last.called,
            result=last.result,
            terms=last.terms,
        )

    def _completed_so_far(self) -> tuple[StepRecord, ...]:
        return tuple(
            self.records[step.id] for step in self.workflow.steps if step.id in self.records
        )

    def _evidence_so_far(self) -> tuple[EvidenceRecord, ...]:
        return tuple(
            self.evidence_by_step[step.id]
            for step in self.workflow.steps
            if step.id in self.evidence_by_step
        )

    def _anchors_so_far(self) -> tuple[AnchorResult, ...]:
        held: dict[str, AnchorResult] = {}
        for anchor in self._anchors():
            series = json.dumps([anchor.period, *anchor.populations], sort_keys=True)
            if (same := held.get(series)) is None:
                held[series] = anchor
                continue
            roots = (*same.roots, *(root for root in anchor.roots if root not in same.roots))
            held[series] = same.model_copy(
                update={"steps": (*same.steps, *anchor.steps), "roots": roots}
            )
        return tuple(held.values())

    def _restamped(self, outcome: Stop) -> Stop:
        """`outcome` with what the run finished. A run that is not sealed has no answers, since its
        reads were not checked against the approval.
        """
        return outcome.model_copy(
            update={
                "completed": self._completed_so_far(),
                "evidence": self._evidence_so_far(),
                "anchors": self._anchors_so_far(),
                "answers": self._answers(
                    step_id
                    for step_id in self.workflow.terminal_steps
                    if self.sealed and step_id in self.records
                )[0],
            }
        )

    def _answers(self, step_ids: Iterable[str]) -> tuple[dict[str, FrameRef], dict[str, Stop]]:
        answers: dict[str, FrameRef] = {}
        refused: dict[str, Stop] = {}
        for step_id in step_ids:
            refusal = self._answer_refusal(step_id, self.records.get(step_id))
            if refusal is None:
                answers[step_id] = self.frames[step_id]
            else:
                refused[step_id] = refusal.outcome
        return answers, refused

    def _answer_refusal(self, step_id: str, record: StepRecord | None) -> Stopped | None:
        if record is None:
            return self._refused(
                RefusalKind.STEP_RESULT_UNUSABLE,
                f"terminal step {step_id!r} produced no frame to answer with",
                step_id=step_id,
            )
        kind = answer_refusal(record, self.answer_checks[step_id])
        if kind is None:
            return None
        tool = self.steps_by_id[step_id].tool.name
        if kind is RefusalKind.STEP_RESULT_UNUSABLE:
            detail = (
                f"{tool!r} declares an output schema promising a row count, but "
                f"terminal step {step_id!r}'s result carried none"
            )
        else:
            detail = (
                f"terminal step {step_id!r} matched no rows, and {tool!r} is not "
                "one whose empty result is itself an answer"
            )
        return self._refused(kind, detail, step_id=step_id)

    async def _surface_as_compiled(self) -> dict[str, ToolSchema]:
        """Re-read the surface and refuse to run against tools that have changed since the plan was
        compiled.
        """
        try:
            schemas = {schema.name: schema for schema in await self.surface.list_tools()}
        except ToolSurfaceUnavailableError as exc:
            raise self._refused(
                RefusalKind.TRANSPORT_FAILED, str(exc), retryable=exc.retryable
            ) from exc
        for step in self.workflow.steps:
            self._check_as_compiled(
                schemas.get(step.tool.name),
                tool=step.tool,
                input_schema_hash=step.input_schema_hash,
                output_schema_hash=step.output_schema_hash,
                implementation_version=step.implementation_version,
                step_id=step.id,
            )
        return schemas

    def _check_as_compiled(
        self,
        schema: ToolSchema | None,
        *,
        tool: ToolId,
        input_schema_hash: str,
        output_schema_hash: str | None,
        implementation_version: str | None,
        step_id: str,
    ) -> None:
        if schema is None or schema.server != tool.server:
            raise self._refused(
                RefusalKind.SURFACE_CHANGED,
                f"{tool.server} no longer serves {tool.name!r}",
                step_id=step_id,
            )
        try:
            same_input = schema_matches_pin(schema.parameters, input_schema_hash)
            same_output = schema_matches_pin(schema.output_schema, output_schema_hash)
        except UnhashableSchemaError as exc:
            raise self._refused(
                RefusalKind.SURFACE_CHANGED,
                f"{tool.name!r} now declares a schema that cannot be compared with the "
                f"one the plan was compiled against: {exc}",
                step_id=step_id,
            ) from exc
        if not same_input:
            raise self._refused(
                RefusalKind.SURFACE_CHANGED,
                f"{tool.name!r} takes different arguments than the plan was compiled "
                "against; the plan needs compiling and approving again",
                step_id=step_id,
            )
        if not same_output:
            raise self._refused(
                RefusalKind.SURFACE_CHANGED,
                f"{tool.name!r} declares a different output schema than the plan was "
                "compiled against; the plan needs compiling and approving again",
                step_id=step_id,
            )
        if schema.version != implementation_version:
            raise self._refused(
                RefusalKind.SURFACE_CHANGED,
                f"{tool.name!r} is at version {schema.version!r}, not the "
                f"{implementation_version!r} the plan was compiled against",
                step_id=step_id,
            )

    # -- the newest period ----------------------------------------------------------

    def _year_counted_from(self, step: WorkflowStep, result: ToolCallResult) -> str | None:
        year = declared_latest_year(result.meta)
        if year is None and self.row_counts[step.id] != 0:
            raise self._refused(
                RefusalKind.STEP_RESULT_UNUSABLE,
                f"{step.tool.name!r} answered relative years with no latest year the run can read",
                step_id=step.id,
            )
        return year

    def _calculation(
        self, step_id: str, inside: Sequence[str]
    ) -> list[tuple[ToolId, dict[str, JsonValue]]]:
        """The verbs of `step_id`'s calculation with `inside`, each after the ones it reads. It
        keeps what the frames of `inside` would declare, which the checks of `step_id`'s result
        read.
        """
        frames: dict[str, JsonValue] = {
            read: frame.model_dump() for read, frame in self.frames.items()
        }
        calls: list[tuple[ToolId, dict[str, JsonValue]]] = []
        for each in (*inside, step_id):
            step = self.steps_by_id[each]
            arguments = self._stated(step, frames)
            frames[each] = {"call": len(calls)}
            calls.append((step.tool, arguments))
            if each in inside:
                self._expect(step, arguments)
        return calls

    def _expect(self, step: WorkflowStep, arguments: Mapping[str, JsonValue]) -> None:
        read = step.bindings[FRAME_PARAMETER].from_step
        self.columns.setdefault(step.id, self.columns.get(read))
        self.role_keys.setdefault(step.id, self._expected_role_keys(step))
        self.stat_var_counts.setdefault(
            step.id,
            bound_stat_var_count(
                step.tool, arguments, input_stat_var_count=self.stat_var_counts.get(read)
            ),
        )

    async def _check_paired(self, step: WorkflowStep, result: ToolCallResult) -> None:
        """Raise `ROLLING_PAIR_UNMATCHED` where the two sides of `step` have no row in common for
        the year they count from, naming the newest year of each, the last one at least half of
        its series report.
        """
        computed = (*self.calculations[step.id], step.id)
        paired = [each for each in map(self.steps_by_id.__getitem__, computed) if is_paired(each)]
        stated = result.structured_content or {}
        if result.is_error:
            unmatched = bool(paired) and parse_tool_failure(stated).code in _NO_PAIR
        else:
            unmatched = is_paired(step) and stated.get("rows") == 0
        if not unmatched:
            return
        group = next(
            group
            for group in self.anchor_groups
            if not self._steps_under(step.id).isdisjoint(group.steps)
        )
        rolling = {step.id for step in self.workflow.steps if is_rolling(step)}
        sides: list[tuple[str, str | None]] = []
        for binding in paired[-1].bindings.values():
            side = binding.from_step
            under = {side, *self._steps_under(side)}
            if not under.isdisjoint(rolling):
                measures = [self._measure_of(root) for root in group.roots if root in under]
                sides.append(
                    (measures[0] if len(measures) == 1 else "", await self._side_year(step, side))
                )
        # The step is told by the stop, not by a call that read a side's year.
        self.last_calls.pop(step.id, None)
        raise self._pair_unmatched(paired[-1], sides, step_id=step.id)

    async def _side_year(self, step: WorkflowStep, side: str) -> str | None:
        if side in self.years:
            return self.years[side]
        under = self._steps_under(side)
        inside = [each for each in self.calculations[step.id] if each in under]
        read, _ = await self._call(step.id, CALCULATE, _as_sent(self._calculation(side, inside)))
        return None if read.is_error else declared_latest_year(read.meta)

    def _pair_unmatched(
        self, end: WorkflowStep, sides: Sequence[tuple[str, str | None]], *, step_id: str
    ) -> Stopped:
        if not all(name for name, _ in sides) or len({name for name, _ in sides}) < len(sides):
            order = ("the first side", "the second side") if len(sides) > 1 else ("this data",)
            sides = [(name, year) for name, (_, year) in zip(order, sides, strict=False)]
        stated = " and ".join(f"{year or 'no year'} for {name}" for name, year in sides)
        return self._refused(
            RefusalKind.EMPTY_ANSWER,
            f"step {end.id!r} pairs no row of its two sides, whose newest year is {stated}",
            step_id=step_id,
            payload=ToolFailure(
                code=ExecutorCode.ROLLING_PAIR_UNMATCHED,
                message=(
                    "The two sides of this calculation have no figures in common for the "
                    f"latest year. The latest year at least half of the series report is {stated}."
                ),
                retry_mode="do_not_retry",
                fix={
                    "remedy": "Ask for a year both sides report.",
                    "sides": stated,
                    "years": [{"side": name, "latest_year": year} for name, year in sides],
                },
            ),
        )

    def _anchors(self) -> Iterator[AnchorResult]:
        for group in self.anchor_groups:
            for step_id in self._counting(group):
                if step_id in self.years:
                    yield self._year_of(group, step_id)

    def _year_of(self, group: AnchorGroup, step_id: str) -> AnchorResult:
        under = self._retrievals_under(step_id)
        roots = tuple(root for root in group.roots if root in under)
        return self._anchor_result(group, period=self.years[step_id], steps=(step_id,), roots=roots)

    def _off_plan(self, step: WorkflowStep) -> Stopped | None:
        year = self.years.get(step.id)
        if year is None:
            return None
        inside = {step.id, *self.calculations[step.id]}
        group = next(group for group in self.anchor_groups if not inside.isdisjoint(group.steps))
        starts = (
            self._rolled_start_refusal(self.steps_by_id[rolling], group, year)
            for rolling in group.steps
            if rolling in inside
        )
        return self._behind_plan(group, step.id, self._year_of(group, step.id)) or next(
            filter(None, starts), None
        )

    def _anchor_result(
        self, group: AnchorGroup, *, period: str, steps: tuple[str, ...], roots: tuple[str, ...]
    ) -> AnchorResult:
        """The newest period `steps` count from, with the series of `group` spelled the way the
        frames spell them. A population they cannot spell is left out, which costs the answer's
        notes its series and no figure.
        """
        columns: dict[str, list[FrameColumns | None]] = {}
        for root in group.roots:
            read = self.columns.get(root)
            columns.setdefault(self.approved_source[root].spec_id, []).append(read)
        try:
            populations = tuple(bound_populations(group.population, roots=columns))
        except UnboundColumnError as exc:
            logger.warning("executor: the series of a rolling period are not known: %s", exc)
            populations = ()
        return AnchorResult(period=period, steps=steps, roots=roots, populations=populations)

    def _behind_plan(
        self, group: AnchorGroup, step_id: str, anchor: AnchorResult
    ) -> Stopped | None:
        """Refuse a newest period before the plan's. Every rule the plan met is true of its years
        moved later, but an earlier year was checked against none, which can leave a step no rows
        or the wrong years.

        The payload is worded for the user.
        """
        planned = planned_anchor(group, self.steps_by_id)
        if not AnchorRead(steps=group.steps, planned=planned, result=anchor).behind:
            return None
        return self._refused(
            RefusalKind.ROLLING_ANCHOR_BEHIND_PLAN,
            f"step {step_id!r} counts from {anchor.period}, the newest period of its data, "
            f"before {planned}, the one the plan states",
            step_id=step_id,
            payload=ToolFailure(
                code=ExecutorCode.ROLLING_ANCHOR_BEHIND_PLAN,
                message=(
                    f"The plan counted the period from {planned}, but fewer than half of these "
                    f"series now report {planned}. The latest year at least half of them "
                    f"report is {anchor.period}."
                ),
                retry_mode="do_not_retry",
                fix={
                    "remedy": f"Ask again to plan the period from {anchor.period}.",
                    "anchor": anchor.period,
                    "planned_anchor": planned,
                },
            ),
        )

    def _rolled_start_refusal(
        self, step: WorkflowStep, group: AnchorGroup, period: str
    ) -> Stopped | None:
        """Refuse a rolled start before the first year of the dataset, read off the retrieval's
        evidence. A retrieval whose evidence states no window is not compared.

        The payload is worded for the user.
        """
        bounds = [
            replace(bound, period=shift_period(period, bound.offset))
            for bound in rolling_bounds(step.args)
        ]
        starts = [year for bound in bounds if (year := _first_year_kept(bound)) is not None]
        if not starts:
            return None
        start = min(starts)
        under = self._retrievals_under(step.id)
        for root in group.roots:
            evidence = self.evidence_by_step.get(root)
            if root not in under or evidence is None or evidence.window is None:
                continue
            first = evidence.window.start
            if start >= first:
                continue
            binding = self.evidence_bindings[root]
            requirement = self.requirements[binding.requirement_id]
            name = self._measure_of(root)
            return self._refused(
                RefusalKind.ROLLING_WINDOW_OUTSIDE_DATASET,
                f"step {step.id!r} would start in {start}, counted from {period}, "
                f"before {first}, the first year {binding.spec_id} holds",
                step_id=step.id,
                requirement_id=requirement.id,
                payload=ToolFailure(
                    code=ExecutorCode.ROLLING_WINDOW_OUTSIDE_DATASET,
                    message=(
                        f"The data for {name} starts in {first}. The period asked for would "
                        f"start in {start}, counted back from {period}, the latest "
                        "year at least half of its series report."
                    ),
                    retry_mode="do_not_retry",
                    fix={
                        "remedy": f"Ask for a shorter period, or for named years from {first} on.",
                        "spec_id": binding.spec_id,
                        "first_year": first,
                        "window_start": start,
                        "anchor": period,
                    },
                ),
            )
        return None

    def _measure_of(self, retrieval: str) -> str:
        requirement = self.requirements[self.evidence_bindings[retrieval].requirement_id]
        assert isinstance(requirement, DatasetRequirement)
        return self.approved_source[retrieval].measure_label or requirement.measure

    def _left_out_narrowing_stops(self) -> dict[str, Stop]:
        """The stop of each step that narrows a frame to named entities only, every one of which a
        retrieval under that frame left out.

        It is refused whichever side the retrieval is on: a filter keeps no row, a keyed share or
        quotient has no key for the entity, and a denominator read whole would be a total without
        the entity's amounts.
        """
        stops: dict[str, Stop] = {}
        for step in self.workflow.steps:
            refused: list[tuple[str, EvidenceIssue]] = []
            for narrowing in entity_narrowings(step.tool, step.args):
                binding = step.bindings.get(narrowing.frame) or step.bindings.get(FRAME_PARAMETER)
                if binding is None or not narrowing.refs:
                    continue
                left_out = {
                    key: (retrieval, issue)
                    for retrieval in sorted(self._retrievals_under(binding.from_step))
                    for key, issue in self.left_out.get(retrieval, {}).items()
                }
                missing = [
                    left_out[(narrowing.column, ref)]
                    for ref in sorted(narrowing.refs)
                    if (narrowing.column, ref) in left_out
                ]
                if len(missing) == len(narrowing.refs):
                    refused.extend(missing)
            if refused:
                stops[step.id] = self._left_out_narrowing_stop(step.id, refused)
        return stops

    def _left_out_narrowing_stop(
        self, step_id: str, refused: Sequence[tuple[str, EvidenceIssue]]
    ) -> Stop:
        retrieval, first = refused[0]
        return self._refused(
            RefusalKind.REQUIREMENT_UNMET,
            "; ".join(
                f"step {step_id!r} reads {issue.required!r} alone, which the retrieval "
                "holds no series for"
                for _, issue in refused
            ),
            step_id=step_id,
            requirement_id=first.requirement_id,
            spec_id=self.evidence_bindings[retrieval].spec_id,
            issues=tuple(
                issue.model_copy(
                    update={
                        "severity": Severity.ERROR,
                        "detail": f"the retrieval holds no series for {issue.required!r}, "
                        f"which step {step_id!r} reads alone",
                    }
                )
                for _, issue in refused
            ),
        ).outcome

    def _retrievals_under(self, step_id: str) -> frozenset[str]:
        if step_id in self.evidence_bindings:
            return frozenset({step_id})
        return frozenset().union(
            *(
                self._retrievals_under(binding.from_step)
                for binding in self.steps_by_id[step_id].bindings.values()
            )
        )

    def _moved_under(self, step: WorkflowStep) -> Iterator[AnalysisWarning]:
        under = called_for(self.workflow, step.id)
        for step_id, record in self.records.items():
            if step_id in under:
                yield from (each for each in record.warnings if each.code == DATASET_MOVED)

    # -- one step -----------------------------------------------------------------------

    async def _run_step(
        self, step: WorkflowStep, schema: ToolSchema
    ) -> tuple[StepRecord, EvidenceRecord | None]:
        """Call `step`'s tool and return what it produced.

        The step's dicts are keyed by step id, so concurrent siblings can write them safely.
        Everything after the arguments resolve runs inside the step's budget, and
        `current_step_deadline` is set for the evidence check too, whose reads take their deadline
        from it. The start is reported once, here, since `_call` runs once per attempt.
        """
        inside = self.calculations[step.id]
        if inside:
            calls = self._calculation(step.id, inside)
            tool, sent, arguments = CALCULATE, _as_sent(calls), calls[-1][1]
        else:
            arguments = self._arguments(step, schema)
            tool, sent = step.tool, arguments
        expected_role_keys = self._expected_role_keys(step)
        budget_s = self._budget_s(step)
        step_deadline = CallDeadline.after(budget_s) if budget_s is not None else None
        budget = asyncio.timeout(step_deadline.remaining() if step_deadline is not None else None)
        try:
            async with budget:
                deadline_token = current_step_deadline.set(step_deadline)
                budget_token = step_budget.set(budget if budget_s is not None else None)
                try:
                    token = current_step_id.set(step.id)
                    try:
                        for started in (step.id, *self._only_inside(step)):
                            if self.on_progress is not None:
                                deliver_progress(
                                    partial(self.on_progress, started), ProgressReport(progress=0)
                                )
                        result, attempts = await self._call(step.id, tool, sent)
                        if inside:
                            await self._check_paired(step, result)
                    finally:
                        current_step_id.reset(token)
                    if result.is_error:
                        raise self._stopped_by_refusal(step, result)
                    frame, manifest_ref = self._frame(step, result)
                    if self._retrieves(step):
                        read = manifest_ref or frame
                        self.inputs[step.id] = ManifestEntry(
                            spec_id=read.spec_id, content_version=read.content_version
                        )
                        self.retrievals[step.id] = cast(
                            dict[str, JsonValue], result.structured_content or {}
                        )
                    self._learn_columns(step, result)
                    self._check_declared_shape(step, result, arguments, expected_role_keys)
                    if (inside or is_rolling(step)) and (
                        year := self._year_counted_from(step, result)
                    ) is not None:
                        self.years[step.id] = year
                    self.frames[step.id] = frame
                    record = StepRecord(
                        step_id=step.id,
                        tool=step.tool,
                        attempts=attempts,
                        frame_ref=frame,
                        manifest_ref=manifest_ref,
                        digest=result.text,
                        list_lines=declared_list_lines(
                            result.meta, result.text, step_id=step.id, tool=step.tool.name
                        ),
                        row_count=self.row_counts[step.id],
                        role_keys=self.role_keys[step.id],
                        stat_var_count=self.stat_var_counts[step.id],
                        dropped_key_count=self.dropped_key_counts[step.id][0],
                        right_dropped_key_count=self.dropped_key_counts[step.id][1],
                        ranked_before_limit=self.ranked_before_limit[step.id],
                        stat_vars_summed=declared_stat_vars_summed(result.structured_content),
                        warnings=(
                            ()
                            if self._retrieves(step)
                            else unique_warnings(
                                (
                                    *self._moved_under(step),
                                    *declared_warnings(result.structured_content),
                                )
                            )
                        ),
                    )
                    evidence = (
                        await self._check_evidence(step, result)
                        if step.id in self.evidence_bindings
                        else None
                    )
                    # Only an accepted result counts as the step's fetch.
                    if self._retrieves(step):
                        note_spec_use("fetched", self.inputs[step.id].spec_id)
                    return record, evidence
                finally:
                    step_budget.reset(budget_token)
                    current_step_deadline.reset(deadline_token)
        except TimeoutError as exc:
            if not budget.expired():
                raise
            raise self._refused(
                RefusalKind.TRANSPORT_FAILED,
                f"step {step.id!r} ran past its {budget_s:g}s budget for up to "
                f"{MAX_ATTEMPTS_PER_STEP} calls to {step.tool.name!r}, their retry delays "
                "and any evidence check",
                step_id=step.id,
            ) from exc

    def _budget_s(self, step: WorkflowStep) -> float | None:
        capability = self.capabilities.get(step.tool)
        if capability is None or capability.call_timeout_s is None:
            return None
        return step_budget_s(capability.call_timeout_s, evidence=step.id in self.evidence_bindings)

    def _check_declared_shape(
        self,
        step: WorkflowStep,
        result: ToolCallResult,
        arguments: Mapping[str, JsonValue],
        expected_role_keys: tuple[str, ...] | None,
    ) -> None:
        """Refuse `SHAPE_MISMATCH` where a result's declared shape is not what `step` must produce,
        and record it for the steps that read this one.

        `expected_role_keys` is `None` for a retrieval, whose declared shape is the frame's and
        stands. With zero rows there is no `StatVar` to count, so only the role keys are compared.
        """
        try:
            row_count, role_keys, stat_var_count = declared_shape(result.structured_content)
        except ArtifactError as exc:
            raise self._refused(
                RefusalKind.STEP_RESULT_UNUSABLE, str(exc), step_id=step.id
            ) from exc
        self.row_counts[step.id] = row_count
        self.stat_var_counts[step.id] = stat_var_count
        self.dropped_key_counts[step.id] = declared_dropped_key_counts(result.structured_content)
        self.ranked_before_limit[step.id] = declared_ranked_before_limit(result.structured_content)
        self.role_keys[step.id] = role_keys
        binding = step.bindings.get(FRAME_PARAMETER)
        if binding is None:
            self._check_summed_retrieval(step, arguments, stat_var_count)
            return
        if (
            expected_role_keys is not None
            and role_keys is not None
            and not holds_the_keys(role_keys, expected_role_keys, result.meta)
        ):
            raise self._refused(
                RefusalKind.SHAPE_MISMATCH,
                f"{step.tool.name!r} declared role keys {role_keys!r}, not the "
                f"{expected_role_keys!r} the plan expects of it",
                step_id=step.id,
            )
        if row_count is None or row_count == 0:
            return
        input_count = self.stat_var_counts.get(binding.from_step)
        most = bound_stat_var_count(step.tool, arguments, input_stat_var_count=input_count)
        if (
            stat_var_count is None
            or stat_var_count < 1
            or (most is not None and stat_var_count > most)
        ):
            allowed = "at least 1" if most is None else "1" if most == 1 else f"1 to {most}"
            raise self._refused(
                RefusalKind.SHAPE_MISMATCH,
                f"{step.tool.name!r} declared {stat_var_count!r} distinct stat_vars over an "
                f"input declaring {input_count!r}; its non-empty result holds {allowed}",
                step_id=step.id,
            )

    def _check_summed_retrieval(
        self, step: WorkflowStep, arguments: Mapping[str, JsonValue], stat_var_count: int | None
    ) -> None:
        """Refuse a retrieval asked to sum its family that declares several `StatVar`s: every
        single-measure verb reading the frame would refuse it.

        No count passes: `get_data` declares none when its fetch of the frame degraded, which says
        nothing about the sum. The payload's message and `fix.remedy` are written for the user.
        """
        most = bound_stat_var_count(step.tool, arguments, input_stat_var_count=None)
        if most is None or stat_var_count is None:
            return
        if stat_var_count > most:
            raise self._refused(
                RefusalKind.SHAPE_MISMATCH,
                f"{step.tool.name!r} was asked to sum its family of StatVars into one series "
                f"but declared {stat_var_count!r} distinct stat_vars",
                step_id=step.id,
                payload=ToolFailure(
                    code=ExecutorCode.FAMILY_NOT_SUMMED,
                    message=_FAMILY_NOT_SUMMED_MESSAGE,
                    retry_mode="do_not_retry",
                    fix={"remedy": _FAMILY_NOT_SUMMED_REMEDY},
                ),
            )

    def _expected_role_keys(self, step: WorkflowStep) -> tuple[str, ...] | None:
        """The role keys `step` must declare, or `None` for a retrieval. Raises `COLUMN_UNBOUND`,
        before the call, for a role the frame read has no column for.
        """
        binding = step.bindings.get(FRAME_PARAMETER)
        if binding is None:
            return None
        try:
            return bound_role_keys(
                step.tool,
                step.expected_role_keys,
                frame=self.columns.get(binding.from_step),
                input_role_keys=self.role_keys.get(binding.from_step),
            )
        except UnboundColumnError as exc:
            raise self._column_unbound(step, exc) from exc

    def _learn_columns(self, step: WorkflowStep, result: ToolCallResult) -> None:
        """Record the columns the plan's role columns bind to on `step`'s output: a retrieval's off
        its result, any other step's from the input its arguments were spelled against.
        """
        source = self.approved_source.get(step.id)
        if source is None:
            binding = step.bindings.get(FRAME_PARAMETER)
            self.columns[step.id] = (
                self.columns.get(binding.from_step) if binding is not None else None
            )
            return
        base_columns = {
            *step.expected_role_keys,
            *(entity.role for entity in source.entities),
            *(axis.column for axis in source.open_entity_axes or ()),
        }
        compiled = {
            *base_columns,
            *(
                f"{column}{suffix}"
                for column in base_columns
                for suffix in ("_type", "_party_kind")
            ),
        }
        try:
            self.columns[step.id] = retrieved_frame_columns(
                result.structured_content or {}, compiled=compiled
            )
        except ArtifactError as exc:
            raise self._refused(
                RefusalKind.STEP_RESULT_UNUSABLE, str(exc), step_id=step.id
            ) from exc

    def _column_unbound(self, step: WorkflowStep, exc: UnboundColumnError) -> Stopped:
        return self._refused(
            RefusalKind.COLUMN_UNBOUND,
            f"step {step.id!r} cannot call {step.tool.name!r}: {exc}",
            step_id=step.id,
        )

    def _arguments(self, step: WorkflowStep, schema: ToolSchema) -> dict[str, JsonValue]:
        frames: dict[str, JsonValue] = {
            read: frame.model_dump() for read, frame in self.frames.items()
        }
        arguments = self._stated(step, frames)
        self._check_fit(step, step.tool, arguments, schema)
        return arguments

    def _stated(self, step: WorkflowStep, frames: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        """The step's arguments with every binding resolved and every role column spelled the way
        that frame spells it. A rolling step's years are stated relative to the latest one.
        """
        arguments = relative_arguments(step.args) if is_rolling(step) else dict(step.args)
        for parameter, binding in step.bindings.items():
            frame = frames.get(binding.from_step)
            if frame is None or binding.output is not ArtifactKind.FRAME_REF:
                raise self._refused(
                    RefusalKind.BINDING_INVALID,
                    f"step {step.id!r} binds {parameter!r} to {binding.from_step!r}, which produced "
                    "no frame",
                    step_id=step.id,
                )
            arguments[parameter] = frame
        return self._spelled(step, arguments)

    def _spelled(
        self,
        step: WorkflowStep,
        arguments: Mapping[str, JsonValue],
    ) -> dict[str, JsonValue]:
        try:
            return bound_arguments(
                step.tool,
                arguments,
                frames={
                    parameter: self.columns.get(binding.from_step)
                    for parameter, binding in step.bindings.items()
                },
            )
        except UnboundColumnError as exc:
            raise self._column_unbound(step, exc) from exc

    def _check_fit(
        self,
        step: WorkflowStep,
        tool: ToolId,
        arguments: Mapping[str, JsonValue],
        schema: ToolSchema,
    ) -> None:
        problems = literal_argument_errors(arguments=arguments, schema=schema.parameters)
        if problems:
            raise self._refused(
                RefusalKind.BINDING_INVALID,
                f"step {step.id!r}'s arguments do not fit {tool.name!r}: {problems!r}",
                step_id=step.id,
            )

    async def _call(
        self, step_id: str, tool: ToolId, arguments: Mapping[str, JsonValue]
    ) -> tuple[ToolCallResult, int]:
        """Call `tool` for step `step_id`, retrying only what the tool or the transport says can be
        retried.

        Each call is recorded as the run's attempt before it goes out. Each answer is reported as it
        arrives, so the step's line stops showing the server's last wait message.
        """
        on_progress = partial(self.on_progress, step_id) if self.on_progress is not None else None
        reposted = False
        for attempt in range(MAX_ATTEMPTS_PER_STEP):
            last = attempt + 1 == MAX_ATTEMPTS_PER_STEP
            try:
                await self._record_attempt(step_id, tool)
            except Stopped:
                # The stop is the ledger's, not the last attempt's refusal.
                self.last_calls.pop(step_id, None)
                raise
            started = time.monotonic()
            self.calling[step_id] = started
            try:
                async with _still_computing(on_progress if tool != _GET_DATA else None, attempt):
                    result = await self.surface.call_tool(
                        op=tool.name, arguments=arguments, on_progress=on_progress
                    )
            except ToolSurfaceUnavailableError as exc:
                self.calling.pop(step_id, None)
                self.last_calls[step_id] = CallEnd(
                    self.steps_by_id[step_id].tool.name,
                    ms_since(started),
                    terms={
                        "code": RefusalKind.TRANSPORT_FAILED.value,
                        "retry_mode": "retry_after_delay" if exc.retryable else "do_not_retry",
                        "fix": None,
                    },
                )
                capability = self.capabilities.get(tool)
                final = (
                    last
                    or not exc.retryable
                    or (capability is not None and not capability.retry_on_transport_failure)
                )
                if final:
                    raise self._refused(
                        RefusalKind.TRANSPORT_FAILED,
                        str(exc),
                        step_id=step_id,
                        retryable=exc.retryable,
                    ) from exc
                await self._before_retry(
                    jittered_retry_delay({}, attempt, jitter=self.jitter), attempt, on_progress
                )
                continue
            self.calling.pop(step_id, None)
            self.last_calls[step_id] = CallEnd(
                self.steps_by_id[step_id].tool.name, ms_since(started), result=result
            )
            if on_progress is not None:
                deliver_progress(
                    on_progress,
                    ProgressReport(
                        progress=attempt + 1,
                        total=MAX_ATTEMPTS_PER_STEP,
                        message=RESULT_RECEIVED,
                    ),
                )
            if not result.is_error:
                return result, attempt + 1
            delay_s = delay_before_retry(
                result.structured_content or {}, attempt, jitter=self.jitter
            )
            if delay_s is None:
                if last or reposted or not self._repost_recovers(step_id, result):
                    return result, attempt + 1
                reposted = True
                delay_s = 0.0
            await self._before_retry(delay_s, attempt, on_progress)
        raise AssertionError("unreachable: every attempt returns or raises")

    def _repost_recovers(self, step_id: str, result: ToolCallResult) -> bool:
        """Whether calling again can get past the refusal on a step bound to no evidence. A bound
        step goes back to the planner as `RediscoveryNeeded` instead.
        """
        return step_id not in self.evidence_bindings and repost_recovers(
            result.structured_content or {}
        )

    async def _record_attempt(self, step_id: str, tool: ToolId) -> None:
        """Record an attempt, with the step's budget and deadline stopped while the ledger writes."""
        budget = step_budget.get()
        if budget is None or (expires := budget.when()) is None:
            await self._record(Attempt(step_id, tool.name), step_id=step_id)
            return
        loop = asyncio.get_running_loop()
        started = loop.time()
        budget.reschedule(None)
        try:
            await self._record(Attempt(step_id, tool.name), step_id=step_id)
        finally:
            spent = loop.time() - started
            budget.reschedule(expires + spent)
            if (deadline := current_step_deadline.get()) is not None:
                current_step_deadline.set(replace(deadline, expires_at=deadline.expires_at + spent))

    async def _before_retry(
        self, delay_s: float, attempt: int, on_progress: ProgressCallback | None
    ) -> None:
        if on_progress is not None:
            following = attempt + 2
            deliver_progress(
                on_progress,
                ProgressReport(
                    progress=following,
                    total=MAX_ATTEMPTS_PER_STEP,
                    message=(
                        f"Retrying in {delay_s:.3g}s (attempt {following} of {MAX_ATTEMPTS_PER_STEP})"
                    ),
                ),
            )
        await self.sleep(delay_s)

    def _stopped_by_refusal(self, step: WorkflowStep, result: ToolCallResult) -> Stopped:
        payload = result.structured_content or {}
        failure = parse_tool_failure(payload)
        disposition = classify_refusal(failure)
        if disposition is Disposition.METHOD_CHOICE:
            return Stopped(
                MethodChoiceNeeded(
                    revision=self.revision,
                    run_id=self.run_id,
                    step_id=step.id,
                    tool=step.tool,
                    code=failure.code,
                    candidates=candidates_of(failure),
                    refusal=failure,
                    completed=self._completed_so_far(),
                    evidence=self._evidence_so_far(),
                )
            )
        binding = self.evidence_bindings.get(step.id)
        if disposition is Disposition.REDISCOVER and binding is not None:
            return Stopped(
                RediscoveryNeeded(
                    revision=self.revision,
                    run_id=self.run_id,
                    step_id=step.id,
                    tool=step.tool,
                    requirement_id=binding.requirement_id,
                    spec_id=binding.spec_id,
                    refusal=failure,
                    completed=self._completed_so_far(),
                    evidence=self._evidence_so_far(),
                )
            )
        # A rediscovery on a step bound to no evidence would name nothing to rediscover.
        return self._step_refused(step.id, step.tool, result, failure)

    def _step_refused(
        self, step_id: str, tool: ToolId, result: ToolCallResult, failure: ToolFailure
    ) -> Stopped:
        """The plain stop for a call `tool` refused. The detail reaches the planner's replan prompt
        and a refusal's text ends in its JSON envelope, so the detail takes the structured
        `message`.
        """
        reason = result.text if failure.code == ExecutorCode.MALFORMED_REFUSAL else failure.message
        return self._refused(
            RefusalKind.STEP_REFUSED,
            f"{tool.name!r} refused: {reason or failure.code}",
            step_id=step_id,
            payload=failure,
        )

    def _frame(
        self, step: WorkflowStep, result: ToolCallResult
    ) -> tuple[FrameRef, FrameRef | None]:
        capability = self.capabilities.get(step.tool)
        output = (
            next((o for o in capability.outputs if o.artifact is ArtifactKind.FRAME_REF), None)
            if capability
            else None
        )
        if output is None:
            raise self._refused(
                RefusalKind.STEP_RESULT_UNUSABLE,
                f"no capability says how {step.tool.name!r} yields a frame",
                step_id=step.id,
            )
        try:
            frame = extract_frame_ref(output.extract, result.structured_content)
            if output.extract is not Extract.FRAME_REF_FROM_MANIFEST:
                return frame, None
            manifest_ref = read_retrieval(result.structured_content or {}).version_ref
        except ArtifactError as exc:
            raise self._refused(
                RefusalKind.STEP_RESULT_UNUSABLE, str(exc), step_id=step.id
            ) from exc
        return frame, manifest_ref if manifest_ref != frame else None

    async def _check_evidence(self, step: WorkflowStep, result: ToolCallResult) -> EvidenceRecord:
        requirement_id = self.evidence_bindings[step.id].requirement_id
        requirement = self.retrieved.get(requirement_id) or self.requirements[requirement_id]
        # An evidence binding only names a retrieval, which only ever carries out a dataset
        # requirement.
        assert isinstance(requirement, DatasetRequirement)
        try:
            retrieved = read_retrieval(result.structured_content or {})
            series_stats = await self.fetch_series_stats(retrieved)
            evidence = evidence_from_retrieved(retrieved, series_stats=series_stats)
        except StatisticsUnreachableError as exc:
            raise self._refused(RefusalKind.TRANSPORT_FAILED, str(exc), step_id=step.id) from exc
        except (ArtifactError, ValueError, StatisticsUnusableError) as exc:
            raise self._refused(
                RefusalKind.STEP_RESULT_UNUSABLE, str(exc), step_id=step.id
            ) from exc
        approved = self.approved_source[step.id]
        findings = check_evidence(
            requirement,
            evidence,
            approved=approved,
            breakdown=asked_breakdown(step.args),
        )
        failed = errors(findings)
        if failed:
            raise self._refused(
                RefusalKind.REQUIREMENT_UNMET,
                f"requirement {requirement.id!r} is not met by what {step.tool.name!r} returned",
                step_id=step.id,
                requirement_id=requirement.id,
                issues=tuple(findings),
                spec_id=self.evidence_bindings[step.id].spec_id,
            )
        if cells := unlabelled_series_cells(findings, limit=LABELLED_REFS):
            findings = with_series_labels(
                findings, await _series_labels(self.label_refs, retrieved, cells)
            )
        self.left_out[step.id] = {
            (entity.role, entity.ref): issue
            for entity, issue in left_out_entities(requirement, evidence, approved).items()
        }
        return EvidenceRecord(
            requirement_id=requirement.id,
            step_id=step.id,
            frame_ref=self.frames[step.id],
            spec_id=evidence.spec_id,
            stat_vars=evidence.stat_vars,
            window=evidence.window,
            gaps=tuple(f for f in findings if f.severity is not Severity.INFO),
            citation=retrieved.citation_text,
        )

    def _refused(
        self,
        kind: RefusalKind,
        detail: str,
        *,
        step_id: str | None = None,
        requirement_id: str | None = None,
        spec_id: str | None = None,
        payload: ToolFailure | None = None,
        issues: tuple[EvidenceIssue, ...] = (),
        retryable: bool = True,
    ) -> Stopped:
        return Stopped(
            Refused(
                revision=self.revision,
                run_id=self.run_id,
                refusal=kind,
                detail=detail,
                retryable=retryable,
                step_id=step_id,
                requirement_id=requirement_id,
                spec_id=spec_id,
                payload=payload,
                issues=issues,
                completed=self._completed_so_far(),
                evidence=self._evidence_so_far(),
            )
        )
