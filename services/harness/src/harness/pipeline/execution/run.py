"""Run an authorised workflow, step by step, and check what comes back.

`Run` is the step loop of an admitted run (`harness.pipeline.execution.entry`
admits the run to the ledger, `harness.pipeline.execution.ledger`, and publishes
each derived terminal frame afterwards, `harness.pipeline.execution.completion`).
`Run.execute` runs the plan's compiled `Workflow` as the dependency graph
its own bindings state, not as a plain list: every step with no unmet frame
binding runs in one wave, and each further wave holds only the steps whose
bindings all name a step an earlier wave already ran. A wave's steps run
concurrently, bounded by `max_concurrent_steps` (`Run`'s semaphore, held
for a step's own run including its retries), and the wave runs every one of
its steps to completion before a stop native to any of them ends the run,
so what a stop's outcome reports as `completed` names every step that
finished by then, in the plan's own step order rather than the order they
happened to finish in. A stop's own `also_stopped` names the wave's other
stops, wave order, so a wave that surfaces two stale sources lets one
replan fix both. Before the first call it re-reads
the tool surface and refuses to run if any step's tool has changed since the plan was
compiled -- its argument schema, its output schema, or its declared version.
For each step it resolves the bindings from the frames earlier steps
produced, validates the full arguments against the tool's live schema,
calls the tool, and reads the frame reference the step was compiled to
produce. A retrieval that is a requirement's evidence is then checked
against the source the plan was approved with -- the one the step's
`EvidenceBinding` names, never one looked up by whatever `spec_id` the tool
happened to return -- through the same `check_evidence` the compiler ran
before approval, this time on the version result the tool returned.

Transient failures are retried, with the delay a refusal names (capped) or a
doubling backoff, spread by jitter (`harness.pipeline.execution.classify.jittered_retry_delay`)
so calls refused together retry apart. A `ToolSurfaceUnavailableError` -- the call never reached
the server, or its answer never came back -- is retried up to
`MAX_ATTEMPTS_PER_STEP`. The first such failure is final when its raise site
marked it not `retryable`, or when the step's tool capability sets
`retry_on_transport_failure=False`: `get_data`'s mint is not safely retryable, so a transport failure on
it is never retried, however early in the attempt count it happens. This is
a per-tool boolean read live from the capability table at run time. It
carries no attempt count or backoff of its own, and it is never hashed into
a plan's revision.
Nothing else is retried: a refusal that carries a choice
goes back to the planner as `MethodChoiceNeeded`; one only a fresh discovery
can fix -- the source's upstream version changed, or its approved `spec_id`
is no longer held -- comes back as `RediscoveryNeeded` naming the requirement
and source off the step's `EvidenceBinding`, since a bare retry reproduces it
identically and only a new discovery, under a new plan revision, can change
what gets retrieved. The same refusal on a step bound to no evidence has
nothing to rediscover: one a second call can get past
(`harness.pipeline.execution.classify.repost_recovers`, `upstream_version_changed`) is
called again once, at once, within `MAX_ATTEMPTS_PER_STEP`, and otherwise,
or when the second call refuses too, it stops the run as `Refused` with the
refusal's message, as does any other refusal. `harness.pipeline.execution.classify` places
every server code. The executor never corrects a call, because a corrected
call is a different plan.

A step whose tool capability pins `call_timeout_s` (every workflow tool's
does) runs under one absolute budget, `step_budget_s`, covering
every attempt and every retry delay at their own worst case, so it never cuts
an attempt the retry policy would have made, plus `EVIDENCE_ALLOWANCE_S` on
an evidence-bearing step. Each call runs inside it, so its timeout is clipped
to what remains. The evidence check reads the retrieval's per-series
statistics (`FetchSeriesStats`, `default_fetch_series_stats`) within what is
left of the step budget once the check starts, capped at
`EVIDENCE_ALLOWANCE_S`. A read that fails in transit stops the step
`TRANSPORT_FAILED`, the same refusal a step that runs past its own budget gets,
and statistics the run cannot read or trust stop it `STEP_RESULT_UNUSABLE`;
neither is a fact of the data, so neither is reported as an unmet requirement. A tool with no
pinned timeout runs at the surface's default per call and has no statistics
fetch, so each of its attempts is already bounded and no step budget applies.

The compiler names role columns in the approved source's vocabulary (a flow
axis such as `origin`), while a retrieved frame names them by the dataset's
declared properties (`financingProvider`) and may carry more of them
(`stat_var_*` columns). `get_data`'s result reports the frame's `role_keys`
and each version dimension's flow axis, and the executor binds the plan's
columns to the frame's (`harness.pipeline.surface.frame_columns`): before each step downstream
of a retrieval runs, its column-naming arguments are spelled the way the frame
spells them, and a role the frame carries no column for refuses
`COLUMN_UNBOUND` before the call. A retrieval whose result carries no
`role_keys` leaves the plan's own spelling in place.

The StatVars a frame holds are the minted frame's too: a family retrieval
holds one per member the source has data for, or one when it asks for the
family summed. `get_data` and every analysis verb declare their frame's
`stat_var_count`; a summed retrieval must declare one, and the count any
other step may declare is bounded by the count of the frame it reads
(`harness.pipeline.surface.frame_columns.bound_stat_var_count`).

A step whose plan states a period against the newest data is rolling
(`harness.pipeline.compilation.rolling.is_rolling`): its literal years are the ones the plan read
from Search, and its call states them relative to the latest year instead
(`harness.pipeline.compilation.rolling.relative_arguments`). The call counts that year over the
data it reads, and its answer names it. The rolling steps that some step reads
together form a group (`harness.pipeline.compilation.rolling.anchor_groups`), and a group
stands on one newest period: the earliest year its leads, the steps of it that
read no other step of it, counted from. The leads run in one wave
(`dependency_waves`). A group whose rows end in a paired step, such as a share or a
join, takes the year that step counts from when both its sides are computed with it as
one calculation (`_paired_year`), since the newest year of each side can be one for
which nothing pairs. A pair with no row in common stops as
`ExecutorCode.ROLLING_PAIR_UNMATCHED`, naming the newest year of each side. A step whose call counted from another year is called again
with the group's years by name (`harness.pipeline.compilation.rolling.named_arguments`),
so the figures of one group are of the same years. The outcome carries each
group's year in `anchors`.

A group's rolling literals, less their offsets, state the newest period the
plan was checked against. The run reads the plan's years moved later. A
period before the stated one is refused
`ExecutorCode.ROLLING_ANCHOR_BEHIND_PLAN`, and none of the group's figures stands,
with a message asking the user to ask again, so the plan is made from the period
the data holds. `read_anchors` takes the same path before a plan is
approved, so translation states the plan's rolling years from the period its
run will count from. It runs the steps up to each group's leads, with no ledger
and no check against the stated period.

A rolled start before the first year its dataset holds is refused
`ExecutorCode.ROLLING_WINDOW_OUTSIDE_DATASET` once the year is known, with the first
year read off the retrieval's own evidence.

A keyed `quotient_of` or `share_of` leaves out each numerator key it finds
nothing to divide by, and a `join` each entity of either side that matches
in no period. The result declares how many (`dropped_key_count`, and
`right_dropped_key_count` for a join's right side). The step's `StepRecord`
carries both counts, so an answer resting on the step can say its
population lost members.

Three checks run on what a step's own result declares, in `structured_content`
rather than the digest prose, which the executor never reads for anything
load-bearing:

- `_run_step` compares a successful analysis-mcp result's own `role_keys` and
  `stat_var_count` against the shape the step must produce, refusing
  `SHAPE_MISMATCH` on a difference. The role keys are the compiler's
  `expected_role_keys` spelled the way the frame read spells them, except for
  a filter, which must declare every role column of its input
  (`bound_role_keys`). A `/v2` result may hold further columns that it says tell
  none of its rows apart (`holds_the_keys`). A non-empty result declares at least one StatVar and
  at most the verb's bound (`bound_stat_var_count`): one for `growth`, `rank`,
  `share_of` and an `aggregate` that does not group by `stat_var`, two for a
  `join`, and the count its input declared for a `filter`, a `compare` and an
  `aggregate` grouping by `stat_var`. A retrieval's role keys and StatVar
  count are the frame's, so only a retrieval asked to sum its family is
  checked there: it must declare one StatVar, and one that declares more
  stops with an `ExecutorCode.FAMILY_NOT_SUMMED` payload, which ends the turn.
- `declared_shape` refuses `STEP_RESULT_UNUSABLE` when a result's declared
  `role_keys` are not valid role columns, so every role key a later step
  binds to has passed `normalize_role_keys`.
- `_answer_refusal` refuses `EMPTY_ANSWER` when a terminal step's own
  capability says an empty result is not an answer (`empty_is_an_answer`,
  `True` on `filter` alone) and the call declared zero rows, and refuses
  `STEP_RESULT_UNUSABLE` when the tool declares an output schema but the
  call carried no row count -- the schema promises the field, so its absence
  is a broken contract, not an unknown. A run that stops carries the
  finished terminal frames this check lets stand as its `answers`.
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

from common.apis.derive import DATASET_MOVED
from common.materialisation.frame_ref import FrameRef
from common.reading.breakdown_labels import Cell
from common.service.call_limit import CallDeadline
from data_mcp.frames.stat_var_list import without_long_stat_var_list
from dfo_frame_grammar import shift_period
from pydantic import JsonValue

from harness.pipeline.compilation.rolling import (
    AnchorGroup,
    RollingBound,
    anchor_groups,
    is_rolling,
    named_arguments,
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
from harness.pipeline.surface.capabilities import LATEST_YEAR, Extract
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

# What the user reads when a retrieval asked to sum its family of StatVars
# returns them unsummed (`Run._check_summed_retrieval`): why there is no
# total, and what to ask instead.
_FAMILY_NOT_SUMMED_MESSAGE = (
    "The data service returned this measure's component series side by side and did "
    "not add them up, so there is no total to report."
)
_FAMILY_NOT_SUMMED_REMEDY = (
    "Ask for the component series separately, or ask for the total again later."
)

# The codes a paired step is refused under when no row of one side has a match, or its sides
# share no year to count from.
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
# The one workflow tool that reports its own wait (`data_mcp.get_data`).
_GET_DATA = ToolId(server="data-mcp", name="get_data")

# How long a call to a tool that reports no progress of its own runs before its step
# says it is still computing, and how long between two such reports.
STILL_COMPUTING_EVERY_S = 5.0

# The comparisons under which a rolled period threshold is where a filter's
# rows start, and how far past the threshold the first year kept is.
_YEARS_PAST_THRESHOLD = {"gte": 0, "eq": 0, "gt": 1}
_WINDOW_START = "window_start"


def _first_year_kept(bound: RollingBound) -> int | None:
    """The first year a rolled `bound` keeps, or `None` when it sets no start."""
    if bound.op is None:
        return int(bound.period) if bound.bound == _WINDOW_START else None
    past = _YEARS_PAST_THRESHOLD.get(bound.op)
    return None if past is None else int(bound.period) + past


async def _series_labels(
    label_refs: LabelRefs, retrieved: Retrieved, cells: Sequence[Cell]
) -> Mapping[Cell, str]:
    """The names `label_refs` gives `cells` of `retrieved`, or none where it fails or outruns its deadline.

    A name labels a series in an answer's notes and nothing else, so the
    step goes on without it, and its series are counted. The deadline is
    what remains of the step's budget (`current_step_deadline`), less
    `EVIDENCE_DEADLINE_MARGIN_S`, capped at `LABEL_ALLOWANCE_S`, so the
    lookup gives up before the step's own budget does.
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
    """Report every `STILL_COMPUTING_EVERY_S` of the block that its call, of the
    zero-based `attempt`, is still computing, with the seconds it has taken. Reports
    nothing with no `on_progress`, as for `get_data`, which reports its own wait."""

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


# How a step's own run ended within its wave (`Run._attempt`): what it produced, its stop,
# or an exception that escaped it.
type _Outcome = tuple[StepRecord, EvidenceRecord | None] | Stopped | BaseException


def _escaped(outcome: _Outcome | None) -> bool:
    """Whether `outcome` is an exception that escaped its step."""
    return isinstance(outcome, BaseException) and not isinstance(outcome, Stopped)


class Run:
    """One run's working state.

    A read made before any run is admitted (`read_anchors`) has no `run_id`
    and no `ledger`, and records nothing.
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
        # Each step's ending so far, by step id (`_end`).
        self.endings: dict[str, StepEnding] = {}
        # The monotonic start of each step's call that has not returned, by
        # step id. A call its budget cuts off leaves its entry (`_call`).
        self.calling: dict[str, float] = {}
        # Each step's last call of its own tool that returned or failed on
        # the transport, by step id (`_call`).
        self.last_calls: dict[str, CallEnd] = {}
        # Bounds how many steps of one wave may have their tool call in
        # flight at once, acquired in `_attempt` around `_run_step`; a wave
        # wider than the bound queues at the point of call rather than
        # opening every call in the wave at once.
        self.concurrency = asyncio.Semaphore(runtime.max_concurrent_steps)
        self.revision = submission.revision
        self.capabilities = {c.tool: c for c in runtime.capabilities}
        # What decides whether each terminal step's frame stands as an answer
        # (`_answer_refusal`), as `harness.pipeline.execution.outcomes.step_endings` reads it back.
        self.answer_checks = answer_checks(workflow, runtime.capabilities)
        self.requirements = {r.id: r for r in submission.requirements}
        self.sources = {s.spec_id: s for s in workflow.sources}
        self.evidence_bindings: dict[str, EvidenceBinding] = {
            b.step_id: b for b in workflow.evidence_bindings
        }
        # The source each evidence-bearing step is checked against: the one
        # the step was compiled from (`Workflow.source_of`), so two
        # retrievals of one `spec_id` each keep their own requirement's
        # reading of it. The `spec_id` the tool answers with
        # (`evidence.spec_id`) plays no part in the lookup. A whole's is viewed with
        # its part's name facts, as compile read it (`sources_named_by_parts`).
        # One binding per requirement, as compile enforces.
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
        # Each retrieval's evidence is held to its requirement as the compiler read it
        # on the approved source: a whole (`DatasetRequirement.whole_of`) covering what
        # its part covers (`harness.pipeline.compilation.state.wholes_on_their_sources`). Every
        # whole a retrieval reads has its approved source, so none is read without one.
        self.retrieved: dict[str, DatasetRequirement] = wholes_on_their_sources(
            self.requirements,
            {b.requirement_id: self.approved_source[b.step_id] for b in workflow.evidence_bindings},
            summed=(),
        )
        self.steps_by_id: dict[str, WorkflowStep] = {s.id: s for s in workflow.steps}
        # The entities each retrieval left out, by the role and ref its
        # approved source resolved them to, with their findings
        # (`_check_left_out_narrowings`).
        self.left_out: dict[str, dict[tuple[str, str], EvidenceIssue]] = {}
        self.frames: dict[str, FrameRef] = {}
        self.row_counts: dict[str, int | None] = {}
        self.stat_var_counts: dict[str, int | None] = {}
        self.dropped_key_counts: dict[str, tuple[int, int]] = {}
        self.ranked_before_limit: dict[str, int | None] = {}
        # Per step that produced a frame: the role keys its result declared,
        # and the columns of the retrieval it rests on, which the plan's role
        # columns bind to (`harness.pipeline.surface.frame_columns`). `None` where the result
        # declared none.
        self.role_keys: dict[str, tuple[str, ...] | None] = {}
        self.columns: dict[str, FrameColumns | None] = {}
        # Per-step slots, keyed by step id rather than appended to as steps
        # finish: a wave's steps finish in whatever order the event loop
        # schedules them, and `_completed_so_far`/`_evidence_so_far` read
        # these back out in the plan's own step order regardless.
        self.records: dict[str, StepRecord] = {}
        self.evidence_by_step: dict[str, EvidenceRecord] = {}
        # The groups of rolling steps that each stand on one newest period,
        # none when no step rolls; the year each rolling step's last call counted
        # from, by step id; and each group's period, by the group's steps, once
        # its leads have run (`_on_one_year`).
        self.anchor_groups = anchor_groups(workflow)
        self.years: dict[str, str] = {}
        self.anchors: dict[tuple[str, ...], AnchorResult] = {}
        # The input each retrieval read and the `get_data` result it was
        # read from, its long StatVar list left out, by step id, and whether
        # the run has sealed them (`_seal`).
        self.inputs: dict[str, ManifestEntry] = {}
        self.retrievals: dict[str, JsonValue] = {}
        self.sealed = False

    async def execute(self) -> Accepted:
        schemas = await self._surface_as_compiled()
        for wave in dependency_waves(self.workflow):
            # Every retrieval reads no frame, so it runs in the first wave;
            # the first wave holding a derived step seals what they read.
            if not self.sealed and not all(self._retrieves(s) for s in wave):
                await self._seal()
                self._check_left_out_narrowings()
            await self._run_wave(wave, schemas)
        answers, refused = self._answers(self.workflow.terminal_steps)
        if refused is not None:
            raise Stopped(self._restamped(refused.outcome))
        if not self.sealed:
            await self._seal()
        return Accepted(
            revision=self.revision,
            run_id=self.run_id,
            evidence=self._evidence_so_far(),
            steps=self._completed_so_far(),
            results=answers,
            anchors=self._anchors_so_far(),
        )

    async def read_anchors(self, *, held: Mapping[str, HeldAnchor]) -> tuple[AnchorRead, ...]:
        """Run the steps each anchor group's year rests on, and read the year.

        The run's own steps for the part of it a group's newest period rests
        on (`_read_for`): the retrievals, sealed, then the steps from them to the
        group's leads, whose answers state the year. No check of the period
        against the plan's is made (`_behind_plan`), which the caller makes. A step
        that stops stops only the groups resting on it, which read as that
        stop, the first in step order. With no retrieval stopped, a step
        reading only entities they left out stops the whole read before any
        derived step runs, as it stops the run (`_check_left_out_narrowings`).
        A group whose leads found no rows states no year and is left out: its run
        answers that no row matched. So is one whose derived step dfo-apis is still
        computing, or did not answer: its run waits for it again.

        A group `held` names by its key (`_group_key`) reads as the held
        result instead, renamed to the group's steps, and the entities its
        retrievals left out are taken from it; a step runs only for a
        group `held` does not name. A held group resting on a retrieval that
        ran for another group and stopped reads as that stop. The surface is
        listed and checked (`_surface_as_compiled`) only when some group is
        read.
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
        stops: dict[str, MethodChoiceNeeded | Refused | RediscoveryNeeded] = {}

        async def run_due(wave: Sequence[WorkflowStep]) -> None:
            due = tuple(
                step
                for step in wave
                if step.id in needed and self._steps_under(step.id).isdisjoint(stops)
            )
            try:
                await self._run_wave(due, schemas, on_one_year=False)
            except Stopped as stopped:
                for outcome in (stopped.outcome, *stopped.siblings):
                    if outcome.step_id is None:
                        raise
                    stops.setdefault(outcome.step_id, outcome)

        waves = dependency_waves(self.workflow)
        await run_due([step for wave in waves for step in wave if self._retrieves(step)])
        await self._seal()
        # The run meets a retrieval's stop before this check, which it makes
        # once its retrievals return (`execute`).
        if not stops:
            self._check_left_out_narrowings()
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
            elif any(lead in self.years for lead in group.leads):
                try:
                    result = self._anchor_result(group, await self._group_year(group))
                except Stopped as stopped:
                    if stop_cause(stopped.outcome) is not StopCause.TRANSIENT:
                        read.append(AnchorRead(group.steps, planned, stopped.outcome))
                    continue
                kept = HeldAnchor(
                    key=keys[group.steps], result=result, left_out=self._left_out_of(group)
                )
                read.append(AnchorRead(group.steps, planned, result, kept))
        return tuple(read)

    def _read_for(self, group: AnchorGroup) -> tuple[WorkflowStep, ...]:
        """The steps to run before `group`'s year is read, in step order: its leads, the
        steps under them, and every retrieval under its paired ends."""
        under = {*group.roots, *group.leads}.union(*map(self._steps_under, group.leads))
        under |= {
            step_id
            for end in group.ends
            for step_id in self._steps_under(end)
            if self._retrieves(self.steps_by_id[step_id])
        }
        return tuple(step for step in self.workflow.steps if step.id in under)

    def _steps_under(self, step_id: str) -> set[str]:
        """The steps `step_id` reads, directly or through others."""
        reads = {
            step.id: [binding.from_step for binding in step.bindings.values()]
            for step in self.workflow.steps
        }
        return reached(step_id, reads) - {step_id}

    def _group_key(self, group: AnchorGroup) -> str:
        """What `group`'s read rests on, hashed: its population, and the tool, arguments
        and bindings of each step it runs (`_read_for`) and of its paired ends and the
        steps under them (`_calculation`), with each retrieval's approved
        source and requirement. A binding names its step by position and a rolling step's
        years count as their offsets, so a group compiled again from the same plan, or
        restated from another year, keeps its key."""
        under = {step.id for step in self._read_for(group)}.union(
            group.ends, *map(self._steps_under, group.ends)
        )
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
            {"population": list(group.population), "steps": run}, sort_keys=True
        )
        return hashlib.sha256(stated_whole.encode()).hexdigest()

    def _left_out_of(self, group: AnchorGroup) -> tuple[tuple[LeftOutEntity, ...], ...]:
        """The entities each retrieval of `group` left out, in the group's order."""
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
        on_one_year: bool = True,
    ) -> None:
        """Run every step of `wave` to completion, put its rolling steps on their groups'
        years unless `on_one_year` is off (`_on_one_year`), then raise the first stop
        among them."""
        # Each step runs as its own task. `asyncio.gather` copies the
        # calling context per task, so `current_step_id`, set inside
        # `_run_step`, stays with its step among concurrent siblings.
        # `return_exceptions=True` lets every step in the wave run to
        # completion when one of them raises something `_attempt` did not
        # catch. Such an exception is a defect, since `_attempt` returns
        # `Stopped` and never raises it, and ending the wave at once would
        # abandon that wave's other in-flight steps unawaited. A step
        # that ends with `CancelledError` is captured the same way and
        # raised below: when this task was cancelled the cancellation
        # also reaches the `gather` itself, and when it was not, the step
        # leaked one, which `_drive` records as a defect.
        outcomes: dict[str, _Outcome | None] = dict(
            zip(
                (step.id for step in wave),
                await asyncio.gather(
                    *(self._attempt(step, schemas[step.tool.name]) for step in wave),
                    return_exceptions=True,
                ),
                strict=True,
            )
        )
        if on_one_year and not any(map(_escaped, outcomes.values())):
            await self._on_one_year(outcomes, schemas)
        for step in wave:
            if is_rolling(step) and isinstance(outcome := outcomes[step.id], tuple):
                self._end_returned(step.id, outcome[0])
        stopped: Stopped | None = None
        other_stops: list[MethodChoiceNeeded | Refused | RediscoveryNeeded] = []
        for outcome in outcomes.values():
            # A step of a group stopped under another of its steps.
            if outcome is None:
                continue
            # `_attempt` returns `Stopped`, an `Exception` subclass, and
            # never raises it, so it is read off first, before the general
            # `BaseException` check below that re-raises anything else.
            if isinstance(outcome, Stopped):
                if stopped is None:
                    stopped = outcome
                else:
                    other_stops.append(outcome.outcome)
                continue
            if isinstance(outcome, BaseException):
                # The first such exception in the wave's own step order,
                # since `outcomes` keeps the wave's order
                # regardless of which task finished first.
                raise outcome
            record, evidence = outcome
            self.records[record.step_id] = record
            if evidence is not None:
                self.evidence_by_step[record.step_id] = evidence
        if stopped is not None:
            # The wave has already run every one of its steps to
            # completion, so `_completed_so_far` names every step that
            # finished in this wave and in every wave before it,
            # `_evidence_so_far` the evidence they recorded, and
            # `_answers` the finished terminal steps that stand as
            # answers. Re-stamp the outcome, and every sibling stop,
            # with those rather than whatever each saw at the moment it
            # stopped.
            raise Stopped(
                self._restamped(stopped.outcome),
                siblings=tuple(self._restamped(sibling) for sibling in other_stops),
            )

    async def _on_one_year(
        self, outcomes: dict[str, _Outcome | None], schemas: Mapping[str, ToolSchema]
    ) -> None:
        """Put the rolling steps a wave finished on their groups' years, in `outcomes`.

        A group's leads run in one wave (`dependency_waves`), and their group's year is
        read then (`_group_year`, `self.anchors`). A group with none, whose sides have no
        row in common, or one behind the plan, is stopped under
        its first step (`_behind_plan`), its other steps with no outcome of their own
        (`None`), and a step whose rolled start is before its data is stopped
        (`_rolled_start_refusal`). Any other whose call counted from another year is
        called again with the group's years by name, once. A step that reads rows a
        lead cut can count from an earlier year, and its group's year stands.
        """
        again: list[tuple[WorkflowStep, str]] = []
        for group in self.anchor_groups:
            finished = [
                step_id
                for step_id in group.steps
                if step_id in self.years and isinstance(outcomes.get(step_id), tuple)
            ]
            if not finished:
                continue
            anchor = self.anchors.get(group.steps)
            if anchor is None:
                try:
                    anchor = self._anchor_result(group, await self._group_year(group))
                    self.anchors[group.steps] = anchor
                    stop = self._behind_plan(group, finished[0], anchor)
                except Stopped as stopped:
                    stop = stopped
                if stop is not None:
                    outcomes |= dict.fromkeys(finished)
                    outcomes[finished[0]] = stop
                    for step_id in finished:
                        self._end(self._stopped_ending(step_id, stop.outcome))
                    continue
                assert anchor is not None
            for step_id in finished:
                step = self.steps_by_id[step_id]
                refusal = self._rolled_start_refusal(step, group, anchor.period)
                if refusal is not None:
                    outcomes[step_id] = refusal
                    self._end(self._stopped_ending(step_id, refusal.outcome))
                elif self.years[step_id] != anchor.period:
                    again.append((step, anchor.period))
        named = await asyncio.gather(
            *(
                self._attempt(step, schemas[step.tool.name], period=period)
                for step, period in again
            ),
            return_exceptions=True,
        )
        outcomes |= {step.id: outcome for (step, _), outcome in zip(again, named, strict=True)}

    async def _record(self, change: RunChange, *, step_id: str | None = None) -> None:
        """Record `change` to the run, refusing the run when the ledger says
        the authorisation no longer covers it. A read with no run records
        nothing."""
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
        """Whether `step`'s tool retrieves a root input, read off a version result."""
        capability = self.capabilities.get(step.tool)
        return capability is not None and any(
            output.extract is Extract.FRAME_REF_FROM_MANIFEST for output in capability.outputs
        )

    async def _seal(self) -> None:
        """Seal the inputs the retrievals read, before any derived step runs."""
        await self._record(
            Seal(tuple(self.inputs.values()), retrievals=tuple(self.retrievals.values()))
        )
        self.sealed = True

    async def _attempt(
        self, step: WorkflowStep, schema: ToolSchema, *, period: str | None = None
    ) -> tuple[StepRecord, EvidenceRecord | None] | Stopped:
        """Run one step, returning its own `Stopped` rather than raising it.

        Lets `execute` gather a whole wave to completion before any one
        step's stop ends the run, so a wave's successes are recorded even
        when a sibling in the same wave refuses. Holds `self.concurrency`
        for the step's own run. Ends the step (`_end`): refused or cut off by
        its stop, refused by the answer check for a terminal step whose frame
        does not stand (`_answer_refusal`), which the run raises only once its
        last wave is over (`_answers`), and finished otherwise. A rolling step that
        returned is ended by `_run_wave`, since it can still be called again on
        `period`, its group's year (`_on_one_year`).
        """
        async with self.concurrency:
            try:
                finished = await self._run_step(step, schema, period=period)
            except Stopped as stopped:
                self._end(self._stopped_ending(step.id, stopped.outcome))
                return stopped
            except LedgerUnavailableError:
                # The run raises with no outcome, so a step its tool refused
                # before the ledger failed ends on that refusal here.
                last = self.last_calls.get(step.id)
                if last is not None and last.refused:
                    self._end(self._refused_call_ending(step.id, last))
                raise
        if not is_rolling(step):
            self._end_returned(step.id, finished[0])
        return finished

    def _end_returned(self, step_id: str, record: StepRecord) -> None:
        """End step `step_id`, whose call returned `record`: refused where its frame
        does not stand as the answer it is for, else finished."""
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
        """End each step a stop of `stopped`, its outcome and each sibling,
        names and that has no ending yet: a stop raised outside the step's own
        run (`_attempt`), before the step ran, as `_surface_as_compiled`
        and `_check_left_out_narrowings` raise. A step the
        run already ended keeps its ending, as a terminal step the answer
        check refused (`_answers`) does."""
        for outcome in (stopped.outcome, *stopped.siblings):
            step_id = outcome.step_id
            if step_id is not None and step_id not in self.endings:
                self._end(self._stopped_ending(step_id, outcome))

    def _end(self, ending: StepEnding) -> None:
        """Record `ending` as its step's, and hand it to `on_step_ended`."""
        self.endings[ending.step_id] = ending
        if self.on_step_ended is not None:
            self.on_step_ended(ending)

    def _finished_ending(self, step_id: str) -> StepEnding:
        """Step `step_id`'s ending once its call answered and its result stood."""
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

    def _stopped_ending(
        self, step_id: str, stop: MethodChoiceNeeded | Refused | RediscoveryNeeded
    ) -> StepEnding:
        """Step `step_id`'s ending on `stop`, read off its own calls.

        A call the budget cut before it returned is `cut_off`, timed from
        its start to now, and told by the stop. A step whose last call the
        tool refused, or the transport failed, is told by that call: the stop
        is that refusal, or the budget running out in the delay before the
        next attempt. A stop the ledger raised as the next attempt was
        recorded drops that call (`_call`). Any other step is told by the
        stop (`stop_terms`): its last call answered and a check on it, or on
        the run, refused it, or it made no call, and then the ending has no
        duration. So is any step whose stop states an internal error of the
        run's own, whatever its call returned.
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
        """Step `step_id`'s ending told by `last`, its call the tool refused
        or the transport failed."""
        return StepEnding(
            step_id,
            "refused",
            duration_ms=last.duration_ms,
            called=last.called,
            result=last.result,
            terms=last.terms,
        )

    def _completed_so_far(self) -> tuple[StepRecord, ...]:
        """Every step that has finished, in the plan's own step order.

        Read off `self.records` by walking `workflow.steps` rather than by
        when each step finished, so this reads the same whether the step
        that filled a slot ran alone or alongside others in its wave.
        """
        return tuple(
            self.records[step.id] for step in self.workflow.steps if step.id in self.records
        )

    def _evidence_so_far(self) -> tuple[EvidenceRecord, ...]:
        """Every requirement met so far, in the plan's own step order."""
        return tuple(
            self.evidence_by_step[step.id]
            for step in self.workflow.steps
            if step.id in self.evidence_by_step
        )

    def _anchors_so_far(self) -> tuple[AnchorResult, ...]:
        """Each newest period found so far, in the order it was, groups over the same
        series on the same year as one."""
        held: dict[str, AnchorResult] = {}
        for anchor in self.anchors.values():
            series = json.dumps([anchor.period, *anchor.populations], sort_keys=True)
            if (same := held.get(series)) is None:
                held[series] = anchor
                continue
            roots = (*same.roots, *(root for root in anchor.roots if root not in same.roots))
            held[series] = same.model_copy(
                update={"steps": (*same.steps, *anchor.steps), "roots": roots}
            )
        return tuple(held.values())

    def _restamped(
        self, outcome: MethodChoiceNeeded | Refused | RediscoveryNeeded
    ) -> MethodChoiceNeeded | Refused | RediscoveryNeeded:
        """`outcome` carrying what the run finished: its steps, their evidence,
        the terminal frames that stand as answers (`_answers`) and the newest
        periods it resolved."""
        return outcome.model_copy(
            update={
                "completed": self._completed_so_far(),
                "evidence": self._evidence_so_far(),
                "anchors": self._anchors_so_far(),
                "answers": self._answers(
                    step_id for step_id in self.workflow.terminal_steps if step_id in self.records
                )[0],
            }
        )

    def _answers(self, step_ids: Iterable[str]) -> tuple[dict[str, FrameRef], Stopped | None]:
        """The frame of each of `step_ids` (terminal steps) that stands as an
        answer (`_answer_refusal`), by step id in the order given, and the
        first refusal when one does not stand.
        """
        answers: dict[str, FrameRef] = {}
        refused: Stopped | None = None
        for step_id in step_ids:
            refusal = self._answer_refusal(step_id, self.records.get(step_id))
            if refusal is None:
                answers[step_id] = self.frames[step_id]
            elif refused is None:
                refused = refusal
        return answers, refused

    def _answer_refusal(self, step_id: str, record: StepRecord | None) -> Stopped | None:
        """Why terminal step `step_id`'s frame does not stand as an answer: it
        produced none (no `record`), or its `record` fails its answer check
        (`harness.pipeline.execution.outcomes.answer_refusal`). `None` when the frame stands.
        """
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

    # -- before the first call ------------------------------------------------------

    async def _surface_as_compiled(self) -> dict[str, ToolSchema]:
        """Re-read the surface and refuse to run against tools that have changed.

        Each step's tool is compared with what the step was compiled against.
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
        """Refuse `SURFACE_CHANGED` unless `schema` is `tool` as it was pinned."""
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
        """The year rolling step `step`'s call counted from, as `result` states it, or
        `None` for a result with no rows, which can state none."""
        year = declared_latest_year(result.meta)
        if year is None and self.row_counts[step.id] != 0:
            raise self._refused(
                RefusalKind.STEP_RESULT_UNUSABLE,
                f"{step.tool.name!r} answered relative years with no latest year the run can read",
                step_id=step.id,
            )
        return year

    async def _group_year(self, group: AnchorGroup) -> str:
        """The newest year `group` stands on, once its leads have run: the earliest one
        its paired steps count from (`_paired_year`) and the leads under none of them do."""
        paired = [await self._paired_year(group, self.steps_by_id[end]) for end in group.ends]
        under = set[str]().union(*map(self._steps_under, group.ends))
        alone = [
            self.years[lead] for lead in group.leads if lead in self.years and lead not in under
        ]
        return min([*paired, *alone])

    async def _paired_year(self, group: AnchorGroup, end: WorkflowStep) -> str:
        """The year `end`, a paired step over `group`, counts from when it and the steps
        under it are computed as one calculation.

        Raises `Stopped`: `_pair_unmatched` for a calculation with no rows or refused
        under a code of `_NO_PAIR`, and any other refusal of the tool as `end`'s.
        """
        capability = self.capabilities.get(LATEST_YEAR)
        budget_s = (
            None
            if capability is None or capability.call_timeout_s is None
            else step_budget_s(capability.call_timeout_s, evidence=False)
        )
        token = current_step_id.set(end.id)
        try:
            async with asyncio.timeout(budget_s):
                result, _ = await self._call(
                    end.id, LATEST_YEAR, {"calls": self._calculation(group, end)}
                )
        except TimeoutError as exc:
            raise self._refused(
                RefusalKind.TRANSPORT_FAILED,
                f"{LATEST_YEAR.name!r} did not answer step {end.id!r} in {budget_s}s",
                step_id=end.id,
            ) from exc
        finally:
            current_step_id.reset(token)
        stated = result.structured_content or {}
        unmatched = (
            parse_tool_failure(stated).code in _NO_PAIR
            if result.is_error
            else stated.get("rows") == 0
        )
        if result.is_error and not unmatched:
            raise self._stopped_by_refusal(end, result)
        # The step itself has made no call yet.
        self.last_calls.pop(end.id, None)
        if unmatched:
            raise self._pair_unmatched(group, end)
        period = stated.get("period")
        if not isinstance(period, str):
            raise self._refused(
                RefusalKind.STEP_RESULT_UNUSABLE,
                f"{LATEST_YEAR.name!r} stated no year for step {end.id!r}",
                step_id=end.id,
            )
        return period

    def _calculation(self, group: AnchorGroup, end: WorkflowStep) -> list[JsonValue]:
        """`end` and the steps under it as `latest_year` takes them, the years of `group`
        relative to the latest one. A step that rests on no step of `group` and has run
        is named by its frame."""
        calls: list[JsonValue] = []
        named: dict[str, JsonValue] = {}
        columns = dict(self.columns)
        members = set(group.steps)
        under = {end.id, *self._steps_under(end.id)}
        for wave in dependency_waves(self.workflow):
            for step in wave:
                if step.id not in under:
                    continue
                frame = self.frames.get(step.id)
                rests = members & {step.id, *self._steps_under(step.id)}
                if frame is not None and not rests:
                    named[step.id] = frame.model_dump()
                    continue
                arguments = relative_arguments(step.args) if is_rolling(step) else dict(step.args)
                arguments |= {
                    parameter: named[binding.from_step]
                    for parameter, binding in step.bindings.items()
                }
                read = step.bindings.get(FRAME_PARAMETER)
                columns[step.id] = None if read is None else columns.get(read.from_step)
                named[step.id] = {"call": len(calls)}
                calls.append(
                    {
                        "tool": step.tool.name,
                        "arguments": self._spelled(step, arguments, columns=columns),
                    }
                )
        return calls

    def _pair_unmatched(self, group: AnchorGroup, end: WorkflowStep) -> Stopped:
        """`ExecutorCode.ROLLING_PAIR_UNMATCHED` for the paired step `end`, whose sides
        have no row in common for the year they count from. It names the newest year of
        each side `group` gives, the last one at least half of its series report."""
        sides: list[tuple[str, str | None]] = []
        for binding in end.bindings.values():
            under = {binding.from_step, *self._steps_under(binding.from_step)}
            leads = under.intersection(group.leads)
            if leads:
                measures = [self._measure_of(root) for root in group.roots if root in under]
                year = min((self.years[lead] for lead in leads if lead in self.years), default=None)
                sides.append((measures[0] if len(measures) == 1 else "", year))
        if not all(name for name, _ in sides) or len({name for name, _ in sides}) < len(sides):
            order = ("the first side", "the second side") if len(sides) > 1 else ("this data",)
            sides = [(name, year) for name, (_, year) in zip(order, sides, strict=False)]
        stated = " and ".join(f"{year or 'no year'} for {name}" for name, year in sides)
        return self._refused(
            RefusalKind.EMPTY_ANSWER,
            f"step {end.id!r} pairs no row of its two sides, whose newest year is {stated}",
            step_id=end.id,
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

    def _anchor_result(self, group: AnchorGroup, period: str) -> AnchorResult:
        """The newest period `group` stands on, with the series it reads spelled the way
        the retrieved frames spell them. A population they cannot spell is left out,
        which leaves its series out of the answer's notes and no figure."""
        roots: dict[str, list[FrameColumns | None]] = {}
        for root in group.roots:
            roots.setdefault(self.approved_source[root].spec_id, []).append(self.columns.get(root))
        try:
            populations = tuple(bound_populations(group.population, roots=roots))
        except UnboundColumnError as exc:
            logger.warning("executor: the series of a rolling period are not known: %s", exc)
            populations = ()
        return AnchorResult(
            period=period, steps=group.steps, roots=group.roots, populations=populations
        )

    def _behind_plan(
        self, group: AnchorGroup, step_id: str, anchor: AnchorResult
    ) -> Stopped | None:
        """`ExecutorCode.ROLLING_ANCHOR_BEHIND_PLAN` for a newest period before the plan's.

        The plan's newest period is the one its literals state
        (`planned_anchor`). Every rule the plan met holds of its years moved later, so a period
        on it or after it runs. An earlier one reads years no rule was checked
        against, which can leave a step no rows or the wrong years.

        The refusal's payload is worded for the user and classifies as a
        stop, since the same plan counts from the same period over the same data.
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
        """`ExecutorCode.ROLLING_WINDOW_OUTSIDE_DATASET` for a rolled start before the data.

        The start is the earliest year a rolled bound of `step` keeps, counted from
        `period` (`_first_year_kept`).
        A dataset's first year is the start of the window its retrieval's
        evidence recorded, which is read off the retrieved series. A retrieval
        whose evidence states no window is not compared.

        The refusal's payload is worded for the user and classifies as a
        stop, since the same plan counts to the same start over the same data.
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
        """What retrieval step `retrieval` measures, in its source's words, or its
        requirement's where the source has none."""
        requirement = self.requirements[self.evidence_bindings[retrieval].requirement_id]
        assert isinstance(requirement, DatasetRequirement)
        return self.approved_source[retrieval].measure_label or requirement.measure

    def _check_left_out_narrowings(self) -> None:
        """Refuse the run before its first derived step when a step narrows a
        frame to named entities only, every one of which a retrieval under
        that frame left out (`harness.pipeline.evidence.entities.left_out_entities`).

        Every figure such a step gives for the entity rests on the retrieval
        that lacks it. A side or filter over that retrieval's own rows keeps
        no row. A keyed `share_of` or `quotient_of` holds no key for the
        entity when the retrieval lacking it is the numerator or a keyed
        denominator, and divides it by a total without the entity's own
        amounts when that retrieval is a denominator read whole. So the step
        is refused whichever side of the frame the left-out retrieval sits
        on. It stops as
        `REQUIREMENT_UNMET` naming the first such step in plan order, its
        requirement the left-out entity's, carrying each left-out entity's
        `ENTITY_NO_SERIES` finding as an error. A narrowing is read off the
        step's compiled arguments (`harness.pipeline.surface.frame_columns.entity_narrowings`),
        whose columns are the approved source's, as the left-out entities'
        are.
        """
        refused: list[tuple[str, str, EvidenceIssue]] = []
        for step in self.workflow.steps:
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
                    refused.extend((step.id, retrieval, issue) for retrieval, issue in missing)
        if not refused:
            return
        step_id, retrieval, first = refused[0]
        spec_id = self.evidence_bindings[retrieval].spec_id
        raise self._refused(
            RefusalKind.REQUIREMENT_UNMET,
            "; ".join(
                f"step {narrowing_step!r} reads {issue.required!r} alone, which the retrieval "
                "holds no series for"
                for narrowing_step, _, issue in refused
            ),
            step_id=step_id,
            requirement_id=first.requirement_id,
            spec_id=spec_id,
            issues=tuple(
                issue.model_copy(
                    update={
                        "severity": Severity.ERROR,
                        "detail": f"the retrieval holds no series for {issue.required!r}, "
                        f"which step {narrowing_step!r} reads alone",
                    }
                )
                for narrowing_step, _, issue in refused
            ),
        )

    def _retrievals_under(self, step_id: str) -> frozenset[str]:
        """The retrieval steps `step_id` rests on, through its bindings."""
        if step_id in self.evidence_bindings:
            return frozenset({step_id})
        return frozenset().union(
            *(
                self._retrievals_under(binding.from_step)
                for binding in self.steps_by_id[step_id].bindings.values()
            )
        )

    def _moved_under(self, step: WorkflowStep) -> Iterator[AnalysisWarning]:
        """The warnings that the data of a step `step` reads changed during the run. They hold
        for `step`'s figures too, which rest on the later data."""
        for binding in step.bindings.values():
            if (record := self.records.get(binding.from_step)) is not None:
                yield from (each for each in record.warnings if each.code == DATASET_MOVED)

    # -- one step -----------------------------------------------------------------------

    async def _run_step(
        self, step: WorkflowStep, schema: ToolSchema, *, period: str | None
    ) -> tuple[StepRecord, EvidenceRecord | None]:
        """Call `step`'s tool and return what it produced.

        A rolling step's years are sent relative to the latest one, or counted
        from `period` when it is given, and `self.years[step.id]` is the year they
        were counted from.

        Writes `self.frames[step.id]`, `self.row_counts[step.id]`,
        `self.stat_var_counts[step.id]`, `self.dropped_key_counts[step.id]`,
        `self.ranked_before_limit[step.id]`, `self.role_keys[step.id]` and
        `self.columns[step.id]`. These dicts are keyed by step id, so a step
        running concurrently with its siblings can write them safely. It
        leaves filling `self.records` and `self.evidence_by_step`'s own slots
        for this step to the caller,
        which does so once every step in this one's wave has run.

        Everything after the arguments resolve runs inside the step's
        budget (`_budget_s`), and running past it is `TRANSPORT_FAILED`.
        `current_step_deadline` carries that same budget as a `CallDeadline`,
        set for this whole method's body -- not only for `_call`, the way
        `current_step_id` is -- so the reads `_check_evidence` makes
        (`_series_labels`) can take a deadline of their own from it.

        The step reports its start, once, just before its call (`_call` runs
        once per attempt), so a step whose arguments do not bind reports
        nothing.
        """
        arguments = self._arguments(step, schema, period=period)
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
                        if self.on_progress is not None:
                            deliver_progress(
                                partial(self.on_progress, step.id), ProgressReport(progress=0)
                            )
                        result, attempts = await self._call(step.id, step.tool, arguments)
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
                        self.retrievals[step.id] = without_long_stat_var_list(
                            result.structured_content or {}
                        )
                    self._learn_columns(step, result)
                    self._check_declared_shape(step, result, arguments, expected_role_keys)
                    if is_rolling(step):
                        year = period or self._year_counted_from(step, result)
                        if year is not None:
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
                    # Only an accepted result counts as the step's fetch. A
                    # step the budget or the evidence check stops tells the
                    # turn of no fetched spec, as `McpExecutor._get_data` does.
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
        """`step_budget_s` for `step`, or `None` when its tool pins no call timeout."""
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
        """Compare a result's own declared shape against the shape `step` must
        produce, refusing `SHAPE_MISMATCH` on a difference, and record the
        declared row count, role keys and StatVar count for the steps reading
        this one and the step's `StepRecord`, which `_answer_refusal` reads,
        with the keys the result declares it left out
        (`declared_dropped_key_counts`).

        `expected_role_keys` is `None` for a retrieval: the role keys and
        StatVar count its result declares are the frame's own, and stand as
        its shape, except that a retrieval asked to sum its family must
        declare one StatVar (`_check_summed_retrieval`). Any other step's
        declared StatVar count is checked against
        `bound_stat_var_count` for `arguments` and the count the step that
        produced its `FRAME_PARAMETER` input declared. With zero rows there
        is no stat_var to count, so only the role keys are compared. A result
        whose declared role keys are not valid role columns
        (`declared_shape`) refuses `STEP_RESULT_UNUSABLE`.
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
        """Refuse `SHAPE_MISMATCH` when a retrieval asked to sum its family declares several StatVars.

        A summed family's frame holds one StatVar, the family's own ref, or
        none when it is empty. A count above one means the sum did not
        happen, and every single-measure verb reading the frame would refuse
        it at run time. No count passes: `get_data` declares none when its
        fetch of the frame degraded, which says nothing about the sum, and a
        retrieval that declares none goes on the way a separate one does. A
        retrieval that does not sum has no bound (`bound_stat_var_count`).

        The refusal carries an `ExecutorCode.FAMILY_NOT_SUMMED` payload, which
        `classify_refusal` reads as a stop: the same plan draws the same
        unsummed frame, so a replan would ask the user to approve it twice.
        The payload's message and `fix.remedy` are written for the user, who
        reads them in the turn's closing text.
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
        """The role keys `step` must declare, or `None` for a retrieval, which
        reads no frame and whose result states its frame's own.

        Raises `COLUMN_UNBOUND`, before the call, when the prediction names a
        role the frame read carries no column for.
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
        """Record the columns the plan's role columns bind to on `step`'s output.

        A retrieval's are read off its result, for every role its approved
        source resolves under (`retrieved_frame_columns`). Any other step's
        output carries the binding of its `FRAME_PARAMETER` input, the one
        its own arguments were spelled against.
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

    def _arguments(
        self, step: WorkflowStep, schema: ToolSchema, *, period: str | None
    ) -> dict[str, JsonValue]:
        """The step's literal arguments plus every binding resolved to a frame,
        with every role column they name spelled the way that frame spells it
        (`harness.pipeline.surface.frame_columns.bound_arguments`).

        A rolling step's years are stated relative to the latest one
        (`harness.pipeline.compilation.rolling.relative_arguments`), or counted from
        `period` when it is given (`harness.pipeline.compilation.rolling.named_arguments`).
        """
        arguments: dict[str, JsonValue] = dict(step.args)
        if is_rolling(step):
            arguments = (
                relative_arguments(arguments)
                if period is None
                else named_arguments(arguments, period=period)
            )
        for parameter, binding in step.bindings.items():
            frame = self.frames.get(binding.from_step)
            if frame is None or binding.output is not ArtifactKind.FRAME_REF:
                raise self._refused(
                    RefusalKind.BINDING_INVALID,
                    f"step {step.id!r} binds {parameter!r} to {binding.from_step!r}, which produced "
                    "no frame",
                    step_id=step.id,
                )
            arguments[parameter] = frame.model_dump()
        arguments = self._spelled(step, arguments, columns=self.columns)
        self._check_fit(step, step.tool, arguments, schema)
        return arguments

    def _spelled(
        self,
        step: WorkflowStep,
        arguments: Mapping[str, JsonValue],
        *,
        columns: Mapping[str, FrameColumns | None],
    ) -> dict[str, JsonValue]:
        """`arguments` with each role column `step` names spelled as the frames it reads
        do, `columns` holding those of each step's frame."""
        try:
            return bound_arguments(
                step.tool,
                arguments,
                frames={
                    parameter: columns.get(binding.from_step)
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
        """Refuse `BINDING_INVALID` when `arguments` do not fit `tool`'s live schema."""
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
        """Call `tool` for step `step_id`, retrying only what the tool or the transport says can be retried.

        Each call is recorded as the run's attempt before it goes out. Every
        call hands `on_progress`, bound to the step's id, to the surface. Each answer is reported as it arrives, so the step's line
        stops showing the server's last wait message once the call returns.
        Each retry reports the attempt it is about to make before its delay
        starts. A refusal `_repost_recovers` reads is called again once, at
        once, within the same attempt limit.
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
                    tool.name,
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
            self.last_calls[step_id] = CallEnd(tool.name, ms_since(started), result=result)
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
        """Whether calling again with the same arguments can get past the refusal `result`
        carries (`harness.pipeline.execution.classify.repost_recovers`) on a step bound to no
        evidence. A bound
        step goes back to the planner as `RediscoveryNeeded` instead."""
        return step_id not in self.evidence_bindings and repost_recovers(
            result.structured_content or {}
        )

    async def _record_attempt(self, step_id: str, tool: ToolId) -> None:
        """Record an attempt of `tool` for step `step_id`, with the step's
        budget, and the deadline `current_step_deadline` carries, stopped
        while the ledger writes."""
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
        """Report the attempt after `attempt` (zero-based), then wait `delay_s` for it."""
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
        # A rediscovery on a step bound to no evidence would name nothing to
        # rediscover, so it is a plain stop like any other refusal; `_call`
        # has already called again once where that can get past it.
        return self._step_refused(step.id, step.tool, result, failure)

    def _step_refused(
        self, step_id: str, tool: ToolId, result: ToolCallResult, failure: ToolFailure
    ) -> Stopped:
        """The plain stop for a call `tool` refused, carrying `failure` as its payload.

        The detail reaches the planner's replan prompt. A refusal's text ends
        in its JSON envelope (`common.mcp.refusal.refusal_text`), so the detail
        takes the structured `message`. A result with no refusal payload,
        such as a tool that raised, has only its text, which carries no
        envelope.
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
        """The frame `step` produced, and the pair dfo-apis serves its version under
        when the frame is a retrieval held under another (`StepRecord.manifest_ref`,
        `Retrieved.version_ref`)."""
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
        # An evidence binding only ever names a retrieval, and only a dataset
        # requirement is ever carried out by one (`harness.plan.model.proof.mismatches`
        # rejects any other pairing before a plan can be approved).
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
        findings = check_evidence(requirement, evidence, approved=approved)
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
