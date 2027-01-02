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
its steps to completion. A step's stop ends the steps that rest on it
(`Run._rests_on_a_stop`), and every other step still runs. A stop about the
whole run ends it once its wave is over (`_ends_the_run`). A stopped run's
outcome is the first stop met. Its `also_stopped` names the rest, so a run
that surfaces two stale sources lets one replan fix both, and its `completed`
names every step that finished, in the plan's own step order rather than the
order they happened to finish in. Before the first call it re-reads
the tool surface and refuses to run if any step's tool has changed since the plan was
compiled -- its argument schema, its output schema, or its declared version.
For each step it resolves the bindings from the frames earlier steps
produced, validates the full arguments against the tool's live schema,
calls the tool, and reads the frame reference the step was compiled to
produce. A retrieval that is a requirement's evidence is then checked
against the source the plan was approved with -- the one the step's
`EvidenceBinding` names, never one looked up by whatever `spec_id` the tool
happened to return -- through the same `check_evidence` the compiler ran
before approval, this time on the manifest the tool returned.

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

A step whose tool capability pins `call_timeout_s` (`get_data`, among the
workflow's tools) runs under one absolute budget, `step_budget_s`, covering
every attempt and every retry delay at their own worst case, so it never cuts
an attempt the retry policy would have made, plus `EVIDENCE_ALLOWANCE_S` on
an evidence-bearing step. Each call runs inside it, so its timeout is clipped
to what remains. The evidence check's own statistics fetch runs under a
deadline built from what is left of the step budget once the check starts,
capped at `EVIDENCE_ALLOWANCE_S` (`default_fetch_series_stats`). A fetch that
outruns it, or fails in transit, stops the step `TRANSPORT_FAILED`, the same
refusal a step that runs past its own budget gets, and a statistics artifact
the run cannot trust stops it `STEP_RESULT_UNUSABLE`; neither is a fact of
the data, so neither is reported as an unmet requirement. A tool with no
pinned timeout runs at the surface's default per call and has no statistics
fetch, so each of its attempts is already bounded and no step budget applies.

The compiler names role columns in the approved source's vocabulary (a flow
axis such as `origin`), while a retrieved frame names them by the dataset's
declared properties (`financingProvider`) and may carry more of them
(`stat_var_*` columns). `get_data`'s result reports the frame's `role_keys`
and each coverage dimension's flow axis, and the executor binds the plan's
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
from Search, and the run writes them again from the data it retrieved. The
rolling steps that some step reads together form a group
(`harness.pipeline.compilation.rolling.anchor_groups`), and a group stands on one newest period,
taken over the retrievals its steps rest on. A retrieval no step of the group
reads has no part in it. Every step of a group runs after every retrieval of
the group (`dependency_waves`). Once those are in and before the group's first step, the
run calls analysis-mcp's `resolve_anchor` once for the group, with the
populations its steps carry, spelled the way the retrieved frames spell their
columns, and the frames of its retrievals. The answer is the newest year at
least half of the series of each population hold, and the key of its stored
resolution. Each of the group's steps has its periods written as that year
moved by the step's offsets (`harness.pipeline.compilation.rolling.resolved_arguments`), and the
key goes with the call. The call takes the path a step's call takes
(`Run._call`), reports under the id of the group's first step to run, and its
tool is part of the surface check. A plan with no rolling step never calls it.
The outcome carries each group's answer in `anchors`.

A group's rolling literals, less their offsets, state the newest period the
plan was checked against. The run reads the plan's years moved later. A
resolved period before the stated one is refused
`ExecutorCode.ROLLING_ANCHOR_BEHIND_PLAN` before the group's first step, with
a message asking the user to ask again, so the plan is made from the period
the data holds. `read_anchors` takes the same path before a plan is
approved, so translation states the plan's rolling years from the period its
run will resolve. It runs the retrievals each group rests on and
`resolve_anchor`, with no ledger, no derived step and no check against the
stated period.

A rolled start before the first year its dataset holds is refused
`ExecutorCode.ROLLING_WINDOW_OUTSIDE_DATASET` before the step's call, with the first year
read off the retrieval's own evidence. `resolve_anchor` finding no qualifying
year, or periods that are no calendar years, stops the run with the tool's
code and a message for the user. A `rolling_anchor_unresolved` of any other
detail says the run's own populations, roots, key or periods do not fit
(`harness.pipeline.execution.classify.is_anchor_fault`) and stops it as an `internal_error`.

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
  (`bound_role_keys`). A non-empty result declares at least one StatVar and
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
  finished terminal frames this check lets stand as its `answers`, and one
  stop for each terminal step whose frame it refuses.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial

from common.materialisation.frame_ref import FrameRef
from common.mcp.refusal import internal_error_message
from common.reading.breakdown_labels import Cell
from common.service.call_limit import CallDeadline
from common.telemetry.tracing import current_trace_id
from data_mcp.frames.stat_var_list import with_stat_var_list, without_long_stat_var_list
from fastmcp.exceptions import ResourceError
from pydantic import JsonValue, ValidationError

from harness.pipeline.compilation.rolling import (
    AnchorGroup,
    RollingBound,
    anchor_groups,
    is_rolling,
    resolved_arguments,
    rolling_bounds,
)
from harness.pipeline.compilation.state import sources_named_by_parts, wholes_on_their_sources
from harness.pipeline.evidence.check import check_evidence, errors
from harness.pipeline.evidence.entities import left_out_entities
from harness.pipeline.evidence.series import (
    evidence_from_manifest,
    unlabelled_series_cells,
    with_series_labels,
)
from harness.pipeline.execution.artifacts import (
    ArtifactError,
    declared_dropped_key_counts,
    declared_list_lines,
    declared_ranked_before_limit,
    declared_shape,
    declared_stat_vars_summed,
    declared_warnings,
    extract_frame_ref,
    manifest_frame_ref,
    parse_manifest,
    retrieved_frame_columns,
)
from harness.pipeline.execution.classify import (
    MAX_ATTEMPTS_PER_STEP,
    PAIRING_SHARES_NO_KEY,
    ROLLING_ANCHOR_UNRESOLVED,
    Disposition,
    ExecutorCode,
    ToolFailure,
    candidates_of,
    classify_refusal,
    delay_before_retry,
    is_anchor_fault,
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
    AnchorResult,
    EvidenceRecord,
    MethodChoiceNeeded,
    RediscoveryNeeded,
    RefusalKind,
    Refused,
    StepEnding,
    StepRecord,
    answer_checks,
    answer_refusal,
    stop_terms,
)
from harness.pipeline.execution.records import (
    Anchored,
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
from harness.pipeline.surface.capabilities import Extract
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
from harness.plan.model.requirements import DatasetRequirement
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

# The tool that resolves the newest period a run's rolling steps stand on.
_RESOLVE_ANCHOR = ToolId(server="analysis-mcp", name="resolve_anchor")

# What the user reads when `resolve_anchor` cannot name a newest period, by the
# tool's code, and what to ask instead.
_ANCHOR_REFUSAL_MESSAGES = {
    ROLLING_ANCHOR_UNRESOLVED: (
        "No recent year is reported by at least half of the series this question reads, "
        "so there is no latest year to count the period from."
    ),
    "rolling_grain_unsupported": (
        "This data is not reported by calendar year, so a period counted from its latest "
        "year cannot be worked out."
    ),
}
_NAMED_YEARS_REMEDY = "Ask for the period in named years instead."
# The message and remedy for a `rolling_anchor_unresolved` whose `fix.detail`
# says more than its code.
_ANCHOR_DETAIL_WORDING = {
    PAIRING_SHARES_NO_KEY: (
        "The two sides this question pairs name no place or party in common, so "
        "nothing can be matched across them in any year.",
        "Ask about a place or party both sides report on.",
    ),
}

# The comparisons under which a rolled period threshold is where a filter's
# rows start, and how far past the threshold the first year kept is.
_YEARS_PAST_THRESHOLD = {"gte": 0, "eq": 0, "gt": 1}
_WINDOW_START = "window_start"

# The refusals about the run itself: the approval no longer covers its calls or
# its data, or the tools are not the ones it was compiled against.
_WHOLE_RUN_REFUSALS = frozenset(
    {
        RefusalKind.AUTHORISATION_EXPIRED,
        RefusalKind.MANIFEST_OUTSIDE_AUTHORISATION,
        RefusalKind.SURFACE_CHANGED,
    }
)


def _ends_the_run(stop: Stop) -> bool:
    """Whether `stop` ends the run once its wave is over: it names no step, or it is about the
    run itself (`_WHOLE_RUN_REFUSALS`)."""
    return stop.step_id is None or (
        isinstance(stop, Refused) and stop.refusal in _WHOLE_RUN_REFUSALS
    )


def _first_year_kept(bound: RollingBound) -> int | None:
    """The first year a rolled `bound` keeps, or `None` when it sets no start."""
    if bound.op is None:
        return int(bound.period) if bound.bound == _WINDOW_START else None
    past = _YEARS_PAST_THRESHOLD.get(bound.op)
    return None if past is None else int(bound.period) + past


async def _series_labels(label_refs: LabelRefs, cells: Sequence[Cell]) -> Mapping[Cell, str]:
    """The names `label_refs` gives `cells`, or none where it fails or outruns its deadline.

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
            return await label_refs(cells)
    except Exception as exc:
        logger.warning("executor: could not read names for %d entity refs: %r", len(cells), exc)
        return {}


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
        # The `resolve_anchor` call each group's first step made before its
        # own, by that step's id (`_resolve_anchor`), kept apart from the
        # step's own calls (`_stopped_ending`).
        self.anchor_calls: dict[str, CallEnd] = {}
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
        # (`_left_out_narrowing_stops`).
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
        # The stop of each step a stop names, by step id, in the order met.
        self.stops: dict[str, Stop] = {}
        # The groups of rolling steps that each stand on one newest period,
        # none when no step rolls; each rolling step's group; and each group's
        # period once the run has resolved it, under every step of the group.
        self.anchor_groups = anchor_groups(workflow)
        self.group_of: dict[str, AnchorGroup] = {
            step_id: group for group in self.anchor_groups for step_id in group.steps
        }
        self.anchored: dict[str, Anchored] = {}
        self._resolutions: dict[str, Anchored] = {}
        # The input each retrieval read and the `get_data` result it was
        # read from, its long StatVar list left out, by step id, and whether
        # the run has sealed them (`_seal`).
        self.inputs: dict[str, ManifestEntry] = {}
        self.retrievals: dict[str, JsonValue] = {}
        self.sealed = False

    async def execute(self) -> Accepted:
        """Run every step that does not rest on a stopped one, wave by wave.

        Raises:
            Stopped: some step stopped, once every step that does not rest on
                a stop has run, or after the wave that met a stop about the whole run
                (`_ends_the_run`). It carries every stop, in the order met.
        """
        schemas = await self._surface_as_compiled()
        for wave in dependency_waves(self.workflow):
            runnable = self._runnable(wave)
            # Every retrieval reads no frame, so it runs in the first wave;
            # the first wave with a derived step to run seals what they read.
            # A derived step runs only over a retrieval that finished, so the
            # seal is never empty.
            if not self.sealed and not all(self._retrieves(s) for s in runnable):
                try:
                    await self._seal()
                except Stopped as stopped:
                    self._stop([stopped.outcome])
                self._stop(self._left_out_narrowing_stops())
                runnable = self._runnable(wave)
            # Every retrieval of a group is in a wave before the group's first
            # step (`dependency_waves`), and the wave's steps start only once these return.
            for group, first in self._groups_starting(runnable):
                try:
                    anchor = await self._resolve_group(group, first, schemas)
                    self._check_anchor_held(group, first, anchor)
                except Stopped as stopped:
                    self._stop([stopped.outcome])
                    self._stop_group(group, stopped.outcome)
            self._stop(await self._run_wave(self._runnable(runnable), schemas))
        answers, refused = self._answers(
            step_id
            for step_id in self.workflow.terminal_steps
            if not self._rests_on_a_stop(step_id)
        )
        self._stop(refused)
        if self.stops:
            raise self._stopped(self.stops.values())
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

    def _runnable(self, wave: Sequence[WorkflowStep]) -> tuple[WorkflowStep, ...]:
        """The steps of `wave` that do not rest on a stopped one."""
        return tuple(step for step in wave if not self._rests_on_a_stop(step.id))

    def _rests_on_a_stop(self, step_id: str) -> bool:
        """Whether step `step_id` stopped or reads, through its bindings, a step that did.

        A terminal id the workflow holds no step for rests on nothing: it is refused as
        a step that produced no frame (`_answer_refusal`).
        """
        step = self.steps_by_id.get(step_id)
        return step_id in self.stops or (
            step is not None
            and any(self._rests_on_a_stop(binding.from_step) for binding in step.bindings.values())
        )

    def _stop(self, stops: Sequence[Stop]) -> None:
        """Keep each of `stops` under its step, and stop each group of rolling
        steps that stands on a stopped retrieval (`_stop_group`).

        Raises:
            Stopped: one of `stops` ends the run (`_ends_the_run`). It carries
                every stop met, those naming no step last, with one for each
                finished terminal step whose frame does not stand.
        """
        self.stops.update({stop.step_id: stop for stop in stops if stop.step_id is not None})
        if any(_ends_the_run(stop) for stop in stops):
            _, refused = self._answers(s for s in self.workflow.terminal_steps if s in self.records)
            for stop in refused:
                self.stops.setdefault(str(stop.step_id), stop)
            raise self._stopped(
                [*self.stops.values(), *(stop for stop in stops if stop.step_id is None)]
            )
        for group in self.anchor_groups:
            root = next((root for root in group.roots if root in self.stops), None)
            if root is not None:
                self._stop_group(group, self.stops[root])

    def _stop_group(self, group: AnchorGroup, stop: Stop) -> None:
        """Stop every step of `group`, whose newest period `stop` leaves unresolved.

        `stop` is restated on each step that does not already rest on a stop,
        since a step may stand on the group's period and bind no frame of the
        step that stopped.
        """
        for step in self.workflow.steps:
            if step.id in group.steps and not self._rests_on_a_stop(step.id):
                self.stops[step.id] = stop.model_copy(update={"step_id": step.id})

    def _stopped(self, stops: Iterable[Stop]) -> Stopped:
        """What the run raises for `stops`: the first, with the rest as its
        siblings, each carrying what the run finished (`_restamped`)."""
        first, *rest = (self._restamped(stop) for stop in stops)
        return Stopped(first, siblings=tuple(rest))

    async def read_anchors(self, *, held: Mapping[str, HeldAnchor]) -> tuple[AnchorRead, ...]:
        """Run the retrievals the anchor groups rest on, seal them, and resolve each group.

        The run's own steps for the part of it a group's newest period rests
        on (`execute`), with each group resolved under its first step to
        run, and no derived step run and no check of the period against the
        plan's (`_check_anchor_held`), which the caller makes. A retrieval
        that stops stops only the groups resting on it, which read as that
        stop, the first in step order. With no retrieval stopped, a step
        reading only entities they left out stops the whole read before any
        group is resolved (`_left_out_narrowing_stops`).
        A group whose resolution stops reads as that stop too. Every other
        group is resolved.

        A group `held` names by its key (`_group_key`) reads as the held
        result instead, renamed to the group's steps, and the entities its
        retrievals left out are taken from it; a retrieval runs only for a
        group `held` does not name. A held group resting on a retrieval that
        ran for another group and stopped reads as that stop. The surface is
        listed and checked (`_surface_as_compiled`) only when some group is
        read.
        """
        keys = {group.steps: self._group_key(group) for group in self.anchor_groups}
        standing = {
            group.steps: held[keys[group.steps]]
            for group in self.anchor_groups
            if keys[group.steps] in held
        }
        roots = {
            root
            for group in self.anchor_groups
            if group.steps not in standing
            for root in group.roots
        }
        reading = any(group.steps not in standing for group in self.anchor_groups)
        schemas = await self._surface_as_compiled() if reading else {}
        for group in self.anchor_groups:
            if (anchor := standing.get(group.steps)) is not None:
                for root, left_out in zip(group.roots, anchor.left_out, strict=True):
                    if root not in roots:
                        self.left_out[root] = {
                            (entity.role, entity.ref): entity.issue for entity in left_out
                        }
        met = await self._run_wave(tuple(s for s in self.workflow.steps if s.id in roots), schemas)
        if any(stop.step_id is None for stop in met):
            raise self._stopped(met)
        stops = {stop.step_id: self._restamped(stop) for stop in met}
        await self._seal()
        # The run meets a retrieval's stop before this check, which it makes
        # once its retrievals return (`execute`).
        if not stops and (narrowings := self._left_out_narrowing_stops()):
            raise self._stopped(narrowings)
        read: list[AnchorRead] = []
        for wave in dependency_waves(self.workflow):
            for group, first in self._groups_starting(wave):
                if any(read_group.steps == group.steps for read_group in read):
                    continue
                planned = planned_anchor(group, self.steps_by_id)
                stop = next((stops[step] for step in group.roots if step in stops), None)
                if stop is None and (anchor := standing.get(group.steps)) is not None:
                    result = anchor.result.model_copy(
                        update={"steps": group.steps, "roots": group.roots}
                    )
                    read.append(AnchorRead(group.steps, planned, result, anchor))
                    continue
                result = stop or await self._resolved_or_stop(group, first, schemas)
                kept = (
                    HeldAnchor(
                        key=keys[group.steps], result=result, left_out=self._left_out_of(group)
                    )
                    if isinstance(result, AnchorResult)
                    else None
                )
                read.append(AnchorRead(group.steps, planned, result, kept))
        return tuple(read)

    def _group_key(self, group: AnchorGroup) -> str:
        """What `group`'s read rests on, hashed: its population, and each retrieval's
        tool, arguments, approved source and requirement, in the group's order.
        Step ids play no part, so a group compiled again from the same plan keeps it."""
        roots: list[JsonValue] = []
        for root in group.roots:
            step = self.steps_by_id[root]
            requirement = self.requirements[self.evidence_bindings[root].requirement_id]
            roots.append(
                {
                    "tool": [step.tool.server, step.tool.name],
                    "args": step.args,
                    "source": self.approved_source[root].model_dump(mode="json"),
                    "requirement": requirement.model_dump(mode="json"),
                }
            )
        stated = json.dumps({"population": list(group.population), "roots": roots}, sort_keys=True)
        return hashlib.sha256(stated.encode()).hexdigest()

    def _left_out_of(self, group: AnchorGroup) -> tuple[tuple[LeftOutEntity, ...], ...]:
        """The entities each retrieval of `group` left out, in the group's order."""
        return tuple(
            tuple(
                LeftOutEntity(role=role, ref=ref, issue=issue)
                for (role, ref), issue in self.left_out.get(root, {}).items()
            )
            for root in group.roots
        )

    async def _resolved_or_stop(
        self, group: AnchorGroup, first: WorkflowStep, schemas: Mapping[str, ToolSchema]
    ) -> AnchorResult | Stop:
        """`_resolve_group`'s period for `group`, or the stop it raised."""
        try:
            return await self._resolve_group(group, first, schemas)
        except Stopped as stopped:
            return stopped.outcome

    def _groups_starting(
        self, wave: Sequence[WorkflowStep]
    ) -> list[tuple[AnchorGroup, WorkflowStep]]:
        """Each group not yet resolved whose first step to run is in `wave`, with that step."""
        starting: list[tuple[AnchorGroup, WorkflowStep]] = []
        for group in self.anchor_groups:
            first = next((step for step in wave if step.id in group.steps), None)
            if first is not None and first.id not in self.anchored:
                starting.append((group, first))
        return starting

    async def _resolve_group(
        self, group: AnchorGroup, first: WorkflowStep, schemas: Mapping[str, ToolSchema]
    ) -> AnchorResult:
        """`_resolve_anchor` for `group` under `first`, a stop carrying what the run finished."""
        try:
            return await self._resolve_anchor(group, first, schemas[_RESOLVE_ANCHOR.name])
        except Stopped as stopped:
            raise Stopped(self._restamped(stopped.outcome)) from stopped

    async def _run_wave(
        self, wave: Sequence[WorkflowStep], schemas: Mapping[str, ToolSchema]
    ) -> tuple[Stop, ...]:
        """Run every step of `wave` to completion, and return the stops among
        them, in the wave's own step order."""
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
        outcomes = await asyncio.gather(
            *(self._attempt(step, schemas[step.tool.name]) for step in wave),
            return_exceptions=True,
        )
        stops: list[Stop] = []
        for outcome in outcomes:
            # `_attempt` returns `Stopped`, an `Exception` subclass, and
            # never raises it, so it is read off first, before the general
            # `BaseException` check below that re-raises anything else.
            if isinstance(outcome, Stopped):
                stops.append(outcome.outcome)
                continue
            if isinstance(outcome, BaseException):
                # The first such exception in the wave's own step order,
                # since `outcomes` keeps `asyncio.gather`'s input order
                # regardless of which task finished first.
                raise outcome
            record, evidence = outcome
            self.records[record.step_id] = record
            if evidence is not None:
                self.evidence_by_step[record.step_id] = evidence
        return tuple(stops)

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
        """Whether `step`'s tool retrieves a root input, read off a manifest."""
        capability = self.capabilities.get(step.tool)
        return capability is not None and any(
            output.extract is Extract.FRAME_REF_FROM_MANIFEST for output in capability.outputs
        )

    async def _seal(self) -> None:
        """Seal the inputs the finished retrievals read, before any derived step
        runs. What a stopped retrieval read feeds no figure, so it is left out."""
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
        self, step: WorkflowStep, schema: ToolSchema
    ) -> tuple[StepRecord, EvidenceRecord | None] | Stopped:
        """Run one step, returning its own `Stopped` rather than raising it.

        Lets `execute` gather a whole wave to completion, so a wave's
        successes are recorded even when a sibling in the same wave refuses.
        Holds `self.concurrency` for the step's own run. Ends the step
        (`_end`): refused or cut off by its stop, refused by the answer check
        for a terminal step whose frame does not stand (`_answer_refusal`),
        which the run reads once its last wave is over (`_answers`), and
        finished otherwise.
        """
        async with self.concurrency:
            try:
                finished = await self._run_step(step, schema)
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
        refusal = (
            self._answer_refusal(step.id, finished[0])
            if step.id in self.workflow.terminal_steps
            else None
        )
        if refusal is not None:
            self._end(self._stopped_ending(step.id, refusal.outcome))
        else:
            self._end(self._finished_ending(step.id))
        return finished

    def end_stopped(self, stopped: Stopped) -> None:
        """End each step a stop of `stopped`, its outcome and each sibling,
        names and that has no ending yet: a stop raised outside the step's own
        run (`_attempt`), before the step ran, as `_surface_as_compiled`,
        `_check_anchor_held` and `_left_out_narrowing_stops` give, and
        `_stop_group` restates. A step the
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

    def _stopped_ending(self, step_id: str, stop: Stop) -> StepEnding:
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
        run's own, a transport no attempt gets past or a refusal of the
        run's own newest period, whatever its call returned.

        The `resolve_anchor` call a group's first step made before its own
        tells the step only when the transport failed it. A refusal of it is
        told by the stop, which carries it worded for the user
        (`_stopped_by_anchor_refusal`), and an answer of it times nothing.
        """
        terms = stop_terms(stop)
        started = self.calling.get(step_id)
        if started is not None:
            return StepEnding(step_id, "cut_off", duration_ms=ms_since(started), terms=terms)
        last = self.last_calls.get(step_id)
        if last is None and (anchor := self.anchor_calls.get(step_id)) is not None:
            last = anchor if anchor.result is None else None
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
        """Each newest period resolved so far, once, in the order it was resolved."""
        return tuple(anchored.result for anchored in self._resolutions.values())

    def _restamped(self, outcome: Stop) -> Stop:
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

    def _answers(self, step_ids: Iterable[str]) -> tuple[dict[str, FrameRef], tuple[Stop, ...]]:
        """The frame of each of `step_ids` (terminal steps) that stands as an
        answer (`_answer_refusal`), by step id in the order given, and the
        refusal of each that does not stand, in the same order.
        """
        answers: dict[str, FrameRef] = {}
        refused: list[Stop] = []
        for step_id in step_ids:
            refusal = self._answer_refusal(step_id, self.records.get(step_id))
            if refusal is None:
                answers[step_id] = self.frames[step_id]
            else:
                refused.append(refusal.outcome)
        return answers, tuple(refused)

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
        A workflow with a rolling step also calls `resolve_anchor`, which no
        step names, so that tool is compared with its row of the capability
        table, under the first rolling step's id.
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
        if self.anchor_groups:
            rolling = next(step for step in self.workflow.steps if is_rolling(step))
            capability = self.capabilities.get(_RESOLVE_ANCHOR)
            if capability is None:
                raise self._refused(
                    RefusalKind.SURFACE_CHANGED,
                    f"no capability pins {_RESOLVE_ANCHOR.name!r}, which a plan with a rolling "
                    "period calls",
                    step_id=rolling.id,
                )
            self._check_as_compiled(
                schemas.get(_RESOLVE_ANCHOR.name),
                tool=_RESOLVE_ANCHOR,
                input_schema_hash=capability.input_schema_hash,
                output_schema_hash=capability.output_schema_hash,
                implementation_version=capability.implementation_version,
                step_id=rolling.id,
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

    async def _resolve_anchor(
        self, group: AnchorGroup, step: WorkflowStep, schema: ToolSchema
    ) -> AnchorResult:
        """Resolve the newest period the rolling steps of `group` stand on, once.

        Sends `resolve_anchor` the populations the group's steps carry, with
        every column spelled the way the retrieved frames spell it
        (`bound_populations`, the value `_arguments` writes on each of them),
        and the frame of each retrieval of the group. `step` is the group's
        first step about to run: the call reports and is refused under its id.

        Writes `self.anchored` for every step of the group, and returns the
        period resolved.
        """
        roots: dict[str, list[FrameColumns | None]] = {}
        for root in group.roots:
            roots.setdefault(self.approved_source[root].spec_id, []).append(self.columns.get(root))
        try:
            populations = bound_populations(group.population, roots=roots)
        except UnboundColumnError as exc:
            raise self._column_unbound(step, exc) from exc
        # Two retrievals that returned one frame name it once.
        frames = {
            (frame.spec_id, frame.content_version): frame.model_dump()
            for frame in (self.frames[root] for root in group.roots)
        }
        arguments: dict[str, JsonValue] = {
            "populations": populations,
            "roots": list(frames.values()),
        }
        # Groups over the same series and frames, such as two rolling steps
        # each over the one retrieval, share one resolution.
        sent = json.dumps({"populations": populations, "roots": sorted(frames)}, sort_keys=True)
        if (held := self._resolutions.get(sent)) is not None:
            steps = (*held.result.steps, *group.steps)
            shared = held.result.roots
            shared = (*shared, *(root for root in group.roots if root not in shared))
            held = replace(
                held, result=held.result.model_copy(update={"steps": steps, "roots": shared})
            )
            self._resolutions[sent] = held
            self.anchored.update(dict.fromkeys(group.steps, held))
            return held.result
        self._check_fit(step, _RESOLVE_ANCHOR, arguments, schema)
        token = current_step_id.set(step.id)
        try:
            result, _ = await self._call(step.id, _RESOLVE_ANCHOR, arguments)
        finally:
            current_step_id.reset(token)
        if result.is_error:
            raise self._stopped_by_anchor_refusal(step, result)
        try:
            anchor = AnchorResult.model_validate(result.structured_content).model_copy(
                update={
                    "steps": group.steps,
                    "roots": group.roots,
                    "populations": tuple(populations),
                }
            )
        except ValidationError as exc:
            raise self._refused(
                RefusalKind.STEP_RESULT_UNUSABLE,
                f"{_RESOLVE_ANCHOR.name!r} answered with no newest period the run can read: {exc}",
                step_id=step.id,
            ) from exc
        anchored = Anchored(result=anchor, columns=roots)
        self._resolutions[sent] = anchored
        self.anchored.update(dict.fromkeys(group.steps, anchored))
        return anchor

    def _check_anchor_held(
        self, group: AnchorGroup, step: WorkflowStep, anchor: AnchorResult
    ) -> None:
        """Refuse `ExecutorCode.ROLLING_ANCHOR_BEHIND_PLAN` for a newest period before the plan's.

        The plan's newest period is the one its literals state
        (`planned_anchor`). Every rule the plan met holds of its years moved later, so a period
        on it or after it runs. An earlier one reads years no rule was checked
        against, which can leave a step no rows or the wrong years.

        The refusal's payload is worded for the user and classifies as a
        stop, since the same plan resolves the same period over the same data.
        """
        planned = planned_anchor(group, self.steps_by_id)
        if not AnchorRead(steps=group.steps, planned=planned, result=anchor).behind:
            return
        raise self._refused(
            RefusalKind.ROLLING_ANCHOR_BEHIND_PLAN,
            f"step {step.id!r} counts from {anchor.period}, the newest period resolved, "
            f"before {planned}, the one the plan states",
            step_id=step.id,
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

    def _stopped_by_anchor_refusal(self, step: WorkflowStep, result: ToolCallResult) -> Stopped:
        """The stop for a `resolve_anchor` call the tool refused.

        A refusal that states a fact of the data keeps its code and carries a
        message and a `fix.remedy` written for the user, who reads them in the
        turn's closing text.
        """
        failure = parse_tool_failure(result.structured_content or {})
        if is_anchor_fault(failure):
            return self._anchor_fault(step, failure)
        detail = failure.fix.get("detail")
        worded = _ANCHOR_DETAIL_WORDING.get(detail) if isinstance(detail, str) else None
        if worded is None and (message := _ANCHOR_REFUSAL_MESSAGES.get(failure.code)):
            worded = (message, _NAMED_YEARS_REMEDY)
        if worded is not None:
            message, remedy = worded
            failure = failure.model_copy(
                update={"message": message, "fix": failure.fix | {"remedy": remedy}}
            )
        return self._step_refused(step.id, _RESOLVE_ANCHOR, result, failure)

    def _anchor_fault(self, step: WorkflowStep, failure: ToolFailure) -> Stopped:
        """The stop for a refusal saying the run's own newest period is not in order.

        The populations, root frames, key and periods a rolling call carries
        are all the run's own, so the user is told of an internal error and
        the refusal is logged with its trace id.
        """
        trace_id = current_trace_id()
        logger.error(
            "executor: step %s was refused %s (%s) on the newest period the run resolved "
            "trace_id=%s",
            step.id,
            failure.code,
            failure.fix.get("detail"),
            trace_id,
        )
        return self._refused(
            RefusalKind.STEP_REFUSED,
            f"step {step.id!r} was refused {failure.code!r} on the newest period the run itself "
            f"resolved: {failure.fix.get('detail')!r}",
            step_id=step.id,
            payload=ToolFailure(
                code=ExecutorCode.INTERNAL_ERROR,
                message=internal_error_message(subject="Working out the latest period"),
                retry_mode="do_not_retry",
                fix={"refusal": failure.model_dump(mode="json")},
            ),
        )

    def _check_rolled_start(self, step: WorkflowStep, bounds: Sequence[RollingBound]) -> None:
        """Refuse `ExecutorCode.ROLLING_WINDOW_OUTSIDE_DATASET` for a rolled start before the data.

        The start is the earliest year a rolled bound keeps (`_first_year_kept`).
        A dataset's first year is the start of the window its retrieval's
        evidence recorded, which is read off the retrieved series. A retrieval
        whose evidence states no window is not compared.

        The refusal's payload is worded for the user and classifies as a
        stop, since the same plan resolves the same start over the same data.
        """
        starts = [year for bound in bounds if (year := _first_year_kept(bound)) is not None]
        if not starts:
            return
        anchor = self.anchored[step.id].result
        start = min(starts)
        under = self._retrievals_under(step.id)
        for root in self.group_of[step.id].roots:
            evidence = self.evidence_by_step.get(root)
            if root not in under or evidence is None or evidence.window is None:
                continue
            first = evidence.window.start
            if start >= first:
                continue
            binding = self.evidence_bindings[root]
            requirement = self.requirements[binding.requirement_id]
            assert isinstance(requirement, DatasetRequirement)
            name = self.approved_source[root].measure_label or requirement.measure
            raise self._refused(
                RefusalKind.ROLLING_WINDOW_OUTSIDE_DATASET,
                f"step {step.id!r} would start in {start}, counted from {anchor.period}, "
                f"before {first}, the first year {binding.spec_id} holds",
                step_id=step.id,
                requirement_id=requirement.id,
                payload=ToolFailure(
                    code=ExecutorCode.ROLLING_WINDOW_OUTSIDE_DATASET,
                    message=(
                        f"The data for {name} starts in {first}. The period asked for would "
                        f"start in {start}, counted back from {anchor.period}, the latest "
                        "year at least half of its series report."
                    ),
                    retry_mode="do_not_retry",
                    fix={
                        "remedy": f"Ask for a shorter period, or for named years from {first} on.",
                        "spec_id": binding.spec_id,
                        "first_year": first,
                        "window_start": start,
                        "anchor": anchor.period,
                    },
                ),
            )

    def _left_out_narrowing_stops(self) -> tuple[Stop, ...]:
        """The stop of each step that narrows a frame to named entities only,
        every one of which a retrieval under that frame left out
        (`harness.pipeline.evidence.entities.left_out_entities`), in plan order.
        The run reads them before its first derived step.

        Every figure such a step gives for the entity rests on the retrieval
        that lacks it. A side or filter over that retrieval's own rows keeps
        no row. A keyed `share_of` or `quotient_of` holds no key for the
        entity when the retrieval lacking it is the numerator or a keyed
        denominator, and divides it by a total without the entity's own
        amounts when that retrieval is a denominator read whole. So the step
        is refused whichever side of the frame the left-out retrieval sits
        on. It stops as `REQUIREMENT_UNMET`, its requirement the first left-out
        entity's, carrying each left-out entity's `ENTITY_NO_SERIES` finding as
        an error. A narrowing is read off the step's compiled arguments
        (`harness.pipeline.surface.frame_columns.entity_narrowings`), whose
        columns are the approved source's, as the left-out entities' are.
        """
        stops: list[Stop] = []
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
                stops.append(self._left_out_narrowing_stop(step.id, refused))
        return tuple(stops)

    def _left_out_narrowing_stop(
        self, step_id: str, refused: Sequence[tuple[str, EvidenceIssue]]
    ) -> Stop:
        """The stop of step `step_id`, which reads only the entities of `refused`,
        each with the retrieval that left it out and its finding."""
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
        """The retrieval steps `step_id` rests on, through its bindings."""
        if step_id in self.evidence_bindings:
            return frozenset({step_id})
        return frozenset().union(
            *(
                self._retrievals_under(binding.from_step)
                for binding in self.steps_by_id[step_id].bindings.values()
            )
        )

    # -- one step -----------------------------------------------------------------------

    async def _run_step(
        self, step: WorkflowStep, schema: ToolSchema
    ) -> tuple[StepRecord, EvidenceRecord | None]:
        """Call `step`'s tool and return what it produced.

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
        `current_step_id` is -- so `default_fetch_series_stats` can read it
        and give `_check_evidence`'s own evidence fetch a deadline of its own.

        The step reports its start, once, just before its call (`_call` runs
        once per attempt), so a step whose arguments do not bind reports
        nothing.
        """
        arguments = self._arguments(step, schema)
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
                            else declared_warnings(result.structured_content)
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
            and role_keys != expected_role_keys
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

    def _arguments(self, step: WorkflowStep, schema: ToolSchema) -> dict[str, JsonValue]:
        """The step's literal arguments plus every binding resolved to a frame,
        with every role column they name spelled the way that frame spells it
        (`harness.pipeline.surface.frame_columns.bound_arguments`).

        A rolling step's population is spelled the way the workflow's
        retrieved frames spell it, its periods are written from the newest
        period the run resolved, and that resolution's key is added
        (`harness.pipeline.compilation.rolling.resolved_arguments`). A rolled start before the
        step's data refuses here (`_check_rolled_start`).
        """
        arguments: dict[str, JsonValue] = dict(step.args)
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
        anchored = self.anchored.get(step.id)
        try:
            arguments = bound_arguments(
                step.tool,
                arguments,
                frames={
                    parameter: self.columns.get(binding.from_step)
                    for parameter, binding in step.bindings.items()
                },
                roots=anchored.columns if anchored is not None else None,
            )
        except UnboundColumnError as exc:
            raise self._column_unbound(step, exc) from exc
        if is_rolling(step):
            assert anchored is not None, "a rolling step runs once its newest period is resolved"
            arguments = resolved_arguments(
                arguments, period=anchored.result.period, anchor_key=anchored.result.anchor_key
            )
            self._check_rolled_start(step, rolling_bounds(arguments))
        self._check_fit(step, step.tool, arguments, schema)
        return arguments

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
        # The step's own calls are timed while in flight, for a budget cut;
        # `resolve_anchor`, which runs outside any budget, is kept apart.
        own = tool != _RESOLVE_ANCHOR
        calls = self.last_calls if own else self.anchor_calls
        reposted = False
        for attempt in range(MAX_ATTEMPTS_PER_STEP):
            last = attempt + 1 == MAX_ATTEMPTS_PER_STEP
            try:
                await self._record_attempt(step_id, tool)
            except Stopped:
                # The stop is the ledger's, not the last attempt's refusal.
                calls.pop(step_id, None)
                raise
            started = time.monotonic()
            if own:
                self.calling[step_id] = started
            try:
                result = await self.surface.call_tool(
                    op=tool.name, arguments=arguments, on_progress=on_progress
                )
            except ToolSurfaceUnavailableError as exc:
                self.calling.pop(step_id, None)
                calls[step_id] = CallEnd(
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
            calls[step_id] = CallEnd(tool.name, ms_since(started), result=result)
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
        if is_anchor_fault(failure):
            return self._anchor_fault(step, failure)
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
        """The frame `step` produced, and the manifest's own pair when the frame
        is a retrieval held under another (`StepRecord.manifest_ref`)."""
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
            manifest_ref = manifest_frame_ref(result.structured_content or {})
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
            # Membership compares every StatVar the trace lists, so a list the
            # result left out is read back first; a read that fails refuses.
            structured = await with_stat_var_list(result.structured_content or {})
            manifest = parse_manifest(structured)
            series_stats = await self.fetch_series_stats(manifest)
            evidence = evidence_from_manifest(manifest, series_stats=series_stats)
        except StatisticsUnreachableError as exc:
            raise self._refused(RefusalKind.TRANSPORT_FAILED, str(exc), step_id=step.id) from exc
        except (ArtifactError, ValueError, ResourceError, StatisticsUnusableError) as exc:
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
            findings = with_series_labels(findings, await _series_labels(self.label_refs, cells))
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
            citation=manifest.citation.text,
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
