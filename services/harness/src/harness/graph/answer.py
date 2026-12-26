"""What a plan's run says about its answer: the retrievals each answer frame's
evidence comes from (`link_evidence_to_terminal_frames`), the answer frames
(`answer_frames`), and the notes on how the figures were computed
(`answer_notes`), and how each step ended (`settled_steps`). The `execute`
node (`harness.graph.nodes.execute`) calls it,
and `harness.graph.nodes.resume` links a completed run carried on from an earlier
turn through `link_accepted_run` and reads its notes from the plan stored
before the run (`store_run_plan`, `stored_run_plan`).
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from functools import partial
from typing import Any, NamedTuple

from common.materialisation.frame_ref import FrameRef
from common.mcp.echoed_text import quoted_value
from common.mcp.warning_audience import ONE_YEAR_MEMBERS
from common.reading.held_note import held_lines
from common.reading.lists import joined
from common.reading.one_year import MAX_STATED, OneYearChange, one_year_lines
from common.reading.period_note import period_note
from common.reading.periods import period_year
from dfo_analysis_engine.spec.rolling import flat_populations
from dfo_analysis_engine.vocabulary.place_type import (
    FLOW_ROLE_COLUMNS,
    IDENTITY_KEY_AXES,
    PARTY_ROLES,
    enrichment_role,
)

from harness.agents.host.events import StepSettled
from harness.cards.frames.provenance import BOTH_SIDES_VERBS, summed_stat_var_count
from harness.cards.plan_card.display import plan_words
from harness.cards.plan_card.steps import step_label
from harness.pipeline.evidence.series import series_rank
from harness.pipeline.execution.artifacts import declared_shape, parse_manifest
from harness.pipeline.execution.ledger import RunLedger, store_faults
from harness.pipeline.execution.outcomes import (
    Accepted,
    AnalysisWarning,
    EvidenceRecord,
    RunOutcome,
    StepEnding,
    StepRecord,
)
from harness.pipeline.surface.arguments import step_verbs
from harness.pipeline.surface.frame_columns import FRAME_PARAMETER
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.plan.model.decisions import Decision, ResolvedBy
from harness.plan.model.phrasing import pluralize
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.plan import authored, frame_shapes, stored_plan
from harness.plan.model.requirements import (
    ComparisonRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    JoinRequirement,
    QuotientRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    copy_origins,
)
from harness.plan.search.groups import (
    MembersAnswer,
    mapping,
    members_reading,
    sequence_of_any,
    total_reading,
)
from harness.plan.shapes.rules import PLACE_PHRASE, join_key_pairs
from harness.plan.terms.parties import singular
from harness.plan.terms.records import EvidenceIssueCode, Period, Reduction, SeriesEntity, Severity
from harness.plan.terms.workflow import ReadingSetBy, ResolvedGroup, SelectedSource, WorkflowStep
from harness.plan.terms.workflow import Workflow as PlanWorkflow

logger = logging.getLogger(__name__)


def _upstream_retrievals(
    step_id: str,
    *,
    steps_by_id: dict[str, WorkflowStep],
    retrieval_step_ids: frozenset[str],
    memo: dict[str, frozenset[str]],
) -> frozenset[str]:
    """The retrieval step ids that transitively feed `step_id`, via `WorkflowStep.bindings`.

    A retrieval step (one `Workflow.evidence_bindings` names) feeds itself;
    any other step's set is the union of what feeds each step its own
    bindings point `from_step` at, so a two-hop chain (retrieve ->
    aggregate -> filter) resolves to the one retrieval underneath it,
    and a join resolves to every retrieval either side rests on. Memoized
    per call: a DAG's shared ancestor is walked once per descendant it
    feeds, not once per edge on the path to it.
    """
    if step_id in memo:
        return memo[step_id]
    if step_id in retrieval_step_ids:
        result = frozenset({step_id})
    else:
        step = steps_by_id.get(step_id)
        upstream: set[str] = set()
        for binding in step.bindings.values() if step is not None else ():
            upstream |= _upstream_retrievals(
                binding.from_step,
                steps_by_id=steps_by_id,
                retrieval_step_ids=retrieval_step_ids,
                memo=memo,
            )
        result = frozenset(upstream)
    memo[step_id] = result
    return result


def _carried_frame_parameters(step: WorkflowStep) -> list[str]:
    """The arguments naming the frames whose StatVars `step`'s frame carries:
    `FRAME_PARAMETER`, and the second frame's for a verb that carries both
    sides (`harness.cards.frames.provenance.BOTH_SIDES_VERBS`)."""
    names = [FRAME_PARAMETER]
    if (verb := BOTH_SIDES_VERBS.get(step.tool.name)) is not None:
        names.append(verb.second_frame)
    return names


def _writes_own_stat_var(step: WorkflowStep) -> bool:
    """Whether `step`'s verb writes its result under a StatVar of its own."""
    verb = BOTH_SIDES_VERBS.get(step.tool.name)
    return verb is not None and verb.writes_own_stat_var


def _carried_retrievals(
    step_id: str,
    *,
    steps_by_id: dict[str, WorkflowStep],
    retrieval_step_ids: frozenset[str],
) -> frozenset[str]:
    """The retrieval step ids whose StatVars `step_id`'s frame carries.

    A verb writes the StatVars of the frame bound to `FRAME_PARAMETER`, and
    `join` also those of its right side. `compare`, `sum_of`, `quotient_of`
    and `share_of` each write a StatVar of their own that stands for both
    sides' StatVars, so they carry both too (`_carried_frame_parameters`).
    A subset of `_upstream_retrievals`.
    """
    if step_id in retrieval_step_ids:
        return frozenset({step_id})
    step = steps_by_id.get(step_id)
    if step is None:
        return frozenset()
    carried: set[str] = set()
    for name in _carried_frame_parameters(step):
        if (binding := step.bindings.get(name)) is not None:
            carried |= _carried_retrievals(
                binding.from_step, steps_by_id=steps_by_id, retrieval_step_ids=retrieval_step_ids
            )
    return frozenset(carried)


def _carried_parts(
    step_id: str,
    *,
    steps_by_id: dict[str, WorkflowStep],
    retrieval_step_ids: frozenset[str],
    records: Mapping[str, StepRecord],
    memo: dict[str, frozenset[str]],
) -> tuple[dict[str, int | None], frozenset[str]]:
    """The retrieval steps, and the steps writing a StatVar of their own,
    whose StatVars `step_id`'s frame carries.

    The walk `_carried_retrievals` takes, stopping at each `compare`,
    `sum_of`, `quotient_of` or `share_of` (`_writes_own_stat_var`). The frame
    carries that step's one StatVar, which stands for every StatVar under its
    sides, in place of the retrievals beneath it.

    Each retrieval comes with how many StatVars an analysis call on the way
    to it added up into one (`_summed_input`), or `None` where some path
    reaches it with no such call, since the frame then carries its StatVars
    as retrieved.
    """
    if step_id in retrieval_step_ids:
        return {step_id: None}, frozenset()
    step = steps_by_id.get(step_id)
    if step is None:
        return {}, frozenset()
    if _writes_own_stat_var(step):
        return {}, frozenset({step_id})
    retrievals: dict[str, int | None] = {}
    writers: set[str] = set()
    for name in _carried_frame_parameters(step):
        if (binding := step.bindings.get(name)) is None:
            continue
        if binding.from_step in retrieval_step_ids:
            found: dict[str, int | None] = {
                binding.from_step: _summed_input(
                    step,
                    binding.from_step,
                    steps_by_id=steps_by_id,
                    retrieval_step_ids=retrieval_step_ids,
                    records=records,
                    memo=memo,
                )
            }
        else:
            found, written = _carried_parts(
                binding.from_step,
                steps_by_id=steps_by_id,
                retrieval_step_ids=retrieval_step_ids,
                records=records,
                memo=memo,
            )
            writers |= written
        for retrieval, count in found.items():
            held = retrievals.get(retrieval, count)
            retrievals[retrieval] = None if held is None or count is None else max(held, count)
    return retrievals, frozenset(writers)


def _summed_input(
    step: WorkflowStep,
    retrieval: str,
    *,
    steps_by_id: dict[str, WorkflowStep],
    retrieval_step_ids: frozenset[str],
    records: Mapping[str, StepRecord],
    memo: dict[str, frozenset[str]],
) -> int | None:
    """How many StatVars `step`'s call added up into one where it read the
    retrieval `retrieval` bound to it, or `None` where it added up none.

    dfo-apis states each root it read summed (`StepRecord.stat_vars_summed`)
    under the pair of the rendering it made for the sum, which no retrieval
    holds, so a read is matched to the retrieval by its dataset's `spec_id`
    alone. That match is certain only when `retrieval` is the one input of
    that dataset the call read: no other retrieval of the dataset is bound
    to `step`, and none sits under a derived input, which dfo-apis computes
    again and so reads again. The reads of the dataset must also state one
    count, since a rolling call's anchor roots are read beside its inputs and
    may read the dataset under another selection. Where any of this fails, the
    read is left unmatched.
    """
    record = records.get(step.id)
    retrieved = records.get(retrieval)
    if record is None or retrieved is None:
        return None
    dataset = {retrieved.frame_ref.spec_id, retrieved.presented_ref.spec_id}
    counts = {read.count for read in record.stat_vars_summed if read.spec_id in dataset}
    if len(counts) != 1:
        return None
    others: set[str] = set()
    for binding in step.bindings.values():
        if binding.from_step in retrieval_step_ids:
            if binding.from_step != retrieval:
                others.add(binding.from_step)
        else:
            others |= _upstream_retrievals(
                binding.from_step,
                steps_by_id=steps_by_id,
                retrieval_step_ids=retrieval_step_ids,
                memo=memo,
            )
    if any(
        dataset & {held.frame_ref.spec_id, held.presented_ref.spec_id}
        for other in others
        if (held := records.get(other)) is not None
    ):
        return None
    (count,) = counts
    return count


def _ran(outcome: RunOutcome) -> tuple[StepRecord, ...]:
    """Every step of `outcome`'s run that finished, in the plan's own step order."""
    return outcome.steps if isinstance(outcome, Accepted) else outcome.completed


def presentable_steps(outcome: RunOutcome, *, published: bool = True) -> tuple[StepRecord, ...]:
    """Every finished step of `outcome`'s run whose frame and digest may reach
    the agent, in the plan's own step order. A retrieved (`spec_`) frame is
    always presentable. A derived (`ops_`) frame is presentable only once
    published with its replay recipe (`harness.pipeline.execution.completion`), since an
    unpublished figure is never quoted or charted: an accepted run's are
    when `published` says its run completed, and a stopped run's are when they
    are among its `answers`, whatever `published` says. The answer frames
    (`answer_frames`) and the step summaries `execute` hands back both read
    this one selection."""
    if isinstance(outcome, Accepted) and published:
        return outcome.steps
    shown = frozenset() if isinstance(outcome, Accepted) else outcome.answers.keys()
    return tuple(
        record
        for record in _ran(outcome)
        if record.step_id in shown or not record.frame_ref.spec_id.startswith("ops_")
    )


class AnswerFrame(NamedTuple):
    """One answer frame's two pairs: `presented`, which it is described and
    drawn by (`StepRecord.presented_ref`), and `store`, which the
    materialisation store holds it under (`StepRecord.frame_ref`). They are
    the same pair unless the frame is a retrieval minted with extra columns."""

    presented: FrameRef
    store: FrameRef


def answer_frames(outcome: RunOutcome, *, published: bool = True) -> dict[str, AnswerFrame]:
    """Each terminal frame that stands as an answer, by step id, in the
    workflow's terminal order: each terminal step's on an accepted run
    (`Accepted.results`), and on a stopped run each finished terminal step's
    that passed the same answer check and is published (`answers`,
    `harness.pipeline.execution.run.Run._answer_refusal`), when it is presentable
    (`presentable_steps`, given `published`).

    Each frame comes with both its pairs (`AnswerFrame`): a final retrieval
    minted with extra columns is described and drawn by its manifest's own
    pair, which apis serves, while the store holds it under its
    `frame_ref`, the pair the steps reading it were bound to."""
    records = {record.step_id: record for record in presentable_steps(outcome, published=published)}
    answers = outcome.results if isinstance(outcome, Accepted) else outcome.answers
    return {
        step_id: AnswerFrame(
            presented=records[step_id].presented_ref, store=records[step_id].frame_ref
        )
        for step_id in answers
        if step_id in records
    }


def link_evidence_to_terminal_frames(
    tool_surface: ToolSurface | None,
    outcome: RunOutcome,
    *,
    workflow: PlanWorkflow,
    plan: PlannerPlan | None = None,
    published: bool = True,
) -> None:
    """Link each terminal frame's provenance to every retrieval that feeds it.

    A terminal step is either a bare `get_data` (a plan answering a
    question that asks to see a series names the retrieved frame as its own
    terminal) or an analysis-mcp transform (`aggregate`, `filter`, `join`,
    ...) chained onto one or more `get_data` steps. A transform mints its own
    `ops_` frame identity, distinct from the retrieval's `spec_` one that a recording surface writes
    `harness.cards.frames.provenance.ProvenanceStore` under at manifest time
    (`harness.studio.translate.recording.RecordingSurface._remember_manifest`).
    Without this, `McpExecutor._component_from_lineage` would never find a
    terminal frame's provenance on the approved-plan path.

    A stopped run, or an accepted run whose derived frames are not yet
    `published`, links the terminal frames it hands back (`answer_frames`)
    the same way, from the evidence its finished retrievals recorded, so a
    partial answer's cards keep their sources.

    Attribution is per frame: `_upstream_retrievals` walks each terminal
    step's own `bindings` back to the retrieval(s) under it, so two
    independent branches in the same run (a debt-service step and a
    population step, each aggregated on its own) each link to their own
    source, and a frame fed by several retrievals (a join, a compare, a
    share of two datasets) links to all of them, in `workflow.steps` order.
    The frame's lineage names exactly the sources its card rests on. The
    link also carries the distinct StatVars the terminal step declared its
    frame carries (`StepRecord.stat_var_count`), which the card counts its
    indicators from, and the retrievals and sums whose StatVars the frame
    carries (`_carried_parts`), each sum with the retrievals under it, so a
    summed family's ref counts as the StatVars it sums and a sum's ref as the
    distinct StatVars under its sides, and a quotient's ref the same way.
    It carries the warnings the terminal step's answer raised
    (`StepRecord.warnings`), which hold for the whole frame, so its card
    states them even when the frame's derived manifest does not read back, and for a
    frame of totals the one-year members of the change taken of them (`_frame_warnings`),
    named as `plan` names each change.

    All-or-nothing: a frame with no retrieval under it (a workflow defect), or one whose retrieval
    has no `EvidenceRecord`, is not linked and a warning names it.
    `McpExecutor._component_from_lineage` withholds the card for a frame with no lineage rather than
    state a provenance narrower than the frame has. `link_evidence` is looked up via
    `getattr`, since a bare `ToolSurface` has none.
    """
    link = getattr(tool_surface, "link_evidence", None)
    if link is None:
        return
    retrieval_step_ids = frozenset(binding.step_id for binding in workflow.evidence_bindings)
    steps_by_id = {step.id: step for step in workflow.steps}
    step_order = {step.id: index for index, step in enumerate(workflow.steps)}
    evidence_by_step = {record.step_id: record for record in outcome.evidence}
    records = {record.step_id: record for record in _ran(outcome)}
    stat_var_counts = {step_id: record.stat_var_count for step_id, record in records.items()}
    memo: dict[str, frozenset[str]] = {}
    change_names = _change_names(outcome, plan)
    for step_id, frame in answer_frames(outcome, published=published).items():
        frame_ref = frame.presented
        sources = sorted(
            _upstream_retrievals(
                step_id,
                steps_by_id=steps_by_id,
                retrieval_step_ids=retrieval_step_ids,
                memo=memo,
            ),
            key=lambda source: step_order[source],
        )
        unrecorded = [source for source in sources if source not in evidence_by_step]
        if unrecorded or not sources:
            logger.warning(
                "provenance: frame for step %r not linked; retrieval step(s) without an "
                "evidence record: %s",
                step_id,
                unrecorded or "no retrieval feeds it",
            )
            continue
        carried, writers = _carried_parts(
            step_id,
            steps_by_id=steps_by_id,
            retrieval_step_ids=retrieval_step_ids,
            records=records,
            memo=memo,
        )
        link(
            frame_ref=frame_ref.model_dump(),
            evidence_frame_refs=[
                evidence_by_step[source].frame_ref.model_dump() for source in sources
            ],
            stat_var_count=stat_var_counts.get(step_id),
            carried_frame_refs=[
                evidence_by_step[source].frame_ref.model_dump()
                for source in sources
                if source in carried
            ],
            summed_frame_refs=[
                [
                    evidence_by_step[source].frame_ref.model_dump()
                    for source in sources
                    if source in under
                ]
                for under in (
                    _carried_retrievals(
                        writer, steps_by_id=steps_by_id, retrieval_step_ids=retrieval_step_ids
                    )
                    for writer in sorted(writers, key=step_order.__getitem__)
                )
            ],
            summed_reads=[
                {**evidence_by_step[source].frame_ref.model_dump(), "count": count}
                for source in sources
                if (count := carried.get(source)) is not None
            ],
            warnings=(
                _frame_warnings(records[step_id], outcome, names=change_names)
                if step_id in records
                else []
            ),
        )


async def link_accepted_run(
    tool_surface: ToolSurface | None,
    outcome: Accepted,
    *,
    workflow: PlanWorkflow,
    ledger: RunLedger,
    plan: PlannerPlan | None = None,
    published: bool = True,
) -> None:
    """Link accepted run `outcome`'s terminal frames to their retrievals
    (`link_evidence_to_terminal_frames`, given `published`: false for a run
    whose publication is unfinished, which links only its retrieved
    terminals), once the surface holds the lineage of every `get_data`
    result the run sealed its inputs from (`RunLedger.retrievals`). A run
    computed in another turn or another process left none in this process's
    provenance store, so its frames would otherwise link to nothing. `restore_retrievals` is looked up via
    `getattr`, as `link_evidence` is.

    Raises:
        LedgerUnavailableError: the ledger's store could not be read.
    """
    restore = getattr(tool_surface, "restore_retrievals", None)
    if restore is not None and outcome.run_id is not None:
        async with store_faults(outcome.run_id):
            retrievals = await ledger.retrievals(outcome.run_id)
        await restore(retrievals or [])
    link_evidence_to_terminal_frames(
        tool_surface, outcome, workflow=workflow, plan=plan, published=published
    )


async def store_run_plan(ledger: RunLedger, *, revision: str, plan: PlannerPlan) -> None:
    """Store `plan`, which compiled the work `revision` names, in `ledger`
    before that work's run is admitted, so the turn that completes the run,
    in whichever session it runs, reads its notes (`answer_notes`) from it
    (`stored_run_plan`). A store that cannot take it is logged, and such a
    run completed by a later turn lists no notes."""
    try:
        await ledger.store_plan(revision, plan.model_dump_json())
    except Exception:
        logger.warning(
            "the plan for revision %s could not be stored; a later turn that completes its "
            "run lists no notes",
            revision,
            exc_info=True,
        )


async def stored_run_plan(ledger: RunLedger, *, run_id: str, revision: str) -> PlannerPlan | None:
    """The plan `store_run_plan` stored for `revision`, the work of run
    `run_id`, or `None` when none was stored or this release cannot read it.

    Raises:
        LedgerUnavailableError: the ledger's store could not be read.
    """
    async with store_faults(run_id):
        raw = await ledger.plan(revision)
    return stored_plan(raw if isinstance(raw, str) else None, state_key=f"run plan {revision}")


# The flow axis a recipient's role column sits on (`get_data`'s coverage
# dimensions).
_RECIPIENT_AXIS = "destination"


def _stat_var_totals(
    tool_surface: ToolSurface | None,
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """One sentence per summed family an answer frame carries, over every
    answer frame (`answer_frames`) or only those of `terminals`.

    Walks the retrievals whose StatVars each answer frame carries
    (`_carried_retrievals`, the walk the card counts its indicators by), so
    both sides of a `compare` get their sentence. A retrieval is summed when
    its recorded `get_data` result (`RecordingSurface.retrieval_manifest`,
    looked up via `getattr` like `link_evidence`) names the StatVars
    apis added into the family total
    (`summed_stat_var_count`). The sentence names the family, states that
    count and who set the reading (`_reading_set_by`), and says when the
    figures add up, or are computed from, recipients the question did not
    name (`_totals_across_recipients`). Identical sentences are stated once.
    """
    manifest_of = getattr(tool_surface, "retrieval_manifest", None)
    workflow = plan.workflow
    if manifest_of is None or workflow is None:
        return []
    retrieval_step_ids = frozenset(binding.step_id for binding in workflow.evidence_bindings)
    steps_by_id = {step.id: step for step in workflow.steps}
    step_order = {step.id: index for index, step in enumerate(workflow.steps)}
    requirement_ids = {b.step_id: b.requirement_id for b in workflow.evidence_bindings}
    requirements = {requirement.id: requirement for requirement in plan.evidence_requirements}
    decisions = {decision.slot: decision for decision in plan.decisions}
    evidence_by_step = {record.step_id: record for record in outcome.evidence}
    role_keys_by_step = {record.step_id: record.role_keys for record in _ran(outcome)}
    memo: dict[str, frozenset[str]] = {}
    sentences: list[str] = []
    for terminal_id in answer_frames(outcome):
        if terminals is not None and terminal_id not in terminals:
            continue
        carried = _carried_retrievals(
            terminal_id, steps_by_id=steps_by_id, retrieval_step_ids=retrieval_step_ids
        )
        for retrieval_id in sorted(carried, key=step_order.__getitem__):
            record = evidence_by_step.get(retrieval_id)
            manifest = manifest_of(frame_ref=record.frame_ref.model_dump()) if record else None
            count = summed_stat_var_count(manifest) if manifest is not None else None
            if manifest is None or count is None:
                continue
            source = workflow.source_of(retrieval_id)
            sentence = _total_sentence(
                _family_name(manifest, source),
                count,
                set_by=_reading_set_by(
                    source, requirements.get(requirement_ids[retrieval_id]), decisions
                ),
                across_recipients=_totals_across_recipients(
                    manifest,
                    source,
                    answer_role_keys=role_keys_by_step.get(terminal_id),
                    reads=partial(
                        _members_answer,
                        retrieval_id=retrieval_id,
                        terminal_id=terminal_id,
                        steps_by_id=steps_by_id,
                        retrieval_step_ids=retrieval_step_ids,
                        role_keys_by_step=role_keys_by_step,
                        memo=memo,
                    ),
                ),
            )
            if sentence not in sentences:
                sentences.append(sentence)
    return sentences


def answer_notes(
    tool_surface: ToolSurface | None,
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """The notes on how an answer's figures were computed, over every
    answer frame (`answer_frames`) or only those of `terminals`: first one per
    change that rests on members with a figure in one of its two years alone
    (`_headline_lines`), then one per summed family (`_stat_var_totals`), one
    per named set a retrieval reads
    (`_group_reading_sentences`), one per entity a retrieval left out
    (`_left_out_entity_sentences`), one per window of the user's that a
    series misses part of and one per window a series misses years inside
    (`_short_series_sentences`), one per step that left keys out
    (`_dropped_key_sentences`), one per one-year retrieval when a newer
    year holds data, the year served is not the elected year, or a fuller
    earlier year is named (`_period_notes`), then one per partial or
    projected run of years a retrieval holds or left out (`_held_lines`)."""
    return [
        *_headline_lines(outcome, plan=plan, terminals=terminals),
        *_stat_var_totals(tool_surface, outcome, plan=plan, terminals=terminals),
        *_group_reading_sentences(outcome, plan=plan, terminals=terminals),
        *_left_out_entity_sentences(outcome, plan=plan, terminals=terminals),
        *_short_series_sentences(
            outcome, plan=plan, terminals=terminals, tool_surface=tool_surface
        ),
        *_dropped_key_sentences(outcome, plan=plan, terminals=terminals),
        *_period_notes(tool_surface, outcome, plan=plan, terminals=terminals),
        *_held_lines(tool_surface, outcome, plan=plan, terminals=terminals),
    ]


class _StatedChange(NamedTuple):
    """One change an answer states with its one-year members, and `step`, the step whose
    totals it compares, or the step that states it where no step of the run wrote them."""

    step: str
    change: OneYearChange


def _stated_changes(
    outcome: RunOutcome, terminals: Collection[str] | None = None
) -> list[_StatedChange]:
    """Each change an answer frame's own step says rests on members with a figure in one
    year alone (`AnalysisWarning.changes`), over every answer frame or only those of
    `terminals`, each once."""
    answers = answer_frames(outcome)
    writers = {_pair(record.frame_ref): record.step_id for record in _ran(outcome)}
    stated: list[_StatedChange] = []
    for record in _ran(outcome):
        if record.step_id not in answers or (
            terminals is not None and record.step_id not in terminals
        ):
            continue
        for change in _changes_of(record):
            if all(change != one.change for one in stated):
                stated.append(
                    _StatedChange(writers.get(_pair(change.frame), record.step_id), change)
                )
    return stated


def _changes_of(record: StepRecord) -> list[OneYearChange]:
    return [change for warning in record.warnings for change in warning.changes]


def _pair(ref: FrameRef) -> tuple[str, str]:
    return ref.spec_id, ref.content_version


def _change_names(outcome: RunOutcome, plan: PlannerPlan | None) -> dict[str, str]:
    """What the plan calls the total behind each change of the run's answer, by the
    `spec_id` of its frame: its name on the plan card (`plan_words`), or its step's label,
    which no other step has, where two totals share a name. Empty for an answer that states
    one change."""
    stated = _stated_changes(outcome)
    if plan is None or plan.translation is None or len(stated) < 2:
        return {}
    requirement_of = {
        operation.id: operation.requirement_id for operation in plan.translation.operations
    }
    origins = copy_origins(plan.rolling_copies)
    names = plan_words(plan).names
    totals: dict[str, str] = {}
    for step, change in stated:
        requirement_id = requirement_of.get(step, "")
        requirement_id = origins.get(requirement_id, requirement_id)
        if requirement_id in names:
            totals[change.frame.spec_id] = requirement_id
    shared = Counter(names[requirement_id] for requirement_id in totals.values())
    return {
        spec_id: names[requirement_id]
        if shared[names[requirement_id]] == 1
        else step_label(requirement_id, plan)
        for spec_id, requirement_id in totals.items()
    }


def _headline_lines(
    outcome: RunOutcome, *, plan: PlannerPlan, terminals: Collection[str] | None = None
) -> list[str]:
    """One `headline:` line per change an answer frame says rests on members with a figure
    in one year alone (`one_year_lines`), under the plan's name for it (`_change_names`).
    The reply states it beside the change (`harness.agents.orchestrator.instructions`)."""
    changes = [one.change for one in _stated_changes(outcome, terminals)]
    lines = one_year_lines(changes, names=_change_names(outcome, plan))
    return [f"headline: {line}" for line in lines]


def _frame_warnings(
    record: StepRecord, outcome: RunOutcome, *, names: Mapping[str, str]
) -> list[dict[str, str]]:
    """The warnings a card over `record`'s frame states: those its own answer raised, the
    one on one-year members worded under the plan's `names`. A frame of totals whose own
    answer states none takes it from the steps that take the change of those totals, since
    its card draws the two years side by side."""
    changes = _changes_of(record) or list(
        {
            (change.window_start, change.window_end): change
            for reader in reversed(_ran(outcome))
            for change in _changes_of(reader)
            if change.frame == record.frame_ref
        }.values()
    )
    stated = (
        [
            AnalysisWarning(
                code=ONE_YEAR_MEMBERS,
                severity="warn",
                message=" ".join(one_year_lines(changes, names=names if len(changes) > 1 else {})),
            )
        ]
        if changes
        else []
    )
    others = [warning for warning in record.warnings if warning.code != ONE_YEAR_MEMBERS]
    return [warning.model_dump(mode="json") for warning in (*stated, *others)]


def _period_notes(
    tool_surface: ToolSurface | None,
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """The period note (`common.reading.period_note.period_note`) of each retrieval
    under an answer frame (`_answer_manifests`), each stated once."""
    sentences: list[str] = []
    for manifest in _answer_manifests(tool_surface, outcome, plan=plan, terminals=terminals):
        note = period_note(manifest.get("coverage") or {})
        if note and note not in sentences:
            sentences.append(note)
    return sentences


def _held_lines(
    tool_surface: ToolSurface | None,
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """One data line per partial or projected run of years the retrievals
    under an answer frame (`_answer_manifests`) hold or left out, each run
    once across them (`common.reading.held_note.held_lines`), so a run one retrieval
    drew and another left out is said as drawn. The reply's closing line
    states the run as a sentence (`harness.cards.records.text.held_back_line`), so
    the model reads a line it cannot lift whole. With no recorded
    manifest to read, nothing is said. The closing sentence "The data holds no
    projections." is said only on a turn whose own words asked, so the model
    is not handed it.
    """
    return held_lines(_answer_manifests(tool_surface, outcome, plan=plan, terminals=terminals))


def _answer_manifests(
    tool_surface: ToolSurface | None,
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[Mapping[str, Any]]:
    """The recorded `get_data` manifest of each retrieval under an answer
    frame, over every answer frame (`answer_frames`) or only those of
    `terminals`.

    An answer frame an analysis step wrote has no manifest of its own, so
    the manifest is read from the recorded `get_data` result
    (`RecordingSurface.retrieval_manifest`) of every retrieval that feeds
    it (`_upstream_retrievals`). Retrievals are taken in the plan's step
    order, and a retrieval feeding several answer frames is read once per
    frame; callers state each sentence once.
    """
    manifest_of = getattr(tool_surface, "retrieval_manifest", None)
    workflow = plan.workflow
    if manifest_of is None or workflow is None:
        return []
    retrieval_step_ids = frozenset(binding.step_id for binding in workflow.evidence_bindings)
    steps_by_id = {step.id: step for step in workflow.steps}
    step_order = {step.id: index for index, step in enumerate(workflow.steps)}
    evidence_by_step = {record.step_id: record for record in outcome.evidence}
    memo: dict[str, frozenset[str]] = {}
    manifests: list[Mapping[str, Any]] = []
    for terminal_id in answer_frames(outcome):
        if terminals is not None and terminal_id not in terminals:
            continue
        under = _upstream_retrievals(
            terminal_id, steps_by_id=steps_by_id, retrieval_step_ids=retrieval_step_ids, memo=memo
        )
        for retrieval_id in sorted(under, key=step_order.__getitem__):
            record = evidence_by_step.get(retrieval_id)
            manifest = manifest_of(frame_ref=record.frame_ref.model_dump()) if record else None
            if manifest is not None:
                manifests.append(manifest)
    return manifests


def _group_reading_sentences(
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """How each named set a retrieval under an answer frame binds is read,
    over every answer frame (`answer_frames`) or only those of `terminals`.

    One sentence per set, giving the group's published total
    (`harness.plan.search.groups.total_reading`) or its members
    (`harness.plan.search.groups.members_reading`), each on its own when the answer
    frame keeps the column the group sits on (`_group_column`), added up
    when every step that leaves that column out sums across it
    (`_members_answer`), and computed from them otherwise. Retrievals are
    taken in the plan's step order, and identical sentences are stated once.
    """
    workflow = plan.workflow
    if workflow is None:
        return []
    retrieval_step_ids = frozenset(binding.step_id for binding in workflow.evidence_bindings)
    steps_by_id = {step.id: step for step in workflow.steps}
    step_order = {step.id: index for index, step in enumerate(workflow.steps)}
    role_keys_by_step = {record.step_id: record.role_keys for record in _ran(outcome)}
    memo: dict[str, frozenset[str]] = {}
    sentences: list[str] = []
    for terminal_id in answer_frames(outcome):
        if terminals is not None and terminal_id not in terminals:
            continue
        answer_role_keys = role_keys_by_step.get(terminal_id)
        under = _upstream_retrievals(
            terminal_id, steps_by_id=steps_by_id, retrieval_step_ids=retrieval_step_ids, memo=memo
        )
        for retrieval_id in sorted(under, key=step_order.__getitem__):
            source = workflow.source_of(retrieval_id)
            if source is None:
                continue
            labels = {entity.ref: entity.label for entity in source.entities}
            for group in source.groups:
                column = _group_column(group, role_keys_by_step.get(retrieval_id))
                answer = (
                    None
                    if column is None or answer_role_keys is None
                    else _members_answer(
                        column,
                        retrieval_id=retrieval_id,
                        terminal_id=terminal_id,
                        steps_by_id=steps_by_id,
                        retrieval_step_ids=retrieval_step_ids,
                        role_keys_by_step=role_keys_by_step,
                        memo=memo,
                    )
                )
                without = (
                    ()
                    if column is None
                    else _names_left_out(
                        {column, group.role},
                        source,
                        [
                            steps_by_id[step_id]
                            for step_id in _upstream_steps(terminal_id, steps_by_id=steps_by_id)
                            if retrieval_id
                            in _upstream_retrievals(
                                step_id,
                                steps_by_id=steps_by_id,
                                retrieval_step_ids=retrieval_step_ids,
                                memo=memo,
                            )
                            # A list of the members lacks only those a sum that keeps
                            # them apart leaves out.
                            and (
                                answer is not MembersAnswer.EACH
                                or column in (role_keys_by_step.get(step_id) or ())
                            )
                        ],
                    )
                )
                sentence = total_reading(group, labels) or members_reading(
                    group, answer=answer, without=without
                )
                if sentence is not None and sentence not in sentences:
                    sentences.append(sentence)
    return sentences


def _names_left_out(
    columns: Collection[str], source: SelectedSource, steps: Iterable[WorkflowStep]
) -> tuple[str, ...]:
    """Who the sums among `steps`, all over the retrieval of `source`, leave out of the
    side `columns` name, by the names the plan gives them."""
    names = {node.ref: node.name for node in source.left_out_nodes}
    names |= {entity.ref: entity.label for entity in source.entities if entity.ref not in names}
    entries = [
        mapping(entry) for step in steps for entry in sequence_of_any(step.args.get("leave_out"))
    ]
    refs = [
        str(ref)
        for entry in entries
        if entry.get("column") in columns
        for ref in sequence_of_any(entry.get("values"))
    ]
    return tuple(dict.fromkeys(names.get(ref, ref) for ref in refs))


def _members_answer(
    column: str,
    *,
    retrieval_id: str,
    terminal_id: str,
    steps_by_id: dict[str, WorkflowStep],
    retrieval_step_ids: frozenset[str],
    role_keys_by_step: Mapping[str, tuple[str, ...] | None],
    memo: dict[str, frozenset[str]],
) -> MembersAnswer:
    """How the answer frame of `terminal_id` reads the members `column` of
    retrieval `retrieval_id` holds: a named group's members
    (`_group_reading_sentences`) or every recipient a source reports
    (`_totals_across_recipients`).

    `EACH` when the answer frame keeps `column`. `SUMMED` when every step
    between the two whose input frame carries `column` and whose own frame
    does not is an `aggregate` with `aggregation='sum'`, and there is one.
    `COMBINED` when such a step does anything else (a mean, an extreme, a
    ratio, a rank), when none is found, or when a step's role keys on the
    way are unknown.
    """
    if column in (role_keys_by_step.get(terminal_id) or ()):
        return MembersAnswer.EACH
    summed = False
    for step_id in _upstream_steps(terminal_id, steps_by_id=steps_by_id):
        step = steps_by_id.get(step_id)
        if step is None or step_id in retrieval_step_ids:
            continue
        inputs = [
            binding.from_step
            for binding in step.bindings.values()
            if retrieval_id
            in _upstream_retrievals(
                binding.from_step,
                steps_by_id=steps_by_id,
                retrieval_step_ids=retrieval_step_ids,
                memo=memo,
            )
        ]
        if not inputs:
            continue
        output = role_keys_by_step.get(step_id)
        carried = [role_keys_by_step.get(from_step) for from_step in inputs]
        if output is None or None in carried:
            return MembersAnswer.COMBINED
        if column in output or not any(column in keys for keys in carried if keys is not None):
            continue
        if step.tool.name != "aggregate" or step.args.get("aggregation") != Reduction.SUM:
            return MembersAnswer.COMBINED
        summed = True
    return MembersAnswer.SUMMED if summed else MembersAnswer.COMBINED


def _group_column(group: ResolvedGroup, role_keys: Sequence[str] | None) -> str | None:
    """The column of a retrieval frame carrying `role_keys` that `group` sits on.

    On a flow side (`dfo_analysis_engine.vocabulary.place_type.FLOW_ROLE_COLUMNS`), the frame's one
    party role column on that axis (`PARTY_ROLES`): `financingProvider` on
    the CRS's origin side, `financingExtender` on IATI's. On any other role,
    the frame's one role column besides its type and kind columns. `None`
    when the frame's role keys are unknown, or it carries no such column or
    several.
    """
    if role_keys is None:
        return None
    if group.role in FLOW_ROLE_COLUMNS:
        sides = [
            key
            for key in role_keys
            if key in PARTY_ROLES and IDENTITY_KEY_AXES.get(key) == group.role
        ]
        return sides[0] if len(sides) == 1 else None
    roles = [key for key in role_keys if enrichment_role(key, roles=role_keys) is None]
    return roles[0] if len(roles) == 1 else None


def _answer_evidence(
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[EvidenceRecord]:
    """The evidence of each retrieval under an answer frame (`answer_frames`),
    or only under those of `terminals`, listed per answer frame in the plan's
    step order, so a retrieval under two frames comes twice."""
    return [record for _, record in _terminal_evidence(outcome, plan=plan, terminals=terminals)]


def _terminal_evidence(
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[tuple[str, EvidenceRecord]]:
    """`_answer_evidence`, each record beside the answer frame's step id it
    is listed under."""
    workflow = plan.workflow
    if workflow is None:
        return []
    retrieval_step_ids = frozenset(binding.step_id for binding in workflow.evidence_bindings)
    steps_by_id = {step.id: step for step in workflow.steps}
    step_order = {step.id: index for index, step in enumerate(workflow.steps)}
    evidence_by_step = {record.step_id: record for record in outcome.evidence}
    memo: dict[str, frozenset[str]] = {}
    records: list[tuple[str, EvidenceRecord]] = []
    for terminal_id in answer_frames(outcome):
        if terminals is not None and terminal_id not in terminals:
            continue
        under = _upstream_retrievals(
            terminal_id, steps_by_id=steps_by_id, retrieval_step_ids=retrieval_step_ids, memo=memo
        )
        records.extend(
            (terminal_id, record)
            for retrieval_id in sorted(under, key=step_order.__getitem__)
            if (record := evidence_by_step.get(retrieval_id)) is not None
        )
    return records


def _left_out_entity_sentences(
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """One sentence per entity a retrieval under an answer frame held no
    series for and left out (an `ENTITY_NO_SERIES` among its
    `EvidenceRecord.gaps`, or an `ENTITY_MISSING` warning, which is how a
    run recorded before `ENTITY_NO_SERIES` stored it), over every answer
    frame (`answer_frames`) or only those of `terminals`.

    The sentence names the entity and the years the retrieval holds
    (`EvidenceRecord.window`), in which it has no data. Retrievals are taken
    in the plan's step order (`_answer_evidence`), and identical sentences
    are stated once.
    """
    sentences: list[str] = []
    for record in _answer_evidence(outcome, plan=plan, terminals=terminals):
        window = record.window
        if window is None:
            years = "in the years retrieved"
        elif window.start == window.end:
            years = f"in {window.start}"
        else:
            years = f"from {window.start} to {window.end}"
        for gap in record.gaps:
            if gap.code is not EvidenceIssueCode.ENTITY_NO_SERIES and not (
                gap.code is EvidenceIssueCode.ENTITY_MISSING and gap.severity is Severity.WARNING
            ):
                continue
            sentence = f"{gap.required} has no data {years} and was left out."
            if sentence not in sentences:
                sentences.append(sentence)
    return sentences


# The most short series one note names; it counts the rest.
_SHORT_SERIES_NAMED = 3

# A series by the source the requirement the model wrote that reads it is
# approved to retrieve, its StatVar, and its entities' roles and refs.
type _SeriesKey = tuple[str, str | None, tuple[tuple[str, str], ...]]


class _ShortSeries(NamedTuple):
    """One series a note states: whose it is ("Kenya's"), `None` where one
    of its entities has no label; the measure its requirement reads; how it
    falls short ("ends in 2021"); the verb phrase, plural and singular, a
    count of series short the same way takes; and where it sorts among the
    note's series, largest first (`harness.pipeline.evidence.series.series_rank`)."""

    owner: str | None
    measure: str
    shortfall: str
    counted: tuple[str, str]
    rank: tuple[bool, float, str, tuple[str, ...]]


def _short_series_sentences(
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
    tool_surface: ToolSurface | None = None,
) -> list[str]:
    """One note per window of the user's that series of retrievals under an
    answer frame (`answer_frames`), or only those of `terminals`, miss part
    of, and one per such window whose series miss years inside it.

    A series is read from the `WINDOW_SHORT` and `COVERAGE_GAPS` findings
    among its retrieval's `EvidenceRecord.gaps` and held to the user's
    window (`_users_window`) as the answer frame it is under reads it
    (`_answer_anchors`). Under rolling steps of the frame's, only a series
    their newest period was taken over is stated, so a sibling answer over
    the same retrieval changes neither the window nor the series stated. A
    series reaching across that window is not stated, even where its
    retrieval reads from the first year on record and the series starts
    after it. Missing years are stated only where the retrieval's window
    (`EvidenceRecord.window`) lies inside the user's, since a finding counts
    them without saying which. A series is one StatVar's for one set
    of entities in the source a requirement the model wrote is approved to
    retrieve (`EvidenceBinding.spec_id`), so a series two retrievals of a
    requirement read, or two requirements over one source, is stated once
    (`_short_series_note` words the notes).

    A series ending the year before a partly reported year its retrieval
    holds, in a window ending at that year, is measured against the window
    ending the year before. Its end is not stated, since the line on that
    year (`_held_lines`) already says it is partly reported, and a late start
    still is. The partial
    years are read from the retrieval's recorded `get_data` manifest
    (`incomplete_after`, `_partial_years`) through `tool_surface`.

    A series that lacks one year of its window alone is not stated where a `headline:`
    line of these answer frames names or counts its member as having no figure for that year
    in the same retrieval (`_stated_years`), so a reader is told of it once.
    """
    written = {
        requirement.id: requirement
        for requirement in authored(plan).evidence_requirements
        if isinstance(requirement, DatasetRequirement)
    }
    origins = copy_origins(plan.rolling_copies)
    steps_by_id = {step.id: step for step in plan.workflow.steps} if plan.workflow else {}
    sources: dict[str, str] = {}
    for binding in plan.workflow.evidence_bindings if plan.workflow else ():
        sources.setdefault(binding.requirement_id, binding.spec_id)
    anchors: dict[str, dict[str, _Anchoring]] = {}
    reaches: dict[Period, dict[_SeriesKey, _ShortSeries]] = {}
    holes: dict[Period, dict[_SeriesKey, _ShortSeries]] = {}
    stated = _stated_years(outcome, plan=plan, terminals=terminals)
    manifest_of = getattr(tool_surface, "retrieval_manifest", None)
    for terminal_id, record in _terminal_evidence(outcome, plan=plan, terminals=terminals):
        origin = origins.get(record.requirement_id, record.requirement_id)
        requirement = written.get(origin)
        if requirement is None:
            continue
        partial_years = _partial_years(
            manifest_of(frame_ref=record.frame_ref.model_dump()) if manifest_of else None
        )
        if terminal_id not in anchors:
            anchors[terminal_id] = _answer_anchors(
                outcome, terminal_id=terminal_id, steps_by_id=steps_by_id
            )
        anchoring = anchors[terminal_id].get(record.step_id)
        window = _users_window(
            requirement, record, anchor=anchoring.year if anchoring is not None else None
        )
        for gap in record.gaps:
            if not gap.entities:
                continue
            if anchoring is not None and not anchoring.counts(gap.entities, spec_id=record.spec_id):
                continue
            key = (
                sources.get(origin, origin),
                gap.stat_var,
                tuple((one.role, one.ref) for one in gap.entities),
            )
            owner = _owner_of(gap.entities)
            if gap.code is EvidenceIssueCode.WINDOW_SHORT and isinstance(gap.found, dict):
                reach = Period.model_validate(gap.found)
                measured = window
                if (
                    reach.end == window.end - 1
                    and window.start < window.end
                    and window.end in partial_years(gap.stat_var)
                ):
                    measured = Period(start=window.start, end=window.end - 1)
                if _is_stated(reach, measured, gap.entities, stated.get(record.step_id, ())):
                    continue
                short = _short_reach(reach, measured)
                if short is not None:
                    reaches.setdefault(window, {}).setdefault(
                        key, _ShortSeries(owner, requirement.measure, *short, series_rank(gap))
                    )
            elif (
                gap.code is EvidenceIssueCode.COVERAGE_GAPS
                and record.window is not None
                and window.covers(record.window)
                and isinstance(gap.found, int)
                and isinstance(gap.required, int)
            ):
                missing = gap.required - gap.found
                holes.setdefault(window, {}).setdefault(
                    key,
                    _ShortSeries(
                        owner,
                        requirement.measure,
                        f"has no data for {missing} of its {gap.required} years",
                        ("miss years", "misses years"),
                        series_rank(gap),
                    ),
                )
    return [
        _short_series_note(by_series) for notes in (reaches, holes) for by_series in notes.values()
    ]


class _StatedYear(NamedTuple):
    """The members a `headline:` line says have no figure for `year`, on the role column
    `role`: those in `names`, None for every one. Where `of` is given, the line speaks of
    their figures with one of those entities alone."""

    role: str
    year: int | None
    names: frozenset[str] | None
    of: frozenset[str] | None

    def covers(self, entities: Sequence[SeriesEntity], *, lacked: int) -> bool:
        """Whether the line names or counts the member of `entities`, whose series lacks
        the year `lacked` alone."""
        if lacked != self.year:
            return False
        return any(
            entity.role == self.role
            and (self.names is None or entity.label in self.names)
            and (
                self.of is None
                or any(other.label in self.of for other in entities if other is not entity)
            )
            for entity in entities
        )


def _is_stated(
    reach: Period,
    window: Period,
    entities: Sequence[SeriesEntity],
    stated: Iterable[_StatedYear],
) -> bool:
    """Whether a series of `entities` that reaches `reach` lacks one year of `window` alone,
    and a `headline:` line says so of a member it is of (`_StatedYear.covers`)."""
    lacked = [
        year for year in range(window.start, window.end + 1) if not reach.start <= year <= reach.end
    ]
    return len(lacked) == 1 and any(one.covers(entities, lacked=lacked[0]) for one in stated)


def _stated_years(
    outcome: RunOutcome, *, plan: PlannerPlan, terminals: Collection[str] | None
) -> dict[str, set[_StatedYear]]:
    """The members the `headline:` lines say lack a year, by the step id of every retrieval
    the change's totals read."""
    workflow = plan.workflow
    if workflow is None:
        return {}
    steps_by_id = {step.id: step for step in workflow.steps}
    retrieval_step_ids = frozenset(binding.step_id for binding in workflow.evidence_bindings)
    memo: dict[str, frozenset[str]] = {}
    years: dict[str, set[_StatedYear]] = {}
    for step, change in _stated_changes(outcome, terminals)[:MAX_STATED]:
        said = _years_said(change)
        for retrieval_id in _upstream_retrievals(
            step, steps_by_id=steps_by_id, retrieval_step_ids=retrieval_step_ids, memo=memo
        ):
            years.setdefault(retrieval_id, set()).update(said)
    return years


def _years_said(change: OneYearChange) -> list[_StatedYear]:
    """The members the words for `change` name or count (`one_year_lines`). A role stated
    over several entities names its chief members and counts none. One stated for one change
    covers every member that has a figure in one year alone where it counts others."""
    said: list[_StatedYear] = []
    for role in change.roles:
        if role.entities is not None:
            of = frozenset(role.entities.names) or None
        else:
            of = None if change.entity is None else frozenset({change.entity})
        for missing in role.missing:
            counts_all = role.entities is None and missing.others > 0
            names = None if counts_all else frozenset(one.name for one in missing.members)
            said.append(_StatedYear(role.role, period_year(missing.year), names, of))
    return said


def _partial_years(manifest: Mapping[str, Any] | None) -> Callable[[str | None], set[int]]:
    """The partly reported years a recorded `get_data` `manifest` serves, by
    StatVar: the year each `partial` entry of its `incomplete_after` marks
    from (`common.reading.periods.period_year`), over its `stat_vars`, or over every StatVar
    where it lists none. `dcid:` prefixes are ignored on both sides."""
    entries = [
        (frozenset(_bare(one) for one in entry.get("stat_vars") or ()), year)
        for entry in (manifest or {}).get("incomplete_after") or ()
        if isinstance(entry, Mapping)
        and entry.get("status") == "partial"
        and (year := period_year(entry.get("partial_period"))) is not None
    ]

    def years(stat_var: str | None) -> set[int]:
        bare = _bare(stat_var) if stat_var is not None else None
        return {year for stat_vars, year in entries if not stat_vars or bare in stat_vars}

    return years


def _bare(stat_var: str) -> str:
    return stat_var.removeprefix("dcid:")


class _Anchoring(NamedTuple):
    """How an answer frame's rolling steps read one retrieval: the year of
    the newest period they stand on, and the flat populations it was taken
    over (`AnchorResult.populations`)."""

    year: int
    populations: tuple[Mapping[str, Any], ...]

    def counts(self, entities: Sequence[SeriesEntity], *, spec_id: str) -> bool:
        """Whether the series of `entities` in the retrieval approved for
        `spec_id` is one the newest period was taken over.

        A population keeps the series of its dataset whose entity on each
        column it binds is one of the values bound. A column the series
        holds no entity on, such as a StatVar's own dimension, keeps it,
        since its entities cannot say otherwise."""
        refs = {entity.role: entity.ref for entity in entities}
        for population in self.populations:
            bindings = population.get("bindings")
            if population.get("spec_id") != spec_id or not isinstance(bindings, Mapping):
                continue
            if all(refs[column] in values for column, values in bindings.items() if column in refs):
                return True
        return False


def _answer_anchors(
    outcome: RunOutcome, *, terminal_id: str, steps_by_id: dict[str, WorkflowStep]
) -> dict[str, _Anchoring]:
    """How the rolling steps the answer frame `terminal_id` rests on
    (`_upstream_steps`, `AnchorResult.steps`) read each retrieval they root
    (`AnchorResult.roots`), by its step id: at the earliest of their years
    where groups of them root it, over every population of those groups.

    A retrieval no rolling step of the frame's roots is absent, whatever a
    sibling answer's rolling steps read of it."""
    under = _upstream_steps(terminal_id, steps_by_id=steps_by_id)
    anchorings: dict[str, _Anchoring] = {}
    for anchor in outcome.anchors:
        head = anchor.period[:4]
        if not head.isdigit() or under.isdisjoint(anchor.steps):
            continue
        populations = tuple(
            flat_populations(
                population for population in anchor.populations if isinstance(population, dict)
            )
        )
        for root in anchor.roots:
            held = anchorings.get(root)
            anchorings[root] = (
                _Anchoring(int(head), populations)
                if held is None
                else _Anchoring(min(held.year, int(head)), (*held.populations, *populations))
            )
    return anchorings


def _users_window(
    requirement: DatasetRequirement, record: EvidenceRecord, *, anchor: int | None
) -> Period:
    """The years `requirement` asks of `record`'s retrieval: its period as
    the model wrote it, ending, where that end is open (`period_end_open`),
    at the newest year the run read. That is the `anchor` year of the
    answer's rolling steps the retrieval roots, where it roots any, and
    otherwise the newest year the retrieval holds (`EvidenceRecord.window`)."""
    period = requirement.period
    if not requirement.period_end_open:
        return period
    if anchor is not None:
        end = anchor
    elif record.window is not None:
        end = record.window.end
    else:
        return period
    return Period(start=period.start, end=max(end, period.start))


def _short_reach(reach: Period, window: Period) -> tuple[str, tuple[str, str]] | None:
    """How a series reaching over `reach` falls short of `window`, with the
    verb phrase a count of series short that way takes, or `None` where it
    reaches across `window`."""
    if reach.covers(window):
        return None
    if reach.start <= window.start:
        return f"ends in {reach.end}", (f"end before {window.end}", f"ends before {window.end}")
    if reach.end >= window.end:
        return f"starts in {reach.start}", (
            f"start after {window.start}",
            f"starts after {window.start}",
        )
    years = str(reach.start) if reach.start == reach.end else f"{reach.start} to {reach.end}"
    return f"covers only {years}", (
        f"start after {window.start} and end before {window.end}",
        f"starts after {window.start} and ends before {window.end}",
    )


def _owner_of(entities: Sequence[SeriesEntity]) -> str | None:
    """Whose series `entities` hold, as a sentence names them ("Germany's"),
    or `None` where one of them has no label."""
    labels = [entity.label for entity in entities]
    if None in labels:
        return None
    name = " and ".join(label for label in labels if label is not None)
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def _short_series_note(short: Mapping[_SeriesKey, _ShortSeries]) -> str:
    """The note naming up to `_SHORT_SERIES_NAMED` of the series `short`
    holds, the largest first (`_ShortSeries.rank`), and counting the rest by
    how they fall short, the most common way first ("30 other series start
    after 2015, and 20 other series end before 2023"). A lone series past
    the cap that can be named is named, so a count is only ever of two or
    more series that could be named.

    A series is named by its owner, and by its measure as well where
    `short` holds series of several sources. One with no owner, or one whose
    name another series shares, as each StatVar's series of one entity in
    one source does, is counted. Where every series counted is one owner's
    in one source, they differ by StatVar alone, so they are counted as
    that owner's indicators ("2 of Kenya's indicators end before 2024"),
    the noun the plan counts a family's StatVars in.
    """
    several = len({source for source, _, _ in short}) > 1
    ranked = sorted(short.items(), key=lambda item: item[1].rank)
    names = [
        None
        if one.owner is None
        else f"{one.owner} series for {one.measure}"
        if several
        else f"{one.owner} series"
        for _, one in ranked
    ]
    shared = Counter(names)
    named: list[str] = []
    rest: dict[_SeriesKey, _ShortSeries] = {}
    for name, (key, one) in zip(names, ranked, strict=True):
        if name is not None and shared[name] == 1 and len(named) < _SHORT_SERIES_NAMED:
            named.append(f"{name} {one.shortfall}")
        else:
            rest[key] = one
    name_of = dict(zip((key for key, _ in ranked), names, strict=True))
    if len(rest) == 1 and (last := name_of[next(iter(rest))]) is not None and shared[last] == 1:
        # One series past the cap is named too: "1 other series" would hide a
        # name the note holds.
        named.append(f"{last} {rest.popitem()[1].shortfall}")
    owners = {one.owner for one in rest.values()}
    sources = {source for source, _, _ in rest}
    if len(owners) == 1 and len(sources) == 1 and None not in owners and len(rest) > 1:
        counted = f"of {owners.pop()} indicators"
    else:
        counted = "other series" if named else "series"
    parts = list(named)
    for (many, once), count in Counter(one.counted for one in rest.values()).most_common():
        parts.append(f"1 {counted} {once}" if count == 1 else f"{count} {counted} {many}")
    return f"{joined(parts)}."


def _dropped_key_sentences(
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """The sentences for each step under an answer frame that left keys out
    of its result (`StepRecord.dropped_key_count`,
    `StepRecord.right_dropped_key_count`), over every answer frame
    (`answer_frames`) or only those of `terminals`.

    A keyed `quotient_of` or `share_of` drops each numerator key it has
    nothing to divide by, a `join` each entity of either side that matches
    in no period, a paired `compare` or `sum_of` each member of either side
    with no partner or no shared period, and every step reading such a
    frame, a `rank` among them, works over the keys that remain. So the
    walk covers every step an answer frame rests on (`_upstream_steps`), in
    the plan's step order.
    Identical sentences are stated once.
    """
    workflow = plan.workflow
    if workflow is None:
        return []
    dropped = [
        record
        for record in _ran(outcome)
        if record.dropped_key_count or record.right_dropped_key_count
    ]
    if not dropped:
        return []
    steps_by_id = {step.id: step for step in workflow.steps}
    sentences: list[str] = []
    for terminal_id in answer_frames(outcome):
        if terminals is not None and terminal_id not in terminals:
            continue
        under = _upstream_steps(terminal_id, steps_by_id=steps_by_id)
        for record in dropped:
            if record.step_id not in under:
                continue
            for sentence in _step_dropped_key_sentences(record, plan):
                if sentence not in sentences:
                    sentences.append(sentence)
    return sentences


def _upstream_steps(step_id: str, *, steps_by_id: dict[str, WorkflowStep]) -> frozenset[str]:
    """`step_id` and every step that transitively feeds it, via `WorkflowStep.bindings`."""
    found: set[str] = set()
    pending = [step_id]
    while pending:
        current = pending.pop()
        if current in found:
            continue
        found.add(current)
        if (step := steps_by_id.get(current)) is not None:
            pending.extend(binding.from_step for binding in step.bindings.values())
    return frozenset(found)


def _step_dropped_key_sentences(record: StepRecord, plan: PlannerPlan) -> list[str]:
    """The sentences for the keys step `record` left out, in the plan's own
    words where the step's requirement gives them.

    A step carries out the operation it is named for (`WorkflowStep.id`),
    and that operation names its requirement. A join's sentences name its
    keys by their roles (`_join_key_noun`) and each side by its measure,
    with one sentence for the left side's entities and one for the right's.
    A `compare` or `sum_of` that pairs its sides member by member (`on`)
    drops the members of each side with no partner or no shared period, so
    it too gets one sentence per side, its keys counted as entries and each
    side named by what tells the two apart (`_paired_side_names`): a
    comparison's left side is its `subtrahend`, as `harness.pipeline.translation.mechanical`
    sends it. A quotient or share
    names its keys by its `axis` and what it divides by by its denominator's
    measure.
    """
    operations = plan.translation.operations if plan.translation is not None else ()
    requirement_id = next(
        (operation.requirement_id for operation in operations if operation.id == record.step_id),
        None,
    )
    requirements = {requirement.id: requirement for requirement in plan.evidence_requirements}
    requirement = requirements.get(requirement_id or "")
    if isinstance(requirement, JoinRequirement):
        left = _measure_under(requirement.left_id, requirements)
        right = _measure_under(requirement.right_id, requirements)
        noun = _join_key_noun(requirement, plan)
        return [
            _unmatched_key_sentence(count, noun=noun, held=held, lacking=lacking)
            for count, held, lacking in (
                (record.dropped_key_count, left, right),
                (record.right_dropped_key_count, right, left),
            )
            if count
        ]
    if isinstance(requirement, ComparisonRequirement | SumOfRequirement):
        sides = (
            (requirement.subtrahend, requirement.minuend)
            if isinstance(requirement, ComparisonRequirement)
            else (requirement.left, requirement.right)
        )
        left, right = _paired_side_names(*sides, requirements=requirements)
        return [
            _unmatched_key_sentence(
                count, noun="entry", held=held, lacking=lacking, other="the other side"
            )
            for count, held, lacking in (
                (record.dropped_key_count, left, right),
                (record.right_dropped_key_count, right, left),
            )
            if count
        ]
    if not record.dropped_key_count:
        return []
    if isinstance(requirement, QuotientRequirement | ShareOfRequirement):
        axis = requirement.axis
        divisor = _measure_under(requirement.denominator.input_id, requirements)
    else:
        axis = divisor = None
    return [_dropped_key_sentence(record.dropped_key_count, axis, divisor)]


def _paired_side_names(
    left: RequirementSide,
    right: RequirementSide,
    *,
    requirements: Mapping[str, EvidenceRequirement],
) -> tuple[str | None, str | None]:
    """What tells the two sides of a paired step apart, for
    `_unmatched_key_sentence`: each side's measure when the measures differ,
    else each side's entity before the measure they share when the entities
    differ ("United States grants"), or each side's entity alone when neither
    states a measure, else `None` for both, so the sentence names the other
    side by position. A measure only one side states names no pair of sides
    alike, so it falls to position too."""
    measures = [_measure_under(side.input_id, requirements) for side in (left, right)]
    if measures[0] and measures[1] and measures[0] != measures[1]:
        return measures[0], measures[1]
    if measures[0] == measures[1] and left.entity and right.entity and left.entity != right.entity:
        named = [
            f"{side.entity} {measure}" if measure else side.entity
            for side, measure in zip((left, right), measures, strict=True)
        ]
        return named[0], named[1]
    return None, None


def _measure_under(
    requirement_id: str, requirements: Mapping[str, EvidenceRequirement]
) -> str | None:
    """The measure of the dataset requirement `requirement_id` reads, through
    any filter or aggregate, which keep their dataset's measure. `None` when
    the walk reaches no dataset requirement."""
    requirement = requirements.get(requirement_id)
    while requirement is not None and not isinstance(requirement, DatasetRequirement):
        requirement = requirements.get(getattr(requirement, "input_id", None) or "")
    return requirement.measure if requirement is not None else None


def _dropped_key_sentence(count: int, axis: str | None, divisor: str | None) -> str:
    """The sentence for `count` keys a quotient or share left out: how many,
    of which role when the plan names one (`axis`), and that each had
    nothing to divide by, named by its measure when the plan states one
    (`divisor`).

    A key is left out when the denominator holds no entry for it, none in a
    period the key reports, or, for a quotient, only zeros where it does,
    and the one wording is true of all three.

    The role phrase is the planner's own word and is not inflected: it
    qualifies "entry" or "entries", which carries the number.
    """
    noun = "entry" if count == 1 else "entries"
    subject = f"{count:,} {axis} {noun}" if axis else f"{count:,} {noun}"
    lacked = f"no {divisor} figure to divide by" if divisor else "no figure to divide by"
    verb = "was" if count == 1 else "were"
    return f"{subject} had {lacked} and {verb} left out."


def _join_key_noun(requirement: JoinRequirement, plan: PlannerPlan) -> str:
    """What one key of the join `requirement` is, in the plan's role words.
    It is the role of each key pair the planner joins the two sides on
    (`harness.plan.shapes.rules.join_key_pairs`, over `harness.plan.model.plan.frame_shapes`),
    as the left side names it, or "country" for a place stating none.

    One pair gives its role ("country", "donor"), two or more give the
    roles joined as a pair or a combination ("donor and recipient pair").
    The planner refuses a join with no pair.
    """
    shapes = frame_shapes(plan)
    pairs = join_key_pairs(shapes[requirement.left_id].roles, shapes[requirement.right_id].roles)
    words = [singular(PLACE_PHRASE if role.role is None else role.role) for role, _ in pairs]
    if len(words) == 1:
        return words[0]
    joint = "pair" if len(words) == 2 else "combination"
    return f"{', '.join(words[:-1])} and {words[-1]} {joint}"


def _unmatched_key_sentence(
    count: int,
    *,
    noun: str,
    held: str | None,
    lacking: str | None,
    other: str = "the other side of the join",
) -> str:
    """The sentence for `count` keys of one side of a join or a paired
    calculation that matched in no period: how many, named by `noun`
    (`_join_key_noun` for a join), and that the other side holds no figure
    for any year their side holds one, named by each side's measure
    (`lacking`, `held`) when the plan states both, else by `other`.

    A key is left out when the other side holds no row for it, holds it
    only in other years, or a filter on the other side removed it, and the
    one wording is true of all three. A key both sides hold in years that
    never overlap counts on each side, and each side's sentence is true.
    """
    subject = f"{count:,} {noun if count == 1 else pluralize(noun)}"
    own, covers = ("its", "it covers") if count == 1 else ("their", "they cover")
    verb = "was" if count == 1 else "were"
    if held and lacking:
        had = f"had no {lacking} figure for the same year as {own} {held}"
    else:
        had = f"had no figure on {other} for any year {covers}"
    return f"{subject} {had} and {verb} left out."


def _family_name(manifest: Mapping[str, Any], source: SelectedSource | None) -> str:
    """The name narration gives a summed family: the name apis gave the
    family (`summed_stat_var_label`), else the name of its source."""
    label = manifest.get("summed_stat_var_label")
    if isinstance(label, str) and label:
        return label
    if source is not None and source.provenance_label:
        return source.provenance_label
    return parse_manifest(manifest).citation.text


def _totals_across_recipients(
    manifest: Mapping[str, Any],
    source: SelectedSource | None,
    *,
    answer_role_keys: tuple[str, ...] | None,
    reads: Callable[[str], MembersAnswer],
) -> MembersAnswer | None:
    """How the answer combines recipients of a summed retrieval the question did not name.

    `reads` (`_members_answer` for the retrieval and the answer frame) says
    how the answer reads a role column of the retrieval's frame. The answer
    combines recipients when the frame carries a role column on the
    recipient axis (its declared `role_keys`, each placed on its axis by the
    manifest's coverage dimensions) that the answer does not keep, and the
    source resolves no recipient, so the frame held every recipient the
    source reports. `None` when it keeps them, and when either frame's role
    keys are unknown.
    """
    _rows, role_keys, _stat_var_count = declared_shape(manifest)
    if role_keys is None or answer_role_keys is None:
        return None
    if source is not None and any(entity.role == _RECIPIENT_AXIS for entity in source.entities):
        return None
    for dimension in parse_manifest(manifest).coverage.dimensions:
        if dimension.axis != _RECIPIENT_AXIS or dimension.label not in role_keys:
            continue
        answer = reads(dimension.label)
        if answer is not MembersAnswer.EACH:
            return answer
    return None


def _reading_set_by(
    source: SelectedSource | None,
    requirement: EvidenceRequirement | None,
    decisions: Mapping[str, Decision],
) -> ResolvedBy | ReadingSetBy | None:
    """Who set a summed retrieval's reading, when narration names them.

    `ReadingSetBy.RULE` when the compiler applied the source's default
    (`harness.plan.search.families.default_reading`); `ResolvedBy.USER` when the
    requirement cites a decision the user settled that fixes the reading.
    `None` when the planner read it off the question, which needs no
    mention.
    """
    if source is not None and source.stat_var_reading_set_by is ReadingSetBy.RULE:
        return ReadingSetBy.RULE
    slots = requirement.decision_ids if requirement is not None else ()
    cited = (decisions[slot] for slot in slots if slot in decisions)
    if any(
        decision.resolved_by is ResolvedBy.USER
        and decision.fixes is not None
        and decision.fixes.stat_vars is not None
        for decision in cited
    ):
        return ResolvedBy.USER
    return None


def _total_sentence(
    name: str,
    count: int,
    *,
    set_by: ResolvedBy | ReadingSetBy | None,
    across_recipients: MembersAnswer | None,
) -> str:
    """The sentence stated for one summed family.

    `count` is the StatVars apis summed, named indicators as the card's
    attribution names them. It describes the family, so it stays true of
    figures a later filter or verb drew from the sum. `across_recipients`
    is how the answer combines recipients the question did not name
    (`_totals_across_recipients`), `None` when it does not.
    """
    sentence = (
        f"the figures for {quoted_value(name, cap=False)} are the sum of {count:,} indicators."
    )
    if set_by is ReadingSetBy.RULE:
        sentence = f"By default, {sentence}"
    elif set_by is ResolvedBy.USER:
        sentence = f"As you asked, {sentence}"
    else:
        sentence = sentence[0].upper() + sentence[1:]
    if across_recipients is MembersAnswer.SUMMED:
        sentence += (
            " They include regional and unallocated flows as well as flows to individual countries."
        )
    elif across_recipients is MembersAnswer.COMBINED:
        sentence += (
            " They are computed from regional and unallocated flows as well as flows to "
            "individual countries."
        )
    return sentence


def settled_steps(
    workflow: PlanWorkflow, endings: Iterable[StepEnding], *, run_id: str | None
) -> list[StepSettled]:
    """A `StepSettled` for each of `endings` of run `run_id`, in `workflow`'s
    step order, each naming its step's tool and the verb it computes
    (`step_verbs`), as the step's progress reports do. The `execute` node
    emits them once its run is over, and `harness.graph.nodes.resume` once it has
    carried a run on."""
    tools = {step.id: step.tool.name for step in workflow.steps}
    verbs = step_verbs(workflow)
    order = {step_id: index for index, step_id in enumerate(tools)}
    return [
        StepSettled(
            step_id=ending.step_id,
            tool=tools.get(ending.step_id, ""),
            verb=verbs.get(ending.step_id, tools.get(ending.step_id, "")),
            complete=ending.status == "finished",
            failure=None if ending.terms is None else dict(ending.terms),
            called=ending.called,
            result=ending.result,
            duration_ms=ending.duration_ms,
            run_id=run_id,
        )
        for ending in sorted(endings, key=lambda ending: order.get(ending.step_id, len(order)))
    ]
