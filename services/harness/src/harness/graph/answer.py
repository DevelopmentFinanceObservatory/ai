"""What a plan's run says about its answer: its answer frames, the retrievals each rests on, and the
notes on how the figures were computed.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import (
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from typing import Any, NamedTuple

from common.materialisation.frame_ref import FrameRef
from common.mcp.warning_audience import ONE_YEAR_MEMBERS
from common.reading.lists import joined
from common.reading.one_year import MAX_STATED, OneYearChange, one_year_lines
from common.reading.periods import period_year
from dfo_analysis_engine.spec.rolling import flat_populations
from dfo_analysis_engine.vocabulary.place_type import (
    FLOW_ROLE_COLUMNS,
    IDENTITY_KEY_AXES,
    PARTY_ROLES,
    enrichment_role,
)

from harness.agents.host.events import StepSettled
from harness.cards.frames.provenance import BOTH_SIDES_VERBS
from harness.cards.plan_card.display import plan_words
from harness.cards.plan_card.steps import step_label
from harness.pipeline.compilation.rolling import called_for
from harness.pipeline.evidence.series import series_rank
from harness.pipeline.execution.ledger import RunLedger, store_faults
from harness.pipeline.execution.outcomes import (
    Accepted,
    AnalysisWarning,
    EvidenceRecord,
    RunOutcome,
    StepEnding,
    StepRecord,
    ends_the_run,
)
from harness.pipeline.surface.arguments import step_verbs
from harness.pipeline.surface.frame_columns import FRAME_PARAMETER
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.plan.model.phrasing import pluralize
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.plan import authored, frame_shapes, plan_origins, stored_plan
from harness.plan.model.requirements import (
    ComparisonRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    JoinRequirement,
    QuotientRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
)
from harness.plan.search.groups import (
    MembersAnswer,
    mapping,
    members_reading,
    sequence_of_any,
    total_reading,
)
from harness.plan.shapes.rules import PLACE_PHRASE, join_key_pairs
from harness.plan.terms.operations import Operation, OperationKind
from harness.plan.terms.parties import singular
from harness.plan.terms.records import (
    EvidenceIssueCode,
    Period,
    Reduction,
    SeriesEntity,
    Severity,
    key_phrases,
)
from harness.plan.terms.workflow import ResolvedGroup, SelectedSource, WorkflowStep
from harness.plan.terms.workflow import Workflow as PlanWorkflow

logger = logging.getLogger(__name__)


def _upstream_retrievals(
    step_id: str,
    *,
    steps_by_id: dict[str, WorkflowStep],
    retrieval_step_ids: frozenset[str],
    memo: dict[str, frozenset[str]],
) -> frozenset[str]:
    """The retrieval step ids that transitively feed `step_id`. `memo` walks a shared ancestor once."""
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
    """The arguments naming the frames whose `StatVar`s `step`'s frame has. Some verbs keep both
    sides.
    """
    names = [FRAME_PARAMETER]
    if (verb := BOTH_SIDES_VERBS.get(step.tool.name)) is not None:
        names.append(verb.second_frame)
    return names


def _writes_own_stat_var(step: WorkflowStep) -> bool:
    verb = BOTH_SIDES_VERBS.get(step.tool.name)
    return verb is not None and verb.writes_own_stat_var


def _carried_retrievals(
    step_id: str,
    *,
    steps_by_id: dict[str, WorkflowStep],
    retrieval_step_ids: frozenset[str],
) -> frozenset[str]:
    """The retrieval step ids whose `StatVar`s `step_id`'s frame has, a subset of
    `_upstream_retrievals`.

    `compare`, `sum_of`, `quotient_of` and `share_of` write one `StatVar` that stands for both
    sides' `StatVar`s, so they carry both.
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
) -> dict[str, int | None]:
    """The retrieval steps whose `StatVar`s `step_id`'s frame has, stopping at a step that writes
    its result under a new `StatVar`.

    Each comes with how many `StatVar`s an analysis call on the way added up into one, or `None`
    where some path reaches it with no such call, since the frame then carries its `StatVar`s as
    retrieved.
    """
    if step_id in retrieval_step_ids:
        return {step_id: None}
    step = steps_by_id.get(step_id)
    if step is None or _writes_own_stat_var(step):
        return {}
    retrievals: dict[str, int | None] = {}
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
            found = _carried_parts(
                binding.from_step,
                steps_by_id=steps_by_id,
                retrieval_step_ids=retrieval_step_ids,
                records=records,
                memo=memo,
            )
        for retrieval, count in found.items():
            held = retrievals.get(retrieval, count)
            retrievals[retrieval] = None if held is None or count is None else max(held, count)
    return retrievals


def _summed_input(
    step: WorkflowStep,
    retrieval: str,
    *,
    steps_by_id: dict[str, WorkflowStep],
    retrieval_step_ids: frozenset[str],
    records: Mapping[str, StepRecord],
    memo: dict[str, frozenset[str]],
) -> int | None:
    """How many `StatVar`s `step`'s call added up into one where it read `retrieval`, or `None`.

    dfo-apis states a summed read under a rendering no retrieval has, so a read is matched by
    `spec_id` alone. That is certain only when `retrieval` is the one input of that dataset the call
    read, and the dataset's reads state one count, since a rolling call's anchor roots may read it
    under another selection. Otherwise the read is left unmatched.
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
    return outcome.steps if isinstance(outcome, Accepted) else outcome.completed


def presentable_steps(outcome: RunOutcome, *, published: bool = True) -> tuple[StepRecord, ...]:
    """Every finished step whose frame and digest may reach the agent, in the plan's step order.

    A retrieved frame always may. A computed one may only once it is published, since an unpublished
    figure is never quoted or charted: on an accepted run when `published`, on a stopped run when it
    is among its `answers`. A run ended by a stop about the run itself shows its `answers` alone,
    since it can end before its retrievals were checked against the approval.
    """
    if isinstance(outcome, Accepted) and published:
        return outcome.steps
    shown = frozenset() if isinstance(outcome, Accepted) else outcome.answers.keys()
    unchecked = not isinstance(outcome, Accepted) and any(
        ends_the_run(stop) for stop in (outcome, *outcome.also_stopped)
    )
    return tuple(
        record
        for record in _ran(outcome)
        if record.step_id in shown or (record.tool.name == "get_data" and not unchecked)
    )


class AnswerFrame(NamedTuple):
    """`presented` is what an answer frame is described and drawn by, `store` what the
    materialisation store has it under. They differ only for a retrieval minted with extra
    columns.
    """

    presented: FrameRef
    store: FrameRef


def answer_frames(outcome: RunOutcome, *, published: bool = True) -> dict[str, AnswerFrame]:
    """Each presentable terminal frame that stands as an answer, by step id, in the workflow's
    terminal order. A stopped run's are its finished terminal steps that passed the same answer
    check.
    """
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
    """Link each answer frame's provenance to every retrieval that feeds it, and to no other, so its
    card names exactly the sources it rests on. A transform mints a new frame identity, under
    which the surface recorded no provenance.

    All or nothing: a frame with no retrieval under it, or one whose retrieval has no
    `EvidenceRecord`, is not linked and a warning names it. Its card is then withheld, which is
    better than a provenance narrower than the frame has.

    `link_evidence` is looked up via `getattr`, since a bare `ToolSurface` has none.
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
        carried = _carried_parts(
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
            source_names=[
                {**evidence_by_step[source].frame_ref.model_dump(), "ref": ref, "label": label}
                for source in sources
                if (named := workflow.source_of(source)) is not None
                and (ref := named.provenance_ref)
                and (label := named.provenance_label)
            ],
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
    """Link accepted run `outcome`'s terminal frames once the surface has the lineage of every
    retrieval in the ledger. A run computed in another turn or process left none in this
    process's provenance store.

    With `published` false only the retrieved terminals are linked. Raises `LedgerUnavailableError`
    when the store cannot be read.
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
    """Store `plan` before its run is admitted, so a later turn that completes the run can read its
    notes. A store that cannot take it is logged, and that turn then lists no notes.
    """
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
    """The plan stored for `revision`, or `None` when none was stored or this release cannot read
    it. Raises `LedgerUnavailableError` when the store cannot be read.
    """
    async with store_faults(run_id):
        raw = await ledger.plan(revision)
    return stored_plan(raw if isinstance(raw, str) else None, state_key=f"run plan {revision}")


def answer_notes(
    tool_surface: ToolSurface | None,
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """The notes on how an answer's figures were computed, over every answer frame or only those of
    `terminals`. No note reads `tool_surface`.
    """
    return [
        *_headline_lines(outcome, plan=plan, terminals=terminals),
        *_years_beside_lines(outcome, plan=plan, terminals=terminals),
        *_group_reading_sentences(outcome, plan=plan, terminals=terminals),
        *_left_out_entity_sentences(outcome, plan=plan, terminals=terminals),
        *_short_series_sentences(outcome, plan=plan, terminals=terminals),
        *_dropped_key_sentences(outcome, plan=plan, terminals=terminals),
        *_side_year_sentences(outcome, plan=plan, terminals=terminals),
    ]


class _StatedChange(NamedTuple):
    step: str
    change: OneYearChange


def _stated_changes(
    outcome: RunOutcome, terminals: Collection[str] | None = None
) -> list[_StatedChange]:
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
    """What the plan calls the total behind each change, by the `spec_id` of its frame. Empty for an
    answer that states one change.
    """
    stated = _stated_changes(outcome)
    if plan is None or plan.translation is None or len(stated) < 2:
        return {}
    requirement_of = {
        operation.id: operation.requirement_id for operation in plan.translation.operations
    }
    origins = plan_origins(plan)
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
    """One `headline:` line per change that rests on members with a figure in one year alone."""
    changes = [one.change for one in _stated_changes(outcome, terminals)]
    lines = one_year_lines(changes, names=_change_names(outcome, plan))
    return [f"headline: {line}" for line in lines]


def _frame_warnings(
    record: StepRecord, outcome: RunOutcome, *, names: Mapping[str, str]
) -> list[dict[str, str]]:
    """The warnings a card over `record`'s frame states, the one on one-year members worded under
    the plan's `names`.

    A frame of totals that states none takes it from the presentable steps that take the change of
    those totals, since its card draws the two years side by side.
    """
    changes = _changes_of(record) or list(
        {
            (change.window_start, change.window_end): change
            for reader in reversed(presentable_steps(outcome))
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


def _years_beside(
    workflow: PlanWorkflow, step_id: str, evidence: Mapping[str, EvidenceRecord]
) -> str | None:
    """The line on the years around the one a retrieval serves, or `None` where `evidence` does not
    show that it still serves that year: a dataset of the latest year moves on after planning.
    """
    source, record = workflow.source_of(step_id), evidence.get(step_id)
    if source is None or source.coverage_window is None or record is None or record.window is None:
        return None
    return source.years_beside if record.window.end == source.coverage_window.end else None


def _narrows(operation: Operation) -> bool:
    return operation.kind == OperationKind.FILTER or bool(getattr(operation, "without", ()))


def _years_beside_lines(
    outcome: RunOutcome, *, plan: PlannerPlan, terminals: Collection[str] | None = None
) -> list[str]:
    """The `years:` line of each retrieval that an answer frame reads whole. A step that leaves
    members out hides those beneath it, since the counts are the dataset's. Where several
    retrievals state one, each names its step on the plan card.
    """
    workflow = plan.workflow
    if workflow is None or plan.translation is None:
        return []
    operations = {operation.id: operation for operation in plan.translation.operations}
    narrowed = {step_id for step_id, operation in operations.items() if _narrows(operation)}
    steps_by_id = {
        step.id: step.model_copy(update={"bindings": {}}) if step.id in narrowed else step
        for step in workflow.steps
    }
    under = {
        step_id
        for terminal_id in answer_frames(outcome)
        if terminals is None or terminal_id in terminals
        for step_id in _upstream_steps(terminal_id, steps_by_id=steps_by_id)
    }
    evidence = {record.step_id: record for record in outcome.evidence}
    found = {
        step.id: line
        for step in workflow.steps
        if step.id in under and (line := _years_beside(workflow, step.id, evidence)) is not None
    }
    if len(found) < 2:
        return list(found.values())
    origins = plan_origins(plan)
    lines = []
    for step_id, line in found.items():
        requirement_id = operations[step_id].requirement_id if step_id in operations else step_id
        name = step_label(origins.get(requirement_id, requirement_id), plan)
        lines.append(f"years: {name}: {line.removeprefix('years: ')}")
    return lines


def _group_reading_sentences(
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """One sentence per named set a retrieval under an answer frame binds, saying whether it is read
    as the group's published total or as its members, each apart, added up, or computed from.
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
                            # A list of the members lacks only those left out by a sum that keeps
                            # them apart.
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
    """The names the plan gives those whom the sums among `steps` leave out of the side `columns`
    name.
    """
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
    """How the answer frame reads the members in `column` of a retrieval.

    `SUMMED` only when every step on the way that leaves `column` out is an `aggregate` with
    `aggregation='sum'`, and there is one. `COMBINED` when such a step does anything else, when none
    is found, or when a step's role keys on the way are unknown.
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
    """The column of a retrieval frame that `group` sits on, or `None` when the role keys are
    unknown or no column or several fit.

    On a flow side it is the frame's one party role column on that axis, which differs by source:
    `financingProvider` on the CRS's origin side, `financingExtender` on IATI's.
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
    return [record for _, record in _terminal_evidence(outcome, plan=plan, terminals=terminals)]


def _terminal_evidence(
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[tuple[str, EvidenceRecord]]:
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
    """One sentence per entity a retrieval under an answer frame had no series for.

    A run recorded before the `ENTITY_NO_SERIES` gap existed stored it as an `ENTITY_MISSING`
    warning, so both are read.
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


_SHORT_SERIES_NAMED = 3

type _SeriesKey = tuple[str, str | None, tuple[tuple[str, str], ...]]


class _ShortSeries(NamedTuple):
    """One series a note states. `owner` is `None` where one of its entities has no label, and the
    verb phrase is for a count of series short the same way.
    """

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
) -> list[str]:
    """One note per window of the user's that series under an answer frame miss part of, and one per
    window whose series miss years inside it.

    Under rolling steps only a series their newest period was taken over is stated, so a sibling
    answer over the same retrieval changes nothing. Missing years are stated only where the
    retrieval's window lies inside the user's, since a finding counts them without saying which. A
    series two requirements read from one source is stated once, and one whose lone missing year a
    `headline:` line already states is left out.
    """
    written = {
        requirement.id: requirement
        for requirement in authored(plan).evidence_requirements
        if isinstance(requirement, DatasetRequirement)
    }
    origins = plan_origins(plan)
    sources: dict[str, str] = {}
    for binding in plan.workflow.evidence_bindings if plan.workflow else ():
        sources.setdefault(binding.requirement_id, binding.spec_id)
    # A summed retrieval's record names the sum's dataset, and a population the one approved.
    approved = {
        binding.step_id: binding.spec_id
        for binding in (plan.workflow.evidence_bindings if plan.workflow else ())
    }
    anchors: dict[str, dict[str, _Anchoring]] = {}
    reaches: dict[Period, dict[_SeriesKey, _ShortSeries]] = {}
    holes: dict[Period, dict[_SeriesKey, _ShortSeries]] = {}
    stated = _stated_years(outcome, plan=plan, terminals=terminals)
    for terminal_id, record in _terminal_evidence(outcome, plan=plan, terminals=terminals):
        origin = origins.get(record.requirement_id, record.requirement_id)
        requirement = written.get(origin)
        if requirement is None:
            continue
        if terminal_id not in anchors:
            anchors[terminal_id] = _answer_anchors(
                outcome, terminal_id=terminal_id, workflow=plan.workflow
            )
        anchoring = anchors[terminal_id].get(record.step_id)
        window = _users_window(
            requirement, record, anchor=anchoring.year if anchoring is not None else None
        )
        for gap in record.gaps:
            if not gap.entities:
                continue
            if anchoring is not None and not anchoring.counts(
                gap.entities, spec_id=approved.get(record.step_id, record.spec_id)
            ):
                continue
            key = (
                sources.get(origin, origin),
                gap.stat_var,
                tuple((one.role, one.ref) for one in gap.entities),
            )
            owner = _owner_of(gap.entities)
            if gap.code is EvidenceIssueCode.WINDOW_SHORT and isinstance(gap.found, dict):
                reach = Period.model_validate(gap.found)
                if _is_stated(reach, window, gap.entities, stated.get(record.step_id, ())):
                    continue
                short = _short_reach(reach, window)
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
    """The members a `headline:` line says have no figure for `year`. `names` is `None` for every
    member. With `of`, the line speaks of their figures with one of those entities alone.
    """

    role: str
    year: int | None
    names: frozenset[str] | None
    of: frozenset[str] | None

    def covers(self, entities: Sequence[SeriesEntity], *, lacked: int) -> bool:
        """Whether the line names or counts the member of `entities`, whose series lacks the year
        `lacked` alone.
        """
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
    lacked = [
        year for year in range(window.start, window.end + 1) if not reach.start <= year <= reach.end
    ]
    return len(lacked) == 1 and any(one.covers(entities, lacked=lacked[0]) for one in stated)


def _stated_years(
    outcome: RunOutcome, *, plan: PlannerPlan, terminals: Collection[str] | None
) -> dict[str, set[_StatedYear]]:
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
    """The members the words for `change` name or count, which must match `one_year_lines`. A role
    stated over several entities names its chief members and counts none.
    """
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


def _bare(stat_var: str) -> str:
    return stat_var.removeprefix("dcid:")


class _Anchoring(NamedTuple):
    """How an answer frame's rolling steps read one retrieval: the year of their newest period and
    the populations it was taken over.
    """

    year: int
    populations: tuple[Mapping[str, Any], ...]

    def counts(self, entities: Sequence[SeriesEntity], *, spec_id: str) -> bool:
        """Whether the newest period was taken over the series of `entities`.

        A bound column the series has no entity on, such as a `StatVar`'s dimension, keeps the
        series, since its entities cannot say otherwise.
        """
        refs = {entity.role: entity.ref for entity in entities}
        for population in self.populations:
            bindings = population.get("bindings")
            if population.get("spec_id") != spec_id or not isinstance(bindings, Mapping):
                continue
            if all(refs[column] in values for column, values in bindings.items() if column in refs):
                return True
        return False


def _answer_anchors(
    outcome: RunOutcome, *, terminal_id: str, workflow: PlanWorkflow | None
) -> dict[str, _Anchoring]:
    """How the answer frame's calls read each retrieval they root, by step id: at the earliest of
    their years, over all their populations. A retrieval that only a sibling answer's rolling
    steps root is absent.
    """
    under = frozenset[str]() if workflow is None else called_for(workflow, terminal_id)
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
    """The years `requirement` asks of the retrieval. An open end is the `anchor` year where the
    answer's rolling steps root it, else the newest year it has. A dataset of the latest year is
    asked for the one year it has.
    """
    period = requirement.period
    if requirement.period_latest and record.window is not None:
        return Period(start=record.window.end, end=record.window.end)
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
    """How a series over `reach` falls short of `window`, with the verb phrase for a count of such
    series, or `None` where it reaches across.
    """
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
    """Whose series these are ("Uganda and Germany"), or `None` where an entity has no label."""
    labels = [entity.label for entity in entities]
    if None in labels:
        return None
    return " and ".join(label for label in labels if label is not None)


def _of_owner(owner: str, noun: str) -> str:
    """A label with a comma takes no possessive: "the series for education, no further detail
    given,".
    """
    if "," in owner:
        return f"the {noun} for {owner},"
    return f"{owner}' {noun}" if owner.endswith("s") else f"{owner}'s {noun}"


def _short_series_note(short: Mapping[_SeriesKey, _ShortSeries]) -> str:
    """The note naming up to `_SHORT_SERIES_NAMED` series, the largest first, and counting the rest
    by how they fall short.

    A series with no owner, or with a name another series shares, is counted. Where every counted
    series is one owner's in one source they differ by `StatVar` alone, so they are counted as that
    owner's indicators.
    """
    several = len({source for source, _, _ in short}) > 1
    ranked = sorted(short.items(), key=lambda item: item[1].rank)
    names = [
        None
        if one.owner is None
        else _of_owner(one.owner, "series") + (f" for {one.measure}" if several else "")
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
        # "1 other series" would hide a name the note has.
        named.append(f"{last} {rest.popitem()[1].shortfall}")
    owners = {one.owner for one in rest.values()}
    sources = {source for source, _, _ in rest}
    if len(owners) == 1 and len(sources) == 1 and None not in owners and len(rest) > 1:
        counted = f"of {_of_owner(str(owners.pop()), 'indicators')}"
    else:
        counted = "other series" if named else "series"
    parts = list(named)
    for (many, once), count in Counter(one.counted for one in rest.values()).most_common():
        parts.append(f"1 {counted} {once}" if count == 1 else f"{count} {counted} {many}")
    note = f"{joined(parts)}."
    return f"The {note.removeprefix('the ')}" if note.startswith("the ") else note


def _dropped_key_sentences(
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """The sentences for each step an answer frame rests on that left keys out.

    Every upstream step counts, since a step reading such a frame, a `rank` among them, works over
    the keys that remain.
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


def _side_year_sentences(
    outcome: RunOutcome,
    *,
    plan: PlannerPlan,
    terminals: Collection[str] | None = None,
) -> list[str]:
    """The sentence for each answer frame that is also a side of another answer's calculation and
    counted from another latest year than it.
    """
    if plan.workflow is None:
        return []
    steps_by_id = {step.id: step for step in plan.workflow.steps}
    years = {step: anchor.period for anchor in outcome.anchors for step in anchor.steps}
    counted = [step_id for step_id in answer_frames(outcome) if step_id in years]
    requirements = {requirement.id: requirement for requirement in plan.evidence_requirements}
    operations = plan.translation.operations if plan.translation is not None else ()
    named = {operation.id: operation.requirement_id for operation in operations}
    sentences: list[str] = []
    for whole in counted:
        under = _upstream_steps(whole, steps_by_id=steps_by_id) - {whole}
        for side in counted:
            if side not in under or years[side] == years[whole]:
                continue
            if terminals is not None and not {side, whole}.intersection(terminals):
                continue
            measure = _measure_under(named.get(side) or "", requirements) or "one side"
            sentences.append(
                f"On its own, {measure} counts its latest year as {years[side]}, and the "
                f"calculation that uses it counts {years[whole]}, so its own figures are not "
                "the ones in the calculation."
            )
    return list(dict.fromkeys(sentences))


def _upstream_steps(step_id: str, *, steps_by_id: dict[str, WorkflowStep]) -> frozenset[str]:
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
    """The sentences for the keys step `record` left out, in the plan's words where its requirement
    gives them.

    A join and a paired `compare` or `sum_of` get one sentence per side. A comparison's left side is
    its `subtrahend`, as `harness.pipeline.translation.mechanical` sends it.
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
        axis = joined(key_phrases(requirement.axis))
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
    """What tells the two sides of a paired step apart: their measures, or their entities where the
    measures do not differ. `None` for both where neither does, so the sentence names the other
    side by position.
    """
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
    """The measure of the dataset requirement `requirement_id` reads, through any filter or
    aggregate, which keep it.
    """
    requirement = requirements.get(requirement_id)
    while requirement is not None and not isinstance(requirement, DatasetRequirement):
        requirement = requirements.get(getattr(requirement, "input_id", None) or "")
    return requirement.measure if requirement is not None else None


def _dropped_key_sentence(count: int, axis: str | None, divisor: str | None) -> str:
    """The sentence for `count` keys a quotient or share left out.

    A key is left out when the denominator has no entry for it, none in a period the key reports,
    or, for a quotient, only zeros there, and the wording must be true of all three. `axis` is the
    planner's word and is not inflected.
    """
    noun = "entry" if count == 1 else "entries"
    subject = f"{count:,} {axis} {noun}" if axis else f"{count:,} {noun}"
    lacked = f"no {divisor} figure to divide by" if divisor else "no figure to divide by"
    verb = "was" if count == 1 else "were"
    return f"{subject} had {lacked} and {verb} left out."


def _join_key_noun(requirement: JoinRequirement, plan: PlannerPlan) -> str:
    """What one key of the join is, in the role words of the left side, or "country" for a place
    stating none. The planner refuses a join with no pair.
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
    """The sentence for `count` keys of one side that matched in no period.

    A key is left out when the other side has no row for it, has it only in other years, or a filter
    removed it, and the wording must be true of all three. A key both sides have in years that never
    overlap counts on each side.
    """
    subject = f"{count:,} {noun if count == 1 else pluralize(noun)}"
    own, covers = ("its", "it covers") if count == 1 else ("their", "they cover")
    verb = "was" if count == 1 else "were"
    if held and lacking:
        had = f"had no {lacking} figure for the same year as {own} {held}"
    else:
        had = f"had no figure on {other} for any year {covers}"
    return f"{subject} {had} and {verb} left out."


def settled_steps(
    workflow: PlanWorkflow,
    endings: Iterable[StepEnding],
    *,
    run_id: str | None,
    evidence: Iterable[EvidenceRecord] = (),
) -> list[StepSettled]:
    """A `StepSettled` for each of `endings`, in `workflow`'s step order."""
    tools = {step.id: step.tool.name for step in workflow.steps}
    verbs = step_verbs(workflow)
    order = {step_id: index for index, step_id in enumerate(tools)}
    held = {record.step_id: record for record in evidence}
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
            years_beside=_years_beside(workflow, ending.step_id, held),
        )
        for ending in sorted(endings, key=lambda ending: order.get(ending.step_id, len(order)))
    ]
