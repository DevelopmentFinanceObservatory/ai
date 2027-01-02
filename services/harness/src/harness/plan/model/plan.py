"""The plan object: method specification, control surface, and record in one.

A `Plan` states the question, each `Decision` the planner made (or proposed)
with the alternatives it considered and who resolved it, and the
`EvidenceRequirement`s those decisions fix. A dataset requirement is evidence
for a calculation the plan states -- the series a retrieved result rests on,
stated in fields code can check a retrieved frame against -- and every
calculation is itself a typed requirement (aggregate, growth, comparison,
rank, share of, quotient of, join, filter), citing the decisions that fixed it, if any
were weighed, and naming the requirements it reads. Once a plan states
requirements, every decision has to be cited by at least one of them, which
is how the plan shows what each decision is for.

A plan is filled in stages, and every stage returns a new instance. The
planner records the question, the decisions and the requirements, leaving a
`DRAFT`. The translator's `Translation` -- the operations that resolve the
requirements -- and the `Workflow` the compiler builds from it arrive together
through `with_translation`, which is what moves a `DRAFT` to
`PENDING_APPROVAL`, the first status the user sees. That workflow is what the
executor runs.

Every model here is a `StrictModel`: frozen, and closed to fields it does not
declare. A revision is therefore a value. `plan_revision` hashes one,
`approve` records that hash on the plan, and `start_execution` refuses a plan
whose content no longer matches what was approved.

`Plan.amend()` returns a new `Plan` with `version` incremented, so the original
stays in the record and a reviewer can reconstruct what changed. An amendment
is a patch. It names the decisions and requirements that change, by `slot` and
by `id`, and carries forward every item it does not mention. `removed_decisions`
and `removed_evidence_requirements` are the deletion channel, since an item
absent from a patch means unchanged. Whether a given revision amends at all is
`harness.agents.planner.submit.held.resolve_intent`'s call. A call that states the
version it amends routes through `amend()`, and its own `question` is held to the
one already recorded.
"""

from __future__ import annotations

import logging
import weakref
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from types import MappingProxyType
from typing import Annotated, Any, cast

from common.canonical import canonical_digest
from common.reading.lists import listed_first
from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET, revision_content
from pydantic import Field, ValidationError, field_validator, model_validator

from harness.plan.checks.references import (
    AnswerMode,
    AskRoleDroppedError,
    LostSide,
    ShareWholeUnstatedError,
    WholeIsItsMemberError,
    WholeSum,
)
from harness.plan.model.asks import AskBreakdown, ServedYears
from harness.plan.model.decisions import (
    MAX_REQUIREMENT_CAVEATS,
    Decision,
    DecisionFixes,
    PlanStatus,
    ResolvedBy,
    ScopeWords,
    UnreadablePickError,
    check_population_claims_are_cited,
    check_requirements_honour_their_decisions,
    content_digest,
    is_code_written,
    is_scope_choice,
    is_search_pin,
    pin_slot_moves,
)
from harness.plan.model.proof import mismatches
from harness.plan.model.requirements import (
    MAX_DECLINES,
    MAX_PLAN_ASKS,
    MAX_PLAN_DECISIONS,
    MAX_PLAN_REQUIREMENTS,
    TERMINAL_REQUIREMENTS,
    AggregateRequirement,
    AskAnswer,
    ComparisonRequirement,
    DatasetRequirement,
    Decline,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    FirstYear,
    GrowthRequirement,
    HistorySplit,
    JoinRequirement,
    MoneyShare,
    OneYearRead,
    PartyTotalsCopy,
    PeriodLicence,
    PeriodReductionGap,
    QuotientRequirement,
    RankRequirement,
    ResultScopeGap,
    RollingCopy,
    SearchUnit,
    ShareCopy,
    ShareOfRequirement,
    SumOfRequirement,
    UnsupportedOperation,
    UnsupportedPlanError,
    YearsHeld,
    admitted_among,
    among_members,
    check_asks_accounted,
    check_exclusions_fixed,
    check_references,
    check_rolling_reads_open_periods,
    check_rolling_years_agree,
    check_wholes_name_their_parts,
    comparison_shape,
    copy_origins,
    divides_change,
    growth_shape,
    inputs_of,
    is_dataset,
    keeps_licence,
    licence_for,
    no_refs,
    on_side,
    one_year_followed,
    opened_role,
    operand_roles,
    origin_of,
    party_totals_split,
    party_totals_unsplit,
    pools_across,
    quotient_of_shape,
    rank_shape,
    reading,
    reject_repeats,
    requirement_digest,
    requirement_readings,
    requirement_roots,
    requirements_behind,
    rolling_groups,
    rolling_reads,
    rolling_years,
    rolls,
    same,
    share_amounts,
    share_of_shape,
    share_split,
    share_unsplit,
    side_dataset,
    side_entities,
    stated_newest,
    sum_of_shape,
    upstream,
    whole_and_part,
    whole_history_split,
    whole_on_source,
    whole_read,
    whole_reading,
    whole_side,
    whole_sums_made,
    wholes_as_read,
    with_whole_sums,
    without_whole_sums,
    years_reduced,
)
from harness.plan.model.text import (
    COMBINED_PHRASES,
    MAX_ASK_CHARS,
    MAX_FIRST_SERVED,
    MAX_HELD_REQUIREMENTS,
    MAX_NAMED_YEARS,
    MAX_PLAN_RECORD_CHARS,
    MAX_QUESTION_CHARS,
    MAX_SHARE_COPIES,
    MODEL_AUTHORED,
    READER_PHRASES,
    Restatement,
    aggregate_shape,
    anchored_over,
    check_asks_across_years,
    join_shape,
    moved,
    naming_origins,
    patched,
    serialised_chars,
)
from harness.plan.search.answer import block_source, pin_block_held_back
from harness.plan.search.groups import named_by_part
from harness.plan.shapes.roles import (
    anchor_misses,
    filtered,
    level_filter,
    place_role,
    retrieved,
    year_filter,
    years_run_out,
)
from harness.plan.shapes.rules import FrameShape, RoleDimension, ShapeVerb, role_named, roles_named
from harness.plan.shapes.rules import rejects as shape_rejects
from harness.plan.terms.licence import Licence, include_for
from harness.plan.terms.operations import Translation
from harness.plan.terms.parties import (
    COUNTRY,
    BreakdownWord,
    PartyRole,
    across_party,
    flow_word,
    same_party,
)
from harness.plan.terms.records import (
    DenominatorScope,
    EntityIn,
    MemberIn,
    OpenPeriodFault,
    Period,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    Predicate,
    RankAmong,
    RequirementRefusedError,
    RollingIssue,
    RollingPlanError,
    StatVarReading,
    StrictModel,
    key_phrases,
    warn_left_out,
)
from harness.plan.terms.workflow import SelectedSource, Workflow

logger = logging.getLogger(__name__)


def _keeps_word(dimension: RoleDimension, word: BreakdownWord) -> bool:
    """Whether an output's role `dimension` holds one row per member of the party an ask's `by` names as `word`.

    A party word is kept by a dimension on its side of the flow
    (`harness.plan.terms.parties.same_party`), and by no place, since the plan
    cannot tell which side of a flow a place stands for. `country` is kept by
    the places a measure is about, unless the dimension is one place named
    alone, and by a dimension `recipient` is kept by. A breakdown's dimension
    holds a classification's codes and keeps no word.
    """
    if dimension.breakdown:
        return False
    if word == COUNTRY and dimension.place and not dimension.single:
        return True
    return dimension.role is not None and same_party(flow_word(word), dimension.role)


def roles_not_kept(
    plan: Plan, *, read_whole: Mapping[int, Collection[BreakdownWord]] = MappingProxyType({})
) -> dict[int, tuple[BreakdownWord, ...]]:
    """Each ask of `plan.ask_breakdowns` whose answer drops a party it breaks down by, with those parties.

    An output keeps a party when a role dimension of its shape does
    (`_keeps_word`), since the frame then holds one row per
    member: a dataset requirement's `across`, or its entities named with
    that role, or with none for `country`, carried to the output as the
    shape algebra carries it
    (`frame_shapes`). An output is one flow, with one party on each side,
    so side decides. `read_whole` holds the parties of an ask read as one set's
    figure, a region's or a group's, which no output keeps: a plan names a set and
    a country alike, and admission tells them apart by the pinned sources
    (`harness.agents.planner.submit.pins.sets_read_whole`). The
    parties of one ask are one result, so an answer keeps the breakdown when
    one of its outputs keeps every party at once; an output per party keeps
    none of the pairs. Otherwise the parties dropped are the ones the output
    keeping the most of them lacks, the first such output on a tie: the
    shortest way to an output that keeps them all. An ask `answered` does
    not answer keeps none.
    """
    if not plan.ask_breakdowns:
        return {}
    shapes = frame_shapes(plan)
    outputs = {answer.ask: answer.outputs for answer in plan.answered}
    dropped: dict[int, tuple[BreakdownWord, ...]] = {}
    for breakdown in plan.ask_breakdowns:
        answers = outputs.get(breakdown.ask, ())
        whole = read_whole.get(breakdown.ask, ())
        if missing := _nearest_answer(shapes, answers, breakdown.by, whole)[1]:
            dropped[breakdown.ask] = missing
    return dropped


def _nearest_answer(
    shapes: Mapping[str, FrameShape],
    outputs: Sequence[str],
    by: tuple[BreakdownWord, ...],
    whole: Collection[BreakdownWord] = (),
) -> tuple[str | None, tuple[BreakdownWord, ...]]:
    """The one of `outputs` keeping the most parties of `by`, the first on a tie, with those
    it lacks, a party in `whole` among them. With no output, `None` and every party."""
    lacking = [
        (
            output,
            tuple(
                word
                for word in by
                if word in whole
                or not any(_keeps_word(dimension, word) for dimension in shapes[output].roles)
            ),
        )
        for output in outputs
    ]
    return min(lacking, key=lambda each: len(each[1]), default=(None, by))


def _losses(plan: Plan, dropped: Collection[int]) -> dict[int, LostSide]:
    """Where the answer to each ask of `dropped` loses a party: the requirement under the
    output nearest to keeping them all (`_nearest_answer`) that keeps none of its rows apart
    by a word one of its inputs does (`_keeps_word`), and those words. The one nearest the
    reads, since a step after it has no such party left to keep. An ask is left out where no
    requirement loses one."""
    shapes = frame_shapes(plan)
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    outputs = {answer.ask: answer.outputs for answer in plan.answered}

    def losing(requirement_id: str, words: Sequence[BreakdownWord]) -> LostSide | None:
        inputs = inputs_of(by_id[requirement_id])
        if found := next((lost for i in inputs if (lost := losing(i, words)) is not None), None):
            return found
        lost = tuple(
            word
            for word in words
            if any(_keeps_word(role, word) for i in inputs for role in shapes[i].roles)
            and not any(_keeps_word(role, word) for role in shapes[requirement_id].roles)
        )
        return LostSide(requirement_id, lost) if lost else None

    found: dict[int, LostSide] = {}
    for breakdown in plan.ask_breakdowns:
        if breakdown.ask not in dropped:
            continue
        output, missing = _nearest_answer(shapes, outputs.get(breakdown.ask, ()), breakdown.by)
        if output is not None and (lost := losing(output, missing)) is not None:
            found[breakdown.ask] = lost
    return found


def check_asks_keep_their_parties(
    plan: Plan, *, read_whole: Mapping[int, Collection[BreakdownWord]] = MappingProxyType({})
) -> None:
    """Reject a plan whose answer to an ask drops a party the ask breaks down by.

    Each breakdown names an ask the brief lists, once. An answered ask whose
    answer drops a party, or keeps its parties only in separate outputs
    (`roles_not_kept`), needs a `BREAKDOWN_NOT_KEPT`
    decline naming it, since a decline under another code names another part
    of the ask. Without one the plan raises `AskRoleDroppedError`. `Plan` validation
    knows no `read_whole`; admission checks again with it.
    """
    asks, breakdowns = plan.asks, plan.ask_breakdowns
    numbers = [breakdown.ask for breakdown in breakdowns]
    if unlisted := sorted(set(numbers) - set(range(len(asks)))):
        raise ValueError(f"the brief lists {len(asks)} asks; no breakdown of ask {unlisted!r}")
    reject_repeats([str(number) for number in numbers], what="ask breakdown")
    exempt = {
        decline.ask_ref
        for decline in plan.declined
        if decline.code is UnsupportedOperation.BREAKDOWN_NOT_KEPT
    }
    answer_numbers = {answer.ask for answer in plan.answered}
    dropped = {
        number: roles
        for number, roles in roles_not_kept(plan, read_whole=read_whole).items()
        if number in answer_numbers and number not in exempt
    }
    if dropped:
        together = {
            breakdown.ask: breakdown.by
            for breakdown in breakdowns
            if breakdown.ask in dropped and len(breakdown.by) > 1
        }
        lost_at = _losses(plan, dropped)
        raise AskRoleDroppedError(asks=asks, dropped=dropped, together=together, lost_at=lost_at)


def check_wholes_span_their_totals(
    plan: Plan,
    *,
    refs: Callable[[DatasetRequirement | None, Entity], frozenset[str]] = no_refs,
    admitting: bool = False,
    previous: Plan | None = None,
) -> None:
    """Reject a share or quotient whose denominator, on a party its ask totals across, names the numerator's members alone.

    An ask's `over` (`AskBreakdown.over`) is a party its answer totals
    across, as "the share of ODA to Kenya from the United States" totals
    across donors, so a share_of or quotient_of computing that answer, as
    an output of the ask or upstream of one, divides by a whole spanning
    that party. When every entity its denominator names on that side is one
    its numerator names, the whole holds the numerator's members alone and
    the result divides the member by itself, whatever source each side
    reads: the United States' ODA to Kenya over a total naming the United
    States and Kenya. A denominator naming no entity on that side keeps it
    open or reads a source's total, and one naming another entity there
    too, as G7 beside Germany or the United Kingdom beside the United
    States, holds a whole the user may have named; neither is refused. A
    share keyed by that party and pooled across it divides each member by
    the members' total, a whole spanning more than any one member once it
    holds two, so only a pool of one is refused. A share pooling its own
    axis from one side is checked by `_pools_one_member`.

    A share keyed by `axis` and pooled across it totals across that axis
    whatever its ask states, so the axis is checked as an ask's party: each
    donor's share of ODA to Kenya over a whole naming the United States
    alone on the donor side is the United States over itself.

    A share or quotient states the parties its own denominator totals across
    in its `over`, each checked as the ask's are, so the United States'
    share of ODA to Kenya stating `donor` is held to every donor even where
    its ask was handed with no party totalled across. Admission requires
    that statement wherever the ask's `over` is empty
    (`check_shares_state_their_whole`).

    The share's own `over` and its pooled `axis` are checked only when
    `admitting`, and only for the shares and quotients the plan adds or
    changes against `previous`, the plan it amends. `Plan` validation checks
    the ask's `over` alone, so a plan stored before these checks, such as a
    donor-keyed pool of one under an ask over no party, still loads, and an
    amendment leaving its shares as stored is admitted.
    An ask listing a party in `by` is answered by an output keeping it
    (`check_asks_keep_their_parties`), which an unkeyed share does not.

    Each entity is compared by the graph refs `refs` resolves it to, given
    the dataset requirement its side reads, `None` through any other kind,
    and by its name where either entity of a pair resolves none
    (`among_members`). `Plan` validation resolves none (`no_refs`), so it
    compares names as the plan writes them, and an alias, or a group on one
    side beside its members on the other, is not seen there.
    `harness.agents.planner.submit.chain.admit` checks again with the refs each side's pinned
    source resolves its names to, so "United States" and "United States of
    America" compare equal when both resolve to one ref. The requirements
    are those the model wrote (`authored`), so a refusal names its ids.

    Raises:
        WholeIsItsMemberError: For the first such share or quotient.
    """
    over = _asks_over(plan)
    if not over and not admitting:
        return
    written = authored(plan).evidence_requirements
    by_id = {requirement.id: requirement for requirement in written}
    stored = _stored_requirements(previous)
    for answer in plan.answered:
        for requirement in _answering_shares(answer, by_id):
            own = (
                (*(requirement.over or ()), *_pooled_axis(requirement))
                if admitting and stored.get(requirement.id) != requirement
                else ()
            )
            words = tuple(dict.fromkeys((*over.get(answer.ask, ()), *own)))
            if not words:
                continue
            numerator = side_entities(by_id, requirement.numerator)
            denominator = side_entities(by_id, requirement.denominator)
            numerator_dataset = side_dataset(by_id, requirement.numerator.input_id)
            dataset = side_dataset(by_id, requirement.denominator.input_id)
            for word in words:
                held = [(entity, refs(dataset, entity)) for entity in on_side(denominator, word)]
                part = [
                    (entity, refs(numerator_dataset, entity)) for entity in on_side(numerator, word)
                ]
                if not held or not all(among_members(one, part) for one in held):
                    continue
                # A pool's members are every ref its entities resolve to, a
                # group counting each of its members, and the names that resolve none.
                members = {ref for _, found in held for ref in found} | {
                    entity.name for entity, found in held if not found
                }
                if len(members) > 1 and pools_across(requirement, word):
                    continue
                raise WholeIsItsMemberError(
                    requirement_id=requirement.id,
                    ask=answer.ask,
                    ask_text=plan.asks[answer.ask],
                    party=word,
                    denominator_id=requirement.denominator.input_id
                    if dataset is None
                    else dataset.id,
                    named={entity.name for entity, _ in held},
                )


def check_shares_state_their_whole(plan: Plan, *, previous: Plan | None = None) -> None:
    """Reject a share or quotient answering an ask that totals across no party whose `over` is unset.

    The ask's `over` (`AskBreakdown.over`) is the orchestrator's statement
    of the parties an answer totals across, and a share's own `over` the
    planner's. Where the first is empty, the second is the only statement
    `check_wholes_span_their_totals` can hold the share's whole to: the
    United States' share of ODA to Kenya handed with no ask over donors,
    and US ODA to Kenya on both sides, divides the United States by itself
    unless the share states `donor`. A share by measure, as health ODA
    within all ODA to one donor and recipient, states an empty `over`. A
    share keyed by `axis` states its whole by that key, pooled across it or
    per member of it, a share of a whole (`DatasetRequirement.whole_of`) by
    the whole's axis, and one pooling its own axis from one side is checked
    by `_pools_one_member`; none of them needs `over`.

    Admission runs it on each plan it records
    (`harness.agents.planner.submit.chain.admit`). `Plan` validation does
    not, so a plan stored before shares stated `over` still loads. An
    amendment of such a plan (`previous`) is held to it only for the
    shares and quotients it adds or changes, so one leaving them as stored
    is admitted.

    Raises:
        ShareWholeUnstatedError: For the first such share or quotient.
    """
    over = _asks_over(plan)
    by_id = {requirement.id: requirement for requirement in authored(plan).evidence_requirements}
    stored = _stored_requirements(previous)
    for answer in plan.answered:
        if over.get(answer.ask):
            continue
        for requirement in _answering_shares(answer, by_id):
            if (
                requirement.over is None
                and stored.get(requirement.id) != requirement
                and not _states_its_whole(requirement, by_id)
            ):
                raise ShareWholeUnstatedError(
                    requirement_id=requirement.id, ask=answer.ask, ask_text=plan.asks[answer.ask]
                )


def _stored_requirements(previous: Plan | None) -> dict[str, EvidenceRequirement]:
    """The requirements the model wrote in `previous`, the plan an amendment changes, by id; empty without one."""
    if previous is None:
        return {}
    return {requirement.id: requirement for requirement in authored(previous).evidence_requirements}


def _asks_over(plan: Plan) -> dict[int, tuple[PartyRole, ...]]:
    """The parties each ask of `plan` totals across, by ask number, for the asks naming any."""
    return {breakdown.ask: breakdown.over for breakdown in plan.ask_breakdowns if breakdown.over}


def _answering_shares(
    answer: AskAnswer, by_id: Mapping[str, EvidenceRequirement]
) -> list[ShareOfRequirement | QuotientRequirement]:
    """The shares and quotients `answer` rests on, in `by_id`'s order, but a share pooling its own axis from one side."""
    upstream_keys = {key for output in answer.outputs for key in upstream(output, by_id)}
    return [
        requirement
        for requirement in by_id.values()
        if requirement.id in upstream_keys
        and isinstance(requirement, ShareOfRequirement | QuotientRequirement)
        and not (isinstance(requirement, ShareOfRequirement) and requirement.pools_its_own_axis)
    ]


def _states_its_whole(
    requirement: ShareOfRequirement | QuotientRequirement,
    by_id: Mapping[str, EvidenceRequirement],
) -> bool:
    """Whether `requirement`'s own fields state what its whole totals across: a share
    keyed by `axis`, or one dividing by a whole (`whole_of`)."""
    if isinstance(requirement, ShareOfRequirement) and requirement.axis is not None:
        return True
    whole = side_dataset(by_id, requirement.denominator.input_id)
    return whole is not None and whole.whole_of is not None


def _pooled_axis(requirement: ShareOfRequirement | QuotientRequirement) -> tuple[str, ...]:
    """The axes of a share keyed by them and pooled across them, the parties its whole totals
    across; none for any other share or quotient. A per-axis share divides each member by
    its own total, so its axes hold one member on both sides by design."""
    if (
        isinstance(requirement, ShareOfRequirement)
        and requirement.denominator_scope is DenominatorScope.POOLED
    ):
        return key_phrases(requirement.axis)
    return ()


def covered(requirement: DatasetRequirement, plan: Plan) -> DatasetRequirement:
    """Who `requirement` covers, in its own fields. Any requirement but a whole is as stated.

    A whole (`whole_of`) covers what it reads on the source its plan's
    workflow retrieves it from (`whole_on_source`), as the compiler reads it
    (`harness.pipeline.compilation.state.wholes_on_their_sources`). Before compile, it reads the
    side it opens open where `plan.whole_sums` sums that side, a copy of the
    whole included.
    """
    if requirement.whole_of is None:
        return requirement
    part = next((r for r in plan.evidence_requirements if r.id == requirement.whole_of.part), None)
    if not isinstance(part, DatasetRequirement):
        return requirement
    origin = plan_origins(plan).get(requirement.id, requirement.id)
    return whole_on_source(
        requirement,
        part,
        compiled_source(plan, requirement.id),
        summed=any(entry.whole_id == origin for entry in plan.whole_sums),
        part_source=compiled_source(plan, part.id),
    )


def compiled_source(plan: Plan, requirement_id: str) -> SelectedSource | None:
    """The source `plan`'s workflow retrieves `requirement_id` from, `None` before
    compile or where no step retrieves it. A whole's (`DatasetRequirement.whole_of`)
    is viewed with its part's name facts (`harness.plan.search.groups.named_by_part`), as
    compile read it, so the names it keeps from its part read as the part's search
    bound them. The sources are read once per plan (`_compiled_sources`)."""
    return _compiled_sources(plan).get(requirement_id)


# `_compiled_sources` by the id of the plan it read, with a weak reference to that
# plan, so a card render reads each plan's sources once and a dropped plan's go.
_COMPILED_SOURCES: dict[int, tuple[weakref.ref[Plan], dict[str, SelectedSource]]] = {}


def _compiled_sources(plan: Plan) -> dict[str, SelectedSource]:
    """The source `plan`'s workflow retrieves each requirement from, by requirement
    id, each whole's viewed with its part's (`compiled_source`); empty before
    compile."""
    key = id(plan)
    held = _COMPILED_SOURCES.get(key)
    if held is not None and held[0]() is plan:
        return held[1]
    sources: dict[str, SelectedSource] = {}
    if plan.workflow is not None:
        for binding in plan.workflow.evidence_bindings:
            source = plan.workflow.source_of(binding.step_id)
            if source is not None:
                sources.setdefault(binding.requirement_id, source)
    stated = {r.id: r for r in plan.evidence_requirements}
    viewed = dict(sources)
    for whole in stated.values():
        if not isinstance(whole, DatasetRequirement) or whole.whole_of is None:
            continue
        part = stated.get(whole.whole_of.part)
        if not isinstance(part, DatasetRequirement) or part.whole_of is not None:
            continue
        whole_source, part_source = sources.get(whole.id), sources.get(part.id)
        if whole_source is not None and part_source is not None:
            viewed[whole.id] = named_by_part(
                whole_source, part_source, opened=whole_side(whole.whole_of.axis)
            )
    _COMPILED_SOURCES[key] = (
        weakref.ref(plan, lambda _, key=key: _COMPILED_SOURCES.pop(key, None)),
        viewed,
    )
    return viewed


def _check_requirement_graph(
    requirements_by_id: dict[str, EvidenceRequirement],
    *,
    answer_mode: AnswerMode,
    whole_history: Mapping[str, int],
    origins: Mapping[str, str],
    summed: Collection[str] = (),
    kept_open: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, FrameShape]:
    """The output shape of each requirement, once none disagrees with another.

    The requirements read only requirements they state and form a DAG
    (`_check_reads_resolve`, which `Plan` runs on the requirements the model
    wrote; a copy the split adds reads only copies and their origins).
    Nothing reads a comparison or a join -- both are terminal, and a calculation over either is `UnsupportedPlanError`, the one
    rule here that refuses what the system cannot do rather than a malformed
    draft -- and every requirement's output shape is legal
    under `harness.plan.shapes.rules.rejects`: a side's entity or a rank axis names a
    role the shape it reads actually carries, a growth window fits that
    shape's own period and keeps both its years there as newer data arrives
    (`harness.plan.shapes.roles.growth_endpoint_leaves`), and a rank without a reduction leaves one
    value per entity to rank on. A period that follows the newest data rests only on
    dataset requirements stating `period_end_open`
    (`check_rolling_reads_open_periods`), and every period a run reads from
    one newest year states that year, one the datasets it rests on hold
    (`check_rolling_years_agree`). An `ne`
    removes a fixed year from fixed years (`check_exclusions_fixed`).
    `whole_history`, `origins`, `summed` and `kept_open` are as `_build_shapes`
    takes them.

    Under `AnswerMode.SERIES`, a dataset requirement left unread by every
    other requirement is legal: it is the answer. Under `AnswerMode.COMPUTED`,
    the same requirement is rejected -- a retrieved series carries a
    reference and statistics, not the figure a computed answer asks for.
    """
    requirements = tuple(requirements_by_id.values())
    read_ids = {input_id for requirement in requirements for input_id in inputs_of(requirement)}
    terminal_kinds = {r.id: r.kind for r in requirements if isinstance(r, TERMINAL_REQUIREMENTS)}
    over_combined = {
        f"{READER_PHRASES[reader.kind]} of {COMBINED_PHRASES[terminal_kinds[input_id]]} "
        f"({reader.id!r} reads {input_id!r})": reader.id
        for reader in requirements
        for input_id in inputs_of(reader)
        if input_id in terminal_kinds
    }
    if over_combined:
        raise UnsupportedPlanError(
            UnsupportedOperation.CALCULATION_OVER_COMBINED,
            "this system cannot compute a calculation over the result of a comparison or a "
            f"join: {'; '.join(sorted(over_combined))}",
            requirement_ids=list(dict.fromkeys(over_combined.values())),
        )
    if answer_mode == AnswerMode.COMPUTED:
        # A copy read stands for its origin read in the plan the model wrote.
        read_ids |= {origins[input_id] for input_id in read_ids if input_id in origins}
        unread_datasets = sorted(
            r.id for r in requirements if is_dataset(r) and r.id not in read_ids
        )
        if unread_datasets:
            raise RequirementRefusedError(
                "answer_mode is computed, so a retrieved series carries a reference and "
                "statistics, not the figure the question asks for; unread dataset "
                f"requirements: {unread_datasets!r}",
                requirement_ids=unread_datasets,
            )
    check_exclusions_fixed(requirements_by_id)
    check_rolling_reads_open_periods(requirements_by_id)
    check_rolling_years_agree(requirements_by_id)
    return _build_shapes(
        requirements_by_id,
        whole_history=whole_history,
        origins=origins,
        summed=summed,
        kept_open=kept_open,
    )


def served_periods(plan: Plan, outputs: Iterable[str]) -> tuple[Period, ...]:
    """The distinct periods the results `outputs` of `plan` cover, in order; a result no
    dataset bounds has none."""
    shapes = frame_shapes(plan)
    covered = {period for output in outputs if (period := shapes[output].period) is not None}
    return tuple(sorted(covered, key=lambda period: (period.start, period.end)))


def _first_served(plan: Plan) -> tuple[ServedYears, ...] | None:
    """`Plan.first_served` of an amendment of `plan`: what `plan` holds, and the years it covers
    for each other ask it answers, translated or not. Asks that left the plan keep their record.
    `None`, the years not known, where `plan` is an amendment holding none, or past
    `MAX_FIRST_SERVED` records."""
    if plan.first_served is None and plan.previous_version is not None:
        return None
    held = {years.ask: years for years in plan.first_served or ()}
    outputs: dict[str, list[str]] = {}
    for answer in plan.answered:
        outputs.setdefault(plan.asks[answer.ask], []).extend(answer.outputs)
    for ask, answering in outputs.items():
        if ask not in held:
            held[ask] = ServedYears(ask=ask, periods=served_periods(plan, answering))
    return tuple(held.values()) if len(held) <= MAX_FIRST_SERVED else None


def frame_shapes(plan: Plan) -> dict[str, FrameShape]:
    """Return each requirement's output shape, by id, for a plan that already validated.

    The shapes are those of the plan as it runs (`split_of`), so they hold
    a key for each copy the split adds beside the plan's own requirements.
    """
    return _split_shapes(split_of(plan))


def _split_shapes(split: HistorySplit) -> dict[str, FrameShape]:
    """The shapes of `split`'s requirements, each whole-history read starting at its first year."""
    return _build_shapes(
        {requirement.id: requirement for requirement in split.requirements},
        whole_history=split.whole_history,
        origins=split.origins(),
        summed=split.summed,
        kept_open=split.kept_open,
    )


def _build_shapes(
    requirements_by_id: dict[str, EvidenceRequirement],
    *,
    whole_history: Mapping[str, int],
    origins: Mapping[str, str],
    summed: Collection[str] = (),
    kept_open: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, FrameShape]:
    """Walk every requirement in the order the plan states them, each after its inputs
    (`requirement_step_order`), rejecting an illegal shape as it is found.

    Each requirement's output shape is computed from its inputs' -- already
    built, since the walk is topological -- through the one transform
    `harness.plan.shapes` states for its kind, after `harness.plan.shapes.rules.rejects`
    confirms the input may feed it. Nothing here skips a check for want of a
    single upstream dataset requirement to walk to: a role dimension always
    names exactly one, by construction of every transform. `whole_history`
    names each dataset requirement read from the first year its dataset
    holds on record, with that year, where its shape starts
    (`_dataset_shape`). Every other one starts at its stated period. A
    whole covers what its part covers (`wholes_as_read`), and one `summed`
    names reads the side it opens open, for the aggregate `propose_plan`
    added to sum (`WholeSum`), which keeps apart the parties `kept_open`
    names for it.
    `origins` maps each copy `whole_history_split` added to the requirement
    it copies, which a refusal names in its place: a copy reads other
    years than its origin, and the model wrote only the origin. A copy
    that is not a dataset requirement passes its input's years on
    (`passes_observation_years`), so it writes no span named for itself,
    and its shape is built under its origin's id.

    Raises:
        RollingPlanError: `RollingIssue.SIDE_UNANCHORED`, naming the first
            two-sided step pairing an open side with a side on a newest year
            not resolved over it (`harness.plan.shapes.roles.anchor_misses`), or
            `RollingIssue.YEARS_RUN_OUT`, naming the first step whose years
            newer data leaves empty (`harness.plan.shapes.roles.years_run_out`), or
            the first growth whose window year newer data takes out of its
            input (`harness.plan.shapes.roles.growth_endpoint_leaves`).
    """
    requirements_by_id = wholes_as_read(requirements_by_id, summed=summed)
    reads, rolling = rolling_reads(requirements_by_id)
    over = anchored_over(
        reads,
        rolling=rolling,
        retrievals=[
            requirement_id
            for requirement_id, requirement in requirements_by_id.items()
            if isinstance(requirement, DatasetRequirement)
        ],
    )
    shapes_by_id: dict[str, FrameShape] = {}
    for requirement_id in requirement_step_order(requirements_by_id):
        requirement = requirements_by_id[requirement_id]
        named = origins.get(requirement_id, requirement_id)
        if named != requirement_id and not isinstance(requirement, DatasetRequirement):
            requirement = requirement.model_copy(update={"id": named})
        shape = _shape_of(
            requirement,
            shapes_by_id,
            requirements_by_id,
            first_year=whole_history.get(requirement_id),
            summed=requirement_id in summed,
            kept_open=(kept_open or {}).get(requirement_id, ()),
        )
        sides = [shapes_by_id[input_id] for input_id in reads[requirement_id]]
        missed = anchor_misses(sides, over[requirement_id]) if len(sides) > 1 else None
        if missed is not None:
            raise RollingPlanError(
                RollingIssue.SIDE_UNANCHORED,
                f"{named!r}: {missed}",
                requirement_ids=[named],
            )
        run_out = years_run_out(shape)
        if run_out is not None:
            raise RollingPlanError(
                RollingIssue.YEARS_RUN_OUT,
                f"{named!r}: {run_out}",
                requirement_ids=[named],
            )
        shapes_by_id[requirement_id] = shape
    return shapes_by_id


def requirement_step_order(requirements_by_id: Mapping[str, EvidenceRequirement]) -> list[str]:
    """Every requirement id in the order `requirements_by_id` holds them, each after
    every id it reads, one per requirement.

    A post-order depth-first walk taking the requirements in the order the
    mapping holds them, the order the plan states them, and each one's inputs
    (`inputs_of`) in the order it reads them. So `_build_shapes` meets the
    steps the model wrote in the order it wrote them, each after its inputs.
    An input missing from `requirements_by_id` is skipped. Assumes the
    requirements form a DAG, which `_check_reads_resolve` guarantees by calling
    `_find_cycle` before shapes are built.
    """
    order: list[str] = []
    visited: set[str] = set()

    def visit(requirement_id: str) -> None:
        if requirement_id in visited or requirement_id not in requirements_by_id:
            return
        visited.add(requirement_id)
        for input_id in inputs_of(requirements_by_id[requirement_id]):
            visit(input_id)
        order.append(requirement_id)

    for requirement_id in requirements_by_id:
        visit(requirement_id)
    return order


def _dataset_shape(
    requirement: DatasetRequirement, *, first_year: int | None, opened: str | None = None
) -> FrameShape:
    """The shape a fresh retrieval carries: one role dimension per role phrase the entities
    state, then one open dimension per `across` word, then the breakdown's.

    A whole's side it opens is one more role dimension, closed, under the
    role phrase `opened` (`opened_role`), read as the side's one total.

    A role phrase one entity states alone, not as a set's members, is
    `single`. The plan cannot tell whether Search binds the name to one party,
    so `harness.agents.planner.submit.pins._rank_roles_expand` and the compiler check it. The
    opened side is not `single`, since no entity of the whole states it and
    `_rank_roles_expand` has no name to check, and a rank over another of the
    whole's roles states a reduction.

    Its years run on past `period` with `period_end_open`, and start at
    `first_year` for a read of its dataset's whole history, the first year
    the dataset holds on record (`_build_shapes`).

    A requirement reading its source's StatVars separately carries an
    uncounted number of measures (`None`): the plan has no source yet to
    count them from, and a source binding one StatVar gives it one, so no
    single-measure verb refuses it here. The compiler counts them once the
    source is known and refuses a family of several there
    (`harness.pipeline.compilation.shapes`). Summed or unset, it carries one, and so does a
    breakdown, which sums the family within each code.
    """
    role_names = sorted(
        {entity.role for entity in requirement.entities} | ({opened} if opened else set()),
        key=lambda role: (role is None, role),
    )
    stating = Counter(entity.role for entity in requirement.entities)
    roles = tuple(
        RoleDimension(
            role=name,
            requirement_id=requirement.id,
            place=place_role(name),
            single=stating[name] == 1
            and not any(entity.members for entity in requirement.entities if entity.role == name),
        )
        for name in role_names
    )
    roles = (
        *roles,
        *(
            RoleDimension(
                role=word,
                requirement_id=requirement.id,
                open=True,
                place=place_role(word),
                level_filterable=True,
            )
            for word in requirement.across
        ),
    )
    if requirement.breakdown is not None:
        breakdown = RoleDimension(
            role=requirement.breakdown.dimension.value,
            requirement_id=requirement.id,
            breakdown=True,
        )
        roles = (*roles, breakdown)
    separate = requirement.stat_vars is StatVarReading.SEPARATE and requirement.breakdown is None
    measures = None if separate else 1
    return retrieved(
        requirement_id=requirement.id,
        roles=roles,
        period=retrieved_period(requirement, first_year=first_year),
        measures=measures,
        end_open=requirement.period_end_open,
    )


def repinned(
    requirement: DatasetRequirement, spec_id: str, exact_codes: frozenset[str]
) -> DatasetRequirement:
    """`requirement` pinned to `spec_id`, a dataset code chose in place of the one it named.

    The source it stated goes with the pin it left: `source`, `source_ref`
    and `source_exclude`, and `source_code` unless `exact_codes`, the codes
    `spec_id` is exactly (`exact_codes`), hold it. Discovery checks a pin
    against a stated source and searches again by it when they differ, so a
    pin a scope switch (`harness.graph.nodes.switch`) or `propose_plan`'s alignment
    (`harness.agents.planner.submit.alignment.derivations.aligned_bases`) chose would otherwise be
    searched back to the dataset it replaced.
    """
    update: dict[str, Any] = {
        "source_spec_id": spec_id,
        "source": None,
        "source_ref": None,
        "source_exclude": False,
    }
    if requirement.source_code not in exact_codes:
        update["source_code"] = None
    return requirement.model_copy(update=update)


def pins_moved(plan: Plan, pins: Mapping[str, str]) -> Plan:
    """`plan` with each dataset requirement `pins` names, by id, pinned to
    the series it maps to, as the price gate moves a read to a priced series
    (`harness.turn.price_gate`) and discovery moves a stored copy to route 5's
    (`harness.pipeline.translation.discovery.discover_source.move_stored_copies`): a decision fixing a moved
    requirement's old pin moves with it when every requirement citing it
    pins that one series, and one code wrote for the pin
    (`harness.plan.model.decisions.is_search_pin`, `harness.plan.model.decisions.is_scope_choice`)
    takes the series' slot (`harness.plan.model.decisions.pin_slot_moves`), cited under it. A
    decision whose new slot another decision holds keeps its pin and slot."""
    datasets = [r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)]
    moved_from = {r.source_spec_id for r in datasets if r.id in pins}
    targets: dict[str, set[str | None]] = {}
    for requirement in datasets:
        pin = pins.get(requirement.id, requirement.source_spec_id)
        for slot in requirement.decision_ids:
            targets.setdefault(slot, set()).add(pin)
    held_slots = {decision.slot for decision in plan.decisions}
    slots: dict[str, str] = {}
    decisions = []
    for decision in plan.decisions:
        fixes = decision.fixes
        pin = fixes.source_spec_id if fixes is not None else None
        target = targets.get(decision.slot, set())
        if (
            fixes is None
            or pin not in moved_from
            or len(target) != 1
            or None in target
            or target == {pin}
            or (decision.scope is not None and not is_scope_choice(decision))
        ):
            decisions.append(decision)
            continue
        (series,) = cast("set[str]", target)
        update: dict[str, Any] = {"fixes": fixes.model_copy(update={"source_spec_id": series})}
        if is_search_pin(decision) or is_scope_choice(decision):
            slot = pin_slot_moves(cast("str", pin), series)[decision.slot]
            if slot in held_slots or slot in slots.values():
                decisions.append(decision)
                continue
            slots[decision.slot] = update["slot"] = slot
        decisions.append(decision.model_copy(update=update))
    requirements = []
    for requirement in plan.evidence_requirements:
        update = {}
        if isinstance(requirement, DatasetRequirement) and requirement.id in pins:
            update["source_spec_id"] = pins[requirement.id]
        if slots.keys() & set(requirement.decision_ids):
            update["decision_ids"] = tuple(
                slots.get(slot, slot) for slot in requirement.decision_ids
            )
        requirements.append(requirement.model_copy(update=update) if update else requirement)
    moved = plan.model_copy(
        update={"decisions": tuple(decisions), "evidence_requirements": tuple(requirements)}
    )
    return Plan.model_validate(moved.model_dump())


def exact_codes(block: Mapping[str, Any] | None) -> frozenset[str]:
    """The publisher codes the dataset of the spec block `block` is exactly, none when it
    cannot be read (`harness.plan.search.answer.block_source`, which reads a `/v2` part's code names)."""
    if block is None:
        return frozenset()
    try:
        return frozenset(block_source(block).exact_codes)
    except ValueError:
        return frozenset()


def retrieved_period(requirement: DatasetRequirement, *, first_year: int | None) -> Period:
    """The years a retrieval of `requirement` reads.

    Its stated period, started at `first_year` for a read of its dataset's
    whole history (`HistorySplit.whole_history`). The plan's shapes and the
    compiler's both start a retrieval here, so both check a growth window
    against the same years (`harness.plan.shapes.roles.window_outside`).
    """
    if first_year is None:
        return requirement.period
    return Period(start=first_year, end=requirement.period.end)


def ranks_among_settled(
    requirements: Sequence[EvidenceRequirement],
    *,
    graph: Sequence[EvidenceRequirement],
    first_years: Sequence[FirstYear] = (),
) -> list[EvidenceRequirement]:
    """`requirements`, each rank stating no `among` given the one its input admits.

    `graph` is every requirement the plan will state, which a rank's input
    chain is read from. The input's shape is built from the requirements
    that chain reads alone (`_build_shapes`), each dataset requirement
    `first_years` names starting at its first year on record, as the split
    can read it (`whole_history_split`), and gives `admitted_among` the
    axis the rank keeps. A rank whose input shape cannot be built, or whose
    axis names no role of it, keeps `among` unset, and `Plan` validation
    refuses the fault that stops it.
    """
    by_id = {requirement.id: requirement for requirement in graph}
    whole_history = {first.requirement_id: first.year for first in first_years}
    settled: list[EvidenceRequirement] = []
    for requirement in requirements:
        among = (
            _among_of_input(requirement, by_id, whole_history)
            if isinstance(requirement, RankRequirement) and requirement.among is None
            else None
        )
        settled.append(
            requirement if among is None else requirement.model_copy(update={"among": among})
        )
    return settled


def _among_of_input(
    rank: RankRequirement,
    by_id: Mapping[str, EvidenceRequirement],
    whole_history: Mapping[str, int],
) -> RankAmong | None:
    """The `among` `rank`'s input admits, or `None` when its shape or axis cannot be read."""
    chain: dict[str, EvidenceRequirement] = {}
    pending = [rank.input_id]
    while pending:
        requirement_id = pending.pop()
        if requirement_id in chain or requirement_id not in by_id:
            continue
        chain[requirement_id] = by_id[requirement_id]
        pending.extend(inputs_of(by_id[requirement_id]))
    try:
        shapes = _build_shapes(
            chain,
            whole_history={key: year for key, year in whole_history.items() if key in chain},
            origins={},
        )
    except ValueError:
        return None
    shape = shapes.get(rank.input_id)
    if shape is None:
        return None
    if rank.axis is None:
        axis_role = shape.roles[0] if len(shape.roles) == 1 else None
    else:
        axis_role = role_named(shape.roles, rank.axis)
    return None if axis_role is None else admitted_among(axis_role)


def rank_single_roles(plan: Plan) -> list[tuple[RankRequirement, RoleDimension]]:
    """Each rank of `plan` stating no `reduction` over an input of several roles, with each other role it rests on.

    Plan validation admits such a rank only where every other role is
    `single` (`_rank_reduction_reason`); whether each name binds one party
    is a fact of the source (`harness.agents.planner.submit.pins._rank_roles_expand`). The
    shapes are those of the plan as it runs (`split_of`), which validation
    built, and each rank and role is named by the model's requirement
    (`origin_of`), once.
    """
    split = split_of(plan)
    shapes = _split_shapes(split)
    found: dict[tuple[str, str | None, str], tuple[RankRequirement, RoleDimension]] = {}
    for requirement in split.requirements:
        if not isinstance(requirement, RankRequirement) or requirement.reduction is not None:
            continue
        shape = shapes.get(requirement.input_id)
        if shape is None or len(shape.roles) < 2 or requirement.axis is None:
            continue
        rank = plan.requirement(origin_of(split, requirement.id))
        assert isinstance(rank, RankRequirement)
        axis_role = role_named(shape.roles, requirement.axis)
        for role in shape.roles:
            if role is axis_role or not role.single:
                continue
            origin = replace(role, requirement_id=origin_of(split, role.requirement_id))
            found.setdefault((rank.id, origin.role, origin.requirement_id), (rank, origin))
    return list(found.values())


def stated_under(entity: Entity, role: str | None) -> bool:
    """Whether the phrase `role` names the dimension `entity` sits on; any does when `role` is `None`.

    The rule is `harness.plan.shapes.rules.roles_named`'s: a phrase names the role it
    equals, and a place word names the place dimension, whose entities
    state no role or a place phrase.
    """
    if role is None or entity.role == role:
        return True
    return across_party(role) == "place" and place_role(entity.role)


def entities_named(requirement: DatasetRequirement, name: str, role: str | None) -> list[Entity]:
    """The entities of `requirement` called `name`, under `role` when one is given (`stated_under`)."""
    return [
        entity
        for entity in requirement.entities
        if entity.name == name and stated_under(entity, role)
    ]


def unknown_names(
    names: Iterable[str], role: str | None, requirements: Sequence[DatasetRequirement]
) -> list[str]:
    """Each of `names` that none of `requirements` states, under `role` when one is given.

    A filter keeps entities by the names the requirements behind its input
    state. A name they do not state matches no row the compiler can write,
    since a breakdown's codes are no entities and analysis-mcp matches the
    code labels apis decodes, which no plan knows. `_filter_shape` refuses such a
    filter and `harness.pipeline.compilation.compile` reports it as `unknown_entity`.
    """
    return [
        name
        for name in names
        if not any(entities_named(requirement, name, role) for requirement in requirements)
    ]


def stated_names(requirements: Sequence[DatasetRequirement], role: str | None) -> list[str]:
    """Every entity name `requirements` state, under `role` when one is given, sorted.

    What a refusal of `unknown_names` lists as the names a filter may keep.
    """
    return sorted(
        {
            entity.name
            for requirement in requirements
            for entity in requirement.entities
            if stated_under(entity, role)
        }
    )


def _check_filter_names_known(
    requirement: FilterRequirement,
    input_shape: FrameShape,
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> None:
    """Reject an `EntityIn` naming what no requirement behind the filter's input states (`unknown_names`)."""
    behind = requirements_behind(input_shape, requirements_by_id)
    for predicate in requirement.predicates:
        if not isinstance(predicate, EntityIn):
            continue
        unknown = unknown_names(predicate.names, predicate.role, behind)
        if not unknown:
            continue
        under = f" under role {predicate.role!r}" if predicate.role is not None else ""
        stated = stated_names(behind, predicate.role)
        codes = predicate.role is not None and any(
            role.breakdown for role in roles_named(input_shape.roles, predicate.role)
        )
        remedy = (
            f"; {predicate.role!r} is a breakdown, whose codes are no entities a filter keeps: "
            "to read one code, state a dataset requirement whose measure names it, or keep "
            "every code"
            if codes
            else ""
        )
        raise RequirementRefusedError(
            f"{requirement.id!r} keeps {listed_first(unknown)}{under}, which no requirement behind "
            f"{requirement.input_id!r} names; the entities they name{under} are "
            f"{listed_first(stated)}{remedy}",
            requirement_ids=[requirement.id],
        )


def _check_members_apart(requirement: FilterRequirement, input_shape: FrameShape) -> None:
    """Reject a `MemberIn` on a side the filter's input does not read member by member."""
    for predicate in requirement.predicates:
        if not isinstance(predicate, MemberIn):
            continue
        role = role_named(input_shape.roles, predicate.role)
        if role is None or role.breakdown or not (role.open or role.narrowed):
            raise RequirementRefusedError(
                f"{requirement.id!r} keeps {listed_first(predicate.names)}, and "
                f"{requirement.input_id!r} does not hold each {predicate.role} apart; keep them "
                "in a filter of the read, before the step that sums that side",
                requirement_ids=[requirement.id],
            )


def _filter_shape(
    requirement: FilterRequirement,
    input_shape: FrameShape,
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> FrameShape:
    _check_filter_names_known(requirement, input_shape, requirements_by_id)
    _check_members_apart(requirement, input_shape)
    years = year_filter(input_shape.period, requirement.predicates, drift=input_shape.drift)
    if isinstance(years, str):
        raise RequirementRefusedError(
            f"{requirement.id!r}: {years}", requirement_ids=[requirement.id]
        )
    levels = level_filter(input_shape.roles, requirement.predicates)
    if isinstance(levels, str):
        raise RequirementRefusedError(
            f"{requirement.id!r}: {levels}", requirement_ids=[requirement.id]
        )
    reason = shape_rejects(
        ShapeVerb.FILTER,
        input_shape,
        place_level=keeps_one_level(requirement.predicates),
        place_level_available=levels.available,
        period_threshold=states_period_threshold(requirement.predicates),
        years=years,
    )
    if reason is not None:
        raise RequirementRefusedError(
            f"{requirement.id!r}: {reason}", requirement_ids=[requirement.id]
        )
    narrowed_roles = tuple(p.role for p in requirement.predicates if isinstance(p, EntityIn))
    return filtered(
        input_shape,
        narrowed_roles=narrowed_roles,
        years=years,
        levelled_role_keys=levels.role_keys,
        members=[one for one in requirement.predicates if isinstance(one, MemberIn)],
    )


def keeps_one_level(predicates: Iterable[Predicate]) -> bool:
    """Whether `predicates` state a `PlaceLevel`, which keeps one level of place."""
    return any(isinstance(predicate, PlaceLevel) for predicate in predicates)


def states_period_threshold(predicates: Iterable[Predicate]) -> bool:
    """Whether `predicates` state a `PeriodThreshold` or a `PeriodIn`, which read each row's year."""
    return any(isinstance(predicate, PeriodThreshold | PeriodIn) for predicate in predicates)


def _shape_of(  # noqa: PLR0911 -- one isinstance branch per requirement kind narrows `ty`'s
    # type for each `_xxx_shape` call; a dict keyed by `type(requirement)` cannot narrow it
    # and every branch would need an `assert isinstance(...)` restoring the same length.
    requirement: EvidenceRequirement,
    shapes_by_id: dict[str, FrameShape],
    requirements_by_id: dict[str, EvidenceRequirement],
    *,
    first_year: int | None,
    summed: bool = False,
    kept_open: Collection[str] = (),
) -> FrameShape:
    """Return the output shape `requirement` produces, raising on the first illegal input.

    `first_year` starts a dataset requirement's shape (`_dataset_shape`). A
    whole reads the side it opens as one closed total, unless it is `summed`
    (`WholeSum`), when `wholes_as_read` has read that side open. An aggregate
    summing such a side keeps the open parties `kept_open` names apart.
    """
    if isinstance(requirement, DatasetRequirement):
        part = (
            requirements_by_id.get(requirement.whole_of.part)
            if requirement.whole_of is not None and not summed
            else None
        )
        opened = opened_role(requirement, part) if isinstance(part, DatasetRequirement) else None
        return _dataset_shape(requirement, first_year=first_year, opened=opened)
    if isinstance(requirement, AggregateRequirement):
        return aggregate_shape(requirement, shapes_by_id[requirement.input_id], kept_open=kept_open)
    if isinstance(requirement, GrowthRequirement):
        return growth_shape(requirement, shapes_by_id[requirement.input_id])
    if isinstance(requirement, RankRequirement):
        return rank_shape(requirement, shapes_by_id[requirement.input_id])
    if isinstance(requirement, FilterRequirement):
        return _filter_shape(requirement, shapes_by_id[requirement.input_id], requirements_by_id)
    if isinstance(requirement, ShareOfRequirement):
        return share_of_shape(requirement, shapes_by_id, requirements_by_id)
    if isinstance(requirement, QuotientRequirement):
        return quotient_of_shape(requirement, shapes_by_id, requirements_by_id)
    if isinstance(requirement, ComparisonRequirement):
        return comparison_shape(requirement, shapes_by_id, requirements_by_id)
    if isinstance(requirement, SumOfRequirement):
        return sum_of_shape(requirement, shapes_by_id, requirements_by_id)
    assert isinstance(requirement, JoinRequirement)
    return join_shape(requirement, shapes_by_id)


class Plan(StrictModel):
    """The plan object.

    A plan is filled in stages, and every stage returns a new instance:
    `question`, `decisions` and `evidence_requirements` are what you record,
    and `translation` and `workflow` arrive once the plan is translated. Say
    something in a `Decision` only where you genuinely weighed more than one
    alternative. A value the question states outright belongs in a
    requirement's own fields.
    """

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    # `series` (the default, and the meaning of a plan stored before the field existed) leaves an
    # unread dataset requirement as the answer; `computed` requires each dataset requirement to feed
    # a calculation.
    answer_mode: AnswerMode = Field(
        default=AnswerMode.SERIES,
    )
    # Past `MAX_PLAN_DECISIONS`, a plan carries the decisions qualifying its answer
    # (`Decision.caveat`, `_decisions_fit_the_cap`), at most `MAX_REQUIREMENT_CAVEATS`
    # for each requirement it states.
    # Methodological choices, named by `slot`; each is cited by at least one evidence requirement.
    decisions: tuple[Decision, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS + MAX_REQUIREMENT_CAVEATS * MAX_HELD_REQUIREMENTS,
    )
    # What the answer rests on: a dataset requirement per measure and source, and a derived
    # requirement per calculation over them, named by `id`.
    evidence_requirements: tuple[EvidenceRequirement, ...] = Field(
        default=(),
        max_length=MAX_HELD_REQUIREMENTS,
    )
    # Parts of the question declined by an `unsupported` answer, one per `code` and `ask_ref`.
    declined: Annotated[tuple[Decline, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_DECLINES,
    )
    # Outputs the user asked for, numbered by position as the brief lists them.
    asks: Annotated[
        tuple[Annotated[str, Field(min_length=1, max_length=MAX_ASK_CHARS)], ...],
        HASHED_WHEN_SET,
    ] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
    )
    # Requirements answering each ask not declined.
    answered: Annotated[tuple[AskAnswer, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
    )
    # Numbers of the asks an amendment removed (`Plan.amend`).
    dropped_asks: Annotated[tuple[int, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
        exclude_if=lambda dropped: not dropped,
    )
    # The years the first version to answer each ask covered, which `Plan.amend` keeps under the
    # ask's words. `None` on a first draft and where they are not known, as in an amended plan
    # stored without them.
    first_served: Annotated[tuple[ServedYears, ...] | None, HASHED_WHEN_SET] = Field(
        default=None, max_length=MAX_FIRST_SERVED, exclude_if=lambda served: served is None
    )
    # Parties each ask breaks its answer down by.
    ask_breakdowns: Annotated[tuple[AskBreakdown, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
    )
    # Asks the user put to one figure, or one ranking, over several years taken together.
    asks_across_years: Annotated[tuple[int, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
    )
    # Steps whose years the user asks to combine, held while the step combines them
    # (`period_licences_held`).
    period_licences: Annotated[tuple[PeriodLicence, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
    )
    # Requirements added so only a step rolling from its start reads a dataset's whole history, each
    # with the requirement it copies (`whole_history_split`).
    rolling_copies: Annotated[tuple[RollingCopy, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
    )
    # Dataset requirements added so the steps reading across a requirement's parties read
    # a copy of it, each with the requirement it copies (`party_totals_split`). Left out
    # of every dump while empty, so a plan with none keeps its revision.
    party_copies: Annotated[tuple[PartyTotalsCopy, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
        exclude_if=lambda copies: not copies,
    )
    # Requirements added so a share is worked out in current prices while the amounts beside
    # it keep theirs, each with the requirement it copies (`share_split`). Left out of every
    # dump while empty, so a plan with none keeps its revision.
    share_copies: Annotated[tuple[ShareCopy, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_SHARE_COPIES,
        exclude_if=lambda copies: not copies,
    )
    # The shares of money and the ratios of two amounts of money, less those of a change over
    # time, each with whether it is worked out in current prices. Left out of every dump while
    # empty, as on a plan of an earlier release, whose shares are in the prices it was approved in.
    money_shares: Annotated[tuple[MoneyShare, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
        exclude_if=lambda shares: not shares,
    )
    # First year on record of each pinned dataset, for the steps rolling from their start.
    first_years: Annotated[tuple[FirstYear, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
    )
    # Aggregates added to sum the side a whole's dataset leaves open, each with its whole
    # (`with_whole_sums`).
    whole_sums: Annotated[tuple[WholeSum, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
        exclude_if=lambda sums: not sums,
    )
    # The provider options the user's words name, as the latest turn naming one
    # stated them (`harness.agents.planner.submit.chain._scope_words`); the planner cannot set it.
    scope_words: Annotated[ScopeWords | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda words: words is None
    )
    # The calendar years the user's words name, ascending, and whether they ask about
    # the future. They are the conversation's licence as the proposal's turn holds
    # it (`harness.pipeline.stated_scope.turn_licence`), and the planner cannot set either.
    # Each is left out of every dump while unset, so a plan holding neither keeps
    # its revision.
    named_years: Annotated[tuple[int, ...], HASHED_WHEN_SET] = Field(
        default=(), max_length=MAX_NAMED_YEARS, exclude_if=lambda years: not years
    )
    projection_asked: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False, exclude_if=lambda asked: not asked
    )
    translation: Translation | None = None
    workflow: Workflow | None = None
    version: int = 1
    previous_version: int | None = None
    status: PlanStatus = PlanStatus.DRAFT
    approved_revision: str | None = None
    approved_at: Annotated[datetime | None, HASHED_WHEN_SET] = None

    @model_validator(mode="before")
    @classmethod
    def _reopen_approval_over_accept_provider_difference(cls, data: Any) -> Any:
        """An approved plan stored with `accept_provider_difference` on a requirement
        reads without it (`_ProviderAligned`), so its content hashes to another revision
        than the one the user approved. It loads awaiting approval, with no approval
        recorded, and the `execute` node offers its card again
        (`harness.graph.nodes.execute`)."""
        if not isinstance(data, dict) or data.get("status") != PlanStatus.APPROVED:
            return data
        requirements = data.get("evidence_requirements")
        if not isinstance(requirements, list | tuple) or not any(
            isinstance(r, dict) and "accept_provider_difference" in r for r in requirements
        ):
            return data
        return {
            **data,
            "status": PlanStatus.PENDING_APPROVAL,
            "approved_revision": None,
            "approved_at": None,
        }

    @field_validator("question")
    @classmethod
    def _question_is_stated(cls, question: str) -> str:
        """Reject a question of whitespace alone, since a plan answers something."""
        if not question.strip():
            raise ValueError("the question is blank; state the question this plan answers")
        return question

    @model_validator(mode="after")
    def _decisions_fit_the_cap(self) -> Plan:
        """Reject a plan stating more than `MAX_PLAN_DECISIONS` decisions that qualify
        nothing. A decision qualifying the answer (`Decision.caveat`) is not counted:
        `propose_plan` writes it for the plan whatever else it states."""
        counted = sum(decision.caveat is None for decision in self.decisions)
        if counted > MAX_PLAN_DECISIONS:
            raise ValueError(
                f"the plan states {counted} decisions, over the {MAX_PLAN_DECISIONS} a plan "
                "may take"
            )
        return self

    @model_validator(mode="after")
    def _record_fits_the_size_limit(self) -> Plan:
        """Reject a plan whose model-authored part states more than `MAX_PLAN_REQUIREMENTS` requirements or serialises past `MAX_PLAN_RECORD_CHARS`.

        The field limits bound each string and collection on its own, and a
        plan that fills many of them at once is still far past what the
        planner's brief can carry. The message names the measured size and the
        parts that take the most of it, so the model can shorten those. Both
        limits measure the plan the model wrote (`authored`), without the
        copies `whole_history_split` adds or the sums `propose_plan` adds over a
        whole's open side (`Plan.whole_sums`). The size leaves out the scope
        decisions and the decisions qualifying the answer that `propose_plan`
        writes (`is_scope_choice`, `Decision.caveat`): the model cannot shorten
        them, and `MAX_PLAN_DECISIONS` and the requirements bound how many a
        plan holds.
        """
        written = authored(self)
        if len(written.evidence_requirements) > MAX_PLAN_REQUIREMENTS:
            raise ValueError(
                f"the plan states {len(written.evidence_requirements)} evidence requirements, "
                f"over the {MAX_PLAN_REQUIREMENTS} a plan may take"
            )
        record = written.model_dump(mode="json", include=MODEL_AUTHORED)
        record["decisions"] = [
            dumped
            for dumped, decision in zip(record["decisions"], written.decisions, strict=True)
            if not is_scope_choice(decision) and decision.caveat is None
        ]
        size = serialised_chars(record)
        if size <= MAX_PLAN_RECORD_CHARS:
            return self
        parts = sorted(
            [
                (serialised_chars(decision), f"decision {decision['slot']!r}")
                for decision in record["decisions"]
            ]
            + [
                (serialised_chars(requirement), f"requirement {requirement['id']!r}")
                for requirement in record["evidence_requirements"]
            ]
            + [(serialised_chars(record["question"]), "the question")],
            reverse=True,
        )
        largest = ", ".join(f"{name} ({chars:,})" for chars, name in parts[:3])
        raise ValueError(
            f"the plan is {size:,} characters as serialised, over the {MAX_PLAN_RECORD_CHARS:,} "
            f"a plan may take. Shorten the longest parts, or drop entities, options and "
            f"predicates that do not change the answer: {largest}"
        )

    @model_validator(mode="after")
    def _references_resolve(self) -> Plan:
        """Reject a plan whose parts do not agree with each other.

        Slots, requirement ids and declines (by code and ask) are unique, so a
        citation is unambiguous (`check_references`).
        Every `decision_ids` entry names a decision the plan makes, and once
        the plan states any requirement, every decision is cited by one: a
        decision no requirement rests on is either a decision about nothing or
        a requirement the planner left out. Beyond decisions, the requirements
        themselves have to agree: every input a requirement reads names a
        requirement the plan states, the requirements form a DAG, nothing reads
        a comparison, a `RequirementSide.entity` or a growth window has to fit
        the one dataset requirement its input chain rests on, where that chain
        is single-input all the way down, a rank over more than one year per
        entity states a reduction, and under `answer_mode == AnswerMode.COMPUTED`
        every dataset requirement feeds a calculation. Then every requirement
        states each value a decision it cites fixes
        (`check_requirements_honour_their_decisions`), and a population-wide
        share (`denominator_scope='pooled'`) that could divide each member by its
        own figure has to cite a decision whose `fixes` states it. Last, each ask the plan
        carries is answered or declined exactly once, an answer naming any
        requirement the plan states, one another reads included
        (`check_asks_accounted`), and an answer keeps in one output every
        party its ask breaks down by unless that part is declined
        (`check_asks_keep_their_parties`), and a share or quotient answering
        an ask that totals across a party divides by a whole spanning more
        than the numerator's own members of it, on the parties the ask's
        `over` names (`check_wholes_span_their_totals`; admission also checks
        the share's own `over` and pooled `axis`).

        The requirements are judged as they run: split so each dataset read
        from its first year serves only its rolling-start readers
        (`split_of`), the split being the identity on a plan already split.
        A dataset requirement whose first year the split reads and
        `first_years` does not hold is refused before any shape is built
        (`OpenPeriodFault.FIRST_YEAR_UNKNOWN`). A plan carrying
        `rolling_copies` carries exactly the split of the plan the model
        wrote (`_check_copies_are_the_split`). A refusal of the split
        requirements names the requirements the model wrote, in its ids and
        its text (`naming_origins`).
        """
        slots = [decision.slot for decision in self.decisions]
        check_references(
            self.evidence_requirements,
            slots=slots,
            declines=[decline.key for decline in self.declined],
            made=slots,
        )
        # The model's own requirements: a copy the split adds reads copies of a
        # whole's part.
        copied = plan_origins(self)
        check_wholes_name_their_parts(
            {
                r.id: whole_reading(reading(r, copied), copied)
                for r in self.evidence_requirements
                if r.id not in copied
            }
        )
        _check_first_years(self)
        split = split_of(self)
        if split.first_year_unknown:
            raise _first_year_unknown(self, split.first_year_unknown[0])
        if self.rolling_copies:
            _check_copies_are_the_split(self)
        if self.party_copies:
            _check_party_copies_are_the_split(self)
        if self.money_shares:
            _check_money_shares(self)
        if self.share_copies:
            _check_share_copies_are_the_split(self)
        if self.whole_sums:
            _check_whole_sums(self)
        try:
            shapes = _check_requirement_graph(
                {requirement.id: requirement for requirement in split.requirements},
                answer_mode=self.answer_mode,
                whole_history=split.whole_history,
                origins=split.origins(),
                summed=split.summed,
                kept_open=split.kept_open,
            )
        except ValueError as error:
            raise naming_origins(error, split) from error
        decisions_by_slot = {decision.slot: decision for decision in self.decisions}
        check_requirements_honour_their_decisions(self.evidence_requirements, decisions_by_slot)
        check_population_claims_are_cited(self.evidence_requirements, decisions_by_slot, shapes)
        check_asks_accounted(
            self.asks, self.answered, self.declined, self.dropped_asks, self.evidence_requirements
        )
        check_asks_keep_their_parties(self)
        check_wholes_span_their_totals(self)
        check_asks_across_years(self.asks, self.asks_across_years)
        self._translation_and_workflow_agree()
        return self

    def requirement(self, requirement_id: str) -> EvidenceRequirement:
        """Return the requirement this plan states with id `requirement_id`.

        Raises:
            KeyError: If this plan states no requirement by that id.
        """
        for candidate in self.evidence_requirements:
            if candidate.id == requirement_id:
                return candidate
        raise KeyError(f"this plan states no requirement {requirement_id!r}")

    def _translation_and_workflow_agree(self) -> None:
        """Reject a translation or a workflow that does not prove this plan's requirements.

        The compiler builds a `Workflow` from a `Translation` only once every
        requirement is carried out, exactly once, by an operation that agrees
        with it field for field (`harness.plan.model.proof.mismatches`); a step naming an
        operation the translation lacks, or evidence bound to a requirement
        the plan lacks or a source the workflow never selected, is a wiring
        fault rather than a proposal to report back.
        """
        if (self.translation is None) != (self.workflow is None):
            raise ValueError("a plan carries its translation and its workflow together")
        if self.translation is None or self.workflow is None:
            return

        by_id = {requirement.id: requirement for requirement in self.evidence_requirements}
        carried_out: dict[str, list[str]] = {rid: [] for rid in by_id}
        unknown_requirements = sorted(
            operation.id
            for operation in self.translation.operations
            if operation.requirement_id not in by_id
        )
        if unknown_requirements:
            raise ValueError(
                f"operations name requirements this plan does not state: {unknown_requirements!r}"
            )
        for operation in self.translation.operations:
            carried_out[operation.requirement_id].append(operation.id)
        unsatisfied = sorted(rid for rid, op_ids in carried_out.items() if not op_ids)
        if unsatisfied:
            raise ValueError(f"requirements no operation carries out: {unsatisfied!r}")
        duplicated = sorted(rid for rid, op_ids in carried_out.items() if len(op_ids) > 1)
        if duplicated:
            raise ValueError(f"requirements carried out by more than one operation: {duplicated!r}")

        satisfied_by = {rid: op_ids[0] for rid, op_ids in carried_out.items()}
        operations_by_id = {operation.id: operation for operation in self.translation.operations}
        disagreements = sorted(
            f"{op_id!r} on requirement {rid!r}: {problems!r}"
            for rid, op_id in satisfied_by.items()
            if (problems := mismatches(by_id[rid], operations_by_id[op_id], satisfied_by))
        )
        if disagreements:
            raise ValueError(f"operations disagree with what they carry out: {disagreements!r}")

        operation_ids = set(operations_by_id)
        orphaned = sorted({step.operation_id for step in self.workflow.steps} - operation_ids)
        if orphaned:
            raise ValueError(
                f"workflow steps compile operations the translation lacks: {orphaned!r}"
            )

        unknown_bindings = sorted(
            binding.requirement_id
            for binding in self.workflow.evidence_bindings
            if binding.requirement_id not in by_id
        )
        if unknown_bindings:
            raise ValueError(
                f"evidence is bound to requirements the plan lacks: {unknown_bindings!r}"
            )
        known_spec_ids = {source.spec_id for source in self.workflow.sources}
        unpinned_bindings = sorted(
            binding.step_id
            for binding in self.workflow.evidence_bindings
            if binding.spec_id not in known_spec_ids
        )
        if unpinned_bindings:
            raise ValueError(
                f"evidence is bound to a spec_id the workflow never selected: {unpinned_bindings!r}"
            )

    def amend(
        self,
        *,
        decisions: Sequence[Decision] = (),
        evidence_requirements: Sequence[EvidenceRequirement] = (),
        removed_decisions: Sequence[str] = (),
        removed_evidence_requirements: Sequence[str] = (),
        question: str | None = None,
        answer_mode: AnswerMode | None = None,
        declined: Sequence[Decline] = (),
        asks: Sequence[str] | None = None,
        ask_breakdowns: Sequence[AskBreakdown] = (),
        asks_across_years: Sequence[int] = (),
        answered: Sequence[AskAnswer] = (),
        first_years: Sequence[FirstYear] | None = None,
        dropped: Sequence[int] = (),
    ) -> Plan:
        """Return a new, incremented-version `Plan` with a patch applied.

        The patch is keyed: a decision by its `slot`, a requirement by its
        `id`. An item in `decisions` whose slot this plan already states
        replaces the decision under that slot. One whose slot is new is added.
        An item this plan states and the patch does not mention is carried
        forward unchanged. Removal is stated in `removed_decisions` and
        `removed_evidence_requirements`. It is never inferred from an item's
        absence, since absence means unchanged. `answer_mode` works the same
        way: omitted, the amended plan keeps the mode this plan already
        carries; given, it switches, and the requirements are re-validated
        under the new one.

        The patched plan is validated in full, exactly as a first draft is, so
        it cannot introduce a repeated slot, a citation of a decision it does
        not make, or an uncited decision. Returns to `DRAFT` and clears
        `approved_revision`, `approved_at`, `translation` and `workflow`. An amendment
        (whether it lands before approval or mid-execution) always needs a
        fresh look, and the operations translated from the previous decisions
        may no longer fit the new ones, so the new version starts where a first
        draft does. It clears `period_licences` too, which `propose_plan`
        writes on the amended plan from this one's
        (`period_licences_held`). It keeps `named_years` and
        `projection_asked`, which `propose_plan` replaces with the licence the
        amending turn holds (`harness.pipeline.stated_scope.turn_licence`). The patch
        applies to the plan the model wrote (`authored`), so the amended plan
        carries no `rolling_copies`, `party_copies`, `share_copies` or `money_shares`, and its validation and
        `propose_plan` split it again. It records in `first_served` the years this
        plan covers for each ask it answers, unless an earlier version did.

        Args:
            decisions: The decisions this patch adds or replaces, keyed by
                `slot`. Omit a decision to leave it as it is.
            evidence_requirements: Likewise for the requirements, keyed by
                `id`.
            removed_decisions: The slots of decisions this patch removes.
            removed_evidence_requirements: The ids of requirements this patch
                removes.
            question: The question the amended plan answers. Omitted, the plan
                keeps its own. The requirements and the question are read
                together, so a patch that moves one states the other.
            answer_mode: The mode the amended plan answers under. Omitted, the
                plan keeps its own.
            declined: The declines this patch adds or replaces, keyed by
                `code` and `ask_ref`. A decline naming no ask stays for the
                plan's life: the system still cannot compute what it names.
                One naming an ask replaces whatever accounted for that ask
                before.
            asks: The asks the amended plan accounts for. Omitted, the plan
                keeps its own. A list other than this plan's drops every
                answer and every decline naming an ask, so the patch accounts
                for the new list from scratch.
            ask_breakdowns: The parties each of `asks` breaks down by, read
                with `asks`: omitted with them, the plan keeps its own.
            asks_across_years: The numbers of the asks of `asks` put to one
                figure over several years, read with `asks` as
                `ask_breakdowns` is.
            answered: The answers this patch adds or replaces, keyed by
                `ask`. One replaces whatever accounted for its ask before,
                a decline included.
            first_years: The first years on record the amended plan reads
                its datasets' whole history from (`whole_history_split`).
                Omitted, it keeps this plan's for the dataset requirements
                it still states.
            dropped: The numbers of the asks the user's amendment removes
                from the plan, which join `dropped_asks`. Whatever answered
                or declined one before goes. An ask recorded there stays
                until a patch answers or declines it, or replaces the asks.

        Returns:
            A new `Plan`; `self` is unchanged.

        Raises:
            ValueError: If a removal names a slot or id this plan does not
                state.
        """
        breakdowns = self.ask_breakdowns if asks is None else tuple(ask_breakdowns)
        across_years = self.asks_across_years if asks is None else tuple(asks_across_years)
        asks = self.asks if asks is None else tuple(asks)
        requirements = patched(
            authored(self).evidence_requirements,
            evidence_requirements,
            removed_evidence_requirements,
            key="id",
        )
        if first_years is None:
            stated = {r.id for r in requirements if isinstance(r, DatasetRequirement)}
            first_years = [entry for entry in self.first_years if entry.requirement_id in stated]
        return Plan.model_validate(
            {
                **self.model_dump(),
                "question": self.question if question is None else question,
                "answer_mode": self.answer_mode if answer_mode is None else answer_mode,
                "decisions": patched(self.decisions, decisions, removed_decisions, key="slot"),
                "evidence_requirements": requirements,
                "rolling_copies": (),
                "party_copies": (),
                "share_copies": (),
                "money_shares": (),
                "whole_sums": (),
                "first_years": tuple(first_years),
                **_patched_accounts(
                    self,
                    answered=answered,
                    declined=declined,
                    same_asks=asks == self.asks,
                    dropped=dropped,
                ),
                "asks": asks,
                "first_served": _first_served(self),
                "ask_breakdowns": breakdowns,
                "asks_across_years": across_years,
                "period_licences": (),
                "translation": None,
                "workflow": None,
                "version": self.version + 1,
                "previous_version": self.version,
                "status": PlanStatus.DRAFT,
                "approved_revision": None,
                "approved_at": None,
            }
        )

    def with_translation(self, *, translation: Translation, workflow: Workflow) -> Plan:
        """Return a new `PENDING_APPROVAL` `Plan` carrying what will run.

        `version` is unchanged: translating a draft completes it, so one
        version stays one thing the user reviewed and approves by number.

        Args:
            translation: The operations the plan's requirements resolve into.
            workflow: The steps the compiler built from them.

        Returns:
            A new `Plan`; `self` is unchanged.

        Raises:
            ValueError: If this plan is not a `DRAFT`, since translating a
                plan the user has already seen would overwrite what they saw;
                or if the workflow does not compile this translation.
        """
        self._require(PlanStatus.DRAFT, to_be="translated")
        return Plan.model_validate(
            {
                **self.model_dump(),
                "decisions": self.decisions,
                "evidence_requirements": self.evidence_requirements,
                "translation": translation,
                "workflow": workflow,
                "status": PlanStatus.PENDING_APPROVAL,
            }
        )

    def approve(self, *, at: datetime) -> Plan:
        """Return a new `Plan` marked `APPROVED`, recording what was approved and when.

        The harness workflow's `approve` node enforces the actual gate; this
        records the resulting state, the revision it applies to, which
        `start_execution` checks against, and `at` as `approved_at`, from
        which `harness.pipeline.execution.entry.execute_approved_plan` measures how long the
        approval stays in force.

        Args:
            at: When the user approved the plan, timezone-aware.

        Raises:
            ValueError: If the plan is not awaiting approval. Approving a
                second time, or approving a plan already answered, would
                overwrite the record of the first answer.
        """
        self._require(PlanStatus.PENDING_APPROVAL, to_be="approved")
        return self.model_copy(
            update={
                "status": PlanStatus.APPROVED,
                "approved_revision": plan_revision(self),
                "approved_at": at,
            }
        )

    def start_execution(self) -> Plan:
        """Return a new `Plan` marked `EXECUTING`.

        Raises:
            ValueError: If the plan is not `APPROVED`, or if its content no
                longer hashes to `approved_revision` -- the user approved
                something else.
        """
        self._require(PlanStatus.APPROVED, to_be="executed")
        current = plan_revision(self)
        if current != self.approved_revision:
            raise ValueError(
                f"this plan's content ({current}) is not what was approved "
                f"({self.approved_revision}); it needs approving again"
            )
        return self.model_copy(update={"status": PlanStatus.EXECUTING})

    def complete(self) -> Plan:
        """Return a new `Plan` marked `COMPLETED`; only a run in progress completes."""
        self._require(PlanStatus.EXECUTING, to_be="completed")
        return self.model_copy(update={"status": PlanStatus.COMPLETED})

    def fail(self) -> Plan:
        """Return a new `Plan` marked `FAILED`; only a run in progress fails."""
        self._require(PlanStatus.EXECUTING, to_be="marked failed")
        return self.model_copy(update={"status": PlanStatus.FAILED})

    def _require(self, *allowed: PlanStatus, to_be: str) -> None:
        if self.status not in allowed:
            wanted = " or ".join(status.value for status in allowed)
            raise ValueError(
                f"this plan is {self.status.value}, so it cannot be {to_be}; "
                f"that takes a plan that is {wanted}"
            )


def plan_revision(plan: Plan) -> str:
    """Return the content hash identifying one revision of `plan`.

    Covers everything a user reviews -- question, decisions, requirements,
    translation, workflow, version -- and leaves out `status`,
    `approved_revision` and `approved_at`, so approving a revision does not
    change the value that was approved. A `HASHED_WHEN_SET` field enters once it holds
    something other than its default (`dfo_analysis_engine.spec.hashed_fields.revision_content`), so
    a plan saved without the field keeps its revision. Canonical JSON
    (RFC 8785) under SHA-256, the same discipline the data services use for
    their own identities.
    """
    content = revision_content(plan, exclude={"status", "approved_revision", "approved_at"})
    return canonical_digest(content)


def plan_origins(plan: Plan) -> dict[str, str]:
    """Each copy's id in `plan` mapped to the id of the model's requirement it copies:
    a copy over a whole history (`rolling_copies`) to its origin, and a copy for the
    readers across parties (`party_copies`) or for a share (`share_copies`) to its origin's
    origin."""
    rolling = copy_origins(plan.rolling_copies)
    return rolling | {
        copy_id: rolling.get(origin_id, origin_id)
        for copy_id, origin_id in _copied_reads(plan).items()
    }


def _copied_reads(plan: Plan) -> dict[str, str]:
    """Each copy of `plan` for the readers across parties, or for a share, mapped to the
    requirement it copies, itself no such copy."""
    party = {copy.copy_id: copy.origin_id for copy in plan.party_copies}
    return party | {
        copy.copy_id: party.get(copy.origin_id, copy.origin_id) for copy in plan.share_copies
    }


def split_of(plan: Plan) -> HistorySplit:
    """`plan`'s requirements as they run, each whole-history read serving only its rolling-start readers.

    The split of its requirements under the results answering it and its
    `first_years`, continued from its `rolling_copies` (`whole_history_split`), each
    of its `party_copies` and `share_copies` read as its origin for a first year and named by it
    (`HistorySplit.party`). On a plan already split it is the identity. It names each whole
    `plan.whole_sums` sums, and each copy of one (`HistorySplit.summed`).
    """
    party = _copied_reads(plan)
    split = whole_history_split(
        plan.evidence_requirements,
        answering=answering_results(plan),
        first_years=plan.first_years,
        copies=plan.rolling_copies,
        aliases=party,
    )._replace(party=party)
    if not plan.whole_sums:
        return split
    wholes = {entry.whole_id for entry in plan.whole_sums}
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    kept = {
        entry.sum_id: whole_read(*pair).across
        for entry in plan.whole_sums
        if (pair := whole_and_part(by_id, entry.whole_id)) is not None
    }
    origins = split.origins()
    return split._replace(
        summed=frozenset(
            requirement.id
            for requirement in split.requirements
            if origins.get(requirement.id, requirement.id) in wholes
        ),
        sums=plan.whole_sums,
        kept_open={
            requirement.id: kept[origin]
            for requirement in split.requirements
            if (origin := origins.get(requirement.id, requirement.id)) in kept
        },
    )


def unsplit(plan: Plan) -> Plan:
    """`plan` without its `rolling_copies`, `party_copies` and `share_copies`, and with the
    fields the splits and pricing write empty.

    Every input naming a copy names its origin again, and `rolling_copies`,
    `party_copies`, `share_copies`, `money_shares` and `first_years` are empty. The aggregates `whole_sums`
    names stay. The split of the result under `plan`'s `first_years` is `plan` again, and on
    a plan with no copies this changes only `money_shares` and `first_years`. The result is not
    validated, since a rolling-start read in it needs the first years it no
    longer carries. `translation` and `workflow` are `plan`'s own.
    """
    plan = without_share_copies(plan)
    origins = copy_origins(plan.rolling_copies)
    return plan.model_copy(
        update={
            "evidence_requirements": tuple(
                reading(requirement, origins)
                for requirement in party_totals_unsplit(
                    plan.evidence_requirements, plan.party_copies
                )
                if requirement.id not in origins
            ),
            "rolling_copies": (),
            "party_copies": (),
            "money_shares": (),
            "first_years": (),
        }
    )


def without_share_copies(plan: Plan) -> Plan:
    """`plan` with each share reading the requirements its copies copy (`share_unsplit`)."""
    if not plan.share_copies:
        return plan
    return plan.model_copy(
        update={
            "evidence_requirements": tuple(
                share_unsplit(plan.evidence_requirements, plan.share_copies)
            ),
            "share_copies": (),
        }
    )


def share_ids(plan: Plan) -> frozenset[str]:
    """The shares and ratios of `plan` that follow the rule of a share, current prices: its
    shares less those of a change over time (`divides_change`), which are in the prices of that
    change, and each one pricing recorded (`Plan.money_shares`). A plan of an earlier release
    can record one of a change, which keeps the prices it was approved in."""
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    return frozenset(
        requirement.id
        for requirement in plan.evidence_requirements
        if isinstance(requirement, ShareOfRequirement) and not divides_change(by_id, requirement.id)
    ) | {share.requirement_id for share in plan.money_shares}


def with_share_copies(
    plan: Plan, datasets: Collection[str], money_shares: Sequence[MoneyShare] = ()
) -> Plan:
    """`plan` holding `money_shares`, with each dataset requirement of `datasets` that a share
    (`share_ids`) and something else both read copied for the share (`share_split`)."""
    plan = plan.model_copy(update={"money_shares": tuple(money_shares)})
    requirements, copies = share_split(
        plan.evidence_requirements,
        datasets,
        shares=share_ids(plan),
        answering=answering_results(plan),
    )
    if not copies:
        return plan
    return Plan.model_validate(
        {**plan.model_dump(), "evidence_requirements": requirements, "share_copies": copies}
    )


def read_by_shares(plan: Plan) -> frozenset[str]:
    """The dataset requirements only the shares of `plan` (`share_ids`) are worked out from."""
    return share_amounts(
        plan.evidence_requirements, shares=share_ids(plan), answering=answering_results(plan)
    )


def requirements_as_read(plan: Plan) -> dict[str, EvidenceRequirement]:
    """`plan`'s requirements by id, as their data is checked: one read only by shares that
    pricing settled in current prices (`MoneyShare.in_current`) is held to the currency of the
    unit it states and to no prices, whatever its amounts were asked in. Any other is held to
    what it states, as on a plan of an earlier release, whose run keeps its submission."""
    shares = share_amounts(
        plan.evidence_requirements,
        shares={share.requirement_id for share in plan.money_shares if share.in_current},
        answering=answering_results(plan),
    )
    return {
        requirement.id: requirement.model_copy(
            update={
                "unit": None,
                "search_unit": SearchUnit.model_validate(requirement.unit.model_dump()),
            }
        )
        if requirement.id in shares
        and isinstance(requirement, DatasetRequirement)
        and requirement.unit is not None
        else requirement
        for requirement in plan.evidence_requirements
    }


def authored(plan: Plan) -> Plan:
    """`plan` as the model wrote it: `unsplit`, and without the aggregates `whole_sums` names.

    Every input naming such an aggregate names its whole again, and
    `whole_sums` is empty (`without_whole_sums`). `propose_plan` adds them
    again from Search's answer for each whole (`harness.agents.planner.submit.chain.admit`),
    and `with_authored_requirements` from the plan's record of them.
    """
    written = unsplit(plan)
    if not plan.whole_sums:
        return written
    return written.model_copy(
        update={
            "evidence_requirements": tuple(
                without_whole_sums(written.evidence_requirements, plan.whole_sums)
            ),
            "whole_sums": (),
        }
    )


def with_authored_requirements(plan: Plan, requirements: Sequence[EvidenceRequirement]) -> Plan:
    """`plan` stating `requirements` in place of those the model wrote, split again under its `first_years`.

    `requirements` stand for `authored(plan)`'s. The result carries them with
    the aggregates `plan.whole_sums` names over wholes they state with their
    parts (`whole_sums_made`, `with_whole_sums`), and their
    split (`split_of`) in `evidence_requirements` and `rolling_copies`, then each of
    `plan.party_copies` whose origin it still states copied again
    (`party_totals_split`), and the shares split as in `plan` (`share_split`), and a copy that
    copies the same origin in `plan` keeps `plan`'s pin for it, its own windowed pin
    (`harness.agents.planner.submit.chain._window_pins`).

    Raises:
        ValueError: If the plan stating `requirements`, or its split, does
            not validate.
    """
    origins = plan_origins(plan)
    pins = {
        requirement.id: requirement.source_spec_id
        for requirement in plan.evidence_requirements
        if requirement.id in origins and isinstance(requirement, DatasetRequirement)
    }
    sums = whole_sums_made(requirements, plan.whole_sums)
    stated_shares = {
        requirement.id
        for requirement in requirements
        if isinstance(requirement, ShareOfRequirement | QuotientRequirement)
    }
    stated = Plan.model_validate(
        {
            **plan.model_dump(),
            "evidence_requirements": tuple(with_whole_sums(requirements, sums)),
            "rolling_copies": (),
            "party_copies": (),
            "share_copies": (),
            "money_shares": tuple(
                share for share in plan.money_shares if share.requirement_id in stated_shares
            ),
            "whole_sums": sums,
        }
    )
    split = split_of(stated)
    rolling = split.origins()
    # The party copies' origins still stated, a dataset requirement or its copy over
    # its whole history.
    stated_ids = {requirement.id for requirement in split.requirements}
    requirements_after, party = party_totals_split(
        split.requirements,
        [copy.origin_id for copy in plan.party_copies if copy.origin_id in stated_ids],
    )
    requirements_after, shares = share_split(
        requirements_after,
        [copy.origin_id for copy in plan.share_copies],
        shares=share_ids(stated),
        answering=answering_results(stated),
    )
    if not split.copies and not party and not shares:
        return stated
    named = {copy.copy_id: copy.origin_id for copy in party}
    named |= {copy.copy_id: named.get(copy.origin_id, copy.origin_id) for copy in shares}
    kept = rolling | {copy: rolling.get(origin, origin) for copy, origin in named.items()}
    return Plan.model_validate(
        {
            **stated.model_dump(),
            "evidence_requirements": tuple(
                requirement.model_copy(update={"source_spec_id": pins[requirement.id]})
                if requirement.id in pins and kept.get(requirement.id) == origins[requirement.id]
                else requirement
                for requirement in requirements_after
            ),
            "rolling_copies": split.copies,
            "party_copies": party,
            "share_copies": shares,
        }
    )


def restated_to_anchors(plan: Plan, *, anchors: Mapping[str, int]) -> Plan:
    """`plan` with each rolling requirement's years stated from the newest year `anchors` gives it.

    `anchors` holds a newest year for every requirement of `plan` that rolls
    (`rolls`), copies included, as the run resolves it for the requirement's
    group. Each rolling year moves by that year less the newest year the
    requirement states (`RelativePeriod.latest_implied_by`), either way, and
    keeps its offset. A fixed year stays. A copy moves with the requirement
    it copies. Where no year moves, `plan` itself comes back, with its
    revision. Otherwise the result is `plan` stating the moved requirements,
    split again (`with_authored_requirements`), and so held to every rule a
    proposal is. `plan` is a draft. A translation states the years too, and
    `restated_translation` moves them by the same years.

    Raises:
        KeyError: `anchors` does not name exactly the rolling requirements of
            `plan`.
        RollingPlanError: `RollingIssue.YEARS_DISAGREE`, naming each
            requirement that `anchors` gives one newest year and a copy of it
            another, since the one year the model wrote cannot state both.
        ValueError: A moved requirement or the moved plan breaks a plan rule,
            raised as validating a proposal raises it.
    """
    moves = _rolling_moves(plan, anchors=anchors)
    if not any(moves.values()):
        return plan
    return with_authored_requirements(
        plan,
        [
            moved(requirement, by=moves[requirement.id])
            if moves.get(requirement.id)
            else requirement
            for requirement in authored(plan).evidence_requirements
        ],
    )


def restated_translation(
    translation: Translation, *, plan: Plan, anchors: Mapping[str, int]
) -> Translation:
    """`translation` of `plan` with each operation's years moved as `restated_to_anchors` moves its requirement's.

    An operation repeats its requirement's years and `rolling`
    (`harness.plan.model.proof.mismatches`), so each operation carrying out a rolling
    requirement, a copy's included, moves by that requirement's years. Where
    no year moves, `translation` itself comes back.

    Raises:
        KeyError, RollingPlanError, ValueError: As `restated_to_anchors`.
    """
    moves = _rolling_moves(plan, anchors=anchors)
    if not any(moves.values()):
        return translation
    return Translation.model_validate(
        {
            **translation.model_dump(),
            "operations": [
                moved(operation, by=moves[operation.requirement_id])
                if moves.get(operation.requirement_id)
                else operation
                for operation in translation.operations
            ],
        }
    )


def restatements(plan: Plan, restated: Plan) -> tuple[Restatement, ...]:
    """Each requirement of `plan` whose rolling years `restated` states otherwise, in plan order.

    `restated` is `plan` as `restated_to_anchors` returns it. A copy is left
    out: it moves with the requirement it copies, and the model wrote only
    that one.
    """
    copies = plan_origins(plan)
    moved: list[Restatement] = []
    for requirement in plan.evidence_requirements:
        if requirement.id in copies or not rolls(requirement):
            continue
        after = restated.requirement(requirement.id)
        years_from = tuple(year for year, _ in rolling_years(requirement))
        years_to = tuple(year for year, _ in rolling_years(after))
        if years_from != years_to:
            moved.append(
                Restatement(
                    requirement_id=requirement.id,
                    anchor=stated_newest(after),
                    years_from=years_from,
                    years_to=years_to,
                )
            )
    return tuple(moved)


def _rolling_moves(plan: Plan, *, anchors: Mapping[str, int]) -> dict[str, int]:
    """How many years each rolling requirement of `plan` moves to the newest year `anchors` gives it.

    Keyed by every rolling requirement's id, each copy's beside its origin's,
    the two moving alike. Raises as `restated_to_anchors`.
    """
    rolling = {requirement.id for requirement in plan.evidence_requirements if rolls(requirement)}
    if anchors.keys() != rolling:
        raise KeyError(
            f"anchors name {sorted(anchors)!r} where the plan's rolling requirements are "
            f"{sorted(rolling)!r}"
        )
    origins = plan_origins(plan)
    newest: dict[str, set[int]] = {}
    for requirement_id, year in anchors.items():
        newest.setdefault(origins.get(requirement_id, requirement_id), set()).add(year)
    if torn := sorted(origin for origin, years in newest.items() if len(years) > 1):
        stated = "; ".join(f"{origin!r} {sorted(newest[origin])!r}" for origin in torn)
        raise RollingPlanError(
            RollingIssue.YEARS_DISAGREE,
            f"{torn!r} and their copies over the dataset's whole history count from different "
            f"newest years ({stated}), and one requirement states one; read the whole history "
            "and the stated years through requirements of their own",
            requirement_ids=torn,
        )
    moves: dict[str, int] = {}
    for requirement in plan.evidence_requirements:
        if requirement.id in rolling:
            (year,) = newest[origins.get(requirement.id, requirement.id)]
            moves[requirement.id] = year - stated_newest(requirement)
    return moves


def _check_first_years(plan: Plan) -> None:
    """Reject `first_years` naming a requirement twice, or one that is no dataset requirement of `plan`."""
    named = [entry.requirement_id for entry in plan.first_years]
    reject_repeats(named, what="first year")
    datasets = {r.id for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)}
    if unknown := sorted(set(named) - datasets):
        raise ValueError(f"first years name no dataset requirement of this plan: {unknown!r}")


def _first_year_unknown(plan: Plan, requirement_id: str) -> RollingPlanError:
    """`RollingIssue.NEEDS_OPEN_PERIOD` for a dataset requirement read from a first year `plan` does not hold.

    It carries the requirement's pin as `spec_id`, `None` when it pins
    none. `harness.agents.planner.submit` words it from what the session read.
    """
    requirement = plan.requirement(requirement_id)
    assert isinstance(requirement, DatasetRequirement), requirement
    return RollingPlanError(
        RollingIssue.NEEDS_OPEN_PERIOD,
        f"{requirement_id!r} is read from a start that follows the newest data, which needs "
        "the first year its dataset holds, and none is on record. Where the window covers "
        "several years, state the start as a fixed year and roll only the end; a window of "
        "one year cannot, so drop `rolling` and `period_end_open` there for fixed years",
        requirement_ids=[requirement_id],
        fault=OpenPeriodFault.FIRST_YEAR_UNKNOWN,
        spec_id=requirement.source_spec_id,
    )


def _check_copies_are_the_split(plan: Plan) -> None:
    """Reject `rolling_copies` other than the split of the plan the model wrote.

    The split of `unsplit(plan)` under `plan.first_years` has to give
    `plan`'s requirements and copies, apart from each copy's
    `source_spec_id`, which `harness.agents.planner.submit.chain._window_pins` moves to the
    copy's own windowed pin.
    """
    written = unsplit(plan)
    again = whole_history_split(
        written.evidence_requirements,
        answering=answering_results(written),
        first_years=plan.first_years,
        copies=(),
    )
    copies = {copy.copy_id for copy in plan.rolling_copies}
    plan = without_share_copies(plan)
    held = party_totals_unsplit(plan.evidence_requirements, plan.party_copies)
    if again.copies != plan.rolling_copies or _unpinned(again.requirements, copies) != _unpinned(
        held, copies
    ):
        raise ValueError(
            "the plan's rolling copies are not the split of the requirements the model wrote"
        )


def _unpinned(
    requirements: Iterable[EvidenceRequirement], copies: Collection[str]
) -> list[EvidenceRequirement]:
    """`requirements` with the pin of each dataset requirement among `copies` cleared."""
    return [
        requirement.model_copy(update={"source_spec_id": None})
        if requirement.id in copies and isinstance(requirement, DatasetRequirement)
        else requirement
        for requirement in requirements
    ]


def _check_party_copies_are_the_split(plan: Plan) -> None:
    """Reject `party_copies` other than the split of the plan less them under their origins.

    Each copy copies a dataset requirement once, and the plan's requirements are
    `party_totals_split` of the plan less its party copies (`party_totals_unsplit`)
    over the copies' origins, apart from each copy's `source_spec_id`, which
    `harness.agents.planner.submit.chain._window_pins` moves to a copy leaving the
    group totals out.
    """
    plan = without_share_copies(plan)
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    origins = [copy.origin_id for copy in plan.party_copies]
    reject_repeats(origins, what="party-totals copy origin")
    if any(not isinstance(by_id.get(origin), DatasetRequirement) for origin in origins):
        raise ValueError("a party-totals copy copies no dataset requirement of the plan")
    held = party_totals_unsplit(plan.evidence_requirements, plan.party_copies)
    again, made = party_totals_split(held, origins)
    copies = {copy.copy_id for copy in plan.party_copies}
    if made != plan.party_copies or _unpinned(again, copies) != _unpinned(
        plan.evidence_requirements, copies
    ):
        raise ValueError(
            "the plan's party-totals copies are not the split of the requirements it states"
        )


def _check_money_shares(plan: Plan) -> None:
    """Reject `money_shares` naming a requirement twice, or one that divides nothing."""
    named = [share.requirement_id for share in plan.money_shares]
    reject_repeats(named, what="share of money")
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    if any(not isinstance(by_id.get(n), ShareOfRequirement | QuotientRequirement) for n in named):
        raise ValueError("a share of money names no share or ratio of the plan")


def _check_share_copies_are_the_split(plan: Plan) -> None:
    """Reject `share_copies` other than the split of the plan less them over the dataset
    requirements they copy (`share_split`), apart from each copy's `source_spec_id`, which
    pricing moves to the series in the share's prices."""
    held = without_share_copies(plan)
    datasets = {
        copy.origin_id
        for copy in plan.share_copies
        if isinstance(plan.requirement(copy.copy_id), DatasetRequirement)
    }
    again, made = share_split(
        held.evidence_requirements,
        datasets,
        shares=share_ids(held),
        answering=answering_results(held),
    )
    copies = {copy.copy_id for copy in plan.share_copies}
    if made != plan.share_copies or _unpinned(again, copies) != _unpinned(
        plan.evidence_requirements, copies
    ):
        raise ValueError("the plan's share copies are not the split of the requirements it states")


def _check_whole_sums(plan: Plan) -> None:
    """Reject `whole_sums` other than the aggregates `with_whole_sums` adds to the plan the
    model wrote.

    Each names a whole opening a side of the flow, one sum per whole, under an
    id of its own, and the plan less its copies (`unsplit`) states exactly the
    plan the model wrote (`authored`) with those aggregates added.
    """
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    for entry in plan.whole_sums:
        pair = whole_and_part(by_id, entry.whole_id)
        if pair is None or opened_role(*pair) is None:
            raise ValueError(
                f"the plan's sum {entry.sum_id!r} names {entry.whole_id!r}, which is no whole "
                "opening a donor or recipient side of this plan"
            )
    wholes = [entry.whole_id for entry in plan.whole_sums]
    if len(set(wholes)) != len(wholes):
        raise ValueError("the plan sums one whole twice")
    written = unsplit(plan).evidence_requirements
    if with_whole_sums(authored(plan).evidence_requirements, plan.whole_sums) != list(written):
        raise ValueError(
            "the plan's whole sums are not the aggregates its wholes take over the requirements "
            "the model wrote"
        )


def answering_results(plan: Plan) -> dict[str, int | None]:
    """The requirements whose results answer `plan`, each with the ask it answers.

    Every output `plan.answered` names, keyed to its ask, and, under
    `AnswerMode.COMPUTED` or for a plan that answers no ask, every
    requirement nothing else reads, keyed to `None`. The validator
    (`unstated_result_scopes`) and the plan card
    (`harness.cards.plan_card.steps.answer_scopes`) read this one set.
    """
    outputs: dict[str, int | None] = {}
    for answer in plan.answered:
        for output in answer.outputs:
            outputs.setdefault(output, answer.ask)
    if plan.answer_mode is AnswerMode.COMPUTED or not plan.answered:
        read = {
            input_id
            for requirement in plan.evidence_requirements
            for input_id in inputs_of(requirement)
        }
        for requirement in plan.evidence_requirements:
            if requirement.id not in read:
                outputs.setdefault(requirement.id, None)
    return outputs


def _asks_listing_a_total(
    plan: Plan, shapes: Mapping[str, FrameShape], previous: Plan | None
) -> dict[int, tuple[PartyRole, ...]]:
    """The parties each answered ask of `plan` totals across (`AskBreakdown.over`) that every
    output of it keeps open, less those it also lists: no output holds the total. An ask
    `previous`, the plan an amendment changes, answered the same way is left out."""
    outputs = {answer.ask: answer.outputs for answer in plan.answered}
    found: dict[int, tuple[PartyRole, ...]] = {}
    for breakdown in plan.ask_breakdowns:
        answers = outputs.get(breakdown.ask, ())
        words = tuple(
            word
            for word in breakdown.over
            if not any(same_party(flow_word(listed), word) for listed in breakdown.by)
            and answers
            and all(
                any(role.open and _keeps_word(role, word) for role in shapes[output].roles)
                for output in answers
            )
        )
        if words and not (previous is not None and _answered_alike(plan, previous, breakdown)):
            found[breakdown.ask] = words
    return found


def _answered_alike(plan: Plan, previous: Plan, breakdown: AskBreakdown) -> bool:
    """Whether `previous` holds the ask of `breakdown` with the same parties and answers it
    from the same requirements as `plan`."""

    def answer(held: Plan) -> tuple[object, ...]:
        written = {each.id: each for each in authored(held).evidence_requirements}
        outputs = next((a.outputs for a in held.answered if a.ask == breakdown.ask), ())
        steps = {
            step for output in outputs if output in written for step in upstream(output, written)
        }
        return (
            held.asks[breakdown.ask : breakdown.ask + 1],
            [each for each in held.ask_breakdowns if each.ask == breakdown.ask],
            set(outputs),
            {step: written[step] for step in steps},
        )

    return answer(plan) == answer(previous)


def unstated_result_scopes(plan: Plan, *, previous: Plan | None = None) -> list[ResultScopeGap]:
    """Each answering result of `plan` that keeps an open role no step or decision states.

    A dataset requirement's `across` reads every member of a party nobody
    named (`harness.plan.shapes.rules.RoleDimension.open`). Every verb but an
    aggregate carries that dimension through, so a growth read straight off
    it is one growth per member, which a question asking for the total does
    not want. A result kept per member of such a party passes when the plan
    states that scope: a step on its way to the result operates over the
    role by name (`operand_roles`: a rank ordering it, a share or quotient
    keyed on it, an aggregate totalling by it, or a place-level filter on it,
    since `_filter_shape` refuses an `EntityIn` naming a member of an open
    role, by `unknown_names`), or, like `denominator_scope='pooled'`
    (`check_population_claims_are_cited`), the dataset requirement that
    opened the role cites a decision whose `fixes` states its `across`, every
    word of it. An ask the result answers states the scope too, for itself
    alone, when it breaks down by that party (`AskBreakdown.by`), in a word
    the role's dimension keeps (`_keeps_word`): it asks for one figure per
    member. Another ask the same result answers has its own gap. A
    result that sums the role away first, through an aggregate, keeps no
    open role and passes.

    An aggregate totalling by the role states no scope for an ask that totals
    across that party (`AskBreakdown.over`) and has no output holding the
    total (`_asks_listing_a_total`): the ask states the opposite. A rank, a
    share or a filter works on the members themselves, so it states the scope
    whatever the ask totals across. An ask `previous`, the plan an amendment
    changes, answered the same way has no such gap.

    The results checked are those `answering_results` names, except a
    dataset requirement of an `AnswerMode.SERIES` plan that no ask names:
    that is the series retrieved as asked, one per member, for a chart to
    draw. Requires a plan whose requirements already validated, and reads
    them as they run (`split_of`), naming for each gap the dataset
    requirement the model wrote.
    """
    split = split_of(plan)
    requirements_by_id = {requirement.id: requirement for requirement in split.requirements}
    decisions = {decision.slot: decision for decision in plan.decisions}
    shapes = _split_shapes(split)
    by = {breakdown.ask: breakdown.by for breakdown in plan.ask_breakdowns}
    totalled = _asks_listing_a_total(plan, shapes, previous)
    asks: dict[str, list[int]] = {}
    for answer in plan.answered:
        for output in answer.outputs:
            asks.setdefault(output, []).append(answer.ask)
    gaps: list[ResultScopeGap] = []
    for output_id, ask in answering_results(plan).items():
        if (
            ask is None
            and plan.answer_mode is AnswerMode.SERIES
            and is_dataset(requirements_by_id[output_id])
        ):
            continue
        listed_at: dict[tuple[str | None, str], str] = {}
        operated: set[tuple[str | None, str]] = set()
        for step_id in upstream(output_id, requirements_by_id):
            keys = operand_roles(requirements_by_id[step_id], shapes)
            if isinstance(requirements_by_id[step_id], AggregateRequirement):
                listed_at |= dict.fromkeys(keys, step_id)
            else:
                operated |= keys
        for role in shapes[output_id].roles:
            key = (role.role, role.requirement_id)
            if not role.open or key in operated:
                continue
            dataset = requirements_by_id[role.requirement_id]
            assert isinstance(dataset, DatasetRequirement)
            assert role.role is not None, "an open dimension is one `across` word"
            unlisted = [
                each
                for each in asks.get(output_id, [ask])
                if each is None or not any(_keeps_word(role, word) for word in by.get(each, ()))
            ]
            if key in listed_at:
                unlisted = [
                    each
                    for each in unlisted
                    if each is not None
                    and any(_keeps_word(role, word) for word in totalled.get(each, ()))
                ]
            if any(
                (fixes := decisions[slot].fixes) is not None and same(fixes.across, dataset.across)
                for slot in dataset.decision_ids
            ):
                continue
            origin = origin_of(split, dataset.id)
            at = origin_of(split, listed_at[key]) if key in listed_at else None
            gaps += [ResultScopeGap(output_id, each, role.role, origin, at) for each in unlisted]
    return gaps


def unstated_period_reductions(plan: Plan) -> list[PeriodReductionGap]:
    """Each step of `plan` that reduces across years for a result no ask across years asks for.

    A dataset requirement's `period` is the window of the search that found
    its source, which for a question naming no years is every year the
    source holds. An `aggregate` whose `group_by` lacks `period`, or a `rank`
    with a `reduction` and `per_period` unset, turns the years of its input
    into one figure per entity (`years_reduced`). Such a step passes when
    every answering result computed from it (`answering_results`), the step
    included, answers at least one ask and every ask it answers is one
    `plan.asks_across_years` numbers: the asks the orchestrator, which holds
    the user's words, marked as one figure over several years. It passes
    too when `plan.period_licences` holds a licence for it, with its kind
    and `reduction`: the planner, where it reads the user's own words, said
    they ask for that figure (`period_licences_held`). Otherwise a result
    that answers no ask, a step no answering result is computed from, and a
    plan with no asks license nothing.

    Requires a plan whose requirements already validated, and reads them as
    they run (`split_of`). A copy the split adds passes its input's years on
    (`passes_observation_years`), so it reduces none, and each gap's
    `held.dataset_id` names the dataset requirement the model wrote.
    """
    split = split_of(plan)
    requirements_by_id = {requirement.id: requirement for requirement in split.requirements}
    shapes = _split_shapes(split)
    across_years = set(plan.asks_across_years)
    licensed = set(plan.period_licences)
    asks_of: dict[str, list[int]] = {output: [] for output in answering_results(plan)}
    for answer in plan.answered:
        for output in answer.outputs:
            asks_of[output].append(answer.ask)
    gaps: list[PeriodReductionGap] = []
    for step in split.requirements:
        reduced = years_reduced(step, shapes)
        if reduced is None or licence_for(step) in licensed:
            continue
        reduced = reduced._replace(dataset_id=origin_of(split, reduced.dataset_id))
        computed = [
            output for output in asks_of if step.id in upstream(output, requirements_by_id)
        ] or [step.id]
        offending: tuple[str, tuple[int, ...]] | None = None
        asked_across = False
        for output_id in computed:
            asks = asks_of.get(output_id, ())
            unmarked = tuple(ask for ask in asks if ask not in across_years)
            if unmarked or not asks:
                offending = offending or (output_id, unmarked)
            if any(ask in across_years for ask in asks):
                asked_across = True
        if offending is not None:
            gaps.append(
                PeriodReductionGap(
                    step_id=step.id,
                    output_id=offending[0],
                    asks=offending[1],
                    held=reduced,
                    asked_across=asked_across,
                )
            )
    return _one_year_offered(gaps, plan)


def _one_year_offered(gaps: list[PeriodReductionGap], plan: Plan) -> list[PeriodReductionGap]:
    """`gaps` with the one year a refusal offers each step: one `plan` is admitted with once it reads it.

    Each step is offered the first year tried (`_one_year_tried`) whose
    change, made to that step alone, gives a plan that passes
    (`_one_year_admits`). The steps not asked across years that no such
    year passes for are then tried together, each on its first year tried
    and then each on its last: the two sides of one pairing can each match
    the other only once both read one year. Where one of those plans
    passes, each of them is offered its year in it, together with the
    others (`PeriodReductionGap.together_with`). Every other step is
    offered none.
    """
    tried = {gap.step_id: _one_year_tried(gap.held, gap.step_id, plan) for gap in gaps}
    alone: dict[str, OneYearRead] = {}
    for step_id, candidates in tried.items():
        read = next((read for read in candidates if _one_year_admits(plan, {step_id: read})), None)
        if read is not None:
            alone[step_id] = read
    unmet = [
        gap.step_id
        for gap in gaps
        if tried[gap.step_id] and gap.step_id not in alone and not gap.asked_across
    ]
    together: dict[str, OneYearRead] = {}
    if len(unmet) > 1:
        joint = ({step_id: tried[step_id][at] for step_id in unmet} for at in (0, -1))
        together = next((reads for reads in joint if _one_year_admits(plan, reads)), {})
    return [
        gap._replace(
            held=gap.held._replace(one_year=alone.get(gap.step_id, together.get(gap.step_id))),
            together_with=tuple(step_id for step_id in together if step_id != gap.step_id)
            if gap.step_id in together
            else (),
        )
        for gap in gaps
    ]


def _one_year_tried(held: YearsHeld, step_id: str, plan: Plan) -> list[OneYearRead]:
    """The one years tried for `step_id` in `plan`, in order; none where `held` holds no year it can read alone.

    The year first tried is `held.one_year`. Where it follows the newest
    data, the change that reads it makes the step roll, or read a filter
    that rolls, so its rolling year joins the group the step's own rolling
    years would (`rolling_groups`) and is stated under the newest year the
    other rolling years of that group stand for. Where they stand for
    several, the year tried disagrees with one of them, so
    `_one_year_admits` refuses it (`rolling_years_disagree`). The year tried
    next is the last year the step holds today, fixed.
    """
    read = held.one_year
    if read is None:
        return []
    requirements_by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    tried = [OneYearRead(year=held.years.end, offset=None)]
    if read.offset is not None:
        reads, rolling = rolling_reads(requirements_by_id, joining=step_id)
        (members,) = [group for group in rolling_groups(reads, rolling=rolling) if step_id in group]
        newest = {
            period.latest_implied_by(year)
            for member in members
            if member != step_id
            for year, period in rolling_years(requirements_by_id[member])
        }
        year = read.year if not newest else newest.pop() + read.offset
        tried.insert(0, OneYearRead(year=year, offset=read.offset))
    return tried


def _one_year_admits(plan: Plan, reads: Mapping[str, OneYearRead]) -> bool:
    """Whether `plan` passes once each step `reads` names reads its year there (`one_year_followed`).

    The change is made to the plan the model wrote (`authored`), as the
    planner would make it, and passes when that plan validates as a
    `Plan` under `plan`'s `first_years`, the rules every plan
    `propose_plan` records is built under: a rolling year can leave the
    step no year, a fixed year can be passed by a first year that follows
    the newest data, and a window a decision the rank cites fixes stays as
    the decision states it. Validation splits it (`split_of`), so a year
    that follows the newest data reads its dataset's whole history through
    copies of its own and every other result keeps the years it read. A
    dataset whose first year `plan` does not hold cannot be read so, and
    the change fails there.
    """
    followed = list(authored(plan).evidence_requirements)
    for step_id, read in reads.items():
        followed = one_year_followed(followed, step_id, read)
    return _admits(plan, followed)


def keep_years_admits(plan: Plan, step_id: str, change: Mapping[str, object]) -> bool:
    """Whether `plan` passes once the step `step_id` takes the fields `change` states.

    `change` is how a `period_reduction_unstated` refusal has the step keep
    its years (`harness.agents.planner.submit.pins._keep_years`): a `group_by` keeping
    `period`, or `per_period` true. It is made and checked as
    `_one_year_admits` makes and checks a one-year change, so a decision
    the step cites that fixes the field otherwise refuses it. A step the
    model did not write is no change it can make.
    """
    written = authored(plan).evidence_requirements
    if all(step.id != step_id for step in written):
        return False
    followed = [
        type(step).model_validate({**step.model_dump(), **change}) if step.id == step_id else step
        for step in written
    ]
    return _admits(plan, followed)


def _admits(plan: Plan, requirements: Sequence[EvidenceRequirement]) -> bool:
    """Whether the plan `plan`'s author wrote validates with `requirements`, under `plan`'s `first_years`."""
    try:
        Plan.model_validate(
            {
                **authored(plan).model_dump(),
                "evidence_requirements": requirements,
                "first_years": plan.first_years,
                "translation": None,
                "workflow": None,
            }
        )
    except ValueError:
        return False
    return True


def period_licences_held(
    plan: Plan, *, named: Sequence[str], previous: Plan | None
) -> tuple[PeriodLicence, ...]:
    """The licences `plan` holds: those of `previous` it keeps, and one for each step `named`.

    `named` is the `across_years` of the `propose_plan` call that states
    `plan`, the steps whose years the user's own words, as the planner read
    them, ask to combine. `harness.agents.planner.submit.chain.admit` empties it for a call
    made where the planner reads none of those words. A licence of `previous`,
    the plan the call amends, holds while `plan` states a step of its id and
    kind that combines its years with the licensed reduction
    (`keeps_licence`), whatever years it reads: a replan that narrows the
    years to one and a later one that widens them again keep the figure the
    user asked for. It lies unused while a `rank` of its id states no
    `reduction`, and admits the rank again once it states the licensed
    one. An `aggregate` grouping by `period`, a `rank` set `per_period`, a
    step stating another reduction, a step of another kind and a removed
    step drop it, since each states another figure. A step
    renamed together with its decisions holds no licence of its old id, and
    one named again in the same call takes a new one. A first draft
    (`previous` `None`) holds only the steps it names.

    Raises:
        ValueError: If `named` names a step `plan` does not state, or one
            that keeps its years.
    """
    steps = {requirement.id: requirement for requirement in plan.evidence_requirements}
    granted = {name: licence_for(steps.get(name)) for name in named}
    refused = sorted(name for name, licence in granted.items() if licence is None)
    if refused:
        raise ValueError(
            f"`across_years` names {', '.join(map(repr, refused))}, which the plan states as "
            "no step that combines years: name an `aggregate` whose `group_by` leaves out "
            "`period`, or a `rank` with a `reduction` and `per_period` false"
        )
    held = {
        licence.step_id: licence
        for licence in (previous.period_licences if previous is not None else ())
        if keeps_licence(steps.get(licence.step_id), licence)
    }
    held.update((name, licence) for name, licence in granted.items() if licence is not None)
    return tuple(held[step_id] for step_id in steps if step_id in held)


def _patched_accounts(
    plan: Plan,
    *,
    answered: Sequence[AskAnswer],
    declined: Sequence[Decline],
    same_asks: bool,
    dropped: Collection[int],
) -> dict[str, tuple[Any, ...]]:
    """Apply a patch's answers and declines to `plan`'s, and its drops.

    An ask the patch answers or declines is accounted for by the patch alone:
    whatever answered, declined or dropped it before is dropped. A decline
    naming no ask replaces the one with its code, as `patched` keys it.
    An ask in `dropped` joins `dropped_asks`, and whatever answered or
    declined it before goes. Unless `same_asks`, the patch accounts for
    every ask: `plan`'s answers, drops and the declines naming an ask are
    numbered against a list that no longer holds.
    """
    restated = {answer.ask for answer in answered} | {
        decline.ask_ref for decline in declined if decline.ask_ref is not None
    }
    if not same_asks:
        restated |= (
            {answer.ask for answer in plan.answered}
            | {decline.ask_ref for decline in plan.declined if decline.ask_ref is not None}
            | set(plan.dropped_asks)
        )
    dropped = {*dropped, *(number for number in plan.dropped_asks if number not in restated)}
    return {
        "answered": patched(
            tuple(
                answer
                for answer in plan.answered
                if answer.ask not in restated and answer.ask not in dropped
            ),
            answered,
            (),
            key="ask",
        ),
        "declined": patched(
            tuple(
                decline
                for decline in plan.declined
                if decline.ask_ref not in restated and decline.ask_ref not in dropped
            ),
            declined,
            (),
            key="key",
        ),
        "dropped_asks": tuple(sorted(dropped)),
    }


def licensed_include(
    requirement: DatasetRequirement, plan: Plan, block: Mapping[str, Any] | None
) -> tuple[str, ...]:
    """The held-back classes `requirement` is retrieved with, as a window's `include`:
    those the plan's licence (`Plan.named_years`, `Plan.projection_asked`) grants its
    `period` over the runs `block` states (`harness.plan.terms.licence.include_for`). `block`
    is the one `include_block` resolves, `None` where none is on record. A
    requirement whose years follow the newest data opts into none."""
    if requirement.follows_newest:
        return ()
    period = requirement.period
    licence = Licence(named=plan.named_years, projection=plan.projection_asked)
    runs = None if block is None else pin_block_held_back(block)
    return include_for(period.start, period.end, licence=licence, runs=runs)


def stored_plan(raw: str | None, *, state_key: str) -> Plan | None:
    """The plan `raw` holds, the text stored under `state_key`; `None` when it holds none.

    A plan stored in a shape `Plan` rejects, one a release with other fields
    wrote, is no plan, and the omission is logged. Its revision cannot be
    computed, so the answer to its approval card names nothing, and its
    workflow cannot run: the question is planned again. A caller that owns
    the slot tells the two `None`s apart by `raw` and clears it.
    """
    if not raw:
        return None
    try:
        return Plan.model_validate_json(raw)
    except ValidationError as exc:
        warn_left_out(logger, state_key, [exc])
        return None


class DecisionPick(StrictModel):
    """The option `chosen` the user picked on the plan card for the planner
    decision under `slot`, exactly as the decision's `options` states it,
    with the scope the replan for it may change.

    `origin_fixes` is what that decision fixed on the card, which the picked
    option must change. Call C the card's requirements citing `slot`. The
    replan replaces them: `replaced_readings` holds what each root of C
    read (`requirement_roots`, `requirement_readings`), `replaced_kinds`
    the kinds of those roots, which tell a change of shape apart,
    `cited_by_every`
    the decisions every replacing requirement cites, `slot` and each
    decision of the user's every member of C cited, and `cited_by_any` each
    other decision of the user's some member of C cited, which some
    replacing requirement cites. Decisions code writes (`is_code_written`)
    are left out of both, `slot` too when code writes it, as it writes the
    user's prices: admission derives their citations. Everything
    else on the card stands as the planner wrote it: `kept_requirements`
    holds each other requirement's `requirement_digest` by id, and
    `kept_decisions` the `content_digest` of each decision but `slot` and
    those code writes that the user made or a kept requirement cites, by
    slot. Every proposal of the replan is held against them
    (`harness.agents.planner.submit.chain._outside_pick`, `_picked_decision`). Built by
    `on_card`.
    """

    slot: str
    chosen: str
    origin_fixes: DecisionFixes
    replaced_readings: tuple[str, ...]
    replaced_kinds: tuple[str, ...]
    cited_by_every: tuple[str, ...]
    cited_by_any: tuple[str, ...]
    kept_requirements: dict[str, str]
    kept_decisions: dict[str, str]

    @classmethod
    def on_card(cls, card: Plan, *, slot: str, chosen: str, sited: bool = False) -> DecisionPick:
        """The pick of `chosen` for the decision under `slot` on `card`, which fixes
        something, or which the program `card` was lowered from holds a site for
        (`sited`, `harness.agents.planner.draft.lower_ops.Site`), whose switch the server applies as
        an edit of that program: its `origin_fixes` are then empty.

        `card` is the plan as the model wrote it (`authored`), with every
        windowed copy's pin moved back to the pin it copies, as admission
        reads the plan a proposal amends.
        """
        requirements = card.evidence_requirements
        replaced = [r for r in requirements if slot in r.decision_ids]
        kept = [r for r in requirements if slot not in r.decision_ids]
        readings = requirement_readings(requirements)
        code_written = {d.slot for d in card.decisions if is_code_written(d)}
        users = {
            d.slot
            for d in card.decisions
            if d.resolved_by is ResolvedBy.USER and d.slot not in code_written
        }
        cited_by_kept = {cited for requirement in kept for cited in requirement.decision_ids}
        every = users.intersection(*(r.decision_ids for r in replaced))
        some = {cited for requirement in replaced for cited in requirement.decision_ids}
        origin = next(d for d in card.decisions if d.slot == slot)
        if origin.fixes is None and not sited:
            raise ValueError(f"decision {slot!r} fixes nothing, so no option of it can be picked")
        return cls(
            slot=slot,
            chosen=chosen,
            origin_fixes=origin.fixes if origin.fixes is not None else DecisionFixes(),
            replaced_readings=tuple(sorted({readings[r.id] for r in requirement_roots(replaced)})),
            replaced_kinds=tuple(sorted({r.kind for r in requirement_roots(replaced)})),
            cited_by_every=tuple(sorted(({slot} - code_written) | every)),
            cited_by_any=tuple(sorted((users & some) - every)),
            kept_requirements={
                r.id: requirement_digest(r, code_written=code_written) for r in kept
            },
            kept_decisions={
                d.slot: content_digest(d)
                for d in card.decisions
                if d.slot != slot
                and d.slot not in code_written
                and (d.slot in users or d.slot in cited_by_kept)
            },
        )


def pick_of(raw: object) -> DecisionPick | None:
    """The `DecisionPick` a pick stored as its JSON dump states, or `None` when none is stored.

    Raises:
        UnreadablePickError: If `raw` is something other than `None` or a
            dump of a `DecisionPick` this release reads.
    """
    if raw is None:
        return None
    try:
        return DecisionPick.model_validate(raw)
    except ValidationError as exc:
        raise UnreadablePickError("the pick on the plan card cannot be read") from exc
