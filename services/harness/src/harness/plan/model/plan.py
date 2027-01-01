"""The plan: the question, the decisions made on it, the typed requirements they fix, and what will
run.

Every stage returns a new frozen instance, so a revision is a value: `plan_revision` hashes it,
`approve` records the hash, and `start_execution` refuses a plan whose content no longer matches.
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
    """Whether an output's `dimension` has one row per member of the party an ask's `by` names as
    `word`.

    A place keeps no party word, since the plan cannot tell which side of a flow it stands for.
    `country` is kept by the places a measure is about, unless one place is named alone, and by a
    recipient dimension.
    """
    if dimension.breakdown:
        return False
    if word == COUNTRY and dimension.place and not dimension.single:
        return True
    return dimension.role is not None and same_party(flow_word(word), dimension.role)


def roles_not_kept(
    plan: Plan, *, read_whole: Mapping[int, Collection[BreakdownWord]] = MappingProxyType({})
) -> dict[int, tuple[BreakdownWord, ...]]:
    """Each ask whose answer drops a party it breaks down by, with those parties: all of them for
    an ask `answered` does not answer.

    One output must keep every party at once, since an output per party has none of the pairs.
    Otherwise the parties dropped are those the output keeping the most of them lacks. `read_whole`
    has the parties of an ask read as one set's figure, which no output keeps: a plan names a set
    and a country alike, and only admission can tell them apart, by the pinned sources.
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
    """The output keeping the most parties of `by`, the first on a tie, with those it lacks, a party
    in `whole` among them.
    """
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
    """Where the answer to each ask of `dropped` loses a party: the requirement nearest the reads
    that keeps none of its rows apart by a word one of its inputs does, and those words.
    """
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
    """Reject an answer that drops a party its ask breaks down by, unless a `BREAKDOWN_NOT_KEPT`
    decline names the ask.

    A decline under another code names another part of the ask. `Plan` validation knows no
    `read_whole`, so admission checks again with it.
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
    """Reject a share or quotient whose denominator, on a party its ask totals across, names the
    numerator's members alone, so it divides a member by itself.

    A denominator naming no entity there, or another one too, as G7 beside Germany, is admitted. A
    share pooled across its `axis` is refused only for a pool of one. Its `over` and pooled `axis`
    are checked only when `admitting`, for shares changed since `previous`, so a stored plan still
    loads. Entities are compared by the refs `refs` gives, or by name where either has none:
    validation has no refs, so it cannot see an alias, and admission checks again with them.

    Raises `WholeIsItsMemberError` for the first such share or quotient.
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
                # A group counts each of its members, and a name that resolves to no ref counts as
                # itself.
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
    """Reject a share or quotient with `over` unset, answering an ask that totals across no party.

    Its `over` is then the only statement its whole can be held to: US ODA to Kenya on both sides
    would divide the United States by itself. A share keyed by `axis`, a share of a whole, and one
    pooling its axis from one side state their whole otherwise. Only admission runs this, and only
    on shares changed since `previous`, so a plan stored before shares stated `over` still loads.

    Raises `ShareWholeUnstatedError` for the first such share or quotient.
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
    if previous is None:
        return {}
    return {requirement.id: requirement for requirement in authored(previous).evidence_requirements}


def _asks_over(plan: Plan) -> dict[int, tuple[PartyRole, ...]]:
    return {breakdown.ask: breakdown.over for breakdown in plan.ask_breakdowns if breakdown.over}


def _answering_shares(
    answer: AskAnswer, by_id: Mapping[str, EvidenceRequirement]
) -> list[ShareOfRequirement | QuotientRequirement]:
    """The shares and quotients `answer` rests on, less a share pooling its axis from one side."""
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
    if isinstance(requirement, ShareOfRequirement) and requirement.axis is not None:
        return True
    whole = side_dataset(by_id, requirement.denominator.input_id)
    return whole is not None and whole.whole_of is not None


def _pooled_axis(requirement: ShareOfRequirement | QuotientRequirement) -> tuple[str, ...]:
    """The axes a share is keyed by and pooled across. None for a per-axis share, whose axes have
    one member on both sides by design.
    """
    if (
        isinstance(requirement, ShareOfRequirement)
        and requirement.denominator_scope is DenominatorScope.POOLED
    ):
        return key_phrases(requirement.axis)
    return ()


def covered(requirement: DatasetRequirement, plan: Plan) -> DatasetRequirement:
    """Who `requirement` covers, in its fields. A whole covers what it reads on the source the
    workflow retrieves it from, as the compiler reads it. Before compile, the side it opens reads
    open where `plan.whole_sums` sums it.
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
    """The source `plan`'s workflow retrieves `requirement_id` from, `None` before compile or where
    no step retrieves it. A whole's source is viewed with its part's name facts, as compile read
    it.
    """
    return _compiled_sources(plan).get(requirement_id)


# Keyed by the plan's `id`, with a weak reference so that a dropped plan's entry goes.
_COMPILED_SOURCES: dict[int, tuple[weakref.ref[Plan], dict[str, SelectedSource]]] = {}


def _compiled_sources(plan: Plan) -> dict[str, SelectedSource]:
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

    Nothing may read a comparison or a join: that is `UnsupportedPlanError`, the one rule here that
    refuses what the system cannot do rather than a malformed draft. An unread dataset requirement
    is the answer under `AnswerMode.SERIES`, and is refused under `AnswerMode.COMPUTED`, since a
    retrieved series is not the figure asked for.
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
    """The distinct periods the results `outputs` cover, in order. A result no dataset bounds has
    none.
    """
    shapes = frame_shapes(plan)
    covered = {period for output in outputs if (period := shapes[output].period) is not None}
    return tuple(sorted(covered, key=lambda period: (period.start, period.end)))


def _first_served(plan: Plan) -> tuple[ServedYears, ...] | None:
    """The years the first version to answer each ask covered, `plan`'s for an ask none answered
    before. `None`, not known, where `plan` is an amendment without them, or past
    `MAX_FIRST_SERVED` records.
    """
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
    """Each requirement's output shape in a validated plan as it runs, the copies its split adds
    included.
    """
    return _split_shapes(split_of(plan))


def _split_shapes(split: HistorySplit) -> dict[str, FrameShape]:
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
    """Build every requirement's shape after its inputs', refusing the first illegal one.

    `whole_history` gives the first year on record of each dataset read from its start. `summed`
    names the wholes whose opened side an added aggregate sums, and `kept_open` the parties it keeps
    apart. `origins` maps each copy to the requirement it copies, which a refusal names, since the
    model wrote only that one.

    Raises `RollingPlanError`: `SIDE_UNANCHORED` for a step pairing an open side with a newest-year
    side not resolved over it, or `YEARS_RUN_OUT` for one whose years newer data leaves empty or
    takes out of its input.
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
    """Every requirement id after every id it reads, otherwise in the plan's order. An input missing
    from `requirements_by_id` is skipped. The requirements must already be known to form a DAG.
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
    """The shape a fresh retrieval has.

    A role phrase one entity states alone is `single`. The plan cannot tell whether Search binds
    that name to one party, so admission and the compiler check it. The side a whole opens is not
    `single`, since no entity states it.

    StatVars read separately give an uncounted number of measures (`None`), since the plan has no
    source to count them from. The compiler counts them and refuses several where a verb takes one.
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

    The stated source goes with the old pin, apart from a `source_code` in `exact_codes`, the codes
    `spec_id` is exactly. Discovery searches again when a pin and a stated source differ, which
    would bring back the dataset just replaced.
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
    """`plan` with each dataset requirement in `pins` pinned to the series it maps to.

    A decision fixing the old pin moves with it when every requirement citing it pins that one
    series, and one code wrote for the pin takes the new series' slot. A decision whose new slot is
    taken keeps its pin and slot.
    """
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
    """The publisher codes the dataset of the spec block `block` is exactly, none when it cannot be
    read.
    """
    if block is None:
        return frozenset()
    try:
        return frozenset(block_source(block).exact_codes)
    except ValueError:
        return frozenset()


def retrieved_period(requirement: DatasetRequirement, *, first_year: int | None) -> Period:
    """The years a retrieval of `requirement` reads: its period, started at `first_year` where
    given. The plan's shapes and the compiler's both start here, so both check a growth window
    against the same years.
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
    """`requirements`, each rank stating no `among` given the one its input admits. `graph` is every
    requirement the plan will state.

    A rank whose input shape cannot be built, or whose axis names no role of it, keeps `among`
    unset, and `Plan` validation refuses the fault.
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
    """Each rank stating no `reduction` over an input of several roles, with each other role it
    rests on. Validation admits these as `single`, but only the source can say whether each name
    binds one party.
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
    """Whether the phrase `role` names the dimension `entity` is on; any does when `role` is `None`.
    A place word names the place dimension, whose entities state no role or a place phrase.
    """
    if role is None or entity.role == role:
        return True
    return across_party(role) == "place" and place_role(entity.role)


def entities_named(requirement: DatasetRequirement, name: str, role: str | None) -> list[Entity]:
    return [
        entity
        for entity in requirement.entities
        if entity.name == name and stated_under(entity, role)
    ]


def unknown_names(
    names: Iterable[str], role: str | None, requirements: Sequence[DatasetRequirement]
) -> list[str]:
    """Each of `names` that none of `requirements` states, under `role` when given. Such a name
    matches no row, since a breakdown's codes are no entities and analysis-mcp matches code
    labels no plan knows.
    """
    return [
        name
        for name in names
        if not any(entities_named(requirement, name, role) for requirement in requirements)
    ]


def stated_names(requirements: Sequence[DatasetRequirement], role: str | None) -> list[str]:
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
    return any(isinstance(predicate, PlaceLevel) for predicate in predicates)


def states_period_threshold(predicates: Iterable[Predicate]) -> bool:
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
    """The output shape `requirement` produces, raising on the first illegal input. A whole reads
    the side it opens as one closed total, unless it is `summed`.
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
    # `series` leaves an unread dataset requirement as the answer, and is what a plan stored without
    # this field means. `computed` requires each to feed a calculation.
    answer_mode: AnswerMode = Field(
        default=AnswerMode.SERIES,
    )
    # Only decisions that qualify the answer may go past `MAX_PLAN_DECISIONS`.
    decisions: tuple[Decision, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS + MAX_REQUIREMENT_CAVEATS * MAX_HELD_REQUIREMENTS,
    )
    evidence_requirements: tuple[EvidenceRequirement, ...] = Field(
        default=(),
        max_length=MAX_HELD_REQUIREMENTS,
    )
    declined: Annotated[tuple[Decline, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_DECLINES,
    )
    asks: Annotated[
        tuple[Annotated[str, Field(min_length=1, max_length=MAX_ASK_CHARS)], ...],
        HASHED_WHEN_SET,
    ] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
    )
    answered: Annotated[tuple[AskAnswer, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
    )
    dropped_asks: Annotated[tuple[int, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
        exclude_if=lambda dropped: not dropped,
    )
    # `None` on a first draft, and where the years are not known, as in an amended plan stored
    # without them.
    first_served: Annotated[tuple[ServedYears, ...] | None, HASHED_WHEN_SET] = Field(
        default=None, max_length=MAX_FIRST_SERVED, exclude_if=lambda served: served is None
    )
    ask_breakdowns: Annotated[tuple[AskBreakdown, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
    )
    # Asks the user put to one figure, or one ranking, over several years taken together.
    asks_across_years: Annotated[tuple[int, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
    )
    period_licences: Annotated[tuple[PeriodLicence, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
    )
    # Copies that leave only a step rolling from its start reading a dataset's whole history.
    rolling_copies: Annotated[tuple[RollingCopy, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
    )
    # Copies for the steps that read across a requirement's parties.
    party_copies: Annotated[tuple[PartyTotalsCopy, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
        exclude_if=lambda copies: not copies,
    )
    # Copies that let a share be worked out in current prices while the amounts beside it keep
    # theirs.
    share_copies: Annotated[tuple[ShareCopy, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_SHARE_COPIES,
        exclude_if=lambda copies: not copies,
    )
    # The shares and ratios of money, less those of a change over time. Empty on a plan of an
    # earlier release, whose shares are in the prices it was approved in.
    money_shares: Annotated[tuple[MoneyShare, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
        exclude_if=lambda shares: not shares,
    )
    first_years: Annotated[tuple[FirstYear, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
    )
    # Aggregates added to sum the side a whole's dataset leaves open.
    whole_sums: Annotated[tuple[WholeSum, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
        exclude_if=lambda sums: not sums,
    )
    # The provider options the user's words name. The planner cannot set it.
    scope_words: Annotated[ScopeWords | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda words: words is None
    )
    # The years the user's words name, ascending, and whether they ask about the future. The planner
    # can set neither.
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
        """Put an approved plan stored with `accept_provider_difference` back to awaiting approval.
        It reads without that field, so its content hashes to another revision than the one the
        user approved.
        """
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
        if not question.strip():
            raise ValueError("the question is blank; state the question this plan answers")
        return question

    @model_validator(mode="after")
    def _decisions_fit_the_cap(self) -> Plan:
        """Reject more than `MAX_PLAN_DECISIONS` decisions, not counting those with a `caveat`,
        which `propose_plan` writes itself.
        """
        counted = sum(decision.caveat is None for decision in self.decisions)
        if counted > MAX_PLAN_DECISIONS:
            raise ValueError(
                f"the plan states {counted} decisions, over the {MAX_PLAN_DECISIONS} a plan "
                "may take"
            )
        return self

    @model_validator(mode="after")
    def _record_fits_the_size_limit(self) -> Plan:
        """Reject a plan whose model-written part states too many requirements or is too long for
        the planner's brief, which the limits on single fields do not prevent.

        Copies, added sums, and the scope and caveat decisions are not counted, since the model
        cannot shorten them. The message names the largest parts, so it can shorten those.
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

        Every decision must be cited once the plan states a requirement: an uncited one is about
        nothing, or shows a requirement was left out. The requirements are judged as they run, after
        the split, and a refusal names the ones the model wrote. A dataset read from a first year
        the plan does not hold is refused before any shape is built.
        """
        slots = [decision.slot for decision in self.decisions]
        check_references(
            self.evidence_requirements,
            slots=slots,
            declines=[decline.key for decline in self.declined],
            made=slots,
        )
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
        for candidate in self.evidence_requirements:
            if candidate.id == requirement_id:
                return candidate
        raise KeyError(f"this plan states no requirement {requirement_id!r}")

    def _translation_and_workflow_agree(self) -> None:
        """Reject a translation or a workflow that does not prove this plan's requirements. The
        compiler never builds such a pair, so this is a wiring fault and no proposal to report
        back.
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
        """A new draft with the patch applied to the plan the model wrote, `version` incremented,
        validated in full. Anything the patch does not mention is unchanged, so a removal is
        always stated.

        An account of an ask replaces whatever answered or declined it before, while a decline
        naming no ask stays. A list of `asks` other than this plan's drops every answer and every
        decline naming an ask. The approval, translation, workflow and `period_licences` are
        cleared, even mid-execution, since they may no longer fit.

        Raises `ValueError` if a removal names a slot or id this plan does not state.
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
        """This draft with what will run, now `PENDING_APPROVAL`. `version` is unchanged, so the
        user approves one thing by one number.

        Raises:
            ValueError: If this plan is not a `DRAFT`, since that would overwrite what the user saw,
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
        """This plan marked `APPROVED`, with the revision approved and the time, from which
        `execute_approved_plan` measures how long the approval stays in force. `at` is
        timezone-aware.

        Raises:
            ValueError: If the plan is not awaiting approval, since a second approval would overwrite
                the record of the first answer.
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
        """This plan marked `EXECUTING`.

        Raises:
            ValueError: If it is not `APPROVED`, or its content is not what the user approved.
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
        self._require(PlanStatus.EXECUTING, to_be="completed")
        return self.model_copy(update={"status": PlanStatus.COMPLETED})

    def fail(self) -> Plan:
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
    """The hash of everything a user reviews in `plan`: canonical JSON (RFC 8785) under SHA-256.

    `status`, `approved_revision` and `approved_at` are left out, so approving a revision does not
    change it. A `HASHED_WHEN_SET` field counts only when it is not at its default, so a plan saved
    without the field keeps its revision.
    """
    content = revision_content(plan, exclude={"status", "approved_revision", "approved_at"})
    return canonical_digest(content)


def plan_origins(plan: Plan) -> dict[str, str]:
    """Each copy's id mapped to the requirement the model wrote, through any copy between them."""
    rolling = copy_origins(plan.rolling_copies)
    return rolling | {
        copy_id: rolling.get(origin_id, origin_id)
        for copy_id, origin_id in _copied_reads(plan).items()
    }


def _copied_reads(plan: Plan) -> dict[str, str]:
    party = {copy.copy_id: copy.origin_id for copy in plan.party_copies}
    return party | {
        copy.copy_id: party.get(copy.origin_id, copy.origin_id) for copy in plan.share_copies
    }


def split_of(plan: Plan) -> HistorySplit:
    """`plan`'s requirements as they run, each whole-history read serving only its rolling-start
    readers. On a plan already split it is the identity.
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
    """`plan` without its copies, and with the fields the splits and pricing write empty. The
    aggregates `whole_sums` names stay.

    The result is not validated, since a rolling-start read in it needs the first years it lacks.
    `translation` and `workflow` are left as they were.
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
    """The shares and ratios of `plan` that follow the rule of a share, current prices. A share of a
    change over time is left out, being in the prices of that change, unless `money_shares` records
    it, as on a plan of an earlier release, where it keeps the prices it was approved in.
    """
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    return frozenset(
        requirement.id
        for requirement in plan.evidence_requirements
        if isinstance(requirement, ShareOfRequirement) and not divides_change(by_id, requirement.id)
    ) | {share.requirement_id for share in plan.money_shares}


def with_share_copies(
    plan: Plan, datasets: Collection[str], money_shares: Sequence[MoneyShare] = ()
) -> Plan:
    """`plan` with `money_shares`, and a copy for the shares of each of `datasets` that a share and
    something else both read.
    """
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
    """The dataset requirements that only the shares of `plan` are worked out from."""
    return share_amounts(
        plan.evidence_requirements, shares=share_ids(plan), answering=answering_results(plan)
    )


def requirements_as_read(plan: Plan) -> dict[str, EvidenceRequirement]:
    """`plan`'s requirements by id, as their data is checked. One read only by shares settled in
    current prices is held to its unit's currency and to no prices, whatever its amounts were
    asked in.
    """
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
    """`plan` as the model wrote it: `unsplit`, and without the aggregates `whole_sums` names."""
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
    """`plan` stating `requirements` in place of those the model wrote, with its added sums and
    splits made again. A copy of the same origin keeps its pin.

    Raises:
        ValueError: If the plan stating `requirements`, or its split, does not validate.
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
    """The draft `plan` with each rolling year moved to the newest year `anchors` gives its
    requirement, either way. Fixed years stay, and where nothing moves `plan` itself comes back
    with its revision.

    Raises:
        KeyError: If `anchors` does not name exactly the rolling requirements, copies included.
        RollingPlanError: `YEARS_DISAGREE`, where a requirement and its copy get different years,
            since the one year the model wrote cannot state both.
        ValueError: If a moved requirement or the moved plan breaks a plan rule.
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
    """`translation` with each operation's years moved as `restated_to_anchors` moves its
    requirement's, since an operation must repeat them. It raises as that does.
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
    """Each requirement whose rolling years `restated` states otherwise, in plan order. Copies are
    left out, since the model did not write them.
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
    """How many years each rolling requirement moves, by id. A copy and its origin must move alike."""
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
    named = [entry.requirement_id for entry in plan.first_years]
    reject_repeats(named, what="first year")
    datasets = {r.id for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)}
    if unknown := sorted(set(named) - datasets):
        raise ValueError(f"first years name no dataset requirement of this plan: {unknown!r}")


def _first_year_unknown(plan: Plan, requirement_id: str) -> RollingPlanError:
    """The refusal of a dataset requirement read from a first year `plan` does not hold, with its
    pin as `spec_id`.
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
    """Reject `rolling_copies` other than the split of the plan the model wrote. A copy's
    `source_spec_id` is not compared, since admission moves it to a windowed pin.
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
    return [
        requirement.model_copy(update={"source_spec_id": None})
        if requirement.id in copies and isinstance(requirement, DatasetRequirement)
        else requirement
        for requirement in requirements
    ]


def _check_party_copies_are_the_split(plan: Plan) -> None:
    """Reject `party_copies` other than the split of the plan less them. A copy's `source_spec_id`
    is not compared, since admission moves it to one leaving the group totals out.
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
    named = [share.requirement_id for share in plan.money_shares]
    reject_repeats(named, what="share of money")
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    if any(not isinstance(by_id.get(n), ShareOfRequirement | QuotientRequirement) for n in named):
        raise ValueError("a share of money names no share or ratio of the plan")


def _check_share_copies_are_the_split(plan: Plan) -> None:
    """Reject `share_copies` other than the split of the plan less them. A copy's `source_spec_id`
    is not compared, since pricing moves it to the series in the share's prices.
    """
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
    """Reject `whole_sums` other than the aggregates `with_whole_sums` adds to the plan the model
    wrote.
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

    Under `AnswerMode.COMPUTED`, or for a plan that answers no ask, every requirement nothing reads
    is included under `None`.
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
    """The parties each answered ask totals across but every output keeps open, so that no output
    has the total. An ask `previous` answered the same way is left out.
    """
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
    """Each answering result that keeps an open role no step or decision states. An `across` word
    reads every member of a party nobody named, which a question asking for the total does not
    want.

    The scope is stated by a step that works over the role by name, by a cited decision fixing the
    `across`, or by the ask breaking down by that party. An aggregate by the role does not state it
    where the ask totals across that party and no output has the total, unless `previous` answered
    the ask the same way. A dataset requirement no ask names, under `AnswerMode.SERIES`, is the
    series as asked and is not checked. The plan must already have validated.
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
    """Each step that reduces across years for a result nobody asked for over several years. A
    period can be only the search window, every year the source has, so reducing it must be
    licensed.

    The licence is either that every answering result computed from the step answers only asks in
    `plan.asks_across_years`, and at least one, or an entry in `plan.period_licences` with its kind
    and `reduction`. The plan must already have validated.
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
    """`gaps`, each offered one year only where `plan` is admitted with the step reading it.

    Each step is tried alone first. Those that fail are tried together, on their first years and
    then their last, since two sides of one pairing can match only once both read one year. A step
    that still fails is offered none.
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
    """The single years tried for `step_id`, in order, none where `held` has no year it can read
    alone: `held.one_year`, then the last year it covers, fixed. A year that follows the newest
    data is stated under the newest year of the rolling group it joins.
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
    """Whether the plan the model wrote still validates once each step in `reads` reads its year
    there, under `plan`'s `first_years`.

    A dataset whose first year `plan` does not hold cannot follow the newest data, so the change
    fails there.
    """
    followed = list(authored(plan).evidence_requirements)
    for step_id, read in reads.items():
        followed = one_year_followed(followed, step_id, read)
    return _admits(plan, followed)


def keep_years_admits(plan: Plan, step_id: str, change: Mapping[str, object]) -> bool:
    """Whether `plan` still validates once `step_id` takes the fields in `change`, which a
    `period_reduction_unstated` refusal offers so the step keeps its years. False for a step the
    model did not write.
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
    """The licences `plan` has: those of `previous` it keeps, and one for each step in `named`,
    whose years the user's words ask to combine.

    A licence holds while the plan states a step of its id, kind and reduction that combines its
    years, whatever years it reads, so narrowing them to one and widening them again keeps the
    figure. It lies unused while a `rank` states no `reduction`. Any other change drops it, since
    the step then states another figure.

    Raises `ValueError` if `named` has a step `plan` does not state, or one that keeps its years.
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
    """A patch's answers, declines and drops applied to `plan`'s. An ask in the patch is accounted
    for by the patch alone.

    Unless `same_asks`, `plan`'s answers, drops and declines naming an ask all go, since they are
    numbered against another list.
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
    """The held-back classes `requirement` is retrieved with, as a window's `include`: those the
    user's words license for its `period` over the runs `block` states. One whose years follow
    the newest data opts into none.
    """
    if requirement.follows_newest:
        return ()
    period = requirement.period
    licence = Licence(named=plan.named_years, projection=plan.projection_asked)
    runs = None if block is None else pin_block_held_back(block)
    return include_for(period.start, period.end, licence=licence, runs=runs)


def stored_plan(raw: str | None, *, state_key: str) -> Plan | None:
    """The plan stored as `raw`, `None` when there is none or its shape is one `Plan` rejects, which
    is logged: the question is then planned again. A caller that must clear the slot tells the
    two apart by `raw`.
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
        """The pick of `chosen` for the decision under `slot` on `card`, the plan as the model wrote
        it with each windowed copy's pin moved back.

        A `sited` decision is one the program behind `card` has a site for. The server applies its
        switch as an edit of that program, so its `origin_fixes` are empty.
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
    """The pick stored as `raw`, `None` when none is.

    Raises:
        UnreadablePickError: If `raw` is neither `None` nor a pick this release reads.
    """
    if raw is None:
        return None
    try:
        return DecisionPick.model_validate(raw)
    except ValidationError as exc:
        raise UnreadablePickError("the pick on the plan card cannot be read") from exc
