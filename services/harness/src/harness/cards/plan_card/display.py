"""Turn a `Plan` into the words the plan card renders. It imports only the plan packages and the
sentence tables, so that `harness.wire` and `harness.studio.translate` can both use it without
importing each other.
"""

from __future__ import annotations

import hashlib
import typing
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType

from common.reading.lists import joined

from harness.cards.plan_card.sentence_tables import PlanWords
from harness.cards.plan_card.steps import (
    ask_rows,
    axis_word,
    card_order,
    divided_by_named,
    following,
    for_clause,
    governing,
    kept_phrase,
    kept_words,
    latest_years_label,
    listed_slots,
    listed_years,
    parties,
    reduced_name,
    selected_source,
    sentence,
    shown_plan,
    side_named,
    source,
    stepped,
    with_result,
    without_words,
)
from harness.cards.plan_card.titles import (
    CHOICE_NAMES,
    answer_requirement,
    card_decision_text,
    concept,
    full_stop,
    joined_once,
    who,
)
from harness.pipeline.compilation.unit_pairs import money_read, money_taken
from harness.pipeline.evidence.spoken import money_agrees, years_agree
from harness.pipeline.prices import shares_of_money, source_unit
from harness.plan.model.decisions import Decision, is_code_written, is_search_pin
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES, level_noun, pluralize
from harness.plan.model.plan import Plan, answering_results, frame_shapes, served_periods
from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    inputs_of,
)
from harness.plan.search.scope_choices import PROVIDER_AXIS
from harness.plan.terms.records import (
    EntityIn,
    EvidenceIssueCode,
    MemberIn,
    Period,
    PeriodIn,
    PlaceLevel,
    key_phrases,
)
from harness.plan.terms.workflow import SelectedSource

# For a plan no ask of the user's titles.
_PLAN_TITLE = "Research plan"
# The caution on a sum whose sides the compiler could not show apart.
_MAY_OVERLAP = "The two may share some amounts, which this total would count twice."


def shown_asks(plan: Plan) -> list[str]:
    """An answered ask that says anything of money or years the plan does not serve is replaced by
    the label of its step, since prices are settled after the ask was written and an edit moves
    its years. An ask not answered keeps its words, which can be why.
    """
    rows = ask_rows(plan)
    asks = [(str(row["ask"]), typing.cast("list[str]", row["answered_by"])) for row in rows]
    moved = [
        bool(steps) and not _served_as_asked(plan, number, steps)
        for number, (_, steps) in enumerate(asks)
    ]
    if not any(moved):
        return [ask for ask, _ in asks]
    shown_as = shown_plan(plan)
    labels = _step_labels(plan, shown_as, _concepts(shown_as).unnumbered)
    answer = labels.get(_answer_step(plan, shown_as) or "", _PLAN_TITLE)
    return [
        labels.get(steps[-1], answer) if by_step else ask
        for (ask, steps), by_step in zip(asks, moved, strict=True)
    ]


def _served_as_asked(plan: Plan, number: int, steps: Sequence[str]) -> bool:
    """Whether all the ask says of money and years is true of each answering step. Years that are
    not those first covered for it count as edited, as do an amended plan's that it does not
    know.
    """
    ask = plan.asks[number]
    assert plan.translation is not None, "an answered ask needs a plan carrying a translation"
    units = {
        requirement.id: unit
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement)
        and (source := selected_source(requirement.id, plan)) is not None
        and (unit := source_unit(source)).currency is not None
    }
    operations = {operation.id: operation for operation in plan.translation.operations}
    read = [
        money_read(operations, step, money=units) or money_taken(operations, step, money=units)
        for step in steps
    ]
    if not all(money_agrees(ask, [units[each] for each in of]) for of in read):
        return False
    covered = served_periods(plan, [operations[step].requirement_id for step in steps])
    first = plan.first_served
    edited = (
        plan.version > 1
        if first is None
        else any(years.ask == ask and years.periods != covered for years in first)
    )
    return years_agree(ask, [(period.start, period.end) for period in covered], edited=edited)


def card_title(plan: Plan) -> str:
    """The ask the answering step answers, else the first ask, else `_PLAN_TITLE`."""
    requirement_id = answer_requirement(plan, shown_plan(plan))
    number = answering_results(plan).get(requirement_id) if requirement_id else None
    if number is None and plan.asks:
        number = 0
    ask = shown_asks(plan)[number].strip() if number is not None else ""
    if not ask:
        return _PLAN_TITLE
    return f"{ask[0].upper()}{ask[1:]}"


def _step_labels(plan: Plan, shown: Plan, concepts: Mapping[str, str]) -> dict[str, str]:
    # Read off `plan`, since the shape's roles can name a copy the split added, which `shown` lacks.
    shapes = frame_shapes(plan)
    return {
        step.id: _card_label(
            requirement,
            shown,
            concepts=concepts,
            kept=kept_words(shapes[requirement.id], plan),
        )
        for step, requirement, _ in stepped(plan, shown)
    }


def card_rows(plan: Plan) -> list[dict[str, object]]:
    """One row per step of the plan card, for a compiled plan. `gives_answer` is true on one step
    alone.

    A retrieval's label leaves out what a scope decision settles, since the card states that once in
    its summary and choices. So a switch, which re-pins a retrieval, leaves every label true. A
    reduction's label says what its result keeps apart, read off the result's shape, so a total of
    one year reads without "by year".
    """
    assert plan.translation is not None, "card_rows needs a plan carrying a translation"
    assert plan.workflow is not None, "card_rows needs a plan carrying a workflow"
    shown = shown_plan(plan)
    labels = _step_labels(plan, shown, _concepts(shown).names)
    answer = _answer_step(plan, shown)
    in_current = {
        share
        for share, units in shares_of_money(plan).items()
        if all(unit.prices == "current" for unit in units)
    }
    assert shown.workflow is not None, "the shown plan carries the plan's workflow"
    may_overlap = {
        warning.requirement_id
        for warning in shown.workflow.warnings
        if warning.code is EvidenceIssueCode.SUM_OVERLAP_UNDECIDED
    }
    rows: list[dict[str, object]] = []
    for step, requirement, result in stepped(plan, shown):
        source = selected_source(requirement.id, shown)
        if isinstance(requirement, DatasetRequirement) and source is not None:
            description = full_stop(source.sentence)
        else:
            description = sentence(requirement, shown)
        if requirement.id in in_current:
            description += f" Calculated in {CURRENT_PRICES}."
        if requirement.id in may_overlap:
            description += f" {_MAY_OVERLAP}"
        rows.append(
            {
                "id": step.id,
                "label": labels[step.id],
                "description": with_result(description, result),
                "args": dict(step.args),
                "gives_answer": step.id == answer,
            }
        )
    return rows


def plan_words(
    plan: Plan,
    *,
    shown_as: Plan | None = None,
    pinned: Mapping[str, SelectedSource] | None = None,
) -> PlanWords:
    """How a sentence about `plan` names its requirements. Given `shown_as`, the card's plan, a
    retrieval it has with the same naming facets reads by its name there, and any other is named
    around those names.
    """
    shown = shown_plan(plan)
    prior = shown_plan(shown_as) if shown_as is not None else None
    sources = _pinned_sources(shown, shown_as=prior, pinned=pinned or {})
    namings = _namings(shown, sources=sources)
    carried = _carried_names(namings, prior) if prior is not None else None
    card = _concepts(shown, carried=carried, namings=namings)
    return PlanWords(
        names={
            requirement.id: _concept_of(requirement, shown, card.names)
            for requirement in shown.evidence_requirements
        },
        inputs={
            requirement.id: inputs_of(requirement) for requirement in shown.evidence_requirements
        },
        options=card.options,
    )


def answer_step(plan: Plan) -> str | None:
    """The last answering step to run, since a later one builds on what an earlier one gives."""
    return _answer_step(plan, shown_plan(plan))


def _answer_step(plan: Plan, shown: Plan) -> str | None:
    requirement_id = answer_requirement(plan, shown)
    if requirement_id is None or plan.translation is None:
        return None
    return next(
        (op.id for op in plan.translation.operations if op.requirement_id == requirement_id),
        None,
    )


class _CardNames(typing.NamedTuple):
    """`unnumbered` has each name before the number that tells namesakes apart."""

    names: dict[str, str]
    options: dict[str, frozenset[str]]
    unnumbered: Mapping[str, str] = MappingProxyType({})


def _concepts(
    plan: Plan,
    *,
    carried: _CardNames | None = None,
    sources: Mapping[str, SelectedSource] | None = None,
    namings: Mapping[str, _Naming] | None = None,
) -> _CardNames:
    """What each retrieval of `plan` is named by in the card's labels, and the axes whose option
    each name states.

    Retrievals named alike add, until they differ, their parties, their period, their option on each
    of `_NAMING_AXES`, their measure, and last a number no other name has. A `carried` retrieval
    keeps its name, and one whose built name is a carried one's is numbered so that it never takes
    it.
    """
    carried = carried or _CardNames({}, {})
    namings = namings if namings is not None else _namings(plan, sources=sources)
    datasets = [r for r in card_order(plan) if isinstance(r, DatasetRequirement)]
    stems = {dataset.id: namings[dataset.id].concept for dataset in datasets}
    for rid in _alike(stems):
        if who := namings[rid].who:
            stems[rid] = f"{stems[rid]} {who}"
    unnumbered = dict(stems)
    stated: dict[str, frozenset[str]] = {dataset.id: frozenset() for dataset in datasets}
    for stem in dict.fromkeys(_alike(stems).values()):
        namesakes = [dataset for dataset in datasets if stems[dataset.id] == stem]
        if len({dataset.period for dataset in namesakes}) > 1:
            for dataset in namesakes:
                unnumbered[dataset.id] = f"{stem} {_in_period(dataset)}"
    for index, axis in enumerate(_NAMING_AXES):
        for name in dict.fromkeys(_alike(unnumbered).values()):
            namesakes = [dataset for dataset in datasets if unnumbered[dataset.id] == name]
            if len({namings[dataset.id].options[index] for dataset in namesakes}) < 2:
                continue
            for dataset in namesakes:
                if (held := namings[dataset.id].options[index]) is not None:
                    unnumbered[dataset.id] = f"{name}, {held}"
                    stated[dataset.id] |= {axis}
    for name in dict.fromkeys(_alike(unnumbered).values()):
        namesakes = [dataset for dataset in datasets if unnumbered[dataset.id] == name]
        if len({namings[dataset.id].measure for dataset in namesakes}) < 2:
            continue
        for dataset in namesakes:
            if measure := namings[dataset.id].measure:
                unnumbered[dataset.id] = f"{name}, {measure}"
    names = {rid: carried.names.get(rid) or name for rid, name in unnumbered.items()}
    options = {rid: carried.options.get(rid, axes) for rid, axes in stated.items()}
    fresh = [dataset for dataset in datasets if dataset.id not in carried.names]
    readers: dict[str, set[str]] = defaultdict(set)
    for rid, name in [*unnumbered.items(), *carried.names.items()]:
        readers[name].add(rid)
    for name in dict.fromkeys(unnumbered.values()):
        if len(readers[name]) < 2:
            continue
        taken = set(names.values())
        number = 0
        for dataset in fresh:
            if unnumbered[dataset.id] != name:
                continue
            number += 1
            while f"{name} ({number})" in taken:
                number += 1
            names[dataset.id] = f"{name} ({number})"
    return _CardNames(names, options, unnumbered)


def _carried_names(namings: Mapping[str, _Naming], shown: Plan) -> _CardNames:
    """The name the card gives each retrieval of `shown` that the revision has with the same facets."""
    earlier = _namings(shown)
    card = _concepts(shown, namings=earlier)
    kept = [rid for rid, naming in namings.items() if earlier.get(rid) == naming]
    return _CardNames(
        {rid: card.names[rid] for rid in kept}, {rid: card.options[rid] for rid in kept}
    )


# In the order their options are added to a name.
_NAMING_AXES = ("flow_scope", "measure_basis")


class _Naming(typing.NamedTuple):
    """An option is `None` where no scope decision it cites settles that axis."""

    concept: str
    who: str
    period: Period
    options: tuple[str | None, ...]
    measure: str | None


def _namings(
    plan: Plan, *, sources: Mapping[str, SelectedSource] | None = None
) -> dict[str, _Naming]:
    return {
        dataset.id: _Naming(
            concept(dataset, plan, sources=sources),
            who(dataset, plan, sources=sources),
            dataset.period,
            _held_options(dataset, plan, sources=sources),
            picked.measure_label if (picked := source(dataset.id, plan, sources)) else None,
        )
        for dataset in _datasets(plan).values()
    }


def _held_options(
    requirement: DatasetRequirement,
    plan: Plan,
    *,
    sources: Mapping[str, SelectedSource] | None = None,
) -> tuple[str | None, ...]:
    """A whole over every provider, and its part where it cites none, take the provider option their
    source counts, so the card never names a provider share as a share of itself.
    """
    governor = governing(requirement, plan)
    held = [
        decision.chosen if (decision := governor.get(axis)) is not None else None
        for axis in _NAMING_AXES
    ]
    if held[0] is None:
        held[0] = _provider_counted(requirement, plan, sources)
    return tuple(held)


def _provider_counted(
    requirement: DatasetRequirement,
    plan: Plan,
    sources: Mapping[str, SelectedSource] | None,
) -> str | None:
    for whole in _datasets(plan).values():
        if whole.whole_of is None or whole.whole_of.axis != PROVIDER_AXIS:
            continue
        if requirement.id in (whole.id, whole.whole_of.part):
            picked = source(requirement.id, plan, sources)
            return picked.provider_counted if picked is not None else None
    return None


def _pinned_sources(
    plan: Plan, *, shown_as: Plan | None, pinned: Mapping[str, SelectedSource]
) -> dict[str, SelectedSource]:
    """The source each retrieval of a `plan` not compiled reads. One that `shown_as` has unchanged,
    or pinned to the same spec_id, reads the card's source, so the card's names carry over.
    """
    if plan.workflow is not None:
        return {}
    earlier = _datasets(shown_as) if shown_as is not None else {}
    sources: dict[str, SelectedSource] = {}
    for dataset in _datasets(plan).values():
        prior = earlier.get(dataset.id)
        spec_id = dataset.source_spec_id
        same = prior is not None and (
            prior == dataset or (spec_id is not None and prior.source_spec_id == spec_id)
        )
        source = selected_source(dataset.id, shown_as) if same and shown_as is not None else None
        if source is None and spec_id is not None:
            source = pinned.get(spec_id)
        if source is not None:
            sources[dataset.id] = source
    return sources


def _datasets(plan: Plan) -> dict[str, DatasetRequirement]:
    return {r.id: r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)}


def _in_period(dataset: DatasetRequirement) -> str:
    start, end = dataset.period.start, dataset.period.end
    return f"in {start}" if start == end else f"in {start}-{end}"


def _alike(names: Mapping[str, str]) -> dict[str, str]:
    """The entries of `names` whose name another entry shares."""
    counts = Counter(names.values())
    return {rid: name for rid, name in names.items() if counts[name] > 1}


def _sides(requirement: EvidenceRequirement) -> tuple[RequirementSide, RequirementSide] | None:
    """In the order the requirement's words name them."""
    match requirement:
        case ShareOfRequirement() | QuotientRequirement():
            return requirement.numerator, requirement.denominator
        case SumOfRequirement():
            return requirement.left, requirement.right
        case ComparisonRequirement():
            return requirement.minuend, requirement.subtrahend
        case _:
            return None


_JOINERS: typing.Final[Mapping[type, str]] = {
    ShareOfRequirement: "as a share of",
    QuotientRequirement: "divided by",
    SumOfRequirement: "plus",
    ComparisonRequirement: "against",
}


def _concept_of(requirement: EvidenceRequirement, plan: Plan, concepts: Mapping[str, str]) -> str:
    if isinstance(requirement, DatasetRequirement):
        return concepts[requirement.id]
    if isinstance(requirement, JoinRequirement):
        left, right = (
            _concept_of(plan.requirement(input_id), plan, concepts)
            for input_id in inputs_of(requirement)
        )
        return f"{left} against {right}"
    sides = _sides(requirement)
    if sides is not None:
        left, right = (
            side_named(side, _concept_of(plan.requirement(side.input_id), plan, concepts))
            for side in sides
        )
        return f"{left} {_JOINERS[type(requirement)]} {right}"
    (input_id,) = inputs_of(requirement)
    concept = _concept_of(plan.requirement(input_id), plan, concepts)
    return f"{concept}{without_words(requirement)}"


def _card_label(
    requirement: EvidenceRequirement,
    plan: Plan,
    *,
    concepts: Mapping[str, str],
    kept: Sequence[str],
) -> str:
    def of(requirement_id: str) -> str:
        return _concept_of(plan.requirement(requirement_id), plan, concepts)

    def side(read: RequirementSide) -> str:
        return side_named(read, of(read.input_id))

    by = f" by {' and '.join(kept)}" if kept else ""
    match requirement:
        case DatasetRequirement():
            label = f"Fetch {_fetched(requirement, plan, concepts)}"
        case AggregateRequirement():
            summed = reduced_name(requirement.reduction, of(requirement.input_id))
            label = f"{summed}{without_words(requirement)}{by}"
        case GrowthRequirement():
            label = (
                f"Growth in {of(requirement.input_id)}, {requirement.window_start}-"
                f"{requirement.window_end}{following(requirement.rolling)}"
            )
        case ComparisonRequirement():
            label = f"Compare {side(requirement.minuend)} to {side(requirement.subtrahend)}"
        case SumOfRequirement():
            label = f"Add {side(requirement.left)} and {side(requirement.right)}"
        case RankRequirement():
            ranked = (
                axis_word(requirement, plan)
                if requirement.limit is None
                else kept_phrase(requirement, requirement.limit, plan)
            )
            label = f"Rank {ranked} by {of(requirement.input_id)}"
        case ShareOfRequirement() | QuotientRequirement():
            label = _concept_of(requirement, plan, concepts)
            if requirement.axis is not None:
                named = divided_by_named(requirement, plan)
                label += f"{named} per {joined(key_phrases(requirement.axis))}"
        case JoinRequirement():
            label = f"Join {of(requirement.left_id)} with {of(requirement.right_id)}"
        case FilterRequirement():
            label = _card_filter_label(requirement, of(requirement.input_id))
        case _:
            raise AssertionError(f"unhandled requirement kind: {requirement!r}")
    return f"{label[0].upper()}{label[1:]}"


def _fetched(requirement: DatasetRequirement, plan: Plan, concepts: Mapping[str, str]) -> str:
    """The name has its parties already when another retrieval shares its concept."""
    name = concepts[requirement.id]
    if name != concept(requirement, plan):
        return name
    return f"{name}{for_clause(parties(requirement, plan))}"


def _card_filter_label(requirement: FilterRequirement, concept: str) -> str:
    entity_names = sorted(
        {
            name
            for predicate in requirement.predicates
            if isinstance(predicate, EntityIn | MemberIn)
            for name in predicate.names
        }
    )
    if entity_names:
        return f"Narrow to {', '.join(entity_names)}"
    levels = [p.level for p in requirement.predicates if isinstance(p, PlaceLevel)]
    if levels:
        return f"Keep {pluralize(level_noun(levels[0]))}"
    listed = [p for p in requirement.predicates if isinstance(p, PeriodIn)]
    if listed:
        return f"Keep {listed_years(listed[0], 'and')}"
    if (label := latest_years_label(requirement.predicates)) is not None:
        return label
    return f"Filter {concept}"


def shown_decisions(plan: Plan) -> tuple[Decision, ...]:
    """Leaves out a pin's decision whose choice names the source's spec_id, since the plan names
    that source in words where it lists its sources. Decisions making the same choice share one
    row.
    """
    listed = listed_slots(plan)
    return tuple(
        decision for decision in plan.decisions if listed.get(decision.slot) == decision.slot
    )


def card_questions(plan: Plan) -> dict[str, str]:
    """What each row of the plan card's choices asks, by decision slot. Decisions that qualify the
    answer are left out, since they reach it only as caveats. Rows that would ask the same each
    add the inputs they govern: "Basis: health".
    """
    rows = [decision for decision in shown_decisions(plan) if decision.caveat is None]
    axes = Counter(decision.scope.axis for decision in rows if decision.scope is not None)
    priced = {
        decision.slot
        for decision in rows
        if decision.fixes is not None and decision.fixes.prices is not None
    }
    concepts = (
        _concepts(shown_plan(plan)).names
        if any(count > 1 for count in axes.values()) or len(priced) > 1
        else {}
    )
    questions: dict[str, str] = {}
    for decision in rows:
        name = CHOICE_NAMES.get(decision.scope.axis) if decision.scope is not None else None
        citing = [
            label
            for requirement_id, label in concepts.items()
            if decision.slot in plan.requirement(requirement_id).decision_ids
        ]
        if len(priced) > 1 and decision.slot in priced and citing:
            questions[decision.slot] = f"Prices: {joined_once(citing)}"
            continue
        if name is None:
            questions[decision.slot] = card_decision_text(
                decision.description, plan, decision=decision
            )
            continue
        assert decision.scope is not None
        governed = (
            _governed_concepts(plan, decision, concepts) if axes[decision.scope.axis] > 1 else []
        )
        questions[decision.slot] = f"{name}: {joined_once(governed)}" if governed else name
    return questions


def _governed_concepts(plan: Plan, decision: Decision, concepts: Mapping[str, str]) -> list[str]:
    row = _row_slots(plan, decision)
    return [
        name
        for requirement_id, name in concepts.items()
        if not row.isdisjoint(plan.requirement(requirement_id).decision_ids)
    ]


def listed_together(plan: Plan, slot: str) -> tuple[Decision, ...]:
    """The decisions of `plan` the card's row for `slot` stands for."""
    listed = listed_slots(plan)
    row = listed.get(slot)
    if row is None:
        return ()
    return tuple(decision for decision in plan.decisions if listed.get(decision.slot) == row)


def choice_id(plan: Plan, decision: Decision) -> str:
    """The id of scope decision `decision`'s row: `"<requirement id>:<axis>"`, for the first
    requirement citing a decision of the row.

    A switch re-pins requirements and keeps their ids, so the row keeps its id through every switch.
    An input aligned onto another pin's compile has a row per moved axis, which takes that input's
    id. A row no requirement cites keeps Search's id for the choice.
    """
    assert decision.scope is not None, "only a scope decision has a choice id"
    row = _row_slots(plan, decision)
    first = next(
        (
            requirement
            for requirement in plan.evidence_requirements
            if isinstance(requirement, DatasetRequirement)
            and not row.isdisjoint(requirement.decision_ids)
        ),
        None,
    )
    return f"{first.id}:{decision.scope.axis}" if first is not None else decision.scope.choice_id


def _row_slots(plan: Plan, decision: Decision) -> frozenset[str]:
    return frozenset(member.slot for member in listed_together(plan, decision.slot) or (decision,))


# A slot has no `/` or `:`, and every scope choice's id has a `:`, so the two never meet.
DECISION_CHOICE_PREFIX = "decision/"


def switchable_decision(decision: Decision, *, offered: Collection[str] | None = None) -> bool:
    """Whether the card offers `decision`'s other options as a switch: a planner decision that
    settles fields, or a part's prices.

    Other decisions `propose_plan` writes are not, since a pin's measure and a scope choice switch
    through Search. Nor is a part's whole unit, which offers no other option under its prices slot.

    With `offered`, the slots whose every switch the server applies or hands to a redraft, a
    decision is switchable where its slot is offered, one fixing nothing included, such as whether
    to add two series.
    """
    if offered is not None:
        return offerable_kind(decision) and decision.slot in offered
    return decision.fixes is not None and offerable_kind(decision)


def offerable_kind(decision: Decision) -> bool:
    """Whether `decision` is the planner's, or a part's prices other than a whole unit's."""
    return not _states_whole_unit(decision) and (
        (decision.fixes is not None and decision.fixes.prices is not None)
        or not is_code_written(decision)
    )


def _states_whole_unit(decision: Decision) -> bool:
    """Only then does `chosen` name the currency, which the bare prices labels never do."""
    return (
        decision.fixes is not None
        and decision.fixes.prices is not None
        and decision.chosen not in (CURRENT_PRICES, CONSTANT_PRICES)
    )


def decision_choice_id(decision: Decision) -> str:
    return f"{DECISION_CHOICE_PREFIX}{decision.slot}"


def decision_option_id(label: str) -> str:
    """A hash of the label, so the id survives a replan that reorders the options."""
    return f"option_{hashlib.sha256(label.encode()).hexdigest()[:12]}"


def pinned_choice_id(plan: Plan, pinned: Collection[str], axis: str) -> str | None:
    """The id `choice_id` gives a row standing for the sources `pinned`. `plan` has to be the plan
    as the planner states it (`statement`), where each requirement pins the source its scope
    decisions are derived on.
    """
    first = next(
        (
            requirement
            for requirement in plan.evidence_requirements
            if isinstance(requirement, DatasetRequirement) and requirement.source_spec_id in pinned
        ),
        None,
    )
    return f"{first.id}:{axis}" if first is not None else None


# No scope axis takes this name, so a count row's id cannot equal a scope choice's.
COUNT_AXIS = "count"


def count_choice_id(plan: Plan, decision: Decision) -> str | None:
    """The id of a row stating how a pinned source's flow is counted, `None` when fewer than two
    counts are on offer or no requirement cites it. A switch keeps requirement ids, so the row
    keeps its id.
    """
    if not is_search_pin(decision) or len(count_options(plan, decision)) < 2:
        return None
    row = _row_slots(plan, decision)
    first = next(
        (
            requirement
            for requirement in plan.evidence_requirements
            if isinstance(requirement, DatasetRequirement)
            and not row.isdisjoint(requirement.decision_ids)
        ),
        None,
    )
    return f"{first.id}:{COUNT_AXIS}" if first is not None else None


def count_options(plan: Plan, decision: Decision) -> tuple[str, ...]:
    """The counts every decision offers, since any other cannot be switched to for all."""
    members = listed_together(plan, decision.slot) or (decision,)
    listed = listed_slots(plan).get(decision.slot, decision.slot)
    shown = next((member for member in members if member.slot == listed), decision)
    return tuple(
        option for option in shown.options if all(option in member.options for member in members)
    )


def chosen_count_decision(plan: Plan, choice: str) -> Decision | None:
    if not choice.endswith(f":{COUNT_AXIS}"):
        return None
    return next(
        (decision for decision in plan.decisions if count_choice_id(plan, decision) == choice),
        None,
    )


def chosen_scope_decision(plan: Plan, choice: str) -> Decision | None:
    """The listed scope decision whose row has id `choice`, or else Search's id for it."""
    scoped = [decision for decision in shown_decisions(plan) if decision.scope is not None]
    return next(
        (decision for decision in scoped if choice_id(plan, decision) == choice),
        next(
            (
                decision
                for decision in scoped
                if decision.scope is not None and decision.scope.choice_id == choice
            ),
            None,
        ),
    )


def change_inputs(plan: Plan) -> dict[str, str]:
    """The step each terminal growth step takes the change of, where that step is terminal too."""
    if plan.translation is None or plan.workflow is None:
        return {}
    operations = {operation.id: operation for operation in plan.translation.operations}
    terminal = {
        operations[step.operation_id].requirement_id: step.id
        for step in plan.workflow.steps
        if step.id in plan.workflow.terminal_steps
    }
    inputs: dict[str, str] = {}
    for requirement_id, step_id in terminal.items():
        requirement = plan.requirement(requirement_id)
        if isinstance(requirement, GrowthRequirement) and requirement.input_id in terminal:
            inputs[step_id] = terminal[requirement.input_id]
    return inputs
