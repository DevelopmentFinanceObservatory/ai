"""Turn a `Plan` into the words the plan card renders.

`step_rows`, `requirement_rows`, `operation_rows` and `ask_rows` are pure
functions from `harness.plan.model.plan.Plan` to plain dicts. `shown_decisions`
lists the decisions the card and the plan record show, `shown_plan` gives the
plan as the model wrote it with the compiled parts folded to match, and
`answer_scopes` counts the figures each answering requirement's result gives,
read off its shape. A step whose result answers ends its description with that
count. The module imports only the plan model, terms and shapes packages and the
sentence tables, so `harness.wire` and `harness.studio.translate` can both use
it without importing each other.

The plan card reads shorter text: `card_rows` gives each step a short label
naming its work and the steps it reads, keeps the detail in its description, and
marks the one step whose result answers (`answer_step`). `card_title` titles the
card by that step's ask, as `shown_asks` words it, and `card_summary` says in one
sentence what the answer counts, for whom, when and from which source. `card_choice_text`,
`card_decision_text`, `CHOICE_NAMES`, `FIXED_VALUE_WORDS` and
`place_level_words` give a decision's words. `choice_id`, `count_choice_id`,
`decision_choice_id` and `decision_option_id` give the row and option ids every
switch keeps.

In `step_rows`, which the plan record and the planner read, a step's `label`
names the work a workflow step does and the entity it does it to, e.g. "Fetch
external debt service paid for Kenya" or "Rank debtors by external debt service
paid", not a bare tool name. `requirement_rows` and `operation_rows` each carry a
longer `sentence`, read off the same requirement a step's label is read off; a
rank or a keyed share_of sentence states `among`, `axis`, `per_period`, `limit`
and `denominator_scope` in words, using `harness.plan.model.phrasing` for the
words themselves. A keyed quotient_of sentence states `axis` and whether each
entity divides by its own counterpart (`denominator_axis`) or by the
denominator's one total.

`_builder_label` and `steps.sentence` each dispatch through a `dict` keyed by the
exact requirement class, one builder function per `EvidenceRequirement` union
member; `steps.measure_of` walks the same members by `isinstance`, as does
`harness.plan.model.phrasing.datasets_of`. Each of the three ends in an
`AssertionError` for a kind none of them names, so an unnamed kind fails loudly
instead of rendering a blank sentence on the wire. `_ranked_value` passes every
kind it does not transform to `steps.measure_of`, so it fails the same way.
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

# The plan card's title when no ask of the user's titles it (`card_title`).
_PLAN_TITLE = "Research plan"
# The caution on a sum whose sides the compiler could not show apart.
_MAY_OVERLAP = "The two may share some amounts, which this total would count twice."


def shown_asks(plan: Plan) -> list[str]:
    """Each ask of `plan` as the card shows it and the model reads it back: its own words, or,
    for an answered one that says anything of money or years the plan does not serve
    (`_served_as_asked`), the label of the step answering it. The plan settles its prices after
    the ask was written, and an edit moves its years.
    The label leaves out the number that tells the card's steps apart
    (`_CardNames.unnumbered`). An ask not answered keeps its words, which can be why.

    Requires a compiled plan, as `card_rows` does.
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
    """Whether all the ask `number` says of money and years holds of each of `steps`, the steps answering
    it: the money their figures are in, or are worked out from where they are in none
    (`harness.pipeline.evidence.spoken.money_agrees`), and the years they cover
    (`harness.pipeline.evidence.spoken.years_agree`). Its years count as edited where they are
    not those first covered for it (`Plan.first_served`), and in any amended plan that does not
    know them."""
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
    """The plan card's title: the ask the answering step answers (`answer_step`), as the card
    shows it (`shown_asks`) with its first letter raised; the first ask when that step answers
    none by name; `_PLAN_TITLE` for a plan given no asks, or whose ask holds no words."""
    requirement_id = answer_requirement(plan, shown_plan(plan))
    number = answering_results(plan).get(requirement_id) if requirement_id else None
    if number is None and plan.asks:
        number = 0
    ask = shown_asks(plan)[number].strip() if number is not None else ""
    if not ask:
        return _PLAN_TITLE
    return f"{ask[0].upper()}{ask[1:]}"


def _step_labels(plan: Plan, shown: Plan, concepts: Mapping[str, str]) -> dict[str, str]:
    """The card label of each step of `plan`, by its id, with the retrievals of `shown`
    (`shown_plan`) named as in `concepts` (`_card_label`)."""
    # The shape's roles can name a copy the split added, which `shown` leaves out,
    # so what a result keeps apart is read off `plan`.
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
    """One row per step of the plan card, the steps `step_rows` lists in its order.

    Each row is the step's `id`, a short `label`, a `description` holding
    the detail, `args` as `step_rows` gives them, and `gives_answer`, true
    on the one step whose result answers the question (`answer_step`).

    A retrieval's label names what it fetches and for whom: "Fetch life
    expectancy at birth for Kenya". What a scope decision settles stays out
    of it, since the card states that once, in the summary (`card_summary`)
    and the choices (`_concepts`). Any other step's label names its work
    and the concepts it reads: "Total health", "Health as a share of
    official development assistance". A switch re-pins a retrieval and
    leaves every label true. A reduction says what its result keeps one
    figure per, read off the result's shape, so a total of one year reads
    without "by year".

    A retrieval's description is Search's account of its source
    (`SelectedSource.sentence`), else the requirement in words; any other
    step's is its `steps.sentence`, and a share of amounts in current prices says so
    (`harness.pipeline.prices.shares_of_money`), as does a sum whose sides the compiler could
    not show apart (`SUM_OVERLAP_UNDECIDED`). A step whose result answers ends its
    description with how many figures the result gives (`answer_scopes`).

    Requires a compiled plan, as `step_rows` does.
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
    """How a sentence about `plan` names its requirements
    (`harness.cards.plan_card.sentence_tables.refusal_sentence`), and the ids each reads
    (`inputs_of`).

    A retrieval reads by the name the card gives it (`_concepts`), read off
    the source it was compiled from. A plan not compiled, such as a revision
    that failed to compile, reads each retrieval off the source it pins
    (`_pinned_sources`): the one the card's plan `shown_as` reads where the
    card's retrieval reads the same, else the one Search answered for its
    pin (`pinned`, by spec_id). Where `shown_as` is given, a retrieval it
    holds with the same naming facets (`_namings`) reads by its name
    there (`_carried_names`), and any other retrieval is named around those
    names. Any other requirement reads by the retrievals it reads
    (`_concept_of`): "health as a share of official development assistance".
    Each retrieval whose name states the option it holds on a scope axis
    lists that axis in `PlanWords.options`.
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
    """The id of the one step whose result answers the question, or `None` before compile.

    Of the steps whose results answer an ask (`ask_rows`' `answered_by`),
    the last the workflow runs, since a later answering step builds on what
    an earlier one gives (a change over the years it totals, a share of
    the totals it divides). A plan answering no ask by name takes the last
    step whose result answers it (`harness.plan.model.plan.answering_results`).
    """
    return _answer_step(plan, shown_plan(plan))


def _answer_step(plan: Plan, shown: Plan) -> str | None:
    """`answer_step` of `plan`, folded as `shown` (`shown_plan`)."""
    requirement_id = answer_requirement(plan, shown)
    if requirement_id is None or plan.translation is None:
        return None
    return next(
        (op.id for op in plan.translation.operations if op.requirement_id == requirement_id),
        None,
    )


class _CardNames(typing.NamedTuple):
    """What `_concepts` names each retrieval by, by requirement id (`names`), and
    the axes of `_NAMING_AXES` whose option each name states (`options`). `unnumbered` holds
    each name before the number that tells namesakes apart."""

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
    """What each retrieval of `plan` is named by in the card's labels, by requirement id,
    and the axes whose option each name states.

    Its `titles.concept`. Retrievals named alike add the parties they read, by the
    side of the flow each is on (`titles.who`): "health from United States to
    Kenya". Any still alike whose periods differ add their period, "health to
    Kenya in 2023". Any still alike that hold different options on the
    provider axis, then on the measure-basis axis (`_NAMING_AXES`), add the
    option each holds, as the source labels it: "health to Kenya, bilateral
    flows only". Any still alike whose sources measure different things add the measure, "official
    development assistance to Kenya, gross disbursements". Any still alike add a number no other name holds, "(1)",
    "(2)", each set of namesakes in the order the plan states them
    (`steps.card_order`). A retrieval in `carried` keeps the name, and the axes it
    states, given there. Namesakes are found by these facets, carried or not,
    each retrieval's name built from them before any number (`unnumbered`),
    so the others are told apart from a carried one as from each other,
    whatever option or number its carried name states. A retrieval not
    carried whose name so built is the name a carried one keeps is numbered
    with its namesakes too, so it never takes that name. The names are read
    off each retrieval's naming facets, `namings` where given, else read by
    `_namings`, a plan not compiled reading its sources off `sources`
    (`steps.source`).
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
    """The name the card gives each retrieval of `shown` (`_concepts`), and the
    axes it states, that a revision, `namings` its retrievals' naming facets
    (`_namings`), holds with the same facets, by requirement id."""
    earlier = _namings(shown)
    card = _concepts(shown, namings=earlier)
    kept = [rid for rid, naming in namings.items() if earlier.get(rid) == naming]
    return _CardNames(
        {rid: card.names[rid] for rid in kept}, {rid: card.options[rid] for rid in kept}
    )


# The scope axes whose options tell apart retrievals otherwise named alike
# (`_concepts`), in the order their options are added to a name.
_NAMING_AXES = ("flow_scope", "measure_basis")


class _Naming(typing.NamedTuple):
    """What `_concepts` names a retrieval by: its concept, parties and period,
    the option it holds on each of `_NAMING_AXES`, `None` where no scope
    decision it cites settles that axis, and what its source measures, as Search
    labels it (`SelectedSource.measure_label`)."""

    concept: str
    who: str
    period: Period
    options: tuple[str | None, ...]
    measure: str | None


def _namings(
    plan: Plan, *, sources: Mapping[str, SelectedSource] | None = None
) -> dict[str, _Naming]:
    """The naming facets of each retrieval of `plan`, by requirement id, each
    read once (`titles.concept`, `titles.who`, `_held_options`). A plan not compiled reads
    its sources off `sources` (`steps.source`)."""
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
    """The option `requirement` holds on each of `_NAMING_AXES`: the label the
    scope decision it cites there chose, `None` where it cites none.

    A whole over every provider cites no provider decision of its own, so on
    the provider axis it holds the option its own source counts, and its part,
    where it cites none, the option the part's source counts
    (`SelectedSource.provider_counted`), so the card never names a provider
    share as a share of itself. A plan not compiled reads its sources off
    `sources`."""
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
    """The provider option `requirement`'s own source counts where it is a whole
    over every provider or the part of one (`SelectedSource.provider_counted`);
    `None` otherwise."""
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
    """The source each retrieval of `plan` reads, by requirement id, where
    `plan` is not compiled. A compiled plan names its own, so the result is
    empty.

    A retrieval the card's plan `shown_as` holds as it stands, or pinned to
    the same spec_id, reads the source the card's retrieval was compiled
    from, so the card's names carry (`_carried_names`). Any other pinned
    retrieval reads the source Search answered for its pin (`pinned`, by
    spec_id). One pinning nothing `pinned` holds reads none."""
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
    """The retrievals of `plan`, by requirement id."""
    return {r.id: r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)}


def _in_period(dataset: DatasetRequirement) -> str:
    """The years `dataset` reads, as a name's tail: "in 2023", "in 2015-2023"."""
    start, end = dataset.period.start, dataset.period.end
    return f"in {start}" if start == end else f"in {start}-{end}"


def _alike(names: Mapping[str, str]) -> dict[str, str]:
    """The entries of `names` whose name another entry shares."""
    counts = Counter(names.values())
    return {rid: name for rid, name in names.items() if counts[name] > 1}


def _sides(requirement: EvidenceRequirement) -> tuple[RequirementSide, RequirementSide] | None:
    """The two sides of a share, quotient, sum or comparison, in the order its
    words name them; `None` for any other requirement."""
    match requirement:
        case ShareOfRequirement() | QuotientRequirement():
            return requirement.numerator, requirement.denominator
        case SumOfRequirement():
            return requirement.left, requirement.right
        case ComparisonRequirement():
            return requirement.minuend, requirement.subtrahend
        case _:
            return None


# The words between the two sides `_sides` returns, by the requirement's class.
_JOINERS: typing.Final[Mapping[type, str]] = {
    ShareOfRequirement: "as a share of",
    QuotientRequirement: "divided by",
    SumOfRequirement: "plus",
    ComparisonRequirement: "against",
}


def _concept_of(requirement: EvidenceRequirement, plan: Plan, concepts: Mapping[str, str]) -> str:
    """The concept a step's value is a reading of, walking a total, a change,
    a rank or a filter back to the retrieval it reads (`_concepts`); a step
    reading two names both, each side with the entity it narrows to
    (`steps.side_named`)."""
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
    """`requirement`'s short card label (`card_rows`). `concepts` names each
    retrieval (`_concepts`) and `kept` is what its result keeps one figure
    per (`steps.kept_words`)."""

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
    """What a retrieval fetches and for whom: its name in `concepts`
    (`_concepts`), which already names its parties when another retrieval
    shares its concept, else that name with its parties (`steps.parties`)."""
    name = concepts[requirement.id]
    if name != concept(requirement, plan):
        return name
    return f"{name}{for_clause(parties(requirement, plan))}"


def _card_filter_label(requirement: FilterRequirement, concept: str) -> str:
    """A filter's short card label: the entities it keeps, the level of place, or its latest years."""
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
    """The decisions of `plan` the card and the plan record list.

    Leaves out the decision `propose_plan` writes for a pin of a source a
    search settled on (`harness.plan.model.decisions.is_search_pin`) when its choice names
    the source's spec_id, since the plan names that source in words where
    it lists its sources. One that chooses how the flow is counted, by the
    measures' labels, is listed; pins making the same choice share one
    listed decision (`steps.listed_slots`). Every scope decision
    (`harness.plan.model.decisions.is_scope_choice`) is listed, and sources whose choices
    are the same share one.
    """
    listed = listed_slots(plan)
    return tuple(
        decision for decision in plan.decisions if listed.get(decision.slot) == decision.slot
    )


def card_questions(plan: Plan) -> dict[str, str]:
    """What each row of the plan card's choices asks, by the slot of the decision it lists.

    The card lists the decisions `shown_decisions` lists less those that
    qualify the answer (`Decision.caveat`), which reach it only as caveats.
    A scope decision's row asks its axis's short name (`CHOICE_NAMES`).
    Where another row settles the same axis, as for two sources Search
    offers different options on, each adds the inputs it governs, named as
    the card's labels name them (`_concepts` of `shown_plan`, so a rolling
    copy never numbers its origin): "Basis: health". Where the plan
    holds the user's prices for several parts (`DecisionFixes.prices`,
    `harness.pipeline.prices`), each such row names the inputs citing it
    the same way: "Prices: health". Any other row asks the planner's
    question (`card_decision_text`).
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
    """The names `concepts` gives the retrievals citing a decision the row of scope
    decision `decision` stands for (`_row_slots`), in the order the plan states them."""
    row = _row_slots(plan, decision)
    return [
        name
        for requirement_id, name in concepts.items()
        if not row.isdisjoint(plan.requirement(requirement_id).decision_ids)
    ]


def listed_together(plan: Plan, slot: str) -> tuple[Decision, ...]:
    """The decisions of `plan` the card's row for `slot` stands for: the
    decision under `slot` and every one listed with it (`steps.listed_slots`);
    empty when no decision of `plan` holds `slot`."""
    listed = listed_slots(plan)
    row = listed.get(slot)
    if row is None:
        return ()
    return tuple(decision for decision in plan.decisions if listed.get(decision.slot) == row)


def choice_id(plan: Plan, decision: Decision) -> str:
    """The id the plan card gives scope decision `decision`'s row: `"<requirement id>:<axis>"`.

    The requirement is the first of `plan` citing a decision the row stands
    for (`_row_slots`). Admission derives each requirement's scope decisions
    on the pin the planner states for it (`harness.agents.planner.submit.pins.statement`):
    its pin's own rows, and for an input alignment moved onto another
    pin's compile a row of its own on each axis moved
    (`scope_<axis>_of_<requirement id>`). So the id reads the plan as the
    planner states it, and a row standing for an aligned input's moved
    axis takes that input's id, whichever requirement pins the compile. A
    switch re-pins requirements and keeps their ids, so the row keeps its
    id through every switch of the conversation, whichever decision of the
    row is listed. A row no requirement cites keeps Search's own id for the
    choice.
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
    """The slots of the decisions the card's row for `decision` stands for (`listed_together`)."""
    return frozenset(member.slot for member in listed_together(plan, decision.slot) or (decision,))


# The prefix of the id a planner decision's row takes (`decision_choice_id`).
# A slot holds no `/` or `:`, so that id holds no `:`, while every scope
# choice's id does (`"<requirement id>:<axis>"`, `pinned_choice_id`, or
# Search's `"<spec id>:<axis>"`): the two never meet, whatever a
# requirement is called.
DECISION_CHOICE_PREFIX = "decision/"


def switchable_decision(decision: Decision, *, offered: Collection[str] | None = None) -> bool:
    """Whether the card offers `decision`'s other options as a switch.

    A decision the planner wrote that settles requirement fields (`fixes`)
    is switchable. A switch of it replans with the user's pick held. So is
    the prices the user chose for a part (`DecisionFixes.prices`): a switch
    of it is a new answer to the part's prices question
    (`harness.agents.planner.call.prices_chosen`). The other decisions `propose_plan`
    writes (`harness.plan.model.decisions.is_code_written`) are not: a search pin's measure
    and a scope choice switch through Search (`choice_id`), and one
    qualifying the answer (`Decision.caveat`) reaches the card only as a
    caveat. Nor is the prices of a whole unit a unit answer chose
    (`_states_whole_unit`): the row of a unit question's whole unit
    (`harness.pipeline.prices.unit_slot`) offers the units its parts convert
    into, and a row a part's whole unit states
    under its own prices slot offers no other option.

    Given `offered`, the slots whose every switch the server applies or hands to a
    redraft (`harness.agents.host.switch_outcome.offered_slots`), a decision of a kind the card
    switches (`offerable_kind`) is switchable where its slot is offered, one fixing
    nothing included, as a sum's choice of adding its two series is.
    """
    if offered is not None:
        return offerable_kind(decision) and decision.slot in offered
    return decision.fixes is not None and offerable_kind(decision)


def offerable_kind(decision: Decision) -> bool:
    """Whether `decision` is of a kind the card switches as a planner decision: the
    planner's own, or the prices the user chose for a part, other than a whole unit's
    (`switchable_decision`)."""
    return not _states_whole_unit(decision) and (
        (decision.fixes is not None and decision.fixes.prices is not None)
        or not is_code_written(decision)
    )


def _states_whole_unit(decision: Decision) -> bool:
    """Whether `decision` is the prices a unit answer chose for a part as a
    whole unit: it fixes the part's prices, as only that decision does
    (`harness.plan.model.decisions.is_code_written`), and its `chosen`
    (`harness.pipeline.prices.PricesChoice.words`) names the unit's
    currency, which the bare prices labels of a choice with no unit never do."""
    return (
        decision.fixes is not None
        and decision.fixes.prices is not None
        and decision.chosen not in (CURRENT_PRICES, CONSTANT_PRICES)
    )


def decision_choice_id(decision: Decision) -> str:
    """The id the plan card gives the row of planner decision `decision`:
    `"decision/<slot>"`."""
    return f"{DECISION_CHOICE_PREFIX}{decision.slot}"


def decision_option_id(label: str) -> str:
    """The id the plan card gives the planner decision option `label`:
    `"option_"` and the first 12 hex digits of the label's SHA-256.

    The label is the identity the planner gives an option, so the same label
    keeps its id across revisions however a replan orders the options. A
    decision's options are distinct (`harness.plan.model.decisions.Decision`), so their ids
    are distinct within it."""
    return f"option_{hashlib.sha256(label.encode()).hexdigest()[:12]}"


def pinned_choice_id(plan: Plan, pinned: Collection[str], axis: str) -> str | None:
    """`"<requirement id>:<axis>"` for the first requirement of `plan` pinning one
    of `pinned`, the id `choice_id` gives a row standing for those sources;
    `None` when no requirement pins any.

    `plan` is the plan as the planner states it (`harness.agents.planner.submit.pins.statement`),
    where each requirement pins the source its scope decisions are derived on,
    so an input alignment moved onto a compile reads as the pin it states."""
    first = next(
        (
            requirement
            for requirement in plan.evidence_requirements
            if isinstance(requirement, DatasetRequirement) and requirement.source_spec_id in pinned
        ),
        None,
    )
    return f"{first.id}:{axis}" if first is not None else None


# The axis a count row's id names (`count_choice_id`). No scope axis takes this
# name, so a count row's id cannot equal a scope choice's.
COUNT_AXIS = "count"


def count_choice_id(plan: Plan, decision: Decision) -> str | None:
    """The id the plan card gives the row of `decision` when it states how a
    pinned source's flow is counted (`harness.plan.model.decisions.is_search_pin`) among at
    least two counts every source of the row offers (`count_options`):
    `"<requirement id>:count"`, the requirement the first of `plan` citing a
    decision the row stands for (`_row_slots`). `None` for any other
    decision, and for one no requirement cites.

    The row stands for every pin counted the same way (`listed_together`),
    so each of its decisions has the row's id, and a switch of the row
    re-pins them all. Admission writes the decision on the pin each
    requirement states (`harness.agents.planner.submit.chain._measure_decisions`) and a
    switch re-pins those requirements and keeps their ids, so the row keeps
    its id through every switch of its count. Its options take
    `decision_option_id`.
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
    """The counts the card's row for search pin `decision` offers: those of
    the decision the row lists (`listed_together`) that every decision of
    the row offers too, in its order. Pins counted alike can offer
    different other counts, and a count one of them lacks cannot be
    switched to for all of them."""
    members = listed_together(plan, decision.slot) or (decision,)
    listed = listed_slots(plan).get(decision.slot, decision.slot)
    shown = next((member for member in members if member.slot == listed), decision)
    return tuple(
        option for option in shown.options if all(option in member.options for member in members)
    )


def chosen_count_decision(plan: Plan, choice: str) -> Decision | None:
    """The decision of `plan` whose count row has id `choice` (`count_choice_id`), if any."""
    if not choice.endswith(f":{COUNT_AXIS}"):
        return None
    return next(
        (decision for decision in plan.decisions if count_choice_id(plan, decision) == choice),
        None,
    )


def chosen_scope_decision(plan: Plan, choice: str) -> Decision | None:
    """The listed scope decision of `plan` whose row has id `choice` (`choice_id`), if any.

    A card that names a row by Search's own id for the choice
    (`ScopeDecision.choice_id`) finds it by that id when no row has `choice`
    as its own.
    """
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
    """The step each terminal growth step of the compiled `plan` takes the change
    of, by the growth step's id, where that step is terminal too: the plan returns
    a value and its change as two results. Empty before compile."""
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
