"""The plan card's title, summary, choice and decision text, and the concept names its steps use."""

from __future__ import annotations

import re
import typing
from collections.abc import Callable, Mapping, Sequence

from common.reading.lists import joined

from harness.cards.plan_card.steps import (
    FOLLOWING,
    SPEC_ID,
    THRESHOLD_WORDS,
    axis_role,
    axis_word,
    breakdown_of,
    governing,
    left_out_clause,
    measure_of,
    place_level_word,
    population_count,
    selected_source,
    shown_plan,
    side_groups,
    source,
)
from harness.plan.model.decisions import Decision, DecisionFixes
from harness.plan.model.phrasing import (
    datasets_of,
    entities_phrase,
    level_noun,
    narrowing_step,
    pluralize,
)
from harness.plan.model.plan import Plan, answering_results, covered, frame_shapes
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    FilterRequirement,
    QuotientRequirement,
    RankRequirement,
    ShareOfRequirement,
    Unit,
    inputs_of,
)
from harness.plan.shapes.rules import sides_kept
from harness.plan.terms.parties import flow_side, party_role, singular
from harness.plan.terms.records import (
    DenominatorScope,
    EntityIn,
    GroupBy,
    GrowthChange,
    PlaceLevel,
    PlaceType,
    RankAmong,
    RankDirection,
    Reduction,
    StatVarReading,
    ThresholdOp,
)
from harness.plan.terms.workflow import SelectedSource


def answer_requirement(plan: Plan, shown: Plan) -> str | None:
    """The requirement `answer_step` carries out, or `None` before compile."""
    if plan.translation is None or plan.workflow is None:
        return None
    answering = answering_results(plan)
    order = _step_order(shown)
    asked = [rid for rid in order if answering.get(rid) is not None]
    candidates = asked or [rid for rid in order if rid in answering]
    return candidates[-1] if candidates else None


def _step_order(shown: Plan) -> list[str]:
    """The requirement ids in the order the workflow runs their steps, then any no step carries out."""
    assert shown.translation is not None and shown.workflow is not None
    operations_by_id = {operation.id: operation for operation in shown.translation.operations}
    stepped = [operations_by_id[step.operation_id].requirement_id for step in shown.workflow.steps]
    return [*stepped, *(r.id for r in shown.evidence_requirements if r.id not in stepped)]


def card_summary(plan: Plan) -> str | None:
    """One sentence saying what the answer counts, for whom, when and from which source, or `None`
    before compile.

    `None` too where the answer is a comparison, sum or join over ratios: the retrievals it reads
    would name each ratio's numerator alone and lose the "share of". A fact every retrieval shares
    is stated once, at the head.
    """
    shown = shown_plan(plan)
    requirement_id = answer_requirement(plan, shown)
    if requirement_id is None:
        return None
    requirement = _ratio_beneath(shown.requirement(requirement_id), shown)
    if isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        joiner = (
            ", as a share of " if isinstance(requirement, ShareOfRequirement) else ", divided by "
        )
        operands = [
            shown.requirement(requirement.numerator.input_id),
            shown.requirement(requirement.denominator.input_id),
        ]
    elif _reads_ratio(requirement, shown):
        return None
    else:
        joiner = ""
        operands = [requirement]
    # Keyed by side, so a share whose two sides read one retrieval keeps both.
    counted = [[_counted(dataset, shown) for dataset in datasets_of(o, shown)] for o in operands]
    left_out = [left_out_clause(operand, shown) for operand in operands]
    facts = [fact for side in counted for fact in side]
    if len(facts) == 1:
        (only,) = facts
        # A basis whose label has a comma ("gross disbursements, current USD") closes it before the
        # concept.
        comma = "," if "," in only.basis else ""
        what = f"{only.basis}{comma} for {only.concept}" if only.concept else only.basis
        said = [what, only.who, *left_out, only.years, only.source]
        return _sentence_case(", ".join(filter(None, said)))
    shared_basis = len({fact.basis for fact in facts}) == 1
    shared_years = len({fact.years for fact in facts}) == 1
    shared_source = len({fact.source for fact in facts}) == 1
    head = [
        facts[0].basis if shared_basis else None,
        facts[0].years if shared_years else None,
        facts[0].source if shared_source else None,
    ]

    def clause(fact: _Counted) -> str:
        noun = fact.concept or (None if shared_basis else fact.basis) or "the total"
        return ", ".join(
            filter(
                None,
                [
                    f"{noun} {fact.who}".strip(),
                    None if shared_years else fact.years,
                    None if shared_source else fact.source,
                ],
            )
        )

    body = joiner.join(
        ", ".join(filter(None, [" and ".join(dict.fromkeys(map(clause, side))), without]))
        for side, without in zip(counted, left_out, strict=True)
    )
    lead = ", ".join(filter(None, head))
    return _sentence_case(f"{lead}: {body}" if lead else body)


def _ratio_beneath(requirement: EvidenceRequirement, plan: Plan) -> EvidenceRequirement:
    """The share or quotient `requirement` reads through steps of one input each, else
    `requirement`.
    """
    current = requirement
    while not isinstance(current, ShareOfRequirement | QuotientRequirement):
        inputs = inputs_of(current)
        if len(inputs) != 1:
            return requirement
        current = plan.requirement(inputs[0])
    return current


def _reads_ratio(requirement: EvidenceRequirement, plan: Plan) -> bool:
    return any(
        isinstance(plan.requirement(input_id), ShareOfRequirement | QuotientRequirement)
        or _reads_ratio(plan.requirement(input_id), plan)
        for input_id in inputs_of(requirement)
    )


class _Counted(typing.NamedTuple):
    """What one retrieval counts, in words: the `basis` it is measured on, the
    `concept` it covers within it, `who` it reads, the `years` it covers and its `source`."""

    basis: str
    concept: str | None
    who: str
    years: str
    source: str | None


def _counted(requirement: DatasetRequirement, plan: Plan) -> _Counted:
    """What `requirement` counts. Search's labels for its source come before the planner's
    `measure`.
    """
    governor = governing(requirement, plan)
    source = selected_source(requirement.id, plan)
    basis = governor.get("measure_basis")
    sector = governor.get("sector")
    if basis is not None:
        measure = basis.chosen
    elif source is not None and source.measure_label is not None:
        measure = source.measure_label
    else:
        measure = requirement.measure
    start, end = requirement.period.start, requirement.period.end
    years = f"in {start}" if start == end else f"from {start} to {end}"
    if requirement.period_end_open:
        years += FOLLOWING
    provenance = (source.published_tables or source.provenance_label) if source else None
    return _Counted(
        basis=measure,
        concept=_covered_concept(sector, source),
        who=who(requirement, plan),
        years=years,
        source=f"from the {provenance}" if provenance else None,
    )


def _covered_concept(sector: Decision | None, source: SelectedSource | None) -> str | None:
    if source is not None and source.concept_label is not None:
        return source.concept_label
    return sector.chosen if sector is not None else None


def who(
    requirement: DatasetRequirement,
    plan: Plan,
    *,
    sources: Mapping[str, SelectedSource] | None = None,
) -> str:
    """The parties `requirement` reads, by the side of the flow each is on: "from United States to
    129 recipients". A side it names nobody on reads as the set its source binds there, else the
    count of members.
    """
    region = governing(requirement, plan).get("region")
    picked = source(requirement.id, plan, sources)
    sides: dict[str | None, list[str]] = {"giving": [], "receiving": [], None: []}
    for entity in covered(requirement, plan).entities:
        side = flow_side(entity.role) if entity.role else None
        name = region.chosen if entity.members and region is not None else entities_phrase([entity])
        sides[side].append(name)
    if picked is not None:
        _source_parties(picked, sides)
    return _sides_phrase(sides)


def _source_parties(source: SelectedSource, sides: dict[str | None, list[str]]) -> None:
    """Name each side of the flow `sides` leaves empty from `source`."""
    for side, label in side_groups(source):
        if not sides[side]:
            sides[side].append(label)
    for axis in source.open_entity_axes or ():
        side = flow_side(axis.column)
        if side is None or sides[side] or axis.member_count is None or axis.member_count < 2:
            continue
        word = party_role(axis.column) or singular(axis.column)
        sides[side].append(f"{axis.member_count:,} {pluralize(word)}")


def _sides_phrase(sides: Mapping[str | None, Sequence[str]]) -> str:
    joined = {side: joined_once(names) for side, names in sides.items() if names}
    return " ".join(
        f"{preposition} {joined[side]}"
        for side, preposition in (("giving", "from"), ("receiving", "to"), (None, "for"))
        if side in joined
    )


def _entity_whole_concept(
    *,
    source: SelectedSource | None,
    part: SelectedSource | None,
    sector: str | None,
    measure: str,
) -> str:
    """What a declared whole fetches. Its measure label is its source's before its part's, since
    Search may count the whole on another series.
    """
    sources = [held for held in (source, part) if held is not None]
    return concept_name(
        measure,
        concept_label=next((held.concept_label for held in sources if held.concept_label), None),
        sector=sector,
        measure_label=next((held.measure_label for held in sources if held.measure_label), None),
    )


def joined_once(names: Sequence[str]) -> str:
    """`names` as "a", "a and b" or "a, b and c", each once."""
    return joined(list(dict.fromkeys(names)), oxford=False)


def _sentence_case(text: str) -> str:
    return full_stop(f"{text[0].upper()}{text[1:]}")


def full_stop(text: str) -> str:
    stated = text.strip()
    return stated if stated.endswith(".") else f"{stated}."


# By the axis it settles.
CHOICE_NAMES: dict[str, str] = {
    "sector": "Sector",
    "region": "Region",
    "measure_basis": "Basis",
    "flow_scope": "Provider",
}

# A planner slug: lower-case words joined by underscores.
_SLUG = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+")


def card_choice_text(
    text: str, plan: Plan, *, options: Sequence[str], decision: Decision | None = None
) -> str:
    """A text the planner opened with a scope option's id reads as the option's label. Where another
    of `options` would then read alike, each such text keeps the planner's words after the id.
    """
    if decision is not None and (words := fixed_value_words(text, plan, decision)) is not None:
        return words
    named = with_source_names(text, plan).strip()
    if (labelled := _option_labelled(named, plan, decision)) is None:
        return _unslugged(named)
    label, rest = labelled
    held = {with_source_names(option, plan).strip() for option in (*options, text)}
    alike = [option for option in held if _choice_alone(option, plan, decision) == label]
    return f"{label}{rest}" if len(alike) > 1 else label


def _choice_alone(text: str, plan: Plan, decision: Decision | None) -> str:
    if (labelled := _option_labelled(text, plan, decision)) is not None:
        return labelled[0]
    return _unslugged(text)


def card_decision_text(text: str, plan: Plan, *, decision: Decision | None = None) -> str:
    """Each spec_id, option id and slug is replaced by words."""
    named = with_source_names(text, plan).strip()
    if (labelled := _option_labelled(named, plan, decision)) is not None:
        label, rest = labelled
        return f"{label}{rest}"
    return _unslugged(named)


def _option_labelled(text: str, plan: Plan, decision: Decision | None) -> tuple[str, str] | None:
    """The label of the scope option whose id `text` opens with, and the rest. Two sources can give
    one option id different labels, so `decision`'s label comes before the plan's first.
    """
    for held in (decision, *plan.decisions):
        if held is None or held.scope is None:
            continue
        for option, label in zip(held.scope.options, held.options, strict=True):
            if text == option.option_id or text.startswith(f"{option.option_id} "):
                return label, text.removeprefix(option.option_id)
    return None


def _unslugged(text: str) -> str:
    return text.replace("_", " ") if _SLUG.fullmatch(text) else text


_PRICES: tuple[str, ...] = typing.get_args(Unit.model_fields["prices"].annotation)

# The values each enum or `Literal` field of `DecisionFixes` takes. "<field>.<name>" is a field of
# its model, or of each model of its tuple, such as "predicates.level".
FIXED_ENUMS: Mapping[str, tuple[str, ...]] = {
    "stat_vars": tuple(StatVarReading),
    "reduction": tuple(Reduction),
    "group_by": tuple(GroupBy),
    "direction": tuple(RankDirection),
    "among": tuple(RankAmong),
    "denominator_scope": tuple(DenominatorScope),
    "change": tuple(GrowthChange),
    "prices": _PRICES,
    "unit.prices": _PRICES,
    "predicates.level": tuple(PlaceType),
    "predicates.op": typing.get_args(ThresholdOp),
}


def _fixed_held(fixes: DecisionFixes, field: str) -> object:
    """What `fixes` has for `field`, a `FIXED_ENUMS` name, `None` when it has nothing."""
    outer, _, inner = field.partition(".")
    held = getattr(fixes, outer)
    if not inner or held is None:
        return held
    if not isinstance(held, tuple):
        return getattr(held, inner)
    return tuple(getattr(item, inner) for item in held if hasattr(item, inner)) or None


class _Words(typing.NamedTuple):
    """`fallback` is true in every plan. `build` returns `None` where the plan cannot say more."""

    fallback: str
    build: Callable[[Plan, Decision], str | None] | None = None


class _Ranked(typing.NamedTuple):
    """What one rank compares. `kept` are the entities the filter narrowing its axis keeps."""

    party: str
    source: str | None
    count: int | None
    kept: tuple[str, ...]


def _citing[R: EvidenceRequirement](plan: Plan, decision: Decision, kind: type[R]) -> list[R]:
    return [
        r
        for r in plan.evidence_requirements
        if isinstance(r, kind) and decision.slot in r.decision_ids
    ]


def _agreed[T](values: Sequence[T]) -> T | None:
    return values[0] if values and all(value == values[0] for value in values) else None


def _ranked(requirement: RankRequirement, plan: Plan) -> _Ranked:
    role = axis_role(requirement, plan)
    datasets = datasets_of(requirement, plan)
    covering = next((d for d in datasets if role is not None and role in d.across), None)
    source = next(
        (
            s
            for d in ([covering] if covering is not None else datasets)
            if (s := selected_source(d.id, plan)) is not None
        ),
        None,
    )
    count = (
        population_count(covering, role, plan)
        if covering is not None and role is not None and place_level_word(requirement, plan) is None
        else None
    )
    return _Ranked(
        party=axis_word(requirement, plan),
        source=(source.published_tables or source.provenance_label) if source else None,
        count=count,
        kept=_kept_on_axis(requirement, role, plan),
    )


def _kept_on_axis(requirement: RankRequirement, role: str | None, plan: Plan) -> tuple[str, ...]:
    """The names the nearest filter keeps on the rank's axis, empty when none narrows it."""
    pending = [requirement.input_id]
    while pending:
        upstream = plan.requirement(pending.pop(0))
        if isinstance(upstream, FilterRequirement):
            names = [
                name
                for predicate in upstream.predicates
                if isinstance(predicate, EntityIn) and predicate.role in (None, role)
                for name in predicate.names
            ]
            if names:
                return tuple(dict.fromkeys(names))
        pending.extend(inputs_of(upstream))
    return ()


def _ranks(plan: Plan, decision: Decision) -> tuple[list[_Ranked], str] | None:
    """What each rank compares, and the party they all rank, "entities" where they differ."""
    ranked = [_ranked(r, plan) for r in _citing(plan, decision, RankRequirement)]
    if not ranked:
        return None
    return ranked, _agreed([r.party for r in ranked]) or "entities"


def _rank_population(plan: Plan, decision: Decision) -> str | None:
    """Named and counted only where every rank citing `decision` agrees."""
    if (ranks := _ranks(plan, decision)) is None:
        return None
    ranked, party = ranks
    source = _agreed([r.source for r in ranked])
    count = _agreed([r.count for r in ranked])
    if source is None:
        return f"all {party} {'the source holds' if len(ranked) == 1 else 'each source holds'}"
    if count is not None and count > 1:
        return f"all {count:,} {party} in {source}"
    return f"all {party} in {source}"


def _rank_named(plan: Plan, decision: Decision) -> str | None:
    """A `named` rank compiles only behind a filter that keeps the entities it names."""
    if (ranks := _ranks(plan, decision)) is None:
        return None
    ranked, party = ranks
    kept = _agreed([r.kept for r in ranked])
    if kept and len(kept) <= _NAMED_SHOWN:
        return f"only {joined_once(kept)}"
    if kept:
        return f"only the {len(kept)} {party} the filter keeps"
    return f"only {party} picked by name"


# The most entities named one by one before they are counted.
_NAMED_SHOWN = 3


def _denominator_words(scope: DenominatorScope) -> Callable[[Plan, Decision], str | None]:
    def words(plan: Plan, decision: Decision) -> str | None:
        shares = [s for s in _citing(plan, decision, ShareOfRequirement) if s.axis is not None]
        divides = [_share_divides_by(share, scope, plan) for share in shares]
        return None if None in divides else _agreed(divides)

    return words


def _share_divides_by(
    requirement: ShareOfRequirement, scope: DenominatorScope, plan: Plan
) -> str | None:
    """What keyed share `requirement` divides each key by under `scope`: "each divided by its own
    total of GNI". `None` where a step before the denominator drops rows, which only its quoted
    step label names.
    """
    denominator = plan.requirement(requirement.denominator.input_id)
    measure = measure_of(denominator, plan)
    if scope is DenominatorScope.PER_AXIS:
        return f"each divided by its own total of {measure}"
    if (entity := requirement.denominator.entity) is not None:
        return f"each divided by the total of {measure} for {entity}"
    if narrowing_step(denominator, plan) is not None:
        return None
    return f"each divided by one total of {measure}"


def _by_party(plan: Plan, decision: Decision) -> str | None:
    """`None` where the aggregates citing `decision` keep different dimensions."""
    shapes = frame_shapes(plan)
    kept = _agreed(
        [
            tuple(
                dict.fromkeys(
                    role.role
                    for role in sides_kept(shapes[aggregate.input_id].roles, by=aggregate.by)
                )
            )
            for aggregate in _citing(plan, decision, AggregateRequirement)
        ]
    )
    if not kept:
        return None
    parties = [singular(role) for role in kept if role is not None]
    return f"by {joined_once([*parties, *(['each place named'] if None in kept else [])])}"


def _spliced(plan: Plan, decision: Decision) -> str | None:
    """`None` unless every source citing `decision` splices its family."""
    if plan.workflow is None:
        return None
    cited = {r.id for r in _citing(plan, decision, DatasetRequirement)}
    sources = [
        plan.workflow.source_of(binding.step_id)
        for binding in plan.workflow.evidence_bindings
        if binding.requirement_id in cited
    ]
    if sources and all(s is not None and s.splices_components for s in sources):
        return "spliced into one series"
    return None


def _by_breakdown(plan: Plan, decision: Decision) -> str | None:
    """`GroupBy.BREAKDOWN` in words, `None` where the aggregates read different breakdowns or none."""
    breakdown = _agreed(
        [breakdown_of(r, plan) for r in _citing(plan, decision, AggregateRequirement)]
    )
    return f"by {breakdown.dimension.value}" if breakdown is not None else None


def place_level_words(level: PlaceType, *, role: str | None = None) -> str:
    kept = pluralize(level_noun(level))
    return f"only {singular(role)} {kept}" if role else f"only {kept}"


def _place_level_built(level: PlaceType) -> Callable[[Plan, Decision], str | None]:
    """`None` where the decision's filters name different roles."""

    def words(plan: Plan, decision: Decision) -> str | None:
        fixed = decision.fixes.predicates if decision.fixes is not None else None
        role = _agreed(
            [p.role for p in fixed or () if isinstance(p, PlaceLevel) and p.level is level]
        )
        return place_level_words(level, role=role) if role is not None else None

    return words


# Shared by a unit and a decision fixing prices alone.
_PRICE_WORDS: Mapping[str, _Words] = {
    "current": _Words("current prices"),
    "constant": _Words("constant prices, inflation removed"),
}

# The card's words for each value a decision option can fix, so an option written as the value
# ("population") never reads as it. Keyed by field, since two fields can share a value, as "sum"
# does.
FIXED_VALUE_WORDS: Mapping[str, Mapping[str, _Words]] = {
    "stat_vars": {
        StatVarReading.SUM: _Words("summed into one series", _spliced),
        StatVarReading.SEPARATE: _Words("one series per indicator"),
    },
    "reduction": {
        Reduction.SUM: _Words("total"),
        Reduction.MEAN: _Words("average"),
        Reduction.MAX: _Words("highest value"),
        Reduction.MIN: _Words("lowest value"),
    },
    "group_by": {
        GroupBy.PERIOD: _Words("by year"),
        GroupBy.ENTITY: _Words("by each party, place or category kept", _by_party),
        GroupBy.BREAKDOWN: _Words("by category", _by_breakdown),
    },
    "direction": {
        RankDirection.HIGHEST_FIRST: _Words("highest value first"),
        RankDirection.LOWEST_FIRST: _Words("lowest value first"),
    },
    "among": {
        RankAmong.POPULATION: _Words("every member the source holds", _rank_population),
        RankAmong.NAMED: _Words("only those picked by name", _rank_named),
    },
    "denominator_scope": {
        DenominatorScope.PER_AXIS: _Words(
            "each its own total", _denominator_words(DenominatorScope.PER_AXIS)
        ),
        DenominatorScope.POOLED: _Words(
            "one shared total", _denominator_words(DenominatorScope.POOLED)
        ),
    },
    "change": {
        GrowthChange.RELATIVE: _Words("percentage change"),
        GrowthChange.ABSOLUTE: _Words("change in value"),
    },
    "prices": _PRICE_WORDS,
    "unit.prices": _PRICE_WORDS,
    "predicates.level": {
        level: _Words(place_level_words(level), _place_level_built(level)) for level in PlaceType
    },
    "predicates.op": {op: _Words(words) for op, words in THRESHOLD_WORDS.items()},
}


def fixed_value_words(text: str, plan: Plan, decision: Decision) -> str | None:
    """`decision.chosen` must name a value the field has, and any other option a value it does not
    have, so the words never contradict what the plan computes.
    """
    fixes = decision.fixes
    if fixes is None:
        return None
    slug = re.sub(r"[\s-]+", "_", text.strip().lower())
    matched = [
        (field, held, value)
        for field, values in FIXED_ENUMS.items()
        if (held := _fixed_held(fixes, field)) is not None
        for value in values
        if value.lower() == slug
    ]
    if len(matched) != 1:
        return None
    ((field, held, value),) = matched
    holds = value in held if isinstance(held, tuple) else value == held
    if holds != (text == decision.chosen):
        return None
    words = FIXED_VALUE_WORDS[field][value]
    built = words.build(plan, decision) if words.build is not None else None
    return built or words.fallback


def concept_name(
    measure: str,
    *,
    concept_label: str | None,
    sector: str | None,
    measure_label: str | None,
) -> str:
    """What a retrieval fetches, in the reader's words: the one naming rule the plan card and the
    caveats `propose_plan` writes share. `concept_label` states no basis, codes, provider scope
    or dataset.
    """
    return concept_label or sector or measure_label or measure


def concept(
    requirement: DatasetRequirement,
    plan: Plan,
    *,
    sources: Mapping[str, SelectedSource] | None = None,
) -> str:
    """A declared whole is its part with one axis widened, so it ignores the planner's `measure` and
    is named off its source and its part's.
    """
    part = plan.requirement(requirement.whole_of.part) if requirement.whole_of is not None else None
    if isinstance(part, DatasetRequirement):
        sector = governing(requirement, plan).get("sector") or governing(part, plan).get("sector")
        return _entity_whole_concept(
            source=source(requirement.id, plan, sources),
            part=source(part.id, plan, sources),
            sector=sector.chosen if sector is not None else None,
            measure=part.measure,
        )
    sector = governing(requirement, plan).get("sector")
    picked = source(requirement.id, plan, sources)
    return concept_name(
        requirement.measure,
        concept_label=picked.concept_label if picked is not None else None,
        sector=sector.chosen if sector is not None else None,
        measure_label=picked.measure_label if picked is not None else None,
    )


def with_source_names(text: str, plan: Plan) -> str:
    """A model can name a source by its spec_id, and the card states no id. An id the plan does not
    retrieve reads "another source".
    """
    sources = plan.workflow.sources if plan.workflow is not None else ()
    names = {
        source.spec_id: source.provenance_label or source.published_tables or source.sentence
        for source in sources
    }
    return SPEC_ID.sub(lambda match: names.get(match.group(), "another source"), text)
