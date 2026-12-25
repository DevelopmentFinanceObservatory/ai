"""The plan card's title, summary, choice and decision text, and the concept names its steps use."""

from __future__ import annotations

import re
import typing
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

from common.reading.lists import joined

from harness.cards.plan_card.steps import (
    FOLLOWING,
    SPEC_ID,
    THRESHOLD_WORDS,
    axis_role,
    axis_word,
    breakdown_of,
    governing,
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
    """The requirement `answer_step` carries out, the last answering one in
    `_step_order` of `shown`, `plan` folded (`shown_plan`), or `None` before
    compile."""
    if plan.translation is None or plan.workflow is None:
        return None
    answering = answering_results(plan)
    order = _step_order(shown)
    asked = [rid for rid in order if answering.get(rid) is not None]
    candidates = asked or [rid for rid in order if rid in answering]
    return candidates[-1] if candidates else None


def _step_order(shown: Plan) -> list[str]:
    """The requirement ids of `shown`, compiled, in the order its workflow runs the
    steps carrying them out, the order `step_rows` follows, and any requirement no
    step carries out after them."""
    assert shown.translation is not None and shown.workflow is not None
    operations_by_id = {operation.id: operation for operation in shown.translation.operations}
    stepped = [operations_by_id[step.operation_id].requirement_id for step in shown.workflow.steps]
    return [*stepped, *(r.id for r in shown.evidence_requirements if r.id not in stepped)]


# The plan card's title when no ask of the user's titles it (`card_title`).
_PLAN_TITLE = "Research plan"


# A currency in words, "US dollars" or "Saudi riyals", and the codes read as one with no
# prices named. A code of three capitals can be a place or a measure, as "GDP" is.
_CURRENCY: typing.Final = (
    r"(?:(?:[A-Z][\w.]*|international|pounds?) ){0,3}(?:dollar|euro|pound|yen|yuan|renminbi|"
    r"franc|kron[ae]|kronor|kroner|peso|rand|rupee|rupiah|ri[ya]al|dinar|dirham|shilling|naira|"
    r"cedi|birr|kwacha|lira|baht|ringgit|zloty|forint|koruna|shekel|taka|ruble|rouble|hryvnia|"
    r"tenge)s?(?: sterling)?|USD|EUR|GBP"
)
# Prices in words: "current US dollars", "constant 2022 EUR", "2015 prices", "real terms".
_PRICES: typing.Final = (
    r"(?:(?i:current|constant(?: \d{4})?|\d{4}(?: constant)?|nominal|real)[ -]"
    rf"(?:(?:{_CURRENCY})(?: prices)?|(?i:prices|terms))|(?i:constant) \d{{4}} [A-Z]{{3}})\b"
)
# Whose prices, after them: ", donor prices" or " (donor prices)".
_DEFLATED_BY: typing.Final = (
    r"(?:,? (?:at )?(?:donor|provider|recipient|national)(?:'s)? prices"
    r"| \((?:at )?(?:donor|provider|recipient|national)(?:'s)? prices\))?"
)
_PRICES_CLAUSE: typing.Final = re.compile(
    rf" \((?:(?:in|at) )?(?:{_PRICES}|{_CURRENCY}){_DEFLATED_BY}\)"
    rf"|,? (?:(?:measured|expressed) )?(?:in|at) (?:{_PRICES}|(?:{_CURRENCY})\b){_DEFLATED_BY}"
    rf"|, {_PRICES}{_DEFLATED_BY}"
)
_PRICES_NAMED: typing.Final = re.compile(_PRICES)


def without_prices(ask: str) -> str | None:
    """`ask`, the words of a brief, with no word of the prices or the currency of its figures,
    which the plan's steps state as served; `None` where the words name prices some other way.
    An amount of money, as in "more than 200 million US dollars", stays."""
    left = _PRICES_CLAUSE.sub("", ask).strip()
    return None if _PRICES_NAMED.search(left) else left


def card_title(plan: Plan, labels: Mapping[str, str] = MappingProxyType({})) -> str:
    """The plan card's title: the ask the answering step answers (`answer_step`), in the
    user's words with its first letter raised and no prices (`without_prices`); the first ask
    when that step answers none by name. Where the prices cannot be left out of its words, the
    title is the label of the step answering it, by its id in `labels`. `_PLAN_TITLE` for a
    plan given no asks, or whose ask holds no words."""
    requirement_id = answer_requirement(plan, shown_plan(plan))
    number = answering_results(plan).get(requirement_id) if requirement_id else None
    if number is None and plan.asks:
        number = 0
    ask = without_prices(plan.asks[number]) if number is not None else ""
    if ask is None and plan.translation is not None:
        steps = [op.id for op in plan.translation.operations if op.requirement_id == requirement_id]
        ask = next((labels[step] for step in steps if step in labels), None)
    if not ask:
        return _PLAN_TITLE
    return f"{ask[0].upper()}{ask[1:]}"


def card_summary(plan: Plan) -> str | None:
    """One sentence saying what the answer counts, for whom, when and from which source.

    Read off the retrievals the answering requirement reads (`datasets_of`),
    each as `_Counted` states it. A share names its numerator's retrievals,
    then "as a share of" its denominator's, and a quotient "divided by". So does
    a step reading one input over a share or quotient, such as a rank of
    shares or a total of quotients (`_ratio_beneath`). `None` too where the
    answer is a comparison, sum or join over ratios (`_reads_ratio`): the
    retrievals it reads would name each ratio's numerator alone and lose the
    "share of", so the card shows its title only. A fact
    every retrieval shares, the basis, the years or the source, is stated
    once at the head; a retrieval then reads by its concept and its parties,
    or "the total" for its parties when it names no concept. `None` before
    compile.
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
        sides = [
            datasets_of(shown.requirement(requirement.numerator.input_id), shown),
            datasets_of(shown.requirement(requirement.denominator.input_id), shown),
        ]
    elif _reads_ratio(requirement, shown):
        return None
    else:
        joiner = ""
        sides = [datasets_of(requirement, shown)]
    # Keyed by side, so a share whose two sides read one retrieval keeps both.
    counted = [[_counted(dataset, shown) for dataset in side] for side in sides]
    facts = [fact for side in counted for fact in side]
    if len(facts) == 1:
        (only,) = facts
        # A basis whose label holds a comma ("gross disbursements, current USD")
        # closes it before the concept.
        comma = "," if "," in only.basis else ""
        what = f"{only.basis}{comma} for {only.concept}" if only.concept else only.basis
        return _sentence_case(", ".join(filter(None, [what, only.who, only.years, only.source])))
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
        " and ".join(dict.fromkeys(clause(fact) for fact in side)) for side in counted
    )
    lead = ", ".join(filter(None, head))
    return _sentence_case(f"{lead}: {body}" if lead else body)


def _ratio_beneath(requirement: EvidenceRequirement, plan: Plan) -> EvidenceRequirement:
    """The share or quotient `requirement` reads through steps reading one input each
    (an aggregate, growth, rank or filter), else `requirement` itself."""
    current = requirement
    while not isinstance(current, ShareOfRequirement | QuotientRequirement):
        inputs = inputs_of(current)
        if len(inputs) != 1:
            return requirement
        current = plan.requirement(inputs[0])
    return current


def _reads_ratio(requirement: EvidenceRequirement, plan: Plan) -> bool:
    """Whether a share or quotient lies anywhere beneath `requirement`."""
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
    """What `requirement` counts, as `card_summary` states it.

    The basis is the one its basis decision chose, else its source's
    `measure_label`, else the planner's `measure`; the concept is what its source
    covers (`_covered_concept`). The parties are those its
    source reads (`who`). The source is named by the tables Search says its
    figures are published in (`SelectedSource.published_tables`), else by its
    provenance label.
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
    """What a retrieval covers within its measure, as `card_summary` names it: Search's
    `concept_label` for its `source`, whether or not a decision settled it, else the
    option its `sector` decision holds, as Search labelled it; `None` with neither."""
    if source is not None and source.concept_label is not None:
        return source.concept_label
    return sector.chosen if sector is not None else None


def who(
    requirement: DatasetRequirement,
    plan: Plan,
    *,
    sources: Mapping[str, SelectedSource] | None = None,
) -> str:
    """The parties `requirement` reads, by the side of the flow each is on.

    "from United States to 129 recipients": the entities it names; a set's
    members as its region decision counts them, when one governs it; the
    named set its source binds on a side it names nobody on
    (`SelectedSource.groups`); and on a side still empty, how many members
    the source holds on its open axis there. Entities on no side of a flow
    read "for Kenya". A plan not compiled reads its source off `sources`
    (`steps.source`).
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
    """Name each side of the flow `sides` leaves empty from `source`: the named
    set it binds there (`SelectedSource.groups`), else how many members it
    holds on its open axis there, when two or more."""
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
    """The parties `sides` names, by the side of the flow each is on: "from
    United States to Kenya", "for Kenya"."""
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
    """What a declared whole fetches,
    as the plan card names it (`concept`), by `concept_name`'s order: the concept
    Search states for the whole's `source`, else for its part's `part`, else
    the `sector` option the whole was counted on, else the label Search
    composed for `source`'s measure, which differs from the part's where
    Search counted the whole on another series, else `part`'s, else
    `measure`."""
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
    """`text` with its first letter raised and a full stop at its end."""
    return full_stop(f"{text[0].upper()}{text[1:]}")


def full_stop(text: str) -> str:
    """`text` stripped, ending in a full stop."""
    stated = text.strip()
    return stated if stated.endswith(".") else f"{stated}."


# Each scope choice's short name on the plan card, by the axis it settles.
CHOICE_NAMES: dict[str, str] = {
    "sector": "Sector",
    "region": "Region",
    "measure_basis": "Basis",
    "provider": "Provider",
}

# A planner slug: lower-case words joined by underscores, with no space.
_SLUG = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+")


def card_choice_text(
    text: str, plan: Plan, *, options: Sequence[str], decision: Decision | None = None
) -> str:
    """An option a decision chose or offers, as the card shows it.

    An option the planner wrote as a value of a field `decision` fixes
    ("population" for `among`) reads as the card's words for that value
    (`fixed_value_words`). Any other reads as `card_decision_text` reads
    it, except that a text the planner opened with a
    scope option's id ("sector:120+130 health") names only that option, so
    the whole text reads as the option's label, the words Search gives it,
    unless another of `options`, the texts the decision chose and offers,
    would then read alike: each such text keeps the planner's words after
    the id ("<label> health for the numerator", "<label> health for the
    total").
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
    """`text`, already named, as `card_choice_text` shows it with no other
    option reading alike: the label of the scope option it opens with, else
    its words."""
    if (labelled := _option_labelled(text, plan, decision)) is not None:
        return labelled[0]
    return _unslugged(text)


def card_decision_text(text: str, plan: Plan, *, decision: Decision | None = None) -> str:
    """A decision's question, reason or caveat as the card shows it.

    Each spec_id is named (`with_source_names`). A text the planner opened
    with a scope option's id reads with that id as the option's label and
    the rest as the planner wrote it: "provider:inclusive because the user
    asked for it" reads "<label> because the user asked for it". Two sources
    can give one option id different labels, so the label is the one
    `decision`, the decision the text is of, gives the option where it is a
    scope decision offering it, else the one the first scope decision of
    `plan` offering it gives. A slug the planner wrote for an option
    ("crs_total") reads as words ("crs total").
    """
    named = with_source_names(text, plan).strip()
    if (labelled := _option_labelled(named, plan, decision)) is not None:
        label, rest = labelled
        return f"{label}{rest}"
    return _unslugged(named)


def _option_labelled(text: str, plan: Plan, decision: Decision | None) -> tuple[str, str] | None:
    """The label of the scope option whose id `text` opens with, and the text
    after that id (`card_decision_text`); `None` when `text` opens with no
    scope option's id. The label is the one `decision` gives the option,
    where it is a scope decision offering it, else the one the first scope
    decision of `plan` offering it gives."""
    for held in (decision, *plan.decisions):
        if held is None or held.scope is None:
            continue
        for option, label in zip(held.scope.options, held.options, strict=True):
            if text == option.option_id or text.startswith(f"{option.option_id} "):
                return label, text.removeprefix(option.option_id)
    return None


def _unslugged(text: str) -> str:
    """`text` as words when it is a slug the planner wrote ("crs_total")."""
    return text.replace("_", " ") if _SLUG.fullmatch(text) else text


# The price bases a unit states (`Unit.prices`, `DecisionFixes.prices`).
_PRICES: tuple[str, ...] = typing.get_args(Unit.model_fields["prices"].annotation)

# The values each `DecisionFixes` field holding an enum or a `Literal` takes,
# by field name: an enum's members, a `Literal`'s values, and "<field>.<name>"
# for one a field's model, or each model of its tuple, states
# ("predicates.level", the `level` of each `PlaceLevel`).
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
    """What `fixes` holds for `field`, a `FIXED_ENUMS` name: the field's
    value, or for a nested name, the value its model states, or the values
    the items of its tuple stating it hold; `None` when none does."""
    outer, _, inner = field.partition(".")
    held = getattr(fixes, outer)
    if not inner or held is None:
        return held
    if not isinstance(held, tuple):
        return getattr(held, inner)
    return tuple(getattr(item, inner) for item in held if hasattr(item, inner)) or None


class _Words(typing.NamedTuple):
    """The card's words for one value a decision can fix: `fallback`, true of
    the value in every plan, and `build`, which words it from the plan and
    the decision fixing it, or returns `None` where the plan cannot say more."""

    fallback: str
    build: Callable[[Plan, Decision], str | None] | None = None


class _Ranked(typing.NamedTuple):
    """What one rank compares: its `party` in the plural, the `source` it reads
    them from, how many that source holds (`count`) and the entities the
    filter narrowing its axis keeps (`kept`)."""

    party: str
    source: str | None
    count: int | None
    kept: tuple[str, ...]


def _citing[R: EvidenceRequirement](plan: Plan, decision: Decision, kind: type[R]) -> list[R]:
    """The requirements of `plan` of `kind` that cite `decision`."""
    return [
        r
        for r in plan.evidence_requirements
        if isinstance(r, kind) and decision.slot in r.decision_ids
    ]


def _agreed[T](values: Sequence[T]) -> T | None:
    """The one value every entry of `values` holds; `None` when they differ or there are none."""
    return values[0] if values and all(value == values[0] for value in values) else None


def _ranked(requirement: RankRequirement, plan: Plan) -> _Ranked:
    """What `requirement` compares, its count as `_sentence_rank` counts it."""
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
    """The names the filter nearest `requirement` keeps on its axis: the
    `EntityIn` of `role`, or of no role, a `named` rank compiles only behind.
    Empty when no filter upstream narrows the axis."""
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
    """What each rank citing `decision` compares, and the party they all
    rank ("entities" where they differ); `None` when no rank cites it."""
    ranked = [_ranked(r, plan) for r in _citing(plan, decision, RankRequirement)]
    if not ranked:
        return None
    return ranked, _agreed([r.party for r in ranked]) or "entities"


def _rank_population(plan: Plan, decision: Decision) -> str | None:
    """`RankAmong.POPULATION` in words: every member the ranks' source holds,
    named and counted only where every rank citing `decision` agrees."""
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
    """`RankAmong.NAMED` in words: the entities the narrowing filter keeps,
    where every rank citing `decision` keeps the same ones. A `named` rank
    compiles only behind such a filter, so with none the option means
    entities picked by name."""
    if (ranks := _ranks(plan, decision)) is None:
        return None
    ranked, party = ranks
    kept = _agreed([r.kept for r in ranked])
    if kept and len(kept) <= _NAMED_SHOWN:
        return f"only {joined_once(kept)}"
    if kept:
        return f"only the {len(kept)} {party} the filter keeps"
    return f"only {party} picked by name"


# The most entities `_rank_named` names one by one before counting them.
_NAMED_SHOWN = 3


def _denominator_words(scope: DenominatorScope) -> Callable[[Plan, Decision], str | None]:
    """`scope` in words, as each keyed share citing the decision divides
    (`_share_divides_by`), where they all divide alike."""

    def words(plan: Plan, decision: Decision) -> str | None:
        shares = [s for s in _citing(plan, decision, ShareOfRequirement) if s.axis is not None]
        divides = [_share_divides_by(share, scope, plan) for share in shares]
        return None if None in divides else _agreed(divides)

    return words


def _share_divides_by(
    requirement: ShareOfRequirement, scope: DenominatorScope, plan: Plan
) -> str | None:
    """What keyed share `requirement` divides each key by under `scope`, as
    an option names it, with the denominator's measure: "each divided by its
    own total of GNI", "each divided by one total of GNI", "each divided by
    the total of GNI for Kenya". `None` where a step before the denominator
    drops rows, which only its quoted step label names
    (`denominator_scope_phrase`)."""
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
    """`GroupBy.ENTITY` in words: by each dimension every aggregate citing
    `decision` keeps when it groups by entity, its input's roles but an open
    `across` one, which it sums away (`harness.plan.shapes.roles.aggregated`): each
    named party, a breakdown by its dimension ("sector"), and the places
    named with no role as "each place named". `None` where the aggregates
    keep different ones, or none cites `decision`."""
    shapes = frame_shapes(plan)
    kept = _agreed(
        [
            tuple(
                dict.fromkeys(
                    role.role for role in shapes[aggregate.input_id].roles if not role.open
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
    """`StatVarReading.SUM` in words for a family the mint splices by years
    (`SelectedSource.splices_components`), as `_reading_clause` words it: "spliced
    into one series" where every source of a dataset requirement citing
    `decision` splices its family; `None` otherwise, or where none cites it."""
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
    """`GroupBy.BREAKDOWN` in words: by the dimension every aggregate citing
    `decision` reads a breakdown of (`steps.breakdown_of`), as the step sentence
    names it; `None` where they read different ones or none."""
    breakdown = _agreed(
        [breakdown_of(r, plan) for r in _citing(plan, decision, AggregateRequirement)]
    )
    return f"by {breakdown.dimension.value}" if breakdown is not None else None


def place_level_words(level: PlaceType, *, role: str | None = None) -> str:
    """What a filter keeping `level` on `role` keeps, as a decision option
    reads it: "only donor countries", or "only countries" with no role."""
    kept = pluralize(level_noun(level))
    return f"only {singular(role)} {kept}" if role else f"only {kept}"


def _place_level_built(level: PlaceType) -> Callable[[Plan, Decision], str | None]:
    """`level` in words on the role every `PlaceLevel` of it the decision
    fixes narrows (`place_level_words`); `None` where they name different
    roles or none."""

    def words(plan: Plan, decision: Decision) -> str | None:
        fixed = decision.fixes.predicates if decision.fixes is not None else None
        role = _agreed(
            [p.role for p in fixed or () if isinstance(p, PlaceLevel) and p.level is level]
        )
        return place_level_words(level, role=role) if role is not None else None

    return words


# The card's words for a price basis, which a unit and a decision fixing
# prices alone (`DecisionFixes.prices`) share.
_PRICE_WORDS: Mapping[str, _Words] = {
    "current": _Words("current prices"),
    "constant": _Words("constant prices, inflation removed"),
}

# The card's words for each value a decision option can fix, by the
# `FIXED_ENUMS` field holding it, so an option the planner wrote as the value
# itself ("population") never reads as that value. Keyed by field, since two
# fields can share a value ("sum" in `stat_vars` and `reduction`). Lower
# case, as every option text the card shows is.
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
    """The card's words (`FIXED_VALUE_WORDS`) for option `text` of `decision`
    when the planner wrote it as a value of a field `decision` fixes: the
    words built from the plan, else the value's fallback. `None` for any
    other text, so the planner's words stand.

    `text` names a value when, read as a slug ("highest first" as
    `highest_first`, "Country" as `country`), it is one of the values of
    exactly one field `decision` fixes, or of a field nested in one
    (`FIXED_ENUMS`). `decision.chosen` must name a value that field holds,
    and any other option a value it does not hold, so the words never
    contradict what the plan computes.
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
    """What a retrieval fetches, in the reader's words: the one naming rule the
    plan card (`concept`) and the caveats `propose_plan` writes
    (`harness.agents.planner.submit.chain._card_names`) share.

    Search's `concept_label` for the source ("health", "official development
    assistance"), which states no basis, codes, provider scope or dataset.
    A source stating none, as in a recorded Search without the field, is
    named by the labels Search composed, as Search wrote them: the `sector` option its sector choice
    holds, else its `measure_label`. Otherwise the planner's `measure`.
    """
    return concept_label or sector or measure_label or measure


def concept(
    requirement: DatasetRequirement,
    plan: Plan,
    *,
    sources: Mapping[str, SelectedSource] | None = None,
) -> str:
    """What `requirement` fetches, in the reader's words, as `_concepts` names it
    (`concept_name`), read off the scope decisions it cites and its source.

    A declared whole (`DatasetRequirement.whole_of`) is its part with one
    axis widened, and ignores the planner's `measure`. It is named off its
    own source, Search's answer for the whole, and its part's
    (`_entity_whole_concept`), on the sector option the whole cites, else
    its part's, else by its part's `measure`; the parties it reads (`who`,
    `steps.parties`) name the population its source holds there. A whole whose
    part is no dataset requirement, which admission refuses
    (`harness.plan.model.requirements.whole_of_fault`), is named as any requirement is, off its
    own source, else by its own `measure`. A plan not compiled reads its
    source off `sources` (`steps.source`)."""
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
    """`text` with each spec_id in it replaced by the name of the source it identifies.

    A source the plan's workflow retrieves is named by its provenance label,
    else the tables its figures are published in, else its sentence; any other spec_id becomes "another source". A
    decision a model wrote can name a source by its spec_id in `chosen`,
    `options` or `rationale`, and the card and the plan record state no id.
    """
    sources = plan.workflow.sources if plan.workflow is not None else ()
    names = {
        source.spec_id: source.provenance_label or source.published_tables or source.sentence
        for source in sources
    }
    return SPEC_ID.sub(lambda match: names.get(match.group(), "another source"), text)
