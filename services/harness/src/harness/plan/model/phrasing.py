"""The words a plan card states a rank's or a share's reading in: population and series-shape claims
a person should not have to infer from a field name.

It is under `harness.plan.model` because `harness.plan` does not import `harness.cards`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.mcp.echoed_text import quoted_value
from common.reading.lists import joined

from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RankRequirement,
    ShareOfRequirement,
    SumOfRequirement,
)
from harness.plan.terms.parties import across_party, singular
from harness.plan.terms.records import (
    DenominatorScope,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    PlaceType,
    RankAmong,
    RankDirection,
)

CURRENT_PRICES = "current prices"
CONSTANT_PRICES = "constant prices"

_LEVEL_NOUNS: dict[PlaceType, str] = {
    PlaceType.COUNTRY: "country",
    PlaceType.CONTINENT: "continent",
    PlaceType.ADMINISTRATIVE_AREA_1: "first-level subdivision",
    PlaceType.ADMINISTRATIVE_AREA_2: "second-level subdivision",
    PlaceType.CITY: "city",
    PlaceType.EUROSTAT_NUTS_1: "NUTS 1 region",
    PlaceType.EUROSTAT_NUTS_2: "NUTS 2 region",
    PlaceType.EUROSTAT_NUTS_3: "NUTS 3 region",
}

EVERY_PLACE = "every place with data"


def pluralize(word: str) -> str:
    """The plural of a role phrase. It covers the role nouns the planner and the apis service use,
    none of which is irregular.
    """
    if word.endswith("s"):
        return word
    if len(word) > 1 and word.endswith("y") and word[-2] not in "aeiou":
        return f"{word[:-1]}ies"
    return f"{word}s"


def level_noun(level: PlaceType) -> str:
    return _LEVEL_NOUNS[level]


def entities_phrase(
    entities: Sequence[Entity],
    *,
    across: Sequence[str] = (),
    level: PlaceType | None = None,
    member_counts: Mapping[str, int] | None = None,
) -> str:
    """Join entity names, deduplicated, then "every {word}" for each `across` word, in the singular.

    A word with a count in `member_counts` reads "all 50 recipients", unless the count is below two.
    The place party reads `EVERY_PLACE`, since such a retrieval has every level of place and its
    count spans them all, or "every {level}" where a filter keeps `level`. An entity with `members`
    reads "each member of {name}", which tells the members from the set's figure.
    """
    parts: list[str] = []
    for entity in entities:
        name = f"each member of {entity.name}" if entity.members else entity.name
        if name not in parts:
            parts.append(name)
    for word in across:
        count = (member_counts or {}).get(word)
        if across_party(word) == "place":
            parts.append(EVERY_PLACE if level is None else f"every {level_noun(level)}")
        elif count is not None and count > 1:
            parts.append(f"all {count:,} {pluralize(singular(word))}")
        else:
            parts.append(f"every {singular(word)}")
    return joined(parts, oxford=False)


def datasets_of(requirement: EvidenceRequirement, plan: Plan) -> tuple[DatasetRequirement, ...]:
    """The dataset requirements `requirement`'s value ultimately reads."""
    if isinstance(requirement, DatasetRequirement):
        return (requirement,)
    if isinstance(
        requirement, (AggregateRequirement, GrowthRequirement, RankRequirement, FilterRequirement)
    ):
        return datasets_of(plan.requirement(requirement.input_id), plan)
    if isinstance(requirement, ComparisonRequirement):
        return datasets_of(plan.requirement(requirement.minuend.input_id), plan) + datasets_of(
            plan.requirement(requirement.subtrahend.input_id), plan
        )
    if isinstance(requirement, SumOfRequirement):
        return datasets_of(plan.requirement(requirement.left.input_id), plan) + datasets_of(
            plan.requirement(requirement.right.input_id), plan
        )
    if isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        return datasets_of(plan.requirement(requirement.numerator.input_id), plan)
    if isinstance(requirement, JoinRequirement):
        return datasets_of(plan.requirement(requirement.left_id), plan) + datasets_of(
            plan.requirement(requirement.right_id), plan
        )
    raise AssertionError(f"unhandled requirement kind: {requirement!r}")


def kept_level(requirement: EvidenceRequirement, plan: Plan) -> PlaceType | None:
    """The level of place a filter on `requirement`'s single-input lineage keeps."""
    current = requirement
    while isinstance(
        current, (AggregateRequirement, GrowthRequirement, RankRequirement, FilterRequirement)
    ):
        if isinstance(current, FilterRequirement):
            for predicate in current.predicates:
                if isinstance(predicate, PlaceLevel):
                    return predicate.level
        current = plan.requirement(current.input_id)
    return None


def narrowing_step(requirement: EvidenceRequirement, plan: Plan) -> EvidenceRequirement | None:
    """The last step from the dataset to `requirement`'s output, itself included, that drops rows
    within a period, so its output is the set of rows that remains. `None` when no step does.

    A quotient with a `denominator_axis` drops each entity its denominator lacks. A share or any
    other quotient keeps its numerator's rows unless that side narrows to one entity.
    """
    current = requirement
    while not isinstance(current, DatasetRequirement):
        if isinstance(current, ShareOfRequirement | QuotientRequirement):
            if current.numerator.entity is not None or (
                isinstance(current, QuotientRequirement) and current.denominator_axis is not None
            ):
                return current
            current = plan.requirement(current.numerator.input_id)
        elif (
            isinstance(current, (AggregateRequirement, GrowthRequirement))
            or (isinstance(current, RankRequirement) and current.limit is None)
            or (
                isinstance(current, FilterRequirement)
                and all(
                    isinstance(predicate, PeriodThreshold | PeriodIn)
                    for predicate in current.predicates
                )
            )
        ):
            current = plan.requirement(current.input_id)
        else:
            return current
    return None


def among_phrase(
    among: RankAmong, *, across: str | None = None, member_count: int | None = None
) -> str:
    """What a rank's `among` claims about the entities it ranks. `across` is the party the rank's
    axis covers whole; no entity on it is named, so there is no focus. A `member_count` below two
    is left unstated.
    """
    if among is RankAmong.NAMED:
        return "ranks exactly the entities named"
    if across is not None and member_count is not None and member_count > 1:
        return f"ranks all {member_count:,} {pluralize(singular(across))} the source holds"
    if across is not None:
        return f"ranks every {singular(across)} the source holds"
    return "ranks every entity the source holds, with the named entities as the focus"


def per_period_phrase(per_period: bool, *, limited: bool) -> str:
    """What a rank's series has when `per_period`: rank positions, or the measured values of each
    period's kept entities when the rank is `limited`.
    """
    if not per_period:
        return "the window is collapsed into one ranking"
    if limited:
        return "each period is ranked on its own, and its kept entities carry their measured values"
    return (
        "each period is ranked on its own, so a growth over it reads a change in rank "
        "position, not in the measured value"
    )


def limit_phrase(direction: RankDirection, limit: int) -> str:
    """Which end of a ranking a rank's `limit` keeps: "the top 10" or "the bottom 2", and "the top"
    for a limit of one, with a singular noun to follow.
    """
    end = "top" if direction is RankDirection.HIGHEST_FIRST else "bottom"
    return f"the {end}" if limit == 1 else f"the {end} {limit}"


def shared_place_phrase(limit: int) -> str:
    return f"more when {_ordinal(limit)} place is shared"


_ORDINAL_SUFFIXES = {1: "st", 2: "nd", 3: "rd"}  # codespell:ignore nd


def _ordinal(number: int) -> str:
    suffix = "th" if number % 100 in (11, 12, 13) else _ORDINAL_SUFFIXES.get(number % 10, "th")
    return f"{number}{suffix}"


def denominator_scope_phrase(
    scope: DenominatorScope | None,
    *,
    measure: str,
    step: str,
    narrowed_by: str | None,
    entity: str | None,
    own: str = "total",
) -> str:
    """What a keyed share's `denominator_scope` claims, in words.

    A pooled total sums whatever rows the denominator has, which may not have the share's axis at
    all (each donor's ODA over Kenya's GNI), so the phrase names the measure and never the axis.
    `narrowed_by` is the card label of the last step that drops rows, which the phrase then names.

    `None` is refused here, since a caller that skips the model could otherwise state a false
    "pooled" on an approval card.
    """
    if scope is None:
        raise ValueError(
            "denominator_scope is None for a keyed share_of; "
            "ShareOfRequirement._denominator_scope_needs_an_axis should have rejected this plan"
        )
    if scope is DenominatorScope.PER_AXIS:
        return f"each divided by its own {own}"
    if entity is not None:
        return f"each divided by the total for {entity} in {quoted_value(step, cap=False)}"
    if narrowed_by is not None:
        return (
            f"each divided by one total of {measure} over the rows "
            f"{quoted_value(narrowed_by, cap=False)} keeps"
        )
    return f"each divided by one total of {measure}"
