from __future__ import annotations

from collections.abc import Mapping, Sequence

from harness.plan.model.requirements import DatasetRequirement, SearchUnit, Unit
from harness.plan.terms.parties import across_party, party_role


def _unit_phrase(unit: Unit | SearchUnit) -> str:
    if unit.base_year is not None:
        return f"constant {unit.base_year} {unit.currency}"
    return f"{unit.prices} {unit.currency}"


def search_part(
    requirement: DatasetRequirement,
    variable: str,
    *,
    kept: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """One `search` part, built from `requirement`'s fields plus `variable`, with the `kept` parties
    after the requirement's.

    A role that stands for no `PARTY_ROLES` word, which only a stored plan can have, goes unstated.
    A set named without `members` goes as one entity, which search binds to the set's published
    figure where there is one. A `dcid` goes beside an entity's words, so two entities written alike
    stay apart.
    """
    entities: list[Mapping[str, object]] = []
    for entity in requirement.entities:
        sent: dict[str, object] = {"text": entity.name}
        if entity.dcid is not None:
            sent["dcid"] = entity.dcid
        if entity.role is not None and (role := party_role(entity.role)) is not None:
            sent["role"] = role
        if entity.members:
            sent["members"] = True
        entities.append(sent)
    entities.extend(kept)
    part: dict[str, object] = {"variable": variable}
    if entities:
        part["entities"] = entities
    # "since YYYY" is the form Search binds as a range with no end year.
    part["time"] = (
        f"since {requirement.period.start}"
        if requirement.period_end_open
        else f"{requirement.period.start} to {requirement.period.end}"
    )
    if requirement.unit is not None:
        part["unit"] = _unit_phrase(requirement.unit)
    elif requirement.search_unit is not None:
        part["unit"] = _unit_phrase(requirement.search_unit)
    if open_roles := requirement_open_roles(requirement):
        part["open_roles"] = open_roles
    if requirement.source is not None:
        mention: dict[str, object] = {"text": requirement.source}
        if requirement.source_ref is not None:
            mention["ref"] = requirement.source_ref
        if requirement.source_exclude:
            mention["exclude"] = True
        part["sources"] = [mention]
    if requirement.source_code is not None:
        part["source_code"] = requirement.source_code
    return part


def requirement_open_roles(requirement: DatasetRequirement) -> list[str]:
    """The roles `search` is asked to leave open for `requirement`, one per `across` word naming a
    side of a flow. Search then elects a source that breaks the measure down by them over one
    that only totals them.

    Nothing is sent for the place, a population narrower than a party ("bilateral donor"), or two
    words of one side.
    """
    return [
        role
        for word in requirement.across
        if across_party(word) in ("giving", "receiving") and (role := party_role(word)) is not None
    ]


def requirement_parties(requirement: DatasetRequirement) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The flow parties a `search` for `requirement` names, and those it leaves open."""
    asked = tuple(entity.role for entity in requirement.entities if entity.role)
    return asked, tuple(requirement_open_roles(requirement))
