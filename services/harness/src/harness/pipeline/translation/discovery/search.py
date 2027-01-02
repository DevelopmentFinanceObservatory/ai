"""Searching for a requirement's source and reading the roles and parties it names."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from harness.plan.model.requirements import DatasetRequirement, SearchUnit, Unit
from harness.plan.terms.parties import across_party, party_role


def _unit_phrase(unit: Unit | SearchUnit) -> str:
    """The unit as `search` takes it: currency and price basis, with the base year when constant."""
    if unit.base_year is not None:
        return f"constant {unit.base_year} {unit.currency}"
    return f"{unit.prices} {unit.currency}"


def search_part(
    requirement: DatasetRequirement,
    variable: str,
    *,
    kept: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """One `search` part, built from `requirement`'s own fields plus `variable`.

    Sends the named entities, and the side of a flow `across` covers as an
    open role (`requirement_open_roles`). A `source`, the publisher or dataset
    the question names in the user's own words, goes as one included
    `sources` entry, with its chosen reference and exclusion flag when stated.
    A publisher's series code goes as the part's `source_code`.

    An entity's role goes as the `PARTY_ROLES` word it stands for
    (`party_role`), each a word of `search`'s role lexicon. A role standing
    for none, which only a plan read back from session state can hold, goes
    unstated.

    An entity with `members` set asks for each member of the set it names
    (`"members": true`). A set named without it goes as one entity, which
    search binds to the set's own published figure where the source has one.

    An entity with a `dcid` sends it beside its words, so search binds that
    graph node and keeps two entities written alike apart.

    `kept` are entities sent after the requirement's own, the parties a
    pin set aside holds its other sides to (`kept_scope`).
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
    """The roles `search` is asked to hold open for `requirement`, one per `across` word naming a side of a flow.

    Each role goes as the `PARTY_ROLES` word its `across` word stands for, in
    `across` order, so "lenders" asks for every creditor. Search then elects a
    source that breaks the measure down by those roles over one that only
    totals them, and counts each role's members. A word naming the place, a
    population narrower than a party ("bilateral donor"), or two words of one
    side names no role `search` holds open, and nothing is sent for it. No
    entity binds a side sent, because `DatasetRequirement` refuses an entity
    in a party its `across` covers.
    """
    return [
        role
        for word in requirement.across
        if across_party(word) in ("giving", "receiving") and (role := party_role(word)) is not None
    ]


def requirement_parties(requirement: DatasetRequirement) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The flow parties a `search` for `requirement` names, its entities' roles,
    and those it holds open (`requirement_open_roles`)."""
    asked = tuple(entity.role for entity in requirement.entities if entity.role)
    return asked, tuple(requirement_open_roles(requirement))
