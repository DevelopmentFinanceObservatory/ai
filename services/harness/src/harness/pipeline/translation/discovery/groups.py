from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import NamedTuple

from common.apis.identity_view import is_version_2

from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.describe import current_draft
from harness.pipeline.translation.discovery.discover_source import pin_source, record_honoured_pin
from harness.pipeline.translation.discovery.log import (
    divides_its_member_by_itself,
    group_named,
    holds_closed,
    party_readers,
    ranked_sides,
    summed_by_every_reader,
)
from harness.plan.model.plan import (
    Plan,
    authored,
    plan_revision,
    split_of,
    with_authored_requirements,
)
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    Entity,
    RankRequirement,
)
from harness.plan.search.answer import role_column
from harness.plan.search.groups import mapping, strings
from harness.plan.state.held_plan import save_plan
from harness.plan.state.slot import SessionState
from harness.plan.terms.parties import flow_side, party_role
from harness.plan.terms.records import Reduction
from harness.plan.terms.workflow import SelectedSource

logger = logging.getLogger(__name__)


class NamedGroup(NamedTuple):
    """A group named on a requirement in place of one `across` word. `entity` is `None` where the
    pin has the word's side at its total over every member, which names no party.
    """

    requirement_id: str
    entity: Entity | None
    across: str


async def name_pinned_groups(
    state: SessionState, *, surface: ToolSurface
) -> tuple[NamedGroup, ...]:
    """Name, on the draft, the group a pin limits a requirement's `across` side to, in place of that
    word. The pin stays.

    A source a search could find in the pin's place either drops the group or has the same one, so
    no search is spent. A requirement is rewritten only when every reader sums the side away or
    ranks over it, which then reads the group's members, and only when the plan still validates.

    A side limited to named members alone is left, since widening it changes the scope, which the
    planner decides. So is a total whose group is the numerator's, which it would divide by itself,
    and a whole, which covers what its part covers. Returns each group named.
    """
    plan = current_draft(state)
    if isinstance(plan, dict):
        return ()
    whole_history = split_of(plan).whole_history
    written = authored(plan)
    named: list[NamedGroup] = []
    honoured: list[tuple[DatasetRequirement, SelectedSource]] = []
    for requirement in written.evidence_requirements:
        if (
            not isinstance(requirement, DatasetRequirement)
            or requirement.source_spec_id is None
            or requirement.whole_of is not None
        ):
            continue
        found = await _groups_named(
            state,
            plan=written,
            revision=plan_revision(plan),
            requirement=requirement,
            first_year=whole_history.get(requirement.id),
            surface=surface,
        )
        if found is None:
            continue
        groups, source = found
        try:
            plan, written, rewritten = _with_groups_named(plan, written, requirement, groups)
        except ValueError as exc:
            logger.info(
                "left %r with across %r: naming %r in its place does not validate: %s",
                requirement.id,
                [group.across for group in groups],
                [group.entity.name if group.entity else "its total" for group in groups],
                exc,
            )
            continue
        named.extend(groups)
        if source is not None:
            honoured.append((rewritten, source))
    if not named:
        return ()
    save_plan(state, plan)
    for requirement, source in honoured:
        await record_honoured_pin(state, plan=plan, requirement=requirement, source=source)
    return tuple(named)


def _with_groups_named(
    plan: Plan, written: Plan, requirement: DatasetRequirement, groups: Sequence[NamedGroup]
) -> tuple[Plan, Plan, DatasetRequirement]:
    """`plan`, and `written` as the model wrote it, with `requirement` naming each group's entity in
    place of its `across` word, and that requirement.

    Raises:
        ValueError: If the rewritten requirement or plan does not validate.
    """
    dropped = {group.across for group in groups}
    named = [group.entity for group in groups if group.entity is not None]
    rewritten = DatasetRequirement.model_validate(
        {
            **requirement.model_dump(),
            "entities": [*requirement.entities, *named],
            "across": [word for word in requirement.across if word not in dropped],
        }
    )
    requirements = [
        rewritten if item.id == requirement.id else item for item in written.evidence_requirements
    ]
    rebuilt = with_authored_requirements(plan, requirements)
    return rebuilt, authored(rebuilt), rewritten


async def _groups_named(
    state: SessionState,
    *,
    plan: Plan,
    revision: str,
    requirement: DatasetRequirement,
    first_year: int | None,
    surface: ToolSurface,
) -> tuple[tuple[NamedGroup, ...], SelectedSource | None] | None:
    """The group `requirement`'s pin limits each `across` side to, and the pin's source when it is
    honoured. `None` when there is nothing to name or a reader forbids it.

    Where every reader ranks over the side, the group is named for its members, so "the largest DAC
    donors" ranks the DAC members and no other provider. A side the pin has at its total drops its
    word with no entity, where every reader sums the side away.
    """
    summed = summed_by_every_reader(plan, requirement.id)
    ranked = frozenset() if summed else ranked_sides(plan, requirement.id)
    roles: list[tuple[str, str, bool, bool]] = []
    for word in requirement.across:
        role = party_role(word)
        named = summed or flow_side(word) in ranked
        totalled = _sums_side_away(plan, requirement.id, word)
        if role is not None and (named or totalled):
            roles.append((word, role, named, totalled))
    if not roles:
        return None
    read = await pin_source(
        state,
        plan=plan,
        revision=revision,
        requirement=requirement,
        first_year=first_year,
        surface=surface,
    )
    if read is None or isinstance(read, dict):
        return None
    source, honoured = read
    if not holds_closed(requirement, source) or divides_its_member_by_itself(
        plan, requirement, source
    ):
        return None
    groups: list[NamedGroup] = []
    for word, role, named, totalled in roles:
        if named and (entity := group_named(source, word, role, members=not summed)) is not None:
            groups.append(NamedGroup(requirement.id, entity, word))
        elif totalled and _totals_side(source, word):
            groups.append(NamedGroup(requirement.id, None, word))
    if not groups:
        return None
    return tuple(groups), source if honoured else None


def _sums_side_away(plan: Plan, requirement_id: str, word: str) -> bool:
    """Whether every reader sums away the side the `across` word `word` names, so it computes the
    same figure from every member as from their total.

    An aggregate with reduction `sum` sums an open side whatever it groups by, and a rank with
    reduction `sum` sums the side it does not rank over. False when nothing reads `requirement_id`,
    whose rows keep every member apart.
    """
    side = flow_side(word)
    readers = [reader for reader, _ in party_readers(plan, requirement_id)]
    return (
        side is not None
        and bool(readers)
        and all(
            isinstance(reader, AggregateRequirement | RankRequirement)
            and reader.reduction is Reduction.SUM
            and (
                isinstance(reader, AggregateRequirement)
                or (reader.axis is not None and flow_side(reader.axis) != side)
            )
            for reader in readers
        )
    )


def _totals_side(source: SelectedSource, word: str) -> bool:
    """Whether `source`, a `/v2` dataset, has the side the `across` word `word` names at its total
    over every member.

    A definition that names a role in neither `roles` nor `open_roles` reads as the total over that
    role. The source must be a flow, with a party or an open axis on the other side.
    """
    side = flow_side(word)
    definition = source.identity
    if side is None or definition is None or not is_version_2(definition):
        return False
    columns = (
        *(entity.role for entity in source.entities),
        *(axis.column for axis in source.open_entity_axes or ()),
        *(
            role_column(role)
            for role in (*mapping(definition.get("roles")), *strings(definition.get("open_roles")))
        ),
    )
    stated = {flow_side(column) for column in columns}
    return side not in stated and bool(stated - {None})
