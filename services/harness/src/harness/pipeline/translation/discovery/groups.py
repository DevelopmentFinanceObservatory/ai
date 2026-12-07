"""Naming the groups a pinned source holds across a requirement."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import NamedTuple

from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.describe import current_draft
from harness.pipeline.translation.discovery.discover_source import pin_source, record_honoured_pin
from harness.pipeline.translation.discovery.log import (
    divides_its_member_by_itself,
    group_named,
    holds_closed,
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
from harness.plan.model.requirements import DatasetRequirement, Entity
from harness.plan.state.held_plan import save_plan
from harness.plan.state.plan_slots import SessionState
from harness.plan.terms.parties import flow_side, party_role
from harness.plan.terms.workflow import SelectedSource

logger = logging.getLogger(__name__)


class NamedGroup(NamedTuple):
    """A group `name_pinned_groups` named on a requirement in place of one `across` word."""

    requirement_id: str
    entity: Entity
    across: str


async def name_pinned_groups(
    state: SessionState, *, surface: ToolSurface
) -> tuple[NamedGroup, ...]:
    """Name the group a pin holds a requirement's `across` side to, in place of that `across` word, on the draft.

    A dataset requirement whose `across` asks for every member of a side of
    a flow (`requirement_open_roles`), and whose pinned source holds that side closed
    to one group (`harness.pipeline.translation.referral.closing_group`), names the group in
    `entities` under the side's `PARTY_ROLES` word and drops the word from
    `across`. The pin stays. A source a search could find in the pin's place either leaves
    the side open, dropping the group, or holds it to the same group
    (`harness.pipeline.translation.referral.dropped_scope`), so no search is spent to learn
    that. A named group is read as the pinned source binds it, as its
    members or as its published total (`harness.pipeline.evidence.entities.named_members`),
    and every reader sums the side away, so either reading gives the
    group's figure. Where every reader ranks over the side instead, the
    group is named for its members, so the rank orders the members the pin
    held. A side held to named
    members alone is left as it is: widening it changes the scope, which the
    planner decides (`DiscoveryLog.scope_kept`). So is the total a share or
    quotient divides by when the group is the numerator's own
    (`divides_its_member_by_itself`): "G7's share of ODA to Kenya" named G7
    on its total would divide G7 by itself, so the pin is set aside and the
    total stays the whole.

    A whole (`DatasetRequirement.whole_of`) is left as it is: it covers what
    its part covers, and its pin is the compile of it (`_settled_whole`).

    The requirements read are those the model wrote (`authored`), so a
    dataset read beside a copy of its whole history
    (`Plan.rolling_copies`) is judged with the readers of both, and the
    copies name the group as the split of the rewritten plan rebuilds them
    (`harness.plan.model.plan.with_authored_requirements`), each keeping its own pin.

    The side turns from open to named, so a requirement is rewritten only
    when every requirement reading it sums that side away
    (`summed_by_every_reader`) or ranks over it (`ranked_sides`), which
    then reads the group's members, and only when the plan still validates
    with it rewritten: a decision the requirement cites may fix its `across` or
    `entities`. A requirement left as it is, with the reason logged, takes
    discovery's set-aside path, and its referral withholds the sources that
    drop the pin's scope only when every reader sums the side away or ranks
    the members of a group the pin holds it to (`DiscoveryLog.scope_kept`).

    The draft is saved in place, at its version, so the plan the user
    approves names the group. A pin whose source is honoured is recorded
    for the rewritten requirement (`record_honoured_pin`), so discovery
    reads nothing again. A copy pins its own dataset, over its whole
    history, which the origin's source does not describe, so discovery
    reads the copy's pin as it reads any other. Returns each group named,
    in the plan's order; empty when there is no draft or nothing to name.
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
                [group.entity.name for group in groups],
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
    """`plan`, and `written` as the model wrote it, with `requirement` naming each group's entity in place of its `across` word, and that requirement.

    `written` is `authored(plan)`, and the rewritten `plan` the split of the
    rewritten `written` (`harness.plan.model.plan.with_authored_requirements`).

    Raises:
        ValueError: If the rewritten requirement or plan does not validate.
    """
    dropped = {group.across for group in groups}
    rewritten = DatasetRequirement.model_validate(
        {
            **requirement.model_dump(),
            "entities": [*requirement.entities, *(group.entity for group in groups)],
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
    """The group `requirement`'s pin holds each `across` side to, and the pin's source when it is honoured.

    `plan` is the plan as the model wrote it, and `revision` and `first_year`
    as `pin_source` takes them.

    One group per `across` word whose side the pin's source holds to one
    group (`group_named`). A plan whose every reader ranks the requirement
    over that side (`ranked_sides`) names the group's members
    (`Entity.members`), so "the largest DAC donors" pinned to the DAC
    members ranks those members and no other provider. `None` when a
    requirement reading it keeps the sides apart otherwise (neither
    `summed_by_every_reader` nor `ranked_sides`), when a
    share or quotient divides by it and the pin's source binds the side to
    the numerator's own members alone (`divides_its_member_by_itself`), as
    in "G7's share of ODA to Kenya" with the total pinned to G7, or when
    the pin's source cannot be read, leaves every side `across` asks for
    open, or holds none of them to one group.
    """
    summed = summed_by_every_reader(plan, requirement.id)
    ranked = frozenset() if summed else ranked_sides(plan, requirement.id)
    roles = [
        (word, role)
        for word in requirement.across
        if (role := party_role(word)) and (summed or flow_side(word) in ranked)
    ]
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
    groups = tuple(
        NamedGroup(requirement.id, entity, word)
        for word, role in roles
        if (entity := group_named(source, word, role, members=not summed)) is not None
    )
    if not groups:
        return None
    return groups, source if honoured else None
