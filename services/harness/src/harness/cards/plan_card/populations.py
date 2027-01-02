"""The wholes a share step divides by and the populations each side of a step reads."""

from __future__ import annotations

import json
import typing
from collections.abc import Mapping

from harness.cards.plan_card.steps import SOME_LEFT_OUT, left_out_clause, selected_source
from harness.pipeline.evidence.entities import (
    open_axes_for,
    own_parties,
    parties_on,
    resolve_group,
    resolve_name,
)
from harness.plan.model.keys import keyed_axes
from harness.plan.model.phrasing import datasets_of, entities_phrase
from harness.plan.model.plan import Plan, covered, frame_shapes
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    side_entities,
)
from harness.plan.shapes.rules import FrameShape, ValueKind
from harness.plan.state.plan_slots import dataset_of
from harness.plan.terms.parties import flow_side, role_party
from harness.plan.terms.records import (
    DenominatorScope,
    PeriodIn,
    PeriodThreshold,
    Reduction,
)
from harness.plan.terms.workflow import SelectedSource


def share_wholes(plan: Plan) -> dict[str, str]:
    """By step id, in words. A whole with no name is left out."""
    if plan.translation is None or plan.workflow is None:
        return {}
    shapes = frame_shapes(plan)
    operations = {operation.id: operation for operation in plan.translation.operations}
    wholes: dict[str, str] = {}
    for step in plan.workflow.steps:
        requirement = plan.requirement(operations[step.operation_id].requirement_id)
        while _keeps_shares(requirement, shapes):
            requirement = plan.requirement(requirement.input_id)
        if isinstance(requirement, ShareOfRequirement) and (
            whole := _divided_whole(requirement, plan)
        ):
            wholes[step.id] = whole
    return wholes


# The longest clause saying who is left out in a card's title. It fits one long name, as "without
# International Development Association" is.
_LEFT_OUT_CHARS = 48


def left_out_clauses(plan: Plan) -> dict[str, str]:
    """Who the values of each step leave out, as a card's title says it, by step id. A clause too
    long names the first members that fit and counts the rest, and one still too long is
    `SOME_LEFT_OUT`.
    """
    if plan.translation is None or plan.workflow is None:
        return {}
    operations = {operation.id: operation for operation in plan.translation.operations}
    most = max(
        (
            len(requirement.without)
            for requirement in plan.evidence_requirements
            if isinstance(requirement, AggregateRequirement)
        ),
        default=0,
    )
    clauses: dict[str, str] = {}
    for step in plan.workflow.steps:
        requirement = plan.requirement(operations[step.operation_id].requirement_id)
        for stated in range(most, -1, -1):
            clause = left_out_clause(requirement, plan, stated=stated)
            if clause is None:
                break
            if len(clause) <= _LEFT_OUT_CHARS:
                clauses[step.id] = clause
                break
        else:
            clauses[step.id] = SOME_LEFT_OUT
    return clauses


def _keeps_shares(
    requirement: EvidenceRequirement, shapes: Mapping[str, FrameShape]
) -> typing.TypeGuard[FilterRequirement | RankRequirement | AggregateRequirement]:
    """Whether the values are still shares of the input's whole. A total of shares is no share of
    it, and a rank kept per period with no `limit` writes positions.
    """
    if isinstance(requirement, FilterRequirement):
        return True
    if isinstance(requirement, RankRequirement | AggregateRequirement):
        return (
            requirement.reduction is not Reduction.SUM
            and shapes[requirement.id].value is ValueKind.RATIO
        )
    return False


def _divided_whole(requirement: ShareOfRequirement, plan: Plan) -> str | None:
    """The whole `requirement` divides by, in words, or `None` when it cannot be named.

    It is the population the denominator's sources have on each role column. A column where the
    numerator has the same population is left out. A denominator narrowed to fewer members than its
    sources have has no whole.

    A `per_axis` share divides each member by its total, so the axis is no part of the whole. A
    `pooled` one divides across the axis, which is part of it whatever the numerator has there.
    Named entities off the axis count only where the numerator is known to have others.
    """
    denominator = _side_populations(requirement.denominator, plan)
    if denominator is None:
        return None
    numerator = (
        {}
        if requirement.pools_its_own_axis
        else _side_populations(requirement.numerator, plan) or {}
    )
    axes = {role_party(axis) for keys in keyed_axes(requirement) for axis in keys}
    clauses: list[str] = []
    for column, population in denominator.items():
        on_axis = _column_party(column) in axes
        if on_axis and requirement.denominator_scope is DenominatorScope.PER_AXIS:
            continue
        held = numerator.get(column)
        if population.named and not on_axis:
            shown = held is not None and not held.same(population)
        else:
            shown = on_axis or held is None or not held.same(population)
        if shown:
            clauses.append(f"{_preposition(column)} {population.phrase}")
    return " and ".join(clauses) or None


def _side_populations(side: RequirementSide, plan: Plan) -> dict[str, _Population] | None:
    populations = _populations(plan.requirement(side.input_id), plan)
    if populations is None or side.entity is None:
        return populations
    narrowed = _narrowed_entity(side, plan)
    return None if narrowed is None else populations | narrowed


def _narrowed_entity(side: RequirementSide, plan: Plan) -> dict[str, _Population] | None:
    """The one entity `side` narrows its frame to, `None` when no source resolves it to one."""
    requirements = {requirement.id: requirement for requirement in plan.evidence_requirements}
    named = side_entities(requirements, side)
    found = {
        (resolved.role, resolved.ref)
        for dataset in datasets_of(plan.requirement(side.input_id), plan)
        if (source := selected_source(dataset.id, plan)) is not None
        for entity in named
        if (resolved := resolve_name(entity, source)) is not None
    }
    if len(found) != 1:
        return None
    ((column, ref),) = found
    return {column: _Population(named[0].name, ("named", ref), named=True)}


def _column_party(column: str) -> str:
    return flow_side(column) or "place"


def _preposition(column: str) -> str:
    side = flow_side(column)
    if side is None:
        return "in"
    return "from" if side == "giving" else "to"


class _Population(typing.NamedTuple):
    """A population a source has on one role column: its words, and what identifies it.

    For an open axis `identity` includes the source's dataset, since the source records no members
    and two sources with as many are known to have the same ones only when they are one dataset.
    `None` is equal to nothing.
    """

    phrase: str
    identity: tuple[str, ...] | None
    named: bool = False

    def same(self, other: _Population) -> bool:
        """Whether `other` is known to be this population."""
        return self.identity is not None and self.identity == other.identity


def _populations(requirement: EvidenceRequirement, plan: Plan) -> dict[str, _Population] | None:
    """`None` when a step between narrows them. An open axis is worded uncounted: the whole sits in
    a card title that names a period, and an all-years count would read as that period's.
    """
    datasets = _reads_whole(requirement, plan)
    if datasets is None:
        return None
    populations: dict[str, _Population] = {}
    for stated in datasets:
        # A whole covers its part's parties.
        dataset = covered(stated, plan)
        source = selected_source(dataset.id, plan)
        if source is None:
            continue
        for column in dict.fromkeys(group.role for group in source.groups):
            if (mixed := _set_beside_others(dataset, source, column)) is not None:
                populations.setdefault(column, mixed)
        for group in source.groups:
            identity = group.ref or group.total or group.label
            populations.setdefault(group.role, _Population(group.label, ("group", identity)))
        axes = open_axes_for(dataset.across, source.open_entity_axes) if dataset.across else ()
        if not isinstance(axes, str):
            for word, axis in zip(dataset.across, axes, strict=True):
                phrase = entities_phrase((), across=(word,))
                identity = (
                    None
                    if axis.member_count is None or source.identity is None
                    else (
                        axis.column,
                        str(axis.member_count),
                        json.dumps(dataset_of(source.identity), sort_keys=True),
                    )
                )
                populations.setdefault(axis.column, _Population(phrase, identity))
        for column, population in _named_entities(dataset, source).items():
            populations.setdefault(column, population)
    return populations


def _set_beside_others(
    dataset: DatasetRequirement, source: SelectedSource, column: str
) -> _Population | None:
    names = [
        entity
        for entity in dataset.entities
        if any(one.role == column for one in own_parties(entity, source))
    ]
    if len(names) < 2:
        return None
    refs = sorted({one.ref for one in parties_on(source, column)})
    return _Population(entities_phrase(names), ("named", *refs), named=True)


def _named_entities(dataset: DatasetRequirement, source: SelectedSource) -> dict[str, _Population]:
    """Empty when one name resolves to nothing, since the columns are then unknown."""
    named: dict[str, list[tuple[Entity, str]]] = {}
    for entity in dataset.entities:
        if resolve_group(entity, source) is not None:
            continue
        resolved = resolve_name(entity, source)
        if resolved is None:
            return {}
        named.setdefault(resolved.role, []).append((entity, resolved.ref))
    return {
        column: _Population(
            entities_phrase([entity for entity, _ in entities]),
            ("named", *sorted({ref for _, ref in entities})),
            named=True,
        )
        for column, entities in named.items()
    }


def _reads_whole(
    requirement: EvidenceRequirement, plan: Plan
) -> tuple[DatasetRequirement, ...] | None:
    """The dataset requirements `requirement` reads every member of, or `None` when a step on the
    way keeps fewer, or reduces by anything but a total.
    """
    if isinstance(requirement, DatasetRequirement):
        return (requirement,)
    if isinstance(requirement, FilterRequirement):
        if not all(
            isinstance(predicate, PeriodThreshold | PeriodIn)
            for predicate in requirement.predicates
        ):
            return None
    elif isinstance(requirement, RankRequirement | AggregateRequirement):
        narrowed = (
            requirement.limit is not None
            if isinstance(requirement, RankRequirement)
            else bool(requirement.without)
        )
        if narrowed or requirement.reduction not in (None, Reduction.SUM):
            return None
    else:
        return None
    return _reads_whole(plan.requirement(requirement.input_id), plan)
