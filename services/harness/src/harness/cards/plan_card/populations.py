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
    """The whole the shares each step of the compiled `plan` gives divide by, in words, by step id.

    A share_of step's whole is `_divided_whole`'s. A step whose values are
    still its input's shares keeps their whole (`_keeps_shares`). A step of
    anything else, or of shares whose whole cannot be named, has no entry.
    Empty before compile.
    """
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


# The longest clause saying who is left out that a card's title states. It holds one long
# name, as "without International Development Association" is.
_LEFT_OUT_CHARS = 48


def left_out_clauses(plan: Plan) -> dict[str, str]:
    """Who the values of each step of the compiled `plan` leave out, as a card's title says
    it, by step id (`harness.cards.plan_card.steps.left_out_clause`); no entry for a step
    leaving nobody out. A clause longer than `_LEFT_OUT_CHARS` names the first members that
    fit and counts the rest, and one too long with every member counted, as of a step whose
    two sides both leave some out, is `SOME_LEFT_OUT`. Empty before compile."""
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
    """Whether `requirement`'s values are its input's shares, or their
    average, highest or lowest, so they stay shares of the same whole: a
    filter, or a rank or an aggregate reducing by no total, whose output
    holds a ratio (`ValueKind.RATIO`). A total of shares is no share of it,
    and a rank kept per period with no `limit` writes positions."""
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

    The whole is the population the denominator's selected sources hold on
    each role column (`_populations`): "from official donors (DAC)" for a
    source binding that group's total, "from every donor" for one leaving
    the donors open. A denominator narrowed to fewer members than its
    sources hold has no whole. A column where the numerator holds the same
    population (`_Population.same`) is left out, since a share of health ODA
    from every donor, read from the same dataset, divides by the same donors.
    A side narrowed to one entity of its frame (`RequirementSide.entity`)
    holds that entity on its column (`_narrowed_entity`) and what its
    sources hold on every other; a side narrowed to an entity its sources do
    not resolve to one ref has no population to compare, so the denominator
    then names no whole and the numerator shows nothing to differ. A share
    of one side by itself (`pools_its_own_axis`) divides by every population
    its denominator holds. A keyed share's `axis` column follows its
    `denominator_scope`: `per_axis` divides each member by its own total, so
    that column is no part of the whole; `pooled` divides by the total
    across the column's members, which is part of it whatever the numerator
    holds there.

    Off the axis, a column of named entities (`_Population.named`) is part
    of the whole only where the numerator is known to hold other entities
    there: the United States' share of the United Kingdom's and the United
    States' ODA divides "from United Kingdom and United States". A
    numerator narrowed by a step (`_reads_whole`) shows nothing to differ.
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
    """What one side of a share divides or is divided by: the populations its
    input holds (`_populations`), with the one entity it narrows its frame
    to on that entity's column (`_narrowed_entity`); `None` when either is
    unknown."""
    populations = _populations(plan.requirement(side.input_id), plan)
    if populations is None or side.entity is None:
        return populations
    narrowed = _narrowed_entity(side, plan)
    return None if narrowed is None else populations | narrowed


def _narrowed_entity(side: RequirementSide, plan: Plan) -> dict[str, _Population] | None:
    """The one entity `side` narrows its frame to (`RequirementSide.entity`),
    as a population on the role column its input's source resolves it on
    (`resolve_name`), under the role the input's requirement states for the
    name (`side_entities`); `None` when no source resolves it to one entity."""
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
    """The party a source's role column holds: a side of a flow, or the place."""
    return flow_side(column) or "place"


def _preposition(column: str) -> str:
    """The preposition a population on role column `column` takes: "from" on the
    giving side of a flow, "to" on the receiving side, "in" for the place."""
    side = flow_side(column)
    if side is None:
        return "in"
    return "from" if side == "giving" else "to"


class _Population(typing.NamedTuple):
    """A population a source holds on one role column: its words, and what identifies it.

    `identity` is the named set's graph ref (its published total's, or its
    label for a set the graph holds no node for); an open axis's column,
    the source's count of its members and the source's dataset over any
    window (`harness.plan.state.plan_slots.dataset_of`), since the source records no members
    and two sources holding as many are known to hold the same ones only
    when they are one dataset; or the sorted refs of the named entities a
    column holds (`named`). `None` for an axis the source did not count or a
    source stating no identity, which nothing shows equal to another.
    """

    phrase: str
    identity: tuple[str, ...] | None
    named: bool = False

    def same(self, other: _Population) -> bool:
        """Whether `other` is known to be this population."""
        return self.identity is not None and self.identity == other.identity


def _populations(requirement: EvidenceRequirement, plan: Plan) -> dict[str, _Population] | None:
    """The population `requirement`'s selected sources hold on each role column,
    or `None` when a step between narrows them (`_reads_whole`).

    A named set a source binds (`SelectedSource.groups`) is named by its
    label, unless `requirement` names another party beside it there
    (`_set_beside_others`), and an axis a source leaves open for an `across` word reads as
    `entities_phrase` writes it, uncounted: the whole sits in a card title that
    names a period, which an all-years count would read as. A column holding
    only entities the requirement names holds them by the refs its source
    resolves them to (`_named_entities`), `named`.
    """
    datasets = _reads_whole(requirement, plan)
    if datasets is None:
        return None
    populations: dict[str, _Population] = {}
    for stated in datasets:
        # A whole covers its part's parties (`harness.plan.model.plan.covered`).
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
    """The population of a role column on which `dataset` names a set of `source` and
    another party ("Africa and India"), by every name; `None` for a column holding one
    name."""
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
    """The entities `dataset` names on each role column, by the refs `source`
    resolves them to (`resolve_name`), as `entities_phrase` names them.

    A name a set of the source's answers (`resolve_group`) is the set's
    population, which `_populations` reads from the set. Empty when one name
    resolves to nothing, since the columns are then unknown.
    """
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
    """The dataset requirements `requirement` reads every member of, or `None`
    when a step on the way keeps fewer members than they hold.

    A total and a rank keeping every member pass their input's members on,
    as does a filter keeping some years only. A filter on any other field,
    a rank keeping its top members (`limit`), a sum leaving members out
    (`AggregateRequirement.without`), an aggregate or a rank
    reducing by anything but a total (`Reduction.SUM`), whose values are no
    total of the members, and any other step narrow them or read them in a
    way no population names.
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
