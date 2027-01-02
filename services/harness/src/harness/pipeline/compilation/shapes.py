"""Compiled frame shapes: the shape algebra of `harness.plan.shapes` driven from operations and
resolved sources, as `harness.plan.model.plan` drives it from a plan's requirements.

It adds `ResolvedRole`, the literal source column behind each role, which the compiler writes into a
tool call. An operation reading a `compare` or a `join` gets neither a shape nor a reason, since
`INPUT_IS_TERMINAL` reports it.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace

from common.apis.identity_view import identity_window
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE

from harness.pipeline.evidence.entities import (
    binds_unnamed,
    named_by_column,
    named_members,
    open_axes_for,
    opens_place_axis,
)
from harness.plan.model.plan import keeps_one_level, retrieved_period, states_period_threshold
from harness.plan.model.requirements import DatasetRequirement, Entity, EvidenceRequirement
from harness.plan.model.text import anchored_over
from harness.plan.search.breakdowns import breakdown_column
from harness.plan.search.families import (
    cuts_party_totals,
    stat_var_count,
)
from harness.plan.shapes.roles import (
    SEVERAL,
    anchor_misses,
    growth_endpoint_leaves,
    level_filter,
    place_role,
    year_filter,
    years_run_out,
)
from harness.plan.shapes.roles import aggregated as _aggregated
from harness.plan.shapes.roles import compared as _compared
from harness.plan.shapes.roles import filtered as _filtered
from harness.plan.shapes.roles import grown as _grown
from harness.plan.shapes.roles import joined as _joined
from harness.plan.shapes.roles import quotiented as _quotiented
from harness.plan.shapes.roles import ranked as _ranked
from harness.plan.shapes.roles import retrieved as _retrieved
from harness.plan.shapes.roles import shared as _shared
from harness.plan.shapes.roles import summed_sides as _summed_sides
from harness.plan.shapes.rules import (
    FrameShape,
    MeasureCount,
    RoleDimension,
    ShapeRefusal,
    ShapeVerb,
    named_rule,
)
from harness.plan.shapes.rules import rejects as _rejects
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    FilterOperation,
    GrowthOperation,
    JoinOperation,
    Operation,
    QuotientOfOperation,
    RankOperation,
    RetrieveOperation,
    ShareOfOperation,
    SumOfOperation,
)
from harness.plan.terms.records import (
    EntityIn,
    GroupBy,
    Identifier,
    MemberIn,
    Period,
    PeriodThreshold,
    Predicate,
    StatVarReading,
)
from harness.plan.terms.workflow import SelectedSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ResolvedRole:
    """One `RoleDimension` of a compiled shape with the literal column behind it. The flags mirror
    the dimension's.

    `surplus` is whether the source binds a party here that the requirement does not name on this
    column. It is computed once at the retrieval and carried forward unchanged, since the column
    stays wider wherever the frame travels until a filter narrows it.
    """

    column: str
    role: str | None
    requirement_id: Identifier
    spec_id: str
    narrowed: bool
    surplus: bool
    breakdown: bool = False
    open: bool = False
    place: bool = False
    mixed_levels: bool = False
    levelled: bool = False
    level_filterable: bool = False


@dataclass(frozen=True, slots=True)
class ResolvedShape:
    """`columns[i]` is the column of `shape.roles[i]`."""

    shape: FrameShape
    columns: tuple[ResolvedRole, ...]


def log_shape_refused(operation: Operation, rule: str | None) -> None:
    """The reason and the step's id can quote the question, so neither is logged."""
    logger.warning("translation: input shape refused step=%s rule=%s", operation.kind.value, rule)


def _rule_of(reason: str) -> str | None:
    return reason.rule if isinstance(reason, ShapeRefusal) else None


def shapes_for(
    operations: Mapping[str, Operation],
    *,
    requirements: Mapping[str, EvidenceRequirement],
    sources: Mapping[str, SelectedSource],
    order: Sequence[str],
    whole_history: Mapping[str, int],
    kept_open: Mapping[str, Collection[str]] | None = None,
) -> tuple[dict[str, ResolvedShape], list[str]]:
    """Walk `operations` in `order`, where every input precedes its reader, and return the shape of
    each that has one and one `"<operation_id>: <reason>"` per operation that cannot be shaped.

    An operation whose input has no shape is in neither, since another compile issue explains that
    already. `sources` is by operation id. `whole_history` is the first year on record of each
    requirement read from its dataset's first year, and `kept_open` the parties each aggregate
    summing a whole's open side keeps open, both by requirement id.
    """
    retrieve_by_requirement = {
        operation.requirement_id: operation.id
        for operation in operations.values()
        if isinstance(operation, RetrieveOperation)
    }
    reads = {
        op_id: [input_id for input_id in operation_inputs(operation) if input_id in operations]
        for op_id, operation in operations.items()
    }
    requirement_of = {
        op_id: operation.requirement_id
        for op_id, operation in operations.items()
        if isinstance(operation, RetrieveOperation)
    }
    over = {
        op_id: frozenset(requirement_of[root] for root in roots)
        for op_id, roots in anchored_over(
            reads,
            rolling=[op_id for op_id, operation in operations.items() if rolls(operation)],
            retrievals=requirement_of,
        ).items()
    }
    shapes: dict[str, ResolvedShape] = {}
    issues: list[str] = []
    rolled: dict[str, frozenset[str]] = {}
    summed_cut: dict[str, frozenset[str]] = {}
    for op_id in order:
        operation = operations.get(op_id)
        if operation is None:
            continue
        built = _resolve(
            operation,
            operations,
            shapes,
            requirements,
            sources,
            retrieve_by_requirement,
            whole_history,
            kept_open or {},
        )
        if built is None:
            continue
        if isinstance(built, str):
            log_shape_refused(operation, _rule_of(built))
            issues.append(f"{op_id}: {built}")
            continue
        rolled[op_id] = frozenset().union(
            *(rolled[input_id] for input_id in operation_inputs(operation)),
            built.shape.roots if rolls(operation) else (),
        )
        summed_cut[op_id] = frozenset().union(
            *(summed_cut[input_id] for input_id in operation_inputs(operation)),
            _summed_cut_reads(operation, shapes, operations, sources),
        )
        sides = [shapes[input_id].shape for input_id in operation_inputs(operation)]
        reason = (
            (anchor_misses(sides, over[op_id]) if len(sides) > 1 else None)
            or _years_run_out(operation, built.shape, sides, requirements, rolled=rolled[op_id])
            or _rolls_over_a_cut_sum(
                operation,
                summed_cut[op_id],
                uncounted=frozenset(
                    requirement_id
                    for requirement_id in summed_cut[op_id]
                    if shapes[retrieve_by_requirement[requirement_id]].shape.measures == SEVERAL
                ),
                fixed_end=any(
                    retrieved_with_a_fixed_end(
                        requirement, sources.get(retrieve_by_requirement[requirement_id])
                    )
                    for requirement_id in summed_cut[op_id]
                    if isinstance(
                        requirement := requirements.get(requirement_id), DatasetRequirement
                    )
                ),
            )
        )
        if reason is not None:
            log_shape_refused(operation, _rule_of(reason))
            issues.append(f"{op_id}: {reason}")
            continue
        shapes[op_id] = built
    return shapes, issues


def retrieved_with_a_fixed_end(
    requirement: DatasetRequirement, source: SelectedSource | None
) -> bool:
    """Whether `requirement` is retrieved over fixed years, so it never has a later one. Its
    source's `requested_window` may state an end year where the period does not, as Search may
    answer "since 2015" with one.
    """
    window = identity_window((source.identity if source is not None else None) or {})
    closed = isinstance(window, dict) and window.get("end_year") is not None
    return closed or not requirement.period_end_open


def _summed_cut_reads(
    operation: Operation,
    shapes: Mapping[str, ResolvedShape],
    operations: Mapping[str, Operation],
    sources: Mapping[str, SelectedSource],
) -> frozenset[str]:
    """The requirements of the retrievals `operation` reads summed on read whose source cuts party
    totals.

    The sum and the cut make a dataset version that derives from none dfo-apis names, since the cut
    can drop periods.
    """
    if isinstance(operation, FilterOperation):
        return frozenset()
    found: set[str] = set()
    for input_id in operation_inputs(operation):
        read = operations.get(input_id)
        shape = shapes[input_id].shape
        if (
            isinstance(read, RetrieveOperation)
            and shape.summed_on_read
            and (
                shape.measures == SEVERAL
                or (isinstance(shape.measures, int) and shape.measures > 1)
            )
            and cuts_party_totals(sources[input_id])
        ):
            found.add(read.requirement_id)
    return frozenset(found)


@named_rule
def _rolls_over_a_cut_sum(
    operation: Operation,
    summed_cut: frozenset[str],
    *,
    uncounted: frozenset[str],
    fixed_end: bool,
) -> str | None:
    """Why a rolling `operation` refuses when a step under it reads a retrieval without party totals
    summed on read, or `None`.

    analysis-mcp checks every root a call read against the versions the newest year was resolved
    over, and that sum is a version no resolution names, so the call would fail at run time. Reading
    it summed at retrieval, or fixed years, is the way round. A filter between them is not.

    The families in `uncounted` are refused too, since the compiler cannot tell whether they have
    more than one `StatVar`. One retrieved with a fixed end is refused for that alone.
    """
    if not summed_cut or not rolls(operation) or fixed_end:
        return None
    named = ", ".join(repr(requirement_id) for requirement_id in sorted(summed_cut))
    reads = (
        "may read that family summed, since Search could not count its StatVars, and a sum is"
        if summed_cut <= uncounted
        else "reads that family of StatVars summed,"
    )
    return (
        f"this step follows the newest year, found over {named} as retrieved, but a step "
        f"{reads} a version the newest year is not found over; read {named} summed "
        "(stat_vars='sum'), which changes what that retrieval and any filter reading it "
        "show, from each StatVar to their total, and the figures of no other step, since "
        "every other step reads the family summed already; a filter before this step "
        "leaves several StatVars, which this step refuses; or drop this step's `rolling` "
        "and state its years"
    )


@named_rule
def _years_run_out(
    operation: Operation,
    shape: FrameShape,
    inputs: Sequence[FrameShape],
    requirements: Mapping[str, EvidenceRequirement],
    *,
    rolled: frozenset[str],
) -> str | None:
    """Why newer data leaves the years of `shape` empty, unless a rolling step reads a closed
    dataset under it, which `ROLLING_NEEDS_OPEN_PERIOD` reports.

    `rolled` is every dataset requirement a rolling operation in `shape`'s lineage reads. A closed
    dataset no rolling step reads is read as any fixed last year is.
    """
    closed = any(
        isinstance(requirement := requirements.get(root), DatasetRequirement)
        and not requirement.period_end_open
        for root in rolled
    )
    if closed:
        return None
    if isinstance(operation, GrowthOperation):
        (input_shape,) = inputs
        window = Period(start=operation.window_start, end=operation.window_end)
        leaves = growth_endpoint_leaves(input_shape, window, operation.rolling)
        if leaves is not None:
            return leaves
    return years_run_out(shape)


def rolls(operation: Operation) -> bool:
    if isinstance(operation, GrowthOperation | RankOperation):
        return operation.rolling is not None
    if isinstance(operation, FilterOperation):
        return any(
            isinstance(predicate, PeriodThreshold) and predicate.rolling is not None
            for predicate in operation.predicates
        )
    return False


def operation_inputs(operation: Operation) -> tuple[str, ...]:
    if isinstance(operation, RetrieveOperation):
        return ()
    if isinstance(operation, CompareOperation | SumOfOperation):
        return (operation.left.input, operation.right.input)
    if isinstance(operation, ShareOfOperation | QuotientOfOperation):
        return (operation.numerator.input, operation.denominator.input)
    if isinstance(operation, JoinOperation):
        return (operation.left, operation.right)
    return (operation.input,)


def _input_shape(
    op_id: Identifier, operations: Mapping[str, Operation], shapes: Mapping[str, ResolvedShape]
) -> ResolvedShape | None:
    """A `compare` or a `join` gives `None` too. Nothing may read one, so `INPUT_IS_TERMINAL` is the
    only issue its reader produces.
    """
    if isinstance(operations.get(op_id), CompareOperation | JoinOperation):
        return None
    return shapes.get(op_id)


def _resolve(  # noqa: PLR0911 -- one isinstance branch per operation kind narrows `ty`'s type
    # A dict keyed by `type(operation)` cannot narrow it, and every branch would need an `assert
    # isinstance(...)`.
    operation: Operation,
    operations: Mapping[str, Operation],
    shapes: Mapping[str, ResolvedShape],
    requirements: Mapping[str, EvidenceRequirement],
    sources: Mapping[str, SelectedSource],
    retrieve_by_requirement: Mapping[str, str],
    whole_history: Mapping[str, int],
    kept_open: Mapping[str, Collection[str]],
) -> ResolvedShape | str | None:
    if isinstance(operation, RetrieveOperation):
        return _retrieve_resolved(
            operation,
            requirements,
            sources,
            first_year=whole_history.get(operation.requirement_id),
        )
    if isinstance(operation, AggregateOperation):
        upstream = _input_shape(operation.input, operations, shapes)
        if upstream is None:
            return None
        return _aggregate_resolved(
            operation, upstream, kept_open=kept_open.get(operation.requirement_id, ())
        )
    if isinstance(operation, GrowthOperation):
        upstream = _input_shape(operation.input, operations, shapes)
        return None if upstream is None else _growth_resolved(operation, upstream)
    if isinstance(operation, RankOperation):
        upstream = _input_shape(operation.input, operations, shapes)
        return None if upstream is None else _rank_resolved(operation, upstream)
    if isinstance(operation, FilterOperation):
        upstream = _input_shape(operation.input, operations, shapes)
        return (
            None
            if upstream is None
            else _filter_resolved(operation, upstream, sources, retrieve_by_requirement)
        )
    if isinstance(operation, ShareOfOperation):
        numerator = _input_shape(operation.numerator.input, operations, shapes)
        denominator = _input_shape(operation.denominator.input, operations, shapes)
        if numerator is None or denominator is None:
            return None
        return _share_of_resolved(operation, numerator, denominator)
    if isinstance(operation, QuotientOfOperation):
        numerator = _input_shape(operation.numerator.input, operations, shapes)
        denominator = _input_shape(operation.denominator.input, operations, shapes)
        if numerator is None or denominator is None:
            return None
        return _quotient_of_resolved(operation, numerator, denominator)
    if isinstance(operation, CompareOperation):
        left = _input_shape(operation.left.input, operations, shapes)
        right = _input_shape(operation.right.input, operations, shapes)
        if left is None or right is None:
            return None
        return _compare_resolved(left, right)
    if isinstance(operation, SumOfOperation):
        left = _input_shape(operation.left.input, operations, shapes)
        right = _input_shape(operation.right.input, operations, shapes)
        if left is None or right is None:
            return None
        return _sum_of_resolved(left, right)
    assert isinstance(operation, JoinOperation)
    left = _input_shape(operation.left, operations, shapes)
    right = _input_shape(operation.right, operations, shapes)
    if left is None or right is None:
        return None
    return _join_resolved(left, right)


def unsummable_axes(source: SelectedSource) -> tuple[str, ...] | None:
    """The axes `source`'s family varies along, open or bound, that apis may not sum over. `None`
    for a family that lists no axis, since whether apis can sum it is then unknown.
    """
    if not source.open_axes:
        return None
    return tuple(axis.property for axis in source.open_axes if not axis.summable)


def binds_unsummable_axis(source: SelectedSource) -> bool:
    """Whether the definition binds an axis apis may not sum over, such as both sexes. The question
    already names those codes, so no refusal sends the user a question about them.
    """
    return any(axis.bound and not axis.summable for axis in source.open_axes)


def sum_unstated(source: SelectedSource) -> bool:
    """Whether `source`'s family has no axis and no declared composite for apis to collapse it over,
    so any sum is refused `rollup_not_summable`. A family Search confirms at one member has
    nothing to collapse.
    """
    one_member = (
        source.stat_var_member_count == 1 and source.stat_var_member_count_exact is not False
    )
    if one_member or source.sums_components or source.splices_components:
        return False
    return not source.open_axes


def _separate_measures(source: SelectedSource) -> MeasureCount:
    """How many measures a family read separately has. `stat_var_count` is exact only once `search`
    states the members served, and a lower bound otherwise, so the count is `SEVERAL` where it
    bounds nothing above one.
    """
    count = stat_var_count(source)
    if count > 1 or (count == 1 and source.served_count == 1):
        return count
    return SEVERAL


def _retrieve_resolved(
    operation: RetrieveOperation,
    requirements: Mapping[str, EvidenceRequirement],
    sources: Mapping[str, SelectedSource],
    *,
    first_year: int | None,
) -> ResolvedShape | None:
    """The shape of a fresh retrieval, each role with its source column: the columns the
    requirement's entities name members on, then the open axis of each `across` word, then a
    breakdown's codes.

    Without `across`, it falls back to every column the source resolves when none of the entities
    do. An `across` no open axes match builds no shape, and the source check reports it. A summed
    family, a breakdown and a single `StatVar` have one measure. `first_year` is where a read of the
    dataset's whole history starts.
    """
    source = sources.get(operation.id)
    requirement = requirements.get(operation.requirement_id)
    if source is None or not isinstance(requirement, DatasetRequirement):
        return None
    every_column: list[str] = []
    for entity in source.entities:
        if entity.role not in every_column:
            every_column.append(entity.role)
    named = named_by_column(requirement, source)
    wanted: set[str] = set()
    unplaced: set[str] = set()
    phrase_by_column: dict[str, str] = {}
    for entity in requirement.entities:
        for column in {member.role for member in named_members(entity, source)}:
            wanted.add(column)
            if entity.role is None:
                unplaced.add(column)
            else:
                phrase_by_column.setdefault(column, entity.role)
    chosen = [column for column in every_column if column in wanted]
    open_columns: set[str] = set()
    if not requirement.across:
        chosen = chosen or every_column
    else:
        axes = open_axes_for(requirement.across, source.open_entity_axes)
        if isinstance(axes, str):
            return None
        for word, axis in zip(requirement.across, axes, strict=True):
            open_columns.add(axis.column)
            chosen.append(axis.column)
            phrase_by_column[axis.column] = word
    columns: list[ResolvedRole] = []
    dims: list[RoleDimension] = []
    for column in chosen:
        phrase = phrase_by_column.get(column, column)
        is_open = column in open_columns
        # A place word covering a flow axis names that open party, which keeps its flow role. Only
        # `observationAbout` has places at levels.
        is_place = column in unplaced or (
            column == PLACE_ROLE if is_open else place_role(phrase_by_column.get(column, column))
        )
        surplus = binds_unnamed(source, column, named)
        bound = {entity.ref for entity in source.entities if entity.role == column}
        dims.append(
            RoleDimension(
                role=phrase,
                requirement_id=operation.requirement_id,
                open=is_open,
                place=is_place,
                single=not is_open and len(bound) == 1,
                mixed_levels=is_place and opens_place_axis(source.open_entity_axes),
                # An open entity axis is the only retrieval role whose type column compilation can
                # request.
                level_filterable=is_open,
            )
        )
        columns.append(
            ResolvedRole(
                column=column,
                role=phrase,
                requirement_id=operation.requirement_id,
                spec_id=source.spec_id,
                narrowed=False,
                surplus=surplus,
                open=is_open,
                place=is_place,
                mixed_levels=is_place and opens_place_axis(source.open_entity_axes),
                level_filterable=is_open,
            )
        )
    if requirement.breakdown is not None:
        role = requirement.breakdown.dimension.value
        dims.append(
            RoleDimension(role=role, requirement_id=operation.requirement_id, breakdown=True)
        )
        columns.append(
            ResolvedRole(
                column=breakdown_column(requirement.breakdown),
                role=role,
                requirement_id=operation.requirement_id,
                spec_id=source.spec_id,
                narrowed=False,
                surplus=False,
                breakdown=True,
            )
        )
    separate = source.stat_var_reading is StatVarReading.SEPARATE and requirement.breakdown is None
    shape = _retrieved(
        requirement_id=operation.requirement_id,
        roles=tuple(dims),
        period=retrieved_period(requirement, first_year=first_year),
        measures=_separate_measures(source) if separate else 1,
        unsummable_axes=unsummable_axes(source) if separate else None,
        binds_unsummable_axis=separate and binds_unsummable_axis(source),
        sum_unstated=separate and sum_unstated(source),
        end_open=requirement.period_end_open,
    )
    return ResolvedShape(shape=shape, columns=tuple(columns))


def _carry_columns(
    previous: tuple[ResolvedRole, ...], roles: tuple[RoleDimension, ...]
) -> tuple[ResolvedRole, ...]:
    """Rebuild `ResolvedRole`s for `roles`, reusing the column behind each matching entry of
    `previous`.

    Every transform keeps an input's `RoleDimension` or selects one from a single side, so `(role,
    requirement_id)` always finds its match. Only `narrowed` and `open` can change.
    """
    by_key = {(role.role, role.requirement_id): role for role in previous}
    result: list[ResolvedRole] = []
    for dim in roles:
        prior = by_key.get((dim.role, dim.requirement_id))
        if prior is not None:
            result.append(
                replace(
                    prior,
                    narrowed=dim.narrowed,
                    open=dim.open,
                    mixed_levels=dim.mixed_levels,
                    levelled=dim.levelled,
                    level_filterable=dim.level_filterable,
                )
            )
    return tuple(result)


def _aggregate_resolved(
    operation: AggregateOperation,
    upstream: ResolvedShape,
    *,
    kept_open: Collection[str] = (),
) -> ResolvedShape | str:
    by_entity = GroupBy.ENTITY in operation.group_by
    by_period = GroupBy.PERIOD in operation.group_by
    by_breakdown = GroupBy.BREAKDOWN in operation.group_by
    reason = _rejects(
        ShapeVerb.AGGREGATE,
        upstream.shape,
        by_entity=by_entity,
        by_period=by_period,
        by_breakdown=by_breakdown,
        reduction=operation.reduction,
        by=operation.by,
        kept_open=kept_open,
    )
    if reason is not None:
        return reason
    shape = _aggregated(
        upstream.shape,
        reduction=operation.reduction,
        by_entity=by_entity,
        by_period=by_period,
        by_breakdown=by_breakdown,
        by=operation.by,
        kept_open=kept_open,
        left_out_of=[one.role for one in operation.without],
        step_id=operation.id,
    )
    return ResolvedShape(shape=shape, columns=_carry_columns(upstream.columns, shape.roles))


def _growth_resolved(operation: GrowthOperation, upstream: ResolvedShape) -> ResolvedShape | str:
    window = Period(start=operation.window_start, end=operation.window_end)
    reason = _rejects(ShapeVerb.GROWTH, upstream.shape, change=operation.change, window=window)
    if reason is not None:
        return reason
    shape = _grown(
        upstream.shape,
        change=operation.change,
        window=window,
        rolling=operation.rolling,
        step_id=operation.id,
    )
    return ResolvedShape(shape=shape, columns=_carry_columns(upstream.columns, shape.roles))


def _rank_resolved(operation: RankOperation, upstream: ResolvedShape) -> ResolvedShape | str:
    window = (
        Period(start=operation.window_start, end=operation.window_end)
        if operation.window_start is not None and operation.window_end is not None
        else None
    )
    reason = _rejects(
        ShapeVerb.RANK,
        upstream.shape,
        axis=operation.axis,
        among=operation.among,
        window=window,
        per_period=operation.per_period,
        reduction=operation.reduction,
        rolling=operation.rolling,
    )
    if reason is not None:
        return reason
    shape = _ranked(
        upstream.shape,
        axis=operation.axis,
        window=window,
        per_period=operation.per_period,
        limit=operation.limit,
        rolling=operation.rolling,
        step_id=operation.id,
    )
    return ResolvedShape(shape=shape, columns=_carry_columns(upstream.columns, shape.roles))


def _resolved_narrowed_roles(
    predicates: Sequence[Predicate],
    columns: tuple[ResolvedRole, ...],
    sources: Mapping[str, SelectedSource],
    retrieve_by_requirement: Mapping[str, str],
) -> tuple[str | None, ...]:
    """Which of `columns`' role phrases an `EntityIn` predicate narrows.

    A predicate without a `role` is matched against each column's source, and narrows only the
    column its names resolve onto. A name that resolves on no column narrows nothing.
    """
    narrowed: set[str | None] = set()
    for predicate in predicates:
        if not isinstance(predicate, EntityIn):
            continue
        if predicate.role is not None:
            narrowed.add(predicate.role)
            continue
        for column in columns:
            retrieve_id = retrieve_by_requirement.get(column.requirement_id)
            source = sources.get(retrieve_id) if retrieve_id is not None else None
            if source is None:
                continue
            if any(
                member.role == column.column
                for name in predicate.names
                for member in named_members(Entity(name=name, role=None), source)
            ):
                narrowed.add(column.role)
    return tuple(narrowed)


def _filter_resolved(
    operation: FilterOperation,
    upstream: ResolvedShape,
    sources: Mapping[str, SelectedSource],
    retrieve_by_requirement: Mapping[str, str],
) -> ResolvedShape | str:
    years = year_filter(upstream.shape.period, operation.predicates, drift=upstream.shape.drift)
    if isinstance(years, str):
        return years
    levels = level_filter(upstream.columns, operation.predicates)
    if isinstance(levels, str):
        return levels
    reason = _rejects(
        ShapeVerb.FILTER,
        upstream.shape,
        place_level=keeps_one_level(operation.predicates),
        place_level_available=levels.available,
        period_threshold=states_period_threshold(operation.predicates),
        years=years,
    )
    if reason is not None:
        return reason
    narrowed_roles = _resolved_narrowed_roles(
        operation.predicates, upstream.columns, sources, retrieve_by_requirement
    )
    shape = _filtered(
        upstream.shape,
        narrowed_roles=narrowed_roles,
        years=years,
        levelled_role_keys=levels.role_keys,
        members=[one for one in operation.predicates if isinstance(one, MemberIn)],
    )
    return ResolvedShape(shape=shape, columns=_carry_columns(upstream.columns, shape.roles))


def _share_of_resolved(
    operation: ShareOfOperation, numerator: ResolvedShape, denominator: ResolvedShape
) -> ResolvedShape | str:
    # The denominator is checked with no axis, since the numerator alone gives the output its roles,
    # and passed as `other` below for the per-axis check.
    reason = _rejects(
        ShapeVerb.SHARE_OF, denominator.shape, axis=None, entity=operation.denominator.entity
    )
    if reason is not None:
        return reason
    reason = _rejects(
        ShapeVerb.SHARE_OF,
        numerator.shape,
        axis=operation.axis,
        denominator_axis=operation.denominator_axis,
        scope=operation.denominator_scope,
        other=denominator.shape,
        entity=operation.numerator.entity,
    )
    if reason is not None:
        return reason
    shape = _shared(
        numerator.shape, denominator.shape, axis=operation.axis, scope=operation.denominator_scope
    )
    return ResolvedShape(shape=shape, columns=_carry_columns(numerator.columns, shape.roles))


def _quotient_of_resolved(
    operation: QuotientOfOperation, numerator: ResolvedShape, denominator: ResolvedShape
) -> ResolvedShape | str:
    # As for a `share_of`: the denominator is checked with no axis, and the output has the
    # numerator's key column alone.
    reason = _rejects(ShapeVerb.QUOTIENT_OF, denominator.shape)
    if reason is not None:
        return reason
    reason = _rejects(
        ShapeVerb.QUOTIENT_OF,
        numerator.shape,
        axis=operation.axis,
        denominator_axis=operation.denominator_axis,
        other=denominator.shape,
    )
    if reason is not None:
        return reason
    shape = _quotiented(
        numerator.shape,
        denominator.shape,
        axis=operation.axis,
        denominator_axis=operation.denominator_axis,
    )
    return ResolvedShape(shape=shape, columns=_carry_columns(numerator.columns, shape.roles))


def _compare_resolved(left: ResolvedShape, right: ResolvedShape) -> ResolvedShape | str:
    for shape, other in ((left.shape, right.shape), (right.shape, left.shape)):
        reason = _rejects(ShapeVerb.COMPARE, shape, other=other)
        if reason is not None:
            return reason
    shape = _compared(left.shape, right.shape)
    return ResolvedShape(shape=shape, columns=())


def _sum_of_resolved(left: ResolvedShape, right: ResolvedShape) -> ResolvedShape | str:
    for shape, other in ((left.shape, right.shape), (right.shape, left.shape)):
        reason = _rejects(ShapeVerb.SUM_OF, shape, other=other)
        if reason is not None:
            return reason
    return ResolvedShape(shape=_summed_sides(left.shape, right.shape), columns=())


def _join_resolved(left: ResolvedShape, right: ResolvedShape) -> ResolvedShape | str:
    for shape, other in ((left.shape, right.shape), (right.shape, left.shape)):
        reason = _rejects(ShapeVerb.JOIN, shape, other=other)
        if reason is not None:
            return reason
    shape = _joined(left.shape, right.shape)
    return ResolvedShape(shape=shape, columns=_carry_columns(left.columns, shape.roles))
