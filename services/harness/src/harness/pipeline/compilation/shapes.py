"""Compiled frame shapes: `harness.plan.shapes`, driven from operations and resolved sources.

`harness.plan.shapes` states the shape algebra over primitives -- `FrameShape`,
`RoleDimension`, `Period`, plain strings and enums -- so it can be driven from
either side without an import cycle. This module is the compiler's driver: it
walks a translation's operations in topological order, the same way
`harness.plan.model.plan` walks a plan's requirements, and calls the same transforms and
the same `rejects` on the same primitives. What it adds is `ResolvedRole`: a
role dimension carries a plan-vocabulary `role` for `rejects` to match
`axis` against, and this module wraps each one with the literal source column
behind it (`ResolvedRole.column`), which is what the compiler needs to write
into a tool call.

`shapes_for` returns two things: `ResolvedShape` per operation that could be
given one, and one reason string per operation whose own input the algebra
refused. An operation reading a `compare` or a `join` is left out of both --
that refusal is `harness.pipeline.compilation.compile`'s own `INPUT_IS_TERMINAL`, a graph-level
rule, not a shape one, so this module declines silently rather than
double-reporting it.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE

from harness.pipeline.evidence.entities import (
    binds_unnamed,
    left_out_node,
    named_by_column,
    named_members,
    open_axes_for,
    opens_place_axis,
)
from harness.plan.model.plan import keeps_one_level, retrieved_period, states_period_threshold
from harness.plan.model.requirements import DatasetRequirement, Entity, EvidenceRequirement
from harness.plan.model.text import anchored_over
from harness.plan.search.families import bound_codes, cuts_party_totals, stat_var_count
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
from harness.plan.shapes.rules import FrameShape, MeasureCount, RoleDimension, ShapeVerb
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
    Breakdown,
    BreakdownDimension,
    EntityIn,
    GroupBy,
    Identifier,
    LeftOut,
    MemberIn,
    Period,
    PeriodThreshold,
    Predicate,
    StatVarReading,
)
from harness.plan.terms.workflow import SelectedSource

# The code system behind each breakdown dimension: the `get_data` breakdown's
# `code_system`, the open axis a source's family varies along for it, and the
# `stat_var_<code system>` column its rolled-up codes sit in.
BREAKDOWN_CODE_SYSTEMS: Mapping[BreakdownDimension, str] = {
    BreakdownDimension.SECTOR: "crsPurpose",
}


def breakdown_column(breakdown: Breakdown) -> str:
    """The frame column a retrieval broken down by `breakdown` names each row's code in."""
    return f"stat_var_{BREAKDOWN_CODE_SYSTEMS[breakdown.dimension]}"


def breakdown_system(column: str) -> str | None:
    """The code system `column` holds codes of (`breakdown_column`), `None` for any other column."""
    return next(
        (system for system in BREAKDOWN_CODE_SYSTEMS.values() if column == f"stat_var_{system}"),
        None,
    )


def left_out_codes(source: SelectedSource, left_out: Iterable[LeftOut]) -> tuple[str, ...]:
    """The codes of a breakdown `left_out` names, as the graph resolved them on `source`."""
    dimensions = {dimension.value for dimension in BREAKDOWN_CODE_SYSTEMS}
    return tuple(
        ref
        for one in left_out
        if one.role in dimensions
        and (node := left_out_node(one, source)) is not None
        and (ref := node.ref) is not None
    )


def breakdown_level(
    breakdown: Breakdown, source: SelectedSource, *, left_out: Iterable[LeftOut] = ()
) -> int | None:
    """The level a retrieval of `source` broken down by `breakdown` reads.

    With no code of the breakdown's code system named in the source's
    identity, the level is the plan's own. Named codes set a floor, the
    shallowest level at which the breakdown holds more than one group. For
    several codes that is where their paths (`SelectedSource.code_paths`)
    part: health (120) and population (130) share the parent social
    infrastructure (100) at level 0 and part at level 1, so a breakdown of
    the two reads level 1. For one code it is the level below it, its
    children: health alone reads level 2, its subsectors. A code the graph
    holds nothing below (`SelectedSource.leaf_codes`) keeps its own level.
    A level the plan states deeper than the floor is kept.
    So is the level of the deepest code a sum over the retrieval leaves out
    (`left_out`), which needs a row of its own: leaving health (120) out reads
    level 1, where it stands apart from the rest of social infrastructure.
    `None` when a named code, or one left out, has no path recorded, so the
    level cannot be known.
    """
    apart = [source.code_paths.get(code) for code in left_out_codes(source, left_out)]
    if not all(apart):
        return None
    stated = max((breakdown.level, *(len(path) - 1 for path in apart if path)))
    prop = BREAKDOWN_CODE_SYSTEMS[breakdown.dimension]
    codes = bound_codes(source, prop)
    if not codes:
        return stated
    paths = [path for code in codes if (path := source.code_paths.get(code))]
    if len(paths) < len(codes):
        return None
    if len(paths) > 1:
        return max(stated, _split_level(paths))
    (path,) = paths
    leaf = path[-1] in source.leaf_codes
    return max(stated, len(path) - 1 if leaf else len(path))


def _split_level(paths: Sequence[tuple[str, ...]]) -> int:
    """The shallowest level at which `paths`, each ending at a different code, name more than one.

    A path shorter than the level stands at its own code, as apis keeps a
    code above the level it rolls the others up to. Paths to different codes
    part at the deepest one's level at the latest.
    """
    deepest = max(len(path) for path in paths) - 1
    return next(
        level
        for level in range(deepest + 1)
        if len({path[min(level, len(path) - 1)] for path in paths}) > 1
    )


@dataclass(frozen=True, slots=True)
class ResolvedRole:
    """One `RoleDimension` of a compiled shape, wrapped with the column behind it.

    `column` is the literal column the frame carries for this role, computed
    once into the shape (`shapes_for`) for every argument site. `role` and
    `requirement_id` mirror the `RoleDimension` this wraps. `spec_id` is the
    source the column's values come from. `narrowed` mirrors the shape's own
    flag. `surplus` is whether the source binds a party on this column that
    the requirement does not name on this column -- computed once at the
    retrieval and carried forward unchanged, since a column that started out
    wider than the requirement stays so wherever the frame travels, until a
    filter narrows it. `breakdown`
    mirrors the dimension's own flag: the column holds a breakdown's codes.
    `open` mirrors it too and marks the column as the open entity axis the
    requirement's `across` covers. `place` mirrors it as well: the column
    holds the places the measure is about, which a place word names
    (`harness.plan.shapes.rules.roles_named`).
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
    """A `FrameShape`, plus the literal column behind each of its role dimensions.

    `columns` is positional with `shape.roles`: entry `i` here is the column
    behind role dimension `i` there. Empty whenever `shape.roles` is --
    `compare`'s own shape above all, which carries none since nothing may
    read one.
    """

    shape: FrameShape
    columns: tuple[ResolvedRole, ...]


def shapes_for(
    operations: Mapping[str, Operation],
    *,
    requirements: Mapping[str, EvidenceRequirement],
    sources: Mapping[str, SelectedSource],
    order: Sequence[str],
    whole_history: Mapping[str, int],
    kept_open: Mapping[str, Collection[str]] | None = None,
) -> tuple[dict[str, ResolvedShape], list[str]]:
    """Walk `operations` in `order`, resolving one `ResolvedShape` per operation that has one.

    Mirrors `harness.plan.model.plan._build_shapes`: each operation's shape is computed
    from its already-built inputs', through the one transform
    `harness.plan.shapes.roles` states for its kind, after `harness.plan.shapes.rules.rejects`
    confirms the input may feed it. An operation is left out of the returned
    dict, with no entry in the issues list either, when its own input has no
    resolved shape yet -- a retrieval with no source, a requirement kind
    mismatch, a dangling input, or a reader of a `compare`/`join` -- since
    each of those is already a `harness.pipeline.compilation.compile` issue in its own right and
    this module has nothing to add.

    Args:
        operations: Every operation the translation names, by id.
        requirements: Every requirement the plan states, by id.
        sources: The source discovered for each retrieval, by *operation* id.
        order: Operation ids topologically ordered so every input precedes
            its reader.
        whole_history: The first year on record of each dataset requirement
            read from its dataset's first year, by requirement id, where its
            shape starts (`harness.plan.model.requirements.HistorySplit.whole_history`). Every
            other retrieval starts at its stated period.
        kept_open: The parties each aggregate summing a whole's open side
            keeps open, by requirement id
            (`harness.plan.model.requirements.HistorySplit.kept_open`).

    Returns:
        A `(shapes_by_id, issues)` pair: the shape resolved for each
        operation that has one, and one `f"{operation_id}: {reason}"` string
        per operation that cannot be shaped, for `harness.pipeline.compilation.compile` to report
        as `INPUT_SHAPE_UNSUPPORTED`. An operation cannot be shaped when its
        own `rejects` check refused its input, when newer data leaves its
        years empty (`harness.plan.shapes.roles.years_run_out`), when newer data takes a
        growth's window year out of its input
        (`harness.plan.shapes.roles.growth_endpoint_leaves`), when it pairs an open
        side with a side on a newest year not resolved over it
        (`harness.plan.shapes.roles.anchor_misses`), or when it follows the newest year
        and a step under it reads a retrieval without party totals summed on
        read (`_rolls_over_a_cut_sum`).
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
    # Shapes name their retrievals by requirement id (`FrameShape.roots`).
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
            issues.append(f"{op_id}: {reason}")
            continue
        shapes[op_id] = built
    return shapes, issues


def retrieved_with_a_fixed_end(
    requirement: DatasetRequirement, source: SelectedSource | None
) -> bool:
    """Whether `requirement` is retrieved over fixed years, so it never holds a later one:
    its period has a fixed end, or its approved source's identity states an end year in
    its `requested_window`, as Search may answer "since 2015" with one. A rolling step over
    it is `harness.pipeline.compilation.compile`'s `ROLLING_NEEDS_OPEN_PERIOD`."""
    window = ((source.identity if source is not None else None) or {}).get("requested_window")
    closed = isinstance(window, dict) and window.get("end_year") is not None
    return closed or not requirement.period_end_open


def _summed_cut_reads(
    operation: Operation,
    shapes: Mapping[str, ResolvedShape],
    operations: Mapping[str, Operation],
    sources: Mapping[str, SelectedSource],
) -> frozenset[str]:
    """The requirements of the retrievals `operation` reads summed on read whose source
    cuts party totals.

    A verb other than `filter` reading a retrieval the analysis runner sums over
    its StatVars (`harness.plan.shapes.rules.FrameShape.summed_on_read`) reads the sum: of a
    family counted above one, and of a family Search could not count (`SEVERAL`)
    whenever it holds more than one StatVar. Over a retrieval without party
    totals (`sources.cuts_party_totals`) the sum and the cut make a dataset
    version of their own. dfo-apis names no version that one derives from, since
    the cut can drop periods (dfo-apis conformance C121f).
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


def _rolls_over_a_cut_sum(
    operation: Operation,
    summed_cut: frozenset[str],
    *,
    uncounted: frozenset[str],
    fixed_end: bool,
) -> str | None:
    """Why a rolling `operation` refuses when a step under it reads the retrievals of the
    requirements `summed_cut` summed on read, or `None` when it does not. Those of
    `uncounted` are families Search could not count, read summed only when they hold
    more than one StatVar; the compiler cannot tell, so it refuses them too. A rolling
    step over one of them retrieved with a fixed end (`fixed_end`) is refused for that
    alone (`retrieved_with_a_fixed_end`), so it does not refuse here.

    A run resolves a rolling step's newest year over its retrievals as fetched,
    and analysis-mcp checks every root the step's call read against the
    versions that year was resolved over. The sum of a retrieval without party
    totals is a version of its own that no resolution names, so the call would
    refuse `rolling_anchor_unresolved` at run time, since dfo-apis names no base
    version for a sum over a cut rendering. Read summed at retrieval
    (`stat_vars='sum'`), the newest year and the call read one version. Every step
    but a filter gives the same figures, since it read the family summed already;
    the retrieval itself, where it answers the question, and a filter reading it
    show the total in place of each StatVar. A filter between them leaves the
    family unsummed, and every verb after it reads one measure
    (`harness.plan.shapes.rules._several_measures`), so a filter is no way round. Fixed years
    are the other: a step without `rolling` reads no newest year.

    A user's pick of `separate` on the plan card holds in the replan
    (`harness.agents.planner.submit.chain._picked_decision`), so the family cannot be read summed.
    The replan can drop the step's `rolling` only where the step's requirement cites the
    picked decision (`harness.agents.planner.submit.chain._outside_pick`); otherwise the entry ends
    `plan_not_ready`.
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


def _years_run_out(
    operation: Operation,
    shape: FrameShape,
    inputs: Sequence[FrameShape],
    requirements: Mapping[str, EvidenceRequirement],
    *,
    rolled: frozenset[str],
) -> str | None:
    """`harness.plan.shapes.roles.years_run_out` for `shape`, `operation`'s output read from
    `inputs`, unless a rolling step reads a closed dataset under it.

    A growth's window years must also be years its input holds
    (`harness.plan.shapes.roles.growth_endpoint_leaves`).

    `rolled` is every dataset requirement a rolling operation in `shape`'s
    lineage reads. A dataset retrieved with a fixed end year holds no later
    one, so `harness.pipeline.compilation.compile` reports a rolling step over it as
    `ROLLING_NEEDS_OPEN_PERIOD`, as `harness.plan.model.plan` refuses it before reading
    any shape. A closed dataset no rolling step reads, such as the other
    side of a `compare` with a newest-year filter, is read as any fixed last
    year is.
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
    """Whether a period `operation` states follows the newest data."""
    if isinstance(operation, GrowthOperation | RankOperation):
        return operation.rolling is not None
    if isinstance(operation, FilterOperation):
        return any(
            isinstance(predicate, PeriodThreshold) and predicate.rolling is not None
            for predicate in operation.predicates
        )
    return False


def operation_inputs(operation: Operation) -> tuple[str, ...]:
    """The ids of the operations `operation` reads, none for a retrieval."""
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
    """`shapes[op_id]`, or `None` when `op_id` has none or names a terminal-by-contract verb.

    A `compare` or a `join` gets its own shape built (for completeness -- see
    each transform's docstring), but nothing may read one; declining here
    lets `harness.pipeline.compilation.compile`'s own `INPUT_IS_TERMINAL` be the only issue a
    reader of one produces.
    """
    if isinstance(operations.get(op_id), CompareOperation | JoinOperation):
        return None
    return shapes.get(op_id)


def _resolve(  # noqa: PLR0911 -- one isinstance branch per operation kind narrows `ty`'s type
    # for each `_xxx_resolved` call; a dict keyed by `type(operation)` cannot narrow it and
    # every branch would need an `assert isinstance(...)` restoring the same length.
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


# --- Per-verb resolution -----------------------------------------------------


def unsummable_axes(source: SelectedSource) -> tuple[str, ...] | None:
    """The open axes of `source`'s family that apis may not sum over, or `None` when it has none.

    A family varying along no open axis differs in something no slot
    states, so whether apis can sum it is unknown.
    """
    if not source.open_axes:
        return None
    return tuple(axis.property for axis in source.open_axes if not axis.summable)


def sum_unstated(source: SelectedSource) -> bool:
    """Whether `source`'s family has nothing apis may collapse it over: no open axis, and
    no declared composite whose components the mint adds (`sums_components`) or
    splices by years (`splices_components`).

    apis collapses a family's members over a summable axis it decodes or by
    the composite's declaration, and refuses any other sum
    `rollup_not_summable`. A family Search confirms at one member, a count it
    does not state as a floor (`harness.plan.search.families.stat_var_count_is_floor`),
    has nothing to collapse. A source whose slots were never read
    (`slot_codes` `None`) states no open axis either, so it is held to this.
    """
    one_member = (
        source.stat_var_member_count == 1 and source.stat_var_member_count_exact is not False
    )
    if one_member or source.sums_components or source.splices_components:
        return False
    return not source.open_axes


def _separate_measures(source: SelectedSource) -> MeasureCount:
    """How many measures a family read separately carries.

    A retrieval of a family holds every member of its binding that has data.
    `stat_var_count` counts them: exactly once `search` states the members
    it serves (`served_count`), so a family serving one member carries one
    measure, and as a lower bound otherwise. The count is `SEVERAL` where it
    bounds nothing above one: no member counted, or one of a membership not
    settled.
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
    """The shape a fresh retrieval carries, with each role wrapped by its source column.

    The columns kept are the ones the requirement's own entities name
    members on (`harness.pipeline.evidence.entities.named_members`, a named set's members on
    its role column), in the source's order, then the open entity axis
    `harness.pipeline.evidence.entities.open_axes_for` matches to each `across` word, marked
    `open`. A column an entity stating no role resolves
    under, or one under a place phrase, is marked `place`, as
    `harness.plan.model.plan._dataset_shape` marks the dimension. A requirement with no `across`
    falls back to every column the source resolves when none of its entities do. An
    `across` no set of open entity axes matches builds no shape:
    `compile._check_sources` reports it as the source's
    `open_axis_unresolved` finding. A column is `surplus` when the source
    binds a party on it that the requirement's entities do not name on it
    (`harness.pipeline.evidence.entities.binds_unnamed`), and `single` when it is not open
    and the source binds one party on it.

    A requirement stating a breakdown keeps its codes' column last
    (`breakdown_column`), a role nothing in the source resolves and so no
    surplus. A family read separately carries the measures its source counts
    (`_separate_measures`), the axes it may not be summed over
    (`unsummable_axes`), and whether its source states nothing to sum it
    over (`sum_unstated`). A summed family, a breakdown (which sums the family
    within each code), and a source binding one StatVar carry one. A source
    that leaves its place axis open carries every level of place
    (`harness.pipeline.evidence.entities.opens_place_axis`), and `harness.pipeline.evidence` refuses
    one under a requirement whose `across` does not name the place party. A
    place-level filter may read any open role, a flow side included, which
    is the one role `compile` can ask `get_data` for the type column of. Its
    years run on past its period, and start at `first_year` for a read of the
    dataset's whole history (`harness.plan.model.plan.retrieved_period`).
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
        # A place word covering a flow axis names that open party, which keeps its flow
        # role. Only `observationAbout` holds places at levels (`open_axes_for`).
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
                # An open entity axis is the only retrieval role for which
                # compilation can request the matching enrichment column.
                # Breakdown codes are never entity types.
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
        sum_unstated=separate and sum_unstated(source),
        end_open=requirement.period_end_open,
    )
    return ResolvedShape(shape=shape, columns=tuple(columns))


def _carry_columns(
    previous: tuple[ResolvedRole, ...], roles: tuple[RoleDimension, ...]
) -> tuple[ResolvedRole, ...]:
    """Rebuild `ResolvedRole`s for `roles`, reusing the column behind each matching entry of `previous`.

    Every transform in `harness.plan.shapes.roles` either carries an input `RoleDimension`
    through unchanged or selects one from a single side, so `(role, requirement_id)`
    always finds its match in `previous` -- this only
    updates `narrowed` and `open` to what the new shape says, since `filtered`
    is the one transform that flips them. `surplus` carries unchanged.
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
    """Which of `columns`' own role phrases an `EntityIn` predicate actually narrows.

    A predicate that states its own `role` narrows that phrase directly --
    the plan already said which dimension it means, and
    `harness.plan.shapes.roles.filtered` finds it as an axis phrase is found
    (`harness.plan.shapes.rules.roles_named`). An unqualified predicate
    -- `role is None` -- names no dimension, so each of `columns` is checked
    in turn: `named_members` matches the predicate's names against that
    column's own source, the same way a fresh retrieval resolves its own
    entities, and a name landing on that column's literal source column
    narrows that dimension alone. A name the source cannot resolve, or that
    lands on a different column, narrows nothing here -- leaving that
    dimension's `narrowed` flag exactly as `filtered` already carries it in,
    which is no worse than what this can prove.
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
    # The denominator's own *in* rule is checked with no axis -- the numerator
    # alone gives the output its role lineage -- with the denominator passed
    # as `other` to the numerator's own call below for the per-axis
    # cross-check.
    reason = _rejects(
        ShapeVerb.SHARE_OF, denominator.shape, axis=None, entity=operation.denominator.entity
    )
    if reason is not None:
        return reason
    reason = _rejects(
        ShapeVerb.SHARE_OF,
        numerator.shape,
        axis=operation.axis,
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
    # As for a share_of: the denominator's own *in* rule is checked with no
    # axis, and the numerator's call states both keys, with the denominator
    # passed as `other`. The output carries the numerator's key column alone.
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
