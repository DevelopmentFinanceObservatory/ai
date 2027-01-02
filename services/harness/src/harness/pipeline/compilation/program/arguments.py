"""`ArgumentWriter`: the tool arguments written for each operation."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from typing import TYPE_CHECKING, Any

from dfo_analysis_engine.vocabulary.place_type import type_column
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, VALUE_COLUMN
from pydantic import JsonValue

from harness.pipeline.compilation.issues import CompileIssue, CompileIssueCode
from harness.pipeline.compilation.readings import Arguments, axis_column, keyed_axes
from harness.pipeline.compilation.rolling import rolling_ref, window_overlay
from harness.pipeline.compilation.shapes import (
    BREAKDOWN_CODE_SYSTEMS,
    ResolvedRole,
    breakdown_level,
    rolls,
)
from harness.pipeline.compilation.state import BuildBase
from harness.pipeline.evidence.entities import named_members
from harness.pipeline.surface.frame_columns import ROLLING_PARAMETER
from harness.plan.model.plan import entities_named, keeps_one_level
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.families import cuts_party_totals
from harness.plan.shapes.roles import level_roles
from harness.plan.shapes.rules import join_key_pairs, role_named, sides_kept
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
    Side,
    SumOfOperation,
)
from harness.plan.terms.records import (
    EntityIn,
    GroupBy,
    GrowthChange,
    MemberIn,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    RankDirection,
    ValueThreshold,
)
from harness.plan.terms.workflow import ArtifactKind, Binding, ResolvedEntity, SelectedSource

if TYPE_CHECKING:
    from harness.pipeline.compilation.compile import Build


class ArgumentWriter(BuildBase):
    def _arguments(self: Build, operation: Operation) -> Arguments | None:
        """Write the tool arguments for `operation`, or `None` if a dependency was refused."""
        writers: dict[type, Callable[[Any], Arguments | None]] = {
            RetrieveOperation: self._retrieve_arguments,
            AggregateOperation: self._aggregate_arguments,
            GrowthOperation: self._growth_arguments,
            CompareOperation: self._compare_arguments,
            SumOfOperation: self._sum_of_arguments,
            RankOperation: self._rank_arguments,
            ShareOfOperation: self._divided_arguments,
            QuotientOfOperation: self._quotient_of_arguments,
            JoinOperation: self._join_arguments,
            FilterOperation: self._filter_arguments,
        }
        return writers[type(operation)](operation)

    def _retrieve_arguments(self, operation: RetrieveOperation) -> Arguments | None:
        """Write `spec_id` and `stat_vars` for a family.

        `stat_vars` is the source's `stat_var_reading`: `sum` asks apis
        to sum the family's members into one series, `separate` keeps one
        per member. It sits outside the definition's identity, so it
        re-mints nothing.

        `breakdown` is the requirement's code system at the level
        `harness.pipeline.compilation.shapes.breakdown_level` sets from the codes the source
        names: apis sums the family within each code rolled up to that level,
        so the frame carries one series per code under the family's own ref.

        `place_types` is written for a retrieval a place-level filter reads
        (`_read_by_level_filter`): it adds the type column for the role that
        filter keeps at one level. So it is for one a sum over it leaves a place out of
        (`_places_left_out`), since dfo-apis tells a place from the regions whose figures
        hold it by that column. A flow rendering includes both parties'
        type columns and their kinds. Rendering only, so it re-mints nothing
        either.

        `without_party_totals` is written for every flow retrieval (a source
        with a flow role column among its stated or open entity axes). A flow
        side its source leaves open holds single parties and group totals of
        them, so the frame of a flow retrieval holds each open side's parties
        without their group totals, for every verb that reads it. It names a
        frame of its own, and re-mints no definition.

        No `scope` is written, even when the source resolves more entities
        than the requirement names. `get_data`'s contract is that any scope
        re-mints the definition under a new identity, and the executor's
        drift check refuses a manifest whose identity differs from the
        approved source's -- so a scoped retrieval would fail its own
        approval on every run. A source wider than its requirement is
        instead reported by `_check_source_width` where an operation would
        pool the surplus.
        """
        source = self.sources.get(operation.id)
        if source is None:
            return None
        args: dict[str, JsonValue] = {"spec_id": source.spec_id}
        if source.stat_var_reading is not None:
            args["stat_vars"] = source.stat_var_reading.value
        requirement = self.requirements.get(operation.requirement_id)
        if isinstance(requirement, DatasetRequirement) and requirement.breakdown is not None:
            # `_check_breakdown` refuses a source whose level is unknown.
            level = breakdown_level(
                requirement.breakdown, source, left_out=self.left_out.get(requirement.id, ())
            )
            args["breakdown"] = {
                "code_system": BREAKDOWN_CODE_SYSTEMS[requirement.breakdown.dimension],
                "level": requirement.breakdown.level if level is None else level,
            }
        if self._read_by_level_filter(operation.id) or self._places_left_out(operation):
            args["place_types"] = True
        if cuts_party_totals(source):
            args["without_party_totals"] = True
        return args, {}

    def _read_by_level_filter(self, retrieve_id: str) -> bool:
        """Whether a filter keeping one level of place reads `retrieve_id`, directly or through other filters."""
        return any(
            isinstance(operation, FilterOperation)
            and keeps_one_level(operation.predicates)
            and self._through_filters(operation.input) == retrieve_id
            for operation in self.operations.values()
        )

    def _places_left_out(self, retrieve: RetrieveOperation) -> bool:
        """Whether a sum over `retrieve`, directly or through other steps, leaves out a
        member of the places its measure is about."""
        resolved = self.shapes.get(retrieve.id)
        roles = [
            role_named(resolved.columns, one.role)
            for one in self.left_out.get(retrieve.requirement_id, ())
            if resolved is not None
        ]
        return any(role is not None and role.place for role in roles)

    def _through_filters(self, op_id: str) -> str:
        """The operation `op_id` reads through filters alone: `op_id` itself when it is no filter."""
        seen = set[str]()
        while isinstance(read := self.operations.get(op_id), FilterOperation) and op_id not in seen:
            seen.add(op_id)
            op_id = read.input
        return op_id

    def _aggregate_arguments(self, operation: AggregateOperation) -> Arguments | None:
        """An aggregate's arguments: its `group_by` as literal columns (`_group_columns`),
        the columns `harness.plan.shapes.rules.sides_kept` keeps apart among them, and its
        `leave_out`, the refs of the members it leaves out by the column they sit on
        (`_left_out_nodes`)."""
        resolved = self.shapes.get(operation.input)
        if resolved is None:
            return None
        group_by = _group_columns(
            operation.group_by,
            resolved.columns,
            by=operation.by,
            kept_open=self.kept_open.get(operation.requirement_id, ()),
            left_out_of=[one.role for one in operation.without],
        )
        args: dict[str, JsonValue] = {
            "aggregation": operation.reduction.value,
            "group_by": list(group_by),
        }
        if operation.without:
            left_out = self._left_out_nodes(operation)
            if left_out is None:
                return None
            args["leave_out"] = [
                {"column": column, "values": [node.ref for node in nodes]}
                for column, nodes in left_out.items()
            ]
        return args, {"frame_ref": _frame_from(operation.input)}

    def _growth_arguments(self, operation: GrowthOperation) -> Arguments | None:
        columns = self._columns_of(operation.input)
        if columns is None:
            return None
        args: dict[str, JsonValue] = {
            "window_start": str(operation.window_start),
            "window_end": str(operation.window_end),
            "entity_by": list(columns),
        }
        if operation.change is not GrowthChange.RELATIVE:
            args["change"] = operation.change.value
        if operation.rolling is not None:
            args[ROLLING_PARAMETER] = window_overlay(operation.rolling)
        return args, {"frame_ref": _frame_from(operation.input)}

    def _compare_arguments(self: Build, operation: CompareOperation) -> Arguments | None:
        return self._two_sided_arguments(operation.id, operation.left, operation.right)

    def _two_sided_arguments(self: Build, op_id: str, left: Side, right: Side) -> Arguments | None:
        """The frames and entity bindings of a two-slice verb, `compare` or `sum_of`."""
        args: dict[str, JsonValue] = {}
        bindings = {"frame_ref": _frame_from(left.input)}
        if right.input != left.input:
            bindings["right_frame_ref"] = _frame_from(right.input)
        for parameter, side in (("left_entity", left), ("right_entity", right)):
            if side.entity is None:
                continue
            resolved = self._side_entity(op_id, side)
            if resolved is None:
                return None
            args[parameter] = {resolved.role: resolved.ref}
        return args, bindings

    def _sum_of_arguments(self: Build, operation: SumOfOperation) -> Arguments | None:
        """`_compare_arguments`' sides, plus each side's unit pin (`_unit_pins`).

        analysis-mcp checks the two resolved units agree whether or not a
        side is pinned.
        """
        built = self._two_sided_arguments(operation.id, operation.left, operation.right)
        if built is None:
            return None
        args, bindings = built
        args.update(
            self._unit_pins((("left_unit", operation.left), ("right_unit", operation.right)))
        )
        return args, bindings

    def _unit_pins(self: Build, sides: Sequence[tuple[str, Side]]) -> dict[str, JsonValue]:
        """Each side's unit parameter, pinned to the unit ref its fetched frame declares
        (`frame_unit`).

        A pin narrows a side to the rows in that unit, so a frame holding
        several units is read in the one its source resolved, and only a unit
        ref says that ahead. A side bound to a unit by request is left
        unpinned. Its frame is converted to one unit, which its cells state
        with whose prices deflated it (`deflation_basis`), a fact of the
        conversion the request does not carry. So is a side whose source
        declares no unit, whose frame unit cannot be known ahead, or whose
        frame is in a composed unit. analysis-mcp pairs the units each side
        resolves to either way (`cross_frame_unit_mismatch`).
        """
        pins: dict[str, JsonValue] = {}
        for parameter, side in sides:
            unit = self._side_unit(side.input)
            if isinstance(unit, str):
                pins[parameter] = unit
        return pins

    def _divided_arguments(
        self: Build, operation: ShareOfOperation | QuotientOfOperation
    ) -> Arguments | None:
        """The frames, entity bindings and keys of a dividing verb, `share_of` or `quotient_of`."""
        args: dict[str, JsonValue] = {}
        bindings = {"frame_ref": _frame_from(operation.numerator.input)}
        if operation.denominator.input != operation.numerator.input:
            bindings["denominator_frame_ref"] = _frame_from(operation.denominator.input)
        for parameter, side in (
            ("numerator_entity", operation.numerator),
            ("denominator_entity", operation.denominator),
        ):
            if side.entity is None:
                continue
            resolved = self._side_entity(operation.id, side)
            if resolved is None:
                return None
            args[parameter] = {resolved.role: resolved.ref}
        keyed = self._key_arguments(operation)
        if keyed is None:
            return None
        args.update(keyed)
        return args, bindings

    def _quotient_of_arguments(self: Build, operation: QuotientOfOperation) -> Arguments | None:
        """`_divided_arguments`, plus each side's unit pin (`_unit_pins`).

        The two pins may differ: a quotient takes any pair of units and
        composes the result's from them.
        """
        built = self._divided_arguments(operation)
        if built is None:
            return None
        args, bindings = built
        args.update(
            self._unit_pins(
                (
                    ("numerator_unit", operation.numerator),
                    ("denominator_unit", operation.denominator),
                )
            )
        )
        return args, bindings

    def _key_arguments(
        self, operation: ShareOfOperation | QuotientOfOperation
    ) -> dict[str, JsonValue] | None:
        """`numerator_by`/`denominator_by`, keyed by name so canonicalisation cannot mispair them.

        Resolves the literal column each side's key (`keyed_axes`) names
        from that side's own resolved shape; `None` when a lookup fails,
        which `_check_key_axes` has already reported as `SHARE_KEY_UNKNOWN`.
        An un-keyed numerator writes neither argument. A denominator read
        whole writes no `denominator_by`, so every key divides by its one
        total, the engine's own default.
        """
        numerator_axis, denominator_axis = keyed_axes(operation)
        if numerator_axis is None:
            return {}
        numerator_role = self._key_column(operation.numerator, numerator_axis)
        if numerator_role is None:
            return None
        keyed: dict[str, JsonValue] = {"numerator_by": [numerator_role.column]}
        if denominator_axis is not None:
            denominator_role = self._key_column(operation.denominator, denominator_axis)
            if denominator_role is None:
                return None
            keyed["denominator_by"] = {numerator_role.column: denominator_role.column}
        return keyed

    def _key_column(self, side: Side, axis: str) -> ResolvedRole | None:
        """The column of `side`'s own frame that `axis` names, or `None` when it carries none."""
        resolved = self.shapes.get(side.input)
        return None if resolved is None else role_named(resolved.columns, axis)

    def _side_entity(self: Build, op_id: str, side: Side) -> ResolvedEntity | None:
        """Resolve `side.entity` on the frame the side reads, or `None` if no argument can be built for it.

        Only called once `side.entity is not None`. Reports the issue that
        stops it (`_frame_entity`); a name no requirement behind the frame
        states is already `unknown_entity` from `_check_side`.
        """
        assert side.entity is not None
        found = self._frame_entity(op_id, side.input, side.entity)
        if isinstance(found, CompileIssue):
            self.issues.append(found)
            return None
        if found is None:
            return None
        if len(found) > 1:
            self._issue(
                CompileIssueCode.ENTITY_AMBIGUOUS,
                f"operation {op_id!r} names {side.entity!r} on a side, a set whose members "
                f"{[member.label for member in found]!r} are each a series of their own, and "
                "a side reads one; filter the frame to the set and aggregate it by period "
                "first",
                operation_id=op_id,
            )
            return None
        return found[0]

    def _rank_arguments(self, operation: RankOperation) -> Arguments | None:
        upstream = self.shapes.get(operation.input)
        if upstream is None:
            return None
        column = axis_column(upstream.columns, operation.axis)
        if column is None:
            # Already reported: `RANK_AXIS_REQUIRED` (several roles, none
            # named) or `INPUT_SHAPE_UNSUPPORTED` (an axis naming nothing
            # the input carries).
            return None
        args: dict[str, JsonValue] = {
            "rank_by": [column.column],
            "ascending": operation.direction is RankDirection.LOWEST_FIRST,
        }
        if operation.reduction is not None:
            args["aggregation"] = operation.reduction.value
        if operation.window_start is not None:
            args["window_start"] = str(operation.window_start)
        if operation.window_end is not None:
            args["window_end"] = str(operation.window_end)
        if operation.per_period:
            args["per_period"] = True
        if operation.limit is not None:
            args["limit"] = operation.limit
        if operation.rolling is not None:
            args[ROLLING_PARAMETER] = window_overlay(operation.rolling)
        return args, {"frame_ref": _frame_from(operation.input)}

    def _join_arguments(self, operation: JoinOperation) -> Arguments | None:
        """Write every key explicitly, as `join_keys` in the left frame's names and `right_keys` mapping each to the right's.

        One key per `harness.plan.shapes.rules.join_key_pairs` pair of the two sides'
        resolved roles, the rule `harness.pipeline.compilation.shapes` refuses a join with none
        on. Written for a same-name key too, so analysis-mcp matches exactly
        the pairs that rule checked.
        """
        left = self.shapes.get(operation.left)
        right = self.shapes.get(operation.right)
        if left is None or right is None:
            return None
        columns = [
            (left_role.column, right_role.column)
            for left_role, right_role in join_key_pairs(left.columns, right.columns)
        ]
        if not columns:
            # Already reported: `INPUT_SHAPE_UNSUPPORTED` from the same rule.
            return None
        args: dict[str, JsonValue] = {
            "join_keys": [left for left, _ in columns],
            "right_keys": dict(columns),
        }
        bindings = {
            "frame_ref": _frame_from(operation.left),
            "right_frame_ref": _frame_from(operation.right),
        }
        return args, bindings

    def _filter_arguments(self: Build, operation: FilterOperation) -> Arguments | None:
        predicates: list[JsonValue] = []
        for predicate in operation.predicates:
            if isinstance(predicate, ValueThreshold):
                predicates.append(
                    {
                        "kind": "ordered_threshold",
                        "column": VALUE_COLUMN,
                        "op": predicate.op,
                        "value": predicate.value,
                    }
                )
            elif isinstance(predicate, PeriodThreshold):
                threshold: dict[str, JsonValue] = {
                    "kind": "ordered_threshold",
                    "column": TIME_PERIOD_COLUMN,
                    "op": predicate.op,
                    "value": str(predicate.year),
                }
                if predicate.rolling is not None:
                    threshold[ROLLING_PARAMETER] = rolling_ref(predicate.rolling)
                predicates.append(threshold)
            elif isinstance(predicate, PeriodIn):
                # An annual frame labels each row with its year as `YYYY`.
                predicates.append(
                    {
                        "kind": "category_match",
                        "column": TIME_PERIOD_COLUMN,
                        "values": [str(year) for year in predicate.years],
                    }
                )
            elif isinstance(predicate, PlaceLevel):
                column = self._place_level_column(operation, predicate)
                if column is None:
                    return None
                predicates.append(
                    {
                        "kind": "place_level",
                        "column": type_column(column),
                        "level": predicate.level.value,
                        **({"strict": True} if predicate.strict else {}),
                    }
                )
            elif isinstance(predicate, MemberIn):
                nodes = self._kept_nodes(operation, predicate)
                if nodes is None:
                    return None
                predicates += [
                    {
                        "kind": "category_match",
                        "column": column,
                        "values": [node.ref for node in members],
                    }
                    for column, members in nodes.items()
                ]
            else:
                written = self._entity_in_argument(operation, predicate)
                if written is None:
                    return None
                predicates.append(written)
        args: dict[str, JsonValue] = {"predicates": predicates}
        if rolls(operation):
            # The population every rolling step carries is written in `_build_steps`.
            args[ROLLING_PARAMETER] = {}
        return args, {"frame_ref": _frame_from(operation.input)}

    def _place_level_column(self, operation: FilterOperation, predicate: PlaceLevel) -> str | None:
        """The input role whose type column a place-level predicate reads (`level_roles`)."""
        resolved = self.shapes.get(operation.input)
        if resolved is None:
            return None
        candidates = level_roles(predicate, resolved.columns)
        if len(candidates) != 1:
            named = predicate.role or "an omitted role"
            self._issue(
                CompileIssueCode.INPUT_SHAPE_UNSUPPORTED,
                f"operation {operation.id!r} has a place_level filter for {named!r}, which "
                f"resolves to {len(candidates)} role columns; state one role",
                operation_id=operation.id,
            )
            return None
        return candidates[0].column

    def _entity_in_argument(
        self: Build, operation: FilterOperation, predicate: EntityIn
    ) -> dict[str, JsonValue] | None:
        columns: set[str] = set()
        refs: list[JsonValue] = []
        for name in predicate.names:
            found = self._frame_entity(operation.id, operation.input, name, role=predicate.role)
            if not isinstance(found, tuple):
                # Unknown, ambiguous, unresolved or on no column of the
                # frame -- already reported by `_check_filter`.
                return None
            for member in found:
                columns.add(member.role)
                if member.ref not in refs:
                    refs.append(member.ref)
        if len(columns) > 1:
            self._issue(
                CompileIssueCode.ENTITY_AMBIGUOUS,
                f"operation {operation.id!r} names entities resolving to different role columns "
                f"{sorted(columns)!r}",
                operation_id=operation.id,
            )
            return None
        (column,) = columns
        return {"kind": "category_match", "column": column, "values": refs}

    def _frame_entity(
        self: Build, op_id: str, input_id: str, name: str, *, role: str | None = None
    ) -> tuple[ResolvedEntity, ...] | CompileIssue | None:
        """Resolve `name` to the entities it names on the frame at `input_id`, one role column.

        Each requirement behind the frame's role columns that states `name`
        (`_named_behind`), under `role` when the operation gives one,
        resolves it against its own source (`_stated_entity`): one entity,
        or a named set's members. So a name on a keyed `share_of`
        or `quotient_of` result resolves on that result's key column, through
        the requirement and source the column came from.

        Returns the issue that stops it, for the caller to report once:
        `entity_ambiguous` when a requirement states `name` under several
        roles and `role` does not narrow it to one, or two requirements
        resolve it differently; `entity_unresolved` when the source does not
        resolve it; `entity_not_on_frame` when it resolves under a column the
        frame does not carry, as a donor does on a result keyed by recipient.
        `None` when no requirement behind the frame states `name`, which
        `_check_names_known` reports as `unknown_entity`, or when the frame's
        requirements cannot be read.
        """
        resolved = self.shapes.get(input_id)
        found: dict[tuple[tuple[str, str], ...], tuple[ResolvedEntity, ...]] = {}
        for source, requirement in self._named_behind(input_id) or ():
            members = self._stated_entity(op_id, name, role, source, requirement)
            if isinstance(members, CompileIssue):
                return members
            if members is not None:
                found[tuple(sorted((one.role, one.ref) for one in members))] = members
        if resolved is None or not found:
            return None
        if len(found) > 1:
            return CompileIssue(
                code=CompileIssueCode.ENTITY_AMBIGUOUS,
                reason=f"operation {op_id!r} names entity {name!r}, which the requirements "
                f"behind {input_id!r} resolve differently {sorted(found)!r}; say which",
                operation_id=op_id,
            )
        (members,) = found.values()
        column = members[0].role
        carried = [one.column for one in resolved.columns]
        if column not in carried:
            return CompileIssue(
                code=CompileIssueCode.ENTITY_NOT_ON_FRAME,
                reason=f"operation {op_id!r} names entity {name!r}, which its source holds "
                f"under column {column!r}, and the frame it reads from {input_id!r} "
                f"carries {carried!r}: that frame holds no series per {column!r} to "
                "pick one from",
                operation_id=op_id,
            )
        return members

    def _stated_entity(
        self,
        op_id: str,
        name: str,
        role: str | None,
        source: SelectedSource,
        requirement: DatasetRequirement,
    ) -> tuple[ResolvedEntity, ...] | CompileIssue | None:
        """The entities of `source` that the entity `requirement` states as `name` names, for `_frame_entity`.

        One entity, or a named set's members on its role column
        (`harness.pipeline.evidence.entities.named_members`). `None` when `requirement`
        states no such entity, under `role` when one is given.
        """
        candidates = entities_named(requirement, name, role)
        if not candidates:
            return None
        if len(candidates) > 1:
            return CompileIssue(
                code=CompileIssueCode.ENTITY_AMBIGUOUS,
                reason=f"operation {op_id!r} names entity {name!r}, which requirement "
                f"{requirement.id!r} names under several roles "
                f"{[c.role for c in candidates]!r}; say which",
                operation_id=op_id,
                requirement_id=requirement.id,
            )
        members = named_members(candidates[0], source)
        if not members:
            return CompileIssue(
                code=CompileIssueCode.ENTITY_UNRESOLVED,
                reason=f"operation {op_id!r} names entity {name!r}, which source "
                f"{source.spec_id} does not resolve, so no entity argument can be written",
                operation_id=op_id,
            )
        return members


def _frame_from(op_id: str) -> Binding:
    return Binding(from_step=op_id, output=ArtifactKind.FRAME_REF)


def _group_columns(
    group_by: Sequence[GroupBy],
    roles: Sequence[ResolvedRole],
    *,
    by: str | None = None,
    kept_open: Collection[str] = (),
    left_out_of: Collection[str] = (),
) -> list[str]:
    """`group_by` written as literal columns: those of `roles` that `sides_kept` keeps for
    `ENTITY`, the breakdown's alone for `BREAKDOWN`, the frame's own period column for
    `PERIOD`. The aggregate sums every column left out."""
    columns: list[str] = []
    for key in group_by:
        if key is GroupBy.PERIOD:
            new = [TIME_PERIOD_COLUMN]
        elif key is GroupBy.BREAKDOWN:
            new = [role.column for role in roles if role.breakdown]
        else:
            kept = sides_kept(roles, by=by, kept_open=kept_open, left_out_of=left_out_of)
            new = [role.column for role in kept]
        columns.extend(column for column in new if column not in columns)
    return columns
