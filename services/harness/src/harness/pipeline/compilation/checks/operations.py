"""`OperationChecks`: the checks on each operation and the inputs it reads."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from common.apis.definition_roles import axis_of

from harness.pipeline.compilation.issues import CompileIssue, CompileIssueCode
from harness.pipeline.compilation.readings import (
    SINGLE_INPUT,
    ComposedUnit,
    Ratio,
    Upstream,
    _PerRowUnit,
    axis_phrases,
    denoted_unit,
    frame_unit,
)
from harness.pipeline.compilation.shapes import (
    ResolvedRole,
    ResolvedShape,
    operation_inputs,
    retrieved_with_a_fixed_end,
    rolls,
)
from harness.pipeline.compilation.state import BuildBase
from harness.pipeline.compilation.unit_pairs import paired_sides
from harness.plan.model.keys import keyed_axes, roles_apart
from harness.plan.model.plan import answering_results, authored, stated_names, unknown_names
from harness.plan.model.requirements import DatasetRequirement, Unit
from harness.plan.search.families import (
    FamilyOverlap,
    entity_scopes_disjoint,
    family_overlap,
)
from harness.plan.shapes.roles import window_outside
from harness.plan.shapes.rules import ValueKind, role_named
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
    EvidenceIssue,
    EvidenceIssueCode,
    GroupBy,
    MemberIn,
    Period,
    Severity,
)

if TYPE_CHECKING:
    from harness.pipeline.compilation.compile import Build


class OperationChecks(BuildBase):
    def _check_operations(self: Build) -> None:
        for operation in self.operations.values():
            self._check_sides_read(operation)
            if isinstance(operation, RetrieveOperation):
                continue
            if isinstance(operation, AggregateOperation):
                self._check_aggregate(operation)
            elif isinstance(operation, GrowthOperation):
                self._check_growth(operation)
            elif isinstance(operation, CompareOperation):
                self._check_two_sided(
                    operation.id,
                    operation.left,
                    operation.right,
                    any_units=paired_sides(operation) is None,
                )
            elif isinstance(operation, SumOfOperation):
                self._check_two_sided(
                    operation.id,
                    operation.left,
                    operation.right,
                    any_units=paired_sides(operation) is None,
                )
                self._check_sum_of(operation)
            elif isinstance(operation, RankOperation):
                self._check_rank(operation)
            elif isinstance(operation, ShareOfOperation):
                self._check_two_sided(
                    operation.id,
                    operation.numerator,
                    operation.denominator,
                    keyed=keyed_axes(operation),
                    any_units=paired_sides(operation) is None,
                )
                self._check_key_axes(operation)
                if not self._check_left_out_of_both(operation):
                    self._check_share_holds_part(operation)
                self._check_ratio_sides(operation)
            elif isinstance(operation, QuotientOfOperation):
                self._check_two_sided(
                    operation.id,
                    operation.numerator,
                    operation.denominator,
                    keyed=keyed_axes(operation),
                    any_units=paired_sides(operation) is None,
                )
                self._check_key_axes(operation)
                self._check_quotient_parts(operation)
                self._check_ratio_sides(operation)
            elif isinstance(operation, JoinOperation):
                self._check_join_keys_overlap(operation)
                self._check_join_keys_unique(operation)
            else:
                self._check_filter(operation)
            self._check_rolling_reads_open_periods(operation)

    def _check_sides_read(self, operation: Operation) -> None:
        """Report `MEMBERS_NOT_READ` for each side of a flow `operation` reads a row per
        member of (`roles_apart`), or lists as an answer (`answering_results`), that the sum read
        for it drops (`_drops`): the frame has no such column."""
        output = self.shapes.get(operation.id)
        inputs = [self.shapes.get(input_id) for input_id in operation_inputs(operation)]
        if output is None or None in inputs:
            return
        roles: tuple[ResolvedRole, ...] = roles_apart(
            operation,
            output=output.columns,
            inputs=[shape.columns for shape in inputs if shape is not None],
        )
        if operation.id in {
            self.satisfied_by.get(one) for one in answering_results(authored(self.plan))
        }:
            roles += tuple(role for role in output.columns if role.open)
        for role in dict.fromkeys(roles):
            if axis_of(role.column) in ("origin", "destination") and self._drops(role):
                self._issue(
                    CompileIssueCode.MEMBERS_NOT_READ,
                    f"operation {operation.id!r} needs a row per {role.role}, and the sum read "
                    f"for {role.requirement_id!r} adds every {role.role} together, since its "
                    "source's definition does not open that side; read that side member by "
                    "member",
                    operation_id=operation.id,
                    requirement_id=role.requirement_id,
                )

    def _check_rolling_reads_open_periods(self, operation: Operation) -> None:
        """Report `ROLLING_NEEDS_OPEN_PERIOD` for a rolling operation over a dataset with a fixed end.

        A dataset retrieved over fixed years never holds a later one, so a
        period that follows the newest data would stop at the plan's own end
        year. `harness.plan.model.plan` refuses such a plan. This check covers a translation
        whose operation rolls where its requirement does not, and an
        approved source whose identity's `requested_window` states an end
        year, as Search may answer "since 2015" with one. A window of kind
        `all`, or a range with no end year, reaches every later year.
        """
        if not rolls(operation):
            return
        for requirement_id in sorted(self._root_requirement_ids(operation.id)):
            requirement = self.requirements.get(requirement_id)
            if not isinstance(requirement, DatasetRequirement):
                continue
            if not retrieved_with_a_fixed_end(requirement, self._source_of(requirement_id)):
                continue
            self._issue(
                CompileIssueCode.ROLLING_NEEDS_OPEN_PERIOD,
                f"operation {operation.id!r} states a period that follows the newest data, "
                f"over requirement {requirement.id!r}, retrieved with a fixed end year",
                operation_id=operation.id,
                requirement_id=requirement.id,
            )

    def _check_growth(self, operation: GrowthOperation) -> None:
        """Report `WINDOW_OUTSIDE_PERIOD` for a window reaching past the years its input holds.

        The input's shape holds them. A retrieval's years start at its
        dataset's first year on record for a whole-history read, as the plan's
        shape rule reads it (`harness.plan.shapes.roles.window_outside`).
        """
        requirement = self._requirement_upstream(operation.input)
        upstream = self.shapes.get(operation.input)
        if requirement is None or upstream is None:
            return
        window = Period(start=operation.window_start, end=operation.window_end)
        outside = window_outside(upstream.shape, window)
        if outside is not None:
            self._issue(
                CompileIssueCode.WINDOW_OUTSIDE_PERIOD,
                f"operation {operation.id!r}'s {outside}",
                operation_id=operation.id,
                requirement_id=requirement.id,
            )

    def _check_aggregate(self, operation: AggregateOperation) -> None:
        self._left_out_nodes(operation, report=True)
        if GroupBy.ENTITY not in operation.group_by:
            return
        source = self._source_upstream(operation.input)
        if source is not None and not source.entities and not self._states_across(operation.input):
            self._issue(
                CompileIssueCode.ENTITY_UNRESOLVED,
                f"operation {operation.id!r} groups by entity, but source {source.spec_id} "
                "resolves no entity columns to group by",
                operation_id=operation.id,
            )

    def _check_sum_of(self, operation: SumOfOperation) -> None:
        """Report a sum whose sides could count one flow twice, or add different units.

        Each side is read as the full set of retrievals its shape rests on,
        so a side that is itself a sum is checked through to its sources.
        `SUM_SIDES_OVERLAP` when a source behind one side reads the same
        definition as a source behind the other, they elected a StatVar
        in common, or one's StatVar family holds the other's, and the
        parties they bind do not keep their figures apart: the sum would add
        some values to themselves. Two parties of which one holds the other, Africa
        and Kenya, are two figures, and dfo-apis warns on the sum
        (`places_or_donors_overlap`). Where the two identities cannot show the
        families apart (`harness.plan.search.families.family_overlap`), the sum
        compiles with a warning, which the plan card states, and dfo-apis decides
        when it builds it. Whether two
        distinct sources are additive is a methodological fact the plan's
        decisions state, not one code can check. `SUM_UNITS_DIFFER` when the
        dataset requirements behind the sum are not all in the unit one of them
        states, one stating none being in its source's (`denoted_unit`): the
        currency and price basis sit in the StatVar's identity, where analysis-mcp's
        own unit check does not see them.
        """
        left_roots = self._root_requirement_ids(operation.left.input)
        right_roots = self._root_requirement_ids(operation.right.input)
        found = {
            shared
            for left_id in left_roots
            for right_id in right_roots
            if (shared := self._sources_overlap(left_id, right_id)) is not None
        }
        if overlaps := sorted(what for overlap, what in found if overlap is FamilyOverlap.NESTED):
            self._issue(
                CompileIssueCode.SUM_SIDES_OVERLAP,
                f"operation {operation.id!r} adds two sides that both read "
                f"{'; '.join(overlaps)}, so the sum would count those values twice",
                operation_id=operation.id,
            )
        if undecided := sorted(
            what for overlap, what in found if overlap is FamilyOverlap.UNDECIDED
        ):
            self.warnings.append(
                EvidenceIssue(
                    code=EvidenceIssueCode.SUM_OVERLAP_UNDECIDED,
                    severity=Severity.WARNING,
                    requirement_id=operation.requirement_id,
                    detail=f"it adds {'; '.join(undecided)}, which may hold some of the same "
                    "amounts, so the sum could count those twice",
                )
            )
        roots = [
            requirement
            for requirement_id in sorted({*left_roots, *right_roots})
            if isinstance(requirement := self.requirements.get(requirement_id), DatasetRequirement)
        ]
        units = {requirement.unit or self._served_unit(requirement.id) for requirement in roots}
        if len(units) > 1 and any(requirement.unit is not None for requirement in roots):
            stated = ", ".join(
                f"requirement {requirement.id!r} ({_unit_words(requirement)})"
                for requirement in roots
            )
            self._issue(
                CompileIssueCode.SUM_UNITS_DIFFER,
                f"operation {operation.id!r} adds {stated}; a sum needs every side in one "
                "currency and price basis",
                operation_id=operation.id,
            )

    def _served_unit(self, requirement_id: str) -> Unit | None:
        """The unit the source selected for `requirement_id` denotes."""
        source = self._source_of(requirement_id)
        return denoted_unit(source) if source is not None else None

    def _sources_overlap(self, left_id: str, right_id: str) -> tuple[FamilyOverlap, str] | None:
        """How the sources two requirements' retrievals selected overlap, and what they read.

        Nothing when the parties they bind keep their figures apart
        (`harness.plan.search.families.entity_scopes_disjoint`), whatever StatVars they share.

        `NESTED` when they share a definition or one family holds the other, and
        `UNDECIDED` when their identities cannot show the families apart
        (`harness.plan.search.families.family_overlap`).
        """
        left = self._source_of(left_id)
        right = self._source_of(right_id)
        if left is None or right is None or entity_scopes_disjoint(left, right):
            return None
        if left.spec_id == right.spec_id:
            return FamilyOverlap.NESTED, f"definition {left.spec_id}"
        families = f"the StatVar families of definitions {left.spec_id} and {right.spec_id}"
        match overlap := family_overlap(left, right):
            case FamilyOverlap.DISJOINT:
                return None
            case FamilyOverlap.NESTED:
                return overlap, f"{families}, one of which holds the other"
            case FamilyOverlap.UNDECIDED:
                return overlap, families

    def _check_rank(self: Build, operation: RankOperation) -> None:
        source = self._source_upstream(operation.input)
        if source is not None and not source.entities and not self._states_across(operation.input):
            self._issue(
                CompileIssueCode.ENTITY_UNRESOLVED,
                f"operation {operation.id!r} ranks entities, but source {source.spec_id} "
                "resolves no entity columns to rank by",
                operation_id=operation.id,
            )
        upstream = self.shapes.get(operation.input)
        if upstream is not None and operation.axis is None and len(upstream.shape.roles) > 1:
            names = axis_phrases(upstream.columns)
            self._issue(
                CompileIssueCode.RANK_AXIS_REQUIRED,
                f"operation {operation.id!r} ranks a frame carrying several roles {names!r} and "
                "names no axis; say which one to rank on",
                operation_id=operation.id,
            )
        if operation.reduction is not None or upstream is None:
            return
        several = _roles_several(operation, upstream)
        if several:
            self._issue(
                CompileIssueCode.RANK_REDUCTION_REQUIRED,
                f"operation {operation.id!r} ranks {operation.input!r}, whose "
                f"{', '.join(map(repr, several))} also holds several parties; each entity holds "
                "one row per party there in each period, so it has no single value to rank on "
                "without a reduction",
                operation_id=operation.id,
                requirement_id=operation.requirement_id,
            )
            return
        unkept = self._open_axes_unkept(operation.input, upstream)
        if unkept:
            columns = ", ".join(repr(axis.column) for axis in unkept)
            self._issue(
                CompileIssueCode.RANK_REDUCTION_REQUIRED,
                f"operation {operation.id!r} ranks {operation.input!r}, whose source also "
                f"leaves {columns} open over several members, a party the plan neither names "
                "nor states in `across`; each entity holds one row per member of it in each "
                "period, so it has no single value to rank on without a reduction",
                operation_id=operation.id,
                requirement_id=operation.requirement_id,
            )

    def _check_ratio_sides(self: Build, operation: ShareOfOperation | QuotientOfOperation) -> None:
        """Report `FRAME_UNIT_UNBOUND` for the first side of a `share_of` or `quotient_of`
        that holds a ratio already (`_ratio_held`): a share, or a relative growth in
        `RELATIVE_CHANGE_UNIT` or a change of one. Neither is an amount to
        divide, so analysis-mcp refuses it as a `quotient_of` side
        (`quotient_of_side_unit_unsupported`), the harness refuses it as a `share_of`
        side, and no operation computes the share or quotient from it. A source that
        publishes its values in per cent is an amount here, as analysis-mcp reads it.

        A side whose value kind is `ValueKind.RATIO`, a share or a relative growth,
        is refused by its shape already (`harness.plan.shapes.rules.rejects`), so this reports
        the sides the shape does not show to hold a ratio: an absolute change of a
        share or of a growth rate, or a sum with such a side (`_ratio_held`).
        """
        sides = (("numerator", operation.numerator), ("denominator", operation.denominator))
        for name, side in sides:
            resolved = self.shapes.get(side.input)
            if resolved is None or resolved.shape.value is ValueKind.RATIO:
                continue
            ratio = self._ratio_held(side.input)
            if ratio not in (Ratio.SHARE, Ratio.CHANGE):
                continue
            unit = self._side_unit(side.input)
            # A ratio is read from its unit (`_ratio_held`), so it has one.
            assert not isinstance(unit, ComposedUnit | _PerRowUnit)
            tool = operation.kind.value
            self._issue(
                CompileIssueCode.FRAME_UNIT_UNBOUND,
                f"operation {operation.id!r} takes its {name} from {side.input!r}, in "
                f"{self._unit_words(side.input, unit)}, a ratio already. {tool} divides an "
                "amount, so no operation computes this from that side; divide the measured "
                "series it was computed from",
                operation_id=operation.id,
            )
            return

    def _check_quotient_parts(self, operation: QuotientOfOperation) -> None:
        """Report `FRAME_UNIT_UNBOUND` for a side that has no part in a composed unit.

        A quotient's unit names each side by its unit or, for a side that
        declares none, by its StatVar. A `sum_of` result carries a StatVar of
        its own that no graph node or stored definition names, so a sum of
        two unit-less sources has neither, and analysis-mcp refuses it
        (`quotient_of_side_unit_unsupported`). The sum is found through any
        single-input chain the side reads it by, and is unit-less when every
        source behind it declares no unit (`frame_unit`). A sum whose
        sources declare a unit, or whose unit cannot be known ahead, is left
        to analysis-mcp.

        The other sides with no part, a share, a relative growth, a quotient
        and a rank position, are refused by their value kind
        (`harness.plan.shapes.rules.rejects`).
        """
        sides = (("numerator", operation.numerator), ("denominator", operation.denominator))
        for name, side in sides:
            summed = self._sum_behind(side.input)
            if summed is None:
                continue
            sources = [self._source_of(root) for root in self._root_requirement_ids(summed)]
            if not sources or any(
                source is None or frame_unit(source) is not None for source in sources
            ):
                continue
            self._issue(
                CompileIssueCode.FRAME_UNIT_UNBOUND,
                f"operation {operation.id!r} takes its {name} from the sum {summed!r}, whose "
                "sources declare no unit. quotient_of names a unit-less side by its StatVar, "
                "and a sum has none a reader could name, so no operation computes this from "
                "these sources",
                operation_id=operation.id,
            )

    def _sum_behind(self, op_id: str) -> str | None:
        """The `sum_of` whose result `op_id` reads, itself or through single-input operations."""
        return self._behind(op_id, SumOfOperation)

    def _behind(self, op_id: str, kind: type[Operation]) -> str | None:
        """The operation of `kind` whose result `op_id` reads, itself or through single-input operations."""
        seen: set[str] = set()
        while op_id not in seen:
            seen.add(op_id)
            operation = self.operations.get(op_id)
            if isinstance(operation, kind):
                return op_id
            if not isinstance(operation, SINGLE_INPUT):
                return None
            op_id = operation.input
        return None

    def _states_across(self, op_id: str) -> bool:
        """Whether the dataset requirement `op_id`'s chain rests on states `across`."""
        requirement = self._requirement_upstream(op_id)
        return requirement is not None and bool(requirement.across)

    def _named_behind(self, op_id: str) -> list[Upstream] | None:
        """The source and dataset requirement behind the entities the frame at `op_id` holds, each once.

        A frame holds entities under the role columns of its own resolved
        shape, and each column carries the requirement it came from
        (`ResolvedRole.requirement_id`). So a keyed `share_of` or
        `quotient_of` result, which rests on two retrievals, answers with its
        numerator's, the side its key column came from. A frame with no role
        column that rests on one retrieval answers with that retrieval's, so
        a name its source does not resolve is still reported against it.
        Empty for a frame with no role column resting on several retrievals:
        it is one series and holds no entity to name.

        `None` when `op_id` has no shape, or a source or dataset requirement
        behind it is missing, each of which an issue already reports.
        """
        resolved = self.shapes.get(op_id)
        if resolved is None:
            return None
        requirement_ids = list(dict.fromkeys(role.requirement_id for role in resolved.columns))
        if not requirement_ids and len(resolved.shape.roots) == 1:
            requirement_ids = list(resolved.shape.roots)
        behind: list[Upstream] = []
        for requirement_id in requirement_ids:
            source = self._source_of(requirement_id)
            requirement = self.requirements.get(requirement_id)
            if source is None or not isinstance(requirement, DatasetRequirement):
                return None
            behind.append((source, requirement))
        return behind

    def _check_names_known(
        self, op_id: str, input_id: str, names: Sequence[str], *, role: str | None = None
    ) -> bool:
        """Report `UNKNOWN_ENTITY` for each of `names` no requirement behind `input_id`'s frame states.

        `role` is the role phrase the names are stated under, when the
        operation gives one: a name the requirement states under another
        role is as unknown as one it does not state. Returns whether every
        name is known, `False` too when the frame's requirements cannot be
        read (`_named_behind`).
        """
        behind = self._named_behind(input_id)
        if behind is None:
            return False
        unknown = unknown_names(names, role, [requirement for _, requirement in behind])
        if not unknown:
            return True
        stated = stated_names([requirement for _, requirement in behind], role)
        under = f" under role {role!r}" if role is not None else ""
        self._issue(
            CompileIssueCode.UNKNOWN_ENTITY,
            f"operation {op_id!r} names {unknown!r}{under}, and the frame it reads from "
            f"{input_id!r} holds none by that name; the entities its requirements state"
            f"{under} are {stated!r}",
            operation_id=op_id,
            requirement_id=behind[0][1].id if len(behind) == 1 else None,
        )
        return False

    def _check_filter(self: Build, operation: FilterOperation) -> None:
        for predicate in operation.predicates:
            if isinstance(predicate, MemberIn):
                self._kept_nodes(operation, predicate, report=True)
            if not isinstance(predicate, EntityIn):
                continue
            if not self._check_names_known(
                operation.id, operation.input, predicate.names, role=predicate.role
            ):
                continue
            for name in predicate.names:
                found = self._frame_entity(operation.id, operation.input, name, role=predicate.role)
                if isinstance(found, CompileIssue):
                    self.issues.append(found)

    def _check_two_sided(
        self: Build,
        op_id: str,
        left: Side,
        right: Side,
        *,
        keyed: tuple[tuple[str, ...], tuple[str, ...]] = ((), ()),
        any_units: bool = False,
    ) -> None:
        """Check the two sides of `op_id` against each other.

        `keyed` is the role phrases each side is keyed by (`keyed_axes`),
        none for a side read whole. `any_units` is for a verb that pairs
        sides in any two units, which skips `_check_frame_units`.

        Two sides over the same rows set a series against itself, as do two
        retrievals of one series (`_side_series`) keeping the same names, unless
        exactly one is keyed and a key of it holds other than one member
        (`_key_members`, empty for an open column): the keyed side then
        keeps each member apart and the other pools them. One side read both
        ways is each member's share of their total
        (`harness.plan.model.requirements.ShareOfRequirement.pools_its_own_axis`), whose pooled
        reading sums exactly the members the keyed reading keeps, so that
        side is checked once, as the keyed side.
        """
        left_req = self._check_side(op_id, left, keyed=keyed[0])
        right_req = left_req if left == right else self._check_side(op_id, right, keyed=keyed[1])
        left_identity, right_identity = (self._side_identity(side) for side in (left, right))
        keyed_sides = [
            [self._key_members(side, axis) for axis in axes]
            for side, axes in zip((left, right), keyed, strict=True)
            if axes
        ]
        pools_apart = len(keyed_sides) == 1 and any(len(held) != 1 for held in keyed_sides[0])
        series = self._side_series(left)
        one_series = (
            left_identity[0] != right_identity[0]
            and series is not None
            and series == self._side_series(right)
        )
        if (
            left_identity[1] == right_identity[1]
            and (left_identity[0] == right_identity[0] or one_series)
            and not pools_apart
        ):
            frame, by_role = left_identity
            read = (
                f"{frame!r} and {right_identity[0]!r}, which read one series ({series[0]})"
                if one_series and series is not None
                else repr(frame)
            )
            names = sorted({name for _, kept in by_role for name in kept})
            kept = repr(names[0]) if len(names) == 1 else repr(names)
            about = f"{kept} of {read}" if names else f"the whole of {read}"
            self._issue(
                CompileIssueCode.DEGENERATE_SIDES,
                f"operation {op_id!r} sets one side against itself: both sides are {about}",
                operation_id=op_id,
            )
            return
        if left.input == right.input:
            # One requirement behind both sides: its period overlaps itself.
            return
        if (
            left_req is not None
            and right_req is not None
            and not left_req.period.overlaps(right_req.period)
        ):
            self._issue(
                CompileIssueCode.PERIODS_DISJOINT,
                f"operation {op_id!r} sets sides against each other whose periods share no year",
                operation_id=op_id,
            )
        if not any_units:
            self._check_frame_units(op_id, left, right)


def _roles_several(operation: RankOperation, read: ResolvedShape) -> list[str]:
    """The columns of `read` other than the one `operation` ranks by that hold several parties.

    Empty for a frame of one role. A rank naming no axis over several roles
    is `RANK_AXIS_REQUIRED`'s, so it gives none here.
    """
    if len(read.shape.roles) < 2 or operation.axis is None:
        return []
    axis = role_named(read.shape.roles, operation.axis)
    if axis is None:
        return []
    return [
        column.column
        for role, column in zip(read.shape.roles, read.columns, strict=True)
        if role is not axis and not role.single
    ]


def _unit_words(requirement: DatasetRequirement) -> str:
    unit = requirement.unit
    if unit is None:
        return "no unit stated"
    if unit.base_year is None:
        return f"{unit.prices} {unit.currency}"
    return f"constant {unit.base_year} {unit.currency}"
