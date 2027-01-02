"""`KeyChecks`: the key axes and join keys a two-sided or joined step matches on."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.compilation.readings import SINGLE_INPUT, axis_phrases
from harness.pipeline.compilation.shapes import (
    ResolvedRole,
    ResolvedShape,
    log_shape_refused,
)
from harness.pipeline.compilation.state import BuildBase
from harness.pipeline.evidence.entities import left_out_node, own_parties, parties_on
from harness.plan.model.keys import keyed_axes
from harness.plan.model.requirements import Entity
from harness.plan.shapes.rules import join_key_pairs, role_named, roles_named
from harness.plan.terms.operations import (
    AggregateOperation,
    FilterOperation,
    JoinOperation,
    QuotientOfOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
)
from harness.plan.terms.records import EntityIn, LeftOut, MemberIn
from harness.plan.terms.workflow import OpenEntityAxis, SelectedSource

if TYPE_CHECKING:
    from harness.pipeline.compilation.compile import Build


class KeyChecks(BuildBase):
    def _open_axes_unkept(self: Build, op_id: str, read: ResolvedShape) -> list[OpenEntityAxis]:
        """The open axes of the retrieval `op_id` reads through filters alone that `read` keeps no
        column of.

        A retrieval returns a row for each member of every open axis, so one outside the kept
        columns, with several members or an uncounted number, repeats each kept entity once per
        member.
        """
        retrieve_id = self._through_filters(op_id)
        source = self.sources.get(retrieve_id)
        if not isinstance(self.operations.get(retrieve_id), RetrieveOperation) or source is None:
            return []
        kept = {role.column for role in read.columns}
        return [
            axis
            for axis in source.open_entity_axes or ()
            if axis.column not in kept and axis.member_count != 1
        ]

    def _check_key_axes(self: Build, operation: ShareOfOperation | QuotientOfOperation) -> None:
        """Report a side whose key cannot resolve to a literal column, or hand an un-keyed or doubly
        keyed division to its check.

        `harness.plan.shapes.rules.rejects` refuses the same fact by role phrase. This states it at
        the column level `_key_arguments` depends on.
        """
        if operation.axis is None:
            self._check_needs_axis(operation)
            return
        self._check_keys_overlap(operation)
        sides = (("numerator", operation.numerator), ("denominator", operation.denominator))
        for (name, side), axis in (
            (side, axis)
            for side, axes in zip(sides, keyed_axes(operation), strict=True)
            for axis in axes
        ):
            resolved = self.shapes.get(side.input)
            if resolved is None or role_named(resolved.columns, axis) is not None:
                continue
            roles = axis_phrases(resolved.columns)
            self._issue(
                CompileIssueCode.SHARE_KEY_UNKNOWN
                if isinstance(operation, ShareOfOperation)
                else CompileIssueCode.QUOTIENT_KEY_UNKNOWN,
                f"operation {operation.id!r} keys its {name} by {axis!r}, which the {name}'s "
                f"own frame does not carry; its roles are {roles!r}",
                operation_id=operation.id,
            )

    def _check_keys_overlap(self: Build, operation: ShareOfOperation | QuotientOfOperation) -> None:
        """Report `KEYS_DISJOINT` when two keyed sides have no entity in common, so the division
        would pair nothing.

        A side whose key column is open, or whose members cannot be read, is left to analysis-mcp.
        """
        for numerator_axis, denominator_axis in zip(*keyed_axes(operation), strict=False):
            numerator = self._key_members(operation.numerator, numerator_axis)
            denominator = self._key_members(operation.denominator, denominator_axis)
            if not numerator or not denominator or numerator.keys() & denominator.keys():
                continue
            self._issue(
                CompileIssueCode.KEYS_DISJOINT,
                f"operation {operation.id!r} divides key by key, and its numerator holds "
                f"{sorted(numerator.values())!r} under {numerator_axis!r} while its denominator "
                f"holds {sorted(denominator.values())!r} under {denominator_axis!r}: no entity is "
                "on both sides, so nothing would be divided",
                operation_id=operation.id,
            )

    def _key_members(self: Build, side: Side, axis: str) -> dict[str, str]:
        role = self._key_column(side, axis)
        return {} if role is None else self._column_members(side.input, role, side=side)

    def _column_members(
        self, op_id: str, role: ResolvedRole, *, side: Side | None = None
    ) -> dict[str, str]:
        """The label of each entity the frame at `op_id` has under `role`'s column, by ref, after
        upstream filters and the entity `side` names.

        Empty when its source is missing. An open column gives only those a filter keeps, and is
        empty without one.
        """
        source = self._role_source(role)
        if source is not None and (kept := self._kept_members(op_id, role)) is not None:
            nodes = [node for one in kept if (node := left_out_node(one, source)) is not None]
            return {node.ref: node.name for node in nodes if node.ref is not None}
        if role.open or source is None:
            return {}
        retained = self._retained_labels(op_id, role)
        if side is not None:
            retained = _narrowed_by_side(side, role, source, retained)
        return {
            entity.ref: entity.label
            for entity in parties_on(source, role.column)
            if entity.label.casefold() in retained
        }

    def _check_join_keys_overlap(self, operation: JoinOperation) -> None:
        """Report `KEYS_DISJOINT` when a join key's two columns have no entity in common.

        analysis-mcp matches a key pair by value, so Kenya on one side matches no row of Uganda on
        the other. An open column, or one whose members cannot be read, is left to it.
        """
        left = self.shapes.get(operation.left)
        right = self.shapes.get(operation.right)
        if left is None or right is None:
            return
        for left_role, right_role in join_key_pairs(left.columns, right.columns):
            if left_role.breakdown:
                continue
            held = self._column_members(operation.left, left_role)
            other = self._column_members(operation.right, right_role)
            if not held or not other or held.keys() & other.keys():
                continue
            self._issue(
                CompileIssueCode.KEYS_DISJOINT,
                f"operation {operation.id!r} joins key by key, and its left side holds "
                f"{sorted(held.values())!r} under {left_role.column!r} while its right side "
                f"holds {sorted(other.values())!r} under {right_role.column!r}: no entity is on "
                "both sides, so the join would match no row",
                operation_id=operation.id,
            )
            return

    def _check_join_keys_unique(self, operation: JoinOperation) -> None:
        """Report `INPUT_SHAPE_UNSUPPORTED` when a side has several entities on a column outside its
        keys, since analysis-mcp refuses a key that repeats (`role_ambiguous`).

        `harness.plan.shapes.rules.rejects` cannot refuse this for a named role, since the plan does
        not count the entities it names.
        """
        left = self.shapes.get(operation.left)
        right = self.shapes.get(operation.right)
        if left is None or right is None:
            return
        pairs = join_key_pairs(left.columns, right.columns)
        if not pairs:
            return
        sides = (
            (operation.left, left, [key for key, _ in pairs]),
            (operation.right, right, [key for _, key in pairs]),
        )
        for op_id, resolved, keys in sides:
            for role in resolved.columns:
                if role.breakdown or role.open or any(role is key for key in keys):
                    continue
                members = self._column_members(op_id, role)
                if len(members) < 2:
                    continue
                log_shape_refused(operation, "join_side_repeats_its_keys")
                self._issue(
                    CompileIssueCode.INPUT_SHAPE_UNSUPPORTED,
                    f"operation {operation.id!r} joins one row per key on each side, and "
                    f"{op_id!r} holds {sorted(members.values())!r} under {role.column!r} beside "
                    "its keys, so each key repeats once per member; keep one of them, with a "
                    "`filter` or in its requirement's `entities`, or name the same entities "
                    "under that role on the other side's requirement so the join keys on it too",
                    operation_id=operation.id,
                )
                return

    def _check_needs_axis(self, operation: ShareOfOperation | QuotientOfOperation) -> None:
        """Report an un-keyed numerator that still has several members, which the division would sum
        into one figure for nobody in particular.

        It counts the members that reach the numerator after any filter, and not the role columns,
        since one column can have several members. A numerator that names an entity is one series
        already.
        """
        if operation.numerator.entity is not None:
            return
        numerator = self.shapes.get(operation.numerator.input)
        if numerator is None:
            return
        pooled = [
            role
            for role in numerator.columns
            if self._retained_member_count(operation.numerator.input, role) > 1
        ]
        if not pooled:
            return
        roles = axis_phrases(pooled)
        code, verb, noun = (
            (CompileIssueCode.SHARE_AXIS_REQUIRED, "shares", "share")
            if isinstance(operation, ShareOfOperation)
            else (CompileIssueCode.QUOTIENT_AXIS_REQUIRED, "divides", "quotient")
        )
        self._issue(
            code,
            f"operation {operation.id!r} {verb} a frame with no axis, but its numerator still "
            f"carries several members under {roles!r}; name one to key the {noun} on",
            operation_id=operation.id,
        )

    def _retained_member_count(self, op_id: str, role: ResolvedRole) -> int:
        """How many distinct members of `role` still reach `op_id`.

        The count is narrowed by who a sum on the way leaves out, by the entity a dividing verb's
        numerator names and by the tightest filter. A filter that leaves several labels pools as
        meaninglessly as no filter, so this counts what remains and does not trust a filter's
        presence.
        """
        if (kept := self._kept_members(op_id, role)) is not None:
            return len(kept)
        open_axis = self._open_axis_of(role)
        if open_axis is not None:
            return open_axis.member_count or 0
        return len(self._retained_labels(op_id, role))

    def _retained_labels(self, op_id: str, role: ResolvedRole) -> set[str]:
        source = self._role_source(role)
        if source is None:
            return set()
        retained = {e.label.casefold() for e in parties_on(source, role.column)}
        seen: set[str] = set()
        while op_id in self.operations and op_id not in seen:
            seen.add(op_id)
            operation = self.operations[op_id]
            if isinstance(operation, RetrieveOperation):
                break
            if isinstance(operation, FilterOperation):
                retained = _narrowed_by_filter(operation, role, source, retained)
            if isinstance(operation, AggregateOperation) and operation.without:
                nodes = (self._left_out_nodes(operation) or {}).get(role.column, ())
                gone = {ref for node in nodes for ref in node.parties}
                retained -= {e.label.casefold() for e in source.entities if e.ref in gone}
            if isinstance(operation, ShareOfOperation | QuotientOfOperation):
                retained = _narrowed_by_side(operation.numerator, role, source, retained)
                op_id = operation.numerator.input
                continue
            if not isinstance(operation, SINGLE_INPUT):
                break
            op_id = operation.input
        return retained

    def _kept_members(self, op_id: str, role: ResolvedRole) -> tuple[LeftOut, ...] | None:
        """The members the filters on the way to `op_id` keep of `role`, a side its source leaves
        open, or `None` where none narrows it.
        """
        kept: tuple[LeftOut, ...] | None = None
        seen: set[str] = set()
        while (operation := self.operations.get(op_id)) is not None and op_id not in seen:
            seen.add(op_id)
            if isinstance(operation, FilterOperation):
                for one in operation.predicates:
                    if isinstance(one, MemberIn) and roles_named((role,), one.role):
                        held = one.members if kept is None else kept
                        kept = tuple(each for each in held if each in one.members)
            if isinstance(operation, ShareOfOperation | QuotientOfOperation):
                op_id = operation.numerator.input
            elif isinstance(operation, SINGLE_INPUT):
                op_id = operation.input
            else:
                break
        return kept

    def _role_source(self, role: ResolvedRole) -> SelectedSource | None:
        retrieve_id = self._retrieve_by_requirement.get(role.requirement_id)
        return self.sources.get(retrieve_id) if retrieve_id is not None else None

    def _open_axis_of(self, role: ResolvedRole) -> OpenEntityAxis | None:
        source = self._role_source(role)
        if source is None:
            return None
        open_entity_axes = source.open_entity_axes or ()
        return next((axis for axis in open_entity_axes if axis.column == role.column), None)


def _narrowed_by_filter(
    operation: FilterOperation, role: ResolvedRole, source: SelectedSource, retained: set[str]
) -> set[str]:
    """`retained`, narrowed by `operation`'s `EntityIn` predicates that name `role`.

    A predicate with a `role` narrows only when that phrase names this one, and an unqualified one
    only for the names that resolve onto `role.column`. It must match columns as
    `harness.pipeline.compilation.shapes._resolved_narrowed_roles` does.
    """
    for predicate in operation.predicates:
        if not isinstance(predicate, EntityIn):
            continue
        if predicate.role is not None:
            if not roles_named((role,), predicate.role):
                continue
            named = {name.casefold() for name in predicate.names} | _member_labels(
                predicate.names, predicate.role, role, source
            )
        else:
            named = _member_labels(predicate.names, None, role, source)
            if not named:
                continue
        retained = retained & named
    return retained


def _member_labels(
    names: Sequence[str], phrase: str | None, role: ResolvedRole, source: SelectedSource
) -> set[str]:
    return {
        member.label.casefold()
        for name in names
        for member in own_parties(Entity(name=name, role=phrase), source)
        if member.role == role.column
    }


def _narrowed_by_side(
    side: Side, role: ResolvedRole, source: SelectedSource, retained: set[str]
) -> set[str]:
    if side.entity is None:
        return retained
    named = _member_labels((side.entity,), None, role, source)
    return retained & named if named else retained
