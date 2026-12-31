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
        """The open axes of the retrieval `op_id` reads through filters that `read` keeps no column of.

        A retrieval returns a row for each member of every axis its source
        leaves open, while its shape keeps only the columns its requirement
        names or covers with `across` (`harness.pipeline.compilation.shapes`). An open axis
        outside those, holding several members or an uncounted number,
        repeats each kept entity once per member of it. Empty when `op_id`
        reads no retrieval through filters alone, since an aggregate, a growth
        or a two-sided step leaves one row per key.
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
        """Report a side whose key cannot resolve to a literal column.

        `SHARE_KEY_UNKNOWN` for a share, `QUOTIENT_KEY_UNKNOWN` for a quotient.

        Each side is looked up under the phrase `keyed_axes` keys it by.
        `harness.plan.shapes.rules.rejects` refuses the same fact at the shape level
        (`INPUT_SHAPE_UNSUPPORTED`, by plan-vocabulary role phrase); this
        states it at the column-resolution level `_key_arguments` depends
        on.

        With no `axis` at all, `_check_needs_axis` takes over: an un-keyed
        division still has to make sense on its own terms. With both sides
        keyed, `_check_keys_overlap` reads the members the two keys hold.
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
        """Report `KEYS_DISJOINT` when two keyed sides hold no entity in common.

        A division keyed on both sides pairs each numerator key with the
        denominator's entry for the same entity, so two key columns sharing
        none pair nothing (`quotient_of_no_key_matched`). Each side's members
        are the refs its source resolves under its key column that still
        reach the side (`_key_members`). A side whose key column is open, or
        whose members cannot be read, is left to analysis-mcp.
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
        """The label of each entity `side` holds under the column `axis` keys it by, by ref.

        Empty when the key resolves to no column, the column is open, or its
        source is missing. The members are those the column's source
        resolves, narrowed by any upstream filter (`_retained_labels`) and by
        the entity the side itself names.
        """
        role = self._key_column(side, axis)
        return {} if role is None else self._column_members(side.input, role, side=side)

    def _column_members(
        self, op_id: str, role: ResolvedRole, *, side: Side | None = None
    ) -> dict[str, str]:
        """The label of each entity the frame at `op_id` holds under `role`'s column, by ref.

        Empty when the column is open or its source is missing. The members
        are those the column's source resolves, narrowed by any upstream
        filter (`_retained_labels`) and by the entity `side`, when given,
        names. Of an open column they are those a filter keeps (`_kept_members`).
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
        """Report `KEYS_DISJOINT` when a join key's two columns hold no entity in common.

        analysis-mcp matches a key pair by value (`harness.plan.shapes.rules.join_key_pairs`),
        so WHO's Kenya on `observationAbout` against CRS's Uganda on
        `destination` matches no row. Each side's members are the refs its
        source resolves under the key column that still reach the join
        (`_column_members`). An open column, or one whose members cannot be
        read, is left to analysis-mcp.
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
        """Report `INPUT_SHAPE_UNSUPPORTED` when a side holds several entities on a column outside its keys.

        analysis-mcp joins one row per key on each side, and refuses a key
        that repeats (`role_ambiguous`). `harness.plan.shapes.rules.rejects` refuses a
        breakdown or an open party outside the keys. It cannot refuse a named
        role, since the plan does not count the entities it names. Here the
        resolved members do (`_column_members`): Germany and France as
        donors beside Kenya as recipient, joined on the recipient alone,
        repeat each key twice.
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
        """Report an un-keyed numerator that still carries several members.

        `SHARE_AXIS_REQUIRED` for a share, `QUOTIENT_AXIS_REQUIRED` for a
        quotient.

        `numerator.entity` narrows a whole side to one series by itself, so
        this reads only a numerator left unnarrowed that way. It counts the
        members the numerator's own chain still carries under each role
        (`_retained_member_count`), after any upstream filter, and not the
        role dimensions: a numerator can carry one column, `observationAbout`
        say, and still hold several members under it. A numerator filtered
        down to one entity needs no axis.

        Left with more than one, an un-keyed division sums every member into
        one figure for nobody in particular. Over an equally un-keyed
        denominator of the same members a share is 1 at every period. Naming
        an axis lets the numerator answer for each member.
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
        """How many distinct members of `role` still reach `op_id`, after any upstream filter.

        Starts from every label `role`'s own source resolves under its
        column, then walks the chain back to its retrieval, through each
        single-input operation and from a `share_of` or `quotient_of` to its
        numerator, whose key column the result carries. It narrows
        that set by who a sum on the way leaves out, by the entity a dividing
        verb's numerator names and by the tightest `EntityIn` predicate any
        `FilterOperation` along the way names for it -- by the predicate's
        own `role` phrase, or, unqualified, by resolving each of its names
        against `role`'s source the way
        `harness.pipeline.compilation.shapes._resolved_narrowed_roles` does. A predicate that still
        leaves several labels standing pools exactly as meaninglessly as no filter
        at all, so this counts what remains rather than trusting a filter's
        mere presence.

        An open entity axis counts the members its source states, which
        `harness.pipeline.evidence.entities.open_axes_for` admits only when counted, or
        those a filter keeps of it (`_kept_members`).
        """
        if (kept := self._kept_members(op_id, role)) is not None:
            return len(kept)
        open_axis = self._open_axis_of(role)
        if open_axis is not None:
            return open_axis.member_count or 0
        return len(self._retained_labels(op_id, role))

    def _retained_labels(self, op_id: str, role: ResolvedRole) -> set[str]:
        """The case-folded labels of `role` that still reach `op_id`; see `_retained_member_count`."""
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
                # A dividing verb's result carries its numerator's key column.
                retained = _narrowed_by_side(operation.numerator, role, source, retained)
                op_id = operation.numerator.input
                continue
            if not isinstance(operation, SINGLE_INPUT):
                break
            op_id = operation.input
        return retained

    def _kept_members(self, op_id: str, role: ResolvedRole) -> tuple[LeftOut, ...] | None:
        """The members the filters on the way to `op_id` keep of `role`, a side its source
        leaves open (`harness.plan.terms.records.MemberIn`); `None` where none narrows it."""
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
        """The source the retrieval of `role`'s own requirement selected."""
        retrieve_id = self._retrieve_by_requirement.get(role.requirement_id)
        return self.sources.get(retrieve_id) if retrieve_id is not None else None

    def _open_axis_of(self, role: ResolvedRole) -> OpenEntityAxis | None:
        """The open entity axis of `role`'s source on `role`'s column, or `None` when it is not open."""
        source = self._role_source(role)
        if source is None:
            return None
        open_entity_axes = source.open_entity_axes or ()
        return next((axis for axis in open_entity_axes if axis.column == role.column), None)


def _narrowed_by_filter(
    operation: FilterOperation, role: ResolvedRole, source: SelectedSource, retained: set[str]
) -> set[str]:
    """`retained`, narrowed by `operation`'s own `EntityIn` predicates that name `role`.

    A predicate stating its own `role` narrows `retained` only when that
    phrase names `role` (`harness.plan.shapes.rules.roles_named`); an unqualified one narrows it
    only for the names that resolve onto `role.column` -- a column-for-column mirror of
    `harness.pipeline.compilation.shapes._resolved_narrowed_roles`, which only proves *that* a
    predicate narrows a column, not *by how much*. A predicate naming
    nothing that resolves here leaves `retained` untouched.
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
    """The case-folded labels of the parties `names` name on `role`'s column, a set's
    published total or own members (`own_parties`)."""
    return {
        member.label.casefold()
        for name in names
        for member in own_parties(Entity(name=name, role=phrase), source)
        if member.role == role.column
    }


def _narrowed_by_side(
    side: Side, role: ResolvedRole, source: SelectedSource, retained: set[str]
) -> set[str]:
    """`retained`, narrowed to the entity `side` names when `source` resolves it onto `role`'s column."""
    if side.entity is None:
        return retained
    named = _member_labels((side.entity,), None, role, source)
    return retained & named if named else retained
