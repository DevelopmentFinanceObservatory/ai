"""`ShareChecks`: a share's whole holding its part, and the parties on each side."""

from __future__ import annotations

import logging
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, NamedTuple

from common.reading.lists import listed_first

from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.compilation.readings import Parties, Upstream
from harness.pipeline.compilation.shapes import ResolvedRole, operation_inputs
from harness.pipeline.compilation.state import BuildBase
from harness.pipeline.evidence.entities import own_parties, parties_on
from harness.plan.model.keys import keyed_axes
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.breakdowns import breakdown_system
from harness.plan.search.families import UnreadSlotBindingError, bound_codes, countries_apart
from harness.plan.search.groups import (
    WHOLE_COLUMNS,
    WholeSide,
    parties_outside,
    party_class,
    source_whole_side,
)
from harness.plan.shapes.roles import open_on_whole_side, open_whole_side_reason, pooling_remedy
from harness.plan.shapes.rules import roles_keyed
from harness.plan.terms.operations import (
    AggregateOperation,
    FilterOperation,
    QuotientOfOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    SumOfOperation,
)
from harness.plan.terms.records import EntityIn, MemberIn, PeriodIn, PeriodThreshold, Reduction
from harness.plan.terms.workflow import LeftOutNode, SelectedSource

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from harness.pipeline.compilation.compile import Build


class _StillHeld(NamedTuple):
    """What a numerator holds of a member its denominator leaves out: `named` says it in
    words, and `others` is whether the numerator's side holds any other member."""

    named: str
    others: bool


class ShareChecks(BuildBase):
    def _role_upstream(self: Build, role: ResolvedRole) -> Upstream | None:
        """The source and dataset requirement `role`'s column came from, or `None` if either is missing."""
        source = self._role_source(role)
        requirement = self.requirements.get(role.requirement_id)
        if source is None or not isinstance(requirement, DatasetRequirement):
            return None
        return source, requirement

    def _check_share_holds_part(self: Build, operation: ShareOfOperation) -> None:
        """Report `SHARE_PART_OUTSIDE_WHOLE` for a share whose denominator shows it
        does not hold a party its numerator keeps.

        A share is a part over its whole, or a percentage of another measure, as aid of GDP,
        whose places are no donor or recipient column. On each donor or recipient side
        (`harness.plan.search.groups.WHOLE_COLUMNS`) the denominator holds every party the
        numerator keeps there, by `harness.plan.search.groups.parties_outside`, read against
        every source the denominator rests on together. Each operand keeps the
        parties `_side_parties` folds through its operations: a numerator filtered
        to Kenya from a source resolving Kenya and the United States keeps Kenya,
        and a denominator naming the United States from that source holds the
        United States alone. A numerator's parties on a column its source resolves
        no entity on are those its identity binds. A denominator holds its
        identity's parties and named set until the plan narrows it; narrowed, it
        holds the parties it keeps, its named set only while the set's total is
        among them, and no country it does not keep
        (`harness.plan.search.families.countries_apart`). A column the denominator is keyed by
        pairs its rows key by key and is not checked here: `_check_keys_overlap`
        refuses two key columns sharing no entity, and analysis-mcp reports a
        numerator key the denominator lacks as `unmatched_key`.

        Nothing is checked where either operand's parties are unknown, whether or
        not it names an entity, where either keeps no party on a column, where the
        denominator rests on a whole Search derived from a requirement the numerator
        rests on (`harness.plan.model.requirements.WholeOf`) and keeps every party it reads, since
        Search refuses a whole that does not hold its part (`part_outside_whole`),
        where the
        denominator's key column does not resolve, or where both rest on the same
        sources and the denominator narrows none; each skip is logged. A party
        nothing shows is inside or outside is not refused. The refusal names
        `quotient_of` for a party found outside on a column the plan narrowed the
        denominator on, since a figure the plan chose to divide by makes a ratio,
        and `whole_of` for one found outside a column the denominator's sources
        hold whole, since they hold another population.

        A member a sum in the denominator leaves out is checked apart, on every column
        and whatever either side's parties are (`_check_left_out_of_both`).
        """
        part = self._side_parties(operation.id, operation.numerator)
        whole = self._side_parties(operation.id, operation.denominator)
        if part is None or whole is None:
            logger.info(
                "share %r: the parties an operand keeps are unknown, so its numerator's "
                "are not checked",
                operation.id,
            )
            return
        if not all(part.kept.values()) or not all(whole.kept.values()):
            logger.info(
                "share %r: an operand keeps no party on a column, so its numerator's "
                "parties are not checked",
                operation.id,
            )
            return
        keyed = {
            axis: self._key_column(operation.denominator, axis) for axis in keyed_axes(operation)[1]
        }
        keyed_columns = {role.column for role in keyed.values() if role is not None}
        if None in keyed.values():
            logger.info(
                "share %r: a key column of the denominator, of %r, does not resolve, so its "
                "numerator's parties are not checked",
                operation.id,
                list(keyed),
            )
            return
        narrowed = {
            key
            for key, kept in whole.kept.items()
            if kept != _resolved_refs(whole.sources[key[0]], key[1])
        }
        if not narrowed and self._derived_whole_of(part.sources, whole.sources):
            logger.info(
                "share %r: its denominator is the whole Search derived from its numerator, "
                "which Search found holds it",
                operation.id,
            )
            return
        if not narrowed and {source.spec_id for source in part.sources.values()} == {
            source.spec_id for source in whole.sources.values()
        }:
            return
        narrowed_columns = {column for _, column in narrowed}
        # Each party found outside, in words, with the column it is found on.
        outside: dict[str, str] = {}
        for axis, column in WHOLE_COLUMNS.items():
            if column in keyed_columns:
                continue
            held = [
                side
                for requirement_id in whole.sources
                if (side := _held_side(whole, requirement_id, column, narrowed)) is not None
            ]
            held_by_whole = [party for side in held for party in side.bound]
            for requirement_id, source in part.sources.items():
                named = source_whole_side(source, column)
                if named is None:
                    continue
                kept = part.kept.get((requirement_id, column))
                labels = {entity.ref: entity.label for entity in source.entities}
                for party in sorted(kept) if kept is not None else named.bound:
                    found = parties_outside(
                        (party,),
                        held,
                        part_group=named.group,
                        part_readable=named.group is not None or party_class(party) is not None,
                        bound_is_exact=False,
                    )
                    # A whole narrowed to countries alone holds no other country.
                    unheld = (
                        *found.outside,
                        *(
                            party
                            for party in found.unshown
                            if column in narrowed_columns
                            and countries_apart((party,), held_by_whole)
                        ),
                    )
                    outside |= {
                        f"{axis} {labels.get(party, party)} ({party})": column for party in unheld
                    }
        if not outside:
            return
        requirement = self._requirement_upstream(operation.numerator.input)
        repairs = []
        if requirement is None:
            repairs.append(
                "for a part of its whole, state `whole_of` with the numerator's dataset "
                "requirement as its part; to divide by a figure that does not hold the "
                "numerator, use quotient_of"
            )
        else:
            if set(outside.values()) - narrowed_columns:
                repairs.append(
                    f"for a part of its whole, state `whole_of` with part {requirement.id!r} "
                    "on the denominator's dataset requirement"
                )
            if set(outside.values()) & narrowed_columns:
                repairs.append(
                    "to divide by a figure that does not hold the numerator, such as each "
                    "donor's aid over one donor's total, use quotient_of"
                )
        self._issue(
            CompileIssueCode.SHARE_PART_OUTSIDE_WHOLE,
            f"operation {operation.id!r} divides by a denominator that does not hold "
            f"{', '.join(outside)}, which its numerator names, so the share would not be "
            f"a part of its whole; {'; '.join(repairs)}",
            operation_id=operation.id,
        )

    def _check_left_out_of_both(self: Build, operation: ShareOfOperation) -> bool:
        """Report `SHARE_PART_OUTSIDE_WHOLE` for a share whose denominator leaves out a member
        its numerator may still hold, and return whether it did.

        A share is a part over its whole, so whoever the whole leaves out the part leaves out
        too, or is shown not to hold (`_still_held`). A member the denominator leaves out of
        one term of a sum and keeps in another over the same dataset is in the whole.
        """
        whole = self._left_out_of(operation.denominator.input)
        part = self._left_out_of(operation.numerator.input)
        wholes = self._root_requirement_ids(operation.denominator.input)
        faults: list[str] = []
        summable = True
        for requirement_id, column, node in sorted(whole, key=lambda one: (one[1], one[2].name)):
            kept_by = {
                source.spec_id
                for other in wholes
                if other != requirement_id
                and (other, column, node) not in whole
                and (source := self._source_of(other)) is not None
            }
            for root in self._root_requirement_ids(operation.numerator.input):
                source = self._source_of(root)
                if source is None or source.spec_id in kept_by:
                    continue
                gone = {
                    ref
                    for other, on, left in part
                    if (other, on) == (root, column)
                    for ref in left.parties
                }
                held = self._still_held(operation.numerator, root, column, node, gone=gone)
                if held is None:
                    continue
                summable = summable and held.others and not self._keyed_on(operation, column)
                fault = f"{node.name!r}, while its numerator holds {held.named}"
                if fault not in faults:
                    faults.append(fault)
        if not faults:
            return False
        both = "; leave the same members out of both sides" if summable else ""
        self._issue(
            CompileIssueCode.SHARE_PART_OUTSIDE_WHOLE,
            f"operation {operation.id!r} divides by a total that leaves out "
            f"{'; and '.join(faults)}, so it is no part of that whole{both}",
            operation_id=operation.id,
        )
        return True

    def _left_out_of(self: Build, op_id: str) -> frozenset[tuple[str, str, LeftOutNode]]:
        """The members the sums `op_id` rests on leave out, each with the dataset requirement
        and the column it is left out of."""
        found: set[tuple[str, str, LeftOutNode]] = set()
        pending, seen = [op_id], set[str]()
        while pending:
            current = pending.pop()
            if current in seen or (operation := self.operations.get(current)) is None:
                continue
            seen.add(current)
            pending += operation_inputs(operation)
            if isinstance(operation, AggregateOperation) and operation.without:
                found |= {
                    (requirement_id, column, node)
                    for column, nodes in (self._left_out_nodes(operation) or {}).items()
                    for node in nodes
                    for requirement_id in self._root_requirement_ids(operation.input)
                }
        return frozenset(found)

    def _root_role(self: Build, requirement_id: str, column: str) -> ResolvedRole | None:
        """The role the retrieval of `requirement_id` holds `column` under, if it has it."""
        retrieved = self.shapes.get(self._retrieve_by_requirement.get(requirement_id, ""))
        columns = retrieved.columns if retrieved is not None else ()
        return next((role for role in columns if role.column == column), None)

    def _keyed_on(self: Build, operation: ShareOfOperation, column: str) -> bool:
        """Whether the numerator of `operation` keeps the members of `column` apart, so no
        sum of its own can leave one out."""
        frame = self.shapes.get(operation.numerator.input)
        return frame is not None and any(role.column == column for role in frame.columns)

    def _still_held(
        self: Build,
        side: Side,
        requirement_id: str,
        column: str,
        node: LeftOutNode,
        *,
        gone: Collection[str],
    ) -> _StillHeld | None:
        """What `side` holds of the member `node` on `column` of the retrieval of
        `requirement_id`, or `None` where it holds none of it. `gone` are the
        parties its own sums leave out there.

        A column nothing binds holds every member. A bound one holds what it names, a group
        its members, and a code the codes above and below it. A party nothing shows to be
        apart from `node`, as a region from a country or any party from a group the graph
        lists no members of, may hold it.
        """
        source = self._source_of(requirement_id)
        if source is None or node.ref in gone:
            return None
        if (system := breakdown_system(column)) is not None:
            return self._code_still_held(source, system, node, gone=gone)
        left = {ref for ref in node.members or (node.ref,) if ref is not None and ref not in gone}
        every = _StillHeld(f"every {node.role}", others=True)
        role = self._root_role(requirement_id, column)
        named = source_whole_side(source, column)
        labels = self._column_members(side.input, role, side=side) if role is not None else {}
        bound = set(labels) or set(named.bound if named is not None else ())
        if left and (not bound or (role is not None and role.open and not labels)):
            return every
        group = named.group if named is not None and named.group is not None else None
        if group is not None and group.total not in bound:
            group = None
        found = [
            labels.get(ref, ref)
            for ref in sorted(bound.difference(gone))
            if left
            and (
                ref == node.ref
                or (node.group and not node.members)
                or not _apart(left, WholeSide(bound=(ref,), group=group), column)
            )
        ]
        if not found:
            return None
        return _StillHeld(", ".join(found), others=bool(bound - node.parties))

    def _code_still_held(
        self: Build,
        source: SelectedSource,
        system: str,
        node: LeftOutNode,
        *,
        gone: Collection[str],
    ) -> _StillHeld | None:
        """`_still_held` on the column of the codes of `system`, by the paths above them."""
        paths: dict[str, tuple[str, ...]] = {}
        for each in self.sources.values():
            paths |= each.code_paths
        path = paths.get(node.ref or "", ())
        if set(path) & set(gone):
            return None
        try:
            codes = bound_codes(source, system)
        except UnreadSlotBindingError:
            codes = ()
        if not codes:
            return _StillHeld(f"every {node.role}", others=True)
        found = [
            code
            for code in codes
            if not path or code not in paths or code in path or node.ref in paths[code]
        ]
        if not found:
            return None
        below = all(node.ref in paths.get(code, (code,)) for code in codes)
        return _StillHeld(f"{node.role} {', '.join(found)}", others=not below)

    def _side_parties(self: Build, op_id: str, side: Side) -> Parties | None:
        """The parties `side` of the two-sided operation `op_id` keeps: those of its
        input (`_parties_behind`), narrowed to the entity it names. `None` where they
        are unknown, whether or not the side names an entity, or where the name does
        not resolve on the side's frame (`_frame_entity`), which the side check
        reports."""
        parties = self._parties_behind(side.input)
        if parties is None or side.entity is None:
            return parties
        if not isinstance(self._frame_entity(op_id, side.input, side.entity), tuple):
            return None
        return self._narrowed_parties(side.input, parties, side=side)

    def _parties_behind(self: Build, op_id: str) -> Parties | None:
        """The parties the frame at `op_id` still holds on the donor and recipient
        columns, folded once per operation over the operations it rests on; `None`
        where they are unknown.

        A retrieval keeps every entity its source resolves on each donor or
        recipient column its frame carries, and is unknown where its source states
        no identity. A filter of entities and periods narrows each column its frame
        still carries to the members left there (`_column_members`); one keeping
        rows by their values or place level is unknown. A `sum` aggregate keeps the
        parties it adds, whatever it groups by. A `sum_of` keeps the parties of
        both its sides (`_side_parties`), and is unknown where either side's are.
        Every other operation is unknown.
        """
        if op_id not in self._parties:
            # Seeded first, so an operation reading itself is unknown.
            self._parties[op_id] = None
            self._parties[op_id] = self._fold_parties(op_id)
        return self._parties[op_id]

    def _fold_parties(self: Build, op_id: str) -> Parties | None:
        """`_parties_behind` for one operation, from the parties of its inputs."""
        match self.operations.get(op_id):
            case RetrieveOperation() as operation:
                return self._retrieved_parties(operation)
            case FilterOperation(input=input_id, predicates=predicates) if all(
                isinstance(predicate, EntityIn | MemberIn | PeriodIn | PeriodThreshold)
                for predicate in predicates
            ):
                parties = self._parties_behind(input_id)
                return None if parties is None else self._narrowed_parties(op_id, parties)
            case AggregateOperation(input=input_id, reduction=Reduction.SUM):
                return self._parties_behind(input_id)
            case SumOfOperation(left=left, right=right):
                left_parties = self._side_parties(op_id, left)
                right_parties = self._side_parties(op_id, right)
                if left_parties is None or right_parties is None:
                    return None
                kept = dict(left_parties.kept)
                for key, refs in right_parties.kept.items():
                    kept[key] = kept.get(key, frozenset()) | refs
                return Parties({**left_parties.sources, **right_parties.sources}, kept)
            case _:
                return None

    def _retrieved_parties(self, operation: RetrieveOperation) -> Parties | None:
        """`_parties_behind` for a retrieval: every entity its source resolves on each
        donor or recipient column its frame carries and does not leave open."""
        source = self.sources.get(operation.id)
        resolved = self.shapes.get(operation.id)
        if source is None or resolved is None or source.identity is None:
            return None
        kept = {
            (role.requirement_id, role.column): refs
            for role in resolved.columns
            if role.column in WHOLE_COLUMNS.values()
            and not role.open
            and (refs := _resolved_refs(source, role.column))
        }
        return Parties({operation.requirement_id: source}, kept)

    def _narrowed_parties(
        self: Build, op_id: str, parties: Parties, *, side: Side | None = None
    ) -> Parties:
        """`parties`, each column the frame at `op_id` carries narrowed to the members
        still there and, when `side` is given, to the entity it names
        (`_column_members`)."""
        resolved = self.shapes.get(op_id)
        kept = dict(parties.kept)
        for role in resolved.columns if resolved is not None else ():
            key = (role.requirement_id, role.column)
            if key in kept or (
                role.column in WHOLE_COLUMNS.values()
                and self._kept_members(op_id, role) is not None
            ):
                kept[key] = frozenset(self._column_members(op_id, role, side=side))
        return parties._replace(kept=kept)

    def _report_share_units(self, op_id: str, numerator: str, denominator: str) -> None:
        self._issue(
            CompileIssueCode.SHARE_UNITS_DIFFER,
            f"operation {op_id!r} takes a share of a numerator in {numerator} over a "
            f"denominator in {denominator}. share_of divides two sides in one unit or two "
            "with none; quotient_of divides one measure by another in any two units",
            operation_id=op_id,
        )

    def _report_unit_unbound(
        self,
        op_id: str,
        *,
        unbound: DatasetRequirement | None,
        bound: DatasetRequirement | None,
        bound_unit: str,
    ) -> None:
        """Report `FRAME_UNIT_UNBOUND` for a side declaring no unit against one in `bound_unit`.

        `unbound` is the requirement whose one source states the unit-less
        side's unit, and the issue names it as one a source declaring
        `bound_unit` would clear. `None` when no one source does, as for a sum
        of two unit-less sources, and the issue names no requirement change.
        """
        tool = self.operations[op_id].kind.value
        unbound_side = (
            f"requirement {unbound.id!r}, whose source declares no unit,"
            if unbound is not None
            else "one side, which declares no unit,"
        )
        bound_side = f"requirement {bound.id!r}" if bound is not None else "the other"
        clears = (
            f"; a source for requirement {unbound.id!r} that declares {bound_unit} would also "
            "clear it"
            if unbound is not None
            else ""
        )
        self._issue(
            CompileIssueCode.FRAME_UNIT_UNBOUND,
            f"operation {op_id!r} sets {unbound_side} against {bound_side} in {bound_unit}. "
            f"{tool} pairs two sides in one unit or two with none, so no operation computes "
            f"this from these sources{clears}",
            operation_id=op_id,
            requirement_id=unbound.id if unbound is not None else None,
        )

    def _check_side(
        self: Build, op_id: str, side: Side, *, keyed: Sequence[str] = ()
    ) -> DatasetRequirement | None:
        """Check what `side` reads, and return the one dataset requirement it rests on, if one."""
        if side.entity is None:
            self._check_whole_side(op_id, side, keyed=keyed)
        else:
            self._check_names_known(op_id, side.input, [side.entity])
        return self._requirement_upstream(side.input)

    def _check_whole_side(self: Build, op_id: str, side: Side, *, keyed: Sequence[str]) -> None:
        """Report `ENTITY_REQUIRED` when a side naming no entity still holds several series.

        A side keyed by axes (`keyed_axes`) reads one series per member
        of each column `keyed` names, so those columns are left out and every
        other column is held to the rule.

        Reads the side's own resolved shape, the frame at `side.input`, as
        `harness.plan.model.requirements._check_side_entity_is_named` reads the plan's. A role
        column an aggregate or a rank collapsed is gone. A filter's narrowed
        flag says only that it named entities, so each column reads the
        labels still reaching the side (`_retained_labels`): a filter keeping
        one leaves one series, a filter keeping two leaves two, and the issue
        names those two. A breakdown's column holds codes and is left to the
        operation. Each column is read against the requirement and source it
        came from (`_role_upstream`), so a side reading a keyed `share_of`
        or `quotient_of` result, which rests on two retrievals, is held to
        the rule on that result's key column. One surviving column makes the
        side ambiguous, checked in this order: a column on which several of
        the entities its requirement names still reach the side, one an
        upstream filter keeps several members of (`_kept_members`), an open
        column, whose members nobody named (`harness.plan.shapes.roles.open_on_whole_side`,
        which the plan refuses on too), or a column on which several of
        the labels its source resolves still reach it.
        """
        resolved = self.shapes.get(side.input)
        if resolved is None:
            return
        keys = roles_keyed(resolved.columns, keyed)
        columns = [
            (column, upstream)
            for column in resolved.columns
            if not column.breakdown
            and all(column is not key for key in keys)
            and (upstream := self._role_upstream(column)) is not None
        ]
        held = [
            (column, upstream, self._retained_labels(side.input, column))
            for column, upstream in columns
            if not column.open
        ]
        pooled = [
            (requirement, names)
            for column, (source, requirement), kept in held
            if len(names := _names_on_column(requirement, source, column.column, kept)) > 1
        ]
        labels = [
            (source, requirement, column_labels)
            for column, (source, requirement), kept in held
            if len(column_labels := _labels_on_column(source, column.column, kept)) > 1
        ]
        upstreams = dict(columns)
        several = [
            (requirement, list(dict.fromkeys(one.name for one in members)))
            for column, (_, requirement) in columns
            if len(members := self._kept_members(side.input, column) or ()) > 1
        ]
        # `columns` already leaves out the key and the breakdown.
        open_column = open_on_whole_side(list(upstreams))
        # Only an un-keyed share or quotient takes one figure on each side,
        # and `axis` would key its numerator.
        reader = self.operations.get(op_id)
        one_figure = (
            isinstance(reader, ShareOfOperation | QuotientOfOperation) and reader.axis is None
        )
        keyable = one_figure and side == reader.numerator
        pool = pooling_remedy(one_figure=one_figure, each_side=True)
        if pooled:
            names = [name for _, column_names in pooled for name in column_names]
            self._issue(
                CompileIssueCode.ENTITY_REQUIRED,
                f"operation {op_id!r} takes a whole side from {side.input!r}, whose "
                f"requirement names several entities on one side of the flow {names!r}; "
                f"say which, or {pool}",
                operation_id=op_id,
                requirement_id=pooled[0][0].id,
            )
        elif several:
            requirement, names = several[0]
            self._issue(
                CompileIssueCode.ENTITY_REQUIRED,
                f"operation {op_id!r} takes a whole side from {side.input!r}, which keeps "
                f"{listed_first(names)}; keep one of them, or {pool}",
                operation_id=op_id,
                requirement_id=requirement.id,
            )
        elif open_column is not None:
            # A side can name only an entity its requirement names, so it has no
            # way to say which open members it reads.
            _, requirement = upstreams[open_column]
            self._issue(
                CompileIssueCode.ENTITY_REQUIRED,
                f"operation {op_id!r} takes a whole side from {side.input!r}, "
                f"{open_whole_side_reason(open_column, one_figure=one_figure, keyable=keyable)}",
                operation_id=op_id,
                requirement_id=requirement.id,
            )
        elif labels:
            source, requirement, _ = labels[0]
            resolved_labels = [label for _, _, column_labels in labels for label in column_labels]
            self._issue(
                CompileIssueCode.ENTITY_REQUIRED,
                f"operation {op_id!r} takes a whole side from {side.input!r}, whose source "
                f"{source.spec_id} resolves several entities {listed_first(resolved_labels)}; say which",
                operation_id=op_id,
                requirement_id=requirement.id,
            )


def _names_on_column(
    requirement: DatasetRequirement, source: SelectedSource, column: str, kept: set[str]
) -> list[str]:
    """The names `requirement` states that name a member under `column` with a label in `kept`.

    `kept` holds the case-folded labels still reaching the reader. One
    entity per role column, a donor and its recipient say, is one series,
    which a whole side reads as it is. Two on one column are two series a
    whole side would pool. A set's name counts once
    (`harness.pipeline.evidence.entities.own_parties`); its members still reaching the
    reader are `_labels_on_column`'s to count.
    """
    return [
        entity.name
        for entity in requirement.entities
        if any(
            member.role == column and member.label.casefold() in kept
            for member in own_parties(entity, source)
        )
    ]


def _labels_on_column(source: SelectedSource, column: str, kept: set[str]) -> list[str]:
    """The labels `source` resolves under `column` that are in case-folded `kept`, duplicates once."""
    labels: dict[str, str] = {}
    for entity in parties_on(source, column):
        if entity.label.casefold() in kept:
            labels.setdefault(entity.label.casefold(), entity.label)
    return list(labels.values())


def _resolved_refs(source: SelectedSource, column: str) -> frozenset[str]:
    """The refs of every entity `source` resolves on the role column `column`."""
    return frozenset(entity.ref for entity in parties_on(source, column))


def _apart(parties: Collection[str], side: WholeSide, column: str) -> bool:
    """Whether what `side` binds on `column` is shown to hold none of `parties`. A provider
    holds itself alone unless it is a group's total, and a place may be a region that holds
    others unless it is a country."""
    found = parties_outside(
        parties,
        [side],
        part_group=None,
        bound_is_exact=column == WHOLE_COLUMNS["donor"] or countries_apart(parties, side.bound),
    )
    return len(found.outside) == len(set(parties))


def _held_side(
    whole: Parties, requirement_id: str, column: str, narrowed: Collection[tuple[str, str]]
) -> WholeSide | None:
    """What the source of `requirement_id` behind the denominator `whole` holds on
    `column`, for `Build._check_share_holds_part`: what its identity binds and the
    named set it states there (`source_whole_side`), or, where the plan narrowed it
    (`narrowed`), the parties it keeps, with the set only while its total is kept."""
    held = source_whole_side(whole.sources[requirement_id], column)
    if held is None or (requirement_id, column) not in narrowed:
        return held
    kept = whole.kept[requirement_id, column]
    group = held.group if held.group is not None and held.group.total in kept else None
    return held._replace(bound=tuple(sorted(kept)), group=group)
