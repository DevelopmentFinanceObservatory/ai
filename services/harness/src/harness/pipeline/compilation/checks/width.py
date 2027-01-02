"""`WidthChecks`: sources wider than their requirements, and a tool capability for each operation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.compilation.readings import axis_column
from harness.pipeline.compilation.shapes import ResolvedRole
from harness.pipeline.compilation.state import BuildBase
from harness.pipeline.evidence.entities import named_by_column, named_members
from harness.pipeline.surface.arguments import unusable_schema_reason
from harness.pipeline.surface.capabilities import SchemaDrift, capabilities_for, schema_drift
from harness.pipeline.surface.tool_surface import schema_hash_error
from harness.plan.model.keys import keyed_axes
from harness.plan.model.plan import stated_under
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.shapes.rules import PLACE_PHRASE, role_named, roles_keyed
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    Operation,
    QuotientOfOperation,
    RankOperation,
    ShareOfOperation,
    SumOfOperation,
)
from harness.plan.terms.records import GroupBy, RankAmong, Reduction
from harness.plan.terms.workflow import SelectedSource, ToolId

# What a `population` rank does with the parties a column folds into each entity it
# ranks, by its reduction (`Build._check_source_width`).
_RANK_FOLDS: Mapping[Reduction, str] = {
    Reduction.SUM: "sums them into",
    Reduction.MEAN: "averages them into",
    Reduction.MAX: "takes the largest of them for",
    Reduction.MIN: "takes the smallest of them for",
}


class WidthChecks(BuildBase):
    def _check_source_width(self) -> None:
        """Report a source resolving entities the requirement never named, folded in or ranked alongside.

        A retrieval writes no `scope` (see `_retrieve_arguments`), so the
        frame carries every entity the definition holds. A surplus role
        column (the source binds a party there the requirement does not name
        on it, `harness.pipeline.evidence.entities.binds_unnamed`) that no filter has narrowed
        to the named ones carries those flags through every step
        (`harness.pipeline.compilation.shapes._carry_columns`), so a reader only reads its own
        input's shape. Three readers report, each once:

        - an aggregate grouped by no entity, or a whole side of a two-sided
          step (`_pooled_sides`), whose figure folds the column in;
        - a `named` rank, which claims to rank exactly the entities a filter
          kept on its axis, so a column elsewhere on the frame leaks an
          uninvited entity into the ranking it reduces over;
        - a `population` rank over a column other than its axis on which the
          requirement names a party, since its reduction folds the unnamed
          parties there into each entity it ranks. Its axis is the wider
          field it states, and a column the requirement names nobody on is one
          no filter could narrow.

        A `population` rank whose axis names no one column of its input, or
        that states no reduction, is left to `RANK_AXIS_REQUIRED`,
        `INPUT_SHAPE_UNSUPPORTED` or `RANK_REDUCTION_REQUIRED`, which report it
        already. The reason names the column by its role. Where the requirement
        names a party on the column (`_names_a_party_on`), the repair is the
        filter to add, under the one role a filter on the read would accept
        for that column (`_filter_role`), or with no role where none would;
        elsewhere it is to name on the read the parties the question asks for.

        A growth, an aggregate by entity, a filter and a join keep one row per
        entity, so the unnamed parties stay rows of their own and none of them
        is reported.
        """
        for operation in self.operations.values():
            if not isinstance(operation, RankOperation):
                self._report_source_width(
                    operation.id,
                    _pooled_sides(operation),
                    verb="pools them with the entities it does",
                )
                continue
            if operation.among is RankAmong.NAMED:
                self._report_source_width(
                    operation.id,
                    ((operation.input, ()),),
                    verb="ranks them alongside the entities it names",
                )
                continue
            resolved = self.shapes.get(operation.input)
            axis = axis_column(resolved.columns, operation.axis) if resolved else None
            if axis is None or operation.reduction is None:
                # `RANK_AXIS_REQUIRED`, `INPUT_SHAPE_UNSUPPORTED` or
                # `RANK_REDUCTION_REQUIRED` reports the rank first.
                continue
            self._report_source_width(
                operation.id,
                ((operation.input, ()),),
                verb=f"{_RANK_FOLDS[operation.reduction]} each entity it ranks",
                named_only=True,
                skip=axis,
            )

    def _report_source_width(
        self,
        operation_id: str,
        sides: Sequence[tuple[str, tuple[str, ...]]],
        *,
        verb: str,
        named_only: bool = False,
        skip: ResolvedRole | None = None,
    ) -> None:
        """Report `operation_id` if `_first_unnarrowed_surplus_role` finds a column among `sides`."""
        role = self._first_unnarrowed_surplus_role(sides, named_only=named_only, skip=skip)
        if role is None:
            return
        requirement = self.requirements.get(role.requirement_id)
        source = self._source_of(role.requirement_id)
        if not isinstance(requirement, DatasetRequirement) or source is None:
            return
        surplus = _surplus_labels(requirement, source, role.column)
        phrase_of_column = (
            PLACE_PHRASE if role.place and role.role in (None, role.column) else role.role
        )
        # A filter keeps named parties, so it is the repair only on a column the
        # requirement names one on; on any other, the read names the ones the
        # question asks for first.
        repair = (
            f"name on {requirement.id!r} the parties on {phrase_of_column!r} the question asks for"
        )
        if self._names_a_party_on(role):
            read = self.shapes.get(self._retrieve_by_requirement.get(requirement.id, ""))
            phrase = _filter_role(
                requirement, source, role.column, read.columns if read is not None else ()
            )
            on = f" on {phrase!r}" if phrase is not None else ""
            repair = f"filter {requirement.id!r}{on} to the parties it names before that step"
        self._issue(
            CompileIssueCode.SOURCE_WIDER_THAN_REQUIREMENT,
            f"source {source.spec_id} resolves {surplus!r} on {phrase_of_column!r}, which "
            f"requirement {requirement.id!r} does not name there, and operation "
            f"{operation_id!r} {verb}; {repair}",
            operation_id=operation_id,
            requirement_id=requirement.id,
        )

    def _first_unnarrowed_surplus_role(
        self,
        sides: Sequence[tuple[str, tuple[str, ...]]],
        *,
        named_only: bool = False,
        skip: ResolvedRole | None = None,
    ) -> ResolvedRole | None:
        """The first surplus column no filter has narrowed that a reader pools among `sides`'
        own shapes.

        Each of `sides` is an input and the role phrase its reader keys it
        by (`_pooled_sides`): the reader keeps one series per member of that
        column, so a surplus member there stays a row of its own. With
        `named_only`, the population rank's reading, only a column the
        requirement names a party on counts (`_names_a_party_on`), and `skip`,
        a population rank's axis, is the field the rank states. An open axis
        and a breakdown's codes bind no entity, so neither is ever surplus
        (`harness.pipeline.compilation.shapes._retrieve_resolved`). Reads
        `self.shapes[input_id].columns` directly, in the order `sides` names
        them -- deterministic, and enough for one issue naming one
        requirement, since a pooling operation with several surplus sides
        still gets exactly one.
        """
        for input_id, keyed in sides:
            resolved = self.shapes.get(input_id)
            if resolved is None:
                continue
            keys = roles_keyed(resolved.columns, keyed)
            for role in resolved.columns:
                if not role.surplus or role.narrowed or any(role is key for key in (*keys, skip)):
                    continue
                if not named_only or self._names_a_party_on(role):
                    return role
        return None

    def _names_a_party_on(self, role: ResolvedRole) -> bool:
        """Whether `role`'s requirement names a party its source binds on `role`'s column
        (`harness.pipeline.evidence.entities.named_by_column`)."""
        requirement = self.requirements.get(role.requirement_id)
        source = self._source_of(role.requirement_id)
        if not isinstance(requirement, DatasetRequirement) or source is None:
            return False
        return role.column in named_by_column(requirement, source)

    def _check_capabilities(self) -> None:
        drift_by_tool: dict[ToolId, list[SchemaDrift]] = {}
        for d in schema_drift(self.capabilities, self.schemas):
            drift_by_tool.setdefault(d.tool, []).append(d)
        for operation in self.operations.values():
            candidates = capabilities_for(operation.kind, self.capabilities)
            if not candidates:
                self._issue(
                    CompileIssueCode.NO_CAPABILITY,
                    f"no tool implements {operation.kind.value!r} operations",
                    operation_id=operation.id,
                )
                continue
            if len(candidates) > 1:
                self._issue(
                    CompileIssueCode.AMBIGUOUS_CAPABILITY,
                    f"{len(candidates)} tools implement {operation.kind.value!r} operations",
                    operation_id=operation.id,
                )
                continue
            (capability,) = candidates
            schema = self.schemas.get(capability.tool.name)
            if schema is None or schema.server != capability.tool.server:
                self._issue(
                    CompileIssueCode.UNKNOWN_TOOL,
                    f"{capability.tool.server} serves no tool named {capability.tool.name!r}",
                    operation_id=operation.id,
                    tool=capability.tool,
                )
                continue
            unusable = unusable_schema_reason(schema.parameters)
            if unusable is not None:
                self._issue(
                    CompileIssueCode.BAD_TOOL_SCHEMA,
                    f"{capability.tool.name!r} declares an unusable argument schema: {unusable}",
                    operation_id=operation.id,
                    tool=capability.tool,
                )
                continue
            hash_error = schema_hash_error(schema.parameters) or schema_hash_error(
                schema.output_schema
            )
            if hash_error is not None:
                self._issue(
                    CompileIssueCode.BAD_TOOL_SCHEMA,
                    f"{capability.tool.name!r} declares a schema that cannot be hashed: "
                    f"{hash_error}",
                    operation_id=operation.id,
                    tool=capability.tool,
                )
                continue
            tool_drift = drift_by_tool.get(capability.tool, [])
            drifted = [d for d in tool_drift if d.pinned is not None]
            unpinned = [d for d in tool_drift if d.pinned is None]
            if drifted:
                d = drifted[0]
                self._issue(
                    CompileIssueCode.CAPABILITY_SCHEMA_DRIFT,
                    f"{capability.tool.name!r} no longer matches its capability row's {d.field} "
                    f"(pinned {d.pinned}, live {d.live}); the row needs re-pinning",
                    operation_id=operation.id,
                    tool=capability.tool,
                )
                continue
            if unpinned:
                d = unpinned[0]
                self._issue(
                    CompileIssueCode.CAPABILITY_UNPINNED,
                    f"{capability.tool.name!r} declares a {d.field} its capability row does not "
                    f"pin (live {d.live}); the row needs pinning",
                    operation_id=operation.id,
                    tool=capability.tool,
                )
                continue
            self.tools[operation.id] = (capability, schema)


def _filter_role(
    requirement: DatasetRequirement,
    source: SelectedSource,
    column: str,
    roles: Sequence[ResolvedRole],
) -> str | None:
    """The `role` a filter on `requirement`'s read, whose columns are `roles`, keeps its
    parties on `column` by; `None` when no one phrase passes the filter's own checks.

    The phrase is the role every entity of `requirement` on `column` states, or
    `PLACE_PHRASE` when none states one. It has to be one each of those
    entities is stated under (`harness.plan.model.plan.stated_under`, as
    `harness.plan.model.plan.unknown_names` reads a filter's names) and to name `column`
    alone among `roles` (`harness.plan.shapes.rules.role_named`, as a filter's role is
    resolved).
    """
    on_column = [
        entity
        for entity in requirement.entities
        if any(member.role == column for member in named_members(entity, source))
    ]
    stated = {entity.role for entity in on_column}
    if len(stated) != 1:
        return None
    (phrase,) = stated
    phrase = PLACE_PHRASE if phrase is None else phrase
    if not all(stated_under(entity, phrase) for entity in on_column):
        return None
    named = role_named(roles, phrase)
    return phrase if named is not None and named.column == column else None


def _surplus_labels(
    requirement: DatasetRequirement, source: SelectedSource, column: str
) -> list[str]:
    """The labels of the parties `source` binds on the role `column` that `requirement` does not name there.

    Named is per column, as `surplus` is set (`harness.pipeline.evidence.entities.named_by_column`,
    which reads a named set as every party it binds on its column), so the
    labels are those of the one column a step folds. Distinct case-folded, in
    the source's order.
    """
    named = named_by_column(requirement, source).get(column, frozenset())
    labels: dict[str, str] = {}
    for entity in source.entities:
        if entity.role == column and entity.ref not in named:
            labels.setdefault(entity.label.casefold(), entity.label)
    return list(labels.values())


def _pooled_sides(operation: Operation) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Each input `operation` folds into one figure, with the role phrases it keys that input by.

    An aggregate grouped by no entity pools its one input, one totalling by a side
    (`by`) every other side of it, and a two-sided operation
    whichever of its sides takes no `entity`. A side of a dividing verb keyed
    by axes (`keyed_axes`) keeps one row per member of those columns and
    pools the rest, so its phrases ride along; none pools every column.

    A growth writes the requirement's role columns as `entity_by`, an
    aggregate grouping by entity writes them as `group_by`, and a filter and
    a join keep the rows: each leaves one row per entity, so a surplus entity
    stays visible to the reader and none of them is listed. A pooled total
    hides it behind a figure presented as the asked entity's. A rank keeps
    only its axis, and `Build._check_source_width` reports it on its own.
    """
    if isinstance(operation, AggregateOperation):
        if GroupBy.ENTITY not in operation.group_by:
            return ((operation.input, ()),)
        return ((operation.input, (operation.by,)),) if operation.by is not None else ()
    if isinstance(operation, CompareOperation | SumOfOperation):
        sides = ((operation.left, ()), (operation.right, ()))
    elif isinstance(operation, ShareOfOperation | QuotientOfOperation):
        numerator_axes, denominator_axes = keyed_axes(operation)
        sides = ((operation.numerator, numerator_axes), (operation.denominator, denominator_axes))
    else:
        return ()
    return tuple((side.input, keyed) for side, keyed in sides if side.entity is None)
