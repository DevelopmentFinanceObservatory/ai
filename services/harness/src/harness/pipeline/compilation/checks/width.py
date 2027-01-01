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

# What a `population` rank does with the parties a column folds into each entity it ranks.
_RANK_FOLDS: Mapping[Reduction, str] = {
    Reduction.SUM: "sums them into",
    Reduction.MEAN: "averages them into",
    Reduction.MAX: "takes the largest of them for",
    Reduction.MIN: "takes the smallest of them for",
}


class WidthChecks(BuildBase):
    def _check_source_width(self) -> None:
        """Report a source resolving entities the requirement never named, folded into a figure or
        ranked alongside.

        Only a reader that pools them is reported: an aggregate by no entity, a whole side, a
        `named` rank, which claims to rank exactly the filtered entities, and a `population` rank
        over a column where the requirement names a party. A step that keeps one row per entity
        leaves the unnamed parties as visible rows.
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
                # Another issue code reports the rank first.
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
        # A filter keeps named parties, so it is the repair only on a column the requirement names
        # one on. On any other, the read has to name the ones the question asks for first.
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
        """The first surplus column no filter has narrowed that a reader pools among `sides`, each
        an input and the role phrases it is keyed by.

        A keyed column keeps a surplus member as a row, so it is not pooled. With `named_only`, only
        a column the requirement names a party on counts. `skip` is a population rank's axis. An
        open axis or a breakdown binds no entity, so neither is surplus.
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
    """The `role` a filter on the read keeps its parties on `column` by, or `None` when no one
    phrase passes the filter's checks.

    It has to be a phrase every entity on `column` is stated under, or `PLACE_PHRASE` when none
    states one, and name `column` alone among `roles`.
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
    """The labels of the parties `source` binds on `column` that `requirement` does not name there.
    Named is per column, as `surplus` is set.
    """
    named = named_by_column(requirement, source).get(column, frozenset())
    labels: dict[str, str] = {}
    for entity in source.entities:
        if entity.role == column and entity.ref not in named:
            labels.setdefault(entity.label.casefold(), entity.label)
    return list(labels.values())


def _pooled_sides(operation: Operation) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Each input `operation` folds into one figure, with the role phrases it keys that input by. A
    step that leaves one row per entity is not listed, since a surplus entity stays visible
    there.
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
