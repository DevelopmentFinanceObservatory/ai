"""`BuildBase`: one compilation's working state and the queries every check and builder reads."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence

from common.apis.definition_roles import kept_apart, word_of
from common.apis.identity_view import is_version_2
from common.reading.lists import listed_first

from harness.pipeline.compilation.issues import CompileIssue, CompileIssueCode
from harness.pipeline.compilation.readings import SINGLE_INPUT, Parties, Upstream, canonical_key
from harness.pipeline.compilation.shapes import ResolvedRole, ResolvedShape, operation_inputs
from harness.pipeline.evidence.entities import left_out_node, named_members
from harness.pipeline.surface.capabilities import ToolCapability
from harness.pipeline.surface.tool_surface import ToolSchema
from harness.plan.model.plan import Plan, entities_named, requirements_as_read, split_of
from harness.plan.model.requirements import (
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    left_out_beneath,
    whole_on_source,
    whole_side,
)
from harness.plan.search.breakdowns import breakdown_system
from harness.plan.search.groups import named_by_part
from harness.plan.shapes.rules import role_named
from harness.plan.state.plan_slots import series_key
from harness.plan.terms.operations import (
    AggregateOperation,
    FilterOperation,
    GrowthOperation,
    Operation,
    QuotientOfOperation,
    RankOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    Translation,
)
from harness.plan.terms.records import (
    EntityIn,
    EvidenceIssue,
    EvidenceIssueCode,
    GroupBy,
    LeftOut,
    MemberIn,
    Reduction,
    StatVarReading,
)
from harness.plan.terms.workflow import LeftOutNode, SelectedSource, ToolId, WorkflowStep


def _sums_away(source: SelectedSource, column: str, *, broken_down: bool) -> bool:
    """Whether the frame read from `source`, a `/v2` dataset, drops the role `column` its rows
    are listed by. `get_data` adds the dataset's variables up where the source is read summed
    or `broken_down`, and that sum keeps apart only the roles the definition binds or opens
    (`kept_apart`), or the place where it states none."""
    definition = source.identity
    if definition is None or not is_version_2(definition):
        return False
    if source.stat_var_reading is not StatVarReading.SUM and not broken_down:
        return False
    return word_of(column) not in (kept_apart(definition) or ("place",))


def _wholes_and_parts(
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> Iterator[tuple[DatasetRequirement, DatasetRequirement]]:
    """Each whole of `requirements_by_id` with its part, where it holds the part and
    the part is no whole itself; the one pairing every whole reader walks."""
    for whole in requirements_by_id.values():
        if not isinstance(whole, DatasetRequirement) or whole.whole_of is None:
            continue
        part = requirements_by_id.get(whole.whole_of.part)
        if isinstance(part, DatasetRequirement) and part.whole_of is None:
            yield whole, part


def wholes_on_their_sources(
    requirements_by_id: Mapping[str, EvidenceRequirement],
    discovered: Mapping[str, SelectedSource],
    *,
    summed: Collection[str],
) -> dict[str, DatasetRequirement]:
    """Each whole of `requirements_by_id` whose part it holds, read on the source
    `discovered` holds for it, by requirement id
    (`harness.plan.model.requirements.whole_on_source`).

    A whole with no source yet reads the side it opens open where `summed`
    names it, as the plan reads it.
    """
    return {
        whole.id: whole_on_source(
            whole,
            part,
            discovered.get(whole.id),
            summed=whole.id in summed,
            part_source=discovered.get(part.id),
        )
        for whole, part in _wholes_and_parts(requirements_by_id)
    }


def sources_named_by_parts(
    requirements_by_id: Mapping[str, EvidenceRequirement],
    sources: Mapping[str, SelectedSource],
) -> dict[str, SelectedSource]:
    """`sources`, by requirement id, with each whole's source viewed with its part's
    name facts (`harness.plan.search.groups.named_by_part`), so the whole reads the names it
    keeps from its part as the part's search bound them. A whole or part with no
    source stays as it is, and its names read on the whole's own source."""
    named = dict(sources)
    for whole, part in _wholes_and_parts(requirements_by_id):
        whole_source, part_source = sources.get(whole.id), sources.get(part.id)
        if whole_source is not None and part_source is not None and whole.whole_of is not None:
            named[whole.id] = named_by_part(
                whole_source, part_source, opened=whole_side(whole.whole_of.axis)
            )
    return named


class BuildBase:
    def __init__(
        self,
        plan: Plan,
        translation: Translation,
        schemas: Mapping[str, ToolSchema],
        discovered: Mapping[str, SelectedSource],
        capabilities: Sequence[ToolCapability],
    ) -> None:
        self.plan = plan
        self.translation = translation
        self.schemas = schemas
        self.discovered = discovered
        self.capabilities = capabilities
        split = split_of(plan)
        # The wholes an aggregate `propose_plan` added sums the open side of, and the
        # parties each such aggregate keeps open, by its requirement id.
        self.summed = split.summed
        self.kept_open = split.kept_open
        # The wholes whose source and the plan's sum over it disagree (`_check_whole_sum`).
        self.unmatched: set[str] = set()
        stated = {r.id: r for r in plan.evidence_requirements}
        # The requirements as the plan states them, before each whole reads its part's
        # coverage (`_check_whole_sum`).
        self.plan_requirements = stated
        read = requirements_as_read(plan)
        self.requirements: dict[str, EvidenceRequirement] = read | wholes_on_their_sources(
            read, discovered, summed=self.summed
        )
        # The sources the requirements' names are read on: a whole's viewed with its
        # part's name facts (`sources_named_by_parts`), stored as discovered (`workflow`).
        self.named = sources_named_by_parts(stated, discovered)
        # The members the plan's sums leave out of each retrieval beneath them.
        self.left_out = left_out_beneath(self.requirements.values())
        self.whole_history = split.whole_history
        self.issues: list[CompileIssue] = []
        self.warnings: list[EvidenceIssue] = []
        self.operations: dict[str, Operation] = {}
        self.order: list[str] = []
        self.satisfied_by: dict[str, str] = {}
        self.sources: dict[str, SelectedSource] = {}
        self.shapes: dict[str, ResolvedShape] = {}
        self._retrieve_by_requirement: dict[str, str] = {}
        self._parties: dict[str, Parties | None] = {}
        self.tools: dict[str, tuple[ToolCapability, ToolSchema]] = {}
        self.steps: dict[str, WorkflowStep] = {}

    # -- helpers ---------------------------------------------------------------------

    def _issue(
        self,
        code: CompileIssueCode,
        reason: str,
        *,
        operation_id: str | None = None,
        requirement_id: str | None = None,
        tool: ToolId | None = None,
        finding: EvidenceIssueCode | None = None,
    ) -> None:
        self.issues.append(
            CompileIssue(
                code=code,
                reason=reason,
                operation_id=operation_id,
                requirement_id=requirement_id,
                tool=tool,
                finding=finding,
            )
        )

    def _retrieves(self) -> Iterator[RetrieveOperation]:
        return (op for op in self.operations.values() if isinstance(op, RetrieveOperation))

    def _root_requirement_id(self, op_id: str) -> str | None:
        """The one dataset requirement `op_id`'s shape ultimately rests on, or `None` if it rests on more than one.

        Reads `self.shapes[op_id].shape.roots`, which every transform in
        `harness.plan.shapes.rules` carries or merges forward, so this resolves for a
        single-input chain and for a two-sided operation whose sides happen
        to rest on the one retrieval.
        """
        resolved = self.shapes.get(op_id)
        if resolved is None or len(resolved.shape.roots) != 1:
            return None
        (requirement_id,) = resolved.shape.roots
        return requirement_id

    def _requirement_upstream(self, op_id: str) -> DatasetRequirement | None:
        requirement_id = self._root_requirement_id(op_id)
        if requirement_id is None:
            return None
        requirement = self.requirements.get(requirement_id)
        return requirement if isinstance(requirement, DatasetRequirement) else None

    def _source_upstream(self, op_id: str) -> SelectedSource | None:
        requirement_id = self._root_requirement_id(op_id)
        return self._source_of(requirement_id) if requirement_id is not None else None

    def _reads_unmatched(self, op_id: str) -> bool:
        """Whether operation `op_id` reads, directly or through other steps, a whole
        `_check_whole_sum` found its sum unmatched for, other than retrieving it."""
        if not self.unmatched:
            return False
        seen: set[str] = set()
        pending = list(operation_inputs(self.operations[op_id])) if op_id in self.operations else []
        while pending:
            input_id = pending.pop()
            if input_id in seen or (operation := self.operations.get(input_id)) is None:
                continue
            seen.add(input_id)
            if isinstance(operation, RetrieveOperation):
                if operation.requirement_id in self.unmatched:
                    return True
                continue
            pending.extend(operation_inputs(operation))
        return False

    def _root_requirement_ids(self, op_id: str) -> tuple[str, ...]:
        """Every dataset requirement `op_id`'s shape rests on, or none if it has no shape."""
        resolved = self.shapes.get(op_id)
        return resolved.shape.roots if resolved is not None else ()

    def _source_of(self, requirement_id: str) -> SelectedSource | None:
        retrieve_id = self._retrieve_by_requirement.get(requirement_id)
        return self.sources.get(retrieve_id) if retrieve_id is not None else None

    def _upstream(self, op_id: str) -> Upstream | None:
        """The source and dataset requirement a chain rests on, or `None` if either is missing.

        Either can be missing only once an issue has been reported for it:
        the retrieval was refused a source, the requirement it carries out
        is not a dataset one, or `op_id`'s shape rests on more than one
        retrieval (a compare, sum_of, share_of, quotient_of or join reading two sides
        that do not coincide).
        """
        source = self._source_upstream(op_id)
        requirement = self._requirement_upstream(op_id)
        if source is None or requirement is None:
            return None
        return source, requirement

    def _columns_of(self, op_id: str) -> list[str] | None:
        """The literal columns `op_id`'s own resolved shape carries, or `None` when it has none.

        Reads `self.shapes[op_id].columns` directly -- the operation's own
        immediate shape, not walked back to a root retrieval -- so a rank or
        a growth reading a keyed `share_of` writes that share's own columns
        rather than failing for want of a single retrieval behind it.
        """
        resolved = self.shapes.get(op_id)
        return None if resolved is None else [role.column for role in resolved.columns]

    def _side_identity(self, side: Side) -> tuple[str, SideNames]:
        """What a side is really of: the retrieval its chain rests on, and the names it keeps per column.

        Two sides with the same identity set a series against itself however
        their inputs are named -- `retrieve_a` against `filter(retrieve_a)`.
        Each column the requirement's entities resolve on starts with their
        names, and every `EntityIn` on the side's single-input chain, then
        the side's own entity, narrows the columns its names resolve on
        (`_kept_names`). So two filters of one retrieval keeping Kenya and
        Uganda are two series, as are France to Kenya and Germany to Uganda.
        A chain resting on no single retrieval identifies by its input alone.
        """
        requirement_id = self._root_requirement_id(side.input)
        retrieve_id = (
            self._retrieve_by_requirement.get(requirement_id)
            if requirement_id is not None
            else None
        )
        requirement = self.requirements.get(requirement_id) if requirement_id else None
        if retrieve_id is None or not isinstance(requirement, DatasetRequirement):
            return side.input, (("", (side.entity,)),) if side.entity is not None else ()
        return retrieve_id, self._kept_names(side, requirement, self.sources.get(retrieve_id))

    def _side_series(self, side: Side) -> tuple[object, ...] | None:
        """The series `side` reads as its retrieval returns it, `None` where its chain
        computes anything more or rests on no retrieval with a source.

        A chain returns its retrieval's series where every step on it is a
        filter, whose names `_kept_names` reads, or a sum grouped by period
        over a frame of one series (every role holding one value, one
        measure), each year of which is one row its sum is. Two retrievals
        read one series where discovery selected one dataset for both, whatever years its
        searches covered (`series_key`), read its StatVars one way and their
        requirements ask for one period, one unit and one breakdown, however differently
        those requirements word their measures: "ODA gross disbursements" and
        "total ODA gross disbursements" that Search resolves to one definition
        are one series.
        """
        operation = self.operations.get(side.input)
        seen: set[str] = set()
        while not isinstance(operation, RetrieveOperation):
            if operation is None or operation.id in seen:
                return None
            seen.add(operation.id)
            if isinstance(operation, AggregateOperation):
                read = self.shapes.get(operation.input)
                if not (
                    operation.reduction is Reduction.SUM
                    and not operation.without
                    and GroupBy.PERIOD in operation.group_by
                    and read is not None
                    and read.shape.measures == 1
                    and all(role.single for role in read.shape.roles)
                ):
                    return None
            elif not isinstance(operation, FilterOperation):
                return None
            operation = self.operations.get(operation.input)
        source = self.sources.get(operation.id)
        requirement = self.requirements.get(operation.requirement_id)
        if source is None or not isinstance(requirement, DatasetRequirement):
            return None
        return (
            series_key(source.identity, dataset=source.spec_id),
            requirement.period,
            requirement.period_end_open,
            source.stat_var_reading,
            None if requirement.unit is None else requirement.unit.model_dump_json(),
            None if requirement.breakdown is None else requirement.breakdown.model_dump_json(),
        )

    def _kept_names(
        self, side: Side, requirement: DatasetRequirement, source: SelectedSource | None
    ) -> SideNames:
        """The entity names `side` keeps of `requirement`, per column, sorted by column.

        Walks from the side's input back through filters, aggregates,
        growths and ranks to the retrieval. Each `EntityIn`, and the side's
        own entity last, narrows only the columns its names resolve on
        (`_entity_columns`): France as donor narrows the donors and leaves
        the recipients, and Kenya as `country` narrows the column Ghana as
        `economy` sits on too. A name the requirement does not state
        narrows nothing; `unknown_entity` reports it. The members a sum on the
        chain leaves out are kept apart under `without`, so a total without
        them is another side than the whole, and the members a filter keeps of
        an open side under `members`.
        """
        kept: dict[str, set[str]] = {}
        without: set[str] = set()
        members: set[str] = set()
        for entity in requirement.entities:
            for column in _entity_columns(entity, source):
                kept.setdefault(column, set()).add(entity.name)
        narrowings: list[tuple[Sequence[str], str | None]] = []
        operation = self.operations.get(side.input)
        while isinstance(
            operation, FilterOperation | AggregateOperation | GrowthOperation | RankOperation
        ):
            if isinstance(operation, FilterOperation):
                narrowings += [
                    (predicate.names, predicate.role)
                    for predicate in operation.predicates
                    if isinstance(predicate, EntityIn)
                ]
                members |= {
                    f"{one.role} {one.name}"
                    for predicate in operation.predicates
                    if isinstance(predicate, MemberIn)
                    for one in predicate.members
                }
            elif isinstance(operation, AggregateOperation):
                without |= {f"{one.role} {one.name}" for one in operation.without}
            operation = self.operations.get(operation.input)
        if side.entity is not None:
            narrowings.append(((side.entity,), None))
        for names, role in narrowings:
            by_column: dict[str, set[str]] = {}
            for name in names:
                for entity in entities_named(requirement, name, role):
                    for column in _entity_columns(entity, source):
                        by_column.setdefault(column, set()).add(name)
            for column, named in by_column.items():
                kept[column] &= named
        if without:
            kept["without"] = without
        if members:
            kept["members"] = members
        return tuple(sorted((column, tuple(sorted(names))) for column, names in kept.items()))

    def _left_out_nodes(
        self, operation: AggregateOperation, *, report: bool = False
    ) -> dict[str, tuple[LeftOutNode, ...]] | None:
        """The graph nodes of the members `operation` leaves out (`_member_nodes`)."""
        return self._member_nodes(operation, operation.without, cannot="leave out", report=report)

    def _kept_nodes(
        self, operation: FilterOperation, predicate: MemberIn, *, report: bool = False
    ) -> dict[str, tuple[LeftOutNode, ...]] | None:
        """The graph nodes of the members `predicate` keeps (`_member_nodes`), or `None`
        where one is a group. A sum leaving a group out takes out what each member covers,
        as the API reads it when the sum runs. A filter matches the rows of the refs it is
        given, so the two would not add up to the whole."""
        found = self._member_nodes(operation, predicate.members, cannot="keep", report=report)
        groups = list(
            dict.fromkeys(
                node.label or node.name
                for nodes in (found or {}).values()
                for node in nodes
                if node.group
            )
        )
        if not groups:
            return found
        if report:
            self._issue(
                CompileIssueCode.UNKNOWN_ENTITY,
                f"operation {operation.id!r} cannot keep {listed_first(groups)}: a filter keeps "
                f"single members, and that is a group; for the group's figure, take the total of "
                f"{operation.input!r} less its total without the group, as a difference",
                operation_id=operation.id,
                requirement_id=operation.requirement_id,
            )
        return None

    def _gone_beneath(self, op_id: str, column: str) -> frozenset[str]:
        """The refs the sums on the way to `op_id` leave out of `column`: no row the result
        still holds there is of one. A `share_of` or `quotient_of` holds its numerator's."""
        gone: set[str] = set()
        operation = self.operations.get(op_id)
        while operation is not None:
            if isinstance(operation, AggregateOperation) and operation.without:
                for node in (self._left_out_nodes(operation) or {}).get(column, ()):
                    gone |= node.parties
            if isinstance(operation, ShareOfOperation | QuotientOfOperation):
                operation = self.operations.get(operation.numerator.input)
            elif isinstance(operation, SINGLE_INPUT):
                operation = self.operations.get(operation.input)
            else:
                break
        return frozenset(gone)

    def _drops(self, role: ResolvedRole) -> bool:
        """Whether the frame read for `role`'s requirement carries no column for it
        (`_sums_away`). The codes of a breakdown are the ones its sum keeps apart."""
        if breakdown_system(role.column) is not None:
            return False
        source = self._source_of(role.requirement_id)
        requirement = self.requirements.get(role.requirement_id)
        return source is not None and _sums_away(
            source,
            role.column,
            broken_down=isinstance(requirement, DatasetRequirement)
            and requirement.breakdown is not None,
        )

    def _member_nodes(
        self,
        operation: AggregateOperation | FilterOperation,
        members: Sequence[LeftOut],
        *,
        cannot: str,
        report: bool,
    ) -> dict[str, tuple[LeftOutNode, ...]] | None:
        """The graph nodes of `members`, which `operation` names, by the column of its input
        they sit on, or `None` where one has no column there or no node. With `report`, each
        of those is an issue saying what the operation `cannot` do: `MEMBERS_NOT_READ` for a
        side the sources do not hold member by member, one the sum read for them drops
        (`_drops`), or a member a sum beneath left out already, `MEMBER_UNKNOWN` for a name
        the graph ties to no one member."""
        resolved = self.shapes.get(operation.input)
        sources = [
            source
            for requirement_id in self._root_requirement_ids(operation.input)
            if (source := self._source_of(requirement_id)) is not None
        ]
        found: dict[str, dict[str, LeftOutNode]] = {}
        faults: list[tuple[CompileIssueCode, str]] = []
        for one in members:
            role = role_named(resolved.columns, one.role) if resolved is not None else None
            nodes = [node for source in sources if (node := left_out_node(one, source)) is not None]
            node = next((node for node in nodes if node.ref is not None), None)
            if resolved is None or not sources:
                # What the sum reads did not compile. Its own issue, where it has one, says why.
                if not self.issues:
                    faults.append(
                        (
                            CompileIssueCode.MEMBERS_NOT_READ,
                            f"cannot {cannot} {one.name!r}: {operation.input!r}, which it "
                            "reads, has no source",
                        )
                    )
            elif role is None:
                read = ", ".join(source.spec_id for source in sources)
                faults.append(
                    (
                        CompileIssueCode.MEMBERS_NOT_READ,
                        f"cannot {cannot} {one.name!r}: source {read} does not hold "
                        f"each {one.role} apart; read that side member by member",
                    )
                )
            elif self._drops(role):
                faults.append(
                    (
                        CompileIssueCode.MEMBERS_NOT_READ,
                        f"cannot {cannot} {one.name!r}: the sum read for {role.requirement_id!r} "
                        f"adds every {one.role} together, since its source's definition does not "
                        "open that side; read that side member by member",
                    )
                )
            elif node is None or node.ref is None:
                near = list(dict.fromkeys(name for node in nodes for name in node.near))
                close = f"; close names it holds: {', '.join(map(repr, near))}" if near else ""
                faults.append(
                    (
                        CompileIssueCode.MEMBER_UNKNOWN,
                        f"cannot {cannot} {one.name!r}: it names no one {one.role} the graph "
                        f"holds{close}",
                    )
                )
            elif node.ref in self._gone_beneath(operation.input, role.column):
                faults.append(
                    (
                        CompileIssueCode.MEMBERS_NOT_READ,
                        f"cannot {cannot} {one.name!r}: {operation.input!r} leaves it out already",
                    )
                )
            else:
                found.setdefault(role.column, {}).setdefault(node.ref, node)
        if report:
            for code, fault in faults:
                self._issue(
                    code,
                    f"operation {operation.id!r} {fault}",
                    operation_id=operation.id,
                    requirement_id=operation.requirement_id,
                )
        if faults or resolved is None or not sources:
            return None
        return {column: tuple(nodes.values()) for column, nodes in found.items()}

    def _topological_order(self) -> list[str]:
        """Order operations so every input precedes its reader, reporting any cycle once.

        A post-order walk driven, and tie-broken, by the canonical order
        `_index_operations` fixed, so the result depends on which operations
        the translation names and not on the order it listed them in.
        """
        order: list[str] = []
        state: dict[str, int] = {}  # 1 = on the current path, 2 = placed

        def visit(op_id: str, path: list[str]) -> None:
            if state.get(op_id) == 2:
                return
            if state.get(op_id) == 1:
                self._issue(
                    CompileIssueCode.CYCLE,
                    f"operations read each other in a cycle: {[*path, op_id]!r}",
                    operation_id=op_id,
                )
                return
            state[op_id] = 1
            inputs = [i for i in operation_inputs(self.operations[op_id]) if i in self.operations]
            for input_id in sorted(inputs, key=lambda i: canonical_key(self.operations[i])):
                visit(input_id, [*path, op_id])
            state[op_id] = 2
            order.append(op_id)

        for op_id in self.operations:
            visit(op_id, [])
        return order

    def _reachable_from_terminals(self) -> set[str]:
        reachable: set[str] = set()
        pending = [t for t in self.translation.terminal if t in self.operations]
        while pending:
            op_id = pending.pop()
            if op_id in reachable:
                continue
            reachable.add(op_id)
            pending.extend(
                i for i in operation_inputs(self.operations[op_id]) if i in self.operations
            )
        return reachable


# The entity names a two-sided step's side keeps, per column the
# requirement's entities resolve on, sorted by column (`Build._kept_names`).
type SideNames = tuple[tuple[str, tuple[str, ...]], ...]


def _entity_columns(entity: Entity, source: SelectedSource | None) -> tuple[str, ...]:
    """The columns `entity` resolves on in `source`, as `harness.pipeline.compilation.shapes` reads
    a requirement's columns.

    A name resolving on nothing, or a source not yet selected, keeps its
    role phrase, so it narrows only names stated under that phrase; the
    compile reports it apart (`entity_unresolved`, `source_unusable`).
    """
    columns = sorted({member.role for member in named_members(entity, source)}) if source else []
    return tuple(columns) or (f"role:{entity.role or ''}",)
