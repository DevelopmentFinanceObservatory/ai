"""`CoverageChecks`: each requirement carried out once, over a sound graph of sources and shapes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from harness.pipeline.compilation.issues import (
    MEMBERS_NOT_READ,
    CompileIssueCode,
    unusable_findings,
)
from harness.pipeline.compilation.shapes import (
    BREAKDOWN_CODE_SYSTEMS,
    ResolvedRole,
    ResolvedShape,
    breakdown_level,
    operation_inputs,
    shapes_for,
    sum_unstated,
    unsummable_axes,
)
from harness.pipeline.compilation.state import BuildBase
from harness.pipeline.evidence.check import check_evidence, errors
from harness.pipeline.evidence.entities import named_members
from harness.pipeline.evidence.series import evidence_from_source
from harness.plan.model.proof import mismatches
from harness.plan.model.requirements import (
    DatasetRequirement,
    UnsupportedOperation,
    opened_role,
)
from harness.plan.search.families import bound_codes, stat_var_reading
from harness.plan.search.groups import is_country, open_side_column
from harness.plan.shapes.roles import place_role
from harness.plan.terms.operations import CompareOperation, JoinOperation, RetrieveOperation
from harness.plan.terms.parties import COUNTRY, flow_side
from harness.plan.terms.records import StatVarReading
from harness.plan.terms.workflow import SelectedSource

if TYPE_CHECKING:
    from harness.pipeline.compilation.compile import Build


class CoverageChecks(BuildBase):
    def _check_requirements_satisfied(self) -> None:
        """Reject a translation where a requirement is not carried out exactly once, rightly.

        Buckets every operation (not only retrievals) by the requirement it
        names: one named by no operation this plan's requirements admit is
        `requirement_unknown`; a requirement no operation names is
        `requirement_unsatisfied`; one named by several is
        `duplicate_satisfaction`. `self.satisfied_by` then maps each
        requirement carried out exactly once to that operation, and
        `harness.plan.model.proof.mismatches` checks the two agree: a kind that does not
        correspond is `kind_mismatch`, any other disagreement is
        `operation_mismatch`, naming the differing fields.
        """
        satisfied: dict[str, list[str]] = {rid: [] for rid in self.requirements}
        for operation in self.operations.values():
            if operation.requirement_id not in self.requirements:
                self._issue(
                    CompileIssueCode.REQUIREMENT_UNKNOWN,
                    f"operation {operation.id!r} carries out {operation.requirement_id!r}, "
                    "which is not a requirement of this plan",
                    operation_id=operation.id,
                    requirement_id=operation.requirement_id,
                )
                continue
            satisfied[operation.requirement_id].append(operation.id)

        self.satisfied_by = {
            rid: op_ids[0] for rid, op_ids in satisfied.items() if len(op_ids) == 1
        }
        for rid, op_ids in satisfied.items():
            if not op_ids:
                self._issue(
                    CompileIssueCode.REQUIREMENT_UNSATISFIED,
                    f"no operation carries out requirement {rid!r}",
                    requirement_id=rid,
                )
            elif len(op_ids) > 1:
                self._issue(
                    CompileIssueCode.DUPLICATE_SATISFACTION,
                    f"requirement {rid!r} is carried out by {op_ids!r}; exactly one operation "
                    "carries out each requirement",
                    requirement_id=rid,
                )

        for rid, op_id in self.satisfied_by.items():
            requirement = self.requirements[rid]
            operation = self.operations[op_id]
            problems = mismatches(requirement, operation, self.satisfied_by)
            if problems == ["kind"]:
                self._issue(
                    CompileIssueCode.KIND_MISMATCH,
                    f"operation {op_id!r} is a {operation.kind.value!r}, which does not carry "
                    f"out requirement {rid!r}",
                    operation_id=op_id,
                    requirement_id=rid,
                )
            elif problems:
                self._issue(
                    CompileIssueCode.OPERATION_MISMATCH,
                    f"operation {op_id!r} disagrees with requirement {rid!r} on {problems!r}",
                    operation_id=op_id,
                    requirement_id=rid,
                )

    def _check_graph(self) -> None:
        for operation in self.operations.values():
            for input_id in operation_inputs(operation):
                if input_id not in self.operations:
                    self._issue(
                        CompileIssueCode.DANGLING_INPUT,
                        f"operation {operation.id!r} reads {input_id!r}, which is not an operation",
                        operation_id=operation.id,
                    )
                elif isinstance(self.operations[input_id], CompareOperation | JoinOperation):
                    # A comparison or a join is terminal by contract: each
                    # rests on two requirements, so no single requirement or
                    # source stands behind it for a reader to be checked
                    # against, and a join's own downstream need -- a per-key
                    # ratio -- is keyed share_of, not a further read of the join.
                    kind = self.operations[input_id].kind.value
                    self._issue(
                        CompileIssueCode.INPUT_IS_TERMINAL,
                        f"operation {operation.id!r} reads the {kind} {input_id!r}; a {kind} "
                        "answers the question and feeds no further operation",
                        operation_id=operation.id,
                    )
        self.order = self._topological_order()
        known = set(self.operations)
        # A terminal another operation reads is legal, since an ask the plan
        # answers with that requirement's result (`Plan.answered`) gets it.
        for terminal in self.translation.terminal:
            if terminal not in known:
                self._issue(
                    CompileIssueCode.UNKNOWN_TERMINAL,
                    f"terminal {terminal!r} is not an operation",
                    operation_id=terminal,
                )
        reachable = self._reachable_from_terminals()
        for op_id in self.operations:
            if op_id not in reachable:
                self._issue(
                    CompileIssueCode.OPERATION_UNREACHABLE,
                    f"operation {op_id!r} feeds none of the terminal operations",
                    operation_id=op_id,
                )

    def _check_sources(self) -> None:
        for operation in self._retrieves():
            requirement = self.requirements.get(operation.requirement_id)
            if operation.spec_id is None:
                self._issue(
                    CompileIssueCode.SOURCE_UNSELECTED,
                    f"operation {operation.id!r} names no spec_id; discover a source first",
                    operation_id=operation.id,
                    requirement_id=operation.requirement_id,
                )
                continue
            source = self.named.get(operation.requirement_id)
            if source is None or source.spec_id != operation.spec_id:
                self._issue(
                    CompileIssueCode.SOURCE_NOT_DISCOVERED_FOR_REQUIREMENT,
                    f"operation {operation.id!r} names spec_id {operation.spec_id!r} for "
                    f"requirement {operation.requirement_id!r}, which discovery did not record "
                    "for it",
                    operation_id=operation.id,
                    requirement_id=operation.requirement_id,
                )
                continue
            if (
                isinstance(requirement, DatasetRequirement)
                and requirement.source_spec_id is not None
                and requirement.source_spec_id != operation.spec_id
            ):
                self._issue(
                    CompileIssueCode.SOURCE_PIN_VIOLATED,
                    f"requirement {requirement.id!r} pins source {requirement.source_spec_id!r}, "
                    f"but operation {operation.id!r} names {operation.spec_id!r}",
                    operation_id=operation.id,
                    requirement_id=requirement.id,
                )
                continue
            if not isinstance(requirement, DatasetRequirement):
                # A retrieval of a derived requirement is already `kind_mismatch`.
                self.sources[operation.id] = source
                continue
            # The reading is settled here, before shapes count measures from it
            # and before the retrieval's arguments are written, so the
            # approved workflow's source states it and who set it. A breakdown
            # is read separately: `get_data` refuses it beside a summed family.
            requested = (
                StatVarReading.SEPARATE
                if requirement.breakdown is not None
                else requirement.stat_vars
            )
            source = stat_var_reading(source, requested)
            self.sources[operation.id] = source
            self._check_summable(operation, requirement, source)
            self._check_breakdown(operation, requirement, source)
            self._check_whole_sum(operation, requirement, source)
            findings = check_evidence(requirement, evidence_from_source(source))
            stated = self.plan_requirements.get(requirement.id)
            # A whole's entities are its part's (`harness.plan.model.requirements.whole_read`), so
            # the planner has no entities on it to repair.
            own_entities = not (isinstance(stated, DatasetRequirement) and stated.whole_of)
            for code, detail in unusable_findings(errors(findings)):
                served = f"source {source.spec_id} cannot serve requirement {requirement.id!r}"
                if code in MEMBERS_NOT_READ and own_entities:
                    # The finding names the entity first, so a reader cutting the
                    # reason keeps which name failed.
                    self._issue(
                        CompileIssueCode.MEMBERS_NOT_READ,
                        f"{detail}, so {served}",
                        operation_id=operation.id,
                        requirement_id=requirement.id,
                        finding=code,
                    )
                    continue
                self._issue(
                    CompileIssueCode.SOURCE_UNUSABLE,
                    f"{served}: {detail}",
                    operation_id=operation.id,
                    requirement_id=requirement.id,
                    finding=code,
                )
            self.warnings.extend(f for f in findings if f not in errors(findings))

    def _check_whole_sum(
        self, operation: RetrieveOperation, requirement: DatasetRequirement, source: SelectedSource
    ) -> None:
        """Report a whole whose source and the plan's sum over it disagree.

        `propose_plan` adds an aggregate summing the side a whole opens exactly
        where Search's compile of the whole leaves that side open
        (`harness.plan.checks.references.WholeSum`), and the source states the same in its open
        entity axes (`harness.plan.search.groups.open_side_column`), which every answer for
        the whole's spec_id carries. A source leaving the side open with no sum
        would hand every reader one row per party there, and a sum over a source
        binding the side would read a plan admitted against another source. A
        source whose axes were never read says neither, so it is refused too.
        Proposing the plan again derives the sum from the source, so every
        other issue on a step reading the whole waits for that
        (`_reads_unmatched`).
        """
        stated = self.plan_requirements.get(requirement.id)
        if not isinstance(stated, DatasetRequirement) or stated.whole_of is None:
            return
        part = self.plan_requirements.get(stated.whole_of.part)
        if not isinstance(part, DatasetRequirement):
            return
        role = opened_role(stated, part)
        if role is None:
            return
        unread = source.open_entity_axes is None
        open_side = open_side_column(source.open_entity_axes, role) is not None
        summed = requirement.id in self.summed
        if open_side == summed and not unread:
            return
        held = (
            "states no open entity axes"
            if unread
            else "leaves every party open"
            if open_side
            else "binds one total"
        )
        plan = "a sum over it" if summed else "no sum over it"
        self.unmatched.add(requirement.id)
        self._issue(
            CompileIssueCode.WHOLE_SUM_UNMATCHED,
            f"whole {requirement.id!r} reads source {source.spec_id}, which {held} on the "
            f"{role} side it opens, and the plan holds {plan}; propose the plan again so the "
            "whole is read as its source serves it",
            operation_id=operation.id,
            requirement_id=requirement.id,
        )

    def _check_summable(
        self, operation: RetrieveOperation, requirement: DatasetRequirement, source: SelectedSource
    ) -> None:
        """Report a family read summed over an axis apis may not sum over.

        `stat_var_reading` reads a family summed by the rule only when every
        open axis is summable, but the plan may ask for `sum` over any family;
        `get_data` would refuse that retrieval `rollup_not_summable`. A family
        with no open axis is summable only where its source states the mint
        adds its components (`sum_unstated`), so one stating neither is refused
        too.
        """
        if source.stat_var_reading is not StatVarReading.SUM:
            return
        if sum_unstated(source):
            self._issue(
                CompileIssueCode.FAMILY_UNSUMMABLE,
                f"requirement {requirement.id!r} reads source {source.spec_id}'s family summed "
                "(stat_vars='sum'), but the source states no axis its StatVars vary along and "
                "no sum of its components, so they cannot be summed; read a measure whose "
                "source binds one StatVar, or read this one separately (stat_vars='separate')",
                operation_id=operation.id,
                requirement_id=requirement.id,
            )
            return
        axes = unsummable_axes(source)
        if not axes:
            return
        one_value = "one value for it" if len(axes) == 1 else "one value for each"
        self._issue(
            CompileIssueCode.FAMILY_UNSUMMABLE,
            f"requirement {requirement.id!r} reads source {source.spec_id}'s family summed "
            f"(stat_vars='sum'), but it cannot be summed over {', '.join(axes)}; read it "
            f"separately (stat_vars='separate') or have the question name {one_value}",
            operation_id=operation.id,
            requirement_id=requirement.id,
        )

    def _check_breakdown(
        self, operation: RetrieveOperation, requirement: DatasetRequirement, source: SelectedSource
    ) -> None:
        """Report a breakdown by a code system the source's family does not vary along,
        or one whose level the named codes' paths do not settle.

        `get_data` sums the family within each code of the breakdown's code
        system, so a source whose members state no value on it has no codes
        to break its total down by. The level read is set by the codes the
        source names (`harness.pipeline.compilation.shapes.breakdown_level`), so a named code
        the graph holds no path to leaves no level to retrieve at. A read
        of the hierarchy that failed never reaches compile:
        `propose_operations` answers it `surface_unavailable`.
        """
        if requirement.breakdown is None:
            return
        code_system = BREAKDOWN_CODE_SYSTEMS[requirement.breakdown.dimension]
        if not any(axis.property == code_system for axis in source.open_axes):
            detail = (
                f"its StatVars do not vary by {requirement.breakdown.dimension.value} "
                f"({code_system}), so it has no breakdown by it"
            )
        elif breakdown_level(requirement.breakdown, source) is None:
            unread = [
                code for code in bound_codes(source, code_system) if not source.code_paths.get(code)
            ]
            detail = (
                f"the {code_system} hierarchy holds no path to {', '.join(unread)}, "
                "so no level of its breakdown is known"
            )
        else:
            return
        self._issue(
            CompileIssueCode.SOURCE_UNUSABLE,
            f"source {source.spec_id} cannot serve requirement {requirement.id!r}: {detail}",
            operation_id=operation.id,
            requirement_id=requirement.id,
        )

    def _build_shapes(self) -> None:
        """Resolve one `ResolvedShape` per operation, reporting `INPUT_SHAPE_UNSUPPORTED` on a refusal.

        Drives `harness.pipeline.compilation.shapes.shapes_for` over `self.operations` in
        `self.order`, with `self.sources` for the source behind each
        retrieval. Also indexes `self._retrieve_by_requirement`, which every
        `_upstream`-family lookup below uses to walk from a shape's own
        `roots` back to the retrieval that produced it.
        """
        self._retrieve_by_requirement = {op.requirement_id: op.id for op in self._retrieves()}
        self.shapes, reasons = shapes_for(
            self.operations,
            requirements=self.requirements,
            sources=self.sources,
            order=self.order,
            whole_history=self.whole_history,
            kept_open=self.kept_open,
        )
        for reason in reasons:
            operation_id, _, detail = reason.partition(": ")
            self._issue(CompileIssueCode.INPUT_SHAPE_UNSUPPORTED, detail, operation_id=operation_id)

    def _check_country_breakdowns(self: Build) -> None:
        """Report an ask by `country` whose answer lists givers of a flow, or regions.

        Which column an `across` word or an entity with no role lands on is known
        only with a source. An ask passes when one of its outputs lists countries,
        has no shape to read, or when the plan declines its breakdown.
        """
        outputs = {answer.ask: answer.outputs for answer in self.plan.answered}
        declined = {
            decline.ask_ref
            for decline in self.plan.declined
            if decline.code is UnsupportedOperation.BREAKDOWN_NOT_KEPT
        }
        for breakdown in self.plan.ask_breakdowns:
            if COUNTRY not in breakdown.by or breakdown.ask in declined:
                continue
            op_ids = [
                self.satisfied_by.get(output, "") for output in outputs.get(breakdown.ask, ())
            ]
            if any(op_id not in self.shapes for op_id in op_ids):
                continue
            read = [
                (role.requirement_id, self._not_countries(op_id, role))
                for op_id in op_ids
                for role in _country_columns(self.shapes[op_id])
            ]
            if not read or any(fault is None for _, fault in read):
                continue
            requirement_id, fault = read[0]
            self._issue(
                CompileIssueCode.COUNTRY_NOT_LISTED,
                f"ask {self.plan.asks[breakdown.ask]!r} breaks down by country, but "
                f"requirement {requirement_id!r} {fault}",
                operation_id=self._retrieve_by_requirement[requirement_id],
                requirement_id=requirement_id,
            )

    def _not_countries(self: Build, op_id: str, role: ResolvedRole) -> str | None:
        """Why `role`'s column of `op_id`'s result lists no countries, or `None`.

        A closed column fails when every name still on the result is stated
        without `members` and resolves to no country, so a region beside the
        countries it is compared with passes.
        """
        if flow_side(role.column) == "giving":
            return f"reads the parties giving the flow, on {role.column!r} of {role.spec_id}"
        upstream = self._role_upstream(role)
        # The members a filter kept are not traced through a join's two sides.
        untraced = role.narrowed and isinstance(self.operations[op_id], JoinOperation)
        if upstream is None or untraced:
            return None
        source, requirement = upstream
        labels = self._retained_labels(op_id, role)
        regions = []
        for entity in requirement.entities:
            kept = [
                member.ref
                for member in named_members(entity, source)
                if member.role == role.column and member.label.casefold() in labels
            ]
            if kept and (entity.members or any(is_country(ref) for ref in kept)):
                return None
            if kept:
                regions.append(entity.name)
        return f"names {regions!r}, which {role.spec_id} holds as no country" if regions else None


def _country_columns(resolved: ResolvedShape) -> list[ResolvedRole]:
    """The columns a plan takes for an ask's countries: entities with no role, a place
    word of `across`, or a receiving party. One holding a single party is left out
    where another holds several, since the result then lists the other's."""
    kept = [
        (role, dimension.single)
        for role, dimension in zip(resolved.columns, resolved.shape.roles, strict=True)
        if not role.breakdown
        and (role.place or place_role(role.role) or flow_side(role.role or "") == "receiving")
    ]
    return [role for role, single in kept if not single] or [role for role, _ in kept]
