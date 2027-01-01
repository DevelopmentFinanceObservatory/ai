"""`StepBuilder`: the workflow steps, their populations and the checks on their arguments."""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.spec.rolling import (
    PairingKeysUnstatedError,
    PopulationEmptyError,
    PopulationLevelColumnMissingError,
)
from dfo_analysis_engine.vocabulary.place_type import type_column
from dfo_frame_grammar.grammar import normalize_role_keys
from pydantic import JsonValue

from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.compilation.readings import Arguments
from harness.pipeline.compilation.rolling import (
    GroupPopulation,
    OpSpecUnbuiltError,
    Root,
    group_populations,
    step_groups,
    with_population,
)
from harness.pipeline.compilation.state import BuildBase
from harness.pipeline.evidence.entities import own_parties
from harness.pipeline.surface.arguments import (
    literal_argument_errors,
    op_spec_errors,
    undeclared_parameters,
    with_bound_population,
)
from harness.pipeline.surface.capabilities import ToolCapability
from harness.pipeline.surface.frame_columns import ROLLING_PARAMETER
from harness.pipeline.surface.tool_surface import ToolSchema
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.terms.operations import Operation, RetrieveOperation
from harness.plan.terms.workflow import ArtifactKind, Binding, WorkflowStep

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from harness.pipeline.compilation.compile import Build


class StepBuilder(BuildBase):
    def _build_steps(self: Build) -> None:
        """Build a step for each operation whose arguments can be written.

        A rolling step's population rests on what the steps above and below it keep, so it is
        completed last. It is checked first with a placeholder population, which tells the walk the
        steps to pass over, then with the real one, and reports `BAD_ARGS` once.

        A walk that passed over a refused step states a part of the population, and a rule that part
        breaks the whole breaks too. So each other rolling step of the group is checked with the
        part and left unbuilt.
        """
        written: dict[str, Arguments] = {}
        unchecked: dict[str, list[str]] = {}
        for op_id in self.order:
            operation = self.operations[op_id]
            if op_id not in self.tools:
                continue
            capability, schema = self.tools[op_id]
            built = self._arguments(operation)
            if built is None:
                continue
            written[op_id] = built
            self._check_bindings(operation, capability, built[1])
            if ROLLING_PARAMETER in built[0]:
                unchecked[op_id] = self._argument_errors(
                    operation, capability, schema, with_bound_population(built[0]), built[1]
                )
                continue
            self._check_arguments(operation, capability, schema, *built)
            self._build_step(op_id, *built)
        if not unchecked:
            return
        populations = self._populations(
            written, refused={op_id for op_id, errors in unchecked.items() if errors}
        )
        for op_id, placeholder_errors in unchecked.items():
            operation = self.operations[op_id]
            capability, schema = self.tools[op_id]
            walked = populations.get(op_id)
            if walked is None or (
                walked.skipped is not None and (placeholder_errors or not walked.population)
            ):
                self._report_bad_args(operation, capability, placeholder_errors)
                continue
            args, bindings = written[op_id]
            completed = with_population(args, walked.population)
            self._check_arguments(operation, capability, schema, completed, bindings)
            if walked.skipped is None:
                self._build_step(op_id, completed, bindings)

    def _build_step(
        self, op_id: str, args: dict[str, JsonValue], bindings: dict[str, Binding]
    ) -> None:
        capability, schema = self.tools[op_id]
        self.steps[op_id] = WorkflowStep(
            id=op_id,
            operation_id=op_id,
            tool=capability.tool,
            args=args,
            bindings=bindings,
            implementation_version=capability.implementation_version,
            input_schema_hash=schema.input_schema_hash,
            output_schema_hash=schema.output_schema_hash,
            expected_role_keys=self._expected_role_keys(op_id),
        )

    def _populations(
        self: Build, written: Mapping[str, Arguments], *, refused: Collection[str]
    ) -> dict[str, GroupPopulation]:
        """The population each rolling step takes, by step id, for the groups whose population can
        be built, in whole or in part. No group is walked when a step has no arguments, which an
        issue already explains.

        A refused step whose arguments form no op-spec ends the walk of its terminal's tree, and the
        group's other trees are still walked, so their faults are reported. A retrieval the walk
        cannot use is `ROLLING_POPULATION_UNUSABLE`. Any other failure is the compiler's fault,
        which no revision of the plan repairs, and is `ROLLING_STEPS_REFUSED`.
        """
        if set(written) != set(self.order):
            return {}
        refused = {
            *refused,
            *(
                issue.operation_id
                for issue in self.issues
                if issue.code is CompileIssueCode.BAD_ARGS and issue.operation_id is not None
            ),
        }
        roots = {
            op_id: self._root(operation, written[op_id][0])
            for op_id in self.order
            if isinstance(operation := self.operations[op_id], RetrieveOperation)
        }
        frame_slots = {
            op_id: [
                declared.parameter
                for declared in self.tools[op_id][0].inputs
                if declared.artifact is ArtifactKind.FRAME_REF
            ]
            for op_id in self.order
            if op_id not in roots
        }
        verbs = {op_id: self.tools[op_id][0].tool.name for op_id in frame_slots}
        terminal = set(self.translation.terminal)
        populations: dict[str, GroupPopulation] = {}
        reported: set[tuple[CompileIssueCode, str]] = set()
        for members in step_groups(written):
            try:
                group = group_populations(
                    written,
                    members=members,
                    terminal=[op_id for op_id in self.order if op_id in terminal],
                    roots=roots,
                    verbs=verbs,
                    frame_slots=frame_slots,
                    refused=refused,
                )
            except (PopulationEmptyError, PopulationLevelColumnMissingError) as exc:
                named = next(
                    self.operations[op_id]
                    for op_id, root in roots.items()
                    if root.spec_id == exc.spec_id
                )
                code = CompileIssueCode.ROLLING_POPULATION_UNUSABLE
                reason = f"a period of this plan follows the newest data, and {exc}"
            except (OpSpecUnbuiltError, AnalysisRefused, PairingKeysUnstatedError):
                # The compiler wrote and checked every argument the walk reads, so a refusal is its
                # fault. It names no retrieval, so the issue names the group's first rolling step.
                logger.exception("the populations walk refused the compiled rolling steps")
                named = self.operations[members[0]]
                code = CompileIssueCode.ROLLING_STEPS_REFUSED
                reason = (
                    "a period of this plan follows the newest data, and the compiler wrote "
                    "steps whose population it cannot state"
                )
            else:
                populations.update(dict.fromkeys(members, group))
                continue
            if (code, named.id) not in reported:
                reported.add((code, named.id))
                self._issue(
                    code,
                    reason,
                    operation_id=named.id,
                    requirement_id=named.requirement_id,
                )
        return populations

    def _root(self: Build, operation: RetrieveOperation, args: Mapping[str, JsonValue]) -> Root:
        """`operation`'s retrieval as a population reads it, with every column a binding the
        compiler writes may name. The frame's spelling of them is known only once it is
        retrieved.
        """
        source = self.sources[operation.id]
        requirement = self.requirements.get(operation.requirement_id)
        columns = {entity.role for entity in source.entities}
        columns.update(self._columns_of(operation.id) or ())
        if self._read_by_level_filter(operation.id):
            columns.update(type_column(column) for column in self._columns_of(operation.id) or ())
        named: dict[str, tuple[str, ...]] = {}
        if isinstance(requirement, DatasetRequirement):
            for entity in requirement.entities:
                for member in own_parties(entity, source):
                    if member.ref not in named.get(member.role, ()):
                        named[member.role] = (*named.get(member.role, ()), member.ref)
        return Root(spec_id=source.spec_id, columns=frozenset(columns), named=named)

    def _expected_role_keys(self, op_id: str) -> tuple[str, ...]:
        """The role columns predicted for `op_id`'s frame, sorted as `Frame.build` sorts them: the
        executor's `SHAPE_MISMATCH` check would fail an unsorted prediction against a correct
        frame.
        """
        resolved = self.shapes.get(op_id)
        if resolved is None:
            return ()
        return normalize_role_keys(role.column for role in resolved.columns)

    def _check_bindings(
        self, operation: Operation, capability: ToolCapability, bindings: Mapping[str, Binding]
    ) -> None:
        declared = {i.parameter: i.artifact for i in capability.inputs}
        for parameter, binding in bindings.items():
            producer = self.tools.get(binding.from_step)
            produced = {o.artifact for o in producer[0].outputs} if producer else set()
            expected = declared.get(parameter)
            if expected is not binding.output or (producer and binding.output not in produced):
                self._issue(
                    CompileIssueCode.ARTIFACT_MISMATCH,
                    f"operation {operation.id!r} binds {parameter!r} to a {binding.output.value} "
                    f"from {binding.from_step!r}; the tool takes {expected and expected.value!r} "
                    f"there and the producer yields {sorted(a.value for a in produced)!r}",
                    operation_id=operation.id,
                    tool=capability.tool,
                )

    def _check_arguments(
        self,
        operation: Operation,
        capability: ToolCapability,
        schema: ToolSchema,
        args: Mapping[str, JsonValue],
        bindings: Mapping[str, Binding],
    ) -> None:
        self._report_bad_args(
            operation,
            capability,
            self._argument_errors(operation, capability, schema, args, bindings),
        )

    def _argument_errors(
        self,
        operation: Operation,
        capability: ToolCapability,
        schema: ToolSchema,
        args: Mapping[str, JsonValue],
        bindings: Mapping[str, Binding],
    ) -> list[str]:
        """Why the tool refuses the arguments, one message per refusal.

        An analysis-mcp verb is also held to its op-spec checks. Two entity filters naming one
        entity, one with a role and one without, write the same `category_match`, which analysis-mcp
        refuses as a predicate stated twice.
        """
        undeclared = [
            f"{capability.tool.name!r} takes no argument named {name!r}"
            for name in undeclared_parameters(bindings, schema.parameters)
        ]
        messages = literal_argument_errors(arguments=args, schema=schema.parameters, bound=bindings)
        if not (undeclared or messages) and capability.tool.server == "analysis-mcp":
            messages = [
                f"operation {operation.id!r} writes arguments {capability.tool.name!r} refuses: "
                f"{message}"
                for message in op_spec_errors(
                    tool=capability.tool.name, arguments=args, bound=bindings
                )
            ]
        return [*undeclared, *messages]

    def _report_bad_args(
        self, operation: Operation, capability: ToolCapability, messages: Sequence[str]
    ) -> None:
        for message in messages:
            self._issue(
                CompileIssueCode.BAD_ARGS, message, operation_id=operation.id, tool=capability.tool
            )
