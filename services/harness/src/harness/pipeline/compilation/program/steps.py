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
from harness.pipeline.evidence.entities import named_members, named_parties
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
    # -- building --------------------------------------------------------------------

    def _build_steps(self: Build) -> None:
        """Build a step for each operation whose arguments can be written.

        A rolling step's arguments name the population the newest period is
        taken over, which rests on what the steps above and below it keep, so
        the rolling steps are completed once every step's arguments are
        written. Every other step's arguments are checked first. A rolling step's
        are checked before the walk with a placeholder population
        (`harness.pipeline.surface.arguments.with_bound_population`), which tells the walk the steps
        it is to pass over (`_populations`). When the walk states the step's
        population, the step is checked with it instead, as the tool reads it, and a
        population that breaks a rule of the tool's, such as the length of an
        entity ref, is refused with the rest. Otherwise the placeholder check's
        refusals are reported and the step is left unbuilt. Either way a rolling
        step is checked, and reports `BAD_ARGS`, once.

        A walk that passed over a refused step's chains states a part of the
        group's population, and a rule it breaks the whole population breaks too.
        So each rolling step of the group the placeholder check passed is checked
        with that part and left unbuilt, and a refusal only the chains passed over
        would show waits until the refused step is repaired.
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
        """The population each rolling step carries, by step id, for the groups whose
        population can be built, in whole or in part.

        The steps that stand on one newest period form a group and carry one
        population: one entry for each chain from a terminal step, through one of
        them, down to a retrieval (`harness.pipeline.compilation.rolling.group_populations`). Each
        group is walked alone, over the chains through it, so a step on none of them is
        never read. No group is walked when a step has no arguments, which an issue
        already explains.

        A step refused as `BAD_ARGS`, or a rolling step of `refused`, whose
        arguments form no op-spec ends the walk of its terminal's tree; the
        group's other trees are still walked, so their faults are reported, and
        the group's population is the part they state, naming that step as
        `skipped`. Any other step whose arguments form no op-spec
        (`OpSpecUnbuiltError`) passed the argument check, which builds it as the
        walk does, so the two builds disagree. That, an engine refusal to walk the steps
        (`AnalysisRefused`), or a pairing that states no keys is the compiler's own
        fault, which no revision of the plan repairs: it is logged and reported as
        `ROLLING_STEPS_REFUSED` on the group's first rolling step. A group whose
        chains keep no series of a retrieval is reported as
        `ROLLING_POPULATION_UNUSABLE` on that retrieval. A retrieval or step that
        two groups share reports each fault once.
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
                # The compiler writes every argument the walk reads, the verb of every
                # step included, and checked each step the walk builds, so a step it
                # cannot build or a refusal is its own fault. It names no retrieval,
                # so the issue names the group's first rolling step.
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
        """`operation`'s retrieval as a population reads it.

        Its columns are the ones a binding the compiler writes may name, which
        are every role the source resolves an entity under, the columns of the
        retrieval's own shape, and the place-type column when the retrieval
        asks for one. The frame's own spelling of them is known once it is
        retrieved (`harness.pipeline.surface.frame_columns`).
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
                parties = named_parties(entity, source, requirement.entities)
                for member in named_members(entity, source) if parties is None else parties:
                    # A total alone on its column is the one party there.
                    if member.role in columns and member.ref not in named.get(member.role, ()):
                        named[member.role] = (*named.get(member.role, ()), member.ref)
        return Root(spec_id=source.spec_id, columns=frozenset(columns), named=named)

    def _expected_role_keys(self, op_id: str) -> tuple[str, ...]:
        """The prediction frozen onto `op_id`'s step: its own resolved shape's role columns.

        Sorted the way `Frame.build` sorts them, through
        `grammar.normalize_role_keys` -- an unsorted prediction would fail
        against a correct frame, which is exactly the drift the executor's
        `SHAPE_MISMATCH` check exists to catch. The default (`()`) applies
        to an operation with no resolved shape, which `_arguments` has
        already refused to build a step for unless an issue explains why.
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
        """Report `BAD_ARGS` for each refusal `_argument_errors` finds."""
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

        A binding the tool does not declare is refused first. The arguments are
        checked against the tool's JSON Schema and, once they fit it, for an
        analysis-mcp verb, against the verb's own op-spec checks
        (`harness.pipeline.surface.arguments.op_spec_errors`). Two entity filters naming one
        entity, one under its role and one under none, both write the same
        `category_match`, which analysis-mcp refuses as a predicate stated twice.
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
