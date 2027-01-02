"""Compile a plan's translation into the workflow that runs it.

It reports every issue in one pass, so a failed attempt comes back with all of them, and returns a
`Workflow` only when it found none. It has no `answer_mode` check, since the plan rejects an unread
dataset requirement under `AnswerMode.COMPUTED` before a translation naming it as terminal reaches
here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from harness.pipeline.compilation.checks.coverage import CoverageChecks
from harness.pipeline.compilation.checks.keys import KeyChecks
from harness.pipeline.compilation.checks.operations import OperationChecks
from harness.pipeline.compilation.checks.shares import ShareChecks
from harness.pipeline.compilation.checks.units import UnitChecks
from harness.pipeline.compilation.checks.width import WidthChecks
from harness.pipeline.compilation.issues import CompileIssueCode, CompileResult
from harness.pipeline.compilation.program.arguments import ArgumentWriter
from harness.pipeline.compilation.program.steps import StepBuilder
from harness.pipeline.compilation.readings import canonical_key
from harness.pipeline.compilation.rolling import anchor_groups
from harness.pipeline.surface.capabilities import CAPABILITIES, ToolCapability
from harness.pipeline.surface.tool_surface import ToolSchema
from harness.plan.model.plan import Plan
from harness.plan.terms.operations import RetrieveOperation, Translation
from harness.plan.terms.records import EvidenceIssue
from harness.plan.terms.workflow import EvidenceBinding, SelectedSource, Workflow


def compile_plan(
    *,
    plan: Plan,
    translation: Translation,
    schemas: Mapping[str, ToolSchema],
    discovered: Mapping[str, SelectedSource],
    capabilities: Sequence[ToolCapability] = CAPABILITIES,
) -> CompileResult:
    """Compile `translation` against `plan` and the live tool `schemas`. `discovered` is keyed by
    requirement id.
    """
    build = Build(plan, translation, schemas, discovered, capabilities)
    build.run()
    # Sorted, like the steps, so that two translations naming the same operations compile to the
    # same revision.
    warnings = tuple(sorted(build.warnings, key=_warning_key))
    if build.issues:
        return CompileResult(issues=tuple(build.issues), warnings=warnings)
    unbuilt = sorted(set(build.order) - set(build.steps))
    if unbuilt:
        # Every path that skips a step reports an issue first, so reaching here is a fault in this
        # module.
        raise RuntimeError(f"no step was built for {unbuilt!r} and no issue explains why")
    workflow = build.workflow(warnings)
    # A rolling group whose steps disagree on its population is a fault in this module, so it is
    # raised here and not reported.
    anchor_groups(workflow)
    return CompileResult(workflow=workflow, warnings=warnings)


class Build(
    CoverageChecks,
    OperationChecks,
    KeyChecks,
    UnitChecks,
    ShareChecks,
    WidthChecks,
    StepBuilder,
    ArgumentWriter,
):
    def run(self) -> None:
        self._index_operations()
        self._check_requirements_satisfied()
        self._check_graph()
        self._check_sources()
        self._build_shapes()
        self._check_country_breakdowns()
        self._check_operations()
        self._check_source_width()
        self._check_capabilities()
        self._build_steps()
        # A whole whose source and sum disagree is proposed again before anything reading it is
        # judged, so only its issue stands.
        self.issues = [
            issue
            for issue in self.issues
            if issue.code is CompileIssueCode.WHOLE_SUM_UNMATCHED
            or issue.operation_id is None
            or not self._reads_unmatched(issue.operation_id)
        ]

    def workflow(self, warnings: tuple[EvidenceIssue, ...]) -> Workflow:
        retrieves = [
            op
            for op_id in self.order
            if isinstance(op := self.operations[op_id], RetrieveOperation)
        ]
        terminal = set(self.translation.terminal)
        return Workflow(
            steps=tuple(self.steps[op_id] for op_id in self.order),
            sources=tuple(self._stored_source(op) for op in retrieves),
            evidence_bindings=tuple(
                EvidenceBinding(
                    requirement_id=op.requirement_id,
                    step_id=op.id,
                    spec_id=self.sources[op.id].spec_id,
                )
                for op in retrieves
            ),
            terminal_steps=tuple(op_id for op_id in self.order if op_id in terminal),
            warnings=warnings,
        )

    def _stored_source(self, op: RetrieveOperation) -> SelectedSource:
        """The source the workflow stores for `op`, with a whole's name facts as discovery found
        them, since every reader derives the view of its part's again.
        """
        source = self.sources[op.id]
        found = self.discovered.get(op.requirement_id)
        if found is None or self.named.get(op.requirement_id) is found:
            return source
        return source.model_copy(
            update={"bound_refs": found.bound_refs, "entity_refs": found.entity_refs}
        )

    def _index_operations(self) -> None:
        """Index the operations in canonical order, which everything downstream inherits, so two
        translations naming them in a different order compile to the same approved revision.
        """
        for operation in self.translation.operations:
            if operation.id in self.operations:
                self._issue(
                    CompileIssueCode.DUPLICATE_ID,
                    f"operation id {operation.id!r} is used more than once",
                    operation_id=operation.id,
                )
                continue
            self.operations[operation.id] = operation
        self.operations = dict(
            sorted(self.operations.items(), key=lambda item: canonical_key(item[1]))
        )


def _warning_key(warning: EvidenceIssue) -> tuple[str, str, str, str]:
    return warning.requirement_id, warning.code.value, warning.detail, warning.model_dump_json()
