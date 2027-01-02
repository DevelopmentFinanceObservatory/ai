"""Compile a plan's translation into the workflow that runs it.

`compile_plan` is code, not judgement. It proves that every requirement the
plan states is carried out, exactly once, by an operation that repeats its
calculation fields (`harness.plan.model.proof.mismatches`); checks each retrieval names
the source discovery selected for its own requirement; maps each operation to
a tool through the capability table; writes every tool argument itself -- a
column name from the frame grammar, an entity binding from the source's own
roles and values, a frame reference as a `Binding` -- and validates the
result against the live tool surface. It reports every issue it finds in one
pass, so a failed attempt comes back with all of them, and it returns a
`Workflow` only when it found none.

A retrieval is a legal terminal when its frame answers a question that asks
to see a level or a trend for named entities, carrying one series per entity
for a chart to draw: under `harness.plan.checks.references.AnswerMode.SERIES` whether or not a
calculation reads it, and under `AnswerMode.COMPUTED` only when one does and
an ask names it in `Plan.answered`. Any terminal may also be read by another
operation. Those gates are the plan's own. `Plan._references_resolve`
rejects an unread dataset requirement under `AnswerMode.COMPUTED` before a
translation naming it as terminal ever reaches here, so this module states no
`answer_mode` check of its own, and its operation graph mirrors the requirement
graph the plan already validated. Nothing here reads a claim.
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
    """Compile `translation` against `plan`, the live `schemas`, and the discovered sources.

    Args:
        plan: The plan whose requirements the translation resolves.
        translation: The translator's proposal.
        schemas: The live tool surface, keyed by tool name.
        discovered: The source discovery recorded for this plan, keyed by
            *requirement id* -- the one source discovery selected for that
            requirement's retrieval.
        capabilities: The mapping table; the module default in production.

    Returns:
        A `CompileResult` carrying the workflow, or every issue found.
    """
    build = Build(plan, translation, schemas, discovered, capabilities)
    build.run()
    # Sorted, like the steps, so that two translations naming the same
    # operations compile to the same workflow and so the same revision.
    warnings = tuple(sorted(build.warnings, key=_warning_key))
    if build.issues:
        return CompileResult(issues=tuple(build.issues), warnings=warnings)
    unbuilt = sorted(set(build.order) - set(build.steps))
    if unbuilt:
        # Every path that skips a step reports an issue first; reaching here
        # means one did not, which is a fault in this module.
        raise RuntimeError(f"no step was built for {unbuilt!r} and no issue explains why")
    workflow = build.workflow(warnings)
    # One population is written on every rolling step of a group. A group whose
    # steps disagree is a fault in this module, so it is raised here and not reported.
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
    """One compilation's working state: what has been checked and what was built."""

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
        # A whole whose source and sum disagree is proposed again before anything
        # reading it is judged (`_check_whole_sum`), so only its own issue stands.
        self.issues = [
            issue
            for issue in self.issues
            if issue.code is CompileIssueCode.WHOLE_SUM_UNMATCHED
            or issue.operation_id is None
            or not self._reads_unmatched(issue.operation_id)
        ]

    def workflow(self, warnings: tuple[EvidenceIssue, ...]) -> Workflow:
        """Build the workflow, every sequence of it in the canonical order `self.order` fixes."""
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
        """The source the workflow stores for `op`: the one compile read, with a whole's
        name facts as discovery found them, since the view of its part's
        (`sources_named_by_parts`) is derived again by every reader."""
        source = self.sources[op.id]
        found = self.discovered.get(op.requirement_id)
        if found is None or self.named.get(op.requirement_id) is found:
            return source
        return source.model_copy(
            update={"bound_refs": found.bound_refs, "entity_refs": found.entity_refs}
        )

    # -- checks ------------------------------------------------------------------

    def _index_operations(self) -> None:
        """Index the operations by id, in canonical order rather than the translator's.

        Everything downstream that walks `self.operations` -- the topological
        sort above all -- inherits this order, so two translations naming the
        same operations in a different order compile to the same `Workflow`,
        and so to the same approved revision.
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
