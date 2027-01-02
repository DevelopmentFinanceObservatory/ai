"""Tests for `harness.pipeline.compilation.compile`: from a translation to the workflow that
runs it.

`compile_plan` is pure, so every case states a plan, a translation, a surface
and the sources discovery recorded, and reads the result back. No model, no
server.

A plan's own requirements have to satisfy `harness.plan.model.plan`'s own rules (every
dataset requirement read under `answer_mode="computed"`, every decision cited)
independently of whatever translation is compiled against them --
`compile_plan` never attaches a
translation to a `Plan`'s own `translation`/`workflow` fields, so
`Plan._translation_and_workflow_agree` never runs here. Where a test's
operation is meant to satisfy one of the plan's own requirements exactly
(the happy paths, and most single-issue negative cases), the requirement
mirrors the operation's calculation fields field for field, so
`harness.plan.model.proof.mismatches` reports nothing and the test's own issue is the
only one. Where a requirement's own validators forbid mirroring a
deliberately degenerate operation (comparing a side with itself), the
assertion checks the issue is present among others rather than that it is
the only one.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Sequence
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest
from analysis_mcp.derive.compile import Derive, SourceFrame, VerbStep, compile_derive
from analysis_mcp.derive.lines import RowFacts
from analysis_mcp.opspec.types import Predicate as RunnerPredicate
from analysis_mcp.runner.verbs import op_spec_of
from common.materialisation.frame_ref import FrameRef
from data_mcp.definitions.writes import windowed_identity
from dfo_analysis_engine.definition.as_input import read_as_input
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT
from dfo_frame_grammar.frame import Frame
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, UnitRequest
from harness.agents.planner.prompt.refusals import repair_words, translation_problems
from harness.agents.planner.submit.alignment.bases import Reads
from harness.agents.planner.translate.repairs import _compile_failure_action, permitted_repair
from harness.cards.plan_card.display import card_rows
from harness.cards.plan_card.populations import share_wholes
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.issues import CompileIssueCode, CompileResult
from harness.pipeline.surface.capabilities import CAPABILITIES, ToolCapability
from harness.pipeline.surface.tool_surface import ToolSchema
from harness.pipeline.translation.discovery.log import divides_its_member_by_itself
from harness.pipeline.translation.mechanical import build_translation
from harness.pipeline.translation.referral import ReferralKind
from harness.plan.checks.references import AnswerMode, WholeSum
from harness.plan.model.decisions import (
    Decision,
    DecisionDraft,
    DecisionFixes,
    PlanStatus,
    settle_decisions,
)
from harness.plan.model.plan import Plan, frame_shapes, with_share_copies
from harness.plan.model.requirements import (
    AggregateRequirement,
    AskAnswer,
    ComparisonRequirement,
    DatasetRequirement,
    Decline,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    Unit,
    UnsupportedOperation,
    WholeOf,
    with_whole_sums,
)
from harness.plan.search.answer import outcome_from_answer, source_of_answer
from harness.plan.search.envelope import source_from_spec_block
from harness.plan.search.families import member_digest
from harness.plan.shapes.roles import pooling_remedy
from harness.plan.shapes.rules import PLACE_PHRASE
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    FilterOperation,
    GrowthOperation,
    JoinOperation,
    Operation,
    QuotientOfOperation,
    RankOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    SumOfOperation,
    Translation,
)
from harness.plan.terms.records import (
    Breakdown,
    BreakdownDimension,
    DenominatorScope,
    EntityIn,
    EvidenceIssueCode,
    GroupBy,
    GrowthChange,
    LeftOut,
    MemberIn,
    Period,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    PlaceType,
    Predicate,
    RankAmong,
    RankDirection,
    Reduction,
    StatVarReading,
    ValueThreshold,
)
from harness.plan.terms.workflow import (
    ArtifactKind,
    Binding,
    BoundEntity,
    LeftOutNode,
    OpenEntityAxis,
    ReadingSetBy,
    ResolvedEntity,
    ResolvedGroup,
    SelectedSource,
)
from harness.turn.slots.keys import ORCHESTRATOR_SPECS_KEY
from harness.turn.slots.searches import store_search
from pydantic import TypeAdapter, ValidationError
from testkit import identity_v2
from testkit.v2_contract import as_input

from ...support.pipeline import three_recipients
from ...support.pipeline.compile_plans import _draft, _pinned, _translation
from ...support.pipeline.converted_blocks import converted_source, imported
from ...support.search_requests import RECORDED_SEARCH_PARTS

SPEC_KENYA = "spec_" + "a" * 32
SPEC_OTHER = "spec_" + "b" * 32

DecisionFactory = Callable[..., Decision]
RequirementFactory = Callable[..., EvidenceRequirement]
DerivedRequirementFactory = Callable[..., EvidenceRequirement]
SourceFactory = Callable[..., SelectedSource]

Code = CompileIssueCode


def _retrieve(**overrides: Any) -> RetrieveOperation:
    fields: dict[str, Any] = {
        "id": "debt",
        "requirement_id": "annual_debt_service",
        "spec_id": SPEC_KENYA,
    }
    return RetrieveOperation(**(fields | overrides))


def _aggregate(**overrides: Any) -> AggregateOperation:
    fields: dict[str, Any] = {
        "id": "totals",
        "requirement_id": "annual_totals",
        "input": "debt",
        "reduction": Reduction.SUM,
        "group_by": (GroupBy.PERIOD,),
    }
    return AggregateOperation(**(fields | overrides))


def _codes(result: CompileResult) -> list[Code]:
    return [issue.code for issue in result.issues]


def _overlap_found(result: CompileResult) -> set[Code | EvidenceIssueCode]:
    """What the compile found of a sum's sides: refused as overlapping, warned as undecided."""
    found = {*_codes(result), *(warning.code for warning in result.warnings)}
    return found & {Code.SUM_SIDES_OVERLAP, EvidenceIssueCode.SUM_OVERLAP_UNDECIDED}


def _plan_refusal(
    decisions: Sequence[Decision], requirements: Sequence[EvidenceRequirement]
) -> str:
    """Why the plan refuses `requirements`, which `propose_plan` reports before any compile."""
    with pytest.raises(ValidationError) as refused:
        _draft(decisions, requirements)
    return str(refused.value)


def _pools(result: CompileResult, *, one_figure: bool) -> bool:
    """Whether every `entity_required` issue in `result` ends on the pooling its reader takes."""
    remedy = pooling_remedy(one_figure=one_figure, each_side=True)
    pooling = [issue for issue in result.issues if issue.code is Code.ENTITY_REQUIRED]
    return bool(pooling) and all(issue.reason.endswith(remedy) for issue in pooling)


@pytest.fixture
def build(
    schemas: dict[str, ToolSchema],
    capabilities: tuple[ToolCapability, ...],
    source: SourceFactory,
) -> Callable[..., CompileResult]:
    """Compile against the fixture surface, with Kenya's source discovered for `annual_debt_service`."""

    def _compile(
        plan: Plan,
        translation: Translation,
        *,
        discovered: dict[str, SelectedSource] | None = None,
        surface: dict[str, ToolSchema] | None = None,
        table: Sequence[ToolCapability] | None = None,
    ) -> CompileResult:
        return compile_plan(
            plan=plan,
            translation=translation,
            schemas=schemas if surface is None else surface,
            discovered={"annual_debt_service": source()} if discovered is None else discovered,
            capabilities=capabilities if table is None else table,
        )

    return _compile


# --- The happy paths ---------------------------------------------------------------


def test_a_retrieval_then_an_aggregate_compiles_to_two_bound_steps(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
) -> None:
    plan = _draft([decision()], list(requirements))

    result = build(plan, _translation(_retrieve(), _aggregate()))

    assert result.ok, result.issues
    workflow = result.workflow
    assert workflow is not None
    retrieve, totals = workflow.steps
    assert (retrieve.tool.server, retrieve.tool.name) == ("data-mcp", "get_data")
    assert retrieve.args == {"spec_id": SPEC_KENYA}
    assert retrieve.bindings == {}
    assert (totals.tool.server, totals.tool.name) == ("analysis-mcp", "aggregate")
    # The compiler wrote the frame grammar's period column; the proposal said "period".
    assert totals.args == {"aggregation": "sum", "group_by": ["time_period"]}
    assert totals.bindings == {
        "frame_ref": Binding(from_step="debt", output=ArtifactKind.FRAME_REF)
    }
    assert [(b.requirement_id, b.step_id, b.spec_id) for b in workflow.evidence_bindings] == [
        ("annual_debt_service", "debt", SPEC_KENYA)
    ]
    assert [s.spec_id for s in workflow.sources] == [SPEC_KENYA]
    assert workflow.terminal_steps == ("totals",)
    # The source's informational findings come back as warnings -- which ones a
    # clean source raises is `test_evidence.py`'s to pin -- and they are on the
    # workflow too, so approving the plan approves them.
    assert "unit_matches" in [w.code.value for w in result.warnings]
    assert workflow.warnings == result.warnings


def test_an_unread_dataset_requirement_beside_a_derived_one_compiles_to_two_terminals(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
) -> None:
    """Under `answer_mode="series"`, a dataset requirement no calculation
    reads is a terminal answer in its own right. A plan can pair one
    calculation over one retrieval with a second, separate retrieval nothing
    reads, such as asking for Kenya's total debt service and its population
    series in one turn. Each retrieval compiles to its own terminal step,
    with no join or derived requirement tying them together."""
    population = requirement(id="population", measure="population")
    plan = _draft(
        [decision()],
        [requirement(), derived_requirement(), population],
        answer_mode=AnswerMode.SERIES,
    )
    discovered = {"annual_debt_service": source(), "population": source(spec_id=SPEC_OTHER)}

    result = build(
        plan,
        Translation(
            operations=(
                _retrieve(),
                _aggregate(),
                _retrieve(id="pop", requirement_id="population", spec_id=SPEC_OTHER),
            ),
            terminal=("totals", "pop"),
        ),
        discovered=discovered,
    )

    assert result.ok, result.issues
    workflow = result.workflow
    assert workflow is not None
    assert workflow.terminal_steps == ("totals", "pop")
    assert {s.id for s in workflow.steps} == {"debt", "pop", "totals"}


def test_a_compiled_workflow_completes_the_draft_plan(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
) -> None:
    plan = _draft([decision()], list(requirements))
    translation = _translation(_retrieve(), _aggregate())

    result = build(plan, translation)
    assert result.workflow is not None
    translated = plan.with_translation(translation=translation, workflow=result.workflow)

    assert translated.status is PlanStatus.PENDING_APPROVAL
    assert translated.workflow == result.workflow


def _two_chains(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
) -> tuple[Plan, tuple[Operation, ...]]:
    """A plan with two independent retrieve-then-sum chains, and the operations carrying it out."""
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    gdp_totals = derived_requirement(id="gdp_totals", input_id="annual_gdp")
    plan = _draft([decision()], [requirement(), derived_requirement(), gdp, gdp_totals])
    operations = (
        _retrieve(),
        _aggregate(),
        _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER),
        _aggregate(id="gdp_sum", requirement_id="gdp_totals", input="gdp"),
    )
    return plan, operations


def test_a_reversed_listing_compiles_to_byte_identical_workflow_json(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
) -> None:
    # Two independent chains: listed one way, the translator's order and a
    # dependency order agree; reversed, they do not. The workflow is hashed
    # into the approved revision, so the same operations have to compile to
    # the same bytes whichever way the translator happened to list them.
    plan, operations = _two_chains(decision, requirement, derived_requirement)
    discovered = {"annual_debt_service": source(), "annual_gdp": source(spec_id=SPEC_OTHER)}

    listed = build(
        plan,
        Translation(operations=operations, terminal=("totals", "gdp_sum")),
        discovered=discovered,
    )
    reversed_ = build(
        plan,
        Translation(operations=operations[::-1], terminal=("gdp_sum", "totals")),
        discovered=discovered,
    )

    assert listed.ok and reversed_.ok, (listed.issues, reversed_.issues)
    assert listed.workflow is not None and reversed_.workflow is not None
    assert listed.workflow.model_dump_json() == reversed_.workflow.model_dump_json()
    # By requirement id, then operation id; the terminals follow the steps.
    assert [s.id for s in listed.workflow.steps] == ["debt", "gdp", "totals", "gdp_sum"]
    assert listed.workflow.terminal_steps == ("totals", "gdp_sum")
    warned_for = [w.requirement_id for w in listed.warnings]
    assert warned_for == sorted(warned_for)
    assert set(warned_for) == {"annual_debt_service", "annual_gdp"}


def test_every_step_precedes_the_steps_reading_it_under_any_listing(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
) -> None:
    plan, operations = _two_chains(decision, requirement, derived_requirement)
    discovered = {"annual_debt_service": source(), "annual_gdp": source(spec_id=SPEC_OTHER)}
    workflows = []
    for listing in permutations(operations):
        result = build(
            plan,
            Translation(operations=listing, terminal=("totals", "gdp_sum")),
            discovered=discovered,
        )
        assert result.workflow is not None, result.issues
        workflows.append(result.workflow)

    for workflow in workflows:
        position = {step.id: index for index, step in enumerate(workflow.steps)}
        for step in workflow.steps:
            for binding in step.bindings.values():
                assert position[binding.from_step] < position[step.id], workflow.steps
    assert len({workflow.model_dump_json() for workflow in workflows}) == 1


def _two_role_source(source: SourceFactory) -> SelectedSource:
    """A source resolving Kenya as the recipient and China as the creditor."""
    return source(
        entities=(
            ResolvedEntity(role="recipient", ref="country/KEN", label="Kenya"),
            ResolvedEntity(role="creditor", ref="country/CHN", label="China"),
        )
    )


@pytest.mark.parametrize(
    ("two_roles", "columns"),
    [(False, ["destination", "time_period"]), (True, ["recipient", "time_period"])],
    ids=["one-role", "two-roles"],
)
def test_grouping_by_entity_writes_only_the_role_columns_the_requirement_resolves_under(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
    two_roles: bool,
    columns: list[str],
) -> None:
    # With two roles the plan names Kenya alone and the source also resolves a
    # creditor. Grouping by the creditor column would split the answer along a
    # line the plan never stated, so only the column Kenya resolved under is a key.
    plan = _draft(
        [decision()],
        [requirement(), derived_requirement(group_by=(GroupBy.ENTITY, GroupBy.PERIOD))],
    )

    result = build(
        plan,
        _translation(_retrieve(), _aggregate(group_by=(GroupBy.ENTITY, GroupBy.PERIOD))),
        discovered={"annual_debt_service": _two_role_source(source) if two_roles else source()},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[1].args["group_by"] == columns


def test_a_growth_step_writes_the_window_as_years_and_the_entity_columns(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
) -> None:
    growth_req = GrowthRequirement(
        id="growth_of_debt",
        decision_ids=["measure"],
        input_id="annual_debt_service",
        window_start=2015,
        window_end=2023,
    )
    plan = _draft([decision()], [requirement(), growth_req])
    change = GrowthOperation(
        id="change",
        requirement_id="growth_of_debt",
        input="debt",
        window_start=2015,
        window_end=2023,
    )

    result = build(plan, _translation(_retrieve(), change, terminal=["change"]))

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[1]
    assert step.tool.name == "growth"
    assert step.args == {"window_start": "2015", "window_end": "2023", "entity_by": ["destination"]}
    assert step.bindings == {"frame_ref": Binding(from_step="debt", output=ArtifactKind.FRAME_REF)}


def _two_country_plan(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    comparison: EvidenceRequirement,
    *derived: EvidenceRequirement,
) -> Plan:
    """A plan whose dataset requirement names Kenya and Ghana, read by `derived` and `comparison`.

    Compile it against `wide_source()`: the requirement names two entities,
    so a source resolving Kenya alone cannot serve it.
    """
    comparison_decision = decision(
        slot="comparison",
        options=["Kenya against Ghana", "Kenya on its own"],
        chosen="Kenya against Ghana",
    )
    two = requirement(
        decision_ids=["measure", "comparison"],
        entities=[Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")],
    )
    return _draft([decision(), comparison_decision], [two, *derived, comparison])


def test_comparing_two_entities_of_one_retrieval_binds_each_side_by_role_and_ref(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    # The proposal names the entities as the requirement does; the compiler
    # writes the source's own column and value, so nothing is guessed.
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="debt", entity="Kenya"),
        right=Side(input="debt", entity="Ghana"),
    )
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure", "comparison"],
        minuend=RequirementSide(input_id="annual_debt_service", entity="Ghana"),
        subtrahend=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
    )

    result = build(
        _two_country_plan(decision, requirement, comparison),
        _translation(_retrieve(), gap, terminal=["gap"]),
        discovered={"annual_debt_service": wide_source()},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[1]
    assert step.tool.name == "compare"
    assert step.args == {
        "left_entity": {"destination": "country/KEN"},
        "right_entity": {"destination": "country/GHA"},
    }
    assert step.bindings == {"frame_ref": Binding(from_step="debt", output=ArtifactKind.FRAME_REF)}


def test_comparing_two_retrievals_binds_both_frames(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="annual_gdp"),
        subtrahend=RequirementSide(input_id="annual_debt_service"),
    )
    plan = _draft([decision()], [requirement(), gdp, comparison])
    gap = CompareOperation(
        id="gap", requirement_id="gap", left=Side(input="debt"), right=Side(input="gdp")
    )
    retrieve_gdp = _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, gap, terminal=["gap"]),
        discovered={"annual_debt_service": source(), "annual_gdp": source(spec_id=SPEC_OTHER)},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert step.args == {}
    assert step.bindings == {
        "frame_ref": Binding(from_step="debt", output=ArtifactKind.FRAME_REF),
        "right_frame_ref": Binding(from_step="gdp", output=ArtifactKind.FRAME_REF),
    }
    assert [s.spec_id for s in result.workflow.sources] == [SPEC_KENYA, SPEC_OTHER]


def test_a_difference_subtracts_its_subtrahend_from_its_minuend(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # "Disbursements minus debt service". analysis-mcp's `compare` takes its
    # right frame minus its left, so the minuend's retrieval binds
    # `right_frame_ref` and the subtrahend's binds `frame_ref`.
    disbursements = requirement(id="disbursements", measure="disbursements")
    debt_service = requirement(id="debt_service", measure="external debt service paid")
    net = ComparisonRequirement(
        id="net",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="disbursements"),
        subtrahend=RequirementSide(input_id="debt_service"),
    )
    plan = _draft([decision()], [disbursements, debt_service, net])
    sources = {"disbursements": source(spec_id=SPEC_OTHER), "debt_service": source()}
    translation = build_translation(
        plan, {requirement_id: s.spec_id for requirement_id, s in sources.items()}
    )

    result = build(plan, translation, discovered=sources)

    assert result.ok, result.issues
    assert result.workflow is not None
    (step,) = [step for step in result.workflow.steps if step.id == "net"]
    assert step.tool.name == "compare"
    assert step.bindings == {
        "frame_ref": Binding(from_step="debt_service", output=ArtifactKind.FRAME_REF),
        "right_frame_ref": Binding(from_step="disbursements", output=ArtifactKind.FRAME_REF),
    }


@pytest.mark.parametrize(
    ("limit", "written"), [({}, {}), ({"limit": 10}, {"limit": 10})], ids=["no-limit", "limit"]
)
def test_a_rank_step_writes_the_sources_role_columns_as_rank_by(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    limit: dict[str, Any],
    written: dict[str, int],
) -> None:
    # Without a limit the step carries no `limit` key at all, so the tool keeps
    # every ranked entity.
    rank_req, ranked = _rank_over(
        "annual_debt_service",
        reads="debt",
        decision_ids=["measure"],
        reduction=Reduction.SUM,
        **limit,
    )
    plan = _draft(
        [decision(fixes=DecisionFixes(among=RankAmong.POPULATION))], [requirement(), rank_req]
    )

    result = build(plan, _translation(_retrieve(), ranked, terminal=["ranked"]))

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[1]
    assert step.tool.name == "rank"
    assert step.args == {
        "rank_by": ["destination"],
        "ascending": False,
        "aggregation": "sum",
        **written,
    }
    assert step.bindings == {"frame_ref": Binding(from_step="debt", output=ArtifactKind.FRAME_REF)}


def test_a_rank_step_ranks_by_the_role_column_the_requirement_resolves_under(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # A rank is per entity by construction, so the creditor the plan never
    # named is not pooled -- but it is not a ranking key either.
    rank_req, ranked = _rank_over(
        "annual_debt_service", reads="debt", decision_ids=["measure"], reduction=Reduction.SUM
    )
    plan = _draft(
        [decision(fixes=DecisionFixes(among=RankAmong.POPULATION))], [requirement(), rank_req]
    )

    result = build(
        plan,
        _translation(_retrieve(), ranked, terminal=["ranked"]),
        discovered={"annual_debt_service": _two_role_source(source)},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[1].args["rank_by"] == ["recipient"]


def _two_role_requirement(**overrides: Any) -> DatasetRequirement:
    """A requirement naming Kenya as debtor and France and Germany as creditor.

    Two roles, both named, so a rank over it needs an axis to say which one
    it ranks by -- unlike `_two_role_source`, whose surplus role the
    requirement never names at all and which the retrieval shape drops on
    its own.
    """
    fields: dict[str, Any] = {
        "id": "annual_debt_service",
        "decision_ids": ["measure"],
        "measure": "external debt service paid",
        "entities": [
            Entity(name="Kenya", role="debtor"),
            Entity(name="France", role="creditor"),
            Entity(name="Germany", role="creditor"),
        ],
        "period": Period(start=2015, end=2024),
        "unit": Unit(currency="USD", prices="current"),
    }
    return DatasetRequirement(**(fields | overrides))


def _two_role_creditor_source(source: SourceFactory, **overrides: Any) -> SelectedSource:
    """A source resolving Kenya as debtor and France and Germany as creditor -- as named, no surplus."""
    fields: dict[str, Any] = {
        "entities": (
            ResolvedEntity(role="debtor", ref="country/KEN", label="Kenya"),
            ResolvedEntity(role="creditor", ref="country/FRA", label="France"),
            ResolvedEntity(role="creditor", ref="country/DEU", label="Germany"),
        )
    }
    return source(**(fields | overrides))


def test_a_two_role_rank_without_an_axis_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # Without this check, `_rank_arguments` writes every role column into
    # `rank_by` once none of the requirement's own entities resolve against
    # the discovered source (`harness.pipeline.compilation.shapes._retrieve_resolved`' own fallback to "every column
    # the source has"), and the engine would rank debtor-creditor pairs
    # rather than refuse for want of an axis. The plan itself only ever sees
    # the one role its own entities name -- "Kenya" never resolving is a
    # fact only source discovery reveals -- so this is a case the compiler
    # alone can catch.
    rank_req, ranked = _rank_over("annual_debt_service", reads="debt", reduction=Reduction.SUM)
    population = decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))
    plan = _draft([decision(), population], [requirement(), rank_req])
    unmatched_source = source(
        entities=(
            ResolvedEntity(role="debtor", ref="country/UGA", label="Uganda"),
            ResolvedEntity(role="creditor", ref="country/FRA", label="France"),
        )
    )

    result = build(
        plan,
        _translation(_retrieve(), ranked, terminal=["ranked"]),
        discovered={"annual_debt_service": unmatched_source},
    )

    assert Code.RANK_AXIS_REQUIRED in _codes(result)
    assert result.workflow is None


def test_a_rank_writes_only_the_axis_column(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # The fix: naming an axis over a two-role input writes that column
    # alone, not both -- `rank_by` is never a debtor-creditor pair.
    rank_req, ranked = _rank_over(
        "annual_debt_service", reads="debt", axis="creditor", reduction=Reduction.SUM
    )
    population = decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))
    plan = _draft([decision(), population], [_two_role_requirement(), rank_req])

    result = build(
        plan,
        _translation(_retrieve(), ranked, terminal=["ranked"]),
        discovered={"annual_debt_service": _two_role_creditor_source(source)},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert step.args == {"rank_by": ["creditor"], "ascending": False, "aggregation": "sum"}


def test_a_named_rank_over_a_wider_source_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # A `named` rank claims to rank exactly the entities a filter narrowed
    # its axis to (here, France and Germany as creditor); the debtor role is
    # never filtered, so a source resolving a surplus debtor (Uganda, which
    # the requirement never names) leaks into what the rank reduces over,
    # unseen.
    filter_req, filter_op = _filter_over(
        "annual_debt_service",
        id="named_creditors",
        predicates=(EntityIn(names=("France", "Germany"), role="creditor"),),
        reads="debt",
    )
    rank_req, ranked_op = _rank_over(
        "named_creditors",
        reads="named_creditors",
        decision_ids=["measure"],
        among=RankAmong.NAMED,
        axis="creditor",
        reduction=Reduction.SUM,
    )
    plan = _draft([decision()], [_two_role_requirement(), filter_req, rank_req])
    wide_creditor_source = _two_role_creditor_source(
        source,
        entities=(
            ResolvedEntity(role="debtor", ref="country/KEN", label="Kenya"),
            ResolvedEntity(role="debtor", ref="country/UGA", label="Uganda"),
            ResolvedEntity(role="creditor", ref="country/FRA", label="France"),
            ResolvedEntity(role="creditor", ref="country/DEU", label="Germany"),
        ),
    )

    result = build(
        plan,
        _translation(_retrieve(), filter_op, ranked_op, terminal=["ranked"]),
        discovered={"annual_debt_service": wide_creditor_source},
    )

    width_issues = [i for i in result.issues if i.code is Code.SOURCE_WIDER_THAN_REQUIREMENT]
    assert len(width_issues) == 1, result.issues
    assert width_issues[0].operation_id == "ranked"


@pytest.mark.parametrize(
    ("surplus", "code"),
    [
        (
            ResolvedEntity(role="debtor", ref="country/UGA", label="Uganda"),
            Code.SOURCE_WIDER_THAN_REQUIREMENT,
        ),
        (ResolvedEntity(role="creditor", ref="country/GBR", label="United Kingdom"), None),
    ],
    ids=["off_axis", "on_axis"],
)
def test_a_population_rank_over_a_column_its_requirement_names_a_party_on_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    surplus: ResolvedEntity,
    code: Code | None,
) -> None:
    """A debtor the requirement does not name is summed into each creditor's value, and
    is refused as wider than the requirement, with a filter to add. A creditor it does
    not name sits in the field the rank ranks, the wider field a `population` rank
    states, so the rank compiles."""
    rank_req, ranked_op = _rank_over(
        "annual_debt_service", reads="debt", axis="creditor", reduction=Reduction.SUM
    )
    population = decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))
    plan = _draft([decision(), population], [_two_role_requirement(), rank_req])
    wide_source = _two_role_creditor_source(
        source,
        entities=(
            ResolvedEntity(role="debtor", ref="country/KEN", label="Kenya"),
            ResolvedEntity(role="creditor", ref="country/FRA", label="France"),
            ResolvedEntity(role="creditor", ref="country/DEU", label="Germany"),
            surplus,
        ),
    )

    result = build(
        plan,
        _translation(_retrieve(), ranked_op, terminal=["ranked"]),
        discovered={"annual_debt_service": wide_source},
    )

    assert [(issue.code, issue.operation_id) for issue in result.issues] == (
        [(code, "ranked")] if code is not None else []
    )
    if code is not None:
        described = _DESCRIBED_FILTER.search(result.issues[0].reason)
        assert described is not None, result.issues[0].reason
        assert described.groups() == ("annual_debt_service", "debtor")


def test_a_population_rank_is_not_reported_for_a_column_its_requirement_names_nobody_on(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    """None of Kenya, France and Germany resolves, so the retrieval holds every column the
    source binds, all of them unnamed. Evidence refuses the names; the rank is not
    reported, since no filter keeping named parties could narrow a debtor column the
    requirement names nobody on."""
    rank_req, ranked_op = _rank_over(
        "annual_debt_service", reads="debt", axis="creditor", reduction=Reduction.SUM
    )
    population = decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))
    plan = _draft([decision(), population], [_two_role_requirement(), rank_req])
    unnamed = _two_role_creditor_source(
        source,
        entities=(
            ResolvedEntity(role="debtor", ref="country/UGA", label="Uganda"),
            ResolvedEntity(role="debtor", ref="country/TZA", label="Tanzania"),
            ResolvedEntity(role="creditor", ref="country/GBR", label="United Kingdom"),
            ResolvedEntity(role="creditor", ref="country/ITA", label="Italy"),
        ),
    )

    result = build(
        plan,
        _translation(_retrieve(), ranked_op, terminal=["ranked"]),
        discovered={"annual_debt_service": unnamed},
    )

    assert not result.ok
    assert Code.SOURCE_WIDER_THAN_REQUIREMENT not in _codes(result), result.issues


def test_a_rank_of_donors_per_recipient_over_one_wide_definition_needs_each_read_narrowed(
    build: Callable[..., CompileResult],
) -> None:
    """ "Which were the top 6 donors to each of Afghanistan, Somalia and Haiti in 2020?",
    read three times from dev `search`'s one definition binding all three recipients. Unfiltered, each rank sums the three recipients into
    each donor's figure and is refused, with the repair of a filter on the read; naming
    the other two recipients on the read would rank their pooled aid. With each read
    filtered to its recipient, it compiles, each filter keeping its own recipient."""
    source = three_recipients.source()
    discovered = {three_recipients.read_id(name): source for name in three_recipients.RECIPIENTS}
    pins = dict.fromkeys(discovered, source.spec_id)

    wide = three_recipients.top_donors_plan()
    refused = build(wide, build_translation(wide, pins), discovered=discovered)
    narrowed = three_recipients.top_donors_plan(filtered=True)
    compiled = build(narrowed, build_translation(narrowed, pins), discovered=discovered)

    assert sorted((issue.code, issue.operation_id) for issue in refused.issues) == sorted(
        (Code.SOURCE_WIDER_THAN_REQUIREMENT, three_recipients.rank_id(name))
        for name in three_recipients.RECIPIENTS
    )
    action = _compile_failure_action(
        list(refused.issues),
        requirement_of={
            three_recipients.rank_id(n): three_recipients.rank_id(n)
            for n in three_recipients.RECIPIENTS
        },
    )
    assert action.arguments["constraint"] == Code.SOURCE_WIDER_THAN_REQUIREMENT.value
    assert action.arguments["repair"] == permitted_repair(Code.SOURCE_WIDER_THAN_REQUIREMENT)
    assert compiled.workflow is not None, compiled.issues
    steps = {step.operation_id: step for step in compiled.workflow.steps}
    assert {
        name: steps[three_recipients.filter_id(name)].args["predicates"]
        for name in three_recipients.RECIPIENTS
    } == {
        name: [{"kind": "category_match", "column": "destination", "values": [ref]}]
        for name, ref in three_recipients.REFS.items()
    }


def _recipient_rank_over(axis: str | None) -> Plan:
    """`three_recipients.recipient_rank_plan` with its rank's `axis` set to `axis`, past
    the plan's own validation, as a translation may carry it to the compiler."""
    plan = three_recipients.recipient_rank_plan()
    return plan.model_copy(
        update={
            "evidence_requirements": tuple(
                r.model_copy(update={"axis": axis}) if isinstance(r, RankRequirement) else r
                for r in plan.evidence_requirements
            )
        }
    )


def test_a_population_rank_stating_no_reduction_is_reported_for_that_alone(
    build: Callable[..., CompileResult],
) -> None:
    """Each rank of donors over its wide read states no reduction. The rank is refused
    for the missing reduction alone, so the planner repairs one fault a round; the width
    check reads the reduction to say what the rank does with the other recipients."""
    source = three_recipients.source()
    written = three_recipients.top_donors_plan()
    plan = written.model_copy(
        update={
            "evidence_requirements": tuple(
                r.model_copy(update={"reduction": None}) if isinstance(r, RankRequirement) else r
                for r in written.evidence_requirements
            )
        }
    )
    pins = {three_recipients.read_id(name): source.spec_id for name in three_recipients.RECIPIENTS}

    compiled = build(plan, build_translation(plan, pins), discovered=dict.fromkeys(pins, source))

    assert sorted((i.code, i.operation_id) for i in compiled.issues) == sorted(
        (Code.RANK_REDUCTION_REQUIRED, three_recipients.rank_id(name))
        for name in three_recipients.RECIPIENTS
    )


# What the rank's own checks report for an axis naming no one column of its input:
# none over a frame of two role columns, and the place phrase, which names neither.
_UNRESOLVED_AXIS_CODES: dict[str | None, tuple[Code, ...]] = {
    None: (Code.INPUT_SHAPE_UNSUPPORTED, Code.RANK_AXIS_REQUIRED),
    "country": (Code.INPUT_SHAPE_UNSUPPORTED,),
}


@pytest.mark.parametrize("axis", ["recipient", None, "country"])
def test_a_population_rank_over_a_read_naming_one_recipient_ranks_every_recipient(
    build: Callable[..., CompileResult], axis: str | None
) -> None:
    """Afghanistan's rank among recipients, over a read naming Afghanistan whose pin binds
    three recipients. Over its axis, the wider field it ranks, it compiles over all
    three. An axis naming no one column of its input is reported by the rank's own
    checks, never as a source wider than 'aid', whose filter would rank Afghanistan
    alone."""
    source = three_recipients.source()
    plan = _recipient_rank_over(axis)

    compiled = build(
        plan, build_translation(plan, {"aid": source.spec_id}), discovered={"aid": source}
    )

    if axis == "recipient":
        assert compiled.workflow is not None, compiled.issues
        assert compiled.issues == ()
        return
    assert sorted((i.code, i.operation_id) for i in compiled.issues) == sorted(
        (code, "top_recipients") for code in _UNRESOLVED_AXIS_CODES[axis]
    )


def _total_over(read: DatasetRequirement, kept: EntityIn | None = None) -> Plan:
    """`read` summed to one figure, through a filter with `kept` when it is given."""
    filtered = (
        [FilterRequirement(id="kept", input_id=read.id, predicates=(kept,))]
        if kept is not None
        else []
    )
    return Plan(
        question="How much in total?",
        answer_mode=AnswerMode.COMPUTED,
        evidence_requirements=[
            read,
            *filtered,
            AggregateRequirement(
                id="total",
                input_id="kept" if kept is not None else read.id,
                reduction=Reduction.SUM,
                group_by=(),
            ),
        ],
        asks=("The total",),
        answered=(AskAnswer(ask=0, outputs=("total",)),),
        status=PlanStatus.DRAFT,
    )


_DESCRIBED_FILTER = re.compile(r"filter '([^']+)'(?: on '([^']+)')? to the parties it names")


def _compile_total(
    build: Callable[..., CompileResult], read: DatasetRequirement, source: SelectedSource, **kw: Any
) -> CompileResult:
    plan = _total_over(read, **kw)
    return build(
        plan, build_translation(plan, {read.id: source.spec_id}), discovered={read.id: source}
    )


def test_the_filter_a_source_wider_refusal_names_for_a_roleless_entity_compiles(
    build: Callable[..., CompileResult],
) -> None:
    """'aid' names Afghanistan with no role over a definition binding three recipients,
    and the total sums all three. The refusal names the filter on the place phrase, the
    one a filter keeps a role-less entity by, and that filter compiles."""
    source = three_recipients.source()
    read = DatasetRequirement(
        id="aid",
        measure="official development assistance net disbursements",
        entities=[Entity(name="Afghanistan")],
        across=("donor",),
        period=Period(start=2020, end=2020),
        source_spec_id=source.spec_id,
    )

    (refusal,) = _compile_total(build, read, source).issues
    described = _DESCRIBED_FILTER.search(refusal.reason)
    assert described is not None, refusal.reason
    repaired = _compile_total(
        build, read, source, kept=EntityIn(names=("Afghanistan",), role=described[2])
    )

    assert (refusal.code, refusal.operation_id, refusal.requirement_id) == (
        Code.SOURCE_WIDER_THAN_REQUIREMENT,
        "total",
        "aid",
    )
    assert described.groups() == ("aid", PLACE_PHRASE)
    assert repaired.workflow is not None, repaired.issues
    assert repaired.issues == ()


@pytest.mark.parametrize(
    "named",
    [
        pytest.param((Entity(name="Kenya"), Entity(name="France")), id="role-less-on-two-columns"),
        pytest.param(
            (Entity(name="Kenya", role="debtor"), Entity(name="Uganda")),
            id="stated-and-role-less-on-one-column",
        ),
    ],
)
def test_a_source_wider_repair_names_no_role_a_filter_could_not_take(
    build: Callable[..., CompileResult], source: SourceFactory, named: tuple[Entity, ...]
) -> None:
    """Where no one phrase would pass a filter's checks for the column, the place phrase
    naming two place columns, or a stated role one of the column's entities is not stated
    under, the repair names the filter with no role."""
    wide = _two_role_creditor_source(
        source,
        entities=(
            ResolvedEntity(role="debtor", ref="country/KEN", label="Kenya"),
            ResolvedEntity(role="debtor", ref="country/UGA", label="Uganda"),
            ResolvedEntity(role="debtor", ref="country/TZA", label="Tanzania"),
            ResolvedEntity(role="creditor", ref="country/FRA", label="France"),
        ),
    )
    read = _two_role_requirement(entities=list(named), source_spec_id=wide.spec_id, decision_ids=[])

    issues = [
        issue
        for issue in _compile_total(build, read, wide).issues
        if issue.code is Code.SOURCE_WIDER_THAN_REQUIREMENT
    ]

    assert [(i.operation_id, i.requirement_id) for i in issues] == [("total", read.id)]
    described = _DESCRIBED_FILTER.search(issues[0].reason)
    assert described is not None, issues[0].reason
    assert described.groups() == (read.id, None)


_G7_DONORS = (
    ResolvedEntity(role="origin", ref="country/USA", label="United States of America"),
    ResolvedEntity(role="origin", ref="country/FRA", label="France"),
)
_AFRICAN_RECIPIENTS = (
    ResolvedEntity(role="destination", ref="country/KEN", label="Kenya"),
    ResolvedEntity(role="destination", ref="country/GHA", label="Ghana"),
)


def _g7_to_africa(source: SourceFactory) -> SelectedSource:
    """A source binding the G7's donors and Africa's recipients, each set named beside them."""
    return source(
        entities=(*_G7_DONORS, *_AFRICAN_RECIPIENTS),
        groups=(
            ResolvedGroup(role="origin", label="G7", members=("country/USA", "country/FRA")),
            ResolvedGroup(
                role="destination",
                label="Africa",
                ref="africa",
                members=("country/KEN", "country/GHA"),
            ),
        ),
    )


def _g7_to_africa_requirement(requirement: RequirementFactory) -> DatasetRequirement:
    return requirement(
        entities=[Entity(name="G7", role="donor"), Entity(name="Africa", role="recipient")]
    )


def test_a_period_sum_over_groups_named_on_both_roles_is_not_wider_than_the_requirement(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
) -> None:
    # "G7" and "Africa" each name a set whose members the source binds, so
    # every member is named and none is surplus to the period sum.
    plan = _draft([decision()], [_g7_to_africa_requirement(requirement), derived_requirement()])

    result = build(
        plan,
        _translation(_retrieve(), _aggregate()),
        discovered={"annual_debt_service": _g7_to_africa(source)},
    )

    assert result.ok, result.issues


_G7_ANSWER = json.loads(
    (
        Path(__file__).parents[4]
        / "data-mcp/tests/fixtures-v2"
        / "aggregate--aggregate-cumulative-oda-g7-africa--recording.searches_0_envelope.json"
    ).read_text()
)
# The search part the answer answers.
_G7_ASKED = RECORDED_SEARCH_PARTS["aggregate-cumulative-oda-g7-africa"]
# The definition dfo-apis stores for the G7 dataset.
_G7_DEFINITION = identity_v2.made(
    family="provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|",
    roles={"provider": ["GroupOfSeven"], "recipient": ["DACAfrica"]},
    shape={"measure": "amount", "population_type": "FinancialFlow"},
    window={"kind": "range", "from": 1965, "to": 2024},
)


def _stored_g7_source() -> SelectedSource:
    """The G7 source as a pin of it reads it: the block `store_search` keeps from the
    digest, with the definition the digest holds for its dataset."""
    state: dict[str, Any] = {}
    spec_id = _G7_ANSWER["parts"][0]["dataset"]["id"]
    digest = answer_digest(
        _G7_ANSWER,
        skill_descriptions={},
        request_parts=[_G7_ASKED],
        definitions={spec_id: _G7_DEFINITION},
    )
    store_search(state, digest)
    (block,) = state[ORCHESTRATOR_SPECS_KEY].values()
    return source_from_spec_block(block, definition=_G7_DEFINITION)


def _discovered_g7_source() -> SelectedSource:
    """The G7 source as discovery reads Search's answer (`outcome_from_answer`), with
    the definition dfo-apis stores for its dataset."""
    source = outcome_from_answer(_G7_ANSWER, request=_G7_ASKED).sources[0]
    return source.model_copy(update={"identity": _G7_DEFINITION})


@pytest.mark.parametrize("read", [_stored_g7_source, _discovered_g7_source])
def test_a_set_search_labels_otherwise_is_named_by_the_ref_its_text_bound(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    read: Callable[[], SelectedSource],
) -> None:
    # Search answers the text "G7", asked as the giving side, with the set
    # it labels "Group of Seven", and no graph resolve of "G7" finds it.
    source = read()
    oda = requirement(
        measure="gross disbursements of ODA",
        entities=[Entity(name="G7", role="donor"), Entity(name="Africa", role="recipient")],
        period=Period(start=1965, end=2024),
        unit=Unit(currency="USD", prices="current"),
    )
    plan = _draft([decision()], [oda, derived_requirement()])

    result = build(
        plan,
        _translation(_retrieve(spec_id=source.spec_id), _aggregate()),
        discovered={"annual_debt_service": source},
    )

    assert result.ok, result.issues


def _to(node: str, label: str) -> ResolvedEntity:
    return ResolvedEntity(role="destination", ref=node, label=label)


def _bound(text: str, *refs: str) -> BoundEntity:
    return BoundEntity(identity=text, text=text, refs=refs)


# A set beside another party on one side: the source's fields, and the names of the set and
# of the other party.
_AFRICA_BY_MEMBER_AND_INDIA: dict[str, Any] = {
    "entities": (
        _to("country/KEN", "Kenya"),
        _to("country/NGA", "Nigeria"),
        _to("country/IND", "India"),
    ),
    "groups": (
        ResolvedGroup(
            role="destination",
            label="Africa",
            ref="africa",
            members=("country/KEN", "country/NGA"),
        ),
    ),
    "bound_refs": (
        _bound("Africa", "africa", "country/KEN", "country/NGA"),
        _bound("India", "country/IND"),
    ),
}
_AFRICA_AS_TOTAL_AND_INDIA: dict[str, Any] = {
    "entities": (_to("DACAfrica", "Africa (DAC)"), _to("country/IND", "India")),
    "groups": (
        ResolvedGroup(role="destination", label="Africa (DAC)", ref="africa", total="DACAfrica"),
    ),
    "bound_refs": (_bound("Africa", "DACAfrica"), _bound("India", "country/IND")),
}
_AFRICA_AS_TOTAL_WITH_ITS_MEMBERS = ResolvedGroup(
    role="destination",
    label="Africa",
    ref="africa",
    total="DACAfrica",
    members=("country/KEN", "country/NGA"),
)
_DONOR_TOTALS_AND_SAUDI_ARABIA: dict[str, Any] = {
    "entities": tuple(
        ResolvedEntity(role="origin", ref=ref, label=label)
        for label, ref in (
            ("official donors (DAC)", "DACOfficialDonors"),
            ("private donors (DAC)", "DACPrivateDonors"),
            ("Saudi Arabia", "country/SAU"),
        )
    ),
    "groups": tuple(
        ResolvedGroup(role="origin", label=label, ref=ref, total=ref)
        for label, ref in (
            ("official donors (DAC)", "DACOfficialDonors"),
            ("private donors (DAC)", "DACPrivateDonors"),
        )
    ),
    "bound_refs": (
        _bound("official donors", "DACOfficialDonors"),
        _bound("private donors", "DACPrivateDonors"),
        _bound("Saudi Arabia", "country/SAU"),
    ),
}


def _reads_names(names: Sequence[str], role: str) -> DatasetRequirement:
    return DatasetRequirement(
        id="aid",
        measure="official development assistance",
        entities=[Entity(name=name, role=role) for name in names],
        period=Period(start=2022, end=2022),
        source_spec_id=SPEC_KENYA,
    )


@pytest.mark.parametrize(
    ("fields", "names", "role", "kept", "column", "refs"),
    [
        pytest.param(
            _AFRICA_BY_MEMBER_AND_INDIA,
            ("Africa", "India"),
            "recipient",
            ("India",),
            "destination",
            ["country/IND"],
            id="the-party-beside-the-members",
        ),
        pytest.param(
            _AFRICA_BY_MEMBER_AND_INDIA
            | {
                "entities": _AFRICA_BY_MEMBER_AND_INDIA["entities"][:2],
                "bound_refs": (
                    _bound("Africa", "africa", "country/KEN", "country/NGA"),
                    _bound("Kenya", "country/KEN"),
                ),
            },
            ("Africa", "Kenya"),
            "recipient",
            ("Africa",),
            "destination",
            ["country/KEN", "country/NGA"],
            id="set-and-one-of-its-members",
        ),
        pytest.param(
            _AFRICA_BY_MEMBER_AND_INDIA,
            ("Africa", "India"),
            "recipient",
            ("Africa",),
            "destination",
            ["country/KEN", "country/NGA"],
            id="set-by-its-members",
        ),
        pytest.param(
            _AFRICA_BY_MEMBER_AND_INDIA | {"bound_refs": ()},
            ("Africa",),
            "recipient",
            ("Africa",),
            "destination",
            ["country/KEN", "country/NGA"],
            id="set-by-its-members-in-a-search-with-no-rows",
        ),
        pytest.param(
            _AFRICA_AS_TOTAL_AND_INDIA,
            ("Africa", "India"),
            "recipient",
            ("Africa",),
            "destination",
            ["DACAfrica"],
            id="set-as-its-total",
        ),
        pytest.param(
            _AFRICA_AS_TOTAL_AND_INDIA,
            ("Africa", "India"),
            "recipient",
            ("Africa", "India"),
            "destination",
            ["DACAfrica", "country/IND"],
            id="total-and-the-party-beside-it",
        ),
        pytest.param(
            {
                "entities": (_to("DACAfrica", "Africa"), _to("country/KEN", "Kenya")),
                "groups": (_AFRICA_AS_TOTAL_WITH_ITS_MEMBERS,),
            },
            ("Africa", "Kenya"),
            "recipient",
            ("Africa",),
            "destination",
            ["DACAfrica"],
            id="set-as-its-total-beside-a-member",
        ),
        pytest.param(
            _DONOR_TOTALS_AND_SAUDI_ARABIA,
            ("official donors", "private donors", "Saudi Arabia"),
            "donor",
            ("official donors",),
            "origin",
            ["DACOfficialDonors"],
            id="one-total-of-two",
        ),
        pytest.param(
            _DONOR_TOTALS_AND_SAUDI_ARABIA,
            ("official donors", "private donors", "Saudi Arabia"),
            "donor",
            ("Saudi Arabia",),
            "origin",
            ["country/SAU"],
            id="the-party-beside-the-totals",
        ),
    ],
)
def test_a_filter_naming_a_set_keeps_no_party_beside_it(
    build: Callable[..., CompileResult],
    source: SourceFactory,
    fields: dict[str, Any],
    names: tuple[str, ...],
    role: str,
    kept: tuple[str, ...],
    column: str,
    refs: list[str],
) -> None:
    result = _compile_total(
        build,
        _reads_names(names, role),
        source(**fields),
        kept=EntityIn(names=kept, role=role),
    )

    assert result.workflow is not None, result.issues
    (filtered,) = [step for step in result.workflow.steps if step.tool.name == "filter"]
    assert filtered.args["predicates"] == [
        {"kind": "category_match", "column": column, "values": refs}
    ]


@pytest.mark.parametrize("named", ["official donors", "Saudi Arabia"])
def test_a_total_and_the_party_beside_it_are_two_parties_to_a_comparison(
    source: SourceFactory, named: str
) -> None:
    """A source binding two totals and Saudi Arabia is a whole for each of them, and a read
    of the official donors is no read of Saudi Arabia."""
    held = source(**_DONOR_TOTALS_AND_SAUDI_ARABIA)
    part = _reads_names((named,), "donor")
    whole = part.model_copy(update={"id": "whole", "entities": (), "across": ("donor",)})
    share = ShareOfRequirement(
        id="share",
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="total"),
    )
    total = AggregateRequirement(
        id="total", input_id="whole", reduction=Reduction.SUM, group_by=(GroupBy.PERIOD,)
    )
    plan = Plan(
        question="What share of it all?",
        answer_mode=AnswerMode.COMPUTED,
        evidence_requirements=[part, whole, total, share],
        asks=("The share",),
        answered=(AskAnswer(ask=0, outputs=("share",)),),
        status=PlanStatus.DRAFT,
    )

    assert not divides_its_member_by_itself(plan, whole, held)
    other = {"official donors": "Saudi Arabia", "Saudi Arabia": "official donors"}[named]
    assert Reads.of(part, held) != Reads.of(_reads_names((other,), "donor"), held)


_THREE_DONORS = ("official donors", "private donors", "Saudi Arabia")


@pytest.mark.parametrize(
    ("fields", "names", "role", "named", "entity", "wholes"),
    [
        pytest.param(
            _AFRICA_AS_TOTAL_AND_INDIA,
            ("Africa", "India"),
            "recipient",
            "India",
            {"destination": "country/IND"},
            {"share": "to Africa and India"},
            id="india",
        ),
        pytest.param(
            _DONOR_TOTALS_AND_SAUDI_ARABIA,
            _THREE_DONORS,
            "donor",
            "official donors",
            {"origin": "DACOfficialDonors"},
            {"share": "from official donors, private donors and Saudi Arabia"},
            id="official-donors",
        ),
        pytest.param(
            _DONOR_TOTALS_AND_SAUDI_ARABIA,
            _THREE_DONORS,
            "donor",
            "Saudi Arabia",
            {"origin": "country/SAU"},
            {"share": "from official donors, private donors and Saudi Arabia"},
            id="saudi-arabia",
        ),
    ],
)
def test_a_share_of_sets_beside_a_party_divides_the_party_it_names(
    build: Callable[..., CompileResult],
    source: SourceFactory,
    fields: dict[str, Any],
    names: tuple[str, ...],
    role: str,
    named: str,
    entity: dict[str, str],
    wholes: dict[str, str],
) -> None:
    """One party's share of the sum over every party of one read, the set's published total
    or the party beside it. The card names the whole by every party."""
    share = ShareOfRequirement(
        id="share",
        numerator=RequirementSide(input_id="aid", entity=named),
        denominator=RequirementSide(input_id="total"),
    )
    total = AggregateRequirement(
        id="total", input_id="aid", reduction=Reduction.SUM, group_by=(GroupBy.PERIOD,)
    )
    plan = Plan(
        question="What share of it all?",
        answer_mode=AnswerMode.COMPUTED,
        evidence_requirements=[_reads_names(names, role), total, share],
        asks=("The share",),
        answered=(AskAnswer(ask=0, outputs=("share",)),),
        status=PlanStatus.DRAFT,
    )
    translation = build_translation(plan, {"aid": SPEC_KENYA})

    result = build(plan, translation, discovered={"aid": source(**fields)})

    assert result.workflow is not None, result.issues
    assert result.workflow.steps[-1].args == {"numerator_entity": entity}
    compiled = plan.with_translation(translation=translation, workflow=result.workflow)
    assert share_wholes(compiled) == wholes


@pytest.mark.parametrize("fields", [_AFRICA_BY_MEMBER_AND_INDIA, _AFRICA_AS_TOTAL_AND_INDIA])
def test_a_sum_over_a_set_and_another_party_names_both_and_reads_both(
    build: Callable[..., CompileResult], source: SourceFactory, fields: dict[str, Any]
) -> None:
    """The sum of aid to "Africa and India" keeps every party, and its fetch says so. A read
    naming Africa alone over the same source is refused, since the sum would add India."""
    both = _reads_names(("Africa", "India"), "recipient")
    plan = _total_over(both)
    translation = build_translation(plan, {both.id: SPEC_KENYA})
    result = build(plan, translation, discovered={both.id: source(**fields)})

    assert result.workflow is not None, result.issues
    assert [step.tool.name for step in result.workflow.steps] == ["get_data", "aggregate"]
    compiled = plan.with_translation(translation=translation, workflow=result.workflow)
    fetch = next(row for row in card_rows(compiled) if row["id"] == "aid")
    assert "Africa and India" in str(fetch["label"])

    alone = _compile_total(build, _reads_names(("Africa",), "recipient"), source(**fields))
    assert _codes(alone) == [Code.SOURCE_WIDER_THAN_REQUIREMENT]


def test_a_sum_by_entity_groups_two_published_totals_by_their_columns(
    build: Callable[..., CompileResult], source: SourceFactory
) -> None:
    """Aid from the G7 to Africa, each read as the total its table publishes, is one series
    under a donor column and a recipient column, and a sum by entity groups by both."""
    names = [
        {
            "kind": kind,
            "about": about,
            "node": node,
            "label": label,
            "origin": "asked",
            "total_of": node,
        }
        for kind, about, node, label in (
            ("provider", "origin:", "GroupOfSeven", "Group of Seven"),
            ("recipient", "where:", "DACAfrica", "Africa (DAC)"),
        )
    ]
    answered = source_of_answer({"dataset": {"id": SPEC_KENYA}, "names": names})
    held = source(entities=answered.entities, groups=answered.groups)
    read = _reads_names(("Group of Seven",), "donor").model_copy(
        update={
            "entities": (
                Entity(name="Group of Seven", role="donor"),
                Entity(name="Africa (DAC)", role="recipient"),
            )
        }
    )
    plan = _total_over(read)
    aid, total = plan.evidence_requirements
    plan = plan.model_copy(
        update={
            "evidence_requirements": (
                aid,
                total.model_copy(update={"group_by": (GroupBy.ENTITY,)}),
            )
        }
    )

    result = build(plan, build_translation(plan, {"aid": SPEC_KENYA}), discovered={"aid": held})

    assert result.workflow is not None, result.issues
    fetch, summed = result.workflow.steps
    assert sorted(fetch.expected_role_keys) == ["destination", "origin"]
    assert sorted(summed.args["group_by"]) == ["destination", "origin"]


def test_a_filter_naming_a_group_keeps_its_members(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    kept, filter_op = _filter_over(
        "annual_debt_service", id="kept", predicates=(EntityIn(names=("Africa",)),), reads="debt"
    )
    plan = _draft([decision()], [_g7_to_africa_requirement(requirement), kept])

    result = build(
        plan,
        _translation(_retrieve(), filter_op, terminal=["kept"]),
        discovered={"annual_debt_service": _g7_to_africa(source)},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[1].args["predicates"] == [
        {
            "kind": "category_match",
            "column": "destination",
            "values": ["country/KEN", "country/GHA"],
        }
    ]


def test_a_side_naming_a_group_of_several_members_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # A side's entity argument picks one series; Africa's members are two.
    # The requirement names one donor and one recipient, so G7's side and
    # Africa's both read the one G7-to-Africa flow, which is degenerate too.
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="annual_debt_service", entity="G7"),
        subtrahend=RequirementSide(input_id="annual_debt_service", entity="Africa"),
    )
    plan = _draft([decision()], [_g7_to_africa_requirement(requirement), comparison])
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="debt", entity="Africa"),
        right=Side(input="debt", entity="G7"),
    )

    result = build(
        plan,
        _translation(_retrieve(), gap, terminal=["gap"]),
        discovered={"annual_debt_service": _g7_to_africa(source)},
    )

    assert _codes(result) == [Code.DEGENERATE_SIDES, Code.ENTITY_AMBIGUOUS], result.issues
    assert result.workflow is None


def test_a_share_of_step_binds_both_frames_when_the_sides_differ(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # Each side carries one member, so an axis-less share pools nothing an
    # axis would have named and `share_axis_required` stays silent.
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="annual_debt_service"),
        denominator=RequirementSide(input_id="annual_gdp"),
    )
    plan = _draft([decision()], [requirement(), gdp, share])
    share_op = ShareOfOperation(
        id="share",
        requirement_id="share",
        numerator=Side(input="debt"),
        denominator=Side(input="gdp"),
    )
    retrieve_gdp = _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, share_op, terminal=["share"]),
        discovered={"annual_debt_service": source(), "annual_gdp": source(spec_id=SPEC_OTHER)},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert step.tool.name == "share_of"
    assert step.args == {}
    assert step.bindings == {
        "frame_ref": Binding(from_step="debt", output=ArtifactKind.FRAME_REF),
        "denominator_frame_ref": Binding(from_step="gdp", output=ArtifactKind.FRAME_REF),
    }


def _health_share_of_total(
    scope: DenominatorScope, *, decision_ids: Sequence[str] = ("measure",)
) -> tuple[
    tuple[DatasetRequirement, DatasetRequirement, ShareOfRequirement],
    tuple[RetrieveOperation, RetrieveOperation, ShareOfOperation],
]:
    """Kenya's ODA to health as a share of its total ODA, keyed by donor: the two
    dataset requirements and the share reading them, then the operations carrying
    them out, the health retrieval on `SPEC_KENYA` and the total on `SPEC_OTHER`."""
    health, total = (
        DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=measure,
            entities=[Entity(name="Kenya", role="donor")],
            period=Period(start=2015, end=2024),
        )
        for requirement_id, measure in (("req_health", "ODA to health"), ("req_total", "total ODA"))
    )
    share_req = ShareOfRequirement(
        id="share",
        decision_ids=list(decision_ids),
        numerator=RequirementSide(input_id="req_health"),
        denominator=RequirementSide(input_id="req_total"),
        axis="donor",
        denominator_scope=scope,
    )
    share_op = ShareOfOperation(
        id="share",
        requirement_id="share",
        numerator=Side(input="health"),
        denominator=Side(input="total"),
        axis="donor",
        denominator_scope=scope,
    )
    return (health, total, share_req), (
        RetrieveOperation(id="health", requirement_id="req_health", spec_id=SPEC_KENYA),
        RetrieveOperation(id="total", requirement_id="req_total", spec_id=SPEC_OTHER),
        share_op,
    )


def test_a_keyed_share_of_axis_naming_an_unknown_role_is_share_key_unknown(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # Both requirements name Kenya as "donor", so the plan itself -- which
    # never sees a discovered source -- validates axis="donor" against both
    # sides happily. Only the denominator's own discovered source reveals
    # the problem: it never resolves Kenya at all, so `harness.pipeline.compilation.shapes._retrieve_resolved`' own
    # fallback (every column the source has) hands the denominator's shape
    # a role named for its raw column ("recipient"), not the phrase "donor"
    # the plan stated -- a mismatch source discovery alone can surface.
    (health, total, share_req), (health_op, total_op, share_op) = _health_share_of_total(
        DenominatorScope.PER_AXIS
    )
    plan = _draft([decision()], [health, total, share_req])
    donor_source = source(
        entities=(ResolvedEntity(role="donor", ref="country/KEN", label="Kenya"),)
    )
    unmatched_total_source = source(
        spec_id=SPEC_OTHER,
        entities=(ResolvedEntity(role="recipient", ref="country/UGA", label="Uganda"),),
    )

    result = build(
        plan,
        _translation(health_op, total_op, share_op, terminal=["share"]),
        discovered={"req_health": donor_source, "req_total": unmatched_total_source},
    )

    assert Code.SHARE_KEY_UNKNOWN in _codes(result)
    assert result.workflow is None


_THREE_COUNTRIES = (
    ResolvedEntity(role="country", ref="country/KEN", label="Kenya"),
    ResolvedEntity(role="country", ref="country/UGA", label="Uganda"),
    ResolvedEntity(role="country", ref="country/TZA", label="Tanzania"),
)


def test_an_axis_less_share_of_a_pooled_multi_member_numerator_is_share_axis_required(
    build: Callable[..., CompileResult], decision: DecisionFactory, source: SourceFactory
) -> None:
    # Kenya's, Uganda's and Tanzania's combined population divided by
    # itself: with no axis, the numerator pools all three countries just
    # as the denominator does, so the quotient is 1 at every period --
    # the live regression this guards against, reproduced. The two sides
    # read separate retrievals (`ShareOfOperation` itself refuses a
    # numerator and denominator that are otherwise identical) of two
    # definitions, so `DEGENERATE_SIDES`'s own identity check, keyed by
    # retrieve op id or by the one series two retrievals read, never sees
    # them as the same thing either.
    pop_num = DatasetRequirement(
        id="pop_num",
        decision_ids=["measure"],
        measure="population",
        entities=[Entity(name="Kenya", role="country")],
        period=Period(start=2015, end=2024),
    )
    pop_denom = DatasetRequirement(
        id="pop_denom",
        decision_ids=["measure"],
        measure="population",
        entities=[Entity(name="Kenya", role="country")],
        period=Period(start=2015, end=2024),
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="pop_num"),
        denominator=RequirementSide(input_id="pop_denom"),
    )
    plan = _draft([decision()], [pop_num, pop_denom, share])
    fetch_num = RetrieveOperation(id="fetch_num", requirement_id="pop_num", spec_id=SPEC_KENYA)
    fetch_denom = RetrieveOperation(
        id="fetch_denom", requirement_id="pop_denom", spec_id=SPEC_OTHER
    )
    share_op = ShareOfOperation(
        id="share",
        requirement_id="share",
        numerator=Side(input="fetch_num"),
        denominator=Side(input="fetch_denom"),
    )

    result = build(
        plan,
        _translation(fetch_num, fetch_denom, share_op, terminal=["share"]),
        discovered={
            "pop_num": source(spec_id=SPEC_KENYA, entities=_THREE_COUNTRIES),
            "pop_denom": source(spec_id=SPEC_OTHER, entities=_THREE_COUNTRIES),
        },
    )

    assert Code.SHARE_AXIS_REQUIRED in _codes(result)
    assert result.workflow is None
    issue = next(i for i in result.issues if i.code is Code.SHARE_AXIS_REQUIRED)
    assert "country" in issue.reason


def test_a_keyed_share_of_the_same_multi_member_shape_is_not_share_axis_required(
    build: Callable[..., CompileResult], decision: DecisionFactory, source: SourceFactory
) -> None:
    # The shape `SHARE_AXIS_REQUIRED` refuses above, keyed by country: the
    # numerator answers for each of the three members its source resolves,
    # so it raises nothing. The denominator is pooled, a whole side, and its
    # source resolves three countries where its requirement names one, so it
    # alone is refused.
    pop_num = DatasetRequirement(
        id="pop_num",
        decision_ids=["measure"],
        measure="population",
        entities=[Entity(name="Kenya", role="country")],
        period=Period(start=2015, end=2024),
    )
    pop_denom = DatasetRequirement(
        id="pop_denom",
        decision_ids=["measure"],
        measure="population",
        entities=[Entity(name="Kenya", role="country")],
        period=Period(start=2015, end=2024),
    )
    pooled = decision(slot="pooled", fixes=DecisionFixes(denominator_scope=DenominatorScope.POOLED))
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure", "pooled"],
        numerator=RequirementSide(input_id="pop_num"),
        denominator=RequirementSide(input_id="pop_denom"),
        axis="country",
        denominator_scope=DenominatorScope.POOLED,
    )
    plan = _draft([decision(), pooled], [pop_num, pop_denom, share])
    fetch_num = RetrieveOperation(id="fetch_num", requirement_id="pop_num", spec_id=SPEC_KENYA)
    fetch_denom = RetrieveOperation(
        id="fetch_denom", requirement_id="pop_denom", spec_id=SPEC_OTHER
    )
    share_op = ShareOfOperation(
        id="share",
        requirement_id="share",
        numerator=Side(input="fetch_num"),
        denominator=Side(input="fetch_denom"),
        axis="country",
        denominator_scope=DenominatorScope.POOLED,
    )

    result = build(
        plan,
        _translation(fetch_num, fetch_denom, share_op, terminal=["share"]),
        discovered={
            "pop_num": source(spec_id=SPEC_KENYA, entities=_THREE_COUNTRIES),
            "pop_denom": source(spec_id=SPEC_OTHER, entities=_THREE_COUNTRIES),
        },
    )

    assert [(issue.code, issue.requirement_id) for issue in result.issues] == [
        (Code.ENTITY_REQUIRED, "pop_denom"),
        (Code.SOURCE_WIDER_THAN_REQUIREMENT, "pop_denom"),
    ]


def test_a_join_step_writes_the_role_columns_both_sources_share(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    joined = JoinRequirement(
        id="joined", decision_ids=["measure"], left_id="annual_debt_service", right_id="annual_gdp"
    )
    plan = _draft([decision()], [requirement(), gdp, joined])
    join_op = JoinOperation(id="joined", requirement_id="joined", left="debt", right="gdp")
    retrieve_gdp = _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, join_op, terminal=["joined"]),
        discovered={"annual_debt_service": source(), "annual_gdp": source(spec_id=SPEC_OTHER)},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert step.tool.name == "join"
    assert step.args == {"join_keys": ["destination"], "right_keys": {"destination": "destination"}}
    assert step.bindings == {
        "frame_ref": Binding(from_step="debt", output=ArtifactKind.FRAME_REF),
        "right_frame_ref": Binding(from_step="gdp", output=ArtifactKind.FRAME_REF),
    }
    assert step.expected_role_keys == _frame_role_columns(["destination"])


def test_a_rank_over_a_join_is_one_typed_issue(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # Regression for #202: a rank reading a join would otherwise reach no
    # writer and no issue, so `compile_plan` would raise `RuntimeError`
    # rather than reporting why. `ranked_op`'s own requirement cites a harmless, unrelated input --
    # a join is terminal by contract, so no requirement may read one and
    # `Plan` itself refuses that -- and the operation's own `input` is what
    # is deliberately made to diverge, exactly as the sibling comparison
    # regression above does.
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    joined = JoinRequirement(
        id="joined", decision_ids=["measure"], left_id="annual_debt_service", right_id="annual_gdp"
    )
    rank_req, ranked_op = _rank_over(
        "annual_debt_service", reads="joined", op_id="ranked_op", reduction=Reduction.SUM
    )
    population = decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))
    plan = _draft([decision(), population], [requirement(), gdp, joined, rank_req])
    join_op = JoinOperation(id="joined", requirement_id="joined", left="debt", right="gdp")
    retrieve_gdp = _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, join_op, ranked_op, terminal=["ranked_op"]),
        discovered={"annual_debt_service": source(), "annual_gdp": source(spec_id=SPEC_OTHER)},
    )

    assert Code.INPUT_IS_TERMINAL in _codes(result)
    assert result.workflow is None


@pytest.mark.parametrize("terminal_kind", ["compare", "join"], ids=lambda k: k)
@pytest.mark.parametrize("reader_kind", ["growth", "aggregate", "filter"], ids=lambda k: k)
def test_an_aggregate_a_growth_and_a_filter_reading_a_join_or_a_comparison_are_terminal_reads(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
    reader_kind: str,
    terminal_kind: str,
) -> None:
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    terminal_req: EvidenceRequirement
    terminal_op: Operation
    if terminal_kind == "compare":
        terminal_req = ComparisonRequirement(
            id="term",
            decision_ids=["measure"],
            minuend=RequirementSide(input_id="annual_gdp"),
            subtrahend=RequirementSide(input_id="annual_debt_service"),
        )
        terminal_op = CompareOperation(
            id="term", requirement_id="term", left=Side(input="debt"), right=Side(input="gdp")
        )
    else:
        terminal_req = JoinRequirement(
            id="term",
            decision_ids=["measure"],
            left_id="annual_debt_service",
            right_id="annual_gdp",
        )
        terminal_op = JoinOperation(id="term", requirement_id="term", left="debt", right="gdp")
    reader: Operation
    if reader_kind == "growth":
        reader = GrowthOperation(
            id="reader",
            requirement_id="annual_totals",
            input="term",
            window_start=2015,
            window_end=2023,
        )
    elif reader_kind == "aggregate":
        reader = AggregateOperation(
            id="reader",
            requirement_id="annual_totals",
            input="term",
            reduction=Reduction.SUM,
            group_by=(GroupBy.PERIOD,),
        )
    else:
        reader = FilterOperation(
            id="reader",
            requirement_id="annual_totals",
            input="term",
            predicates=(ValueThreshold(op="gt", value=0),),
        )
    plan = _draft([decision()], [requirement(), gdp, terminal_req, derived_requirement()])
    retrieve_gdp = _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, terminal_op, reader, terminal=["reader"]),
        discovered={"annual_debt_service": source(), "annual_gdp": source(spec_id=SPEC_OTHER)},
    )

    assert Code.INPUT_IS_TERMINAL in _codes(result)
    assert result.workflow is None


def test_a_rank_over_a_keyed_share_of_now_compiles(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # share_of is chainable because it gains an axis, and its shape rests on
    # two retrievals. A walk to a single upstream retrieval returns `None`
    # for anything reading a share_of's shape, the case #202 fixes, so this
    # test compiles a rank over a keyed share_of end to end.
    (health, total, share_req), (health_op, total_op, share_op) = _health_share_of_total(
        DenominatorScope.POOLED, decision_ids=("measure", "pooled")
    )
    rank_req, ranked_op = _rank_over("share", reads="share")
    pooled = decision(slot="pooled", fixes=DecisionFixes(denominator_scope=DenominatorScope.POOLED))
    population = decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))
    plan = _draft([decision(), pooled, population], [health, total, share_req, rank_req])

    donor_entities = (ResolvedEntity(role="donor", ref="country/KEN", label="Kenya"),)
    donor_source = source(entities=donor_entities)
    total_source = source(spec_id=SPEC_OTHER, entities=donor_entities)

    result = build(
        plan,
        _translation(health_op, total_op, share_op, ranked_op, terminal=["ranked"]),
        discovered={"req_health": donor_source, "req_total": total_source},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    share_step = result.workflow.steps[2]
    assert share_step.tool.name == "share_of"
    assert share_step.args == {"numerator_by": ["donor"]}
    step = result.workflow.steps[-1]
    assert step.tool.name == "rank"
    assert step.args == {"rank_by": ["donor"], "ascending": False, "aggregation": "mean"}


def test_degenerate_sides_are_detected_across_a_filter(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
) -> None:
    # The numerator reads a filter of the same retrieval the denominator
    # reads directly; the requirement names one entity, so both sides are
    # Kenya's own series once the filter's single-input chain is walked back.
    kenya_only = (ValueThreshold(op="gt", value=0),)
    filter_req, filter_op = _filter_over(
        "annual_debt_service", id="positive", predicates=kenya_only, reads="debt"
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="positive"),
        denominator=RequirementSide(input_id="annual_debt_service"),
    )
    plan = _draft([decision()], [requirement(), filter_req, share])
    share_op = ShareOfOperation(
        id="share",
        requirement_id="share",
        numerator=Side(input="positive"),
        denominator=Side(input="debt"),
    )

    result = build(plan, _translation(_retrieve(), filter_op, share_op, terminal=["share"]))

    assert Code.DEGENERATE_SIDES in _codes(result)


@pytest.mark.parametrize(
    ("predicate", "written"),
    [
        pytest.param(
            ValueThreshold(op="gt", value=0),
            {"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 0},
            id="a-value-threshold",
        ),
        pytest.param(
            PeriodIn(years=(2020, 2000)),
            {"kind": "category_match", "column": "time_period", "values": ["2000", "2020"]},
            id="years-asked-for-apart",
        ),
    ],
)
def test_a_filter_step_writes_its_predicate(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    predicate: ValueThreshold | PeriodIn,
    written: dict[str, Any],
) -> None:
    filter_req, filter_op = _filter_over(
        "annual_debt_service", id="filtered", predicates=(predicate,), reads="debt"
    )
    plan = _draft([decision()], [requirement(period=Period(start=2000, end=2020)), filter_req])

    result = build(plan, _translation(_retrieve(), filter_op, terminal=["filtered"]))

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[1]
    assert step.tool.name == "filter"
    assert step.args == {"predicates": [written]}
    assert step.bindings == {"frame_ref": Binding(from_step="debt", output=ArtifactKind.FRAME_REF)}
    # The runner's own filter vocabulary takes what the step writes.
    TypeAdapter(RunnerPredicate).validate_python(written)


def test_a_filter_step_writes_a_category_match_predicate_from_a_resolved_entity(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    filter_req, filter_op = _filter_over(
        "annual_debt_service", id="filtered", predicates=(EntityIn(names=("Kenya",)),), reads="debt"
    )
    plan = _draft(
        [decision()],
        [
            requirement(
                entities=[Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")]
            ),
            filter_req,
        ],
    )

    result = build(
        plan,
        _translation(_retrieve(), filter_op, terminal=["filtered"]),
        discovered={"annual_debt_service": wide_source()},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[1]
    assert step.args == {
        "predicates": [
            {"kind": "category_match", "column": "destination", "values": ["country/KEN"]}
        ]
    }


# --- Coverage is structural ----------------------------------------------------------


def test_a_requirement_no_operation_carries_out_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
) -> None:
    plan = _draft([decision()], list(requirements))

    result = build(plan, _translation(_retrieve()))

    assert Code.REQUIREMENT_UNSATISFIED in _codes(result)
    assert result.issues[_codes(result).index(Code.REQUIREMENT_UNSATISFIED)].requirement_id == (
        "annual_totals"
    )
    assert result.workflow is None


@pytest.mark.parametrize(
    ("operations", "code"),
    [
        pytest.param(
            (
                _retrieve(),
                _retrieve(id="debt_again", requirement_id="annual_debt_service"),
                _aggregate(),
            ),
            Code.DUPLICATE_SATISFACTION,
            id="carried-out-twice",
        ),
        pytest.param(
            # "annual_totals" is an aggregate requirement; a growth operation cannot
            # carry it out, whatever its own fields say.
            (
                _retrieve(),
                GrowthOperation(
                    id="totals",
                    requirement_id="annual_totals",
                    input="debt",
                    window_start=2015,
                    window_end=2023,
                ),
            ),
            Code.KIND_MISMATCH,
            id="wrong-kind",
        ),
        pytest.param(
            (_retrieve(), _aggregate(input="ghost")),
            Code.DANGLING_INPUT,
            id="reading-nothing",
        ),
        pytest.param(
            (_retrieve(), _aggregate(), _aggregate()), Code.DUPLICATE_ID, id="repeated-id"
        ),
        pytest.param(
            (_retrieve(spec_id=None), _aggregate()), Code.SOURCE_UNSELECTED, id="no-source"
        ),
    ],
)
def test_a_translation_breaking_the_plan_s_shape_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
    operations: tuple[Operation, ...],
    code: Code,
) -> None:
    plan = _draft([decision()], list(requirements))

    result = build(plan, _translation(*operations))

    assert code in _codes(result)


def test_an_operation_naming_an_unknown_requirement_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
) -> None:
    plan = _draft([decision()], list(requirements))

    result = build(
        plan, _translation(_retrieve(requirement_id="population"), _aggregate(input="debt"))
    )

    assert Code.REQUIREMENT_UNKNOWN in _codes(result)
    assert Code.REQUIREMENT_UNSATISFIED in _codes(result)


def test_an_aggregate_disagreeing_on_reduction_is_an_operation_mismatch(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
) -> None:
    # "annual_totals" asks for `sum`; this operation proposes `mean`.
    plan = _draft([decision()], list(requirements))

    result = build(plan, _translation(_retrieve(), _aggregate(reduction=Reduction.MEAN)))

    assert Code.OPERATION_MISMATCH in _codes(result)
    mismatch = next(i for i in result.issues if i.code is Code.OPERATION_MISMATCH)
    assert "reduction" in mismatch.reason


def test_operations_reading_each_other_in_a_cycle_are_reported_once(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
) -> None:
    plan = _draft([decision()], list(requirements))
    a = _aggregate(id="a", requirement_id="annual_totals", input="b")
    b = _aggregate(id="b", requirement_id="annual_totals", input="a")

    result = build(plan, _translation(_retrieve(), a, b, terminal=["a"]))

    assert _codes(result).count(Code.CYCLE) == 1


@pytest.mark.parametrize("reader_kind", ["growth", "aggregate", "compare"], ids=lambda k: k)
def test_an_operation_reading_a_comparison_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    wide_source: SourceFactory,
    reader_kind: str,
) -> None:
    # A comparison rests on two requirements, so nothing single stands behind
    # its result for a reader to be checked against: it is terminal here.
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure", "comparison"],
        minuend=RequirementSide(input_id="annual_debt_service", entity="Ghana"),
        subtrahend=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
    )
    plan = _two_country_plan(decision, requirement, comparison, derived_requirement())
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="debt", entity="Kenya"),
        right=Side(input="debt", entity="Ghana"),
    )
    reader: Operation
    if reader_kind == "growth":
        reader = GrowthOperation(
            id="change",
            requirement_id="annual_totals",
            input="gap",
            window_start=2015,
            window_end=2023,
        )
    elif reader_kind == "aggregate":
        reader = AggregateOperation(
            id="totals",
            requirement_id="annual_totals",
            input="gap",
            reduction=Reduction.SUM,
            group_by=(GroupBy.PERIOD,),
        )
    else:
        reader = CompareOperation(
            id="again",
            requirement_id="annual_totals",
            left=Side(input="gap"),
            right=Side(input="debt", entity="Kenya"),
        )

    result = build(
        plan,
        _translation(_retrieve(), gap, reader, terminal=[reader.id]),
        discovered={"annual_debt_service": wide_source()},
    )

    assert Code.INPUT_IS_TERMINAL in _codes(result)
    assert result.workflow is None


def test_an_operation_reading_a_comparison_reports_no_unit_for_it(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
    source: SourceFactory,
) -> None:
    # Kenya's debt service less Ghana's, both in usd, set against GDP in euros. A
    # comparison is terminal, so the reader's fault is that it reads one; the
    # comparison declares no unit to set against the other side. The plan's own
    # comparison reads GDP against Kenya, as `Plan` refuses a read of a
    # comparison, so the operation also mismatches its requirement.
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure", "comparison"],
        minuend=RequirementSide(input_id="annual_debt_service", entity="Ghana"),
        subtrahend=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
    )
    again = ComparisonRequirement(
        id="again",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="gdp"),
        subtrahend=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
    )
    gdp = requirement(id="gdp", measure="gross domestic product")
    plan = _two_country_plan(decision, requirement, comparison, gdp, again)
    translation = _translation(
        _retrieve(),
        _retrieve(id="output", requirement_id="gdp", spec_id=SPEC_OTHER),
        CompareOperation(
            id="gap",
            requirement_id="gap",
            left=Side(input="debt", entity="Kenya"),
            right=Side(input="debt", entity="Ghana"),
        ),
        CompareOperation(
            id="again", requirement_id="again", left=Side(input="gap"), right=Side(input="output")
        ),
        terminal=["again"],
    )

    result = build(
        plan,
        translation,
        discovered={
            "annual_debt_service": wide_source(),
            "gdp": source(spec_id=SPEC_OTHER, **_pinned("Gdp", {"unit_ref": "Euro"})),
        },
    )

    assert [issue.code for issue in result.issues if issue.operation_id == "again"] == [
        Code.OPERATION_MISMATCH,
        Code.INPUT_IS_TERMINAL,
    ]


def test_a_terminal_that_is_not_an_operation_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
) -> None:
    plan = _draft([decision()], list(requirements))

    result = build(plan, _translation(_retrieve(), _aggregate(), terminal=["answer"]))

    assert Code.UNKNOWN_TERMINAL in _codes(result)


def test_a_terminal_another_operation_reads_compiles(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
) -> None:
    # `positive` answers an ask and `totals` reads it, so it is both terminal and read.
    positive = (ValueThreshold(op="gt", value=0),)
    filter_req, filter_op = _filter_over(
        "annual_debt_service", id="positive", predicates=positive, reads="debt"
    )
    plan = _draft(
        [decision()], [requirement(), filter_req, derived_requirement(input_id="positive")]
    )

    result = build(
        plan,
        _translation(
            _retrieve(), filter_op, _aggregate(input="positive"), terminal=["positive", "totals"]
        ),
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.terminal_steps == ("positive", "totals")


def test_a_translation_that_stops_at_the_retrieval_compiles(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
) -> None:
    # Under answer_mode=series, the retrieved frame is the answer. A question
    # that asks to see a series is satisfied by the retrieval itself, and the
    # frame carries one series per entity for a chart to draw, so no
    # operation has to read it.
    plan = _draft([decision()], [requirement()], answer_mode=AnswerMode.SERIES)

    result = build(plan, _translation(_retrieve(), terminal=["debt"]))

    assert result.issues == ()
    assert result.workflow is not None
    assert result.workflow.terminal_steps == ("debt",)
    (step,) = result.workflow.steps
    assert step.tool.name == "get_data"
    assert step.args == {"spec_id": SPEC_KENYA}


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"served_count": 2}, {"stat_vars": "separate"}),
        ({"served_count": None}, {"stat_vars": "separate"}),
    ],
    ids=["a-family", "unsettled"],
)
def test_a_retrieval_writes_the_spec_id_and_a_family_s_reading_alone(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    overrides: dict[str, object],
    expected: dict[str, object],
) -> None:
    # The mint resolves the family's members itself, so a retrieval posts no
    # StatVar: a family states its reading. A source serving one StatVar states
    # nothing beside its spec_id (`test_a_translation_that_stops_at_the_retrieval_compiles`).
    plan = _draft([decision()], [requirement()], answer_mode=AnswerMode.SERIES)

    result = build(
        plan,
        _translation(_retrieve(), terminal=["debt"]),
        discovered={"annual_debt_service": source(**overrides)},
    )

    assert result.issues == ()
    assert result.workflow is not None
    (step,) = result.workflow.steps
    assert step.args == {"spec_id": SPEC_KENYA} | expected


def test_an_operation_feeding_no_terminal_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
) -> None:
    plan = _draft([decision()], list(requirements))
    stray = _aggregate(id="stray", requirement_id="annual_totals", reduction=Reduction.SUM)

    result = build(plan, _translation(_retrieve(), _aggregate(), stray, terminal=["totals"]))

    assert Code.OPERATION_UNREACHABLE in _codes(result)
    unreachable = next(i for i in result.issues if i.code is Code.OPERATION_UNREACHABLE)
    assert unreachable.operation_id == "stray"


# --- Sources ----------------------------------------------------------------------------


def test_a_source_discovery_did_not_record_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
) -> None:
    plan = _draft([decision()], list(requirements))

    result = build(plan, _translation(_retrieve(spec_id=SPEC_OTHER), _aggregate()), discovered={})

    assert Code.SOURCE_NOT_DISCOVERED_FOR_REQUIREMENT in _codes(result)


def test_a_spec_id_discovered_for_another_requirement_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # SPEC_KENYA was discovered for "annual_debt_service", not "annual_gdp";
    # naming it for the wrong requirement's retrieval is refused even though
    # the spec_id itself is real.
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="annual_gdp"),
        subtrahend=RequirementSide(input_id="annual_debt_service"),
    )
    plan = _draft([decision()], [requirement(), gdp, comparison])
    retrieve_gdp = _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_KENYA)
    gap = CompareOperation(
        id="gap", requirement_id="gap", left=Side(input="debt"), right=Side(input="gdp")
    )

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, gap, terminal=["gap"]),
        discovered={"annual_debt_service": source(), "annual_gdp": source(spec_id=SPEC_OTHER)},
    )

    assert Code.SOURCE_NOT_DISCOVERED_FOR_REQUIREMENT in _codes(result)
    bad = next(i for i in result.issues if i.code is Code.SOURCE_NOT_DISCOVERED_FOR_REQUIREMENT)
    assert bad.operation_id == "gdp"


def test_a_pinned_source_the_retrieval_does_not_name_is_refused(
    build: Callable[..., CompileResult],
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
) -> None:
    pinned = requirement(source_spec_id=SPEC_KENYA)
    plan = _draft([pinning_decision(SPEC_KENYA)], [pinned, derived_requirement()])

    result = build(
        plan,
        _translation(_retrieve(spec_id=SPEC_OTHER), _aggregate()),
        discovered={"annual_debt_service": source(spec_id=SPEC_OTHER)},
    )

    assert Code.SOURCE_PIN_VIOLATED in _codes(result)


def test_a_source_that_cannot_serve_the_requirement_is_reported_with_the_finding(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
) -> None:
    plan = _draft(
        [decision()], [requirement(entities=[Entity(name="Uganda")]), derived_requirement()]
    )

    result = build(plan, _translation(_retrieve(), _aggregate()))

    assert Code.SOURCE_UNUSABLE in _codes(result)
    unusable = next(i for i in result.issues if i.code is Code.SOURCE_UNUSABLE)
    assert "no entity named 'Uganda'" in unusable.reason


def test_every_entity_the_source_lacks_is_reported_in_one_issue(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
) -> None:
    # The referral closes on one issue, so a name per issue would cost the
    # planner a plan round for each name the source lacks.
    names = ("Uganda", "Vatican City", "North America")
    plan = _draft(
        [decision()],
        [requirement(entities=[Entity(name=name) for name in names]), derived_requirement()],
    )

    result = build(plan, _translation(_retrieve(), _aggregate()))

    unusable = [i for i in result.issues if i.code is Code.SOURCE_UNUSABLE]
    assert [i.finding for i in unusable] == [EvidenceIssueCode.ENTITY_MISSING]
    reasons = " ".join(i.reason for i in unusable)
    assert all(f"no entity named {name!r}" in reasons for name in names)


def test_findings_that_do_not_block_come_back_as_warnings(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
    source: SourceFactory,
) -> None:
    plan = _draft([decision()], list(requirements))

    result = build(
        plan,
        _translation(_retrieve(), _aggregate()),
        discovered={"annual_debt_service": source(coverage_window=None)},
    )

    assert result.ok
    assert "period_unverified" in [w.code.value for w in result.warnings]


def test_a_source_wider_than_the_requirement_is_reported_where_an_operation_pools_it(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
    wide_source: SourceFactory,
) -> None:
    # The requirement names Kenya; the source resolves Ghana too, and `get_data`
    # is called with no `scope`, so the frame carries both. A period-only
    # sum then folds the two into one figure the plan never stated.
    plan = _draft([decision()], list(requirements))

    result = build(
        plan,
        _translation(_retrieve(), _aggregate()),
        discovered={"annual_debt_service": wide_source()},
    )

    assert _codes(result) == [Code.SOURCE_WIDER_THAN_REQUIREMENT]
    (issue,) = result.issues
    assert (issue.operation_id, issue.requirement_id) == ("totals", "annual_debt_service")
    assert "['Ghana']" in issue.reason
    assert "'annual_debt_service'" in issue.reason
    assert "'totals'" in issue.reason


def test_a_source_resolving_another_role_is_not_wider_than_the_requirement(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
    source: SourceFactory,
) -> None:
    # The requirement names Kenya, which resolves as the recipient; the source
    # also resolves China as the creditor. A period-only sum over the
    # debtor-creditor pair pools nothing the plan did not state, and China is
    # not an entity the plan could name to narrow it.
    plan = _draft([decision()], list(requirements))

    result = build(
        plan,
        _translation(_retrieve(), _aggregate()),
        discovered={"annual_debt_service": _two_role_source(source)},
    )

    assert result.ok, result.issues


def test_a_whole_side_from_a_wider_source_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    wide_source: SourceFactory,
) -> None:
    # By the plan's lights the side is unambiguous -- its requirement names
    # one entity -- so it is the source resolving two that makes a whole side
    # pool them: `entity_required` on the source's count, and the pooling.
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="annual_gdp"),
        subtrahend=RequirementSide(input_id="annual_debt_service"),
    )
    plan = _draft([decision()], [requirement(), gdp, comparison])
    gap = CompareOperation(
        id="gap", requirement_id="gap", left=Side(input="debt"), right=Side(input="gdp")
    )
    retrieve_gdp = _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, gap, terminal=["gap"]),
        discovered={
            "annual_debt_service": wide_source(),
            "annual_gdp": source(spec_id=SPEC_OTHER),
        },
    )

    assert _codes(result) == [Code.ENTITY_REQUIRED, Code.SOURCE_WIDER_THAN_REQUIREMENT]
    assert "resolves several entities ['Kenya', 'Ghana']" in result.issues[0].reason
    assert result.issues[1].operation_id == "gap"


def test_a_filter_naming_the_entity_narrows_a_wider_source(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    wide_source: SourceFactory,
) -> None:
    # The filter keeps Kenya's rows, so the sum downstream pools nothing the
    # plan did not state.
    kenya_only = (EntityIn(names=("Kenya",)),)
    filter_req, filter_op = _filter_over(
        "annual_debt_service", id="kenya_only", predicates=kenya_only, reads="debt"
    )
    plan = _draft(
        [decision()], [requirement(), filter_req, derived_requirement(input_id="kenya_only")]
    )

    result = build(
        plan,
        _translation(_retrieve(), filter_op, _aggregate(input="kenya_only")),
        discovered={"annual_debt_service": wide_source()},
    )

    assert result.ok, result.issues


def test_an_unqualified_filter_does_not_narrow_a_role_it_never_matched(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
) -> None:
    # The requirement names Kenya as debtor and France and Germany as
    # creditor; the source resolves a third, unnamed creditor, China. The
    # filter keeps Kenya alone, with no role stated -- Kenya resolves under
    # the debtor column only, so that is the one column it narrows. The
    # creditor column stays surplus and un-narrowed, so the aggregate
    # downstream, which pools every role together, still pools China's debt
    # into the total though the plan never named it.
    kenya_only = (EntityIn(names=("Kenya",)),)
    filter_req, filter_op = _filter_over(
        "annual_debt_service", id="kenya_only", predicates=kenya_only, reads="debt"
    )
    plan = _draft(
        [decision()],
        [_two_role_requirement(), filter_req, derived_requirement(input_id="kenya_only")],
    )
    surplus_creditor_source = _two_role_creditor_source(
        source,
        entities=(
            ResolvedEntity(role="debtor", ref="country/KEN", label="Kenya"),
            ResolvedEntity(role="creditor", ref="country/FRA", label="France"),
            ResolvedEntity(role="creditor", ref="country/DEU", label="Germany"),
            ResolvedEntity(role="creditor", ref="country/CHN", label="China"),
        ),
    )

    result = build(
        plan,
        _translation(_retrieve(), filter_op, _aggregate(input="kenya_only")),
        discovered={"annual_debt_service": surplus_creditor_source},
    )

    width_issues = [i for i in result.issues if i.code is Code.SOURCE_WIDER_THAN_REQUIREMENT]
    assert len(width_issues) == 1, result.issues
    assert width_issues[0].operation_id == "totals"


def test_a_side_naming_its_entity_narrows_a_wider_source(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    wide_source: SourceFactory,
) -> None:
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
        denominator=RequirementSide(input_id="annual_gdp"),
    )
    plan = _draft([decision()], [requirement(), gdp, share])
    share_op = ShareOfOperation(
        id="share",
        requirement_id="share",
        numerator=Side(input="debt", entity="Kenya"),
        denominator=Side(input="gdp"),
    )
    retrieve_gdp = _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, share_op, terminal=["share"]),
        discovered={
            "annual_debt_service": wide_source(),
            "annual_gdp": source(spec_id=SPEC_OTHER),
        },
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[-1].args == {"numerator_entity": {"destination": "country/KEN"}}


def _whole_side_of(kind: str, filtered: str) -> tuple[EvidenceRequirement, Operation]:
    """A `kind` requirement and its operation reading `filtered` as a whole side against GDP."""
    plan_whole, plan_gdp = (
        RequirementSide(input_id=filtered),
        RequirementSide(input_id="annual_gdp"),
    )
    whole, gdp = Side(input=filtered), Side(input="gdp")
    if kind == "compare":
        return (
            ComparisonRequirement(
                id="gap", decision_ids=["measure"], minuend=plan_gdp, subtrahend=plan_whole
            ),
            CompareOperation(id="gap", requirement_id="gap", left=whole, right=gdp),
        )
    if kind == "sum_of":
        return (
            SumOfRequirement(id="gap", decision_ids=["measure"], left=plan_whole, right=plan_gdp),
            SumOfOperation(id="gap", requirement_id="gap", left=whole, right=gdp),
        )
    return (
        ShareOfRequirement(
            id="gap", decision_ids=["measure"], numerator=plan_gdp, denominator=plan_whole
        ),
        ShareOfOperation(id="gap", requirement_id="gap", numerator=gdp, denominator=whole),
    )


_THREE_DESTINATIONS = (
    ResolvedEntity(role="destination", ref="country/KEN", label="Kenya"),
    ResolvedEntity(role="destination", ref="country/GHA", label="Ghana"),
    ResolvedEntity(role="destination", ref="country/UGA", label="Uganda"),
)


@pytest.mark.parametrize("kind", ["compare", "sum_of", "share_of"])
@pytest.mark.parametrize(
    ("named", "kept", "required"),
    [
        (("Kenya", "Ghana"), ("Kenya",), False),
        (("Kenya", "Ghana"), ("Kenya", "Ghana"), True),
        (("Kenya", "Ghana", "Uganda"), ("Kenya", "Ghana"), True),
    ],
    ids=["one_kept", "two_kept", "two_of_three_kept"],
)
def test_a_whole_side_reading_a_filter_counts_the_entities_it_kept(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    wide_source: SourceFactory,
    kind: str,
    named: tuple[str, ...],
    kept: tuple[str, ...],
    required: bool,
) -> None:
    # The side reads the filtered frame. Keeping Kenya alone leaves one
    # series, keeping two leaves two that the side would pool, and the issue
    # names those two.
    predicates = (EntityIn(names=kept),)
    filtered, filter_op = _filter_over(
        "annual_debt_service", id="kept", predicates=predicates, reads="debt"
    )
    debt = requirement(
        decision_ids=["measure", "comparison"],
        entities=[Entity(name=name, role="debtor") for name in named],
    )
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    derived, operation = _whole_side_of(kind, "kept")
    comparison_decision = decision(
        slot="comparison",
        options=["Kenya against the others", "Kenya on its own"],
        chosen="Kenya against the others",
    )
    plan = _draft([decision(), comparison_decision], [debt, filtered, gdp, derived])
    retrieve_gdp = _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, filter_op, operation, terminal=["gap"]),
        discovered={
            "annual_debt_service": wide_source(
                entities=_THREE_DESTINATIONS, **_pinned("DebtServicePaid")
            ),
            "annual_gdp": source(
                spec_id=SPEC_OTHER,
                **_pinned("GrossDomesticProduct"),
            ),
        },
    )

    pooling = [issue for issue in result.issues if issue.code is Code.ENTITY_REQUIRED]
    assert bool(pooling) is required, result.issues
    assert result.ok is not required, result.issues
    if required:
        assert f"{list(kept)!r}; say which" in pooling[0].reason


def test_an_aggregate_grouping_by_entity_keeps_a_wider_sources_entities_apart(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    wide_source: SourceFactory,
) -> None:
    plan = _draft(
        [decision()],
        [requirement(), derived_requirement(group_by=(GroupBy.ENTITY, GroupBy.PERIOD))],
    )

    result = build(
        plan,
        _translation(_retrieve(), _aggregate(group_by=(GroupBy.ENTITY, GroupBy.PERIOD))),
        discovered={"annual_debt_service": wide_source()},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    # The claim is that the entities stay apart, which is the role column
    # reaching `group_by` -- not merely that nothing was reported.
    assert result.workflow.steps[-1].args["group_by"] == ["destination", "time_period"]


def test_a_growth_over_a_wider_source_keeps_its_entities_apart(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    # A growth writes the requirement's role columns as `entity_by`, so a
    # surplus entity stays one row apart from the named one rather than
    # pooled into a single figure.
    growth_req = GrowthRequirement(
        id="growth_of_debt",
        decision_ids=["measure"],
        input_id="annual_debt_service",
        window_start=2015,
        window_end=2023,
    )
    plan = _draft([decision()], [requirement(), growth_req])
    change = GrowthOperation(
        id="change",
        requirement_id="growth_of_debt",
        input="debt",
        window_start=2015,
        window_end=2023,
    )

    result = build(
        plan,
        _translation(_retrieve(), change, terminal=["change"]),
        discovered={"annual_debt_service": wide_source()},
    )

    assert result.ok, result.issues


def test_a_two_branch_graph_reports_source_width_once_not_once_per_path(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    # Two period-only filters both read the one wide retrieval directly,
    # and both feed a compare as its two (whole, unnamed) sides. Reading
    # the compare's own two inputs once reports exactly one issue, whatever
    # else the compare's degenerate self-comparison and its two whole sides
    # report, where a walk restarting from the retrieval for each reader
    # would report it once per branch.
    from_2018, from_2018_op = _filter_over(
        "annual_debt_service",
        id="from_2018",
        predicates=(PeriodThreshold(op="gte", year=2018),),
        reads="debt",
    )
    filter_req, filter_op = _filter_over(
        "annual_debt_service",
        id="just_period",
        predicates=(PeriodThreshold(op="lte", year=2022),),
        reads="debt",
    )
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="just_period"),
        subtrahend=RequirementSide(input_id="from_2018"),
    )
    plan = _draft([decision()], [requirement(), from_2018, filter_req, comparison])
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="from_2018"),
        right=Side(input="just_period"),
    )

    result = build(
        plan,
        _translation(_retrieve(), from_2018_op, filter_op, gap, terminal=["gap"]),
        discovered={"annual_debt_service": wide_source()},
    )

    width_issues = [i for i in result.issues if i.code is Code.SOURCE_WIDER_THAN_REQUIREMENT]
    assert len(width_issues) == 1, result.issues
    assert width_issues[0].operation_id == "gap"


def _bound_to(**unit: Any) -> dict[str, Any]:
    """Source fields for a definition bound by request to `unit`, as `search` binds OECD
    DAC2a for "constant prices": the frame is converted on fetch, while the source's
    own unit ref stays `CurrencyUSD`."""
    return {
        "unit_ref": "CurrencyUSD",
        "unit_label": "US Dollar",
        "identity": identity_v2.made(unit=unit),
    }


@pytest.mark.parametrize(
    ("source_fields", "refused_by"),
    [
        pytest.param(
            _bound_to(currency="USD", prices="constant", base_year=2024),
            None,
            id="bound-by-request-to-constant-2024",
        ),
        pytest.param(
            {"unit_ref": "ConstantUSD_2024", "unit_label": "Constant 2024 US dollars"},
            None,
            id="unit-id-in-constant-2024",
        ),
        pytest.param(
            {
                "unit_ref": "undata/UNIT_MEASURE-CR_USD_K",
                "unit_label": "United States dollars at constant prices",
            },
            EvidenceIssueCode.UNIT_PRICE_BASIS_UNVERIFIED,
            id="constant-prices-of-an-unstated-base-year",
        ),
        pytest.param(
            {"unit_ref": "SDG_CON_USD", "unit_label": "Constant USD"},
            EvidenceIssueCode.UNIT_PRICE_BASIS_UNVERIFIED,
            id="a-unit-id-in-constant-prices-of-an-unstated-base-year",
        ),
        pytest.param(
            {
                "unit_ref": "undata/UNIT_MEASURE-CR_USD_K",
                "unit_label": "United States dollars at constant 2024 prices",
            },
            EvidenceIssueCode.UNIT_PRICE_BASIS_UNVERIFIED,
            id="constant-2024-prices-stated-only-in-the-label",
        ),
        pytest.param(
            _bound_to(currency="USD", prices="current"),
            EvidenceIssueCode.UNIT_PRICE_BASIS_MISMATCH,
            id="bound-by-request-to-current-prices",
        ),
        pytest.param(
            _bound_to(currency="USD", prices="constant", base_year=2015),
            EvidenceIssueCode.UNIT_PRICE_BASIS_MISMATCH,
            id="bound-by-request-to-another-base-year",
        ),
        pytest.param(
            {"unit_ref": "CurrencyUSD", "unit_label": "US Dollar"},
            EvidenceIssueCode.UNIT_PRICE_BASIS_UNVERIFIED,
            id="a-unit-stating-no-price-basis",
        ),
    ],
)
def test_a_constant_price_requirement_is_met_by_a_source_in_those_prices(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
    source_fields: dict[str, Any],
    refused_by: EvidenceIssueCode | None,
) -> None:
    # No operation restates a series in other prices, so a requirement in
    # constant 2024 prices compiles over a source whose request or unit id
    # states them. It is refused over one in current prices, in another
    # base year, stating no basis or no base year, or stating constant
    # prices only in its label, which a retrieved series does not carry.
    plan = _draft(
        [decision()],
        [
            requirement(unit=Unit(currency="USD", prices="constant", base_year=2024)),
            derived_requirement(),
        ],
    )

    result = build(
        plan,
        _translation(_retrieve(), _aggregate()),
        discovered={"annual_debt_service": source(**source_fields)},
    )

    assert [(i.code, i.finding) for i in result.issues] == (
        [(Code.SOURCE_UNUSABLE, refused_by)] if refused_by is not None else []
    )


# --- Operations against requirements -----------------------------------------------------


def test_a_growth_window_outside_the_requirements_period_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
) -> None:
    # `growth_req`'s own window has to fit the dataset's period -- `Plan`
    # itself refuses otherwise -- so the operation's window is what is
    # deliberately made to fall outside it, which also disagrees with the
    # requirement it carries out (`operation_mismatch`, on `window_start`).
    growth_req = GrowthRequirement(
        id="growth_of_debt",
        decision_ids=["measure"],
        input_id="annual_debt_service",
        window_start=2016,
        window_end=2020,
    )
    plan = _draft([decision()], [requirement(period=Period(start=2015, end=2024)), growth_req])
    change = GrowthOperation(
        id="change",
        requirement_id="growth_of_debt",
        input="debt",
        window_start=2010,
        window_end=2023,
    )

    result = build(plan, _translation(_retrieve(), change, terminal=["change"]))

    assert Code.WINDOW_OUTSIDE_PERIOD in _codes(result)


def test_a_side_naming_an_entity_the_requirement_lacks_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    # The requirement's own side has to name an entity its dataset declares
    # -- `Plan` itself refuses otherwise -- so the operation is what
    # deliberately names one the dataset lacks, which also disagrees with
    # the requirement it carries out (`operation_mismatch`, on `right`).
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="debt", entity="Kenya"),
        right=Side(input="debt", entity="Uganda"),
    )
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure", "comparison"],
        minuend=RequirementSide(input_id="annual_debt_service", entity="Ghana"),
        subtrahend=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
    )

    result = build(
        _two_country_plan(decision, requirement, comparison),
        _translation(_retrieve(), gap, terminal=["gap"]),
        discovered={"annual_debt_service": wide_source()},
    )

    assert Code.UNKNOWN_ENTITY in _codes(result)


def test_a_whole_side_from_a_requirement_with_several_entities_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="debt"),
        right=Side(input="debt", entity="Ghana"),
    )
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure", "comparison"],
        minuend=RequirementSide(input_id="annual_debt_service", entity="Ghana"),
        subtrahend=RequirementSide(input_id="annual_debt_service"),
    )

    result = build(
        _two_country_plan(decision, requirement, comparison),
        _translation(_retrieve(), gap, terminal=["gap"]),
        discovered={"annual_debt_service": wide_source()},
    )

    assert _codes(result) == [Code.ENTITY_REQUIRED]
    # A compare pairs yearly series, so the side pools per year only.
    assert _pools(result, one_figure=False)


@pytest.mark.parametrize(
    ("denominator", "required"), [("totals", False), ("debt", True)], ids=["total", "both"]
)
def test_a_whole_side_over_a_total_of_several_entities_reads_one_series(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    wide_source: SourceFactory,
    denominator: str,
    required: bool,
) -> None:
    # Kenya's share of its and Ghana's debt service. The aggregate by period
    # has summed the two debtors into one series, which a whole side reads
    # as it is. Read before the aggregate, the side would pool them.
    share = ShareOfRequirement(
        id="gap",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
        denominator=RequirementSide(
            input_id="annual_totals" if denominator == "totals" else "annual_debt_service"
        ),
    )
    plan = _two_country_plan(decision, requirement, share, derived_requirement())
    operation = ShareOfOperation(
        id="gap",
        requirement_id="gap",
        numerator=Side(input="debt", entity="Kenya"),
        denominator=Side(input=denominator),
    )

    result = build(
        plan,
        _translation(_retrieve(), _aggregate(), operation, terminal=["gap"]),
        discovered={"annual_debt_service": wide_source()},
    )

    assert (Code.ENTITY_REQUIRED in _codes(result)) is required
    assert result.ok is not required, result.issues


def test_comparing_a_side_with_itself_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="debt", entity="Kenya"),
        right=Side(input="debt", entity="Kenya"),
    )
    # `ComparisonRequirement` itself refuses two identical sides, so the
    # requirement's own right side has to differ from the operation's --
    # `mismatches` then also reports that side, alongside `degenerate_sides`.
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure", "comparison"],
        minuend=RequirementSide(input_id="annual_debt_service", entity="Ghana"),
        subtrahend=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
    )

    result = build(
        _two_country_plan(decision, requirement, comparison),
        _translation(_retrieve(), gap, terminal=["gap"]),
        discovered={"annual_debt_service": wide_source()},
    )

    assert Code.DEGENERATE_SIDES in _codes(result)


def test_a_share_of_a_series_against_itself_through_two_aggregates_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
) -> None:
    # The two sides name different inputs, so `ShareOfOperation`'s own check
    # passes; but both rest on the same retrieval and, the requirement naming
    # one entity, on the same series -- a share of Kenya's debt in itself.
    total_a = derived_requirement(id="total_a")
    total_b = derived_requirement(id="total_b")
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="total_a"),
        denominator=RequirementSide(input_id="total_b"),
    )
    plan = _draft([decision()], [requirement(), total_a, total_b, share])
    share_op = ShareOfOperation(
        id="share",
        requirement_id="share",
        numerator=Side(input="total_a"),
        denominator=Side(input="total_b"),
    )

    result = build(
        plan,
        _translation(
            _retrieve(),
            _aggregate(id="total_a", requirement_id="total_a"),
            _aggregate(id="total_b", requirement_id="total_b"),
            share_op,
            terminal=["share"],
        ),
    )

    assert _codes(result) == [Code.DEGENERATE_SIDES]
    assert "'Kenya' of 'debt'" in result.issues[0].reason


def test_two_sides_of_one_retrieval_naming_different_entities_are_not_degenerate(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    wide_source: SourceFactory,
) -> None:
    by_entity = (GroupBy.ENTITY, GroupBy.PERIOD)
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure", "comparison"],
        minuend=RequirementSide(input_id="by_entity_b", entity="Ghana"),
        subtrahend=RequirementSide(input_id="by_entity_a", entity="Kenya"),
    )
    plan = _two_country_plan(
        decision,
        requirement,
        comparison,
        derived_requirement(id="by_entity_a", group_by=by_entity),
        derived_requirement(id="by_entity_b", group_by=by_entity),
    )
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="by_entity_a", entity="Kenya"),
        right=Side(input="by_entity_b", entity="Ghana"),
    )

    result = build(
        plan,
        _translation(
            _retrieve(),
            _aggregate(id="by_entity_a", requirement_id="by_entity_a", group_by=by_entity),
            _aggregate(id="by_entity_b", requirement_id="by_entity_b", group_by=by_entity),
            gap,
            terminal=["gap"],
        ),
        discovered={"annual_debt_service": wide_source()},
    )

    assert result.ok, result.issues


_DEBTORS = (Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor"))
_FLOWS = (
    Entity(name="France", role="donor"),
    Entity(name="Germany", role="donor"),
    Entity(name="Kenya", role="recipient"),
    Entity(name="Uganda", role="recipient"),
)
# Two places stated under different place words, or one under none: the
# source resolves both on `observationAbout`, one column.
_PLACES_BY_WORD = (Entity(name="Kenya", role="country"), Entity(name="Ghana", role="economy"))
_PLACES_ROLE_AND_NONE = (Entity(name="Kenya"), Entity(name="Ghana", role="country"))
_FLOW_SOURCE = (
    ResolvedEntity(role="origin", ref="country/FRA", label="France"),
    ResolvedEntity(role="origin", ref="country/DEU", label="Germany"),
    ResolvedEntity(role="destination", ref="country/KEN", label="Kenya"),
    ResolvedEntity(role="destination", ref="country/UGA", label="Uganda"),
)


def _keeps(*names: str, role: str | None) -> EntityIn:
    return EntityIn(names=names, role=role)


@pytest.mark.parametrize(
    ("entities", "left", "right", "degenerate"),
    [
        pytest.param(
            _DEBTORS,
            ((_keeps("Kenya", role="debtor"),), None),
            ((_keeps("Ghana", role="debtor"),), None),
            False,
            id="kenya-against-ghana",
        ),
        pytest.param(
            _DEBTORS,
            ((_keeps("Kenya", role="debtor"),), None),
            ((_keeps("Kenya", role="debtor"),), None),
            True,
            id="kenya-against-kenya",
        ),
        pytest.param(
            _DEBTORS,
            ((_keeps("Kenya", "Ghana", role="debtor"),), None),
            ((_keeps("Ghana", "Kenya", role="debtor"),), None),
            True,
            id="both-in-either-order",
        ),
        pytest.param(
            _PLACES_BY_WORD,
            ((_keeps("Kenya", role=None),), None),
            ((_keeps("Ghana", role=None),), None),
            False,
            id="kenya-as-country-against-ghana-as-economy",
        ),
        pytest.param(
            _PLACES_ROLE_AND_NONE,
            ((_keeps("Kenya", role=None),), None),
            ((_keeps("Ghana", role=None),), None),
            False,
            id="kenya-with-no-role-against-ghana-as-country",
        ),
        pytest.param(
            _FLOWS,
            ((_keeps("France", role="donor"), _keeps("Kenya", role="recipient")), None),
            ((_keeps("Germany", role="donor"), _keeps("Uganda", role="recipient")), None),
            False,
            id="france-to-kenya-against-germany-to-uganda",
        ),
        pytest.param(
            _FLOWS,
            ((_keeps("Kenya", role="recipient"),), "France"),
            ((_keeps("Uganda", role="recipient"),), "France"),
            False,
            id="france-to-kenya-against-france-to-uganda",
        ),
        pytest.param(
            _FLOWS[::2],
            ((_keeps("Kenya", role="recipient"),), None),
            ((_keeps("France", role="donor"),), None),
            True,
            id="each-filter-keeps-the-one-flow",
        ),
    ],
)
def test_two_filters_of_one_retrieval_are_degenerate_only_when_they_keep_the_same_entities(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    entities: tuple[Entity, ...],
    left: tuple[tuple[EntityIn, ...], str | None],
    right: tuple[tuple[EntityIn, ...], str | None],
    degenerate: bool,
) -> None:
    # Each side reads a filter of the one retrieval, and may name an entity
    # of its own; the side identity reads the names kept per role, so Kenya
    # against Ghana, or France to Kenya against Germany to Uganda, is two
    # series.
    filters = [
        FilterRequirement(
            id=filter_id,
            decision_ids=["measure"],
            input_id="annual_debt_service",
            predicates=predicates,
        )
        for filter_id, (predicates, _) in zip(("left", "right"), (left, right), strict=True)
    ]
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="right", entity=right[1]),
        subtrahend=RequirementSide(input_id="left", entity=left[1]),
    )
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="left", entity=left[1]),
        right=Side(input="right", entity=right[1]),
    )
    filter_ops = [
        FilterOperation(id=one.id, requirement_id=one.id, input="debt", predicates=one.predicates)
        for one in filters
    ]
    resolved = (
        _FLOW_SOURCE
        if entities[0].role == "donor"
        else tuple(
            ResolvedEntity(
                role="observationAbout", ref=f"country/{one.name[:3].upper()}", label=one.name
            )
            for one in entities
        )
    )

    result = build(
        _draft([decision()], [requirement(entities=list(entities)), *filters, comparison]),
        _translation(_retrieve(), *filter_ops, gap, terminal=["gap"]),
        discovered={"annual_debt_service": source(entities=resolved)},
    )

    assert (Code.DEGENERATE_SIDES in _codes(result)) is degenerate, result.issues


@pytest.mark.parametrize(
    ("part_measure", "part_spec", "identities", "degenerate"),
    [
        pytest.param("ODA gross disbursements", SPEC_KENYA, (None, None), True, id="one-series"),
        pytest.param(
            "ODA gross disbursements to health", SPEC_OTHER, (None, None), False, id="two-series"
        ),
        # Searches over other years found one series under two ids.
        pytest.param(
            "ODA gross disbursements",
            SPEC_OTHER,
            (
                identity_v2.made(window={"kind": "range", "from": 1970, "to": 2024}),
                identity_v2.made(window={"kind": "range", "from": 2000, "to": 2024}),
            ),
            True,
            id="one-series-from-two-windows",
        ),
    ],
)
def test_a_share_whose_part_and_whole_resolve_to_one_series_is_degenerate(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    part_measure: str,
    part_spec: str,
    identities: tuple[dict[str, Any] | None, dict[str, Any] | None],
    degenerate: bool,
) -> None:
    # The United States' ODA to Kenya over its "total ODA gross
    # disbursements" to Kenya, stating that the whole totals across no
    # party. Search resolving both wordings to one definition makes the share
    # 100% every year; health aid on another definition is a share by measure.
    us_to_kenya = (
        Entity(name="United States", role="donor"),
        Entity(name="Kenya", role="recipient"),
    )
    period = Period(start=2015, end=2023)
    part = DatasetRequirement(
        id="part",
        decision_ids=["measure"],
        measure=part_measure,
        entities=us_to_kenya,
        period=period,
    )
    whole = DatasetRequirement(
        id="whole",
        decision_ids=["measure"],
        measure="total ODA gross disbursements",
        entities=tuple(reversed(us_to_kenya)),
        period=period,
    )
    by_year = AggregateRequirement(
        id="whole_by_year",
        decision_ids=["measure"],
        input_id="whole",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="part"),
        denominator=RequirementSide(input_id="whole_by_year"),
        over=(),
    )
    plan = _draft([decision()], [part, whole, by_year, share])
    resolved = (UNITED_STATES, _KENYA)
    stated = [{} if identity is None else {"identity": identity} for identity in identities]

    result = build(
        plan,
        build_translation(plan, {"part": part_spec, "whole": SPEC_KENYA}),
        discovered={
            "part": source(spec_id=part_spec, entities=resolved, **stated[0]),
            "whole": source(entities=resolved, **stated[1]),
        },
    )

    assert _codes(result) == ([Code.DEGENERATE_SIDES] if degenerate else []), result.issues


def test_comparing_requirements_whose_periods_share_no_year_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    old = requirement(id="old_gdp", measure="GDP", period=Period(start=1990, end=2000))
    comparison = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="old_gdp"),
        subtrahend=RequirementSide(input_id="annual_debt_service"),
    )
    # The plan refuses sides that share no year (`harness.plan.shapes.rules.rejects`), so
    # the disjoint period is set unchecked, as on a plan the compiler is handed.
    overlapping = old.model_copy(update={"period": Period(start=1990, end=2015)})
    plan = _draft([decision()], [requirement(), overlapping, comparison]).model_copy(
        update={"evidence_requirements": (requirement(), old, comparison)}
    )
    gap = CompareOperation(
        id="gap", requirement_id="gap", left=Side(input="debt"), right=Side(input="gdp")
    )
    retrieve_gdp = _retrieve(id="gdp", requirement_id="old_gdp", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, gap, terminal=["gap"]),
        discovered={
            "annual_debt_service": source(),
            "old_gdp": source(spec_id=SPEC_OTHER, coverage_window=Period(start=1990, end=2005)),
        },
    )

    assert _codes(result) == [Code.INPUT_SHAPE_UNSUPPORTED, Code.PERIODS_DISJOINT]


@pytest.mark.parametrize(
    "open_entity_axes", [(), (OpenEntityAxis(column="observationAbout", member_count=193),)]
)
def test_grouping_by_entity_needs_a_source_that_resolves_entities(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
    source: SourceFactory,
    open_entity_axes: tuple[OpenEntityAxis, ...],
) -> None:
    # A plan naming Kenya keeps the reason when the source bound nothing,
    # whether or not it defaulted a scope: only `across` reads an open axis.
    dataset, aggregate_req = requirements
    plan = _draft(
        [decision()], [dataset, aggregate_req.model_copy(update={"group_by": (GroupBy.ENTITY,)})]
    )

    result = build(
        plan,
        _translation(_retrieve(), _aggregate(group_by=(GroupBy.ENTITY,))),
        discovered={"annual_debt_service": source(entities=(), open_entity_axes=open_entity_axes)},
    )

    assert Code.ENTITY_UNRESOLVED in _codes(result)


@pytest.mark.parametrize(
    "open_entity_axes", [(), (OpenEntityAxis(column="observationAbout", member_count=193),)]
)
def test_rank_needs_a_source_that_resolves_entities(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    open_entity_axes: tuple[OpenEntityAxis, ...],
) -> None:
    # A plan naming Kenya keeps the reason when the source bound nothing,
    # whether or not it defaulted a scope: only `across` reads an open axis.
    rank_req, ranked = _rank_over(
        "annual_debt_service", reads="debt", decision_ids=["measure"], reduction=Reduction.SUM
    )
    plan = _draft(
        [decision(fixes=DecisionFixes(among=RankAmong.POPULATION))], [requirement(), rank_req]
    )

    result = build(
        plan,
        _translation(_retrieve(), ranked, terminal=["ranked"]),
        discovered={"annual_debt_service": source(entities=(), open_entity_axes=open_entity_axes)},
    )

    assert Code.ENTITY_UNRESOLVED in _codes(result)


def test_share_of_gets_the_same_side_checks_as_compare(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    # The requirement's own side has to name an entity its dataset declares
    # -- `Plan` itself refuses otherwise -- so the operation is what
    # deliberately names one the dataset lacks, which also disagrees with
    # the requirement it carries out (`operation_mismatch`, on `denominator`).
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure", "comparison"],
        numerator=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
        denominator=RequirementSide(input_id="annual_debt_service", entity="Ghana"),
    )
    plan = _two_country_plan(decision, requirement, share)
    share_op = ShareOfOperation(
        id="share",
        requirement_id="share",
        numerator=Side(input="debt", entity="Kenya"),
        denominator=Side(input="debt", entity="Uganda"),
    )

    result = build(
        plan,
        _translation(_retrieve(), share_op, terminal=["share"]),
        discovered={"annual_debt_service": wide_source()},
    )

    assert Code.UNKNOWN_ENTITY in _codes(result)


_USD = Unit(currency="USD", prices="current")


def _summed(
    requirement: RequirementFactory, *, right_unit: Unit | None = _USD
) -> tuple[list[EvidenceRequirement], Translation]:
    """Bilateral debt service plus a second source's, added as `total`, read by a growth."""
    multilateral = requirement(
        id="multilateral", measure="imputed multilateral debt service", unit=right_unit
    )
    total = SumOfRequirement(
        id="total",
        decision_ids=["measure"],
        left=RequirementSide(input_id="annual_debt_service"),
        right=RequirementSide(input_id="multilateral"),
    )
    growth = GrowthRequirement(
        id="growth", decision_ids=["measure"], input_id="total", window_start=2016, window_end=2020
    )
    translation = _translation(
        _retrieve(),
        _retrieve(id="multi", requirement_id="multilateral", spec_id=SPEC_OTHER),
        SumOfOperation(
            id="total", requirement_id="total", left=Side(input="debt"), right=Side(input="multi")
        ),
        GrowthOperation(
            id="growth", requirement_id="growth", input="total", window_start=2016, window_end=2020
        ),
        terminal=["growth"],
    )
    return [requirement(), multilateral, total, growth], translation


# The unit and source of the ONE imputed multilateral definition `search` binds
# when the question states its unit: the unit is a request, so the fetched frame
# is converted and declares the request object, while the source's own unit ref
# stays `CurrencyUSD`.
_REQUEST_BOUND_UNIT = identity_v2.made(
    unit={"currency": "USD", "prices": "current"},
    facets={"provenance": "provenance/ONEImputedMultilateralSectors"},
)


_BOUND_BY_REQUEST = {"unit_ref": "CurrencyUSD", "identity": _REQUEST_BOUND_UNIT}


@pytest.mark.parametrize(
    ("left_source", "right_source", "pins"),
    [
        pytest.param({}, {}, {"left_unit": "usd", "right_unit": "usd"}, id="unit-ref"),
        pytest.param(
            _BOUND_BY_REQUEST,
            _BOUND_BY_REQUEST,
            {},
            id="unit-request-is-unpinned",
        ),
        pytest.param(
            {},
            {
                "unit_ref": "CurrencyUSD",
                "identity": identity_v2.made(
                    unit={"currency": {"role": "provider"}, "prices": "current"}
                ),
            },
            {"left_unit": "usd"},
            id="unit-request-by-role",
        ),
    ],
)
def test_a_sum_binds_both_frames_pins_each_sides_unit_and_feeds_a_growth(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    left_source: dict[str, Any],
    right_source: dict[str, Any],
    pins: dict[str, object],
) -> None:
    requirements, translation = _summed(requirement)

    result = build(
        _draft([decision()], requirements),
        translation,
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid", left_source)),
            "multilateral": source(
                spec_id=SPEC_OTHER,
                **_pinned("MultilateralDebtService", right_source),
            ),
        },
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    steps = {step.id: step for step in result.workflow.steps}
    assert steps["total"].tool.name == "sum_of"
    assert steps["total"].args == pins
    assert steps["total"].bindings == {
        "frame_ref": Binding(from_step="debt", output=ArtifactKind.FRAME_REF),
        "right_frame_ref": Binding(from_step="multi", output=ArtifactKind.FRAME_REF),
    }
    assert steps["total"].expected_role_keys == ()
    assert steps["growth"].bindings == {
        "frame_ref": Binding(from_step="total", output=ArtifactKind.FRAME_REF)
    }


_CHINA = ResolvedEntity(role="origin", ref="country/CHN", label="China")
_KENYA = ResolvedEntity(role="destination", ref="country/KEN", label="Kenya")
_GHANA = ResolvedEntity(role="destination", ref="country/GHA", label="Ghana")


@pytest.mark.parametrize(
    ("entities", "resolved", "pools"),
    [
        pytest.param(
            [Entity(name="China", role="creditor"), Entity(name="Kenya", role="debtor")],
            (_CHINA, _KENYA),
            False,
            id="one-per-side-of-the-flow",
        ),
        pytest.param(
            [Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")],
            (_KENYA, _GHANA),
            True,
            id="two-on-one-side",
        ),
    ],
)
def test_a_whole_sum_side_needs_an_entity_only_where_its_requirement_pools_several(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    entities: list[Entity],
    resolved: tuple[ResolvedEntity, ...],
    pools: bool,
) -> None:
    # A creditor and its debtor are one series, which a whole side reads as
    # it is; two debtors are two a whole side would add into one.
    bilateral = requirement(entities=entities)
    multilateral = requirement(
        id="multilateral", measure="imputed multilateral debt service", entities=entities
    )
    total = SumOfRequirement(
        id="total",
        decision_ids=["measure"],
        left=RequirementSide(input_id="annual_debt_service"),
        right=RequirementSide(input_id="multilateral"),
    )
    translation = _translation(
        _retrieve(),
        _retrieve(id="multi", requirement_id="multilateral", spec_id=SPEC_OTHER),
        SumOfOperation(
            id="total", requirement_id="total", left=Side(input="debt"), right=Side(input="multi")
        ),
        terminal=["total"],
    )

    result = build(
        _draft([decision()], [bilateral, multilateral, total]),
        translation,
        discovered={
            "annual_debt_service": source(entities=resolved, **_pinned("DebtServicePaid")),
            "multilateral": source(
                spec_id=SPEC_OTHER,
                **_pinned("MultilateralDebtService"),
                entities=resolved,
            ),
        },
    )

    assert (Code.ENTITY_REQUIRED in _codes(result)) is pools
    assert result.ok is not pools, result.issues
    # A sum adds yearly series, so a pooling side pools per year only.
    assert _pools(result, one_figure=False) is pools


@pytest.mark.parametrize(
    ("right_source", "right_unit", "code"),
    [
        pytest.param(
            {
                "spec_id": SPEC_KENYA,
                "served_count": 1,
                "shape_member_digest": member_digest(["MultilateralDebtService"]),
            },
            _USD,
            Code.SUM_SIDES_OVERLAP,
            id="the-same-definition",
        ),
        pytest.param(
            {
                "spec_id": SPEC_OTHER,
                "served_count": 1,
                "shape_member_digest": member_digest(["Other"]),
                "unit_ref": "eur",
            },
            Unit(currency="EUR", prices="current"),
            Code.SUM_UNITS_DIFFER,
            id="another-currency",
        ),
        pytest.param(
            {
                "spec_id": SPEC_OTHER,
                "served_count": 1,
                "shape_member_digest": member_digest(["Other"]),
            },
            None,
            Code.SUM_UNITS_DIFFER,
            id="one-side-states-no-unit",
        ),
    ],
)
def test_a_sum_that_could_count_a_flow_twice_or_mix_units_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    right_source: dict[str, Any],
    right_unit: Unit | None,
    code: CompileIssueCode,
) -> None:
    requirements, translation = _summed(requirement, right_unit=right_unit)
    translation = translation.model_copy(
        update={
            "operations": tuple(
                op.model_copy(update={"spec_id": right_source["spec_id"]})
                if op.id == "multi"
                else op
                for op in translation.operations
            )
        }
    )

    result = build(
        _draft([decision()], requirements),
        translation,
        discovered={
            "annual_debt_service": source(),
            "multilateral": source(**right_source),
        },
    )

    assert code in _codes(result)
    assert {Code.SUM_SIDES_OVERLAP, Code.SUM_UNITS_DIFFER} - {code} & set(_codes(result)) == set()


# The StatVar shape of a nominal series, as a definition's identity states it.
_NOMINAL = identity_v2.made(shape={"measurement_qualifier": "Nominal"})


# A described definition stating no measurement qualifier, so no price basis.
_NO_QUALIFIER = identity_v2.made(shape={"population_type": "FinancialFlow"})

# The unit WHO's domestic health spending is served in: constant US dollars
# whose base year neither the id nor the label states.
_CONSTANT_UNSTATED_YEAR = {
    "unit_ref": "undata/UNIT_MEASURE-CR_USD_K",
    "unit_label": "United States dollars at constant prices",
}
# A requirement stating no unit, as a side read in its source's own unit is,
# with or without its source pinned.
_OWN_UNIT = {"unit": None}
_OWN_UNIT_PINNED = {"unit": None, "source_spec_id": SPEC_KENYA, "decision_ids": ["measure", "pin"]}
# A definition bound by request to current euros, whatever its source's own unit.
_REQUEST_BOUND_EUR = identity_v2.made(unit={"currency": "EUR", "prices": "current"})
# Two units naming no currency the reader recognises, one in each price basis.
_CONSTANT_UNSTATED_YEAR_NO_CURRENCY = {
    "unit_ref": "undata/UNIT_MEASURE-XDC",
    "unit_label": "National currency at constant prices",
}
_CURRENT_NO_CURRENCY = {
    "unit_ref": "undata/UNIT_MEASURE-XDC_CUR",
    "unit_label": "National currency at current prices",
}


@pytest.mark.parametrize(
    ("left_source", "left_requirement", "right_source", "code", "about"),
    [
        pytest.param(
            {"unit_ref": "CurrencyEUR", "identity": _NOMINAL},
            {},
            _BOUND_BY_REQUEST,
            Code.FRAME_UNITS_DIFFER,
            None,
            id="another-currency-as-a-ref",
        ),
        pytest.param(
            {"unit_ref": "CurrencyUSD", "identity": _NO_QUALIFIER},
            {},
            _BOUND_BY_REQUEST,
            Code.FRAME_UNITS_DIFFER,
            None,
            id="a-ref-stating-no-price-basis",
        ),
        pytest.param(
            {"unit_ref": "CurrencyUSD", "identity": _NO_QUALIFIER},
            _OWN_UNIT_PINNED,
            _BOUND_BY_REQUEST,
            Code.FRAME_UNITS_DIFFER,
            None,
            id="a-pinned-ref-stating-no-price-basis",
        ),
        pytest.param(
            _CONSTANT_UNSTATED_YEAR,
            _OWN_UNIT_PINNED,
            _BOUND_BY_REQUEST,
            Code.FRAME_UNITS_IRRECONCILABLE,
            "annual_debt_service",
            id="a-pinned-source-in-constant-prices",
        ),
        pytest.param(
            {"unit_ref": "ConstantUSD_2024"},
            _OWN_UNIT_PINNED,
            _BOUND_BY_REQUEST,
            Code.FRAME_PRICE_BASES_DIFFER,
            None,
            id="a-pinned-source-in-constant-prices-of-a-stated-base-year",
        ),
        pytest.param(
            _CONSTANT_UNSTATED_YEAR,
            _OWN_UNIT,
            _BOUND_BY_REQUEST,
            Code.FRAME_PRICE_BASES_DIFFER,
            None,
            id="an-unpinned-source-in-constant-prices",
        ),
        pytest.param(
            _CONSTANT_UNSTATED_YEAR | {"identity": _REQUEST_BOUND_EUR},
            _OWN_UNIT_PINNED,
            _BOUND_BY_REQUEST,
            Code.FRAME_UNITS_DIFFER,
            None,
            id="a-pinned-source-bound-by-request-to-current-prices",
        ),
        pytest.param(
            _CONSTANT_UNSTATED_YEAR_NO_CURRENCY,
            _OWN_UNIT_PINNED,
            _CURRENT_NO_CURRENCY,
            Code.FRAME_UNITS_IRRECONCILABLE,
            "annual_debt_service",
            id="a-pinned-source-in-constant-prices-neither-currency-read",
        ),
    ],
)
def test_two_sides_whose_frames_state_their_units_differently_are_refused_before_running(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    source: SourceFactory,
    left_source: dict[str, Any],
    left_requirement: dict[str, Any],
    right_source: dict[str, Any],
    code: CompileIssueCode,
    about: str | None,
) -> None:
    # A requirement may ask for constant prices only at a stated base year, so a pinned
    # source in constant prices of an unstated year never pairs with a side
    # in current prices, and the refusal names the pinned side for the user
    # to decide. A pinned source of a stated year, or an unpinned one, is
    # repaired by stating one unit on both sides.
    requirements, translation = _summed(requirement)
    requirements[0] = requirement(**left_requirement)
    pin = left_requirement.get("source_spec_id")
    pins = [pinning_decision(pin, slot="pin")] if pin else []

    result = build(
        _draft([decision(), *pins], requirements),
        translation,
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid", left_source)),
            "multilateral": source(
                spec_id=SPEC_OTHER,
                **_pinned("MultilateralDebtService", right_source),
            ),
        },
    )

    unit_codes = {
        Code.FRAME_UNITS_DIFFER,
        Code.FRAME_PRICE_BASES_DIFFER,
        Code.FRAME_UNITS_IRRECONCILABLE,
    }
    found = [issue for issue in result.issues if issue.code in unit_codes]
    assert [(issue.code, issue.requirement_id) for issue in found] == [(code, about)]


# A `/v2` definition bound by request to constant 2024 US dollars, as `search` binds
# OECD DAC2a for "constant prices", and a series in current US dollars. `_pinned`
# states the variable the definition pins.
_CONSTANT_2024_BY_REQUEST = {
    "unit_ref": "CurrencyUSD",
    "identity": identity_v2.made(unit={"currency": "USD", "prices": "constant", "base_year": 2024}),
}
_CURRENT_USD = {"unit_ref": "CurrencyUSD", "identity": _NOMINAL}


@pytest.mark.parametrize(
    ("left_source", "right_source", "pinned", "code", "about"),
    [
        pytest.param(
            _CONSTANT_2024_BY_REQUEST,
            _CURRENT_USD,
            ("annual_debt_service", "multilateral"),
            Code.FRAME_UNITS_IRRECONCILABLE,
            "annual_debt_service",
            id="both-pinned-the-constant-side-bound-by-request",
        ),
        pytest.param(
            _CURRENT_USD,
            _CONSTANT_2024_BY_REQUEST,
            ("annual_debt_service", "multilateral"),
            Code.FRAME_UNITS_IRRECONCILABLE,
            "multilateral",
            id="both-pinned-the-current-side-first",
        ),
        pytest.param(
            _CONSTANT_2024_BY_REQUEST,
            _CURRENT_USD,
            ("annual_debt_service",),
            Code.FRAME_PRICE_BASES_DIFFER,
            None,
            id="the-other-side-unpinned",
        ),
    ],
)
def test_two_pinned_sides_in_different_prices_go_back_to_the_user(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    source: SourceFactory,
    left_source: dict[str, Any],
    right_source: dict[str, Any],
    pinned: tuple[str, ...],
    code: CompileIssueCode,
    about: str | None,
) -> None:
    # A pinned side is served in its source's own unit, a request object
    # included, and no operation restates a series in other prices. With
    # both sides pinned no requirement change pairs them, so the issue names
    # the side in constant prices for the user to decide. With one pinned,
    # stating its unit on the other side repairs the pair.
    requirements, translation = _summed(requirement)
    spec_ids = {"annual_debt_service": SPEC_KENYA, "multilateral": SPEC_OTHER}
    pins: list[Decision] = []
    for index, requirement_id in enumerate(("annual_debt_service", "multilateral")):
        if requirement_id not in pinned:
            continue
        slot = f"pin_{index}"
        pins.append(pinning_decision(spec_ids[requirement_id], slot=slot))
        requirements[index] = DatasetRequirement.model_validate(
            requirements[index].model_dump()
            | {
                "unit": None,
                "source_spec_id": spec_ids[requirement_id],
                "decision_ids": ["measure", slot],
            }
        )

    result = build(
        _draft([decision(), *pins], requirements),
        translation,
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid", left_source)),
            "multilateral": source(
                spec_id=SPEC_OTHER, **_pinned("MultilateralDebtService", right_source)
            ),
        },
    )

    unit_codes = {
        Code.FRAME_UNITS_DIFFER,
        Code.FRAME_PRICE_BASES_DIFFER,
        Code.FRAME_UNITS_IRRECONCILABLE,
    }
    assert [
        (issue.code, issue.requirement_id) for issue in result.issues if issue.code in unit_codes
    ] == [(code, about)]


def _two_sided(
    verb: str, requirement: RequirementFactory
) -> tuple[list[EvidenceRequirement], Translation]:
    """Debt service set against GDP by `verb`, each read by its own retrieval."""
    sides = (
        RequirementSide(input_id="annual_debt_service"),
        RequirementSide(input_id="annual_gdp"),
    )
    debt, gdp = Side(input="debt"), Side(input="gdp")
    derived: EvidenceRequirement
    operation: Operation
    if verb == "share_of":
        derived = ShareOfRequirement(
            id="two", decision_ids=["measure"], numerator=sides[0], denominator=sides[1]
        )
        operation = ShareOfOperation(
            id="two", requirement_id="two", numerator=debt, denominator=gdp
        )
    elif verb == "compare":
        derived = ComparisonRequirement(
            id="two", decision_ids=["measure"], minuend=sides[1], subtrahend=sides[0]
        )
        operation = CompareOperation(id="two", requirement_id="two", left=debt, right=gdp)
    else:
        derived = SumOfRequirement(
            id="two", decision_ids=["measure"], left=sides[0], right=sides[1]
        )
        operation = SumOfOperation(id="two", requirement_id="two", left=debt, right=gdp)
    translation = _translation(
        _retrieve(),
        _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER),
        operation,
        terminal=["two"],
    )
    gdp_requirement = requirement(id="annual_gdp", measure="gross domestic product")
    return [requirement(), gdp_requirement, derived], translation


# A definition whose unit request names its currency by entity role: a
# currency per row, which no unit known ahead covers.
_PER_ROW_UNIT = {
    "unit_ref": "CurrencyUSD",
    "identity": identity_v2.made(unit={"currency": {"role": "provider"}, "prices": "current"}),
}


@pytest.mark.parametrize("verb", ["share_of", "compare", "sum_of"])
@pytest.mark.parametrize(
    ("left_source", "right_source", "unbound"),
    [
        pytest.param({}, {"unit_ref": None}, "annual_gdp", id="right-declares-no-unit"),
        pytest.param({"unit_ref": None}, {}, "annual_debt_service", id="left-declares-no-unit"),
        pytest.param({"unit_ref": None}, {"unit_ref": None}, None, id="neither-declares-a-unit"),
        pytest.param({}, {}, None, id="both-in-one-unit"),
        pytest.param({}, _PER_ROW_UNIT, None, id="a-currency-per-row-is-left-to-run-time"),
        pytest.param(
            {},
            {"unit_ref": None, "unit_per_series": True},
            None,
            id="a-unit-per-series-is-left-to-run-time",
        ),
    ],
)
def test_a_side_declaring_no_unit_against_one_in_a_unit_is_refused_before_running(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    verb: str,
    left_source: dict[str, Any],
    right_source: dict[str, Any],
    unbound: str | None,
) -> None:
    # compare, share_of and sum_of each refuse exactly one unit-less side
    # (`cross_frame_unit_unbound`), and pair two unit-less sides. quotient_of
    # divides the pair a share refuses, so the share's issue is its own code,
    # about the operation.
    requirements, translation = _two_sided(verb, requirement)

    result = build(
        _draft([decision()], requirements),
        translation,
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid", left_source)),
            "annual_gdp": source(
                spec_id=SPEC_OTHER,
                **_pinned("Gdp", right_source),
            ),
        },
    )

    if unbound is None:
        assert result.ok, result.issues
        return
    expected = (
        (Code.SHARE_UNITS_DIFFER, "two", None)
        if verb == "share_of"
        else (Code.FRAME_UNIT_UNBOUND, "two", unbound)
    )
    assert [(i.code, i.operation_id, i.requirement_id) for i in result.issues] == [expected]


@pytest.mark.parametrize(
    ("verb", "code"),
    [
        ("share_of", Code.SHARE_UNITS_DIFFER),
        ("compare", Code.FRAME_UNITS_DIFFER),
        ("sum_of", Code.FRAME_UNITS_DIFFER),
    ],
)
def test_two_sides_in_different_units_report_the_code_of_the_verb_that_pairs_them(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    verb: str,
    code: CompileIssueCode,
) -> None:
    requirements, translation = _two_sided(verb, requirement)

    result = build(
        _draft([decision()], requirements),
        translation,
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid", {"unit_ref": "USDollar"})),
            "annual_gdp": source(spec_id=SPEC_OTHER, **_pinned("Gdp", {"unit_ref": "Euro"})),
        },
    )

    assert [(i.code, i.operation_id) for i in result.issues] == [(code, "two")]


# Current US dollars as a unit ref whose StatVar shape states the price basis.
_NOMINAL_USD = {"unit_ref": "CurrencyUSD", "identity": _NOMINAL}
_CURRENT_BY_REQUEST = {"currency": "USD", "prices": "current"}


@pytest.mark.parametrize("ref_first", [True, False], ids=["ref-first", "request-first"])
@pytest.mark.parametrize(
    ("verb", "step"),
    [
        ("share_of", {"op": "share", "operation": "share"}),
        ("sum_of", {"op": "compare", "operation": "sum"}),
    ],
)
def test_two_forms_of_one_unit_are_calculated_in_one_posted_definition(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    verb: str,
    step: dict[str, str],
    ref_first: bool,
) -> None:
    """GDP states current US dollars as `USDollar` and aid as a request. The calculation
    compiles, and its arguments make the body `POST /v2/datasets` takes."""
    by_ref = {"unit_ref": "USDollar", "identity": _NOMINAL}
    forms = [by_ref, _BOUND_BY_REQUEST] if ref_first else [_BOUND_BY_REQUEST, by_ref]
    requirements, translation = _two_sided(verb, requirement)

    result = build(
        _draft([decision()], requirements),
        translation,
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid", forms[0])),
            "annual_gdp": source(spec_id=SPEC_OTHER, **_pinned("Gdp", forms[1])),
        },
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    (made,) = [each for each in result.workflow.steps if each.id == "two"]
    datasets = {"debt": SPEC_KENYA, "gdp": SPEC_OTHER}
    refs = {
        name: FrameRef(spec_id=spec_id, content_version="cv_" + "0" * 32)
        for name, spec_id in datasets.items()
    }
    units = ["USDollar" if form is by_ref else UnitRequest(**_CURRENT_BY_REQUEST) for form in forms]
    stated = as_input(single=["recipient"])
    frames = {
        (ref.spec_id, ref.content_version): SourceFrame(
            dataset_id=ref.spec_id,
            version_id="cv_0",
            lines=read_as_input(stated),
            rows=RowFacts(unit=unit),
        )
        for ref, unit in zip(refs.values(), units, strict=True)
    }
    bound = {
        name: refs[binding.from_step].model_dump(mode="json")
        for name, binding in made.bindings.items()
    }
    ref = FrameRef(spec_id="ops_" + "0" * 32, content_version="ocv_" + "0" * 32)
    call = VerbStep(ref=ref, op_spec=op_spec_of(made.tool.name, {**made.args, **bound}))
    derived = compile_derive([call], frames=frames, result=ref)

    assert isinstance(derived, Derive), derived
    (posted,) = derived.body["derive"]["steps"]
    assert {name: posted[name] for name in step} == step
    assert [derived.inputs[posted[side]] for side in ("input", "of")] == [SPEC_KENYA, SPEC_OTHER]
    if verb == "sum_of":
        assert derived.rows.unit == (
            "USDollar" if ref_first else UnitRequest(**_CURRENT_BY_REQUEST)
        )


@pytest.mark.parametrize(
    ("verb", "summed", "other", "pins", "issues"),
    [
        pytest.param(
            "compare",
            {},
            {"unit_ref": "Euro"},
            None,
            [(Code.FRAME_UNITS_DIFFER, None, ())],
            id="compared-in-euros",
        ),
        pytest.param("compare", {}, {"unit_ref": "usd"}, None, [], id="compared-in-its-own-unit"),
        pytest.param(
            "compare",
            {},
            {"unit_ref": None},
            None,
            [(Code.FRAME_UNIT_UNBOUND, "other", ("other",))],
            id="compared-with-a-unit-less-series",
        ),
        pytest.param(
            "compare",
            _BOUND_BY_REQUEST,
            _NOMINAL_USD,
            None,
            [],
            id="a-sum-by-request-compared-with-the-unit-as-a-ref",
        ),
        pytest.param(
            "compare",
            _NOMINAL_USD,
            _BOUND_BY_REQUEST,
            None,
            [],
            id="a-sum-of-refs-compared-with-the-unit-by-request",
        ),
        pytest.param(
            "sum_of",
            {},
            {"unit_ref": "usd"},
            {"left_unit": "usd", "right_unit": "usd"},
            [],
            id="summed-again",
        ),
        pytest.param(
            "quotient_of", {}, {"unit_ref": None}, {"numerator_unit": "usd"}, [], id="divided"
        ),
    ],
)
def test_a_sum_declares_its_sides_unit_to_the_operation_reading_it(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    verb: str,
    summed: dict[str, Any],
    other: dict[str, Any],
    pins: dict[str, str] | None,
    issues: list[tuple[CompileIssueCode, str | None, tuple[str, ...]]],
) -> None:
    # Kenya's and Uganda's debt service, each from a source in usd, add up to a frame
    # in usd, as `sum_of` writes its left side's unit. A compare against GDP in euros
    # or in no unit is refused, and a sum or a quotient reading the total pins it to
    # usd. A sum in current dollars by request pairs with a side in current dollars as a ref.
    uganda = ResolvedEntity(role="destination", ref="country/UGA", label="Uganda")
    sides = {"compare": ("left", "right"), "sum_of": ("left", "right")}
    reader_sides = sides.get(verb, ("numerator", "denominator"))
    both = SumOfRequirement(
        id="both",
        decision_ids=["measure"],
        left=RequirementSide(input_id="annual_debt_service"),
        right=RequirementSide(input_id="uganda_debt"),
    )
    other_requirement = requirement(
        id="other",
        measure="gross domestic product" if verb != "quotient_of" else "total population",
        unit=None if other["unit_ref"] is None else Unit(currency="USD", prices="current"),
    )
    reader_types: dict[str, tuple[type[Any], type[Any]]] = {
        "compare": (ComparisonRequirement, CompareOperation),
        "sum_of": (SumOfRequirement, SumOfOperation),
        "quotient_of": (QuotientRequirement, QuotientOfOperation),
    }
    requirement_type, operation_type = reader_types[verb]
    requirement_sides = ("subtrahend", "minuend") if verb == "compare" else reader_sides
    reader = requirement_type(
        id="read",
        decision_ids=["measure"],
        **{
            requirement_sides[0]: RequirementSide(input_id="both"),
            requirement_sides[1]: RequirementSide(input_id="other"),
        },
    )
    translation = _translation(
        _retrieve(),
        _retrieve(id="fetch_uganda", requirement_id="uganda_debt", spec_id=SPEC_OTHER),
        _retrieve(id="fetch_other", requirement_id="other", spec_id=_SPEC_THIRD),
        SumOfOperation(
            id="both",
            requirement_id="both",
            left=Side(input="debt"),
            right=Side(input="fetch_uganda"),
        ),
        operation_type(
            id="read",
            requirement_id="read",
            **{
                reader_sides[0]: Side(input="both"),
                reader_sides[1]: Side(input="fetch_other"),
            },
        ),
        terminal=["read"],
    )

    result = build(
        _draft(
            [decision()],
            [
                requirement(),
                requirement(id="uganda_debt", entities=[Entity(name="Uganda", role="debtor")]),
                both,
                other_requirement,
                reader,
            ],
        ),
        translation,
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid", summed)),
            "uganda_debt": source(
                spec_id=SPEC_OTHER, entities=(uganda,), **_pinned("DebtServicePaid", summed)
            ),
            "other": source(spec_id=_SPEC_THIRD, **_pinned("Other", other)),
        },
    )

    named = ("annual_debt_service", "uganda_debt", "other")
    assert [
        (
            i.code,
            i.operation_id,
            i.requirement_id,
            tuple(req for req in named if repr(req) in i.reason),
        )
        for i in result.issues
    ] == [(code, "read", about, names) for code, about, names in issues]
    if pins is None:
        return
    assert result.workflow is not None
    steps = {step.id: step for step in result.workflow.steps}
    assert {key: steps["read"].args[key] for key in pins} == pins


def test_a_total_of_two_sources_over_a_span_sums_the_yearly_series_then_the_years(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # The sum_of adds the two yearly series over the years both report,
    # and an aggregate grouped by entity reduces that one series whole.
    multilateral = requirement(
        id="multilateral",
        measure="imputed multilateral debt service",
        period=Period(start=2016, end=2024),
    )
    total = SumOfRequirement(
        id="total",
        decision_ids=["measure"],
        left=RequirementSide(input_id="annual_debt_service"),
        right=RequirementSide(input_id="multilateral"),
    )
    span = AggregateRequirement(
        id="span",
        decision_ids=["measure"],
        input_id="total",
        reduction=Reduction.SUM,
        group_by=(GroupBy.ENTITY,),
    )
    translation = _translation(
        _retrieve(),
        _retrieve(id="multi", requirement_id="multilateral", spec_id=SPEC_OTHER),
        SumOfOperation(
            id="total", requirement_id="total", left=Side(input="debt"), right=Side(input="multi")
        ),
        _aggregate(id="span", requirement_id="span", input="total", group_by=(GroupBy.ENTITY,)),
        terminal=["span"],
    )

    result = build(
        _draft([decision()], [requirement(), multilateral, total, span]),
        translation,
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid")),
            "multilateral": source(
                spec_id=SPEC_OTHER,
                **_pinned("MultilateralDebtService"),
            ),
        },
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    steps = {step.id: step for step in result.workflow.steps}
    assert steps["span"].args == {"aggregation": "sum", "group_by": []}
    assert steps["span"].bindings == {
        "frame_ref": Binding(from_step="total", output=ArtifactKind.FRAME_REF)
    }


# The five-tuple of gross ODA disbursements, the `shape` a family's StatVars
# share, and the family whose properties the CRS definitions list.
_ODA_SHAPE = {"population_type": "FinancialFlow", "measure": "amount", "stat_type": "measuredValue"}
_CRS_FAMILY = "oecd/crs"
_EDUCATION = ("CRSPurposeCode110", "CRSPurposeCode112", "CRSPurposeCode11220")
_HEALTH = ("CRSPurposeCode120", "CRSPurposeCode121", "CRSPurposeCode12220")
# Official development assistance: one flow type, every sector.
_ODA_SLOTS = {"crsTypeOfFlow": "CRSTypeOfFlow10"}
_ODA_CODES = {"crsTypeOfFlow": ("CRSTypeOfFlow10",)}


def _family(
    digest: str,
    *,
    slots: dict[str, object],
    slot_codes: dict[str, tuple[str, ...] | None] | None,
    family: str | None = _CRS_FAMILY,
    **shape: object,
) -> dict:
    """A family `search` states by member digest, its membership not served as one
    StatVar, read from its `/v2` definition: the five-tuple, `slots` its `shape.slots`
    and `family` its `family`. `slot_codes` are the codes each bound slot widens to
    (`harness.plan.search.families.definition_slot_codes`)."""
    definition: dict[str, object] = identity_v2.made(
        shape=_ODA_SHAPE | shape | ({"slots": slots} if slots else {})
    )
    if family is not None:
        definition["family"] = family
    return {
        "served_count": None,
        "shape_member_digest": digest,
        "shape_member_count": 40,
        "identity": definition,
        "slot_codes": slot_codes,
    }


@pytest.mark.parametrize(
    ("left_shape", "right_family", "code"),
    [
        pytest.param(
            {},
            {"slots": _ODA_SLOTS, "slot_codes": _ODA_CODES},
            Code.SUM_SIDES_OVERLAP,
            id="all-sectors-holds-education",
        ),
        pytest.param(
            {},
            {
                "slots": _ODA_SLOTS | {"crsPurpose": {"exact": "CRSPurposeCode110"}},
                "slot_codes": _ODA_CODES,
            },
            Code.SUM_SIDES_OVERLAP,
            id="education-holds-its-own-code-alone",
        ),
        pytest.param(
            {},
            {
                "slots": _ODA_SLOTS | {"crsPurpose": "CRSPurposeCode120"},
                "slot_codes": _ODA_CODES | {"crsPurpose": _HEALTH},
            },
            None,
            id="education-and-health-share-no-code",
        ),
        pytest.param(
            {},
            {
                "slots": _ODA_SLOTS | {"crsPurpose": {"absent": True}},
                "slot_codes": _ODA_CODES,
            },
            None,
            id="a-sector-against-no-sector",
        ),
        pytest.param(
            {},
            {"slots": _ODA_SLOTS, "slot_codes": _ODA_CODES, "measure": "count"},
            None,
            id="another-measure",
        ),
        pytest.param(
            {},
            {
                "slots": {"crsCooperationModality": "CRSModalityC01"},
                "slot_codes": {"crsCooperationModality": ("CRSModalityC01",)},
            },
            EvidenceIssueCode.SUM_OVERLAP_UNDECIDED,
            id="each-binds-a-property-the-other-leaves-open",
        ),
        pytest.param(
            {},
            {
                "slots": _ODA_SLOTS | {"crsPurpose": None},
                "slot_codes": _ODA_CODES,
            },
            Code.SUM_SIDES_OVERLAP,
            id="an-unbound-slot-admits-every-code",
        ),
        pytest.param(
            {},
            {"slots": _ODA_SLOTS, "slot_codes": _ODA_CODES, "family": "oecd/dac2a"},
            EvidenceIssueCode.SUM_OVERLAP_UNDECIDED,
            id="a-slot-left-out-of-another-family",
        ),
        pytest.param(
            {},
            {"slots": _ODA_SLOTS, "slot_codes": _ODA_CODES, "family": None},
            EvidenceIssueCode.SUM_OVERLAP_UNDECIDED,
            id="no-family-stated",
        ),
        pytest.param(
            {},
            {"slots": _ODA_SLOTS | {"crsPurpose": "CRSPurposeCode100"}, "slot_codes": None},
            EvidenceIssueCode.SUM_OVERLAP_UNDECIDED,
            id="widened-codes-unstated",
        ),
        pytest.param(
            {},
            {"slots": _ODA_SLOTS, "slot_codes": None},
            Code.SUM_SIDES_OVERLAP,
            id="one-binding-on-both-sides-needs-no-codes",
        ),
        pytest.param(
            {},
            {
                "slots": _ODA_SLOTS
                | {"crsPurpose": {"set": ["CRSPurposeCode110", "CRSPurposeCode120"]}},
                "slot_codes": _ODA_CODES | {"crsPurpose": None},
            },
            EvidenceIssueCode.SUM_OVERLAP_UNDECIDED,
            id="a-set-whose-codes-are-not-stated",
        ),
        pytest.param(
            {"measurement_denominator": {"ref": "Count_Person"}},
            {
                "slots": _ODA_SLOTS,
                "slot_codes": _ODA_CODES,
                "measurement_denominator": {"ref": "Count_Household"},
            },
            None,
            id="another-denominator",
        ),
        pytest.param(
            {"measurement_denominator": {"unresolved": True}},
            {
                "slots": _ODA_SLOTS,
                "slot_codes": _ODA_CODES,
                "measurement_denominator": {"ref": "Count_Person"},
            },
            EvidenceIssueCode.SUM_OVERLAP_UNDECIDED,
            id="an-unresolved-denominator-against-a-ref",
        ),
        pytest.param(
            {"measurement_denominator": {"unresolved": True}},
            {
                "slots": _ODA_SLOTS,
                "slot_codes": _ODA_CODES,
                "measurement_denominator": {"unresolved": True},
            },
            EvidenceIssueCode.SUM_OVERLAP_UNDECIDED,
            id="two-unresolved-denominators-may-differ",
        ),
        pytest.param(
            {"measurement_denominator": {"ref": "Count_Person"}},
            {
                "slots": _ODA_SLOTS,
                "slot_codes": _ODA_CODES,
                "measurement_denominator": {"ref": "Count_Person"},
            },
            Code.SUM_SIDES_OVERLAP,
            id="one-denominator-on-both-sides",
        ),
        pytest.param(
            {},
            {
                "slots": _ODA_SLOTS,
                "slot_codes": _ODA_CODES,
                "measurement_denominator": {"ref": "Count_Person"},
            },
            EvidenceIssueCode.SUM_OVERLAP_UNDECIDED,
            id="a-field-one-side-leaves-out",
        ),
        pytest.param(
            {"measurement_denominator": {"unresolved": True}},
            {
                "slots": _ODA_SLOTS | {"crsPurpose": "CRSPurposeCode120"},
                "slot_codes": _ODA_CODES | {"crsPurpose": _HEALTH},
                "measurement_denominator": {"unresolved": True},
            },
            None,
            id="unresolved-denominators-and-codes-shared-by-none",
        ),
    ],
)
def test_two_families_listed_by_digest_alone_are_summed_as_their_definitions_allow(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    left_shape: dict[str, Any],
    right_family: dict[str, Any],
    code: CompileIssueCode | EvidenceIssueCode | None,
) -> None:
    """Education aid, summed with another family of the same five-tuple: a sum of
    nested families counts the inner one twice, one of disjoint families counts
    nothing twice, and one the definitions cannot settle carries a warning."""
    requirements, translation = _summed(requirement)
    education = _family(
        "d-education",
        slots=_ODA_SLOTS | {"crsPurpose": "CRSPurposeCode110"},
        slot_codes=_ODA_CODES | {"crsPurpose": _EDUCATION},
        **left_shape,
    )

    result = build(
        _draft([decision()], requirements),
        translation,
        discovered={
            "annual_debt_service": source(**education),
            "multilateral": source(spec_id=SPEC_OTHER, **_family("d-other", **right_family)),
        },
    )

    assert _overlap_found(result) == ({code} if code is not None else set())


_UGANDA = ResolvedEntity(role="destination", ref="country/UGA", label="Uganda")
_EAST_AFRICA = ResolvedEntity(role="destination", ref="EastAfrica", label="East Africa")


# East Africa read as its published total.
_EAST_AFRICA_TOTAL = ResolvedGroup(
    role="destination", label="East Africa", ref="eastafrica", total="EastAfrica"
)
_KENYA_PARTY = ResolvedEntity(role="destination", ref="country/KEN", label="Kenya")


# One family, read from its `/v2` definition, that both sides of a sum select.
_ONE_FAMILY = _family("d", slots=_ODA_SLOTS, slot_codes=_ODA_CODES)


@pytest.mark.parametrize(
    ("right_entities", "shared", "code"),
    [
        pytest.param(
            (_EAST_AFRICA,),
            _ONE_FAMILY | {"groups": (_EAST_AFRICA_TOTAL,)},
            None,
            id="a-region-that-holds-it",
        ),
        pytest.param((_EAST_AFRICA, _UGANDA), _ONE_FAMILY, None, id="a-region-beside-a-party"),
        pytest.param(
            (_KENYA_PARTY, _UGANDA),
            _ONE_FAMILY,
            Code.SUM_SIDES_OVERLAP,
            id="the-recipient-beside-another",
        ),
        pytest.param((_UGANDA,), _ONE_FAMILY, None, id="other-recipient"),
        pytest.param(
            (_UGANDA,),
            {"served_count": 1, "shape_member_digest": member_digest(["DebtServicePaid"])},
            None,
            id="other-recipient-one-served",
        ),
        pytest.param(None, _ONE_FAMILY, Code.SUM_SIDES_OVERLAP, id="same-recipient"),
        pytest.param((), _ONE_FAMILY, Code.SUM_SIDES_OVERLAP, id="unscoped"),
    ],
)
def test_one_family_is_summed_where_each_side_binds_its_own_parties(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    right_entities: tuple[ResolvedEntity, ...] | None,
    shared: dict[str, Any],
    code: CompileIssueCode | None,
) -> None:
    # ODA to Kenya plus ODA to other recipients: one family, whose figures are
    # different ones where no recipient is on both sides.
    requirements, translation = _summed(requirement)
    family = {"served_count": None} | shared
    entities = {} if right_entities is None else {"entities": right_entities}

    result = build(
        _draft([decision()], requirements),
        translation,
        discovered={
            "annual_debt_service": source(**family),
            "multilateral": source(spec_id=SPEC_OTHER, **family, **entities),
        },
    )

    assert _overlap_found(result) == ({code} if code is not None else set())


_SPEC_THIRD = "spec_" + "c" * 32


@pytest.mark.parametrize(
    ("third_unit", "code"),
    [
        pytest.param(_USD, None, id="three-sources-in-one-unit"),
        pytest.param(
            Unit(currency="EUR", prices="current"), Code.SUM_UNITS_DIFFER, id="mixed-units"
        ),
        pytest.param(None, Code.SUM_SIDES_OVERLAP, id="a-source-added-twice"),
    ],
)
def test_a_sum_of_a_sum_is_checked_through_to_every_source(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    third_unit: Unit | None,
    code: CompileIssueCode | None,
) -> None:
    # `sum_of(total, third)`, or with no third source `sum_of(total, debt)`,
    # which adds bilateral debt service into the total a second time.
    requirements, translation = _summed(requirement)
    requirements = [r for r in requirements if r.id != "growth"]
    operations = [op for op in translation.operations if op.id != "growth"]
    discovered = {
        "annual_debt_service": source(**_pinned("DebtServicePaid")),
        "multilateral": source(
            spec_id=SPEC_OTHER,
            **_pinned("MultilateralDebtService"),
        ),
    }
    right = RequirementSide(input_id="annual_debt_service")
    right_op = Side(input="debt")
    if code is not Code.SUM_SIDES_OVERLAP:
        requirements.append(
            requirement(id="private", measure="private debt service", unit=third_unit)
        )
        operations.append(_retrieve(id="private", requirement_id="private", spec_id=_SPEC_THIRD))
        discovered["private"] = source(
            spec_id=_SPEC_THIRD,
            **_pinned("PrivateDebtService"),
            unit_ref="usd" if third_unit == _USD else "eur",
        )
        right = RequirementSide(input_id="private")
        right_op = Side(input="private")
    requirements.append(
        SumOfRequirement(
            id="grand_total",
            decision_ids=["measure"],
            left=RequirementSide(input_id="total"),
            right=right,
        )
    )
    operations.append(
        SumOfOperation(
            id="grand_total", requirement_id="grand_total", left=Side(input="total"), right=right_op
        )
    )

    result = build(
        _draft([decision()], requirements),
        _translation(*operations, terminal=["grand_total"]),
        discovered=discovered,
    )

    sum_codes = {Code.SUM_SIDES_OVERLAP, Code.SUM_UNITS_DIFFER} & set(_codes(result))
    assert sum_codes == ({code} if code is not None else set())
    if code is None:
        assert result.ok, result.issues


_WHO_KENYA = ResolvedEntity(role="observationAbout", ref="country/KEN", label="Kenya")
_WHO_UGANDA = ResolvedEntity(role="observationAbout", ref="country/UGA", label="Uganda")


@pytest.mark.parametrize(
    "place", [_WHO_KENYA, _WHO_UGANDA], ids=["kenya-beside-kenya", "uganda-beside-kenya"]
)
def test_a_join_pairs_a_place_with_the_one_flow_party_the_other_side_keeps(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    place: ResolvedEntity,
) -> None:
    # A place series on `observationAbout` beside the debt Kenya pays on
    # `destination`: the join keys the one column each side keeps, matched
    # by value. Uganda beside Kenya would match no row, so it is
    # `keys_disjoint`, as two keyed division sides holding no entity in
    # common are.
    spending = requirement(
        id="spending", measure="domestic health spending", entities=[Entity(name=place.label)]
    )
    joined = JoinRequirement(
        id="joined", decision_ids=["measure"], left_id="spending", right_id="annual_debt_service"
    )
    plan = _draft([decision()], [spending, requirement(), joined])
    join_op = JoinOperation(id="joined", requirement_id="joined", left="health", right="debt")
    retrieve_spending = _retrieve(id="health", requirement_id="spending", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(retrieve_spending, _retrieve(), join_op, terminal=["joined"]),
        discovered={
            "spending": source(spec_id=SPEC_OTHER, entities=(place,)),
            "annual_debt_service": source(),
        },
    )

    if place is _WHO_UGANDA:
        (issue,) = result.issues
        assert issue.code is Code.KEYS_DISJOINT
        assert "['Uganda'] under 'observationAbout'" in issue.reason
        assert "['Kenya'] under 'destination'" in issue.reason
        return
    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert step.args == {
        "join_keys": ["observationAbout"],
        "right_keys": {"observationAbout": "destination"},
    }
    assert step.expected_role_keys == _frame_role_columns(["observationAbout"])


def test_a_join_pairs_a_place_with_a_group_holding_it(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # "Africa" names a set whose members, Kenya among them, the CRS source
    # binds on `destination`, so Kenya's place series shares Kenya with it.
    spending = requirement(
        id="spending", measure="domestic health spending", entities=[Entity(name="Kenya")]
    )
    aid = requirement(id="aid", measure="ODA", entities=[Entity(name="Africa", role="recipient")])
    joined = JoinRequirement(
        id="joined", decision_ids=["measure"], left_id="spending", right_id="aid"
    )
    plan = _draft([decision()], [spending, aid, joined])
    join_op = JoinOperation(id="joined", requirement_id="joined", left="health", right="oda")

    result = build(
        plan,
        _translation(
            _retrieve(id="health", requirement_id="spending", spec_id=SPEC_OTHER),
            _retrieve(id="oda", requirement_id="aid"),
            join_op,
            terminal=["joined"],
        ),
        discovered={
            "spending": source(spec_id=SPEC_OTHER, entities=(_WHO_KENYA,)),
            "aid": source(
                entities=_AFRICAN_RECIPIENTS,
                groups=(ResolvedGroup(role="destination", label="Africa", ref="africa"),),
            ),
        },
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[-1].args == {
        "join_keys": ["observationAbout"],
        "right_keys": {"observationAbout": "destination"},
    }


_DONORS = {
    "Germany": ResolvedEntity(role="origin", ref="country/DEU", label="Germany"),
    "France": ResolvedEntity(role="origin", ref="country/FRA", label="France"),
}


@pytest.mark.parametrize(
    ("donors", "refused"),
    [(["Germany", "France"], True), (["Germany"], False)],
    ids=["two-donors-beside-the-key", "one-donor-beside-the-key"],
)
def test_a_join_refuses_a_side_holding_several_entities_beside_its_keys(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    donors: list[str],
    refused: bool,
) -> None:
    # CRS aid to Kenya from the named donors against the debt Kenya pays,
    # joined on Kenya alone: two donors put two rows under each key.
    kenya = ResolvedEntity(role="destination", ref="country/KEN", label="Kenya")
    aid = requirement(
        id="aid",
        measure="bilateral ODA",
        entities=[
            Entity(name="Kenya", role="recipient"),
            *(Entity(name=d, role="donor") for d in donors),
        ],
    )
    joined = JoinRequirement(
        id="joined", decision_ids=["measure"], left_id="aid", right_id="annual_debt_service"
    )
    plan = _draft([decision()], [aid, requirement(), joined])
    join_op = JoinOperation(id="joined", requirement_id="joined", left="oda", right="debt")

    result = build(
        plan,
        _translation(
            _retrieve(id="oda", requirement_id="aid", spec_id=SPEC_OTHER),
            _retrieve(),
            join_op,
            terminal=["joined"],
        ),
        discovered={
            "aid": source(spec_id=SPEC_OTHER, entities=(kenya, *(_DONORS[d] for d in donors))),
            "annual_debt_service": source(),
        },
    )

    if not refused:
        assert result.ok, result.issues
        return
    (issue,) = result.issues
    assert issue.code is Code.INPUT_SHAPE_UNSUPPORTED
    assert "'oda' holds ['France', 'Germany'] under 'origin'" in issue.reason


def test_a_join_whose_columns_leave_no_pair_is_refused_by_the_shared_rule(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # The plan pairs Kenya's place with Uganda's place, but the flow source
    # resolves no Uganda, so the side keeps every column it carries: both
    # parties of the flow, against one place.
    spending = requirement(
        id="spending", measure="domestic health spending", entities=[Entity(name="Kenya")]
    )
    gdp = requirement(
        id="annual_gdp", measure="gross domestic product", entities=[Entity(name="Uganda")]
    )
    joined = JoinRequirement(
        id="joined", decision_ids=["measure"], left_id="spending", right_id="annual_gdp"
    )
    plan = _draft([decision()], [spending, gdp, joined])
    join_op = JoinOperation(id="joined", requirement_id="joined", left="health", right="gdp")

    result = build(
        plan,
        _translation(
            _retrieve(id="health", requirement_id="spending", spec_id=SPEC_OTHER),
            _retrieve(id="gdp", requirement_id="annual_gdp"),
            join_op,
            terminal=["joined"],
        ),
        discovered={
            "spending": source(spec_id=SPEC_OTHER, entities=(_WHO_KENYA,)),
            "annual_gdp": source(
                entities=(
                    ResolvedEntity(role="origin", ref="country/CHN", label="China"),
                    ResolvedEntity(role="destination", ref="country/KEN", label="Kenya"),
                )
            ),
        },
    )

    (issue,) = [issue for issue in result.issues if issue.operation_id == "joined"]
    assert issue.code is Code.INPUT_SHAPE_UNSUPPORTED
    assert (
        "one side keeps ['observationAbout'] while the other keeps ['destination', 'origin']"
        in (issue.reason)
    )


def test_a_place_word_across_names_one_join_key_in_the_plan_and_the_compile(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # "countries" covers WHO's `observationAbout` and, on the CRS side, the
    # one open flow axis, `destination`. The plan marks both a place; the
    # compiler keeps the flow axis's party unmarked under the same word. Both
    # name it the place, so the plan admitted is the plan compiled.
    countries = ["countries"]
    spending = requirement(
        id="spending", measure="domestic health spending", entities=[], across=countries
    )
    aid = requirement(
        id="aid",
        measure="bilateral ODA",
        entities=[Entity(name="Germany", role="donor")],
        across=countries,
    )
    joined = JoinRequirement(
        id="joined", decision_ids=["measure"], left_id="spending", right_id="aid"
    )
    plan = _draft([decision()], [spending, aid, joined])
    join_op = JoinOperation(id="joined", requirement_id="joined", left="health", right="oda")

    result = build(
        plan,
        _translation(
            _retrieve(id="health", requirement_id="spending", spec_id=SPEC_OTHER),
            _retrieve(id="oda", requirement_id="aid"),
            join_op,
            terminal=["joined"],
        ),
        discovered={
            "spending": source(
                spec_id=SPEC_OTHER,
                entities=(),
                open_entity_axes=(OpenEntityAxis(column="observationAbout", member_count=193),),
            ),
            "aid": source(
                entities=(ResolvedEntity(role="origin", ref="country/DEU", label="Germany"),),
                open_entity_axes=(OpenEntityAxis(column="destination", member_count=30),),
            ),
        },
    )

    assert Code.INPUT_SHAPE_UNSUPPORTED not in _codes(result), result.issues
    assert result.workflow is not None, result.issues
    assert result.workflow.steps[-1].args == {
        "join_keys": ["observationAbout"],
        "right_keys": {"observationAbout": "destination"},
    }


def test_join_keys_fall_back_to_every_role_column_when_the_requirement_resolves_none(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # Neither source resolves Uganda, which `source_unusable` already says;
    # the join is not also blamed for keys the requirement failed to narrow.
    uganda = [Entity(name="Uganda")]
    gdp = requirement(id="annual_gdp", measure="gross domestic product", entities=uganda)
    joined = JoinRequirement(
        id="joined", decision_ids=["measure"], left_id="annual_debt_service", right_id="annual_gdp"
    )
    plan = _draft([decision()], [requirement(entities=uganda), gdp, joined])
    join_op = JoinOperation(id="joined", requirement_id="joined", left="debt", right="gdp")
    retrieve_gdp = _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER)

    result = build(
        plan,
        _translation(_retrieve(), retrieve_gdp, join_op, terminal=["joined"]),
        discovered={"annual_debt_service": source(), "annual_gdp": source(spec_id=SPEC_OTHER)},
    )

    assert Code.SOURCE_UNUSABLE in _codes(result)
    assert not [issue for issue in result.issues if issue.operation_id == "joined"]


def test_filter_entity_names_must_be_an_entity_of_the_upstream_requirement(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
) -> None:
    # The plan refuses a filter naming what its requirement does not
    # (`harness.plan.model.plan.unknown_names`), and the compiler reads the same rule for
    # a filter operation that departs from its requirement.
    uganda, filter_op = _filter_over(
        "annual_debt_service",
        id="filtered",
        predicates=(EntityIn(names=("Uganda",)),),
        reads="debt",
    )
    assert "keeps ['Uganda']" in _plan_refusal([decision()], [requirement(), uganda])
    kenya = uganda.model_copy(update={"predicates": (EntityIn(names=("Kenya",)),)})
    plan = _draft([decision()], [requirement(), kenya])

    result = build(plan, _translation(_retrieve(), filter_op, terminal=["filtered"]))

    assert Code.UNKNOWN_ENTITY in _codes(result)


def test_filter_entity_names_must_resolve_on_the_source(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    filter_req, filter_op = _filter_over(
        "annual_debt_service", id="filtered", predicates=(EntityIn(names=("Kenya",)),), reads="debt"
    )
    plan = _draft([decision()], [requirement(), filter_req])

    result = build(
        plan,
        _translation(_retrieve(), filter_op, terminal=["filtered"]),
        discovered={"annual_debt_service": source(entities=())},
    )

    assert Code.ENTITY_UNRESOLVED in _codes(result)


# --- Tools -----------------------------------------------------------------------------


def test_a_tool_whose_live_schema_drifted_from_its_row_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
) -> None:
    # The production table is pinned to the real servers, so against the
    # fixture surface every workflow tool has drifted: the gate holds.
    plan = _draft([decision()], list(requirements))

    result = build(plan, _translation(_retrieve(), _aggregate()), table=CAPABILITIES)

    assert _codes(result) == [Code.CAPABILITY_SCHEMA_DRIFT, Code.CAPABILITY_SCHEMA_DRIFT]
    assert result.issues[0].tool is not None
    assert "re-pinning" in result.issues[0].reason


def test_a_tool_the_surface_does_not_serve_is_reported(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
    schemas: dict[str, ToolSchema],
) -> None:
    plan = _draft([decision()], list(requirements))

    result = build(
        plan,
        _translation(_retrieve(), _aggregate()),
        surface={"get_data": schemas["get_data"]},
    )

    assert _codes(result) == [Code.UNKNOWN_TOOL]
    assert result.issues[0].operation_id == "totals"


def test_a_tool_whose_schema_cannot_be_hashed_is_one_issue(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
    schemas: dict[str, ToolSchema],
    capabilities: tuple[ToolCapability, ...],
) -> None:
    # `aggregate`'s live schema now embeds an integer RFC 8785 cannot encode.
    # The compiler reports one `BAD_TOOL_SCHEMA` issue for that tool and
    # leaves the retrieval, on an unrelated tool, alone -- it does not abort
    # the whole compile the way an unhandled `UnhashableSchemaError` would.
    unhashable = schemas["aggregate"].model_copy(
        update={"parameters": {**schemas["aggregate"].parameters, "maximum": 2**53}}
    )
    surface = {**schemas, "aggregate": unhashable}
    plan = _draft([decision()], list(requirements))

    result = build(
        plan, _translation(_retrieve(), _aggregate()), surface=surface, table=capabilities
    )

    assert _codes(result) == [Code.BAD_TOOL_SCHEMA]
    assert result.issues[0].tool is not None
    assert result.issues[0].tool.name == "aggregate"
    assert "cannot be hashed" in result.issues[0].reason


def test_arguments_the_compiler_wrote_are_still_checked_against_the_live_schema(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
    schemas: dict[str, ToolSchema],
    capabilities: tuple[ToolCapability, ...],
) -> None:
    # A surface whose `aggregate` no longer takes `group_by`, with the row
    # re-pinned to it: the compiler's own output fails the tool's schema and
    # says so, rather than shipping a call the tool would refuse.
    narrowed = schemas["aggregate"].model_copy(
        update={
            "parameters": {
                **schemas["aggregate"].parameters,
                "properties": {
                    k: v
                    for k, v in schemas["aggregate"].parameters["properties"].items()
                    if k != "group_by"  # type: ignore[union-attr]
                },
            }
        }
    )
    surface = {**schemas, "aggregate": narrowed}
    table = tuple(
        c.model_copy(update={"input_schema_hash": narrowed.input_schema_hash})
        if c.tool.name == "aggregate"
        else c
        for c in capabilities
    )
    plan = _draft([decision()], list(requirements))

    result = build(plan, _translation(_retrieve(), _aggregate()), surface=surface, table=table)

    assert _codes(result) == [Code.BAD_ARGS]
    assert "'group_by' was unexpected" in result.issues[0].reason


def test_a_filter_writing_one_predicate_twice_is_refused_as_analysis_mcp_refuses_it(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # France named under its role and under none are two predicates to the
    # plan, and one `category_match` once resolved, which analysis-mcp's
    # filter refuses as a predicate stated twice (`op_spec_invalid`).
    predicates = (EntityIn(names=("France",), role="creditor"), EntityIn(names=("France",)))
    filter_req, filter_op = _filter_over(
        "annual_debt_service", id="france", predicates=predicates, reads="debt"
    )
    plan = _draft([decision()], [_two_role_requirement(), filter_req])

    result = build(
        plan,
        _translation(_retrieve(), filter_op, terminal=["france"]),
        discovered={"annual_debt_service": _two_role_creditor_source(source)},
    )

    assert _codes(result) == [Code.BAD_ARGS]
    assert result.issues[0].operation_id == "france"


def test_capability_unpinned_when_a_live_schema_declares_an_output_schema(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
    schemas: dict[str, ToolSchema],
    capabilities: tuple[ToolCapability, ...],
) -> None:
    # The fixture surface's `aggregate` now declares an output schema; the
    # capability row still pins none, which is `capability_unpinned`, not
    # silently trusted.
    declaring = schemas["aggregate"].model_copy(
        update={"output_schema": {"type": "object", "properties": {"frame_ref": {}}}}
    )
    surface = {**schemas, "aggregate": declaring}
    plan = _draft([decision()], list(requirements))

    result = build(
        plan, _translation(_retrieve(), _aggregate()), surface=surface, table=capabilities
    )

    assert Code.CAPABILITY_UNPINNED in _codes(result)


def test_output_schema_hash_is_recorded_on_a_step(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirements: tuple[EvidenceRequirement, ...],
    schemas: dict[str, ToolSchema],
    capabilities: tuple[ToolCapability, ...],
) -> None:
    output_schema = {"type": "object", "properties": {"frame_ref": {}}}
    declaring = schemas["aggregate"].model_copy(update={"output_schema": output_schema})
    surface = {**schemas, "aggregate": declaring}
    table = tuple(
        c.model_copy(update={"output_schema_hash": declaring.output_schema_hash})
        if c.tool.name == "aggregate"
        else c
        for c in capabilities
    )
    plan = _draft([decision()], list(requirements))

    result = build(plan, _translation(_retrieve(), _aggregate()), surface=surface, table=table)

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[1].output_schema_hash == declaring.output_schema_hash
    assert result.workflow.steps[0].output_schema_hash is None


def test_every_issue_is_reported_in_one_pass(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
) -> None:
    gdp = requirement(id="annual_gdp", measure="GDP")
    gdp_totals = derived_requirement(id="gdp_totals", input_id="annual_gdp")
    plan = _draft([decision()], [requirement(), derived_requirement(), gdp, gdp_totals])

    result = build(plan, _translation(_retrieve(spec_id=None), _aggregate(input="ghost")))

    # Five distinct findings from one call: the GDP requirements are not
    # carried out, the aggregate reads nothing (both directly, and as a
    # disagreement with the requirement it names, since "ghost" is not the
    # operation that carries out "annual_debt_service"), the retrieval feeds
    # nothing, and it names no source.
    assert set(_codes(result)) == {
        Code.REQUIREMENT_UNSATISFIED,
        Code.DANGLING_INPUT,
        Code.OPERATION_UNREACHABLE,
        Code.SOURCE_UNSELECTED,
        Code.OPERATION_MISMATCH,
    }


# --- Frozen predictions: `expected_role_keys` ----------------------------------------------


def _frame_role_columns(role_keys: Sequence[str]) -> tuple[str, ...]:
    """The role columns `Frame.build(role_keys=role_keys, rows=())` would carry, in its own order.

    The same technique `data_mcp.frames.parse.observed_shape` uses on a
    real frame, over an empty one built for its columns alone. `expected_role_keys`
    is checked against it, as a hand-written literal could drift from
    `grammar.normalize_role_keys`' own rules.
    """
    frame = Frame.build(role_keys=role_keys, rows=())
    return frame.columns[1 : frame.columns.index(TIME_PERIOD_COLUMN)]


def test_expected_role_keys_are_frozen_onto_every_step(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
) -> None:
    plan = _draft(
        [decision()],
        [requirement(), derived_requirement(group_by=(GroupBy.ENTITY, GroupBy.PERIOD))],
    )

    result = build(
        plan,
        _translation(_retrieve(), _aggregate(group_by=(GroupBy.ENTITY, GroupBy.PERIOD))),
        discovered={"annual_debt_service": _two_role_source(source)},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    retrieve, totals = result.workflow.steps
    assert retrieve.expected_role_keys == _frame_role_columns(["recipient"])
    assert totals.expected_role_keys == _frame_role_columns(["recipient"])


def test_rank_donors_by_their_share_of_oda_to_health_compiles_end_to_end(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # A keyed share_of feeds a rank. The two sides' literal columns differ
    # ("donor" against "provider"), but the phrase both requirements state
    # ("donor") is what pairs them. This guards against a positional-pairing
    # bug at the compiler's own column-resolution level.
    (health, total, share_req), (health_op, total_op, share_op) = _health_share_of_total(
        DenominatorScope.PER_AXIS
    )
    rank_req, ranked_op = _rank_over(
        "share", reads="share", axis="donor", window_start=2020, window_end=2024
    )
    population = decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))
    plan = _draft([decision(), population], [health, total, share_req, rank_req])

    health_source = source(
        entities=(ResolvedEntity(role="donor", ref="country/KEN", label="Kenya"),)
    )
    total_source = source(
        spec_id=SPEC_OTHER,
        entities=(ResolvedEntity(role="provider", ref="country/KEN", label="Kenya"),),
    )

    result = build(
        plan,
        _translation(health_op, total_op, share_op, ranked_op, terminal=["ranked"]),
        discovered={"req_health": health_source, "req_total": total_source},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert len(result.workflow.steps) == 4
    health_step, total_step, share_step, rank_step = result.workflow.steps
    assert share_step.tool.name == "share_of"
    assert share_step.args == {"numerator_by": ["donor"], "denominator_by": {"donor": "provider"}}
    assert share_step.expected_role_keys == _frame_role_columns(["donor"])
    assert rank_step.tool.name == "rank"
    assert rank_step.args == {
        "rank_by": ["donor"],
        "ascending": False,
        "aggregation": "mean",
        "window_start": "2020",
        "window_end": "2024",
    }
    assert rank_step.expected_role_keys == _frame_role_columns(["donor"])
    assert health_step.expected_role_keys == _frame_role_columns(["donor"])
    assert total_step.expected_role_keys == _frame_role_columns(["provider"])


def test_how_has_kenyas_rank_changed_compiles_with_the_filter_between_rank_and_growth(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # `retrieve -> rank(per_period) -> filter(EntityIn=[Kenya]) -> growth(absolute)`:
    # the motivating per-period-rank chain. Without the filter, `rejects`
    # refuses the growth over an un-narrowed `ORDINAL` input; this is the
    # translation that names the fix.
    aid = DatasetRequirement(
        id="annual_debt_service",
        decision_ids=["measure"],
        measure="aid received",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2010, end=2024),
    )
    filter_req, filter_op = _filter_over(
        "ranked",
        id="kenya_only",
        predicates=(EntityIn(names=("Kenya",), role="recipient"),),
        reads="ranked",
    )
    growth_req = GrowthRequirement(
        id="growth_of_rank",
        decision_ids=["measure"],
        input_id="kenya_only",
        window_start=2010,
        window_end=2024,
        change=GrowthChange.ABSOLUTE,
    )
    rank_req = RankRequirement(
        id="ranked",
        decision_ids=["measure", "population"],
        input_id="annual_debt_service",
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
        axis="recipient",
        per_period=True,
        window_start=2010,
        window_end=2024,
    )
    population = decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))
    plan = _draft([decision(), population], [aid, rank_req, filter_req, growth_req])

    ranked_op = RankOperation(
        id="ranked",
        requirement_id="ranked",
        input="debt",
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
        axis="recipient",
        per_period=True,
        window_start=2010,
        window_end=2024,
    )
    growth_op = GrowthOperation(
        id="growth_of_rank",
        requirement_id="growth_of_rank",
        input="kenya_only",
        window_start=2010,
        window_end=2024,
        change=GrowthChange.ABSOLUTE,
    )

    result = build(
        plan,
        _translation(_retrieve(), ranked_op, filter_op, growth_op, terminal=["growth_of_rank"]),
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    steps_by_id = {step.id: step for step in result.workflow.steps}
    assert steps_by_id["ranked"].args["per_period"] is True
    assert steps_by_id["growth_of_rank"].args["change"] == "absolute"


def test_a_relative_growth_compared_with_a_change_in_rank_is_refused_before_running(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # Kenya's exports grow 2010 to 2024 as a fraction in RelativeChange, and its
    # rank as an aid recipient moves by a count of places with no unit. analysis-mcp refuses the pair
    # (`cross_frame_unit_unbound`), so the compiler does too, and names no
    # requirement, since no source states a value in RelativeChange.
    kenya = (EntityIn(names=("Kenya",), role="recipient"),)
    window = {"window_start": 2010, "window_end": 2024}
    rank_fields: dict[str, Any] = {
        "direction": RankDirection.HIGHEST_FIRST,
        "among": RankAmong.POPULATION,
        "axis": "recipient",
        "per_period": True,
        **window,
    }
    aid = DatasetRequirement(
        id="annual_debt_service",
        decision_ids=["measure"],
        measure="aid received",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2010, end=2024),
    )
    exports = DatasetRequirement(
        id="exports",
        decision_ids=["measure"],
        measure="exports of goods and services",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2010, end=2024),
    )
    requirements = [
        aid,
        exports,
        RankRequirement(
            id="ranked",
            decision_ids=["measure", "population"],
            input_id="annual_debt_service",
            **rank_fields,
        ),
        FilterRequirement(
            id="kenya_only", decision_ids=["measure"], input_id="ranked", predicates=kenya
        ),
        GrowthRequirement(
            id="moved",
            decision_ids=["measure"],
            input_id="kenya_only",
            change=GrowthChange.ABSOLUTE,
            **window,
        ),
        GrowthRequirement(
            id="grown",
            decision_ids=["measure"],
            input_id="exports",
            change=GrowthChange.RELATIVE,
            **window,
        ),
        ComparisonRequirement(
            id="against",
            decision_ids=["measure"],
            minuend=RequirementSide(input_id="grown"),
            subtrahend=RequirementSide(input_id="moved"),
        ),
    ]
    population = decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))
    operations = [
        _retrieve(),
        _retrieve(id="sold", requirement_id="exports", spec_id=SPEC_OTHER),
        RankOperation(id="ranked", requirement_id="ranked", input="debt", **rank_fields),
        FilterOperation(
            id="kenya_only", requirement_id="kenya_only", input="ranked", predicates=kenya
        ),
        GrowthOperation(
            id="moved",
            requirement_id="moved",
            input="kenya_only",
            change=GrowthChange.ABSOLUTE,
            **window,
        ),
        GrowthOperation(
            id="grown",
            requirement_id="grown",
            input="sold",
            change=GrowthChange.RELATIVE,
            **window,
        ),
        CompareOperation(
            id="against",
            requirement_id="against",
            left=Side(input="moved"),
            right=Side(input="grown"),
        ),
    ]

    result = build(
        _draft([decision(), population], requirements),
        _translation(*operations, terminal=["against"]),
        discovered={"annual_debt_service": source(), "exports": source(spec_id=SPEC_OTHER)},
    )

    assert [(i.code, i.operation_id, i.requirement_id) for i in result.issues] == [
        (Code.FRAME_UNIT_UNBOUND, "against", None)
    ]


# --- A population left open: `across` over the source's open axis ----------------------


def _population_decision(decision: DecisionFactory) -> Decision:
    return decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))


def _every_country(**overrides: Any) -> DatasetRequirement:
    """Health spending per person in every country, the population `search` left open."""
    fields: dict[str, Any] = {
        "id": "health",
        "decision_ids": ["measure"],
        "measure": "health spending per person",
        "across": ["country"],
        "period": Period(start=2015, end=2024),
    }
    return DatasetRequirement(**(fields | overrides))


def _rank_over(
    input_id: str,
    *,
    axis: str | None = None,
    reads: str = "fetch",
    op_id: str = "ranked",
    decision_ids: Sequence[str] = ("measure", "population"),
    **fields: Any,
) -> tuple[RankRequirement, RankOperation]:
    """A rank over `input_id`, as requirement `ranked` and the operation carrying it out.

    `reads` is the operation producing `input_id`'s frame. `fields` override the
    population, highest-first, mean rank both sides state.
    """
    fields = {
        "direction": RankDirection.HIGHEST_FIRST,
        "among": RankAmong.POPULATION,
        "axis": axis,
        "reduction": Reduction.MEAN,
        **fields,
    }
    return (
        RankRequirement(id="ranked", decision_ids=list(decision_ids), input_id=input_id, **fields),
        RankOperation(id=op_id, requirement_id="ranked", input=reads, **fields),
    )


def _filter_over(
    input_id: str,
    *,
    id: str,
    predicates: tuple[Predicate, ...],
    reads: str = "fetch",
    decision_ids: Sequence[str] = ("measure",),
) -> tuple[FilterRequirement, FilterOperation]:
    """A filter `id` over `input_id`, as a requirement and the operation reading `reads`."""
    return (
        FilterRequirement(
            id=id, decision_ids=list(decision_ids), input_id=input_id, predicates=predicates
        ),
        FilterOperation(id=id, requirement_id=id, input=reads, predicates=predicates),
    )


def _countries_of(
    input_id: str,
    *,
    reads: str = "fetch",
    filter_id: str = "countries",
    role: str | None = None,
    strict: bool = False,
) -> tuple[FilterRequirement, FilterOperation]:
    """A filter keeping the countries of `input_id`, a requirement that names no place."""
    predicates = (PlaceLevel(level=PlaceType.COUNTRY, role=role, strict=strict),)
    return (
        FilterRequirement(
            id=filter_id, decision_ids=["measure"], input_id=input_id, predicates=predicates
        ),
        FilterOperation(id=filter_id, requirement_id=filter_id, input=reads, predicates=predicates),
    )


def test_top_countries_by_health_spending_ranks_by_the_open_place_axis(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    place_scope_block: dict[str, Any],
) -> None:
    # "Top 10 countries by health spending per person": no country named,
    # and dev `search`'s own block leaves its 193 countries open on
    # `observationAbout`. `search` states the mint serves one StatVar, so
    # the retrieval states no reading. The place axis holds every level of
    # place, so a filter keeps the countries first: its retrieval asks for
    # place types, and the filter reads them.
    open_place = converted_source(place_scope_block)
    countries_req, countries = _countries_of("health")
    rank_req, ranked = _rank_over("countries", axis="country", reads="countries")
    plan = _draft(
        [decision(), _population_decision(decision)],
        [_every_country(), countries_req, rank_req],
    )
    fetch = RetrieveOperation(id="fetch", requirement_id="health", spec_id=open_place.spec_id)

    result = build(
        plan,
        _translation(fetch, countries, ranked, terminal=["ranked"]),
        discovered={"health": open_place},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    retrieve, keep, rank = result.workflow.steps
    assert open_place.served_count == 1
    assert retrieve.args == {"spec_id": open_place.spec_id, "place_types": True}
    assert retrieve.expected_role_keys == _frame_role_columns(["observationAbout"])
    assert keep.args == {
        "predicates": [
            {"kind": "place_level", "column": "observationAbout_type", "level": "Country"}
        ]
    }
    assert rank.args == {"rank_by": ["observationAbout"], "ascending": False, "aggregation": "mean"}
    assert rank.expected_role_keys == _frame_role_columns(["observationAbout"])


def test_a_rank_over_the_open_place_axis_without_a_level_filter_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    place_scope_block: dict[str, Any],
) -> None:
    # The plan cannot know which axis "country" covers, so compile, which
    # does, refuses a rank over every level of place.
    open_place = converted_source(place_scope_block)
    rank_req, ranked = _rank_over("health", axis="country")
    plan = _draft([decision(), _population_decision(decision)], [_every_country(), rank_req])
    fetch = RetrieveOperation(id="fetch", requirement_id="health", spec_id=open_place.spec_id)

    result = build(
        plan,
        _translation(fetch, ranked, terminal=["ranked"]),
        discovered={"health": open_place},
    )

    assert _codes(result) == [Code.INPUT_SHAPE_UNSUPPORTED]
    assert "holds every place with data at every level" in result.issues[0].reason


# IDS leaves its debtors open on `destination` and no `observationAbout`
# (dev, the total series and its by-creditor twin alike).
_IDS_DEBTORS = OpenEntityAxis(column="destination", member_count=134)


def _ids_debt_total(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    *,
    level_filter: bool,
    windowed: bool = False,
) -> CompileResult:
    """A total over every IDS debtor, `across=('country',)`, with or without a level filter.

    `windowed` retrieves the copy `harness.agents.planner.submit.chain._window_pins` pins in
    place of a search over 2024 alone: its identity over the requirement's
    own years.
    """
    identity: dict[str, Any] = {
        "stat_var": "DebtServicePaid",
        "requested_window": {"kind": "range", "start_year": 2024, "end_year": 2024},
    }
    spec_id, identity = (
        windowed_identity(identity, {"kind": "range", "start_year": 2015, "end_year": 2024})
        if windowed
        else (SPEC_KENYA, identity)
    )
    ids = source(spec_id=spec_id, identity=identity, entities=(), open_entity_axes=(_IDS_DEBTORS,))
    countries_req, countries = _countries_of("health", role="country", strict=True)
    reads = "countries" if level_filter else "fetch"
    total_req = AggregateRequirement(
        id="totals",
        decision_ids=["measure"],
        input_id=reads if level_filter else "health",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    total = AggregateOperation(
        id="totals",
        requirement_id="totals",
        input=reads,
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    requirements = [_every_country(), *([countries_req] if level_filter else []), total_req]
    operations = [
        RetrieveOperation(id="fetch", requirement_id="health", spec_id=ids.spec_id),
        *([countries] if level_filter else []),
        total,
    ]
    return build(
        _draft([decision()], requirements),
        _translation(*operations, terminal=["totals"]),
        discovered={"health": ids},
    )


def test_a_total_over_ids_debtors_by_country_needs_no_level_filter(
    build: Callable[..., CompileResult], decision: DecisionFactory, source: SourceFactory
) -> None:
    # "country" covers the debtors' flow axis, which keeps its role: it holds
    # parties, and the dataset's versions hold them without the World Bank group totals.
    result = _ids_debt_total(build, decision, source, level_filter=False)

    assert result.ok, result.issues
    assert result.workflow is not None
    retrieve, total = result.workflow.steps
    assert "place_types" not in retrieve.args
    assert total.args["group_by"] == ["time_period"]


@pytest.mark.parametrize("windowed", [False, True], ids=["as-searched", "windowed-pin"])
def test_a_level_filter_over_ids_debtors_reads_the_debtors_type_column(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    windowed: bool,
) -> None:
    result = _ids_debt_total(build, decision, source, level_filter=True, windowed=windowed)

    assert result.ok, result.issues
    assert result.workflow is not None
    retrieve, countries, _ = result.workflow.steps
    assert (retrieve.args["spec_id"] == SPEC_KENYA) is not windowed
    assert retrieve.args["place_types"] is True
    assert countries.args == {
        "predicates": [
            {
                "kind": "place_level",
                "column": "destination_type",
                "level": "Country",
                "strict": True,
            }
        ]
    }


def test_a_rank_requirement_for_country_filtered_debtors_refuses_a_raw_input(
    build: Callable[..., CompileResult], decision: DecisionFactory, source: SourceFactory
) -> None:
    ids = source(entities=(), open_entity_axes=(_IDS_DEBTORS,))
    countries_req, countries = _countries_of("health", role="country", strict=True)
    rank_req, raw_rank = _rank_over("countries", axis="country", reads="fetch")
    plan = _draft(
        [decision(), _population_decision(decision)],
        [_every_country(), countries_req, rank_req],
    )
    fetch = RetrieveOperation(id="fetch", requirement_id="health", spec_id=ids.spec_id)

    result = build(
        plan,
        _translation(fetch, countries, raw_rank, terminal=["ranked"]),
        discovered={"health": ids},
    )

    assert Code.OPERATION_MISMATCH in _codes(result)
    assert result.workflow is None


def test_a_series_of_every_place_asks_for_no_place_types_and_no_party_totals(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    place_scope_block: dict[str, Any],
) -> None:
    # No place-level filter reads the retrieval, so its frame carries no type
    # column, and a place source holds no flow party whose totals to leave out.
    open_place = converted_source(place_scope_block)
    plan = _draft([decision()], [_every_country()], answer_mode=AnswerMode.SERIES)
    fetch = RetrieveOperation(id="fetch", requirement_id="health", spec_id=open_place.spec_id)

    result = build(plan, _translation(fetch, terminal=["fetch"]), discovered={"health": open_place})

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[0].args == {"spec_id": open_place.spec_id}


def _kenya_from_every_donor(party: str = "donor") -> DatasetRequirement:
    """Education aid to Kenya from every member of `party`, 2015 to 2023."""
    return DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="education aid",
        entities=[Entity(name="Kenya", role="recipient")],
        across=(party,),
        period=Period(start=2015, end=2023),
    )


# The constraint properties the recorded education-aid family varies along,
# each a slot the recorded block states summable.
_DONOR_FAMILY_AXES = ("crsCooperationModality", "crsPurpose", "crsTypeOfFinance")


def _donor_family_stating_no_summable(role_open_block: dict[str, Any]) -> SelectedSource:
    """The recorded education-aid dataset described with no axis its family varies along
    stated summable, so none may be summed. Nothing else changes."""
    block = copy.deepcopy(role_open_block)
    for slot in block["resolved"]["slots"]:
        slot.pop("summable", None)
    return converted_source(block)


def _rank_donors(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SelectedSource,
    party: str = "donor",
    *,
    stat_vars: StatVarReading | None = None,
) -> CompileResult:
    rank_req, ranked = _rank_over("aid", axis=party)
    aid = _kenya_from_every_donor(party)
    decisions = [decision(), _population_decision(decision)]
    if stat_vars is not None:
        decisions.append(decision(slot="reading", fixes=DecisionFixes(stat_vars=stat_vars)))
        aid = aid.model_copy(
            update={"stat_vars": stat_vars, "decision_ids": ("measure", "reading")}
        )
    plan = _draft(decisions, [aid, rank_req])
    return build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=source.spec_id),
            ranked,
            terminal=["ranked"],
        ),
        discovered={"aid": source},
    )


@pytest.mark.parametrize("party", ["donor", "donors", "Donors"])
def test_top_donors_to_kenya_ranks_by_the_open_origin_axis(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    role_open_block: dict[str, Any],
    party: str,
) -> None:
    # "Top donors for education aid to Kenya": dev `search`'s own block
    # binds Kenya under `destination` and leaves its 55 donors open on
    # `origin`. Its family of StatVars is summable over every axis it varies
    # along, so the retrieval asks for the sum, which keeps both role
    # columns, and the rank reads one measure per donor. The rank keeps the
    # donors and reduces Kenya and the years away. A plural party places as
    # its singular does.
    kenya_from_every_donor = converted_source(role_open_block)

    result = _rank_donors(build, decision, kenya_from_every_donor, party)

    assert result.ok, result.issues
    assert result.workflow is not None
    retrieve, rank = result.workflow.steps
    assert retrieve.args == {
        "spec_id": imported(role_open_block)[0],
        "stat_vars": "sum",
    }
    assert result.workflow.sources[0].stat_var_reading_set_by is ReadingSetBy.RULE
    assert retrieve.expected_role_keys == _frame_role_columns(["destination", "origin"])
    assert rank.args == {"rank_by": ["origin"], "ascending": False, "aggregation": "mean"}
    assert rank.expected_role_keys == _frame_role_columns(["origin"])
    assert "entity_role_unverified" not in [w.code.value for w in result.warnings]


def _nigeria_ppg_service_to_every_creditor(role_open_block: dict[str, Any]) -> dict[str, Any]:
    """The block `search` answers Nigeria's PPG debt service in 2024 with, every creditor open.

    Asked for an open creditor, it elects the by-creditor twin of the IDS
    total, binds Nigeria on `destination`, and counts 17 creditors on
    `origin`. Built on the recorded education-aid block, its family replaced
    by the one StatVar.
    """
    block = copy.deepcopy(role_open_block)
    identity = block["definition"]["identity"]
    identity["shape"]["population_type"] = "ServicingPayment"
    identity["slots"] = []
    identity["entities"] = {"destination": ["country/NGA"]}
    identity["open_roles"] = ["origin"]
    identity["requested_window"] = {"kind": "range", "start_year": 2024, "end_year": 2024}
    resolved = block["resolved"]
    resolved["shape"].pop("member_digest")
    resolved["shape"]["member_count"] = 1
    resolved["shape"]["slot_keys"] = []
    resolved["slots"] = []
    resolved["inapplicable_slots"] = []
    resolved["stat_vars"] = {
        "member_count": 1,
        "member_count_exact": True,
        "served_count": 1,
        "data_date_range": {"start": "1970", "end": "2024"},
    }
    resolved["entities"] = [
        {"ref": "country/NGA", "label": "Nigeria", "entity_type": "Country", "role": "destination"}
    ]
    resolved["open_axis_facts"] = []
    resolved["role_axis_facts"] = [
        {"role": "origin", "member_count": 17, "members_available": True}
    ]
    return block


def test_top_creditors_nigeria_pays_rank_over_the_open_creditor_axis(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    role_open_block: dict[str, Any],
) -> None:
    # "Who does Nigeria pay the most in debt service for PPG debt in 2024
    # (top 5)" is answered by the by-creditor source search elects for an open
    # creditor, which ranks Nigeria's 17 creditors and keeps five.
    source = converted_source(_nigeria_ppg_service_to_every_creditor(role_open_block))
    debt = DatasetRequirement(
        id="debt",
        decision_ids=["measure"],
        measure="debt service on PPG external debt",
        entities=[Entity(name="Nigeria", role="debtor")],
        across=("creditor",),
        period=Period(start=2024, end=2024),
    )
    fields: dict[str, Any] = {
        "id": "ranked",
        "direction": RankDirection.HIGHEST_FIRST,
        "among": RankAmong.POPULATION,
        "axis": "creditor",
        "reduction": Reduction.SUM,
        "limit": 5,
    }
    plan = _draft(
        [decision(), _population_decision(decision)],
        [debt, RankRequirement(decision_ids=["measure", "population"], input_id="debt", **fields)],
    )
    fetch = RetrieveOperation(id="fetch", requirement_id="debt", spec_id=source.spec_id)
    ranked = RankOperation(requirement_id="ranked", input="fetch", **fields)

    result = build(
        plan, _translation(fetch, ranked, terminal=["ranked"]), discovered={"debt": source}
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    retrieve, rank = result.workflow.steps
    assert retrieve.expected_role_keys == _frame_role_columns(["destination", "origin"])
    assert rank.args == {
        "rank_by": ["origin"],
        "ascending": False,
        "aggregation": "sum",
        "limit": 5,
    }


@pytest.mark.parametrize("party", ["bilateral donor", "DAC donor", "multilateral donor"])
def test_top_donors_of_one_type_are_refused_over_the_open_origin_axis(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    role_open_block: dict[str, Any],
    party: str,
) -> None:
    # "Top bilateral donors of education aid to Kenya": the recorded block's
    # open `origin` holds all 55 donors, multilateral agencies among them,
    # so a rank over it would rank every donor under the narrower name.
    result = _rank_donors(build, decision, converted_source(role_open_block), party)

    assert _codes(result) == [Code.SOURCE_UNUSABLE]
    assert f"{party!r} is not a party a source's open axis holds" in result.issues[0].reason
    assert "needs its members named in `entities`" in result.issues[0].reason
    assert result.workflow is None


@pytest.mark.parametrize(
    ("party", "word"),
    [("donor countries", "donor"), ("Donor countries", "donor"), ("source country", "source")],
)
def test_top_donor_countries_are_refused_over_the_open_origin_axis(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    role_open_block: dict[str, Any],
    party: str,
    word: str,
) -> None:
    # "Top donor countries for education aid to Kenya": the place noun
    # narrows the donors to countries, and the recorded block's open `origin`
    # holds all 55 donors, agencies among them. The refusal names the word
    # that covers them all.
    result = _rank_donors(build, decision, converted_source(role_open_block), party)

    assert _codes(result) == [Code.SOURCE_UNUSABLE]
    (issue,) = result.issues
    assert f"{party!r} narrows a party to its countries" in issue.reason
    assert f"holds every {word}, agencies included" in issue.reason
    assert f"state `across` as '{word}s'" in issue.reason
    assert (
        "direct `{kind:place_level, role:<party>, level:Country, strict:true}` filter bound to "
        "that role and redirect the calculation through that filter" in issue.reason
    )
    assert result.workflow is None


@pytest.mark.parametrize(
    "population", ["African country", "G7 country", "low-income country", "sector", "year"]
)
def test_a_narrower_or_other_population_is_refused_over_the_open_place_axis(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    place_scope_block: dict[str, Any],
    population: str,
) -> None:
    # "Top 5 African countries by health spending per person": the recorded
    # block's open `observationAbout` holds all 193 countries, so the rank
    # would answer with the world's top 5.
    open_place = converted_source(place_scope_block)
    rank_req, ranked = _rank_over("health", axis=population)
    plan = _draft(
        [decision(), _population_decision(decision)],
        [_every_country(across=(population,)), rank_req],
    )

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="health", spec_id=open_place.spec_id),
            ranked,
            terminal=["ranked"],
        ),
        discovered={"health": open_place},
    )

    assert _codes(result) == [Code.SOURCE_UNUSABLE]
    assert f"{population!r} is not a party a source's open axis holds" in result.issues[0].reason
    assert result.workflow is None


def test_a_rank_over_a_donor_family_read_separately_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    role_open_block: dict[str, Any],
) -> None:
    # The recorded block lists two of the 89 StatVars Search confirmed for its
    # family. Served with no `summable` on its slots, no axis may be summed,
    # so the rule reads them separately and the frame carries one measure per
    # StatVar, counted from the confirmed members rather than the listing. A
    # rank over the open `origin` axis reads one.
    assert role_open_block["resolved"]["stat_vars"]["member_count"] == 89
    result = _rank_donors(build, decision, _donor_family_stating_no_summable(role_open_block))

    (issue,) = result.issues
    assert issue.code is Code.INPUT_SHAPE_UNSUPPORTED
    assert issue.operation_id == "ranked"
    assert "rank reads a single measure; got 89" in issue.reason
    assert "cannot be summed over " + ", ".join(_DONOR_FAMILY_AXES) in issue.reason
    assert result.workflow is None


def test_a_rank_over_a_donor_family_the_plan_reads_summed_asks_for_the_sum(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    role_open_block: dict[str, Any],
) -> None:
    # The plan states `stat_vars='sum'` over the same recorded block, so the
    # retrieval asks apis for the sum and the rank reads one measure over
    # the open `origin` axis.
    result = _rank_donors(
        build,
        decision,
        converted_source(role_open_block),
        stat_vars=StatVarReading.SUM,
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    retrieve, rank = result.workflow.steps
    assert retrieve.args == {
        "spec_id": imported(role_open_block)[0],
        "stat_vars": "sum",
    }
    assert result.workflow.sources[0].stat_var_reading_set_by is ReadingSetBy.PLAN
    assert rank.args == {"rank_by": ["origin"], "ascending": False, "aggregation": "mean"}
    assert rank.expected_role_keys == _frame_role_columns(["origin"])


@pytest.mark.parametrize("reader", ["nothing", "filter", "growth", "join", "aggregate-by-party"])
def test_a_flow_retrieval_asks_get_data_for_no_party_totals_cut_whatever_reads_it(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    reader: str,
) -> None:
    # The dataset's definition states whether its versions hold the group totals of
    # its open sides (`party_totals`), and admission moves a pin that keeps them where
    # a step collapses it, so the retrieval writes its spec_id alone for every verb.
    debt = requirement()
    discovered = {"annual_debt_service": source()}
    operations: list[Operation] = [_retrieve()]
    requirements: list[EvidenceRequirement] = [debt]
    answer_mode = AnswerMode.COMPUTED
    match reader:
        case "nothing":
            answer_mode, terminal = AnswerMode.SERIES, "debt"
        case "filter":
            predicates = (ValueThreshold(op="gt", value=0),)
            requirements.append(
                FilterRequirement(
                    id="read",
                    decision_ids=["measure"],
                    input_id="annual_debt_service",
                    predicates=predicates,
                )
            )
            operations.append(
                FilterOperation(
                    id="read", requirement_id="read", input="debt", predicates=predicates
                )
            )
            terminal = "read"
        case "growth":
            window = {"window_start": 2015, "window_end": 2023}
            requirements.append(
                GrowthRequirement(
                    id="read", decision_ids=["measure"], input_id="annual_debt_service", **window
                )
            )
            operations.append(
                GrowthOperation(id="read", requirement_id="read", input="debt", **window)
            )
            terminal = "read"
        case "join":
            requirements += [
                requirement(id="annual_gdp", measure="gross domestic product"),
                JoinRequirement(
                    id="read",
                    decision_ids=["measure"],
                    left_id="annual_debt_service",
                    right_id="annual_gdp",
                ),
            ]
            operations += [
                _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_OTHER),
                JoinOperation(id="read", requirement_id="read", left="debt", right="gdp"),
            ]
            discovered["annual_gdp"] = source(spec_id=SPEC_OTHER)
            terminal = "read"
        case _:
            group_by = (GroupBy.ENTITY, GroupBy.PERIOD)
            requirements.append(
                AggregateRequirement(
                    id="read",
                    decision_ids=["measure"],
                    input_id="annual_debt_service",
                    reduction=Reduction.SUM,
                    group_by=group_by,
                )
            )
            operations.append(_aggregate(id="read", requirement_id="read", group_by=group_by))
            terminal = "read"

    result = build(
        _draft([decision()], requirements, answer_mode=answer_mode),
        _translation(*operations, terminal=[terminal]),
        discovered=discovered,
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[0].args == {"spec_id": SPEC_KENYA}


def test_grouping_by_entity_over_an_open_axis_naming_no_entity_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # Each donor's education aid with no donor named. A group by entity keeps
    # the named parties and sums the open `origin`, so it would keep nothing.
    # The plan's own aggregate groups by period, since `harness.plan.model.plan` refuses
    # the group by entity on the same rule; the operation alone states it.
    every_donor = DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="education aid",
        across=("donor",),
        period=Period(start=2015, end=2024),
    )
    total = AggregateRequirement(
        id="total",
        decision_ids=["measure"],
        input_id="aid",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    plan = _draft([decision()], [every_donor, total])

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            _aggregate(
                id="total", requirement_id="total", input="fetch", group_by=(GroupBy.ENTITY,)
            ),
            terminal=["total"],
        ),
        discovered={
            "aid": source(
                entities=(), open_entity_axes=(OpenEntityAxis(column="origin", member_count=55),)
            )
        },
    )

    refusals = [i for i in result.issues if i.code is Code.INPUT_SHAPE_UNSUPPORTED]
    assert [i.operation_id for i in refusals] == ["total"]
    assert "sums its open ['donor'] away, and this input names no entity" in refusals[0].reason
    assert "group by period alone" in refusals[0].reason
    assert result.workflow is None


def test_a_rank_over_a_one_member_scope_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    place_scope_block: dict[str, Any],
) -> None:
    # A worldwide total: `search` scopes the place axis to Earth alone, so
    # the ranking would be one row, World ranked first of one.
    place_scope_block["resolved"]["scope"]["members"] = [
        {"ref": "Earth", "label": "World", "entity_type": "Place", "role": "observationAbout"}
    ]
    worldwide = converted_source(place_scope_block)
    countries_req, countries = _countries_of("health")
    rank_req, ranked = _rank_over("countries", axis="country", reads="countries")
    plan = _draft(
        [decision(), _population_decision(decision)],
        [_every_country(), countries_req, rank_req],
    )

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="health", spec_id=worldwide.spec_id),
            countries,
            ranked,
            terminal=["ranked"],
        ),
        discovered={"health": worldwide},
    )

    assert _codes(result) == [Code.SOURCE_UNUSABLE]
    (issue,) = result.issues
    assert issue.operation_id == "fetch"
    assert issue.requirement_id == "health"
    assert "holds 1 member on its open axis 'observationAbout'" in issue.reason
    assert "name the entities the answer needs in `entities`" in issue.reason
    assert result.workflow is None


_WORLD_AS_TOTAL = ResolvedGroup(role="observationAbout", label="World", total="Earth")


@pytest.mark.parametrize(
    ("groups", "finding"),
    [
        ((), EvidenceIssueCode.GROUP_READ_AS_ENTITY),
        ((_WORLD_AS_TOTAL,), EvidenceIssueCode.GROUP_READ_AS_TOTAL),
    ],
    ids=["no-set", "set-as-its-total"],
)
def test_a_share_reading_world_for_its_members_over_earth_alone_is_repaired(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    groups: tuple[ResolvedGroup, ...],
    finding: EvidenceIssueCode,
) -> None:
    """Each country's share of world GDP, the numerator reading World member by
    member: Search binds Earth alone on both sides, as one entity or as a set's
    published total, so the share would divide World by World. The numerator's read
    goes back to the planner to repair, and the minimal planner reads the repair
    whole."""
    countries = requirement(
        id="country_gdp", measure="GDP", entities=[Entity(name="World", members=True)]
    )
    world = requirement(id="world_gdp", measure="GDP", entities=[Entity(name="World")])
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="country_gdp"),
        denominator=RequirementSide(input_id="world_gdp"),
    )
    earth = {
        "entities": (ResolvedEntity(role="observationAbout", ref="Earth", label="World"),),
        "bound_refs": (BoundEntity(identity="World", text="World", refs=("Earth",)),),
        "groups": groups,
    }
    operations = (
        _retrieve(id="countries", requirement_id="country_gdp"),
        _retrieve(id="world", requirement_id="world_gdp", spec_id=SPEC_OTHER),
        ShareOfOperation(
            id="share",
            requirement_id="share",
            numerator=Side(input="countries"),
            denominator=Side(input="world"),
        ),
    )

    result = build(
        _draft([decision()], [countries, world, share]),
        _translation(*operations, terminal=["share"]),
        discovered={
            "country_gdp": source(**earth),
            "world_gdp": source(spec_id=SPEC_OTHER, **earth),
        },
    )

    assert [(i.code, i.requirement_id, i.finding) for i in result.issues] == [
        (Code.MEMBERS_NOT_READ, "country_gdp", finding)
    ]
    assert result.workflow is None
    action = _compile_failure_action(
        result.issues, requirement_of={op.id: op.requirement_id for op in operations}
    )
    arguments = dict(action.arguments or {})
    assert (arguments["kind"], arguments["constraint"]) == (
        ReferralKind.REQUIREMENT_NEEDS_REPAIR,
        Code.MEMBERS_NOT_READ,
    )
    [said] = translation_problems(
        {"outcome": "invalid_input", **arguments}, ("countries", "world", "share")
    )
    assert repair_words(Code.MEMBERS_NOT_READ) in said["say"]
    assert "'World'" in said["say"]


def test_a_whole_binding_its_parts_set_as_its_total_keeps_the_unusable_route(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    """G7 members' aid to Kenya over its whole over every recipient, whose source
    binds the G7's published total. The part, stating its own G7, is repaired; the
    whole's entities are its part's, so the planner has none on it to repair, and its
    finding stays `source_unusable`."""
    g7 = Entity(name="G7", role="donor", members=True)
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[g7, Entity(name="Kenya", role="recipient")],
    )
    total = requirement(
        id="total",
        measure="official development assistance",
        entities=[],
        whole_of=WholeOf(part="aid", axis="recipient"),
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="total"),
    )
    g7_total = ResolvedEntity(role="origin", ref="GroupOfSeven", label="G7 countries, Total")
    developing = ResolvedEntity(
        role="destination", ref="DACDevelopingCountries", label="developing countries (DAC)"
    )
    row = BoundEntity(identity="G7", text="G7", role="donor", refs=("GroupOfSeven",))

    def flows(spec_id: str, recipient: ResolvedEntity) -> SelectedSource:
        # Both bind the G7's total on the donor side, so the whole keeps its part's
        # G7, asked member by member (`harness.plan.model.requirements.whole_on_source`).
        return source(
            spec_id=spec_id,
            sentence="official development assistance",
            entities=(g7_total, recipient),
            groups=(ResolvedGroup(role="origin", label="G7", total="GroupOfSeven"),),
            bound_refs=(row,),
            identity={"entities": {"origin": [g7_total.ref], "destination": [recipient.ref]}},
            open_entity_axes=(),
        )

    result = build(
        _draft([decision()], [aid, total, share]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input="fetch_total"),
            ),
            terminal=["share"],
        ),
        discovered={"aid": flows(SPEC_KENYA, _KENYA), "total": flows(SPEC_OTHER, developing)},
    )

    assert [(i.code, i.requirement_id, i.finding) for i in result.issues if i.finding] == [
        (Code.MEMBERS_NOT_READ, "aid", EvidenceIssueCode.GROUP_READ_AS_TOTAL),
        (Code.SOURCE_UNUSABLE, "total", EvidenceIssueCode.GROUP_READ_AS_TOTAL),
    ]


_TWO_PLACES = [
    {"ref": "country/KEN", "label": "Kenya", "entity_type": "Country", "role": "observationAbout"},
    {"ref": "country/GHA", "label": "Ghana", "entity_type": "Country", "role": "observationAbout"},
]


@pytest.mark.parametrize(
    ("members", "refused"), [([], True), (None, True), (7, True), (_TWO_PLACES, False)]
)
def test_an_open_axis_with_an_unknown_count_or_one_below_two_is_source_unusable(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    place_scope_block: dict[str, Any],
    members: object,
    refused: bool,
) -> None:
    # An empty list counts no member. A `members` that is no list leaves the
    # count unknown, and a source that cannot show two members on its open
    # axis holds no population, so it is refused before approval. Two listed
    # members rank.
    place_scope_block["resolved"]["scope"]["members"] = members
    scope = converted_source(place_scope_block)
    countries_req, countries = _countries_of("health")
    rank_req, ranked = _rank_over("countries", axis="country", reads="countries")
    plan = _draft(
        [decision(), _population_decision(decision)],
        [_every_country(), countries_req, rank_req],
    )

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="health", spec_id=scope.spec_id),
            countries,
            ranked,
            terminal=["ranked"],
        ),
        discovered={"health": scope},
    )

    assert _codes(result) == ([Code.SOURCE_UNUSABLE] if refused else [])
    assert result.ok is not refused
    if refused:
        assert "its open axis 'observationAbout'" in result.issues[0].reason
        assert "instead of stating that party in `across`" in result.issues[0].reason


def test_an_axis_less_share_of_over_an_open_axis_is_offered_its_axis(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    place_scope_block: dict[str, Any],
    source: SourceFactory,
) -> None:
    # Every country's health spending over every country's population, with
    # no axis: each side pools 193 members, so the share answers for nobody,
    # and keying it by country gives one figure per country. The plan refuses
    # it offering the axis first; the compiler reads the same rule for a share
    # operation that drops the plan's axis. Each side keeps its countries
    # first, since a share over every level of place is refused before this.
    keyed = "key the step on 'country' with `axis`"
    open_place = converted_source(place_scope_block)
    population = _every_country(id="population", measure="population")
    spenders_req, spenders = _countries_of("health", filter_id="spenders")
    peoples_req, peoples = _countries_of(
        "population", reads="fetch_population", filter_id="peoples"
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="spenders"),
        denominator=RequirementSide(input_id="peoples"),
    )
    steps = [_every_country(), population, spenders_req, peoples_req]

    refusal = _plan_refusal([decision()], [*steps, share])
    assert f"{keyed}, one figure per member" in refusal
    assert pooling_remedy(one_figure=True, each_side=True) in refusal

    per_country = share.model_copy(
        update={
            "axis": "country",
            "denominator_scope": DenominatorScope.PER_AXIS,
            "decision_ids": ("measure", "per_axis"),
        }
    )
    per_axis = decision(
        slot="per_axis", fixes=DecisionFixes(denominator_scope=DenominatorScope.PER_AXIS)
    )
    plan = _draft([decision(), per_axis], [*steps, per_country])
    share_op = ShareOfOperation(
        id="share",
        requirement_id="share",
        numerator=Side(input="spenders"),
        denominator=Side(input="peoples"),
    )

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="health", spec_id=open_place.spec_id),
            RetrieveOperation(
                id="fetch_population", requirement_id="population", spec_id=SPEC_KENYA
            ),
            spenders,
            peoples,
            share_op,
            terminal=["share"],
        ),
        discovered={
            "health": open_place,
            "population": source(
                spec_id=SPEC_KENYA, entities=(), open_entity_axes=open_place.open_entity_axes
            ),
        },
    )

    whole = {
        issue.requirement_id: issue.reason
        for issue in result.issues
        if issue.code is Code.ENTITY_REQUIRED
    }
    assert keyed in whole["health"]
    assert keyed not in whole["population"]


def test_a_whole_side_over_an_open_axis_is_entity_required(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    place_scope_block: dict[str, Any],
    source: SourceFactory,
) -> None:
    # Kenya against "every country" as one side: the side names none of the
    # 193 countries, so it cannot say which of them it reads. The plan
    # refuses it (`harness.plan.shapes.roles.open_on_whole_side`), and the compiler reads
    # the same rule for a compare whose side departs from its requirement's.
    open_place = converted_source(place_scope_block)
    kenya = requirement(
        id="kenya_health",
        measure="health spending per person",
        entities=[Entity(name="Kenya", role="country")],
        unit=None,
    )
    gap = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="health"),
        subtrahend=RequirementSide(input_id="kenya_health"),
    )
    refusal = _plan_refusal([decision()], [kenya, _every_country(), gap])
    assert "covers every 'country' and names none of them" in refusal
    assert pooling_remedy(one_figure=False, each_side=True) in refusal
    pooled = AggregateRequirement(
        id="pooled",
        decision_ids=["measure"],
        input_id="health",
        reduction=Reduction.MEAN,
        group_by=(GroupBy.PERIOD,),
    )
    pooled_gap = gap.model_copy(update={"minuend": RequirementSide(input_id="pooled")})
    plan = _draft([decision()], [kenya, _every_country(), pooled, pooled_gap])
    compare = CompareOperation(
        id="gap", requirement_id="gap", left=Side(input="kenya"), right=Side(input="fetch")
    )

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="kenya", requirement_id="kenya_health", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch", requirement_id="health", spec_id=open_place.spec_id),
            _aggregate(
                id="pooled",
                requirement_id="pooled",
                input="fetch",
                reduction=Reduction.MEAN,
            ),
            compare,
            terminal=["gap"],
        ),
        discovered={
            "kenya_health": source(
                entities=(
                    ResolvedEntity(role="observationAbout", ref="country/KEN", label="Kenya"),
                ),
                unit_ref=open_place.unit_ref,
            ),
            "health": open_place,
        },
    )

    (issue,) = [issue for issue in result.issues if issue.code is Code.ENTITY_REQUIRED]
    assert issue.requirement_id == "health"
    assert "covers every 'country' and names none of them" in issue.reason
    assert "name them in the requirement's `entities`" in issue.reason
    assert _pools(result, one_figure=False)


def test_a_donor_across_a_lone_open_destination_is_source_unusable(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # The source leaves only the receiving side open, so no column holds
    # every donor; the rank over it builds no step and the source's own
    # finding is the one issue.
    every_donor = DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="education aid",
        across=("donor",),
        period=Period(start=2015, end=2024),
    )
    rank_req, ranked = _rank_over("aid", axis="donor")
    plan = _draft([decision(), _population_decision(decision)], [every_donor, rank_req])

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            ranked,
            terminal=["ranked"],
        ),
        discovered={
            "aid": source(
                entities=(),
                open_entity_axes=(OpenEntityAxis(column="destination", member_count=30),),
            )
        },
    )

    assert _codes(result) == [Code.SOURCE_UNUSABLE]
    assert "'destination'" in result.issues[0].reason


def _rank_every_donor_with_destination_open(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    recipients: int | None,
    across: tuple[str, ...] = ("donor",),
) -> CompileResult:
    """A rank over every donor, compiled against a source that also leaves `destination` open."""
    every_donor = DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="education aid",
        across=across,
        period=Period(start=2015, end=2024),
    )
    rank_req, ranked = _rank_over("aid", axis="donor")
    plan = _draft([decision(), _population_decision(decision)], [every_donor, rank_req])
    both_open = source(
        entities=(),
        open_entity_axes=(
            OpenEntityAxis(column="destination", member_count=recipients),
            OpenEntityAxis(column="origin", member_count=55),
        ),
    )
    return build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            ranked,
            terminal=["ranked"],
        ),
        discovered={"aid": both_open},
    )


@pytest.mark.parametrize("recipients", [140, None])
def test_a_source_leaving_both_flow_sides_open_is_source_unusable(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    recipients: int | None,
) -> None:
    # "Top donors of education aid" with every recipient open too: each donor
    # would carry one row per recipient, which a rank would average silently.
    # An uncounted `destination` may hold several, so it refuses as 140 does.
    result = _rank_every_donor_with_destination_open(build, decision, source, recipients)

    assert _codes(result) == [Code.SOURCE_UNUSABLE]
    assert "also leaves 'destination' open over several members" in result.issues[0].reason
    assert "add its party word to `across`" in result.issues[0].reason


def test_a_source_leaving_both_flow_sides_open_compiles_when_across_states_both(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    result = _rank_every_donor_with_destination_open(
        build, decision, source, 140, across=("donor", "recipient")
    )

    assert _codes(result) == []


def test_a_second_open_axis_holding_one_member_leaves_the_rank_to_compile(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # The source leaves `destination` open with one member on it, so each
    # donor carries one row per period and nothing repeats.
    result = _rank_every_donor_with_destination_open(build, decision, source, 1)

    assert result.ok, result.issues
    assert result.workflow is not None
    rank = result.workflow.steps[-1]
    assert rank.args == {"rank_by": ["origin"], "ascending": False, "aggregation": "mean"}


def _rank_named_donors_with_destination_open(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    recipients: int | None,
    *,
    reduction: Reduction | None,
) -> CompileResult:
    """Each year's ranking of two named donors' humanitarian aid, from a source
    resolving both on `origin` and leaving every recipient open on `destination`."""
    donors = (
        ResolvedEntity(role="origin", ref="country/FRA", label="France"),
        ResolvedEntity(role="origin", ref="country/DEU", label="Germany"),
    )
    aid = DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="humanitarian aid",
        entities=[Entity(name=donor.label, role="donor") for donor in donors],
        period=Period(start=2019, end=2023),
    )
    fields: dict[str, Any] = {
        "id": "ranked",
        "direction": RankDirection.HIGHEST_FIRST,
        "among": RankAmong.POPULATION,
        "axis": "donor",
        "per_period": True,
        "reduction": reduction,
    }
    rank_req = RankRequirement(decision_ids=["measure", "population"], input_id="aid", **fields)
    ranked = RankOperation(requirement_id="ranked", input="fetch", **fields)
    plan = _draft([decision(), _population_decision(decision)], [aid, rank_req])
    recipients_open = source(
        entities=donors,
        open_entity_axes=(OpenEntityAxis(column="destination", member_count=recipients),),
    )
    return build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            ranked,
            terminal=["ranked"],
        ),
        discovered={"aid": recipients_open},
    )


@pytest.mark.parametrize("recipients", [163, None])
def test_a_rank_with_no_reduction_over_an_open_party_it_does_not_keep_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    recipients: int | None,
) -> None:
    # Each named donor holds one row per recipient a year, which analysis-mcp's
    # rank refuses at run time. The compiler refuses it before approval.
    result = _rank_named_donors_with_destination_open(
        build, decision, source, recipients, reduction=None
    )

    assert _codes(result) == [Code.RANK_REDUCTION_REQUIRED]
    assert result.issues[0].requirement_id == "ranked"
    assert "'destination'" in result.issues[0].reason


@pytest.mark.parametrize(
    ("recipients", "reduction", "aggregation"),
    [(163, Reduction.SUM, "sum"), (1, None, None)],
    ids=["summed-over-recipients", "one-recipient"],
)
def test_a_rank_over_an_open_party_it_does_not_keep_compiles_with_one_row_per_entity(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    recipients: int,
    reduction: Reduction | None,
    aggregation: str | None,
) -> None:
    result = _rank_named_donors_with_destination_open(
        build, decision, source, recipients, reduction=reduction
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[-1].args.get("aggregation") == aggregation


_DAC_HUMANITARIAN_BLOCK = (
    Path(__file__).parent.parent.parent
    / "fixtures"
    / "pipeline"
    / "search_spec_dac_humanitarian.json"
)
_RECORDINGS_V2 = Path(__file__).parents[4] / "data-mcp/tests/fixtures-v2"
# The definitions dfo-apis stores for the datasets dev Search answered "humanitarian aid
# by DAC donor in 2019 and 2023" and "the top ten recipients of IDA's disbursements in
# 2022" with: each binds its provider and leaves its recipients open.
_DAC_HUMANITARIAN_DEFINITION = identity_v2.made(
    family="provenance/OECDCreditorReportingSystem@FinancialFlow|amount|measuredValue|Nominal|",
    roles={"provider": ["groups/OECD.DAC"]},
    open_roles=["recipient"],
    shape={"measure": "amount", "population_type": "FinancialFlow"},
    window={"kind": "range", "from": 2019, "to": 2023},
)
_IDA_DEFINITION = identity_v2.made(
    family="provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|",
    roles={"provider": ["InternationalDevelopmentAssociation"]},
    open_roles=["recipient"],
    shape={"measure": "amount", "population_type": "FinancialFlow"},
    window={"kind": "range", "from": 2022, "to": 2022},
)


def _searched_source(question: str, definition: dict[str, Any]) -> SelectedSource:
    """The source a pin of the dataset dev Search's `/v2` answer for the recorded question
    `question` names reads, `definition` the one dfo-apis stores for it: the block
    `store_search` keeps from the digest, with the rows the question's words bound."""
    answer = json.loads(
        (_RECORDINGS_V2 / f"rank--{question}--recording.searches_0_envelope.json").read_text()
    )
    spec_id = answer["parts"][0]["dataset"]["id"]
    state: dict[str, Any] = {}
    store_search(
        state,
        answer_digest(
            answer,
            skill_descriptions={},
            request_parts=[RECORDED_SEARCH_PARTS[question]],
            definitions={spec_id: definition},
        ),
    )
    return source_from_spec_block(state[ORCHESTRATOR_SPECS_KEY][spec_id], definition=definition)


def _dac_humanitarian_searched() -> SelectedSource:
    """Dev `search`'s source for "humanitarian aid by DAC donor in 2019 and 2023",
    labelling the set "the 32 Development Assistance Committee members", with the row it
    bound for the set: `groups/OECD.DAC`, then the 32 members."""
    return _searched_source("rank-dac-humanitarian-2019-and-2023", _DAC_HUMANITARIAN_DEFINITION)


@pytest.mark.parametrize(
    "read_dac",
    [
        pytest.param(
            lambda: converted_source(json.loads(_DAC_HUMANITARIAN_BLOCK.read_text())["spec"]),
            id="stored-without-rows",
        ),
        pytest.param(
            _dac_humanitarian_searched,
            id="searched-with-rows",
        ),
    ],
)
@pytest.mark.parametrize(
    ("reduction", "codes"),
    [(None, [Code.RANK_REDUCTION_REQUIRED]), (Reduction.SUM, [])],
    ids=["no-reduction", "summed"],
)
def test_humanitarian_aid_by_dac_donor_ranks_only_with_a_reduction(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    read_dac: Callable[[], SelectedSource],
    reduction: Reduction | None,
    codes: list[Code],
) -> None:
    # The plan the Studio recorded for "humanitarian aid by DAC donor in 2019 and
    # 2023", over dev `search`'s own block. The DAC group binds `origin` and the
    # 163 recipients stay open on `destination`, so each donor holds one row per
    # recipient a year until the rank sums them. A block stored without rows
    # names the set by its label; Search's answer names it by the row it bound.
    dac = read_dac()
    aid = DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="humanitarian aid",
        entities=[Entity(name="Development Assistance Committee", role="donor", members=True)],
        period=Period(start=2019, end=2023),
        stat_vars=StatVarReading.SUM,
    )
    fields: dict[str, Any] = {
        "id": "ranked",
        "direction": RankDirection.HIGHEST_FIRST,
        "among": RankAmong.POPULATION,
        "axis": "donor",
        "per_period": True,
        "limit": 10,
        "reduction": reduction,
    }
    plan = _draft(
        [decision(), _population_decision(decision)],
        [
            aid,
            RankRequirement(decision_ids=["measure", "population"], input_id="aid", **fields),
        ],
    )

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=dac.spec_id),
            RankOperation(requirement_id="ranked", input="fetch", **fields),
            terminal=["ranked"],
        ),
        discovered={"aid": dac},
    )

    assert _codes(result) == codes


@pytest.mark.parametrize(
    ("donor", "codes"),
    [
        pytest.param("International Development Association", [], id="ida-one-party"),
        pytest.param(
            "Development Assistance Committee",
            [Code.RANK_REDUCTION_REQUIRED],
            id="dac-read-as-its-members",
        ),
    ],
)
def test_a_rank_of_recipients_beside_one_named_donor_needs_no_reduction_only_for_one_party(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    donor: str,
    codes: list[Code],
) -> None:
    # "The top ten recipients of IDA's disbursements in 2022" over `search`'s own
    # block. IDA binds `origin` alone, so each recipient holds one row. The DAC
    # block binds the group's 32 members there, so each recipient holds 32.
    if donor.startswith("International"):
        flows = _searched_source("rank-top-ida-recipients-2022", _IDA_DEFINITION)
        year = 2022
    else:
        flows = converted_source(json.loads(_DAC_HUMANITARIAN_BLOCK.read_text())["spec"])
        year = 2023
    aid = DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="gross disbursements",
        entities=[Entity(name=donor, role="donor")],
        across=("recipient",),
        period=Period(start=year, end=year),
        stat_vars=StatVarReading.SUM,
    )
    fields: dict[str, Any] = {
        "id": "ranked",
        "direction": RankDirection.HIGHEST_FIRST,
        "among": RankAmong.POPULATION,
        "axis": "recipient",
        "limit": 10,
    }
    plan = _draft(
        [decision(), _population_decision(decision)],
        [aid, RankRequirement(decision_ids=["measure", "population"], input_id="aid", **fields)],
    )

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=flows.spec_id),
            RankOperation(requirement_id="ranked", input="fetch", **fields),
            terminal=["ranked"],
        ),
        discovered={"aid": flows},
    )

    assert _codes(result) == codes


def test_a_whole_side_over_an_open_axis_beside_a_named_entity_is_refused(
    decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    # Kenya's aid from every donor as one side names none of the donors, as
    # every donor's aid with nobody named does.
    uganda = requirement(
        id="uganda_aid",
        measure="education aid",
        entities=[Entity(name="Uganda", role="recipient")],
        unit=None,
    )
    gap = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="uganda_aid"),
        subtrahend=RequirementSide(input_id="aid"),
    )

    refusal = _plan_refusal([decision()], [_kenya_from_every_donor(), uganda, gap])

    assert "covers every 'donor' and names none of them" in refusal


def test_a_keyed_share_over_an_open_axis_divides_member_by_member(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # Each donor's education aid to Kenya over its total aid to Kenya, keyed
    # by donor on both sides: each side reads every donor as its own series,
    # so neither has to name one.
    kenya_destination = ResolvedEntity(role="destination", ref="country/KEN", label="Kenya")
    total = _kenya_from_every_donor().model_copy(update={"id": "total", "measure": "total aid"})
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="total"),
        axis="donor",
        denominator_scope=DenominatorScope.PER_AXIS,
    )
    plan = _draft([decision()], [_kenya_from_every_donor(), total, share])
    every_donor = {
        "entities": (kenya_destination,),
        "open_entity_axes": (OpenEntityAxis(column="origin", member_count=55),),
        "coverage_window": Period(start=2015, end=2023),
    }

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input="fetch_total"),
                axis="donor",
                denominator_scope=DenominatorScope.PER_AXIS,
            ),
            terminal=["share"],
        ),
        discovered={
            "aid": source(**every_donor),
            "total": source(spec_id=SPEC_OTHER, **every_donor),
        },
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    share_step = result.workflow.steps[-1]
    assert share_step.tool.name == "share_of"
    assert share_step.args == {"numerator_by": ["origin"], "denominator_by": {"origin": "origin"}}
    assert share_step.expected_role_keys == _frame_role_columns(["origin"])


@pytest.mark.parametrize(
    ("scope", "degenerate"),
    [
        pytest.param(DenominatorScope.POOLED, False, id="pooled"),
        pytest.param(DenominatorScope.PER_AXIS, True, id="per-axis"),
    ],
)
def test_each_member_share_of_their_pooled_total_compiles_from_one_retrieval(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    scope: DenominatorScope,
    degenerate: bool,
) -> None:
    # "What share of all ODA to Kenya did each donor provide?" One side keyed
    # by donor and pooled across it: one retrieval, each donor's rows over
    # every donor's total. The same side divided per axis is each donor over
    # itself, built here past the plan's own refusal.
    aid = _kenya_from_every_donor()
    pooled = decision(slot="pooled", fixes=DecisionFixes(denominator_scope=DenominatorScope.POOLED))
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure", "pooled"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="aid"),
        axis="donor",
        denominator_scope=DenominatorScope.POOLED,
    )
    plan = _draft([decision(), pooled], [aid, share])
    translation = build_translation(plan, {"aid": SPEC_KENYA})
    if scope is not DenominatorScope.POOLED:
        operations = [
            operation.model_copy(update={"denominator_scope": scope})
            if isinstance(operation, ShareOfOperation)
            else operation
            for operation in translation.operations
        ]
        translation = translation.model_copy(update={"operations": operations})

    result = build(
        plan,
        translation,
        discovered={
            "aid": source(
                entities=(ResolvedEntity(role="destination", ref="country/KEN", label="Kenya"),),
                open_entity_axes=(OpenEntityAxis(column="origin", member_count=55),),
                coverage_window=Period(start=2015, end=2023),
            )
        },
    )

    assert (Code.DEGENERATE_SIDES in _codes(result)) is degenerate, result.issues
    if degenerate:
        return
    assert result.ok, result.issues
    assert result.workflow is not None
    retrieve, share_step = result.workflow.steps
    assert share_step.tool.name == "share_of"
    assert share_step.args == {"numerator_by": ["origin"]}
    assert share_step.bindings == {
        "frame_ref": Binding(from_step=retrieve.id, output=ArtifactKind.FRAME_REF)
    }


@pytest.mark.parametrize("verb", [ShareOfRequirement, QuotientRequirement])
@pytest.mark.parametrize(
    ("donors", "degenerate"),
    [
        pytest.param(("GBR", "DEU"), False, id="two-donors"),
        pytest.param(("DEU",), True, id="one-donor"),
    ],
)
def test_a_keyed_side_over_its_own_period_total_needs_more_than_one_member(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    verb: type[ShareOfRequirement | QuotientRequirement],
    donors: tuple[str, ...],
    degenerate: bool,
) -> None:
    # Each named donor's ODA to Kenya over every named donor's total, read
    # from the one retrieval. One donor is the whole of that total, so it
    # divides itself.
    resolved = tuple(
        ResolvedEntity(role="origin", ref=f"country/{code}", label=code) for code in donors
    )
    aid = DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="ODA",
        entities=[
            *(Entity(name=code, role="donor") for code in donors),
            Entity(name="Kenya", role="recipient"),
        ],
        period=Period(start=2015, end=2023),
    )
    total = AggregateRequirement(
        id="total",
        decision_ids=["measure"],
        input_id="aid",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    pooled = decision(slot="pooled", fixes=DecisionFixes(denominator_scope=DenominatorScope.POOLED))
    keys = (
        {"denominator_scope": DenominatorScope.POOLED, "decision_ids": ["measure", "pooled"]}
        if verb is ShareOfRequirement
        else {"decision_ids": ["measure"]}
    )
    divided = verb(
        id="divided",
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="total"),
        axis="donor",
        **keys,
    )
    decisions = [decision(), pooled] if verb is ShareOfRequirement else [decision()]
    plan = _draft(decisions, [aid, total, divided])
    translation = build_translation(plan, {"aid": SPEC_KENYA})

    result = build(
        plan,
        translation,
        discovered={"aid": source(entities=(*resolved, _KENYA), **_pinned("Oda"))},
    )

    assert _codes(result) == ([Code.DEGENERATE_SIDES] if degenerate else []), result.issues


# --- An aggregate over an open axis -------------------------------------------------

# The two CRS sources the recorded DRC plans pin (`propose_plan_drc_aid.json`),
# aid to the DRC from the United States and from every donor.
SPEC_US_TO_DRC = "spec_459728244c8b0efeaf933157d9dc1ce3"
SPEC_EVERY_DONOR_TO_DRC = "spec_2cdf1c28095aa2918dc7039705ada64b"
DRC = ResolvedEntity(
    role="destination", ref="country/COD", label="Democratic Republic of the Congo"
)
UNITED_STATES = ResolvedEntity(role="origin", ref="country/USA", label="United States")
_DRC_PLANS = json.loads(
    (
        Path(__file__).parent.parent.parent / "fixtures" / "pipeline" / "propose_plan_drc_aid.json"
    ).read_text()
)


def _drc_sources(source: SourceFactory) -> dict[str, SelectedSource]:
    """The sources the plans pin: the US flow bound both sides, every donor's open on
    `origin`, so the total holds the US flow its share divides."""
    return {
        "us_disbursements": source(
            spec_id=SPEC_US_TO_DRC,
            entities=(DRC, UNITED_STATES),
            **_pinned(
                "UsOdaToDrc",
                {
                    "identity": {
                        "entities": {"origin": [UNITED_STATES.ref], "destination": [DRC.ref]}
                    }
                },
            ),
        ),
        "all_donors_disbursements": source(
            spec_id=SPEC_EVERY_DONOR_TO_DRC,
            entities=(DRC,),
            open_entity_axes=(OpenEntityAxis(column="origin", member_count=77),),
            **_pinned("OdaToDrc", {"identity": {"entities": {"destination": [DRC.ref]}}}),
        ),
    }


def _replayed(arguments: dict[str, Any]) -> Plan:
    """The draft `propose_plan` records from `arguments`."""
    requirements = TypeAdapter(list[EvidenceRequirement]).validate_python(
        arguments["evidence_requirements"]
    )
    drafts = TypeAdapter(list[DecisionDraft]).validate_python(arguments["decisions"])
    decisions = settle_decisions(drafts, requirements)
    # An amendment states no question, so the plan keeps the first draft's.
    return Plan(
        question=_DRC_PLANS["plan_v1"]["question"],
        answer_mode=arguments["answer_mode"],
        decisions=decisions,
        evidence_requirements=requirements,
        asks=_DRC_PLANS["asks"],
        answered=arguments["answered"],
        status=PlanStatus.DRAFT,
    )


@pytest.mark.parametrize(
    ("version", "total_group_by", "terminal"),
    [
        (
            "plan_v1",
            ["time_period"],
            (
                "us_disbursements_series",
                "total_disbursements_series",
                "us_growth",
                "total_growth",
                "us_share_window",
            ),
        ),
        (
            "plan_v3",
            ["time_period", "destination"],
            (
                "us_disbursements_series",
                "total_disbursements_series",
                "us_growth",
                "total_growth",
                "us_share_window",
            ),
        ),
        (
            "first_attempt",
            ["time_period"],
            (
                "us_disbursements",
                "total_disbursements",
                "us_growth",
                "total_growth",
                "us_share",
                "us_share_window",
            ),
        ),
    ],
    ids=["plan_v1", "plan_v3", "first_attempt"],
)
def test_the_drc_drafts_compile_and_total_every_donor(
    build: Callable[..., CompileResult],
    source: SourceFactory,
    version: str,
    total_group_by: list[str],
    terminal: tuple[str, ...],
) -> None:
    # The first recorded draft divides the US flow by a total over every
    # donor, which an aggregate by period has already collapsed to one series,
    # so a whole side naming no donor reads that one series. The later draft
    # groups the total by entity too, which keeps the named DRC and still sums
    # the 77 donors. The attempt before both answers asks with requirements
    # another reads, the retrieved US flow among them, and each of those is a
    # terminal too.
    sources = _drc_sources(source)
    plan = _replayed(_DRC_PLANS[version])
    translation = build_translation(
        plan, {requirement_id: s.spec_id for requirement_id, s in sources.items()}
    )

    result = build(plan, translation, discovered=sources)

    assert result.ok, result.issues
    assert result.workflow is not None
    assert set(result.workflow.terminal_steps) == set(terminal)
    (total,) = [step for step in result.workflow.steps if step.id == "total_disbursements"]
    assert total.args == {"aggregation": "sum", "group_by": total_group_by}
    assert total.expected_role_keys == _frame_role_columns(total_group_by[1:])


UNITED_KINGDOM = ResolvedEntity(role="origin", ref="country/GBR", label="United Kingdom")
GERMANY = ResolvedEntity(role="origin", ref="country/DEU", label="Germany")


@pytest.mark.parametrize(
    ("axis", "one_figure"),
    [pytest.param(None, True, id="un-keyed"), pytest.param("donor", False, id="keyed")],
)
def test_a_share_side_pooling_two_donors_is_offered_one_figure_only_un_keyed(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    axis: str | None,
    one_figure: bool,
) -> None:
    # Germany's ODA to Kenya, or keyed by donor every donor's, over the US's
    # and the UK's together, read whole. Un-keyed, one figure on each side is
    # a share; keyed by donor, the numerator keeps one series per donor and
    # year, which one figure of the denominator would not match.
    years = Period(start=2015, end=2022)
    kenya = Entity(name="Kenya", role="recipient")
    every = DatasetRequirement(
        id="every",
        decision_ids=["measure"],
        measure="ODA",
        entities=[kenya],
        across=("donor",),
        period=years,
    )
    germany = DatasetRequirement(
        id="germany",
        decision_ids=["measure"],
        measure="ODA",
        entities=[Entity(name="Germany", role="donor"), kenya],
        period=years,
    )
    numerator = every if axis is not None else germany
    named = DatasetRequirement(
        id="named",
        decision_ids=["measure"],
        measure="ODA",
        entities=[
            Entity(name="United States", role="donor"),
            Entity(name="United Kingdom", role="donor"),
            kenya,
        ],
        period=years,
    )
    scope = None if axis is None else DenominatorScope.POOLED
    pooled = decision(slot="pooled", fixes=DecisionFixes(denominator_scope=DenominatorScope.POOLED))
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"] if axis is None else ["measure", "pooled"],
        numerator=RequirementSide(input_id=numerator.id),
        denominator=RequirementSide(input_id="named"),
        axis=axis,
        denominator_scope=scope,
    )
    numerator_source = (
        source(
            spec_id=SPEC_KENYA,
            entities=(_KENYA,),
            open_entity_axes=(OpenEntityAxis(column="origin", member_count=55),),
            **_pinned("Oda"),
        )
        if axis is not None
        else source(spec_id=SPEC_KENYA, entities=(GERMANY, _KENYA), **_pinned("Oda"))
    )
    sources = {
        numerator.id: numerator_source,
        "named": source(
            spec_id=SPEC_OTHER, entities=(UNITED_STATES, UNITED_KINGDOM, _KENYA), **_pinned("Oda")
        ),
    }
    plan = _draft([decision(), pooled][: 1 + (axis is not None)], [numerator, named, share])
    translation = build_translation(
        plan, {requirement_id: s.spec_id for requirement_id, s in sources.items()}
    )

    result = build(plan, translation, discovered=sources)

    assert _pools(result, one_figure=one_figure), result.issues


@pytest.mark.parametrize(
    ("group_by", "refused"),
    [
        pytest.param((), (), id="one-figure"),
        pytest.param(
            (GroupBy.ENTITY,),
            (Code.ENTITY_REQUIRED, Code.SHARE_AXIS_REQUIRED),
            id="by-entity",
        ),
    ],
)
def test_a_share_two_donors_hold_of_every_donors_total_compiles_from_one_figure_totals(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    group_by: tuple[GroupBy, ...],
    refused: tuple[Code, ...],
) -> None:
    # "What share of the ODA Kenya received in 2015-2022 came from the
    # United States and the United Kingdom together?" A total grouped by
    # entity keeps the two donors apart, so the unkeyed share takes a whole
    # side naming two donors and pools them, and is refused. A total over
    # every row is one figure on each side, and the share divides one by the
    # other.
    years = Period(start=2015, end=2022)
    kenya = Entity(name="Kenya", role="recipient")
    named = DatasetRequirement(
        id="named",
        decision_ids=["measure"],
        measure="ODA",
        entities=[
            Entity(name="United States", role="donor"),
            Entity(name="United Kingdom", role="donor"),
            kenya,
        ],
        period=years,
    )
    every = DatasetRequirement(
        id="every",
        decision_ids=["measure"],
        measure="ODA",
        entities=[kenya],
        across=("donor",),
        period=years,
    )
    totals = [
        AggregateRequirement(
            id=f"{side.id}_total",
            decision_ids=["measure"],
            input_id=side.id,
            reduction=Reduction.SUM,
            group_by=group_by,
        )
        for side in (named, every)
    ]
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="named_total"),
        denominator=RequirementSide(input_id="every_total"),
    )
    plan = _draft([decision()], [named, every, *totals, share])
    sources = {
        "named": source(
            spec_id=SPEC_KENYA,
            entities=(UNITED_STATES, UNITED_KINGDOM, _KENYA),
            **_pinned("Oda"),
        ),
        "every": source(
            spec_id=SPEC_OTHER,
            entities=(_KENYA,),
            open_entity_axes=(OpenEntityAxis(column="origin", member_count=55),),
            **_pinned("Oda"),
        ),
    }
    translation = build_translation(
        plan, {requirement_id: s.spec_id for requirement_id, s in sources.items()}
    )

    result = build(plan, translation, discovered=sources)

    if refused:
        assert _codes(result) == list(refused)
        assert result.workflow is None
        assert _pools(result, one_figure=True)
        return
    assert result.ok, result.issues
    assert result.workflow is not None
    steps = {step.id: step for step in result.workflow.steps}
    for total in totals:
        assert steps[total.id].args == {"aggregation": "sum", "group_by": []}
    (share_op,) = [op for op in translation.operations if isinstance(op, ShareOfOperation)]
    assert share_op.axis is None
    assert steps["share"].args == {}


@pytest.mark.parametrize(
    ("named", "across", "open_column", "kept"),
    [
        (Entity(name="Democratic Republic of the Congo", role="recipient"), "donor", "origin", DRC),
        (Entity(name="United States", role="donor"), "recipient", "destination", UNITED_STATES),
    ],
    ids=["recipient-named-across-donor", "donor-named-across-recipient"],
)
def test_grouping_by_entity_writes_the_named_party_and_sums_the_open_one(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    named: Entity,
    across: str,
    open_column: str,
    kept: ResolvedEntity,
) -> None:
    flow = DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="official development assistance",
        entities=[named],
        across=(across,),
        period=Period(start=2015, end=2024),
    )
    total = AggregateRequirement(
        id="total",
        decision_ids=["measure"],
        input_id="aid",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD, GroupBy.ENTITY),
    )

    result = build(
        _draft([decision()], [flow, total]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            _aggregate(
                id="total",
                requirement_id="total",
                input="fetch",
                group_by=(GroupBy.PERIOD, GroupBy.ENTITY),
            ),
            terminal=["total"],
        ),
        discovered={
            "aid": source(
                entities=(kept,),
                open_entity_axes=(OpenEntityAxis(column=open_column, member_count=77),),
            )
        },
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    total_step = result.workflow.steps[-1]
    assert total_step.args == {"aggregation": "sum", "group_by": ["time_period", kept.role]}
    assert total_step.expected_role_keys == _frame_role_columns([kept.role])


# --- A keyed side of a dividing verb, and quotient_of ------------------------------

_EAST_AFRICA = {"Kenya": "country/KEN", "Uganda": "country/UGA", "Tanzania": "country/TZA"}


def _east_africa(column: str) -> tuple[ResolvedEntity, ...]:
    """Kenya, Uganda and Tanzania as a source resolves them under `column`."""
    return tuple(
        ResolvedEntity(role=column, ref=ref, label=label) for label, ref in _EAST_AFRICA.items()
    )


def _named(names: Sequence[str], role: str) -> list[Entity]:
    return [Entity(name=name, role=role) for name in names]


def _per_recipient(
    verb: str,
    source: SourceFactory,
    *,
    named: Sequence[str] = ("Kenya",),
    whole_named: Sequence[str] | None = None,
    keyed: bool = True,
    whole_keyed: bool = True,
) -> tuple[list[EvidenceRequirement], Translation, dict[str, SelectedSource]]:
    """Aid received set over a second series by `verb`, each source resolving three countries.

    The aid source holds its recipients on `destination`. A `quotient_of`
    divides by population, a unit-less count whose requirement names the
    same countries with no role, held on `observationAbout` and keyed by the
    place word "country". A `share_of` divides by total aid in the aid's own
    unit, held on `recipient`.

    `named` and `whole_named` are the entities each side's requirement
    states. `keyed` keys the numerator by recipient, and `whole_keyed` the
    second side by its own phrase for them.
    """
    whole_named = named if whole_named is None else whole_named
    sides = (RequirementSide(input_id="aid"), RequirementSide(input_id="whole"))
    numerator, denominator = Side(input="fetch_aid"), Side(input="fetch_whole")
    axis = "recipient" if keyed else None
    derived: EvidenceRequirement
    operation: Operation
    if verb == "quotient_of":
        phrase, column, measure, unit_ref = "country", "observationAbout", "population", None
        fields: dict[str, Any] = {
            "axis": axis,
            "denominator_axis": phrase if keyed and whole_keyed else None,
        }
        derived = QuotientRequirement(
            id="divided",
            decision_ids=["measure"],
            numerator=sides[0],
            denominator=sides[1],
            **fields,
        )
        operation = QuotientOfOperation(
            id="divided",
            requirement_id="divided",
            numerator=numerator,
            denominator=denominator,
            **fields,
        )
    else:
        phrase, column, measure, unit_ref = "recipient", "recipient", "total aid", "USDollar"
        fields = {"axis": axis, "denominator_scope": DenominatorScope.PER_AXIS if keyed else None}
        derived = ShareOfRequirement(
            id="divided",
            decision_ids=["measure"],
            numerator=sides[0],
            denominator=sides[1],
            **fields,
        )
        operation = ShareOfOperation(
            id="divided",
            requirement_id="divided",
            numerator=numerator,
            denominator=denominator,
            **fields,
        )
    period = Period(start=2015, end=2024)
    aid = DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="aid received",
        entities=_named(named, "recipient"),
        period=period,
    )
    whole = DatasetRequirement(
        id="whole",
        decision_ids=["measure"],
        measure=measure,
        entities=[Entity(name=name) for name in whole_named]
        if verb == "quotient_of"
        else _named(whole_named, phrase),
        period=period,
    )
    translation = _translation(
        RetrieveOperation(id="fetch_aid", requirement_id="aid", spec_id=SPEC_KENYA),
        RetrieveOperation(id="fetch_whole", requirement_id="whole", spec_id=SPEC_OTHER),
        operation,
        terminal=["divided"],
    )
    discovered = {
        "aid": source(
            **_pinned(
                "AidReceived", {"entities": _east_africa("destination"), "unit_ref": "USDollar"}
            )
        ),
        "whole": source(
            spec_id=SPEC_OTHER,
            **_pinned("Whole", {"entities": _east_africa(column), "unit_ref": unit_ref}),
        ),
    }
    return [aid, whole, derived], translation, discovered


@pytest.mark.parametrize(
    ("verb", "keys"),
    [
        (
            "share_of",
            {"numerator_by": ["destination"], "denominator_by": {"destination": "recipient"}},
        ),
        (
            "quotient_of",
            {
                "numerator_by": ["destination"],
                "denominator_by": {"destination": "observationAbout"},
                "numerator_unit": "USDollar",
            },
        ),
    ],
)
@pytest.mark.parametrize(
    "named",
    [("Kenya",), ("Kenya", "Uganda", "Tanzania")],
    ids=["one-named-beside-surplus-members", "several-named"],
)
def test_a_side_keyed_by_its_axis_reads_every_member_of_it(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    verb: str,
    keys: dict[str, Any],
    named: tuple[str, ...],
) -> None:
    # Each recipient's aid over its own counterpart. A keyed side holds one
    # series per member of its key column, so naming several entities there,
    # or one beside others the source resolves, pools nothing.
    requirements, translation, discovered = _per_recipient(verb, source, named=named)

    result = build(_draft([decision()], requirements), translation, discovered=discovered)

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert step.tool.name == verb
    assert step.args == keys
    assert step.bindings == {
        "frame_ref": Binding(from_step="fetch_aid", output=ArtifactKind.FRAME_REF),
        "denominator_frame_ref": Binding(from_step="fetch_whole", output=ArtifactKind.FRAME_REF),
    }
    assert step.expected_role_keys == _frame_role_columns(["destination"])


def test_a_keyed_side_names_an_entity_on_a_column_it_is_not_keyed_by(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # The key exempts its own column alone. The aid source also resolves two
    # donors on `origin`, and the numerator, keyed by recipient, still has to
    # say which donor it reads.
    requirements, translation, discovered = _per_recipient("quotient_of", source)
    donors = (
        ResolvedEntity(role="origin", ref="country/USA", label="United States"),
        ResolvedEntity(role="origin", ref="country/DEU", label="Germany"),
    )
    aid = requirements[0]
    assert isinstance(aid, DatasetRequirement)
    requirements[0] = aid.model_copy(
        update={"entities": (*aid.entities, *_named(["United States", "Germany"], "donor"))}
    )
    discovered["aid"] = discovered["aid"].model_copy(
        update={"entities": (*discovered["aid"].entities, *donors)}
    )

    result = build(_draft([decision()], requirements), translation, discovered=discovered)

    assert [(issue.code, issue.requirement_id) for issue in result.issues] == [
        (Code.ENTITY_REQUIRED, "aid")
    ]


@pytest.mark.parametrize("share", [False, True], ids=["quotient", "share"])
def test_a_keyed_division_over_an_open_axis_on_both_sides_divides_member_by_member(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    place_scope_block: dict[str, Any],
    source: SourceFactory,
    share: bool,
) -> None:
    # United States aid to every recipient over every country's population, or as a
    # percentage of its GDP:
    # neither side names a member of its key, and the two sides hold them
    # under different columns. The population keeps its countries first, as
    # any reader of an open place axis does.
    open_place = converted_source(place_scope_block)
    aid = DatasetRequirement(
        id="aid",
        decision_ids=["measure"],
        measure="aid given",
        entities=[Entity(name="United States", role="donor")],
        across=("recipient",),
        period=Period(start=2015, end=2024),
    )
    population = _every_country(id="population", measure="population")
    peoples_req, peoples = _countries_of(
        "population", reads="fetch_population", filter_id="peoples"
    )
    fields: dict[str, Any] = {"axis": "recipient", "denominator_axis": "country"}
    if share:
        fields["denominator_scope"] = DenominatorScope.PER_AXIS
    per_head = (ShareOfRequirement if share else QuotientRequirement)(
        id="per_head",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="peoples"),
        **fields,
    )

    result = build(
        _draft([decision()], [aid, population, peoples_req, per_head]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(
                id="fetch_population", requirement_id="population", spec_id=SPEC_OTHER
            ),
            peoples,
            (ShareOfOperation if share else QuotientOfOperation)(
                id="per_head",
                requirement_id="per_head",
                numerator=Side(input="fetch"),
                denominator=Side(input="peoples"),
                **fields,
            ),
            terminal=["per_head"],
        ),
        discovered={
            "aid": source(
                entities=(UNITED_STATES,),
                open_entity_axes=(OpenEntityAxis(column="destination", member_count=140),),
                unit_ref="USDollar",
            ),
            "population": source(
                spec_id=SPEC_OTHER,
                entities=(),
                open_entity_axes=open_place.open_entity_axes,
                unit_ref="USDollar" if share else None,
            ),
        },
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert step.tool.name == ("share_of" if share else "quotient_of")
    assert step.args == {
        "numerator_by": ["destination"],
        "denominator_by": {"destination": "observationAbout"},
        **({} if share else {"numerator_unit": "USDollar"}),
    }
    assert step.expected_role_keys == _frame_role_columns(["destination"])


def test_a_quotient_keyed_on_its_numerator_alone_needs_one_series_to_divide_by(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # Each recipient's aid over a population naming three countries, with no
    # `denominator_axis`: every key would divide by one total, and the three
    # series are not summed into one nobody asked for.
    requirements, translation, discovered = _per_recipient(
        "quotient_of", source, named=("Kenya", "Uganda", "Tanzania"), whole_keyed=False
    )

    result = build(_draft([decision()], requirements), translation, discovered=discovered)

    assert [(issue.code, issue.requirement_id) for issue in result.issues] == [
        (Code.ENTITY_REQUIRED, "whole")
    ]
    assert result.workflow is None


def test_a_quotient_keyed_on_its_numerator_alone_divides_every_key_by_one_total(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # Each recipient's aid over Kenya's population, one series: the call
    # carries no `denominator_by`.
    requirements, translation, discovered = _per_recipient(
        "quotient_of",
        source,
        named=("Kenya", "Uganda", "Tanzania"),
        whole_named=("Kenya",),
        whole_keyed=False,
    )
    discovered["whole"] = discovered["whole"].model_copy(
        update={"entities": _east_africa("observationAbout")[:1]}
    )

    result = build(_draft([decision()], requirements), translation, discovered=discovered)

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[-1].args == {
        "numerator_by": ["destination"],
        "numerator_unit": "USDollar",
    }


def test_an_axis_less_quotient_of_a_multi_member_numerator_is_quotient_axis_required(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # Three recipients' aid over Kenya's population with no axis: the
    # numerator would sum the three into a figure for nobody in particular.
    requirements, translation, discovered = _per_recipient(
        "quotient_of", source, named=("Kenya", "Uganda", "Tanzania"), keyed=False
    )

    result = build(_draft([decision()], requirements), translation, discovered=discovered)

    assert (Code.QUOTIENT_AXIS_REQUIRED, "divided") in [
        (issue.code, issue.operation_id) for issue in result.issues
    ]
    assert result.workflow is None


def _per_head(
    requirement: RequirementFactory,
) -> tuple[list[EvidenceRequirement], Translation]:
    """Kenya's debt service divided by its population, each read by its own retrieval."""
    population = requirement(id="population", measure="total population", unit=None)
    per_head = QuotientRequirement(
        id="per_head",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="annual_debt_service"),
        denominator=RequirementSide(input_id="population"),
    )
    translation = _translation(
        _retrieve(),
        _retrieve(id="people", requirement_id="population", spec_id=SPEC_OTHER),
        QuotientOfOperation(
            id="per_head",
            requirement_id="per_head",
            numerator=Side(input="debt"),
            denominator=Side(input="people"),
        ),
        terminal=["per_head"],
    )
    return [requirement(), population, per_head], translation


@pytest.mark.parametrize(
    ("numerator_source", "denominator_source", "pins"),
    [
        pytest.param(
            {"unit_ref": "USDollar"},
            {"unit_ref": None},
            {"numerator_unit": "USDollar"},
            id="a-unit-over-a-unit-less-count",
        ),
        pytest.param(
            _BOUND_BY_REQUEST,
            {"unit_ref": None},
            {},
            id="a-converted-unit-is-unpinned",
        ),
        pytest.param(
            {"unit_ref": "CurrencyUSD"},
            {"unit_ref": "InternationalDollar"},
            {"numerator_unit": "CurrencyUSD", "denominator_unit": "InternationalDollar"},
            id="two-different-units",
        ),
        pytest.param(
            {"unit_ref": None},
            {"unit_ref": "SquareKilometer"},
            {"denominator_unit": "SquareKilometer"},
            id="a-unit-less-count-over-a-unit",
        ),
        pytest.param(_PER_ROW_UNIT, {"unit_ref": None}, {}, id="a-currency-per-row-is-unpinned"),
    ],
)
def test_a_quotient_takes_any_pair_of_units_and_pins_each_sides_own(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    numerator_source: dict[str, Any],
    denominator_source: dict[str, Any],
    pins: dict[str, Any],
) -> None:
    # Every pair `share_of`, `compare` and `sum_of` refuse before running
    # compiles as a quotient, each side pinned to the unit its frame declares.
    requirements, translation = _per_head(requirement)

    result = build(
        _draft([decision()], requirements),
        translation,
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid", numerator_source)),
            "population": source(spec_id=SPEC_OTHER, **_pinned("Count_Person", denominator_source)),
        },
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert step.tool.name == "quotient_of"
    assert step.args == pins
    assert step.bindings == {
        "frame_ref": Binding(from_step="debt", output=ArtifactKind.FRAME_REF),
        "denominator_frame_ref": Binding(from_step="people", output=ArtifactKind.FRAME_REF),
    }
    assert step.expected_role_keys == ()


def _unit_less_producer(
    kind: str,
) -> tuple[EvidenceRequirement, Operation]:
    """A calculation over Kenya's and Uganda's debt service whose value has no unit of its own."""
    if kind == "share_of":
        fields: dict[str, Any] = {"axis": "debtor", "denominator_scope": DenominatorScope.PER_AXIS}
        return (
            ShareOfRequirement(
                id="made",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="annual_debt_service"),
                denominator=RequirementSide(input_id="exports"),
                **fields,
            ),
            ShareOfOperation(
                id="made",
                requirement_id="made",
                numerator=Side(input="debt"),
                denominator=Side(input="sold"),
                **fields,
            ),
        )
    if kind == "quotient_of":
        fields = {"axis": "debtor", "denominator_axis": "debtor"}
        return (
            QuotientRequirement(
                id="made",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="annual_debt_service"),
                denominator=RequirementSide(input_id="exports"),
                **fields,
            ),
            QuotientOfOperation(
                id="made",
                requirement_id="made",
                numerator=Side(input="debt"),
                denominator=Side(input="sold"),
                **fields,
            ),
        )
    fields = {
        "direction": RankDirection.HIGHEST_FIRST,
        "among": RankAmong.POPULATION,
        "per_period": True,
    }
    return (
        RankRequirement(
            id="made",
            decision_ids=["measure", "population"],
            input_id="annual_debt_service",
            **fields,
        ),
        RankOperation(id="made", requirement_id="made", input="debt", **fields),
    )


@pytest.mark.parametrize("kind", ["share_of", "quotient_of", "rank"])
def test_a_quotient_side_holding_a_ratio_a_rate_or_a_rank_position_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    kind: str,
) -> None:
    # A share, a quotient and a rank position have no unit to be one part of
    # a composed unit, and analysis-mcp refuses each as a side. The plan's
    # own quotient reads the measured series, since `Plan` refuses the same
    # sides; the operation alone reads the calculation.
    two_debtors = _named(["Kenya", "Uganda"], "debtor")
    debt = requirement(entities=two_debtors)
    exports = requirement(
        id="exports", measure="exports of goods and services", entities=two_debtors
    )
    made_req, made = _unit_less_producer(kind)
    fields: dict[str, Any] = {"axis": "debtor", "denominator_axis": "debtor"}
    over = QuotientRequirement(
        id="over",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="exports"),
        denominator=RequirementSide(input_id="annual_debt_service"),
        **fields,
    )
    decisions = [decision()]
    if kind == "rank":
        decisions.append(_population_decision(decision))
    plan = _draft(decisions, [debt, exports, made_req, over])
    debtors = tuple(
        ResolvedEntity(role="debtor", ref=_EAST_AFRICA[name], label=name)
        for name in ("Kenya", "Uganda")
    )
    discovered = {
        "annual_debt_service": source(**_pinned("DebtServicePaid", {"entities": debtors})),
        "exports": source(spec_id=SPEC_OTHER, **_pinned("Exports", {"entities": debtors})),
    }
    retrievals = (
        _retrieve(),
        _retrieve(id="sold", requirement_id="exports", spec_id=SPEC_OTHER),
        made,
    )

    def over_reading(numerator: str) -> QuotientOfOperation:
        return QuotientOfOperation(
            id="over",
            requirement_id="over",
            numerator=Side(input=numerator),
            denominator=Side(input="debt"),
            **fields,
        )

    measured = build(
        plan,
        _translation(*retrievals, over_reading("sold"), terminal=["made", "over"]),
        discovered=discovered,
    )
    derived = build(
        plan,
        _translation(*retrievals, over_reading("made"), terminal=["over"]),
        discovered=discovered,
    )

    assert measured.ok, measured.issues
    # The shape refuses the side, and the unit check leaves it to that one issue.
    side_issues = (Code.INPUT_SHAPE_UNSUPPORTED, Code.FRAME_UNIT_UNBOUND)
    assert [
        issue.code
        for issue in derived.issues
        if issue.operation_id == "over" and issue.code in side_issues
    ] == [Code.INPUT_SHAPE_UNSUPPORTED]
    assert derived.workflow is None


@pytest.mark.parametrize("verb", ["quotient_of", "share_of"])
@pytest.mark.parametrize("numerator", ["moved", "summed"], ids=["a-change", "a-sum-of-changes"])
def test_a_dividing_side_holding_a_change_in_a_share_is_refused(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    verb: str,
    numerator: str,
) -> None:
    # Kenya's debt service as a share of its GDP moves in percentage points, and
    # so does that change added to the change in its exports' share of its trade. The
    # value kind is a difference, so only the unit shows the side holds no
    # amount. analysis-mcp refuses it as a quotient side
    # (`quotient_of_side_unit_unsupported`), marking a sum as a ratio when
    # either side is one, and the harness refuses it as a share side. The issue
    # is the compiler's alone.
    population = requirement(id="population", measure="total population", unit=None)
    gdp = requirement(id="gdp", measure="gross domestic product")
    exports = requirement(id="exports", measure="exports of goods and services")
    trade = requirement(id="trade", measure="total trade in goods and services")
    window = {"window_start": 2016, "window_end": 2020}

    def share(share_id: str, part: str, whole: str) -> ShareOfRequirement:
        return ShareOfRequirement(
            id=share_id,
            decision_ids=["measure"],
            numerator=RequirementSide(input_id=part),
            denominator=RequirementSide(input_id=whole),
        )

    def growth(growth_id: str, input_id: str) -> GrowthRequirement:
        return GrowthRequirement(
            id=growth_id,
            decision_ids=["measure"],
            input_id=input_id,
            change=GrowthChange.ABSOLUTE,
            **window,
        )

    def divide(share_id: str, part: str, whole: str) -> ShareOfOperation:
        return ShareOfOperation(
            id=share_id,
            requirement_id=share_id,
            numerator=Side(input=part),
            denominator=Side(input=whole),
        )

    def grow(growth_id: str, input_id: str) -> GrowthOperation:
        return GrowthOperation(
            id=growth_id,
            requirement_id=growth_id,
            input=input_id,
            change=GrowthChange.ABSOLUTE,
            **window,
        )

    reader_types: dict[str, tuple[type[Any], type[Any]]] = {
        "quotient_of": (QuotientRequirement, QuotientOfOperation),
        "share_of": (ShareOfRequirement, ShareOfOperation),
    }
    requirement_type, operation_type = reader_types[verb]
    summed = numerator == "summed"
    result = build(
        _draft(
            [decision()],
            [
                requirement(),
                gdp,
                population,
                share("of_gdp", "annual_debt_service", "gdp"),
                growth("moved", "of_gdp"),
                *(
                    (
                        exports,
                        trade,
                        share("of_trade", "exports", "trade"),
                        growth("exports_moved", "of_trade"),
                        SumOfRequirement(
                            id="summed",
                            decision_ids=["measure"],
                            left=RequirementSide(input_id="moved"),
                            right=RequirementSide(input_id="exports_moved"),
                        ),
                    )
                    if summed
                    else ()
                ),
                growth("added", "population"),
                requirement_type(
                    id="over",
                    decision_ids=["measure"],
                    numerator=RequirementSide(input_id=numerator),
                    denominator=RequirementSide(input_id="added"),
                ),
            ],
        ),
        _translation(
            _retrieve(),
            _retrieve(id="people", requirement_id="population", spec_id=SPEC_OTHER),
            _retrieve(id="output", requirement_id="gdp", spec_id=_SPEC_THIRD),
            divide("of_gdp", "debt", "output"),
            grow("moved", "of_gdp"),
            *(
                (
                    _retrieve(id="sold", requirement_id="exports", spec_id=_SPEC_FOURTH),
                    _retrieve(id="traded", requirement_id="trade", spec_id=_SPEC_FIFTH),
                    divide("of_trade", "sold", "traded"),
                    grow("exports_moved", "of_trade"),
                    SumOfOperation(
                        id="summed",
                        requirement_id="summed",
                        left=Side(input="moved"),
                        right=Side(input="exports_moved"),
                    ),
                )
                if summed
                else ()
            ),
            grow("added", "people"),
            operation_type(
                id="over",
                requirement_id="over",
                numerator=Side(input=numerator),
                denominator=Side(input="added"),
            ),
            terminal=["over"],
        ),
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid")),
            "population": source(spec_id=SPEC_OTHER, **_pinned("Count_Person", {"unit_ref": None})),
            "gdp": source(spec_id=_SPEC_THIRD, **_pinned("GDP")),
            "exports": source(spec_id=_SPEC_FOURTH, **_pinned("Exports")),
            "trade": source(spec_id=_SPEC_FIFTH, **_pinned("Trade")),
        },
    )

    assert [(issue.code, issue.operation_id) for issue in result.issues] == [
        (Code.FRAME_UNIT_UNBOUND, "over")
    ]


@pytest.mark.parametrize(
    ("unit_ref", "refused"),
    [(None, True), ("USDollar", False)],
    ids=["a-sum-of-unit-less-counts", "a-sum-in-a-unit"],
)
def test_a_quotient_over_a_sum_of_unit_less_sources_is_refused_before_running(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    unit_ref: str | None,
    refused: bool,
) -> None:
    # A sum writes its result under a StatVar of its own, which no reader
    # could name. A side with no unit takes its StatVar as its part of the
    # composed unit, so a sum of unit-less sources has none
    # (`quotient_of_side_unit_unsupported`). A sum in a unit has its unit.
    first = requirement(id="first", measure="urban population", unit=None)
    second = requirement(id="second", measure="rural population", unit=None)
    people = SumOfRequirement(
        id="people",
        decision_ids=["measure"],
        left=RequirementSide(input_id="first"),
        right=RequirementSide(input_id="second"),
    )
    per_head = QuotientRequirement(
        id="per_head",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="annual_debt_service"),
        denominator=RequirementSide(input_id="people"),
    )
    translation = _translation(
        _retrieve(),
        _retrieve(id="fetch_first", requirement_id="first", spec_id=SPEC_OTHER),
        _retrieve(id="fetch_second", requirement_id="second", spec_id=_SPEC_THIRD),
        SumOfOperation(
            id="people",
            requirement_id="people",
            left=Side(input="fetch_first"),
            right=Side(input="fetch_second"),
        ),
        QuotientOfOperation(
            id="per_head",
            requirement_id="per_head",
            numerator=Side(input="debt"),
            denominator=Side(input="people"),
        ),
        terminal=["per_head"],
    )

    result = build(
        _draft([decision()], [requirement(), first, second, people, per_head]),
        translation,
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid")),
            "first": source(spec_id=SPEC_OTHER, **_pinned("Urban", {"unit_ref": unit_ref})),
            "second": source(spec_id=_SPEC_THIRD, **_pinned("Rural", {"unit_ref": unit_ref})),
        },
    )

    if not refused:
        assert result.ok, result.issues
        return
    assert [(issue.code, issue.operation_id) for issue in result.issues] == [
        (Code.FRAME_UNIT_UNBOUND, "per_head")
    ]


# --- An entity named on a keyed share_of or quotient_of result ---------------------

_KENYA_ON_KEY = {"destination": "country/KEN"}
_UGANDA_ON_KEY = {"destination": "country/UGA"}


def _reading_the_division(kind: str) -> tuple[EvidenceRequirement, Operation]:
    """A calculation that picks Kenya, and for a two-sided one Uganda, out of `divided`."""
    if kind == "filter":
        predicates = (EntityIn(names=("Kenya",), role="recipient"),)
        return (
            FilterRequirement(
                id="picked", decision_ids=["measure"], input_id="divided", predicates=predicates
            ),
            FilterOperation(
                id="picked", requirement_id="picked", input="divided", predicates=predicates
            ),
        )
    sides = (
        RequirementSide(input_id="divided", entity="Kenya"),
        RequirementSide(input_id="divided", entity="Uganda"),
    )
    kenya, uganda = Side(input="divided", entity="Kenya"), Side(input="divided", entity="Uganda")
    if kind == "compare":
        return (
            ComparisonRequirement(
                id="picked", decision_ids=["measure"], minuend=sides[1], subtrahend=sides[0]
            ),
            CompareOperation(id="picked", requirement_id="picked", left=kenya, right=uganda),
        )
    return (
        ShareOfRequirement(
            id="picked", decision_ids=["measure"], numerator=sides[0], denominator=sides[1]
        ),
        ShareOfOperation(id="picked", requirement_id="picked", numerator=kenya, denominator=uganda),
    )


_KEYED_READERS: dict[str, dict[str, Any]] = {
    "compare": {"left_entity": _KENYA_ON_KEY, "right_entity": _UGANDA_ON_KEY},
    "share_of": {"numerator_entity": _KENYA_ON_KEY, "denominator_entity": _UGANDA_ON_KEY},
    "filter": {
        "predicates": [
            {"kind": "category_match", "column": "destination", "values": ["country/KEN"]}
        ]
    },
}


# The harness refuses a share as a share_of side, so a share_of reading a share
# is no reader here (`_check_ratio_sides`).
@pytest.mark.parametrize(
    ("verb", "kind", "args"),
    [
        (verb, kind, args)
        for verb in ("quotient_of", "share_of")
        for kind, args in _KEYED_READERS.items()
        if (verb, kind) != ("share_of", "share_of")
    ],
)
def test_an_entity_named_on_a_keyed_division_binds_on_its_key_column(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    verb: str,
    kind: str,
    args: dict[str, Any],
) -> None:
    # A keyed division rests on two retrievals and holds one series per
    # recipient under its numerator's key column, so a reader naming a
    # recipient resolves it through the numerator's requirement and source.
    requirements, translation, discovered = _per_recipient(
        verb, source, named=("Kenya", "Uganda", "Tanzania")
    )
    picked_req, picked = _reading_the_division(kind)

    result = build(
        _draft([decision()], [*requirements, picked_req]),
        _translation(*translation.operations, picked, terminal=["picked"]),
        discovered=discovered,
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert step.id == "picked"
    assert step.args == args
    assert step.bindings == {
        "frame_ref": Binding(from_step="divided", output=ArtifactKind.FRAME_REF)
    }


def test_an_entity_a_keyed_division_dropped_the_column_of_is_referred(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # United States aid per head, keyed by recipient: the result holds one
    # series per recipient and none per donor, so a side cannot pick the
    # donor out of it.
    requirements, translation, discovered = _per_recipient(
        "quotient_of", source, named=("Kenya", "Uganda", "Tanzania")
    )
    aid = requirements[0]
    assert isinstance(aid, DatasetRequirement)
    requirements[0] = aid.model_copy(
        update={"entities": (*aid.entities, Entity(name="United States", role="donor"))}
    )
    discovered["aid"] = discovered["aid"].model_copy(
        update={
            "entities": (
                *discovered["aid"].entities,
                ResolvedEntity(role="origin", ref="country/USA", label="United States"),
            )
        }
    )
    compared = ComparisonRequirement(
        id="picked",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="divided", entity="Kenya"),
        subtrahend=RequirementSide(input_id="divided", entity="United States"),
    )
    compare = CompareOperation(
        id="picked",
        requirement_id="picked",
        left=Side(input="divided", entity="United States"),
        right=Side(input="divided", entity="Kenya"),
    )

    result = build(
        _draft([decision()], [*requirements, compared]),
        _translation(*translation.operations, compare, terminal=["picked"]),
        discovered=discovered,
    )

    assert [(issue.code, issue.operation_id) for issue in result.issues] == [
        (Code.ENTITY_NOT_ON_FRAME, "picked")
    ]
    assert result.workflow is None


def test_whole_sides_of_two_keyed_quotients_are_entity_required(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # Aid per head and people per aid dollar, each keyed over three
    # countries: a comparison naming no entity would read three series a
    # side, and the two are in different composed units besides.
    requirements, translation, discovered = _per_recipient(
        "quotient_of", source, named=("Kenya", "Uganda", "Tanzania")
    )
    fields: dict[str, Any] = {"axis": "country", "denominator_axis": "recipient"}
    inverse_req = QuotientRequirement(
        id="inverse",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="whole"),
        denominator=RequirementSide(input_id="aid"),
        **fields,
    )
    inverse = QuotientOfOperation(
        id="inverse",
        requirement_id="inverse",
        numerator=Side(input="fetch_whole"),
        denominator=Side(input="fetch_aid"),
        **fields,
    )
    compared = ComparisonRequirement(
        id="picked",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="inverse"),
        subtrahend=RequirementSide(input_id="divided"),
    )
    compare = CompareOperation(
        id="picked",
        requirement_id="picked",
        left=Side(input="divided"),
        right=Side(input="inverse"),
    )

    result = build(
        _draft([decision()], [*requirements, inverse_req, compared]),
        _translation(*translation.operations, inverse, compare, terminal=["picked"]),
        discovered=discovered,
    )

    assert [(issue.code, issue.operation_id, issue.requirement_id) for issue in result.issues] == [
        (Code.ENTITY_REQUIRED, "picked", "aid"),
        (Code.ENTITY_REQUIRED, "picked", "whole"),
        (Code.FRAME_UNITS_DIFFER, "picked", None),
    ]
    assert result.workflow is None


def test_an_un_keyed_quotient_binds_the_entity_each_side_names(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # Kenya's aid over Kenya's population, each source also resolving Uganda
    # and Tanzania: each side's entity is bound on its own source's column.
    requirements, translation, discovered = _per_recipient(
        "quotient_of", source, named=("Kenya",), keyed=False
    )
    per_head = QuotientRequirement(
        id="divided",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid", entity="Kenya"),
        denominator=RequirementSide(input_id="whole", entity="Kenya"),
    )
    divide = QuotientOfOperation(
        id="divided",
        requirement_id="divided",
        numerator=Side(input="fetch_aid", entity="Kenya"),
        denominator=Side(input="fetch_whole", entity="Kenya"),
    )

    result = build(
        _draft([decision()], [*requirements[:2], per_head]),
        _translation(*translation.operations[:2], divide, terminal=["divided"]),
        discovered=discovered,
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[-1].args == {
        "numerator_entity": {"destination": "country/KEN"},
        "denominator_entity": {"observationAbout": "country/KEN"},
        "numerator_unit": "USDollar",
    }


# --- A place word keying a side, and what may read a quotient ----------------------


def _over_places(
    verb: str,
    source: SourceFactory,
    *,
    numerator_role: str | None,
    keys: dict[str, Any],
    names: Sequence[str] = ("Kenya", "Uganda", "Tanzania"),
) -> tuple[list[EvidenceRequirement], Translation, dict[str, SelectedSource]]:
    """A measure of `names` divided by `verb` by a second measure of the same places.

    The numerator names its places under `numerator_role`, held on
    `destination`, or with no role, held on `observationAbout`. The
    denominator names them with no role on `observationAbout`: population
    for a `quotient_of`, a total in the numerator's unit for a `share_of`.
    """
    quotient = verb == "quotient_of"
    period = Period(start=2015, end=2024)
    measured = DatasetRequirement(
        id="measured",
        decision_ids=["measure"],
        measure="aid received",
        entities=[Entity(name=name, role=numerator_role) for name in names],
        period=period,
    )
    whole = DatasetRequirement(
        id="whole",
        decision_ids=["measure"],
        measure="population" if quotient else "national income",
        entities=[Entity(name=name) for name in names],
        period=period,
    )
    fields: dict[str, Any] = {"id": "divided", **keys}
    sides = (RequirementSide(input_id="measured"), RequirementSide(input_id="whole"))
    op_sides = (Side(input="fetch_measured"), Side(input="fetch_whole"))
    derived: EvidenceRequirement
    operation: Operation
    if quotient:
        derived = QuotientRequirement(
            decision_ids=["measure"], numerator=sides[0], denominator=sides[1], **fields
        )
        operation = QuotientOfOperation(
            requirement_id="divided", numerator=op_sides[0], denominator=op_sides[1], **fields
        )
    else:
        derived = ShareOfRequirement(
            decision_ids=["measure"], numerator=sides[0], denominator=sides[1], **fields
        )
        operation = ShareOfOperation(
            requirement_id="divided", numerator=op_sides[0], denominator=op_sides[1], **fields
        )
    translation = _translation(
        RetrieveOperation(id="fetch_measured", requirement_id="measured", spec_id=SPEC_KENYA),
        RetrieveOperation(id="fetch_whole", requirement_id="whole", spec_id=SPEC_OTHER),
        operation,
        terminal=["divided"],
    )
    column = "observationAbout" if numerator_role is None else "destination"
    discovered = {
        "measured": source(
            **_pinned("Measured", {"entities": _east_africa(column), "unit_ref": "USDollar"})
        ),
        "whole": source(
            spec_id=SPEC_OTHER,
            **_pinned(
                "Whole",
                {
                    "entities": _east_africa("observationAbout"),
                    "unit_ref": None if quotient else "USDollar",
                },
            ),
        ),
    }
    return [measured, whole, derived], translation, discovered


@pytest.mark.parametrize(
    ("verb", "numerator_role", "names", "keys", "args"),
    [
        pytest.param(
            "quotient_of",
            "recipient",
            ("Kenya", "Uganda", "Tanzania"),
            {"axis": "recipient", "denominator_axis": "country"},
            {
                "numerator_by": ["destination"],
                "denominator_by": {"destination": "observationAbout"},
                "numerator_unit": "USDollar",
            },
            id="quotient-of-a-role-over-places",
        ),
        pytest.param(
            "quotient_of",
            None,
            ("Kenya", "Uganda"),
            {"axis": "country", "denominator_axis": "country"},
            {
                "numerator_by": ["observationAbout"],
                "denominator_by": {"observationAbout": "observationAbout"},
                "numerator_unit": "USDollar",
            },
            id="quotient-of-places-over-places",
        ),
        pytest.param(
            "share_of",
            None,
            ("Kenya", "Uganda"),
            {"axis": "country", "denominator_scope": DenominatorScope.PER_AXIS},
            {
                "numerator_by": ["observationAbout"],
                "denominator_by": {"observationAbout": "observationAbout"},
            },
            id="share-of-places-over-places",
        ),
    ],
)
def test_a_place_word_keys_a_side_by_the_column_its_role_less_places_sit_in(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    verb: str,
    numerator_role: str | None,
    names: tuple[str, ...],
    keys: dict[str, Any],
    args: dict[str, Any],
) -> None:
    # A place the measure is about states no role, so its column goes by no
    # role phrase. A place word names it on either side.
    requirements, translation, discovered = _over_places(
        verb, source, numerator_role=numerator_role, keys=keys, names=names
    )

    result = build(_draft([decision()], requirements), translation, discovered=discovered)

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert step.tool.name == verb
    assert step.args == args


def test_a_rank_names_the_column_of_role_less_places_by_a_place_word(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    requirements, translation, discovered = _over_places(
        "quotient_of",
        source,
        numerator_role=None,
        keys={"axis": "country", "denominator_axis": "country"},
    )
    ranked, rank = _rank_over("divided", reads="divided", axis="place")

    result = build(
        _draft([decision(), _population_decision(decision)], [*requirements, ranked]),
        _translation(*translation.operations, rank, terminal=["ranked"]),
        discovered=discovered,
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[-1].args == {
        "rank_by": ["observationAbout"],
        "ascending": False,
        "aggregation": "mean",
    }


@pytest.mark.parametrize("group_by", [(GroupBy.PERIOD,), (GroupBy.ENTITY,)])
def test_a_sum_over_a_quotient_is_refused_and_a_mean_compiles(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    group_by: tuple[GroupBy, ...],
) -> None:
    # Dollars per person for three countries add up to no per-person figure.
    # The plan's own sum reads the measured series, since `Plan` refuses one
    # over the quotient; the operation alone reads the quotient.
    requirements, translation, discovered = _over_places(
        "quotient_of",
        source,
        numerator_role="recipient",
        keys={"axis": "recipient", "denominator_axis": "country"},
    )

    def reduced(reduction: Reduction, *, plan_reads: str) -> CompileResult:
        fields: dict[str, Any] = {"id": "reduced", "reduction": reduction, "group_by": group_by}
        requirement = AggregateRequirement(decision_ids=["measure"], input_id=plan_reads, **fields)
        operation = AggregateOperation(requirement_id="reduced", input="divided", **fields)
        return build(
            _draft([decision()], [*requirements, requirement]),
            _translation(*translation.operations, operation, terminal=["reduced"]),
            discovered=discovered,
        )

    summed = reduced(Reduction.SUM, plan_reads="measured")
    mean = reduced(Reduction.MEAN, plan_reads="divided")

    assert (Code.INPUT_SHAPE_UNSUPPORTED, "reduced") in [
        (issue.code, issue.operation_id) for issue in summed.issues
    ]
    assert summed.workflow is None
    assert mean.ok, mean.issues
    assert mean.workflow is not None
    assert mean.workflow.steps[-1].args["aggregation"] == "mean"


@pytest.mark.parametrize("verb", ["compare", "share_of"])
@pytest.mark.parametrize("rates", ["one", "both"])
def test_a_quotient_pairs_with_another_quotient_and_no_measured_side(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    verb: str,
    rates: str,
) -> None:
    # Kenya's debt service per head beside its exports, measured or per head.
    # A composed unit equals no source's own, so the measured pairing is
    # refused on its shape, and never as a share whose units differ, whose
    # repair is the quotient one side already is. The plan's own pairing
    # reads the two measured series, since `Plan` refuses the same sides.
    requirements, translation = _per_head(requirement)
    exports = requirement(id="exports", measure="exports of goods and services")
    exports_per_head = QuotientRequirement(
        id="exports_per_head",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="exports"),
        denominator=RequirementSide(input_id="population"),
    )
    divide_exports = QuotientOfOperation(
        id="exports_per_head",
        requirement_id="exports_per_head",
        numerator=Side(input="sold"),
        denominator=Side(input="people"),
    )
    plan_sides = (
        ("per_head", "exports_per_head") if rates == "both" else ("annual_debt_service", "exports")
    )
    second = "exports_per_head" if rates == "both" else "sold"
    paired: EvidenceRequirement
    pairing: Operation
    if verb == "compare":
        paired = ComparisonRequirement(
            id="paired",
            decision_ids=["measure"],
            minuend=RequirementSide(input_id=plan_sides[1]),
            subtrahend=RequirementSide(input_id=plan_sides[0]),
        )
        pairing = CompareOperation(
            id="paired",
            requirement_id="paired",
            left=Side(input="per_head"),
            right=Side(input=second),
        )
    else:
        paired = ShareOfRequirement(
            id="paired",
            decision_ids=["measure"],
            numerator=RequirementSide(input_id=plan_sides[0]),
            denominator=RequirementSide(input_id=plan_sides[1]),
        )
        pairing = ShareOfOperation(
            id="paired",
            requirement_id="paired",
            numerator=Side(input="per_head"),
            denominator=Side(input=second),
        )

    result = build(
        _draft([decision()], [*requirements, exports, exports_per_head, paired]),
        _translation(
            *translation.operations,
            _retrieve(id="sold", requirement_id="exports", spec_id=_SPEC_THIRD),
            divide_exports,
            pairing,
            terminal=["paired"] if rates == "both" else ["paired", "exports_per_head"],
        ),
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid")),
            "population": source(spec_id=SPEC_OTHER, **_pinned("Count_Person", {"unit_ref": None})),
            "exports": source(spec_id=_SPEC_THIRD, **_pinned("Exports")),
        },
    )

    if rates == "both":
        assert result.ok, result.issues
    else:
        # The operation also reads other inputs than its requirement states.
        # The unit check reports the pair as two different units for a share
        # as for a comparison.
        assert [(issue.code, issue.operation_id) for issue in result.issues] == [
            (Code.OPERATION_MISMATCH, "paired"),
            (Code.INPUT_SHAPE_UNSUPPORTED, "paired"),
            (Code.FRAME_UNITS_DIFFER, "paired"),
        ]
        assert result.workflow is None


# --- Two keyed sides and the entities they hold in common --------------------------


def _keyed_over(
    verb: str, source: SourceFactory, *, numerator: Sequence[str], denominator: Sequence[str]
) -> tuple[list[EvidenceRequirement], Translation, dict[str, SelectedSource]]:
    """`_per_recipient`, keyed on both sides, each source resolving only the countries its side names."""
    requirements, translation, discovered = _per_recipient(
        verb, source, named=numerator, whole_named=denominator
    )
    for requirement_id, names in (("aid", numerator), ("whole", denominator)):
        held = discovered[requirement_id]
        discovered[requirement_id] = held.model_copy(
            update={"entities": tuple(e for e in held.entities if e.label in names)}
        )
    return requirements, translation, discovered


@pytest.mark.parametrize("verb", ["quotient_of", "share_of"])
def test_two_keyed_sides_holding_no_entity_in_common_are_keys_disjoint(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    verb: str,
) -> None:
    # Kenya's aid keyed against Uganda's counterpart: no key has an entry on
    # the other side, so the division would pair nothing.
    requirements, translation, discovered = _keyed_over(
        verb, source, numerator=("Kenya",), denominator=("Uganda",)
    )

    result = build(_draft([decision()], requirements), translation, discovered=discovered)

    assert [(issue.code, issue.operation_id) for issue in result.issues] == [
        (Code.KEYS_DISJOINT, "divided")
    ]
    assert result.workflow is None


@pytest.mark.parametrize("verb", ["quotient_of", "share_of"])
def test_two_keyed_sides_holding_one_entity_in_common_compile(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    verb: str,
) -> None:
    requirements, translation, discovered = _keyed_over(
        verb, source, numerator=("Kenya", "Uganda", "Tanzania"), denominator=("Kenya",)
    )

    result = build(_draft([decision()], requirements), translation, discovered=discovered)

    assert result.ok, result.issues


@pytest.mark.parametrize(
    ("reader", "compiles"),
    [
        pytest.param("sum", False, id="summed"),
        pytest.param("mean", True, id="averaged"),
        pytest.param("quotient_of", False, id="divided-again"),
        pytest.param("compare", False, id="beside-a-measures-change"),
        pytest.param("share_of", False, id="over-a-measures-change"),
        pytest.param("compare_two", True, id="beside-anothers-change"),
    ],
)
def test_an_absolute_change_in_a_quotient_reads_as_the_quotient_does(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
    reader: str,
    compiles: bool,
) -> None:
    # The change in aid per head from 2015 to 2024 is still in dollars per
    # person, so it sums, divides and pairs as the quotient itself does. Where
    # `Plan` refuses the reading, the plan's own requirement reads the change
    # in the plain measure, and the operation alone reads the quotient's.
    requirements, translation, discovered = _over_places(
        "quotient_of",
        source,
        numerator_role="recipient",
        keys={"axis": "recipient", "denominator_axis": "country"},
    )

    def growth(name: str, requirement_input: str, operation_input: str) -> tuple[Any, Any]:
        fields: dict[str, Any] = {
            "id": name,
            "change": GrowthChange.ABSOLUTE,
            "window_start": 2015,
            "window_end": 2024,
        }
        return (
            GrowthRequirement(decision_ids=["measure"], input_id=requirement_input, **fields),
            GrowthOperation(requirement_id=name, input=operation_input, **fields),
        )

    grew_req, grew = growth("grew", "divided", "divided")
    plain_req, plain = growth("plain", "measured", "fetch_measured")
    whole_req, whole = growth("whole_grew", "whole", "fetch_whole")
    plan_reads = "grew" if compiles else "plain"
    kenya, uganda = "Kenya", "Uganda"
    reading_req: EvidenceRequirement
    reading: Operation
    if reader in ("sum", "mean"):
        fields: dict[str, Any] = {
            "id": "reading",
            "reduction": Reduction(reader),
            "group_by": (GroupBy.PERIOD,),
        }
        reading_req = AggregateRequirement(decision_ids=["measure"], input_id=plan_reads, **fields)
        reading = AggregateOperation(requirement_id="reading", input="grew", **fields)
    elif reader == "quotient_of":
        reading_req = QuotientRequirement(
            id="reading",
            decision_ids=["measure"],
            numerator=RequirementSide(input_id=plan_reads, entity=kenya),
            denominator=RequirementSide(input_id="whole_grew", entity=kenya),
        )
        reading = QuotientOfOperation(
            id="reading",
            requirement_id="reading",
            numerator=Side(input="grew", entity=kenya),
            denominator=Side(input="whole_grew", entity=kenya),
        )
    elif reader == "share_of":
        reading_req = ShareOfRequirement(
            id="reading",
            decision_ids=["measure"],
            numerator=RequirementSide(input_id=plan_reads, entity=kenya),
            denominator=RequirementSide(input_id="plain", entity=uganda),
        )
        reading = ShareOfOperation(
            id="reading",
            requirement_id="reading",
            numerator=Side(input="grew", entity=kenya),
            denominator=Side(input="plain", entity=uganda),
        )
    else:
        other = "grew" if reader == "compare_two" else "plain"
        reading_req = ComparisonRequirement(
            id="reading",
            decision_ids=["measure"],
            minuend=RequirementSide(input_id=other, entity=uganda),
            subtrahend=RequirementSide(input_id=plan_reads, entity=kenya),
        )
        reading = CompareOperation(
            id="reading",
            requirement_id="reading",
            left=Side(input="grew", entity=kenya),
            right=Side(input=other, entity=uganda),
        )

    result = build(
        _draft(
            [decision()],
            [*requirements, grew_req, plain_req, whole_req, reading_req],
            answer_mode=AnswerMode.SERIES,
        ),
        _translation(
            *translation.operations,
            grew,
            plain,
            whole,
            reading,
            terminal=["reading", "grew", "plain", "whole_grew"],
        ),
        discovered=discovered,
    )

    if compiles:
        assert result.ok, result.issues
    else:
        assert (Code.INPUT_SHAPE_UNSUPPORTED, "reading") in [
            (issue.code, issue.operation_id) for issue in result.issues
        ]
        assert Code.SHARE_UNITS_DIFFER not in _codes(result)
        assert result.workflow is None


def test_keys_named_apart_still_pair_when_both_sources_hold_every_member(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # The numerator's requirement names Kenya and the denominator's Uganda,
    # and each source resolves all three countries: a retrieval writes no
    # scope, so both frames hold all three and every key pairs.
    requirements, translation, discovered = _per_recipient(
        "quotient_of", source, named=("Kenya",), whole_named=("Uganda",)
    )

    result = build(_draft([decision()], requirements), translation, discovered=discovered)

    assert result.ok, result.issues


def test_a_wider_source_on_one_side_still_shares_no_key_with_the_other(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # The aid source resolves Tanzania beside the Kenya its requirement
    # names, and the population source Uganda alone: neither of the
    # numerator's two keys has an entry on the other side.
    requirements, translation, discovered = _keyed_over(
        "quotient_of", source, numerator=("Kenya", "Tanzania"), denominator=("Uganda",)
    )
    aid = requirements[0]
    assert isinstance(aid, DatasetRequirement)
    requirements[0] = aid.model_copy(update={"entities": aid.entities[:1]})

    result = build(_draft([decision()], requirements), translation, discovered=discovered)

    assert [(issue.code, issue.operation_id) for issue in result.issues] == [
        (Code.KEYS_DISJOINT, "divided")
    ]


# --- Two sides in composed units ---------------------------------------------------


def _two_per_head_figures(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    *,
    verb: str,
    second: tuple[str, str],
    gdp_unit: str,
    grown: bool = False,
) -> tuple[Plan, Translation, dict[str, SelectedSource]]:
    """Kenya's debt service per head paired by `verb` with a second quotient.

    `second` is the numerator and denominator requirement of the second
    quotient, among debt service in `usd`, GDP in `gdp_unit` and a unit-less
    population. `grown` reads each quotient through an absolute growth.
    """
    requirements, translation = _per_head(requirement)
    gdp = requirement(id="gdp", measure="gross domestic product", unit=None)
    reads = {"annual_debt_service": "debt", "population": "people", "gdp": "output"}
    other_req = QuotientRequirement(
        id="other",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id=second[0]),
        denominator=RequirementSide(input_id=second[1]),
    )
    other = QuotientOfOperation(
        id="other",
        requirement_id="other",
        numerator=Side(input=reads[second[0]]),
        denominator=Side(input=reads[second[1]]),
    )
    derived: list[EvidenceRequirement] = [other_req]
    operations: list[Operation] = [
        _retrieve(id="output", requirement_id="gdp", spec_id=_SPEC_THIRD),
        other,
    ]
    sides = ["per_head", "other"]
    if grown:
        change: dict[str, Any] = {
            "window_start": 2015,
            "window_end": 2024,
            "change": GrowthChange.ABSOLUTE,
        }
        for side in sides:
            derived.append(
                GrowthRequirement(
                    id=f"{side}_change", decision_ids=["measure"], input_id=side, **change
                )
            )
            operations.append(
                GrowthOperation(
                    id=f"{side}_change", requirement_id=f"{side}_change", input=side, **change
                )
            )
        sides = [f"{side}_change" for side in sides]
    if verb == "compare":
        derived.append(
            ComparisonRequirement(
                id="paired",
                decision_ids=["measure"],
                minuend=RequirementSide(input_id=sides[1]),
                subtrahend=RequirementSide(input_id=sides[0]),
            )
        )
        operations.append(
            CompareOperation(
                id="paired",
                requirement_id="paired",
                left=Side(input=sides[0]),
                right=Side(input=sides[1]),
            )
        )
    else:
        derived.append(
            ShareOfRequirement(
                id="paired",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id=sides[0]),
                denominator=RequirementSide(input_id=sides[1]),
            )
        )
        operations.append(
            ShareOfOperation(
                id="paired",
                requirement_id="paired",
                numerator=Side(input=sides[0]),
                denominator=Side(input=sides[1]),
            )
        )
    discovered = {
        "annual_debt_service": source(**_pinned("DebtServicePaid")),
        "population": source(spec_id=SPEC_OTHER, **_pinned("Count_Person", {"unit_ref": None})),
        "gdp": source(spec_id=_SPEC_THIRD, **_pinned("GDP", {"unit_ref": gdp_unit})),
    }
    return (
        _draft([decision()], [*requirements, gdp, *derived]),
        _translation(*translation.operations, *operations, terminal=["paired"]),
        discovered,
    )


@pytest.mark.parametrize(
    ("second", "gdp_unit"),
    [
        pytest.param(("gdp", "population"), "Euro", id="another-currency-per-head"),
        pytest.param(("annual_debt_service", "gdp"), "usd", id="another-denominator"),
    ],
)
@pytest.mark.parametrize(
    ("verb", "grown"),
    [("compare", False), ("share_of", False), ("compare", True)],
    ids=["compare", "share_of", "compare-absolute-growths"],
)
def test_two_sides_in_different_composed_units_are_frame_units_differ(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    second: tuple[str, str],
    gdp_unit: str,
    verb: str,
    grown: bool,
) -> None:
    # Dollars per person against euros per person, or against dollars per
    # dollar: analysis-mcp pairs two slices only in one unit. A share over a
    # quotient is never referred to `quotient_of`, which takes no quotient.
    plan, translation, discovered = _two_per_head_figures(
        decision, requirement, source, verb=verb, second=second, gdp_unit=gdp_unit, grown=grown
    )

    result = build(plan, translation, discovered=discovered)

    assert [(issue.code, issue.operation_id) for issue in result.issues] == [
        (Code.FRAME_UNITS_DIFFER, "paired")
    ]
    assert result.workflow is None


@pytest.mark.parametrize("grown", [False, True], ids=["quotients", "absolute-growths"])
def test_two_sides_in_one_composed_unit_compare(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    grown: bool,
) -> None:
    # Debt service per head beside GDP per head, both in dollars per person.
    plan, translation, discovered = _two_per_head_figures(
        decision,
        requirement,
        source,
        verb="compare",
        second=("gdp", "population"),
        gdp_unit="usd",
        grown=grown,
    )

    result = build(plan, translation, discovered=discovered)

    assert result.ok, result.issues
    assert result.workflow is not None
    step = result.workflow.steps[-1]
    assert (step.id, step.tool.name, step.args) == ("paired", "compare", {})


# --- A place dimension whose entities state no role --------------------------------


def _two_places(source: SourceFactory) -> tuple[DatasetRequirement, SelectedSource]:
    """Kenya's and Uganda's population, the two named with no role and held on `observationAbout`."""
    population = DatasetRequirement(
        id="population",
        decision_ids=["measure"],
        measure="population",
        entities=[Entity(name="Kenya"), Entity(name="Uganda")],
        period=Period(start=2015, end=2024),
    )
    held = source(
        **_pinned(
            "Count_Person",
            {"entities": _east_africa("observationAbout")[:2], "unit_ref": None},
        )
    )
    return population, held


def test_an_axis_referral_names_a_role_less_place_column_by_the_place_phrase(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # The planner keys on what the referral names, and `Plan` takes
    # "country" for a place dimension and refuses the literal column.
    population, held = _two_places(source)
    gdp = population.model_copy(update={"id": "gdp", "measure": "gross domestic product"})
    per_head = QuotientRequirement(
        id="per_head",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="gdp"),
        denominator=RequirementSide(input_id="population"),
    )

    result = build(
        _draft([decision()], [gdp, population, per_head]),
        _translation(
            RetrieveOperation(id="output", requirement_id="gdp", spec_id=SPEC_OTHER),
            RetrieveOperation(id="people", requirement_id="population", spec_id=SPEC_KENYA),
            QuotientOfOperation(
                id="per_head",
                requirement_id="per_head",
                numerator=Side(input="output"),
                denominator=Side(input="people"),
            ),
            terminal=["per_head"],
        ),
        discovered={
            "population": held,
            "gdp": held.model_copy(
                update={"spec_id": SPEC_OTHER, "unit_ref": "usd"} | _pinned("GDP", {})
            ),
        },
    )

    (reason,) = [
        issue.reason for issue in result.issues if issue.code is Code.QUOTIENT_AXIS_REQUIRED
    ]
    assert "['country']" in reason
    assert "observationAbout" not in reason


def test_a_filter_names_role_less_places_by_a_place_word(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    population, held = _two_places(source)
    predicates = (EntityIn(names=("Kenya",), role="country"),)

    result = build(
        _draft(
            [decision()],
            [
                population,
                FilterRequirement(
                    id="kenya",
                    decision_ids=["measure"],
                    input_id="population",
                    predicates=predicates,
                ),
            ],
        ),
        _translation(
            RetrieveOperation(id="people", requirement_id="population", spec_id=SPEC_KENYA),
            FilterOperation(
                id="kenya", requirement_id="kenya", input="people", predicates=predicates
            ),
            terminal=["kenya"],
        ),
        discovered={"population": held},
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    assert result.workflow.steps[-1].args == {
        "predicates": [
            {"kind": "category_match", "column": "observationAbout", "values": ["country/KEN"]}
        ]
    }


def test_a_filter_naming_role_less_places_by_a_place_word_narrows_their_column(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    source: SourceFactory,
) -> None:
    # Kenya and Uganda of a source that also resolves Tanzania. The filter
    # names the place column by a place word, and the total over what it
    # kept pools no place the plan left unnamed.
    places = DatasetRequirement(
        id="places",
        decision_ids=["measure"],
        measure="aid received",
        entities=[Entity(name="Kenya"), Entity(name="Uganda")],
        period=Period(start=2015, end=2024),
    )
    predicates = (EntityIn(names=("Kenya", "Uganda"), role="country"),)
    kept_req = FilterRequirement(
        id="kept", decision_ids=["measure"], input_id="places", predicates=predicates
    )
    total_fields: dict[str, Any] = {
        "id": "total",
        "reduction": Reduction.SUM,
        "group_by": (GroupBy.PERIOD,),
    }
    total_req = AggregateRequirement(decision_ids=["measure"], input_id="kept", **total_fields)

    result = build(
        _draft([decision()], [places, kept_req, total_req]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="places", spec_id=SPEC_KENYA),
            FilterOperation(id="kept", requirement_id="kept", input="fetch", predicates=predicates),
            AggregateOperation(requirement_id="total", input="kept", **total_fields),
            terminal=["total"],
        ),
        discovered={
            "places": source(**_pinned("Measured", {"entities": _east_africa("observationAbout")}))
        },
    )

    assert result.ok, result.issues


# --- A share or a growth rate set against another side -------------------------------

_SPEC_FOURTH = "spec_" + "d" * 32
_SPEC_FIFTH = "spec_" + "e" * 32


@pytest.mark.parametrize(
    ("left", "right", "published_unit", "issues"),
    [
        pytest.param(
            "of_gdp",
            "output",
            None,
            [(Code.FRAME_UNIT_UNBOUND, "again", "gdp")],
            id="compared-with-a-side-in-dollars",
        ),
        pytest.param(
            "of_gdp",
            "published",
            PERCENT_UNIT,
            [],
            id="compared-with-a-published-share",
        ),
        pytest.param(
            "share_change",
            "gdp_growth",
            None,
            [(Code.FRAME_UNIT_UNBOUND, "again", None)],
            id="change-in-a-share-compared-with-a-relative-growth",
        ),
        pytest.param(
            "gdp_growth",
            "published_change",
            PERCENT_UNIT,
            [(Code.FRAME_UNIT_UNBOUND, "again", None)],
            id="relative-growth-compared-with-a-change-in-a-published-per-cent",
        ),
        pytest.param(
            "share_change",
            "published_change",
            PERCENT_UNIT,
            [],
            id="change-in-a-share-compared-with-a-change-in-a-published-per-cent",
        ),
        pytest.param("gdp_growth", "exports_growth", None, [], id="two-relative-growths"),
        pytest.param(
            "exports_growth",
            "gdp_change",
            None,
            [(Code.FRAME_UNIT_UNBOUND, "again", None)],
            id="relative-growth-compared-with-a-change-in-dollars",
        ),
        pytest.param(
            "gdp_growth",
            "published_change",
            None,
            [(Code.FRAME_UNIT_UNBOUND, "again", None)],
            id="relative-growth-compared-with-a-change-in-a-unit-less-series",
        ),
    ],
)
def test_a_share_pairs_only_with_another_side_in_percent(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    left: str,
    right: str,
    published_unit: str | None,
    issues: list[tuple[Code, str, str | None]],
) -> None:
    # Kenya's debt service as a share of its GDP is in per cent, and so is
    # its change in percentage points. It compares with a published series in
    # per cent as it stands. Plan validation refuses it as a share_of side
    # (`harness.plan.shapes.rules.rejects`). Against
    # GDP in dollars or a unit-less count analysis-mcp refuses the units, and
    # `quotient_of` takes no ratio, so no operation computes the pair; the
    # issue names the side a source in per cent would clear. A relative
    # growth is a fraction in RelativeChange, a unit only growth writes, and
    # pairs only with another growth: against a share, a change of one, a
    # series in a unit or a unit-less series analysis-mcp refuses the units
    # (`cross_frame_unit_mismatch`, `cross_frame_unit_unbound`), and since no
    # source declares RelativeChange the issue names no requirement.
    requirement_of = {"output": "gdp"}
    gdp = requirement(id="gdp", measure="gross domestic product")
    exports = requirement(id="exports", measure="exports of goods and services")
    published = requirement(id="published", measure="debt service as a share of exports")
    window = {"window_start": 2015, "window_end": 2023}
    growths = {
        "share_change": ("of_gdp", "of_gdp", GrowthChange.ABSOLUTE),
        "gdp_growth": ("gdp", "output", GrowthChange.RELATIVE),
        "gdp_change": ("gdp", "output", GrowthChange.ABSOLUTE),
        "exports_growth": ("exports", "sold", GrowthChange.RELATIVE),
        "published_change": ("published", "published", GrowthChange.ABSOLUTE),
    }
    used = {left, right}
    if "published_change" in used:
        used.add("published")

    def share(share_id: str, numerator: str, denominator: str) -> EvidenceRequirement:
        return ShareOfRequirement(
            id=share_id,
            decision_ids=["measure"],
            numerator=RequirementSide(input_id=numerator),
            denominator=RequirementSide(input_id=denominator),
        )

    def divide(share_id: str, numerator: str, denominator: str) -> Operation:
        return ShareOfOperation(
            id=share_id,
            requirement_id=share_id,
            numerator=Side(input=numerator),
            denominator=Side(input=denominator),
        )

    left_req, right_req = (requirement_of.get(side, side) for side in (left, right))
    result = build(
        _draft(
            [decision()],
            [
                requirement(),
                gdp,
                exports,
                *([published] if "published" in used else []),
                share("of_gdp", "annual_debt_service", "gdp"),
                share("other_share", "exports", "gdp"),
                *(
                    GrowthRequirement(
                        id=growth_id,
                        decision_ids=["measure"],
                        input_id=input_req,
                        change=change,
                        **window,
                    )
                    for growth_id, (input_req, _, change) in growths.items()
                    if growth_id in used
                ),
                ComparisonRequirement(
                    id="again",
                    decision_ids=["measure"],
                    minuend=RequirementSide(input_id=right_req),
                    subtrahend=RequirementSide(input_id=left_req),
                ),
            ],
        ),
        _translation(
            _retrieve(),
            _retrieve(id="output", requirement_id="gdp", spec_id=SPEC_OTHER),
            _retrieve(id="sold", requirement_id="exports", spec_id=_SPEC_THIRD),
            *(
                [_retrieve(id="published", requirement_id="published", spec_id=_SPEC_FOURTH)]
                if "published" in used
                else []
            ),
            divide("of_gdp", "debt", "output"),
            divide("other_share", "sold", "output"),
            *(
                GrowthOperation(
                    id=growth_id,
                    requirement_id=growth_id,
                    input=input_op,
                    change=change,
                    **window,
                )
                for growth_id, (_, input_op, change) in growths.items()
                if growth_id in used
            ),
            CompareOperation(
                id="again",
                requirement_id="again",
                left=Side(input=left),
                right=Side(input=right),
            ),
            terminal=["again", "other_share", "of_gdp"],
        ),
        discovered={
            "annual_debt_service": source(**_pinned("DebtServicePaid")),
            "gdp": source(spec_id=SPEC_OTHER, **_pinned("GDP")),
            "exports": source(spec_id=_SPEC_THIRD, **_pinned("Exports")),
            **(
                {
                    "published": source(
                        spec_id=_SPEC_FOURTH,
                        **_pinned("DebtServiceShareOfExports", {"unit_ref": published_unit}),
                    )
                }
                if "published" in used
                else {}
            ),
        },
    )

    assert [
        (issue.code, issue.operation_id, issue.requirement_id) for issue in result.issues
    ] == issues
    assert result.ok == (not issues)


# G7 aid, read on the donor side as the G7's published total.
_G7 = ResolvedEntity(role="origin", ref="GroupOfSeven", label="G7")
_G7_GROUP = ResolvedGroup(role="origin", label="G7", total="GroupOfSeven")
_KENYA = ResolvedEntity(role="destination", ref="country/KEN", label="Kenya")
# Africa read as the total the DAC publishes for it, listing its member countries.
_AFRICA = ResolvedEntity(role="destination", ref="DACAfrica", label="Africa")
_AFRICA_GROUP = ResolvedGroup(
    role="destination",
    label="Africa",
    total="DACAfrica",
    members=("country/ETH", "country/KEN", "country/NGA"),
)


def _flow_source(
    source: SourceFactory,
    spec_id: str,
    *,
    recipients: Sequence[ResolvedEntity],
    groups: Sequence[ResolvedGroup] = (),
    axes_read: bool = True,
) -> SelectedSource:
    """G7 aid to `recipients`, the parties the source binds on `destination` (none
    where it leaves the side open), with `groups` its named sets there. Its open
    entity axes are unread (`None`) where `axes_read` is false, as on a source
    recorded without them."""
    entities = {"origin": [_G7.ref]}
    if recipients:
        entities["destination"] = [entity.ref for entity in recipients]
    return source(
        spec_id=spec_id,
        sentence="official development assistance from the G7",
        entities=(_G7, *recipients),
        groups=(_G7_GROUP, *groups),
        identity={"entities": entities},
        open_entity_axes=None
        if not axes_read
        else ()
        if recipients
        else (OpenEntityAxis(column="destination", member_count=150),),
    )


@pytest.mark.parametrize(
    ("part", "whole", "codes"),
    [
        pytest.param(
            ("Africa", [_AFRICA], [_AFRICA_GROUP]),
            (
                Entity(name="developing countries (DAC)", role="recipient", members=True),
                [
                    ResolvedEntity(role="destination", ref="country/USA", label="United States"),
                    ResolvedEntity(role="destination", ref="country/DEU", label="Germany"),
                ],
                [
                    ResolvedGroup(
                        role="destination",
                        label="developing countries (DAC)",
                        ref="groups/OECD.DAC",
                        members=("country/USA", "country/DEU"),
                    )
                ],
            ),
            [Code.SHARE_PART_OUTSIDE_WHOLE],
            id="africa-over-dac-members",
        ),
        pytest.param(
            ("Africa", [_AFRICA], []),
            (
                Entity(name="developing countries (DAC)", role="recipient", members=True),
                [
                    ResolvedEntity(role="destination", ref="country/USA", label="United States"),
                    ResolvedEntity(role="destination", ref="country/DEU", label="Germany"),
                ],
                [
                    ResolvedGroup(
                        role="destination",
                        label="developing countries (DAC)",
                        ref="groups/OECD.DAC",
                        members=("country/USA", "country/DEU"),
                    )
                ],
            ),
            [],
            id="africa-stating-no-set-over-dac-members",
        ),
        pytest.param(
            ("Africa", [_AFRICA], [_AFRICA_GROUP]),
            (
                Entity(name="developing countries (DAC)", role="recipient"),
                [
                    ResolvedEntity(
                        role="destination",
                        ref="DACDevelopingCountries",
                        label="developing countries (DAC)",
                    )
                ],
                [
                    ResolvedGroup(
                        role="destination",
                        label="developing countries (DAC)",
                        ref="DACDevelopingCountries",
                        total="DACDevelopingCountries",
                    )
                ],
            ),
            [],
            id="africa-over-developing-countries-total",
        ),
        pytest.param(
            ("Kenya", [_KENYA], []),
            (Entity(name="Africa", role="recipient"), [_AFRICA], [_AFRICA_GROUP]),
            [],
            id="kenya-over-its-region",
        ),
        pytest.param(
            ("Kenya", [_KENYA], []),
            (None, [], []),
            [],
            id="kenya-over-every-recipient",
        ),
    ],
)
def test_a_share_divides_by_a_whole_that_holds_its_part(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
    part: tuple[str, list[ResolvedEntity], list[ResolvedGroup]],
    whole: tuple[Entity | None, list[ResolvedEntity], list[ResolvedGroup]],
    codes: list[Code],
) -> None:
    """G7 aid to a recipient as a share of G7 aid to a whole. G7 aid to Africa over G7
    aid to the DAC's member countries, the plan a `scope_repair` naming the DAC's
    member countries leads the planner to, divides by a whole that holds no African
    country, so it is refused. Where the part binds Africa's total with no named set
    listing its members, nothing shows what it holds, so it is not refused. Over the
    developing countries' total, Kenya over Africa's total, and Kenya over every
    recipient each hold their part."""
    recipient, part_entities, part_groups = part
    whole_entity, whole_entities, whole_groups = whole
    g7 = Entity(name="G7", role="donor")
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[g7, Entity(name=recipient, role="recipient")],
    )
    total = requirement(
        id="total",
        measure="official development assistance",
        entities=[g7] if whole_entity is None else [g7, whole_entity],
        across=("recipient",) if whole_entity is None else (),
    )
    summed = derived_requirement(id="summed", input_id="total")
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="summed"),
    )
    plan = _draft([decision()], [aid, total, summed, share])

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            _aggregate(id="summed", requirement_id="summed", input="fetch_total"),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input="summed"),
            ),
            terminal=["share"],
        ),
        discovered={
            "aid": _flow_source(source, SPEC_KENYA, recipients=part_entities, groups=part_groups),
            "total": _flow_source(
                source, SPEC_OTHER, recipients=whole_entities, groups=whole_groups
            ),
        },
    )

    assert _codes(result) == codes


@pytest.mark.parametrize("declared", [True, False], ids=["search-derived", "planner-pinned"])
def test_a_share_over_the_whole_search_derived_is_not_checked_again(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    declared: bool,
) -> None:
    """G7 aid to Africa over a total whose source holds the DAC's member countries,
    which hold no African country. Where the total is the whole Search derived from the
    part (`whole_of`), Search has already found it holds the part, so the compiler does
    not check it again; a total the planner pinned is refused."""
    g7 = Entity(name="G7", role="donor")
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[g7, Entity(name="Africa", role="recipient")],
    )
    total = requirement(
        id="total",
        measure="official development assistance",
        entities=[]
        if declared
        else [g7, Entity(name="developing countries (DAC)", role="recipient", members=True)],
        whole_of=WholeOf(part="aid", axis="recipient") if declared else None,
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="total"),
    )
    members = [
        ResolvedEntity(role="destination", ref="country/USA", label="United States"),
        ResolvedEntity(role="destination", ref="country/DEU", label="Germany"),
    ]
    dac = ResolvedGroup(
        role="destination", label="developing countries (DAC)", ref="groups/OECD.DAC"
    )

    result = build(
        _draft([decision()], [aid, total, share]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input="fetch_total"),
            ),
            terminal=["share"],
        ),
        discovered={
            "aid": _flow_source(source, SPEC_KENYA, recipients=[_AFRICA], groups=[_AFRICA_GROUP]),
            "total": _flow_source(source, SPEC_OTHER, recipients=members, groups=[dac]),
        },
    )

    assert (Code.SHARE_PART_OUTSIDE_WHOLE in _codes(result)) is not declared, result.issues


def test_a_share_reading_a_copy_of_its_part_is_over_the_whole_of_that_copy(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: Callable[..., Any],
    source: SourceFactory,
) -> None:
    """Aid to Africa by year, beside its share of the whole Search derived from it, with a
    copy of the aid for the share (`Plan.share_copies`). The whole holds the copy, as it
    holds the aid, though its source's countries do not say so."""
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[Entity(name="G7", role="donor"), Entity(name="Africa", role="recipient")],
    )
    total = requirement(
        id="total",
        measure="official development assistance",
        entities=[],
        whole_of=WholeOf(part="aid", axis="recipient"),
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="total"),
    )
    shown = derived_requirement(id="by_year", input_id="aid")
    plan = with_share_copies(_draft([decision()], [aid, total, share, shown]), ["aid"])
    ((copy_id, _),) = [(copy.copy_id, copy.origin_id) for copy in plan.share_copies]
    of_aid = _flow_source(source, SPEC_KENYA, recipients=[_AFRICA], groups=[_AFRICA_GROUP])
    of_total = _flow_source(
        source,
        SPEC_OTHER,
        recipients=[ResolvedEntity(role="destination", ref="country/DEU", label="Germany")],
        groups=[
            ResolvedGroup(
                role="destination", label="developing countries (DAC)", ref="groups/OECD.DAC"
            )
        ],
    )

    result = build(
        plan,
        build_translation(plan, {"aid": SPEC_KENYA, copy_id: SPEC_KENYA, "total": SPEC_OTHER}),
        discovered={"aid": of_aid, copy_id: of_aid, "total": of_total},
    )

    assert Code.SHARE_PART_OUTSIDE_WHOLE not in _codes(result), result.issues


@pytest.mark.parametrize("one", [None, "France"], ids=["every-donor-kept", "narrowed-to-france"])
def test_a_share_over_a_derived_whole_narrowed_to_one_party_is_checked(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    one: str | None,
) -> None:
    """US and French aid to Kenya over its whole over every recipient, the aid of both to
    developing countries. Search found the whole holds the part, so the compiler does not
    check it again; a denominator narrowed to France is no longer that whole, and
    holds no US aid, so the share is refused."""
    donors = [Entity(name="United States", role="donor"), Entity(name="France", role="donor")]
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[*donors, Entity(name="Kenya", role="recipient")],
    )
    total = requirement(
        id="total",
        measure="official development assistance",
        entities=[],
        whole_of=WholeOf(part="aid", axis="recipient"),
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="total", entity=one),
    )
    usa = ResolvedEntity(role="origin", ref="country/USA", label="United States")
    fra = ResolvedEntity(role="origin", ref="country/FRA", label="France")
    developing = ResolvedEntity(
        role="destination", ref="DACDevelopingCountries", label="developing countries (DAC)"
    )

    def flows(spec_id: str, recipient: ResolvedEntity) -> SelectedSource:
        return source(
            spec_id=spec_id,
            sentence="official development assistance",
            entities=(usa, fra, recipient),
            identity={"entities": {"origin": [usa.ref, fra.ref], "destination": [recipient.ref]}},
            open_entity_axes=(),
        )

    result = build(
        _draft([decision()], [aid, total, share]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input="fetch_total", entity=one),
            ),
            terminal=["share"],
        ),
        discovered={"aid": flows(SPEC_KENYA, _KENYA), "total": flows(SPEC_OTHER, developing)},
    )

    assert (Code.SHARE_PART_OUTSIDE_WHOLE in _codes(result)) is (one is not None), result.issues


@pytest.mark.parametrize("without", [(), ("United States",)], ids=["whole", "without-the-us"])
def test_a_donor_is_no_share_of_a_total_leaving_it_out(
    build: Any,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    without: tuple[str, ...],
) -> None:
    """US aid is a share of the total of US and French aid, and none of that total
    without the United States, though both read one source."""
    donors = [Entity(name="United States", role="donor"), Entity(name="France", role="donor")]
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[*donors, Entity(name="Kenya", role="recipient")],
    )
    left_out = tuple(LeftOut(name=name, role="donor") for name in without)
    rest = AggregateRequirement(
        id="rest",
        decision_ids=["measure"],
        input_id="aid",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
        without=left_out,
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid", entity="United States"),
        denominator=RequirementSide(input_id="rest"),
    )
    usa = ResolvedEntity(role="origin", ref="country/USA", label="United States")
    fra = ResolvedEntity(role="origin", ref="country/FRA", label="France")

    result = build(
        _draft([decision()], [aid, rest, share]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            _aggregate(id="rest", requirement_id="rest", input="fetch", without=left_out),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch", entity="United States"),
                denominator=Side(input="rest"),
            ),
            terminal=["share"],
        ),
        discovered={
            "aid": source(
                spec_id=SPEC_KENYA,
                sentence="official development assistance",
                entities=(usa, fra, _KENYA),
                identity={"entities": {"origin": [usa.ref, fra.ref], "destination": [_KENYA.ref]}},
                open_entity_axes=(),
            )
        },
    )

    assert _codes(result) == ([Code.SHARE_PART_OUTSIDE_WHOLE] if without else [])


_G7_NODE = LeftOutNode(
    name="G7", role="donor", ref="groups/G7", group=True, members=("country/USA", "country/FRA")
)
_DONOR_REFS = {
    "United States": "country/USA",
    "France": "country/FRA",
    "Norway": "country/NOR",
}


def _left_out_share(
    requirement: RequirementFactory,
    source: SourceFactory,
    *,
    part: Sequence[str],
    kept: Sequence[str],
    gone: Sequence[LeftOutNode],
    left: Sequence[LeftOutNode],
) -> tuple[list[EvidenceRequirement], list[Operation], dict[str, SelectedSource]]:
    """The share of the sum of a read of donors `part` (every donor for none), narrowed to
    `kept` where it names any, without `gone`, over every donor's aid without `left`."""

    def read(rid: str, names: Sequence[str], nodes: Sequence[LeftOutNode]) -> None:
        donors = [Entity(name=name, role="donor") for name in names]
        requirements.append(
            requirement(
                id=rid,
                measure="official development assistance",
                entities=[*donors, Entity(name="Kenya", role="recipient")],
                across=() if names else ("donor",),
            )
        )
        refs = [_DONOR_REFS[name] for name in names]
        found[rid] = source(
            spec_id=SPEC_KENYA if names else SPEC_OTHER,
            sentence="official development assistance",
            entities=(
                *(
                    ResolvedEntity(role="origin", ref=ref, label=name)
                    for name, ref in zip(names, refs, strict=True)
                ),
                _KENYA,
            ),
            identity={
                "entities": {"destination": [_KENYA.ref]} | ({"origin": refs} if refs else {})
            },
            open_entity_axes=() if names else (OpenEntityAxis(column="origin", member_count=30),),
            left_out_nodes=tuple(nodes),
        )
        operations.append(
            RetrieveOperation(id=f"fetch_{rid}", requirement_id=rid, spec_id=found[rid].spec_id)
        )

    def total(rid: str, reads: str, input_op: str, nodes: Sequence[LeftOutNode]) -> None:
        without = tuple(LeftOut(name=node.name, role=node.role) for node in nodes)
        requirements.append(
            AggregateRequirement(
                id=rid,
                decision_ids=["measure"],
                input_id=reads,
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
                without=without,
            )
        )
        operations.append(_aggregate(id=rid, requirement_id=rid, input=input_op, without=without))

    requirements: list[EvidenceRequirement] = []
    operations: list[Operation] = []
    found: dict[str, SelectedSource] = {}
    read("some", part, gone)
    reads, input_op = "some", "fetch_some"
    if kept:
        predicates = (EntityIn(names=tuple(kept), role="donor"),)
        requirements.append(
            FilterRequirement(
                id="keep", decision_ids=["measure"], input_id="some", predicates=predicates
            )
        )
        operations.append(
            FilterOperation(
                id="keep", requirement_id="keep", input="fetch_some", predicates=predicates
            )
        )
        reads = input_op = "keep"
    total("part", reads, input_op, gone)
    read("all", (), left)
    total("whole", "all", "fetch_all", left)
    requirements.append(
        ShareOfRequirement(
            id="share",
            decision_ids=["measure"],
            numerator=RequirementSide(input_id="part"),
            denominator=RequirementSide(input_id="whole"),
        )
    )
    operations.append(
        ShareOfOperation(
            id="share",
            requirement_id="share",
            numerator=Side(input="part"),
            denominator=Side(input="whole"),
        )
    )
    return requirements, operations, found


_US_NODE = LeftOutNode(name="United States", role="donor", ref="country/USA")
_FRANCE_NODE = LeftOutNode(name="France", role="donor", ref="country/FRA")
_THREE = tuple(_DONOR_REFS)


@pytest.mark.parametrize(
    ("gone", "left"),
    [((), ()), ((_US_NODE,), ()), ((), (_US_NODE,)), ((_US_NODE,), (_US_NODE,))],
    ids=["neither", "part-only", "whole-only", "both"],
)
@pytest.mark.parametrize(
    ("part", "kept"),
    [((), ()), (_THREE, ()), (_THREE, ("United States", "France"))],
    ids=["open", "named", "filtered"],
)
def test_a_share_leaves_the_same_members_out_of_both_sides(
    build: Any,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    part: tuple[str, ...],
    kept: tuple[str, ...],
    gone: tuple[LeftOutNode, ...],
    left: tuple[LeftOutNode, ...],
) -> None:
    requirements, operations, found = _left_out_share(
        requirement, source, part=part, kept=kept, gone=gone, left=left
    )

    result = build(
        _draft([decision()], requirements),
        _translation(*operations, terminal=["share"]),
        discovered=found,
    )

    refused = bool(left) and not gone
    assert _codes(result) == ([Code.SHARE_PART_OUTSIDE_WHOLE] if refused else [])
    if refused:
        assert "United States" in result.issues[0].reason
        assert "leave the same members out of both sides" in result.issues[0].reason


@pytest.mark.parametrize(
    ("kept", "left", "code"),
    [
        ((_US_NODE,), (), None),
        ((_G7_NODE,), (), Code.UNKNOWN_ENTITY),
        ((LeftOutNode(name="Atlantis", role="donor", ref=None),), (), Code.MEMBER_UNKNOWN),
        ((_US_NODE, _FRANCE_NODE), (), Code.ENTITY_REQUIRED),
        ((_US_NODE,), (_US_NODE,), Code.SHARE_PART_OUTSIDE_WHOLE),
    ],
    ids=["a-donor", "a-group", "no-node", "several-donors", "a-donor-the-whole-leaves-out"],
)
@pytest.mark.parametrize("verb", ["share", "compare"])
def test_a_filter_keeps_members_of_an_open_side(
    build: Any,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    kept: tuple[LeftOutNode, ...],
    left: tuple[LeftOutNode, ...],
    code: Code | None,
    verb: str,
) -> None:
    """The members kept of a read of every donor, over or beside the total of the same read."""
    predicates = (MemberIn(members=tuple(LeftOut(name=n.name, role=n.role) for n in kept)),)
    without = tuple(LeftOut(name=node.name, role=node.role) for node in left)
    total = {"reduction": Reduction.SUM, "group_by": (GroupBy.PERIOD,), "without": without}
    step = {"decision_ids": ["measure"]}
    sides = {"numerator": "keep", "denominator": "all"}
    share = verb == "share"
    last = (
        ShareOfRequirement(
            id="last", **step, **{k: RequirementSide(input_id=v) for k, v in sides.items()}
        )
        if share
        else ComparisonRequirement(
            id="last",
            **step,
            minuend=RequirementSide(input_id="keep"),
            subtrahend=RequirementSide(input_id="all"),
        )
    )
    ran = (
        ShareOfOperation(
            id="last", requirement_id="last", **{k: Side(input=v) for k, v in sides.items()}
        )
        if share
        else CompareOperation(
            id="last", requirement_id="last", left=Side(input="all"), right=Side(input="keep")
        )
    )
    result = build(
        _draft(
            [decision()],
            [
                requirement(
                    id="aid",
                    measure="official development assistance",
                    entities=[Entity(name="Kenya", role="recipient")],
                    across=("donor",),
                ),
                FilterRequirement(id="keep", input_id="aid", predicates=predicates, **step),
                AggregateRequirement(id="all", input_id="aid", **total, **step),
                last,
            ],
        ),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            FilterOperation(id="keep", requirement_id="keep", input="fetch", predicates=predicates),
            _aggregate(id="all", requirement_id="all", input="fetch", without=without),
            ran,
            terminal=["last"],
        ),
        discovered={
            "aid": source(
                spec_id=SPEC_KENYA,
                sentence="official development assistance",
                entities=(_KENYA,),
                identity={"entities": {"destination": [_KENYA.ref]}},
                open_entity_axes=(OpenEntityAxis(column="origin", member_count=30),),
                left_out_nodes=tuple(dict.fromkeys((*kept, *left))),
            )
        },
    )

    # A donor beside a total without it is a comparison of two amounts.
    refused = code if share or code is not Code.SHARE_PART_OUTSIDE_WHOLE else None
    # A share says too that its axis would key the several donors.
    assert set(_codes(result)) - {Code.SHARE_AXIS_REQUIRED} == ({refused} if refused else set())


@pytest.mark.parametrize("verb", ["keep", "leave-out", "rank", "change", "list", "list-years"])
@pytest.mark.parametrize(
    ("reading", "open_roles", "code"),
    [
        (StatVarReading.SUM, None, Code.MEMBERS_NOT_READ),
        (StatVarReading.SUM, ["provider"], None),
        (StatVarReading.SEPARATE, None, None),
    ],
    ids=["summed-away", "open", "rows-as-listed"],
)
def test_a_step_reads_no_side_the_sum_beneath_it_drops(
    build: Any,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    reading: StatVarReading,
    open_roles: list[str] | None,
    code: Code | None,
    verb: str,
) -> None:
    """A dataset can list a row per donor while its definition states no provider. Read
    summed, its frame holds no donor to name, rank, compute a change of or list as the
    answer, whether the answer is the read or some of its years."""
    usa = LeftOut(name="United States", role="donor")
    keep = {"predicates": (MemberIn(members=(usa,)),)}
    rest = {"reduction": Reduction.SUM, "group_by": (GroupBy.PERIOD,), "without": (usa,)}
    stated = {"open_roles": open_roles} if open_roles else {}
    ran = {"id": "last", "requirement_id": "last", "input": "fetch"}
    step = {"id": "last", "decision_ids": ["measure"], "input_id": "aid"}
    years = {"window_start": 2016, "window_end": 2020}
    later = (PeriodThreshold(op="gte", year=2020),)
    steps: dict[str, tuple[Any, ...]] = {
        "list": (),
        "list-years": _filter_over("aid", id="last", predicates=later),
        "keep": (FilterRequirement(**step, **keep), FilterOperation(**ran, **keep)),
        "leave-out": (AggregateRequirement(**step, **rest), _aggregate(**ran, **rest)),
        "rank": _rank_over("aid", axis="donor", op_id="last", decision_ids=("measure",)),
        "change": (GrowthRequirement(**step, **years), GrowthOperation(**ran, **years)),
    }
    asked, operations = steps[verb][:1], steps[verb][1:]
    result = build(
        _draft(
            [decision()],
            [
                requirement(
                    id="aid",
                    measure="official development assistance",
                    entities=[Entity(name="Kenya", role="recipient")],
                    across=("donor",),
                    stat_vars=reading,
                ),
                *asked,
            ],
            answer_mode=AnswerMode.COMPUTED if asked else AnswerMode.SERIES,
        ),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            *operations,
            terminal=["last"] if operations else ["fetch"],
        ),
        discovered={
            "aid": source(
                spec_id=SPEC_KENYA,
                sentence="official development assistance",
                entities=(_KENYA,),
                identity=identity_v2.made(roles={"recipient": [_KENYA.ref]}, **stated),
                shape_member_count=40,
                shape_member_digest="c" * 64,
                served_count=None,
                sums_components=True,
                open_entity_axes=(OpenEntityAxis(column="origin", member_count=30),),
                left_out_nodes=(_US_NODE,),
            )
        },
    )

    # A family read one variable at a time cannot be ranked, and its change is one per variable.
    if reading is StatVarReading.SEPARATE:
        assert Code.MEMBERS_NOT_READ not in _codes(result)
    else:
        assert _codes(result) == ([] if code is None else [code])


@pytest.mark.parametrize("node", [_US_NODE, _G7_NODE], ids=["by-name", "in-a-group"])
@pytest.mark.parametrize("again", ["keep", "leave-out"])
def test_a_member_a_list_left_out_is_named_in_no_step_after_it(
    build: Any,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    node: LeftOutNode,
    again: str,
) -> None:
    gone, usa = LeftOut(name=node.name, role="donor"), LeftOut(name="United States", role="donor")
    others = {"reduction": Reduction.SUM, "by": "donor", "without": (gone,)}
    others |= {"group_by": (GroupBy.ENTITY, GroupBy.PERIOD)}
    rest = {"reduction": Reduction.SUM, "group_by": (GroupBy.PERIOD,), "without": (usa,)}
    keep = {"predicates": (MemberIn(members=(usa,)),)}
    step = {"decision_ids": ["measure"], "input_id": "others", "id": "last"}
    ran = {"id": "last", "requirement_id": "last", "input": "others"}

    result = build(
        _draft(
            [decision()],
            [
                requirement(
                    id="aid",
                    measure="official development assistance",
                    entities=[Entity(name="Kenya", role="recipient")],
                    across=("donor",),
                ),
                AggregateRequirement(
                    id="others", decision_ids=["measure"], input_id="aid", **others
                ),
                FilterRequirement(**step, **keep)
                if again == "keep"
                else AggregateRequirement(**step, **rest),
            ],
        ),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            _aggregate(id="others", requirement_id="others", input="fetch", **others),
            FilterOperation(**ran, **keep) if again == "keep" else _aggregate(**ran, **rest),
            terminal=["last"],
        ),
        discovered={
            "aid": source(
                spec_id=SPEC_KENYA,
                sentence="official development assistance",
                entities=(_KENYA,),
                identity={"entities": {"destination": [_KENYA.ref]}},
                open_entity_axes=(OpenEntityAxis(column="origin", member_count=30),),
                left_out_nodes=tuple(dict.fromkeys((node, _US_NODE))),
            )
        },
    )

    assert _codes(result) == [Code.MEMBERS_NOT_READ]


@pytest.mark.parametrize(
    ("part", "kept", "gone", "left", "held", "summable"),
    [
        (("France",), (), (), _G7_NODE, "France", False),
        (_THREE, ("Norway",), (), _G7_NODE, None, False),
        (_THREE, (), (), _G7_NODE, "France, United States", True),
        (_THREE, (), (_G7_NODE,), _US_NODE, None, True),
        ((), (), (_US_NODE,), _G7_NODE, "every donor", True),
        (("Norway",), (), (), _G7_NODE.model_copy(update={"members": ()}), "Norway", True),
    ],
    ids=[
        "a-member-of-the-group",
        "a-donor-outside-it",
        "several-members",
        "the-part-leaves-more-out",
        "the-part-leaves-less-out",
        "a-group-with-no-known-members",
    ],
)
def test_a_share_of_a_total_without_a_group_holds_none_of_its_members(
    build: Any,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    part: tuple[str, ...],
    kept: tuple[str, ...],
    gone: tuple[LeftOutNode, ...],
    left: LeftOutNode,
    held: str | None,
    summable: bool,
) -> None:
    requirements, operations, found = _left_out_share(
        requirement, source, part=part, kept=kept, gone=gone, left=(left,)
    )

    result = build(
        _draft([decision()], requirements),
        _translation(*operations, terminal=["share"]),
        discovered=found,
    )

    assert _codes(result) == ([] if held is None else [Code.SHARE_PART_OUTSIDE_WHOLE])
    if held is not None:
        [issue] = result.issues
        assert f"holds {held}," in issue.reason
        assert ("leave the same members out of both sides" in issue.reason) is summable
        [said] = translation_problems(
            {"kind": "requirement_needs_repair", "requirement_id": "share"}
            | {"reason": issue.reason, "constraint": issue.code.value}
        )
        assert f"holds {held}," in said["say"]
        assert "how=ratio" in said["say"]


@pytest.mark.parametrize(
    ("codes", "refused"),
    [((), True), (("120",), True), (("12220",), True), (("100",), True), (("110",), False)],
    ids=["every-sector", "the-sector", "below-it", "above-it", "another-sector"],
)
def test_a_share_of_a_total_without_a_sector_holds_none_of_it(
    build: Any,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    codes: tuple[str, ...],
    refused: bool,
) -> None:
    """Health (120) is left out of the total. Basic health care (12220) is below it, and
    social infrastructure (100) above it and beside it education (110)."""

    def code(number: str) -> str:
        return f"CRSPurposeCode{number}"

    paths = {
        code("100"): (code("100"),),
        code("110"): (code("100"), code("110")),
        code("120"): (code("100"), code("120")),
        code("12220"): (code("100"), code("120"), code("12220")),
    }
    kenya = Entity(name="Kenya", role="recipient")
    health = LeftOut(name="health", role="sector")
    roles = {"recipient": [_KENYA.ref]}
    slots = {"crsPurpose": code(codes[0])} if codes else {}
    some = requirement(id="some", measure="aid", entities=[kenya])
    by_sector = requirement(
        id="all",
        measure="aid",
        entities=[kenya],
        breakdown=Breakdown(dimension=BreakdownDimension.SECTOR, level=1),
    )
    rest = AggregateRequirement(
        id="rest",
        decision_ids=["measure"],
        input_id="all",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
        without=(health,),
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="some"),
        denominator=RequirementSide(input_id="rest"),
    )

    result = build(
        _draft([decision()], [some, by_sector, rest, share]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="some", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_all", requirement_id="all", spec_id=SPEC_OTHER),
            _aggregate(id="rest", requirement_id="rest", input="fetch_all", without=(health,)),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input="rest"),
            ),
            terminal=["share"],
        ),
        discovered={
            "some": source(
                spec_id=SPEC_KENYA,
                sentence="aid",
                entities=(_KENYA,),
                identity=identity_v2.made(
                    roles=roles, shape={"measure": "amount"} | ({"slots": slots} if slots else {})
                ),
                code_paths={code(number): paths[code(number)] for number in codes},
            ),
            "all": source(
                spec_id=SPEC_OTHER,
                sentence="aid",
                entities=(_KENYA,),
                identity=identity_v2.made(roles=roles),
                code_paths={code("120"): paths[code("120")]},
                left_out_nodes=(LeftOutNode(name="health", role="sector", ref=code("120")),),
            ),
        },
    )

    assert (Code.SHARE_PART_OUTSIDE_WHOLE in _codes(result)) is refused, result.issues


@pytest.mark.parametrize("without", [(), ("Kenya",)], ids=["whole", "without-kenya"])
def test_a_sum_leaving_a_place_out_reads_place_types(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    without: tuple[str, ...],
) -> None:
    """dfo-apis tells a country from the regions that hold it by its place type, so the read
    asks for it, through the filter between the read and the sum too."""
    places = [Entity(name="Kenya"), Entity(name="Uganda")]
    aid, found = _by_country(requirement, source, on="observationAbout", names=places)
    left_out = tuple(LeftOut(name=name, role="country") for name in without)
    kept = (PeriodThreshold(op="gte", year=2016),)
    recent = FilterRequirement(
        id="recent", decision_ids=["measure"], input_id="aid", predicates=kept
    )
    rest = AggregateRequirement(
        id="rest",
        decision_ids=["measure"],
        input_id="recent",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
        without=left_out,
    )

    result = build(
        _draft([decision()], [aid, recent, rest]),
        _translation(
            _retrieve(id="fetch", requirement_id="aid"),
            FilterOperation(id="recent", requirement_id="recent", input="fetch", predicates=kept),
            _aggregate(id="rest", requirement_id="rest", input="recent", without=left_out),
            terminal=["rest"],
        ),
        discovered={"aid": found},
    )

    assert result.workflow is not None, result.issues
    read = next(step for step in result.workflow.steps if step.id == "fetch")
    assert read.args.get("place_types", False) is bool(without)


def test_a_sum_leaving_out_a_name_the_graph_lacks_is_reported(
    build: Any,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[Entity(name="Kenya", role="recipient")],
        across=("donor",),
    )
    left_out = (LeftOut(name="Atlantis", role="donor"),)
    rest = AggregateRequirement(
        id="rest",
        decision_ids=["measure"],
        input_id="aid",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
        without=left_out,
    )

    result = build(
        _draft([decision()], [aid, rest]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            _aggregate(id="rest", requirement_id="rest", input="fetch", without=left_out),
            terminal=["rest"],
        ),
        discovered={
            "aid": source(
                spec_id=SPEC_KENYA,
                sentence="official development assistance",
                entities=(_KENYA,),
                identity={"entities": {"destination": [_KENYA.ref]}},
                open_entity_axes=(OpenEntityAxis(column="origin", member_count=30),),
                left_out_nodes=(LeftOutNode(name="Atlantis", role="donor", near=("Atlantic",)),),
            )
        },
    )

    assert _codes(result) == [Code.MEMBER_UNKNOWN]
    assert "Atlantis" in result.issues[0].reason
    assert "Atlantic" in result.issues[0].reason


_UNITED_STATES = ResolvedEntity(role="destination", ref="country/USA", label="United States")
_NIGERIA = ResolvedEntity(role="destination", ref="country/NGA", label="Nigeria")
_ETHIOPIA = ResolvedEntity(role="destination", ref="country/ETH", label="Ethiopia")
_REFUSED = [(Code.SHARE_PART_OUTSIDE_WHOLE, "share")]
_UNBOUND = (Code.SOURCE_UNUSABLE, "fetch")


@pytest.mark.parametrize(
    ("numerator", "reading", "whole", "whole_entity", "issues"),
    [
        pytest.param("Kenya", "entity", "africa", None, [], id="kenya-inside"),
        pytest.param(
            "United States", "entity", "africa", None, _REFUSED, id="united-states-outside"
        ),
        pytest.param("Kenya", "filter", "africa", None, [], id="filtered-to-kenya-inside"),
        pytest.param(
            "United States",
            "filter",
            "africa",
            None,
            _REFUSED,
            id="filtered-to-united-states-outside",
        ),
        pytest.param(
            "Kenya",
            "entity",
            "kenya-and-us",
            "United States",
            _REFUSED,
            id="kenya-over-united-states-selected",
        ),
        pytest.param(
            "Kenya", "entity", "kenya-and-us", "Kenya", [], id="kenya-over-kenya-selected"
        ),
        pytest.param(
            "Nigeria",
            "entity",
            "kenya-and-us-in-africa",
            "Kenya",
            _REFUSED,
            id="nigeria-over-kenya-selected-off-africa",
        ),
        pytest.param(
            "Kenya",
            "filter",
            "kenya-and-us-aliased",
            "United States",
            _REFUSED,
            id="kenya-over-united-states-filtered-under-two-labels",
        ),
        pytest.param("Kenya", "entity", "same", None, [], id="same-dataset-kenya-inside"),
        pytest.param(
            "Nigeria", "entity", "same", None, _REFUSED, id="same-dataset-nigeria-outside"
        ),
        pytest.param(("Kenya", "Nigeria"), "entity", "africa", None, [], id="sum-of-two-inside"),
        pytest.param(
            ("Kenya", "United States"),
            "entity",
            "africa",
            None,
            _REFUSED,
            id="sum-of-one-outside",
        ),
        pytest.param(
            "Nigeria", "entity", "kenya-plus-us", None, _REFUSED, id="nigeria-over-a-sum-of-two"
        ),
        pytest.param("Kenya", "entity", "kenya-plus-us", None, [], id="kenya-over-a-sum-of-two"),
        # A sum of two sides carries no role column, so the plan refuses a filter
        # above it naming an entity (`None`), and the share's check never reads one.
        pytest.param(
            ("Kenya", "United States"),
            "filter",
            "africa",
            None,
            None,
            id="filter-above-a-sum-of-two",
        ),
        pytest.param(
            "United States",
            "threshold",
            "africa",
            None,
            [],
            id="named-after-a-value-threshold",
        ),
        pytest.param("United States", "mean", "africa", None, [], id="named-after-a-mean"),
        pytest.param(
            "United States",
            "filtered-threshold",
            "africa",
            None,
            [],
            id="named-before-a-value-threshold",
        ),
        pytest.param(
            ("United States", "Ethiopia"),
            "unknown-side",
            "africa",
            None,
            [],
            id="sum-of-a-side-of-unknown-parties",
        ),
        pytest.param(
            "Nigeria",
            "entity",
            "africa-members-summed",
            "Africa",
            [],
            id="nigeria-over-africa-s-members-summed",
        ),
        pytest.param(
            "United States",
            "entity",
            "africa-members-summed",
            "Africa",
            _REFUSED,
            id="united-states-over-africa-s-members-summed",
        ),
    ],
)
def test_a_share_checks_only_the_entities_each_operand_keeps(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
    numerator: str | tuple[str, str],
    reading: str,
    whole: str,
    whole_entity: str | None,
    issues: list[tuple[Code, str]] | None,
) -> None:
    """G7 aid to Kenya, the United States and Nigeria, narrowed to one of them by the
    share's numerator entity or by a filter before it (`reading`), or summed from two
    of them.

    Over G7 aid to Africa (`africa`), Kenya is inside Africa, so the share holds its
    part even though the numerator's source also binds the United States; the United
    States is outside it, alone or summed with Kenya. Over G7 aid to Kenya and the
    United States with the denominator narrowed to one of them by its entity or a
    filter, the whole is that one recipient, so Kenya over the United States is
    refused even though the denominator's source binds Kenya. That holds where the
    source resolves the United States under two labels and the filter names one
    (`kenya-and-us-aliased`), and where the source states Africa's set, whose members
    a denominator narrowed to Kenya no longer holds (`kenya-and-us-in-africa`). A
    denominator summing Kenya and the United States from the numerator's own
    retrieval, by an aggregate over a filter (`same`) or by a `sum_of` of two sides
    (`kenya-plus-us`), holds Kenya and not Nigeria. A denominator filtered to Africa
    and summed, on a source binding Africa's members (`africa-members-summed`), holds
    Nigeria and not the United States. A value threshold or a mean keeps rows nothing
    here can name, so a numerator read through one is not checked, whether it names
    the United States after it or was filtered to the United States before it. Nor is
    a numerator summing the United States with a side read through a threshold."""
    g7 = Entity(name="G7", role="donor")
    recipients = [
        g7,
        Entity(name="Kenya", role="recipient"),
        Entity(name="United States", role="recipient"),
        Entity(name="Nigeria", role="recipient"),
    ]
    aid = requirement(id="aid", measure="official development assistance", entities=recipients)
    by_filter = reading == "filter"
    whole_by_entity = None if by_filter else whole_entity

    def narrowed(filter_id: str, input_id: str, *predicates: Any) -> FilterRequirement:
        return FilterRequirement(
            id=filter_id, decision_ids=["measure"], input_id=input_id, predicates=predicates
        )

    def narrowing(filter_id: str, input_id: str, *predicates: Any) -> FilterOperation:
        return FilterOperation(
            id=filter_id, requirement_id=filter_id, input=input_id, predicates=predicates
        )

    def summing(sum_id: str, left: str, right: str) -> None:
        """A sum of `left` from G7 aid and `right` from a second, disjoint dataset,
        that one read through a value threshold where its parties are unknown."""
        right_input, right_op, right_entity = "more", "fetch_more", right
        if reading == "unknown-side":
            above = ValueThreshold(op="gt", value=0)
            requirements.append(narrowed("more_kept", "more", above))
            operations.append(narrowing("more_kept", "fetch_more", above))
            right_input = right_op = "more_kept"
            right_entity = None
        requirements.append(
            SumOfRequirement(
                id=sum_id,
                decision_ids=["measure"],
                left=RequirementSide(input_id="aid", entity=left),
                right=RequirementSide(input_id=right_input, entity=right_entity),
            )
        )
        operations.append(
            SumOfOperation(
                id=sum_id,
                requirement_id=sum_id,
                left=Side(input="fetch", entity=left),
                right=Side(input=right_op, entity=right_entity),
            )
        )

    requirements: list[EvidenceRequirement] = [aid]
    operations: list[Operation] = [
        RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA)
    ]
    discovered = {
        "aid": _flow_source(source, SPEC_KENYA, recipients=[_KENYA, _UNITED_STATES, _NIGERIA])
    }
    if isinstance(numerator, tuple) or whole == "kenya-plus-us":
        # A sum adds two datasets, which each pin their own StatVar so the sum
        # counts no value twice.
        for requirement_id, spec_id, stat_var in (
            ("aid", SPEC_KENYA, "BilateralAid"),
            ("more", _SPEC_THIRD, "ImputedMultilateralAid"),
        ):
            flows = _flow_source(source, spec_id, recipients=[_KENYA, _UNITED_STATES, _NIGERIA])
            pinned = _pinned(stat_var, {"identity": flows.identity})
            discovered[requirement_id] = flows.model_copy(update=pinned)
        more = recipients
        if reading == "unknown-side":
            # Aid to Ethiopia alone, read through a value threshold below.
            more = [g7, Entity(name="Ethiopia", role="recipient")]
            flows = _flow_source(source, _SPEC_THIRD, recipients=[_ETHIOPIA])
            pinned = _pinned("ImputedMultilateralAid", {"identity": flows.identity})
            discovered["more"] = flows.model_copy(update=pinned)
        requirements.append(
            requirement(
                id="more",
                measure="imputed multilateral official development assistance",
                entities=more,
            )
        )
        operations.append(
            RetrieveOperation(id="fetch_more", requirement_id="more", spec_id=_SPEC_THIRD)
        )
    numerator_input, numerator_op, numerator_entity = "aid", "fetch", None
    if isinstance(numerator, tuple):
        summing("parts", *numerator)
        numerator_input = numerator_op = "parts"
        if by_filter:
            kenya = EntityIn(names=(numerator[0],))
            requirements.append(narrowed("kept", "parts", kenya))
            operations.append(narrowing("kept", "parts", kenya))
            numerator_input = numerator_op = "kept"
    elif reading == "filter":
        requirements.append(narrowed("kept", "aid", EntityIn(names=(numerator,))))
        operations.append(narrowing("kept", "fetch", EntityIn(names=(numerator,))))
        numerator_input = numerator_op = "kept"
    elif reading == "threshold":
        requirements.append(narrowed("kept", "aid", ValueThreshold(op="gt", value=0)))
        operations.append(narrowing("kept", "fetch", ValueThreshold(op="gt", value=0)))
        numerator_input = numerator_op = "kept"
        numerator_entity = numerator
    elif reading == "filtered-threshold":
        picked = EntityIn(names=(numerator,))
        requirements += [
            narrowed("picked", "aid", picked),
            narrowed("kept", "picked", ValueThreshold(op="gt", value=0)),
        ]
        operations += [
            narrowing("picked", "fetch", picked),
            narrowing("kept", "picked", ValueThreshold(op="gt", value=0)),
        ]
        numerator_input = numerator_op = "kept"
    elif reading == "mean":
        by_entity = (GroupBy.PERIOD, GroupBy.ENTITY)
        requirements.append(
            derived_requirement(
                id="mean", input_id="aid", reduction=Reduction.MEAN, group_by=by_entity
            )
        )
        operations.append(
            _aggregate(
                id="mean",
                requirement_id="mean",
                input="fetch",
                reduction=Reduction.MEAN,
                group_by=by_entity,
            )
        )
        numerator_input = numerator_op = "mean"
        numerator_entity = numerator
    else:
        numerator_entity = numerator
    if whole == "same":
        pair = EntityIn(names=("Kenya", "United States"))
        requirements += [
            narrowed("pair", "aid", pair),
            derived_requirement(id="summed", input_id="pair"),
        ]
        operations += [
            narrowing("pair", "fetch", pair),
            _aggregate(id="summed", requirement_id="summed", input="pair"),
        ]
        whole_input, whole_op = "summed", "summed"
    elif whole == "kenya-plus-us":
        summing("pair", "Kenya", "United States")
        whole_input, whole_op = "pair", "pair"
    elif whole == "africa":
        requirements += [
            requirement(
                id="total",
                measure="official development assistance",
                entities=[g7, Entity(name="Africa", role="recipient")],
            ),
            derived_requirement(id="summed", input_id="total"),
        ]
        operations += [
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            _aggregate(id="summed", requirement_id="summed", input="fetch_total"),
        ]
        whole_input, whole_op = "summed", "summed"
        discovered["total"] = _flow_source(
            source, SPEC_OTHER, recipients=[_AFRICA], groups=[_AFRICA_GROUP]
        )
    elif whole == "africa-members-summed":
        assert whole_entity is not None
        africa = EntityIn(names=(whole_entity,))
        requirements += [
            requirement(
                id="total",
                measure="official development assistance",
                entities=[g7, Entity(name=whole_entity, role="recipient", members=True)],
            ),
            narrowed("in_africa", "total", africa),
            derived_requirement(id="summed", input_id="in_africa"),
        ]
        operations += [
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            narrowing("in_africa", "fetch_total", africa),
            _aggregate(id="summed", requirement_id="summed", input="in_africa"),
        ]
        whole_input, whole_op, whole_by_entity = "summed", "summed", None
        # Africa read as its members, the set's own refs, with no published total.
        members = ResolvedGroup(role="destination", label="Africa", members=_AFRICA_GROUP.members)
        discovered["total"] = _flow_source(
            source, SPEC_OTHER, recipients=[_ETHIOPIA, _KENYA, _NIGERIA], groups=[members]
        )
    else:
        requirements.append(
            requirement(
                id="total", measure="official development assistance", entities=recipients[:3]
            )
        )
        operations.append(
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER)
        )
        whole_input, whole_op = "total", "fetch_total"
        total = _flow_source(
            source,
            SPEC_OTHER,
            recipients=[_KENYA, _UNITED_STATES],
            groups=[_AFRICA_GROUP] if whole == "kenya-and-us-in-africa" else [],
        )
        if whole == "kenya-and-us-aliased":
            alias = ResolvedEntity(role="destination", ref="country/USA", label="USA")
            total = total.model_copy(update={"entities": (*total.entities, alias)})
        discovered["total"] = total
        if by_filter and whole_entity is not None:
            requirements.append(narrowed("kept_total", "total", EntityIn(names=(whole_entity,))))
            operations.append(
                narrowing("kept_total", "fetch_total", EntityIn(names=(whole_entity,)))
            )
            whole_input, whole_op = "kept_total", "kept_total"
    requirements.append(
        ShareOfRequirement(
            id="share",
            decision_ids=["measure"],
            numerator=RequirementSide(input_id=numerator_input, entity=numerator_entity),
            denominator=RequirementSide(input_id=whole_input, entity=whole_by_entity),
        )
    )
    operations.append(
        ShareOfOperation(
            id="share",
            requirement_id="share",
            numerator=Side(input=numerator_op, entity=numerator_entity),
            denominator=Side(input=whole_op, entity=whole_by_entity),
        )
    )

    if issues is None:
        with pytest.raises(ValidationError):
            _draft([decision()], requirements)
        return
    result = build(
        _draft([decision()], requirements),
        _translation(*operations, terminal=["share"]),
        discovered=discovered,
    )

    assert [(issue.code, issue.operation_id) for issue in result.issues] == issues, result.issues


@pytest.mark.parametrize(
    ("scope", "issues"),
    [
        pytest.param(DenominatorScope.POOLED, _REFUSED, id="over-one-donor-s-total"),
        pytest.param(DenominatorScope.PER_AXIS, [], id="over-each-donor-s-own-total"),
    ],
)
def test_a_keyed_share_reads_its_key_column_by_how_it_divides(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    scope: DenominatorScope,
    issues: list[tuple[Code, str]],
) -> None:
    """Each donor's aid to Kenya, from one dataset binding the United States, Germany
    and France. Over the United States' aid alone (`pooled`), the denominator holds
    the United States alone, so Germany's and France's rows are no part of it: the
    figures are ratios, which `quotient_of` computes, and the share is refused. Over
    each donor's own aid, filtered to the United States and Germany (`per_axis`),
    rows pair donor by donor, so the donor column is not checked for containment.
    France's row finds no partner there, which analysis-mcp reports as
    `unmatched_key`; the compiler refuses only key columns sharing no donor
    (`keys_disjoint`)."""
    donors = [
        ResolvedEntity(role="origin", ref="country/USA", label="United States"),
        ResolvedEntity(role="origin", ref="country/DEU", label="Germany"),
        ResolvedEntity(role="origin", ref="country/FRA", label="France"),
    ]
    flows = source(
        spec_id=SPEC_KENYA,
        sentence="official development assistance to Kenya",
        entities=(*donors, _KENYA),
        identity={
            "entities": {
                "origin": [donor.ref for donor in donors],
                "destination": [_KENYA.ref],
            }
        },
    )
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[
            *(Entity(name=donor.label, role="donor") for donor in donors),
            Entity(name="Kenya", role="recipient"),
        ],
    )
    pooled = scope is DenominatorScope.POOLED
    two = EntityIn(names=("United States", "Germany"))
    denominator_entity = "United States" if pooled else None
    denominator_input = "aid" if pooled else "kept"
    keyed = decision(slot="keyed", fixes=DecisionFixes(denominator_scope=scope))
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure", "keyed"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id=denominator_input, entity=denominator_entity),
        axis="donor",
        denominator_scope=scope,
    )
    filtered = (
        []
        if pooled
        else [
            FilterRequirement(
                id="kept", decision_ids=["measure"], input_id="aid", predicates=(two,)
            )
        ]
    )

    result = build(
        _draft([decision(), keyed], [aid, *filtered, share]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            *(
                []
                if pooled
                else [
                    FilterOperation(
                        id="kept", requirement_id="kept", input="fetch", predicates=(two,)
                    )
                ]
            ),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input="fetch" if pooled else "kept", entity=denominator_entity),
                axis="donor",
                denominator_scope=scope,
            ),
            terminal=["share"],
        ),
        discovered={"aid": flows},
    )

    assert [(issue.code, issue.operation_id) for issue in result.issues] == issues, result.issues


@pytest.mark.parametrize(
    ("recipient", "issues"),
    [
        pytest.param("Kenya", [_UNBOUND], id="member-inside"),
        pytest.param("Egypt", [_UNBOUND, *_REFUSED], id="member-outside"),
    ],
)
def test_a_share_naming_a_member_its_source_binds_as_a_total_checks_the_member(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    recipient: str,
    issues: list[tuple[Code, str]],
) -> None:
    """G7 aid to one African country over G7 aid to Sub-Saharan Africa, whose set
    lists Kenya and not Egypt. The numerator's source binds Africa's total and
    resolves Kenya and Egypt on it, so the share checks the country its numerator
    names, not the total its source binds: Kenya is inside, Egypt is outside. The
    plan is refused regardless, since the source binds the total and leaves out the
    countries the requirement names. No recorded Search block binds a total while
    resolving a member on the same column, so the source is built by hand."""
    egypt = ResolvedEntity(role="destination", ref="country/EGY", label="Egypt")
    sub_saharan = ResolvedEntity(role="destination", ref="DACSubSaharanAfrica", label="SSA")
    g7 = Entity(name="G7", role="donor")
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[
            g7,
            Entity(name="Kenya", role="recipient"),
            Entity(name="Egypt", role="recipient"),
        ],
    )
    total = requirement(
        id="total",
        measure="official development assistance",
        entities=[g7, Entity(name="SSA", role="recipient")],
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid", entity=recipient),
        denominator=RequirementSide(input_id="total"),
    )
    part = _flow_source(
        source,
        SPEC_KENYA,
        recipients=[_AFRICA],
        groups=[_AFRICA_GROUP.model_copy(update={"members": (*_AFRICA_GROUP.members, egypt.ref)})],
    )
    part = part.model_copy(update={"entities": (_G7, _KENYA, egypt)})

    result = build(
        _draft([decision()], [aid, total, share]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch", entity=recipient),
                denominator=Side(input="fetch_total"),
            ),
            terminal=["share"],
        ),
        discovered={
            "aid": part,
            "total": _flow_source(
                source,
                SPEC_OTHER,
                recipients=[sub_saharan],
                groups=[
                    ResolvedGroup(
                        role="destination",
                        label="SSA",
                        total=sub_saharan.ref,
                        members=("country/ETH", "country/KEN", "country/NGA"),
                    )
                ],
            ),
        },
    )

    assert [(issue.code, issue.operation_id) for issue in result.issues] == issues, result.issues


@pytest.mark.parametrize(
    ("eu_members", "codes"),
    [
        pytest.param(
            ("country/USA", "country/DEU"),
            [Code.SOURCE_UNUSABLE, Code.ENTITY_AMBIGUOUS],
            id="whole-holds-every-member",
        ),
        pytest.param(
            ("country/DEU", "country/FRA"),
            [Code.SOURCE_UNUSABLE, Code.SHARE_PART_OUTSIDE_WHOLE, Code.ENTITY_AMBIGUOUS],
            id="whole-lacks-the-united-states",
        ),
    ],
)
def test_a_share_naming_a_set_its_source_binds_as_a_total_checks_the_total(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    eu_members: tuple[str, ...],
    codes: list[Code],
) -> None:
    """G7 aid to Kenya, its numerator naming the G7, over EU aid to Kenya. The
    numerator's source resolves the G7 as its members and binds the G7's total, so
    the total is what the share checks: the EU holds it only where it holds every
    member. The plan is refused regardless, since the source leaves out the members
    the requirement names and a side reads one series of the two members."""
    g7_members = (
        ResolvedEntity(role="origin", ref="country/USA", label="United States"),
        ResolvedEntity(role="origin", ref="country/DEU", label="Germany"),
    )
    g7_group = ResolvedGroup(
        role="origin",
        label="G7",
        total="GroupOfSeven",
        members=tuple(member.ref for member in g7_members),
    )
    eu = ResolvedEntity(role="origin", ref="EU", label="EU")
    eu_group = ResolvedGroup(role="origin", label="EU", total="EU", members=eu_members)
    kenya = Entity(name="Kenya", role="recipient")

    def flows(spec_id: str, donors: Sequence[ResolvedEntity], group: ResolvedGroup) -> Any:
        return source(
            spec_id=spec_id,
            sentence="official development assistance to Kenya",
            entities=(*donors, _KENYA),
            groups=(group,),
            identity={"entities": {"origin": [group.total], "destination": [_KENYA.ref]}},
        )

    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[Entity(name="G7", role="donor"), kenya],
    )
    total = requirement(
        id="total",
        measure="official development assistance",
        entities=[Entity(name="EU", role="donor"), kenya],
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid", entity="G7"),
        denominator=RequirementSide(input_id="total"),
    )

    result = build(
        _draft([decision()], [aid, total, share]),
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch", entity="G7"),
                denominator=Side(input="fetch_total"),
            ),
            terminal=["share"],
        ),
        discovered={
            "aid": flows(SPEC_KENYA, g7_members, g7_group),
            "total": flows(SPEC_OTHER, (eu,), eu_group),
        },
    )

    assert _codes(result) == codes, result.issues


_DAC_DEVELOPING = ResolvedEntity(
    role="destination", ref="DACDevelopingCountries", label="developing countries (DAC)"
)
_DAC_DEVELOPING_GROUP = ResolvedGroup(
    role="destination",
    label="developing countries (DAC)",
    ref="DACDevelopingCountries",
    total="DACDevelopingCountries",
)


@pytest.mark.parametrize(
    ("recipients", "groups", "summed", "stray", "codes"),
    [
        pytest.param([], [], True, False, [], id="source-leaves-it-open-summed"),
        pytest.param(
            [_DAC_DEVELOPING],
            [_DAC_DEVELOPING_GROUP],
            False,
            False,
            [],
            id="source-binds-its-total",
        ),
        # The share would read one row per recipient there, which the sum
        # `propose_plan` derives again repairs, so that is the one issue.
        pytest.param([], [], False, False, [Code.WHOLE_SUM_UNMATCHED], id="open-source-unsummed"),
        # A step reading a whole that lacks its sum reports that issue alone, so a
        # stray reader adds none.
        pytest.param(
            [],
            [],
            False,
            True,
            [Code.WHOLE_SUM_UNMATCHED],
            id="open-source-unsummed-with-a-stray-reader",
        ),
        pytest.param(
            [_DAC_DEVELOPING],
            [_DAC_DEVELOPING_GROUP],
            True,
            False,
            [Code.WHOLE_SUM_UNMATCHED],
            id="bound-source-summed",
        ),
    ],
)
def test_a_share_reads_its_whole_as_one_total_whichever_way_its_source_serves_it(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    recipients: list[ResolvedEntity],
    groups: list[ResolvedGroup],
    summed: bool,
    stray: bool,
    codes: list[Code],
) -> None:
    """G7 aid to Kenya as a share of its whole over every recipient. Where the
    whole's source binds the recipients' total, the share reads its retrieval.
    Where it leaves the recipients open, the plan sums them by year in an
    aggregate `propose_plan` added (`Plan.whole_sums`), an ordinary step, and the
    share reads that. The plan's shapes and the compiled steps' role keys agree.
    A plan whose sum disagrees with the source either way is refused, with no
    other issue on a step reading the whole, a `stray` one carrying out no
    requirement of the plan included."""
    g7 = Entity(name="G7", role="donor")
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[g7, Entity(name="Kenya", role="recipient")],
    )
    whole = requirement(
        id="total",
        measure="official development assistance",
        entities=[],
        whole_of=WholeOf(part="aid", axis="recipient"),
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="total"),
    )
    sums = (WholeSum(whole_id="total", sum_id="total_sum"),) if summed else ()
    plan = Plan.model_validate(
        {
            **_draft([decision()], [aid, whole, share]).model_dump(),
            "evidence_requirements": with_whole_sums([aid, whole, share], sums),
            "whole_sums": sums,
        }
    )
    denominator = "sum_total" if summed else "fetch_total"
    summing = (
        [
            _aggregate(
                id="sum_total",
                requirement_id="total_sum",
                input="fetch_total",
                group_by=(GroupBy.PERIOD, GroupBy.ENTITY),
            )
        ]
        if summed
        else []
    )

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            *summing,
            *(
                [_aggregate(id="stray", requirement_id="stray", input="fetch_total")]
                if stray
                else []
            ),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input=denominator),
            ),
            terminal=["share"],
        ),
        discovered={
            "aid": _flow_source(source, SPEC_KENYA, recipients=[_KENYA]),
            "total": _flow_source(source, SPEC_OTHER, recipients=recipients, groups=groups),
        },
    )

    assert _codes(result) == codes
    if codes:
        return
    assert result.workflow is not None
    steps = {step.id: step for step in result.workflow.steps}
    assert steps["share"].bindings["denominator_frame_ref"].from_step == denominator
    assert steps["fetch_total"].expected_role_keys == ("destination", "origin")
    shapes = frame_shapes(plan)
    if summed:
        assert steps["sum_total"].args == {
            "aggregation": "sum",
            "group_by": ["time_period", "origin"],
        }
        assert steps["sum_total"].expected_role_keys == ("origin",)
        assert [role.role for role in shapes["total"].roles] == ["donor", "recipient"]
        assert [(role.role, role.open) for role in shapes["total_sum"].roles] == [("donor", False)]
    else:
        assert [(role.role, role.open) for role in shapes["total"].roles] == [
            ("donor", False),
            ("recipient", False),
        ]


@pytest.mark.parametrize("summed", [True, False], ids=["summed", "not-summed"])
def test_a_whole_whose_source_states_no_open_axes_is_refused_either_way(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    summed: bool,
) -> None:
    """G7 aid to Kenya over its whole over every recipient, the whole's source
    recorded without its open entity axes: it says neither that it leaves the
    recipients open nor that it binds them (`harness.plan.search.groups.open_side_column`), so
    the plan's sum is refused, and so is its absence."""
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[Entity(name="G7", role="donor"), Entity(name="Kenya", role="recipient")],
    )
    whole = requirement(
        id="total",
        measure="official development assistance",
        entities=[],
        whole_of=WholeOf(part="aid", axis="recipient"),
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="total"),
    )
    sums = (WholeSum(whole_id="total", sum_id="total_sum"),) if summed else ()
    plan = Plan.model_validate(
        {
            **_draft([decision()], [aid, whole, share]).model_dump(),
            "evidence_requirements": with_whole_sums([aid, whole, share], sums),
            "whole_sums": sums,
        }
    )
    summing = [
        _aggregate(
            id="sum_total",
            requirement_id="total_sum",
            input="fetch_total",
            group_by=(GroupBy.PERIOD, GroupBy.ENTITY),
        )
    ]

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            *(summing if summed else []),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input="sum_total" if summed else "fetch_total"),
            ),
            terminal=["share"],
        ),
        discovered={
            "aid": _flow_source(source, SPEC_KENYA, recipients=[_KENYA]),
            "total": _flow_source(source, SPEC_OTHER, recipients=[], axes_read=False),
        },
    )

    # An unread source is refused for the aggregate over it too (`SOURCE_UNUSABLE`).
    assert Code.WHOLE_SUM_UNMATCHED in _codes(result), result.issues


@pytest.mark.parametrize(
    ("recipients", "groups", "summed"),
    [
        pytest.param([], [], True, id="source-leaves-it-open"),
        pytest.param(
            [_DAC_DEVELOPING], [_DAC_DEVELOPING_GROUP], False, id="source-binds-its-total"
        ),
    ],
)
def test_a_planners_pool_over_a_whole_reads_the_sum_where_its_source_leaves_the_side_open(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    recipients: list[ResolvedEntity],
    groups: list[ResolvedGroup],
    summed: bool,
) -> None:
    """G7 aid to Kenya over its whole over every recipient, the planner pooling the
    whole by year with `mean`. Over a source leaving the recipients open the pool
    reads the sum `propose_plan` added, so it averages one total a year, as it does
    reading a source binding the total. The plan compiles either way."""
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[Entity(name="G7", role="donor"), Entity(name="Kenya", role="recipient")],
    )
    whole = requirement(
        id="total",
        measure="official development assistance",
        entities=[],
        whole_of=WholeOf(part="aid", axis="recipient"),
    )
    pool = AggregateRequirement(
        id="pool", input_id="total", reduction=Reduction.MEAN, group_by=(GroupBy.PERIOD,)
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="pool"),
    )
    sums = (WholeSum(whole_id="total", sum_id="total_sum"),) if summed else ()
    written = [aid, whole, pool, share]
    plan = Plan.model_validate(
        {
            **_draft([decision()], written).model_dump(),
            "evidence_requirements": with_whole_sums(written, sums),
            "whole_sums": sums,
        }
    )
    pooled = "sum_total" if summed else "fetch_total"

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            *(
                [
                    _aggregate(
                        id="sum_total",
                        requirement_id="total_sum",
                        input="fetch_total",
                        group_by=(GroupBy.PERIOD, GroupBy.ENTITY),
                    )
                ]
                if summed
                else []
            ),
            _aggregate(
                id="pool",
                requirement_id="pool",
                input=pooled,
                reduction=Reduction.MEAN,
                group_by=(GroupBy.PERIOD,),
            ),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input="pool"),
            ),
            terminal=["share"],
        ),
        discovered={
            "aid": _flow_source(source, SPEC_KENYA, recipients=[_KENYA]),
            "total": _flow_source(source, SPEC_OTHER, recipients=recipients, groups=groups),
        },
    )

    assert result.workflow is not None, result.issues
    steps = {step.id: step for step in result.workflow.steps}
    assert steps["pool"].bindings["frame_ref"].from_step == pooled
    assert steps["pool"].args == {"aggregation": "mean", "group_by": ["time_period"]}


def test_a_whole_its_source_leaves_open_on_both_sides_is_summed_keeping_the_part_s_open_side(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    """Each donor's aid to Kenya as a share of its aid to every recipient. The
    whole's source leaves both the donors and the recipients open, and the sum
    `propose_plan` added keeps the donors the part leaves open apart, so it
    groups by period and donor, summing the recipients alone, and the share
    divides each donor by its own total. The plan's shape of the sum keeps the
    donors open, as the compiled one does."""
    aid = requirement(
        id="aid",
        measure="official development assistance",
        entities=[Entity(name="Kenya", role="recipient")],
        across=["donor"],
    )
    whole = requirement(
        id="total",
        measure="official development assistance",
        entities=[],
        whole_of=WholeOf(part="aid", axis="recipient"),
    )
    keyed: dict[str, Any] = {"axis": "donor", "denominator_scope": DenominatorScope.PER_AXIS}
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="total"),
        **keyed,
    )
    sums = (WholeSum(whole_id="total", sum_id="total_sum"),)
    plan = Plan.model_validate(
        {
            **_draft([decision()], [aid, whole, share]).model_dump(),
            "evidence_requirements": with_whole_sums([aid, whole, share], sums),
            "whole_sums": sums,
        }
    )
    donors = OpenEntityAxis(column="origin", member_count=30)
    recipients = OpenEntityAxis(column="destination", member_count=150)

    result = build(
        plan,
        _translation(
            RetrieveOperation(id="fetch", requirement_id="aid", spec_id=SPEC_KENYA),
            RetrieveOperation(id="fetch_total", requirement_id="total", spec_id=SPEC_OTHER),
            _aggregate(
                id="sum_total",
                requirement_id="total_sum",
                input="fetch_total",
                group_by=(GroupBy.PERIOD, GroupBy.ENTITY),
            ),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input="sum_total"),
                **keyed,
            ),
            terminal=["share"],
        ),
        discovered={
            "aid": source(
                spec_id=SPEC_KENYA,
                entities=(_KENYA,),
                identity={"entities": {"destination": ["country/KEN"]}},
                open_entity_axes=(donors,),
            ),
            "total": source(
                spec_id=SPEC_OTHER,
                entities=(),
                open_entity_axes=(donors, recipients),
            ),
        },
    )

    assert result.workflow is not None, result.issues
    steps = {step.id: step for step in result.workflow.steps}
    assert steps["sum_total"].args == {
        "aggregation": "sum",
        "group_by": ["time_period", "origin"],
    }
    assert steps["share"].bindings["denominator_frame_ref"].from_step == "sum_total"
    assert [(role.role, role.open) for role in frame_shapes(plan)["total_sum"].roles] == [
        ("donor", True)
    ]


_RECORDED_CARDS = json.loads(
    (
        Path(__file__).parent.parent.parent / "fixtures" / "cards" / "plan_card_recorded.json"
    ).read_text()
)


@pytest.mark.parametrize("name", ["long", "long_switched_to_net"])
def test_a_recorded_share_of_a_donor_s_total_holds_its_part(
    build: Callable[..., CompileResult], name: str
) -> None:
    # US health aid as a share of all US aid, as a live harness proposed it and
    # after the user switched its basis to net, compiled again on the sources
    # Search answered it with. Both sides bind the US as donor and leave the
    # recipient open.
    recorded = copy.deepcopy(_RECORDED_CARDS[name])
    workflow, translation = recorded.pop("workflow"), recorded.pop("translation")
    for field in ("summary", "revision", "moved", "approved_revision", "approved_at"):
        recorded.pop(field, None)
    plan = Plan.model_validate({**recorded, "status": PlanStatus.DRAFT})
    sources = {
        source["spec_id"]: SelectedSource.model_validate(source) for source in workflow["sources"]
    }

    result = build(
        plan,
        Translation.model_validate(translation),
        discovered={
            binding["requirement_id"]: sources[binding["spec_id"]]
            for binding in workflow["evidence_bindings"]
        },
    )

    assert result.ok, result.issues


_UK_ODA = json.loads(
    (
        Path(__file__).parent.parent.parent / "fixtures" / "agents" / "prices_decision_uk_oda.json"
    ).read_text()
)


def _spec_blocks(value: Any) -> dict[str, dict[str, Any]]:
    """Every spec block `value`, a recorded Search answer, holds, by spec_id."""
    found: dict[str, dict[str, Any]] = {}
    if isinstance(value, dict):
        if isinstance(value.get("spec_id"), str) and isinstance(value.get("resolved"), dict):
            found[value["spec_id"]] = value
        for held in value.values():
            found |= _spec_blocks(held)
    elif isinstance(value, list):
        for held in value:
            found |= _spec_blocks(held)
    return found


def _converted_ids(value: Any, blocks: dict[str, dict[str, Any]]) -> Any:
    """`value` with each version 1 id of `blocks` replaced by the `/v2` id its dataset
    imports to (`imported`), as the conversion of a stored conversation replaces it."""
    text = json.dumps(value)
    for spec_id, block in blocks.items():
        text = text.replace(spec_id, imported(block)[0])
    return json.loads(text)


def test_a_recorded_share_of_a_donor_s_aid_to_a_region_holds_its_part(
    build: Callable[..., CompileResult],
) -> None:
    # UK ODA to Africa as a share of all UK ODA, as a live planner proposed it, on
    # the constant-price sources Search answered it with. The part binds the UK
    # and Africa's total, the whole the UK alone. The plan reads the part's
    # family separately, which the share refuses for its shape alone. The recorded
    # blocks and pins are read as a converted conversation holds them.
    blocks = _spec_blocks(_UK_ODA["searches"]["constant"])
    arguments = _converted_ids(_UK_ODA["calls"][1]["arguments"], blocks)
    requirements = TypeAdapter(list[EvidenceRequirement]).validate_python(
        arguments["evidence_requirements"]
    )
    drafts = TypeAdapter(list[DecisionDraft]).validate_python(
        [{**draft, "fixes": None} for draft in arguments["decisions"]]
    )
    plan = Plan(
        question=arguments["question"],
        answer_mode=arguments["answer_mode"],
        decisions=settle_decisions(drafts, requirements),
        evidence_requirements=requirements,
        asks=_UK_ODA["asks"],
        answered=arguments["answered"],
        status=PlanStatus.DRAFT,
    )
    converted = {imported(block)[0]: converted_source(block) for block in blocks.values()}
    pins = {
        requirement.id: requirement.source_spec_id
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement) and requirement.source_spec_id
    }
    sources = {requirement_id: converted[spec_id] for requirement_id, spec_id in pins.items()}

    result = build(plan, build_translation(plan, pins), discovered=sources)

    assert Code.SHARE_PART_OUTSIDE_WHOLE not in _codes(result)


_G7_SHARE_CASE = (
    Path(__file__).parent.parent.parent / "fixtures" / "pipeline" / "g7_share_of_total_aid"
)
_G7_SHARE_TASK = json.loads((_G7_SHARE_CASE / "task.json").read_text())
_G7_SHARE_RECORDING = json.loads((_G7_SHARE_CASE / "recording.json").read_text())
_G7_WHOLE_ANSWER = json.loads((_G7_SHARE_CASE / "27a1bf31adac9590.json").read_text())


def test_a_recorded_g7_share_divides_by_the_whole_its_part_compiles_to(
    build: Callable[..., CompileResult],
) -> None:
    # G7 aid to Africa as a share of all G7 aid, the eval task's reference plan, on
    # the blocks Search answered it with. The whole Search derived binds the G7 on
    # `origin` and the developing-countries total on `destination`. The recorded
    # blocks are read as a converted conversation holds them.
    blocks = _spec_blocks(_G7_SHARE_RECORDING["searches"]) | _spec_blocks(_G7_WHOLE_ANSWER)
    payload = _converted_ids(_G7_SHARE_TASK["reference_payload"], blocks)
    requirements = TypeAdapter(list[EvidenceRequirement]).validate_python(
        payload["evidence_requirements"]
    )
    plan = Plan(
        question=payload["question"],
        answer_mode=payload["answer_mode"],
        decisions=settle_decisions([], requirements),
        evidence_requirements=requirements,
        asks=[ask["text"] for ask in _G7_SHARE_TASK["asks"]],
        answered=payload["answered"],
        status=PlanStatus.DRAFT,
    )
    recorded = {
        "g7_africa_aid": "spec_2a634c06dc3937cc8692b41d25268397",
        "g7_total_aid": "spec_39ed9e4e43cac5bf1fc156ef783093f0",
    }
    sources = {rid: converted_source(blocks[spec_id]) for rid, spec_id in recorded.items()}
    pins = {rid: source.spec_id for rid, source in sources.items()}

    result = build(plan, build_translation(plan, pins), discovered=sources)

    assert result.ok, result.issues
    assert result.workflow is not None
    step_of = {step.operation_id: step for step in result.workflow.steps}
    assert step_of["g7_africa_share"].bindings["denominator_frame_ref"].from_step == "g7_total_aid"
    assert result.workflow.source_of(step_of["g7_total_aid"].id).spec_id == pins["g7_total_aid"]


# --- An ask by country ------------------------------------------------------------------

_REGIONS = {"Africa": "africa", "Asia": "asia"}
_TWO_REGIONS = [Entity(name=name) for name in _REGIONS]


def _by_country(
    requirement: RequirementFactory,
    source: SourceFactory,
    *,
    on: str,
    across: Sequence[str] = (),
    names: Sequence[Entity] = (),
    open_on: str | None = None,
    breakdown: Breakdown | None = None,
) -> tuple[DatasetRequirement, SelectedSource]:
    """A read of `names` and `across`, unpinned, and a source resolving `names` on `on`
    and leaving `open_on`, or `on` where nobody is named, open."""
    refs = _EAST_AFRICA | _REGIONS
    axis = open_on or (None if names else on)
    read = requirement(
        id="aid",
        measure="official development assistance",
        entities=list(names),
        across=tuple(across),
        breakdown=breakdown,
    )
    assert isinstance(read, DatasetRequirement)
    return read, source(
        sentence="official development assistance",
        entities=tuple(
            ResolvedEntity(role=on, ref=refs[name], label=name)
            for name in (entity.name for entity in names)
        ),
        open_entity_axes=(OpenEntityAxis(column=axis, member_count=50),) if axis else (),
    )


def _answered_by(
    decision: DecisionFactory,
    requirements: Sequence[EvidenceRequirement],
    *,
    by: Sequence[str] | None = ("country",),
    outputs: Sequence[str] = ("aid",),
    declined: Sequence[Decline] = (),
    decisions: Sequence[Decision] = (),
) -> Plan:
    """A plan whose one ask breaks down by `by`, or states no breakdown, answered by `outputs`."""
    return Plan(
        question="How much aid is there by country?",
        answer_mode=AnswerMode.SERIES,
        decisions=[decision(), *decisions],
        evidence_requirements=requirements,
        asks=["aid by country"],
        ask_breakdowns=() if by is None else [{"ask": 0, "by": by}],
        answered=[AskAnswer(ask=0, outputs=tuple(outputs))],
        declined=declined,
        status=PlanStatus.DRAFT,
    )


@pytest.mark.parametrize(
    ("read", "by", "refused"),
    [
        pytest.param({"on": "origin", "across": ["country"]}, ["country"], True, id="open-donors"),
        pytest.param(
            {"on": "destination", "across": ["country"]}, ["country"], False, id="open-recipients"
        ),
        pytest.param(
            {"on": "destination", "across": ["recipient"]},
            ["country"],
            False,
            id="open-recipients-by-flow-word",
        ),
        pytest.param(
            {"on": "observationAbout", "across": ["country"]}, ["country"], False, id="open-places"
        ),
        pytest.param(
            {"on": "origin", "names": [Entity(name="Kenya"), Entity(name="Uganda")]},
            ["country"],
            True,
            id="named-donors",
        ),
        pytest.param(
            {"on": "destination", "names": [Entity(name="Kenya"), Entity(name="Uganda")]},
            ["country"],
            False,
            id="named-countries",
        ),
        pytest.param(
            {
                "on": "destination",
                "names": [Entity(name="Kenya", role="recipient")],
                "across": ["country"],
                "open_on": "origin",
            },
            ["country"],
            True,
            id="open-donors-to-one-recipient",
        ),
        pytest.param(
            {
                "on": "destination",
                "names": [Entity(name="Kenya", role="recipient")],
                "across": ["donor"],
                "open_on": "origin",
            },
            ["country"],
            True,
            id="open-donors-by-flow-word-to-one-recipient",
        ),
        pytest.param(
            {
                "on": "origin",
                "names": [Entity(name="Kenya"), Entity(name="Uganda")],
                "across": ["recipient"],
                "open_on": "destination",
            },
            ["country"],
            False,
            id="open-recipients-of-named-donors",
        ),
        pytest.param(
            {"on": "observationAbout", "names": _TWO_REGIONS}, ["country"], False, id="regions"
        ),
        pytest.param({"on": "origin", "across": ["country"]}, None, False, id="no-breakdown"),
    ],
)
def test_an_ask_by_country_is_answered_from_a_column_of_countries(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    read: dict[str, Any],
    by: list[str] | None,
    refused: bool,
) -> None:
    aid, found = _by_country(requirement, source, **read)
    fetch = _retrieve(id="fetch", requirement_id="aid")

    result = build(
        _answered_by(decision, [aid], by=by),
        _translation(fetch, terminal=["fetch"]),
        discovered={"aid": found},
    )

    assert [(issue.code, issue.requirement_id) for issue in result.issues] == (
        [(Code.COUNTRY_NOT_LISTED, "aid")] if refused else []
    )


def test_sectors_beside_donors_answer_no_ask_by_country(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    """A classification's codes are no party. The source binds no sector either, which
    is its own issue."""
    by_sector = Breakdown(dimension=BreakdownDimension.SECTOR, level=0)
    aid, found = _by_country(
        requirement, source, on="origin", across=["country"], breakdown=by_sector
    )

    result = build(
        _answered_by(decision, [aid]),
        _translation(_retrieve(id="fetch", requirement_id="aid"), terminal=["fetch"]),
        discovered={"aid": found},
    )

    assert Code.COUNTRY_NOT_LISTED in _codes(result)


@pytest.mark.parametrize(
    ("verb", "left", "right", "refused"),
    [
        ("ranked quotient", "destination", "destination", False),
        ("ranked quotient", "destination", "origin", True),
        ("join", "observationAbout", "destination", False),
        ("join", "observationAbout", "origin", True),
        ("join", "origin", "observationAbout", True),
        ("quotient", "destination", "destination", False),
        ("quotient", "destination", "origin", True),
        ("quotient", "origin", "destination", True),
        ("share", "destination", "origin", True),
        ("share", "origin", "destination", True),
    ],
)
def test_an_ask_by_country_reads_both_sides_of_a_pair(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    verb: str,
    left: str,
    right: str,
    refused: bool,
) -> None:
    """Two reads across `country`, each open on its own column, paired country by country,
    and the pair ranked."""
    aid, found = _by_country(requirement, source, on=left, across=["country"])
    other, places = _by_country(requirement, source, on=right, across=["country"])
    discovered = {
        "aid": found,
        "other": places.model_copy(
            update={
                "spec_id": SPEC_OTHER,
                "identity": {**(places.identity or {}), "provenance": SPEC_OTHER},
            }
        ),
    }
    pair: EvidenceRequirement
    paired: Operation
    if verb == "join":
        pair = JoinRequirement(id="both", decision_ids=["measure"], left_id="aid", right_id="other")
        paired = JoinOperation(id="both", requirement_id="both", left="fetch", right="other")
    else:
        fields: dict[str, Any] = {
            "axis": "country",
            **(
                {"denominator_axis": "country"}
                if "quotient" in verb
                else {"denominator_scope": DenominatorScope.PER_AXIS}
            ),
        }
        ratio, divided = (
            (QuotientRequirement, QuotientOfOperation)
            if "quotient" in verb
            else (ShareOfRequirement, ShareOfOperation)
        )
        pair = ratio(
            id="both",
            decision_ids=["measure"],
            numerator=RequirementSide(input_id="aid"),
            denominator=RequirementSide(input_id="other"),
            **fields,
        )
        paired = divided(
            id="both",
            requirement_id="both",
            numerator=Side(input="fetch"),
            denominator=Side(input="other"),
            **fields,
        )

    last = "both"
    requirements = [aid, other.model_copy(update={"id": "other"}), pair]
    steps = [paired]
    if verb.startswith("ranked"):
        last = "top"
        rank: dict[str, Any] = {
            "direction": RankDirection.HIGHEST_FIRST,
            "among": RankAmong.POPULATION,
            "axis": "country",
            "limit": 10,
            "window_start": 2024,
            "window_end": 2024,
        }
        requirements.append(
            RankRequirement(
                id="top", decision_ids=["measure", "every_country"], input_id="both", **rank
            )
        )
        steps.append(RankOperation(id="top", requirement_id="top", input="both", **rank))

    result = build(
        _answered_by(
            decision,
            requirements,
            outputs=[last],
            decisions=[
                decision(slot="every_country", fixes=DecisionFixes(among=RankAmong.POPULATION))
            ]
            if last == "top"
            else [],
        ),
        _translation(
            _retrieve(id="fetch", requirement_id="aid"),
            _retrieve(id="other", requirement_id="other", spec_id=SPEC_OTHER),
            *steps,
            terminal=[last],
        ),
        discovered=discovered,
    )

    assert _codes(result) == ([Code.COUNTRY_NOT_LISTED] if refused else [])


@pytest.mark.parametrize("filtered", [False, True], ids=["by-the-side", "by-a-filter"])
def test_an_ask_by_country_may_divide_by_one_of_the_donors_a_read_names(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    filtered: bool,
) -> None:
    """Each recipient's aid as a share of one donor's, from a read naming two."""
    aid, found = _by_country(requirement, source, on="destination", across=["country"])
    donors = [Entity(name=name, role="donor") for name in ("Kenya", "Uganda")]
    whole, givers = _by_country(requirement, source, on="origin", names=donors)
    fields: dict[str, Any] = {"axis": "country", "denominator_scope": DenominatorScope.POOLED}
    kept, kept_op = _filter_over(
        "whole",
        id="kept",
        predicates=(EntityIn(names=("Kenya",), role="donor"),),
        reads="whole",
    )
    one = {"entity": None if filtered else "Kenya"}
    of = "kept" if filtered else "whole"
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure", "pooled"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id=of, **one),
        **fields,
    )
    plan = _answered_by(
        decision,
        [aid, whole.model_copy(update={"id": "whole"}), *([kept] if filtered else []), share],
        outputs=["share"],
        decisions=[
            decision(slot="pooled", fixes=DecisionFixes(denominator_scope=DenominatorScope.POOLED))
        ],
    )

    result = build(
        plan,
        _translation(
            _retrieve(id="fetch", requirement_id="aid"),
            _retrieve(id="whole", requirement_id="whole", spec_id=SPEC_OTHER),
            *([kept_op] if filtered else []),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="fetch"),
                denominator=Side(input=of, **one),
                **fields,
            ),
            terminal=["share"],
        ),
        discovered={"aid": found, "whole": givers.model_copy(update={"spec_id": SPEC_OTHER})},
    )

    assert _codes(result) == []


@pytest.mark.parametrize(
    ("second_on", "declined", "refused"),
    [
        pytest.param("destination", False, False, id="one-output-lists-countries"),
        pytest.param("origin", False, True, id="both-list-donors"),
        pytest.param("origin", True, False, id="breakdown-declined"),
    ],
)
def test_an_ask_by_country_needs_one_output_that_lists_countries(
    build: Callable[..., CompileResult],
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    second_on: str,
    declined: bool,
    refused: bool,
) -> None:
    """The first output lists donors, the second the parties on `second_on`."""
    aid, found = _by_country(requirement, source, on="origin", across=["country"])
    other, places = _by_country(requirement, source, on=second_on, across=["country"])
    decline = Decline(ask="aid by country", code=UnsupportedOperation.BREAKDOWN_NOT_KEPT, ask_ref=0)

    result = build(
        _answered_by(
            decision,
            [aid, other.model_copy(update={"id": "other"})],
            outputs=["aid", "other"],
            declined=[decline] if declined else [],
        ),
        _translation(
            _retrieve(id="fetch", requirement_id="aid"),
            _retrieve(id="other", requirement_id="other", spec_id=SPEC_OTHER),
            terminal=["fetch", "other"],
        ),
        discovered={"aid": found, "other": places.model_copy(update={"spec_id": SPEC_OTHER})},
    )

    assert _codes(result) == ([Code.COUNTRY_NOT_LISTED] if refused else [])
