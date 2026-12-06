"""Tests for rolling periods in the compiler: the steps it writes and what a run fills in.

Every case compiles against the real `data-mcp` and `analysis-mcp` surface and
the production capability table, since the `rolling` argument is the tools' own
and a compiled step has to fit it as served. Where a step's arguments are
completed with a resolved period, analysis-mcp's own op-spec models read them.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from analysis_mcp.opspec.models import (
    FilterOpSpec,
    GrowthOpSpec,
    PairingInvalidError,
    RankOpSpec,
    with_anchor_key,
)
from analysis_mcp.server import mcp as analysis_mcp
from data_mcp.server import mcp as data_mcp
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_analysis_engine.rolling import PairingKeysUnstatedError, anchor_populations
from harness.pipeline.compilation import compile as compiler_compile
from harness.pipeline.compilation import rolling as compiler_rolling
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.issues import CompileIssueCode, CompileResult
from harness.pipeline.compilation.rolling import (
    ANCHOR_KEY_PARAMETER,
    AnchorGroup,
    PopulationsDifferError,
    RollingBound,
    Root,
    anchor_groups,
    group_populations,
    is_rolling,
    resolved_arguments,
    rolling_bounds,
)
from harness.pipeline.compilation.shapes import shapes_for
from harness.pipeline.surface.capabilities import CAPABILITIES, schema_drift
from harness.pipeline.surface.frame_columns import (
    FrameColumns,
    UnboundColumnError,
    bound_arguments,
    bound_populations,
    frame_columns,
)
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolSchema
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import Decision, DecisionFixes, PlanStatus
from harness.plan.model.plan import Plan, split_of
from harness.plan.model.requirements import (
    AggregateRequirement,
    AskAnswer,
    ComparisonRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    FirstYear,
    GrowthRequirement,
    QuotientRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    open_window,
)
from harness.plan.search.envelope import source_from_spec_block
from harness.plan.search.families import member_digest
from harness.plan.shapes.rules import FIXED, EndDrift, PeriodDrift, StartDrift
from harness.plan.state.plan_slots import retrieves_period
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    FilterOperation,
    GrowthOperation,
    Operation,
    QuotientOfOperation,
    RankOperation,
    Reduction,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    SumOfOperation,
    Translation,
)
from harness.plan.terms.records import (
    EntityIn,
    GroupBy,
    Period,
    PeriodThreshold,
    PlaceLevel,
    PlaceType,
    RankAmong,
    RankDirection,
    RelativePeriod,
    RollingWindow,
    StatVarReading,
    ValueThreshold,
)
from harness.plan.terms.workflow import (
    ArtifactKind,
    Binding,
    OpenAxis,
    OpenEntityAxis,
    ResolvedEntity,
    SelectedSource,
    ToolId,
    Workflow,
    WorkflowStep,
)
from harness.public_mcp.ops import vouched_executor
from pydantic import JsonValue
from submission.service import _open_window

SPEC_DEBT = "spec_" + "a" * 32
SPEC_GDP = "spec_" + "b" * 32
FRAME = {"spec_id": "ops_" + "1" * 32, "content_version": "cv_" + "2" * 32}
ANCHOR_KEY = "rak_" + "0" * 32
FILTER = ToolId(server="analysis-mcp", name="filter")

LATEST = {"anchor": "latest", "offset": 0, "rule": "half1"}
FIVE_BACK = {"anchor": "latest", "offset": -5, "rule": "half1"}
KENYA_ALONE = [{"spec_id": SPEC_DEBT, "bindings": {"destination": ["country/KEN"]}}]

LAST_FIVE = RollingWindow(
    window_start=RelativePeriod(offset=-5), window_end=RelativePeriod(offset=0)
)

DecisionFactory = Callable[..., Decision]
RequirementFactory = Callable[..., DatasetRequirement]
SourceFactory = Callable[..., SelectedSource]
Compile = Callable[..., CompileResult]


@pytest.fixture
async def live() -> dict[str, ToolSchema]:
    surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=vouched_executor)
    return {schema.name: schema for schema in await surface.list_tools()}


@pytest.fixture
def build(live: dict[str, ToolSchema], source: SourceFactory) -> Compile:
    """Compile against the live surface, with the open copy of Kenya's source discovered."""

    def _compile(
        requirements: Sequence[EvidenceRequirement],
        operations: Sequence[Operation],
        *,
        terminal: Sequence[str],
        decisions: Sequence[Decision],
        discovered: dict[str, SelectedSource] | None = None,
        answer_mode: AnswerMode = AnswerMode.COMPUTED,
        first_years: dict[str, int] | None = None,
        asks: Sequence[AskAnswer] = (),
    ) -> CompileResult:
        plan = Plan(
            question="How has Kenya's debt service changed over the last five years?",
            answer_mode=answer_mode,
            decisions=decisions,
            evidence_requirements=requirements,
            asks=[f"ask {ask.ask}" for ask in asks],
            answered=asks,
            first_years=_first_years(requirements, first_years),
            status=PlanStatus.DRAFT,
        )
        # Compile reads the plan as it is recorded, with its whole-history reads split.
        split = split_of(plan)
        plan = Plan.model_validate(
            {
                **plan.model_dump(),
                "evidence_requirements": split.requirements,
                "rolling_copies": split.copies,
            }
        )
        return compile_plan(
            plan=plan,
            translation=Translation(operations=tuple(operations), terminal=tuple(terminal)),
            schemas=live,
            discovered={"annual_debt_service": source()} if discovered is None else discovered,
            capabilities=CAPABILITIES,
        )

    return _compile


def _first_years(
    requirements: Sequence[EvidenceRequirement], stated: dict[str, int] | None
) -> tuple[FirstYear, ...]:
    """The first year on record of each open dataset, from `stated` or else its period's start, which splits nothing."""
    stated = stated or {}
    return tuple(
        FirstYear(requirement_id=r.id, year=stated.get(r.id, r.period.start))
        for r in requirements
        if isinstance(r, DatasetRequirement) and r.period_end_open
    )


def _retrieve(**overrides: Any) -> RetrieveOperation:
    fields: dict[str, Any] = {
        "id": "debt",
        "requirement_id": "annual_debt_service",
        "spec_id": SPEC_DEBT,
    }
    return RetrieveOperation(**(fields | overrides))


def _growth_pair(
    *, input_id: str = "annual_debt_service", reads: str = "debt", **overrides: Any
) -> tuple[GrowthRequirement, GrowthOperation]:
    """A growth over the last five years, as a requirement and the operation carrying it out."""
    fields: dict[str, Any] = {"window_start": 2019, "window_end": 2024, "rolling": LAST_FIVE}
    fields |= overrides
    return (
        GrowthRequirement(
            id="growth_of_debt", decision_ids=["measure"], input_id=input_id, **fields
        ),
        GrowthOperation(id="change", requirement_id="growth_of_debt", input=reads, **fields),
    )


def _rank_pair(**overrides: Any) -> tuple[RankRequirement, RankOperation]:
    """A rank of the last five years' totals, as a requirement and its operation."""
    fields: dict[str, Any] = {
        "direction": RankDirection.HIGHEST_FIRST,
        "among": RankAmong.POPULATION,
        "reduction": Reduction.SUM,
        "window_start": 2019,
        "window_end": 2024,
        "rolling": LAST_FIVE,
    } | overrides
    return (
        RankRequirement(
            id="ranked",
            decision_ids=["measure", "population"],
            input_id="annual_debt_service",
            **fields,
        ),
        RankOperation(id="ranked", requirement_id="ranked", input="debt", **fields),
    )


def _population_decision(decision: DecisionFactory) -> Decision:
    return decision(slot="population", fixes=DecisionFixes(among=RankAmong.POPULATION))


def _newest_year_pair(
    *, input_id: str = "annual_debt_service", reads: str = "debt", extra: tuple[Any, ...] = ()
) -> tuple[FilterRequirement, FilterOperation]:
    """A filter keeping the newest year, as a requirement and its operation."""
    predicates = (PeriodThreshold(op="eq", year=2024, rolling=RelativePeriod(offset=0)), *extra)
    return (
        FilterRequirement(
            id="newest", decision_ids=["measure"], input_id=input_id, predicates=predicates
        ),
        FilterOperation(id="newest", requirement_id="newest", input=reads, predicates=predicates),
    )


def _step(result: CompileResult, step_id: str) -> WorkflowStep:
    assert result.ok, result.issues
    assert result.workflow is not None
    return next(step for step in result.workflow.steps if step.id == step_id)


def _codes(result: CompileResult) -> list[CompileIssueCode]:
    return [issue.code for issue in result.issues]


# --- What a rolling step carries ----------------------------------------------------


def test_a_rolling_growth_keeps_its_planned_years_and_adds_the_overlay(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    live: dict[str, ToolSchema],
) -> None:
    growth_req, change = _growth_pair()

    result = build(
        [requirement(period_end_open=True), growth_req],
        [_retrieve(), change],
        terminal=["change"],
        decisions=[decision()],
    )

    step = _step(result, "change")
    assert step.args == {
        "window_start": "2019",
        "window_end": "2024",
        "entity_by": ["destination"],
        "rolling": {"window_start": FIVE_BACK, "window_end": LATEST, "population": KENYA_ALONE},
    }
    # The retrieval is of the open copy as approved: no scope is written.
    assert _step(result, "debt").args == {"spec_id": SPEC_DEBT, "without_party_totals": True}
    # The key names a resolution that exists only once the retrievals have run.
    assert ANCHOR_KEY_PARAMETER not in step.args
    assert is_rolling(step)
    assert step.input_schema_hash == live["growth"].input_schema_hash
    assert schema_drift(CAPABILITIES, live) == []


def test_a_window_rolling_at_its_end_alone_writes_one_reference(
    build: Compile, decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    since_2015 = RollingWindow(window_end=RelativePeriod(offset=0))
    growth_req, change = _growth_pair(window_start=2015, rolling=since_2015)

    result = build(
        [requirement(period_end_open=True), growth_req],
        [_retrieve(), change],
        terminal=["change"],
        decisions=[decision()],
    )

    step = _step(result, "change")
    assert step.args["window_start"] == "2015"
    assert step.args["rolling"] == {"window_end": LATEST, "population": KENYA_ALONE}


def test_a_rolling_rank_keeps_its_planned_years_and_adds_the_overlay(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    two = requirement(
        entities=[Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")],
        period_end_open=True,
    )
    ranked_req, ranked = _rank_pair()

    result = build(
        [two, ranked_req],
        [_retrieve(), ranked],
        terminal=["ranked"],
        decisions=[decision(), _population_decision(decision)],
        discovered={"annual_debt_service": wide_source()},
    )

    step = _step(result, "ranked")
    assert step.args["window_start"] == "2019"
    assert step.args["window_end"] == "2024"
    assert step.args["rolling"] == {
        "window_start": FIVE_BACK,
        "window_end": LATEST,
        "population": [
            {"spec_id": SPEC_DEBT, "bindings": {"destination": ["country/GHA", "country/KEN"]}}
        ],
    }
    assert ANCHOR_KEY_PARAMETER not in step.args


def _yearly_totals(*, rolling: bool) -> tuple[list[EvidenceRequirement], list[Operation]]:
    """Kenya's debt service summed each year, its growth over the last five years
    then rolling or fixed."""
    totals = AggregateRequirement(
        id="totals",
        decision_ids=["measure"],
        input_id="annual_debt_service",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    summed = AggregateOperation(
        id="totals",
        requirement_id="totals",
        input="debt",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    growth_req, change = _growth_pair(
        input_id="totals", reads="totals", **({} if rolling else {"rolling": None})
    )
    return [totals, growth_req], [summed, change]


# A family of two StatVars served, summable over its one open axis.
_FAMILY: dict[str, Any] = {
    "served_count": 2,
    "shape_member_count": 2,
    "shape_member_digest": member_digest(["DebtServicePaid", "DebtServiceDue"]),
    "open_axes": (OpenAxis(property="debtInstrument", summable=True),),
}
_REFUSED = [CompileIssueCode.INPUT_SHAPE_UNSUPPORTED]


@pytest.mark.parametrize(
    ("reading", "steps", "overrides", "issues"),
    [
        (StatVarReading.SEPARATE, "growth", {}, _REFUSED),
        (StatVarReading.SEPARATE, "rank", {}, _REFUSED),
        (StatVarReading.SEPARATE, "totals-then-growth", {}, _REFUSED),
        (StatVarReading.SUM, "growth", {}, []),
        (StatVarReading.SUM, "totals-then-growth", {}, []),
        (StatVarReading.SEPARATE, "totals-then-fixed-growth", {}, []),
        # A dataset about places has no party totals to cut.
        (
            StatVarReading.SEPARATE,
            "growth",
            {
                "source": {
                    "entities": (ResolvedEntity(role="place", ref="country/KEN", label="Kenya"),)
                }
            },
            [],
        ),
        # A family whose membership is not settled may hold several StatVars, which the
        # runner would sum on read, and the compiler cannot tell.
        (
            StatVarReading.SEPARATE,
            "growth",
            {"source": {"served_count": None, "stat_var_member_count": 1}},
            _REFUSED,
        ),
        (
            StatVarReading.SEPARATE,
            "growth",
            {"source": {"served_count": None, "stat_var_member_count": None}},
            _REFUSED,
        ),
        # A source searched with an end year refuses the rolling step on its own
        # account, and only that.
        (
            StatVarReading.SEPARATE,
            "growth",
            {
                "source": {
                    "identity": {
                        "stat_var": "DebtServicePaid",
                        "requested_window": {"kind": "range", "start_year": 2015, "end_year": 2024},
                    }
                }
            },
            [CompileIssueCode.ROLLING_NEEDS_OPEN_PERIOD],
        ),
    ],
    ids=[
        "growth-sums-on-read",
        "rank-sums-on-read",
        "total-under-the-growth-sums-on-read",
        "growth-over-the-family-read-summed",
        "total-of-the-family-read-summed",
        "fixed-growth-sums-on-read",
        "no-flow-role",
        "membership-unsettled",
        "membership-uncounted",
        "closed-period",
    ],
)
def test_a_rolling_step_over_a_flow_family_summed_on_read_asks_for_it_read_summed(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    reading: StatVarReading,
    steps: str,
    overrides: dict[str, Any],
    issues: list[CompileIssueCode],
) -> None:
    """A run resolves its newest year over the flow retrieval as fetched, its party
    totals cut, and checks every root the rolling call read against it. A step reading
    the family of two StatVars, summable over its one open axis, sums it on read into a
    version of its own, which dfo-apis names no base for, since the cut can drop
    periods, so the rolling call would read a root its year was not resolved over. Read
    summed at retrieval, the newest year and the call read one version."""
    family = source(**(_FAMILY | overrides.get("source", {})))
    dataset = requirement(period_end_open=True, stat_vars=reading)
    decisions = [decision()]
    if steps == "growth":
        growth_req, change = _growth_pair()
        requirements, operations, terminal = [growth_req], [change], "change"
    elif steps == "rank":
        ranked_req, ranked = _rank_pair()
        requirements, operations, terminal = [ranked_req], [ranked], "ranked"
        decisions.append(_population_decision(decision))
    else:
        requirements, operations = _yearly_totals(rolling=steps == "totals-then-growth")
        terminal = "change"

    result = build(
        [dataset, *requirements],
        [_retrieve(), *operations],
        terminal=[terminal],
        decisions=decisions,
        discovered={"annual_debt_service": family},
    )

    assert [issue.code for issue in result.issues] == issues
    assert all(issue.operation_id == terminal for issue in result.issues)


def test_a_year_filter_rolling_from_its_start_reads_the_copy_of_its_dataset_and_leaves_the_series_alone(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    """The filter keeps 2012, before the stated 2015. It reads its dataset from the first
    year on record, 1990 (`planner.plan.whole_history_split`), so it reads a copy and the
    series answer keeps the stated 2015-2024."""
    predicates = (PeriodThreshold(op="eq", year=2012, rolling=RelativePeriod(offset=-12)),)

    result = build(
        [
            requirement(period_end_open=True),
            FilterRequirement(
                id="then",
                decision_ids=["measure"],
                input_id="annual_debt_service",
                predicates=predicates,
            ),
        ],
        [
            _retrieve(),
            _retrieve(id="debt_history", requirement_id="annual_debt_service_history"),
            FilterOperation(
                id="then", requirement_id="then", input="debt_history", predicates=predicates
            ),
        ],
        terminal=["debt", "then"],
        decisions=[decision()],
        discovered={
            "annual_debt_service": source(),
            "annual_debt_service_history": source(),
        },
        first_years={"annual_debt_service": 1990},
        asks=[
            AskAnswer(ask=0, outputs=("annual_debt_service",)),
            AskAnswer(ask=1, outputs=("then",)),
        ],
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    (group,) = anchor_groups(result.workflow)
    assert group.steps == ("then",)
    assert group.roots == ("debt_history",)


def test_a_growth_rolling_from_its_start_before_the_stated_period_reads_the_whole_history(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    """Stated 2019-2024 with 2010 on record, a growth over the last five years stated from
    2023 starts in 2018. Its copy of the dataset starts in 2010, so the window falls inside
    the years it reads, as the plan's own shape rule holds (`planner.plan._growth_shape`)."""
    growth_req, change = _growth_pair(window_start=2018, window_end=2023, reads="debt_history")

    result = build(
        [requirement(period=Period(start=2019, end=2024), period_end_open=True), growth_req],
        [
            _retrieve(),
            _retrieve(id="debt_history", requirement_id="annual_debt_service_history"),
            change,
        ],
        terminal=["debt", "change"],
        decisions=[decision()],
        discovered={
            "annual_debt_service": source(),
            "annual_debt_service_history": source(),
        },
        first_years={"annual_debt_service": 2010},
        asks=[
            AskAnswer(ask=0, outputs=("annual_debt_service",)),
            AskAnswer(ask=1, outputs=("growth_of_debt",)),
        ],
    )

    step = _step(result, "change")
    assert (step.args["window_start"], step.args["window_end"]) == ("2018", "2023")


def test_each_retrievals_shape_starts_in_the_year_its_pins_requested_window_starts(
    decision: DecisionFactory, requirement: RequirementFactory, source: SourceFactory
) -> None:
    """The window `submission.service` mints for a pin (`_open_window`) starts at the first year on
    record for a whole-history read and at the stated start otherwise, and `retrieves_period`
    accepts exactly that window. The shape the compiler resolves for the retrieval starts at the
    same year, so the frame holds what the pin retrieves."""
    dataset = requirement(period_end_open=True)
    then = FilterRequirement(
        id="then",
        decision_ids=["measure"],
        input_id=dataset.id,
        predicates=(PeriodThreshold(op="eq", year=2012, rolling=RelativePeriod(offset=-12)),),
    )
    plan = Plan(
        question="Q",
        decisions=[decision()],
        evidence_requirements=[dataset, then],
        asks=["ask 0", "ask 1"],
        answered=[AskAnswer(ask=0, outputs=(dataset.id,)), AskAnswer(ask=1, outputs=("then",))],
        first_years=[FirstYear(requirement_id=dataset.id, year=1990)],
    )
    split = split_of(plan)
    by_id = {r.id: r for r in split.requirements}
    retrievals = {
        "debt": _retrieve(),
        "debt_history": _retrieve(id="debt_history", requirement_id="annual_debt_service_history"),
    }

    shapes, issues = shapes_for(
        retrievals,
        requirements=by_id,
        sources={"debt": source(), "debt_history": source()},
        order=list(retrievals),
        whole_history=split.whole_history,
    )

    assert issues == []
    started = {step: shapes[step].shape.period.start for step in retrievals if step in shapes}
    assert started == {"debt": 2015, "debt_history": 1990}
    for step, operation in retrievals.items():
        requested = by_id[operation.requirement_id]
        assert isinstance(requested, DatasetRequirement)
        pinned = _open_window(requested, whole_history=split.whole_history)
        assert pinned == open_window(started[step])
        assert retrieves_period(pinned, requested, first_year=split.whole_history.get(requested.id))
        if requested.id in split.whole_history:
            stated = open_window(requested.period.start)
            assert not retrieves_period(
                stated, requested, first_year=split.whole_history[requested.id]
            )


def test_a_rolling_filter_states_the_reference_on_its_period_threshold_alone(
    build: Compile, decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    newest_req, newest = _newest_year_pair(extra=(ValueThreshold(op="gt", value=0.0),))

    result = build(
        [requirement(period_end_open=True), newest_req],
        [_retrieve(), newest],
        terminal=["newest"],
        decisions=[decision()],
    )

    step = _step(result, "newest")
    assert step.args == {
        "predicates": [
            {
                "kind": "ordered_threshold",
                "column": "time_period",
                "op": "eq",
                "value": "2024",
                "rolling": LATEST,
            },
            {"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 0.0},
        ],
        "rolling": {"population": KENYA_ALONE},
    }


def test_a_fixed_plan_names_no_rolling_step_and_no_ordering(
    build: Compile, decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    growth_req, change = _growth_pair(rolling=None)

    result = build(
        [requirement(), growth_req],
        [_retrieve(), change],
        terminal=["change"],
        decisions=[decision()],
    )

    step = _step(result, "change")
    assert step.args == {"window_start": "2019", "window_end": "2024", "entity_by": ["destination"]}
    assert not is_rolling(step)
    assert result.workflow is not None
    assert anchor_groups(result.workflow) == ()


def test_a_rolling_operation_resolves_the_shape_a_fixed_one_does(
    requirement: RequirementFactory, source: SourceFactory
) -> None:
    def resolved(rolling: RollingWindow | None) -> Any:
        _growth_req, change = _growth_pair(rolling=rolling)
        shapes, reasons = shapes_for(
            {"debt": _retrieve(), "change": change},
            requirements={"annual_debt_service": requirement(period_end_open=rolling is not None)},
            sources={"debt": source()},
            order=["debt", "change"],
            whole_history={},
        )
        assert reasons == []
        return shapes["change"].shape

    rolling, fixed = resolved(LAST_FIVE), resolved(None)

    assert replace(rolling, drift=FIXED) == fixed
    assert rolling.drift == PeriodDrift(
        start=StartDrift.ANCHOR, start_offset=-5, end=EndDrift.ANCHOR, end_offset=0
    )


# --- The population ------------------------------------------------------------------


def test_a_rolling_steps_population_and_roots_are_the_retrievals_it_reads(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    wide_source: SourceFactory,
) -> None:
    # Debt service names Kenya and Ghana and is narrowed to Kenya before the
    # growth; GDP is retrieved beside it and read by no rolling step. No step
    # reads both rolling steps, so each stands on a period of its own.
    debt = requirement(
        entities=[Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")],
        period_end_open=True,
    )
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    kenya = (EntityIn(names=("Kenya",)),)
    kenya_req = FilterRequirement(
        id="kenya", decision_ids=["measure"], input_id="annual_debt_service", predicates=kenya
    )
    kenya_op = FilterOperation(id="kenya", requirement_id="kenya", input="debt", predicates=kenya)
    newest_req, newest = _newest_year_pair(input_id="kenya", reads="kenya")
    growth_req, change = _growth_pair(input_id="kenya", reads="kenya")

    result = build(
        [debt, gdp, kenya_req, newest_req, growth_req],
        [
            _retrieve(),
            _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_GDP),
            kenya_op,
            newest,
            change,
        ],
        terminal=["change", "newest", "gdp"],
        decisions=[decision()],
        discovered={
            "annual_debt_service": wide_source(),
            "annual_gdp": source(spec_id=SPEC_GDP),
        },
        answer_mode=AnswerMode.SERIES,
    )

    assert result.ok, result.issues
    workflow = result.workflow
    assert workflow is not None
    expected = [{"spec_id": SPEC_DEBT, "bindings": {"destination": ["country/KEN"]}}]
    assert _step(result, "change").args["rolling"]["population"] == expected
    assert _step(result, "newest").args["rolling"] == {"population": expected}
    assert sorted(anchor_groups(workflow), key=lambda group: group.steps) == [
        AnchorGroup(steps=("change",), roots=("debt",), population=tuple(expected)),
        AnchorGroup(steps=("newest",), roots=("debt",), population=tuple(expected)),
    ]


def test_rolling_steps_one_step_reads_together_stand_on_one_period_over_both_datasets(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
) -> None:
    # The newest year of debt service and of GDP, compared: the comparison
    # reads both rolling filters, so one period is taken over both datasets.
    debt = requirement(period_end_open=True)
    gdp = requirement(id="annual_gdp", measure="gross domestic product", period_end_open=True)
    debt_req, debt_newest = _newest_year_pair()
    gdp_req, gdp_newest = _newest_year_pair(input_id="annual_gdp", reads="gdp")
    gdp_req = gdp_req.model_copy(update={"id": "gdp_newest"})
    gdp_newest = gdp_newest.model_copy(update={"id": "gdp_newest", "requirement_id": "gdp_newest"})
    gap_req = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="gdp_newest", entity="Kenya"),
        subtrahend=RequirementSide(input_id="newest", entity="Kenya"),
    )
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="newest", entity="Kenya"),
        right=Side(input="gdp_newest", entity="Kenya"),
    )

    result = build(
        [debt, gdp, debt_req, gdp_req, gap_req],
        [
            _retrieve(),
            _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_GDP),
            debt_newest,
            gdp_newest,
            gap,
        ],
        terminal=["gap"],
        decisions=[decision()],
        discovered={
            "annual_debt_service": source(),
            "annual_gdp": source(spec_id=SPEC_GDP),
        },
    )

    assert result.ok, result.issues
    assert result.workflow is not None
    (group,) = anchor_groups(result.workflow)
    assert sorted(group.steps) == ["gdp_newest", "newest"]
    assert sorted(group.roots) == ["debt", "gdp"]
    assert {population["spec_id"] for population in group.population} == {SPEC_DEBT, SPEC_GDP}
    assert (
        _step(result, "newest").args["rolling"]
        == _step(result, "gdp_newest").args["rolling"]
        == {"population": list(group.population)}
    )


def test_a_later_verbs_entity_binding_narrows_the_side_it_reads(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    two = requirement(
        entities=[Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")],
        period_end_open=True,
    )
    newest_req, newest = _newest_year_pair()
    gap_req = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="newest", entity="Ghana"),
        subtrahend=RequirementSide(input_id="newest", entity="Kenya"),
    )
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="newest", entity="Kenya"),
        right=Side(input="newest", entity="Ghana"),
    )

    result = build(
        [two, newest_req, gap_req],
        [_retrieve(), newest, gap],
        terminal=["gap"],
        decisions=[decision()],
        discovered={"annual_debt_service": wide_source()},
    )

    # One population for each side of the comparison, over the one dataset.
    assert _step(result, "newest").args["rolling"] == {
        "population": [
            {"spec_id": SPEC_DEBT, "bindings": {"destination": ["country/GHA"]}},
            {"spec_id": SPEC_DEBT, "bindings": {"destination": ["country/KEN"]}},
        ]
    }


def test_a_place_level_filter_holds_the_population_to_that_level(
    build: Compile, decision: DecisionFactory, place_scope_block: dict[str, Any]
) -> None:
    # Health spending in every country: the source leaves its places open, so
    # the population is every series at the level the filter keeps.
    open_place = source_from_spec_block(place_scope_block)
    health = DatasetRequirement(
        id="health",
        decision_ids=["measure"],
        measure="health spending per person",
        across=("country",),
        period=Period(start=2015, end=2024),
        period_end_open=True,
    )
    newest_req, newest = _newest_year_pair(
        input_id="health", reads="fetch", extra=(PlaceLevel(level=PlaceType.COUNTRY),)
    )

    result = build(
        [health, newest_req],
        [
            RetrieveOperation(id="fetch", requirement_id="health", spec_id=open_place.spec_id),
            newest,
        ],
        terminal=["newest"],
        decisions=[decision()],
        discovered={"health": open_place},
    )

    assert _step(result, "fetch").args["place_types"] is True
    assert _step(result, "newest").args["rolling"] == {
        "population": [
            {
                "spec_id": open_place.spec_id,
                "bindings": {},
                "levels": {"observationAbout_type": "Country"},
            }
        ]
    }


def test_a_rolling_rank_over_a_strict_country_filter_holds_the_population_to_countries(
    build: Compile, decision: DecisionFactory, source: SourceFactory
) -> None:
    # Every recipient's debt service, kept to the countries, ranked over the
    # last five years. The strict level reaches the rank's population, which the
    # compiler checks against analysis-mcp's op-spec rule once the populations walk
    # writes it (`harness.pipeline.surface.arguments.op_spec_errors`): a strict level names a level
    # column.
    every_recipient = source(
        entities=(), open_entity_axes=(OpenEntityAxis(column="destination", member_count=134),)
    )
    debt = DatasetRequirement(
        id="annual_debt_service",
        decision_ids=["measure"],
        measure="external debt service",
        across=("recipient",),
        period=Period(start=2015, end=2024),
        period_end_open=True,
    )
    predicates = (PlaceLevel(level=PlaceType.COUNTRY, role="recipient", strict=True),)
    countries_req = FilterRequirement(
        id="countries",
        decision_ids=["measure"],
        input_id="annual_debt_service",
        predicates=predicates,
    )
    countries = FilterOperation(
        id="countries", requirement_id="countries", input="debt", predicates=predicates
    )
    ranked_req, ranked = _rank_pair(axis="recipient")
    ranked_req = ranked_req.model_copy(update={"input_id": "countries"})
    ranked = ranked.model_copy(update={"input": "countries"})

    result = build(
        [debt, countries_req, ranked_req],
        [_retrieve(spec_id=every_recipient.spec_id), countries, ranked],
        terminal=["ranked"],
        decisions=[decision(), _population_decision(decision)],
        discovered={"annual_debt_service": every_recipient},
    )

    assert _step(result, "ranked").args["rolling"]["population"] == [
        {
            "spec_id": every_recipient.spec_id,
            "bindings": {},
            "levels": {"destination_type": "Country"},
            "strict_levels": ["destination_type"],
        }
    ]


# --- Issues --------------------------------------------------------------------------


def test_a_rolling_operation_over_a_dataset_with_a_fixed_end_is_refused(
    build: Compile, decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    # The plan's own rule refuses a rolling requirement over a closed dataset,
    # so the operation rolls where its requirement does not.
    growth_req, _ = _growth_pair(rolling=None)
    _, change = _growth_pair()

    result = build(
        [requirement(), growth_req],
        [_retrieve(), change],
        terminal=["change"],
        decisions=[decision()],
    )

    (issue,) = [
        issue for issue in result.issues if issue.code is CompileIssueCode.ROLLING_NEEDS_OPEN_PERIOD
    ]
    assert (issue.operation_id, issue.requirement_id) == ("change", "annual_debt_service")


@pytest.mark.parametrize(
    ("window", "refused"),
    [
        ({"kind": "range", "start_year": 2015, "end_year": 2026}, True),
        ({"kind": "range", "start_year": 2015}, False),
        ({"kind": "all"}, False),
    ],
    ids=["searched-with-an-end-year", "searched-with-no-end-year", "every-year"],
)
def test_a_rolling_operation_over_a_source_searched_with_an_end_year_is_refused(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    window: dict[str, Any],
    refused: bool,
) -> None:
    # The requirement is open from 2015; Search answered "since 2015" with the
    # source's identity as stated.
    growth_req, change = _growth_pair()
    searched = source()
    searched = searched.model_copy(
        update={"identity": {**(searched.identity or {}), "requested_window": window}}
    )

    result = build(
        [requirement(period_end_open=True), growth_req],
        [_retrieve(), change],
        terminal=["change"],
        decisions=[decision()],
        discovered={"annual_debt_service": searched},
    )

    found = [
        (issue.operation_id, issue.requirement_id)
        for issue in result.issues
        if issue.code is CompileIssueCode.ROLLING_NEEDS_OPEN_PERIOD
    ]
    assert found == ([("change", "annual_debt_service")] if refused else [])


def test_chains_that_keep_no_series_of_a_retrieval_leave_no_population(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    # The filter keeps Kenya and the side reading it names Ghana.
    two = requirement(
        entities=[Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")],
        period_end_open=True,
    )
    newest_req, newest = _newest_year_pair(extra=(EntityIn(names=("Kenya",)),))
    gap_req = ComparisonRequirement(
        id="gap",
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
        subtrahend=RequirementSide(input_id="newest", entity="Ghana"),
    )
    gap = CompareOperation(
        id="gap",
        requirement_id="gap",
        left=Side(input="newest", entity="Ghana"),
        right=Side(input="debt", entity="Kenya"),
    )

    result = build(
        [two, newest_req, gap_req],
        [_retrieve(), newest, gap],
        terminal=["gap"],
        decisions=[decision()],
        discovered={"annual_debt_service": wide_source()},
    )

    assert _codes(result) == [CompileIssueCode.ROLLING_POPULATION_UNUSABLE]
    assert result.issues[0].requirement_id == "annual_debt_service"


def test_a_walk_the_engine_refuses_leaves_no_population(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal of the engine's walk is reported on the plan's first rolling step, as
    a fault of the compiler, which no revision of the plan repairs, and compiles no workflow."""

    def refuse(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AnalysisRefused(EngineRefusal.op_spec_invalid(detail="a predicate is no object"))

    monkeypatch.setattr(compiler_rolling, "anchor_populations", refuse)
    newest_req, newest = _newest_year_pair()

    result = build(
        [requirement(period_end_open=True), newest_req],
        [_retrieve(), newest],
        terminal=["newest"],
        decisions=[decision()],
        discovered={"annual_debt_service": wide_source()},
    )

    assert _codes(result) == [CompileIssueCode.ROLLING_STEPS_REFUSED]
    assert result.issues[0].operation_id == "newest"
    assert result.workflow is None


@pytest.mark.parametrize(
    ("seam", "error"),
    [
        ("anchor_populations", PairingKeysUnstatedError()),
        ("_op_spec", PairingInvalidError("on names a column twice")),
    ],
    ids=["keys-unstated", "pairing-invalid"],
)
def test_a_pairing_the_walk_cannot_read_leaves_no_population(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
    seam: str,
    error: Exception,
) -> None:
    """A pairing the engine cannot key, or an `on` that pairs no columns member by
    member, is reported on the plan's first rolling step as a population the
    compiler cannot state, and compiles no workflow."""

    def unreadable(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise error

    monkeypatch.setattr(compiler_rolling, seam, unreadable)
    newest_req, newest = _newest_year_pair()

    result = build(
        [requirement(period_end_open=True), newest_req],
        [_retrieve(), newest],
        terminal=["newest"],
        decisions=[decision()],
        discovered={"annual_debt_service": wide_source()},
    )

    assert _codes(result) == [CompileIssueCode.ROLLING_STEPS_REFUSED]
    assert result.issues[0].operation_id == "newest"
    assert result.workflow is None


def test_rolling_steps_carrying_different_populations_are_a_fault(
    build: Compile, decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    # The growth reads a rolling filter of the last six years, so the two stand
    # on one period.
    since = (PeriodThreshold(op="gte", year=2019, rolling=RelativePeriod(offset=-5)),)
    newest_req = FilterRequirement(
        id="newest", decision_ids=["measure"], input_id="annual_debt_service", predicates=since
    )
    newest = FilterOperation(id="newest", requirement_id="newest", input="debt", predicates=since)
    growth_req, change = _growth_pair(input_id="newest", reads="newest")
    result = build(
        [requirement(period_end_open=True), newest_req, growth_req],
        [_retrieve(), newest, change],
        terminal=["change"],
        decisions=[decision()],
    )
    assert result.workflow is not None
    (group,) = anchor_groups(result.workflow)
    assert sorted(group.steps) == ["change", "newest"]
    other = [{"spec_id": SPEC_GDP, "bindings": {}}]
    tampered = Workflow.model_validate(
        result.workflow.model_dump()
        | {
            "steps": [
                step.model_dump()
                | (
                    {"args": step.args | {"rolling": {"population": other}}}
                    if step.id == "newest"
                    else {}
                )
                for step in result.workflow.steps
            ]
        }
    )

    with pytest.raises(PopulationsDifferError):
        anchor_groups(tampered)


# --- What a run fills in ---------------------------------------------------------------


def _family_frame() -> FrameColumns:
    return frame_columns(
        role_keys=("financingRecipient", "financingProvider"),
        axis_by_column={"financingProvider": "origin", "financingRecipient": "destination"},
        compiled=("origin", "destination"),
    )


def _run_arguments(step: WorkflowStep, *, period: str) -> dict[str, JsonValue]:
    """`step`'s arguments as a run sends them: bound to the frames, then resolved at `period`."""
    bound = bound_arguments(
        step.tool,
        {**step.args, "frame_ref": FRAME},
        frames={"frame_ref": _family_frame()},
        roots={SPEC_DEBT: [_family_frame()]},
    )
    return resolved_arguments(bound, period=period, anchor_key=ANCHOR_KEY)


def test_a_resolved_growth_is_one_analysis_mcp_accepts(
    build: Compile, decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    growth_req, change = _growth_pair()
    result = build(
        [requirement(period_end_open=True), growth_req],
        [_retrieve(), change],
        terminal=["change"],
        decisions=[decision()],
    )

    arguments = _run_arguments(_step(result, "change"), period="2025")

    assert (arguments["window_start"], arguments["window_end"]) == ("2020", "2025")
    key = arguments.pop(ANCHOR_KEY_PARAMETER)
    assert key == ANCHOR_KEY
    op_spec = with_anchor_key(GrowthOpSpec.model_validate(arguments), key)
    assert op_spec.entity_by == ("financingRecipient",)
    assert op_spec.rolling is not None
    # The population names the retrieved frame's column, in the tool's own spelling.
    assert [p.model_dump() for p in op_spec.rolling.population] == [
        {"spec_id": SPEC_DEBT, "bindings": {"financingRecipient": ("country/KEN",)}}
    ]
    assert arguments["rolling"]["population"] == [
        {"spec_id": SPEC_DEBT, "bindings": {"financingRecipient": ["country/KEN"]}}
    ]


def test_a_resolved_rank_and_filter_are_ones_analysis_mcp_accepts(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
) -> None:
    ranked_req, ranked = _rank_pair()
    newest_req, newest = _newest_year_pair()
    result = build(
        [requirement(period_end_open=True), ranked_req, newest_req],
        [_retrieve(), ranked, newest],
        terminal=["ranked", "newest"],
        decisions=[decision(), _population_decision(decision)],
    )

    rank_arguments = _run_arguments(_step(result, "ranked"), period="2025")
    filter_arguments = _run_arguments(_step(result, "newest"), period="2025")

    assert rolling_bounds(rank_arguments) == (
        RollingBound(bound="window_start", offset=-5, period="2020", op=None),
        RollingBound(bound="window_end", offset=0, period="2025", op=None),
    )
    assert rolling_bounds(filter_arguments) == (
        RollingBound(bound="predicates/0", offset=0, period="2025", op="eq"),
    )
    # As compiled, the literals are the planned years.
    assert [b.period for b in rolling_bounds(_step(result, "ranked").args)] == ["2019", "2024"]
    assert rolling_bounds(_step(result, "debt").args) == ()
    rank_key = rank_arguments.pop(ANCHOR_KEY_PARAMETER)
    filter_key = filter_arguments.pop(ANCHOR_KEY_PARAMETER)
    rank_spec = with_anchor_key(RankOpSpec.model_validate(rank_arguments), rank_key)
    filter_spec = with_anchor_key(FilterOpSpec.model_validate(filter_arguments), filter_key)
    assert (rank_spec.window_start, rank_spec.window_end) == ("2020", "2025")
    assert [p.model_dump(exclude_none=True) for p in filter_spec.predicates] == [
        {
            "kind": "ordered_threshold",
            "column": "time_period",
            "op": "eq",
            "value": "2025",
            "rolling": LATEST,
        }
    ]
    assert rank_spec.rolling is not None and filter_spec.rolling is not None
    assert rank_spec.rolling.population == filter_spec.rolling.population


def test_a_rank_of_the_newest_year_alone_is_a_call_analysis_mcp_accepts(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
) -> None:
    # The input holds 2015-2024 and the window keeps one of them, so each
    # entity has one row and the call states no aggregation.
    newest = RollingWindow(
        window_start=RelativePeriod(offset=0), window_end=RelativePeriod(offset=0)
    )
    ranked_req, ranked = _rank_pair(
        reduction=None, window_start=2024, window_end=2024, rolling=newest
    )
    result = build(
        [requirement(period_end_open=True), ranked_req],
        [_retrieve(), ranked],
        terminal=["ranked"],
        decisions=[decision(), _population_decision(decision)],
    )

    step = _step(result, "ranked")
    assert (step.args["window_start"], step.args["window_end"]) == ("2024", "2024")
    assert "aggregation" not in step.args
    arguments = _run_arguments(step, period="2025")
    key = arguments.pop(ANCHOR_KEY_PARAMETER)
    spec = with_anchor_key(RankOpSpec.model_validate(arguments), key)
    assert (spec.window_start, spec.window_end, spec.aggregation) == ("2025", "2025", None)


def test_a_compiled_rolling_step_alone_is_not_a_call_analysis_mcp_accepts(
    build: Compile, decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    # Without its key a rolling step is refused by the tool, so nothing the
    # compiler writes can run before the newest period is resolved.
    growth_req, change = _growth_pair()
    result = build(
        [requirement(period_end_open=True), growth_req],
        [_retrieve(), change],
        terminal=["change"],
        decisions=[decision()],
    )
    op_spec = GrowthOpSpec.model_validate({**_step(result, "change").args, "frame_ref": FRAME})

    with pytest.raises(ValueError, match="anchor_key"):
        with_anchor_key(op_spec, None)


# --- Spelling a population the way the retrieved frames do ------------------------------

GDP_ALONE = {"spec_id": SPEC_GDP, "bindings": {"observationAbout": ["country/KEN"]}}


def _plain_frame() -> FrameColumns:
    return frame_columns(
        role_keys=("observationAbout",),
        axis_by_column={"observationAbout": None},
        compiled=("observationAbout",),
    )


def _rolling_filter_arguments() -> dict[str, JsonValue]:
    """A rolling filter over the GDP frame, in a workflow that also retrieves debt service."""
    return {
        "frame_ref": FRAME,
        "predicates": [
            {"kind": "category_match", "column": "observationAbout", "values": ["country/KEN"]},
            {
                "kind": "ordered_threshold",
                "column": "time_period",
                "op": "eq",
                "value": "2024",
                "rolling": LATEST,
            },
        ],
        "rolling": {"population": [*KENYA_ALONE, GDP_ALONE]},
    }


def test_a_population_is_spelled_by_its_own_retrieval_not_by_the_frame_the_step_reads() -> None:
    # The step reads the GDP frame, which carries no column on the
    # `destination` axis; the debt entry is spelled by the debt frame.
    bound = bound_arguments(
        FILTER,
        _rolling_filter_arguments(),
        frames={"frame_ref": _plain_frame()},
        roots={SPEC_DEBT: [_family_frame()], SPEC_GDP: [_plain_frame()]},
    )

    assert bound["rolling"] == {
        "population": [
            {"spec_id": SPEC_DEBT, "bindings": {"financingRecipient": ["country/KEN"]}},
            GDP_ALONE,
        ]
    }
    # The predicates keep their references and are spelled by the frame read.
    assert bound["predicates"] == _rolling_filter_arguments()["predicates"]


def test_a_rolling_step_given_no_retrieved_frames_is_refused() -> None:
    with pytest.raises(UnboundColumnError, match="rolling"):
        bound_arguments(FILTER, _rolling_filter_arguments(), frames={"frame_ref": _plain_frame()})


def test_a_population_over_a_dataset_no_retrieval_fetched_is_refused() -> None:
    with pytest.raises(UnboundColumnError, match=SPEC_DEBT):
        bound_populations([*KENYA_ALONE, GDP_ALONE], roots={SPEC_GDP: [_plain_frame()]})


def test_a_population_naming_a_role_its_frame_does_not_carry_is_refused() -> None:
    unbound = frame_columns(
        role_keys=("financingProvider",),
        axis_by_column={"financingProvider": "origin"},
        compiled=("origin", "destination"),
    )

    with pytest.raises(UnboundColumnError, match="'destination' role"):
        bound_populations(KENYA_ALONE, roots={SPEC_DEBT: [unbound]})


def test_two_retrievals_of_one_dataset_spelling_a_role_differently_are_refused() -> None:
    with pytest.raises(UnboundColumnError, match="'destination' role"):
        bound_populations(KENYA_ALONE, roots={SPEC_DEBT: [_family_frame(), None]})


def test_a_respelled_population_is_put_back_in_canonical_order() -> None:
    # `origin` sorts after `destination` as compiled, and `financingProvider`
    # before `financingRecipient` as retrieved.
    both: list[JsonValue] = [
        {
            "spec_id": SPEC_DEBT,
            "bindings": {"destination": ["country/KEN"], "origin": ["country/FRA"]},
        }
    ]

    (bound,) = bound_populations(both, roots={SPEC_DEBT: [_family_frame()]})

    assert bound == {
        "spec_id": SPEC_DEBT,
        "bindings": {
            "financingProvider": ["country/FRA"],
            "financingRecipient": ["country/KEN"],
        },
    }
    assert isinstance(bound, dict) and isinstance(bindings := bound["bindings"], dict)
    assert list(bindings) == ["financingProvider", "financingRecipient"]


_AID = "spec_" + "a" * 32
_GNI = "spec_" + "b" * 32
_REPORTER_COLUMNS = frozenset({"stat_var", "reporter", "time_period", "value", "unit"})
_FRAME = Binding(from_step="placeholder", output=ArtifactKind.FRAME_REF)


def test_a_narrowing_above_a_compare_holds_on_the_side_its_output_takes_its_columns_from() -> None:
    """A filter above a `compare` narrows the compare's output, whose columns are its
    right side's (`dfo_analysis_engine.engine.paired.DATA_SIDE`). The other side keeps
    only what crosses the compare's keys, and an unkeyed compare passes nothing. The
    compiler's populations are those of the tree a stored recipe states for the steps."""
    predicate = {"kind": "category_match", "column": "reporter", "values": ["dcid:USA"]}
    rolling = {"window_end": {"anchor": "latest", "offset": 0, "rule": "half1"}}
    written: dict[str, tuple[dict[str, Any], dict[str, Binding]]] = {
        "aid": ({}, {}),
        "gni": ({}, {}),
        "compared": (
            {},
            {
                "frame_ref": _FRAME.model_copy(update={"from_step": "aid"}),
                "right_frame_ref": _FRAME.model_copy(update={"from_step": "gni"}),
            },
        ),
        "kept": (
            {"predicates": [predicate]},
            {"frame_ref": _FRAME.model_copy(update={"from_step": "compared"})},
        ),
        "grown": (
            {"window_start": "2019", "window_end": "2024", "rolling": rolling},
            {"frame_ref": _FRAME.model_copy(update={"from_step": "kept"})},
        ),
    }
    roots = {
        "aid": Root(spec_id=_AID, columns=_REPORTER_COLUMNS, named={}),
        "gni": Root(spec_id=_GNI, columns=_REPORTER_COLUMNS, named={}),
    }
    verbs = {"compared": "compare", "kept": "filter", "grown": "growth"}
    frame_slots = {
        "compared": ["frame_ref", "right_frame_ref"],
        "kept": ["frame_ref"],
        "grown": ["frame_ref"],
    }

    compiled = group_populations(
        written,
        members=["grown"],
        terminal=["grown"],
        roots=roots,
        verbs=verbs,
        frame_slots=frame_slots,
    ).population

    def stored(step_id: str) -> dict[str, Any]:
        if step_id in roots:
            return {"root": list(roots).index(step_id)}
        arguments, bindings = written[step_id]
        return {
            "op_spec": {"verb": verbs[step_id], "parameters": arguments},
            "inputs": {slot: stored(binding.from_step) for slot, binding in bindings.items()},
        }

    recipe = anchor_populations(
        stored("grown"),
        [{"dataset": {"spec_id": _AID}}, {"dataset": {"spec_id": _GNI}}],
        root_columns=[_REPORTER_COLUMNS, _REPORTER_COLUMNS],
    )
    assert compiled == recipe
    assert recipe == [
        {"spec_id": _AID, "bindings": {}},
        {"spec_id": _GNI, "bindings": {"reporter": ["dcid:USA"]}},
    ]


_PAIRED = {"recipient": "observationAbout"}


@pytest.mark.parametrize(
    ("tool", "operation", "on", "keys"),
    [
        ("compare", None, _PAIRED, _PAIRED),
        ("compare", "difference", _PAIRED, _PAIRED),
        ("compare", "sum", _PAIRED, _PAIRED),
        ("sum_of", None, _PAIRED, _PAIRED),
        ("compare", None, ["recipient"], {"recipient": "recipient"}),
        ("sum_of", None, ["recipient"], {"recipient": "recipient"}),
    ],
    ids=["compare", "compare-difference", "compare-sum", "sum_of", "compare-list", "sum_of-list"],
)
def test_a_rolling_step_over_a_pairing_keys_it_as_the_tool_reads_on(
    tool: str,
    operation: str | None,
    on: dict[str, str] | list[str],
    keys: dict[str, str],
) -> None:
    """Both tools take `on` from the left side's column to the right side's, so a
    pairing of two differently named columns is keyed the same way under each, as
    the engine reads the op-spec the tool sends. A list of columns both sides name
    alike pairs each with itself."""
    rolling = {"window_end": {"anchor": "latest", "offset": 0, "rule": "half1"}}
    arguments: dict[str, Any] = {"on": on}
    if operation is not None:
        arguments["operation"] = operation
    written: dict[str, tuple[dict[str, Any], dict[str, Binding]]] = {
        "aid": ({}, {}),
        "gni": ({}, {}),
        "paired": (
            arguments,
            {
                "frame_ref": _FRAME.model_copy(update={"from_step": "aid"}),
                "right_frame_ref": _FRAME.model_copy(update={"from_step": "gni"}),
            },
        ),
        "grown": (
            {"window_start": "2019", "window_end": "2024", "rolling": rolling},
            {"frame_ref": _FRAME.model_copy(update={"from_step": "paired"})},
        ),
    }
    columns = frozenset({"stat_var", "time_period", "value", "unit"})
    roots = {
        "aid": Root(spec_id=_AID, columns=columns | {"recipient"}, named={}),
        "gni": Root(spec_id=_GNI, columns=columns | set(keys.values()), named={}),
    }

    compiled = group_populations(
        written,
        members=["grown"],
        terminal=["grown"],
        roots=roots,
        verbs={"paired": tool, "grown": "growth"},
        frame_slots={"paired": ["frame_ref", "right_frame_ref"], "grown": ["frame_ref"]},
    ).population

    assert compiled == [
        {
            "pair": [
                [{"spec_id": _AID, "bindings": {}}],
                [{"spec_id": _GNI, "bindings": {}}],
            ],
            "keys": keys,
        }
    ]


@pytest.mark.parametrize(
    ("tool", "operation", "verb"),
    [
        ("compare", "difference", "compare"),
        ("compare", "sum", "sum_of"),
        ("share_of", "share", "share_of"),
        ("share_of", "quotient", "quotient_of"),
    ],
    ids=["compare-difference", "compare-sum", "share_of-share", "share_of-quotient"],
)
def test_a_two_sided_step_is_read_as_the_verb_its_tool_sends(
    tool: str, operation: str, verb: str
) -> None:
    """A recipe's tree names the op-spec's verb, which the tool picks from its
    `operation`, and `operation` is no op-spec parameter."""
    other = "right_frame_ref" if tool == "compare" else "denominator_frame_ref"
    frames = {"frame_ref": FRAME, other: FRAME}

    node = compiler_rolling._op_spec(tool, {**frames, "operation": operation})

    assert node == {"verb": verb, "parameters": frames}


@pytest.mark.parametrize(
    ("tool", "on"),
    [
        ("sum_of", ["recipient", "recipient"]),
        ("sum_of", [{"a": "b"}]),
        ("sum_of", {"recipient": "place", "donor": "place"}),
        ("compare", {"recipient": "place", "donor": "place"}),
        ("compare", {"recipient": ["place"]}),
    ],
    ids=[
        "repeated",
        "not-a-column",
        "sum-of-two-to-one",
        "compare-two-to-one",
        "compare-maps-not-a-column",
    ],
)
def test_a_pairing_of_no_columns_member_by_member_is_refused_as_the_tool_refuses_it(
    tool: str, on: object
) -> None:
    """`on` is read as the op-spec the tool builds reads it
    (`analysis_mcp.runner.verbs.op_spec_of`), so a column named twice, a list item or
    mapping entry that is no column name, or two columns paired with one is refused,
    not collapsed into a key map or left to fail on an unhashable item."""
    slots = ("frame_ref", "right_frame_ref")

    with pytest.raises(PairingInvalidError):
        compiler_rolling._op_spec(tool, {**dict.fromkeys(slots), "on": on}, frame_slots=slots)


# --- Two-sided steps on a rolling chain ------------------------------------------------

_ROLLING_COMPILED = (
    Path(__file__).parent.parent.parent
    / "fixtures"
    / "pipeline"
    / "rolling_compiled_arguments.json"
)


def _two_sided(
    kind: str, left: str, right: str, *, reads: tuple[str, str]
) -> tuple[EvidenceRequirement, Operation]:
    """A `kind` step named `two` over Kenya's slice of `left` and of `right`, as a
    requirement and the operation carrying it out. `reads` names the operations the
    sides read."""
    sides = (
        RequirementSide(input_id=left, entity="Kenya"),
        RequirementSide(input_id=right, entity="Kenya"),
    )
    on = (Side(input=reads[0], entity="Kenya"), Side(input=reads[1], entity="Kenya"))
    named = {"id": "two", "decision_ids": ["measure"]}
    ids = {"id": "two", "requirement_id": "two"}
    if kind == "compare":
        return (
            ComparisonRequirement(**named, minuend=sides[1], subtrahend=sides[0]),
            CompareOperation(**ids, left=on[0], right=on[1]),
        )
    if kind == "sum_of":
        return (
            SumOfRequirement(**named, left=sides[0], right=sides[1]),
            SumOfOperation(**ids, left=on[0], right=on[1]),
        )
    if kind == "share_of":
        return (
            ShareOfRequirement(**named, numerator=sides[0], denominator=sides[1]),
            ShareOfOperation(**ids, numerator=on[0], denominator=on[1]),
        )
    return (
        QuotientRequirement(**named, numerator=sides[0], denominator=sides[1]),
        QuotientOfOperation(**ids, numerator=on[0], denominator=on[1]),
    )


def _debt_against_gdp(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    *,
    kind: str,
    rolling: str,
) -> CompileResult:
    """Kenya's debt service set against GDP by a `kind` step named `two`, compiled.
    `below` reads the newest year of each dataset under `two`, `above` grows its
    result over the last five years."""
    debt = requirement(period_end_open=True)
    gdp = requirement(id="annual_gdp", measure="gross domestic product", period_end_open=True)
    retrievals = [_retrieve(), _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_GDP)]
    if rolling == "below":
        debt_req, debt_newest = _newest_year_pair()
        gdp_req, gdp_newest = _newest_year_pair(input_id="annual_gdp", reads="gdp")
        gdp_req = gdp_req.model_copy(update={"id": "gdp_newest"})
        gdp_newest = gdp_newest.model_copy(
            update={"id": "gdp_newest", "requirement_id": "gdp_newest"}
        )
        two_req, two = _two_sided(kind, "newest", "gdp_newest", reads=("newest", "gdp_newest"))
        requirements = [debt, gdp, debt_req, gdp_req, two_req]
        operations = [*retrievals, debt_newest, gdp_newest, two]
        terminal = ["two"]
    else:
        two_req, two = _two_sided(kind, "annual_debt_service", "annual_gdp", reads=("debt", "gdp"))
        # A relative growth of a share misreads a ratio.
        change = {"change": "absolute"} if kind == "share_of" else {}
        growth_req, growth = _growth_pair(input_id="two", reads="two", **change)
        requirements = [debt, gdp, two_req, growth_req]
        operations = [*retrievals, two, growth]
        terminal = ["change"]

    return build(
        requirements,
        operations,
        terminal=terminal,
        decisions=[decision()],
        discovered={
            # Two StatVars, so a sum of them counts no value twice.
            "annual_debt_service": source(
                identity={"shape": {"kind": "stat_var", "id": "DebtServicePaid"}}
            ),
            "annual_gdp": source(
                spec_id=SPEC_GDP,
                shape_member_digest=member_digest(["Gdp"]),
                identity={"shape": {"kind": "stat_var", "id": "Gdp"}},
            ),
        },
    )


@pytest.mark.parametrize(
    ("kind", "rolling"),
    [
        ("compare", "below"),
        ("sum_of", "below"),
        ("share_of", "below"),
        ("quotient_of", "below"),
        ("sum_of", "above"),
        ("share_of", "above"),
        ("quotient_of", "above"),
    ],
    ids=lambda value: value,
)
def test_a_rolling_chain_through_a_two_sided_step_compiles_to_the_recorded_arguments(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    kind: str,
    rolling: str,
) -> None:
    """The populations walk reads each two-sided step as the op-spec its tool sends, and
    a rolling plan's populations are hashed into its revision, so the arguments
    compiled for Kenya's debt service set against GDP stay as recorded. A comparison
    feeds no growth, so it is read `below` alone."""
    result = _debt_against_gdp(build, decision, requirement, source, kind=kind, rolling=rolling)

    assert result.ok, result.issues
    assert result.workflow is not None
    compiled = {
        step.id: {"tool": step.tool.name, "args": step.args} for step in result.workflow.steps
    }
    recorded = json.loads(_ROLLING_COMPILED.read_text())[f"{kind}-{rolling}"]
    assert json.dumps(compiled, sort_keys=True) == json.dumps(recorded, sort_keys=True)


# Arguments no op-spec takes: an overlay field the tool does not declare, and a unit
# pin that is no unit.
_BAD_ARGUMENTS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "newest": lambda arguments: {**arguments, "rolling": {**arguments["rolling"], "of": 1}},
    "two": lambda arguments: {**arguments, "numerator_unit": 5},
}


@pytest.mark.parametrize(
    "bad",
    [("two",), ("newest",), ("newest", "two")],
    ids=["plain", "rolling", "rolling-and-plain"],
)
def test_each_step_whose_arguments_form_no_op_spec_is_refused_as_bad_args_alone(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
    bad: tuple[str, ...],
) -> None:
    """Every step's arguments are checked before the populations walk, a rolling
    step's with a placeholder population, so each step that forms no op-spec is
    refused as `BAD_ARGS`, and the walk, which would read it, is left out and adds
    no rolling issue. `newest` is a rolling filter under the `share_of` `two`."""
    arguments = compiler_compile._Build._arguments

    def written(build: Any, operation: Operation) -> Any:
        built = arguments(build, operation)
        if built is None or operation.id not in bad:
            return built
        return _BAD_ARGUMENTS[operation.id](built[0]), built[1]

    monkeypatch.setattr(compiler_compile._Build, "_arguments", written)

    result = _debt_against_gdp(
        build, decision, requirement, source, kind="share_of", rolling="below"
    )

    assert {(issue.code, issue.operation_id) for issue in result.issues} == {
        (CompileIssueCode.BAD_ARGS, op_id) for op_id in bad
    }
    assert result.workflow is None


_LONG_REF = "country/" + "K" * 500


@pytest.mark.parametrize(
    ("sibling", "refused"),
    [
        (None, {"change"}),
        ("Ghana", {"change", "named"}),
        ("Kenya", {"change", "named"}),
    ],
    ids=["alone", "beside-a-filter-that-builds", "beside-a-filter-that-does-not-build"],
)
def test_a_population_the_tool_refuses_is_refused_as_bad_args_on_its_rolling_step(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    sibling: str | None,
    refused: set[str],
) -> None:
    """The populations walk writes entity refs no argument held before it, so each
    rolling step is checked again with its own population: a ref longer than
    analysis-mcp takes is refused on the step that carries it.

    A sibling filter names one country under its role and under none, one predicate
    stated twice, and is refused before the walk. It is on no chain through the
    rolling step, so the walk never reads it, whether or not it forms an op-spec:
    Ghana's ref does, and Kenya's, the long one, does not."""
    growth_req, change = _growth_pair()
    named = [Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")]
    requirements: list[EvidenceRequirement] = [
        requirement(entities=named, period_end_open=True),
        growth_req,
    ]
    operations: list[Operation] = [_retrieve(), change]
    terminal = ["change"]
    if sibling is not None:
        twice = (EntityIn(names=(sibling,), role="debtor"), EntityIn(names=(sibling,)))
        requirements.append(
            FilterRequirement(
                id="named",
                decision_ids=["measure"],
                input_id="annual_debt_service",
                predicates=twice,
            )
        )
        operations.append(
            FilterOperation(id="named", requirement_id="named", input="debt", predicates=twice)
        )
        terminal.append("named")

    result = build(
        requirements,
        operations,
        terminal=terminal,
        decisions=[decision()],
        discovered={
            "annual_debt_service": source(
                entities=(
                    ResolvedEntity(role="destination", ref=_LONG_REF, label="Kenya"),
                    ResolvedEntity(role="destination", ref="country/GHA", label="Ghana"),
                )
            )
        },
    )

    assert {(issue.code, issue.operation_id) for issue in result.issues} == {
        (CompileIssueCode.BAD_ARGS, op_id) for op_id in refused
    }
    assert result.workflow is None


def _written_badly(
    monkeypatch: pytest.MonkeyPatch, step_id: str, bad: Callable[[dict[str, Any]], Any]
) -> None:
    """Make the compiler write `bad(arguments)` for the step `step_id`."""
    arguments = compiler_compile._Build._arguments

    def written(build: Any, operation: Operation) -> Any:
        built = arguments(build, operation)
        if built is None or operation.id != step_id:
            return built
        return bad(built[0]), built[1]

    monkeypatch.setattr(compiler_compile._Build, "_arguments", written)


def test_a_compare_whose_on_pairs_no_columns_beside_a_rolling_growth_is_refused_alone(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A compare on no chain through the rolling growth is never read by the
    populations walk, so its `on`, which pairs two columns with one, is refused
    once, as `BAD_ARGS`, and the growth is still walked and checked."""
    _written_badly(monkeypatch, "two", lambda arguments: {**arguments, "on": {"a": "x", "b": "x"}})
    growth_req, change = _growth_pair()
    gdp = requirement(id="annual_gdp", measure="gross domestic product")
    two_req, two = _two_sided("compare", "annual_debt_service", "annual_gdp", reads=("debt", "gdp"))

    result = build(
        [requirement(period_end_open=True), gdp, growth_req, two_req],
        [
            _retrieve(),
            _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_GDP),
            change,
            two,
        ],
        terminal=["change", "two"],
        decisions=[decision()],
        discovered={
            "annual_debt_service": source(),
            "annual_gdp": source(spec_id=SPEC_GDP),
        },
    )

    assert {(issue.code, issue.operation_id) for issue in result.issues} == {
        (CompileIssueCode.BAD_ARGS, "two")
    }


def test_each_rolling_group_is_walked_alone(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Debt service and GDP each grow over the last five years, two groups with a
    newest period each. GDP's growth is written with an overlay field the tool does
    not take and refused, so its group is not walked. Debt's group is walked, and
    its population, which holds Kenya's over-long ref, is refused on its own step."""
    _written_badly(
        monkeypatch,
        "gdp_change",
        lambda arguments: {**arguments, "rolling": {**arguments["rolling"], "of": 1}},
    )
    debt_req, debt_change = _growth_pair()
    gdp_req, gdp_change = _growth_pair(input_id="annual_gdp", reads="gdp")
    gdp_req = gdp_req.model_copy(update={"id": "gdp_growth"})
    gdp_change = gdp_change.model_copy(update={"id": "gdp_change", "requirement_id": "gdp_growth"})

    result = build(
        [
            requirement(period_end_open=True),
            requirement(id="annual_gdp", measure="gross domestic product", period_end_open=True),
            debt_req,
            gdp_req,
        ],
        [
            _retrieve(),
            _retrieve(id="gdp", requirement_id="annual_gdp", spec_id=SPEC_GDP),
            debt_change,
            gdp_change,
        ],
        terminal=["change", "gdp_change"],
        decisions=[decision()],
        discovered={
            "annual_debt_service": source(
                entities=(ResolvedEntity(role="destination", ref=_LONG_REF, label="Kenya"),)
            ),
            "annual_gdp": source(spec_id=SPEC_GDP),
        },
    )

    assert {(issue.code, issue.operation_id) for issue in result.issues} == {
        (CompileIssueCode.BAD_ARGS, "change"),
        (CompileIssueCode.BAD_ARGS, "gdp_change"),
    }


def _kenya_against_ghana(
    *, rolling: str = "newest", compared: str = "gap"
) -> tuple[list[EvidenceRequirement], list[Operation]]:
    """A rolling filter `rolling` keeping Kenya's newest year of debt service, and a
    compare `compared` of its Ghana side against the retrieval's Kenya side, which
    keeps no series of the retrieval, as requirements and operations."""
    newest_req, newest = _newest_year_pair(extra=(EntityIn(names=("Kenya",)),))
    newest_req = newest_req.model_copy(update={"id": rolling})
    newest = newest.model_copy(update={"id": rolling, "requirement_id": rolling})
    gap_req = ComparisonRequirement(
        id=compared,
        decision_ids=["measure"],
        minuend=RequirementSide(input_id="annual_debt_service", entity="Kenya"),
        subtrahend=RequirementSide(input_id=rolling, entity="Ghana"),
    )
    gap = CompareOperation(
        id=compared,
        requirement_id=compared,
        left=Side(input=rolling, entity="Ghana"),
        right=Side(input="debt", entity="Kenya"),
    )
    return [newest_req, gap_req], [newest, gap]


def _kenya_and_ghana(requirement: RequirementFactory) -> EvidenceRequirement:
    return requirement(
        entities=[Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")],
        period_end_open=True,
    )


def test_a_refused_step_on_one_chain_leaves_the_faults_of_the_group_s_other_chains_reported(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rolling filter `newest` is read by two terminals: a filter `chosen`, written
    with an argument the tool does not take and refused, and a compare `gap`, whose
    chain keeps no series of the retrieval. `chosen`'s tree is walked first, and the
    walk passes over it alone, so `gap`'s empty population is reported in the same
    round."""
    _written_badly(monkeypatch, "chosen", lambda arguments: {**arguments, "bogus": 1})
    gap_reqs, gap_ops = _kenya_against_ghana()
    kenya = (EntityIn(names=("Kenya",)),)
    chosen_req = FilterRequirement(
        id="chosen", decision_ids=["measure"], input_id="newest", predicates=kenya
    )
    chosen = FilterOperation(id="chosen", requirement_id="chosen", input="newest", predicates=kenya)

    result = build(
        [_kenya_and_ghana(requirement), gap_reqs[0], chosen_req, gap_reqs[1]],
        [_retrieve(), gap_ops[0], chosen, gap_ops[1]],
        terminal=["chosen", "gap"],
        decisions=[decision()],
        discovered={"annual_debt_service": wide_source()},
    )

    assert {(issue.code, issue.operation_id) for issue in result.issues} == {
        (CompileIssueCode.BAD_ARGS, "chosen"),
        (CompileIssueCode.ROLLING_POPULATION_UNUSABLE, "debt"),
    }


def test_a_retrieval_two_groups_find_empty_is_reported_once(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    wide_source: SourceFactory,
) -> None:
    """Two rolling filters each stand on their own newest period, and each one's
    chain keeps no series of the one retrieval, which is reported once."""
    first_reqs, first_ops = _kenya_against_ghana()
    second_reqs, second_ops = _kenya_against_ghana(rolling="newest_too", compared="gap_too")

    result = build(
        [_kenya_and_ghana(requirement), *first_reqs, *second_reqs],
        [_retrieve(), *first_ops, *second_ops],
        terminal=["gap", "gap_too"],
        decisions=[decision()],
        discovered={"annual_debt_service": wide_source()},
    )

    assert [(issue.code, issue.operation_id) for issue in result.issues] == [
        (CompileIssueCode.ROLLING_POPULATION_UNUSABLE, "debt")
    ]


def test_a_rolling_step_refused_before_the_walk_is_checked_with_the_population_it_states(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A growth naming one entity column twice is refused by the tool's identity
    step, which the walk does not take, so the walk states its population, and the
    growth is checked with it as the tool reads it: Kenya's over-long ref is refused,
    and the identity step, which reads only an op-spec the model accepts, is not
    reached."""
    _written_badly(
        monkeypatch,
        "change",
        lambda arguments: {**arguments, "entity_by": ["destination", "destination"]},
    )
    growth_req, change = _growth_pair()

    result = build(
        [requirement(period_end_open=True), growth_req],
        [_retrieve(), change],
        terminal=["change"],
        decisions=[decision()],
        discovered={
            "annual_debt_service": source(
                entities=(ResolvedEntity(role="destination", ref=_LONG_REF, label="Kenya"),)
            )
        },
    )

    assert {(issue.code, issue.operation_id) for issue in result.issues} == {
        (CompileIssueCode.BAD_ARGS, "change")
    }
    assert all(
        "rolling/population/" in issue.reason and "entity_by" not in issue.reason
        for issue in result.issues
    )


def test_a_step_the_walk_cannot_build_after_its_check_is_reported_on_the_group_s_first_step(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The growth `change` reads the rolling filter `newest`, so the two stand on one
    period. A growth the walk cannot build after the argument check built it is the
    compiler's own fault, reported on the group's first rolling step."""
    built = compiler_rolling._op_spec

    def unbuilt(tool: str, parameters: Any, **kwargs: Any) -> dict[str, Any]:
        if tool == "growth":
            raise PairingInvalidError("on names a column twice")
        return built(tool, parameters, **kwargs)

    monkeypatch.setattr(compiler_rolling, "_op_spec", unbuilt)
    since = (PeriodThreshold(op="gte", year=2019, rolling=RelativePeriod(offset=-5)),)
    newest_req = FilterRequirement(
        id="newest", decision_ids=["measure"], input_id="annual_debt_service", predicates=since
    )
    newest = FilterOperation(id="newest", requirement_id="newest", input="debt", predicates=since)
    growth_req, change = _growth_pair(input_id="newest", reads="newest")

    result = build(
        [requirement(period_end_open=True), newest_req, growth_req],
        [_retrieve(), newest, change],
        terminal=["change"],
        decisions=[decision()],
    )

    assert [(issue.code, issue.operation_id) for issue in result.issues] == [
        (CompileIssueCode.ROLLING_STEPS_REFUSED, "newest")
    ]


@pytest.mark.parametrize("tool", ["compare", "sum_of"])
def test_an_on_refused_beside_another_field_is_no_pairing_fault(tool: str) -> None:
    """`on` is the pairing's fault only when it is all the op-spec refuses."""
    slots = ("frame_ref", "right_frame_ref")

    with pytest.raises(compiler_rolling.OpSpecUnbuiltError):
        compiler_rolling._op_spec(
            tool,
            {**dict.fromkeys(slots), "on": ["recipient", 1], "left_entity": 5},
            frame_slots=slots,
        )


def test_the_chains_walked_beside_a_refused_one_check_the_group_s_other_steps(
    build: Compile,
    decision: DecisionFactory,
    requirement: RequirementFactory,
    source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two growths read the rolling filter `newest`, so the three stand on one period.
    `change` is written with an overlay field the tool does not take and refused, and
    the walk passes over its chain. The chain through `change2` is still walked, and
    the population it states is part of the group's: it holds Kenya's over-long ref,
    so `newest` and `change2` are refused for it too."""
    _written_badly(
        monkeypatch,
        "change",
        lambda arguments: {**arguments, "rolling": {**arguments["rolling"], "of": 1}},
    )
    since = (PeriodThreshold(op="gte", year=2019, rolling=RelativePeriod(offset=-5)),)
    newest_req = FilterRequirement(
        id="newest", decision_ids=["measure"], input_id="annual_debt_service", predicates=since
    )
    newest = FilterOperation(id="newest", requirement_id="newest", input="debt", predicates=since)
    growth_req, change = _growth_pair(input_id="newest", reads="newest")
    growth2_req = growth_req.model_copy(update={"id": "growth_of_debt2"})
    change2 = change.model_copy(update={"id": "change2", "requirement_id": "growth_of_debt2"})

    result = build(
        [requirement(period_end_open=True), newest_req, growth_req, growth2_req],
        [_retrieve(), newest, change, change2],
        terminal=["change", "change2"],
        decisions=[decision()],
        discovered={
            "annual_debt_service": source(
                entities=(ResolvedEntity(role="destination", ref=_LONG_REF, label="Kenya"),)
            )
        },
    )

    assert sorted((issue.code, issue.operation_id) for issue in result.issues) == [
        (CompileIssueCode.BAD_ARGS, "change"),
        (CompileIssueCode.BAD_ARGS, "change2"),
        (CompileIssueCode.BAD_ARGS, "newest"),
    ]
    population_faults = {
        issue.operation_id for issue in result.issues if "rolling/population/" in issue.reason
    }
    assert population_faults == {"change2", "newest"}
    assert result.workflow is None
