"""Tests for rolling periods in `harness.pipeline.execution.run`: ordering, the year a
group stands on, and its refusals.

Every case runs an approved plan holding a rolling growth and a rolling filter
over one retrieval against a scripted surface carrying the real servers'
schemas, so the arguments the run writes are checked against the tools as
served. The surface has no answer for `resolve_anchor`, so a run that calls it does
not pass. `test_wide_frame.py` runs a rolling step on the real analysis-mcp server.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from common.apis.derive import DATASET_MOVED
from harness.graph.answer import answer_notes
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.rolling import RollingBound
from harness.pipeline.execution.classify import (
    Disposition,
    ExecutorCode,
    classify_refusal,
)
from harness.pipeline.execution.entry import execute_approved_plan
from harness.pipeline.execution.outcomes import (
    Accepted,
    RefusalKind,
    Refused,
)
from harness.pipeline.execution.records import dependency_waves
from harness.pipeline.execution.run import _first_year_kept
from harness.pipeline.execution.statistics import RESULT_RECEIVED
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSchema
from harness.plan.model.decisions import Decision, PlanStatus
from harness.plan.model.plan import Plan, split_of
from harness.plan.model.requirements import (
    AskAnswer,
    DatasetRequirement,
    Entity,
    FirstYear,
    JoinRequirement,
)
from harness.plan.terms.operations import (
    AggregateOperation,
    FilterOperation,
    JoinOperation,
    RetrieveOperation,
    Translation,
)
from harness.plan.terms.records import (
    GroupBy,
    Period,
    PeriodThreshold,
    Reduction,
    RelativePeriod,
)
from harness.plan.terms.workflow import (
    EvidenceBinding,
    SelectedSource,
    ToolId,
    Workflow,
    WorkflowStep,
)

from ...support.plan.requirement_builders import aggregate_of, filter_of
from .conftest import (
    SPEC_KENYA,
    SPEC_POPULATION,
    ScriptedSurface,
    analysis_answers,
    counted_from,
    ok,
    refusal,
)

PlanFactory = Callable[..., Plan]
ManifestFactory = Callable[..., dict[str, Any]]


def _surface(
    plan: Plan,
    real_schemas: list[ToolSchema],
    manifest: dict[str, Any],
    *,
    newest: str = "2024",
    **overrides: Any,
) -> ScriptedSurface:
    """A surface answering every tool of `plan`, its relative years counted from `newest`."""
    responses: dict[str, Any] = {
        "get_data": [ok(manifest)],
        **analysis_answers(plan, newest=newest),
    }
    delays = overrides.pop("delays", None)
    return ScriptedSurface(schemas=real_schemas, responses=responses | overrides, delays=delays)


def _latest(offset: int) -> dict[str, Any]:
    return {"anchor": "latest", "offset": offset}


async def _no_wait(seconds: float) -> None:
    del seconds


async def _run(plan: Plan, surface: ScriptedSurface, **kwargs: Any) -> Any:
    _, outcome = await execute_approved_plan(plan, surface=surface, sleep=_no_wait, **kwargs)
    return outcome


def _calls(surface: ScriptedSurface, tool: str) -> list[dict[str, Any]]:
    return [arguments for name, arguments in surface.calls if name == tool]


# --- Ordering ------------------------------------------------------------------------


def _step(step_id: str, tool: str, *, reads: str | None = None, **args: Any) -> WorkflowStep:
    return WorkflowStep(
        id=step_id,
        operation_id=step_id,
        tool=ToolId(server="data-mcp" if tool == "get_data" else "analysis-mcp", name=tool),
        args=args,
        bindings=(
            {} if reads is None else {"frame_ref": {"from_step": reads, "output": "frame_ref"}}
        ),
        input_schema_hash="0" * 64,
    )


@pytest.mark.parametrize(
    ("rolling", "waves"),
    [
        (
            None,
            [("first",), ("total", "change"), ("second",), ("summed",), ("level",), ("both",)],
        ),
        (
            {"population": []},
            [("first",), ("total",), ("second",), ("summed",), ("both",)],
        ),
    ],
    ids=["fixed", "rolling"],
)
def test_a_join_of_rolling_steps_is_one_call_and_a_fixed_step_runs_after_its_bindings(
    rolling: dict[str, Any] | None, waves: list[tuple[str, ...]]
) -> None:
    # `both` reads `change` and `level`, so the three are one calculation, which waits for
    # `summed`. No other step reads the two, so neither is called by itself.
    args = {} if rolling is None else {"rolling": rolling}
    both = WorkflowStep.model_validate(
        _step("both", "join", reads="change").model_dump()
        | {
            "bindings": {
                "frame_ref": {"from_step": "change", "output": "frame_ref"},
                "right_frame_ref": {"from_step": "level", "output": "frame_ref"},
            }
        }
    )
    workflow = Workflow(
        steps=(
            _step("first", "get_data"),
            _step("total", "aggregate", reads="first"),
            _step("second", "get_data", reads="total"),
            _step("change", "growth", reads="first", **args),
            _step("summed", "aggregate", reads="second"),
            _step("level", "filter", reads="summed", **args),
            both,
        ),
        sources=(),
        evidence_bindings=(
            EvidenceBinding(requirement_id="one", step_id="first", spec_id=SPEC_KENYA),
            EvidenceBinding(requirement_id="two", step_id="second", spec_id=SPEC_POPULATION),
        ),
        terminal_steps=("both",),
    )

    assert [tuple(step.id for step in wave) for wave in dependency_waves(workflow)] == waves


async def test_rolling_steps_are_sent_relative_years_and_their_answers_name_the_newest(
    rolling_plan: PlanFactory,
    manifest: Callable[..., dict[str, Any]],
    manifest_for: Callable[..., dict[str, Any]],
    population_source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> None:
    """Planned against 2024 and counted from 2025, a later year, which runs."""
    plan = rolling_plan(second_retrieval=True)
    surface = _surface(
        plan,
        real_schemas,
        manifest(),
        newest="2025",
        get_data=[ok(manifest()), ok(manifest_for(population_source()))],
        delays={"growth": 0.01, "filter": 0.01},
    )

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Accepted), outcome
    assert sorted(name for name, _ in surface.calls) == [
        "aggregate",
        "filter",
        "get_data",
        "get_data",
        "growth",
    ]
    (growth,) = _calls(surface, "growth")
    (kept,) = _calls(surface, "filter")
    assert (growth["window_start"], growth["window_end"]) == (_latest(-5), _latest(0))
    assert kept["predicates"] == [
        {
            "kind": "ordered_threshold",
            "column": "time_period",
            "op": "eq",
            "value": _latest(0),
        }
    ]
    for sent in (growth, kept):
        assert not {"rolling", "anchor_key"} & set(sent)
    # The growth and the filter each stand on the debt retrieval alone, so the outcome
    # names their year once, and not the population retrieval neither reads.
    (anchor,) = outcome.anchors
    assert (anchor.period, anchor.steps, anchor.roots) == ("2025", ("change", "newest"), ("debt",))
    assert [entry["spec_id"] for entry in anchor.populations if isinstance(entry, dict)] == [
        SPEC_KENYA
    ]
    # The wave's two rolling steps were in flight together.
    assert surface.max_concurrency >= 2


async def test_a_newest_period_before_the_plans_stops_the_run_and_no_figure_of_it_stands(
    rolling_plan: PlanFactory, manifest: ManifestFactory, real_schemas: list[ToolSchema]
) -> None:
    # Planned against 2024; fewer than half the series now hold 2024, so the
    # newest year is 2023 and the years the user approved are not the ones read.
    plan = rolling_plan()
    surface = _surface(plan, real_schemas, manifest(), newest="2023")

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Refused), outcome
    assert outcome.refusal is RefusalKind.ROLLING_ANCHOR_BEHIND_PLAN
    # Every step of the group stands on the period, so each has the stop.
    assert outcome.step_id == "change"
    assert [(stop.step_id, stop.payload) for stop in outcome.also_stopped] == [
        ("newest", outcome.payload)
    ]
    assert outcome.payload is not None
    assert outcome.payload.code == ExecutorCode.ROLLING_ANCHOR_BEHIND_PLAN
    assert classify_refusal(outcome.payload) is Disposition.STOP
    assert outcome.payload.fix == {
        "remedy": outcome.payload.fix["remedy"],
        "anchor": "2023",
        "planned_anchor": "2024",
    }
    for named in ("2023", "2024"):
        assert named in outcome.payload.message
    assert [record.step_id for record in outcome.completed] == ["debt"]
    assert outcome.answers == {}
    assert [anchor.period for anchor in outcome.anchors] == ["2023"]


async def test_a_fixed_plan_resolves_no_period_and_its_records_are_unchanged(
    rolling_plan: PlanFactory, manifest: ManifestFactory, real_schemas: list[ToolSchema]
) -> None:
    plan = rolling_plan(rolling=False)
    surface = _surface(plan, real_schemas, manifest())

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Accepted), outcome
    assert [name for name, _ in surface.calls] == ["get_data", "growth", "filter"]
    (growth,) = _calls(surface, "growth")
    assert (growth["window_start"], growth["window_end"]) == ("2019", "2024")
    assert "anchor_key" not in growth
    assert outcome.anchors == ()
    for record in outcome.steps:
        assert set(record.model_dump()) == {
            "step_id",
            "tool",
            "attempts",
            "frame_ref",
            "manifest_ref",
            "digest",
            "row_count",
            "role_keys",
            "stat_var_count",
            "dropped_key_count",
            "right_dropped_key_count",
            "ranked_before_limit",
        }


async def test_a_retried_rolling_step_is_sent_the_same_relative_years(
    rolling_plan: PlanFactory, manifest: ManifestFactory, real_schemas: list[ToolSchema]
) -> None:
    plan = rolling_plan()
    answers = analysis_answers(plan)
    surface = _surface(
        plan,
        real_schemas,
        manifest(),
        growth=[refusal("service_unavailable", "retry_after_delay"), *answers["growth"]],
    )

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Accepted), outcome
    first, second = _calls(surface, "growth")
    assert first == second
    assert first["window_end"] == _latest(0)


_AT_LEAST = {"kind": "ordered_threshold", "column": "time_period", "op": "gte"}
_LAST_FIVE = (PeriodThreshold(op="gte", year=2020, rolling=RelativePeriod(offset=-4)),)


@pytest.fixture(params=[("joined",)])
def joined_filters(
    request: pytest.FixtureRequest,
    plan_of: PlanFactory,
    population_source: Callable[..., SelectedSource],
    requirement: Callable[..., DatasetRequirement],
) -> Plan:
    """The last five years of the debt service, joined to those of the population. The
    parameter names the terminal steps."""
    return plan_of(
        [
            requirement(period_end_open=True),
            DatasetRequirement(
                id="population",
                decision_ids=["measure"],
                measure="total population",
                entities=[Entity(name="Kenya")],
                period=Period(start=2015, end=2024),
                period_end_open=True,
            ),
            filter_of("recent_debt", "annual_debt_service", predicates=_LAST_FIVE),
            filter_of("recent_people", "population", predicates=_LAST_FIVE),
            JoinRequirement(
                id="both",
                decision_ids=("measure",),
                left_id="recent_debt",
                right_id="recent_people",
            ),
        ],
        [
            RetrieveOperation(id="debt", requirement_id="annual_debt_service", spec_id=SPEC_KENYA),
            RetrieveOperation(id="pop", requirement_id="population", spec_id=SPEC_POPULATION),
            FilterOperation(
                id="paid", requirement_id="recent_debt", input="debt", predicates=_LAST_FIVE
            ),
            FilterOperation(
                id="people", requirement_id="recent_people", input="pop", predicates=_LAST_FIVE
            ),
            JoinOperation(id="joined", requirement_id="both", left="paid", right="people"),
        ],
        terminal=list(request.param),
        first_years={"annual_debt_service": 2015, "population": 2015},
        sources={"population": population_source()},
    )


def _joined_surface(
    plan: Plan,
    real_schemas: list[ToolSchema],
    manifests: list[dict[str, Any]],
    *,
    paid: ToolCallResult | None = None,
    calculate: list[ToolCallResult],
) -> ScriptedSurface:
    return _surface(
        plan,
        real_schemas,
        manifests[0],
        get_data=[ok(manifest) for manifest in manifests],
        calculate=calculate,
        **({} if paid is None else {"filter": [paid]}),
    )


@pytest.mark.parametrize(
    ("joined_filters", "own"),
    [(("joined",), []), (("joined", "paid"), ["paid"])],
    ids=["the-join-alone", "a-side-is-an-answer-too"],
    indirect=["joined_filters"],
)
async def test_a_join_of_rolling_steps_is_one_calculation_with_its_own_latest_year(
    joined_filters: Plan,
    own: list[str],
    manifest: ManifestFactory,
    manifest_for: Callable[..., dict[str, Any]],
    population_source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> None:
    """The join counts from 2024 and the debt service alone from 2026. The debt service is
    called by itself only where it is an answer, and the notes then tell the years apart."""
    plan = joined_filters
    answers = analysis_answers(plan)
    paid = ok({**(answers["filter"][0].structured_content or {}), "role_keys": ["recipient"]})
    surface = _joined_surface(
        plan,
        real_schemas,
        [manifest(), manifest_for(population_source())],
        paid=counted_from(paid, "2026"),
        calculate=[counted_from(answers["join"][0], "2024")],
    )
    started: list[str] = []
    ended: list[str] = []

    outcome = await _run(
        plan,
        surface,
        on_progress=lambda step, report: started.append(step) if not report.progress else None,
        on_step_ended=lambda ending: ended.append(ending.step_id),
    )

    assert isinstance(outcome, Accepted), outcome
    (asked,) = _calls(surface, "calculate")
    assert [(call["tool"], call["arguments"].get("predicates")) for call in asked["calls"]] == [
        *[("filter", [{**_AT_LEAST, "value": _latest(-4)}])] * 2,
        ("join", None),
    ]
    join = asked["calls"][-1]["arguments"]
    assert (join["frame_ref"], join["right_frame_ref"]) == ({"call": 0}, {"call": 1})
    assert len(_calls(surface, "filter")) == len(own)
    assert _calls(surface, "join") == []
    years = {step: anchor.period for anchor in outcome.anchors for step in anchor.steps}
    assert years == {"joined": "2024", **dict.fromkeys(own, "2026")}
    for heard in (started, ended):
        assert sorted(heard) == ["debt", "joined", "paid", "people", "pop"]
    notes = [note for note in answer_notes(None, outcome, plan=plan) if "2026" in note]
    assert len(notes) == len(own)
    assert all("2024" in note for note in notes)


@pytest.mark.parametrize("joined_filters", [("joined", "paid")], indirect=True)
async def test_a_step_states_that_the_data_of_a_step_it_reads_changed(
    joined_filters: Plan,
    manifest: ManifestFactory,
    manifest_for: Callable[..., dict[str, Any]],
    population_source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> None:
    """The join reads the retrievals itself, so its answer states what changed for it, and a
    caution on the filter's own rows stays with the filter."""
    answers = analysis_answers(joined_filters)
    moved = {"code": DATASET_MOVED, "severity": "warn", "message": "The data changed."}
    other = {"code": "unit_per_series", "severity": "warn", "message": "Units differ."}
    filtered = answers["filter"][0].structured_content or {}
    paid = ok({**filtered, "role_keys": ["recipient"], "warnings": [moved, other]})
    joined = ok({**(answers["join"][0].structured_content or {}), "warnings": [moved]})
    surface = _joined_surface(
        joined_filters,
        real_schemas,
        [manifest(), manifest_for(population_source())],
        paid=counted_from(paid, "2024"),
        calculate=[counted_from(joined, "2024")],
    )

    outcome = await _run(joined_filters, surface)

    assert isinstance(outcome, Accepted), outcome
    stated = {step.step_id: [w.code for w in step.warnings] for step in outcome.steps}
    assert stated == {
        "debt": [],
        "pop": [],
        "paid": [DATASET_MOVED, "unit_per_series"],
        "joined": [DATASET_MOVED],
    }


@pytest.mark.parametrize(
    "answer",
    [
        ok({"rows": 0}),
        refusal("comparison_periods_disjoint", "correct_and_retry"),
    ],
    ids=["no-rows", "refused"],
)
async def test_a_join_whose_sides_share_no_year_names_the_newest_of_each(
    joined_filters: Plan,
    manifest: ManifestFactory,
    manifest_for: Callable[..., dict[str, Any]],
    population_source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
    answer: ToolCallResult,
) -> None:
    (people,) = analysis_answers(joined_filters)["filter"]
    paid = ok({**(people.structured_content or {}), "role_keys": ["recipient"]})
    surface = _joined_surface(
        joined_filters,
        real_schemas,
        [manifest(), manifest_for(population_source())],
        calculate=[answer, counted_from(paid, "2025"), counted_from(people, "2024")],
    )

    outcome = await _run(joined_filters, surface)

    assert isinstance(outcome, Refused), outcome
    assert outcome.step_id == "joined"
    assert outcome.payload is not None
    assert outcome.payload.code == ExecutorCode.ROLLING_PAIR_UNMATCHED
    years = [side["latest_year"] for side in outcome.payload.fix["years"]]
    assert years == ["2025", "2024"]


async def test_a_rolling_step_over_a_rolling_step_counts_one_year_with_it(
    plan_of: PlanFactory,
    manifest: ManifestFactory,
    real_schemas: list[ToolSchema],
    requirement: Callable[..., DatasetRequirement],
) -> None:
    """The second filter reads the years up to the one before the latest. Alone it would count
    from the latest of those, so the two are one calculation."""
    before = (PeriodThreshold(op="lte", year=2023, rolling=RelativePeriod(offset=-1)),)
    last_two = (PeriodThreshold(op="gte", year=2022, rolling=RelativePeriod(offset=-2)),)
    plan = plan_of(
        [
            requirement(period_end_open=True),
            filter_of("earlier_years", "annual_debt_service", predicates=before),
            filter_of("last_two", "earlier_years", predicates=last_two),
        ],
        [
            RetrieveOperation(id="debt", requirement_id="annual_debt_service", spec_id=SPEC_KENYA),
            FilterOperation(
                id="earlier", requirement_id="earlier_years", input="debt", predicates=before
            ),
            FilterOperation(
                id="two", requirement_id="last_two", input="earlier", predicates=last_two
            ),
        ],
        terminal=["two"],
        first_years={"annual_debt_service": 2015},
    )
    (answered,) = analysis_answers(plan)["filter"]
    surface = _surface(plan, real_schemas, manifest(), calculate=[answered])

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Accepted), outcome
    (asked,) = _calls(surface, "calculate")
    sent = [call["arguments"]["predicates"][0]["value"] for call in asked["calls"]]
    assert sent == [_latest(-1), _latest(-2)]
    assert _calls(surface, "filter") == []
    assert [anchor.period for anchor in outcome.anchors] == ["2024"]


async def test_a_rolling_step_that_stops_leaves_the_others_on_their_own_year(
    rolling_plan: PlanFactory, manifest: ManifestFactory, real_schemas: list[ToolSchema]
) -> None:
    plan = rolling_plan()
    refused = refusal("operation_uncovered", "do_not_retry")
    surface = _surface(plan, real_schemas, manifest(), growth=[refused])

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Refused) and outcome.payload is not None
    assert (outcome.payload.code, outcome.step_id) == ("operation_uncovered", "change")
    assert list(outcome.answers) == ["newest"]
    assert [anchor.steps for anchor in outcome.anchors] == [("newest",)]


async def test_a_rolled_start_before_the_datasets_first_year_leaves_no_figure(
    rolling_plan: PlanFactory, manifest: ManifestFactory, real_schemas: list[ToolSchema]
) -> None:
    # Search states the dataset from 2010, and the retrieved series start in
    # 2015. A newest year of 2018 puts the five-year growth's start in 2013;
    # the filter keeps 2018, which is held.
    plan = rolling_plan(newest=2018, start=2010)
    surface = _surface(plan, real_schemas, manifest(), newest="2018")

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Refused), outcome
    assert outcome.refusal is RefusalKind.ROLLING_WINDOW_OUTSIDE_DATASET
    assert outcome.step_id == "change"
    assert outcome.requirement_id == "annual_debt_service"
    assert outcome.payload is not None
    assert outcome.payload.code == ExecutorCode.ROLLING_WINDOW_OUTSIDE_DATASET
    assert classify_refusal(outcome.payload) is Disposition.STOP
    assert outcome.payload.fix == {
        "remedy": outcome.payload.fix["remedy"],
        "spec_id": SPEC_KENYA,
        "first_year": 2015,
        "window_start": 2013,
        "anchor": "2018",
    }
    for named in ("external debt service paid", "2015", "2013"):
        assert named in outcome.payload.message
    # The wave's other rolling step stands.
    assert [record.step_id for record in outcome.completed] == ["debt", "newest"]
    assert [anchor.period for anchor in outcome.anchors] == ["2018"]


@pytest.mark.parametrize(
    ("own", "join", "stops", "answers"),
    [
        # The filter answers from 2024, and the join counts its own copy of it from 2018,
        # which starts before the data.
        ("2024", "2018", [("paid", "rolling_window_outside_dataset")], ["total"]),
        (None, "2024", [("paid", "operation_uncovered")], ["joined"]),
        (
            None,
            "2018",
            [("paid", "operation_uncovered"), ("paid", "rolling_window_outside_dataset")],
            [],
        ),
    ],
    ids=["the-join-stops", "the-filter-stops", "both-stop"],
)
async def test_a_stop_ends_what_reads_the_call_it_stopped_and_not_the_step_it_names(
    plan_of: PlanFactory,
    requirement: Callable[..., DatasetRequirement],
    population_source: Callable[..., SelectedSource],
    manifest: ManifestFactory,
    manifest_for: Callable[..., dict[str, Any]],
    real_schemas: list[ToolSchema],
    own: str | None,
    join: str,
    stops: list[tuple[str, str]],
    answers: list[str],
) -> None:
    """`joined` computes `paid` inside its own call, and `total` reads the frame of
    `paid`'s separate call."""
    period = Period(start=2010, end=2018)
    kept = (PeriodThreshold(op="gte", year=2014, rolling=RelativePeriod(offset=-4)),)
    debt = requirement(period_end_open=True).model_copy(update={"period": period})
    plan = plan_of(
        [
            debt,
            DatasetRequirement(
                id="population",
                decision_ids=["measure"],
                measure="total population",
                entities=[Entity(name="Kenya")],
                period=period,
                period_end_open=True,
            ),
            filter_of("recent_debt", debt.id, predicates=kept),
            filter_of("recent_people", "population", predicates=kept),
            JoinRequirement(
                id="both",
                decision_ids=("measure",),
                left_id="recent_debt",
                right_id="recent_people",
            ),
            aggregate_of("debt_total", "recent_debt", GroupBy.PERIOD),
        ],
        [
            RetrieveOperation(id="debt", requirement_id=debt.id, spec_id=SPEC_KENYA),
            RetrieveOperation(id="pop", requirement_id="population", spec_id=SPEC_POPULATION),
            FilterOperation(id="paid", requirement_id="recent_debt", input="debt", predicates=kept),
            FilterOperation(
                id="people", requirement_id="recent_people", input="pop", predicates=kept
            ),
            JoinOperation(id="joined", requirement_id="both", left="paid", right="people"),
            AggregateOperation(
                id="total",
                requirement_id="debt_total",
                input="paid",
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
            ),
        ],
        terminal=["joined", "total"],
        first_years={debt.id: 2010, "population": 2010},
        sources={
            "population": population_source(coverage_window=Period(start=2010, end=2024)),
        },
    )
    scripted = analysis_answers(plan)
    paid = ok({**(scripted["filter"][0].structured_content or {}), "role_keys": ["recipient"]})
    surface = _surface(
        plan,
        real_schemas,
        manifest(),
        get_data=[ok(manifest()), ok(manifest_for(population_source()))],
        filter=[
            refusal("operation_uncovered", "do_not_retry")
            if own is None
            else counted_from(paid, own)
        ],
        calculate=[counted_from(scripted["join"][0], join)],
    )

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Refused), outcome
    assert [
        (stop.step_id, stop.payload and stop.payload.code)
        for stop in (outcome, *outcome.also_stopped)
    ] == stops
    assert list(outcome.answers) == answers


async def test_a_rolled_start_on_the_datasets_first_year_runs(
    rolling_plan: PlanFactory, manifest: ManifestFactory, real_schemas: list[ToolSchema]
) -> None:
    plan = rolling_plan(newest=2020)
    surface = _surface(plan, real_schemas, manifest(), newest="2020")

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Accepted), outcome
    (growth,) = _calls(surface, "growth")
    assert growth["window_start"] == _latest(-5)


@pytest.fixture
def plan_of(
    decision: Callable[..., Decision],
    source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> PlanFactory:
    """Return a factory for an approved plan over the requirements and operations it is given.

    Each dataset requirement is discovered as its entry of `sources`, or the Kenya `source`;
    `first_years` states the first year on record of the datasets it names.
    """

    def _plan(
        requirements: list[Any],
        operations: list[Any],
        *,
        terminal: list[str],
        first_years: dict[str, int],
        decisions: tuple[Decision, ...] = (),
        asks: tuple[str, ...] = (),
        answered: tuple[AskAnswer, ...] = (),
        across_years: tuple[int, ...] = (),
        sources: dict[str, SelectedSource] | None = None,
    ) -> Plan:
        draft = Plan(
            question="How has Kenya's debt service changed?",
            decisions=[decision(), *decisions],
            evidence_requirements=requirements,
            asks=list(asks),
            answered=list(answered),
            asks_across_years=list(across_years),
            first_years=[FirstYear(requirement_id=r, year=y) for r, y in first_years.items()],
            status=PlanStatus.DRAFT,
        )
        # The plan runs as admission records it, with each whole-history read split off.
        split = split_of(draft)
        draft = Plan.model_validate(
            {
                **draft.model_dump(),
                "evidence_requirements": split.requirements,
                "rolling_copies": split.copies,
            }
        )
        translation = Translation(operations=operations, terminal=terminal)
        compiled = compile_plan(
            plan=draft,
            translation=translation,
            schemas={schema.name: schema for schema in real_schemas},
            discovered={
                r.id: (sources or {}).get(r.id) or source()
                for r in split.requirements
                if isinstance(r, DatasetRequirement)
            },
        )
        assert compiled.workflow is not None, compiled.issues
        return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
            at=datetime.now(UTC)
        )

    return _plan


def _series(manifest: dict[str, Any], *, first: str, latest: dict[str, str]) -> dict[str, Any]:
    """`manifest` holding one series of Kenya's from `first` and one per entity of `latest`, each ending in its year."""
    template = manifest["statistics"][0]
    manifest["statistics"][:] = [
        {
            **template,
            "entities": [{"role": "recipient", "ref": ref}],
            "first": {"value": 1.0, "period": first},
            "latest": {"value": 1.0, "period": year},
            "observations": int(year) - int(first) + 1,
        }
        for ref, year in latest.items()
    ]
    return manifest


async def test_a_lagging_anchor_leaves_a_rolling_filter_five_years_of_a_dataset_read_from_its_first_year(
    plan_of: PlanFactory,
    manifest: ManifestFactory,
    real_schemas: list[ToolSchema],
    requirement: Callable[..., DatasetRequirement],
) -> None:
    """Two of three series end in 2023, so the anchor is 2023, the year the filter
    is planned from, and the dataset's stated 2020-2024 would leave the filter 2020
    on. It reads the dataset from 1990 instead, through its own retrieval, so it
    keeps 2019-2023, and the total beside it keeps the stated years and reports the
    two series short of 2024."""
    since = (PeriodThreshold(op="gte", year=2019, rolling=RelativePeriod(offset=-4)),)
    total = aggregate_of("total", "annual_debt_service", GroupBy.ENTITY)
    plan = plan_of(
        [
            requirement(period=Period(start=2020, end=2024), period_end_open=True),
            total,
            filter_of("recent_years", "annual_debt_service", predicates=since),
        ],
        [
            RetrieveOperation(id="debt", requirement_id="annual_debt_service", spec_id=SPEC_KENYA),
            RetrieveOperation(
                id="debt_history",
                requirement_id="annual_debt_service_history",
                spec_id=SPEC_KENYA,
            ),
            AggregateOperation(
                id="sum",
                requirement_id="total",
                input="debt",
                reduction=Reduction.SUM,
                group_by=(GroupBy.ENTITY,),
            ),
            FilterOperation(
                id="recent", requirement_id="recent_years", input="debt_history", predicates=since
            ),
        ],
        terminal=["sum", "recent"],
        first_years={"annual_debt_service": 1990},
        asks=("the total debt service", "debt service over the last five years"),
        answered=(
            AskAnswer(ask=0, outputs=("total",)),
            AskAnswer(ask=1, outputs=("recent_years",)),
        ),
        across_years=(0,),
    )
    assert [(c.copy_id, c.origin_id) for c in plan.rolling_copies] == [
        ("annual_debt_service_history", "annual_debt_service")
    ]
    held = _series(
        manifest(),
        first="1990",
        latest={"country/KEN": "2024", "country/GHA": "2023", "country/UGA": "2023"},
    )
    surface = _surface(plan, real_schemas, held, newest="2023")

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Accepted), outcome
    (recent,) = _calls(surface, "filter")
    assert [predicate["value"] for predicate in recent["predicates"]] == [_latest(-4)]
    assert [anchor.period for anchor in outcome.anchors] == ["2023"]
    short = {
        record.requirement_id: [gap.code.value for gap in record.gaps]
        for record in outcome.evidence
    }
    assert short["annual_debt_service"].count("window_short") == 2


@pytest.mark.parametrize("rows", [1, 0])
async def test_an_answer_with_rows_that_names_no_newest_year_stops_the_run(
    rolling_plan: PlanFactory, manifest: ManifestFactory, real_schemas: list[ToolSchema], rows: int
) -> None:
    """With no rows there is no year to name, and the run stops on the empty answer."""
    plan = rolling_plan()
    (answered,) = analysis_answers(plan)["growth"]
    unnamed = ok({**(answered.structured_content or {}), "rows": rows, "stat_var_count": rows})
    surface = _surface(plan, real_schemas, manifest(), growth=[unnamed])

    outcome = await _run(plan, surface)

    assert isinstance(outcome, Refused), outcome
    assert outcome.refusal is (
        RefusalKind.STEP_RESULT_UNUSABLE if rows else RefusalKind.EMPTY_ANSWER
    )
    assert outcome.step_id == "change"


async def test_a_step_still_computing_says_so_and_for_how_long(
    rolling_plan: PlanFactory,
    manifest: ManifestFactory,
    real_schemas: list[ToolSchema],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("harness.pipeline.execution.run.STILL_COMPUTING_EVERY_S", 0.02)
    plan = rolling_plan(rolling=False)
    surface = _surface(plan, real_schemas, manifest(), delays={"growth": 0.05, "get_data": 0.05})
    heard: list[tuple[str, str | None]] = []

    outcome = await _run(
        plan, surface, on_progress=lambda step, report: heard.append((step, report.message))
    )

    assert isinstance(outcome, Accepted), outcome
    waiting = [step for step, message in heard if message and message.startswith("Still computing")]
    # `get_data` reports its own wait.
    assert set(waiting) == {"change"}
    assert heard[-1][1] == RESULT_RECEIVED


@pytest.mark.parametrize(
    ("bound", "op", "first"),
    [
        ("window_start", None, 2018),
        ("window_end", None, None),
        ("predicates/0", "gte", 2018),
        ("predicates/0", "eq", 2018),
        ("predicates/0", "gt", 2019),
        ("predicates/0", "lte", None),
        ("predicates/0", "lt", None),
        ("predicates/0", "ne", None),
    ],
)
def test_only_a_bound_that_sets_where_the_rows_start_names_a_first_year(
    bound: str, op: str | None, first: int | None
) -> None:
    rolled = RollingBound(bound=bound, offset=-5, period="2018", op=op)

    assert _first_year_kept(rolled) == first
