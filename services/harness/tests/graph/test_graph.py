"""The plan path of the turn graph: the `planner`, `approve` and `execute` nodes and their helpers,
offline against scripted fakes and a test Postgres.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.materialisation.frame_ref import FrameRef
from common.service.lifecycle import LIFECYCLE
from data_mcp.server import mcp as data_mcp
from dfo_frame_grammar import Frame
from harness.agents.host.events import PlannerStarted, StepProgress, StepSettled
from harness.agents.host.surface import child_executor
from harness.cards.charts.binding import (
    FrameColumns,
    SeriesCount,
    every_series_selects,
    frame_covers_every_row,
    over_cap_dimension,
    over_limits,
    select_binding_ok,
    series_bound,
)
from harness.cards.plan_card.display import decision_option_id
from harness.cards.plan_card.sentences import failure_cause
from harness.graph import answer as answer_module
from harness.graph.nodes import approve as approve_module
from harness.graph.nodes import execute as execute_module
from harness.graph.nodes.execute import (
    _each_stop,
    _failed_step,
    _log_stop,
    _planner_refusal,
    _replan_refusal,
)
from harness.graph.nodes.plan_done import (
    _REST_UNANSWERED,
    _stopped_steps,
    authored_report,
    frame_unavailable_reason,
    plan_done_node,
)
from harness.graph.nodes.seed import seed_node
from harness.graph.seeds import stale_reason
from harness.pipeline.early_mint import MAX_CONVERSATIONS, EarlyMints
from harness.pipeline.evidence.check import check_evidence
from harness.pipeline.evidence.series import evidence_from_source
from harness.pipeline.execution.classify import ToolFailure
from harness.pipeline.execution.completion import (
    FramePublished,
    PublishFault,
    ResultPublisher,
)
from harness.pipeline.execution.entry import RunAbandonedError, execute_approved_plan
from harness.pipeline.execution.ledger import InMemoryRunLedger
from harness.pipeline.execution.outcomes import (
    ISSUE_REMEDIES,
    Accepted,
    MethodChoiceNeeded,
    RediscoveryNeeded,
    RefusalKind,
    Refused,
)
from harness.pipeline.stated_scope import (
    LICENCE_STATE_KEY,
    TextReading,
    read_stated_scope,
    turn_licence,
)
from harness.pipeline.surface.context import current_conversation_id, current_user_message
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import (
    FixtureSurface,
    ProgressCallback,
    ProgressReport,
    ToolCallResult,
    ToolSchema,
    ToolSurface,
)
from harness.pipeline.translation.discovery.pins import PartFault, PartNotResolvedError
from harness.plan.model.decisions import Decision, DecisionFixes, PlanStatus, ResolvedBy
from harness.plan.model.plan import (
    DecisionPick,
    authored,
    plan_revision,
    repinned,
    with_authored_requirements,
)
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.requirements import (
    AggregateRequirement,
    Coverage,
    DatasetRequirement,
    Entity,
    GrowthRequirement,
    open_window,
)
from harness.plan.state.held_plan import save_decision_pick
from harness.plan.state.plan_slots import ASKS_STATE_KEY, PRICES_MOVED_SLOT
from harness.plan.terms.licence import Licence
from harness.plan.terms.operations import (
    AggregateOperation,
    GrowthOperation,
    RetrieveOperation,
    Translation,
)
from harness.plan.terms.records import (
    EvidenceIssue,
    EvidenceIssueCode,
    GroupBy,
    Period,
    Reduction,
    RelativePeriod,
    RollingWindow,
    Severity,
)
from harness.plan.terms.workflow import (
    SelectedSource,
    ToolId,
    Workflow,
    WorkflowStep,
)
from harness.turn.events import NodeDone, Paused, TurnEvent
from harness.turn.node import Next
from harness.turn.price_gate import plan_money
from harness.turn.slots.frames import frame_id_for, frame_store_ref
from harness.turn.slots.keys import (
    APPROVE_PAUSE,
    FRAME_PLAN_REVISION,
    FRAME_PLAN_STEP,
    ORCHESTRATOR_FRAMES_KEY,
    ORCHESTRATOR_KEPT_ASKS_KEY,
    ORCHESTRATOR_MONEY_SHOWN_KEY,
    ORCHESTRATOR_PLAN_RECORDS_KEY,
    ORCHESTRATOR_UNAVAILABLE_KEY,
    PICK_REPLAN_KEY,
)
from harness.turn.slots.searches import UNREADABLE_PLAN_NOTE, UNREADABLE_PLAN_UNPLANNED_NOTE
from harness.turn.slots.units import with_money
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.chart_limits import LIMITS
from testkit.harness.data_mcp_definitions import DataMcpDefinitions
from testkit.harness.scripted import ScriptedPlannerModel, ScriptedSurface, scripted_publish_result
from testkit.harness.scripted_genai import ScriptedGenai
from testkit.harness.scripted_plan import scripted_fetch_series_stats
from testkit.harness.scripted_tools import no_executor

from ..support.agents.planner_host import node_ctx
from ..support.graph.graph_runs import (
    PAUSE_KINDS,
    PlanTurn,
    output_of,
    plan_runner,
    resume,
    start_graph,
)
from ..support.graph.graph_turns import agent_read, visited
from ..support.graph.plan_cards import (
    SPEC_A,
    ScriptedExecutor,
    _analysis_result,
    _fixture_surface,
    _get_data_manifest,
    _Planner,
    _planner_plan,
)
from ..support.graph.plan_turns import approve_answer
from ..support.plan.share_plan import ALL_DONORS, DAC_DONORS, US_DONOR, us_share_of_kenya_oda
from ..support.plan.split_plan import FIRST_YEAR, SPEC_DEBT_HISTORY, split_draft, stored_split_plan

SPEC_B = "spec_" + "b" * 32
REF_A = {"spec_id": SPEC_A, "content_version": "cv_" + "1" * 32}
REF_B = {"spec_id": SPEC_B, "content_version": "cv_" + "2" * 32}


@pytest.fixture
async def real_schemas() -> list[ToolSchema]:
    return await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()


class _CallRecordingSurface:
    def __init__(self, surface: ToolSurface) -> None:
        self._surface = surface
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[ToolSchema]:
        return await self._surface.list_tools()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        self.calls.append((op, dict(arguments)))
        return await self._surface.call_tool(op=op, arguments=arguments, on_progress=on_progress)


def _session_state(turn: PlanTurn) -> dict[str, Any]:
    assert turn.last is not None
    return turn.last.cursor.state


async def _store_state(turn: PlanTurn, key: str, value: Any) -> None:
    """For a test that needs state no real node would write."""
    assert turn.last is not None
    state = {**turn.last.cursor.state, key: value}
    async with turn.driver.studio.engine.begin() as conn:
        await conn.execute(
            text("UPDATE turn_cursors SET state = CAST(:state AS json) WHERE id = :id"),
            {"state": json.dumps(state), "id": turn.last.cursor.id},
        )


def _pending_interrupt(events: list[TurnEvent]) -> str | None:
    kinds = {kind: interrupt for interrupt, kind in PAUSE_KINDS.items()}
    paused = [event for event in events if isinstance(event, Paused)]
    return kinds[paused[-1].kind] if paused else None


def handed_back(model: ScriptedGenai) -> tuple[str, dict[str, Any]]:
    request = model.requests[-1]
    (result, *_) = [
        part.function_response.response or {}
        for content in reversed(request.content_list)
        for part in content.parts or []
        if part.function_response is not None and part.function_response.name == "plan"
    ]
    return agent_read(request), result


_PREPARING = "Preparing the dataset (in progress, 3s)"
_RECEIVED = "Result received; checking it"


def _step_progress(event: object) -> dict[str, Any] | None:
    return dataclasses.asdict(event) if isinstance(event, StepProgress) else None


class _ReportsThenWaits(ScriptedSurface):
    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.waiting: asyncio.Task[Any] | None = None
        self.cancelled = False

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if op == "get_data":
            assert on_progress is not None
            on_progress(ProgressReport(progress=3, message=_PREPARING))
            self.waiting = asyncio.current_task()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


async def _approved_run(
    engine: AsyncEngine, surface: ToolSurface, *, observe: Callable[[TurnEvent], None]
) -> list[TurnEvent]:
    runner, _ = plan_runner(engine, ScriptedPlannerModel(), tool_surface=surface)
    events = await start_graph(runner)
    runner.driver.observe = observe
    return await resume(
        runner, APPROVE_PAUSE, approve_answer(output_of(events, "planner")["revision"])
    )


async def test_execute_relays_a_report_while_its_step_is_still_running(
    pg_engine: AsyncEngine,
) -> None:
    """The surface answers only once the test has seen the report. A step's answer replaces its
    report, so its line stops showing the server's wait.
    """
    surface = _ReportsThenWaits()
    waiting: list[bool] = []
    reports: dict[str, StepProgress] = {}
    seen: list[StepProgress] = []

    def read() -> None:
        seen.extend(reports.values())
        reports.clear()
        if not surface.release.is_set():
            waiting.append(surface.waiting is not None and not surface.waiting.done())
            surface.release.set()

    def observe(event: TurnEvent) -> None:
        if isinstance(event, StepProgress):
            if not reports:
                asyncio.get_running_loop().call_soon(read)
            reports[event.step_id] = event

    async with asyncio.timeout(10):
        events = await _approved_run(pg_engine, surface, observe=observe)

    assert waiting == [True]
    progress = [_step_progress(event) for event in seen if _step_progress(event)]
    retrieve = {
        "step_id": "retrieve",
        "tool": "get_data",
        "verb": "get_data",
        "position": 1,
        "count": 2,
        "description": "life expectancy at birth in Kenya, 1960 to 2023.",
        "gives_answer": False,
    }
    totals = {
        "step_id": "totals",
        "tool": "aggregate",
        "verb": "aggregate",
        "position": 2,
        "count": 2,
        "description": (
            "The average of life expectancy at birth, grouped by year. "
            "Result: one figure per year, 1960-2023."
        ),
        "gives_answer": True,
    }
    assert progress == [
        {**retrieve, "message": _PREPARING},
        {**retrieve, "message": _RECEIVED},
        {**totals, "message": _RECEIVED},
    ]
    assert _emitted_by(events, next(e for e in events if _step_progress(e))) == "execute"
    assert "plan_done" in visited(events)


async def test_execute_emits_each_steps_ending_in_plan_order_once_its_run_returns(
    pg_engine: AsyncEngine,
) -> None:
    """`execute` takes the endings from the run, after every progress report."""
    async with asyncio.timeout(10):
        events = await _approved_run(pg_engine, ScriptedSurface(), observe=lambda event: None)

    settled = [event for event in events if isinstance(event, StepSettled)]
    assert [(s.step_id, s.tool, s.verb, s.complete, s.failure) for s in settled] == [
        ("retrieve", "get_data", "get_data", True, None),
        ("totals", "aggregate", "aggregate", True, None),
    ]
    assert {_emitted_by(events, event) for event in settled} == {"execute"}
    last_report = max(i for i, e in enumerate(events) if isinstance(e, StepProgress))
    assert events.index(settled[0]) > last_report


class _FinishesThenFaults(ScriptedSurface):
    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if op == "aggregate":
            raise RuntimeError("a defect inside the run")
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


async def test_a_run_that_raises_settles_the_steps_it_finished_as_complete(
    pg_engine: AsyncEngine,
) -> None:
    """A run that raises has no outcome, so the endings come from what the executor recorded."""
    seen: list[TurnEvent] = []
    async with asyncio.timeout(10):
        with pytest.raises(RunAbandonedError):
            await _approved_run(pg_engine, _FinishesThenFaults(), observe=seen.append)

    settled = [event for event in seen if isinstance(event, StepSettled)]
    assert [(s.step_id, s.complete) for s in settled] == [("retrieve", True)]


async def test_a_fault_emitting_the_endings_of_a_run_that_raised_leaves_the_runs_own_exception(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The fault is logged."""

    def fails(*args: object, **kwargs: object) -> None:
        raise ValueError("no endings")

    monkeypatch.setattr("harness.graph.nodes.execute._emit_settled", fails)

    with caplog.at_level("ERROR", logger="harness.graph.nodes.execute"):
        async with asyncio.timeout(10):
            with pytest.raises(RunAbandonedError):
                await _approved_run(pg_engine, _FinishesThenFaults(), observe=lambda event: None)

    (logged,) = [r for r in caplog.records if r.name == "harness.graph.nodes.execute"]
    assert logged.exc_info is not None and logged.exc_info[0] is ValueError


async def test_a_fault_emitting_the_endings_of_a_finished_run_leaves_its_result(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The fault is logged and the turn goes on to `plan_done`."""

    def fails(*args: object, **kwargs: object) -> None:
        raise ValueError("no endings")

    monkeypatch.setattr("harness.graph.nodes.execute._emit_settled", fails)

    with caplog.at_level("ERROR", logger="harness.graph.nodes.execute"):
        async with asyncio.timeout(10):
            seen = await _approved_run(pg_engine, ScriptedSurface(), observe=lambda event: None)

    assert "plan_done" in visited(seen)
    (logged,) = [r for r in caplog.records if r.name == "harness.graph.nodes.execute"]
    assert logged.exc_info is not None and logged.exc_info[0] is ValueError


def _emitted_by(events: list[TurnEvent], event: object) -> str:
    after = events[events.index(event) :]
    return next(e.node for e in after if isinstance(e, NodeDone))


async def test_a_plan_whose_card_places_fail_still_runs_with_unplaced_steps(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The plan card places only label the step lines."""

    def fails(plan: object) -> dict[str, object]:
        raise ValueError("no card for this plan")

    monkeypatch.setattr("harness.graph.nodes.execute._card_places", fails)

    with caplog.at_level("ERROR", logger="harness.graph.nodes.execute"):
        async with asyncio.timeout(10):
            seen = await _approved_run(pg_engine, ScriptedSurface(), observe=lambda event: None)

    progress = [_step_progress(event) for event in seen if _step_progress(event)]
    assert progress
    assert all(report["position"] is None for report in progress)
    assert "plan_done" in visited(seen)
    (logged,) = [r for r in caplog.records if r.name == "harness.graph.nodes.execute"]
    assert logged.exc_info is not None


@pytest.mark.parametrize(
    "wrong",
    [
        lambda revision: approve_answer("not-a-real-revision"),
        lambda revision: {"approved": revision},
        lambda revision: {"approved": revision, "at": "2026-10-01T09:30:00"},
        lambda revision: {"approved": revision, "at": "yesterday"},
    ],
    ids=["stale_revision", "no_time", "time_without_offset", "unreadable_time"],
)
async def test_stale_version_approval_routes_to_amend(
    pg_engine: AsyncEngine, wrong: Callable[[str], Any]
) -> None:
    """The planner redrafts the same steps as the next version."""
    surface = _CallRecordingSurface(ScriptedSurface())
    runner, _ = plan_runner(pg_engine, ScriptedPlannerModel(), tool_surface=surface)
    events = await start_graph(runner)
    assert _pending_interrupt(events) == APPROVE_PAUSE
    first = output_of(events, "planner")
    assert first["new_plan"] is True

    events = await resume(runner, APPROVE_PAUSE, wrong(first["revision"]))

    assert surface.calls == []
    assert _pending_interrupt(events) == APPROVE_PAUSE
    amended = output_of(events, "planner")
    assert amended["version"] == 2
    assert amended["previous_version"] == 1
    assert amended["status"] == "pending_approval"
    assert amended["revision"] != first["revision"]
    assert "new_plan" not in amended

    events = await resume(runner, APPROVE_PAUSE, approve_answer(amended["revision"]))
    assert [call[0] for call in surface.calls] == ["get_data", "aggregate"]
    assert output_of(events, "execute")["plan_version"] == 2


async def test_a_plan_approved_unchanged_opens_a_span_and_logs_the_facts(
    pg_engine: AsyncEngine, exported_spans: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    surface = _CallRecordingSurface(ScriptedSurface())
    runner, _ = plan_runner(pg_engine, ScriptedPlannerModel(), tool_surface=surface)
    events = await start_graph(runner)

    assert _pending_interrupt(events) == APPROVE_PAUSE
    plan_payload = output_of(events, "planner")
    assert plan_payload["version"] == 1

    with caplog.at_level("INFO", logger="harness.graph.nodes.approve"):
        events = await resume(runner, APPROVE_PAUSE, approve_answer(plan_payload["revision"]))

    assert output_of(events, "execute")["plan_version"] == 1

    spans = [s for s in exported_spans.get_finished_spans() if s.name == "plan.approved"]
    assert len(spans) == 1
    attributes = spans[0].attributes
    assert attributes is not None
    assert attributes["dfo.plan_version"] == 1
    assert attributes["dfo.amended"] is False

    record = next(r for r in caplog.records if "plan approved" in r.getMessage())
    assert "plan_version=1" in record.getMessage()
    assert "amended=False" in record.getMessage()


_FRAME_DO_NOT_RETRY = "this step's data view could not be prepared"


@pytest.mark.parametrize(
    ("retry_mode", "reason"),
    [
        pytest.param(["retry_after_delay"], _FRAME_DO_NOT_RETRY, id="list"),
        pytest.param({"mode": 1}, _FRAME_DO_NOT_RETRY, id="dict"),
        pytest.param(None, _FRAME_DO_NOT_RETRY, id="none"),
        pytest.param(
            "retry_after_delay", "this step's data view is temporarily unavailable", id="string"
        ),
    ],
)
def test_a_frame_unavailable_reason_reads_a_retry_mode_of_any_type(
    retry_mode: Any, reason: str
) -> None:
    assert frame_unavailable_reason({"retry_mode": retry_mode}) == reason


def _planner_plan_with_intermediate_step(*, schemas: list[ToolSchema]) -> PlannerPlan:
    """get_data, then totals (aggregate), then change (growth). Two steps, one of them intermediate,
    complete before the terminal one fails.
    """
    decision = Decision(
        slot="window",
        description="Which years?",
        options=["2015-2024", "2018-2024"],
        chosen="2015-2024",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="a full decade covers the series",
    )
    dataset = DatasetRequirement(
        id="spending",
        decision_ids=["window"],
        measure="health spending",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2015, end=2024),
    )
    totals = AggregateRequirement(
        id="totals",
        decision_ids=["window"],
        input_id="spending",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    change = GrowthRequirement(
        id="change",
        decision_ids=["window"],
        input_id="totals",
        window_start=2015,
        window_end=2024,
    )
    draft = PlannerPlan(
        question="kenya debt growth",
        decisions=[decision],
        evidence_requirements=[dataset, totals, change],
        version=1,
    )
    translation = Translation(
        operations=[
            RetrieveOperation(id="get_data", requirement_id=dataset.id, spec_id=SPEC_A),
            AggregateOperation(
                id="totals",
                requirement_id=totals.id,
                input="get_data",
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
            ),
            GrowthOperation(
                id="change",
                requirement_id=change.id,
                input="totals",
                window_start=2015,
                window_end=2024,
            ),
        ],
        terminal=["change"],
    )
    named = {schema.name: schema for schema in schemas}
    get_data_schema = named["get_data"]
    aggregate_schema = named["aggregate"]
    growth_schema = named["growth"]
    workflow = Workflow(
        steps=[
            WorkflowStep(
                id="get_data",
                operation_id="get_data",
                tool=ToolId(server="data-mcp", name="get_data"),
                args={"spec_id": SPEC_A},
                input_schema_hash=get_data_schema.input_schema_hash,
                output_schema_hash=get_data_schema.output_schema_hash,
                implementation_version=get_data_schema.version,
            ),
            WorkflowStep(
                id="totals",
                operation_id="totals",
                tool=ToolId(server="analysis-mcp", name="aggregate"),
                args={"aggregation": "sum", "group_by": ["time_period"]},
                bindings={"frame_ref": {"from_step": "get_data", "output": "frame_ref"}},
                input_schema_hash=aggregate_schema.input_schema_hash,
                output_schema_hash=aggregate_schema.output_schema_hash,
                implementation_version=aggregate_schema.version,
            ),
            WorkflowStep(
                id="change",
                operation_id="change",
                tool=ToolId(server="analysis-mcp", name="growth"),
                args={"window_start": "2015", "window_end": "2024", "entity_by": []},
                bindings={"frame_ref": {"from_step": "totals", "output": "frame_ref"}},
                input_schema_hash=growth_schema.input_schema_hash,
                output_schema_hash=growth_schema.output_schema_hash,
                implementation_version=growth_schema.version,
            ),
        ],
        sources=[
            SelectedSource(spec_id=SPEC_A, sentence="health spending in Kenya", has_data=True)
        ],
        evidence_bindings=[],
        terminal_steps=["change"],
    )
    return draft.with_translation(translation=translation, workflow=workflow)


_CHANGE_REFUSAL = ToolCallResult(
    is_error=True,
    structured_content={
        "code": "entity_ambiguous",
        "retry_mode": "correct_and_retry",
        "message": "more than one entity matches 'Kenya'",
        "fix": {"candidates": ["country/KEN", "country/KEN-old"]},
    },
    text="refused",
)


def _stopping_at_growth_surface(
    real_schemas: list[ToolSchema], *, computed: dict[str, Any]
) -> FixtureSurface:
    named = {schema.name: schema for schema in real_schemas}
    return FixtureSurface(
        schemas=[named["get_data"], named["aggregate"], named["growth"]],
        responses={
            "get_data": ToolCallResult(
                is_error=False, structured_content=_get_data_manifest(), text="fetched"
            ),
            "aggregate": ToolCallResult(
                is_error=False,
                structured_content={**_analysis_result(), **computed},
                text="computed",
            ),
            "growth": _CHANGE_REFUSAL,
        },
    )


def _planner_plan_with_two_terminal_steps(*, schemas: list[ToolSchema]) -> PlannerPlan:
    """`totals` and `change` read the same retrieval and both answer the question, so
    `is_final_step` must mark both.
    """
    decision = Decision(
        slot="window",
        description="Which years?",
        options=["2015-2024", "2018-2024"],
        chosen="2015-2024",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="a full decade covers the series",
    )
    dataset = DatasetRequirement(
        id="spending",
        decision_ids=["window"],
        measure="health spending",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2015, end=2024),
    )
    totals = AggregateRequirement(
        id="totals",
        decision_ids=["window"],
        input_id="spending",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    change = GrowthRequirement(
        id="change",
        decision_ids=["window"],
        input_id="spending",
        window_start=2015,
        window_end=2024,
    )
    draft = PlannerPlan(
        question="kenya debt totals and growth",
        decisions=[decision],
        evidence_requirements=[dataset, totals, change],
        version=1,
    )
    translation = Translation(
        operations=[
            RetrieveOperation(id="get_data", requirement_id=dataset.id, spec_id=SPEC_A),
            AggregateOperation(
                id="totals",
                requirement_id=totals.id,
                input="get_data",
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
            ),
            GrowthOperation(
                id="change",
                requirement_id=change.id,
                input="get_data",
                window_start=2015,
                window_end=2024,
            ),
        ],
        terminal=["totals", "change"],
    )
    named = {schema.name: schema for schema in schemas}
    get_data_schema = named["get_data"]
    aggregate_schema = named["aggregate"]
    growth_schema = named["growth"]
    workflow = Workflow(
        steps=[
            WorkflowStep(
                id="get_data",
                operation_id="get_data",
                tool=ToolId(server="data-mcp", name="get_data"),
                args={"spec_id": SPEC_A},
                input_schema_hash=get_data_schema.input_schema_hash,
                output_schema_hash=get_data_schema.output_schema_hash,
                implementation_version=get_data_schema.version,
            ),
            WorkflowStep(
                id="totals",
                operation_id="totals",
                tool=ToolId(server="analysis-mcp", name="aggregate"),
                args={"aggregation": "sum", "group_by": ["time_period"]},
                bindings={"frame_ref": {"from_step": "get_data", "output": "frame_ref"}},
                input_schema_hash=aggregate_schema.input_schema_hash,
                output_schema_hash=aggregate_schema.output_schema_hash,
                implementation_version=aggregate_schema.version,
            ),
            WorkflowStep(
                id="change",
                operation_id="change",
                tool=ToolId(server="analysis-mcp", name="growth"),
                args={"window_start": "2015", "window_end": "2024", "entity_by": []},
                bindings={"frame_ref": {"from_step": "get_data", "output": "frame_ref"}},
                input_schema_hash=growth_schema.input_schema_hash,
                output_schema_hash=growth_schema.output_schema_hash,
                implementation_version=growth_schema.version,
            ),
        ],
        sources=[
            SelectedSource(spec_id=SPEC_A, sentence="health spending in Kenya", has_data=True)
        ],
        evidence_bindings=[],
        terminal_steps=["totals", "change"],
    )
    return draft.with_translation(translation=translation, workflow=workflow)


async def _never_publishes(frame: FrameRef) -> PublishFault:
    del frame
    return PublishFault(code="recipe_unbuildable", reason="no trace", retryable=False)


@pytest.mark.parametrize(
    ("build_plan", "publisher", "handed"),
    [
        (_planner_plan_with_intermediate_step, scripted_publish_result, ()),
        (_planner_plan_with_two_terminal_steps, scripted_publish_result, ("ops_", "spec_")),
        # A version 2 dataset does not need publication, since dfo-apis stored it.
        (_planner_plan_with_two_terminal_steps, _never_publishes, ("spec_",)),
    ],
    ids=["intermediate", "sibling_terminal", "sibling_terminal_unpublished"],
)
@pytest.mark.parametrize(
    "computed",
    [
        {"spec_id": "ops_" + "3" * 32, "content_version": "ocv_" + "3" * 32},
        {"spec_id": "spec_" + "3" * 32, "content_version": "cv_" + "3" * 32},
    ],
    ids=["version-1", "version-2"],
)
async def test_a_stopped_plan_hands_back_only_its_published_derived_answers(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
    build_plan: Callable[..., PlannerPlan],
    publisher: ResultPublisher,
    handed: tuple[str, ...],
    computed: dict[str, Any],
) -> None:
    """`totals` reaches the agent only when it is a terminal step whose frame is published or is a
    version 2 dataset. The retrieval's digest always does. `handed` is the id prefixes that reach
    it.
    """
    shown = computed["spec_id"].startswith(handed)
    plan = build_plan(schemas=real_schemas)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    executor = ScriptedExecutor()
    runner, model = plan_runner(
        pg_engine,
        planner,
        tool_surface=_stopping_at_growth_surface(real_schemas, computed=computed),
        executor=executor,
        publisher=publisher,
    )
    await start_graph(runner)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan)))
    assert _pending_interrupt(events) == APPROVE_PAUSE
    replanned = output_of(events, "planner")
    events = await resume(runner, APPROVE_PAUSE, approve_answer(replanned["revision"]))

    executed = output_of(events, "execute")
    assert executed["failed_step"]["step_id"] == "change"
    steps = ["get_data", "totals"] if shown else ["get_data"]
    digests = ["fetched", "computed"] if shown else ["fetched"]
    assert [step["step_id"] for step in executed["frame_ref_steps"]] == steps
    assert [step["digest"] for step in executed["step_summaries"]] == digests
    _, body = handed_back(model)
    assert len(executor.calls) == len(body["frames"]) == int(shown)
    assert body["step_summaries"] == digests


async def test_two_terminal_steps_both_come_back_to_the_agent(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """Finality inferred from `max(step)` would mark only `change` and drop `totals`."""
    plan = _planner_plan_with_two_terminal_steps(schemas=real_schemas)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    named = {schema.name: schema for schema in real_schemas}
    surface = FixtureSurface(
        schemas=[named["get_data"], named["aggregate"], named["growth"]],
        responses={
            "get_data": ToolCallResult(
                is_error=False, structured_content=_get_data_manifest(), text="fetched"
            ),
            "aggregate": ToolCallResult(
                is_error=False, structured_content=_analysis_result(), text="computed"
            ),
            "growth": ToolCallResult(
                is_error=False,
                # The growth step's frame must differ from the totals' frame.
                structured_content=_analysis_result(spec_id="ops_" + "4" * 32),
                text="computed",
            ),
        },
    )
    executor = ScriptedExecutor()
    runner, model = plan_runner(pg_engine, planner, tool_surface=surface, executor=executor)
    await start_graph(runner)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan)))

    assert len(output_of(events, "execute")["frame_refs"]) == 2
    assert [c["tool"] for c in executor.calls] == ["describe_frame", "describe_frame"]
    _, body = handed_back(model)
    assert len(body["frames"]) == 2


_MULTISERIES_VIEW: dict[str, Any] = {
    "dimensions": [
        {"name": "stat_var", "plural": False, "values": ["dcid:Count_Person"]},
        {
            "name": "observationAbout",
            "plural": True,
            "values": [
                f"country/{code}" for code in ("BLZ", "CRI", "GTM", "HND", "NIC", "PAN", "SLV")
            ],
        },
    ],
    "series_count": 7,
}


def _population_view(*, plural: str) -> dict[str, Any]:
    """The `unit` column has `USDollar` on some rows and null on others, which apis reports as
    plural with one value listed.
    """
    return {
        "dimensions": [
            {"name": "stat_var", "plural": False, "values": ["dcid:Count_Person"]},
            {
                "name": "observationAbout",
                "plural": True,
                "values": ["country/GTM", "country/HND"],
                "total_count": 7,
            },
            {"name": "unit", "plural": True, "values": ["USDollar"], "total_count": 1},
            {"name": plural, "plural": True, "values": ["a", "b"], "total_count": 2},
        ]
    }


@pytest.mark.parametrize("facet", ["measurementMethod", "provenance"])
def test_stat_card_may_leave_plural_facets_unpinned(facet: str) -> None:
    """apis refuses an unbound facet only when it splits a series."""
    select = {"stat_var": "dcid:Count_Person", "observationAbout": "country/GTM"}
    view = _population_view(plural=facet)
    assert select_binding_ok(type_="stat_card", select=select, view=view) is None


def test_stat_card_still_refuses_an_unpinned_non_facet_plural_dimension() -> None:
    select = {"stat_var": "dcid:Count_Person", "observationAbout": "country/GTM"}
    reason = select_binding_ok(
        type_="stat_card", select=select, view=_population_view(plural="sex")
    )
    assert reason is not None
    assert reason["code"] == "select_invalid"


def test_select_binding_ok_permits_a_table_with_two_array_dimensions() -> None:
    """Only `line_chart` and `bar_chart` are limited to one array-valued dimension."""
    select = {"observationAbout": ["country/KEN", "country/UGA"], "stat_var": ["a", "b"]}
    assert select_binding_ok(type_="table", select=select, view={}) is None


def test_select_binding_ok_still_rejects_a_line_chart_with_two_array_dimensions() -> None:
    select = {"observationAbout": ["country/KEN", "country/UGA"], "stat_var": ["a", "b"]}
    assert select_binding_ok(type_="line_chart", select=select, view={}) is not None


def _countries(count: int) -> list[str]:
    return [f"country/C{index:02d}" for index in range(count)]


_RELEASE = Path(__file__).parents[3] / "presentation-mcp/tests/fixtures/release.json"


def test_a_line_chart_lists_no_more_values_than_the_catalogue_allows() -> None:
    select_schema = json.loads(_RELEASE.read_text())["intent_schemas_tolerant"]["line_chart"][
        "properties"
    ]["select"]
    (array,) = [
        branch
        for branch in select_schema["additionalProperties"]["anyOf"]
        if branch["type"] == "array"
    ]
    cap = array["maxItems"]

    allowed = _bound_over("line_chart", {"observationAbout": _countries(cap)}, {})
    over = _bound_over("line_chart", {"observationAbout": _countries(cap + 1)}, {})

    assert cap == LIMITS.line_chart_series
    assert (allowed, over) == (False, True)


@pytest.mark.parametrize("type_", ["bar_chart", "table"])
def test_a_select_is_over_the_series_limit_past_24_series(type_: str) -> None:
    """The catalogue grammar's `maxItems` allows an array of 30, but apis refuses a component past
    24 series.
    """
    assert not _bound_over(type_, {"observationAbout": _countries(24), "stat_var": "a"}, {})
    assert _bound_over(type_, {"observationAbout": _countries(25), "stat_var": "a"}, {})
    crossed = {"observationAbout": _countries(5), "stat_var": ["a", "b", "c", "d", "e"]}
    assert _bound_over("table", crossed, {})


def _bound_over(type_: str, select: dict[str, Any], view: dict[str, Any]) -> bool:
    count = SeriesCount(series=series_bound(select=select, view=view))
    return over_limits(type_, count, LIMITS) is not None


def _counted_view(**total_counts: int) -> dict[str, Any]:
    return {
        "dimensions": [
            {"name": name, "plural": count > 1, "values": [], "total_count": count}
            for name, count in total_counts.items()
        ]
    }


@pytest.mark.parametrize(
    ("type_", "select", "view"),
    [
        ("bar_chart", {"stat_var": "a"}, _counted_view(stat_var=1, donor=30)),
        ("table", {"stat_var": "a"}, _counted_view(stat_var=1, donor=30)),
        (
            "line_chart",
            {"donor": [f"donor/{index}" for index in range(5)]},
            _counted_view(stat_var=5, donor=30),
        ),
        (
            "table",
            {"donor": [f"donor/{index}" for index in range(20)]},
            _counted_view(stat_var=2, donor=30),
        ),
        ("table", {"stat_var": "a"}, _counted_view(stat_var=1, donor=30, unit=30)),
        (
            "line_chart",
            {"stat_var": "a", "donor": [f"donor/{index}" for index in range(9)]},
            _counted_view(stat_var=1, donor=30),
        ),
        (
            "table",
            {"stat_var": "a", "unit": ["USDollar", "EUR"]},
            _counted_view(stat_var=1, donor=30, unit=3, measurementMethod=5),
        ),
    ],
)
def test_the_series_bound_is_no_lower_than_the_series_dfo_apis_resolves(
    type_: str, select: dict[str, Any], view: dict[str, Any]
) -> None:
    """A bound below dfo-apis' count (`resolve_selectors` in `assembler/resolve.py`) would leave a
    chart past a limit uncounted.
    """
    assert _bound_over(type_, select, view)


def test_over_cap_dimension_names_the_one_dimension_that_multiplies() -> None:
    view = _counted_view(stat_var=1, financingProvider=86, financingRecipient=1)
    wide = _counted_view(stat_var=5, financingProvider=86, financingRecipient=1)

    assert over_cap_dimension(select={}, view=view) == ("financingProvider", 86)
    assert over_cap_dimension(
        select={"financingProvider": ["a", "b"], "stat_var": "x"}, view=wide
    ) == ("financingProvider", 2)
    assert over_cap_dimension(select={}, view=wide) is None
    repeated = {"financingProvider": ["donor/01"] * 30, "stat_var": "x"}
    assert over_cap_dimension(select=repeated, view=wide) is None
    facets = _counted_view(stat_var=1, unit=1, financingProvider=1)
    assert over_cap_dimension(select={"unit": ["USD", "EUR"], "stat_var": "x"}, view=facets) is None


def test_the_series_bound_counts_an_unbound_dimension_at_its_total_count_and_a_null() -> None:
    """Scripted fixtures leave out `total_count`, which then counts as one."""
    for select, view in [
        ({"stat_var": "a"}, _counted_view(stat_var=1, donor=23)),
        ({"stat_var": "a", "donor": "donor/1"}, _counted_view(stat_var=1, donor=30)),
        ({"stat_var": "a"}, _counted_view(stat_var=1, donor=23, unit=30, provenance=30)),
        ({"stat_var": "a"}, {"dimensions": ["stat_var", "observationAbout"]}),
        ({"stat_var": "a"}, _MULTISERIES_VIEW),
        # A repeated member resolves to one series.
        ({"stat_var": "a", "donor": ["donor/1"] * 30}, _counted_view(stat_var=1, donor=40)),
    ]:
        for type_ in ("bar_chart", "table"):
            assert not _bound_over(type_, select, view), view
    assert _bound_over("bar_chart", {"stat_var": "a"}, _counted_view(stat_var=1, donor=24))


def test_select_binding_ok_refuses_a_dimension_the_view_does_not_declare() -> None:
    """apis refuses such a select as an invalid binding."""
    select = {"stat_var": "a", "donor": [f"donor/{index}" for index in range(30)]}
    reason = select_binding_ok(type_="bar_chart", select=select, view=_counted_view(stat_var=1))
    assert reason is not None
    assert (reason["code"], reason["retry_mode"]) == ("select_invalid", "correct_and_retry")
    assert reason["fix"] == {"dimensions": ["stat_var"]}
    flow = {"dimensions": ["stat_var", "financingProvider", "financingRecipient"]}
    reason = select_binding_ok(type_="table", select={"observationAbout": "country/MWI"}, view=flow)
    assert reason is not None
    assert reason["fix"] == {"dimensions": ["stat_var", "financingProvider", "financingRecipient"]}


@pytest.mark.parametrize(
    ("type_", "view", "selects"),
    [
        ("stat_card", {"dimensions": [{"name": "donor", "values": ["a"]}]}, [{"donor": "a"}]),
        (
            "bar_chart",
            {
                "dimensions": [
                    {"name": "recipient", "values": ["k", "u"], "total_count": 2},
                    {"name": "donor", "values": ["a"], "total_count": 1},
                ]
            },
            [{"donor": "a"}, {"recipient": ["k", "u"]}],
        ),
        (
            "table",
            {"dimensions": [{"name": "donor", "values": ["a", "b"], "total_count": 3}]},
            [],
        ),
        # A facet may have rows with no value, which no select on it names.
        ("table", {"dimensions": [{"name": "unit", "values": ["USD"], "total_count": 1}]}, []),
        # `make_charts` cuts such a select.
        (
            "line_chart",
            {"dimensions": [{"name": "donor", "values": list("abcdefghi"), "total_count": 9}]},
            [{"donor": list("abcdefghi")}],
        ),
    ],
)
def test_every_series_selects_bind_one_dimension_the_view_lists_in_full(
    type_: str, view: dict[str, Any], selects: list[dict[str, Any]]
) -> None:
    assert every_series_selects(type_=type_, view=view) == selects


def test_a_select_covers_every_row_only_when_none_is_empty_on_its_dimension() -> None:
    """The view counts a dimension's values without its empty cells."""
    rows = [{"donor": "a", "recipient": "k"}, {"donor": None, "recipient": "total"}, {"donor": "a"}]
    assert frame_covers_every_row({"recipient": ["k", "total"]}, _role_frame(rows[:2]))
    assert not frame_covers_every_row({"donor": "a"}, _role_frame(rows[:2]))
    assert not frame_covers_every_row({"recipient": ["k", "total"]}, _role_frame(rows))


def _role_frame(rows: list[dict[str, Any]]) -> FrameColumns:
    roles = ["donor", "recipient"]
    base = Frame.build(
        role_keys=roles,
        rows=[
            {
                "stat_var": "dcid:A",
                "donor": "x",
                "recipient": "x",
                "time_period": "2000",
                "value": 1.0,
            }
        ],
    )
    cells = [
        dict.fromkeys(base.columns)
        | {"stat_var": "dcid:A", "time_period": str(2000 + index)}
        | {role: row.get(role) for role in roles}
        for index, row in enumerate(rows)
    ]
    table = pa.Table.from_pylist(cells, schema=base.table.schema)
    return FrameColumns(Frame.from_table(columns=base.columns, table=table))


def test_select_binding_ok_rejects_a_non_mapping_select() -> None:
    """`make_charts` hands on whatever `json.loads` made of the model's `select_json`."""
    assert select_binding_ok(type_="table", select=["not", "a", "mapping"], view={}) is not None


async def test_plan_amendment_lineage_is_real(pg_engine: AsyncEngine) -> None:
    runner, _ = plan_runner(pg_engine, ScriptedPlannerModel())
    await start_graph(runner)
    events = await resume(runner, APPROVE_PAUSE, approve_answer(99))

    output = output_of(events, "planner")
    plan_fields = {k: v for k, v in output.items() if k not in ("summary", "revision")}
    plan = PlannerPlan.model_validate(plan_fields)
    assert plan.version == 2
    assert plan.previous_version == 1
    assert plan.decisions[0].chosen in plan.decisions[0].options


async def test_the_planner_node_validates_the_planners_plan_and_writes_it_to_state(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """The node emits `summary` and `revision` beside the plan."""
    plan = _planner_plan(schemas=real_schemas)
    planner = _Planner(
        [{"plan": plan.model_dump(mode="json"), "summary": {"version": plan.version}}]
    )
    runner, _ = plan_runner(pg_engine, planner)

    events = await start_graph(runner)

    output = output_of(events, "planner")
    assert output["summary"] == {"version": 1}
    assert output["revision"] == plan_revision(plan)
    plan_fields = {k: v for k, v in output.items() if k not in ("summary", "revision", "new_plan")}
    validated = PlannerPlan.model_validate(plan_fields)
    assert validated == plan


async def test_the_planner_node_raises_on_a_malformed_plan_rather_than_constructing_one(
    pg_engine: AsyncEngine,
) -> None:
    """A draft the planner could not validate must not reach the approve gate."""
    planner = _Planner([{"plan": {"decisions": "not-a-list"}, "summary": {}}])
    runner, _ = plan_runner(pg_engine, planner)

    with pytest.raises(ValidationError):
        await start_graph(runner)


class _GatedPlanner:
    def __init__(self) -> None:
        self.seen = asyncio.Event()
        self.drafted = False

    async def __call__(self, **_kwargs: Any) -> dict[str, Any]:
        await asyncio.wait_for(self.seen.wait(), timeout=5)
        self.drafted = True
        return _ASKED


async def test_the_planner_node_announces_a_draft_before_the_planner_returns(
    pg_engine: AsyncEngine,
) -> None:
    """Studio can then say a plan is under way."""
    planner = _GatedPlanner()
    runner, _ = plan_runner(pg_engine, planner)
    started = []

    def observe(event: TurnEvent) -> None:
        if isinstance(event, PlannerStarted):
            started.append({"revising": event.revising})
            planner.seen.set()

    runner.driver.observe = observe
    await start_graph(runner)

    assert started == [{"revising": False}]
    assert planner.drafted


async def test_a_refused_redraft_over_an_unreadable_plan_says_the_plan_was_discarded(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """No card follows to say what became of the plan the user approved."""
    plan = _planner_plan(schemas=real_schemas)
    planner = _Planner(
        [
            {"plan": plan.model_dump(mode="json"), "summary": {}},
            {"refused": {"text": "The draft budget is spent.", "final": True}},
        ]
    )
    runner, model = plan_runner(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    await start_graph(runner)
    await _store_state(runner, "plan", json.dumps({"question": "kenya debt", "tool_calls": []}))

    events = await resume(runner, APPROVE_PAUSE, approve_answer(1))

    refused = output_of(events, "planner")
    assert refused == {
        "text": f"{UNREADABLE_PLAN_UNPLANNED_NOTE} The draft budget is spent.",
        "final": True,
        "code": None,
    }
    assert _pending_interrupt(events) is None
    assert (
        f"The planner could not make a plan: {UNREADABLE_PLAN_UNPLANNED_NOTE} The draft "
        "budget is spent." in agent_read(model.requests[-1])
    )


_PLANNER_ASK = "planner_ask"


_ASKED = {"asked": {"call_id": _PLANNER_ASK, "args": {"message": "Which years?"}}}


class _AskingOnAmendPlanner(_Planner):
    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if len(self.calls) > 1 and kwargs.get("answer") is None:
            return _ASKED
        return self._plans[0]


async def test_a_planner_ask_resumed_over_an_unreadable_plan_drafts_from_the_start(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """The `planner` node finds the plan unreadable itself, so the planner is handed no prior plan
    and told to restart.
    """
    plan = _planner_plan(schemas=real_schemas)
    planner = _AskingOnAmendPlanner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    runner, _ = plan_runner(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    await start_graph(runner)
    events = await resume(runner, APPROVE_PAUSE, {"approved": None, "amendment": "only 2020"})
    assert _pending_interrupt(events) == _PLANNER_ASK
    assert planner.calls[1]["amendment"] == "only 2020"
    await _store_state(runner, "plan", json.dumps({"question": "kenya debt", "tool_calls": []}))

    events = await resume(runner, _PLANNER_ASK, {"answer": "2020"})

    assert _pending_interrupt(events) == APPROVE_PAUSE
    assert planner.calls[2]["amendment"] == "only 2020"
    assert planner.calls[2]["prior_plan"] is None
    assert planner.calls[2]["restart"] is True
    redrafted = output_of(events, "planner")
    assert redrafted["refusal_note"] == UNREADABLE_PLAN_NOTE
    assert redrafted["restarted"] is True
    assert "new_plan" not in redrafted


def _picked_window(plan: PlannerPlan) -> DecisionPick:
    return DecisionPick.on_card(authored(plan), slot="window", chosen="2018-2024")


_PICK_SWITCH = {"choice_id": "decision/window", "option_id": decision_option_id("2018-2024")}
_DRAFTING_KEY = "planner:replan_scratch"


def _pickable_plan(
    *, schemas: list[ToolSchema], chosen: str = "2015-2024", version: int = 1
) -> PlannerPlan:
    plan = _planner_plan(schemas=schemas, version=version)
    (window,) = plan.decisions
    fixed = window.model_copy(
        update={"chosen": chosen, "fixes": DecisionFixes(period=Period(start=2015, end=2024))}
    )
    return plan.model_copy(update={"decisions": (fixed,)})


class _ReplanPlanner(_Planner):
    def __init__(self, plans: list[dict[str, Any]], release: asyncio.Event | None = None) -> None:
        super().__init__(plans)
        self.release = release
        self.replanning = asyncio.Event()
        self.held_snapshot: Any = None

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        if self.calls:
            ctx = kwargs["ctx"]
            self.held_snapshot = ctx.state.get(PICK_REPLAN_KEY)
            ctx.state[_DRAFTING_KEY] = "draft"
            if (pick := kwargs.get("pick")) is not None:
                save_decision_pick(ctx.state, pick)
            self.replanning.set()
            if self.release is not None:
                await self.release.wait()
        return await super().__call__(**kwargs)


async def test_an_approval_for_a_superseded_revision_routes_to_amend(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """Two unrelated plans can both be version 1 in one conversation, so `approve` keys on
    `plan_revision(plan)` and not on the version.
    """
    plan_v1 = _planner_plan(question="kenya debt", schemas=real_schemas)
    plan_v2 = _planner_plan(question="kenya debt, revised", schemas=real_schemas)
    planner = _Planner(
        [
            {"plan": plan_v1.model_dump(mode="json"), "summary": {}},
            {"plan": plan_v2.model_dump(mode="json"), "summary": {}},
        ]
    )
    executor = ScriptedExecutor()
    runner, _ = plan_runner(
        pg_engine, planner, tool_surface=_fixture_surface(real_schemas), executor=executor
    )
    events = await start_graph(runner)
    assert _pending_interrupt(events) == APPROVE_PAUSE
    revision_1 = plan_revision(plan_v1)
    assert output_of(events, "planner")["revision"] == revision_1

    events = await resume(runner, APPROVE_PAUSE, approve_answer("not-a-real-revision"))
    assert _pending_interrupt(events) == APPROVE_PAUSE
    amended = output_of(events, "planner")
    assert amended["version"] == 1
    revision_2 = amended["revision"]
    assert revision_2 != revision_1

    events = await resume(runner, APPROVE_PAUSE, approve_answer(revision_1))
    assert executor.calls == []
    assert _pending_interrupt(events) == APPROVE_PAUSE
    assert output_of(events, "planner")["revision"] == revision_2

    events = await resume(runner, APPROVE_PAUSE, approve_answer(revision_2))
    assert _pending_interrupt(events) is None
    assert [call["tool"] for call in executor.calls] == ["describe_frame"]
    assert output_of(events, "execute")["plan_version"] == 1


# As the code at commit 2563638 serialised it, with the revision that code computed. Its workflow is
# pinned to the schemas `ScriptedSurface` served then and still serves.
_BASE_FORMAT_PLAN: dict[str, Any] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "graph" / "revision_base_plans.json").read_text()
)["aggregate"]


async def test_the_scripted_surface_declares_the_schemas_the_saved_plan_names() -> None:
    declared = {schema.name: schema for schema in await ScriptedSurface().list_tools()}

    for step in _BASE_FORMAT_PLAN["plan"]["workflow"]["steps"]:
        assert declared[step["tool"]["name"]].input_schema_hash == step["input_schema_hash"]


async def test_a_pending_plan_saved_at_the_base_revision_format_is_approved_unamended(
    pg_engine: AsyncEngine,
) -> None:
    """A plan saved without the fields its models have since gained still hashes to the revision on
    the card.
    """
    planner = _Planner([{"plan": _BASE_FORMAT_PLAN["plan"], "summary": {}}])
    surface = _CallRecordingSurface(ScriptedSurface())
    runner, _ = plan_runner(pg_engine, planner, tool_surface=surface)
    events = await start_graph(runner)
    assert _pending_interrupt(events) == APPROVE_PAUSE
    assert output_of(events, "planner")["revision"] == _BASE_FORMAT_PLAN["revision"]
    await _store_state(runner, "plan", json.dumps(_BASE_FORMAT_PLAN["plan"]))

    events = await resume(runner, APPROVE_PAUSE, approve_answer(_BASE_FORMAT_PLAN["revision"]))

    assert _pending_interrupt(events) is None
    assert len(planner.calls) == 1
    assert [call[0] for call in surface.calls] == ["get_data", "aggregate"]
    assert output_of(events, "execute")["plan_version"] == 1
    finished = PlannerPlan.model_validate_json(_session_state(runner)["plan"])
    assert finished.status is PlanStatus.COMPLETED
    assert finished.approved_revision == _BASE_FORMAT_PLAN["revision"]


async def test_an_approved_plan_saved_at_the_base_revision_format_executes() -> None:
    approved = PlannerPlan.model_validate(
        _BASE_FORMAT_PLAN["plan"]
        | {
            "status": "approved",
            "approved_revision": _BASE_FORMAT_PLAN["revision"],
            "approved_at": datetime.now(UTC),
        }
    )

    async def published(frame: FrameRef) -> FramePublished:
        return FramePublished(replay_key="rpk_" + "e" * 64)

    finished, outcome = await execute_approved_plan(
        approved,
        surface=ScriptedSurface(),
        publisher=published,
        fetch_series_stats=scripted_fetch_series_stats,
    )

    assert isinstance(outcome, Accepted), outcome
    assert finished.status is PlanStatus.COMPLETED


async def test_a_saved_plan_whose_retrieval_posts_its_spec_id_alone_runs_as_saved() -> None:
    """`get_data` takes `spec_id` alone."""
    approved = PlannerPlan.model_validate(
        _BASE_FORMAT_PLAN["plan"]
        | {
            "status": "approved",
            "approved_revision": _BASE_FORMAT_PLAN["revision"],
            "approved_at": datetime.now(UTC),
        }
    )
    surface = _CallRecordingSurface(ScriptedSurface())

    _, outcome = await execute_approved_plan(
        approved, surface=surface, fetch_series_stats=scripted_fetch_series_stats
    )

    assert isinstance(outcome, Accepted), outcome
    assert surface.calls[0] == ("get_data", {"spec_id": "spec_" + "f" * 32})


_BASE_FORMAT_LIVE_PLAN: dict[str, Any] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "graph" / "revision_base_plans.json").read_text()
)["rank"]


async def test_an_approved_plan_compiled_against_an_older_get_data_is_refused_for_reapproval(
    real_schemas: list[ToolSchema],
) -> None:
    """The retrieval step names the argument schema `get_data` declared when the plan was compiled."""
    saved = _BASE_FORMAT_LIVE_PLAN["plan"]
    (retrieval,) = (s for s in saved["workflow"]["steps"] if s["tool"]["name"] == "get_data")
    approved = PlannerPlan.model_validate(
        saved
        | {
            "status": "approved",
            "approved_revision": _BASE_FORMAT_LIVE_PLAN["revision"],
            "approved_at": datetime.now(UTC),
        }
    )
    surface = _CallRecordingSurface(_fixture_surface(real_schemas, analysis_tool="rank"))

    _, outcome = await execute_approved_plan(
        approved, surface=surface, fetch_series_stats=scripted_fetch_series_stats
    )

    assert isinstance(outcome, Refused), outcome
    assert outcome.refusal is RefusalKind.SURFACE_CHANGED
    assert outcome.step_id == retrieval["id"]
    assert outcome.detail == (
        "'get_data' takes different arguments than the plan was compiled against; "
        "the plan needs compiling and approving again"
    )
    assert outcome.revision == _BASE_FORMAT_LIVE_PLAN["revision"]
    assert surface.calls == []


async def test_a_refused_amendment_still_offers_the_pending_version_for_approval(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """`MAX_PLAN_ROUNDS` makes the planner refuse, and the node writes no plan then, so the pending
    one comes back for approval.
    """
    plan_v1 = _planner_plan(question="kenya debt", schemas=real_schemas)
    planner = _Planner(
        [
            {"plan": plan_v1.model_dump(mode="json"), "summary": {}},
            {
                "refused": {
                    "text": "This request has used its budget of 4 plan drafts, so nothing "
                    "was recorded. Your next message starts with a fresh budget."
                }
            },
        ]
    )
    executor = ScriptedExecutor()
    runner, _ = plan_runner(
        pg_engine, planner, tool_surface=_fixture_surface(real_schemas), executor=executor
    )
    events = await start_graph(runner)
    assert _pending_interrupt(events) == APPROVE_PAUSE
    revision_1 = plan_revision(plan_v1)
    assert output_of(events, "planner")["revision"] == revision_1

    events = await resume(runner, APPROVE_PAUSE, approve_answer("not-a-real-revision"))

    assert "plan_done" not in visited(events)
    assert _pending_interrupt(events) == APPROVE_PAUSE
    refused_output = output_of(events, "planner")
    assert refused_output["revision"] == revision_1
    assert "budget of 4 plan drafts" in refused_output["refusal_note"]
    assert "still there to approve" in refused_output["refusal_note"]

    assert PlannerPlan.model_validate_json(_session_state(runner)["plan"]) == plan_v1

    events = await resume(runner, APPROVE_PAUSE, approve_answer(revision_1))
    assert _pending_interrupt(events) is None
    approved = PlannerPlan.model_validate_json(_session_state(runner)["plan"])
    assert approved.status is PlanStatus.COMPLETED


async def test_the_execute_node_runs_the_approved_workflow_through_the_surface(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    plan = _planner_plan(schemas=real_schemas)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    executor = ScriptedExecutor()
    surface = _CallRecordingSurface(_fixture_surface(real_schemas))
    runner, _ = plan_runner(pg_engine, planner, tool_surface=surface, executor=executor)
    events = await start_graph(runner)
    revision = plan_revision(plan)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(revision))

    assert [call[0] for call in surface.calls] == ["get_data", "aggregate"]
    assert [call["tool"] for call in executor.calls] == ["describe_frame"]
    executed = output_of(events, "execute")
    assert executed["frame_refs"] == [
        {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "3" * 32}
    ]
    assert [(step["tool"], step["digest"]) for step in executed["step_summaries"]] == [
        ("get_data", "fetched"),
        ("aggregate", "computed"),
    ]
    assert executed["plan_version"] == 1
    assert output_of(events, "execute")["plan_version"] == 1


class _ServedPairsPlatform:
    """apis serves a frame only under the pair it minted, and refuses any other `frame_unavailable`."""

    def __init__(self, served: list[dict[str, str]]) -> None:
        self.served = served
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        del on_progress
        self.calls.append({"tool": tool, "args": args})
        if args["frame_ref"] not in self.served:
            return {
                "outcome": "refusal",
                "refusal": {
                    "code": "frame_unavailable",
                    "retry_mode": "do_not_retry",
                    "origin": "service",
                    "fix": None,
                    "message": "no stored version",
                },
            }
        return {"outcome": "ok", "view": {"dimensions": ["stat_var"]}}


async def test_a_final_retrieval_read_with_extra_columns_is_shown_by_its_manifests_pair(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """data-mcp keeps such a retrieval under a pair of its own, and apis serves only its manifest's.
    Each frame is registered with the pair the store has it under.
    """
    plan = _planner_plan(schemas=real_schemas, terminal=("get_data", "totals"))
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    served = {"spec_id": SPEC_A, "content_version": "cv_" + "1" * 32}
    typed = {"spec_id": SPEC_A, "content_version": "cv_" + "9" * 32}
    total = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "3" * 32}
    surface = _CallRecordingSurface(
        _fixture_surface(
            real_schemas,
            get_data_result=ToolCallResult(
                is_error=False,
                structured_content=_get_data_manifest() | {"frame_ref": typed},
                text="fetched",
            ),
        )
    )
    platform = _ServedPairsPlatform([served, total])
    runner, model = plan_runner(pg_engine, planner, tool_surface=surface, executor=platform)
    await start_graph(runner)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan)))

    (aggregate,) = [args for name, args in surface.calls if name == "aggregate"]
    assert aggregate["frame_ref"] == typed
    assert output_of(events, "execute")["frame_refs"] == [served, total]
    assert [(call["tool"], call["args"]["frame_ref"]) for call in platform.calls] == [
        ("describe_frame", served),
        ("describe_frame", total),
    ]
    _, body = handed_back(model)
    assert [entry["frame"] for entry in body["frames"]] == [
        frame_id_for(served),
        frame_id_for(total),
    ]
    assert "frames_not_chartable" not in body
    frames = _session_state(runner)[ORCHESTRATOR_FRAMES_KEY]
    assert [(frame["ref"], frame["store_ref"]) for frame in frames.values()] == [
        (served, typed),
        (total, total),
    ]


_FINAL_RETRIEVAL = {"step_id": "get_data", "tool": "get_data"}


@pytest.mark.parametrize(
    ("state", "node_input"),
    [
        (
            {},
            {
                "frame_refs": [REF_A],
                "frame_ref_steps": [_FINAL_RETRIEVAL | {"is_final_step": True}],
                "plan_revision": "rev_ran",
            },
        ),
        (
            {
                ASKS_STATE_KEY: ["Kenya's debt service"],
                ORCHESTRATOR_KEPT_ASKS_KEY: {
                    "0": {
                        "plan_revision": "rev_ran",
                        "steps": [_FINAL_RETRIEVAL | {"frame_ref": REF_A, "digest": "fetched"}],
                        "totals": [],
                        "money": [
                            {
                                "part": {"key": "part:us_oda", "spec_id": "spec_us"},
                                "shown": {"unit": {"currency": "USD", "prices": "current"}},
                            }
                        ],
                    }
                },
            },
            {"text": "no plan avoids the failure", "final": True},
        ),
    ],
    ids=["execute-event", "kept-ask"],
)
async def test_a_hand_back_recorded_without_store_pairs_registers_its_frames(
    state: dict[str, Any], node_input: dict[str, Any]
) -> None:
    """The store is then opened by the frame's pair."""
    ctx = node_ctx(state=dict(state))
    plan_done = plan_done_node(executor=ScriptedExecutor(), run_ledger=InMemoryRunLedger())

    await plan_done.run(ctx, node_input)

    assert ctx.state[ORCHESTRATOR_FRAMES_KEY] == {
        frame_id_for(REF_A): {
            "ref": REF_A,
            "view": {},
            FRAME_PLAN_STEP: _FINAL_RETRIEVAL["step_id"],
            FRAME_PLAN_REVISION: "rev_ran",
            "years_asked": True,
        }
    }
    entry = ctx.state[ORCHESTRATOR_FRAMES_KEY][frame_id_for(REF_A)]
    assert frame_store_ref(entry) == REF_A
    kept = state.get(ORCHESTRATOR_KEPT_ASKS_KEY, {}).get("0", {}).get("money", ())
    shown = ctx.state.get(ORCHESTRATOR_MONEY_SHOWN_KEY, ())
    assert [each["unit"] for each in shown] == [each["shown"]["unit"] for each in kept]


@pytest.mark.parametrize(
    ("whole", "named"),
    [(DAC_DONORS, "from official donors (DAC)"), (ALL_DONORS, "from every donor")],
    ids=["dac_donors", "all_donors"],
)
async def test_a_share_frame_is_registered_with_the_whole_its_plan_divides_by(
    decision: Callable[..., Decision], whole: dict[str, Any], named: str
) -> None:
    """`make_charts` writes the whole into the card's title."""
    plan = us_share_of_kenya_oda(decision, whole=whole, numerator=US_DONOR)
    ctx = node_ctx(state={"plan": plan.model_dump_json()})
    plan_done = plan_done_node(executor=ScriptedExecutor(), run_ledger=InMemoryRunLedger())
    node_input = {
        "frame_refs": [REF_A],
        "frame_ref_steps": [{"step_id": "share", "tool": "share_of", "is_final_step": True}],
    }

    await plan_done.run(ctx, node_input)

    assert ctx.state[ORCHESTRATOR_FRAMES_KEY][frame_id_for(REF_A)]["whole"] == named


_VALUE_AND_GROWTH = next(
    PlannerPlan.model_validate(row["plan"])
    for row in json.loads(
        (
            Path(__file__).resolve().parents[1] / "fixtures" / "plan" / "legacy_compiled_plans.json"
        ).read_text()
    )
    if row["id"] == "growth-decline-german-oda/reference"
)
_REF_GROWTH = {"spec_id": "ops_" + "2" * 32, "content_version": "cv_" + "2" * 32}


async def test_a_growth_frame_is_registered_as_the_change_of_the_value_its_plan_returns() -> None:
    """`make_charts` reads `change_of`, so the value's stat card states no change of its own."""
    ctx = node_ctx(state={"plan": _VALUE_AND_GROWTH.model_dump_json()})
    plan_done = plan_done_node(executor=ScriptedExecutor(), run_ledger=InMemoryRunLedger())
    node_input = {
        "frame_refs": [_REF_GROWTH, REF_A],
        "frame_ref_steps": [
            {"step_id": "decline", "tool": "growth", "is_final_step": True},
            {"step_id": "oda", "tool": "get_data", "is_final_step": True},
        ],
    }

    await plan_done.run(ctx, node_input)

    frames = ctx.state[ORCHESTRATOR_FRAMES_KEY]
    assert frames[frame_id_for(_REF_GROWTH)]["change_of"] == frame_id_for(REF_A)
    assert "change_of" not in frames[frame_id_for(REF_A)]
    money = plan_money(ctx.state, _VALUE_AND_GROWTH, ())
    assert ctx.state[ORCHESTRATOR_MONEY_SHOWN_KEY] == with_money((), [each.shown for each in money])

    stopped = node_ctx(state={"plan": _VALUE_AND_GROWTH.model_dump_json()})
    await plan_done.run(stopped, {"frame_refs": [], "frame_ref_steps": []})
    assert not stopped.state.get(ORCHESTRATOR_MONEY_SHOWN_KEY)


def test_a_report_names_an_added_sum_by_the_whole_it_sums(
    decision: Callable[..., Decision],
) -> None:
    """`propose_plan` adds the sum, and the user knows only the whole."""
    plan = us_share_of_kenya_oda(decision, whole=ALL_DONORS, numerator=US_DONOR, whole_of=True)
    assert [entry.sum_id for entry in plan.whole_sums] == ["all_oda_sum"]
    assert not plan.rolling_copies

    report = authored_report(
        {
            "step_id": "all_oda_sum",
            "requirement_id": "all_oda_sum",
            "message": "step all_oda_sum read no rows",
            "spec_id": "all_oda_sum",
        },
        plan,
    )

    assert report == {
        "step_id": "all_oda",
        "requirement_id": "all_oda",
        "message": "step all_oda read no rows",
        "spec_id": "all_oda_sum",
    }


@pytest.mark.parametrize("edited", [True, False], ids=["edited", "since-the-last-answer"])
async def test_a_summed_familys_total_reaches_the_agent_in_the_hand_back(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
    monkeypatch: pytest.MonkeyPatch,
    edited: bool,
) -> None:
    """The notes come after what is said of prices."""
    moved = (
        "The change to the plan moved the figures from constant 2024 US dollars to current ones."
    )
    sentence = (
        'By default, the figures for "OECD Creditor Reporting System (CRS)" are the '
        "sum of 74 indicators."
    )
    monkeypatch.setattr(answer_module, "_group_reading_sentences", lambda *a, **k: [sentence])
    shares = "The share is calculated in current prices."
    monkeypatch.setattr(execute_module, "share_prices", lambda *a: (shares,))
    if not edited:
        monkeypatch.setattr(execute_module, "moved_prices", lambda *a: (moved,))
    plan = _planner_plan(schemas=real_schemas)

    class _Repricing(_Planner):
        async def __call__(self, **kwargs: Any) -> dict[str, Any]:
            if edited:
                PRICES_MOVED_SLOT.write(kwargs["ctx"].state, [moved])
            return await super().__call__(**kwargs)

    planner = _Repricing([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    runner, model = plan_runner(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    await start_graph(runner)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan)))

    assert output_of(events, "execute")["stat_var_totals"] == [moved, shares, sentence]
    _, body = handed_back(model)
    assert body["totals"] == [moved, shares, sentence]


async def test_a_none_tool_surface_refuses_loudly_rather_than_executing_nothing(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """An approved plan must not reach a node that cannot run it without a loud failure."""
    plan = _planner_plan(schemas=real_schemas)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    runner, _ = plan_runner(pg_engine, planner)
    await start_graph(runner)
    revision = plan_revision(plan)

    with pytest.raises(RuntimeError, match="no tool surface"):
        await resume(runner, APPROVE_PAUSE, approve_answer(revision))


async def test_a_rediscovery_outcome_replans_naming_the_requirement(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """A bare retry would only reproduce the refusal."""
    plan = _planner_plan(schemas=real_schemas, bind_evidence=True)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    refusal = ToolCallResult(
        is_error=True,
        structured_content={
            "code": "upstream_version_changed",
            "retry_mode": "refresh_then_retry",
            "message": "the source's upstream version changed since this plan was approved",
        },
        text="refused",
    )
    surface = _fixture_surface(real_schemas, get_data_result=refusal)
    runner, _ = plan_runner(pg_engine, planner, tool_surface=surface)
    events = await start_graph(runner)
    revision = plan_revision(plan)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(revision))

    assert _pending_interrupt(events) == APPROVE_PAUSE
    assert planner.calls[-1]["refusal"] == {
        "kind": "rediscovery_needed",
        "step_id": "get_data",
        "tool": "get_data",
        "requirement_id": "spending",
        "spec_id": SPEC_A,
        "candidates": None,
        "refusal": {
            "code": "upstream_version_changed",
            "retry_mode": "refresh_then_retry",
            "message": "the source's upstream version changed since this plan was approved",
            "fix": {},
        },
        "also_stopped": [],
    }


async def test_a_method_choice_refusal_replans_once_then_closes_with_failed_step(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """`MAX_REPLANS` is 1."""
    plan = _planner_plan(schemas=real_schemas)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    refusal = ToolCallResult(
        is_error=True,
        structured_content={
            "code": "entity_ambiguous",
            "retry_mode": "correct_and_retry",
            "message": "more than one entity matches 'Kenya'",
            "fix": {"candidates": ["country/KEN", "country/KEN-old"]},
        },
        text="refused",
    )
    surface = _fixture_surface(real_schemas, analysis_call_result=refusal)
    executor = ScriptedExecutor()
    runner, model = plan_runner(pg_engine, planner, tool_surface=surface, executor=executor)
    events = await start_graph(runner)
    revision = plan_revision(plan)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(revision))
    assert _pending_interrupt(events) == APPROVE_PAUSE
    replanned = output_of(events, "planner")
    events = await resume(runner, APPROVE_PAUSE, approve_answer(replanned["revision"]))

    assert _pending_interrupt(events) is None
    executed = output_of(events, "execute")
    assert executed["failed_step"] == {
        "step_id": "totals",
        "tool": "aggregate",
        "code": "entity_ambiguous",
        "message": "more than one entity matches 'Kenya'",
        "retry_mode": "correct_and_retry",
        # The `fix` keeps only what the user's sentence reads.
        "fix": {},
        "disposition": "method_choice",
        "cause": "data",
        "wave_remedy": "replan",
    }
    assert executed["frame_refs"] == [REF_A]
    assert [step["digest"] for step in executed["step_summaries"]] == ["fetched"]
    _, body = handed_back(model)
    # These word the user's sentence and decide what follows, so the agent does not read them.
    hidden = ("retry_mode", "fix", "disposition", "cause", "wave_remedy")
    shown = {k: v for k, v in executed["failed_step"].items() if k not in hidden}
    assert body["failed_step"] == {**shown, "message": failure_cause("entity_ambiguous", {})}


async def test_a_stop_classified_refusal_closes_the_turn_without_spending_a_replan(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """Nothing says whether a narrower scope avoids a refusal that names no `ceiling_kind`, so it is
    a `STOP` and the turn's one replan is not spent on a guess.
    """
    plan = _planner_plan(schemas=real_schemas)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    refusal = ToolCallResult(
        is_error=True,
        structured_content={
            "code": "over_ceiling",
            "retry_mode": "correct_and_retry",
            "message": "over the coverage ceiling: too many series.",
            "fix": {"detail": "too many series"},
        },
        text="refused",
    )
    surface = _fixture_surface(real_schemas, analysis_call_result=refusal)
    runner, model = plan_runner(pg_engine, planner, tool_surface=surface)
    events = await start_graph(runner)
    revision = plan_revision(plan)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(revision))

    assert _pending_interrupt(events) is None
    executed = output_of(events, "execute")
    assert executed["failed_step"] == {
        "step_id": "totals",
        "tool": None,
        "code": "over_ceiling",
        "message": "over the coverage ceiling: too many series.",
        "retry_mode": "correct_and_retry",
        "fix": {},
        "disposition": "stop",
        "cause": "data",
        "wave_remedy": "user",
    }
    assert executed["frame_refs"] == [REF_A]
    _, body = handed_back(model)
    assert body["failed_step"] == {
        "step_id": "totals",
        "code": "over_ceiling",
        "message": failure_cause("over_ceiling", {}),
    }


async def test_a_ceiling_that_names_no_kind_closes_the_turn_without_replanning(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    plan = _planner_plan(schemas=real_schemas, bind_evidence=True)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    refusal = ToolCallResult(
        is_error=True,
        structured_content={
            "code": "over_ceiling",
            "retry_mode": "correct_and_retry",
            "message": "The request needs 2,933,000 rows. Narrow scope.window.",
            "fix": {"detail": "2,933,000 rows"},
        },
        text="refused",
    )
    surface = _fixture_surface(real_schemas, get_data_result=refusal)
    runner, model = plan_runner(pg_engine, planner, tool_surface=surface)
    events = await start_graph(runner)
    revision = plan_revision(plan)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(revision))

    assert _pending_interrupt(events) is None
    executed = output_of(events, "execute")
    assert executed["failed_step"] == {
        "step_id": "get_data",
        "tool": None,
        "code": "over_ceiling",
        "message": "The request needs 2,933,000 rows. Narrow scope.window.",
        "retry_mode": "correct_and_retry",
        "fix": {},
        "disposition": "stop",
        "cause": "data",
        "wave_remedy": "user",
    }
    _, body = handed_back(model)
    assert (body["failed_step"]["step_id"], body["failed_step"]["code"]) == (
        "get_data",
        "over_ceiling",
    )


async def test_a_refusals_remedy_reaches_the_agent_in_the_hand_back(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """`fix.remedy` is the one sentence naming what the user can do."""
    plan = _planner_plan(schemas=real_schemas, bind_evidence=True)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    remedy = "Ask about one sector."
    refusal = ToolCallResult(
        is_error=True,
        structured_content={
            "code": "over_ceiling",
            "retry_mode": "correct_and_retry",
            "message": f"The request needs too many rows. {remedy}",
            "fix": {"detail": "too many rows", "remedy": remedy},
        },
        text="refused",
    )
    surface = _fixture_surface(real_schemas, get_data_result=refusal)
    runner, model = plan_runner(pg_engine, planner, tool_surface=surface)
    await start_graph(runner)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan)))

    assert _pending_interrupt(events) is None
    assert output_of(events, "execute")["failed_step"]["remedy"] == remedy
    _, body = handed_back(model)
    assert body["failed_step"]["remedy"] == remedy


async def test_a_family_returned_unsummed_closes_the_turn_on_a_message_the_user_can_act_on(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """The `get_data` asked to sum its family declares three StatVars, so the sum did not happen,
    and the same plan would draw the same frame.
    """
    plan = _planner_plan(schemas=real_schemas, stat_vars="sum")
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    unsummed = ToolCallResult(
        is_error=False,
        structured_content=_get_data_manifest() | {"stat_var_count": 3},
        text="fetched",
    )
    surface = _fixture_surface(real_schemas, get_data_result=unsummed)
    runner, model = plan_runner(pg_engine, planner, tool_surface=surface)
    events = await start_graph(runner)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan)))

    assert _pending_interrupt(events) is None
    assert len(planner.calls) == 1
    message = (
        "The data service returned this measure's component series side by side and did "
        "not add them up, so there is no total to report."
    )
    remedy = "Ask for the component series separately, or ask for the total again later."
    executed = output_of(events, "execute")
    assert executed["failed_step"] == {
        "step_id": "get_data",
        "tool": None,
        "code": "family_not_summed",
        "message": message,
        "retry_mode": "do_not_retry",
        "fix": {},
        "disposition": "stop",
        "cause": "data",
        "wave_remedy": "user",
        "remedy": remedy,
    }
    assert executed["frame_refs"] == []
    text, body = handed_back(model)
    assert body["failed_step"] == {
        "step_id": "get_data",
        "code": "family_not_summed",
        "message": failure_cause("family_not_summed", {}),
        "remedy": remedy,
    }
    assert "distinct stat_vars" not in text


async def test_an_over_ceiling_rows_refusal_still_replans(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    plan = _planner_plan(schemas=real_schemas)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    refusal = ToolCallResult(
        is_error=True,
        structured_content={
            "code": "over_ceiling",
            "retry_mode": "correct_and_retry",
            "message": "over the coverage ceiling: too many rows. Narrow the scope and retry.",
            "fix": {"detail": "too many rows", "ceiling_kind": "rows"},
        },
        text="refused",
    )
    surface = _fixture_surface(real_schemas, analysis_call_result=refusal)
    runner, _ = plan_runner(pg_engine, planner, tool_surface=surface)
    events = await start_graph(runner)
    revision = plan_revision(plan)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(revision))

    assert _pending_interrupt(events) == APPROVE_PAUSE
    assert len(planner.calls) == 2
    assert planner.calls[-1]["refusal"]["code"] == "over_ceiling"


_REBOUND = (EvidenceIssueCode.STAT_VAR_MEMBERSHIP_DRIFT, Severity.ERROR)
_UNCONFIRMED = (EvidenceIssueCode.STAT_VAR_MEMBERSHIP_DRIFT, Severity.WARNING)
_SHORT = (EvidenceIssueCode.COVERAGE_GAPS, Severity.ERROR)


type _StopSpec = Sequence[tuple[EvidenceIssueCode, Severity]] | None


def _stop(revision: str, step_id: str, spec: _StopSpec) -> Refused:
    if spec is None:
        return Refused(
            revision=revision,
            refusal=RefusalKind.STEP_REFUSED,
            detail="'get_data' refused: member_not_resolvable",
            step_id=step_id,
            payload=ToolFailure(
                code="member_not_resolvable",
                message="the definition mints no dataset",
                retry_mode="do_not_retry",
            ),
        )
    return Refused(
        revision=revision,
        refusal=RefusalKind.REQUIREMENT_UNMET,
        detail=f"requirement {step_id!r} is not met by what 'get_data' returned",
        step_id=step_id,
        requirement_id=step_id,
        issues=tuple(
            EvidenceIssue(
                code=code,
                severity=severity,
                requirement_id=step_id,
                detail=f"{code.value} on {step_id}",
            )
            for code, severity in spec
        ),
    )


@pytest.mark.parametrize(
    ("primary", "also", "closed_on", "wave_remedy"),
    [
        ((_REBOUND,), (), "stat_var_membership_drift", "user"),
        ((_REBOUND, _UNCONFIRMED), ((_SHORT,),), "stat_var_membership_drift", "user"),
        (None, ((_SHORT,),), None, None),
        (None, (None,), "member_not_resolvable", "replan"),
    ],
    ids=[
        "binding-rebound",
        "binding-rebound-beside-a-replannable-stop",
        "tool-stop-beside-a-replannable-stop",
        "tool-stops",
    ],
)
async def test_a_wave_of_dead_ends_closes_the_turn(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
    monkeypatch: pytest.MonkeyPatch,
    primary: _StopSpec,
    also: tuple[_StopSpec, ...],
    closed_on: str | None,
    wave_remedy: str | None,
) -> None:
    """A tool's `STOP` refusal is a dead end. A binding that fails the same way for every search is
    the user's, however the rest of its wave fails.
    """
    plan = _planner_plan(schemas=real_schemas)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])

    async def _stub_wave(drafted_plan: Any, **_kwargs: Any) -> Any:
        revision = plan_revision(drafted_plan)
        siblings = tuple(_stop(revision, f"sibling_{n}", spec) for n, spec in enumerate(also))
        stop = _stop(revision, "get_data", primary)
        return drafted_plan, stop.model_copy(update={"also_stopped": siblings})

    monkeypatch.setattr("harness.graph.nodes.execute.execute_approved_plan", _stub_wave)
    runner, _ = plan_runner(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    await start_graph(runner)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan)))

    assert len(planner.calls) == (2 if closed_on is None else 1)
    if closed_on is None:
        assert _pending_interrupt(events) == APPROVE_PAUSE
        return
    assert _pending_interrupt(events) is None
    failed = output_of(events, "execute")["failed_step"]
    assert failed["code"] == closed_on
    assert failed["wave_remedy"] == wave_remedy


@pytest.mark.parametrize(
    ("retryable", "beside", "wave_remedy"),
    [
        (True, False, "wait"),
        (False, False, "system"),
        (True, True, "wait"),
    ],
    ids=["retryable", "permanent", "retryable-beside-a-replannable-stop"],
)
async def test_a_transport_stop_closes_the_turn_without_a_replan(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
    monkeypatch: pytest.MonkeyPatch,
    retryable: bool,
    beside: bool,
    wave_remedy: str,
) -> None:
    """A new draft would not get past it: the executor has spent its retries on a retryable one, and
    nothing gets past a permanent one. It decides the wave even beside a stop a replan could fix.
    """
    plan = _planner_plan(schemas=real_schemas)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])

    async def _stub_wave(drafted_plan: Any, **_kwargs: Any) -> Any:
        revision = plan_revision(drafted_plan)
        stop = Refused(
            revision=revision,
            refusal=RefusalKind.TRANSPORT_FAILED,
            detail="could not call 'get_data'",
            step_id="get_data",
            retryable=retryable,
        )
        if beside:
            stop = stop.model_copy(
                update={"also_stopped": (_stop(revision, "sibling", (_SHORT,)),)}
            )
        return drafted_plan, stop

    monkeypatch.setattr("harness.graph.nodes.execute.execute_approved_plan", _stub_wave)
    runner, _ = plan_runner(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    await start_graph(runner)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan)))

    assert len(planner.calls) == 1
    assert _pending_interrupt(events) is None
    failed = output_of(events, "execute")["failed_step"]
    assert failed["step_id"] == "get_data"
    assert failed["wave_remedy"] == wave_remedy


async def test_an_approval_stored_over_accept_provider_difference_offers_the_card_again(
    pg_engine: AsyncEngine, decision: Callable[..., Decision], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`accept_provider_difference` left the plan, so the stored plan reads as awaiting approval."""
    plan = us_share_of_kenya_oda(decision, whole=DAC_DONORS, numerator=US_DONOR)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    surface = _CallRecordingSurface(ScriptedSurface())
    runner, _ = plan_runner(pg_engine, planner, tool_surface=surface)
    await start_graph(runner)
    decide = approve_module.decide

    def stored_with_the_field(ctx: Any, answer: dict[str, Any], *, early_mints: Any) -> Any:
        routed = decide(ctx, answer, early_mints=early_mints)
        stored = json.loads(ctx.state["plan"])
        (share,) = [r for r in stored["evidence_requirements"] if r["kind"] == "share_of"]
        share["accept_provider_difference"] = True
        ctx.state["plan"] = json.dumps(stored)
        return routed

    monkeypatch.setattr(approve_module, "decide", stored_with_the_field)

    events = await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan)))

    assert _pending_interrupt(events) == APPROVE_PAUSE
    offered = output_of(events, "execute")
    assert offered["revision"] == plan_revision(plan)
    assert surface.calls == []
    held = PlannerPlan.model_validate_json(_session_state(runner)["plan"])
    assert (held.status, held.approved_revision, held.approved_at) == (
        PlanStatus.PENDING_APPROVAL,
        None,
        None,
    )


async def test_a_not_approved_outcome_raises_instead_of_replanning(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `approve` node let an unapproved plan through, and replanning would loop on that defect.
    `approve` cannot produce this, so the outcome is stubbed.
    """
    plan = _planner_plan(schemas=real_schemas)
    planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])

    async def _stub_not_approved(
        drafted_plan: Any, *, surface: Any, max_concurrent_steps: int = 4, **_kwargs: Any
    ) -> Any:
        del surface, max_concurrent_steps
        return drafted_plan, Refused(
            revision=plan_revision(drafted_plan),
            refusal=RefusalKind.NOT_APPROVED,
            detail="this plan is approved, not approved; nothing runs",
        )

    monkeypatch.setattr("harness.graph.nodes.execute.execute_approved_plan", _stub_not_approved)
    runner, _ = plan_runner(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    await start_graph(runner)
    revision = plan_revision(plan)

    with pytest.raises(RuntimeError, match="not_approved"):
        await resume(runner, APPROVE_PAUSE, approve_answer(revision))


def test_a_refused_stop_that_read_a_source_names_it_in_the_replan_payload() -> None:
    refused = Refused(
        revision="rev1",
        refusal=RefusalKind.REQUIREMENT_UNMET,
        detail="requirement not met",
        step_id="totals",
        spec_id=SPEC_A,
    )

    assert _replan_refusal(refused, origins={})["spec_id"] == SPEC_A
    payload = _replan_refusal(
        refused.model_copy(update={"also_stopped": (refused,)}), origins={SPEC_A: SPEC_B}
    )
    assert payload["spec_id"] == SPEC_B
    assert [stop["spec_id"] for stop in payload["also_stopped"]] == [SPEC_B]


def test_a_rediscovery_stop_names_the_spec_it_read_whatever_the_origins() -> None:
    """Only a `Refused` stop maps a windowed copy to its origin."""
    rediscovery = RediscoveryNeeded(
        revision="rev1",
        step_id="totals",
        tool=ToolId(server="data-mcp", name="get_data"),
        requirement_id="totals",
        spec_id=SPEC_A,
        refusal=ToolFailure(
            code="definition_not_held", message="gone", retry_mode="correct_and_retry"
        ),
        completed=(),
    )

    payload = _replan_refusal(rediscovery, origins={SPEC_A: SPEC_B})

    assert payload["spec_id"] == SPEC_A


def test_a_stop_is_logged_by_its_step_and_codes_alone(caplog: pytest.LogCaptureFixture) -> None:
    issues = tuple(
        EvidenceIssue(
            code=code, severity=severity, requirement_id="aid", detail="words of the user"
        )
        for code, severity in (
            (EvidenceIssueCode.SOURCE_DRIFT, Severity.ERROR),
            (EvidenceIssueCode.COVERAGE_GAPS, Severity.WARNING),
        )
    )
    with caplog.at_level("WARNING", logger="harness.graph.nodes.execute"):
        _log_stop(
            Refused(
                revision="rev1",
                run_id="run_1",
                refusal=RefusalKind.REQUIREMENT_UNMET,
                detail="words of the user",
                step_id="r1",
                issues=issues,
            )
        )

    assert [record.getMessage() for record in caplog.records] == [
        "execute: run run_1 stopped at step r1 with requirement_unmet, source_drift"
    ]


def test_the_replan_refusal_and_failed_step_maps_cover_every_outcome_kind() -> None:
    method_choice = MethodChoiceNeeded(
        revision="rev1",
        step_id="totals",
        tool=ToolId(server="analysis-mcp", name="aggregate"),
        code="entity_ambiguous",
        candidates=["country/KEN", "country/KEN-old"],
        refusal=ToolFailure(
            code="entity_ambiguous", message="ambiguous", retry_mode="correct_and_retry"
        ),
        completed=(),
    )
    assert _replan_refusal(method_choice, origins={}) == {
        "kind": "method_choice_needed",
        "step_id": "totals",
        "tool": "aggregate",
        "code": "entity_ambiguous",
        "candidates": ["country/KEN", "country/KEN-old"],
        "refusal": {
            "code": "entity_ambiguous",
            "message": "ambiguous",
            "retry_mode": "correct_and_retry",
            "fix": {},
        },
        "also_stopped": [],
    }
    assert _failed_step(method_choice) == {
        "step_id": "totals",
        "tool": "aggregate",
        "code": "entity_ambiguous",
        "message": "ambiguous",
        "retry_mode": "correct_and_retry",
        "fix": {},
        "disposition": "method_choice",
        "cause": "data",
        "wave_remedy": "replan",
    }

    rediscovery = RediscoveryNeeded(
        revision="rev1",
        step_id="get_data",
        tool=ToolId(server="data-mcp", name="get_data"),
        requirement_id="spending",
        spec_id=SPEC_A,
        refusal=ToolFailure(
            code="upstream_version_changed",
            message="the source moved",
            retry_mode="refresh_then_retry",
        ),
        completed=(),
    )
    assert _replan_refusal(rediscovery, origins={}) == {
        "kind": "rediscovery_needed",
        "step_id": "get_data",
        "tool": "get_data",
        "requirement_id": "spending",
        "spec_id": SPEC_A,
        "candidates": None,
        "refusal": {
            "code": "upstream_version_changed",
            "message": "the source moved",
            "retry_mode": "refresh_then_retry",
            "fix": {},
        },
        "also_stopped": [],
    }
    assert _failed_step(rediscovery) == {
        "step_id": "get_data",
        "tool": "get_data",
        "code": "rediscovery_needed",
        "message": "the source moved",
        "retry_mode": "refresh_then_retry",
        "fix": {},
        "disposition": "rediscover",
        "cause": "data",
        "wave_remedy": "replan",
    }

    refused = Refused(
        revision="rev1",
        refusal=RefusalKind.EMPTY_ANSWER,
        detail="no rows matched",
        step_id="totals",
    )
    assert _replan_refusal(refused, origins={}) == {
        "kind": "refused",
        "refusal": "empty_answer",
        "detail": "no rows matched",
        "step_id": "totals",
        "requirement_id": None,
        "issues": [],
        "also_stopped": [],
    }
    failed = _failed_step(refused)
    assert (failed["step_id"], failed["tool"], failed["code"]) == ("totals", None, "empty_answer")
    assert "no rows matched" not in failed["message"]

    refused_with_payload = Refused(
        revision="rev1",
        refusal=RefusalKind.STEP_REFUSED,
        detail="'aggregate' refused: refused",
        step_id="totals",
        payload=ToolFailure(
            code="over_ceiling",
            message="over the coverage ceiling: too many series",
            retry_mode="correct_and_retry",
        ),
    )
    assert _failed_step(refused_with_payload) == {
        "step_id": "totals",
        "tool": None,
        "code": "over_ceiling",
        "message": "over the coverage ceiling: too many series",
        "retry_mode": "correct_and_retry",
        "fix": {},
        "disposition": "stop",
        "cause": "data",
        "wave_remedy": "user",
    }

    # The code and detail come from the ERROR issues, which say which check failed. A `WARNING`
    # beside them is left out.
    refused_with_issues = Refused(
        revision="rev1",
        refusal=RefusalKind.REQUIREMENT_UNMET,
        detail="requirement 'req_gdp' is not met by what 'get_data' returned",
        step_id="fetch_gdp",
        requirement_id="req_gdp",
        issues=(
            EvidenceIssue(
                code=EvidenceIssueCode.SOURCE_UNVERIFIED,
                severity=Severity.WARNING,
                requirement_id="req_gdp",
                detail="the source states no provenance",
            ),
            EvidenceIssue(
                code=EvidenceIssueCode.SOURCE_PIN_MISMATCH,
                severity=Severity.ERROR,
                requirement_id="req_gdp",
                detail="the requirement pins 'spec_a', the source found is 'spec_b'",
                found="spec_b",
                required="spec_a",
            ),
        ),
    )
    assert _failed_step(refused_with_issues) == {
        "step_id": "fetch_gdp",
        "tool": None,
        "code": "source_pin_mismatch",
        "message": "the requirement pins 'spec_a', the source found is 'spec_b'",
        "cause": "data",
        "wave_remedy": "user",
    }

    refused_with_only_warnings = Refused(
        revision="rev1",
        refusal=RefusalKind.REQUIREMENT_UNMET,
        detail="requirement 'req_gdp' is not met by what 'get_data' returned",
        step_id="fetch_gdp",
        requirement_id="req_gdp",
        issues=(
            EvidenceIssue(
                code=EvidenceIssueCode.SOURCE_UNVERIFIED,
                severity=Severity.WARNING,
                requirement_id="req_gdp",
                detail="the source states no provenance",
            ),
        ),
    )
    assert _failed_step(refused_with_only_warnings) == {
        "step_id": "fetch_gdp",
        "tool": None,
        "code": "source_unverified",
        "message": "the source states no provenance",
        "cause": "data",
        "wave_remedy": "replan",
    }

    # The code alone says only that the names could not be resolved.
    refused_names_missing = Refused(
        revision="rev1",
        refusal=RefusalKind.REQUIREMENT_UNMET,
        detail="requirement 'donor_oda' is not met by what 'get_data' returned",
        step_id="donor_oda",
        requirement_id="donor_oda",
        issues=tuple(
            EvidenceIssue(
                code=EvidenceIssueCode.ENTITY_MISSING,
                severity=Severity.ERROR,
                requirement_id="donor_oda",
                detail=f"the source resolves no entity named {name!r}",
                required=name,
            )
            for name in ("United States", "Germany")
        ),
    )
    names_missing = _failed_step(refused_names_missing)
    assert names_missing.pop("remedy") == ISSUE_REMEDIES[EvidenceIssueCode.ENTITY_MISSING]
    assert names_missing == {
        "step_id": "donor_oda",
        "tool": None,
        "code": "entity_missing",
        "message": "the source resolves no entity named 'United States'; the source "
        "resolves no entity named 'Germany'",
        "cause": "data",
        "wave_remedy": "user",
    }


_GET_DATA = ToolId(server="data-mcp", name="get_data")


def _with_a_second_rolling_reader(decision: Callable[..., Decision]) -> PlannerPlan:
    plan = stored_split_plan(decision)
    window = RollingWindow(
        window_start=RelativePeriod(offset=-3), window_end=RelativePeriod(offset=0)
    )
    last_three = GrowthRequirement(
        id="last_three", input_id="debt", window_start=2021, window_end=2024, rolling=window
    )
    draft = split_draft(decision)
    split = with_authored_requirements(draft, [*authored(draft).evidence_requirements, last_three])
    assert split.requirement("last_three").input_id == "debt_history"  # type: ignore[union-attr]
    assert plan.translation is not None and plan.workflow is not None
    (growth,) = [step for step in plan.workflow.steps if step.id == "last_five"]
    return split.with_translation(
        translation=plan.translation.model_copy(
            update={
                "operations": (
                    *plan.translation.operations,
                    GrowthOperation(
                        id="last_three",
                        requirement_id="last_three",
                        input="debt_history",
                        window_start=2021,
                        window_end=2024,
                        rolling=window,
                    ),
                ),
                "terminal": (*plan.translation.terminal, "last_three"),
            }
        ),
        workflow=plan.workflow.model_copy(
            update={
                "steps": (
                    *plan.workflow.steps,
                    growth.model_copy(update={"id": "last_three", "operation_id": "last_three"}),
                ),
                "terminal_steps": (*plan.workflow.terminal_steps, "last_three"),
            }
        ),
    )


_ROLLED_START = Refused(
    revision="rev1",
    refusal=RefusalKind.ROLLING_WINDOW_OUTSIDE_DATASET,
    detail=(
        "step 'last_five' would start in 1995, counted from 2023, before 2000, "
        f"the first year {SPEC_DEBT_HISTORY} holds"
    ),
    step_id="last_five",
    requirement_id="debt_history",
    payload=ToolFailure(
        code="rolling_window_outside_dataset",
        message="The data for external debt service paid starts in 2000.",
        retry_mode="do_not_retry",
    ),
)
_REDISCOVERY = RediscoveryNeeded(
    revision="rev1",
    step_id="debt_history",
    tool=_GET_DATA,
    requirement_id="debt_history",
    spec_id=SPEC_DEBT_HISTORY,
    refusal=ToolFailure(
        code="upstream_version_changed", message="", retry_mode="refresh_then_retry"
    ),
    completed=(),
)
_CAPABILITY = Refused(
    revision="rev1",
    refusal=RefusalKind.STEP_REFUSED,
    detail="'get_data' refused: capability_unavailable",
    step_id="debt_history",
    requirement_id="debt_history",
    payload=ToolFailure(
        code="capability_unavailable",
        message="this deployment cannot read debt_history's window",
        retry_mode="do_not_retry",
    ),
)


@pytest.mark.parametrize(
    ("stop", "second_reader", "ids", "failed", "unavailable"),
    [
        pytest.param(
            _ROLLED_START,
            False,
            ("last_five", "debt"),
            {"last_five": "last_five"},
            {},
            id="rolled-start-before-the-copy",
        ),
        pytest.param(
            _ROLLED_START,
            True,
            ("last_five", "debt"),
            {"last_five": "last_five"},
            {},
            id="rolled-start-beside-a-second-reader",
        ),
        pytest.param(
            _REDISCOVERY,
            False,
            ("debt", "debt"),
            {"last_five": "last_five"},
            {},
            id="copy-retrieval-needs-rediscovery",
        ),
        pytest.param(
            _REDISCOVERY,
            True,
            ("debt", "debt"),
            {"last_five": "last_five", "last_three": "last_three"},
            {},
            id="copy-retrieval-read-by-two-rolling-steps",
        ),
        pytest.param(
            _CAPABILITY,
            False,
            ("debt", "debt"),
            {"last_five": "last_five"},
            {SPEC_DEBT_HISTORY: "this deployment cannot read debt's window"},
            id="copy-retrieval-capability-unavailable",
        ),
    ],
)
async def test_a_stop_on_a_copy_names_the_requirement_the_model_wrote(
    decision: Callable[..., Decision],
    stop: Refused | RediscoveryNeeded,
    second_reader: bool,
    ids: tuple[str, str],
    failed: dict[str, str],
    unavailable: dict[str, str],
) -> None:
    """The copy `debt_history` is read by `last_five` and `last_three`, so the stop lands on them,
    while `debt` ran on its pin and feeds `total`.

    A capability the copy's retrieval lacks leaves `debt`'s pin available.
    """
    plan = stored_split_plan(decision)
    readers = ["last_five"]
    if second_reader:
        plan = _with_a_second_rolling_reader(decision)
        readers.append("last_three")
    plan = PlannerPlan.model_validate(
        {
            **plan.model_dump(),
            "asks": ["debt service each year", *(f"its change, {step}" for step in readers)],
            "answered": [
                {"ask": 0, "outputs": ["total"]},
                *({"ask": n, "outputs": [step]} for n, step in enumerate(readers, start=1)),
            ],
        }
    )

    refusal = _planner_refusal(stop, plan=plan, origins={})
    ctx = node_ctx(state={"plan": plan.model_dump_json()})
    plan_done = plan_done_node(executor=ScriptedExecutor(), run_ledger=InMemoryRunLedger())
    node_input = {"frame_refs": [], "frame_ref_steps": [], "failed_step": _failed_step(stop)}
    handed = (await plan_done.run(ctx, node_input)).output

    assert (refusal["step_id"], refusal["requirement_id"]) == ids
    assert "debt_history" not in json.dumps(refusal)
    assert "debt_history" not in json.dumps(handed)
    (record,) = ctx.state[ORCHESTRATOR_PLAN_RECORDS_KEY]
    assert [step["id"] for step in record["steps"] if step["failed"]] == list(
        dict.fromkeys(failed.values())
    )
    assert handed["answers"] == "plan"
    result = handed["body"]
    assert result["failed_step"]["step_id"] == "last_five"
    assert [
        (entry["step"], entry["status"], entry.get("failed_at"))
        for ask in result["asks"]
        for entry in ask["answered_by"]
    ] == [
        ("total", "not_run", None),
        *(
            (step, "failed", failed[step]) if step in failed else (step, "not_run", None)
            for step in readers
        ),
    ]
    assert ctx.state[ORCHESTRATOR_UNAVAILABLE_KEY] == unavailable


def test_a_step_with_its_own_stop_is_told_by_it_and_not_by_the_step_it_reads(
    decision: Callable[..., Decision],
) -> None:
    plan = _with_a_second_rolling_reader(decision)
    assert plan.workflow is not None
    reader = next(step for step in plan.workflow.steps if step.bindings)
    read = next(iter(reader.bindings.values())).from_step
    stops = [{"step_id": read, "code": "first"}, {"step_id": reader.id, "code": "second"}]

    told = _stopped_steps(plan, stops)

    assert [told[step].stop["code"] for step in (read, reader.id)] == ["first", "second"]


async def test_each_failed_ask_is_told_its_own_stop(decision: Callable[..., Decision]) -> None:
    """The agent is offered no other series in place of either."""
    plan = _with_a_second_rolling_reader(decision)
    asks = ["the total", "the change over five years", "the change over three years"]
    outputs = ["total", "last_five", "last_three"]
    plan = PlannerPlan.model_validate(
        {
            **plan.model_dump(),
            "asks": asks,
            "answered": [{"ask": n, "outputs": [step]} for n, step in enumerate(outputs)],
        }
    )
    codes = {"last_five": "growth_gap_year", "last_three": "left_out_member_absent"}
    first, second = (
        _CAPABILITY.model_copy(
            update={
                "step_id": step,
                "payload": ToolFailure(code=code, message="", retry_mode="do_not_retry"),
            }
        )
        for step, code in codes.items()
    )
    stop = first.model_copy(update={"also_stopped": (second,)})
    frame = {"spec_id": "ops_" + "3" * 32, "content_version": "ocv_" + "1" * 32}
    plan_done = plan_done_node(executor=ScriptedExecutor(), run_ledger=InMemoryRunLedger())

    handed = (
        await plan_done.run(
            node_ctx(state={"plan": plan.model_dump_json()}),
            {
                "frame_refs": [frame],
                "frame_ref_steps": [
                    {
                        "step_id": "total",
                        "tool": "aggregate",
                        "store_ref": frame,
                        "is_final_step": True,
                    }
                ],
                "plan_revision": plan_revision(plan),
                "failed_step": _failed_step(stop),
                "stops": _each_stop(stop),
            },
        )
    ).output

    entries = [entry for ask in handed["body"]["asks"] for entry in ask["answered_by"]]
    assert [(entry["step"], entry.get("code")) for entry in entries] == [
        ("total", None),
        *codes.items(),
    ]
    for ask, code in zip(asks[1:], codes.values(), strict=True):
        assert f"What stopped {json.dumps(ask)}: {failure_cause(code)}" in handed["text"]
    assert _REST_UNANSWERED in handed["text"]
    assert "retrievable on their own with fetch" not in handed["text"]


def test_a_stop_on_a_copy_renames_it_only_where_a_field_names_a_step(
    decision: Callable[..., Decision],
) -> None:
    """A ref in the tool's `fix` keeps its text, though it ends in the copy's id."""
    plan = stored_split_plan(decision)
    stop = RediscoveryNeeded(
        revision="rev1",
        step_id="debt_history",
        tool=_GET_DATA,
        requirement_id="debt_history",
        spec_id=SPEC_DEBT_HISTORY,
        refusal=ToolFailure(
            code="upstream_version_changed",
            message="debt_history needs its source found again",
            retry_mode="refresh_then_retry",
            fix={"topic": "debt_history", "path": "dc/topic/debt_history"},
        ),
        completed=(),
    )

    refusal = _planner_refusal(stop, plan=plan, origins={})

    assert (refusal["step_id"], refusal["requirement_id"]) == ("debt", "debt")
    assert refusal["refusal"]["message"] == "debt needs its source found again"
    assert refusal["refusal"]["fix"] == {"topic": "debt_history", "path": "dc/topic/debt_history"}


def test_a_window_short_gap_on_a_copy_names_the_origin_and_the_years_its_retrieval_requested(
    decision: Callable[..., Decision], source: Callable[..., SelectedSource]
) -> None:
    """The copy keeps its origin's stated 2015-2024 but is retrieved from the dataset's first year."""
    plan = stored_split_plan(decision)
    copy = plan.requirement("debt_history")
    assert isinstance(copy, DatasetRequirement)
    retrieved = source(
        spec_id=SPEC_DEBT_HISTORY,
        coverage_window=Period(start=FIRST_YEAR, end=2023),
        identity={"stat_var": "DebtServicePaid", "requested_window": open_window(FIRST_YEAR)},
    )
    findings = check_evidence(
        copy.model_copy(update={"coverage": Coverage(on_missing="fail")}),
        evidence_from_source(retrieved),
    )
    stop = Refused(
        revision="rev1",
        refusal=RefusalKind.REQUIREMENT_UNMET,
        detail="requirement 'debt_history' is not met by what 'get_data' returned",
        step_id="debt_history",
        requirement_id="debt_history",
        issues=tuple(findings),
    )

    refusal = _planner_refusal(stop, plan=plan, origins={})

    (gap,) = [issue for issue in refusal["issues"] if issue["code"] == "window_short"]
    assert set(gap) == {"code", "severity", "requirement_id", "detail", "found", "required"}
    assert gap["requirement_id"] == "debt"
    assert gap["detail"] == (
        "the source covers 2000-2023, the requirement asks for 2015-2024, "
        "and its retrieval requests every year from 2000"
    )
    assert "debt_history" not in json.dumps(refusal)


@pytest.mark.parametrize("kind", list(RefusalKind))
def test_a_stop_no_tool_refused_reaches_the_orchestrator_by_its_kind_alone(
    kind: RefusalKind,
) -> None:
    """The detail can name literal spec ids."""
    detail = f"the run failed before it came to an outcome: store {'ops_' + 'd' * 32} refused"
    refused = Refused(revision="rev1", refusal=kind, detail=detail, run_id="run_1")

    failed = _failed_step(refused)

    assert failed["code"] == kind.value
    assert failed["message"]
    assert "ops_" not in json.dumps(failed)


def test_a_quotients_replan_refusal_names_its_step_by_op_alone() -> None:
    """The payload is stored in the turn cursor, which another release can resume and show its
    planner whole, so it has no verb.
    """
    quotient = MethodChoiceNeeded(
        revision="rev1",
        step_id="per_person",
        tool=ToolId(server="analysis-mcp", name="share_of"),
        code="cross_frame_unit_unbound",
        candidates=None,
        refusal=ToolFailure(
            code="cross_frame_unit_unbound", message="no unit", retry_mode="correct_and_retry"
        ),
        completed=(),
    )

    stored = json.dumps(_replan_refusal(quotient, origins={}))

    assert stored == json.dumps(
        {
            "kind": "method_choice_needed",
            "step_id": "per_person",
            "tool": "share_of",
            "code": "cross_frame_unit_unbound",
            "candidates": None,
            "refusal": {
                "code": "cross_frame_unit_unbound",
                "message": "no unit",
                "retry_mode": "correct_and_retry",
                "fix": {},
            },
            "also_stopped": [],
        }
    )


def test_replan_refusal_names_every_sibling_a_wave_surfaced() -> None:
    """`also_stopped` is empty when the wave surfaced one outcome."""
    sibling = RediscoveryNeeded(
        revision="rev1",
        step_id="fetch_population",
        tool=ToolId(server="data-mcp", name="get_data"),
        requirement_id="population",
        spec_id=SPEC_A,
        refusal=ToolFailure(
            code="upstream_version_changed",
            message="the population source moved too",
            retry_mode="refresh_then_retry",
        ),
        completed=(),
    )
    primary = RediscoveryNeeded(
        revision="rev1",
        step_id="get_data",
        tool=ToolId(server="data-mcp", name="get_data"),
        requirement_id="spending",
        spec_id=SPEC_A,
        refusal=ToolFailure(
            code="upstream_version_changed",
            message="the source moved",
            retry_mode="refresh_then_retry",
        ),
        completed=(),
        also_stopped=(sibling,),
    )

    payload = _replan_refusal(primary, origins={})

    assert payload["also_stopped"] == [
        {
            "kind": "rediscovery_needed",
            "step_id": "fetch_population",
            "tool": "get_data",
            "requirement_id": "population",
            "spec_id": SPEC_A,
            "candidates": None,
            "refusal": {
                "code": "upstream_version_changed",
                "message": "the population source moved too",
                "retry_mode": "refresh_then_retry",
                "fix": {},
            },
        }
    ]
    assert _replan_refusal(sibling, origins={})["also_stopped"] == []


def test_a_stale_reason_for_another_dataset_omits_a_spec_id_search_did_not_name() -> None:
    part = {"status": "definite"}
    unnamed = PartNotResolvedError(PartFault.ANOTHER_DATASET, part=part)
    named = PartNotResolvedError(PartFault.ANOTHER_DATASET, part=part, answered="spec_x")
    assert stale_reason(unnamed) == "Search now resolves it to another dataset"
    assert stale_reason(named) == "Search now resolves it to another dataset (spec_x)"


@pytest.mark.parametrize(
    ("exact_codes", "kept"), [(frozenset({"DT.ODA.ALLD.CD"}), True), (frozenset(), False)]
)
def test_a_repinned_requirement_keeps_its_series_code_only_where_the_new_dataset_is_it(
    exact_codes: frozenset[str], kept: bool
) -> None:
    stated = DatasetRequirement(
        id="aid",
        decision_ids=["window"],
        measure="aid",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2015, end=2024),
        source="World Bank",
        source_ref="provenance/WorldBank",
        source_exclude=True,
        source_code="DT.ODA.ALLD.CD",
        source_spec_id="spec_" + "a" * 32,
    )

    moved = repinned(stated, "spec_" + "b" * 32, exact_codes)

    assert (moved.source_spec_id, moved.source, moved.source_ref) == (
        "spec_" + "b" * 32,
        None,
        None,
    )
    assert moved.source_exclude is False
    assert moved.source_code == ("DT.ODA.ALLD.CD" if kept else None)


class _EarlySends:
    """Answers `outcome`, raises it, or waits on `hold` first when one is set."""

    def __init__(self, outcome: str | Exception = "ok", *, hold: asyncio.Event | None = None):
        self.outcome = outcome
        self.hold = hold
        self.sent: list[dict[str, Any]] = []
        self.cancelled = 0

    async def __call__(self, args: dict[str, Any]) -> str:
        self.sent.append(args)
        if self.hold is not None:
            try:
                await self.hold.wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


async def test_each_card_offered_starts_its_retrievals_once_with_the_arguments_execution_sends(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
) -> None:
    """A re-offer of a card starts nothing."""
    plan_v1 = _planner_plan(question="kenya debt", schemas=real_schemas, stat_vars="sum")
    plan_v2 = _planner_plan(question="kenya debt, revised", schemas=real_schemas, stat_vars="sum")
    planner = _Planner(
        [
            {"plan": plan_v1.model_dump(mode="json"), "summary": {}},
            {"plan": plan_v2.model_dump(mode="json"), "summary": {}},
        ]
    )
    sends = _EarlySends()
    surface = _CallRecordingSurface(_fixture_surface(real_schemas))
    runner, _ = plan_runner(
        pg_engine,
        planner,
        tool_surface=surface,
        early_mints=EarlyMints(send=sends, max_concurrent=4, settle_s=3.0),
    )

    await start_graph(runner)
    await asyncio.sleep(0)
    assert sends.sent == [{"spec_id": SPEC_A, "stat_vars": "sum"}]

    events = await resume(runner, APPROVE_PAUSE, approve_answer("not-a-real-revision"))
    await asyncio.sleep(0)
    revision_2 = output_of(events, "planner")["revision"]
    assert len(sends.sent) == 2

    # An answer naming the superseded card offers the same card again.
    await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan_v1)))
    await asyncio.sleep(0)
    assert len(sends.sent) == 2

    await resume(runner, APPROVE_PAUSE, approve_answer(revision_2))
    assert [args for tool, args in surface.calls if tool == "get_data"] == sends.sent[1:]


@pytest.mark.parametrize(
    ("outcome", "logged"),
    [
        ("declined", "outcome=declined"),
        (RuntimeError("apis unreachable"), "outcome=error:RuntimeError"),
    ],
    ids=["declined", "raised"],
)
async def test_an_early_mint_that_fails_is_logged_and_leaves_the_card_and_plan_alone(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
    caplog: pytest.LogCaptureFixture,
    outcome: str | Exception,
    logged: str,
) -> None:
    plan = _planner_plan(schemas=real_schemas)

    async def card(early_mints: EarlyMints | None) -> tuple[Any, Any, str | None]:
        planner = _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
        runner, _ = plan_runner(
            pg_engine,
            planner,
            early_mints=early_mints,
            conversation_id="conv_early" if early_mints is not None else "conv_none",
        )
        events = await start_graph(runner)
        await asyncio.sleep(0)
        return (
            output_of(events, "planner"),
            _session_state(runner)["plan"],
            _pending_interrupt(events),
        )

    sends = _EarlySends(outcome)
    with caplog.at_level("INFO", logger="harness.pipeline.early_mint"):
        offered = await card(EarlyMints(send=sends, max_concurrent=4, settle_s=3.0))

    assert offered == await card(None)
    assert offered[2] == APPROVE_PAUSE
    (line,) = [r.getMessage() for r in caplog.records if r.name == "harness.pipeline.early_mint"]
    assert f"spec_id={SPEC_A}" in line
    assert f"plan_revision={plan_revision(plan)}" in line
    assert logged in line
    assert "elapsed_s=" in line


async def test_a_call_unsent_at_one_stream_end_logs_one_line_with_its_own_elapsed_time(
    real_schemas: list[ToolSchema], caplog: pytest.LogCaptureFixture
) -> None:
    """It logs nothing more when it ends."""
    hold = asyncio.Event()
    sends = _EarlySends(hold=hold)
    now = [100.0]
    early = EarlyMints(send=sends, max_concurrent=4, settle_s=0.01, clock=lambda: now[0])
    early.offer(_planner_plan(schemas=real_schemas))

    with caplog.at_level("INFO", logger="harness.pipeline.early_mint"):
        now[0] = 102.5
        await early.settle()
        await early.settle()
        now[0] = 109.0
        hold.set()
        await asyncio.gather(*early._tasks)

    (line,) = [r.getMessage() for r in caplog.records if r.name == "harness.pipeline.early_mint"]
    assert "outcome=unsent_at_stream_end" in line
    assert "elapsed_s=2.50" in line


async def test_a_cards_early_calls_go_out_no_more_than_the_cap_at_once(
    real_schemas: list[ToolSchema],
) -> None:
    wide = _with_retrievals(_planner_plan(schemas=real_schemas), 3)
    hold = asyncio.Event()
    sends = _EarlySends(hold=hold)
    early = EarlyMints(send=sends, max_concurrent=2, settle_s=3.0)

    early.offer(wide)
    for _ in range(5):
        await asyncio.sleep(0)
    assert len(sends.sent) == 2

    hold.set()
    await asyncio.gather(*early._tasks)
    assert len(sends.sent) == 3


def _with_retrievals(plan: Any, count: int) -> Any:
    assert plan.workflow is not None
    (retrieval,) = [step for step in plan.workflow.steps if step.tool == _GET_DATA]
    return plan.model_copy(
        update={"workflow": plan.workflow.model_copy(update={"steps": (retrieval,) * count})}
    )


async def test_offering_a_newer_card_withdraws_the_older_cards_calls_still_waiting_for_a_slot(
    real_schemas: list[ToolSchema], caplog: pytest.LogCaptureFixture
) -> None:
    """The older card's call already out runs on."""
    hold = asyncio.Event()
    sends = _EarlySends(hold=hold)
    early = EarlyMints(send=sends, max_concurrent=1, settle_s=3.0)

    with caplog.at_level("INFO", logger="harness.pipeline.early_mint"):
        early.offer(_with_retrievals(_planner_plan(schemas=real_schemas), 3))
        await asyncio.sleep(0)
        assert len(sends.sent) == 1
        early.offer(_planner_plan(question="kenya debt, revised", schemas=real_schemas))
        hold.set()
        await asyncio.gather(*early._tasks, return_exceptions=True)

    assert len(sends.sent) == 2
    assert sends.cancelled == 0
    lines = [r.getMessage() for r in caplog.records if r.name == "harness.pipeline.early_mint"]
    assert sum("outcome=withdrawn" in line for line in lines) == 2


async def test_withdrawing_cancels_the_latest_cards_calls_still_waiting_for_a_slot(
    real_schemas: list[ToolSchema],
) -> None:
    hold = asyncio.Event()
    sends = _EarlySends(hold=hold)
    early = EarlyMints(send=sends, max_concurrent=1, settle_s=3.0)
    early.offer(_with_retrievals(_planner_plan(schemas=real_schemas), 3))
    await asyncio.sleep(0)
    assert len(sends.sent) == 1

    early.withdraw()
    hold.set()
    await asyncio.gather(*early._tasks, return_exceptions=True)

    assert len(sends.sent) == 1
    assert sends.cancelled == 0


async def test_evicting_a_conversation_withdraws_its_calls_still_waiting_for_a_slot(
    real_schemas: list[ToolSchema],
) -> None:
    """The call already out runs on."""
    hold = asyncio.Event()
    sends = _EarlySends(hold=hold)
    early = EarlyMints(send=sends, max_concurrent=1, settle_s=3.0)
    oldest = _with_retrievals(_planner_plan(schemas=real_schemas), 3)
    other = _planner_plan(schemas=real_schemas)

    current_conversation_id.set("conversation-0")
    early.offer(oldest)
    await asyncio.sleep(0)
    assert len(sends.sent) == 1
    for n in range(1, MAX_CONVERSATIONS + 1):
        current_conversation_id.set(f"conversation-{n}")
        early.offer(other)
    hold.set()
    await asyncio.gather(*early._tasks, return_exceptions=True)

    assert len(sends.sent) == 1 + MAX_CONVERSATIONS
    assert sends.cancelled == 0


async def test_approving_a_card_withdraws_its_early_calls_and_offering_it_does_not(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema], monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _planner_plan(schemas=real_schemas)
    early = EarlyMints(send=_EarlySends(), max_concurrent=4, settle_s=3.0)
    withdrawn: list[str] = []
    monkeypatch.setattr(early, "withdraw", lambda: withdrawn.append("withdraw"))
    runner, _ = plan_runner(
        pg_engine,
        _Planner([{"plan": plan.model_dump(mode="json"), "summary": {}}]),
        tool_surface=_fixture_surface(real_schemas),
        early_mints=early,
    )

    await start_graph(runner)
    assert withdrawn == []

    await resume(runner, APPROVE_PAUSE, approve_answer(plan_revision(plan)))
    assert withdrawn == ["withdraw"]


async def test_closing_early_mints_cancels_the_calls_still_running(
    real_schemas: list[ToolSchema],
) -> None:
    sends = _EarlySends(hold=asyncio.Event())
    early = EarlyMints(send=sends, max_concurrent=4, settle_s=3.0)
    early.offer(_planner_plan(schemas=real_schemas))
    await asyncio.sleep(0)
    assert len(sends.sent) == 1

    LIFECYCLE.shut()
    await early.aclose()

    assert sends.cancelled == 1
    # A cut segment's owed work can make an offer after the gate shut.
    early.offer(_planner_plan(schemas=real_schemas))
    await asyncio.sleep(0)
    assert len(sends.sent) == 1


_PROJECTION_WORDS = "Kenya debt service projections to 2030"

# Only a regression makes this wait long.
_REGRESSION_BOUND_S = 5.0


class _HeldReader:
    """Answers `reading` only once `release` is set."""

    def __init__(self, reading: TextReading) -> None:
        self.reading = reading
        self.calls: list[list[str]] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def __call__(self, texts: Sequence[str]) -> list[TextReading]:
        self.calls.append(list(texts))
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        return [self.reading]


def _reading_seed(reader: _HeldReader) -> Any:
    return seed_node(
        executor=no_executor, definition_surface=DataMcpDefinitions(), stated_scope=reader
    )


async def test_seed_goes_on_while_the_read_runs_and_a_later_read_takes_its_licence() -> None:
    """A turn whose first tool needs no licence must not wait on Search. The planner's later read
    takes the same read's licence.
    """
    reader = _HeldReader(TextReading(named_years=(2030,), projection=True))

    async def turn() -> dict[str, Any]:
        current_user_message.set(_PROJECTION_WORDS)
        ctx = node_ctx(message=_PROJECTION_WORDS)
        # In the turn's task, as the loop runs a node, so the read it starts is the turn's.
        async with asyncio.timeout(_REGRESSION_BOUND_S):
            assert isinstance(await _reading_seed(reader).run(ctx, None), Next)
        assert LICENCE_STATE_KEY not in ctx.state
        later = dict(ctx.state)
        planner_read = asyncio.create_task(read_stated_scope(later, reader))
        await reader.started.wait()
        assert not planner_read.done()
        reader.release.set()
        assert await planner_read is None
        return later

    state = await asyncio.create_task(turn())

    assert reader.calls == [[_PROJECTION_WORDS]]
    assert state[LICENCE_STATE_KEY] == {"named_years": [2030], "projection": True}
    token = current_user_message.set(_PROJECTION_WORDS)
    try:
        assert turn_licence(state) == Licence(named=(2030,), projection=True)
    finally:
        current_user_message.reset(token)


async def test_a_turn_cut_before_its_read_is_used_leaves_no_read_running() -> None:
    """As a Stop or a client that left cuts it."""
    reader = _HeldReader(TextReading(named_years=(2030,)))
    seeded = asyncio.Event()

    async def turn() -> None:
        current_user_message.set(_PROJECTION_WORDS)
        await _reading_seed(reader).run(node_ctx(message=_PROJECTION_WORDS), None)
        seeded.set()
        await asyncio.Event().wait()

    running = asyncio.create_task(turn())
    async with asyncio.timeout(_REGRESSION_BOUND_S):
        await seeded.wait()
    await reader.started.wait()
    (read,) = [task for task in asyncio.all_tasks() if task.get_name() == "stated scope read"]
    running.cancel()
    done, _ = await asyncio.wait({read}, timeout=_REGRESSION_BOUND_S)

    assert read in done
    assert read.cancelled()
    assert reader.cancelled.is_set()
    assert running.cancelled()


async def test_closing_early_mints_waits_no_later_than_the_shutdown_deadline(
    real_schemas: list[ToolSchema],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A call that does not unwind when cancelled is logged at WARNING."""
    monkeypatch.setattr("common.service.lifecycle.SHUTDOWN_BUDGET_S", 0.0)
    unwind = asyncio.Event()

    async def stubborn(args: dict[str, Any]) -> str:
        del args
        while True:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await unwind.wait()
                raise

    early = EarlyMints(send=stubborn, max_concurrent=4, settle_s=3.0)
    early.offer(_planner_plan(schemas=real_schemas))
    await asyncio.sleep(0)
    LIFECYCLE.shut()

    try:
        with caplog.at_level("WARNING", logger="harness.pipeline.early_mint"):
            async with asyncio.timeout(5.0):
                await early.aclose()
    finally:
        unwind.set()

    assert [r.getMessage() for r in caplog.records if r.name == "harness.pipeline.early_mint"] == [
        "early mint: 1 call(s) still unwinding at the shutdown deadline"
    ]
