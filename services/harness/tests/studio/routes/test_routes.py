"""The studio routes end-to-end over real HTTP, with scripted fakes.

Everything runs against a FastAPI app through httpx2's ASGI transport, with
real routing, real SSE streaming and the real turn engine's run and resume,
on the turn graph `testkit.harness.studio_routes.orchestrator_app` wires as
`harness.server` does. The agent's model answers from a script, and search,
the executor, the planner and the plan's tool surface are scripted (no
model, no MCP server). Every frame read off the wire is also validated
against `harness.wire.frames.STUDIO_FRAME_ADAPTER`, so a test that passes here has
also proven its stream contract-valid.

The scenarios pin the protocol claims `docs/studio-contract-v1.md` makes:
the pausing frames end their stream and `/api/studio/interrupt` answers with
a new stream; `seq` stays monotonic across those segments; bearer auth is
required; interrupt wire ids are opaque and single-use; the composition
manifest is server-owned with `edit_conflict` on stale revisions.
"""

from __future__ import annotations

import asyncio
import copy
import gc
import io
import itertools
import json
import logging
import re
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import harness.graph.nodes.approve as approve_module
import harness.graph.nodes.execute as execute_module
import harness.graph.nodes.switch as switch_module
import harness.pipeline.surface.tool_surface as surface_module
import harness.studio.stream.stream as studio_stream_module
import harness.turn.conversation.state as studio_state_module
import harness.turn.conversation.store.store as studio_store_module
import harness.turn.loop as turn_loop_module
import harness.turn.store as turn_store_module
import httpx2
import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import COMPONENT_REPLY_META_KEY, RESOLVED_PAYLOAD_META_KEY
from common.service.caller import (
    CALLER_HEADER,
    CALLER_PRINCIPAL_HEADER,
    END_CALLER_HEADER,
    TURN_HEADER,
    conversation_caller,
)
from common.service.logging import JSON_FIELDS
from common.telemetry import tracing as telemetry
from common.telemetry.tracing import record_event
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.writes import MAX_IDENTITY_BYTES
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream.client import UpstreamClient
from dfo_frame_grammar import Frame
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from google.genai import types
from harness.agents.host.surface import child_executor
from harness.agents.planner.offer import GO_ON
from harness.agents.planner.reads.reading_pins import _pin_sources
from harness.agents.planner.submit.chain import measure_choices
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.cuts import CardRecord, Cut, CutTitle, Ranking
from harness.cards.charts.facts import ChangeDropped, ChartRefusal, RefusalRule
from harness.cards.charts.rows import VERSION_TYPES_TOOL, KindsUnread
from harness.cards.frames.provenance import (
    CARD_FRAME_KEY,
    CARD_LINEAGE_KEY,
    CardLineage,
    ProvenanceInput,
    ProvenanceStore,
)
from harness.cards.frames.ranking import PlanRanking
from harness.cards.plan_card.display import decision_option_id
from harness.cards.plan_card.sentence_tables import FAILURE_CLASS, StopCode, refusal_sentence
from harness.cards.records.text import SearchReading
from harness.db import retire_legacy_plans
from harness.db.plan_rewrite import Mode
from harness.pipeline.contracts import HarnessCode, ResolverError, harness_refusal
from harness.pipeline.early_mint import EarlyMints
from harness.pipeline.results import ProblemCode
from harness.pipeline.stated_scope import TextReading
from harness.pipeline.surface.context import (
    NO_CONVERSATION,
    current_caller_turn,
    current_conversation_id,
    current_turn_id,
)
from harness.pipeline.surface.parent import CallerTurn, ParentSurface
from harness.pipeline.surface.tool_surface import (
    FixtureSurface,
    ProgressCallback,
    ProgressReport,
    ToolCallResult,
    ToolSchema,
    ToolSurface,
    note_spec_use,
)
from harness.pipeline.translation.stated_drop import SERVED_READING
from harness.plan.model.decisions import Decision, ResolvedBy
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.plan import plan_revision
from harness.plan.model.requirements import DatasetRequirement, Entity, GrowthRequirement
from harness.plan.search.answer import spec_block_view
from harness.plan.state.plan_slots import dataset_window
from harness.plan.terms.operations import GrowthOperation, RetrieveOperation, Translation
from harness.plan.terms.records import Period
from harness.plan.terms.workflow import SelectedSource, ToolId, Workflow, WorkflowStep
from harness.plan.texts import ASK_USER_NAME
from harness.settings import Settings
from harness.studio import runner
from harness.studio.answers import answer_turn_lines, switch_answer
from harness.studio.clients.executor import McpExecutor
from harness.studio.edit import decide, swap
from harness.studio.edit.swap import _canvas_is_behind
from harness.studio.routes import cancel as cancel_module
from harness.studio.routes import claim as claim_module
from harness.studio.routes import interrupt as interrupt_module
from harness.studio.routes import segment as segment_module
from harness.studio.routes import turn as turn_module
from harness.studio.routes.claim import acquire_or_conflict
from harness.studio.routes.router import create_studio_router
from harness.studio.routes.segment import _spec_use_sink
from harness.studio.stream.stream import Finish, LockHold, WorkEnd, ending
from harness.studio.translate.fatal import STREAM_RETRY_AFTER_S, failure_detail, stream_fatal
from harness.studio.translate.recording import RecordingExecutor
from harness.turn import segment
from harness.turn.conversation import usage
from harness.turn.conversation.digest import card_record
from harness.turn.conversation.pending import (
    PendingChoice,
    PendingInterrupt,
    PendingOption,
    PendingQuestion,
)
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store import turn_lines
from harness.turn.conversation.store.standing import ConversationStale, Renewal, SegmentClose
from harness.turn.conversation.store.store import SEQ_BLOCK, StudioStore
from harness.turn.conversation.store.writes import keep_turn_records
from harness.turn.conversation.usage import TurnUsage
from harness.turn.segment import DatabaseUnavailable, SegmentLost
from harness.turn.slots.frames import frame_id_for
from harness.turn.slots.keys import (
    ORCHESTRATOR_PLAN_RECORDS_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from harness.turn.store import CursorStale, TurnStatus, TurnStore
from harness.wire.cards import ComponentType, CompositionActor, CompositionBlock
from harness.wire.frames import PlanDecision, PlanDecisionOption
from harness.wire.requests import (
    MAX_CANCEL_REQUEST_BYTES,
    MAX_CLIENT_FEATURES,
    MAX_COMPOSITION_REQUEST_BYTES,
    MAX_INTERRUPT_REQUEST_BYTES,
    MAX_INTERRUPT_TEXT_CHARS,
    MAX_RESUME_REQUEST_BYTES,
    MAX_SEED_SPEC_BYTES,
    MAX_TURN_REQUEST_BYTES,
    InterruptResponse,
    TurnRequest,
)
from mcp import MCPError
from mcp.types import INTERNAL_ERROR, REQUEST_TIMEOUT
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.requests import ClientDisconnect
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import (
    DataMcpDefinitions,
    SearchStub,
    StubDataset,
    described_part,
    recorded_import,
    serving_apis,
)
from testkit.harness.scripted import SCRIPTED_SPEC, ScriptedPlannerModel, ScriptedSurface
from testkit.harness.scripted_genai import ScriptedGenai, call_part, empty_reply, reply, text_part
from testkit.harness.scripted_tools import (
    CannedSearch,
    chart,
    definite_envelope,
    fetch_call,
    make_charts_call,
    plan_call,
    search_call,
)
from testkit.harness.studio_routes import (
    AUTH,
    ScriptLlm,
)
from testkit.harness.turn_driver import CONVERSATION
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response
from testkit.v2_contract import version_facts as wire_version_facts

from ...support.agents.planner_host import served_planner
from ...support.cards.turn_records import (
    top_donors_plan,
)
from ...support.db.legacy_plans import (
    bound_refs_as_a_map,
    rolling_past_the_data,
    store_legacy,
    whole_over_the_sector,
)
from ...support.graph.graph_turns import agent_read
from ...support.graph.scope_scenarios import _hashed_scope, _switched_answer, switch_datasets
from ...support.graph.seed_resolution import KENYA
from ...support.pipeline.version_results import version_facts, version_result
from ...support.resolved_revision import resolved_revision
from ...support.runner_frames import hold_root
from ...support.studio.apply_unit import (
    SPEC,
    WINDOW_COPIES,
    Answers,
    WindowCopies,
    as_asked,
    usd_currency,
)
from ...support.studio.apply_unit import Search as UnitSearch
from ...support.studio.failure_text import classed_sentence, is_user_sentence
from ...support.studio.stand_in_child import serve_children
from ...support.studio.store_clock import StoreClock
from ...support.studio.studio_app import (
    COMPONENT,
    FRAME_A,
    PRINCIPAL,
    REF_A,
    SPEC_A,
    STOP,
    STORED_INTENT,
    VIEW,
    WRITE_TOKEN,
    Database,
    ScriptedExecutor,
    app_client,
    build_app,
    canned_search,
    card_parts,
    card_results,
    chip_body,
    described_view,
    edit_body,
    frame_events,
    frame_of,
    interrupt_body,
    leave,
    mutation_body,
    plain_text_part,
    post_stop,
    shared_engine,
    stream_frames,
    studio_turn_body,
    turn_endpoint,
    view_with,
)
from ...support.tools.orchestrator_tools import FRANCE_KENYA, FRANCE_KENYA_NET
from ..clients.test_executor import _timing_for_writes

# The frame `ScriptedSurface`'s plan hands back to the agent once it has run.
PLAN_FRAME = frame_id_for({"spec_id": "ops_" + "9" * 32, "content_version": "ocv_" + "9" * 32})


def _get_data_manifest(*, spec_id: str = SPEC_A) -> dict[str, Any]:
    """A minimal valid `get_data` version result. The hand-built workflows below
    carry no `evidence_bindings`, so only its shape (the version and the `frame_ref`
    beside it, which `extract_frame_ref` reads) matters."""
    facts = version_facts(
        dataset=spec_id, version="cv_" + "1" * 32, citation=[{"source": "Test source"}]
    )
    return version_result(facts)


def _analysis_result(*, spec_id: str = "ops_" + "2" * 32) -> dict[str, Any]:
    """A minimal analysis-mcp result: one row of one StatVar, matching a
    `WorkflowStep`'s default `expected_role_keys=()`."""
    return {
        "spec_id": spec_id,
        "content_version": "ocv_" + "3" * 32,
        "rows": 1,
        "role_keys": [],
        "stat_var_count": 1,
    }


@pytest.fixture
async def real_schemas() -> list[ToolSchema]:
    """The real servers' tool schemas. A `WorkflowStep` hashed against one of
    these passes `execute_approved_plan`'s own surface check."""
    return await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()


class _TimedSurface:
    """Wraps a `ToolSurface`, adding a small delay before each call.

    A `FixtureSurface`'s canned answer does no real work, so its elapsed time
    can round to 0ms; `RecordingSurface`'s `duration_ms` needs to be
    reliably non-zero for a test to assert on it meaningfully.
    """

    def __init__(self, surface: ToolSurface) -> None:
        self._surface = surface

    async def list_tools(self) -> list[ToolSchema]:
        return await self._surface.list_tools()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        await asyncio.sleep(0.002)
        return await self._surface.call_tool(op=op, arguments=arguments, on_progress=on_progress)


def _fixture_surface(schemas: list[ToolSchema], *, analysis_tool: str) -> ToolSurface:
    """A `ToolSurface` over the real schemas, answering `get_data` and one
    analysis tool with a canned success."""
    named = {schema.name: schema for schema in schemas}
    return _TimedSurface(
        FixtureSurface(
            schemas=[named["get_data"], named[analysis_tool]],
            responses={
                "get_data": ToolCallResult(
                    is_error=False, structured_content=_get_data_manifest(), text="fetched"
                ),
                analysis_tool: ToolCallResult(
                    is_error=False, structured_content=_analysis_result(), text="computed"
                ),
            },
        )
    )


def _plan(brief: str = "q with forks", *after: types.Part) -> tuple[types.Part, ...]:
    """A turn that hands `brief` to the planner and pauses on its plan;
    `after` is what the agent does once an approved plan is handed back."""
    return (plan_call(brief), *after)


def _charts_the_plan() -> tuple[types.Part, ...]:
    """What the agent does with an approved plan handed back: one card on
    its frame, then its answer."""
    return (
        make_charts_call(chart(PLAN_FRAME, type_="stat_card", title="Aid to Kenya")),
        plain_text_part("Charted."),
    )


def _ask(*options: str) -> tuple[types.Part, ...]:
    """A turn that asks the user which reading they meant."""
    return _ask_questions(("Which reading?", options or ("A", "B")))


def _ask_questions(*questions: tuple[str, tuple[str, ...]]) -> tuple[types.Part, ...]:
    """A turn that asks the user each question, offering its options."""
    return (
        call_part(
            "ask_user",
            {
                "questions": [
                    {"question": question, "options": [{"label": option} for option in options]}
                    for question, options in questions
                ]
            },
        ),
    )


def _pick(option_id: str) -> dict[str, Any]:
    return {"kind": "option", "option_id": option_id}


class _HangingResolver:
    """Never answers, so a `/turn` stream that searches stays open
    indefinitely. The cancel and cross-instance tests hold A's stream open
    with it, so no request races A's own completion."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


@pytest.fixture(autouse=True)
def database(monkeypatch: pytest.MonkeyPatch, pg_engine: AsyncEngine) -> AsyncEngine:
    """Every studio-door test in this file stores its conversations and
    turns on the test's own Postgres database."""
    monkeypatch.setattr(Database, "engine", pg_engine)
    return pg_engine


def _model(app: FastAPI) -> ScriptLlm:
    return app.state.model


def _bare(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`turns` without the `trace_id` and `usage` each record names its
    turn's line by (`ConversationState.close_turn`)."""
    return [{k: v for k, v in turn.items() if k not in {"trace_id", "usage"}} for turn in turns]


def _turn_log_lines(caplog, status: str | None = "closed") -> list[dict[str, Any]]:
    """The JSON fields of every `studio.turn` line logged with `status`, a
    close's by default and every line with `None`."""
    return [
        fields
        for record in caplog.records
        if isinstance(fields := getattr(record, JSON_FIELDS, None), dict)
        and fields.get("event") == "studio.turn"
        and status in (None, fields.get("status"))
    ]


async def _conversation_with_component(client: httpx2.AsyncClient) -> dict[str, Any]:
    """Run one `_card` turn; return the final manifest."""
    frames = await stream_frames(client, "/api/studio/turn", studio_turn_body())
    return frame_of(frames, "done")["composition"]


# --- auth ---------------------------------------------------------------------


async def test_a_request_without_a_bearer_token_is_401() -> None:
    async with app_client(build_app()) as client:
        response = await client.post("/api/studio/turn", json=studio_turn_body())
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


async def test_a_wrong_shared_secret_is_401() -> None:
    app = build_app(settings=Settings(studio_api_token="right"))
    async with app_client(app) as client:
        response = await client.post(
            "/api/studio/turn",
            json=studio_turn_body(),
            headers={"Authorization": "Bearer wrong"},
        )
    assert response.status_code == 401


# --- a search, fetch and chart turn ----------------------------------------------


async def test_a_definite_turn_streams_steps_text_and_done() -> None:
    executor = ScriptedExecutor(card_results()[:2], strict=True)
    app = build_app(
        search_call("aid to Kenya"),
        fetch_call(SPEC_A),
        plain_text_part("Kenya received aid."),
        resolver=canned_search(),
        executor=executor,
    )
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body())

    # One fetch, which describes its frame, and nothing else asked of the executor.
    assert [call["tool"] for call in executor.calls] == ["get_data", "describe_frame"]
    events = frame_events(frames)
    assert events[-1] == "done"
    assert "suggestions" in events
    fetch_step = [f for f in frames if f["event"] == "activity.step" and f.get("tool") == "fetch"]
    assert fetch_step[-1]["status"] == "complete"
    assert frame_of(frames, "message.complete")["text"] == "Kenya received aid."
    done = frame_of(frames, "done")
    assert done["trace_id"].startswith("tr_")
    assert "composition" not in done  # nothing moved; null is elided
    seqs = [frame["seq"] for frame in frames]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


async def test_a_turn_past_its_call_cap_ends_on_the_cap_sentence_with_no_further_model_call() -> (
    None
):
    """The route makes the request's budget current, and a model call past
    its cap answers the cap's sentence (`harness.turn.budget.bounded_by`)
    without asking the model: the sentence is the turn's final message."""
    app = build_app(
        fetch_call(SPEC_A),
        plain_text_part("never sent"),
        executor=ScriptedExecutor(card_results()[:2], strict=True),
        settings=Settings(turn_model_calls_max=1),
    )
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body())

    assert len(_model(app).requests) == 1
    assert frame_of(frames, "message.complete")["text"] == refusal_sentence(
        {"code": StopCode.TURN_MODEL_CALLS_SPENT}
    )
    assert frame_events(frames)[-1] == "done"


async def test_a_chart_call_writes_each_chart_and_a_refused_write_fails_its_line() -> None:
    """Each chart of one `make_charts` call is its own write and its own
    Activity line: a refused write fails its line while the turn completes,
    and the card that landed names the line it came from. The call's running
    line announces both cards; the card that landed names its own, and the
    refused one is named by no card as the call's line closes failed."""
    executor = ScriptedExecutor(
        [
            *card_results(),
            {
                "outcome": "refusal",
                "refusal": {
                    "code": "schema_invalid",
                    "retry": "do_not_retry",
                    "message": "line_chart needs a period dimension",
                },
            },
        ]
    )
    app = build_app(*card_parts(charts=2), resolver=canned_search(), executor=executor)
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body())

    writes = [c for c in executor.calls if c["tool"] == "write_component"]
    assert [w["args"]["intent"]["title"] for w in writes] == ["Aid to Kenya", "Aid to Kenya (2)"]
    assert all(w["args"]["intent"]["frame_ref"] == REF_A for w in writes)
    lines = [
        f for f in frames if f["event"] == "activity.step" and f.get("tool") == "write_component"
    ]
    assert [line["status"] for line in lines] == ["complete", "failed"]
    assert lines[0]["produced"] == {"component_id": "cmp_01test0001", "revision": 1}
    assert lines[1]["detail"] == classed_sentence("schema_invalid")
    assert is_user_sentence(lines[1]["detail"])
    # The call's own line names the card it could not draw, after the reason.
    (call,) = [
        f
        for f in frames
        if f["event"] == "activity.step"
        and f.get("tool") == "make_charts"
        and f["status"] == "failed"
    ]
    assert call["detail"].startswith(classed_sentence("schema_invalid").removesuffix("."))
    assert call["detail"].endswith("Aid to Kenya (2)")
    assert is_user_sentence(call["detail"])
    (created,) = [f for f in frames if f["event"] == "component.created"]
    assert created["component_id"] == "cmp_01test0001"
    assert created["created_from"]["step_id"] == lines[0]["step_id"]
    (running,) = [
        f
        for f in frames
        if f["event"] == "activity.step"
        and f.get("tool") == "make_charts"
        and f["status"] == "running"
    ]
    assert running["step_id"] == call["step_id"]
    assert running["coming"] == [
        {"placeholder_id": f"{call['step_id']}.0", "type": "stat_card", "title": "Aid to Kenya"},
        {
            "placeholder_id": f"{call['step_id']}.1",
            "type": "stat_card",
            "title": "Aid to Kenya (2)",
        },
    ]
    assert created["created_from"]["placeholder_id"] == f"{call['step_id']}.0"
    assert "coming" not in call
    done = frame_of(frames, "done")
    assert [b["component_id"] for b in done["composition"]["blocks"]] == ["cmp_01test0001"]


async def test_two_charts_of_one_title_and_type_each_name_their_own_placeholder() -> None:
    """Two charts asked under one title and type, apart only in their
    select, are two cards, and each names the entry it was asked as."""
    second = json.loads(json.dumps(COMPONENT).replace("cmp_01test0001", "cmp_01test0002"))
    fetched, view, first = card_results()
    recipients = {
        "name": "observationAbout",
        "values": ["country/NGA", "country/KEN"],
        "plural": True,
    }
    view = {**view, "view": {"dimensions": [*view["view"]["dimensions"], recipients]}}
    executor = ScriptedExecutor(
        [fetched, view, first, {"outcome": "ok", "frame_refs": [], "component": second}]
    )
    charts = [
        chart(FRAME_A, type_="stat_card", title="Aid to Kenya", select=select)
        for select in ({"observationAbout": "country/NGA"}, {"observationAbout": "country/KEN"})
    ]
    script = (search_call("aid to Kenya"), fetch_call(SPEC_A), make_charts_call(*charts))
    app = build_app(
        *script, plain_text_part("Here are the cards."), resolver=canned_search(), executor=executor
    )
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body())

    (running,) = [
        f
        for f in frames
        if f["event"] == "activity.step"
        and f.get("tool") == "make_charts"
        and f["status"] == "running"
    ]
    assert [entry["placeholder_id"] for entry in running["coming"]] == [
        f"{running['step_id']}.0",
        f"{running['step_id']}.1",
    ]
    assert {
        f["component_id"]: f["created_from"]["placeholder_id"]
        for f in frames
        if f["event"] == "component.created"
    } == {
        "cmp_01test0001": f"{running['step_id']}.0",
        "cmp_01test0002": f"{running['step_id']}.1",
    }


async def test_a_planner_run_shows_working_on_a_plan_and_not_the_planners_late_reports(
    real_schemas: list[ToolSchema],
) -> None:
    """A plan call opens "Working on a plan" as the draft starts and
    completes it before the plan card. The planner's `on_progress` reports,
    relayed only once the draft is done, never reach the wire (see
    `harness.studio.translate.translator`'s module docstring)."""

    class ProgressPlanner(ScriptedPlanner):
        async def __call__(self, *, on_progress: Any = None, **kwargs: Any) -> dict[str, Any]:
            if on_progress is not None:
                on_progress({"agent": "dfo_planner", "tools": ["get_skill"]})
                on_progress({"agent": "dfo_planner", "tools": ["propose_plan"]})
            return await super().__call__(**kwargs)

    app = build_app(*_plan(), planner=ProgressPlanner(real_schemas))
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))

    lines = [
        (index, frame["label"], frame["status"])
        for index, frame in enumerate(frames)
        if frame["event"] == "activity.step" and frame["label"] != "Reading your question"
    ]
    assert [(label, status) for _, label, status in lines] == [
        ("Working on a plan", "running"),
        ("Working on a plan", "complete"),
    ]
    assert lines[-1][0] < frame_events(frames).index("plan.proposed")


async def test_a_crash_mid_execute_reports_the_finished_steps_on_the_failing_turn(
    real_schemas: list[ToolSchema],
) -> None:
    """The step that completed before the crash streams its own
    `activity.step` frame before the stream-fatal error frame, and the next
    turn starts clean. The plan's own steps run through `tool_surface`, so
    the surface -- not `executor` -- is what dies on its second call."""

    class DiesOnTheSecondCall:
        def __init__(self) -> None:
            self.calls = 0

        async def list_tools(self) -> list[ToolSchema]:
            return real_schemas

        async def call_tool(
            self,
            *,
            op: str,
            arguments: Mapping[str, Any],
            on_progress: ProgressCallback | None = None,
        ) -> ToolCallResult:
            self.calls += 1
            if self.calls == 1:
                return ToolCallResult(
                    is_error=False, structured_content=_get_data_manifest(), text="fetched"
                )
            raise RuntimeError("analysis-mcp went away")

    app = build_app(
        *_plan(),
        planner=ScriptedPlanner(real_schemas),
        tool_surface=DiesOnTheSecondCall(),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        failed = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        second = await stream_frames(client, "/api/studio/turn", studio_turn_body("kenya oda 2023"))

    # The plan's own steps; "Starting the plan" is a status line with no tool.
    # Each step's line opens as it starts, and the step the crash cut off
    # closes as failed.
    lines: dict[str, list[str]] = {}
    for frame in failed:
        if frame["event"] == "activity.step" and frame.get("tool"):
            lines.setdefault(frame["step_id"], []).append(frame["status"])
    assert list(lines.values()) == [["running", "complete"], ["running", "failed"]]
    assert frame_events(failed)[-1] == "error"
    assert "component.created" not in frame_events(second)
    assert frame_events(second)[-1] == "done"


async def test_a_cancelled_turn_keeps_its_recorded_steps_out_of_the_next_turn(
    real_schemas: list[ToolSchema],
) -> None:
    """A step that finished while a later one hung was recorded and never
    translated, because no workflow event follows a cancel. It dies with its
    turn: the next turn's stream carries only its own steps and cards."""

    class HangsOnTheSecondCall:
        def __init__(self) -> None:
            self.calls = 0

        async def list_tools(self) -> list[ToolSchema]:
            return real_schemas

        async def call_tool(
            self,
            *,
            op: str,
            arguments: Mapping[str, Any],
            on_progress: ProgressCallback | None = None,
        ) -> ToolCallResult:
            self.calls += 1
            if self.calls == 1:
                return ToolCallResult(
                    is_error=False, structured_content=_get_data_manifest(), text="fetched"
                )
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    surface = HangsOnTheSecondCall()
    app = build_app(*_plan(), planner=ScriptedPlanner(real_schemas), tool_surface=surface)
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        resume = asyncio.ensure_future(
            stream_frames(
                client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
            )
        )

        async def _wait_for_two_calls() -> None:
            while surface.calls < 2:  # step one recorded, step two hanging
                await asyncio.sleep(0.01)

        await asyncio.wait_for(_wait_for_two_calls(), timeout=5)
        cancel = await client.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
        cancelled = await asyncio.wait_for(resume, timeout=5)
        second = await stream_frames(client, "/api/studio/turn", studio_turn_body("kenya oda 2023"))

    assert cancel.status_code == 204
    assert frame_of(cancelled, "error")["error"]["error"] == "cancelled"
    assert "component.created" not in frame_events(second)
    step_tools = {f.get("tool") for f in second if f["event"] == "activity.step"}
    assert not step_tools & {"get_data", "growth"}
    assert frame_events(second)[-1] == "done"


async def test_a_malformed_drafted_plan_ends_the_turn_as_an_error_not_a_silent_success() -> None:
    """A draft the planner could not itself validate must not reach the approve
    gate or the executor. `harness.graph.nodes.planning`'s `planner` node validates the planner's
    record as a `harness.plan.model.plan.Plan` before writing it to state, outside
    `handing_back_planner_failures`, which hands back only a planner's own
    `PlannerAdapterError`."""

    async def drafts_badly(**kwargs: Any) -> dict[str, Any]:
        return {"plan": {"decisions": "not-a-list"}, "summary": {}}

    executor = ScriptedExecutor(strict=True)
    app = build_app(*_plan(), executor=executor, planner=drafts_badly)
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))

    assert frame_events(frames)[-1] == "error"
    assert "plan.proposed" not in frame_events(frames)
    assert executor.calls == []


# --- the plan flow: pause, approve, execute --------------------------------------


class _HeldSends:
    """`EarlyMints`' send: records each call, then waits for `release`."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.sent: list[dict[str, Any]] = []

    async def __call__(self, args: dict[str, Any]) -> str:
        self.sent.append(args)
        await self.release.wait()
        return "posted"


@pytest.mark.parametrize(
    "shown",
    ["narration-beside-a-call", "a-card-drawn", "nothing"],
)
async def test_a_model_response_with_no_answer_ends_on_whether_the_turn_answered(
    shown: str,
) -> None:
    """A run ending on a response with no answer closes the turn answered when the
    turn drew a card, the card being the reply. Narration streamed beside a call
    answers nothing, so such a turn fails, and the user is told to retry."""
    script = {
        "narration-beside-a-call": (
            reply(text_part("Looking it up."), search_call("aid to Kenya")),
        ),
        "a-card-drawn": card_parts()[:3],
        "nothing": (search_call("aid to Kenya"),),
    }[shown]
    app = build_app(
        *script, empty_reply(), resolver=canned_search(), executor=ScriptedExecutor(card_results())
    )
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body())

    events = frame_events(frames)
    if shown != "a-card-drawn":
        error = frame_of(frames, "error")["error"]
        assert (error["error"], error["retry"]) == ("transient_unavailable", "retry_after_delay")
        assert "message.complete" not in events
        return
    assert "error" not in events
    assert events[-1] == "done"
    assert "component.created" in events


@pytest.mark.parametrize(
    "drawn",
    ["after-the-approval", "before-the-plan"],
)
async def test_an_approved_plans_empty_closing_response_ends_answered_only_on_its_own_card(
    drawn: str,
) -> None:
    """The run that takes a plan's approval answers it. Where its closing response
    holds no answer, a card it drew ends the turn answered; a card the turn drew
    before handing the plan off answered nothing the approval asked, so the turn
    fails and the user is told to retry."""
    if drawn == "after-the-approval":
        script = (
            plan_call("q with forks"),
            make_charts_call(chart(PLAN_FRAME, type_="stat_card", title="Aid to Kenya")),
        )
        app = build_app(
            *script, empty_reply(), executor=ScriptedExecutor(), tool_surface=ScriptedSurface()
        )
    else:
        app = build_app(
            *card_parts()[:3],
            plan_call("q with forks"),
            empty_reply(),
            resolver=canned_search(),
            executor=ScriptedExecutor(card_results()),
            tool_surface=ScriptedSurface(),
        )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    events = frame_events(second)
    if drawn == "before-the-plan":
        assert "component.created" in frame_events(first)
        error = frame_of(second, "error")["error"]
        assert (error["error"], error["retry"]) == ("transient_unavailable", "retry_after_delay")
        return
    assert "component.created" in events
    assert "error" not in events
    assert events[-1] == "done"


async def test_the_stream_that_offers_a_card_closes_once_its_early_mints_are_posted() -> None:
    """The card's frames all reach the stream, which stays open until the
    card's early call is done and closes right after."""
    sends = _HeldSends()
    early = EarlyMints(send=sends, max_concurrent=4, settle_s=30.0)
    app = build_app(*_plan("q with forks"), tool_surface=ScriptedSurface(), early_mints=early)
    async with app_client(app) as client:
        streaming = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        )
        for _ in range(500):
            if sends.sent:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        assert sends.sent and not streaming.done()
        sends.release.set()
        frames = await asyncio.wait_for(streaming, timeout=10)
    assert frame_events(frames)[-1] == "plan.proposed"


async def test_the_stream_that_waits_on_early_mints_flushes_telemetry_after_they_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last flush of the card's response comes after its early call ended,
    so the call's spans are exported while the request still has CPU."""
    sends = _HeldSends()
    ended: list[bool] = []

    async def flush() -> None:
        ended.append(sends.release.is_set())

    monkeypatch.setattr(claim_module, "flush_telemetry", flush)
    monkeypatch.setattr(studio_stream_module, "flush_telemetry", flush)
    early = EarlyMints(send=sends, max_concurrent=4, settle_s=30.0)
    app = build_app(*_plan("q with forks"), tool_surface=ScriptedSurface(), early_mints=early)
    async with app_client(app) as client:
        streaming = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        )
        for _ in range(500):
            if ended:
                break
            await asyncio.sleep(0.01)
        sends.release.set()
        await asyncio.wait_for(streaming, timeout=10)

    assert ended[-1] is True


async def test_an_approval_posted_while_the_cards_stream_waits_on_early_mints_is_taken() -> None:
    """The card's stream releases the conversation before it waits on the early
    calls, so an approval posted while it still waits runs at once."""
    sends = _HeldSends()
    early = EarlyMints(send=sends, max_concurrent=4, settle_s=30.0)
    app = build_app(
        *_plan("q with forks", *_charts_the_plan()),
        tool_surface=ScriptedSurface(),
        early_mints=early,
    )
    store = app.state.studio.store
    try:
        async with app_client(app) as client:
            first = asyncio.ensure_future(
                stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
            )
            # The in-process transport hands the stream over only once it has
            # ended, so the card's pause is read off the conversation instead.
            for _ in range(500):
                conversation = store.current(PRINCIPAL, CONVERSATION)
                if sends.sent and conversation.pending and not conversation.lock.locked():
                    break
                await asyncio.sleep(0.01)
            (interrupt_id,) = conversation.pending
            assert not first.done()

            second = await asyncio.wait_for(
                stream_frames(
                    client, "/api/studio/interrupt", interrupt_body(interrupt_id, "approve")
                ),
                timeout=10,
            )

            assert "plan.approved" in frame_events(second)
            assert not first.done()
            sends.release.set()
            assert frame_events(await asyncio.wait_for(first, timeout=10))[-1] == "plan.proposed"
    finally:
        await early.aclose()


async def test_the_stream_waits_no_longer_than_the_bound_for_early_mints(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A call still pending at the bound is logged and left running. The
    stream carries the same frames as a stream with no early mints."""
    sends = _HeldSends()
    early = EarlyMints(send=sends, max_concurrent=4, settle_s=0.2)
    app = build_app(*_plan("q with forks"), tool_surface=ScriptedSurface(), early_mints=early)
    try:
        with caplog.at_level("INFO", logger="harness.pipeline.early_mint"):
            async with app_client(app) as client:
                started = time.monotonic()
                frames = await asyncio.wait_for(
                    stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks")),
                    timeout=10,
                )
                waited = time.monotonic() - started
        assert len(sends.sent) == 1
        assert any("outcome=unsent_at_stream_end" in r.getMessage() for r in caplog.records)
        assert waited < 5
        plain = build_app(*_plan("q with forks"), tool_surface=ScriptedSurface())
        async with app_client(plain) as client:
            unwaited = await stream_frames(
                client, "/api/studio/turn", studio_turn_body("q with forks")
            )
        assert frame_events(frames) == frame_events(unwaited)
        assert (
            frame_of(frames, "plan.proposed")["steps"]
            == frame_of(unwaited, "plan.proposed")["steps"]
        )
    finally:
        await early.aclose()


async def test_plan_proposed_pauses_and_approve_resumes_on_a_new_stream() -> None:
    """The scripted planner and surface (`testkit.harness.scripted`'s fakes)
    draft the plan and run it, and once it is handed back the agent charts
    its frame. `executor` serves only the hand-back's `describe_frame` and the
    chart's `write_component`, since the plan's own steps run through
    `tool_surface`."""
    executor = ScriptedExecutor()
    app = build_app(
        *_plan("q with forks", *_charts_the_plan()),
        executor=executor,
        tool_surface=ScriptedSurface(),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))

        # The pausing frame is terminal for its stream: no done, no steps yet.
        assert frame_events(first)[-1] == "plan.proposed"
        assert executor.calls == []
        plan = frame_of(first, "plan.proposed")
        assert plan["version"] == 1
        assert plan["interrupt_id"].startswith("int_")
        assert plan["actions"] == ["approve", "amend", "reject"]
        assert [step["label"] for step in plan["steps"]] == [
            "Fetch life expectancy at birth for Kenya",
            "Average life expectancy at birth by year",
        ]
        decision = plan["decisions"][0]
        assert decision["resolved_by"] == "default"
        assert decision["chosen"] in decision["alternatives"]

        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        # A page that missed the stream reads the card and the approved plan
        # back, linked by the plan's version and step as the stream links them.
        read = await client.get(
            "/api/studio/state",
            params={"conversation_id": CONVERSATION, "since": 0},
            headers=AUTH,
        )

    (closed,) = read.json()["closed_since"]
    (recovered,) = closed["cards"]
    (recovered_plan,) = closed["approved"]

    events = frame_events(second)
    assert events[-1] == "done"
    # The approved plan leads the resumed stream, once, as the card showed it.
    assert events[0] == "plan.approved"
    assert events.count("plan.approved") == 1
    approved = frame_of(second, "plan.approved")
    assert approved["plan_version_id"] == plan["plan_version_id"]
    assert approved["version"] == plan["version"]
    assert approved["title"] == plan["title"]
    assert approved["caveats"] == []
    assert [step["label"] for step in approved["steps"]] == [
        step["label"] for step in plan["steps"]
    ]
    # Each plan step's Activity line names it by the id the cards give it.
    step_ids = [step["id"] for step in plan["steps"]]
    assert [step["id"] for step in approved["steps"]] == step_ids
    ran = [f for f in second if f["event"] == "activity.step" and "plan_step_id" in f]
    assert {f["plan_step_id"] for f in ran} == set(step_ids)
    # Each step's ending closes its line once, on the one wire id the line
    # kept, and no call of a step makes a frame of its own.
    assert [(f["plan_step_id"], f["status"]) for f in ran if f["status"] != "running"] == [
        (step_id, "complete") for step_id in step_ids
    ]
    assert len({f["step_id"] for f in ran}) == len(step_ids)
    # The plan's own two steps ran through `tool_surface`, invisibly to this
    # `executor`: it saw the hand-back describe the plan's frame, then the chart.
    assert [c["tool"] for c in executor.calls] == ["describe_frame", "write_component"]
    created = frame_of(second, "component.created")
    assert created["component_id"] == "cmp_01test0001"
    # The chart draws the frame of the plan's answering step.
    answering = next(step["id"] for step in plan["steps"] if step.get("gives_answer"))
    assert created["created_from"]["plan_version_id"] == plan["plan_version_id"]
    assert created["created_from"]["plan_step_id"] == answering
    assert (recovered["plan_version_id"], recovered["plan_step_id"]) == (
        recovered_plan["plan_version_id"],
        answering,
    )
    assert answering in [step["id"] for step in recovered_plan["steps"]]
    updated = frame_of(second, "composition.updated")
    assert updated["manifest"]["counts"] == {
        "all": 1,
        "stats": 1,
        "charts": 0,
        "tables": 0,
        "notes": 0,
    }
    done = frame_of(second, "done")
    assert done["composition"]["blocks"][0]["component_id"] == "cmp_01test0001"
    # seq is monotonic ACROSS the two segments.
    seqs = [f["seq"] for f in first] + [f["seq"] for f in second]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


def _plan_pause_acknowledgement_lost(
    monkeypatch: pytest.MonkeyPatch, *, read_back_fails: bool = False
) -> list[bool]:
    """Make the turn store's first pause commit and then raise, as a write
    whose acknowledgement was lost does. With `read_back_fails`, every read
    of the turn after it fails too, until the list returned is emptied."""
    real_pause, real_turn = TurnStore.pause, TurnStore.settled_turn
    raised: list[bool] = []

    async def pause(self: TurnStore, cursor: Any, **kwargs: Any) -> Any:
        written = await real_pause(self, cursor, **kwargs)
        if raised:
            return written
        raised.append(True)
        raise ConnectionResetError("the pause's acknowledgement was lost")

    async def turn(self: TurnStore, turn_id: int) -> Any:
        if raised and read_back_fails:
            raise ConnectionError("the turn could not be read back")
        return await real_turn(self, turn_id)

    monkeypatch.setattr(TurnStore, "pause", pause)
    monkeypatch.setattr(TurnStore, "settled_turn", turn)
    return raised


async def test_a_plan_pause_whose_acknowledgement_was_lost_is_shown_and_approvable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan's pause commits and its write raises. The turn read back
    holds the pause, so the stream shows the plan card as for a pause that
    returned, and an approval on a new stream runs the plan to `done`."""
    _plan_pause_acknowledgement_lost(monkeypatch)
    app = build_app(
        *_plan("q with forks", *_charts_the_plan()),
        executor=ScriptedExecutor(),
        tool_surface=ScriptedSurface(),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert frame_events(first)[-1] == "plan.proposed"
        plan = frame_of(first, "plan.proposed")
        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    assert frame_events(second)[0] == "plan.approved"
    assert frame_events(second)[-1] == "done"


async def test_a_plan_pause_whose_turn_cannot_be_read_back_ends_transient_and_closes_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan's pause commits, its write raises, and the read of the turn
    after it fails. The stream ends on a retryable `transient_unavailable`
    error, whose record the closing write commits with the turn's cursor
    closed `failed` in the same transaction, so the turn the client was told
    failed is not left paused."""
    failing = _plan_pause_acknowledgement_lost(monkeypatch, read_back_fails=True)
    app = build_app(
        *_plan("q with forks", *_charts_the_plan()),
        executor=ScriptedExecutor(),
        tool_surface=ScriptedSurface(),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))

    assert frame_events(first)[-1] == "error"
    error = frame_of(first, "error")["error"]
    assert (error["error"], error["retry"]) == ("transient_unavailable", "retry_after_delay")
    failing.clear()
    assert await TurnStore(shared_engine()).open_cursor(PRINCIPAL, CONVERSATION) is None
    assert await _turn_statuses() == ["failed"]


@pytest.fixture
def otlp_spans(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    """The OTLP backend of `common.telemetry.tracing`, exporting to memory: an
    in-memory provider installed as the process's tracer provider for the
    test, and restored after it."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "_TRACER_PROVIDER", provider)
    monkeypatch.setattr(telemetry, "_backend", "otel")
    return exporter


def _turn_spans(exporter: InMemorySpanExporter) -> int:
    """How many `turn.segment` spans `exporter` holds finished; the outcome
    observations and the model and agent spans a turn also exports are left
    out."""
    return sum(span.name == "turn.segment" for span in exporter.get_finished_spans())


_TURN_OBSERVATIONS = frozenset({"turn", "turn.pause", "turn.segment"})


def _turn_observations(exporter: InMemorySpanExporter) -> list[tuple[str, str]]:
    """`(name, dfo.external_id)` of each segment span and outcome observation
    `exporter` holds finished, in the order they ended."""
    return [
        (span.name, (span.attributes or {})["dfo.external_id"])
        for span in exporter.get_finished_spans()
        if span.name in _TURN_OBSERVATIONS
    ]


def _recording_span_ends(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str | None, str]]:
    """The status and level of each `turn.segment` span that ends, in order."""
    ended: list[tuple[str | None, str]] = []
    real_end = studio_state_module.end_turn_segment

    def recording_end(handle: Any, **kwargs: Any) -> None:
        if handle is not None:
            ended.append((kwargs.get("status"), kwargs.get("level", "ERROR")))
        real_end(handle, **kwargs)

    monkeypatch.setattr(studio_state_module, "end_turn_segment", recording_end)
    monkeypatch.setattr(studio_stream_module, "end_turn_segment", recording_end)
    return ended


async def test_a_turn_paused_for_approval_exports_a_span_per_segment(
    otlp_spans: InMemorySpanExporter,
) -> None:
    """`/turn` and the `/interrupt` that resumes it are separate requests on
    separate tasks, each a segment with a `turn` span of its own whose
    `dfo.external_id` is the turn's wire `trace_id`. Spans and events made in
    the search of the first segment nest under the first, and those made in
    the executor of the resumed one under the second."""

    class ProbingSearch(CannedSearch):
        async def __call__(self, **kwargs: Any) -> dict[str, Any]:
            with otel_trace.get_tracer("test.probe").start_as_current_span("resolve_probe"):
                return await super().__call__(**kwargs)

    class ProbingExecutor(ScriptedExecutor):
        async def __call__(
            self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
        ) -> dict[str, Any]:
            with otel_trace.get_tracer("test.probe").start_as_current_span("executor_probe"):
                record_event("executor.probed", metadata={"tool": tool})
                return await super().__call__(tool=tool, args=args)

    app = build_app(
        search_call("aid to Kenya"),
        *_plan("q with forks", *_charts_the_plan()),
        resolver=ProbingSearch(definite_envelope(spec_id=SPEC_A)),
        executor=ProbingExecutor(),
        tool_surface=ScriptedSurface(),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    spans = list(otlp_spans.get_finished_spans())
    paused, resumed = [span for span in spans if span.name == "turn.segment"]
    trace_id = frame_of(second, "done")["trace_id"]
    assert [(turn.attributes or {})["dfo.external_id"] for turn in (paused, resumed)] == [
        trace_id,
        trace_id,
    ]
    (resolve_probe,) = [span for span in spans if span.name == "resolve_probe"]
    assert resolve_probe.context.trace_id == paused.context.trace_id
    executor_probes = [span for span in spans if span.name == "executor_probe"]
    assert len(executor_probes) == 2  # describe_frame, then write_component
    assert {span.context.trace_id for span in executor_probes} == {resumed.context.trace_id}
    # Each segment's `turn.segment` and each outcome, the pause's `turn.pause`
    # and the close's `turn`, sits under the turn's synthetic remote parent,
    # with that segment's probes below the segment.
    roots = [span for span in spans if span.parent is None or span.parent.is_remote]
    assert sorted(span.name for span in roots) == [
        "turn",
        "turn.pause",
        "turn.segment",
        "turn.segment",
    ]
    assert all(span.parent is not None and span.parent.is_remote for span in roots)
    assert [event.name for event in executor_probes[-1].events] == ["executor.probed"]


async def test_every_stream_flushes_telemetry_before_the_response_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flushes: list[str] = []

    async def flush() -> None:
        flushes.append("flush")

    monkeypatch.setattr(claim_module, "flush_telemetry", flush)
    monkeypatch.setattr(studio_stream_module, "flush_telemetry", flush)
    app = build_app(*_plan())
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert flushes == ["flush"]  # the stream that paused for approval
        plan = frame_of(first, "plan.proposed")
        await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
        )

    assert flushes == ["flush", "flush"]  # the rejecting stream


async def test_stopping_a_paused_turn_ends_its_trace_as_cancelled(
    otlp_spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The segment that paused ended and exported its span, with the pause's
    `turn.pause` outcome, as its stream ended. The `/cancel` that closes the
    paused turn opens no segment: the save that commits the close writes the
    turn's one `turn` outcome on its trace, and the route exports it."""
    ended = _recording_span_ends(monkeypatch)
    finished_at_flush: list[list[tuple[str, str]]] = []

    async def flush() -> None:
        finished_at_flush.append(_turn_observations(otlp_spans))

    monkeypatch.setattr(claim_module, "flush_telemetry", flush)
    monkeypatch.setattr(studio_stream_module, "flush_telemetry", flush)
    app = build_app(*_plan())
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        live = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        assert live is not None
        trace_id = live.trace_id

        cancel = await client.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )

    assert cancel.status_code == 204
    assert ended == [("paused", "DEFAULT")]
    paused = [("turn.pause", trace_id), ("turn.segment", trace_id)]
    assert finished_at_flush == [paused, [*paused, ("turn", trace_id)]]


async def test_cancelling_an_idle_conversation_flushes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flushes: list[str] = []

    async def flush() -> None:
        flushes.append("flush")

    monkeypatch.setattr(claim_module, "flush_telemetry", flush)
    monkeypatch.setattr(studio_stream_module, "flush_telemetry", flush)
    async with app_client(build_app()) as client:
        cancel = await client.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )

    assert cancel.status_code == 204
    assert flushes == []


async def test_a_paused_segment_s_span_ends_paused_and_the_answer_opens_its_own(
    otlp_spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The segment that pauses for approval ends its span as `paused`, and
    exports it, with the pause's `turn.pause` outcome, before its stream
    ends. The answer's segment opens a span of its own on the same trace id
    and ends it `done`, and the close's `turn` outcome is exported with it."""
    app = build_app(*_plan())
    ended = _recording_span_ends(monkeypatch)
    exported_at_flush: list[list[tuple[str, str]]] = []

    async def flush() -> None:
        exported_at_flush.append(_turn_observations(otlp_spans))

    monkeypatch.setattr(claim_module, "flush_telemetry", flush)
    monkeypatch.setattr(studio_stream_module, "flush_telemetry", flush)

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        assert ended == [("paused", "DEFAULT")]
        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
        )

    trace_id = frame_of(second, "done")["trace_id"]
    assert ended == [("paused", "DEFAULT"), ("done", "DEFAULT")]
    paused = [("turn.pause", trace_id), ("turn.segment", trace_id)]
    assert exported_at_flush == [
        paused,
        [*paused, ("turn", trace_id), ("turn.segment", trace_id)],
    ]


@pytest.mark.parametrize("stopped", [False, True], ids=["rejected", "stopped"])
async def test_a_rejected_plan_s_stream_ends_its_span_and_reads_a_stop(
    otlp_spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, stopped: bool
) -> None:
    """The stream that answers a plan's rejection runs as every segment's
    stream does: its span ends `done` and is exported. The rejection closes
    the turn before its first frame, which ends any Stop for it, so a Stop
    before the stream's closing write changes nothing, and the stream still
    ends on `done`, as the span says."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    store = app.state.studio.store
    ended = _recording_span_ends(monkeypatch)
    async with app_client(app) as client:
        plan = frame_of(
            await stream_frames(client, "/api/studio/turn", studio_turn_body("q")), "plan.proposed"
        )
        closing, proceed = asyncio.Event(), asyncio.Event()
        real_close = store.close_segment

        async def close(*args: Any, **kwargs: Any) -> SegmentClose:
            if stopped and not closing.is_set():
                closing.set()
                await proceed.wait()
            return await real_close(*args, **kwargs)

        store.close_segment = close  # type: ignore[method-assign]
        rejecting = asyncio.ensure_future(
            stream_frames(
                client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
            )
        )
        if stopped:
            await asyncio.wait_for(closing.wait(), timeout=5)
            await post_stop(client)
            proceed.set()
        frames = await asyncio.wait_for(rejecting, timeout=5)

    assert _ending_frame(frames) == "done"
    assert ended == [("paused", "DEFAULT"), ("done", "DEFAULT")]
    assert _turn_spans(otlp_spans) == 2


async def test_a_pause_whose_closing_write_fails_leaves_no_plan_to_answer() -> None:
    """The closing write after `plan.proposed` was held fails, so the pause
    frame never goes out and nothing of the pause is stored: the answer to
    the plan the client never saw is a 404, the lease lapses by its TTL, and
    the next `/turn` after that streams."""
    clock = await StoreClock.start(shared_engine())
    store = StudioStore(shared_engine(), **clock.store_kwargs)
    app = build_app(*_plan(), plain_text_part("Next."), tool_surface=ScriptedSurface(), store=store)
    real_close = store.close_segment
    interrupt_ids: list[str] = []

    async def failing_once(*args: Any, **kwargs: Any) -> SegmentClose:
        if not interrupt_ids:
            live = store.current(PRINCIPAL, CONVERSATION)
            assert live is not None
            interrupt_ids.extend(live.pending)
            return SegmentClose.FAILED
        return await real_close(*args, **kwargs)

    store.close_segment = failing_once  # type: ignore[method-assign]
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert "plan.proposed" not in frame_events(first)
        (interrupt_id,) = interrupt_ids
        answer = await client.post(
            "/api/studio/interrupt", json=interrupt_body(interrupt_id, "approve"), headers=AUTH
        )
        assert answer.status_code == 404
        await clock.advance(segment.SEGMENT_TTL_S + 1)
        second = await stream_frames(client, "/api/studio/turn", studio_turn_body("next"))

    assert frame_events(second)[-1] == "done"


async def test_a_refusal_whose_draft_cannot_be_dropped_still_releases_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Giving up the working copy raises on a `/turn` refused as busy; the
    conversation's lock is released all the same."""
    app = build_app(plain_text_part("Hello."))
    store = app.state.studio.store
    other = StudioStore(shared_engine())

    def broken_drop(*args: Any) -> bool:
        raise RuntimeError("drop failed")

    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))
        await other.load(PRINCIPAL, CONVERSATION)
        other.claim_segment(PRINCIPAL, CONVERSATION)
        await other.save(PRINCIPAL, CONVERSATION)
        monkeypatch.setattr(store, "drop_draft", broken_drop)
        with pytest.raises(RuntimeError, match="drop failed"):
            await client.post("/api/studio/turn", json=studio_turn_body("again"), headers=AUTH)

    assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()


@pytest.mark.parametrize(
    ("client_leaves", "span"),
    [
        pytest.param(True, ("cancelled", "WARNING"), id="client-gone"),
        pytest.param(False, ("failed", "ERROR"), id="inner-cancellation"),
    ],
)
async def test_a_request_cancelled_after_its_claim_ends_the_span_as_cancelled(
    otlp_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    client_leaves: bool,
    span: tuple[str, str],
) -> None:
    """`/turn` claims, and a `CancelledError` ends the request while the
    turn is being opened. When the client left, which cancels the request's
    own task, the claimed segment's span ends `cancelled` at warning level:
    a client gone is no failure. A `CancelledError` an inner task let out,
    with the request's task never cancelled, is a failure."""
    app = build_app(plain_text_part("Hello."))
    studio = app.state.studio
    ended = _recording_span_ends(monkeypatch)
    opening = asyncio.Event()

    async def hanging_open(*args: Any, **kwargs: Any) -> None:
        opening.set()
        if not client_leaves:
            raise asyncio.CancelledError
        await asyncio.Event().wait()

    monkeypatch.setattr(turn_module, "open_turn_on", hanging_open)
    request = asyncio.ensure_future(
        turn_endpoint(studio)(
            TurnRequest.model_validate(studio_turn_body("hi")), authorization=AUTH["Authorization"]
        )
    )
    await asyncio.wait_for(opening.wait(), timeout=5)
    if client_leaves:
        request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request

    assert ended == [span]
    assert not studio.store.lock_for(PRINCIPAL, CONVERSATION).locked()


# --- the span table: every way a segment ends and a turn closes ------------------------
#
# A stream row drives one way a `/turn` segment's stream ends through the
# route, whose owner ends the segment's span (`harness.studio.stream.stream`), with
# a store double answering the closing write as named, or a Stop, a lost
# lease or a client leaving at a named point, and returns the frames that
# stream sent. A closing row drives the requests that close a turn without
# a stream of its own, and names every span they end.


def _close_as(store: StudioStore, result: SegmentClose) -> None:
    """Make the segment's closing write answer `result` without writing:
    `lost` as when another instance took the lease, `failed` as when the
    write did not commit."""

    async def close_segment(*args: Any, **kwargs: Any) -> SegmentClose:
        return result

    store.close_segment = close_segment  # type: ignore[method-assign]


def _stop_before_the_close(store: StudioStore) -> None:
    """Record a Stop on the segment's live lease as its closing write starts,
    after its work ended, as `/cancel` from any instance records one."""
    real = store.close_segment

    async def close_segment(principal: str, conversation_id: str, *args: Any) -> SegmentClose:
        await store.request_cancel(principal, conversation_id)
        return await real(principal, conversation_id, *args)

    store.close_segment = close_segment  # type: ignore[method-assign]


async def _stream_done(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    async with app_client(build_app(plain_text_part("Hello."))) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _stream_paused(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    async with app_client(build_app(*_plan())) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))


async def _stream_paused_close_fails(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    app = build_app(*_plan())
    _close_as(app.state.studio.store, SegmentClose.FAILED)
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))


async def _stream_done_close_fails(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    app = build_app(plain_text_part("Hello."))
    _close_as(app.state.studio.store, SegmentClose.FAILED)
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _stream_done_close_lost(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    app = build_app(plain_text_part("Hello."))
    _close_as(app.state.studio.store, SegmentClose.LOST)
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _stream_lost_at_the_heartbeat(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    app = build_app(*card_parts(), resolver=_HangingResolver(), heartbeat_seconds=0.05)

    async def taken(*args: Any, **kwargs: Any) -> Renewal:
        return Renewal(held=False, stop_id=None)

    app.state.studio.store.renew = taken  # type: ignore[method-assign]
    async with app_client(app) as client:
        return await asyncio.wait_for(
            stream_frames(client, "/api/studio/turn", studio_turn_body()), timeout=5
        )


async def _stream_unavailable_at_the_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    app = build_app(*card_parts(), resolver=_HangingResolver(), heartbeat_seconds=0.05)
    store = app.state.studio.store

    async def unreachable(*args: Any, **kwargs: Any) -> Renewal:
        raise DatabaseUnavailable("unreachable")

    store.renew = unreachable  # type: ignore[method-assign]
    store.lease_deadline = lambda *args: 0.0  # type: ignore[method-assign]
    async with app_client(app) as client:
        return await asyncio.wait_for(
            stream_frames(client, "/api/studio/turn", studio_turn_body()), timeout=5
        )


async def _stream_unavailable_at_a_card_write(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    app = build_app(
        *card_parts(), resolver=canned_search(), executor=ScriptedExecutor(card_results())
    )

    async def unreachable(*args: Any, **kwargs: Any) -> Any:
        raise DatabaseUnavailable("unreachable")

    app.state.studio.store.change_canvas = unreachable  # type: ignore[method-assign]
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body())


async def _stop_mid_run(app: FastAPI, resolver: _HangingResolver) -> list[dict[str, Any]]:
    async with app_client(app) as client:
        streaming = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(resolver.entered.wait(), timeout=5)
        await post_stop(client)
        return await asyncio.wait_for(streaming, timeout=5)


async def _stream_stopped_mid_run(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    resolver = _HangingResolver()
    return await _stop_mid_run(build_app(*card_parts(), resolver=resolver), resolver)


async def _stream_stopped_mid_run_close_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    resolver = _HangingResolver()
    app = build_app(*card_parts(), resolver=resolver)
    _close_as(app.state.studio.store, SegmentClose.FAILED)
    return await _stop_mid_run(app, resolver)


async def _stream_stopped_after_the_pause(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    app = build_app(*_plan())
    _stop_before_the_close(app.state.studio.store)
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))


async def _stream_stopped_after_done(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    app = build_app(plain_text_part("Hello."))
    _stop_before_the_close(app.state.studio.store)
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _stream_failed(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    app = build_app(plain_text_part("Hello."))

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the segment failed")

    for module in (turn_module, claim_module, runner):
        monkeypatch.setattr(module, "keep_turn_records", broken)
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _stream_node_failed(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    app = build_app(plain_text_part("Hello."))
    studio = app.state.studio
    graph = studio.graph

    async def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the node failed")

    start = replace(graph.nodes[graph.start], run=broken)
    monkeypatch.setattr(studio, "graph", replace(graph, nodes={**graph.nodes, graph.start: start}))
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _read_until(
    app: FastAPI,
    until: Callable[[list[dict[str, Any]]], bool],
    enough: asyncio.Event | None = None,
) -> Any:
    """Serve `/turn`'s response until `until` holds for the frames read, or
    `enough` is set, then leave (`_leave`). Returns the frames read."""
    studio = app.state.studio
    response = await turn_endpoint(studio)(
        TurnRequest.model_validate(studio_turn_body()), authorization=AUTH["Authorization"]
    )
    return await leave(response, until, enough)


async def _stream_client_gone_mid_run(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    resolver = _HangingResolver()
    app = build_app(*card_parts(), resolver=resolver)
    return await _read_until(app, lambda frames: False, resolver.entered)


async def _stream_client_gone_at_a_frame(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The client takes the stream's first frame and leaves."""
    app = build_app(*card_parts(), resolver=_HangingResolver())
    return await _read_until(app, bool)


async def _stream_client_gone_after_the_pause_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    app = build_app(*_plan())
    return await _read_until(
        app, lambda frames: any(frame["event"] == "plan.proposed" for frame in frames)
    )


async def _stream_without_its_ending_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    app = build_app(plain_text_part("Hello."))

    async def no_frames(self: Any) -> list[Any]:
        return []

    monkeypatch.setattr(runner.Translator, "finish", no_frames)
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


def _ending_frame(frames: list[dict[str, Any]]) -> str | None:
    """The last ending frame on the wire: `done`, `pause`, or a stream-fatal
    error frame's code; `None` when the stream sent none."""
    ending = None
    for frame in frames:
        if frame["event"] == "done":
            ending = "done"
        elif frame["event"] in ("plan.proposed", "elicitation.request"):
            ending = "pause"
        elif frame["event"] == "error":
            ending = frame["error"]["error"]
    return ending


@pytest.mark.parametrize(
    ("drive", "wire", "span", "saved", "gone"),
    [
        pytest.param(_stream_done, "done", ("done", "DEFAULT"), True, False, id="turn-ends"),
        pytest.param(_stream_paused, "pause", ("paused", "DEFAULT"), True, False, id="turn-pauses"),
        pytest.param(
            _stream_paused_close_fails,
            "transient_unavailable",
            ("unsaved", "ERROR"),
            False,
            False,
            id="turn-pauses-close-fails",
        ),
        pytest.param(
            _stream_done_close_fails,
            "transient_unavailable",
            ("unsaved", "ERROR"),
            False,
            False,
            id="turn-ends-close-fails",
        ),
        pytest.param(
            _stream_done_close_lost,
            "transient_unavailable",
            ("lost", "WARNING"),
            False,
            False,
            id="turn-ends-close-lost",
        ),
        pytest.param(
            _stream_lost_at_the_heartbeat,
            "transient_unavailable",
            ("lost", "WARNING"),
            False,
            False,
            id="heartbeat-loss",
        ),
        pytest.param(
            _stream_unavailable_at_the_heartbeat,
            "transient_unavailable",
            ("lost", "WARNING"),
            False,
            False,
            id="heartbeat-unavailable",
        ),
        pytest.param(
            _stream_unavailable_at_a_card_write,
            "transient_unavailable",
            ("lost", "WARNING"),
            False,
            False,
            id="card-write-unavailable",
        ),
        pytest.param(
            _stream_stopped_mid_run,
            "cancelled",
            ("cancelled", "WARNING"),
            True,
            False,
            id="stop-mid-run",
        ),
        pytest.param(
            _stream_stopped_mid_run_close_fails,
            "cancelled",
            ("cancelled", "WARNING"),
            False,
            False,
            id="stop-mid-run-close-fails",
        ),
        pytest.param(
            _stream_stopped_after_the_pause,
            "cancelled",
            ("cancelled", "WARNING"),
            True,
            False,
            id="stop-after-the-pause",
        ),
        pytest.param(
            _stream_stopped_after_done,
            "done",
            ("done", "DEFAULT"),
            True,
            False,
            id="stop-after-done",
        ),
        pytest.param(
            _stream_node_failed,
            "capability_unavailable",
            ("failed", "ERROR"),
            True,
            False,
            id="turn-fails",
        ),
        pytest.param(
            _stream_failed,
            "capability_unavailable",
            ("unclosed", "ERROR"),
            True,
            False,
            id="segment-fails",
        ),
        pytest.param(
            _stream_without_its_ending_frame,
            "capability_unavailable",
            ("unclosed", "ERROR"),
            True,
            False,
            id="segment-ends-without-its-frame",
        ),
        pytest.param(
            _stream_client_gone_mid_run,
            None,
            ("left", "WARNING"),
            True,
            True,
            id="client-gone-mid-run",
        ),
        pytest.param(
            _stream_client_gone_at_a_frame,
            None,
            ("left", "WARNING"),
            True,
            True,
            id="client-gone-at-a-frame",
        ),
        pytest.param(
            _stream_client_gone_after_the_pause_frame,
            "pause",
            ("paused", "DEFAULT"),
            True,
            False,
            id="client-gone-after-the-pause-frame",
        ),
    ],
)
async def test_a_segment_s_span_names_how_its_stream_ended(
    otlp_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    drive: Callable[[pytest.MonkeyPatch], Any],
    wire: str | None,
    span: tuple[str, str],
    saved: bool,
    gone: bool,
) -> None:
    """The row's stream sends `wire` as its last ending frame. Its segment's
    span ends once with the status and level `harness.studio.stream.stream.ending`
    gives that row, with `dfo.saved` saying whether the closing write
    committed and `dfo.client_gone` whether the client had left."""
    ended = _recording_span_ends(monkeypatch)
    frames = await drive(monkeypatch)
    assert _ending_frame(frames) == wire
    assert ended[-1] == span
    turns = [
        exported for exported in otlp_spans.get_finished_spans() if exported.name == "turn.segment"
    ]
    assert len(turns) == len(ended)
    attributes = turns[-1].attributes or {}
    assert attributes.get("dfo.saved") == str(saved).lower()
    assert attributes.get("dfo.client_gone") == str(gone).lower()
    assert "dfo.stored" not in attributes


# --- the ending table against the real store --------------------------------------
#
# Each row ends a segment's work one way through a route and its real work
# adapter: `/turn`'s first segment, `/interrupt`'s resume of the plan it
# paused on, or `/interrupt`'s rejection of that plan. It makes the closing
# write on the real store end one way by acting on the database first: a
# Stop recorded on the lease, the lease handed to another segment, or the
# conversation's row held locked by another connection past a short
# timeout. The row asserts what the real store returned, the wire and span
# `harness.studio.stream.stream.ending` gives, and what a fresh instance reads
# back.


async def _work_ends_done(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _work_pauses(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    async with app_client(app) as client:
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))


async def _work_fails_at_a_node(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    studio = app.state.studio
    graph = studio.graph

    async def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the node failed")

    start = replace(graph.nodes[graph.start], run=broken)
    monkeypatch.setattr(studio, "graph", replace(graph, nodes={**graph.nodes, graph.start: start}))
    return await _work_ends_done(app, resolver, monkeypatch)


async def _work_stopped(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    return await _stop_mid_run(app, resolver)


async def _work_raises(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the segment failed")

    for module in (turn_module, claim_module, runner):
        monkeypatch.setattr(module, "keep_turn_records", broken)
    return await _work_ends_done(app, resolver, monkeypatch)


async def _work_left(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    return await _read_until(app, lambda frames: False, resolver.entered)


def _interrupt_endpoint(studio: Any) -> Callable[..., Any]:
    router = create_studio_router(studio, settings=Settings())
    return next(
        route.endpoint
        for route in router.routes
        if getattr(route, "path", "") == "/api/studio/interrupt"
    )


class _HangingSurface(ScriptedSurface):
    """`ScriptedSurface`, but its first `call_tool` hangs forever -- the
    resumed segment's crash point every test below abandons A's resume at:
    after `/interrupt`'s own save (the segment claimed, the entry marked
    resuming, the answer recorded) has already landed, but before the
    resumed segment's first plan step -- let alone its closing write --
    completes."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        self.entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class _BrokenSurface(ScriptedSurface):
    """A plan step's tool call fails, so the node running it fails."""

    async def call_tool(self, **kwargs: Any) -> ToolCallResult:
        raise RuntimeError("analysis-mcp went away")


async def _paused_plan(client: httpx2.AsyncClient) -> dict[str, Any]:
    """`/turn`'s first segment, paused on its plan; the plan.proposed frame."""
    return frame_of(
        await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks")),
        "plan.proposed",
    )


async def _plan_approved(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    async with app_client(app) as client:
        plan = await _paused_plan(client)
        return await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )


async def _plan_switched(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    async with app_client(app) as client:
        plan = await _plan_with_a_choice(app, client)
        return await stream_frames(client, "/api/studio/interrupt", _switch_body(plan))


async def _plan_approved_then_stopped(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    hanging = app.state.studio.surface_recorder._surface
    async with app_client(app) as client:
        plan = await _paused_plan(client)
        streaming = asyncio.ensure_future(
            stream_frames(
                client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
            )
        )
        await asyncio.wait_for(hanging.entered.wait(), timeout=5)
        await post_stop(client)
        return await asyncio.wait_for(streaming, timeout=5)


async def _plan_approved_then_raises(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the segment failed")

    async with app_client(app) as client:
        plan = await _paused_plan(client)
        for module in (turn_module, claim_module, runner):
            monkeypatch.setattr(module, "keep_turn_records", broken)
        return await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )


async def _plan_approved_then_left(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    studio = app.state.studio
    async with app_client(app) as client:
        plan = await _paused_plan(client)
    response = await _interrupt_endpoint(studio)(
        InterruptResponse.model_validate(interrupt_body(plan["interrupt_id"], "approve")),
        authorization=AUTH["Authorization"],
    )
    return await leave(response, lambda frames: False, studio.surface_recorder._surface.entered)


async def _plan_rejected(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    async with app_client(app) as client:
        plan = await _paused_plan(client)
        return await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
        )


async def _edit_ends(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    async with app_client(app) as client:
        await _conversation_with_component(client)
        return await stream_frames(client, "/api/studio/turn", edit_body("rename it"))


async def _edit_stopped(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    async with app_client(app) as client:
        await _conversation_with_component(client)
        streaming = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", edit_body("rename it"))
        )
        await asyncio.wait_for(app.state.studio.edit_model.entered.wait(), timeout=5)
        await post_stop(client)
        return await asyncio.wait_for(streaming, timeout=5)


async def _edit_heartbeat_raises(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    studio = app.state.studio

    async def broken(*args: Any, **kwargs: Any) -> None:
        await studio.edit_model.entered.wait()
        raise RuntimeError("the heartbeat failed")

    monkeypatch.setattr(studio, "_heartbeat", broken)
    return await _edit_ends(app, resolver, monkeypatch)


async def _edit_left(
    app: FastAPI, resolver: Any, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    studio = app.state.studio
    async with app_client(app) as client:
        await _conversation_with_component(client)
    response = await turn_endpoint(studio)(
        TurnRequest.model_validate(edit_body("rename it")), authorization=AUTH["Authorization"]
    )
    return await leave(response, lambda frames: False, studio.edit_model.entered)


class _FailingEditModel:
    """An edit model whose draft breaks the edit's rules."""

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        raise ValueError("the edit drafted both a patch and a recreate")


def _edit_app(finish: Finish) -> dict[str, Any]:
    """The search, executor and edit model of an Edit Card driver's app: a
    card turn draws the card the edit then reads, and an edit that ends
    `done` writes it."""
    results = [*card_results(write_token=WRITE_TOKEN), described_view(), VIEW]
    edit_model: Any = _HangingEditModel()
    if finish is Finish.DONE:
        revised = {
            **COMPONENT,
            "revision": 2,
            "fact_summary": {**COMPONENT["fact_summary"], "revision": 2},
        }
        results.append({"outcome": "ok", "frame_refs": [], "component": revised})
        edit_model = ScriptedEditModel(
            {"text": "Renamed the card.", "patch": {"title": "Aid to Kenya"}, "recreate": None}
        )
    elif finish is Finish.FAILED:
        edit_model = _FailingEditModel()
    return {
        "resolver": canned_search(),
        "executor": ScriptedExecutor(results),
        "edit_model": edit_model,
    }


# Each way a route's work ends: its driver, the app's script, the resolver
# its search waits on (`None` for the default), the tool surface its plan
# steps call, and how many closing writes its driver lets through before
# the one under test (the `/turn` that pauses before an `/interrupt`).
_PLAN_SCRIPT = (*_plan(), plain_text_part("Hello."))
_WORK_ENDS: dict[tuple[str, Finish], tuple[Any, tuple[types.Part, ...], bool, Any, int]] = {
    ("turn", Finish.DONE): (_work_ends_done, (plain_text_part("Hello."),), False, None, 0),
    ("turn", Finish.PAUSED): (_work_pauses, tuple(_plan()), False, None, 0),
    ("turn", Finish.FAILED): (_work_fails_at_a_node, (plain_text_part("Hello."),), False, None, 0),
    ("turn", Finish.CANCELLED): (_work_stopped, tuple(card_parts()), True, None, 0),
    ("turn", Finish.UNCLOSED): (_work_raises, (plain_text_part("Hello."),), False, None, 0),
    ("turn", Finish.LEFT): (_work_left, tuple(card_parts()), True, None, 0),
    ("resume", Finish.DONE): (_plan_approved, _PLAN_SCRIPT, False, ScriptedSurface, 1),
    ("resume", Finish.PAUSED): (_plan_switched, tuple(_plan()), False, ScriptedSurface, 1),
    ("resume", Finish.FAILED): (_plan_approved, _PLAN_SCRIPT, False, _BrokenSurface, 1),
    ("resume", Finish.CANCELLED): (
        _plan_approved_then_stopped,
        _PLAN_SCRIPT,
        False,
        _HangingSurface,
        1,
    ),
    ("resume", Finish.UNCLOSED): (
        _plan_approved_then_raises,
        _PLAN_SCRIPT,
        False,
        ScriptedSurface,
        1,
    ),
    ("resume", Finish.LEFT): (_plan_approved_then_left, _PLAN_SCRIPT, False, _HangingSurface, 1),
    ("reject", Finish.DONE): (_plan_rejected, tuple(_plan()), False, ScriptedSurface, 1),
    ("edit", Finish.DONE): (_edit_ends, tuple(card_parts()), False, None, 1),
    ("edit", Finish.FAILED): (_edit_ends, tuple(card_parts()), False, None, 1),
    ("edit", Finish.CANCELLED): (_edit_stopped, tuple(card_parts()), False, None, 1),
    ("edit", Finish.UNCLOSED): (_edit_heartbeat_raises, tuple(card_parts()), False, None, 1),
    ("edit", Finish.LEFT): (_edit_left, tuple(card_parts()), False, None, 1),
}


def _close_on_the_database(
    store: StudioStore, close: SegmentClose, *, after: int = 0
) -> list[SegmentClose]:
    """Make the segment's closing write on the real store end `close` by
    acting on the database before it runs, once `after` closing writes have
    gone through untouched; returns the results the write under test gave."""
    real = store.close_segment
    results: list[SegmentClose] = []
    passed = 0

    async def close_segment(principal: str, conversation_id: str, segment_id: str) -> SegmentClose:
        nonlocal passed
        if passed < after:
            passed += 1
            return await real(principal, conversation_id, segment_id)
        if close is SegmentClose.STOPPED:
            await store.request_cancel(principal, conversation_id)
        if close is SegmentClose.LOST:
            async with shared_engine().begin() as conn:
                await conn.execute(text("UPDATE conversations SET lease_segment_id = 'seg_other'"))
        if close is SegmentClose.FAILED:
            async with shared_engine().begin() as conn:
                await conn.execute(text("SELECT id FROM conversations FOR UPDATE"))
                results.append(await real(principal, conversation_id, segment_id, timeout=0.3))
                return results[-1]
        results.append(await real(principal, conversation_id, segment_id))
        return results[-1]

    store.close_segment = close_segment  # type: ignore[method-assign]
    return results


_SAVED, _STOPPED, _LOST, _FAILED = (
    SegmentClose.SAVED,
    SegmentClose.STOPPED,
    SegmentClose.LOST,
    SegmentClose.FAILED,
)


_CAP = "capability_unavailable"
_TRANSIENT = "transient_unavailable"


_ENDINGS_BY_FINISH = {
    Finish.DONE: [
        (_SAVED, "done", "done", "done"),
        (_LOST, _TRANSIENT, "done", None),
        (_FAILED, _TRANSIENT, "done", None),
    ],
    Finish.PAUSED: [
        (_SAVED, "pause", "paused", None),
        (_STOPPED, "cancelled", "cancelled", "cancelled"),
        (_LOST, _TRANSIENT, "paused", None),
        (_FAILED, _TRANSIENT, "paused", None),
    ],
    Finish.FAILED: [
        (_SAVED, _CAP, "failed", _CAP),
        (_LOST, _CAP, "failed", None),
        (_FAILED, _CAP, "failed", None),
    ],
    Finish.CANCELLED: [
        (_SAVED, "cancelled", "cancelled", "cancelled"),
        (_LOST, "cancelled", "cancelled", None),
        (_FAILED, "cancelled", "cancelled", None),
    ],
    Finish.UNCLOSED: [
        (_SAVED, _CAP, "failed", _CAP),
        (_STOPPED, "cancelled", "cancelled", "cancelled"),
        (_LOST, _TRANSIENT, "running", None),
        (_FAILED, _CAP, "running", None),
    ],
    Finish.LEFT: [
        (_SAVED, None, "running", None),
        (_STOPPED, None, "cancelled", "cancelled"),
        (_LOST, None, "running", None),
        (_FAILED, None, "running", None),
    ],
}


def _endings(route: str, finish: Finish) -> list[Any]:
    """The cells of `finish`'s row of the ending table `route` reaches, as
    `(route, finish, close, wire, cursor, recorded)`. A resume whose work
    raises does so before its segment runs, so its turn stays paused where
    `/turn`'s stays running. An Edit Card stream opens no turn on the loop,
    so the only cursor is the card turn's before it, `done`, and its closing
    write never finds a Stop live for a turn with no cursor."""
    paused = route == "resume" and finish is Finish.UNCLOSED
    if route == "edit":
        return [
            (route, finish, close, wire, "done", recorded)
            for close, wire, _, recorded in _ENDINGS_BY_FINISH[finish]
            if close is not _STOPPED
        ]
    return [
        (
            route,
            finish,
            close,
            wire,
            "paused" if paused and cursor == "running" else cursor,
            recorded,
        )
        for close, wire, cursor, recorded in _ENDINGS_BY_FINISH[finish]
    ]


@pytest.mark.parametrize(
    ("route", "finish", "close", "wire", "cursor", "recorded"),
    [
        *(
            row
            for finish in Finish
            if finish in _ENDINGS_BY_FINISH
            for row in _endings("turn", finish)
        ),
        *(
            row
            for finish in Finish
            if finish in _ENDINGS_BY_FINISH
            for row in _endings("resume", finish)
        ),
        *_endings("reject", Finish.DONE),
        *(
            row
            for finish in Finish
            if ("edit", finish) in _WORK_ENDS
            for row in _endings("edit", finish)
        ),
    ],
    ids=str,
)
async def test_every_ending_this_route_reaches_holds_on_the_real_store(
    otlp_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    finish: Finish,
    close: SegmentClose,
    wire: str | None,
    cursor: str,
    recorded: str | None,
) -> None:
    """The work `route` streams ends `finish` and the real store's closing
    write ends `close`. The stream's last ending frame is `wire`, the span
    ends on the status `ending` gives that cell with `dfo.saved` saying
    whether the write committed, and a fresh instance reads the turn's
    cursor as `cursor`, the record closed on `recorded` (open for `None`),
    and the lease cleared exactly when the write committed."""
    drive, script, hangs, surface, after = _WORK_ENDS[route, finish]
    resolver = _HangingResolver() if hangs else None
    kwargs: dict[str, Any] = {
        "resolver": resolver,
        "tool_surface": surface() if surface is not None else None,
    }
    if route == "edit":
        kwargs |= _edit_app(finish)
    app = build_app(*script, **kwargs)
    results = _close_on_the_database(app.state.studio.store, close, after=after)
    ended = _recording_span_ends(monkeypatch)

    frames = await drive(app, resolver, monkeypatch)

    assert results == [close]
    end = ending(WorkEnd(finish), close)
    assert _ending_frame(frames) == wire
    assert ended[-1][0] == end.status.value
    spans = [span for span in otlp_spans.get_finished_spans() if span.name == "turn.segment"]
    assert len(spans) == len(ended) == after + 1
    assert (spans[-1].attributes or {}).get("dfo.saved") == str(end.saved).lower()
    assert await _turn_statuses() == [cursor]
    async with shared_engine().connect() as conn:
        lease = (
            await conn.execute(text("SELECT lease_segment_id FROM conversations"))
        ).scalar_one()
    assert (lease is None) is end.saved
    stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert stored.turn.recorded is (recorded is not None)
    if recorded is not None:
        assert stored.turns[-1].get("error", "done") == recorded


async def test_a_declined_plan_whose_client_left_before_the_first_chunk_is_recorded() -> None:
    """The client of an `/interrupt` that declines the plan is gone before
    the response's first chunk: the server's send raises at once, so the
    response sets the client-gone flag before the owner first runs. The
    owner records the rejection before anything else, so the turn its
    cursor closed is recorded on its reply and the lease is cleared."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    studio = app.state.studio
    async with app_client(app) as client:
        plan = await _paused_plan(client)
    response = await _interrupt_endpoint(studio)(
        InterruptResponse.model_validate(interrupt_body(plan["interrupt_id"], "reject")),
        authorization=AUTH["Authorization"],
    )

    async def receive() -> dict[str, Any]:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def send(message: dict[str, Any]) -> None:
        raise OSError("the client is gone")

    scope = {"type": "http", "asgi": {"spec_version": "2.4"}, "method": "POST", "headers": []}
    with pytest.raises(ClientDisconnect):
        await asyncio.wait_for(response(scope, receive, send), timeout=10)

    stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert stored.turn.recorded
    assert "error" not in stored.turns[-1]
    assert stored.segment is None


async def test_an_edit_card_stopped_and_left_before_its_next_renewal_is_recorded_cancelled() -> (
    None
):
    """A Stop from another instance lands on an Edit Card stream's lease,
    and the client leaves before the stream's heartbeat next renews. The
    owner cuts the edit off as left, and its closing write acts on the Stop
    its own lease carries: the turn, which has no cursor, is recorded
    `cancelled`, the lease is cleared and no Stop stays live."""
    app = build_app(*card_parts(), **_edit_app(Finish.LEFT))
    studio = app.state.studio
    async with app_client(app) as client:
        await _conversation_with_component(client)
    response = await turn_endpoint(studio)(
        TurnRequest.model_validate(edit_body("rename it")), authorization=AUTH["Authorization"]
    )
    stopped = asyncio.Event()

    async def stop_elsewhere() -> None:
        await studio.edit_model.entered.wait()
        app_b = build_app(tool_surface=ScriptedSurface(), store=StudioStore(shared_engine()))
        async with app_client(app_b) as client_b:
            assert (await post_stop(client_b)).status_code == 204
        stopped.set()

    stopping = asyncio.create_task(stop_elsewhere())
    frames = await leave(response, lambda frames: False, stopped)
    await stopping

    assert _ending_frame(frames) is None
    stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert stored.turn.recorded
    assert stored.turns[-1]["error"] == "cancelled"
    assert stored.segment is None
    assert not await StudioStore(shared_engine()).stop_live(PRINCIPAL, CONVERSATION)


async def _close_claim_refused_before_its_save(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(plain_text_part("Hello."))

    async def claimed_elsewhere(
        principal: str, conversation_id: str, *args: Any, **kwargs: Any
    ) -> None:
        raise ConversationStale(conversation_id)

    app.state.studio.store.claim_turn_lease = claimed_elsewhere  # type: ignore[method-assign]
    async with app_client(app) as client:
        refused = await client.post("/api/studio/turn", json=studio_turn_body("hi"), headers=AUTH)
    assert refused.status_code == 409


async def _close_failure_after_the_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(plain_text_part("Hello."))

    async def unavailable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("turn store unavailable")

    monkeypatch.setattr(turn_module, "open_turn_on", unavailable)
    async with app_client(app) as client:
        with pytest.raises(RuntimeError):
            await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _close_cancel_after_the_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(plain_text_part("Hello."))
    studio = app.state.studio
    opening = asyncio.Event()

    async def hanging(*args: Any, **kwargs: Any) -> None:
        opening.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(turn_module, "open_turn_on", hanging)
    request = asyncio.ensure_future(
        turn_endpoint(studio)(
            TurnRequest.model_validate(studio_turn_body("hi")), authorization=AUTH["Authorization"]
        )
    )
    await asyncio.wait_for(opening.wait(), timeout=5)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request


async def _close_answer_refused_after_its_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    turns = app.state.studio.turns
    real_open_cursor = turns.open_cursor
    reads: list[int] = []

    async def moved_after_the_claim(*args: Any, **kwargs: Any) -> Any:
        # The read after the claim finds the turn no longer paused there.
        reads.append(1)
        return None if len(reads) == 2 else await real_open_cursor(*args, **kwargs)

    async with app_client(app) as client:
        plan = frame_of(
            await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks")),
            "plan.proposed",
        )
        reads.clear()
        monkeypatch.setattr(turns, "open_cursor", moved_after_the_claim)
        moved = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "approve"),
            headers=AUTH,
        )
    assert moved.status_code == 409


async def _close_cancel_of_a_paused_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    async with app_client(build_app(*_plan())) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        await post_stop(client)


async def _close_cancel_of_a_turn_its_client_left(monkeypatch: pytest.MonkeyPatch) -> None:
    resolver = _HangingResolver()
    app = build_app(*card_parts(), resolver=resolver)
    await _read_until(app, lambda frames: False, resolver.entered)
    async with app_client(app) as client:
        assert (await post_stop(client)).status_code == 204


async def _crashed_first_segment(app: FastAPI) -> None:
    """The first segment's instance claimed the turn and died before it
    opened: the turn is stored begun, its lease dropped, and its span never
    reached the trace."""
    store = app.state.studio.store
    live = await store.create(PRINCIPAL, CONVERSATION)
    live.begin_turn()
    live.turn.user_message = "q"
    segment_id = store.claim_segment(PRINCIPAL, CONVERSATION)
    await store.save(PRINCIPAL, CONVERSATION)
    await store.drop_lease(PRINCIPAL, CONVERSATION, segment_id)


async def _close_cancel_of_a_turn_never_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app()
    await _crashed_first_segment(app)
    async with app_client(app) as client:
        assert (await post_stop(client)).status_code == 204


async def _close_turn_over_a_stopped_turn_left_open(monkeypatch: pytest.MonkeyPatch) -> None:
    resolver = _HangingResolver()
    app = build_app(search_call("aid to Kenya"), plain_text_part("Hello."), resolver=resolver)
    await _read_until(app, lambda frames: False, resolver.entered)
    # Another instance claims, takes a Stop on its lease and dies: the Stop
    # stays live for the turn left open, with no holder to act on it.
    other = StudioStore(shared_engine())
    await other.load(PRINCIPAL, CONVERSATION)
    segment_id = other.claim_segment(PRINCIPAL, CONVERSATION)
    await other.save(PRINCIPAL, CONVERSATION)
    assert await other.request_cancel(PRINCIPAL, CONVERSATION)
    await other.drop_lease(PRINCIPAL, CONVERSATION, segment_id)
    assert await _stop_live()
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _close_turn_over_a_paused_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    async with app_client(build_app(*_plan(), plain_text_part("Hello."))) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _close_turn_over_a_crashed_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(*_plan(), plain_text_part("Hello."))
    store = app.state.studio.store
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        # The answer's segment claimed the pause on an instance that then
        # died: its entry is resuming, and its span never reached the trace.
        live = store.current(PRINCIPAL, CONVERSATION)
        assert live is not None
        for pending in live.pending.values():
            pending.resuming_segment = "seg_crashed"
        await store.save(PRINCIPAL, CONVERSATION)
        await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _close_turn_over_a_crashed_first_segment(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(plain_text_part("Hello."))
    await _crashed_first_segment(app)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))


async def _close_turn_over_one_that_failed_before_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = build_app(plain_text_part("Hello."))

    async def unavailable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("turn store unavailable")

    async with app_client(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(turn_module, "open_turn_on", unavailable)
            with pytest.raises(RuntimeError):
                await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))
        await stream_frames(client, "/api/studio/turn", studio_turn_body("hi again"))


_DONE = ("done", "DEFAULT")
_PAUSED = ("paused", "DEFAULT")
_ABANDONED = ("abandoned", "WARNING")
_CANCELLED = ("cancelled", "WARNING")
_LEFT = ("left", "WARNING")


@pytest.mark.parametrize(
    ("drive", "spans", "closes"),
    [
        pytest.param(
            _close_claim_refused_before_its_save,
            [("not_started", "WARNING")],
            [],
            id="claim-refused-before-its-save",
        ),
        pytest.param(
            _close_failure_after_the_claim,
            [("failed", "ERROR")],
            [],
            id="failure-after-the-claim",
        ),
        pytest.param(_close_cancel_after_the_claim, [_CANCELLED], [], id="cancel-after-the-claim"),
        pytest.param(
            _close_answer_refused_after_its_claim,
            [_PAUSED, ("not_started", "WARNING")],
            [],
            id="answer-refused-after-its-claim",
        ),
        pytest.param(
            _close_cancel_of_a_paused_turn,
            [_PAUSED],
            ["cancelled"],
            id="cancel-of-a-paused-turn",
        ),
        pytest.param(
            _close_cancel_of_a_turn_its_client_left,
            [_LEFT],
            ["cancelled"],
            id="cancel-of-a-turn-its-client-left",
        ),
        pytest.param(
            _close_cancel_of_a_turn_never_opened,
            [],
            ["cancelled"],
            id="cancel-of-a-turn-never-opened",
        ),
        pytest.param(
            _close_turn_over_a_stopped_turn_left_open,
            [_LEFT, _DONE],
            ["cancelled", None],
            id="turn-over-a-stopped-turn-left-open",
        ),
        pytest.param(
            _close_turn_over_a_paused_turn,
            [_PAUSED, _DONE],
            ["abandoned", None],
            id="turn-over-a-pause",
        ),
        pytest.param(
            _close_turn_over_a_crashed_resume,
            [_PAUSED, _DONE],
            ["abandoned", None],
            id="turn-over-a-crashed-resume",
        ),
        pytest.param(
            _close_turn_over_a_crashed_first_segment,
            [_DONE],
            ["abandoned", None],
            id="turn-over-a-crashed-first-segment",
        ),
        pytest.param(
            _close_turn_over_one_that_failed_before_streaming,
            [("failed", "ERROR"), _DONE],
            [None],
            id="turn-over-one-that-failed-before-streaming",
        ),
    ],
)
async def test_a_turn_closed_without_a_stream_of_its_own_ends_its_spans_as_the_table_says(
    otlp_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    drive: Callable[[pytest.MonkeyPatch], Any],
    spans: list[tuple[str, str]],
    closes: list[str | None],
) -> None:
    """Every segment span a row's requests end has the status and level of
    that way of ending (`record_unstreamed_span`, or the stream's owner), in
    the order they end, and each is exported once. A turn closed with no
    segment of its own running opens no span: the write that commits its
    close writes its `turn` outcome, with the close's code (`closes`)."""
    ended = _recording_span_ends(monkeypatch)
    outcomes = _spy_outcomes(monkeypatch)
    await drive(monkeypatch)
    assert ended == spans
    assert _turn_spans(otlp_spans) == len(spans)
    assert [error for _, error in outcomes] == closes


class ScriptedPlanner:
    """A `PlannerModel`, standing in for `harness.agents.host.adapter`.

    Builds a real, translated `harness.plan.model.plan.Plan` directly rather than
    running the planner agent and its translator (covered model-free in
    `test_planner_adapter.py`). It proves the wire from a `harness.plan.model.plan.Plan`-
    shaped payload to the plan card: any `PlannerModel`, including the real
    `harness.agents.host.adapter.PlannerAdapter`, returns that same shape, so a
    planner that settles a decision with the user reaches the plan card as
    written here.
    """

    def __init__(self, schemas: list[ToolSchema]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._schemas = {schema.name: schema for schema in schemas}

    async def __call__(
        self, *, question: str, prior_plan: dict[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        self.calls.append({"question": question, "prior_plan": prior_plan, **kwargs})
        decision = Decision(
            slot="window",
            description="Which years?",
            options=["2015-2024", "since 2018"],
            chosen="since 2018",
            resolved_by=ResolvedBy.USER,
            rationale="the user's explicit preference",
        )
        dataset = DatasetRequirement(
            id="spending",
            decision_ids=["window"],
            measure="health spending",
            entities=[Entity(name="Kenya", role="recipient")],
            period=Period(start=2018, end=2024),
        )
        growth = GrowthRequirement(
            id="growth",
            decision_ids=["window"],
            input_id="spending",
            window_start=2018,
            window_end=2024,
        )
        draft = (
            PlannerPlan.model_validate(prior_plan).amend(
                decisions=[decision], evidence_requirements=[dataset, growth]
            )
            if prior_plan is not None
            else PlannerPlan(
                question=question, decisions=[decision], evidence_requirements=[dataset, growth]
            )
        )
        translation = Translation(
            operations=[
                RetrieveOperation(id="get_data", requirement_id=dataset.id, spec_id=SPEC_A),
                GrowthOperation(
                    id="growth",
                    requirement_id=growth.id,
                    input="get_data",
                    window_start=2018,
                    window_end=2024,
                ),
            ],
            terminal=["growth"],
        )
        get_data_schema = self._schemas["get_data"]
        growth_schema = self._schemas["growth"]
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
                    id="growth",
                    operation_id="growth",
                    tool=ToolId(server="analysis-mcp", name="growth"),
                    args={"window_start": "2018", "window_end": "2024"},
                    bindings={"frame_ref": {"from_step": "get_data", "output": "frame_ref"}},
                    input_schema_hash=growth_schema.input_schema_hash,
                    output_schema_hash=growth_schema.output_schema_hash,
                    implementation_version=growth_schema.version,
                ),
            ],
            sources=[
                SelectedSource(spec_id=SPEC_A, sentence="health spending in Kenya", has_data=True)
            ],
            # No evidence bindings: this test is about the wire, not the
            # evidence check, and a hand-built plan carries no real source
            # discovery to check a manifest against.
            evidence_bindings=[],
            terminal_steps=["growth"],
        )
        plan = draft.with_translation(translation=translation, workflow=workflow)
        return {
            "plan": plan.model_dump(mode="json"),
            "summary": {"version": plan.version, "revision": plan_revision(plan)},
        }


async def test_a_planners_own_labels_and_decisions_reach_the_plan_card(
    real_schemas: list[ToolSchema],
) -> None:
    """`plan.proposed`'s steps, decisions, requirements and operations are
    composed by `harness.cards.plan_card.display` from the planner's real
    `harness.plan.model.plan.Plan`, not the scripted record's bare tool names. Approving still ends
    the turn
    cleanly by the revision key, and runs the workflow's steps through
    `execute_approved_plan` against a real `ToolSurface`: every step produces
    an `activity.step` frame with a real `duration_ms`, not merely a subset
    of them.
    """
    planner = ScriptedPlanner(real_schemas)
    app = build_app(
        *_plan(),
        planner=planner,
        tool_surface=_fixture_surface(real_schemas, analysis_tool="growth"),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")

        assert [step["label"] for step in plan["steps"]] == [
            "Fetch health spending for Kenya",
            "Growth in health spending, 2018-2024",
        ]
        assert plan["steps"][0]["description"].startswith("Retrieves health spending")
        assert len(plan["revision"]) == 64  # a sha256 hex digest
        assert plan["requirements"][0]["kind"] == "dataset"
        assert plan["operations"][0]["kind"] == "retrieve"
        # `user` was unreachable while the planner hardcoded planner_default.
        assert plan["decisions"][0]["resolved_by"] == "user"

        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    # The revision key matched, so `approve` routed "approved" and the turn
    # ran to completion with no error -- proof the gate itself works.
    assert frame_events(second)[-1] == "done"
    # The planner drafted for the agent's brief.
    assert planner.calls[0]["question"] == "q with forks"
    # Every step of the two-step workflow produced its own activity frame,
    # each timed by `RecordingSurface` -- not merely "some frames exist".
    steps = [
        f
        for f in second
        if f["event"] == "activity.step" and f.get("tool") and f["status"] != "running"
    ]
    assert [step["tool"] for step in steps] == ["get_data", "growth"]
    assert all(step["status"] == "complete" for step in steps)
    assert all(step["duration_ms"] > 0 for step in steps)


_POLLING = "Preparing the dataset (in progress, 12s)"


def _tool_steps(frames: list[dict[str, Any]]) -> list[tuple[str, str, str, str | None]]:
    """Every tool step's `activity.step` frame, as (step_id, tool, status, detail)."""
    return [
        (frame["step_id"], frame["tool"], frame["status"], frame.get("detail"))
        for frame in frames
        if frame["event"] == "activity.step" and frame.get("tool")
    ]


class _PollsOnceSurface(ScriptedSurface):
    """`ScriptedSurface`, whose `get_data` reports once and waits a moment
    before it answers, as data-mcp waits between two polls."""

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if op == "get_data" and on_progress is not None:
            on_progress(ProgressReport(progress=12, message=_POLLING))
            await asyncio.sleep(0.05)
        return await super().call_tool(op=op, arguments=arguments)


async def test_a_polled_get_data_step_updates_one_activity_line_until_it_completes() -> None:
    """While `get_data` waits on a background operation, its step streams a
    `running` frame carrying data-mcp's report; once the call answers, the
    line drops the report and shows the step's description again, then completes
    on the same `step_id`. Studio keeps one
    Activity line per step, so the plan's two steps still read as two
    lines. A plan step's surface call is the only place progress reaches
    the wire: the agent's `fetch` calls `get_data` with none."""
    app = build_app(*_plan(), tool_surface=_PollsOnceSurface())
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    steps = _tool_steps(second)
    get_data = [step for step in steps if step[1] == "get_data"]
    source = "life expectancy at birth in Kenya, 1960 to 2023"
    assert [(status, detail) for _, _, status, detail in get_data] == [
        ("running", f"{_POLLING} \u00b7 step 1 of 2"),
        ("running", f"step 1 of 2 \u00b7 {source}"),
        ("complete", "64 observations \u00b7 World Development Indicators"),
    ]
    assert len({step_id for step_id, *_ in get_data}) == 1
    plan_lines = {step_id for step_id, tool, *_ in steps if tool in ("get_data", "aggregate")}
    assert len(plan_lines) == len(plan["steps"]) == 2
    assert frame_events(second)[-1] == "done"


class _PollsThenHangsSurface(ScriptedSurface):
    """`ScriptedSurface`, whose `get_data` reports once and then never answers."""

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if op == "get_data":
            if on_progress is not None:
                on_progress(ProgressReport(progress=12, message=_POLLING))
            await asyncio.Event().wait()
        return await super().call_tool(op=op, arguments=arguments)


class _BusySurface(ScriptedSurface):
    """`ScriptedSurface`, whose `get_data` is always busy and names a 30s wait."""

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if op == "get_data":
            refusal = {
                "code": "service_unavailable",
                "message": "the dataset service is busy",
                "retry_mode": "retry_after_delay",
                "retry_after_s": 30,
            }
            return ToolCallResult(is_error=True, structured_content=refusal, text="busy")
        return await super().call_tool(op=op, arguments=arguments)


@pytest.mark.parametrize(
    "surface", [_PollsThenHangsSurface(), _BusySurface()], ids=["mid-call", "retry-delay"]
)
async def test_a_step_its_budget_cuts_off_closes_its_activity_line_as_failed(
    monkeypatch: pytest.MonkeyPatch, surface: ToolSurface
) -> None:
    """A step whose budget runs out mid-call, or during a retry's delay,
    streamed `running` frames and never returned a result. Its line still
    ends on a `failed` frame before the turn moves on to its reply, so Studio
    shows no step waiting after the run is over. A data service that did not
    answer closes the turn with no second plan to approve."""
    monkeypatch.setattr(
        "harness.pipeline.execution.run.step_budget_s", lambda *_args, **_kwargs: 0.2
    )
    app = build_app(*_plan(), tool_surface=surface)
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    get_data = [frame for frame in second if frame.get("tool") == "get_data"]
    assert len({frame["step_id"] for frame in get_data}) == 1
    assert {frame["status"] for frame in get_data[:-1]} == {"running"}
    assert get_data[-1]["status"] == "failed"
    assert is_user_sentence(get_data[-1]["detail"])
    assert get_data[-1]["duration_ms"] is not None
    events = frame_events(second)
    assert "plan.proposed" not in events
    assert events[-1] == "done"
    assert second.index(get_data[-1]) < events.index("message.delta")


async def test_planner_lines_and_plan_step_lines_never_share_a_step_id_across_an_approval() -> None:
    """Studio resumes an approved turn into the Activity entry the plan was
    drafted in and matches lines by `step_id`, so a plan step's id must
    differ from every planner line's id in the segment before it."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    planner_lines = {
        frame["step_id"]
        for frame in first
        if frame["event"] == "activity.step" and frame["label"] == "Working on a plan"
    }
    step_lines = {
        frame["step_id"]
        for frame in second
        if frame["event"] == "activity.step" and frame.get("tool") in ("get_data", "aggregate")
    }
    assert len(planner_lines) == 1
    assert len(step_lines) == len(plan["steps"]) == 2
    assert planner_lines.isdisjoint(step_lines)


async def test_an_approval_the_approve_node_refuses_sends_no_approved_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The approve node takes no approval whose time it cannot read, and routes the
    answer to the planner as an amendment: the stream offers the plan again and
    names no approved plan."""
    monkeypatch.setattr(approve_module, "_answered_at", lambda answer: None)
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")

        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    events = frame_events(second)
    assert "plan.approved" not in events
    assert events[-1] == "plan.proposed"


async def test_amend_yields_plan_versioned_then_a_fresh_proposal() -> None:
    executor = ScriptedExecutor()
    app = build_app(
        *_plan("q with forks", *_charts_the_plan()),
        executor=executor,
        tool_surface=ScriptedSurface(),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan_v1 = frame_of(first, "plan.proposed")

        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(plan_v1["interrupt_id"], "amend", "use commitments"),
        )

        events = frame_events(second)
        assert events[-1] == "plan.proposed"
        assert "plan.approved" not in events
        versioned = frame_of(second, "plan.versioned")
        assert versioned["version"] == 2
        assert versioned["supersedes"] == plan_v1["plan_version_id"]
        plan_v2 = frame_of(second, "plan.proposed")
        assert plan_v2["version"] == 2
        assert plan_v2["interrupt_id"] != plan_v1["interrupt_id"]
        assert executor.calls == []

        third = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan_v2["interrupt_id"], "approve")
        )

    assert frame_events(third)[-1] == "done"
    assert frame_events(third).count("plan.approved") == 1
    assert frame_of(third, "plan.approved")["version"] == 2
    # The plan's own steps ran through `tool_surface`; `executor` only saw
    # the hand-back describe the plan's frame, then the chart.
    assert [c["tool"] for c in executor.calls] == ["describe_frame", "write_component"]


async def test_reject_ends_the_turn_without_computing() -> None:
    executor = ScriptedExecutor()
    async with app_client(build_app(*_plan(), executor=executor)) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")

        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
        )

    assert frame_events(second) == ["message.complete", "done"]
    assert executor.calls == []


class _UnrelatedPlansPlanner:
    """A `PlannerModel` that ignores `prior_plan`: every call starts a fresh
    `harness.plan.model.plan.Plan` at version 1, for a different measure each time --
    standing in for a planner that reads an amendment as a new question rather
    than a revision. Two calls in one conversation then both draft a
    version-1 plan with nothing else in common, the exact shape that makes
    the bare integer ambiguous across them."""

    def __init__(self, measures: list[str], schemas: list[ToolSchema]) -> None:
        self._measures = iter(measures)
        self.calls: list[dict[str, Any]] = []
        self._schemas = {schema.name: schema for schema in schemas}

    async def __call__(self, *, question: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"question": question, **kwargs})
        measure = next(self._measures)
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
            measure=measure,
            entities=[Entity(name="Kenya", role="recipient")],
            period=Period(start=2015, end=2024),
        )
        growth = GrowthRequirement(
            id="growth",
            decision_ids=["window"],
            input_id="spending",
            window_start=2015,
            window_end=2024,
        )
        draft = PlannerPlan(
            question=question, decisions=[decision], evidence_requirements=[dataset, growth]
        )
        translation = Translation(
            operations=[
                RetrieveOperation(id="get_data", requirement_id=dataset.id, spec_id=SPEC_A),
                GrowthOperation(
                    id="growth",
                    requirement_id=growth.id,
                    input="get_data",
                    window_start=2015,
                    window_end=2024,
                ),
            ],
            terminal=["growth"],
        )
        get_data_schema = self._schemas["get_data"]
        growth_schema = self._schemas["growth"]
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
                    id="growth",
                    operation_id="growth",
                    tool=ToolId(server="analysis-mcp", name="growth"),
                    args={"window_start": "2015", "window_end": "2024"},
                    bindings={"frame_ref": {"from_step": "get_data", "output": "frame_ref"}},
                    input_schema_hash=growth_schema.input_schema_hash,
                    output_schema_hash=growth_schema.output_schema_hash,
                    implementation_version=growth_schema.version,
                ),
            ],
            sources=[SelectedSource(spec_id=SPEC_A, sentence=measure, has_data=True)],
            # No evidence bindings, per `ScriptedPlanner`'s note above.
            evidence_bindings=[],
            terminal_steps=["growth"],
        )
        plan = draft.with_translation(translation=translation, workflow=workflow)
        return {"plan": plan.model_dump(mode="json"), "summary": {"version": plan.version}}


async def test_a_stale_plan_card_cannot_approve_a_later_plan(
    real_schemas: list[ToolSchema],
) -> None:
    """Two unrelated plans can both land at version 1 (`_UnrelatedPlansPlanner`),
    so approval must key off the plan card's own revision, not its version
    number, through the served path. Card 1's interrupt id is consumed by
    the amend that requested card 2, so
    replaying it 404s rather than reaching for whatever plan is now pending,
    and only card 2's own id approves card 2. A replay naming card 1's
    revision is refused 409 with card 2 to show in its place."""
    planner = _UnrelatedPlansPlanner(["first measure", "second measure"], real_schemas)
    app = build_app(
        *_plan(),
        planner=planner,
        tool_surface=_fixture_surface(real_schemas, analysis_tool="growth"),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        card1 = frame_of(first, "plan.proposed")
        assert card1["version"] == 1

        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(card1["interrupt_id"], "amend", "a different question entirely"),
        )
        card2 = frame_of(second, "plan.proposed")
        assert card2["version"] == 1  # unrelated to card 1, also fresh at version 1
        assert card2["revision"] != card1["revision"]
        assert card2["interrupt_id"] != card1["interrupt_id"]

        # card 1's id was consumed by the amend request; it cannot be replayed
        # to approve whatever plan is pending now (card 2).
        replay = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(card1["interrupt_id"], "approve"),
            headers=AUTH,
        )
        assert replay.status_code == 404

        stale = await client.post(
            "/api/studio/interrupt",
            json={
                **interrupt_body(card1["interrupt_id"], "approve"),
                "plan_revision": card1["revision"],
            },
            headers=AUTH,
        )
        assert stale.status_code == 409
        assert stale.json()["constraint_id"] == "plan_revision_stale"
        assert stale.json()["current_plan"] == card2

        third = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(card2["interrupt_id"], "approve")
        )

    assert frame_events(third)[-1] == "done"


_BUDGET_EXHAUSTED_TEXT = (
    "This request has used its budget of 4 plan drafts, so nothing was "
    "recorded. Your next message starts with a fresh budget."
)
# `harness.graph`'s `planner` node appends this when it routes a refusal
# back to `approve` with a plan still `PENDING_APPROVAL`: the planner's own
# sentence states facts it can verify from inside one turn; the node adds
# the approvability claim, since only it holds `ctx.state["plan"]`.
_STILL_APPROVABLE_TEXT = (
    f"{_BUDGET_EXHAUSTED_TEXT} Version 1 is still there to approve; anything "
    "past that needs a new question."
)


class _RefusingAmendPlanner:
    """A `PlannerModel` that drafts once for real, then answers every later
    call with `PlannerAdapter`'s own `BUDGET_EXHAUSTED` shape -- standing in
    for a real adapter whose amendment round hits `MAX_PLAN_ROUNDS`, without
    needing a real model to drive it there."""

    def __init__(self, schemas: list[ToolSchema]) -> None:
        self._schemas = {schema.name: schema for schema in schemas}
        self.calls = 0

    async def __call__(self, *, question: str, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        if self.calls > 1:
            return {"refused": {"text": _BUDGET_EXHAUSTED_TEXT}}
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
        growth = GrowthRequirement(
            id="growth",
            decision_ids=["window"],
            input_id="spending",
            window_start=2015,
            window_end=2024,
        )
        draft = PlannerPlan(
            question=question, decisions=[decision], evidence_requirements=[dataset, growth]
        )
        translation = Translation(
            operations=[
                RetrieveOperation(id="get_data", requirement_id=dataset.id, spec_id=SPEC_A),
                GrowthOperation(
                    id="growth",
                    requirement_id=growth.id,
                    input="get_data",
                    window_start=2015,
                    window_end=2024,
                ),
            ],
            terminal=["growth"],
        )
        get_data_schema = self._schemas["get_data"]
        growth_schema = self._schemas["growth"]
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
                    id="growth",
                    operation_id="growth",
                    tool=ToolId(server="analysis-mcp", name="growth"),
                    args={"window_start": "2015", "window_end": "2024"},
                    bindings={"frame_ref": {"from_step": "get_data", "output": "frame_ref"}},
                    input_schema_hash=growth_schema.input_schema_hash,
                    output_schema_hash=growth_schema.output_schema_hash,
                    implementation_version=growth_schema.version,
                ),
            ],
            sources=[SelectedSource(spec_id=SPEC_A, sentence="health spending", has_data=True)],
            evidence_bindings=[],
            terminal_steps=["growth"],
        )
        plan = draft.with_translation(translation=translation, workflow=workflow)
        return {"plan": plan.model_dump(mode="json"), "summary": {}}


async def test_a_refused_amendment_still_offers_the_pending_version_for_approval(
    real_schemas: list[ToolSchema],
) -> None:
    """`PlannerAdapter`'s own `MAX_PLAN_ROUNDS` cap can refuse an amendment
    outright (`{"refused": {"text": ...}}`). The plan the user was already
    looking at is still `PENDING_APPROVAL` and untouched by that refusal,
    so the served turn re-offers it for approval instead of ending the
    turn on it: the refusal's own sentence streams as a message and a
    fresh `plan.proposed` for the very same version follows, answerable
    with the same revision the first card carried -- not merely a refusal
    sentence that says so.
    """
    executor = ScriptedExecutor()
    app = build_app(
        *_plan("kenya debt"),
        executor=executor,
        planner=_RefusingAmendPlanner(schemas=real_schemas),
        tool_surface=_fixture_surface(real_schemas, analysis_tool="growth"),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("kenya debt"))
        plan_v1 = frame_of(first, "plan.proposed")

        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(plan_v1["interrupt_id"], "amend", "use commitments"),
        )

        # No new version: the refused redraft recorded nothing, so there is
        # nothing to supersede the first card with.
        assert "plan.versioned" not in frame_events(second)
        message = frame_of(second, "message.complete")
        assert message["text"] == _STILL_APPROVABLE_TEXT
        plan_again = frame_of(second, "plan.proposed")
        assert plan_again["version"] == plan_v1["version"]
        assert plan_again["revision"] == plan_v1["revision"]
        # A fresh interrupt, even though the plan under it did not change --
        # the one the user was first shown was consumed by the amend answer.
        assert plan_again["interrupt_id"] != plan_v1["interrupt_id"]

        third = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(plan_again["interrupt_id"], "approve"),
        )

    assert frame_events(third)[-1] == "done"
    assert "write_component" not in [c["tool"] for c in executor.calls]


_QUESTION_FIXED_TEXT = (
    "The plan already on record answers this turn's question, so this "
    "was not recorded as a change to it. Ask the other question as its "
    "own message."
)


class _RestartRefusingPlanner(_RefusingAmendPlanner):
    """`_RefusingAmendPlanner`, refusing every later call the way a real
    `PlannerAdapter` refuses an amendment its model reads as a different
    question (a `plan` call with `new_question`): `QUESTION_FIXED`. Records every call's own `question`
    and `amendment`."""

    def __init__(self, schemas: list[ToolSchema]) -> None:
        super().__init__(schemas)
        self.questions_seen: list[str] = []
        self.amendments_seen: list[str | None] = []

    async def __call__(self, *, question: str, **kwargs: Any) -> dict[str, Any]:
        self.questions_seen.append(question)
        self.amendments_seen.append(kwargs.get("amendment"))
        if self.calls > 0:
            self.calls += 1
            return {
                "refused": {
                    "text": _QUESTION_FIXED_TEXT,
                    "final": False,
                    "code": ProblemCode.QUESTION_FIXED.value,
                }
            }
        return await super().__call__(question=question, **kwargs)


async def test_a_new_question_typed_on_the_plan_card_ends_the_turn_and_hands_it_back(
    real_schemas: list[ToolSchema],
) -> None:
    """The user types a different question on an open plan card, which the
    client sends as `amend`, and the planner reads it as a new question
    (`QUESTION_FIXED`). The turn ends `done`, its plan set aside unapproved,
    with the typed words on `done` for the client to send as the next turn,
    and no card is offered again. The next turn's history says the plan was
    set aside."""
    executor = ScriptedExecutor()
    planner = _RestartRefusingPlanner(schemas=real_schemas)
    app = build_app(
        *_plan("kenya debt"),
        plain_text_part("Kenya's ODA in 2023 was 3 billion dollars."),
        executor=executor,
        planner=planner,
        tool_surface=_fixture_surface(real_schemas, analysis_tool="growth"),
    )
    typed = "what was Kenya's ODA in 2023?"
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("kenya debt"))
        plan_v1 = frame_of(first, "plan.proposed")

        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(plan_v1["interrupt_id"], "amend", typed),
        )

        assert "plan.proposed" not in frame_events(second)
        assert "plan.versioned" not in frame_events(second)
        assert frame_of(second, "message.complete")["text"] == usage.SET_ASIDE_REPLY
        done = second[-1]
        assert done["event"] == "done"
        assert done["new_question"] == typed
        read = await client.get(
            "/api/studio/state",
            params={"conversation_id": CONVERSATION, "since": 0},
            headers=AUTH,
        )
        (closed,) = read.json()["closed_since"]
        assert closed["new_question"] == typed
        assert read.json()["turn"]["status"] == "done"

        stale = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan_v1["interrupt_id"], "approve"),
            headers=AUTH,
        )
        assert stale.status_code == 404

        third = await stream_frames(client, "/api/studio/turn", studio_turn_body(typed))

    assert frame_events(third)[-1] == "done"
    assert "new_question" not in third[-1]
    assert planner.amendments_seen == [None, typed]
    history = _digest(_model(app).requests[-1], "Earlier turns in this conversation")
    assert history is not None
    (record,) = history["turns"]
    assert record["ended"] == usage.SET_ASIDE
    assert record["assistant"] == usage.SET_ASIDE_REPLY
    assert "error" not in record
    reloaded = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None
    assert reloaded.turns[0]["ended_by"] == "new_question"
    assert reloaded.turns[0]["new_question"] == typed
    assert "ended_by" not in reloaded.turns[1]


class _AskingThenRestartRefusingPlanner(_RestartRefusingPlanner):
    """`_RestartRefusingPlanner`, whose amendment entry first asks the user a
    question, then refuses the answer as a different question the way a
    real `PlannerAdapter` does, carrying the user's message its hand-back
    named in `new_question_in` (`named`, none when `None`)."""

    def __init__(self, schemas: list[ToolSchema], *, named: str | None) -> None:
        super().__init__(schemas)
        self.named = named

    async def __call__(self, *, question: str, **kwargs: Any) -> dict[str, Any]:
        if self.calls > 0 and kwargs.get("answer") is None:
            return {"asked": {"call_id": "amend_ask", "args": {"message": "Which years?"}}}
        answer = await super().__call__(question=question, **kwargs)
        if self.named is not None and "refused" in answer:
            answer["refused"]["new_question_in"] = self.named
        return answer


_GHANA = "Actually, what is Ghana's GDP?"
_KENYA_ODA = "what was Kenya's ODA in 2023?"


@pytest.mark.parametrize(
    ("amended", "typed", "named", "handed_back"),
    [
        pytest.param("show it for Kenya instead", _GHANA, "answer", _GHANA, id="answer-asks-it"),
        pytest.param(_KENYA_ODA, "separately", "amendment", _KENYA_ODA, id="amendment-asks-it"),
        pytest.param(_KENYA_ODA, "separately", None, _KENYA_ODA, id="none-named"),
    ],
)
async def test_a_new_question_reached_through_a_planner_question_is_the_message_the_planner_names(
    real_schemas: list[ToolSchema],
    amended: str,
    typed: str,
    named: str | None,
    handed_back: str,
) -> None:
    """The user amends the plan card, the planner asks which years, and the
    planner reads the answer as a different question (`QUESTION_FIXED`).
    `done` hands back the stored text of the user's message the planner's
    hand-back names, the answer or the amendment, and the
    amendment when it names none, so the question handed back is the user's
    words. An answer that is no question, such as "separately", is handed
    back only when the planner names it."""
    app = build_app(
        *_plan("kenya debt"),
        planner=_AskingThenRestartRefusingPlanner(schemas=real_schemas, named=named),
        tool_surface=_fixture_surface(real_schemas, analysis_tool="growth"),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("kenya debt"))
        plan = frame_of(first, "plan.proposed")
        asked = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(plan["interrupt_id"], "amend", amended),
        )
        question = frame_of(asked, "elicitation.request")
        answered = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(
                question["interrupt_id"],
                "answer",
                answers={"q1": {"kind": "text", "text": typed}},
            ),
        )

    assert question["questions"][0]["question"] == "Which years?"
    assert answered[-1]["event"] == "done"
    assert answered[-1].get("new_question") == handed_back
    assert frame_of(answered, "message.complete")["text"] == usage.SET_ASIDE_REPLY


async def test_an_edit_card_turn_whose_closing_write_failed_reads_abandoned_with_its_record() -> (
    None
):
    """An Edit Card turn has no cursor. Its closing write saves nothing, and
    once the lease lapses the state read states the turn `abandoned`, as
    the next turn records it, with its record in `closed_since`."""
    clock = await StoreClock.start(shared_engine())
    store = StudioStore(shared_engine(), **clock.store_kwargs)
    app = build_app(*card_parts(), store=store, **_edit_app(Finish.DONE))
    async with app_client(app) as client:
        await _conversation_with_component(client)
        _close_as(store, SegmentClose.FAILED)
        await stream_frames(client, "/api/studio/turn", edit_body("rename it"))
        await clock.advance(segment.SEGMENT_TTL_S + 1)
        read = (
            await client.get(
                "/api/studio/state",
                params={"conversation_id": CONVERSATION, "since": 1},
                headers=AUTH,
            )
        ).json()

    assert read["turn"]["index"] == 2
    assert read["turn"]["status"] == "abandoned"
    assert read["closed_total"] == 2
    (closed,) = read["closed_since"]
    assert closed["turn_index"] == 2
    assert closed["error"] == "abandoned"


async def test_a_set_aside_turn_whose_closing_write_failed_keeps_its_question(
    real_schemas: list[ToolSchema],
) -> None:
    """The turn ends on a new question typed on the plan card, and its
    closing write saves nothing. Once the lease lapses, the state read and the
    next load find the cursor closed with no record, and record the turn as
    the stream told the client, `state_not_saved` with no reply, keeping the
    typed question for the page to send as the next turn. The read states
    the turn `failed`, as its record does, over the cursor's `done`."""
    clock = await StoreClock.start(shared_engine())
    store = StudioStore(shared_engine(), **clock.store_kwargs)
    app = build_app(
        *_plan("kenya debt"),
        planner=_RestartRefusingPlanner(schemas=real_schemas),
        tool_surface=_fixture_surface(real_schemas, analysis_tool="growth"),
        store=store,
    )
    typed = "what was Kenya's ODA in 2023?"
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("kenya debt"))
        plan_v1 = frame_of(first, "plan.proposed")
        _close_as(store, SegmentClose.FAILED)
        await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(plan_v1["interrupt_id"], "amend", typed),
        )
        await clock.advance(segment.SEGMENT_TTL_S + 1)
        read = (
            await client.get(
                "/api/studio/state",
                params={"conversation_id": CONVERSATION, "since": 0},
                headers=AUTH,
            )
        ).json()

    assert read["turn"]["status"] == "failed"
    (closed,) = read["closed_since"]
    assert closed["new_question"] == typed
    assert closed["reply"] == ""
    assert closed["error"] == HarnessCode.STATE_NOT_SAVED.value
    reloaded = await StudioStore(shared_engine(), **clock.store_kwargs).load(
        PRINCIPAL, CONVERSATION
    )
    assert reloaded is not None
    assert reloaded.turns[0]["new_question"] == typed
    assert reloaded.turns[0]["error"] == HarnessCode.STATE_NOT_SAVED.value


async def test_an_approval_is_recorded_with_its_approver_and_its_revision() -> None:
    """`/interrupt` appends a typed `ApprovalRecord` for every plan decision,
    not only for an approval. `auth_enforced` is `False` because `Settings()`
    here leaves `studio_api_token` unset (the auth-open case); the field
    lets a record from this case be told apart from one written with the
    token gate closed, which `test_an_interrupt_under_a_closed_token_gate_records_auth_enforced`
    below covers."""
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(*_plan(), store=store)

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body())
        plan = frame_of(first, "plan.proposed")
        await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    conversation = store.current(PRINCIPAL, CONVERSATION)
    assert len(conversation.approvals) == 1
    record = conversation.approvals[0]
    assert record.decision == "approved"
    assert record.approver == PRINCIPAL
    assert record.plan_version == 1
    assert record.revision == plan["revision"]
    assert len(record.revision) == 64  # a sha256 hex digest
    assert record.auth_enforced is False
    assert record.interrupt_id == plan["interrupt_id"]
    assert record.conversation_id == CONVERSATION


async def test_an_interrupt_under_a_closed_token_gate_records_auth_enforced() -> None:
    """The companion to the auth-open case above, driven through the real
    `/api/studio/interrupt` route with `STUDIO_API_TOKEN` set: the `/interrupt`
    handler writes `auth_enforced=settings.studio_api_token is not None` onto
    every `ApprovalRecord` it appends, so a closed gate must show up as
    `True` on the record, not merely as the 401 a wrong token would already
    draw."""
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(
        *_plan(),
        store=store,
        settings=Settings(studio_api_token="test-token"),
    )

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body())
        plan = frame_of(first, "plan.proposed")
        await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    conversation = store.current(PRINCIPAL, CONVERSATION)
    assert len(conversation.approvals) == 1
    record = conversation.approvals[0]
    assert record.auth_enforced is True
    assert record.approver == PRINCIPAL


async def test_a_raise_building_the_approval_record_leaves_the_pending_entry_for_a_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ApprovalRecord` is `extra="forbid"`; a future field added to it that
    a caller forgets to supply raises where today's fields cannot. If that
    raise happened after `/interrupt` deleted the pending entry, the user's
    decision would be lost with no pending interrupt left to retry against.
    This breaks construction on purpose and checks the entry survives, the
    conversation lock is released rather than left held, and a second,
    unpatched attempt still succeeds."""
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(*_plan(), store=store)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("approval record construction failed")

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body())
        plan = frame_of(first, "plan.proposed")

        with monkeypatch.context() as patch:
            patch.setattr("harness.studio.routes.interrupt.ApprovalRecord", _boom)
            with pytest.raises(RuntimeError, match="approval record construction failed"):
                await stream_frames(
                    client,
                    "/api/studio/interrupt",
                    interrupt_body(plan["interrupt_id"], "approve"),
                )

        conversation = store.current(PRINCIPAL, CONVERSATION)
        assert plan["interrupt_id"] in conversation.pending
        assert conversation.approvals == []
        assert not conversation.lock.locked()
        stored = await StudioStore(
            shared_engine(),
        ).load(PRINCIPAL, CONVERSATION)
        assert stored is not None and stored.approvals == []
        assert stored.pending[plan["interrupt_id"]].answer is None

        await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    # The retry reaches `ApprovalRecord` unpatched: the record is appended
    # and the pending entry it was keyed on is finally consumed. (This
    # setup has no `tool_surface`, so the resumed turn's own execution
    # refuses downstream -- irrelevant to what this test is proving.)
    assert len(conversation.approvals) == 1
    assert plan["interrupt_id"] not in conversation.pending


async def test_a_failure_before_the_turn_streams_releases_the_lock_and_the_claimed_lease(
    otlp_spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The turn cannot be opened in the save that begins it, after the
    lease's claim landed, so `/turn` fails before its stream starts and
    nothing of the turn is stored. The lock and the segment it claimed are
    both released, the claimed segment's span ends `failed` and is
    exported, and the next `/turn` is accepted, with no turn left to close
    as `abandoned`."""
    ended = _recording_span_ends(monkeypatch)
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(plain_text_part("Hello."), store=store)
    real_open_turn = turn_module.open_turn_on

    async def _unavailable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("turn store unavailable")

    monkeypatch.setattr(turn_module, "open_turn_on", _unavailable)
    async with app_client(app) as client:
        with pytest.raises(RuntimeError, match="turn store unavailable"):
            await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))

        assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()
        live = store.current(PRINCIPAL, CONVERSATION)
        assert (live.turn_index, live.segment) == (0, None)
        store.claim_segment(PRINCIPAL, CONVERSATION)  # not refused as busy
        assert _turn_spans(otlp_spans) == 1
        stored = await store.load(PRINCIPAL, CONVERSATION)
        assert stored is not None and (stored.turn_index, stored.segment) == (0, None)
        monkeypatch.setattr(turn_module, "open_turn_on", real_open_turn)
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("hi again"))

    assert frame_events(frames)[-1] == "done"
    assert ended == [("failed", "ERROR"), ("done", "DEFAULT")]
    traces = [
        (span.attributes or {})["dfo.external_id"]
        for span in otlp_spans.get_finished_spans()
        if span.name == "turn.segment"
    ]
    assert traces[1:] == [frame_of(frames, "done")["trace_id"]]
    assert traces[0] != traces[1]


async def test_a_turn_whose_claim_loses_forgets_the_turn_it_began() -> None:
    """Another instance's `/turn` claimed the conversation since the load, so
    this request's claim save loses and it answers the retryable 409. The
    turn it began and the segment it claimed in memory were never saved, so
    the instance forgets them, and keeps the conversation's lock."""
    store = StudioStore(
        shared_engine(),
    )
    lock = store.lock_for(PRINCIPAL, CONVERSATION)
    app = build_app(plain_text_part("Hello."), store=store)
    claim = store.claim_turn_lease

    async def claimed_elsewhere(
        principal: str, conversation_id: str, *args: Any, **kwargs: Any
    ) -> None:
        raise ConversationStale(conversation_id)

    store.claim_turn_lease = claimed_elsewhere  # type: ignore[method-assign]

    async with app_client(app) as client:
        response = await client.post("/api/studio/turn", json=studio_turn_body("hi"), headers=AUTH)

    assert (response.status_code, response.json()["error"]) == (409, "transient_unavailable")
    live = store.current(PRINCIPAL, CONVERSATION)
    assert (live.turn_index, live.segment) == (0, None)
    assert store.lock_for(PRINCIPAL, CONVERSATION) is lock
    assert not lock.locked()
    store.claim_turn_lease = claim  # type: ignore[method-assign]
    stored = await store.load(PRINCIPAL, CONVERSATION)
    assert stored is not None and (stored.turn_index, stored.segment) == (0, None)


async def test_a_failure_before_a_resume_streams_keeps_the_answer_for_a_same_answer_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/interrupt` fails after its claim save, before its stream starts:
    only the lease is dropped, so the same answer retried at once claims
    and resumes the turn, and the pause survives. The instance forgets the
    state it changed and never saved."""
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(
        *_ask("reading A", "reading B"), plain_text_part("You meant reading B."), store=store
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        (question,) = elicitation["questions"]
        body = interrupt_body(
            elicitation["interrupt_id"],
            "answer",
            answers={"q1": _pick(question["options"][1]["id"])},
        )

        with monkeypatch.context() as patch:

            def _boom(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("resume answer failed")

            # The answer's turn lines are built before the save; the answer
            # the graph reads, after it.
            patch.setattr("harness.studio.routes.interrupt.resume_answer", _boom)
            with pytest.raises(RuntimeError, match="resume answer failed"):
                await stream_frames(client, "/api/studio/interrupt", body)

        assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()
        assert store.current(PRINCIPAL, CONVERSATION).segment is None
        stored = await store.load(PRINCIPAL, CONVERSATION)
        assert stored is not None and stored.segment is None
        assert stored.pending[elicitation["interrupt_id"]].resuming_segment is not None
        frames = await stream_frames(client, "/api/studio/interrupt", body)

    assert frame_events(frames)[-1] == "done"
    assert frame_of(frames, "message.complete")["text"] == "You meant reading B."


def _ask_answer(frames: list[dict[str, Any]], option: int) -> dict[str, Any]:
    """The answer to the stream's elicitation picking its first question's
    `option`."""
    elicitation = frame_of(frames, "elicitation.request")
    (question,) = elicitation["questions"]
    return interrupt_body(
        elicitation["interrupt_id"],
        "answer",
        answers={question["id"]: _pick(question["options"][option]["id"])},
    )


# What the amended plan's pause carries beside the plan, by kind: a plan
# drafted again over one the planner could not read counts from version 1
# with a note (`restarted`), and a first draft starts a new card lineage.
_LATER_PAUSE_FLAGS: dict[str, dict[str, Any]] = {
    "plan": {},
    "restarted": {"restarted": True, "refusal_note": "The plan was drafted again.", "version": 1},
    "new_plan": {"new_plan": True},
}
# The frames a pause is sent as
# (`harness.studio.translate.pauses.pause_frames`).
_PAUSE_EVENTS = frozenset(
    {"message.delta", "message.complete", "plan.versioned", "plan.proposed", "elicitation.request"}
)


def _pause_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The frames of a stream's pause, without their `seq`."""
    return [
        {key: value for key, value in frame.items() if key != "seq"}
        for frame in frames
        if frame["event"] in _PAUSE_EVENTS
    ]


@pytest.mark.parametrize(
    ("kind", "lost"),
    [
        ("plan", "close-fails"),
        ("plan", "client-left"),
        ("plan", "response-cut"),
        ("restarted", "client-left"),
        ("restarted", "response-cut"),
        ("new_plan", "client-left"),
        ("new_plan", "response-cut"),
        ("ask", "close-fails"),
        ("ask", "response-cut"),
    ],
    ids=[
        "plan-close-fails",
        "plan-client-left",
        "plan-response-cut",
        "restarted-client-left",
        "restarted-response-cut",
        "new-plan-client-left",
        "new-plan-response-cut",
        "ask-close-fails",
        "ask-response-cut",
    ],
)
async def test_an_identical_retry_after_the_turn_paused_again_streams_the_later_pause(
    monkeypatch: pytest.MonkeyPatch, kind: str, lost: str
) -> None:
    """An answer resumes the turn, which pauses again on a later question
    (the amended plan, plain, drafted again from version 1 or drafted as a
    new plan, or a second ask), and the client never reads that pause. The
    resumed stream's closing write fails (`close-fails`); it commits
    keeping the answered entry, as for a client that left (`client-left`);
    or it commits as for any pause, dropping the answered entry, and the
    response is lost on the way (`response-cut`). The identical retry is
    answered 409 while the resumed segment's lease is live, then streams
    the stored pause under its own interrupt id with no model call, and the
    pause it streams is answerable.

    The replay shows a client that last saw the first card what the lost
    stream would have: a plan drafted again supersedes the first card, and
    a new plan supersedes nothing. A pause the lost stream's closing write
    stored is sent as that stream sent it, and leaves the stored lineage as
    it was. The answer's line (the amendment, or the pick) is stored with
    the answer, so after the replay the turn's record and the words Search
    reads carry it exactly once, as does the record the turn closes on."""
    planned = kind != "ask"
    clock = await StoreClock.start(shared_engine())
    store = StudioStore(shared_engine(), **clock.store_kwargs)
    script = (
        _plan("q with forks", *_charts_the_plan())
        if planned
        else (*_ask("reading A", "reading B"), *_ask("C", "D"), plain_text_part("Done."))
    )
    app = build_app(*script, tool_surface=ScriptedSurface(), store=store)
    real_close = store.close_segment
    closes: list[int] = []

    async def close(*args: Any, **kwargs: Any) -> SegmentClose:
        closes.append(1)
        if lost == "close-fails" and len(closes) == 2:
            return SegmentClose.FAILED
        return await real_close(*args, **kwargs)

    store.close_segment = close  # type: ignore[method-assign]
    real_pause = approve_module.Pause

    def flagged(*, kind: str, payload: dict[str, Any], message: str) -> Any:
        return real_pause(kind=kind, payload={**payload, **flags}, message=message)

    flags = _LATER_PAUSE_FLAGS.get(kind, {})
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        body = (
            interrupt_body(frame_of(first, "plan.proposed")["interrupt_id"], "amend", "commits")
            if planned
            else _ask_answer(first, 1)
        )
        with monkeypatch.context() as patch:
            patch.setattr(approve_module, "Pause", flagged)
            if lost == "client-left":
                patch.setattr(ConversationState, "drop_resuming", lambda self, segment_id: None)
            sent = await stream_frames(client, "/api/studio/interrupt", body)
        cursor = await app.state.studio.turns.open_cursor(PRINCIPAL, CONVERSATION)
        assert cursor is not None and cursor.pause is not None
        if lost == "close-fails":
            live = await client.post("/api/studio/interrupt", json=body, headers=AUTH)
            assert (live.status_code, live.json()["error"]) == (409, "transient_unavailable")
            await clock.advance(segment.SEGMENT_TTL_S + 1)
        before = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
        model_calls = len(_model(app).requests)
        replayed = await stream_frames(client, "/api/studio/interrupt", body)
        replay_calls = len(_model(app).requests) - model_calls
        stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
        answered = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(cursor.pause.interrupt_id, "approve")
            if planned
            else _ask_answer(replayed, 0),
        )

    pause_event = "plan.proposed" if planned else "elicitation.request"
    assert frame_of(replayed, pause_event)["interrupt_id"] == cursor.pause.interrupt_id
    assert replay_calls == 0
    assert stored is not None and list(stored.pending) == [cursor.pause.interrupt_id]
    assert frame_events(answered)[-1] == "done"
    line = "\n(then: commits)" if planned else "\n(then: reading B"
    assert stored.turn.user_message.count(line) == 1
    assert stored.turn.user_words.count(line) == 1
    closed = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert closed is not None
    assert closed.turns[-1]["user"].count(line) == 1
    if planned:
        card = frame_of(replayed, "plan.proposed")
        assert card["plan_version_id"] == stored.plan_version_ids[card["version"]]
        versioned = [frame for frame in replayed if frame["event"] == "plan.versioned"]
        if kind == "new_plan":
            assert versioned == []
            assert card.get("new_plan") is True
        else:
            (frame,) = versioned
            assert frame["supersedes"] == frame_of(first, "plan.proposed")["plan_version_id"]
            assert frame["plan_version_id"] == card["plan_version_id"]
        notes = [frame["text"] for frame in replayed if frame["event"] == "message.complete"]
        assert notes == ([flags["refusal_note"]] if kind == "restarted" else [])
    if lost != "close-fails":
        # The lost stream's closing write stored the pause it sent.
        assert before is not None
        assert _pause_frames(replayed) == _pause_frames(sent)
        assert (stored.plan_version_ids, stored.latest_plan_version) == (
            before.plan_version_ids,
            before.latest_plan_version,
        )
        later = cursor.pause.interrupt_id
        assert stored.pending[later].card == before.pending[later].card
        assert stored.pending[later].frames == before.pending[later].frames != ()


@pytest.mark.parametrize(
    ("decision", "target"),
    [("approve", "_spec_use_sink"), ("reject", "reject")],
)
async def test_a_raise_after_the_interrupt_save_releases_the_conversation(
    monkeypatch: pytest.MonkeyPatch, decision: str, target: str
) -> None:
    """`/interrupt` raises after its save has claimed the segment and before
    it hands the segment to a stream's owner. The route lets go of the lock
    and drops the lease, so the next turn on the same instance streams at
    once."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    store = app.state.studio.store

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("raised before the stream")

    async with app_client(app) as client:
        plan = await _paused_plan(client)
        with monkeypatch.context() as patch:
            patch.setattr(
                {"_spec_use_sink": segment_module, "reject": interrupt_module}[target],
                target,
                _boom,
            )
            with pytest.raises(RuntimeError, match="raised before the stream"):
                await stream_frames(
                    client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], decision)
                )

    assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()
    stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert stored is not None and stored.segment is None
    async with app_client(build_app(plain_text_part("Again."), store=store)) as client:
        again = await stream_frames(client, "/api/studio/turn", studio_turn_body("again"))
    assert frame_of(again, "done")


# --- asks the agent puts to the user ---------------------------------------------


async def test_an_ask_elicits_and_the_answer_resumes_on_a_new_stream() -> None:
    app = build_app(*_ask("reading A", "reading B"), plain_text_part("You meant reading B."))
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))

        assert frame_events(first)[-1] == "elicitation.request"
        elicitation = frame_of(first, "elicitation.request")
        (question,) = elicitation["questions"]
        assert question["input"] == "single_select"
        assert [option["label"] for option in question["options"]] == ["reading A", "reading B"]

        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(
                elicitation["interrupt_id"],
                "answer",
                answers={"q1": _pick(question["options"][1]["id"])},
            ),
        )

    assert frame_events(second)[-1] == "done"
    assert frame_of(second, "message.complete")["text"] == "You meant reading B."
    assert "The user chose: reading B" in agent_read(_model(app).requests[-1])
    (record,) = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns
    assert record["user"] == "ambiguous q\n(then: reading B)"


async def test_the_planner_s_ask_elicits_and_its_answer_resumes_the_planner() -> None:
    """The planner's own ask, through the served planner, pauses the turn
    on its question. Studio's answer runs the planner again with the pick in
    its brief, the resumed stream asks nothing again, and the turn ends."""
    asked = {
        "message": "Which source did you mean?",
        "candidates": [
            {"spec_id": "spec_a", "label": "reading A"},
            {"spec_id": "spec_b", "label": "reading B"},
        ],
    }
    options = [{"spec_id": c["spec_id"], "label": c["label"]} for c in asked["candidates"]]
    ask = {"questions": [{"question": asked["message"], "options": options}]}
    llm = ScriptedGenai(
        [
            reply(call_part(ASK_USER_NAME, ask, id="call-1")),
            reply(text_part("done")),
            reply(text_part("done")),
        ]
    )
    adapter = served_planner(llm)
    app = build_app(*_plan(), plain_text_part("No plan came of it."), planner=adapter)
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))

        assert frame_events(first)[-1] == "elicitation.request"
        elicitation = frame_of(first, "elicitation.request")
        (question,) = elicitation["questions"]
        assert question["question"] == asked["message"]
        assert [option["id"] for option in question["options"]] == ["spec_a", "spec_b"]

        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(elicitation["interrupt_id"], "answer", answers={"q1": _pick("spec_b")}),
        )

    assert "elicitation.request" not in frame_events(second)
    assert frame_events(second)[-1] == "done"
    assert len(llm.requests) == 3
    brief = "".join(
        part.text or "" for content in llm.requests[1].content_list for part in content.parts or []
    )
    assert f'You asked: "{asked["message"]}"\nThe user answered: reading B' in brief


async def test_a_search_after_the_answer_reads_the_message_the_answer_refined() -> None:
    """Each segment's searches send the turn's message as it then stands: the
    question first, and after the resume the question with the answer."""
    search = CannedSearch(definite_envelope(spec_id=SPEC_A), definite_envelope(spec_id=SPEC_A))
    app = build_app(
        search_call("aid"),
        *_ask("reading A", "reading B"),
        search_call("aid"),
        plain_text_part("You meant reading B."),
        resolver=search,
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        (question,) = elicitation["questions"]
        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(
                elicitation["interrupt_id"],
                "answer",
                answers={"q1": _pick(question["options"][1]["id"])},
            ),
        )

    assert frame_events(second)[-1] == "done"
    assert [call["context"].user_message for call in search.calls] == [
        "ambiguous q",
        "ambiguous q\n(then: reading B)",
    ]


async def test_several_questions_resume_with_every_answer_in_one_reply() -> None:
    """Two questions share one pause. Each may be left to the agent, the pause
    as a whole may not be dismissed, and one reply answers both. The turn's
    record keeps each answer under its question, in words."""
    app = build_app(
        *_ask_questions(
            ("How should the aid be counted?", ("Net", "Gross")),
            ("Which prices?", ("Constant", "Current")),
        ),
        plain_text_part("Gross it is."),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        assert elicitation.get("skippable", False) is False
        assert [
            (q["id"], q["question"], q["skippable"], [o["label"] for o in q["options"]])
            for q in elicitation["questions"]
        ] == [
            ("q1", "How should the aid be counted?", True, ["Net", "Gross"]),
            ("q2", "Which prices?", True, ["Constant", "Current"]),
        ]
        gross = elicitation["questions"][0]["options"][1]["id"]

        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(
                elicitation["interrupt_id"],
                "answer",
                answers={"q1": _pick(gross), "q2": {"kind": "skipped"}},
            ),
        )

    assert frame_events(second)[-1] == "done"
    asked = agent_read(_model(app).requests[-1])
    assert "1. How should the aid be counted? The user chose: Gross" in asked
    assert "2. Which prices? The user left this to you. Go on with Constant." in asked
    (record,) = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns
    assert record["user"] == "ambiguous q\n(then: How should the aid be counted? Gross)"


async def test_a_multi_select_question_takes_several_ticks_and_refuses_a_single_pick() -> None:
    """A `multi_select` question is a `multi_select` input offering free text. A
    single pick is refused; several ticks reach the agent as the labels joined by
    "; ", and the turn's record keeps them."""
    app = build_app(
        call_part(
            "ask_user",
            {
                "questions": [
                    {
                        "question": "Which sectors?",
                        "multi_select": True,
                        "options": [
                            {"label": "Health"},
                            {"label": "Education"},
                            {"label": "Water"},
                        ],
                    }
                ]
            },
        ),
        plain_text_part("Done."),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        (question,) = elicitation["questions"]
        assert (question["input"], question["allow_free_text"]) == ("multi_select", True)
        ids = [option["id"] for option in question["options"]]

        single = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(
                elicitation["interrupt_id"], "answer", answers={"q1": _pick(ids[0])}
            ),
            headers=AUTH,
        )
        assert single.status_code == 422

        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(
                elicitation["interrupt_id"],
                "answer",
                answers={"q1": {"kind": "options", "option_ids": [ids[0], ids[2]]}},
            ),
        )

    assert frame_events(second)[-1] == "done"
    assert "The user chose: Health; Water" in agent_read(_model(app).requests[-1])
    (record,) = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns
    assert record["user"] == "ambiguous q\n(then: Health; Water)"


async def test_the_turn_record_keeps_a_picked_count_under_its_spec_id() -> None:
    """A pick whose option carries a spec_id is recorded as `label (spec_id)`,
    so a later turn can tell which series the user settled."""
    app = build_app(
        search_call("aid to Kenya"),
        call_part(
            "ask_user",
            {
                "questions": [
                    {
                        "question": "How should the aid be counted?",
                        "options": [{"label": "Net", "spec_id": SPEC_A}, {"label": "Gross"}],
                    }
                ]
            },
        ),
        plain_text_part("Net it is."),
        resolver=canned_search(),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        (question,) = elicitation["questions"]
        assert question["options"][0]["id"] == SPEC_A

        await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(elicitation["interrupt_id"], "answer", answers={"q1": _pick(SPEC_A)}),
        )

    (record,) = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns
    assert record["user"] == f"ambiguous q\n(then: Net ({SPEC_A}))"


async def test_stop_during_a_pause_invalidates_the_ask_it_left_behind() -> None:
    """POST /cancel while the turn is paused on an elicitation: by then the
    stream that emitted the pause has already ended, so no live segment can
    take the Stop. The route must still refuse a later `/interrupt` on that
    id, and must not resume the turn. The test proves it by checking the agent's model is not asked again."""
    app = build_app(*_ask("reading A", "reading B"))
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        asked = len(_model(app).requests)

        # The pause already ended the stream, same as production: a Stop
        # press only ever reaches this route after the SSE connection that
        # showed the ask is long closed.
        cancel = await client.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
        assert cancel.status_code == 204

        replay = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(
                elicitation["interrupt_id"],
                "answer",
                answers={"q1": _pick(elicitation["questions"][0]["options"][1]["id"])},
            ),
            headers=AUTH,
        )

    assert replay.status_code == 404
    assert replay.json()["error"] == "not_found"
    assert len(_model(app).requests) == asked  # the resumed turn never ran


async def test_a_raise_building_the_elicitation_frame_leaves_no_orphaned_pending_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The elicitation branch of `pause_frames` writes
    `conversation.pending[wire_id]` only after `ElicitationRequest` has been
    built. Written any earlier, a raise there would register an interrupt
    the client was never shown: an orphan, not a loss -- the turn ends on
    an `error` frame with no `interrupt_id` for the client to ever answer
    with, so the entry would sit in `pending` unresolvable. This breaks
    construction on purpose and checks nothing is left behind, and that a
    later, unpatched turn still reaches a real elicitation clean."""
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(*_ask(), *_ask(), store=store)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("elicitation frame construction failed")

    async with app_client(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr("harness.studio.translate.pauses.ElicitationRequest", _boom)
            first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))

        # Caught by `StudioRunner._frames`'s `except Exception` clause and
        # serialised into the stream rather than raised through the
        # transport (SSE headers are already on the wire by then).
        assert frame_events(first)[-1] == "error"

        conversation = store.current(PRINCIPAL, CONVERSATION)
        assert conversation.pending == {}
        assert not conversation.lock.locked()

        second = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))

    assert frame_events(second)[-1] == "elicitation.request"
    elicitation = frame_of(second, "elicitation.request")
    assert elicitation["interrupt_id"] in conversation.pending


# --- interrupt bookkeeping ---------------------------------------------------------


async def test_an_unknown_interrupt_id_is_a_404_tool_error() -> None:
    """A known conversation with no such pending interrupt -- distinct from
    `test_an_unknown_conversation_is_a_404_on_interrupt` below, which the
    store never held at all."""
    async with app_client(build_app()) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body())
        response = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body("int_nonexistent", "approve"),
            headers=AUTH,
        )
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


async def test_an_unknown_conversation_is_a_404_on_interrupt() -> None:
    async with app_client(build_app()) as client:
        response = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body("int_nonexistent", "approve"),
            headers=AUTH,
        )
    assert response.status_code == 404
    body = response.json()
    assert body["error"] == "not_found"
    assert body["pointer"] == "/conversation_id"


@pytest.mark.parametrize(
    ("opening", "pointer"),
    [
        ({}, "/conversation_id"),
        (
            {"authored": {"message": "What about 2023?", "earlier": ["Aid to Kenya"]}},
            "/component_ref/component_id",
        ),
    ],
    ids=["lost-conversation", "new-session-with-a-recap"],
)
async def test_an_unknown_conversation_is_a_404_on_turn_with_a_component_ref(
    opening: dict[str, Any], pointer: str
) -> None:
    """A `/turn` naming a `component_ref` on a conversation the store never
    held refers to state the server never had -- refused rather than
    silently starting a new, empty conversation under it. A new session that opens with a
    recap of a lost conversation is told of its card: the page would otherwise begin another
    session with the same card, and be refused again."""
    async with app_client(build_app()) as client:
        body = studio_turn_body() | opening
        body["component_ref"] = {"intent": "follow_up", "component_id": "cmp_ghost", "revision": 1}
        response = await client.post("/api/studio/turn", json=body, headers=AUTH)
    assert response.status_code == 404
    payload = response.json()
    assert payload["error"] == "not_found"
    assert payload["pointer"] == pointer


async def test_a_follow_up_on_a_card_the_conversation_never_held_is_a_404() -> None:
    """A `follow_up` naming a card this conversation never stored would run as
    a plain turn with no card in view; refused, so the client sees it."""
    async with app_client(build_app()) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body())
        body = studio_turn_body("tell me more about this")
        body["component_ref"] = {"intent": "follow_up", "component_id": "cmp_ghost", "revision": 1}
        response = await client.post("/api/studio/turn", json=body, headers=AUTH)
    assert response.status_code == 404
    payload = response.json()
    assert payload["error"] == "not_found"
    assert payload["pointer"] == "/component_ref/component_id"


async def test_a_follow_up_on_a_stored_card_runs_the_turn() -> None:
    app = build_app(*card_parts(), resolver=canned_search())
    async with app_client(app) as client:
        await _conversation_with_component(client)
        body = studio_turn_body("tell me more about this")
        body["component_ref"] = {
            "intent": "follow_up",
            "component_id": COMPONENT["component_id"],
            "revision": 1,
        }
        frames = await stream_frames(client, "/api/studio/turn", body)
    assert frame_events(frames)[-1] == "done"


async def test_a_wire_interrupt_id_is_single_use() -> None:
    async with app_client(build_app(*_plan())) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

        replay = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "approve"),
            headers=AUTH,
        )
    assert replay.status_code == 404


async def test_answering_a_plan_interrupt_is_a_422_binding_error() -> None:
    async with app_client(build_app(*_plan())) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        response = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "answer", SPEC_A),
            headers=AUTH,
        )
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "binding_invalid"
    assert "approve" in body["fix"]


async def _never_closed(*args: Any, **kwargs: Any) -> SegmentClose:
    """Stands in for `StudioStore.close_segment`: a crashed instance's
    segment lease and resuming pending entries are never cleared or dropped
    -- exactly what a real crash leaves behind, since nothing runs a
    process's `finally` blocks when it dies."""
    return SegmentClose.FAILED


async def _never_written(*args: Any, **kwargs: Any) -> Any:
    """Stands in for `TurnStore.finish`: a crashed instance never closes
    its turn, so the turn stays as its last write left it. Raised as the
    `SegmentLost` a write under a lost lease is refused with."""
    raise SegmentLost("the instance died before this write")


async def _crash_leaves_no_stop() -> None:
    """The Stop `_dies_on_a_stop` dies on only triggers the crash. Cleared,
    it leaves the crash alone for a retry to meet; left live, the next
    claimant would close the turn on it."""
    async with shared_engine().begin() as conn:
        await conn.execute(
            text("UPDATE conversations SET stop_id = NULL, stop_turn = NULL, lease_cancel = false")
        )


def _dies_on_a_stop(app: FastAPI) -> None:
    """Stand `app`'s instance in for one that dies as a Stop reaches it:
    neither its segment's closing write nor its turn's close is written
    (`_never_closed`, `_never_written`)."""
    app.state.studio.store.close_segment = _never_closed
    app.state.studio.turns.finish = _never_written


async def _approve_plan_then_hang(
    client: httpx2.AsyncClient, app: FastAPI, plan: dict[str, Any]
) -> _HangingSurface:
    """Start `/interrupt approve`'s resume stream, let it reach its first
    (scripted) plan step, and abandon it there: `POST /cancel` ends the
    stream without ever persisting the segment's closing write or the turn's
    close (`_dies_on_a_stop`), standing in for a crash between
    `/interrupt`'s save and the resumed segment's closing write. Returns once the abandoned stream's
    `error` frame has been read off the wire."""
    hanging = _HangingSurface()
    app.state.studio.surface_recorder._surface = hanging
    interrupt_task = asyncio.ensure_future(
        stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
    )
    await asyncio.wait_for(hanging.entered.wait(), timeout=5)
    _dies_on_a_stop(app)
    cancel = await client.post(
        "/api/studio/cancel",
        json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
        headers=AUTH,
    )
    assert cancel.status_code == 204
    crashed = await asyncio.wait_for(interrupt_task, timeout=5)
    assert frame_events(crashed)[-1] == "error"
    await _crash_leaves_no_stop()
    return hanging


@pytest.mark.parametrize(
    ("moved", "streams"),
    [
        pytest.param("version = version + 1", True, id="same-pause"),
        pytest.param("interrupt_id = 'int_elsewhere'", False, id="pause-gone"),
    ],
)
async def test_an_answer_runs_on_the_cursor_read_after_its_claim(moved: str, streams: bool) -> None:
    """A write lands on the turn between `/interrupt`'s first read of the
    cursor and its claim save. When the turn still holds the same open
    pause, the answer resumes it from the cursor read after the claim;
    when it does not, the answer is refused with a 409 to reload and answer
    again, and nothing of it is kept: no claim, no approval, no entry marked
    resuming."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    store = app.state.studio.store
    real_save = store.save
    moved_once = False

    async def save_after_a_write(*args: Any, **kwargs: Any) -> Any:
        nonlocal moved_once
        if not moved_once:
            moved_once = True
            async with shared_engine().begin() as conn:
                await conn.execute(text(f"UPDATE turn_cursors SET {moved}"))
        return await real_save(*args, **kwargs)

    async with app_client(app) as client:
        plan = frame_of(
            await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks")),
            "plan.proposed",
        )
        store.save = save_after_a_write
        body = interrupt_body(plan["interrupt_id"], "approve")
        if streams:
            assert (
                frame_events(await stream_frames(client, "/api/studio/interrupt", body))[-1]
                == "done"
            )
            return
        refused = await client.post("/api/studio/interrupt", json=body, headers=AUTH)

    assert refused.status_code == 409
    assert refused.json()["retry"] == "refresh_then_retry"
    stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert stored is not None and stored.segment is None
    assert stored.approvals == []
    assert stored.pending[plan["interrupt_id"]].resuming_segment is None


async def test_an_answer_whose_save_finds_the_conversation_moved_is_refused_to_reload() -> None:
    """The answer's own save, after the claim's, finds the conversation
    moved (only a takeover after the claim lapsed can do that): the answer
    is refused with a 409 to reload, and nothing of it is kept."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    store = app.state.studio.store
    real_save = store.save
    saves = 0

    async def second_save_stale(*args: Any, **kwargs: Any) -> Any:
        nonlocal saves
        saves += 1
        if saves == 2:
            raise ConversationStale("moved")
        return await real_save(*args, **kwargs)

    async with app_client(app) as client:
        plan = frame_of(
            await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks")),
            "plan.proposed",
        )
        store.save = second_save_stale
        refused = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "approve"),
            headers=AUTH,
        )

    assert refused.status_code == 409
    assert (refused.json()["error"], refused.json()["retry"]) == (
        "edit_conflict",
        "refresh_then_retry",
    )
    stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert stored is not None and stored.segment is None
    assert stored.approvals == []
    assert stored.pending[plan["interrupt_id"]].resuming_segment is None


async def test_a_crash_between_interrupts_save_and_the_resume_leaves_a_retryable_answer() -> None:
    """A's resume of a plan approval crashes (`_approve_plan_then_hang`)
    strictly after `/interrupt`'s own save landed -- the segment claimed,
    the entry marked resuming, the one `ApprovalRecord` appended -- but
    before the resumed segment's first plan step, let alone its closing
    write, completes. B's same answer is refused while A's segment
    lease is still live, and resumes the turn once it expires (an injected
    clock), without a second `ApprovalRecord` and past every `seq` A's dead
    attempt may already have sent. B's retry sends the approval A's attempt
    took first, since A's client may never have read it."""
    clock = await StoreClock.start(shared_engine())
    store_a = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    store_b = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    app_a = build_app(
        *_plan(),
        tool_surface=ScriptedSurface(),
        store=store_a,
    )

    async with app_client(app_a) as client_a:
        first = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")

        await _approve_plan_then_hang(client_a, app_a, plan)

    app_b = build_app(tool_surface=ScriptedSurface(), store=store_b)
    async with app_client(app_b) as client_b:
        busy = await client_b.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "approve"),
            headers=AUTH,
        )
        assert busy.status_code == 409
        busy_body = busy.json()
        assert busy_body["error"] == "transient_unavailable"
        assert 0 < busy_body["retry_after_seconds"] <= segment.SEGMENT_TTL_S

        await clock.advance(segment.SEGMENT_TTL_S + 1)  # A's segment has expired

        resumed = await stream_frames(
            client_b, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    assert frame_events(resumed)[-1] == "done"
    # The turn's first segment numbered from 0 and A's dead resume from the
    # block after it, so B's resume starts past both blocks.
    assert resumed[0]["seq"] >= 2 * SEQ_BLOCK
    # A's dead attempt took the approval, and its client may never have read
    # the `plan.approved` it sent, so B's retry sends it first, once.
    assert frame_events(resumed).count("plan.approved") == 1
    assert frame_events(resumed)[0] == "plan.approved"
    assert resumed[0]["revision"] == plan["revision"]

    reloaded = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None
    assert len(reloaded.approvals) == 1
    assert plan["interrupt_id"] not in reloaded.pending


async def test_a_retry_after_an_attempt_that_died_before_the_approval_sends_it() -> None:
    """A's resume of a plan approval dies after `/interrupt`'s own save but before
    the graph takes the approval, so it never sent `plan.approved`. B's retry of the
    same answer, once A's segment expires, sends the approved plan once."""
    clock = await StoreClock.start(shared_engine())
    store_a = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    store_b = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    app_a = build_app(*_plan(), store=store_a)
    entered = asyncio.Event()

    async def _dead(*_args: Any, **_kwargs: Any) -> Any:
        entered.set()
        await asyncio.Event().wait()

    async with app_client(app_a) as client_a:
        first = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        # The turn never takes the answer: its write hangs.
        app_a.state.studio.turns.record_answer = _dead
        attempt = asyncio.ensure_future(
            stream_frames(
                client_a, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=5)
        _dies_on_a_stop(app_a)
        cancel = await client_a.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
        assert cancel.status_code == 204
        dead = await asyncio.wait_for(attempt, timeout=5)
        assert "plan.approved" not in frame_events(dead)
        await _crash_leaves_no_stop()

    await clock.advance(segment.SEGMENT_TTL_S + 1)  # A's segment has expired
    app_b = build_app(tool_surface=ScriptedSurface(), store=store_b)
    async with app_client(app_b) as client_b:
        resumed = await stream_frames(
            client_b, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    assert frame_events(resumed)[-1] == "done"
    assert frame_events(resumed).count("plan.approved") == 1
    assert frame_of(resumed, "plan.approved")["revision"] == plan["revision"]


async def test_a_cancel_on_a_lapsed_lease_fences_out_the_stream_still_running_under_it() -> None:
    """A's stream outlives its lease without renewing it. A Stop on B finds no
    live segment, so it closes the conversation itself. A's closing write
    is refused, so it cannot write over what the Stop saved."""
    clock = await StoreClock.start(shared_engine())
    store_a = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    store_b = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    state_a = await store_a.create(PRINCIPAL, CONVERSATION)
    segment_id = store_a.claim_segment(PRINCIPAL, CONVERSATION)
    state_a.begin_turn()
    await store_a.save(PRINCIPAL, CONVERSATION)
    await clock.advance(segment.SEGMENT_TTL_S + 1)  # A's lease has lapsed

    app_b = build_app(tool_surface=ScriptedSurface(), store=store_b)
    async with app_client(app_b) as client_b:
        cancel = await client_b.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
    assert cancel.status_code == 204

    state_a.turn.final_text = "written after the Stop"
    assert await store_a.close_segment(PRINCIPAL, CONVERSATION, segment_id) is SegmentClose.LOST
    reloaded = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None
    assert reloaded.segment is None
    assert reloaded.turn.final_text == ""


def _reading(checkpoint: int) -> dict[str, Any]:
    """A search reading the turn's checkpoint `checkpoint` holds."""
    return SearchReading(text=f"aid, checkpoint {checkpoint}", status="definite").model_dump(
        mode="json"
    )


@pytest.mark.parametrize("lapsed", ["finishes_the_turn", "writes_continuously"])
async def test_a_turn_claimed_over_a_lapsed_segment_records_its_last_write(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, lapsed: str
) -> None:
    """A's turn is left running under a lease that lapsed, and A goes on
    writing while B's `/turn` runs. Either A finishes the turn `done` after
    B's load, its record unwritten, or A writes the turn's cursor and the
    conversation's record over and over until B's claim fences it out. B
    streams, and the turn A left is recorded from A's last write: the
    finished turn with the readings, plans and specs its cursor holds, the
    turn left running abandoned on A's last cursor and record. Each turn
    writes one closing `studio.turn` line, A's on B's claim save (the
    finished turn's through `/turn`'s record of a closed cursor)."""
    caplog.set_level(logging.INFO, logger="harness.turn.conversation.store")
    _, record = top_donors_plan()
    plan = record.model_dump(mode="json")
    used = record.sources[0].spec_id

    def turn_state(checkpoint: int) -> dict[str, Any]:
        return {
            ORCHESTRATOR_SEARCHES_KEY: [_reading(checkpoint)],
            ORCHESTRATOR_PLAN_RECORDS_KEY: [plan],
            ORCHESTRATOR_SPECS_KEY: {used: {"spec_id": used}},
        }

    clock = await StoreClock.start(shared_engine())
    store_a = StudioStore(shared_engine(), **clock.store_kwargs)
    turns = turn_store_module.TurnStore(shared_engine())
    state_a = await store_a.create(PRINCIPAL, CONVERSATION)
    segment_a = store_a.claim_segment(PRINCIPAL, CONVERSATION)
    state_a.begin_turn()
    state_a.turn.user_message = "aid to Kenya"
    await store_a.save(PRINCIPAL, CONVERSATION)
    left = await turns.open_turn(
        PRINCIPAL,
        CONVERSATION,
        segment_id=segment_a,
        turn_index=1,
        node="plan",
        inputs={},
        state=turn_state(1),
    )
    await clock.advance(segment.SEGMENT_TTL_S + 1)  # A's lease has lapsed

    store_b = StudioStore(shared_engine(), **clock.store_kwargs)
    app_b = build_app(plain_text_part("Hello."), store=store_b)
    # A's last committed cursor checkpoint and record text.
    last = {"checkpoint": 1, "text": ""}
    writing: asyncio.Task[None] | None = None

    async def write_until_fenced() -> None:
        cursor = left
        for checkpoint in itertools.count(2):
            try:
                cursor = await turns.advance(
                    cursor,
                    segment_id=segment_a,
                    node="plan",
                    node_input=None,
                    state=turn_state(checkpoint),
                    lineage=None,
                )
                last["checkpoint"] = checkpoint
                state_a.turn.final_text = f"written by A at {checkpoint}"
                await store_a.save(PRINCIPAL, CONVERSATION)
                last["text"] = state_a.turn.final_text
            except (SegmentLost, ConversationStale, CursorStale):
                return

    load = store_b.load

    async def load_then_write(principal: str, conversation_id: str, **kwargs: Any) -> Any:
        nonlocal writing
        loaded = await load(principal, conversation_id, **kwargs)
        if writing is None:
            if lapsed == "finishes_the_turn":
                await turns.finish(
                    left, segment_id=segment_a, status=TurnStatus.DONE, state=turn_state(1)
                )
                writing = asyncio.get_running_loop().create_task(asyncio.sleep(0))
            else:
                writing = asyncio.get_running_loop().create_task(write_until_fenced())
                while last["checkpoint"] < 3:
                    await asyncio.sleep(0)
        return loaded

    monkeypatch.setattr(store_b, "load", load_then_write)
    async with app_client(app_b) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))
    assert writing is not None
    await asyncio.wait_for(writing, 5)

    assert frame_events(frames)[-1] == "done"
    stored = await turns.turn(left.id)
    conversation = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert conversation is not None
    first = conversation.turns[0]
    assert first["readings"][0] == _reading(last["checkpoint"])
    assert [p["revision"] for p in first["plans"]] == [plan["revision"]]
    assert first["specs"] == {used: {"spec_id": used}}
    if lapsed == "finishes_the_turn":
        assert (stored.status, first["error"]) == (TurnStatus.DONE, "state_not_saved")
    else:
        assert (stored.status, first["error"]) == (TurnStatus.ABANDONED, "abandoned")
        assert first["assistant"] == last["text"]
    assert [(line["trace_id"], line["error"]) for line in _turn_log_lines(caplog)] == [
        (first["trace_id"], first["error"]),
        (conversation.turns[1]["trace_id"], None),
    ]


async def test_a_turn_that_fails_after_its_claim_leaves_the_paused_turn_s_frame_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn 1 pauses on a question after two segments. A `/turn` claims the
    lease and fails before it opens its turn. The answer to the question
    then resumes turn 1 with frame numbers past every number its segments
    sent, since the failed claim reserved none."""
    app = build_app(
        search_call("aid to Kenya"),
        *_plan("q with forks", *_ask()),
        plain_text_part("Reading A."),
        resolver=CannedSearch(definite_envelope(spec_id=SCRIPTED_SPEC)),
        executor=ScriptedExecutor(),
        tool_surface=ScriptedSurface(),
    )
    turns = app.state.studio.turns
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        paused = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        elicitation = frame_of(paused, "elicitation.request")
        (question,) = elicitation["questions"]

        with monkeypatch.context() as patch:

            async def unreadable(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("the turn could not be read")

            patch.setattr(turns, "open_cursor", unreadable)
            with pytest.raises(RuntimeError, match="could not be read"):
                await client.post("/api/studio/turn", json=studio_turn_body("other"), headers=AUTH)

        resumed = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(
                elicitation["interrupt_id"],
                "answer",
                answers={"q1": _pick(question["options"][0]["id"])},
            ),
        )

    sent = [frame["seq"] for frame in (*first, *paused)]
    assert min(frame["seq"] for frame in resumed) > max(sent)


class _CallingSurface(ScriptedSurface):
    """`ScriptedSurface`, recording the name of every tool it is called with."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        self.calls.append(op)
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


async def test_a_retried_approval_is_dated_by_its_first_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's resume of a plan approval answered at T dies before its run is
    admitted. B's retry of the same answer a day and an hour later carries
    the plan approved as of T on, so its run is refused as expired and
    nothing is dispatched."""
    answered = datetime.now(UTC) - timedelta(hours=25)

    class _AnsweredThen(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:
            return answered.astimezone(tz)

    entered = asyncio.Event()

    async def _dies_before_admission(plan: PlannerPlan, **kwargs: Any) -> Any:
        entered.set()
        await asyncio.Event().wait()

    approved_at: list[datetime] = []
    approve = PlannerPlan.approve

    def _recording_approve(self: PlannerPlan, *, at: datetime) -> PlannerPlan:
        approved_at.append(at)
        return approve(self, at=at)

    monkeypatch.setattr(PlannerPlan, "approve", _recording_approve)
    clock = await StoreClock.start(shared_engine())
    store_a = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    store_b = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    app_a = build_app(*_plan(), tool_surface=ScriptedSurface(), store=store_a)

    async with app_client(app_a) as client_a:
        first = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        with monkeypatch.context() as patched:
            for module in (interrupt_module, turn_module, claim_module):
                patched.setattr(module, "datetime", _AnsweredThen)
            patched.setattr(execute_module, "execute_approved_plan", _dies_before_admission)
            resume = asyncio.ensure_future(
                stream_frames(
                    client_a,
                    "/api/studio/interrupt",
                    interrupt_body(plan["interrupt_id"], "approve"),
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=5)
            _dies_on_a_stop(app_a)
            cancel = await client_a.post(
                "/api/studio/cancel",
                json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
                headers=AUTH,
            )
            assert cancel.status_code == 204
            assert frame_events(await asyncio.wait_for(resume, timeout=5))[-1] == "error"
            await _crash_leaves_no_stop()

    surface = _CallingSurface()
    app_b = build_app(tool_surface=surface, store=store_b)
    async with app_client(app_b) as client_b:
        await clock.advance(segment.SEGMENT_TTL_S + 1)  # A's segment has expired
        await stream_frames(
            client_b, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    assert approved_at == [answered]
    assert surface.calls == []
    reloaded = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None
    assert [record.at for record in reloaded.approvals] == [answered]


async def test_a_different_answer_after_a_crashed_resume_expires_is_refused() -> None:
    """The same crash as above, but B's retry disagrees with the answer
    that actually resumed the turn: refused for good, even once A's
    segment has expired and a matching retry would have succeeded."""
    clock = await StoreClock.start(shared_engine())
    store_a = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    store_b = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    app_a = build_app(
        *_plan(),
        tool_surface=ScriptedSurface(),
        store=store_a,
    )

    async with app_client(app_a) as client_a:
        first = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        await _approve_plan_then_hang(client_a, app_a, plan)

    app_b = build_app(
        tool_surface=ScriptedSurface(),
        store=store_b,
    )
    async with app_client(app_b) as client_b:
        await clock.advance(segment.SEGMENT_TTL_S + 1)  # A's segment has expired

        mismatched = await client_b.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "reject"),
            headers=AUTH,
        )

    assert mismatched.status_code == 409
    body = mismatched.json()
    assert body["error"] == "edit_conflict"
    reloaded = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None
    assert plan["interrupt_id"] in reloaded.pending
    assert reloaded.pending[plan["interrupt_id"]].answer == {"decision": "approve", "payload": None}
    # B's claim, never saved, is gone from its live state.
    assert store_b.current(PRINCIPAL, CONVERSATION).segment == reloaded.segment


@pytest.mark.parametrize(
    ("retried", "status"),
    [pytest.param(0, 200, id="same-answers"), pytest.param(1, 409, id="other-answers")],
)
async def test_a_retried_resume_of_an_ask_must_carry_the_answers_that_resumed_it(
    retried: int, status: int
) -> None:
    """A's resume of an answered ask dies on its search, its segment lease
    left behind. Once the lease expires, B's retry resumes only with the
    answers A resumed with; other answers to the same question are refused
    for good."""
    clock = await StoreClock.start(shared_engine())
    store_a = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    store_b = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    resolver = _HangingResolver()
    app_a = build_app(
        *_ask("reading A", "reading B"),
        *card_parts(),
        resolver=resolver,
        store=store_a,
    )

    async with app_client(app_a) as client_a:
        first = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        option_ids = [option["id"] for option in elicitation["questions"][0]["options"]]
        resume = asyncio.ensure_future(
            stream_frames(
                client_a,
                "/api/studio/interrupt",
                interrupt_body(
                    elicitation["interrupt_id"], "answer", answers={"q1": _pick(option_ids[0])}
                ),
            )
        )
        await asyncio.wait_for(resolver.entered.wait(), timeout=5)
        _dies_on_a_stop(app_a)
        cancel = await client_a.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
        assert cancel.status_code == 204
        await asyncio.wait_for(resume, timeout=5)
        await _crash_leaves_no_stop()

    app_b = build_app(plain_text_part("Reading A."), store=store_b)
    async with app_client(app_b) as client_b:
        await clock.advance(segment.SEGMENT_TTL_S + 1)  # A's segment has expired
        retry = await client_b.post(
            "/api/studio/interrupt",
            json=interrupt_body(
                elicitation["interrupt_id"], "answer", answers={"q1": _pick(option_ids[retried])}
            ),
            headers=AUTH,
        )

    assert retry.status_code == status


class _GatedSurface(ScriptedSurface):
    """`ScriptedSurface`, but each `call_tool` waits for `release` first, so a
    resumed segment holds its lease until the test lets it go on."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()

    async def call_tool(self, **kwargs: Any) -> ToolCallResult:
        await self.release.wait()
        return await super().call_tool(**kwargs)


def _meet_at_first_save(monkeypatch: pytest.MonkeyPatch, *apps: FastAPI) -> None:
    """Hold each app's next `StudioStore.save` until every app has reached
    its own, so each request has loaded the conversation and read the turn's
    cursor before any of them saves."""
    barrier = asyncio.Barrier(len(apps))

    def _meeting(save: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        met = False

        async def _save(*args: Any, **kwargs: Any) -> Any:
            nonlocal met
            if not met:
                met = True
                async with asyncio.timeout(10):
                    await barrier.wait()
            return await save(*args, **kwargs)

        return _save

    for app in apps:
        store = app.state.studio.store
        monkeypatch.setattr(store, "save", _meeting(store.save))


async def test_two_concurrent_first_answers_to_one_interrupt_give_one_stream_and_one_409(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A and B both answer the SAME fresh interrupt at once: whichever
    instance's claim save lands first resumes the turn; the other's save
    finds the ledger already moved and answers the existing 409, rather
    than each resuming its own segment of the turn. Both claim saves wait
    until both requests have loaded the conversation and read the paused
    cursor, so the answers overlap however the loop schedules them. The
    winner's plan step waits on a gate, so its segment still holds the
    lease when the loser's answer comes back."""
    surface_a, surface_b = _GatedSurface(), _GatedSurface()
    app_a = build_app(*_plan(), tool_surface=surface_a)
    app_b = build_app(tool_surface=surface_b)

    async with app_client(app_a) as client_a:
        first = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")

    _meet_at_first_save(monkeypatch, app_a, app_b)
    async with app_client(app_a) as client_a, app_client(app_b) as client_b:
        task_a = asyncio.ensure_future(
            client_a.post(
                "/api/studio/interrupt",
                json=interrupt_body(plan["interrupt_id"], "approve"),
                headers=AUTH,
            )
        )
        task_b = asyncio.ensure_future(
            client_b.post(
                "/api/studio/interrupt",
                json=interrupt_body(plan["interrupt_id"], "approve"),
                headers=AUTH,
            )
        )
        done, _ = await asyncio.wait(
            {task_a, task_b}, timeout=10, return_when=asyncio.FIRST_COMPLETED
        )
        assert [task.result().status_code for task in done] == [409]
        surface_a.release.set()
        surface_b.release.set()
        responses = await asyncio.gather(task_a, task_b)

    statuses = sorted(response.status_code for response in responses)
    assert statuses == [200, 409]
    conflict, loser = next(
        (response, app)
        for response, app in zip(responses, (app_a, app_b), strict=True)
        if response.status_code == 409
    )
    assert conflict.json()["error"] == "transient_unavailable"
    # The losing instance forgets the answer it marked and never saved.
    lost = loser.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert lost.pending[plan["interrupt_id"]].answer is None


async def test_an_answer_refused_as_busy_leaves_no_unsaved_approval_behind() -> None:
    """Another instance streams on the conversation, so an approval's claim
    is refused as busy. The approval it recorded and never saved is
    dropped from the instance's live state."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    store = app.state.studio.store
    other = StudioStore(
        shared_engine(),
    )

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        await other.load(PRINCIPAL, CONVERSATION)
        other.claim_segment(PRINCIPAL, CONVERSATION)
        await other.save(PRINCIPAL, CONVERSATION)

        busy = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "approve"),
            headers=AUTH,
        )

    assert busy.status_code == 409
    assert store.current(PRINCIPAL, CONVERSATION).approvals == []
    reloaded = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None and reloaded.approvals == []
    assert reloaded.pending[plan["interrupt_id"]].answer is None


async def test_a_turn_refused_as_busy_leaves_the_live_state_as_loaded(
    otlp_spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another instance streams on a conversation with a card, so a `/turn`
    is refused as busy. The live state keeps the canvas, trace id and turn
    the load read, and the span the refused turn opened ends as
    `not_started` at warning level and is exported."""
    app = build_app(*card_parts(), resolver=canned_search())
    store = app.state.studio.store
    other = StudioStore(
        shared_engine(),
    )
    ended: list[tuple[str | None, str]] = []
    real_end = studio_state_module.end_turn_segment

    def recording_end(handle: Any, **kwargs: Any) -> None:
        if handle is not None:
            ended.append((kwargs.get("status"), kwargs.get("level", "ERROR")))
        real_end(handle, **kwargs)

    flushes: list[int] = []

    async def flush() -> None:
        flushes.append(_turn_spans(otlp_spans))

    async with app_client(app) as client:
        await _conversation_with_component(client)
        loaded = store.current(PRINCIPAL, CONVERSATION)
        before = (loaded.trace_id, loaded.turn_index, loaded.composition)
        await other.load(PRINCIPAL, CONVERSATION)
        other.claim_segment(PRINCIPAL, CONVERSATION)
        await other.save(PRINCIPAL, CONVERSATION)
        monkeypatch.setattr(studio_state_module, "end_turn_segment", recording_end)
        monkeypatch.setattr(studio_stream_module, "end_turn_segment", recording_end)
        monkeypatch.setattr(claim_module, "flush_telemetry", flush)
        monkeypatch.setattr(studio_stream_module, "flush_telemetry", flush)

        busy = await client.post("/api/studio/turn", json=studio_turn_body("again"), headers=AUTH)

    assert busy.status_code == 409
    live = store.current(PRINCIPAL, CONVERSATION)
    assert live.composition is not None
    assert (live.trace_id, live.turn_index, live.composition) == before
    reloaded = await other.load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None
    assert (reloaded.trace_id, reloaded.turn_index) == before[:2]
    assert ended == [("not_started", "WARNING")]
    # The first turn's segment, then the refused one's.
    assert flushes == [2]


async def test_an_answer_after_a_refused_turn_resumes_on_the_paused_turn_s_span(
    otlp_spans: InMemorySpanExporter,
) -> None:
    """A `/turn` on a paused conversation loses its claim save, so nothing
    is claimed. The answer that follows resumes the paused turn on its own
    span: the span the resumed segment ends is the one whose external id is
    the paused turn's trace id."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    store = app.state.studio.store
    real_claim = store.claim_turn_lease
    refused: list[str] = []

    async def claimed_elsewhere(
        principal: str, conversation_id: str, *args: Any, **kwargs: Any
    ) -> None:
        refused.append(conversation_id)
        raise ConversationStale(conversation_id)

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        store.claim_turn_lease = claimed_elsewhere  # type: ignore[method-assign]
        stale = await client.post("/api/studio/turn", json=studio_turn_body("other"), headers=AUTH)
        store.claim_turn_lease = real_claim  # type: ignore[method-assign]
        second = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
        )

    assert (stale.status_code, refused) == (409, [CONVERSATION])
    trace_id = frame_of(second, "done")["trace_id"]
    turns = [span for span in otlp_spans.get_finished_spans() if span.name == "turn.segment"]
    assert (turns[-1].attributes or {})["dfo.external_id"] == trace_id


async def test_an_answer_whose_turn_holds_no_pause_is_refused_before_anything_is_saved(
    otlp_spans: InMemorySpanExporter,
) -> None:
    """No open turn is paused on the answer's interrupt, so `/interrupt`
    answers 404 before its claim save: no approval of the plan is recorded
    and the pending entry is not marked resuming, live or stored, so an
    answer with another decision is refused the same way, never as a
    conflict with the first. The lock is released, and the refused answers
    open no span: the one span ended is the paused segment's."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    store = app.state.studio.store

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        async with shared_engine().begin() as conn:
            await conn.execute(text("DELETE FROM turn_cursors"))

        responses = [
            await client.post(
                "/api/studio/interrupt",
                json=interrupt_body(plan["interrupt_id"], *decision),
                headers=AUTH,
            )
            for decision in (("approve",), ("amend", "use commitments"))
        ]

    assert [(r.status_code, r.json()["error"]) for r in responses] == [(404, "not_found")] * 2
    assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()
    stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    for state in (store.current(PRINCIPAL, CONVERSATION), stored):
        assert state is not None and state.segment is None
        assert state.approvals == []
        pending = state.pending[plan["interrupt_id"]]
        assert (pending.answer, pending.resuming_segment) == (None, None)
    assert _turn_spans(otlp_spans) == 1


async def test_a_resumed_segments_stream_fatal_error_leaves_no_resuming_entry() -> None:
    """A resumed segment that ends in a stream-fatal error (not a crash)
    drops its resuming entry through `release`'s own `drop_resuming`, the
    same as a clean `done`, so a later retry of the same answer is refused
    the same way an unknown interrupt id is."""

    class _BoomExecutor(ScriptedExecutor):
        async def __call__(
            self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
        ) -> dict[str, Any]:
            raise RuntimeError("describe_frame call failed")

    # The resumed segment's hand-back describes the plan's frame through the
    # executor, which raises.
    app = build_app(*_plan(), executor=_BoomExecutor(), tool_surface=ScriptedSurface())
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")

        resumed = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        assert frame_events(resumed)[-1] == "error"

        retry = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "approve"),
            headers=AUTH,
        )

    assert retry.status_code == 404
    assert retry.json()["error"] == "not_found"


# --- the composition routes ---------------------------------------------------------


async def test_pin_mints_a_user_revision() -> None:
    app = build_app(*card_parts(), resolver=canned_search())
    async with app_client(app) as client:
        manifest = await _conversation_with_component(client)
        response = await client.post(
            "/api/studio/composition",
            json=mutation_body(manifest, [{"op": "pin", "component_id": "cmp_01test0001"}]),
            headers=AUTH,
        )

    assert response.status_code == 200
    updated = response.json()
    assert updated["revision"] == manifest["revision"] + 1
    assert updated["actor"] == "user"
    assert updated["blocks"][0]["pinned"] is True


async def test_a_stale_expected_revision_is_an_edit_conflict_and_applies_nothing() -> None:
    app = build_app(*card_parts(), resolver=canned_search())
    async with app_client(app) as client:
        manifest = await _conversation_with_component(client)
        body = mutation_body(manifest, [{"op": "remove", "component_id": "cmp_01test0001"}])
        body["expected_revision"] = manifest["revision"] + 41

        conflict = await client.post("/api/studio/composition", json=body, headers=AUTH)

        assert conflict.status_code == 409
        assert conflict.json()["error"] == "edit_conflict"
        # Nothing applied: the block is still there at the same revision.
        retry = await client.post(
            "/api/studio/composition",
            json=mutation_body(manifest, [{"op": "pin", "component_id": "cmp_01test0001"}]),
            headers=AUTH,
        )
    assert retry.status_code == 200


async def test_two_same_instance_compositions_give_one_success_and_one_conflict() -> None:
    """Two `/composition` calls target the SAME conversation and instance,
    both against the current revision. A's `mutate_composition` call is
    delayed (`gated_mutate_composition`) until after B's whole request has
    run, and the composition lock serializes them so the two never
    interleave. One call succeeds; the other's `expected_revision`
    is stale, so it returns `edit_conflict` rather than a second silent 200
    that drops one edit."""
    app = build_app(*card_parts(), resolver=canned_search())
    async with app_client(app) as client:
        manifest = await _conversation_with_component(client)

        real_mutate_composition = app.state.studio.store.mutate_composition
        a_paused = asyncio.Event()
        release_a = asyncio.Event()
        calls = 0

        async def gated_mutate_composition(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                a_paused.set()
                await release_a.wait()
            return await real_mutate_composition(*args, **kwargs)

        app.state.studio.store.mutate_composition = gated_mutate_composition

        task_a = asyncio.ensure_future(
            client.post(
                "/api/studio/composition",
                json=mutation_body(manifest, [{"op": "pin", "component_id": "cmp_01test0001"}]),
                headers=AUTH,
            )
        )
        await asyncio.wait_for(a_paused.wait(), timeout=5)

        task_b = asyncio.ensure_future(
            client.post(
                "/api/studio/composition",
                json=mutation_body(manifest, [{"op": "remove", "component_id": "cmp_01test0001"}]),
                headers=AUTH,
            )
        )
        await asyncio.sleep(0.05)  # let B run as far as it can without A's release

        release_a.set()
        response_a = await asyncio.wait_for(task_a, timeout=5)
        response_b = await asyncio.wait_for(task_b, timeout=5)

    statuses = sorted([response_a.status_code, response_b.status_code])
    assert statuses == [200, 409]
    conflict = response_a if response_a.status_code == 409 else response_b
    assert conflict.json()["error"] == "edit_conflict"


async def test_a_composition_edit_leaves_the_instance_s_live_state_alone() -> None:
    """`/composition` reads the stored canvas and digest entries in its own
    transaction. It never reloads the live state this instance keeps, which
    a `/turn` on the same instance may be claiming over, so a field the live
    state holds and has not saved survives the edit."""
    app = build_app(*card_parts(), resolver=canned_search())
    store = app.state.studio.store
    async with app_client(app) as client:
        manifest = await _conversation_with_component(client)
        live = store.current(PRINCIPAL, CONVERSATION)
        live.turn.user_message = "claimed, not yet saved"
        response = await client.post(
            "/api/studio/composition",
            json=mutation_body(manifest, [{"op": "pin", "component_id": "cmp_01test0001"}]),
            headers=AUTH,
        )

    assert response.status_code == 200, response.text
    assert store.current(PRINCIPAL, CONVERSATION) is live
    assert live.turn.user_message == "claimed, not yet saved"
    assert live.composition.blocks[0].pinned is True


async def test_an_unknown_composition_id_is_a_404_tool_error() -> None:
    """A known conversation with no such composition -- distinct from
    `test_an_unknown_conversation_is_a_404_on_composition` below, which the
    store never held at all."""
    async with app_client(build_app()) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body())
        response = await client.post(
            "/api/studio/composition",
            json={
                "kind": "composition.mutate",
                "schema_version": 1,
                "conversation_id": CONVERSATION,
                "composition_id": "cps_nonexistent",
                "operations": [{"op": "pin", "component_id": "cmp_x"}],
            },
            headers=AUTH,
        )
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


async def test_an_unknown_conversation_is_a_404_on_composition() -> None:
    async with app_client(build_app()) as client:
        response = await client.post(
            "/api/studio/composition",
            json={
                "kind": "composition.mutate",
                "schema_version": 1,
                "conversation_id": CONVERSATION,
                "composition_id": "cps_nonexistent",
                "operations": [{"op": "pin", "component_id": "cmp_x"}],
            },
            headers=AUTH,
        )
    assert response.status_code == 404
    body = response.json()
    assert body["error"] == "not_found"
    assert body["pointer"] == "/conversation_id"


# --- failures reach the stream as error frames ---------------------------------------


def _timeout_error(tool: str, arguments: dict[str, Any] | None = None) -> MCPError:
    """What `harness.studio.clients.resolver._raise_call_tool_error` raises when a
    per-tool deadline elapses: the same `MCPError` the transport raises, tagged
    with which tool hit it and a key of the call itself (tool + its own
    arguments) -- the same shape
    `harness.studio.clients.resolver._McpTimeoutError`/`_canonical_arguments`
    build, so these tests exercise `harness.studio.translate.fatal.stream_fatal`'s real repeat
    logic."""
    error = MCPError(code=REQUEST_TIMEOUT, message=f"{tool} timed out")
    error.timeout_tool = tool  # type: ignore[attr-defined]
    canonical = json.dumps(arguments or {}, sort_keys=True, separators=(",", ":"), default=str)
    error.timeout_key = f"{tool}:{canonical}"  # type: ignore[attr-defined]
    return error


def _fatal(conversation: ConversationState, exc: Exception) -> dict[str, Any]:
    """The wire `error` of the stream-fatal frame `exc` ends a fresh turn of
    `conversation` with."""
    conversation.begin_turn()
    frame = stream_fatal(conversation, exc)
    return frame.model_dump(mode="json", exclude_none=True)["error"]


@pytest.mark.parametrize(
    ("tool", "arguments", "retry"),
    [
        ("search", {"question": "kenya oda 2023"}, "do_not_retry"),
        ("search", {"question": "mali oda 2024"}, "retry_after_delay"),
        ("get_data", {"spec_id": SPEC_A}, "retry_after_delay"),
    ],
    ids=["same-call", "different-arguments", "different-tool"],
)
def test_a_timeout_is_advised_the_wait_unless_the_same_call_timed_out_before(
    tool: str, arguments: dict[str, Any], retry: str
) -> None:
    """The first timeout on a call is transient and advises the pinned wait.
    The conversation remembers each timed-out call by its tool and its own
    arguments: the same call timing out again says the wait bought nothing,
    while a different search, or another tool, is a first occurrence: evidence
    the service is slow, and still worth the wait."""
    conversation = ConversationState(conversation_id=CONVERSATION)

    first = _fatal(conversation, _timeout_error("search", {"question": "kenya oda 2023"}))
    again = _fatal(conversation, _timeout_error(tool, arguments))

    assert first["error"] == "transient_unavailable"
    assert first["retry"] == "retry_after_delay"
    assert first["retry_after_seconds"] == 30
    assert again["error"] == "transient_unavailable"
    assert again["retry"] == retry
    assert again.get("retry_after_seconds") == (30 if retry == "retry_after_delay" else None)
    # The reply is the transient sentence for the frame's retry mode. It names
    # no tool and no trace id.
    for error in (first, again):
        assert error["detail"] == classed_sentence("transient_unavailable", error["retry"])
        assert is_user_sentence(error["detail"])
        assert conversation.trace_id not in error["detail"]
    assert (again["detail"] == first["detail"]) is (retry == "retry_after_delay")


def test_a_surface_changed_refusal_reaches_the_wire_as_do_not_retry() -> None:
    """`harness.pipeline.execution.outcomes.RefusalKind.SURFACE_CHANGED` -- a plan step whose
    tool has changed since the plan was compiled -- has no member of its own
    in `harness.wire.base.ErrorCode`. `harness.studio.translate.fatal.stream_fatal`
    must not fall back to `transient_unavailable`/`retry_after_delay` for it: retrying a stale
    compiled plan can never clear the mismatch, so the wire frame has to
    carry `capability_unavailable`/`do_not_retry` and no `retry_after_seconds`,
    honouring the refusal's own declared `retry_mode` instead of discarding
    it."""
    refused = ResolverError(
        "surface changed",
        refusal={
            "code": "surface_changed",
            "retry_mode": "do_not_retry",
            "message": "a plan step's tool has changed since the plan was compiled",
        },
    )

    error = _fatal(ConversationState(conversation_id=CONVERSATION), refused)

    assert error["error"] == "capability_unavailable"
    assert error["retry"] == "do_not_retry"
    assert "retry_after_seconds" not in error


async def test_a_write_component_timeout_is_never_advised_a_retry() -> None:
    """The write was sent, so the platform may have stored the component, and a
    retry can store a second draft. An Edit Card write is a call no agent
    tool answers, so its timeout ends the stream."""

    class WriteTimeoutExecutor(ScriptedExecutor):
        async def __call__(
            self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
        ) -> dict[str, Any]:
            if tool == "write_component" and "component_id" in args:
                self.calls.append({"tool": tool, "args": args})
                raise _timeout_error(tool, args)
            return await super().__call__(tool=tool, args=args)

    executor = WriteTimeoutExecutor(
        [*card_results(write_token=WRITE_TOKEN), described_view(), VIEW]
    )
    edit_model = ScriptedEditModel(
        {"text": "Renamed the card.", "patch": {"title": "Aid to Kenya, 2018"}, "recreate": None}
    )
    app = build_app(
        *card_parts(), resolver=canned_search(), executor=executor, edit_model=edit_model
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("rename it"))

    assert executor.calls[-1]["tool"] == "write_component"
    error = frame_of(frames, "error")["error"]
    assert error["error"] == "transient_unavailable"
    assert error["retry"] == "do_not_retry"
    assert error.get("retry_after_seconds") is None
    assert error["detail"] == classed_sentence(HarnessCode.WRITE_UNCONFIRMED, "do_not_retry")
    assert error["detail"] != classed_sentence("transient_unavailable", "do_not_retry")
    assert is_user_sentence(error["detail"])


# --- cancel --------------------------------------------------------------------


async def test_cancel_aborts_a_streaming_turn_with_a_cancelled_error_frame() -> None:
    """POST /api/studio/cancel while a turn streams: the stream ends with a
    stream-fatal `cancelled` error frame and no `done` follows."""

    app = build_app(*card_parts(), resolver=_HangingResolver())
    studio = app.state.studio

    async def _armed() -> None:
        while not any(
            entry.state is not None and entry.state.renew_now is not None
            for entry in studio.store._runtime.values()
        ):
            await asyncio.sleep(0.01)

    async with app_client(app) as client:
        stream_task = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(_armed(), timeout=5)
        cancel = await client.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
        frames = await asyncio.wait_for(stream_task, timeout=5)

    assert cancel.status_code == 204
    assert frame_events(frames)[-1] == "error"
    assert frame_of(frames, "error")["error"]["error"] == "cancelled"
    assert "done" not in frame_events(frames)


async def test_cancelling_an_idle_conversation_is_a_no_op_204() -> None:
    """The conversation id here was never created by a `/turn`, so this also
    pins the unknown-conversation case: `/cancel`'s contract is an idempotent
    no-op, unlike `/interrupt` and `/composition`'s 404."""
    async with app_client(build_app()) as client:
        response = await client.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
    assert response.status_code == 204


# --- the Edit Card route (component_ref intent=edit) ----------------------------


class ScriptedEditModel:
    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self.result


_OVERLAP = {
    "code": "places_or_donors_overlap",
    "severity": "warn",
    "detail": "World includes Kenya, so the same amounts are counted twice.",
    "params": {"shared": {"id": "country/KEN", "label": "Kenya"}},
}
_NOT_KEPT = {"code": "not_kept", "severity": "warn", "detail": "Not kept."}


_TWO_OF_TEN = Cut(drawn=2, ranking=Ranking.LARGEST, holding=10, period="2023")


@pytest.mark.parametrize(
    ("drawn_warnings", "stored_warnings", "stated"),
    [
        (None, None, None),
        ([_OVERLAP], [_NOT_KEPT, _OVERLAP], [_NOT_KEPT, _OVERLAP]),
        ([_OVERLAP], None, []),
    ],
    ids=["none", "changed", "dropped"],
)
@pytest.mark.parametrize(
    ("record", "title"),
    [
        (CardRecord(), "Aid to Kenya, 2018-2024"),
        (CardRecord(left_out="without France"), "Aid to Kenya, without France, 2018-2024"),
        (
            CardRecord(title=CutTitle(subject="Aid", cut=_TWO_OF_TEN), left_out="without France"),
            "Aid to Kenya, without France, 2018-2024 (2 largest of 10 in 2023)",
        ),
    ],
    ids=["whole", "a-donor-left-out", "cut"],
)
async def test_component_ref_edit_patch_streams_component_revised(
    monkeypatch: pytest.MonkeyPatch,
    record: CardRecord,
    title: str,
    drawn_warnings: list[dict[str, Any]] | None,
    stored_warnings: list[dict[str, Any]] | None,
    stated: list[dict[str, Any]] | None,
) -> None:
    """A card's `warnings` reach both frames and the state read's stored card,
    as an empty list on a revision that drops the ones the card held. A new title keeps
    who the card's values leave out and its cut."""
    monkeypatch.setattr(
        "harness.studio.translate.translator.card_records",
        lambda state: {"cmp_01test0001": record},
    )
    first = {**COMPONENT, **({"warnings": drawn_warnings} if drawn_warnings else {})}
    revised_component = {
        **COMPONENT,
        "revision": 2,
        "fact_summary": {**COMPONENT["fact_summary"], "revision": 2},
        **({"warnings": stored_warnings} if stored_warnings else {}),
    }
    executor = ScriptedExecutor(
        [
            *card_results(first, write_token=WRITE_TOKEN),
            described_view(),
            VIEW,
            {"outcome": "ok", "frame_refs": [], "component": revised_component},
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel(
        {
            "text": "Renamed the card.",
            "patch": {"title": "Aid to Kenya, 2018-2024"},
            "recreate": None,
        }
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=edit_model,
    )
    async with app_client(app) as client:
        created = await stream_frames(client, "/api/studio/turn", studio_turn_body())
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        drawn = [card["component_id"] for card in conversation.canvas_cards()]
        frames = await stream_frames(client, "/api/studio/turn", edit_body("rename it"))
        read = await client.get(
            "/api/studio/state",
            params={"conversation_id": CONVERSATION, "since": 1},
            headers=AUTH,
        )

    assert frame_events(frames)[-1] == "done"
    assert frame_of(created, "component.created").get("warnings") == drawn_warnings
    assert frame_of(frames, "component.revised").get("warnings") == stated
    ((card,),) = [turn["cards"] for turn in read.json()["closed_since"]]
    assert card.get("warnings") == stated
    # A revised card no longer draws the intent make_charts wrote it from.
    assert (drawn, conversation.canvas_cards()) == (["cmp_01test0001"], [])
    revised = frame_of(frames, "component.revised")
    assert revised["component_id"] == "cmp_01test0001"
    assert revised["revision"] == 2
    assert revised["changed"] == ["title"]
    manifest = frame_of(frames, "done")["composition"]
    assert manifest["blocks"][0]["revision"] == 2
    assert manifest["blocks"][0]["title"] == title
    assert edit_model.calls[0]["stored_intent"] == STORED_INTENT
    # the edit turn's exact call sequence and the write's exact arguments
    assert [c["tool"] for c in executor.calls[3:]] == [
        "describe_component",
        "describe_frame",
        "write_component",
    ]
    assert executor.calls[-1]["args"] == {
        "intent": {"title": title},
        "component_id": "cmp_01test0001",
        "write_token": WRITE_TOKEN,
        CARD_FRAME_KEY: STORED_INTENT["frame_ref"],
    }


async def _edit_without_a_write_token(
    patch: dict[str, Any],
    *,
    stored_intent: dict[str, Any] = STORED_INTENT,
    removed: bool = False,
    view: dict[str, Any] = VIEW,
) -> tuple[list[dict[str, Any]], ScriptedExecutor]:
    """An Edit Card patch on a card this conversation holds no write
    token for: its create returned none, as a fork, a gallery card or a
    card made before tokens would. `removed` takes the card off the canvas
    before the edit, and `describe_frame` answers `view`."""
    recreated = {
        **COMPONENT,
        "component_id": "cmp_01test0002",
        "payload": resolved_revision(
            "stat_card",
            component_id="cmp_01test0002",
            frame_ref=REF_A,
            title="Aid to Kenya, 2018-2024",
        ),
    }
    executor = ScriptedExecutor(
        [
            *card_results(),
            described_view(stored_intent=stored_intent),
            view,
            {"outcome": "ok", "frame_refs": [], "component": recreated},
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel({"text": "Renamed the card.", "patch": patch, "recreate": None})
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=edit_model,
    )
    async with app_client(app) as client:
        manifest = await _conversation_with_component(client)
        if removed:
            response = await client.post(
                "/api/studio/composition",
                json=mutation_body(manifest, [{"op": "remove", "component_id": "cmp_01test0001"}]),
                headers=AUTH,
            )
            assert response.json()["blocks"] == []
        frames = await stream_frames(client, "/api/studio/turn", edit_body("rename it"))
    return frames, executor


async def test_an_edit_patch_on_a_card_holding_no_write_token_recreates_it_in_its_slot() -> None:
    """A card this conversation holds no write token for cannot be
    revised, so the patch is merged into the stored intent and written as
    a create, and the new card takes the old block's slot."""
    frames, executor = await _edit_without_a_write_token(
        {"title": "Aid to Kenya, 2018-2024", "select": {"unit": "USD"}},
        view=view_with("unit", "USD"),
    )

    assert "component.revised" not in frame_events(frames)
    assert frame_of(frames, "component.created")["component_id"] == "cmp_01test0002"
    manifest = frame_of(frames, "done")["composition"]
    assert [b["component_id"] for b in manifest["blocks"]] == ["cmp_01test0002"]
    # A create: the stored intent with the patch merged in at the top
    # level, as apis `merge_intent` merges a revise, so `select` is
    # replaced whole, and no component_id or token.
    assert executor.calls[-1] == {
        "tool": "write_component",
        "args": {
            "intent": {
                **STORED_INTENT,
                "title": "Aid to Kenya, 2018-2024",
                "select": {"unit": "USD"},
            }
        },
    }


async def test_a_card_rebuilt_after_it_left_the_canvas_is_not_put_back_on_it() -> None:
    frames, _ = await _edit_without_a_write_token(
        {"title": "Aid to Kenya, 2018-2024"}, removed=True
    )

    created = frame_of(frames, "component.created")
    assert created["component_id"] == "cmp_01test0002"
    assert "replaces" not in created
    assert "composition.updated" not in frame_events(frames)
    assert frame_of(frames, "done")["composition"]["blocks"] == []


def _described_frame(name: str) -> dict[str, Any]:
    """The saved `description` of the wire fixture `name`."""
    fixtures = Path(__file__).parents[2] / "wire_fixtures" / "studio"
    return json.loads((fixtures / name).read_text())["description"]


@pytest.mark.parametrize(
    "revised",
    [{"description": _described_frame("event-28-component-revised-description.json")}, {}],
    ids=["described", "not-described"],
)
async def test_a_cards_description_rides_its_frames_alone(revised: dict[str, Any]) -> None:
    """Each frame states the description of its own revision, the revise's frame none where
    that revision has none. The conversation keeps no copy, the state read states none, and
    no model is sent a word of it."""
    drawn = _described_frame("event-27-component-description.json")
    facts = COMPONENT["fact_summary"]
    executor = ScriptedExecutor(
        [
            *card_results({**COMPONENT, "description": drawn}, write_token=WRITE_TOKEN),
            described_view(),
            VIEW,
            {
                "outcome": "ok",
                "frame_refs": [],
                "component": {
                    **COMPONENT,
                    "revision": 2,
                    "fact_summary": {**facts, "revision": 2},
                    **revised,
                },
            },
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel(
        {"text": "Renamed the card.", "patch": {"title": "Aid"}, "recreate": None}
    )
    app = build_app(
        *card_parts(),
        plain_text_part("The card shows aid to Kenya."),
        resolver=canned_search(),
        executor=executor,
        edit_model=edit_model,
    )
    async with app_client(app) as client:
        created = await stream_frames(client, "/api/studio/turn", studio_turn_body())
        frames = await stream_frames(client, "/api/studio/turn", edit_body("rename it"))
        await stream_frames(client, "/api/studio/turn", studio_turn_body("what does it show?"))
        read = await client.get(
            "/api/studio/state",
            params={"conversation_id": CONVERSATION, "since": 1},
            headers=AUTH,
        )

    assert frame_of(created, "component.created")["description"] == drawn
    stated = frame_of(frames, "component.revised")
    assert {key: stated[key] for key in ("description",) if key in stated} == revised

    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert "description" not in conversation.components[COMPONENT["component_id"]]
    cards = [card for turn in read.json()["closed_since"] for card in turn["cards"]]
    assert cards
    # The requests hold what `make_charts` returned of the card, and the canvas after it.
    sent = "".join(
        part.model_dump_json(exclude_none=True)
        for request in app.state.model.requests
        for part in (request.generate_config, *request.content_list)
    )
    assert "reply_figures" in sent
    assert COMPONENT["component_id"] in sent
    for held in (json.dumps(cards), sent, json.dumps(edit_model.calls, default=str)):
        assert "built_from" not in held
        assert all(step["text"] not in held for step in drawn["steps"])


async def test_a_rebuilt_card_is_reported_as_a_new_card() -> None:
    """The model drafted its text for an in-place revise; the user reads
    that the card became a new one with a fresh history."""
    frames, _ = await _edit_without_a_write_token({"title": "Aid to Kenya, 2018-2024"})

    text = frame_of(frames, "message.complete")["text"]
    assert text != "Renamed the card."
    assert "new card" in text
    assert "new id" in text
    assert "fresh revision history" in text
    step = next(f for f in frames if f["event"] == "activity.step" and f["step_id"] == "e2")
    assert step["label"] == "Rebuild as a new card"


async def test_a_patch_dropping_a_select_key_drops_it_from_the_rebuilt_card() -> None:
    """The widened select replaces the stored one whole, so the dropped
    series filter does not survive into the new card."""
    stored = {**STORED_INTENT, "select": {"stat_var": "dcid:Aid", "series": ["dac"]}}

    _, executor = await _edit_without_a_write_token(
        {"select": {"stat_var": "dcid:Aid"}}, stored_intent=stored
    )

    assert executor.calls[-1]["args"]["intent"] == {**stored, "select": {"stat_var": "dcid:Aid"}}


async def test_a_patch_naming_a_create_only_field_is_refused_before_any_write() -> None:
    edit_model = ScriptedEditModel(
        {"text": "Changed it.", "patch": {"type": "line_chart"}, "recreate": None}
    )
    executor = ScriptedExecutor(
        [
            *card_results(),
            described_view(),
            VIEW,
        ],
        strict=True,
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=edit_model,
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("make it a line"))

    # The closing message and the failed step give the sentence of the code.
    sentence = classed_sentence(HarnessCode.FIELD_CREATE_ONLY, "correct_and_retry")
    assert frame_of(frames, "message.complete")["text"] == f"The edit was refused. {sentence}"
    step = next(f for f in frames if f["event"] == "activity.step" and f["step_id"] == "e2")
    assert (step["status"], step["detail"]) == ("failed", sentence)
    assert is_user_sentence(sentence)
    assert "component.created" not in frame_events(frames)
    assert [c["tool"] for c in executor.calls].count("write_component") == 1


class _TokenIssuingPlatform:
    """A presentation-mcp client stand-in that behaves like the platform on
    write tokens: a create returns a fresh `cmw_` token in the payload its `_meta`
    carries (`COMPONENT_REPLY_META_KEY`), as the real tool does, and a revise is
    refused unless it presents that component's token."""

    def __init__(self) -> None:
        self.tokens: dict[str, str] = {}
        self.revisions: dict[str, int] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.results: list[SimpleNamespace] = []

    def _result(
        self,
        body: dict[str, Any] | None,
        *,
        text: list[str] | None = None,
        meta: dict[str, Any] | None = None,
        is_error: bool = False,
    ) -> SimpleNamespace:
        content = [SimpleNamespace(type="text", text=block) for block in text or []]
        result = SimpleNamespace(
            is_error=is_error, structured_content=body, content=content, meta=meta
        )
        self.results.append(result)
        return result

    def _written(self, component_id: str, *, token: str | None) -> SimpleNamespace:
        revision = self.revisions[component_id]
        body: dict[str, Any] = {
            "component_id": component_id,
            "revision": revision,
            "fact_summary": {},
        }
        if token is not None:
            body["write_token"] = token
        envelope = resolved_revision(
            "stat_card",
            component_id=component_id,
            revision=revision,
            frame_ref=REF_A,
            title="Aid to Kenya",
        )
        return self._component(body, meta={RESOLVED_PAYLOAD_META_KEY: envelope})

    def _component(
        self, body: dict[str, Any], *, meta: dict[str, Any] | None = None
    ) -> SimpleNamespace:
        """A component reply as presentation-mcp answers one: a lead in `content` and
        `body` in `_meta` alone."""
        lead = f"Stat card (`{body['component_id']}`, revision {body['revision']})."
        return self._result(
            None, text=[lead], meta={**(meta or {}), COMPONENT_REPLY_META_KEY: body}
        )

    async def call_tool(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        meta: dict[str, str],
        progress_handler: Any,
        raise_on_error: bool,
    ) -> SimpleNamespace:
        self.calls.append((tool, dict(arguments)))
        if tool == "describe_frame":
            return self._result(copy.deepcopy(VIEW["view"]))
        if tool == "describe_component":
            component_id = arguments["component_id"]
            return self._component(
                {
                    "component_id": component_id,
                    "revision": self.revisions[component_id],
                    "stored_intent": STORED_INTENT,
                    "fact_summary": {},
                }
            )
        assert tool == "write_component", tool
        component_id = arguments.get("component_id")
        if component_id is None:
            component_id = f"cmp_01test{len(self.tokens) + 1:04d}"
            self.tokens[component_id] = f"cmw_{component_id}_secret"
            self.revisions[component_id] = 1
            return self._written(component_id, token=self.tokens[component_id])
        if arguments.get("write_token") != self.tokens.get(component_id):
            return self._result(
                {
                    "code": "write_refused",
                    "retry_mode": "do_not_retry",
                    "message": "wrong token",
                    "fix": {},
                },
                is_error=True,
            )
        self.revisions[component_id] += 1
        return self._written(component_id, token=None)


@pytest.fixture
async def certified_card_timing(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """The pinned retrieval and saved calculation used by the cross-instance card tests."""
    saved = {
        ("ops_" + "9" * 32, "ocv_" + "9" * 32): FrameRef(
            spec_id="spec_" + "9" * 32, content_version="cv_" + "9" * 32
        )
    }
    async with _timing_for_writes(monkeypatch, saved=saved):
        yield


@pytest.mark.usefixtures("certified_card_timing")
async def test_a_write_token_reaches_the_revise_and_nothing_the_client_sees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A studio create then an Edit Card revise, through the real
    `McpExecutor` over a platform that issues `cmw_` tokens: the revise
    presents the create's token, and no SSE frame, digest,
    turn record, executor record or state repr carries it. The ledger
    holds it apart from the component digest entries."""
    platform = _TokenIssuingPlatform()
    serve_children(monkeypatch, lambda: platform)
    records: list[Any] = []
    drain = RecordingExecutor.drain

    def _drain_and_keep(
        self: RecordingExecutor, conversation: str, upto: int | None = None
    ) -> list[Any]:
        drained = drain(self, conversation, upto)
        records.extend(drained)
        return drained

    release = RecordingExecutor.release

    def _keep_and_release(self: RecordingExecutor, conversation: str) -> None:
        # The records the stream did not translate, which its owner's end
        # drops, taken through the unpatched drain so none is kept twice.
        records.extend(drain(self, conversation))
        release(self, conversation)

    monkeypatch.setattr(RecordingExecutor, "drain", _drain_and_keep)
    monkeypatch.setattr(RecordingExecutor, "release", _keep_and_release)
    provenance = ProvenanceStore()
    provenance.put(
        conversation=f"{PRINCIPAL}/{CONVERSATION}",
        manifest=_lineage_manifest("src:a", REF_A),
        **REF_A,
    )
    edit_model = ScriptedEditModel(
        {
            "text": "Renamed the card.",
            "patch": {"title": "Aid to Kenya, 2018-2024"},
            "recreate": None,
        }
    )
    # The plan's steps run through `tool_surface`, so the platform sees only
    # the hand-back's frame description, the chart's create and the revise.
    app = build_app(
        *_plan("q with forks", *_charts_the_plan()),
        executor=McpExecutor(settings=Settings(), provenance=provenance),
        edit_model=edit_model,
        tool_surface=ScriptedSurface(),
    )
    async with app_client(app) as client:
        created = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(created, "plan.proposed")
        resumed = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        edited = await stream_frames(client, "/api/studio/turn", edit_body("rename it"))

    component_id = frame_of(resumed, "component.created")["component_id"]
    token = platform.tokens[component_id]
    assert frame_of(edited, "component.revised")["revision"] == 2
    revise = platform.calls[-1]
    assert revise[0] == "write_component"
    assert revise[1]["component_id"] == component_id
    assert revise[1]["write_token"] == token
    assert CARD_FRAME_KEY not in revise[1]

    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert conversation.write_tokens == {component_id: token}
    client_visible = [
        *created,
        *resumed,
        *edited,
        conversation.canvas_summary_state(focus=component_id),
        conversation.canvas_listing_state(),
        conversation.conversation_digest_state(),
        conversation.components,
        conversation.turns,
    ]
    assert "cmw_" not in json.dumps(client_visible, default=str)
    assert "cmw_" not in repr(conversation)
    # The edit's revise names the card's frame to the executor, which strips
    # it, and the call's record leaves it out too.
    revises = [
        record
        for record in records
        if record.tool == "write_component" and "component_id" in record.args
    ]
    assert len(revises) == 1
    assert CARD_FRAME_KEY not in revises[0].args
    assert "cmw_" not in json.dumps(
        [(record.args, record.result) for record in records], default=str
    )
    # `McpExecutor` took the token off every result before any reader downstream of
    # `McpExecutor` saw it.
    assert "cmw_" not in json.dumps(
        [
            (r.structured_content, r.meta, [block.text for block in r.content])
            for r in platform.results
        ]
    )

    reloaded = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert reloaded.write_tokens == {component_id: token}
    assert "cmw_" not in json.dumps(reloaded.components)


@pytest.mark.parametrize(
    ("edit", "event"),
    [
        pytest.param(
            {"text": "Renamed.", "patch": {"title": "Aid to Kenya, 2018-2024"}, "recreate": None},
            "component.revised",
            id="revise",
        ),
        pytest.param(
            {
                "text": "Rebuilt.",
                "patch": None,
                "recreate": {
                    "type": "stat_card",
                    "title": "Aid",
                    "select": {"stat_var": "dcid:Aid"},
                },
            },
            "component.created",
            id="recreate",
        ),
    ],
)
@pytest.mark.usefixtures("certified_card_timing")
async def test_an_edit_on_another_instance_states_the_sources_and_count_of_the_first_draw(
    monkeypatch: pytest.MonkeyPatch, edit: dict[str, Any], event: str
) -> None:
    """A card is drawn on one instance from a frame resting on two
    retrievals whose step declared one StatVar, and edited on a second
    instance whose provenance store is empty. The edit reads the lineage the
    card's write stored with it, so the edited card states the same sources
    and indicator count as the first draw."""
    platform = _TokenIssuingPlatform()
    serve_children(monkeypatch, lambda: platform)
    conversation = f"{PRINCIPAL}/{CONVERSATION}"
    drawn = ProvenanceStore()
    retrievals = [
        ({"spec_id": "spec_" + str(n) * 32, "content_version": "cv_" + str(n) * 32}, source)
        for n, source in ((2, "src:a"), (3, "src:b"))
    ]
    for ref, source in retrievals:
        drawn.put(conversation=conversation, manifest=_lineage_manifest(source, ref), **ref)
    # The plan's chart names the plan's terminal frame, and the platform
    # draws it from REF_A.
    for frame in (REF_A, {"spec_id": "ops_" + "9" * 32, "content_version": "ocv_" + "9" * 32}):
        assert drawn.alias(
            conversation=conversation,
            **frame,
            sources=[(ref["spec_id"], ref["content_version"]) for ref, _ in retrievals],
            stat_var_count=1,
        )
    first_store = StudioStore(shared_engine())
    first = build_app(
        *_plan("q with forks", *_charts_the_plan()),
        executor=McpExecutor(settings=Settings(), provenance=drawn, card_lineages=first_store),
        store=first_store,
        tool_surface=ScriptedSurface(),
    )
    async with app_client(first) as client:
        created = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(created, "plan.proposed")
        resumed = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
    second_store = StudioStore(shared_engine())
    second = build_app(
        executor=McpExecutor(
            settings=Settings(),
            provenance=ProvenanceStore(),
            card_lineages=second_store,
        ),
        store=second_store,
        edit_model=ScriptedEditModel(edit),
    )
    async with app_client(second) as client:
        edited = await stream_frames(client, "/api/studio/turn", edit_body("change it"))

    drawn_card = frame_of(resumed, "component.created")
    edited_card = frame_of(edited, event)
    assert [source["id"] for source in drawn_card["provenance"]["sources"]] == ["src:a", "src:b"]
    assert drawn_card["fact_summary"]["attribution"]["indicator_count"] == 1
    # The attribution names the sources and counts them and the indicators.
    assert edited_card["fact_summary"]["attribution"] == drawn_card["fact_summary"]["attribution"]
    if event == "component.created":
        assert edited_card["provenance"]["sources"] == drawn_card["provenance"]["sources"]


class _FrameNamingPlatform(_TokenIssuingPlatform):
    """`_TokenIssuingPlatform` whose created card resolves to the frame its
    write named, so a card drawn from a plan's frame reads that frame's
    lineage."""

    async def call_tool(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        meta: dict[str, str],
        progress_handler: Any,
        raise_on_error: bool,
    ) -> SimpleNamespace:
        result = await super().call_tool(
            tool,
            arguments,
            meta=meta,
            progress_handler=progress_handler,
            raise_on_error=raise_on_error,
        )
        if tool == "write_component" and not result.is_error and result.meta:
            frame = arguments["intent"]["frame_ref"]
            result.meta[RESOLVED_PAYLOAD_META_KEY]["provenance"]["inputs"] = [frame]
        return result


class _FetchingMcpExecutor:
    """`McpExecutor` with `get_data` and `describe_frame` answered as
    `ScriptedExecutor` answers them, and the fetched frame's lineage put in
    the executor's store as `McpExecutor._get_data` puts it."""

    def __init__(self, inner: McpExecutor, provenance: ProvenanceStore) -> None:
        self._inner = inner
        self._provenance = provenance

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        if tool == "get_data":
            self._provenance.put(
                conversation=f"{PRINCIPAL}/{CONVERSATION}",
                manifest=_lineage_manifest("src:a", REF_A),
                **REF_A,
            )
            return {"outcome": "ok", "frame_refs": [REF_A], "summary": "fetched"}
        if tool == "describe_frame":
            return VIEW
        return await self._inner(tool=tool, args=args, on_progress=on_progress)


def _lineage_manifest(source: str, ref: Mapping[str, str]) -> dict[str, Any]:
    """`get_data`'s result for the version `ref` names, cited to `source`."""
    facts = version_facts(
        dataset=ref["spec_id"], version=ref["content_version"], citation=[{"source": source}]
    )
    return version_result(facts)


# The plan frame `ScriptedSurface`'s plan hands back.
_PLAN_REF = {"spec_id": "ops_" + "9" * 32, "content_version": "ocv_" + "9" * 32}


def _plan_lineage(provenance: ProvenanceStore) -> None:
    """The lineage `RecordingSurface` writes for the plan's frame: two
    retrievals under a step that declared one StatVar."""
    conversation = f"{PRINCIPAL}/{CONVERSATION}"
    retrievals = [
        ({"spec_id": "spec_" + str(n) * 32, "content_version": "cv_" + str(n) * 32}, source)
        for n, source in ((2, "src:b"), (3, "src:c"))
    ]
    for ref, source in retrievals:
        provenance.put(conversation=conversation, manifest=_lineage_manifest(source, ref), **ref)
    assert provenance.alias(
        conversation=conversation,
        **_PLAN_REF,
        sources=[(ref["spec_id"], ref["content_version"]) for ref, _ in retrievals],
        stat_var_count=1,
    )


class _LineageWritingSurface(ScriptedSurface):
    """`ScriptedSurface` whose plan run writes its frame's lineage into
    `provenance` (`_plan_lineage`) as `RecordingSurface` does while the
    plan's steps run."""

    def __init__(self, provenance: ProvenanceStore) -> None:
        super().__init__()
        self._provenance = provenance

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        result = await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        if op == "aggregate":
            _plan_lineage(self._provenance)
        return result


def _drawing_app(
    *script: types.Part, provenance: ProvenanceStore, store: StudioStore | None = None
) -> FastAPI:
    store = store or StudioStore(shared_engine())
    return build_app(
        *script,
        resolver=canned_search(),
        executor=_FetchingMcpExecutor(
            McpExecutor(settings=Settings(), provenance=provenance, card_lineages=store),
            provenance,
        ),
        store=store,
        tool_surface=_LineageWritingSurface(provenance),
        provenance=provenance,
    )


# A turn that fetches SPEC_A, runs a plan, then asks the user a question.
_FETCH_PLAN_ASK = (
    search_call("aid to Kenya"),
    fetch_call(SPEC_A),
    *_plan("q with forks", *_ask("reading A", "reading B")),
)
# What the agent does once the user answers: one card on each frame.
_CHARTS_BOTH = (
    make_charts_call(
        chart(FRAME_A, type_="stat_card", title="Fetched"),
        chart(PLAN_FRAME, type_="stat_card", title="Planned"),
    ),
    plain_text_part("Charted."),
)


async def _fetch_plan_ask(client: httpx2.AsyncClient) -> dict[str, Any]:
    """Run `_FETCH_PLAN_ASK` to its question and return the question's frame."""
    created = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
    plan = frame_of(created, "plan.proposed")
    approved = await stream_frames(
        client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
    )
    return frame_of(approved, "elicitation.request")


def _answer(elicitation: dict[str, Any]) -> dict[str, Any]:
    (question,) = elicitation["questions"]
    return interrupt_body(
        elicitation["interrupt_id"],
        "answer",
        answers={"q1": _pick(question["options"][1]["id"])},
    )


def _drawn_cards(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Each created card's sources and indicator count, by the frame it was
    drawn from."""
    return {
        frame["provenance"]["inputs"][0]["spec_id"]: (
            [source["id"] for source in frame["provenance"]["sources"]],
            frame["fact_summary"]["attribution"]["indicator_count"],
        )
        for frame in frames
        if frame["event"] == "component.created"
    }


@pytest.mark.parametrize("restore", ["read", "fails"])
@pytest.mark.usefixtures("certified_card_timing")
async def test_frames_a_turn_named_before_a_pause_draw_on_another_instance(
    monkeypatch: pytest.MonkeyPatch, restore: str
) -> None:
    """A turn fetches a frame and runs a plan on one instance, then asks the
    user a question. The answer lands on a second instance whose provenance
    store is empty, and the agent charts both frames there. The turn's state
    still names both and holds one lineage row for each, written once across
    the turn's two pauses. Each card states the sources and indicator count a
    draw on the first instance states. When the second instance cannot read
    the rows, the turn goes on and both cards are withheld."""
    platform = _FrameNamingPlatform()
    serve_children(monkeypatch, lambda: platform)
    same = ProvenanceStore()
    alone = _drawing_app(*_FETCH_PLAN_ASK, *_CHARTS_BOTH, provenance=same)
    async with app_client(alone) as client:
        elicitation = await _fetch_plan_ask(client)
        expected = _drawn_cards(
            await stream_frames(client, "/api/studio/interrupt", _answer(elicitation))
        )
    assert expected == {SPEC_A: (["src:a"], 1), _PLAN_REF["spec_id"]: (["src:b", "src:c"], 1)}
    async with shared_engine().begin() as conn:
        await conn.execute(text("DELETE FROM conversations"))

    first_provenance = ProvenanceStore()
    first = _drawing_app(*_FETCH_PLAN_ASK, provenance=first_provenance)
    async with app_client(first) as client:
        elicitation = await _fetch_plan_ask(client)
    async with shared_engine().connect() as conn:
        state = (
            await conn.execute(text("SELECT state FROM turn_cursors WHERE status = 'paused'"))
        ).scalar_one()
        rows = (
            await conn.execute(
                text("SELECT spec_id, content_version FROM turn_frame_lineage ORDER BY spec_id")
            )
        ).all()
    assert {FRAME_A, PLAN_FRAME} <= set(state["orchestrator:frames"])
    assert sorted(rows) == sorted(
        [(ref["spec_id"], ref["content_version"]) for ref in (_PLAN_REF, REF_A)]
    )

    if restore == "fails":

        async def _fails(self: TurnStore, turn: int, keys: Any) -> list[Any]:
            raise OSError("connection reset")

        monkeypatch.setattr(TurnStore, "_frame_lineage", _fails)
    second = _drawing_app(*_CHARTS_BOTH, provenance=ProvenanceStore())
    async with app_client(second) as client:
        answered = await stream_frames(client, "/api/studio/interrupt", _answer(elicitation))

    assert frame_events(answered)[-1] == "done"
    assert _drawn_cards(answered) == (expected if restore == "read" else {})


async def test_component_ref_edit_recreate_replaces_the_block_in_place() -> None:
    recreated = {
        **COMPONENT,
        "component_id": "cmp_01test0002",
        "type": "line_chart",
        "payload": resolved_revision(
            "line_chart",
            component_id="cmp_01test0002",
            frame_ref=REF_A,
            title="Aid to Kenya over time",
        ),
    }
    third = {**COMPONENT, "component_id": "cmp_01test0003"}
    executor = ScriptedExecutor(
        [
            *card_results(),
            *card_results(third),
            described_view(),
            VIEW,
            {"outcome": "ok", "frame_refs": [], "component": recreated},
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel(
        {
            "text": "Rebuilt as a line chart.",
            "patch": None,
            "recreate": {
                "type": "line_chart",
                "title": "Aid to Kenya over time",
                "select": {"stat_var": "dcid:Aid"},
            },
        }
    )
    app = build_app(
        *card_parts(),
        *card_parts(),
        resolver=canned_search(2),
        executor=executor,
        edit_model=edit_model,
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        # A second card, pinned by the user, so the replacement has a
        # neighbour whose slot and pin it must leave alone.
        before = await _conversation_with_component(client)
        pinned = await client.post(
            "/api/studio/composition",
            json=mutation_body(before, [{"op": "pin", "component_id": "cmp_01test0003"}]),
            headers=AUTH,
        )
        assert pinned.status_code == 200
        frames = await stream_frames(client, "/api/studio/turn", edit_body("make it a line chart"))

    created = frame_of(frames, "component.created")
    assert (created["component_id"], created["replaces"]) == ("cmp_01test0002", "cmp_01test0001")
    manifest = frame_of(frames, "done")["composition"]
    assert [b["component_id"] for b in before["blocks"]] == ["cmp_01test0001", "cmp_01test0003"]
    # Replaced in its own slot; the pinned neighbour is untouched.
    assert [b["component_id"] for b in manifest["blocks"]] == ["cmp_01test0002", "cmp_01test0003"]
    assert manifest["blocks"][0]["type"] == "line_chart"
    assert manifest["blocks"][1]["pinned"] is True
    # the recreate intent was pinned to the stored frame_ref by the route,
    # carrying the model's full intent and no component_id, which makes it a create
    write_call = executor.calls[-1]
    assert write_call["tool"] == "write_component"
    assert write_call["args"] == {
        "intent": {
            "type": "line_chart",
            "title": "Aid to Kenya over time",
            "select": {"stat_var": "dcid:Aid"},
            "frame_ref": REF_A,
        }
    }


async def test_component_ref_edit_refusal_is_an_honest_message() -> None:
    executor = ScriptedExecutor(
        [
            *card_results(),
            described_view(),
            view_with("observationAbout", "country/KEN"),
            {
                "outcome": "refusal",
                "refusal": {
                    "code": "schema_invalid",
                    "retry_mode": "do_not_retry",
                    "fix": None,
                    "message": "'observationAbout' does not hold value(s) ['country/KEN']",
                },
            },
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel(
        {
            "text": "Narrowing to Kenya.",
            "patch": {"select": {"observationAbout": "country/KEN"}},
            "recreate": None,
        }
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=edit_model,
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("only Kenya"))

    assert "component.revised" not in frame_events(frames)
    assert frame_events(frames)[-1] == "done"
    # The platform's message names a dimension and a dcid for the model. The
    # closing message and the failed step give the sentence of its code.
    sentence = classed_sentence("schema_invalid", "do_not_retry")
    message = frame_of(frames, "message.complete")["text"]
    assert message == f"The edit was refused. {sentence}"
    assert "observationAbout" not in message
    (failed,) = [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]
    assert failed["detail"] == sentence
    assert is_user_sentence(sentence)
    assert executor.calls[-1]["tool"] == "write_component"  # the write was what refused


def _unreadable_refusal() -> dict[str, Any]:
    """What the executor answers a write whose stored card the harness cannot
    read (`harness.studio.clients.summaries.withheld_card`)."""
    return {
        "outcome": "refusal",
        "refusal": harness_refusal(
            code=HarnessCode.STORED_CARD_UNREADABLE,
            message="the platform stored card cmp_01test0001 but it fails the component contract",
        )
        | {"component_id": "cmp_01test0001"},
    }


@pytest.mark.parametrize("path", ["revise", "rebuild"])
async def test_an_edit_stored_as_a_card_the_harness_cannot_read_is_a_reported_failure(
    path: str,
) -> None:
    """The platform stored the card, so nothing refused the edit, and the harness
    cannot read what was stored. The turn ends on the failure sentence for
    `stored_card_unreadable` with no component frame and does not go fatal. A
    revise says the change was saved and the canvas shows the earlier version,
    so the next edit builds on it. A rebuild says the canvas is unchanged."""
    revise = path == "revise"
    edit_model = ScriptedEditModel(
        {
            "text": "Edited.",
            "patch": {"title": "Aid to Kenya, 2018-2024"} if revise else None,
            "recreate": None
            if revise
            else {"type": "line_chart", "title": "t", "select": {"stat_var": "dcid:Aid"}},
        }
    )
    executor = ScriptedExecutor(
        [
            *card_results(**({"write_token": WRITE_TOKEN} if revise else {})),
            described_view(),
            VIEW,
            _unreadable_refusal(),
        ],
        strict=True,
    )
    app = build_app(
        *card_parts(), resolver=canned_search(), executor=executor, edit_model=edit_model
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("change it"))

    events = frame_events(frames)
    assert events[-1] == "done"
    assert "error" not in events
    assert "component.revised" not in events
    assert "component.created" not in events
    sentence = classed_sentence("stored_card_unreadable", "do_not_retry")
    message = frame_of(frames, "message.complete")["text"]
    lead = (
        "Your change was saved, but the card cannot be shown with it, so the canvas still "
        "shows the earlier version. Your next edit builds on the saved change."
        if revise
        else "The card on the canvas is unchanged."
    )
    assert message == f"{lead} {sentence}"
    (failed,) = [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]
    assert failed["detail"] == sentence
    assert failed.get("produced") is None


@pytest.mark.parametrize(
    ("card", "revised"),
    [
        pytest.param(
            {**COMPONENT, "revision": 1, "type": "no_such_component_type"},
            False,
            id="no-op-is-not-judged-on-readability",
        ),
        pytest.param(
            {
                **{k: v for k, v in COMPONENT.items() if k != "provenance"},
                "revision": 2,
                "fact_summary": {**COMPONENT["fact_summary"], "revision": 2},
            },
            True,
            id="revise-needs-only-what-the-revised-frame-carries",
        ),
    ],
)
async def test_a_revise_is_judged_on_what_its_own_frame_needs(
    card: dict[str, Any], revised: bool
) -> None:
    """A no-op revise ends on the no-op sentence whatever the stored card
    holds, and a revised card streams `component.revised` when it carries the
    members that frame needs, though `component.created` would refuse it."""
    executor = ScriptedExecutor(
        [
            *card_results(write_token=WRITE_TOKEN),
            described_view(),
            VIEW,
            {"outcome": "ok", "frame_refs": [], "component": card},
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel(
        {"text": "Renamed.", "patch": {"title": "Aid to Kenya, 2018-2024"}, "recreate": None}
    )
    app = build_app(
        *card_parts(), resolver=canned_search(), executor=executor, edit_model=edit_model
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("rename it"))

    events = frame_events(frames)
    assert events[-1] == "done"
    assert ("component.revised" in events) is revised
    assert "component.created" not in events
    assert (frame_of(frames, "message.complete")["text"] == "Renamed.") is revised
    assert not [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]


async def test_a_no_op_revise_over_a_readable_head_above_the_canvas_catches_the_canvas_up() -> None:
    """A revise timed out after the platform stored it, so the canvas shows revision 1
    while the head is 2. The same edit again is a no-op write that returns the readable
    head at revision 2: it is applied as a revise, with `component.revised` for that
    revision, the canvas catching up, and the usual success text."""
    head = {
        **COMPONENT,
        "revision": 2,
        "fact_summary": {**COMPONENT["fact_summary"], "revision": 2},
        "payload": resolved_revision(
            "stat_card",
            component_id="cmp_01test0001",
            revision=2,
            frame_ref=REF_A,
            title="Aid to Kenya, stored by the timed-out edit",
        ),
    }
    executor = ScriptedExecutor(
        [
            *card_results(write_token=WRITE_TOKEN),
            described_view(2),
            VIEW,
            {"outcome": "ok", "frame_refs": [], "component": head},
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel(
        {"text": "Renamed.", "patch": {"note": "same again"}, "recreate": None}
    )
    app = build_app(
        *card_parts(), resolver=canned_search(), executor=executor, edit_model=edit_model
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("rename it"))

    assert frame_of(frames, "component.revised")["revision"] == 2
    assert frame_of(frames, "message.complete")["text"] == "Renamed."
    assert not [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]
    block = frame_of(frames, "done")["composition"]["blocks"][0]
    assert block["revision"] == 2
    assert block["title"] == "Aid to Kenya, stored by the timed-out edit"
    assert (
        frame_of(frames, "composition.updated")["manifest"]["blocks"][0]["title"] == block["title"]
    )
    entry = app.state.studio.store.current(PRINCIPAL, CONVERSATION).components["cmp_01test0001"]
    assert entry["title"] == block["title"]


_REBUILT = {
    **COMPONENT,
    "component_id": "cmp_01test0002",
    "type": "line_chart",
    "payload": resolved_revision(
        "line_chart", component_id="cmp_01test0002", frame_ref=REF_A, title="Aid over time"
    ),
}


@pytest.mark.parametrize(
    ("draft", "written", "block"),
    [
        (
            {"text": "Renamed the card.", "patch": {"title": "Aid to Kenya"}, "recreate": None},
            {
                **COMPONENT,
                "revision": 2,
                "fact_summary": {**COMPONENT["fact_summary"], "revision": 2},
            },
            ("cmp_01test0001", 2),
        ),
        (
            {
                "text": "Rebuilt as a line chart.",
                "patch": None,
                "recreate": {
                    "type": "line_chart",
                    "title": "Aid over time",
                    "select": {"stat_var": "dcid:Aid"},
                },
            },
            _REBUILT,
            ("cmp_01test0002", 1),
        ),
    ],
    ids=["revise", "recreate"],
)
async def test_an_edit_whose_card_write_lost_its_acknowledgement_reports_one_canvas_change(
    monkeypatch: pytest.MonkeyPatch,
    draft: dict[str, Any],
    written: dict[str, Any],
    block: tuple[str, int],
) -> None:
    """The card's write commits and its acknowledgement is lost. The retry
    applies the change no second time: the canvas holds the one card at one
    manifest revision past the last, the turn has one line for it, and the
    stream still sends the `composition.updated` the commit made."""
    monkeypatch.setattr(turn_lines, "_RETRY_FIRST_DELAY_S", 0)
    executor = ScriptedExecutor(
        [
            *card_results(write_token=WRITE_TOKEN),
            described_view(),
            VIEW,
            {"outcome": "ok", "frame_refs": [], "component": written},
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel(draft)
    app = build_app(
        *card_parts(), resolver=canned_search(), executor=executor, edit_model=edit_model
    )
    store = app.state.studio.store
    async with app_client(app) as client:
        landed = await _conversation_with_component(client)
        real_transaction, real_write = store._transaction, store._write_composition
        faults: list[int] = []
        armed: list[int] = []

        async def arming_write(*args: Any, **kwargs: Any) -> None:
            armed.append(1)
            await real_write(*args, **kwargs)

        @asynccontextmanager
        async def losing_the_ack() -> Any:
            async with real_transaction() as conn:
                yield conn
            if armed and not faults:
                faults.append(1)
                reset = ConnectionResetError("connection reset")
                raise OperationalError("COMMIT", {}, reset) from reset

        monkeypatch.setattr(store, "_write_composition", arming_write)
        monkeypatch.setattr(store, "_transaction", losing_the_ack)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("change it"))

    assert faults == [1]
    (updated,) = [f for f in frames if f["event"] == "composition.updated"]
    reloaded = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert reloaded.composition.revision == landed["revision"] + 1
    assert updated["manifest"]["revision"] == reloaded.composition.revision
    assert [(b.component_id, b.revision) for b in reloaded.composition.blocks] == [block]
    assert [line["component_id"] for line in reloaded.turns[-1]["cards"]] == [block[0]]


async def test_an_edit_whose_canvas_write_failed_lands_when_repeated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A revise lands on the platform (revision 1 to 2) and the card's write
    fails, so the card's digest entry and its block stay at revision 1 and the
    turn ends in an error. The same edit again is a no-op write over the head
    at revision 2, which the conversation is behind, so it applies as a revise
    and the canvas reaches revision 2."""
    head = copy.deepcopy(COMPONENT)
    head["revision"] = 2
    head["fact_summary"]["revision"] = 2
    head["payload"] = resolved_revision(
        "stat_card", component_id="cmp_01test0001", revision=2, frame_ref=REF_A, title="Renamed"
    )
    written = {"outcome": "ok", "frame_refs": [], "component": head}
    executor = ScriptedExecutor(
        [
            *card_results(write_token=WRITE_TOKEN),
            described_view(),
            VIEW,
            written,
            described_view(2),
            VIEW,
            written,
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel(
        {"text": "Renamed.", "patch": {"title": "Renamed"}, "recreate": None}
    )
    app = build_app(
        *card_parts(), resolver=canned_search(), executor=executor, edit_model=edit_model
    )
    store = app.state.studio.store
    async with app_client(app) as client:
        await _conversation_with_component(client)
        real_write = store._write_composition
        failures = 0

        async def fail_once(*args: Any, **kwargs: Any) -> None:
            nonlocal failures
            if not failures:
                failures += 1
                raise RuntimeError("the canvas write failed")
            await real_write(*args, **kwargs)

        monkeypatch.setattr(store, "_write_composition", fail_once)
        failed = await stream_frames(client, "/api/studio/turn", edit_body("rename it"))
        stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
        repeated = await stream_frames(client, "/api/studio/turn", edit_body("rename it"))

    assert frame_events(failed)[-1] == "error"
    assert stored.components["cmp_01test0001"]["revision"] == 1
    assert stored.composition.blocks[0].revision == 1
    assert frame_of(repeated, "message.complete")["text"] == "Renamed."
    reloaded = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert reloaded.composition.blocks[0].revision == 2
    assert reloaded.components["cmp_01test0001"]["revision"] == 2


@pytest.mark.parametrize(
    ("recorded", "shown", "behind"),
    [
        (1, 1, True),
        (2, 1, True),
        (1, None, True),
        (2, 2, False),
        (2, None, False),
    ],
    ids=[
        "both-behind",
        "block-behind",
        "held-card-behind",
        "caught-up",
        "held-card-caught-up",
    ],
)
def test_the_conversation_is_behind_a_head_its_entry_or_block_is_below(
    recorded: int, shown: int | None, behind: bool
) -> None:
    conversation = ConversationState(conversation_id=CONVERSATION)
    conversation.components["cmp_01test0001"] = {"type": "stat_card", "revision": recorded}
    if shown is not None:
        block = CompositionBlock(
            component_id="cmp_01test0001",
            revision=shown,
            type=ComponentType.STAT_CARD,
            title="Aid",
        )
        conversation.composition = studio_state_module.next_manifest(
            None, [block], actor=CompositionActor.MODEL
        )

    assert _canvas_is_behind(conversation, "cmp_01test0001", {"revision": 2}) is behind


async def test_a_repeat_of_a_rebuild_stored_unreadable_writes_again() -> None:
    """The first rebuild stored a card the harness could not read. The same
    rebuild again is written again, since nothing records the first: each
    repeat leaves one more orphan, which the platform's refusal log names."""
    recreate = {"type": "line_chart", "title": "t", "select": {"stat_var": "dcid:Aid"}}
    executor = ScriptedExecutor(
        [
            *card_results(),
            described_view(),
            VIEW,
            _unreadable_refusal(),
            described_view(),
            VIEW,
            _unreadable_refusal(),
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel({"text": "Rebuilt.", "patch": None, "recreate": recreate})
    app = build_app(
        *card_parts(), resolver=canned_search(), executor=executor, edit_model=edit_model
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        await stream_frames(client, "/api/studio/turn", edit_body("make it a line"))
        frames = await stream_frames(client, "/api/studio/turn", edit_body("make it a line"))

    sentence = classed_sentence("stored_card_unreadable", "do_not_retry")
    assert frame_of(frames, "message.complete")["text"] == (
        f"The card on the canvas is unchanged. {sentence}"
    )
    rebuilds = [
        call
        for call in executor.calls
        if call["tool"] == "write_component" and call["args"]["intent"]["type"] == "line_chart"
    ]
    assert len(rebuilds) == 2


async def test_a_revise_that_needs_another_frame_is_written_as_a_new_card_in_its_slot() -> None:
    """The executor refuses a revise whose select counts other series than the
    card's rolling frame did. The edit is then written as a create of the stored
    intent with the patch merged in, which the executor moves to the right frame."""
    patch = {"select": {"stat_var": "dcid:Aid", "donor": "country/FRA"}}
    recreated = {**COMPONENT, "component_id": "cmp_01test0002"}
    executor = ScriptedExecutor(
        [
            *card_results(write_token=WRITE_TOKEN),
            described_view(),
            view_with("donor", "country/FRA"),
            {
                "outcome": "refusal",
                "refusal": {
                    "code": "rolling_select_needs_new_frame",
                    "origin": "harness",
                    "retry_mode": "do_not_retry",
                    "message": "The card cannot be changed in place.",
                },
            },
            {"outcome": "ok", "frame_refs": [], "component": recreated},
        ],
        strict=True,
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=ScriptedEditModel({"text": "Now France.", "patch": patch, "recreate": None}),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("only France"))

    revise, create = executor.calls[-2:]
    assert revise["args"] == {
        "intent": patch,
        "component_id": "cmp_01test0001",
        "write_token": WRITE_TOKEN,
        CARD_FRAME_KEY: STORED_INTENT["frame_ref"],
    }
    assert create == {
        "tool": "write_component",
        "args": {"intent": {**STORED_INTENT, **patch}},
    }
    assert frame_of(frames, "component.created")["component_id"] == "cmp_01test0002"
    assert frame_of(frames, "message.complete")["text"] == "Now France."
    manifest = frame_of(frames, "done")["composition"]
    assert [block["component_id"] for block in manifest["blocks"]] == ["cmp_01test0002"]


@pytest.mark.parametrize(
    "period",
    [
        pytest.param(
            {
                "window": {
                    "start": {"anchor": "latest", "offset": -2},
                    "end": {"anchor": "latest", "offset": 0},
                }
            },
            id="relative-window",
        ),
        pytest.param({"window": {"start": "2015", "end": "2020"}}, id="fixed-window"),
        pytest.param(
            {
                "change": {
                    "basis": [
                        {"anchor": "latest", "offset": -1},
                        {"anchor": "latest", "offset": 0},
                    ]
                }
            },
            id="relative-change",
        ),
    ],
)
async def test_an_edit_writes_the_period_as_the_model_drafted_it(period: dict[str, Any]) -> None:
    """A person may ask for a period counted from the latest data or for named
    years; the route sends either form to the write untouched."""
    recreate = {
        "type": "stat_card",
        "title": "Aid to Kenya",
        "select": STORED_INTENT["select"],
        **period,
    }
    executor = ScriptedExecutor(
        [
            *card_results(),
            described_view(),
            VIEW,
            {"outcome": "ok", "frame_refs": [], "component": COMPONENT},
        ],
        strict=True,
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=ScriptedEditModel({"text": "Done.", "patch": None, "recreate": recreate}),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        await stream_frames(client, "/api/studio/turn", edit_body("change the period"))

    assert executor.calls[-1] == {
        "tool": "write_component",
        "args": {"intent": {**recreate, "frame_ref": REF_A}},
    }


_ORDERED_BAR = {
    "type": "bar_chart",
    "title": "Aid to Kenya",
    "select": {"stat_var": "dcid:Aid"},
    "frame_ref": REF_A,
    "order": {"by": "value", "direction": "descending"},
}
_ORDERED_LINE = {
    **_ORDERED_BAR,
    "type": "line_chart",
    "order": {"by": "value", "direction": "descending", "period": "2023"},
}
_LARGEST_FIRST = {"by": "value", "direction": "descending"}
_OTHER_SELECT = {"stat_var": "dcid:Loans"}


@pytest.mark.parametrize(
    ("stored", "recreate", "written_order"),
    [
        # The model copied the stored order onto a type that takes none.
        (_ORDERED_BAR, {"type": "stat_card", "order": _LARGEST_FIRST}, None),
        # The model left the order out, so the rebuilt table is unordered.
        (_ORDERED_BAR, {"type": "table"}, None),
        # A bar chart takes no period.
        (_ORDERED_LINE, {"type": "bar_chart", "order": _ORDERED_LINE["order"]}, _LARGEST_FIRST),
        # The same series rank at the stored period.
        (_ORDERED_LINE, {"type": "table", "order": _ORDERED_LINE["order"]}, _ORDERED_LINE["order"]),
        # Other series may hold no value at the stored period.
        (
            _ORDERED_LINE,
            {"type": "line_chart", "select": _OTHER_SELECT, "order": _ORDERED_LINE["order"]},
            _LARGEST_FIRST,
        ),
        # A period the model names afresh stands.
        (
            _ORDERED_LINE,
            {
                "type": "line_chart",
                "select": _OTHER_SELECT,
                "order": {**_LARGEST_FIRST, "period": "2021"},
            },
            {**_LARGEST_FIRST, "period": "2021"},
        ),
    ],
)
async def test_an_edit_recreate_writes_the_drafted_order_where_the_type_takes_it(
    stored: dict[str, Any], recreate: dict[str, Any], written_order: dict[str, str] | None
) -> None:
    """A recreate writes the order the model drafted, made legal for its type:
    none on a stat card, no period on a bar chart, and the stored card's period
    only over its series and window."""
    recreate = {"title": "Aid to Kenya", "select": stored["select"], **recreate}
    executor = ScriptedExecutor(
        [
            *card_results(),
            described_view(stored_intent=stored),
            VIEW,
            {"outcome": "ok", "frame_refs": [], "component": COMPONENT},
        ],
        strict=True,
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=ScriptedEditModel({"text": "Done.", "patch": None, "recreate": recreate}),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        await stream_frames(client, "/api/studio/turn", edit_body("rebuild it"))

    write = executor.calls[-1]
    assert write["tool"] == "write_component"
    assert write["args"]["intent"].get("order") == written_order


@pytest.mark.parametrize(
    ("patch", "written_order"),
    [
        # Other members take the order a create of them takes, none on a line chart,
        # since the stored order ranked the old members at its period.
        ({"select": _OTHER_SELECT}, None),
        ({"order": None}, None),
        (
            {"order": {"by": "value", "direction": "ascending"}},
            {"by": "value", "direction": "ascending"},
        ),
    ],
)
async def test_an_edit_patch_writes_the_order_it_names(
    patch: dict[str, Any], written_order: dict[str, str] | None
) -> None:
    """A patch sets or clears the order, and one that changes the select and
    leaves the order alone drops the stored order's period."""
    _, executor = await _edit_without_a_write_token(patch, stored_intent=_ORDERED_LINE)

    write = executor.calls[-1]
    assert write["tool"] == "write_component"
    assert write["args"]["intent"].get("order") == written_order


# --- an edit decided over its frame's rows -------------------------------------------

_DONORS = [f"country/C{n:02d}" for n in range(12)]
_DONOR_KIND = "financingProvider_party_kind"


@pytest.fixture
async def held_rows() -> AsyncIterator[Callable[..., Any]]:
    """Holds a frame of each donor's `dcid:Aid` by period under REF_A, as `get_data`
    holds a fetched frame, in the store an edit reads its card's rows from; with each
    donor's kind unless `kinds` is False."""
    store = InMemoryMaterialisationStore()

    async def hold(values: Mapping[str, Mapping[str, float]], *, kinds: bool = True) -> None:
        frame = Frame.build(
            role_keys=["financingProvider", *([_DONOR_KIND] if kinds else [])],
            rows=[
                {
                    "stat_var": "dcid:Aid",
                    "financingProvider": donor,
                    **({_DONOR_KIND: "party"} if kinds else {}),
                    "time_period": period,
                    "value": value,
                    "unit": "USDollar",
                }
                for donor, by_period in values.items()
                for period, value in by_period.items()
            ],
        )
        trace = MaterialisationTrace(
            upstream_trace={"graph_revision": "rev_test", "facets": []}, **REF_A
        )
        await hold_root(store, FrameRef(**REF_A), frame=frame, trace=trace)

    set_store(store)
    try:
        yield hold
    finally:
        set_store(None)


def _donor_values(
    donors: Sequence[str] = _DONORS, periods: Sequence[str] = ("2018", "2020", "2023")
) -> dict[str, dict[str, float]]:
    """Each donor's value at each period: its place in `donors` plus one, so the last
    donors are the largest, and growing by a tenth each period."""
    return {
        donor: {period: (n + 1) * (1 + 0.1 * p) for p, period in enumerate(periods)}
        for n, donor in enumerate(donors)
    }


def _donor_view(donors: Sequence[str] = _DONORS, *, kinds: bool = True) -> dict[str, Any]:
    """`describe_frame`'s answer for the frame `_donor_values` holds."""
    dimensions = [
        {"name": "stat_var", "values": ["dcid:Aid"], "total_count": 1},
        {"name": "financingProvider", "values": list(donors), "total_count": len(donors)},
    ]
    if kinds:
        dimensions.append({"name": _DONOR_KIND, "values": ["party"], "total_count": 1})
    view = {"dimensions": dimensions, "coverage": ["2018", "2023"], "series_count": len(donors)}
    return {"outcome": "ok", "frame_refs": [], "view": view}


_REVISED = {
    **COMPONENT,
    "revision": 2,
    "fact_summary": {**COMPONENT["fact_summary"], "revision": 2},
}


async def _edited(
    stored: dict[str, Any],
    draft: dict[str, Any],
    *,
    view: dict[str, Any] | None = None,
    writes: Sequence[dict[str, Any]] = (),
    hold: Callable[..., Any] | None = None,
    values: Mapping[str, Mapping[str, float]] | None = None,
    card: Sequence[dict[str, Any]] | None = None,
    kinds: bool = True,
    fact_summary: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], ScriptedExecutor]:
    """A card drawn by one turn, then edited by `draft` from `stored`, its frame
    described by `view` (none when `view` is None) and its rows `values` held once the
    card is drawn, its read summarised by `fact_summary` when given. `writes` answer the
    edit's writes in order; any further call fails."""
    executor = ScriptedExecutor(
        [
            *(card if card is not None else card_results(write_token=WRITE_TOKEN)),
            described_view(stored_intent=stored, fact_summary=fact_summary),
            *([] if view is None else [view]),
            *writes,
        ],
        strict=True,
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=ScriptedEditModel(draft),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        if hold is not None and values is not None:
            await hold(values, kinds=kinds)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("edit it"))
    return frames, executor


def _edit_writes(executor: ScriptedExecutor) -> list[dict[str, Any]]:
    """The `write_component` calls the edit made, after the card turn's three calls."""
    return [call["args"] for call in executor.calls[3:] if call["tool"] == "write_component"]


_STORED_LINE_OF_THREE = {
    "type": "line_chart",
    "title": "Aid by donor",
    "select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[:3]},
    "frame_ref": REF_A,
}


_SERIES = {"limit": "MAX_SERIES", "count": 40, "cap": 12}
_ROWS = {"limit": "MAX_TABLE_ROWS", "count": 900, "cap": 500}
_POINTS = {"limit": "MAX_POINTS_PER_SERIES", "count": 90, "cap": 60}


_CAP_8 = {"dimension": "d", "cap": 8}


@pytest.mark.parametrize(
    ("type_", "code", "rule", "fix", "named"),
    [
        ("line_chart", "show_over_cap", "listed_over_cap", {**_CAP_8, "listed": 10}, {"8", "10"}),
        ("stat_card", "show_over_cap", "listed_over_cap", {"cap": 1, "listed": 2}, {"2"}),
        ("line_chart", "show_over_cap", "moving_over_cap", _CAP_8, {"8"}),
        ("line_chart", "show_over_cap", "uncut_over_cap", _CAP_8, {"8"}),
        ("line_chart", "show_over_cap", "compare_unbindable", _CAP_8, {"8"}),
        ("line_chart", "chart_over_limit", "over_limit", _SERIES, {"40", "12"}),
        ("table", "chart_over_limit", "over_limit", _ROWS, {"900", "500"}),
        # The count can be a lower bound (`harness.cards.charts.intent._points_refusal`),
        # so it is not stated.
        ("line_chart", "chart_over_limit", "points_over_limit", _POINTS, {"60"}),
        ("line_chart", "select_invalid", "matches_no_row", {"dimensions": ["d"]}, set()),
        ("line_chart", "select_invalid", "select_shape", {"dimensions": ["d"]}, set()),
        ("line_chart", "select_invalid", "select_shape", {}, set()),
        ("stat_card", "select_invalid", "select_shape", {}, set()),
        ("stat_card", "select_invalid", "headline_unshown", {"dimension": "d"}, set()),
        ("line_chart", "select_invalid", "no_covering_select", {}, set()),
    ],
)
def test_an_edit_refused_as_a_create_is_tells_the_user_what_to_change(
    type_: str, code: str, rule: str, fix: dict[str, Any], named: set[str]
) -> None:
    """Each rule a create refuses by, which refuses an edit too, reads a sentence of its
    own saying what to change, naming the counts it was refused over, in place of its
    code's class sentence, which names no change to make. A cap of one reads "one"."""
    refused = ChartRefusal(refusal={"code": code, "message": "m", "fix": fix}, rule=rule)

    sentence = decide._refusal_sentence(refused, type_=type_)

    assert sentence is not None
    assert sentence != classed_sentence(code, "correct_and_retry")
    assert set(re.findall(r"\d+", sentence)) == named


# Rules `decide` refuses by that read no sentence of an edit's own: a fault the platform
# answers, a read the turn had no time for, a ranking unread, and rows unread (written as
# drafted).
_RULES_WITHOUT_A_SENTENCE = {
    "placement_fault",
    "placement_transient",
    "turn_time_spent",
    "rows_unread",
    "ranking_unread",
    "reads_exhausted",
}


@pytest.mark.parametrize("rule", get_args(RefusalRule.__value__))
def test_every_rule_an_edit_is_refused_by_reads_a_sentence_or_is_listed_without_one(
    rule: str,
) -> None:
    """A rule added to `RefusalRule` fails here until `_refusal_sentence` words it or
    this test lists it as one an edit reads no sentence of."""
    fix = {"argument": "window", "span": "a", "types": ["table"], "dimensions": ["d"]}
    refused = ChartRefusal(refusal={"code": "c", "message": "m", "fix": fix}, rule=rule)

    sentence = decide._refusal_sentence(refused, type_="stat_card")

    assert (sentence is None) == (rule in _RULES_WITHOUT_A_SENTENCE)


@pytest.mark.parametrize("dropped", get_args(ChangeDropped.__value__))
def test_every_dropped_change_an_edit_can_receive_is_worded(dropped: str) -> None:
    """A value added to `ChangeDropped` fails here until Studio's edit words it."""
    assert decide._CHANGE_DROPPED[dropped]


async def test_an_edit_patch_listing_more_members_than_the_chart_draws_is_refused(
    held_rows: Any,
) -> None:
    """A line chart draws at most 8 series. A patch listing 10 donors is refused before
    any write, as a create naming them is, with a sentence naming how many the card
    shows and how many the edit names, so the user knows what to ask for."""
    patch = {"select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[:10]}}

    frames, executor = await _edited(
        _STORED_LINE_OF_THREE,
        {"text": "Done.", "patch": patch, "recreate": None},
        view=_donor_view(),
        hold=held_rows,
        values=_donor_values(),
    )

    assert _edit_writes(executor) == []
    failed = next(
        frame
        for frame in frames
        if frame["event"] == "activity.step" and frame.get("status") == "failed"
    )
    assert failed["detail"] != classed_sentence("show_over_cap", "correct_and_retry")
    assert re.findall(r"\d+", failed["detail"]) == ["8", "10", "8"]
    assert (
        frame_of(frames, "message.complete")["text"] == f"The edit was refused. {failed['detail']}"
    )


@pytest.mark.parametrize(
    ("plan", "ordered", "stored_order", "falls", "ranking", "members"),
    [
        pytest.param(None, None, None, 0, "largest", _DONORS[4:], id="largest"),
        pytest.param(None, "ascending", None, 0, "smallest", _DONORS[:8], id="smallest"),
        pytest.param(None, "descending", None, 2, "highest", _DONORS[4:], id="rises-asked"),
        pytest.param(
            "ascending", None, "descending", 2, "lowest", _DONORS[:8], id="plan-ranks-falls-first"
        ),
        pytest.param(
            "ascending", "descending", None, 2, "highest", _DONORS[4:], id="asked-over-the-plan"
        ),
        pytest.param(
            None,
            None,
            "descending",
            2,
            "largest, positive or negative,",
            [*_DONORS[:2], *_DONORS[6:]],
            id="stored-order-chooses-nothing",
        ),
    ],
)
async def test_an_edit_cut_to_some_members_says_so_and_offers_no_years_or_places(
    held_rows: Any,
    monkeypatch: pytest.MonkeyPatch,
    plan: Any,
    ordered: str | None,
    stored_order: str | None,
    falls: int,
    ranking: str,
    members: list[str],
) -> None:
    """A patch leaving the donors unbound on a line chart of 12 is cut to 8 of them, by
    the order the patch names, else that of the frame's plan, as a create is. The title and the reply state the cut, the
    reply after the model's own sentence, and the revised card offers no other years or
    places."""

    async def followed(_: Any) -> PlanRanking | None:
        return plan and PlanRanking(column="provider", direction=plan, ranked_column="provider")

    monkeypatch.setattr(frame_rows, "plan_ranking", followed)
    patch: dict[str, Any] = {"select": {"stat_var": "dcid:Aid"}}
    if ordered is not None:
        patch["order"] = {"by": "value", "direction": ordered}
    stored = dict(_STORED_LINE_OF_THREE)
    if stored_order is not None:
        stored["order"] = {"by": "value", "direction": stored_order}
    values = _donor_values()
    for donor in _DONORS[:falls]:
        values[donor] = dict.fromkeys(values[donor], -50.0)

    frames, executor = await _edited(
        stored,
        {"text": "Done.", "patch": patch, "recreate": None},
        view=_donor_view(),
        writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
        hold=held_rows,
        values=values,
    )

    (write,) = _edit_writes(executor)
    assert sorted(write["intent"]["select"]["financingProvider"]) == members
    assert write["intent"]["title"] == f"Aid by donor (8 {ranking} of 12 in 2023)"
    assert frame_of(frames, "message.complete")["text"] == (
        f"Done. The chart shows the 8 {ranking} of 12 with a value in 2023."
    )
    assert frame_of(frames, "component.revised").get("card_changes") is None


class _EditsInTurn:
    """An Edit Card model that answers each edit with the next of `patches`."""

    def __init__(self, *patches: dict[str, Any]) -> None:
        self._patches = list(patches)

    async def __call__(self, **_: Any) -> dict[str, Any]:
        return {"text": "Done.", "patch": self._patches.pop(0), "recreate": None}


async def _edited_in_turn(
    held_rows: Any,
    patches: Sequence[dict[str, Any]],
    *,
    falls: int,
    stored: dict[str, Any] = _STORED_LINE_OF_THREE,
) -> list[dict[str, Any]]:
    """Each revision of the `stored` card that `patches` make, edits of one conversation
    over 12 donors, the first `falls` of them negative: the platform merges each write
    into the stored intent, making no revision of a write that changes nothing, and
    answers the next edit's read with it."""
    revisions: list[dict[str, Any]] = [stored]

    async def platform(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        if tool == "describe_component":
            return described_view(len(revisions), stored_intent=revisions[-1])
        if tool == "describe_frame":
            return _donor_view()
        assert tool == "write_component", tool
        if (merged := decide.merge_patch(revisions[-1], args["intent"])) != revisions[-1]:
            revisions.append(merged)
        revision = len(revisions)
        summary = {**COMPONENT["fact_summary"], "revision": revision}
        component = {**COMPONENT, "revision": revision, "fact_summary": summary}
        return {"outcome": "ok", "frame_refs": [], "component": component}

    values = _donor_values()
    for donor in _DONORS[:falls]:
        values[donor] = dict.fromkeys(values[donor], -50.0)
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=ScriptedExecutor(card_results(write_token=WRITE_TOKEN), strict=True),
        edit_model=_EditsInTurn(*patches),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        await held_rows(values, kinds=True)
        app.state.studio.recorder._executor = platform
        for _ in patches:
            await stream_frames(client, "/api/studio/turn", edit_body("edit it"))
    return revisions[1:]


_EVERY_DONOR = {"select": {"stat_var": "dcid:Aid"}}
_FALLING = {"by": "value", "direction": "descending"}


@pytest.mark.parametrize(
    ("stored", "first"),
    [
        pytest.param({}, {}, id="on-the-listed-members"),
        pytest.param({}, _EVERY_DONOR, id="on-a-cut"),
        pytest.param({"order": _FALLING}, {}, id="on-a-card-dfo-ordered-so"),
    ],
)
async def test_a_descending_order_the_user_chose_decides_the_members_of_a_later_cut(
    held_rows: Any, stored: dict[str, Any], first: dict[str, Any]
) -> None:
    """The user orders the card from the highest down, picks three donors, then asks for
    every donor. The cut lists the highest, as the user ordered, and leaves the deep
    falls out, though the card was already drawn in that order and the first edit changed
    nothing."""
    picked = {"select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[2:5]}}
    ordered = {**first, "order": _FALLING}

    *_, last = await _edited_in_turn(
        held_rows,
        [ordered, picked, _EVERY_DONOR],
        falls=2,
        stored={**_STORED_LINE_OF_THREE, **stored},
    )

    assert sorted(last["select"]["financingProvider"]) == _DONORS[4:]
    assert last["title"] == "Aid by donor (8 highest of 12 in 2023)"


async def test_a_cut_card_given_hand_picked_members_loses_the_words_of_its_cut(
    held_rows: Any,
) -> None:
    """The title states a cut while the card draws one: the words go when the user picks
    the members, and a later cut states its own once, though the user renamed the card
    around the words of the first."""
    picked = {"select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[2:5]}}
    renamed = {"title": "Donors (8 largest of 12 in 2023)"}
    rising = {**_EVERY_DONOR, "order": {"by": "value", "direction": "ascending"}}

    cards = await _edited_in_turn(held_rows, [_EVERY_DONOR, renamed, rising, picked], falls=0)

    assert [card["title"] for card in cards] == [
        "Aid by donor (8 largest of 12 in 2023)",
        "Donors (8 largest of 12 in 2023)",
        "Donors (8 smallest of 12 in 2023)",
        "Donors",
    ]


async def test_an_edit_cut_to_the_members_the_card_holds_says_so_though_nothing_changed(
    held_rows: Any,
) -> None:
    """A line chart already cut to its 8 largest donors, asked again for every donor, is
    cut to the same 8. Nothing changes, and the reply still says why the card shows 8
    of 12."""
    patch = {"select": {"stat_var": "dcid:Aid"}}
    draft = {"text": "Done.", "patch": patch, "recreate": None}
    revised = {"outcome": "ok", "frame_refs": [], "component": _REVISED}
    _, cut = await _edited(
        _STORED_LINE_OF_THREE,
        draft,
        view=_donor_view(),
        writes=[revised],
        hold=held_rows,
        values=_donor_values(),
    )
    (first,) = _edit_writes(cut)
    stored = {
        **decide.merge_patch(_STORED_LINE_OF_THREE, first["intent"]),
        "frame_ref": REF_A,
    }
    unchanged = {"outcome": "ok", "frame_refs": [], "component": COMPONENT}

    frames, executor = await _edited(
        stored,
        draft,
        view=_donor_view(),
        writes=[unchanged],
        hold=held_rows,
        values=_donor_values(),
    )

    assert len(_edit_writes(executor)) == 1
    assert frame_of(frames, "message.complete")["text"] == (
        "The card already looks like that; nothing changed. The chart shows the 8 largest "
        "of 12 with a value in 2023."
    )


@pytest.mark.parametrize(
    ("patch", "mark"),
    [
        pytest.param({"select": {"stat_var": "dcid:Aid"}}, True, id="cut"),
        pytest.param(
            {"select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[3:5]}},
            False,
            id="hand-picked-other-members",
        ),
        pytest.param({"select": _STORED_LINE_OF_THREE["select"]}, None, id="same-members"),
    ],
)
async def test_an_edit_marks_its_card_cut_only_when_it_cut_it(
    held_rows: Any, monkeypatch: pytest.MonkeyPatch, patch: dict[str, Any], mark: bool | None
) -> None:
    """A card cut to its largest members offers no other years or places. An edit
    `decide` cut marks its card cut; one drawing members the user picked, other than the
    stored ones, marks it uncut, so a card an earlier edit cut offers years and places
    again; one keeping the stored members keeps the card's own mark."""
    marks: list[bool | None] = []
    revised = decide.revised_card

    def spy(*args: Any, cut: bool | None = None, **kwargs: Any) -> Any:
        marks.append(cut)
        return revised(*args, cut=cut, **kwargs)

    # The mark reaches the revised card's encoding (`harness.cards.units.card.encoded`).
    monkeypatch.setattr(swap, "revised_card", spy)

    await _edited(
        _STORED_LINE_OF_THREE,
        {"text": "Done.", "patch": patch, "recreate": None},
        view=_donor_view(),
        writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
        hold=held_rows,
        values=_donor_values(),
    )

    assert marks == [mark]


_STORED_HEADLINE = {
    "type": "stat_card",
    "title": "Aid from C00",
    "select": {"stat_var": "dcid:Aid", "financingProvider": "country/C00"},
    "frame_ref": REF_A,
    "window": {"start": "2020", "end": "2023"},
    "change": {"derivation": "percent_change", "basis": ["2020", "2023"]},
}
_WIDER = {"start": "2018", "end": "2023"}


@pytest.mark.parametrize(
    ("draft", "basis"),
    [
        pytest.param(
            {
                "recreate": {
                    **{k: v for k, v in _STORED_HEADLINE.items() if k != "frame_ref"},
                    "window": _WIDER,
                }
            },
            ["2018", "2023"],
            id="recreate-restating-the-stored-basis",
        ),
        pytest.param({"patch": {"window": _WIDER}}, ["2018", "2023"], id="patch-of-window"),
        pytest.param(
            {
                "recreate": {
                    **{k: v for k, v in _STORED_HEADLINE.items() if k != "frame_ref"},
                    "window": _WIDER,
                    "change": {"derivation": "percent_change", "basis": ["2018", "2020"]},
                }
            },
            ["2018", "2020"],
            id="fresh-basis-stands",
        ),
    ],
)
async def test_an_edit_moving_a_headlines_window_moves_the_change_it_kept(
    held_rows: Any, draft: dict[str, Any], basis: list[str]
) -> None:
    """A headline compares 2020 with 2023 over a 2020 to 2023 window. An edit moving
    the window to 2018 keeps the change, so the change it writes compares the new
    window's ends, whether the model restated the stored basis or left the change
    out. A basis the model names afresh stands."""
    frames, executor = await _edited(
        _STORED_HEADLINE,
        {"text": "Done.", "patch": None, "recreate": None, **draft},
        view=_donor_view(),
        writes=[
            {"outcome": "ok", "frame_refs": [], "component": _REVISED}
            if "patch" in draft
            else {
                "outcome": "ok",
                "frame_refs": [],
                "component": {**COMPONENT, "component_id": "cmp_01test0002"},
            }
        ],
        hold=held_rows,
        values=_donor_values(),
    )

    (write,) = _edit_writes(executor)
    assert write["intent"]["change"] == {"derivation": "percent_change", "basis": basis}
    assert frame_of(frames, "message.complete")["text"] == "Done."


async def test_an_edit_clearing_a_headlines_window_keeps_the_basis_of_its_change(
    held_rows: Any,
) -> None:
    """A cleared window states no new ends to compare, so the headline keeps the
    change it compared, 2020 with 2023, and is not turned into a change on the year
    before."""
    _, executor = await _edited(
        _STORED_HEADLINE,
        {"text": "Done.", "patch": {"window": None}, "recreate": None},
        view=_donor_view(),
        writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
        hold=held_rows,
        values=_donor_values(),
    )

    (write,) = _edit_writes(executor)
    assert write["intent"]["window"] is None
    assert write["intent"].get("change", _STORED_HEADLINE["change"]) == _STORED_HEADLINE["change"]


def _client_failed_to_connect() -> RuntimeError:
    """fastmcp's error for a connection refused under it
    (`harness.pipeline.surface.tool_surface.transient`)."""
    error = RuntimeError("Client failed to connect: connection refused")
    error.__cause__ = httpx2.ConnectError("connection refused")
    return error


_TITLE_PATCH = {"text": "Renamed.", "patch": {"title": "Aid, renamed"}, "recreate": None}
_TYPE_RECREATE = {
    "text": "Rebuilt.",
    "patch": None,
    "recreate": {"type": "line_chart", "title": "Aid", "select": {"stat_var": "dcid:Aid"}},
}


@pytest.mark.parametrize(
    ("stored", "view", "sentence"),
    [
        pytest.param(
            {k: v for k, v in STORED_INTENT.items() if k != "frame_ref"},
            None,
            None,
            id="no-frame-ref",
        ),
        pytest.param(
            STORED_INTENT,
            {
                "outcome": "refusal",
                "refusal": {
                    "code": "frame_unknown",
                    "origin": "harness",
                    "retry_mode": "do_not_retry",
                    "message": "no such frame",
                },
            },
            classed_sentence("frame_unknown", "do_not_retry"),
            id="describe-frame-refused",
        ),
        pytest.param(
            STORED_INTENT,
            httpx2.ConnectError("the description's call failed in transport"),
            classed_sentence("transient_unavailable", "retry_after_delay"),
            id="describe-frame-failed",
        ),
        pytest.param(
            STORED_INTENT,
            _client_failed_to_connect(),
            classed_sentence("transient_unavailable", "retry_after_delay"),
            id="describe-frame-failed-wrapped",
        ),
        pytest.param(
            STORED_INTENT,
            MCPError(code=INTERNAL_ERROR, message="describe_frame failed on the server"),
            classed_sentence("internal_error", "do_not_retry"),
            id="describe-frame-internal-error",
        ),
        pytest.param(STORED_INTENT, {"outcome": "ok", "frame_refs": []}, None, id="empty-view"),
    ],
)
@pytest.mark.parametrize("drafted", [_TITLE_PATCH, _TYPE_RECREATE], ids=["title", "rebuild"])
async def test_an_edit_whose_frame_cannot_be_described_applies_a_title_alone(
    caplog: pytest.LogCaptureFixture,
    stored: dict[str, Any],
    view: Any,
    sentence: str | None,
    drafted: dict[str, Any],
) -> None:
    """An edit decides what its card draws from its frame's view. With no view (no
    frame named, a refused description, one that failed in transport, which may pass
    when repeated, one the server failed for good, which reads its internal-error
    sentence, or an empty one) an edit drawing anything is refused, logged with its
    card, and nothing is written, while a new title, which draws nothing, applies."""
    title_only = drafted is _TITLE_PATCH
    with caplog.at_level(logging.WARNING, logger="harness.studio.edit.decide"):
        frames, executor = await _edited(
            stored,
            drafted,
            view=view,
            writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}]
            if title_only
            else [],
        )

    writes = _edit_writes(executor)
    closing = frame_of(frames, "message.complete")["text"]
    if title_only:
        assert [write["intent"] for write in writes] == [{"title": "Aid, renamed"}]
        assert closing == "Renamed."
    else:
        assert writes == []
        expected = sentence if sentence is not None else failure_detail({})
        assert closing == f"The edit was refused. {expected}"
        assert any(
            "has no view" in record.getMessage() and "cmp_01test0001" in record.getMessage()
            for record in caplog.records
        )


_SHARE_CHANGE = {"derivation": "percent_change", "basis": ["2018", "2020"]}


def _one_series(unit: str) -> dict[str, Any]:
    """`COMPONENT`'s fact summary, its one series in `unit`."""
    series = [{"id": "ken", "label": "Kenya", "coordinates": {"unit": unit}}]
    return {**COMPONENT["fact_summary"], "series": series}


@pytest.mark.parametrize(
    ("select", "summary", "change", "patched"),
    [
        pytest.param(
            {"unit": "Percent"},
            None,
            _SHARE_CHANGE,
            {"derivation": "difference", "basis": ["2018", "2020"]},
            id="share",
        ),
        pytest.param(
            {},
            _one_series("Percent"),
            _SHARE_CHANGE,
            {"derivation": "difference", "basis": ["2018", "2020"]},
            id="summary-share",
        ),
        pytest.param({}, _one_series("CurrencyUSD"), _SHARE_CHANGE, None, id="summary-currency"),
        pytest.param({}, None, _SHARE_CHANGE, None, id="no-unit"),
        pytest.param(
            {"unit": "Percent"}, None, {"basis": ["2018", "2020"]}, None, id="share-no-derivation"
        ),
    ],
)
async def test_a_title_edit_of_a_share_headline_states_its_change_as_mcp_does(
    select: dict[str, Any],
    summary: dict[str, Any] | None,
    change: dict[str, Any],
    patched: dict[str, Any] | None,
) -> None:
    """A new title draws nothing and reads no rows, so it states the stored change by
    the unit the stored select names, else by the one series the card's fact summary
    lists, as `/mcp`'s title revise does
    (`harness.cards.charts.facts.stored_stated_change`): a difference on a share, written
    with the title. Any other change is left as stored and the title written alone."""
    stored = {**STORED_INTENT, "select": {**STORED_INTENT["select"], **select}, "change": change}

    _, executor = await _edited(
        stored,
        _TITLE_PATCH,
        view=VIEW,
        writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
        fact_summary=summary,
    )

    [write] = _edit_writes(executor)
    assert write["intent"] == {
        "title": "Aid, renamed",
        **({"change": patched} if patched is not None else {}),
    }


async def test_a_stat_card_patch_naming_only_an_order_is_not_possible() -> None:
    """A stat card draws one value and takes no order, so a patch naming only an order
    names nothing the card can change, and nothing is written."""
    frames, executor = await _edited(
        STORED_INTENT,
        {
            "text": "Sorted.",
            "patch": {"order": {"by": "value", "direction": "ascending"}},
            "recreate": None,
        },
        view=VIEW,
    )

    assert _edit_writes(executor) == []
    assert (
        frame_of(frames, "message.complete")["text"]
        == "That edit isn't possible for this card's data."
    )


_STORED_UNBOUND = {
    **_STORED_LINE_OF_THREE,
    "select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[:3]},
}


@pytest.mark.parametrize(
    "failure", ["unread", "own-timeout", "timed-out", "timed-out-then-fails", "no-time-left"]
)
async def test_an_edit_needing_its_members_kinds_it_cannot_read_is_refused_to_repeat(
    held_rows: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    """An edit cut to the largest donors needs the donors' kinds when the frame's rows
    carry none. A kinds read that fails for now, times out within its own call, runs
    out of the edit's time, or has no time left before the edit's writes refuses the
    edit as one to repeat, as a create is refused, and nothing is written uncut. Only a
    read the edit stopped waiting for is logged as ending after its edit."""
    sent: list[Any] = []
    ended: list[Any] = []

    async def kinds(ref: Any, read: Any, **_: Any) -> Any:
        sent.append(ref)
        if failure == "unread":
            raise KindsUnread("get_data refused the kinds read for now")
        if failure == "own-timeout":
            raise TimeoutError
        await asyncio.sleep(0.3)
        ended.append(ref)
        if failure == "timed-out-then-fails":
            raise KindsUnread("get_data refused the kinds read for now")
        return {}

    async def reads(ref: Any, view: Any) -> bool:
        return True

    monkeypatch.setattr(decide, "member_kinds", kinds)
    monkeypatch.setattr(decide, "reads_kinds", reads)
    if failure.startswith("timed-out"):
        # A kinds read runs under the turn's time left before the writes alone.
        monkeypatch.setattr(decide, "_time_before_writes", lambda _: 0.05)
    if failure == "no-time-left":
        # The lineage, the plan's ranking and the rows are read with time to spare; the
        # kinds reads after them have none.
        left = iter([600.0, 600.0, 600.0])
        monkeypatch.setattr(decide, "turn_time_left", lambda: next(left, 1.0))
    patch = {"select": {"stat_var": "dcid:Aid"}}

    with caplog.at_level(logging.INFO, logger="harness.studio.edit.reads"):
        frames, executor = await _edited(
            _STORED_UNBOUND,
            {"text": "Done.", "patch": patch, "recreate": None},
            view=_donor_view(kinds=False),
            hold=held_rows,
            values=_donor_values(),
            kinds=False,
        )

    assert _edit_writes(executor) == []
    (refused,) = [r for r in caplog.records if r.getMessage().startswith("card edit refused")]
    # The refusal speaks of the edit, which no `make_charts` call made.
    assert "transient_unavailable" in refused.getMessage()
    assert "make_charts" not in refused.getMessage()
    assert frame_of(frames, "message.complete")["text"] == (
        f"The edit was refused. {classed_sentence('transient_unavailable', 'retry_after_delay')}"
    )
    assert len(sent) == (0 if failure == "no-time-left" else 1)
    if not failure.startswith("timed-out"):
        # A read that ended before the edit stopped waiting is held nowhere.
        await asyncio.sleep(0)
        assert not decide._ABANDONED_READS
        assert not [r for r in caplog.records if "ended after its edit" in r.getMessage()]
    if failure.startswith("timed-out"):
        # The read the edit stopped waiting for runs on to its end, as a `get_data`
        # mint it sent does, so a repeat of the edit finds the frame minted. Once it
        # ends, with a result or a failure, it leaves the held reads, its failure
        # retrieved there rather than reported as never retrieved.
        (held,) = decide._ABANDONED_READS
        await asyncio.wait({held}, timeout=2)
        await asyncio.sleep(0)
        assert ended == sent
        assert not decide._ABANDONED_READS
        del held
        gc.collect()
        assert not [r for r in caplog.records if "never retrieved" in r.getMessage()]


@pytest.mark.parametrize(
    ("ends", "outcome"),
    [
        pytest.param("with-kinds", "kinds", id="with-kinds"),
        pytest.param("refused", KindsUnread, id="refused"),
        pytest.param("own-timeout", KindsUnread, id="own-timeout"),
    ],
)
async def test_a_kinds_read_ending_as_the_edit_s_time_runs_out_ends_as_it_did(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, ends: str, outcome: Any
) -> None:
    """A kinds read can end in the loop step the edit's time runs out in. The edit
    takes it as it ended: the kinds it read, or its refusal, retrieved there, so no
    read is held past the edit and none ends unretrieved."""
    kinds = {"financingProvider": {"country/A": "party"}}

    async def read() -> Any:
        if ends == "refused":
            raise KindsUnread("get_data refused the kinds read for now")
        if ends == "own-timeout":
            raise TimeoutError
        return kinds

    async def ended_then_timed_out(task: asyncio.Future[Any]) -> Any:
        # The read ends, then the edit's wait for it runs out in the same step.
        await asyncio.wait({task})
        raise TimeoutError

    reader = decide._EditReader(
        component_id="cmp_1",
        frame_ref=REF_A,
        pair=REF_A,
        view={},
        recorder=None,  # ty: ignore[invalid-argument-type] -- the read makes no call
        write_deadline_s=60.0,
    )

    # `asyncio.shield` is the module's own, so the patch holds for this call alone.
    with (
        caplog.at_level(logging.INFO, logger="harness.studio.edit.decide"),
        monkeypatch.context() as m,
    ):
        m.setattr(asyncio, "shield", ended_then_timed_out)
        if outcome == "kinds":
            assert await reader._shielded(read(), "kinds") == kinds
        else:
            with pytest.raises(outcome):
                await reader._shielded(read(), "kinds")
    await asyncio.sleep(0)
    gc.collect()

    assert not decide._ABANDONED_READS
    assert not [r for r in caplog.records if r.levelno >= logging.INFO]


class _KindsHeldBack(ScriptedExecutor):
    """A scripted executor whose kinds reads (`VERSION_TYPES_TOOL`) wait for
    `release`, then are refused, outside the script."""

    def __init__(self, results: list[dict[str, Any]]) -> None:
        super().__init__(results, strict=True)
        self.release = asyncio.Event()
        self.kinds_reads = 0

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        if tool == VERSION_TYPES_TOOL:
            self.kinds_reads += 1
            await self.release.wait()
            return {
                "outcome": "refusal",
                "refusal": {
                    "code": "transient_unavailable",
                    "origin": "harness",
                    "retry_mode": "retry_after_delay",
                    "message": "the kinds read ended after its turn",
                },
            }
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def test_a_kinds_read_ending_after_its_edit_reaches_no_later_turn(
    held_rows: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit cut to the largest donors reads their kinds through the conversation's
    recording executor. The read runs past the edit's time and the edit is refused; the
    read goes on, held in its call, and is refused after the edit's turn has
    ended. Its record belongs to that ended turn, so the next turn's Activity
    shows no step of it.

    The order is forced: the held read is released only once the edit's segment has
    ended and the recorder released it, and the next turn starts once the read has
    ended. The edit stops waiting for the read after `_time_before_writes`, which the
    read, held until then, cannot beat."""
    executor = _KindsHeldBack([])
    release = RecordingExecutor.release
    edit_started = False
    # The kinds reads still held when the edit's segment ended.
    held_reads: list[asyncio.Task[Any]] = []

    def released(self: RecordingExecutor, conversation: str) -> None:
        release(self, conversation)
        if edit_started and not executor.release.is_set():
            held_reads.extend(decide._ABANDONED_READS)
            executor.release.set()

    monkeypatch.setattr(decide, "_time_before_writes", lambda _: 0.05)
    monkeypatch.setattr(RecordingExecutor, "release", released)
    executor.results = [
        *card_results(write_token=WRITE_TOKEN),
        described_view(stored_intent=_STORED_UNBOUND),
        _donor_view(kinds=False),
        *card_results({**COMPONENT, "component_id": "cmp_01test0002"}),
    ]
    draft = {"text": "Done.", "patch": {"select": {"stat_var": "dcid:Aid"}}, "recreate": None}
    app = build_app(
        *card_parts(),
        *card_parts(),
        resolver=canned_search(2),
        executor=executor,
        edit_model=ScriptedEditModel(draft),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        await held_rows(_donor_values(), kinds=False)
        edit_started = True
        refused = await stream_frames(client, "/api/studio/turn", edit_body("show every donor"))
        await executor.release.wait()
        (read,) = held_reads
        await asyncio.wait({read})
        drawn = await stream_frames(client, "/api/studio/turn", studio_turn_body())

    assert executor.kinds_reads == 1
    assert not decide._ABANDONED_READS
    assert frame_of(refused, "message.complete")["text"] == (
        f"The edit was refused. {classed_sentence('transient_unavailable', 'retry_after_delay')}"
    )
    assert frame_of(drawn, "component.created")["component_id"] == "cmp_01test0002"
    steps = [frame for frame in drawn if frame["event"] == "activity.step"]
    assert [step for step in steps if step.get("status") == "failed"] == []


async def test_an_edit_whose_kinds_read_outlasts_a_row_read_is_cut(
    held_rows: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kinds read mints the frame again through `get_data`, which can take longer
    than one row read may. It runs under the turn's time left before the writes, as
    `make_charts`'s does, so a cold re-mint still cuts the card."""

    async def kinds(ref: Any, read: Any, **_: Any) -> Any:
        await asyncio.sleep(0.2)
        return {"financingProvider": dict.fromkeys(_DONORS, "party")}

    async def reads(ref: Any, view: Any) -> bool:
        return True

    monkeypatch.setattr(decide, "member_kinds", kinds)
    monkeypatch.setattr(decide, "reads_kinds", reads)
    monkeypatch.setattr(decide, "_EDIT_READ_S", 0.05)

    _, executor = await _edited(
        _STORED_UNBOUND,
        {"text": "Done.", "patch": {"select": {"stat_var": "dcid:Aid"}}, "recreate": None},
        view=_donor_view(kinds=False),
        writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
        hold=held_rows,
        values=_donor_values(),
        kinds=False,
    )

    (write,) = _edit_writes(executor)
    assert sorted(write["intent"]["select"]["financingProvider"]) == _DONORS[4:]


async def test_an_edit_under_the_cap_reads_no_kinds(
    held_rows: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit listing donors under the cap is cut by nothing, so it never pays for a
    kinds read."""

    async def kinds(*_: Any, **__: Any) -> Any:
        raise AssertionError("an edit under the cap read its members' kinds")

    monkeypatch.setattr(decide, "member_kinds", kinds)
    patch = {"select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[:5]}}

    _, executor = await _edited(
        _STORED_UNBOUND,
        {"text": "Done.", "patch": patch, "recreate": None},
        view=_donor_view(kinds=False),
        writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
        hold=held_rows,
        values=_donor_values(),
        kinds=False,
    )

    (write,) = _edit_writes(executor)
    assert write["intent"] == {"select": patch["select"]}


@pytest.mark.parametrize("stall", ["runs-out", "no-time-left"])
async def test_an_edit_whose_row_read_stalls_is_written_as_asked_and_logged(
    held_rows: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, stall: str
) -> None:
    """A headline's change over a moved window is checked against the frame's rows. A
    row read that runs past the edit's read bound, or has no time left before the
    edit's writes, leaves them unread: the edit is never refused for it. The change
    cannot be checked, so the card is written with none, the reply says why, and
    WARNINGs name the card and the pair its rows are stored under, and what was
    written, the dropped change with it."""
    sent: list[Any] = []

    async def stalls(pair: Any, query: Any) -> Any:
        sent.append(pair)
        await asyncio.sleep(1)

    monkeypatch.setattr(decide, "placement_facts", stalls)
    monkeypatch.setattr(decide, "_EDIT_READ_S", 0.05)
    if stall == "no-time-left":
        monkeypatch.setattr(decide, "turn_time_left", lambda: 1.0)

    with caplog.at_level(logging.WARNING, logger="harness.studio.edit.decide"):
        frames, executor = await _edited(
            _STORED_HEADLINE,
            {"text": "Done.", "patch": {"window": _WIDER}, "recreate": None},
            view=_donor_view(),
            writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
            hold=held_rows,
            values=_donor_values(),
        )

    (write,) = _edit_writes(executor)
    assert write["intent"] == {"window": _WIDER, "change": None}
    assert frame_of(frames, "message.complete")["text"] == (
        "Done. The card shows its value with no change: the data could not be read just "
        "now to check it."
    )
    assert len(sent) == (0 if stall == "no-time-left" else 1)
    (unread,) = [r.getMessage() for r in caplog.records if "were unread" in r.getMessage()]
    assert "cmp_01test0001" in unread
    assert SPEC_A in unread
    (wrote,) = [r.getMessage() for r in caplog.records if "over the unread rows" in r.getMessage()]
    assert str({"window": _WIDER, "change": None}) in wrote
    assert "change was dropped (unread)" in wrote


@pytest.mark.parametrize("select", [{}, None], ids=["empty", "cleared"])
async def test_an_edit_asking_every_series_over_unread_rows_is_written_as_drafted(
    held_rows: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    select: dict[str, Any] | None,
) -> None:
    """A patch asking a line chart for every donor needs the frame's rows to choose the
    donors it draws. When they go unread for now the edit is never refused for it: the
    patch is written as drafted, and a WARNING names the card."""

    async def stalls(pair: Any, query: Any) -> Any:
        await asyncio.sleep(1)

    monkeypatch.setattr(decide, "placement_facts", stalls)
    monkeypatch.setattr(decide, "_EDIT_READ_S", 0.05)
    patch = {"select": select}

    with caplog.at_level(logging.WARNING, logger="harness.studio.edit.decide"):
        _, executor = await _edited(
            _STORED_LINE_OF_THREE,
            {"text": "Done.", "patch": patch, "recreate": None},
            view=_donor_view(),
            writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
            hold=held_rows,
            values=_donor_values(),
        )

    (write,) = _edit_writes(executor)
    assert write["intent"] == patch
    assert any(
        "written as drafted" in record.getMessage() and "cmp_01test0001" in record.getMessage()
        for record in caplog.records
    )


async def test_an_edit_keeping_a_headline_over_unread_rows_keeps_its_change() -> None:
    """An edit restating a headline's member and renaming it, over rows that cannot be
    read, cannot check the stored change again. The change stays as stored, so the
    patch leaves it out, and the reply adds nothing about it."""
    patch = {"title": "Aid, renamed", "select": _STORED_HEADLINE["select"]}

    frames, executor = await _edited(
        _STORED_HEADLINE,
        {"text": "Renamed.", "patch": patch, "recreate": None},
        view=_donor_view(),
        writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
    )

    (write,) = _edit_writes(executor)
    assert write["intent"] == {"title": "Aid, renamed"}
    assert frame_of(frames, "message.complete")["text"] == "Renamed."


_REPLAY = {"spec_id": "ops_" + "7" * 32, "content_version": "ocv_" + "7" * 32}
_ROLLING = {"spec_id": "ops_" + "8" * 32, "content_version": "ocv_" + "8" * 32}


async def test_an_edit_keeps_a_stored_order_by_label_under_a_members_patch(
    held_rows: Any,
) -> None:
    """An order by label is one Studio's edits cannot state. A patch naming other
    members leaves it unnamed, so the patch leaves it out and the card keeps it."""
    stored = {
        **_STORED_LINE_OF_THREE,
        "type": "bar_chart",
        "window": {"start": "2023", "end": "2023"},
        "order": {"by": "label"},
    }
    patch = {"select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[3:6]}}

    _, executor = await _edited(
        stored,
        {"text": "Done.", "patch": patch, "recreate": None},
        view=_donor_view(),
        writes=[{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
        hold=held_rows,
        values=_donor_values(),
    )

    (write,) = _edit_writes(executor)
    assert write["intent"] == patch


_MOVED = {
    "outcome": "refusal",
    "refusal": {
        "code": "rolling_select_needs_new_frame",
        "origin": "harness",
        "retry_mode": "do_not_retry",
        "message": "The card cannot be changed in place.",
    },
}
_REBUILT_CARD = {
    "outcome": "ok",
    "frame_refs": [],
    "component": {**COMPONENT, "component_id": "cmp_01test0002"},
}


@pytest.mark.parametrize("path", ["revise", "no-write-token", "moved", "recreate"])
@pytest.mark.parametrize(
    ("stored", "patch", "rows"),
    [
        pytest.param(
            _STORED_HEADLINE,
            {"title": "Aid, renamed", "select": _STORED_HEADLINE["select"]},
            False,
            id="headline-over-unread-rows",
        ),
        pytest.param(
            _STORED_HEADLINE,
            {
                "title": "Aid from C01",
                "select": {"stat_var": "dcid:Aid", "financingProvider": "country/C01"},
            },
            False,
            id="headline-other-member-over-unread-rows",
        ),
        pytest.param(
            {
                **_STORED_LINE_OF_THREE,
                "type": "bar_chart",
                "window": {"start": "2023", "end": "2023"},
                "order": {"by": "label"},
            },
            {"select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[3:6]}},
            True,
            id="bar-by-label-other-members",
        ),
    ],
)
async def test_an_edit_writes_the_same_card_by_every_path(
    held_rows: Any, stored: dict[str, Any], patch: dict[str, Any], rows: bool, path: str
) -> None:
    """One edit of one card writes the same intent whichever way it is written: a revise
    in place, a rebuild for want of a write token, a rebuild when the platform refuses
    the revise in place, and a recreate restating the stored card with the edit. Each
    keeps what the edit could not check (a headline's change over unread rows, whatever
    member it draws) or cannot state (an order by label).

    One path is named apart: an edit naming other members of a card on a rolling frame
    whose lineage cannot be read is written as drafted, and rebuilt by the platform
    (`test_a_rolling_card_with_no_lineage_edited_to_other_members_is_written_as_drafted`)."""
    asked = {key: value for key, value in {**stored, **patch}.items() if key != "frame_ref"}
    draft = (
        {"text": "Done.", "patch": None, "recreate": asked}
        if path == "recreate"
        else {"text": "Done.", "patch": patch, "recreate": None}
    )
    writes = {
        "revise": [{"outcome": "ok", "frame_refs": [], "component": _REVISED}],
        "no-write-token": [_REBUILT_CARD],
        "moved": [_MOVED, _REBUILT_CARD],
        "recreate": [_REBUILT_CARD],
    }[path]

    _, executor = await _edited(
        stored,
        draft,
        view=_donor_view(),
        writes=writes,
        card=card_results() if path == "no-write-token" else None,
        hold=held_rows if rows else None,
        values=_donor_values(),
    )

    written = _edit_writes(executor)[-1]
    if path == "revise":
        intent = {**decide.merge_patch(stored, written["intent"]), "frame_ref": REF_A}
    else:
        intent = written["intent"]
    assert intent == {**stored, **patch}


@pytest.mark.parametrize("path", ["revise", "no-op", "recreate", "chat"])
async def test_a_card_keeps_the_order_its_user_picked(
    held_rows: Any, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """An edit naming an order keeps its direction with the card, whether the card is
    revised, rebuilt as another type, or drawn in that order already. A card drawn in an
    order its user asked for in chat keeps it when it is rebuilt as another type."""
    if path == "chat":
        monkeypatch.setattr(
            "harness.studio.translate.translator.card_records",
            lambda state: {"cmp_01test0001": CardRecord(chosen_order="ascending")},
        )
    order = {"by": "value", "direction": "ascending"}
    stored = {**_STORED_LINE_OF_THREE, **({"order": order} if path in {"no-op", "chat"} else {})}
    asked = {key: value for key, value in stored.items() if key != "frame_ref"}
    recreate = {**asked, "type": "table", "order": order} if path in {"recreate", "chat"} else None
    write = {
        "revise": {"outcome": "ok", "frame_refs": [], "component": _REVISED},
        "no-op": {"outcome": "ok", "frame_refs": [], "component": COMPONENT},
        "recreate": _REBUILT_CARD,
        "chat": _REBUILT_CARD,
    }[path]
    executor = ScriptedExecutor(
        [
            *card_results(write_token=WRITE_TOKEN),
            described_view(stored_intent=stored),
            _donor_view(),
            write,
        ],
        strict=True,
    )
    patch = None if recreate else {"order": order}
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=ScriptedEditModel({"text": "Done.", "patch": patch, "recreate": recreate}),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        await held_rows(_donor_values(), kinds=True)
        await stream_frames(client, "/api/studio/turn", edit_body("smallest first"))
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)

    card = write["component"]["component_id"]
    assert card_record(conversation.components[card]).chosen_order == "ascending"


async def test_an_edit_of_a_narration_note_is_written_as_drafted() -> None:
    """A narration note draws no chart and names no frame, so its draft goes to the
    platform as drafted, which states what a note takes."""
    stored = {"type": "note_narration", "text": "Aid rose."}
    patch = {"text": "Aid rose fast.", "select": {"stat_var": "dcid:Aid"}}
    refused = {
        "outcome": "refusal",
        "refusal": {
            "code": "schema_invalid",
            "origin": "presentation",
            "retry_mode": "do_not_retry",
            "message": "note_narration takes no select",
        },
    }

    frames, executor = await _edited(
        stored, {"text": "Done.", "patch": patch, "recreate": None}, writes=[refused]
    )

    (write,) = _edit_writes(executor)
    assert write["intent"] == patch
    assert frame_of(frames, "message.complete")["text"] == (
        f"The edit was refused. {classed_sentence('schema_invalid', 'do_not_retry')}"
    )


def _lineage(
    frame: Mapping[str, str],
    members: Sequence[tuple[Mapping[str, str], Mapping[str, Any]]] = (),
    *,
    requested: Mapping[str, str] | None = None,
) -> CardLineage:
    return CardLineage(
        component_id="cmp_01test0001",
        frame=(frame["spec_id"], frame["content_version"]),
        lineage=tuple(
            ProvenanceInput(ref["spec_id"], ref["content_version"], dict(manifest))
            for ref, manifest in members
        ),
        requested=None
        if requested is None
        else (requested["spec_id"], requested["content_version"]),
    )


_STORE = {"spec_id": SPEC_A, "content_version": "cv_" + "2" * 32}
_DERIVED = {"spec_id": "ops_" + "6" * 32, "content_version": "ocv_" + "6" * 32}


@pytest.mark.parametrize(
    ("lineage", "stored", "other_members", "frame", "pair"),
    [
        pytest.param(None, REF_A, True, REF_A, REF_A, id="no-lineage"),
        pytest.param(
            _lineage(REF_A, [(REF_A, _lineage_manifest("src:a", REF_A))]),
            REF_A,
            True,
            REF_A,
            REF_A,
            id="plain-retrieval",
        ),
        pytest.param(
            _lineage(
                REF_A,
                [
                    (
                        _STORE,
                        version_result(
                            version_facts(dataset=SPEC_A, version=REF_A["content_version"]),
                            frame_ref=_STORE,
                        ),
                    )
                ],
            ),
            REF_A,
            False,
            REF_A,
            _STORE,
            id="retrieval-stored-under-its-own-pair",
        ),
        pytest.param(_lineage(_DERIVED), _DERIVED, True, _DERIVED, _DERIVED, id="derived"),
        pytest.param(
            _lineage(_REPLAY, requested=_ROLLING),
            _REPLAY,
            True,
            _ROLLING,
            _ROLLING,
            id="rolling-other-members",
        ),
        pytest.param(
            _lineage(_REPLAY, requested=_ROLLING),
            _REPLAY,
            False,
            _REPLAY,
            _REPLAY,
            id="rolling-same-members",
        ),
        pytest.param(
            _lineage(REF_A, requested=_ROLLING),
            _REPLAY,
            True,
            _REPLAY,
            _REPLAY,
            id="requested-of-another-frame",
        ),
        # A retrieval named by its frame_ref and served under another pair is stored on
        # the pair the write named, its `requested`, never on the served `frame`, so an
        # edit naming other members reads no rolling frame.
        pytest.param(
            _lineage(
                _STORE,
                [
                    (
                        _STORE,
                        version_result(
                            version_facts(dataset=SPEC_A, version=REF_A["content_version"]),
                            frame_ref=_STORE,
                        ),
                    )
                ],
                requested=REF_A,
            ),
            REF_A,
            True,
            REF_A,
            _STORE,
            id="retrieval-served-under-another-pair-other-members",
        ),
    ],
)
def test_an_edit_reads_the_frame_and_pair_its_card_was_drawn_from(
    lineage: CardLineage | None,
    stored: dict[str, str],
    other_members: bool,
    frame: dict[str, str],
    pair: dict[str, str],
) -> None:
    """An edit decides over the card's stored frame, read at the pair `make_charts`
    read it at: a retrieval's own store pair where its lineage member states one, else
    the frame's own. A card on a rolling frame is stored on a replay of it, the frame
    its lineage was drawn from, and names the rolling frame it asked for; an edit naming
    other members reads the rolling frame, which holds every series. A lineage whose
    frame is not the card's stored one names no rolling card."""
    chosen = decide._edit_frame_ref(stored, lineage, other_members=other_members)

    assert chosen == frame
    assert decide._row_pair(chosen, lineage) == pair


async def test_a_rolling_card_edited_to_other_members_reads_its_rolling_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card on a rolling frame was written on a replay of it holding the card's own
    series. An edit naming other members decides them over the rolling frame, which
    holds every series, and creates the card on it for the executor to replay. A
    window naming a period the replay lacks is refused by the platform's window check:
    the edit closes on that refusal's sentence and nothing is drawn."""
    stored = {
        "type": "bar_chart",
        "title": "Growth by donor",
        "select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[:3]},
        "frame_ref": _REPLAY,
        "window": {"start": "2019", "end": "2019"},
    }
    lineage = CardLineage(
        component_id="cmp_01test0001",
        frame=(_REPLAY["spec_id"], _REPLAY["content_version"]),
        lineage=(ProvenanceInput(SPEC_A, "cv_" + "1" * 32, _lineage_manifest("src:a", REF_A)),),
        requested=(_ROLLING["spec_id"], _ROLLING["content_version"]),
    )
    window_refused = {
        "outcome": "refusal",
        "refusal": {
            "code": "binding_invalid",
            "origin": "presentation",
            "retry_mode": "correct_and_retry",
            "message": "the window names a period the frame does not hold",
        },
    }
    read: list[Any] = []

    async def rows(ref: Any, query: Any) -> None:
        read.append(ref)

    async def no_rank(frame: FrameRef) -> None:
        assert frame == FrameRef.model_validate(_ROLLING)

    monkeypatch.setattr("harness.cards.charts.rows.plan_ranking", no_rank)
    monkeypatch.setattr(decide, "placement_facts", rows)
    patch = {"select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[3:5]}}

    frames, executor = await _edited(
        stored,
        {"text": "Done.", "patch": patch, "recreate": None},
        view=_donor_view(),
        writes=[
            _donor_view(),
            {
                "outcome": "refusal",
                "refusal": {
                    "code": "rolling_select_needs_new_frame",
                    "origin": "harness",
                    "retry_mode": "do_not_retry",
                    "message": "The card cannot be changed in place.",
                },
            },
            window_refused,
        ],
        card=card_results(write_token=WRITE_TOKEN, **{CARD_LINEAGE_KEY: lineage}),
    )

    described = [c["args"] for c in executor.calls[3:] if c["tool"] == "describe_frame"]
    assert described == [{"frame_ref": _REPLAY}, {"frame_ref": _ROLLING}]
    assert read == [_ROLLING]
    _, create = _edit_writes(executor)
    assert create["intent"]["frame_ref"] == _ROLLING
    assert "component.created" not in frame_events(frames)
    assert frame_of(frames, "message.complete")["text"] == (
        f"The edit was refused. {classed_sentence('binding_invalid', 'correct_and_retry')}"
    )


async def test_a_rolling_card_with_no_lineage_edited_to_other_members_is_written_as_drafted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A card on a rolling frame whose lineage the edit cannot read (none stored, or
    the read failed or ran out) cannot name the rolling frame to decide other members
    over, and its replay frame holds only the card's own series. The edit is written as
    drafted, with no rule of `decide` applied: the platform refuses the revise in place,
    the card is rebuilt with the patch merged in for the executor to move, and a
    WARNING names the card."""
    stored = {
        "type": "line_chart",
        "title": "Aid by donor",
        "select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[:3]},
        "frame_ref": _REPLAY,
    }
    replay = _donor_view(_DONORS[:3])
    rolling = {**replay, "view": {**replay["view"], "rolling": True}}
    patch = {"select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[3:5]}}

    with caplog.at_level(logging.WARNING, logger="harness.studio.edit.decide"):
        _, executor = await _edited(
            stored,
            {"text": "Done.", "patch": patch, "recreate": None},
            view=rolling,
            writes=[_MOVED, _REBUILT_CARD],
        )

    revise, create = _edit_writes(executor)
    assert revise["intent"] == patch
    assert create["intent"] == {**stored, **patch}
    assert any(
        "lineage was not read" in record.getMessage() and "cmp_01test0001" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("drafted_change", "written_change"),
    [
        pytest.param({}, {"change": {"derivation": "percent_change"}}, id="unnamed-the-default"),
        pytest.param({"change": None}, {"change": None}, id="null-the-value-alone"),
        pytest.param(
            {"change": {"derivation": "difference"}},
            {"change": {"derivation": "difference"}},
            id="named-kept",
        ),
    ],
)
async def test_a_card_rebuilt_as_a_stat_card_as_drafted_states_the_change_a_create_does(
    drafted_change: dict[str, Any], written_change: dict[str, Any]
) -> None:
    """A line chart on a rolling frame whose lineage the edit cannot read is rebuilt as
    a stat card of another donor, written as drafted. It states the change a stat card
    built new states, as a decided rebuild and `/mcp`'s headline recipe do: the
    default when the draft names none, none when the draft names `change` null, and
    the draft's own otherwise."""
    stored = {
        "type": "line_chart",
        "title": "Aid by donor",
        "select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[:3]},
        "frame_ref": _REPLAY,
    }
    replay = _donor_view(_DONORS[:3])
    rolling = {**replay, "view": {**replay["view"], "rolling": True}}
    recreate = {
        "type": "stat_card",
        "title": "Aid from one donor",
        "select": {"stat_var": "dcid:Aid", "financingProvider": _DONORS[3]},
        **drafted_change,
    }

    _, executor = await _edited(
        stored,
        {"text": "Done.", "patch": None, "recreate": recreate},
        view=rolling,
        writes=[_REBUILT_CARD],
    )

    (create,) = _edit_writes(executor)
    assert create["intent"] == {**recreate, **written_change, "frame_ref": _REPLAY}


# --- the canvas digest -----------------------------------------------------------


def _digest(request: Any, label: str) -> dict[str, Any] | None:
    """The digest the agent's `request` carries under `label`, the heading
    `harness.agents.orchestrator.run` prepends it with, or `None` when it carries none."""
    opening = f"{label}: "
    for line in agent_read(request).split("\n"):
        if line.startswith(opening):
            return json.loads(line.removeprefix(opening))
    return None


async def test_turn_two_receives_the_canvas_digest() -> None:
    app = build_app(*card_parts(), resolver=canned_search())
    async with app_client(app) as client:
        await _conversation_with_component(client)
        await stream_frames(client, "/api/studio/turn", studio_turn_body("now the same for Uganda"))

    requests = _model(app).requests
    assert _digest(requests[0], "The user's canvas") is None  # turn 1: empty canvas
    turn2 = _digest(requests[-1], "The user's canvas")
    assert turn2 is not None
    assert turn2 == {"cards_on_canvas": 1, "cards_hidden": 0}


# --- elicitation skip and free text -----------------------------------------------


async def test_a_skipped_ask_resumes_and_hands_the_skip_back() -> None:
    """An ask is skippable and takes free text, and a skip resumes the turn
    with the agent told the user skipped it."""
    app = build_app(*_ask(), plain_text_part("Ask me something else."))
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        assert elicitation["skippable"] is True
        assert elicitation["questions"][0]["allow_free_text"] is True

        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(elicitation["interrupt_id"], "skip"),
        )

    assert frame_events(second)[-1] == "done"
    assert "The user skipped the question." in agent_read(_model(app).requests[-1])


async def test_a_free_text_answer_resumes_in_the_users_own_words() -> None:
    app = build_app(*_ask(), plain_text_part("The OECD reading it is."))
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")

        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(
                elicitation["interrupt_id"],
                "answer",
                answers={"q1": {"kind": "text", "text": "the OECD reading please"}},
            ),
        )

    assert frame_events(second)[-1] == "done"
    assert "The user answered in their own words: the OECD reading please" in agent_read(
        _model(app).requests[-1]
    )


# Each answer `/interrupt` refuses to an elicitation of two questions, both
# skippable on their own, offering options "A"/"B" and "C"/"D".
_REFUSED_ANSWERS: dict[str, tuple[dict[str, Any], str]] = {
    "missing-question": ({"answers": {"q1": {"kind": "skipped"}}}, "missing ['q2']"),
    "extra-question": (
        {
            "answers": {
                "q1": {"kind": "skipped"},
                "q2": {"kind": "skipped"},
                "q3": {"kind": "skipped"},
            }
        },
        "extra ['q3']",
    ),
    "unknown-option": (
        {"answers": {"q1": _pick("o9"), "q2": {"kind": "skipped"}}},
        "option 'o9' is not offered by question 'q1'",
    ),
    "unit-to-an-options-question": (
        {
            "answers": {
                "q1": {"kind": "unit", "currency": "USD", "prices": "current"},
                "q2": {"kind": "skipped"},
            }
        },
        "question 'q1' is answered by ['option', 'skipped', 'text'], not 'unit'",
    ),
    "payload-instead-of-answers": ({"payload": "o1"}, "carries answers, not a payload"),
    "no-answers": ({}, "requires answers"),
    "skip-of-the-whole-pause": ({"decision": "skip"}, "cannot be skipped as a whole"),
}


@pytest.mark.parametrize("case", sorted(_REFUSED_ANSWERS))
async def test_an_answer_that_does_not_fit_the_questions_is_refused(case: str) -> None:
    change, detail = _REFUSED_ANSWERS[case]
    app = build_app(*_ask_questions(("Count?", ("A", "B")), ("Prices?", ("C", "D"))))
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        body = {**interrupt_body(elicitation["interrupt_id"], "answer"), **change}
        response = await client.post("/api/studio/interrupt", json=body, headers=AUTH)

    assert response.status_code == 422
    assert response.json()["error"] == "binding_invalid"
    assert detail in response.json()["detail"]
    assert (
        elicitation["interrupt_id"]
        in app.state.studio.store.current(PRINCIPAL, CONVERSATION).pending
    )


def _converted_search() -> UnitSearch:
    """dfo-apis holding France's aid to Kenya in current US dollars, which route 7
    converts into US dollars at a base year from 2000 to 2023."""
    return UnitSearch(currencies=lambda dataset: (usd_currency(dataset, (2000, 2023)),))


@pytest.mark.parametrize(
    ("unit", "refused"),
    [
        ({"currency": "EUR", "prices": "current"}, "currency 'EUR' is not offered"),
        (
            {"currency": "USD", "prices": "constant", "base_year": 1990},
            "base year 1990 is not offered for USD, and the nearest that works is 2000",
        ),
        ({"currency": "USD", "prices": "constant", "base_year": 2023}, None),
    ],
    ids=["currency-not-offered", "base-year-outside", "offered"],
)
async def test_a_unit_question_takes_a_unit_inside_its_offer(
    unit: dict[str, Any], refused: str | None
) -> None:
    """A unit question carries its offer and takes no options or free text. A
    unit outside the offer is refused; one inside resumes the turn and the
    turn's record keeps it in words."""
    app = build_app(
        search_call("aid from France to Kenya"),
        call_part("ask_user", {"questions": [{"question": "In which prices?", "unit_of": SPEC}]}),
        plain_text_part("Done."),
        resolver=Answers(search=_converted_search()),
    )
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        elicitation = frame_of(first, "elicitation.request")
        (question,) = elicitation["questions"]
        assert (question["input"], question.get("options"), question["allow_free_text"]) == (
            "unit",
            None,
            False,
        )
        assert question["unit"]["start"] == {
            "currency": "USD",
            "prices": "constant",
            "base_year": 2023,
        }
        body = interrupt_body(
            elicitation["interrupt_id"], "answer", answers={"q1": {"kind": "unit", **unit}}
        )
        if refused is not None:
            response = await client.post("/api/studio/interrupt", json=body, headers=AUTH)
            assert response.status_code == 422
            assert refused in response.json()["detail"]
            return
        second = await stream_frames(client, "/api/studio/interrupt", body)

    assert frame_events(second)[-1] == "done"
    assert "The user chose constant 2023 US dollars." in agent_read(_model(app).requests[-1])
    (record,) = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns
    assert record["user"] == "France's aid to Kenya\n(then: Constant 2023 US dollars)"


async def test_a_client_that_renders_no_unit_question_picks_a_whole_unit() -> None:
    """A turn that declares no `unit_question` feature gets the unit question
    as a single choice among the start currency's whole units, the start
    first, with no free text. A pick resumes as the unit it names, as a unit
    answer does, and a written answer is refused."""
    app = build_app(
        search_call("aid from France to Kenya"),
        call_part("ask_user", {"questions": [{"question": "In which prices?", "unit_of": SPEC}]}),
        plain_text_part("Done."),
        resolver=Answers(search=_converted_search()),
    )
    async with app_client(app) as client:
        first = await stream_frames(
            client,
            "/api/studio/turn",
            {**studio_turn_body("France's aid to Kenya"), "client_features": []},
        )
        elicitation = frame_of(first, "elicitation.request")
        (question,) = elicitation["questions"]
        assert (question["input"], question.get("unit"), question["allow_free_text"]) == (
            "single_select",
            None,
            False,
        )
        assert [(o["id"], o["label"]) for o in question["options"]] == [
            ("USD-constant-2023", "Constant 2023 US dollars"),
            ("USD-current", "Current US dollars"),
        ]
        old_tab = {**interrupt_body(elicitation["interrupt_id"], "answer"), "client_features": []}
        written = await client.post(
            "/api/studio/interrupt",
            json={**old_tab, "answers": {"q1": {"kind": "text", "text": "euros"}}},
            headers=AUTH,
        )
        assert written.status_code == 422
        second = await stream_frames(
            client, "/api/studio/interrupt", {**old_tab, "answers": {"q1": _pick("USD-current")}}
        )

    assert frame_events(second)[-1] == "done"
    assert "The user chose current US dollars." in agent_read(_model(app).requests[-1])
    (record,) = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns
    assert record["user"] == "France's aid to Kenya\n(then: Current US dollars)"


async def test_a_client_that_renders_no_multi_select_picks_one_option() -> None:
    """A turn that declares no `multi_select` feature gets a multi-select
    question as a single choice with free text. One pick resumes as one tick,
    and several ticks are refused."""
    app = build_app(
        call_part(
            "ask_user",
            {
                "questions": [
                    {
                        "question": "Which sectors?",
                        "multi_select": True,
                        "options": [{"label": "Health"}, {"label": "Water"}],
                    }
                ]
            },
        ),
        plain_text_part("Done."),
    )
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", {**studio_turn_body("ambiguous q"), "client_features": []}
        )
        elicitation = frame_of(first, "elicitation.request")
        (question,) = elicitation["questions"]
        assert (question["input"], question["allow_free_text"]) == ("single_select", True)
        ids = [option["id"] for option in question["options"]]
        old_tab = {**interrupt_body(elicitation["interrupt_id"], "answer"), "client_features": []}
        ticks = await client.post(
            "/api/studio/interrupt",
            json={**old_tab, "answers": {"q1": {"kind": "options", "option_ids": ids}}},
            headers=AUTH,
        )
        assert ticks.status_code == 422
        second = await stream_frames(
            client, "/api/studio/interrupt", {**old_tab, "answers": {"q1": _pick(ids[1])}}
        )

    assert frame_events(second)[-1] == "done"
    assert "The user chose: Water" in agent_read(_model(app).requests[-1])
    (record,) = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns
    assert record["user"] == "ambiguous q\n(then: Water)"


async def test_an_interrupt_without_client_features_keeps_the_turn_s_features() -> None:
    """The turn declares every question form and its answer declares none:
    the question the resumed turn asks next keeps the form the turn's
    request named."""
    sectors = {
        "question": "Which sectors?",
        "multi_select": True,
        "options": [{"label": "Health"}, {"label": "Water"}],
    }
    app = build_app(
        call_part("ask_user", {"questions": [sectors]}),
        call_part("ask_user", {"questions": [{**sectors, "question": "And which years?"}]}),
        plain_text_part("Done."),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        (question,) = elicitation["questions"]
        assert question["input"] == "multi_select"
        unstated = interrupt_body(elicitation["interrupt_id"], "answer")
        del unstated["client_features"]
        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            {
                **unstated,
                "answers": {
                    "q1": {"kind": "options", "option_ids": [question["options"][0]["id"]]}
                },
            },
        )

    (asked,) = frame_of(second, "elicitation.request")["questions"]
    assert asked["input"] == "multi_select"


async def test_a_question_that_is_the_only_one_cannot_be_skipped_alone() -> None:
    """A lone question is dismissed with the whole pause, so its own
    `skipped` answer is refused."""
    async with app_client(build_app(*_ask())) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        response = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(
                elicitation["interrupt_id"], "answer", answers={"q1": {"kind": "skipped"}}
            ),
            headers=AUTH,
        )
    assert response.status_code == 422
    assert "question 'q1' cannot be skipped" in response.json()["detail"]


# --- auto_add and the add / set_card_meta ops --------------------------------------


async def test_auto_add_false_streams_the_component_without_composing_it() -> None:
    app = build_app(*card_parts(), resolver=canned_search())
    async with app_client(app) as client:
        frames = await stream_frames(
            client, "/api/studio/turn", {**studio_turn_body(), "auto_add": False}
        )

        assert "component.created" in frame_events(frames)
        assert "composition.updated" not in frame_events(frames)
        assert frame_of(frames, "done").get("composition") is None

        # the client adds it later (the "Pin to Canvas" menu / Added chip);
        # with no composition yet and no composition_id named, the add
        # bootstraps an empty canvas.
        response = await client.post(
            "/api/studio/composition",
            json={
                "kind": "composition.mutate",
                "schema_version": 1,
                "conversation_id": CONVERSATION,
                "operations": [{"op": "add", "component_id": "cmp_01test0001"}],
            },
            headers=AUTH,
        )

    assert response.status_code == 200
    bootstrapped = response.json()
    assert [b["component_id"] for b in bootstrapped["blocks"]] == ["cmp_01test0001"]
    assert bootstrapped["blocks"][0]["title"] == "Aid to Kenya"


async def test_add_appends_a_block_rebuilt_from_the_streamed_component() -> None:
    executor = ScriptedExecutor(
        [*card_results(), *card_results({**COMPONENT, "component_id": "cmp_01test0002"})]
    )
    app = build_app(*card_parts(), *card_parts(), resolver=canned_search(2), executor=executor)
    async with app_client(app) as client:
        manifest = await _conversation_with_component(client)
        # a second component that stays off the canvas (auto_add=false)
        frames = await stream_frames(
            client, "/api/studio/turn", {**studio_turn_body(), "auto_add": False}
        )
        assert frame_of(frames, "component.created")["component_id"] == "cmp_01test0002"

        response = await client.post(
            "/api/studio/composition",
            json=mutation_body(manifest, [{"op": "add", "component_id": "cmp_01test0002"}]),
            headers=AUTH,
        )

    assert response.status_code == 200
    updated = response.json()
    assert [b["component_id"] for b in updated["blocks"]] == ["cmp_01test0001", "cmp_01test0002"]
    assert updated["blocks"][1]["title"] == "Aid to Kenya"
    assert updated["actor"] == "user"


async def test_set_card_meta_writes_harness_owned_card_fields() -> None:
    executor = ScriptedExecutor()
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
    )
    async with app_client(app) as client:
        manifest = await _conversation_with_component(client)
        response = await client.post(
            "/api/studio/composition",
            json=mutation_body(
                manifest,
                [
                    {
                        "op": "set_card_meta",
                        "component_id": "cmp_01test0001",
                        "meta": {"subtitle": "2018-2024", "y_label": "USD ($)"},
                    }
                ],
            ),
            headers=AUTH,
        )

    assert response.status_code == 200
    block = response.json()["blocks"][0]
    assert block["meta"]["subtitle"] == "2018-2024"
    assert block["meta"]["y_label"] == "USD ($)"


# --- regression pins --------------------------------------------------------


async def test_edit_frames_keep_seq_monotonic_across_the_recreate() -> None:
    """Regression guard: the recreated component's frame must not be
    constructed before the step that precedes it, which would give it a
    LOWER seq and break the contract's monotonic `seq` guarantee."""
    recreated = {
        **COMPONENT,
        "component_id": "cmp_01test0002",
        "type": "line_chart",
        "payload": resolved_revision("line_chart", component_id="cmp_01test0002", frame_ref=REF_A),
    }
    executor = ScriptedExecutor(
        [
            *card_results(),
            described_view(),
            VIEW,
            {"outcome": "ok", "frame_refs": [], "component": recreated},
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel(
        {
            "text": "Rebuilt.",
            "patch": None,
            "recreate": {
                "type": "line_chart",
                "title": "T",
                "select": {"stat_var": "dcid:Aid"},
            },
        }
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=edit_model,
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("make it a line chart"))

    seqs = [frame["seq"] for frame in frames]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs), f"seq not monotonic: {seqs}"


async def test_a_crashing_edit_model_becomes_a_stream_fatal_error_frame() -> None:
    class ExplodingEditModel:
        async def __call__(self, **kwargs: Any) -> dict[str, Any]:
            raise ValueError("edit drafted BOTH a patch and a recreate; exactly one is legal")

    executor = ScriptedExecutor(
        [
            *card_results(),
            described_view(),
            VIEW,
        ],
        strict=True,
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
        edit_model=ExplodingEditModel(),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("break please"))

    assert frame_events(frames)[-1] == "error"
    assert "done" not in frame_events(frames)


async def test_answer_without_answers_is_refused() -> None:
    async with app_client(build_app(*_ask())) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        response = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(elicitation["interrupt_id"], "answer"),
            headers=AUTH,
        )
        assert response.status_code == 422
        assert "requires answers" in response.json()["detail"]
        # the interrupt is still pending after the refusal; skipping works
        second = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(elicitation["interrupt_id"], "skip"),
        )
    assert frame_events(second)[-1] == "done"


async def test_approve_with_a_payload_is_refused() -> None:
    async with app_client(build_app(*_plan())) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        response = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "approve", "stray"),
            headers=AUTH,
        )
    assert response.status_code == 422
    assert "does not take a payload" in response.json()["detail"]


# A scope choice a plan card shows: health counted as CRS 120 alone, with
# CRS 120 and 130 to switch to and a third option out of reach.
_CHOICE_ID = "spec_" + "b" * 32 + ":sector"
_SHOWN_CHOICE = PendingChoice(
    active="sector:120",
    options={
        "sector:120": PendingOption(label="health (CRS 120)", status="available"),
        "sector:120+130": PendingOption(label="health and population", status="available"),
        "sector:130": PendingOption(label="population (CRS 130)", status="unavailable"),
    },
)


async def _plan_with_a_choice(
    app: FastAPI,
    client: httpx2.AsyncClient,
    *,
    choices: dict[str, PendingChoice] | None = None,
) -> dict[str, Any]:
    """Open a turn pausing on its plan card, and keep `choices`
    (`_SHOWN_CHOICE` by default) on the pause as a card showing them would;
    the plan.proposed frame."""
    first = await stream_frames(client, "/api/studio/turn", studio_turn_body())
    plan = frame_of(first, "plan.proposed")
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    conversation.pending[plan["interrupt_id"]].choices = choices or {_CHOICE_ID: _SHOWN_CHOICE}
    await app.state.studio.store.save(PRINCIPAL, CONVERSATION)
    return plan


def _switch_body(plan: dict[str, Any], **change: Any) -> dict[str, Any]:
    return {
        **interrupt_body(plan["interrupt_id"], "switch"),
        "choice_id": _CHOICE_ID,
        "option_id": "sector:120+130",
        "plan_revision": plan["revision"],
        **change,
    }


async def test_a_switch_the_card_cannot_take_is_refused_with_its_constraint() -> None:
    """A stale revision is refused 409, an option the card does not offer
    as switchable 422, each naming its constraint and leaving the pause to
    answer; a switch carrying a payload breaks the payload discipline."""
    app = build_app(*_plan())
    async with app_client(app) as client:
        plan = await _plan_with_a_choice(app, client)
        cases = [
            ({"plan_revision": "0" * 64}, 409, "plan_revision_stale"),
            ({"choice_id": "spec_other:sector"}, 422, "switch_option_unavailable"),
            ({"option_id": "sector:999"}, 422, "switch_option_unavailable"),
            ({"option_id": "sector:130"}, 422, "switch_option_unavailable"),
            ({"option_id": "sector:120"}, 422, "switch_option_unavailable"),
            ({"payload": "stray"}, 422, None),
        ]
        answers = [
            await client.post(
                "/api/studio/interrupt", json=_switch_body(plan, **change), headers=AUTH
            )
            for change, _, _ in cases
        ]
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        assert plan["interrupt_id"] in conversation.pending

    assert [(r.status_code, r.json().get("constraint_id")) for r in answers] == [
        (status, constraint) for _, status, constraint in cases
    ]
    assert all(r.json()["detail"] for r in answers)
    assert answers[0].json()["current_plan"] == plan
    assert answers[-1].json()["error"] == "binding_invalid"
    assert conversation.approvals == []


# A planner decision a plan card shows as a switchable row
# (`harness.cards.plan_card.display.switchable_decision`): the DAC total, with the top
# 10 donors to switch to.
_DECISION_ID = "decision/donor_scope"
_DAC_TOTAL = decision_option_id("the DAC total")
_TOP_TEN = decision_option_id("the top 10 donors")
_SHOWN_DECISION = PendingChoice(
    active=_DAC_TOTAL,
    options={
        _DAC_TOTAL: PendingOption(label="the DAC total", status="available"),
        _TOP_TEN: PendingOption(label="the top 10 donors", status="available"),
    },
)


async def test_a_planner_decision_switch_is_checked_as_a_scope_switch_and_resumes_the_plan() -> (
    None
):
    """A switch naming a planner decision's row is refused 409 on a stale
    revision and 422 on an option the row does not offer or already holds;
    one to another option resumes the paused plan, approving nothing, and the
    turn's record says which option the user chose."""
    app = build_app(*_plan())
    async with app_client(app) as client:
        plan = await _plan_with_a_choice(app, client, choices={_DECISION_ID: _SHOWN_DECISION})
        cases = [
            ({"plan_revision": "0" * 64}, 409, "plan_revision_stale"),
            (
                {"option_id": decision_option_id("the top 20 donors")},
                422,
                "switch_option_unavailable",
            ),
            ({"option_id": _DAC_TOTAL}, 422, "switch_option_unavailable"),
        ]
        refused = [
            await client.post(
                "/api/studio/interrupt",
                json=_switch_body(plan, choice_id=_DECISION_ID, **change),
                headers=AUTH,
            )
            for change, _, _ in cases
        ]
        await stream_frames(
            client,
            "/api/studio/interrupt",
            _switch_body(plan, choice_id=_DECISION_ID, option_id=_TOP_TEN),
        )

    assert [(r.status_code, r.json().get("constraint_id")) for r in refused] == [
        (status, constraint) for _, status, constraint in cases
    ]
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert conversation.approvals == []
    assert conversation.turn.user_message.endswith("(then: use the top 10 donors)")


# The row of a unit question's whole unit a plan card shows
# (`PlanDecision.unit`), in constant 2020 euros, as the wire fixture states it.
_UNIT_DECISION = PlanDecision.model_validate(
    next(
        decision
        for decision in json.loads(
            (
                Path(__file__).parents[2]
                / "wire_fixtures"
                / "studio"
                / "event-22-plan-proposed-unit.json"
            ).read_text()
        )["decisions"]
        if decision.get("unit")
    )
)
assert _UNIT_DECISION.choice_id is not None and _UNIT_DECISION.options is not None
_UNIT_ROW = _UNIT_DECISION.choice_id
_USD_2015 = {"currency": "USD", "prices": "constant", "base_year": 2015}


@pytest.mark.parametrize(
    ("switch", "line"),
    [
        ({"option_id": "USD-constant-2015", "unit": _USD_2015}, "use constant 2015 US dollars"),
        ({"option_id": "EUR-current"}, "use current Euros"),
        (
            {"option_id": "EUR-current", "unit": {"currency": "EUR", "prices": "current"}},
            "use current Euros",
        ),
    ],
    ids=["unlisted-unit", "listed-option", "listed-unit"],
)
async def test_a_unit_row_switch_takes_any_unit_its_offer_holds_and_hands_it_on(
    switch: dict[str, Any], line: str
) -> None:
    """A switch of a unit row may carry `unit`, any unit the row's offer
    holds, named by `option_id`, though the row's whole units do not list it.
    A unit `option_id` does not name, one outside the offer, the one the row
    holds and a unit on a row offering none are refused 422. Constant 2015
    US dollars, or current euros the row lists, by its option or as a unit,
    resumes the plan, and the turn's record names that unit in one form."""
    app = build_app(*_plan())
    async with app_client(app) as client:
        plan = await _plan_with_a_choice(
            app,
            client,
            choices={
                _CHOICE_ID: _SHOWN_CHOICE,
                _UNIT_ROW: PendingChoice(
                    active=_UNIT_DECISION.active_option_id or "",
                    options={
                        option.option_id: PendingOption(label=option.label, status=option.status)
                        for option in _UNIT_DECISION.options
                    },
                ),
            },
        )
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        pending = conversation.pending[plan["interrupt_id"]]
        assert pending.card is not None
        pending.card = pending.card.model_copy(
            update={"decisions": [*pending.card.decisions, _UNIT_DECISION]}
        )
        await app.state.studio.store.save(PRINCIPAL, CONVERSATION)
        cases = [
            {"option_id": "USD-constant-2016", "unit": _USD_2015},
            {"option_id": "USD-constant-1960", "unit": {**_USD_2015, "base_year": 1960}},
            {
                "option_id": "EUR-constant-2020",
                "unit": {"currency": "EUR", "prices": "constant", "base_year": 2020},
            },
            {"choice_id": _CHOICE_ID, "option_id": "sector:120+130", "unit": _USD_2015},
        ]
        refused = [
            await client.post(
                "/api/studio/interrupt",
                json=_switch_body(plan, **{"choice_id": _UNIT_ROW, **change}),
                headers=AUTH,
            )
            for change in cases
        ]
        await stream_frames(
            client,
            "/api/studio/interrupt",
            _switch_body(plan, choice_id=_UNIT_ROW, **switch),
        )

    assert [(r.status_code, r.json().get("constraint_id")) for r in refused] == [
        (422, "switch_option_unavailable")
    ] * len(cases)
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert conversation.approvals == []
    assert conversation.turn.user_message.endswith(f"(then: {line})")


@pytest.mark.parametrize(
    ("change", "switch"),
    [
        ({}, {"choice_id": _CHOICE_ID, "option_id": "sector:120"}),
        (
            {"option_id": "USD-constant-2015", "unit": _USD_2015},
            {"choice_id": _CHOICE_ID, "option_id": "USD-constant-2015", "unit": _USD_2015},
        ),
    ],
    ids=["option", "unit"],
)
def test_a_switch_hands_the_approve_node_its_row_option_and_unit(
    change: dict[str, Any], switch: dict[str, Any]
) -> None:
    """The `switch` the paused `approve` node is handed names the row and the
    option, and the unit when the answer carries one."""
    body = InterruptResponse.model_validate(
        {
            **interrupt_body("approve", "switch"),
            "choice_id": _CHOICE_ID,
            "option_id": "sector:120",
            "plan_revision": "rev",
            **change,
        }
    )

    assert switch_answer(body) == switch


class _AskingPickPlanner(ScriptedPlannerModel):
    """`ScriptedPlannerModel` whose plan states the user's current prices for its
    part, a row the card offers to switch on a stored plan with no program
    (`harness.agents.host.switch_outcome`), and whose replan for a pick asks the user a
    question and then drafts until it is cancelled."""

    def __init__(self) -> None:
        super().__init__()
        self.replanning = asyncio.Event()

    async def __call__(self, *, ctx: Any, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("pick") is None:
            drafted = await super().__call__(ctx=ctx, **kwargs)
            plan = drafted["plan"]
            (dataset,) = [r for r in plan["evidence_requirements"] if r["kind"] == "dataset"]
            slot = f"user_prices_{SCRIPTED_SPEC}"
            plan["decisions"].append(
                {
                    "slot": slot,
                    "description": "Which prices the part reads in.",
                    "options": [CURRENT_PRICES, CONSTANT_PRICES],
                    "chosen": CURRENT_PRICES,
                    "resolved_by": "user",
                    "rationale": "The user chose them.",
                    "fixes": {"prices": "current"},
                }
            )
            dataset["decision_ids"] = [*dataset["decision_ids"], slot]
            dataset["unit"] = {"currency": "USD", "prices": "current"}
            return drafted
        if kwargs.get("answer") is None:
            return {"asked": {"call_id": "replan_ask", "args": {"message": "Which years?"}}}
        self.replanning.set()
        await asyncio.sleep(5)
        raise AssertionError("a stopped replan is cancelled")


async def test_a_stop_after_a_question_the_planner_asked_while_replanning_reoffers_the_plan() -> (
    None
):
    """The user picks another option for a planner decision, and the planner
    asks a question while it replans. The stream that answers it runs the
    replan, so a Stop there is a switch's Stop: the stream ends on the same
    plan re-offered with `switch_cancelled`, and the turn stays paused on it.
    The planner node holds the turn's `StopScope` open over the replan, so
    the route arms nothing."""
    planner = _AskingPickPlanner()
    app = build_app(*_plan(), planner=planner)
    stop = {"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION}
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body())
        plan = frame_of(first, "plan.proposed")
        (decision,) = [d for d in plan["decisions"] if d.get("choice_id")]
        option = next(
            o["option_id"]
            for o in decision["options"]
            if o["option_id"] != decision["active_option_id"]
        )
        asked = await stream_frames(
            client,
            "/api/studio/interrupt",
            _switch_body(plan, choice_id=decision["choice_id"], option_id=option),
        )
        elicitation = frame_of(asked, "elicitation.request")
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        resumed = asyncio.ensure_future(
            stream_frames(
                client,
                "/api/studio/interrupt",
                interrupt_body(elicitation["interrupt_id"], "skip"),
            )
        )
        await asyncio.wait_for(planner.replanning.wait(), timeout=5)
        cancelled = await client.post("/api/studio/cancel", json=stop, headers=AUTH)
        assert cancelled.status_code == 204
        frames = await asyncio.wait_for(resumed, timeout=5)

    assert frame_events(frames)[-1] == "plan.proposed"
    again = frame_of(frames, "plan.proposed")
    assert again["revision"] == plan["revision"]
    assert again["switch_failed"]["code"] == "switch_cancelled"
    assert list(conversation.pending) == [again["interrupt_id"]]
    assert conversation.awaiting_answer


async def test_a_stale_approve_gets_the_current_card_and_the_shown_revision_approves() -> None:
    """An approve naming a revision other than the paused plan's is refused
    409 with the card the stream sent, approves nothing, and leaves the
    pause; one naming the card's own revision approves it."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        approve = interrupt_body(plan["interrupt_id"], "approve")
        stale = await client.post(
            "/api/studio/interrupt", json={**approve, "plan_revision": "0" * 64}, headers=AUTH
        )
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        assert conversation.approvals == []
        approved = await stream_frames(
            client, "/api/studio/interrupt", {**approve, "plan_revision": plan["revision"]}
        )

    assert stale.status_code == 409
    assert stale.json()["constraint_id"] == "plan_revision_stale"
    assert stale.json()["detail"]
    assert stale.json()["current_plan"] == plan
    assert frame_events(approved)[-1] == "done"
    assert [record.revision for record in conversation.approvals] == [plan["revision"]]


async def test_a_switch_approves_nothing_and_the_plan_is_offered_again() -> None:
    """A switch the card offers resumes the turn with no approval record;
    the graph revises the plan and offers it on a fresh card. Here the plan
    states no scope choice, so the same plan comes back saying why on the
    card, with no chat message."""
    app = build_app(*_plan())
    async with app_client(app) as client:
        plan = await _plan_with_a_choice(app, client)
        second = await stream_frames(client, "/api/studio/interrupt", _switch_body(plan))

    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert conversation.approvals == []
    assert "message.complete" not in frame_events(second)
    assert frame_events(second)[-1] == "plan.proposed"
    again = frame_of(second, "plan.proposed")
    assert again["interrupt_id"] != plan["interrupt_id"]
    assert again["revision"] == plan["revision"]
    assert again["switch_failed"]["reason"] == "That choice is no longer on the plan."
    assert conversation.turn.user_message.endswith("(then: count health and population)")


class _StopsTaken:
    """Counts the Stop requests `store`'s heartbeat renewals read, each once,
    so a test sends its next Stop only once the one before it was taken."""

    def __init__(self, store: StudioStore) -> None:
        self.taken = 0
        self._changed = asyncio.Condition()
        self._seen: set[str] = set()
        renew = store.renew

        async def counting(*args: Any, **kwargs: Any) -> Any:
            renewal = await renew(*args, **kwargs)
            if renewal.stop_id is not None and renewal.stop_id not in self._seen:
                self._seen.add(renewal.stop_id)
                async with self._changed:
                    self.taken += 1
                    self._changed.notify_all()
            return renewal

        store.renew = counting  # type: ignore[method-assign]

    async def reach(self, taken: int) -> None:
        async with self._changed:
            await asyncio.wait_for(self._changed.wait_for(lambda: self.taken >= taken), timeout=5)


async def test_a_lock_just_handed_to_a_waiter_bounds_the_cancels_wait() -> None:
    """The lock was just handed to a waiter that has not run yet, so it reads
    as free: `/cancel`'s wait for it queues behind that waiter and still
    gives up at its deadline."""
    lock = asyncio.Lock()
    await lock.acquire()
    waiter = asyncio.ensure_future(lock.acquire())
    await asyncio.sleep(0)
    lock.release()
    assert not lock.locked()

    took = await asyncio.wait_for(
        cancel_module._lock_or_claim(lock, asyncio.Event(), timeout=0.05), timeout=1
    )

    assert not took
    await waiter
    lock.release()


async def test_a_claim_ends_the_cancels_wait_for_a_lock_just_handed_to_a_waiter() -> None:
    """The lock was just handed to a waiting request, so it reads as free;
    that request's claim commits while `/cancel` waits behind it, and the
    wait ends on the claim, well before its deadline."""
    lock = asyncio.Lock()
    claimed = asyncio.Event()
    await lock.acquire()
    waiter = asyncio.ensure_future(lock.acquire())
    await asyncio.sleep(0)
    lock.release()
    assert not lock.locked()

    asyncio.get_running_loop().call_later(0.05, claimed.set)

    took = await asyncio.wait_for(cancel_module._lock_or_claim(lock, claimed, timeout=5), timeout=1)

    assert not took
    await waiter
    lock.release()


async def test_a_cancel_whose_claim_keeps_losing_backs_off_until_its_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/cancel` finds no live lease and its own claim loses each time: it
    decides again after a backoff, as the store's retries do, and answers
    the retryable 503 at `CANCEL_LOCK_WAIT_S`."""
    monkeypatch.setattr(cancel_module, "CANCEL_LOCK_WAIT_S", 1.0)
    attempts: list[float] = []

    async def loses(*_args: Any, **_kwargs: Any) -> Any:
        attempts.append(time.monotonic())
        raise claim_module.ClaimLost

    monkeypatch.setattr(cancel_module, "_stop_under_lock", loses)
    async with app_client(build_app()) as client:
        cancel = await post_stop(client)

    assert cancel.status_code == 503
    assert cancel.json()["retry"] == "retry_after_delay"
    assert 2 <= len(attempts) <= 4


async def test_a_cancel_cancelled_after_it_took_the_lock_lets_the_lock_go() -> None:
    """`/cancel` waits for the conversation lock, the lock passes to it, and
    the request is cancelled before it runs again: the lock is released, so
    the conversation is not locked out."""
    lock = asyncio.Lock()
    await lock.acquire()
    waiting = asyncio.ensure_future(cancel_module._lock_or_claim(lock, asyncio.Event(), timeout=5))
    await asyncio.sleep(0)
    lock.release()
    await asyncio.sleep(0)  # the lock passes to the wait, which has not run since
    waiting.cancel()

    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert not lock.locked()


@pytest.mark.parametrize(
    ("stops", "deaf"),
    [(1, False), (2, True)],
    ids=["one-stop", "a-second-stop"],
)
async def test_a_stop_while_a_switch_runs_offers_the_plan_unchanged_on_a_live_pause(
    monkeypatch: pytest.MonkeyPatch, stops: int, deaf: bool
) -> None:
    """POST /cancel while the switch's revision runs: the stream reads on and
    ends on the same plan re-offered under a fresh interrupt, carrying
    `switch_failed` `switch_cancelled`, which asking again can get past; the
    turn stays paused on it. A switch that does not hear the Stop ends as any
    Stop ends a stream, on a second Stop."""
    entered = asyncio.Event()

    async def _revising(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        entered.set()
        await asyncio.sleep(5)
        raise AssertionError("a stopped revision is cancelled")

    async def _deaf(_ctx: Any, revision: Any, **_kwargs: Any) -> dict[str, Any]:
        # A switch that does not hear the first Stop.
        async with _ctx.stop.open():
            return await revision

    monkeypatch.setattr(switch_module, "_switched_plan", _revising)
    if deaf:
        monkeypatch.setattr(switch_module, "unless_stopped", _deaf)
    app = build_app(*_plan())
    taken = _StopsTaken(app.state.studio.store)
    stop = {"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION}
    async with app_client(app) as client:
        plan = await _plan_with_a_choice(app, client)
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        resumed = asyncio.ensure_future(
            stream_frames(client, "/api/studio/interrupt", _switch_body(plan))
        )
        await asyncio.wait_for(entered.wait(), timeout=5)
        for sent in range(1, stops + 1):
            cancelled = await client.post("/api/studio/cancel", json=stop, headers=AUTH)
            assert cancelled.status_code == 204
            await taken.reach(sent)
        frames = await asyncio.wait_for(resumed, timeout=5)

    if deaf:
        assert frame_events(frames)[-1] == "error"
        assert frame_of(frames, "error")["error"]["error"] == "cancelled"
        assert not conversation.pending
        return
    assert frame_events(frames)[-1] == "plan.proposed"
    again = frame_of(frames, "plan.proposed")
    assert again["interrupt_id"] != plan["interrupt_id"]
    assert again["revision"] == plan["revision"]
    assert again["switch_failed"] == {
        "choice_id": _CHOICE_ID,
        "option_id": "sector:120+130",
        "code": "switch_cancelled",
        "reason": "You stopped this change, so the plan is as it was.",
        "retryable": True,
    }
    assert list(conversation.pending) == [again["interrupt_id"]]
    assert conversation.awaiting_answer


async def _stop_live() -> bool:
    """Whether a Stop is live for the conversation's turn, as a fresh
    instance reads it (`StudioStore.stop_live`)."""
    return await StudioStore(shared_engine()).stop_live(PRINCIPAL, CONVERSATION)


class _StopReaders:
    """Who acted on each Stop: the heartbeat (renewals reporting a new live
    stop id, `_StopsTaken`), whether it ended the turn or a node's
    `StopScope` took it; the end of the segment, counted as `release` (the
    stream's closing write closing the turn, `StudioStore.close_segment`);
    a claimant that found the Stop live and closed its turn
    (`_act_on_stop`); or `/cancel` under the lock (`_stop_open_turn`)."""

    def __init__(self, app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
        store = app.state.studio.store
        self.heartbeat = _StopsTaken(store)
        self.counts = {"release": 0, "claim": 0, "cancel": 0}
        close_segment = store.close_segment

        act_on_stop = claim_module._act_on_stop
        stop_open = claim_module._stop_open_turn

        async def counted_close_segment(*args: Any, **kwargs: Any) -> SegmentClose:
            result = await close_segment(*args, **kwargs)
            self.counts["release"] += result is SegmentClose.STOPPED
            return result

        async def counted_claim(*args: Any, **kwargs: Any) -> Any:
            refused = await act_on_stop(*args, **kwargs)
            if not await _stop_live():
                self.counts["claim"] += 1
            return refused

        async def counted_cancel(*args: Any, **kwargs: Any) -> Any:
            self.counts["cancel"] += 1
            return await stop_open(*args, **kwargs)

        monkeypatch.setattr(store, "close_segment", counted_close_segment)
        monkeypatch.setattr(claim_module, "_act_on_stop", counted_claim)
        monkeypatch.setattr(cancel_module, "_stop_open_turn", counted_cancel)

    def read(self) -> dict[str, int]:
        counts = {"heartbeat": self.heartbeat.taken, **self.counts}
        return {party: count for party, count in counts.items() if count}


class _Row:
    """One row's instance: its app, the readers on it, and its clock."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.app: FastAPI | None = None
        self.readers: _StopReaders | None = None
        self.clock: StoreClock | None = None

    async def build(self, *script: types.Part, clock: bool = False, **kwargs: Any) -> FastAPI:
        if clock:
            self.clock = await StoreClock.start(shared_engine())
            kwargs["store"] = StudioStore(shared_engine(), **self.clock.store_kwargs)
        self.app = build_app(*script, **kwargs)
        self.readers = _StopReaders(self.app, self.monkeypatch)
        return self.app

    async def lapse(self) -> None:
        assert self.clock is not None
        await self.clock.advance(segment.SEGMENT_TTL_S + 1)


async def _wait_for_stream(app: FastAPI) -> None:
    studio = app.state.studio
    while not any(
        entry.state is not None and entry.state.renew_now is not None
        for entry in studio.store._runtime.values()
    ):
        await asyncio.sleep(0.01)


async def _turn_statuses() -> list[str]:
    async with shared_engine().connect() as conn:
        return list(
            (await conn.execute(text("SELECT status FROM turn_cursors ORDER BY id"))).scalars()
        )


async def _stop_while_a_node_runs(row: _Row):
    app = await row.build(*card_parts(), resolver=_HangingResolver(), heartbeat_seconds=0.1)
    async with app_client(app) as client:
        stream = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(_wait_for_stream(app), timeout=5)
        cancel = await post_stop(client)
        return await asyncio.wait_for(stream, timeout=5), cancel


def _switch_held_by_a_stop(row: _Row, *, deaf: bool, ends: asyncio.Event | None = None) -> None:
    """The switch's revision hangs until cancelled, or, given `ends`, fails
    once it is set; a deaf switch holds the scope open without hearing its
    event, and sets `row.scope_closed` once the scope has closed."""
    entered = asyncio.Event()
    row.switch_entered = entered  # type: ignore[attr-defined]

    async def revising(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        entered.set()
        if ends is not None:
            await ends.wait()
            raise switch_module.SwitchFailedError("r", code="c")
        await asyncio.sleep(5)
        raise AssertionError("a stopped revision is cancelled")

    scopes: list[asyncio.Event] = []
    row.scopes = scopes  # type: ignore[attr-defined]
    closed = asyncio.Event()
    row.scope_closed = closed  # type: ignore[attr-defined]

    async def deaf_scope(_ctx: Any, revision: Any, **_kwargs: Any) -> dict[str, Any]:
        try:
            async with _ctx.stop.open() as stopped:
                scopes.append(stopped)
                return await revision
        finally:
            closed.set()

    row.monkeypatch.setattr(switch_module, "_switched_plan", revising)
    if deaf:
        row.monkeypatch.setattr(switch_module, "unless_stopped", deaf_scope)


def _stop_while_a_switch_runs(stops: int):
    async def scenario(row: _Row):
        _switch_held_by_a_stop(row, deaf=stops == 2)
        app = await row.build(*_plan(), tool_surface=ScriptedSurface())
        async with app_client(app) as client:
            plan = await _plan_with_a_choice(app, client)
            stream = asyncio.ensure_future(
                stream_frames(client, "/api/studio/interrupt", _switch_body(plan))
            )
            await asyncio.wait_for(row.switch_entered.wait(), timeout=5)  # type: ignore[attr-defined]
            for sent in range(1, stops + 1):
                cancel = await post_stop(client)
                assert cancel.status_code == 204
                assert row.readers is not None
                await row.readers.heartbeat.reach(sent)
            return await asyncio.wait_for(stream, timeout=5), cancel

    return scenario


async def _stop_taken_by_the_scope_then_the_client_leaves(row: _Row):
    """The scope takes the first Stop and the client leaves before the
    turn's pause write records it taken: the Stop is still live, so the
    release closes the turn `cancelled` under the lease it keeps."""
    _switch_held_by_a_stop(row, deaf=True)
    app = await row.build(*_plan(), plain_text_part("Hello."))
    async with app_client(app) as client:
        plan = await _plan_with_a_choice(app, client)
        stream = asyncio.ensure_future(
            stream_frames(client, "/api/studio/interrupt", _switch_body(plan))
        )
        await asyncio.wait_for(row.switch_entered.wait(), timeout=5)  # type: ignore[attr-defined]
        cancel = await post_stop(client)
        assert row.readers is not None
        await row.readers.heartbeat.reach(1)
        await asyncio.wait_for(row.scopes[0].wait(), timeout=5)  # type: ignore[attr-defined]
        stream.cancel()
        with suppress(asyncio.CancelledError):
            await stream
        while app.state.studio.store.lock_for(PRINCIPAL, CONVERSATION).locked():
            await asyncio.sleep(0.01)
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi")), cancel


async def _second_stop_after_the_pause_write(row: _Row):
    """The scope takes the first Stop, the turn pauses on the re-offered
    plan, recording it taken, and a second Stop commits before the closing
    write: that write closes the turn `cancelled`, and the stream ends on
    `cancelled` alone, the re-offered plan never sent."""
    _switch_held_by_a_stop(row, deaf=False)
    app = await row.build(*_plan())
    store = app.state.studio.store
    sent: list[httpx2.Response] = []
    async with app_client(app) as client:
        plan = await _plan_with_a_choice(app, client)
        real = store.close_segment

        async def second_stop_first(*args: Any, **kwargs: Any) -> Any:
            if not sent:
                sent.append(await post_stop(client))
            return await real(*args, **kwargs)

        stream = asyncio.ensure_future(
            stream_frames(client, "/api/studio/interrupt", _switch_body(plan))
        )
        await asyncio.wait_for(row.switch_entered.wait(), timeout=5)  # type: ignore[attr-defined]
        first = await post_stop(client)
        assert first.status_code == 204
        assert row.readers is not None
        await row.readers.heartbeat.reach(1)
        store.close_segment = second_stop_first
        frames = await asyncio.wait_for(stream, timeout=5)
    assert "plan.proposed" not in frame_events(frames)
    return frames, sent[0]


async def _stop_whose_pause_write_fails(row: _Row):
    """The scope takes the first Stop, and the pause write that would
    record it taken fails: the drive closes the turn `failed`, which ends
    the Stop."""
    _switch_held_by_a_stop(row, deaf=False)
    app = await row.build(*_plan())
    turns = app.state.studio.turns
    real_pause = turns.pause

    async def pause(cursor: Any, **kwargs: Any) -> Any:
        if kwargs.get("stop_taken_id") is not None:
            raise ConnectionError("the database is unreachable")
        return await real_pause(cursor, **kwargs)

    async with app_client(app) as client:
        plan = await _plan_with_a_choice(app, client)
        turns.pause = pause
        stream = asyncio.ensure_future(
            stream_frames(client, "/api/studio/interrupt", _switch_body(plan))
        )
        await asyncio.wait_for(row.switch_entered.wait(), timeout=5)  # type: ignore[attr-defined]
        cancel = await post_stop(client)
        return await asyncio.wait_for(stream, timeout=5), cancel


async def _stop_after_the_claim_before_the_abandon(row: _Row):
    """`/turn` commits its claim over a turn left paused, and a Stop lands on
    the new lease before the claim abandons the old turn: the old turn ends
    `abandoned`, and the Stop, which names the new turn, ends it
    `cancelled`."""
    app = await row.build(
        *_plan(), *card_parts(), resolver=_HangingResolver(), heartbeat_seconds=0.1
    )
    sent: list[httpx2.Response] = []
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        turns = app.state.studio.turns
        real = turns.open_cursor
        armed = [True]

        async def stopped_first(*args: Any, **kwargs: Any) -> Any:
            # The route reads the turn left open once its claim committed.
            if armed:
                armed.clear()
                sent.append(await post_stop(client))
            return await real(*args, **kwargs)

        row.monkeypatch.setattr(turns, "open_cursor", stopped_first)
        frames = await asyncio.wait_for(
            stream_frames(client, "/api/studio/turn", studio_turn_body()), timeout=5
        )
    return frames, sent[0]


async def _stop_whose_claimant_cannot_close_the_turn(row: _Row):
    """A Stop left live on a paused turn whose lease lapsed. The next
    `/turn` acts on it first, but its close is refused (another writer moved
    the cursor), which rolls back the turn's record with it, so that
    `/turn` answers a retryable 409 and starts nothing; its retry acts on
    the Stop and runs the new turn."""
    app = await row.build(*_plan(), plain_text_part("Hello."), clock=True)
    store = app.state.studio.store
    sent: list[httpx2.Response] = []
    async with app_client(app) as client:
        real_close = store.close_segment

        async def stop_then_fail(*args: Any, **kwargs: Any) -> Any:
            if not sent:
                sent.append(await post_stop(client))
                return SegmentClose.FAILED
            return await real_close(*args, **kwargs)

        store.close_segment = stop_then_fail
        await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert await _stop_live()
        await row.lapse()

        async def moved(*_args: Any, **_kwargs: Any) -> Any:
            raise CursorStale("another writer moved the cursor")

        real_stop_turn = claim_module.stop_turn_on
        for module in (turn_module, claim_module):
            row.monkeypatch.setattr(module, "stop_turn_on", moved)
        busy = await client.post("/api/studio/turn", json=studio_turn_body("hi"), headers=AUTH)
        assert busy.status_code == 409
        assert busy.json()["retry"] == "retry_after_delay"
        assert await _turn_statuses() == ["paused"]
        assert await _stop_live()
        for module in (turn_module, claim_module):
            row.monkeypatch.setattr(module, "stop_turn_on", real_stop_turn)
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi")), sent[0]


async def _stop_whose_claim_commits_as_the_lease_is_read(row: _Row):
    """`/cancel` finds no live lease while a `/turn` on this instance holds
    the lock, and that `/turn`'s claim commits before `/cancel` starts to
    wait: the wait sees the claim, and the Stop is recorded on it."""
    row.monkeypatch.setattr(cancel_module, "CANCEL_LOCK_WAIT_S", 1.0)
    app = await row.build(*card_parts(), resolver=_HangingResolver(), heartbeat_seconds=0.1)
    store = app.state.studio.store
    real_save, real_request = store.save, store.request_cancel
    entered, go, saved = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def held(*args: Any, **kwargs: Any) -> Any:
        if entered.is_set():
            return await real_save(*args, **kwargs)
        entered.set()
        await go.wait()
        result = await real_save(*args, **kwargs)
        saved.set()
        return result

    async def claimed_after_the_read(*args: Any, **kwargs: Any) -> bool:
        found = await real_request(*args, **kwargs)
        if not go.is_set():
            go.set()
            await saved.wait()
        return found

    store.save = held
    store.request_cancel = claimed_after_the_read
    async with app_client(app) as client:
        stream = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(entered.wait(), timeout=5)
        cancel = await post_stop(client)
        return await asyncio.wait_for(stream, timeout=5), cancel


async def _stop_in_after_commit_work(row: _Row):
    entered = asyncio.Event()
    real = turn_loop_module._Owed.run

    async def held(owed: Any) -> None:
        # Held once: the Stop cuts it, and the owed work then runs on.
        if not entered.is_set() and (await _turn_statuses())[-1] == "paused":
            entered.set()
            await asyncio.sleep(5)
        await real(owed)

    row.monkeypatch.setattr(turn_loop_module._Owed, "run", held)
    app = await row.build(*_plan())
    async with app_client(app) as client:
        stream = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        )
        await asyncio.wait_for(entered.wait(), timeout=5)
        cancel = await post_stop(client)
        return await asyncio.wait_for(stream, timeout=5), cancel


def _stop_before_the_release(message: str, *, contested: bool = False):
    """The Stop commits after the stream's last renewal and before its
    closing write. `contested`: before that write closes the turn under the
    lease, another instance's answer to the card is refused as busy."""

    async def scenario(row: _Row):
        script = (plain_text_part("Hello."),) if message == "hi" else _plan()
        app = await row.build(*script)
        store = app.state.studio.store
        sent: list[httpx2.Response] = []
        async with app_client(app) as client:
            real = store.close_segment
            other = build_app()

            async def stopped_first(*args: Any, **kwargs: Any) -> Any:
                if not sent:
                    sent.append(await post_stop(client))
                if contested:
                    plan_id = store.current(PRINCIPAL, CONVERSATION).pending
                    async with app_client(other) as other_client:
                        for interrupt_id in list(plan_id):
                            busy = await other_client.post(
                                "/api/studio/interrupt",
                                json=interrupt_body(interrupt_id, "approve"),
                                headers=AUTH,
                            )
                            assert busy.status_code == 409
                return await real(*args, **kwargs)

            store.close_segment = stopped_first
            frames = await stream_frames(client, "/api/studio/turn", studio_turn_body(message))
        return frames, sent[0]

    return scenario


async def _stop_whose_release_cannot_close_the_running_turn(row: _Row):
    """A node fails and its close is not written, so the turn is left
    running; the Stop commits before the closing write, and ending the
    turn's runs inside that write fails. The stream ends on the node's
    error frame alone, the lease lapses with the Stop live, and the next
    turn acts on it first."""

    class BrokenSurface(ScriptedSurface):
        async def call_tool(self, **kwargs: Any) -> ToolCallResult:
            raise RuntimeError("analysis-mcp went away")

    app = await row.build(
        *_plan(), plain_text_part("Hello."), tool_surface=BrokenSurface(), clock=True
    )
    studio = app.state.studio
    real_finish = studio.turns.finish

    async def finish_unwritten(cursor: Any, **kwargs: Any) -> Any:
        if kwargs.get("status") is TurnStatus.FAILED:
            raise ConnectionError("the database is unreachable")
        return await real_finish(cursor, **kwargs)

    end_unfinished = turn_store_module.end_unfinished
    failures = [RuntimeError("the run ledger is unreachable")]

    async def ends_once(*args: Any, **kwargs: Any) -> None:
        if failures:
            raise failures.pop()
        await end_unfinished(*args, **kwargs)

    row.monkeypatch.setattr(turn_store_module, "end_unfinished", ends_once)
    async with app_client(app) as client:
        plan = frame_of(
            await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks")),
            "plan.proposed",
        )
        studio.turns.finish = finish_unwritten
        real_close = studio.store.close_segment
        sent: list[httpx2.Response] = []

        async def stopped_first(*args: Any, **kwargs: Any) -> Any:
            if not sent:
                sent.append(await post_stop(client))
            return await real_close(*args, **kwargs)

        studio.store.close_segment = stopped_first
        stopped = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        # The closing write did not commit, so the turn stays open with its
        # Stop live, and the stream ends on the node's own error frame.
        assert stopped[-1]["error"]["error"] == "capability_unavailable"
        assert await _stop_live()
        await row.lapse()
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi")), sent[0]


async def _stop_whose_release_write_fails(row: _Row):
    """The Stop commits before the closing write, and that write never
    lands. The lease lapses with the Stop live, and the next turn acts on
    it first."""
    app = await row.build(*_plan(), plain_text_part("Hello."), clock=True)
    store = app.state.studio.store
    sent: list[httpx2.Response] = []
    async with app_client(app) as client:
        real_close = store.close_segment

        async def stop_then_fail(*args: Any, **kwargs: Any) -> Any:
            if not sent:
                sent.append(await post_stop(client))
                return SegmentClose.FAILED
            return await real_close(*args, **kwargs)

        store.close_segment = stop_then_fail
        await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert await _stop_live()
        await row.lapse()
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi")), sent[0]


def _stop_with_no_lease(running: bool):
    async def scenario(row: _Row):
        app = await row.build(*_plan())
        async with app_client(app) as client:
            frames = await stream_frames(
                client, "/api/studio/turn", studio_turn_body("q with forks")
            )
            if running:
                async with shared_engine().begin() as conn:
                    await conn.execute(
                        text(
                            "UPDATE turn_cursors SET status = 'running', pause_kind = NULL, "
                            "interrupt_id = NULL, pause_payload = NULL"
                        )
                    )
            return frames, await post_stop(client)

    return scenario


async def _stop_after_the_turn_ended(row: _Row):
    app = await row.build(plain_text_part("Hello."))
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))
        return frames, await post_stop(client)


async def _stop_before_the_claim_save(row: _Row):
    app = await row.build(*card_parts(), resolver=_HangingResolver(), heartbeat_seconds=0.1)
    store = app.state.studio.store
    real = store.claim_turn_lease
    entered, go = asyncio.Event(), asyncio.Event()

    async def held(*args: Any, **kwargs: Any) -> Any:
        if not entered.is_set():
            entered.set()
            await go.wait()
        return await real(*args, **kwargs)

    store.claim_turn_lease = held  # type: ignore[method-assign]
    async with app_client(app) as client:
        stream = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(entered.wait(), timeout=5)
        cancel_task = asyncio.ensure_future(post_stop(client))
        await asyncio.sleep(0.2)
        assert not cancel_task.done()  # it waits on the claim
        go.set()
        cancel = await asyncio.wait_for(cancel_task, timeout=5)
        return await asyncio.wait_for(stream, timeout=5), cancel


async def _stop_whose_claim_is_abandoned(row: _Row):
    """`/cancel` waits on an `/interrupt` that holds the lock, the Stop lands
    on the claim, and the `/interrupt` then abandons its claim (the pause
    moved). The Stop stays live, and the next turn acts on it first."""
    app = await row.build(*_plan(), plain_text_part("Hello."))
    studio = app.state.studio
    store = studio.store
    async with app_client(app) as client:
        plan = frame_of(
            await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks")),
            "plan.proposed",
        )
        real_save, real_open = store.save, studio.turns.open_cursor
        entered, go, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()
        opened = 0

        async def held_save(*args: Any, **kwargs: Any) -> Any:
            if not entered.is_set():
                entered.set()
                await go.wait()
                async with shared_engine().begin() as conn:
                    await conn.execute(text("UPDATE turn_cursors SET interrupt_id = 'int_moved'"))
            return await real_save(*args, **kwargs)

        async def open_after_the_stop(*args: Any, **kwargs: Any) -> Any:
            nonlocal opened
            opened += 1
            if opened == 2:
                await stopped.wait()
            return await real_open(*args, **kwargs)

        store.save = held_save
        studio.turns.open_cursor = open_after_the_stop
        answer = asyncio.ensure_future(
            client.post(
                "/api/studio/interrupt",
                json=interrupt_body(plan["interrupt_id"], "approve"),
                headers=AUTH,
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=5)
        cancel_task = asyncio.ensure_future(post_stop(client))
        await asyncio.sleep(0.2)
        assert not cancel_task.done()  # it waits on the claim
        go.set()
        cancel = await asyncio.wait_for(cancel_task, timeout=5)
        stopped.set()
        assert (await asyncio.wait_for(answer, timeout=5)).status_code == 409
        store.save, studio.turns.open_cursor = real_save, real_open
        assert await _stop_live()
        return await stream_frames(client, "/api/studio/turn", studio_turn_body("hi")), cancel


@pytest.mark.parametrize(
    ("scenario", "turns_after", "last_frame", "readers"),
    [
        pytest.param(
            _stop_while_a_node_runs,
            ["cancelled"],
            "cancelled",
            {"heartbeat": 1},
            id="lease-live-node-running",
        ),
        pytest.param(
            _stop_while_a_switch_runs(1),
            ["paused"],
            "plan.proposed",
            {"heartbeat": 1},
            id="lease-live-scope-armed-first-stop",
        ),
        pytest.param(
            _stop_while_a_switch_runs(2),
            ["cancelled"],
            "cancelled",
            {"heartbeat": 2},
            id="lease-live-scope-armed-second-stop",
        ),
        pytest.param(
            _second_stop_after_the_pause_write,
            ["cancelled"],
            "cancelled",
            {"heartbeat": 1, "release": 1},
            id="lease-live-scope-armed-second-stop-after-the-pause-write",
        ),
        pytest.param(
            _stop_taken_by_the_scope_then_the_client_leaves,
            ["cancelled", "done"],
            "done",
            {"heartbeat": 1, "release": 1},
            id="lease-live-scope-took-it-then-the-client-left",
        ),
        pytest.param(
            _stop_whose_pause_write_fails,
            ["failed"],
            "transient_unavailable",
            {"heartbeat": 1},
            id="lease-live-scope-took-it-pause-write-fails",
        ),
        pytest.param(
            _stop_in_after_commit_work,
            ["cancelled"],
            "cancelled",
            {"heartbeat": 1},
            id="lease-live-pause-committed-after-commit-work",
        ),
        pytest.param(
            _stop_before_the_release("q with forks"),
            ["cancelled"],
            "cancelled",
            {"release": 1},
            id="lease-live-segment-returned-paused",
        ),
        pytest.param(
            _stop_before_the_release("q with forks", contested=True),
            ["cancelled"],
            "cancelled",
            {"release": 1},
            id="lease-live-segment-returned-paused-another-claim-refused",
        ),
        pytest.param(
            _stop_before_the_release("hi"),
            ["done"],
            "done",
            {},
            id="lease-live-turn-closed",
        ),
        pytest.param(
            _stop_after_the_claim_before_the_abandon,
            ["abandoned", "cancelled"],
            "cancelled",
            {"heartbeat": 1},
            id="claim-committed-before-the-abandon",
        ),
        pytest.param(
            _stop_whose_release_cannot_close_the_running_turn,
            ["cancelled", "done"],
            "done",
            {"claim": 1},
            id="lease-kept-closing-fails-next-claim-acts",
        ),
        pytest.param(
            _stop_whose_release_write_fails,
            ["cancelled", "done"],
            "done",
            {"claim": 1},
            id="release-write-fails-next-claim-acts",
        ),
        pytest.param(
            _stop_whose_claimant_cannot_close_the_turn,
            ["cancelled", "done"],
            "done",
            {"claim": 1},
            id="claimant-close-refused-turn-refused-retry-acts",
        ),
        pytest.param(
            _stop_with_no_lease(running=False),
            ["cancelled"],
            "plan.proposed",
            {"cancel": 1},
            id="no-lease-turn-paused",
        ),
        pytest.param(
            _stop_with_no_lease(running=True),
            ["cancelled"],
            "plan.proposed",
            {"cancel": 1},
            id="no-lease-turn-left-running",
        ),
        pytest.param(
            _stop_after_the_turn_ended,
            ["done"],
            "done",
            {"cancel": 1},
            id="no-lease-no-open-turn",
        ),
        pytest.param(
            _stop_before_the_claim_save,
            ["cancelled"],
            "cancelled",
            {"heartbeat": 1},
            id="lock-held-before-the-claim-save",
        ),
        pytest.param(
            _stop_whose_claim_commits_as_the_lease_is_read,
            ["cancelled"],
            "cancelled",
            {"heartbeat": 1},
            id="lock-held-claim-commits-as-the-lease-is-read",
        ),
        pytest.param(
            _stop_whose_claim_is_abandoned,
            ["cancelled", "done"],
            "done",
            {"claim": 1},
            id="lock-held-claim-abandoned-next-claim-acts",
        ),
    ],
)
async def test_each_stop_is_read_by_exactly_one_party(
    monkeypatch: pytest.MonkeyPatch,
    scenario: Any,
    turns_after: list[str],
    last_frame: str,
    readers: dict[str, int],
) -> None:
    """One row per row of `/cancel`'s table: the Stop, posted through the
    route at the named point, is acted on by the party the row names, every
    turn ends as the row says, the last stream's last frame is the row's,
    and no Stop is left live."""
    row = _Row(monkeypatch)
    frames, cancel = await scenario(row)

    assert cancel.status_code == 204
    assert await _turn_statuses() == turns_after
    last = frames[-1]
    assert (last["error"]["error"] if last["event"] == "error" else last["event"]) == last_frame
    assert row.readers is not None
    assert row.readers.read() == readers
    assert not await _stop_live()
    if turns_after[0] == "cancelled" and "plan.proposed" in frame_events(frames):
        assert row.app is not None
        async with app_client(row.app) as client:
            plan = frame_of(frames, "plan.proposed")
            refused = await client.post(
                "/api/studio/interrupt",
                json=interrupt_body(plan["interrupt_id"], "approve"),
                headers=AUTH,
            )
        assert refused.status_code == 404
    if turns_after == ["paused"]:
        # The re-offered card is live: an approve of it runs the plan as it
        # stood before the switch.
        assert row.app is not None
        reoffered = frame_of(frames, "plan.proposed")
        async with app_client(row.app) as client:
            approved = await stream_frames(
                client,
                "/api/studio/interrupt",
                interrupt_body(reoffered["interrupt_id"], "approve"),
            )
        assert frame_events(approved)[-1] == "done"
        assert await _turn_statuses() == ["done"]


async def test_a_stop_that_lands_at_the_claim_save_closes_the_turn_and_the_retry_streams() -> None:
    """A Stop lands on the turn left paused after `/turn` found none live and
    before its claim save: the save refuses, `/turn` closes the paused turn
    `cancelled` under a claim of its own and answers a retryable 409, the
    stopped card's answer is refused, and the retried `/turn` streams."""
    app = build_app(*_plan(), plain_text_part("Hello."))
    store = app.state.studio.store
    real_claim = store.claim_turn_lease
    landed: list[bool] = []

    async def stop_lands_first(*args: Any, **kwargs: Any) -> Any:
        if not landed:
            # The claim of the second `/turn`.
            landed.append(True)
            async with shared_engine().begin() as conn:
                await conn.execute(text("UPDATE conversations SET lease_cancel = true"))
        return await real_claim(*args, **kwargs)

    async with app_client(app) as client:
        plan = frame_of(
            await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks")),
            "plan.proposed",
        )
        store.claim_turn_lease = stop_lands_first  # type: ignore[method-assign]
        refused = await client.post("/api/studio/turn", json=studio_turn_body("hi"), headers=AUTH)
        assert landed
        stopped = await _turn_statuses()
        answered = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "approve"),
            headers=AUTH,
        )
        retried = await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))

    assert refused.status_code == 409
    assert refused.json()["retry"] == "retry_after_delay"
    assert stopped == ["cancelled"]
    assert answered.status_code == 404
    assert frame_events(retried)[-1] == "done"
    assert await _turn_statuses() == ["cancelled", "done"]
    assert not await _stop_live()


async def test_a_cancel_whose_claim_loses_to_another_instance_records_the_stop_on_its_lease() -> (
    None
):
    """`/cancel` finds no live lease and claims to close the paused turn
    itself, but another instance claims the conversation first: `/cancel`
    decides again, finds that instance's live lease and records the Stop on
    it, so the 204 it answers names a Stop the lease's holder acts on."""
    app = build_app(*_plan())
    store = app.state.studio.store
    real_save = store.save
    other = StudioStore(shared_engine())

    async def another_claims_first(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stopping"):
            await other.load(PRINCIPAL, CONVERSATION)
            other.claim_segment(PRINCIPAL, CONVERSATION)
            await other.save(PRINCIPAL, CONVERSATION)
        return await real_save(*args, **kwargs)

    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        store.save = another_claims_first
        started = time.monotonic()
        cancel = await post_stop(client)
        elapsed = time.monotonic() - started

    assert cancel.status_code == 204
    # The winner's lease was there to record the Stop on, so no backoff ran.
    assert elapsed < turn_lines.retry_delays().__next__()
    async with shared_engine().connect() as conn:
        flagged = (await conn.execute(text("SELECT lease_cancel FROM conversations"))).scalar_one()
    assert flagged
    assert await _turn_statuses() == ["paused"]


@pytest.mark.parametrize("fails", ["write", "turn"], ids=["write-times-out", "turn-close-fails"])
async def test_a_closing_write_that_fails_under_a_stop_leaves_the_stop_for_the_next_claim(
    monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    """A Stop commits before the closing write of a stream paused on a plan,
    and that write fails: it times out on a row another connection holds,
    or closing the turn's cursor inside it fails. Nothing of it commits, so
    the stream ends on the transient frame, the turn's cursor stays paused
    with its Stop live, the record stays open with no pause stored to
    answer, and once the lease lapses
    the next `/turn` closes it `cancelled` before it streams."""
    clock = await StoreClock.start(shared_engine())
    store = StudioStore(shared_engine(), **clock.store_kwargs)
    app = build_app(*_plan(), plain_text_part("Hello."), store=store)
    real_close = store.close_segment
    real_finish_on = studio_store_module.finish_on
    sent: list[httpx2.Response] = []

    async def finish_on(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("status") is TurnStatus.CANCELLED and len(sent) == 1:
            raise ConnectionError("the database is unreachable")
        return await real_finish_on(*args, **kwargs)

    monkeypatch.setattr(studio_store_module, "finish_on", finish_on)
    async with app_client(app) as client:

        async def stopped_first(*args: Any, **kwargs: Any) -> SegmentClose:
            if sent:
                return await real_close(*args, **kwargs)
            sent.append(await post_stop(client))
            if fails == "turn":
                return await real_close(*args, **kwargs)
            async with shared_engine().begin() as conn:
                await conn.execute(text("SELECT id FROM conversations FOR UPDATE"))
                return await real_close(*args, timeout=0.3)

        store.close_segment = stopped_first  # type: ignore[method-assign]
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        sent.append(sent[0])
        live = await _stop_live()
        statuses = await _turn_statuses()
        stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
        assert stored is not None
        await clock.advance(segment.SEGMENT_TTL_S + 1)
        after = await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))

    assert sent[0].status_code == 204
    assert "plan.proposed" not in frame_events(frames)
    assert frame_of(frames, "error")["error"]["error"] == "transient_unavailable"
    assert live
    assert statuses == ["paused"]
    assert not stored.turn.recorded
    assert not stored.pending
    assert frame_events(after)[-1] == "done"
    assert await _turn_statuses() == ["cancelled", "done"]
    assert store.current(PRINCIPAL, CONVERSATION).turns[0]["error"] == "cancelled"
    assert not await _stop_live()


@pytest.mark.parametrize("fails", ["record", "turn"], ids=["record-save-fails", "turn-close-fails"])
async def test_a_cancel_whose_close_fails_answers_503_and_leaves_the_stop_live(
    fails: str,
) -> None:
    """`/cancel` finds no live lease on a paused turn, and the save of the
    turn's record or the close of its cursor, which share one transaction,
    fails: it answers a retryable 503, stores neither, and leaves a Stop
    live, so the next `/turn` closes the turn `cancelled` before it streams.
    The instance's live state changes only with a save that commits."""
    app = build_app(*_plan(), plain_text_part("Hello."))
    store = app.state.studio.store
    real_save, real_close = store.save, claim_module.stop_turn_on
    claimed = [False]

    async def save(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stopping"):
            claimed[0] = True
        elif fails == "record" and claimed[0]:
            claimed[0] = False
            raise ConnectionError("the database is unreachable")
        return await real_save(*args, **kwargs)

    async def close(*args: Any, **kwargs: Any) -> Any:
        if fails == "turn" and claimed[0]:
            claimed[0] = False
            raise ConnectionError("the database is unreachable")
        return await real_close(*args, **kwargs)

    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        store.save = save
        for module in (turn_module, claim_module):
            module.stop_turn_on = close
        try:
            refused = await post_stop(client)
        finally:
            store.save = real_save
            for module in (turn_module, claim_module):
                module.stop_turn_on = real_close
        held = bool(store.current(PRINCIPAL, CONVERSATION).pending)
        live = await _stop_live()
        statuses = await _turn_statuses()
        after = await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))

    assert refused.status_code == 503
    assert refused.json()["retry"] == "retry_after_delay"
    assert held
    assert live
    assert statuses == ["paused"]
    assert frame_events(after)[-1] == "done"
    assert await _turn_statuses() == ["cancelled", "done"]
    assert store.current(PRINCIPAL, CONVERSATION).turns[0]["error"] == "cancelled"


async def test_a_segment_left_unclosed_on_a_taken_stop_ends_its_stream_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A segment whose close on the Stop its `StopScope` took could not be
    written ends `unclosed` with no `TurnFailed`, the turn open with that
    Stop live: the stream still ends on a terminal `cancelled` frame."""

    async def unclosed(_store: Any, _lease: Any, cursor: Any, **_kwargs: Any) -> Any:
        return turn_loop_module.Segment(cursor=cursor, outcome=turn_loop_module.Outcome.UNCLOSED)

    monkeypatch.setattr(runner, "run_segment", unclosed)
    async with app_client(build_app()) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))

    assert frames[-1]["event"] == "error"
    assert frames[-1]["error"]["error"] == "cancelled"


class _HangingEditModel:
    """An Edit Card model whose call waits until it is cancelled."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.cancelled = False

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        raise AssertionError("unreachable")


async def test_a_stop_during_an_edit_card_stream_ends_it_cancelled_with_nothing_left_running() -> (
    None
):
    """The Edit Card stream opens no turn on the loop, so its claim leaves the
    conversation's turn index with no cursor. A Stop during it is live for
    that turn while the lease is: the stream's heartbeat ends it on a
    `cancelled` frame, the edit's model call is cancelled, the lease is
    released, no Stop is left live, and the next turn streams."""
    executor = ScriptedExecutor([*card_results(write_token=WRITE_TOKEN), described_view(), VIEW])
    edit_model = _HangingEditModel()
    app = build_app(
        *card_parts(),
        plain_text_part("Hello."),
        resolver=canned_search(),
        executor=executor,
        edit_model=edit_model,
        heartbeat_seconds=0.1,
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        stream = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", edit_body("rename it"))
        )
        await asyncio.wait_for(edit_model.entered.wait(), timeout=5)
        cancel = await post_stop(client)
        frames = await asyncio.wait_for(stream, timeout=5)
        lock = app.state.studio.store.lock_for(PRINCIPAL, CONVERSATION)
        async with shared_engine().connect() as conn:
            lease = (
                await conn.execute(text("SELECT lease_segment_id FROM conversations"))
            ).scalar_one()
        live = await _stop_live()
        after = await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))

    assert cancel.status_code == 204
    assert frame_events(frames)[-1] == "error"
    assert frame_of(frames, "error")["error"]["error"] == "cancelled"
    assert edit_model.cancelled
    assert not lock.locked()
    assert lease is None
    assert not live
    assert frame_events(after)[-1] == "done"
    assert await _turn_statuses() == ["done", "done"]


@pytest.mark.parametrize("stops", [1, 2], ids=["one-stop", "a-second-stop"])
async def test_a_stop_from_another_instance_stops_a_switch_and_a_second_ends_its_stream(
    monkeypatch: pytest.MonkeyPatch, stops: int
) -> None:
    """B POSTs `/cancel` while A's switch runs and the switch does not hear it:
    A's heartbeat reads B's durable flag as the Stop of the switch and keeps
    watching, so a second Stop from B ends A's stream with `cancelled`. One
    Stop alone lets the stream read on."""
    entered = asyncio.Event()
    finish = asyncio.Event()

    async def _revising(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        entered.set()
        await finish.wait()
        raise switch_module.SwitchFailedError("r", code="c")

    scopes: list[asyncio.Event] = []

    async def _deaf(_ctx: Any, revision: Any, **_kwargs: Any) -> dict[str, Any]:
        async with _ctx.stop.open() as stopped:
            scopes.append(stopped)
            return await revision

    monkeypatch.setattr(switch_module, "_switched_plan", _revising)
    monkeypatch.setattr(switch_module, "unless_stopped", _deaf)
    app_a = build_app(*_plan(), heartbeat_seconds=0.05)
    app_b = build_app()
    taken = _StopsTaken(app_a.state.studio.store)
    stop = {"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION}
    async with app_client(app_a) as client_a, app_client(app_b) as client_b:
        plan = await _plan_with_a_choice(app_a, client_a)
        resumed = asyncio.ensure_future(
            stream_frames(client_a, "/api/studio/interrupt", _switch_body(plan))
        )
        await asyncio.wait_for(entered.wait(), timeout=5)
        for sent in range(1, stops + 1):
            cancelled = await client_b.post("/api/studio/cancel", json=stop, headers=AUTH)
            assert cancelled.status_code == 204
            await taken.reach(sent)
        if stops == 1:
            await asyncio.wait_for(scopes[0].wait(), timeout=5)  # the scope took it
            finish.set()
        frames = await asyncio.wait_for(resumed, timeout=5)

    if stops == 1:
        assert frame_events(frames)[-1] == "plan.proposed"
        return
    assert frame_events(frames)[-1] == "error"
    assert frame_of(frames, "error")["error"]["error"] == "cancelled"


_SECTOR_LABELS = ("health (CRS 120)", "health and population", "population (CRS 130)")


@pytest.mark.parametrize(
    ("choice_id", "option_ids"),
    [
        pytest.param(_CHOICE_ID, ["sector:120", "sector:120+130", "sector:130"], id="scope-choice"),
        pytest.param(
            "decision/sector",
            [decision_option_id(label) for label in _SECTOR_LABELS],
            id="planner-decision",
        ),
    ],
)
async def test_an_approved_plan_names_what_a_choice_held_before_the_turns_first_switch(
    choice_id: str, option_ids: list[str]
) -> None:
    """Health counted as CRS 120, switched to CRS 120 and 130, then to CRS
    130, then approved: `plan.approved` names the choice by its id, as the
    card did (`decision/<slot>` for a planner decision), and CRS 120, the
    label on the card the first switch was made from, as what it changed
    from."""
    labels = dict(zip(option_ids, _SECTOR_LABELS, strict=True))

    async def _shows(app: FastAPI, interrupt_id: str, active: str) -> None:
        # The card the pause holds shows the sector choice holding `active`.
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        pending = conversation.pending[interrupt_id]
        decision = PlanDecision(
            id="scope_sector",
            question="Sector",
            chosen=labels[active],
            reason="",
            resolved_by="user",
            choice_id=choice_id,
            active_option_id=active,
            options=[
                PlanDecisionOption(option_id=option, label=label, status="available")
                for option, label in labels.items()
            ],
        )
        assert pending.card is not None
        pending.card = pending.card.model_copy(update={"decisions": [decision]})
        pending.choices = {
            choice_id: PendingChoice(
                active=active,
                options={
                    o: PendingOption(label=lb, status="available") for o, lb in labels.items()
                },
            )
        }
        await app.state.studio.store.save(PRINCIPAL, CONVERSATION)

    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    async with app_client(app) as client:
        card = frame_of(
            await stream_frames(client, "/api/studio/turn", studio_turn_body()), "plan.proposed"
        )
        await _shows(app, card["interrupt_id"], option_ids[0])
        for option in option_ids[1:]:
            frames = await stream_frames(
                client,
                "/api/studio/interrupt",
                _switch_body(card, choice_id=choice_id, option_id=option),
            )
            card = frame_of(frames, "plan.proposed")
            await _shows(app, card["interrupt_id"], option)
        approved = await stream_frames(
            client,
            "/api/studio/interrupt",
            {
                **interrupt_body(card["interrupt_id"], "approve"),
                "plan_revision": card["revision"],
            },
        )

    assert frame_of(approved, "plan.approved")["choices"] == [
        {
            "choice_id": choice_id,
            "question": "Sector",
            "chosen": "population (CRS 130)",
            "changed_from": "health (CRS 120)",
        }
    ]


async def test_an_amendment_drops_the_labels_the_turns_switches_kept() -> None:
    """An amendment drafts the plan again, possibly under the same
    requirement ids, so the next `plan.approved` names no `changed_from`
    the turn's switches kept before it."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    async with app_client(app) as client:
        plan = await _plan_with_a_choice(app, client)
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        conversation.turn.choice_baseline = {_CHOICE_ID: "health (CRS 120)"}
        await app.state.studio.store.save(PRINCIPAL, CONVERSATION)
        await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(plan["interrupt_id"], "amend", "use commitments"),
        )

    assert conversation.turn.choice_baseline == {}


async def test_a_switch_leaves_its_label_out_of_the_words_later_searches_send() -> None:
    """A switch to grant equivalents that changes nothing (the plan states
    no scope choice) stays in the turn's record, and a search after the plan
    runs sends the user's own words alone, so Search reads no basis the user
    did not state."""
    basis_id = "spec_" + "b" * 32 + ":measure_basis"
    basis = PendingChoice(
        active="measure_basis:gross",
        options={
            "measure_basis:gross": PendingOption(label="gross disbursements", status="available"),
            "measure_basis:grant_equivalent": PendingOption(
                label="grant equivalents", status="available"
            ),
        },
    )
    search = canned_search()
    app = build_app(
        *_plan("q with forks", search_call("aid"), plain_text_part("Done.")),
        resolver=search,
        tool_surface=ScriptedSurface(),
    )
    async with app_client(app) as client:
        plan = await _plan_with_a_choice(app, client, choices={basis_id: basis})
        switched = await stream_frames(
            client,
            "/api/studio/interrupt",
            _switch_body(plan, choice_id=basis_id, option_id="measure_basis:grant_equivalent"),
        )
        again = frame_of(switched, "plan.proposed")
        final = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(again["interrupt_id"], "approve")
        )

    assert frame_events(final)[-1] == "done"
    assert [call["context"].user_message for call in search.calls] == ["kenya oda 2023"]
    (record,) = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns
    assert record["user"] == "kenya oda 2023\n(then: count grant equivalents)"


def _first_answer_chip(scope: dict[str, Any], choice_id: str, option_id: str) -> dict[str, Any]:
    """A chip on the conversation's first answer, moving `scope`'s reading."""
    return {
        "choice_id": choice_id,
        "option_id": option_id,
        "turn": 1,
        "spec_id": scope["compiled"]["spec_id"],
    }


# The dataset US health aid to Africa's reading reads, which a chip edits.
_PIN = _hashed_scope()["compiled"]["spec_id"]


def _answer_of(part: Mapping[str, Any]) -> dict[str, Any]:
    """Route 4's answer holding `part` alone."""
    return {"status": part["status"], "release": "b" * 64, "parts": [dict(part)]}


def _scope_edit(body: Mapping[str, Any]) -> bool:
    """Whether the route 5 `body` is the edit a `get_data` scope stands for, a `set` of
    roles, facets or a window with what it clears."""
    edit_set = body.get("set") or {}
    return (
        bool(edit_set)
        and set(edit_set) <= {"roles", "facets", "window"}
        and set(body) <= {"base", "set", "clear"}
    )


class _CopyingApis:
    """dfo-apis' `/v2` routes for a turn whose fetches set a scope, which Studio reads
    from route 5's copy of the dataset under it (`read_as_stored`): `WindowCopies` stores
    and describes each copy, an edit setting only roles, facets or a window, and
    `search`, where given, answers every other call."""

    def __init__(self, search: SearchStub | None = None) -> None:
        self.search = search
        self.copies = WindowCopies()

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else {}
        path = request.url.path
        copy = (
            (request.method == "POST" and _scope_edit(body))
            or str(body.get("base")) in WINDOW_COPIES
            or path.removeprefix("/v2/datasets/") in WINDOW_COPIES
        )
        if copy or self.search is None:
            return await self.copies(request)
        return await self.search(request)


def _fetched(executor: ScriptedExecutor) -> list[dict[str, Any]]:
    """The arguments of each `get_data` call `executor` answered, a read of a copy under
    a scope stated as the fetch asked it, the dataset it copies under that scope."""
    return [as_asked(call["args"]) for call in executor.calls if call["tool"] == "get_data"]


def _chip_app(
    *script: types.Part,
    executor: Any = None,
    fetches: Sequence[Mapping[str, Any]] = ({},),
    searches: int = 1,
    refuse: bool = False,
) -> tuple[FastAPI, dict[str, Any], SearchStub]:
    """An app whose first turn searches US health aid to Africa, fetches it
    once per entry of `fetches` (each the fetch's `scope`, `stat_vars` or
    `breakdown`) and answers, then runs `script`; Search answers a chip moving
    its sector to CRS 120 and 130. The search finds health aid each of
    `searches` times it is called. With `refuse`, Search refuses the chip.
    Returns the app, the scope and the Search stub, which the turns reach as the
    process's dfo-apis client while `serving_apis` serves it."""
    scope = _hashed_scope()
    base, switched = switch_datasets(scope)
    # Unmade by any edit, the switched dataset leaves route 5 refusing the chip's edit
    # with `requested_option_unavailable`.
    search = SearchStub(
        [base, StubDataset(part=switched.part, definition=switched.definition)]
        if refuse
        else [base, switched]
    )
    app = build_app(
        search_call("health aid"),
        *(fetch_call(scope["compiled"]["spec_id"], **fetched) for fetched in fetches),
        plain_text_part("Health aid to Africa was this much."),
        *script,
        resolver=CannedSearch(*[_answer_of(base.part)] * searches),
        executor=executor,
        definition_surface=DataMcpDefinitions(search=search),
    )
    return app, scope, search


_TWO_YEARS = {"kind": "range", "from": 2015, "to": 2020}
# `_TWO_YEARS` as the read of a copy over it states its window (`as_asked`).
_TWO_YEARS_READ = {"kind": "range", "start_year": 2015, "end_year": 2020}


@pytest.mark.parametrize(
    "fetches",
    [
        pytest.param(
            [
                {
                    "edit": {
                        "set": {
                            "roles": {"recipient": ["country/GHA", "country/KEN"]},
                            "window": _TWO_YEARS,
                        }
                    },
                    "stat_vars": "sum",
                }
            ],
            id="places-and-years",
        ),
        pytest.param(
            [
                {"edit": {"set": {"roles": {"recipient": ["country/GHA"]}}}},
                {"edit": {"set": {"roles": {"recipient": ["country/KEN"]}}}},
            ],
            id="ghana-then-kenya",
        ),
        pytest.param(
            [
                {"edit": {"set": {"window": _TWO_YEARS}}},
                {"edit": {"set": {"window": {"kind": "latest"}}}},
            ],
            id="years-then-latest",
        ),
    ],
)
async def test_a_chip_fetches_the_switched_reading_narrowed_as_the_answer_fetched_it(
    fetches: list[dict[str, Any]],
) -> None:
    """The chip fetches the switched reading once for each way the answer
    fetched it, under that fetch's edit and with its reading, so it changes the
    sector alone. Route 5 copies the switched dataset under each edit the answer's
    fetches copied the answered one under."""
    executor = ScriptedExecutor()
    app, scope, search = _chip_app(
        plain_text_part("Now with population."), executor=executor, fetches=fetches
    )
    apis = _CopyingApis(search)
    sector = f"{_PIN}:sector"
    async with serving_apis(apis), app_client(app) as client:
        await stream_frames(
            client, "/api/studio/turn", studio_turn_body("health aid to Ghana and Kenya")
        )
        await stream_frames(
            client,
            "/api/studio/turn",
            chip_body(_first_answer_chip(scope, sector, "sector:120+130")),
        )

    calls = _fetched(executor)
    answer, chip = calls[: len(fetches)], calls[len(fetches) :]
    answered, switched = scope["compiled"]["spec_id"], _switched_answer(scope)[0]
    assert [c["spec_id"] for c in answer] == [answered] * len(fetches)
    assert [c["spec_id"] for c in chip] == [switched] * len(fetches)
    for asked, made, refetched in zip(fetches, answer, chip, strict=True):
        assert made.get("stat_vars") == refetched.get("stat_vars") == asked.get("stat_vars")
    assert [(body["base"], body["set"]) for body in apis.copies.posted] == [
        (dataset, fetched["edit"]["set"]) for dataset in (answered, switched) for fetched in fetches
    ]


async def test_a_chip_that_no_longer_applies_is_refused_with_its_constraint() -> None:
    """A chip whose choice no stored answer holds, or that is already on its
    option, is stale; an option the choice does not offer or Search cannot
    serve is unavailable. Each is a 422 before any stream, and a chip on a
    conversation the store never had is unknown."""
    app, scope, search = _chip_app()
    sector, basis = f"{_PIN}:sector", f"{_PIN}:measure_basis"
    cases = [
        ((f"{_PIN}:flow_scope", "flow_scope:inclusive"), "scope_choice_stale"),
        ((sector, "sector:120"), "scope_choice_stale"),
        ((sector, "sector:999"), "switch_option_unavailable"),
        ((basis, "measure_basis:net"), "switch_option_unavailable"),
    ]
    async with serving_apis(search), app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("health aid to Africa"))
        answers = [
            await client.post(
                "/api/studio/turn", json=chip_body(_first_answer_chip(scope, *pick)), headers=AUTH
            )
            for pick, _ in cases
        ]
        unknown = await client.post(
            "/api/studio/turn",
            json={
                **chip_body(_first_answer_chip(scope, sector, "sector:120+130")),
                "conversation_id": "conv_other",
            },
            headers=AUTH,
        )
        turns = len(app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns)

    assert [(r.status_code, r.json()["constraint_id"]) for r in answers] == [
        (422, constraint) for _, constraint in cases
    ]
    assert all(r.json()["pointer"] == "/apply_choice" and r.json()["detail"] for r in answers)
    assert unknown.status_code == 404
    assert search.posted == []
    assert turns == 1


async def test_a_chip_is_shown_applied_and_kept_and_each_step_is_recorded(
    otlp_spans: InMemorySpanExporter,
) -> None:
    """The first answer offers a chip per other option of its reading's
    choices. Clicking one applies it with no search and answers from the data
    it fetched, with the basis line; the turn after it, which moves nothing
    back, keeps it. The telemetry holds each step."""
    app, scope, search = _chip_app(
        plain_text_part("Now with population."), plain_text_part("Glad to help.")
    )
    async with serving_apis(search), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("health aid to Africa")
        )
        chips = frame_of(first, "suggestions")["items"]
        (chip,) = [c for c in chips if c["option_id"] == "sector:120+130"]
        applied = await stream_frames(client, "/api/studio/turn", chip_body(chip))
        await stream_frames(client, "/api/studio/turn", studio_turn_body("thanks"))
        turns = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns

    new_pin = _switched_answer(scope)[0]
    assert [(c["kind"], c["option_id"]) for c in chips] == [
        ("apply_choice", "sector:120+130"),
        ("apply_choice", "region:members_and_residuals"),
        ("apply_choice", "measure_basis:grant_equivalent"),
    ]
    assert chip == {
        "kind": "apply_choice",
        "label": "health (CRS 120) and population and reproductive health (CRS 130)",
        "choice_id": f"{_PIN}:sector",
        "option_id": "sector:120+130",
        "turn": 1,
        "spec_id": scope["compiled"]["spec_id"],
    }
    assert search.edited() == [{"base": _PIN, "options": ["sector:120+130"]}]
    assert len(app.state.model.requests) == 5  # search, fetch, answer; the chip; thanks
    text = frame_of(applied, "message.complete")["text"]
    assert text.startswith("Now with population.\n\nCounted as: ")
    assert turns[1]["user"] == "count " + chip["label"]
    assert turns[1]["applied_choice"]["spec_id"] == new_pin
    events = [event.name for span in otlp_spans.get_finished_spans() for event in span.events]
    assert [name for name in events if name.startswith("scope_choice.")] == [
        "scope_choice.chips_shown",
        "scope_choice.applied",
        "scope_choice.chips_shown",
        "scope_choice.kept",
    ]


def _count_datasets() -> list[StubDataset]:
    """Aid from France to Kenya's gross and net counts as dfo-apis holds them on `/v2`:
    each part names the count it reads and offers the other as a `measure` alternative
    on the `what` axis, a dataset of its own."""
    gross = FRANCE_KENYA["parts"][0]["spec"]["spec_id"]
    counts = {gross: "gross disbursements", FRANCE_KENYA_NET: "net disbursements"}
    held = []
    for dataset, label in counts.items():
        (other, other_label), *_ = [(o, lab) for o, lab in counts.items() if o != dataset]
        part = described_part(dataset, "aid from France to Kenya")
        part["names"] = [{"kind": "measure", "label": label, "node": "Aid", "origin": "served"}]
        part["alternatives"] = [
            {
                "relation": "measure",
                "axis": "what",
                "label": other_label,
                "dataset": {"id": other, "href": f"/v2/datasets/{other}"},
            }
        ]
        definition = identity_v2.made(
            shape={
                "measure": "amount",
                "population_type": "FinancialFlow",
                "slots": {"nettingBasis": label.split()[0].title()},
            },
            roles={"provider": ["country/FRA"], "recipient": ["country/KEN"]},
            facets={"provenance": "provenance/A"},
        )
        held.append(StubDataset(part=part, definition=definition))
    return held


def _count_chip_app(
    *script: types.Part, executor: ScriptedExecutor | None = None
) -> tuple[FastAPI, ScriptedExecutor, SearchStub]:
    """An app whose first turn searches aid from France to Kenya, which Search
    counts as gross disbursements and offers as net disbursements too, fetches
    it over two years and answers, then runs `script`, its calls answered by
    `executor`. Search describes each count on `/v2` (`_count_datasets`). Returns the app,
    the executor and the Search stub."""
    executor = executor or ScriptedExecutor()
    gross = FRANCE_KENYA["parts"][0]["spec"]["spec_id"]
    search = SearchStub(_count_datasets())
    app = build_app(
        search_call("aid"),
        fetch_call(gross, edit={"set": {"window": _TWO_YEARS}}),
        plain_text_part("France gave Kenya this much."),
        *script,
        resolver=CannedSearch(_answer_of(_count_datasets()[0].part)),
        executor=executor,
        definition_surface=DataMcpDefinitions(search=search),
    )
    return app, executor, search


async def test_a_count_chip_fetches_the_other_count_as_the_answer_fetched_it() -> None:
    """The answer counted gross disbursements and Search offered net ones, so
    its first chip switches the count. Clicking it fetches the net count's
    spec_id over the answer's years, describing that dataset on route 4 with no
    edit, and records the chip applied. The turn's reading is the
    net count, read as the gross count's other count. The same chip again is
    stale, since the part reads the net count. The net answer offers the
    gross count back, and clicking that reads the first spec_id again, with
    the definition the first search recorded, as the count Search elected.
    It offers net again, and a plan pinning it from the ledger states how it
    is counted, gross chosen beside net."""
    app, executor, search = _count_chip_app(
        plain_text_part("Net, it was less."), plain_text_part("Gross again.")
    )
    gross = FRANCE_KENYA["parts"][0]["spec"]["spec_id"]
    async with serving_apis(_CopyingApis(search)), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("aid from France to Kenya")
        )
        chip = frame_of(first, "suggestions")["items"][0]
        applied = await stream_frames(client, "/api/studio/turn", chip_body(chip))
        again = await client.post("/api/studio/turn", json=chip_body(chip), headers=AUTH)
        (back,) = frame_of(applied, "suggestions")["items"]
        returned = await stream_frames(client, "/api/studio/turn", chip_body(back))
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        turns = conversation.turns
        ledger = conversation.prior_ledger_state()

    assert chip == {
        "kind": "apply_choice",
        "label": "net disbursements",
        "choice_id": f"{gross}:count",
        "option_id": FRANCE_KENYA_NET,
        "turn": 1,
        "spec_id": gross,
    }
    assert search.described() == [FRANCE_KENYA_NET]
    assert search.edited() == []
    assert [(args["spec_id"], args["scope"]) for args in _fetched(executor)] == [
        (gross, {"window": _TWO_YEARS_READ}),
        (FRANCE_KENYA_NET, {"window": _TWO_YEARS_READ}),
        (gross, {"window": _TWO_YEARS_READ}),
    ]
    assert frame_of(applied, "message.complete")["text"].startswith("Net, it was less.")
    (reading,) = (SearchReading.model_validate(r) for r in turns[1]["readings"])
    assert (reading.spec_id, reading.other_count_of, reading.counted_as) == (
        FRANCE_KENYA_NET,
        gross,
        "net disbursements",
    )
    assert turns[1]["applied_choice"] == {
        "choice_id": f"{gross}:count",
        "option_id": FRANCE_KENYA_NET,
        "from_option_id": gross,
        "spec_id": FRANCE_KENYA_NET,
    }
    assert again.status_code == 422
    assert again.json()["constraint_id"] == "scope_choice_stale"
    assert back == {
        "kind": "apply_choice",
        "label": "gross disbursements",
        "choice_id": f"{FRANCE_KENYA_NET}:count",
        "option_id": gross,
        "turn": 2,
        "spec_id": FRANCE_KENYA_NET,
    }
    assert frame_of(returned, "message.complete")["text"].startswith("Gross again.")
    (reading,) = (SearchReading.model_validate(r) for r in turns[2]["readings"])
    assert (reading.spec_id, reading.other_count_of, reading.counted_as) == (
        gross,
        None,
        "gross disbursements",
    )
    assert turns[2]["applied_choice"]["spec_id"] == gross
    assert [
        (c["choice_id"], c["option_id"]) for c in frame_of(returned, "suggestions")["items"]
    ] == [(f"{gross}:count", FRANCE_KENYA_NET)]
    # A plan pinning gross from the ledger, with the block Search answers for it.
    gross_part = _count_datasets()[0].part
    pins = _pin_sources(
        [SearchReading.model_validate(r) for r in ledger["readings"]],
        [gross],
        blocks={gross: spec_block_view(gross_part)},
        earlier=(),
        warnings={},
    )
    assert (pins[gross].settled, pins[gross].other_count_of) == (True, None)
    choice = measure_choices(pins)[gross]
    assert (choice.options, choice.chosen) == (
        ("gross disbursements", "net disbursements"),
        "gross disbursements",
    )


class _RefusingOne(ScriptedExecutor):
    """A `ScriptedExecutor` whose `get_data` refuses `spec_id` as data-mcp
    refuses a fetch it cannot serve just now."""

    def __init__(self, spec_id: str) -> None:
        super().__init__()
        self.spec_id = spec_id

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        if tool == "get_data" and as_asked(args).get("spec_id") == self.spec_id:
            self.calls.append({"tool": tool, "args": args})
            return {
                "outcome": "refusal",
                "refusal": {
                    "code": "upstream_error",
                    "retry_mode": "retry_after_delay",
                    "message": "The data service did not answer.",
                },
            }
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def test_a_count_chip_back_to_a_count_with_no_definition_read_describes_it_again() -> None:
    """Route 6 does not serve the gross count's definition, so the first turn's record keeps
    no block of it: the chip back from the net count describes the gross dataset on route 4
    and fetches it."""
    app, executor, search = _count_chip_app(
        plain_text_part("Net, it was less."), plain_text_part("Gross again.")
    )
    gross = FRANCE_KENYA["parts"][0]["spec"]["spec_id"]
    copying = _CopyingApis(search)

    async def apis(request: httpx2.Request) -> httpx2.Response:
        if (request.method, request.url.path) == ("GET", f"/v2/datasets/{gross}"):
            return problem_response("service_unavailable")
        return await copying(request)

    async with serving_apis(apis), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("aid from France to Kenya")
        )
        chip = frame_of(first, "suggestions")["items"][0]
        applied = await stream_frames(client, "/api/studio/turn", chip_body(chip))
        (back,) = frame_of(applied, "suggestions")["items"]
        await stream_frames(client, "/api/studio/turn", chip_body(back))
        turns = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns

    assert search.described() == [FRANCE_KENYA_NET, gross]
    assert [args["spec_id"] for args in _fetched(executor)] == [gross, FRANCE_KENYA_NET, gross]
    assert turns[2]["applied_choice"]["spec_id"] == gross


async def test_a_count_chip_whose_fetch_is_refused_is_recorded_as_not_applied() -> None:
    """Clicking the net count's chip fetches it and data-mcp refuses the
    fetch: the chip is recorded as not applied and its step fails."""
    app, executor, search = _count_chip_app(
        plain_text_part("That could not be counted."), executor=_RefusingOne(FRANCE_KENYA_NET)
    )
    async with serving_apis(_CopyingApis(search)), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("aid from France to Kenya")
        )
        chip = frame_of(first, "suggestions")["items"][0]
        refused = await stream_frames(client, "/api/studio/turn", chip_body(chip))
        turns = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns

    assert chip["option_id"] == FRANCE_KENYA_NET
    fetched = [args["spec_id"] for args in _fetched(executor)]
    assert fetched[:2] == [FRANCE_KENYA["parts"][0]["spec"]["spec_id"], FRANCE_KENYA_NET]
    assert "spec_id" not in turns[1]["applied_choice"]
    steps = [
        frame
        for frame in refused
        if frame["event"] == "activity.step" and frame.get("tool") == "apply_choice"
    ]
    assert [step["status"] for step in steps][-1] == "failed"


async def test_an_answer_whose_other_count_was_refused_offers_that_count_chip() -> None:
    """The agent fetches the gross count, then the net count Search offered
    beside it, and data-mcp refuses the net fetch. The part still reads
    gross, so the answer offers the net count's chip on the gross spec_id."""
    gross = FRANCE_KENYA["parts"][0]["spec"]["spec_id"]
    search = SearchStub(_count_datasets())
    app = build_app(
        search_call("aid"),
        fetch_call(gross, edit={"set": {"window": _TWO_YEARS}}),
        fetch_call(FRANCE_KENYA_NET, edit={"set": {"window": _TWO_YEARS}}),
        plain_text_part("France gave Kenya this much, gross."),
        resolver=CannedSearch(_answer_of(_count_datasets()[0].part)),
        executor=_RefusingOne(FRANCE_KENYA_NET),
        definition_surface=DataMcpDefinitions(search=search),
    )
    async with serving_apis(_CopyingApis(search)), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("aid from France to Kenya")
        )
        turns = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns

    readings = [SearchReading.model_validate(r) for r in turns[0]["readings"]]
    assert [(r.spec_id, r.fetch is not None and r.fetch.refusal_code) for r in readings][-1] == (
        FRANCE_KENYA_NET,
        "upstream_error",
    )
    assert [(c["choice_id"], c["option_id"]) for c in frame_of(first, "suggestions")["items"]] == [
        (f"{gross}:count", FRANCE_KENYA_NET)
    ]


@pytest.mark.parametrize(
    ("pick", "constraint"),
    [
        ({"option_id": "spec_" + "e" * 32}, "switch_option_unavailable"),
        ({"spec_id": FRANCE_KENYA_NET}, "scope_choice_stale"),
        ({"option_id": FRANCE_KENYA["parts"][0]["spec"]["spec_id"]}, "scope_choice_stale"),
    ],
    ids=["count-not-offered", "another-reading", "own-count"],
)
async def test_a_count_chip_that_cannot_apply_is_refused_with_its_constraint(
    pick: dict[str, str], constraint: str
) -> None:
    """A count the part does not offer is unavailable. A chip naming a reading
    the choice is not on, or the count the part already reads, is stale. Each
    is a 422 before any stream, and Search is asked nothing."""
    app, _, search = _count_chip_app()
    async with serving_apis(_CopyingApis(search)), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("aid from France to Kenya")
        )
        chip = {**frame_of(first, "suggestions")["items"][0], **pick}
        refused = await client.post("/api/studio/turn", json=chip_body(chip), headers=AUTH)

    assert (refused.status_code, refused.json()["constraint_id"]) == (422, constraint)
    assert refused.json()["pointer"] == "/apply_choice"
    assert search.posted == []


async def test_a_chip_search_refuses_is_recorded_as_not_applied(
    otlp_spans: InMemorySpanExporter,
) -> None:
    """The turn keeps the chip it was asked to apply, and with no reading
    Search compiled for it, the chip is recorded as not applied."""
    app, _, search = _chip_app(plain_text_part("That could not be counted."), refuse=True)
    async with serving_apis(search), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("health aid to Africa")
        )
        (chip,) = [
            c for c in frame_of(first, "suggestions")["items"] if c["option_id"] == "sector:120+130"
        ]
        await stream_frames(client, "/api/studio/turn", chip_body(chip))
        turns = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns

    events = [event.name for span in otlp_spans.get_finished_spans() for event in span.events]
    assert search.edited() == [{"base": _PIN, "options": ["sector:120+130"]}]
    assert "spec_id" not in turns[1]["applied_choice"]
    assert "scope_choice.not_applied" in events
    assert "scope_choice.applied" not in events


async def test_a_chip_whose_fetch_is_refused_is_recorded_as_not_applied(
    otlp_spans: InMemorySpanExporter,
) -> None:
    """Search compiles the chip's reading and data-mcp refuses its fetch: the
    chip is recorded as not applied and its step fails."""
    executor = _RefusingOne(_switched_answer(_hashed_scope())[0])
    app, _, search = _chip_app(plain_text_part("That could not be counted."), executor=executor)
    async with serving_apis(search), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("health aid to Africa")
        )
        (chip,) = [
            c for c in frame_of(first, "suggestions")["items"] if c["option_id"] == "sector:120+130"
        ]
        refused = await stream_frames(client, "/api/studio/turn", chip_body(chip))
        turns = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns

    events = [event.name for span in otlp_spans.get_finished_spans() for event in span.events]
    assert search.edited() == [{"base": _PIN, "options": ["sector:120+130"]}]
    assert [call["args"]["spec_id"] for call in executor.calls if call["tool"] == "get_data"][
        -1
    ] == executor.spec_id
    assert "spec_id" not in turns[1]["applied_choice"]
    assert "scope_choice.not_applied" in events
    assert "scope_choice.applied" not in events
    steps = [
        frame
        for frame in refused
        if frame["event"] == "activity.step" and frame.get("tool") == "apply_choice"
    ]
    assert [step["status"] for step in steps][-1] == "failed"


async def test_a_chip_applies_only_on_the_answer_it_was_offered_with() -> None:
    """A chip on the Africa answer is stale once a newer answer, here the same
    question asked for Ghana, stands: it is refused 422 before any stream, and
    Search is asked nothing. The newer answer's own chip still applies."""
    pin = _hashed_scope()["compiled"]["spec_id"]
    app, scope, search = _chip_app(
        search_call("health aid"),
        fetch_call(pin),
        plain_text_part("Health aid to Ghana was this much."),
        plain_text_part("Now with population."),
        searches=2,
    )
    async with serving_apis(search), app_client(app) as client:
        africa = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("health aid to Africa")
        )
        ghana = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("health aid to Ghana")
        )
        old, new = (
            next(
                c
                for c in frame_of(frames, "suggestions")["items"]
                if c["option_id"] == "sector:120+130"
            )
            for frames in (africa, ghana)
        )
        refused = await client.post("/api/studio/turn", json=chip_body(old), headers=AUTH)
        applied = await stream_frames(client, "/api/studio/turn", chip_body(new))
        turns = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns

    assert (old["turn"], new["turn"]) == (1, 2)
    assert old["spec_id"] == new["spec_id"] == pin
    assert refused.status_code == 422
    assert refused.json()["constraint_id"] == "scope_choice_stale"
    assert refused.json()["pointer"] == "/apply_choice"
    assert search.edited() == [{"base": _PIN, "options": ["sector:120+130"]}]
    assert frame_events(applied)[-1] == "done"
    assert turns[2]["applied_choice"]["spec_id"] == _switched_answer(scope)[0]


async def test_a_chip_made_stale_between_its_check_and_the_claim_is_refused() -> None:
    """Another instance's turn answering anew between the chip's first check
    and the claim makes the chip stale: the check on the conversation
    reloaded under the claim refuses it 422, Search is asked nothing, no
    turn is recorded, and the claim is let go, so the next turn streams."""
    app_a, _, search_a = _chip_app(plain_text_part("Next."))
    app_b, _, search_b = _chip_app()
    store_a: StudioStore = app_a.state.studio.store
    real_claim = store_a.claim_turn_lease
    raced: list[list[dict[str, Any]]] = []
    async with app_client(app_a) as client_a, app_client(app_b) as client_b:
        africa = await stream_frames(
            client_a, "/api/studio/turn", studio_turn_body("health aid to Africa")
        )
        (chip,) = [
            c
            for c in frame_of(africa, "suggestions")["items"]
            if c["option_id"] == "sector:120+130"
        ]

        async def claim(*args: Any, **kwargs: Any) -> Any:
            if not raced:
                raced.append(
                    await stream_frames(
                        client_b, "/api/studio/turn", studio_turn_body("health aid to Ghana")
                    )
                )
            return await real_claim(*args, **kwargs)

        store_a.claim_turn_lease = claim
        refused = await client_a.post("/api/studio/turn", json=chip_body(chip), headers=AUTH)
        turns = [turn["user"] for turn in store_a.current(PRINCIPAL, CONVERSATION).turns]
        after = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("thanks"))

    assert frame_events(raced[0])[-1] == "done"
    assert refused.status_code == 422
    assert refused.json()["constraint_id"] == "scope_choice_stale"
    assert (len(search_a.posted), len(search_b.posted)) == (0, 0)
    assert turns == ["health aid to Africa", "health aid to Ghana"]
    assert frame_events(after)[-1] == "done"


async def test_a_chip_whose_reading_a_plan_card_switch_moved_is_refused() -> None:
    """The Africa answer stands as the latest answered turn, but a later turn
    paused on its plan and a switch on the card moved the chip's choice to a
    new reading: the chip would switch a reading the answer did not use, so it
    is refused 422 as stale. The switch moved the sector and the chip moves
    the region, an option the new reading still offers, so the reading alone
    marks the chip stale."""
    app, scope, search = _chip_app(*_plan())
    async with serving_apis(search), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("health aid to Africa")
        )
        (chip,) = [
            c
            for c in frame_of(first, "suggestions")["items"]
            if c["option_id"] == "region:members_and_residuals"
        ]
        paused = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        # The switch node stores the reading Search compiled for the switch on
        # the paused turn, as `store_search` writes it.
        conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        moved = copy.deepcopy(conversation.turns[0]["readings"][-1])
        moved["spec_id"] = _switched_answer(scope)[0]
        moved["choice_base"] = _PIN
        conversation.turn.readings = [*conversation.turn.readings, moved]
        await app.state.studio.store.save(PRINCIPAL, CONVERSATION)
        refused = await client.post("/api/studio/turn", json=chip_body(chip), headers=AUTH)

    assert "plan.proposed" in frame_events(paused)
    assert refused.status_code == 422
    assert refused.json()["constraint_id"] == "scope_choice_stale"
    assert search.posted == []


async def test_answers_to_a_plan_are_refused() -> None:
    async with app_client(build_app(*_plan())) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        response = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(
                plan["interrupt_id"], "approve", answers={"q1": {"kind": "skipped"}}
            ),
            headers=AUTH,
        )
    assert response.status_code == 422
    assert "a plan interrupt takes no answers" in response.json()["detail"]


async def test_adding_an_already_composed_component_mints_no_revision() -> None:
    executor = ScriptedExecutor()
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
    )
    async with app_client(app) as client:
        manifest = await _conversation_with_component(client)
        response = await client.post(
            "/api/studio/composition",
            json=mutation_body(manifest, [{"op": "add", "component_id": "cmp_01test0001"}]),
            headers=AUTH,
        )
    assert response.status_code == 200
    assert response.json()["revision"] == manifest["revision"]  # no spurious edit conflict


async def test_a_failing_operation_applies_nothing() -> None:
    """Transactional mutate: a valid pin followed by a missing remove leaves
    the manifest untouched (revision AND pinned state)."""
    executor = ScriptedExecutor()
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=executor,
    )
    async with app_client(app) as client:
        manifest = await _conversation_with_component(client)
        response = await client.post(
            "/api/studio/composition",
            json=mutation_body(
                manifest,
                [
                    {"op": "pin", "component_id": "cmp_01test0001"},
                    {"op": "remove", "component_id": "cmp_missing"},
                ],
            ),
            headers=AUTH,
        )
        assert response.status_code == 404
        # nothing applied: pin again from the SAME revision succeeds
        retry = await client.post(
            "/api/studio/composition",
            json=mutation_body(manifest, [{"op": "pin", "component_id": "cmp_01test0001"}]),
            headers=AUTH,
        )
    assert retry.status_code == 200
    assert retry.json()["revision"] == manifest["revision"] + 1


async def test_a_concurrent_turn_on_a_streaming_conversation_is_409() -> None:
    """The lock is taken eagerly in the route: a second request cannot slip
    past the guard while the first is still streaming."""
    resolver = _HangingResolver()
    app = build_app(*card_parts(), resolver=resolver)
    async with app_client(app) as client:
        stream_task = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(resolver.entered.wait(), timeout=5)
        second = await client.post("/api/studio/turn", json=studio_turn_body("again"), headers=AUTH)
        assert second.status_code == 409
        cancel = await client.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
        assert cancel.status_code == 204
        await asyncio.wait_for(stream_task, timeout=5)


async def test_the_lock_is_held_from_the_route_not_from_the_first_frame() -> None:
    """Eagerness itself, which the route test above cannot see: a second
    acquisition is refused before any stream has started, and only for the
    conversation that holds the lock."""
    store = StudioStore(shared_engine())

    first = await acquire_or_conflict(store, "u_a", CONVERSATION)
    assert isinstance(first, LockHold)
    assert first.lock.locked()

    second = await acquire_or_conflict(store, "u_a", CONVERSATION)
    assert isinstance(second, JSONResponse)
    assert second.status_code == 409
    assert json.loads(second.body)["error"] == "transient_unavailable"

    other = await acquire_or_conflict(store, "u_a", "conv_01test0009")
    assert isinstance(other, LockHold)
    assert other.lock is not first.lock

    first.release()
    third = await acquire_or_conflict(store, "u_a", CONVERSATION)
    assert isinstance(third, LockHold) and third.lock is first.lock


# --- conversation history: turn records and digest ----------------------------


async def test_turn_two_receives_the_conversation_digest() -> None:
    app = build_app(*card_parts(), resolver=canned_search())
    async with app_client(app) as client:
        await _conversation_with_component(client)
        await stream_frames(client, "/api/studio/turn", studio_turn_body("now the same for Uganda"))

    requests = _model(app).requests
    label = "Earlier turns in this conversation"
    assert _digest(requests[0], label) is None  # turn 1: no history yet
    history = _digest(requests[-1], label)
    assert history is not None
    assert history["total_turns"] == 1
    (record,) = history["turns"]
    assert record["user"] == "kenya oda 2023"
    assert record["cards"] == [
        {
            "component_id": "cmp_01test0001",
            "type": "stat_card",
            "title": "Aid to Kenya",
            "action": "created",
        }
    ]


async def test_a_plain_answer_is_kept_in_history() -> None:
    app = build_app(plain_text_part("Hello. Ask me about aid."))
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))
        await stream_frames(client, "/api/studio/turn", studio_turn_body("aid to Kenya"))

    assert frame_events(frames)[-1] == "done"
    texts = [(f["event"], f["text"]) for f in frames if f["event"].startswith("message.")]
    assert texts == [
        ("message.delta", "Hello. Ask me about aid."),
        ("message.complete", "Hello. Ask me about aid."),
    ]
    history = _digest(_model(app).requests[-1], "Earlier turns in this conversation")
    assert history is not None
    (record,) = history["turns"]
    assert record == {"user": "hi", "assistant": "Hello. Ask me about aid."}


async def test_a_failed_turn_is_recorded_with_its_error() -> None:
    class BrokenSurface(ScriptedSurface):
        async def call_tool(self, **kwargs: Any) -> ToolCallResult:
            raise RuntimeError("analysis-mcp went away")

    store = StudioStore(
        shared_engine(),
    )
    app = build_app(*_plan(), tool_surface=BrokenSurface(), store=store)
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q that dies"))
        plan = frame_of(first, "plan.proposed")
        frames = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        assert frames[-1]["event"] == "error"

    conversation = store.current(PRINCIPAL, CONVERSATION)
    (record,) = conversation.turns
    assert record["user"] == "q that dies"
    # A surface that raises is a defect, which the same turn meets again.
    assert record["error"] == "capability_unavailable"


@pytest.mark.parametrize("then", ["cancel", "turn"])
async def test_a_failed_turn_whose_close_was_not_written_is_closed_by_its_closing_write(
    then: str,
) -> None:
    """A node fails and its close cannot be written: the client gets the
    node's error frame, and the conversation's record of the turn holds
    that error. The stream's closing write commits that record and closes
    the cursor `failed` in the same transaction, so a later Stop or turn
    finds no open turn and leaves record and cursor as they are."""

    class BrokenSurface(ScriptedSurface):
        async def call_tool(self, **kwargs: Any) -> ToolCallResult:
            raise RuntimeError("analysis-mcp went away")

    store = StudioStore(shared_engine())
    app = build_app(*_plan(), plain_text_part("Hello."), tool_surface=BrokenSurface(), store=store)
    turns = app.state.studio.turns
    real_finish = turns.finish

    async def finish_unwritten(cursor: Any, **kwargs: Any) -> Any:
        if kwargs.get("status") is TurnStatus.FAILED:
            raise ConnectionError("the database is unreachable")
        return await real_finish(cursor, **kwargs)

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q that dies"))
        plan = frame_of(first, "plan.proposed")
        turns.finish = finish_unwritten
        frames = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        assert frames[-1]["event"] == "error"
        assert frames[-1]["error"]["error"] == "capability_unavailable"
        (shown,) = store.current(PRINCIPAL, CONVERSATION).turns
        assert await turns.open_cursor(PRINCIPAL, CONVERSATION) is None
        assert await _turn_statuses() == ["failed"]

        if then == "cancel":
            cancel = await client.post(
                "/api/studio/cancel",
                json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
                headers=AUTH,
            )
            assert cancel.status_code == 204
        else:
            assert (
                frame_events(
                    await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))
                )[-1]
                == "done"
            )

    (record, *_) = (await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)).turns
    assert record == shown
    assert record["user"] == "q that dies"
    assert record["error"] == "capability_unavailable"
    assert record["assistant"] == frames[-1]["error"]["detail"]
    assert (await _turn_statuses())[0] == "failed"


def test_the_conversation_digest_is_bounded() -> None:
    state = ConversationState(conversation_id=CONVERSATION)
    for index in range(12):
        state.turns.append({"user": f"question {index}", "assistant": "a" * 400})

    digest = state.conversation_digest_state()

    assert digest is not None
    assert digest["total_turns"] == 12
    assert len(digest["turns"]) == 10  # newest window
    assert digest["turns"][0]["user"] == "question 2"
    assert all(len(turn["assistant"]) <= 280 for turn in digest["turns"][:-1])
    assert digest["turns"][-1]["assistant"] == "a" * 400  # the previous answer, whole
    assert len(json.dumps(digest["turns"])) <= 5_000


# --- recorder isolation and terminal-path records ------------------------------


async def test_two_streaming_conversations_keep_their_steps_apart() -> None:
    """Through the routes: both conversations sit inside their fetch at the
    same moment, and each stream still reports only its own call. Each
    conversation's agent fetches without a search, so the shared script
    serves both whichever asks first."""
    both_inside = asyncio.Barrier(2)

    class MeetingExecutor(ScriptedExecutor):
        async def __call__(
            self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
        ) -> dict[str, Any]:
            if tool != "get_data":
                return await super().__call__(tool=tool, args=args)
            conversation = current_conversation_id.get()
            self.calls.append({"tool": tool, "conversation": conversation})
            await both_inside.wait()
            return {
                "outcome": "ok",
                "frame_refs": [REF_A],
                "summary": f"fetched for {conversation}",
            }

    executor = MeetingExecutor()
    app = build_app(
        fetch_call(SPEC_A),
        fetch_call(SPEC_A),
        plain_text_part("Kenya."),
        plain_text_part("Uganda."),
        executor=executor,
    )
    other = "conv_01test0002"
    async with app_client(app) as client:
        frames_a, frames_b = await asyncio.wait_for(
            asyncio.gather(
                stream_frames(client, "/api/studio/turn", studio_turn_body("kenya oda 2023")),
                stream_frames(
                    client,
                    "/api/studio/turn",
                    {**studio_turn_body("uganda oda 2023"), "conversation_id": other},
                ),
            ),
            timeout=10,
        )

    mine, theirs = f"{PRINCIPAL}/{CONVERSATION}", f"{PRINCIPAL}/{other}"
    fetched = [call["conversation"] for call in executor.calls if call["tool"] == "get_data"]
    assert sorted(fetched) == [mine, theirs]

    def fetch_details(frames: list[dict[str, Any]]) -> list[str]:
        return [
            f["detail"]
            for f in frames
            if f["event"] == "activity.step"
            and f.get("tool") == "fetch"
            and f["status"] == "complete"
        ]

    assert fetch_details(frames_a) == [f"fetched for {mine}"]
    assert fetch_details(frames_b) == [f"fetched for {theirs}"]
    assert frame_events(frames_a)[-1] == "done"
    assert frame_events(frames_b)[-1] == "done"


@pytest.mark.usefixtures("in_a_segment")
async def test_the_recorder_keeps_concurrent_conversations_apart() -> None:
    async def executor(
        *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        return {"outcome": "ok", "frame_refs": []}

    recorder = RecordingExecutor(
        executor,
        store=StudioStore(
            shared_engine(),
        ),
    )
    current_conversation_id.set("u_a/conv_a")
    await recorder(tool="get_data", args={"n": 1})
    current_conversation_id.set("u_b/conv_b")
    await recorder(tool="get_data", args={"n": 2})
    current_conversation_id.set("u_a/conv_a")
    await recorder(tool="get_data", args={"n": 3})

    a_records = recorder.drain("u_a/conv_a")
    assert [record.args["n"] for record in a_records] == [1, 3]
    # B's record survives A's drain and comes out only for B.
    b_records = recorder.drain("u_b/conv_b")
    assert [record.args["n"] for record in b_records] == [2]
    assert recorder.drain("u_a/conv_a") == []


@pytest.mark.usefixtures("in_a_segment")
async def test_the_recorder_closes_a_call_that_raises_or_is_cancelled_as_a_failed_step() -> None:
    started = asyncio.Event()

    async def executor(
        *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        if args["n"] == 1:
            raise RuntimeError("transport closed")
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    recorder = RecordingExecutor(
        executor,
        store=StudioStore(
            shared_engine(),
        ),
    )
    current_conversation_id.set("u_a/conv_a")
    with pytest.raises(RuntimeError):
        await recorder(tool="get_data", args={"n": 1})
    task = asyncio.create_task(recorder(tool="get_data", args={"n": 2}))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    records = recorder.drain("u_a/conv_a")
    assert [(record.result["outcome"], record.result["refusal"]["code"]) for record in records] == [
        ("refusal", HarnessCode.RAISED),
        ("refusal", "cancelled"),
    ]
    # Both are codes the failure table classes, and the exception stays in
    # the message.
    assert all(record.result["refusal"]["code"] in FAILURE_CLASS for record in records)
    assert "RuntimeError" in records[0].result["refusal"]["message"]


async def test_a_rejected_plan_turn_is_recorded() -> None:
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(*_plan(), store=store)
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(frames, "plan.proposed")
        resumed = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
        )
        assert resumed[-1]["event"] == "done"

    (record,) = store.current(PRINCIPAL, CONVERSATION).turns
    assert record["user"] == "q with forks"
    assert "rejected" in record["assistant"].lower()
    assert "error" not in record


class _RecordingPlanner(ScriptedPlannerModel):
    """`ScriptedPlannerModel`, keeping the prior plan and restart flag of each call."""

    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, Any] | None, bool]] = []

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((kwargs.get("prior_plan"), bool(kwargs.get("restart"))))
        return await super().__call__(**kwargs)


@pytest.mark.parametrize(
    ("legacy", "submission", "cause"),
    [
        (bound_refs_as_a_map, True, "bound_refs_map"),
        (whole_over_the_sector, True, "sector_whole"),
        (rolling_past_the_data, False, "rolling_past_data"),
    ],
    ids=["bound refs as a map", "sector whole", "rolling past the data"],
)
async def test_a_conversation_whose_legacy_plans_are_retired_plans_afresh_with_its_history(
    legacy: Callable[[dict[str, Any]], dict[str, Any]], submission: bool, cause: str
) -> None:
    """A conversation an earlier release stored, its turn's plan run and the plan
    in a form this release refuses, is retired
    (`harness.db.retire_legacy_plans`) and loaded by another instance. The
    question asked again is planned from no prior plan, and the plan runs. The
    closed turn's record stays."""
    app = build_app(*_plan("q with forks", *_charts_the_plan()), tool_surface=ScriptedSurface())
    async with app_client(app) as client:
        first = await _paused_plan(client)
        ran = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(first["interrupt_id"], "approve")
        )
        assert frame_events(ran)[-1] == "done"
    await store_legacy(shared_engine(), legacy, submission=submission)
    out = io.StringIO()
    retired = await retire_legacy_plans.run(
        shared_engine(), mode=Mode.APPLY, expect={cause: 1}, out=out
    )
    summary = json.loads(out.getvalue().splitlines()[-1])
    # The scripted executor stores no run, so the turn's state holds the plan.
    assert (retired, summary["retired"]) == (0, {"turn_cursors.state": 1})
    stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    history = copy.deepcopy(stored.turns)

    planner = _RecordingPlanner()
    other = build_app(
        *_plan("q with forks", *_charts_the_plan()),
        planner=planner,
        tool_surface=ScriptedSurface(),
        store=StudioStore(shared_engine()),
    )
    async with app_client(other) as client:
        card = await _paused_plan(client)
        done = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(card["interrupt_id"], "approve")
        )

    assert planner.calls == [(None, False)]
    assert frame_events(done)[-1] == "done"
    loaded = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert loaded is not None
    assert loaded.turns[: len(history)] == history
    assert [turn["user"] for turn in loaded.turns] == ["q with forks", "q with forks"]


async def test_an_amendment_reaches_the_turn_record() -> None:
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(
        *_plan(),
        tool_surface=ScriptedSurface(),
        store=store,
    )
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(frames, "plan.proposed")
        amended = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(plan["interrupt_id"], "amend", "only since 2015"),
        )
        replan = frame_of(amended, "plan.proposed")
        final = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(replan["interrupt_id"], "approve")
        )
        assert final[-1]["event"] == "done"

    (record,) = store.current(PRINCIPAL, CONVERSATION).turns
    assert "only since 2015" in record["user"]


async def test_a_superseded_pause_is_recorded_as_abandoned(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(*_plan(), store=store)
    with caplog.at_level(logging.INFO, logger="harness.turn.conversation.store"):
        async with app_client(app) as client:
            paused = await stream_frames(
                client, "/api/studio/turn", studio_turn_body("q with forks")
            )
            assert paused[-1]["event"] == "plan.proposed"
            paused_live = store.current(PRINCIPAL, CONVERSATION)
            assert paused_live is not None
            paused_trace_id = paused_live.trace_id
            # The paused turn's cursor holds a plan record, which the record
            # that closes the turn keeps.
            async with shared_engine().begin() as conn:
                await conn.execute(
                    text(
                        "UPDATE turn_cursors SET state = CAST("
                        "CAST(state AS jsonb) || CAST(:records AS jsonb) AS json)"
                    ),
                    {"records": json.dumps({ORCHESTRATOR_PLAN_RECORDS_KEY: [{"plan": 1}]})},
                )
            # A fresh turn supersedes the pause; the abandoned turn must not
            # vanish from history.
            second = await stream_frames(
                client, "/api/studio/turn", studio_turn_body("aid to kenya, quickly")
            )
            assert second[-1]["event"] == "done"

    records = store.current(PRINCIPAL, CONVERSATION).turns
    assert [record["user"] for record in records] == ["q with forks", "aid to kenya, quickly"]
    assert records[0]["error"] == "abandoned"
    assert records[0]["plans"] == [{"plan": 1}]
    assert "error" not in records[1]
    abandoned = [line for line in _turn_log_lines(caplog) if line["error"] == "abandoned"]
    assert [line["trace_id"] for line in abandoned] == [paused_trace_id]


async def test_a_replacement_turn_whose_save_fails_leaves_the_pause_answerable() -> None:
    """The save that begins a new turn over a paused one fails after the
    paused turn's close was written in it: nothing of the new turn or the
    close is stored, so the plan the paused turn holds still approves."""
    app = build_app(*_plan("q with forks", *_charts_the_plan()), tool_surface=ScriptedSurface())
    store: StudioStore = app.state.studio.store
    real_save = store.save
    failed: list[bool] = []

    async def save(*args: Any, **kwargs: Any) -> None:
        if kwargs.get("seq_reserved") is not None and not failed:
            failed.append(True)
            alongside = kwargs.get("alongside")

            async def failing(conn: Any, pk: int) -> None:
                if alongside is not None:
                    await alongside(conn, pk)
                raise ConnectionResetError("the begin-turn save did not reach the database")

            kwargs["alongside"] = failing
        return await real_save(*args, **kwargs)

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        store.save = save  # type: ignore[method-assign]
        with pytest.raises(ConnectionResetError):
            await client.post(
                "/api/studio/turn", json=studio_turn_body("something else"), headers=AUTH
            )
        approved = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        turns = store.current(PRINCIPAL, CONVERSATION).turns

    assert failed == [True]
    assert frame_events(approved)[-1] == "done"
    assert [(turn["user"], turn.get("error")) for turn in turns] == [("q with forks", None)]


async def test_a_recreated_edit_card_reaches_the_turn_record() -> None:
    class TypeSwitchEdit:
        async def __call__(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "text": "Changed it to a bar chart.",
                "patch": None,
                "recreate": {
                    "type": "bar_chart",
                    "title": "Aid to Kenya",
                    "select": {"stat_var": "dcid:Aid"},
                },
            }

    rebuilt = {**COMPONENT, "component_id": "cmp_01test0002", "type": "bar_chart"}
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=ScriptedExecutor(
            [
                *card_results(),
                {
                    "outcome": "ok",
                    "frame_refs": [],
                    "component_body": {"stored_intent": STORED_INTENT},
                },
                VIEW,
                {"outcome": "ok", "frame_refs": [], "component": rebuilt},
            ]
        ),
        store=store,
        edit_model=TypeSwitchEdit(),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        body = studio_turn_body("make it a bar chart")
        body["component_ref"] = {
            "component_id": "cmp_01test0001",
            "revision": 1,
            "intent": "edit",
        }
        frames = await stream_frames(client, "/api/studio/turn", body)
        assert frame_of(frames, "component.created")["component_id"] == "cmp_01test0002"
    records = store.current(PRINCIPAL, CONVERSATION).turns
    assert records[-1]["cards"] == [
        {
            "component_id": "cmp_01test0002",
            "type": "bar_chart",
            "title": "Aid to Kenya",
            "action": "recreated",
            # No lineage was recorded, so whether its data holds projections is not known.
            "projected": None,
            "specs": [SPEC_A],
        }
    ]


# CRS 2025 partly reported, drawn by a card, as its freshness lists it. A `/v2` run
# names no source and no reported share, so neither the card nor its line names them.
_PARTIAL_HELD = {"status": "partial", "start": "2025", "end": "2025", "served": True}
_PARTIAL_HELD_LINE = "2025 is partly reported. The newest complete year is 2024."
# The run a turn's card entry records for it, reached by the card.
_PARTIAL_RUN = {
    **_PARTIAL_HELD,
    "source_name": None,
    "share": None,
    "basis": None,
    "against": None,
    "source": "dfo/crs",
    "reached": True,
}


# The lineage of a card drawn from a CRS frame of 2018 to 2025 that served
# its partly reported 2025, as `harness.studio.clients.executor` returns it beside the card.
_PARTIAL_LINEAGE = CardLineage(
    component_id="cmp_01test0001",
    frame=(SPEC_A, "v1"),
    lineage=(
        ProvenanceInput(
            SPEC_A,
            "v1",
            version_result(
                version_facts(
                    dataset=SPEC_A,
                    version="cv_" + "e" * 32,
                    citation=[{"source": "OECD CRS"}],
                    coverage={
                        "rows": 10,
                        "from": 2018,
                        "to": 2025,
                        "held_back_runs": [
                            {
                                "start_year": 2025,
                                "end_year": 2025,
                                "partial": True,
                                "served": True,
                                "source": "dfo/crs",
                            }
                        ],
                    },
                )
            ),
        ),
    ),
)


def _drawing_partial(component: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """`component`, changed by `changes`, with a freshness listing CRS's
    partly reported 2025 as drawn."""
    provenance = component["provenance"]
    freshness = {**provenance["freshness"], "partial_period": True, "held": [_PARTIAL_HELD]}
    return {**component, **changes, "provenance": {**provenance, "freshness": freshness}}


@pytest.mark.parametrize("patched", [False, True], ids=["rebuilt", "revised"])
async def test_an_edited_card_drawing_a_partial_year_says_so_and_records_its_runs(
    patched: bool,
) -> None:
    """A card edit that rebuilds or revises a card drawing CRS's partly
    reported 2025 closes on the sentence a turn drawing it closes on, kept
    apart from the answer as the turn's `held_line`, and the turn record
    keeps the card's runs."""
    if patched:
        component = _drawing_partial(
            COMPONENT,
            revision=2,
            fact_summary={**COMPONENT["fact_summary"], "revision": 2},
        )
        reply = {"text": "Renamed the card.", "patch": {"title": "Aid"}, "recreate": None}
        results = [
            *card_results(write_token=WRITE_TOKEN),
            described_view(),
            VIEW,
            {
                "outcome": "ok",
                "frame_refs": [],
                "component": component,
                CARD_LINEAGE_KEY: _PARTIAL_LINEAGE,
            },
        ]
    else:
        component = _drawing_partial(COMPONENT, component_id="cmp_01test0002", type="bar_chart")
        reply = {
            "text": "Done -- the card was rebuilt with your change.",
            "patch": None,
            "recreate": {
                "type": "bar_chart",
                "title": "Aid to Kenya",
                "select": {"stat_var": "dcid:Aid"},
            },
        }
        results = [
            *card_results(),
            {
                "outcome": "ok",
                "frame_refs": [],
                "component_body": {"stored_intent": STORED_INTENT},
            },
            VIEW,
            {
                "outcome": "ok",
                "frame_refs": [],
                "component": component,
                CARD_LINEAGE_KEY: _PARTIAL_LINEAGE,
            },
        ]
    store = StudioStore(shared_engine())
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=ScriptedExecutor(results),
        store=store,
        edit_model=ScriptedEditModel(reply),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("change it"))

    assert (
        frame_of(frames, "message.complete")["text"] == f"{reply['text']}\n\n{_PARTIAL_HELD_LINE}"
    )
    turn = store.current(PRINCIPAL, CONVERSATION).turns[-1]
    assert (turn["assistant"], turn["held_line"]) == (reply["text"], _PARTIAL_HELD_LINE)
    (card,) = turn["cards"]
    assert set(card) - {"component_id", "type", "title", "action", "window"} == {"runs", "specs"}
    assert card["runs"] == [_PARTIAL_RUN]
    assert card["specs"] == [SPEC_A]


@pytest.mark.parametrize(
    ("patch", "said"),
    [
        pytest.param({"title": "Aid"}, False, id="title"),
        pytest.param({"window": {"start": "2020", "end": "2025"}}, True, id="window"),
    ],
)
async def test_an_edit_says_the_held_line_only_when_it_changes_what_the_card_reads(
    patch: dict[str, Any], said: bool
) -> None:
    """A card drew CRS's partly reported 2025 and its turn said so. Renaming
    it reads no data and keeps its runs, so the edit closes on its reply
    alone, and changing its window says the line again."""
    drawn = _drawing_partial(COMPONENT)
    component = _drawing_partial(
        COMPONENT, revision=2, fact_summary={**COMPONENT["fact_summary"], "revision": 2}
    )
    reply = {"text": "Done.", "patch": patch, "recreate": None}
    results = [
        *card_results(drawn, write_token=WRITE_TOKEN, **{CARD_LINEAGE_KEY: _PARTIAL_LINEAGE}),
        described_view(),
        VIEW,
        {
            "outcome": "ok",
            "frame_refs": [],
            "component": component,
            CARD_LINEAGE_KEY: _PARTIAL_LINEAGE,
        },
    ]
    store = StudioStore(shared_engine())
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=ScriptedExecutor(results),
        store=store,
        edit_model=ScriptedEditModel(reply),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        frames = await stream_frames(client, "/api/studio/turn", edit_body("change it"))

    held = f"\n\n{_PARTIAL_HELD_LINE}" if said else ""
    assert frame_of(frames, "message.complete")["text"] == f"Done.{held}"
    turn = store.current(PRINCIPAL, CONVERSATION).turns[-1]
    assert turn.get("held_line") == (_PARTIAL_HELD_LINE if said else None)
    (card,) = turn["cards"]
    assert card["runs"] == [_PARTIAL_RUN]


async def test_a_recreated_edit_cards_resolved_window_reaches_the_turn_record() -> None:
    """The rebuilt card's own resolved span (`fact_summary.window`) rides
    its `turn.components` entry into `conversation.turns`, the same way
    `land_component` attaches `window` off the digest entry's `time`, so a
    card last touched through the Edit Card route still feeds
    `ConversationState.anaphor_window`."""

    class TypeSwitchEdit:
        async def __call__(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "text": "Changed it to a bar chart.",
                "patch": None,
                "recreate": {
                    "type": "bar_chart",
                    "title": "Aid to Kenya",
                    "select": {"stat_var": "dcid:Aid"},
                },
            }

    rebuilt = {
        **COMPONENT,
        "component_id": "cmp_01test0002",
        "type": "bar_chart",
        "fact_summary": {
            **COMPONENT["fact_summary"],
            "window": {"start": "2018", "end": "2024"},
        },
    }
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=ScriptedExecutor(
            [
                *card_results(),
                {
                    "outcome": "ok",
                    "frame_refs": [],
                    "component_body": {"stored_intent": STORED_INTENT},
                },
                VIEW,
                {"outcome": "ok", "frame_refs": [], "component": rebuilt},
            ]
        ),
        store=store,
        edit_model=TypeSwitchEdit(),
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        body = studio_turn_body("make it a bar chart")
        body["component_ref"] = {
            "component_id": "cmp_01test0001",
            "revision": 1,
            "intent": "edit",
        }
        frames = await stream_frames(client, "/api/studio/turn", body)
        assert frame_of(frames, "component.created")["component_id"] == "cmp_01test0002"
    records = store.current(PRINCIPAL, CONVERSATION).turns
    assert records[-1]["cards"] == [
        {
            "component_id": "cmp_01test0002",
            "type": "bar_chart",
            "title": "Aid to Kenya",
            "action": "recreated",
            "window": "2018-2024",
            # No lineage was recorded, so whether its data holds projections is not known.
            "projected": None,
            "specs": [SPEC_A],
        }
    ]


# --- the cards one chart call lands, end to end -------------------------------


async def test_a_component_missing_fact_summary_never_lands(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An `ok` write whose component fails the `component.created` wire
    contract (here, a missing `fact_summary`) is refused like any other
    unusable write. No frame announces it and the canvas is unchanged."""
    missing = {key: value for key, value in COMPONENT.items() if key != "fact_summary"}
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(
        *card_parts(),
        resolver=canned_search(),
        executor=ScriptedExecutor(card_results(missing)),
        store=store,
    )
    with caplog.at_level("ERROR", logger="harness.studio.translate.translator"):
        async with app_client(app) as client:
            frames = await stream_frames(client, "/api/studio/turn", studio_turn_body())

    assert frame_events(frames)[-1] == "done"
    assert "component.created" not in frame_events(frames)
    assert "composition" not in frame_of(frames, "done")
    assert store.current(PRINCIPAL, CONVERSATION).composition is None
    unreadable = [r for r in caplog.records if "fails the component contract" in r.getMessage()]
    assert len(unreadable) == 1
    assert "fact_summary" in unreadable[0].getMessage()


class _WritesUntil(ScriptedExecutor):
    """`ScriptedExecutor` over two `_card` turns, the second drawing two
    charts: its first write lands `cmp_01test0002`, and the conversation's
    third write -- the second turn's second -- runs `third_write` instead
    of answering."""

    def __init__(self, third_write: Callable[[], Any]) -> None:
        super().__init__(
            [
                *card_results(),
                *card_results({**COMPONENT, "component_id": "cmp_01test0002"}),
            ]
        )
        self._third_write = third_write
        self.writes = 0

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        if tool == "write_component":
            self.writes += 1
            if self.writes == 3:
                await self._third_write()
        return await super().__call__(tool=tool, args=args)


async def _hang() -> None:
    await asyncio.Event().wait()


async def _reset() -> None:
    raise RuntimeError("presentation-mcp connection reset")


async def test_first_write_ok_then_cancellation_before_drain_leaves_the_canvas_unchanged() -> None:
    """A cancel that lands while a chart call's second write hangs kills the
    turn before the call returns. No event follows, so
    `harness.studio.translate.translator`'s `_component_frames` does not run for either
    write, and neither the first write's already-returned component nor the
    second lands. `harness.studio.runner._close_work` drops
    both undrained records with the turn. The canvas is exactly what the
    first turn left it, with no card landed partway through the second."""
    store = StudioStore(
        shared_engine(),
    )
    executor = _WritesUntil(_hang)
    app = build_app(
        *card_parts(),
        *card_parts(charts=2),
        resolver=canned_search(2),
        executor=executor,
        store=store,
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        before = [b.component_id for b in store.current(PRINCIPAL, CONVERSATION).composition.blocks]

        resume = asyncio.ensure_future(
            stream_frames(
                client, "/api/studio/turn", studio_turn_body("add Guatemala to the chart")
            )
        )

        async def _wait_for_the_hang() -> None:
            while executor.writes < 3:  # first write returned, second hanging
                await asyncio.sleep(0.01)

        await asyncio.wait_for(_wait_for_the_hang(), timeout=5)
        cancel = await client.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
        cancelled = await asyncio.wait_for(resume, timeout=5)

    assert cancel.status_code == 204
    assert frame_of(cancelled, "error")["error"]["error"] == "cancelled"
    assert "component.created" not in frame_events(cancelled)
    after = [b.component_id for b in store.current(PRINCIPAL, CONVERSATION).composition.blocks]
    assert after == before == ["cmp_01test0001"]


async def test_a_chart_stored_as_a_card_the_harness_cannot_read_fails_its_line() -> None:
    """`make_charts` draws nothing for a card the executor refused as unreadable,
    and the recorded write that stored it ends the turn's line as a failed step
    with the `stored_card_unreadable` sentence: no `produced`, no component
    frame, and no canvas update."""
    executor = ScriptedExecutor(
        [*card_results()[:2], _unreadable_refusal()],
        strict=True,
    )
    app = build_app(*card_parts(), resolver=canned_search(), executor=executor)
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body())

    events = frame_events(frames)
    assert events[-1] == "done"
    assert "error" not in events
    assert "component.created" not in events
    (line,) = [
        f for f in frames if f["event"] == "activity.step" and f.get("tool") == "write_component"
    ]
    assert line["status"] == "failed"
    assert line.get("produced") is None
    assert line["detail"] == classed_sentence("stored_card_unreadable", "do_not_retry")
    assert "composition.updated" not in events


async def test_first_write_ok_then_second_write_raises_still_announces_what_actually_landed() -> (
    None
):
    """`make_charts` answers a write that raised as a chart it could not draw
    and draws nothing after it, so the turn goes on. The first write's card
    is announced (`component.created` plus `composition.updated`) and lands
    for real: the server's own composition is exactly what the client was
    told. The second write, which never returned, produces no frame and
    never reaches the canvas."""
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(
        *card_parts(),
        *card_parts(charts=2),
        resolver=canned_search(2),
        executor=_WritesUntil(_reset),
        store=store,
    )
    async with app_client(app) as client:
        await _conversation_with_component(client)
        second = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("add Guatemala to the chart")
        )

    assert frame_events(second)[-1] == "done"
    created = [frame for frame in second if frame["event"] == "component.created"]
    # Exactly the first write's card -- the second, which raised, never
    # produced a component to announce.
    assert [frame["component_id"] for frame in created] == ["cmp_01test0002"]
    announced_manifest = frame_of(second, "composition.updated")["manifest"]
    server_blocks = store.current(PRINCIPAL, CONVERSATION).composition.blocks
    assert [b["component_id"] for b in announced_manifest["blocks"]] == [
        b.component_id for b in server_blocks
    ]
    assert [b.component_id for b in server_blocks] == ["cmp_01test0001", "cmp_01test0002"]


# --- cross-instance: two StudioRunners over one shared database service ----


async def test_a_plan_paused_on_one_instance_is_approved_and_continued_on_another() -> None:
    """A pauses on the plan. B, a separate `StudioRunner` and `StudioStore`
    that never built this plan, answers `/interrupt` and completes the
    turn, restoring the plan's step labels into its own `RecordingSurface`
    from the ledger's `harness.turn.conversation.pending.PendingInterrupt.step_labels` before
    resuming. A
    stale approve on B first gets back the card A sent, read from the
    ledger. A second `/turn` on B then continues the same conversation: the turn
    index advances past what A claimed, and the digest carries A's turn."""
    app_a = build_app(
        *_plan(),
        tool_surface=ScriptedSurface(),
    )
    # B's own model answers only after the hand-back: `/interrupt` resumes
    # the turn A's own `/turn` already started, on the conversation
    # A created, so B never sees the first turn's question.
    app_b = build_app(tool_surface=ScriptedSurface())

    async with app_client(app_a) as client_a, app_client(app_b) as client_b:
        first = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        assert app_b.state.studio.surface_recorder.step_labels(f"{PRINCIPAL}/{CONVERSATION}") == {}
        stale = await client_b.post(
            "/api/studio/interrupt",
            json={**interrupt_body(plan["interrupt_id"], "approve"), "plan_revision": "0" * 64},
            headers=AUTH,
        )
        assert stale.status_code == 409
        assert stale.json()["current_plan"] == plan

        resumed = await stream_frames(
            client_b, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        assert frame_events(resumed)[-1] == "done"
        # B names the plan steps' Activity lines with the plan card's labels.
        assert app_b.state.studio.surface_recorder.step_labels(f"{PRINCIPAL}/{CONVERSATION}") == {
            step["id"]: step["label"] for step in plan["steps"]
        }
        # and links each line to the card step it runs for.
        assert app_b.state.studio.surface_recorder._card_steps[f"{PRINCIPAL}/{CONVERSATION}"] == {
            step["id"]: step["id"] for step in plan["steps"]
        }
        lines = [frame["label"] for frame in resumed if frame["event"] == "activity.step"]
        assert plan["steps"][0]["label"] in lines

        second = await stream_frames(
            client_b, "/api/studio/turn", studio_turn_body("a follow-up question")
        )

    assert frame_events(second)[-1] == "done"
    state = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert state is not None
    assert state.turn_index == 2
    digest = state.conversation_digest_state()
    assert digest is not None
    assert digest["total_turns"] == 2


async def test_a_double_approve_across_two_instances_gives_one_success_and_one_409() -> None:
    """A and B both hold the same plan pause and both answer `/interrupt`
    approve. B's own save is held back (`delayed_save`) until after A's has
    already committed, reproducing the actual race: both loaded the pending
    entry before either wrote. B's save then finds the ledger has moved and
    loses cleanly with a 409, rather than resuming its own segment of a
    turn A has already finished."""
    app_a = build_app(
        *_plan(),
        tool_surface=ScriptedSurface(),
    )
    app_b = build_app(
        *_plan(),
        tool_surface=ScriptedSurface(),
    )

    b_ready = asyncio.Event()
    a_committed = asyncio.Event()
    real_save = app_b.state.studio.store.save

    async def delayed_save(*args: Any, **kwargs: Any) -> None:
        b_ready.set()
        await a_committed.wait()
        await real_save(*args, **kwargs)

    async with app_client(app_a) as client_a, app_client(app_b) as client_b:
        first = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")

        app_b.state.studio.store.save = delayed_save
        task_b = asyncio.ensure_future(
            client_b.post(
                "/api/studio/interrupt",
                json=interrupt_body(plan["interrupt_id"], "approve"),
                headers=AUTH,
            )
        )
        await asyncio.wait_for(b_ready.wait(), timeout=5)

        resumed_a = await stream_frames(
            client_a, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        assert frame_events(resumed_a)[-1] == "done"

        a_committed.set()
        response_b = await asyncio.wait_for(task_b, timeout=5)

    assert response_b.status_code == 409
    assert response_b.json()["error"] == "transient_unavailable"


async def test_two_instances_racing_the_first_turn_on_a_brand_new_conversation_both_complete() -> (
    None
):
    """A and B both get the first-ever `/turn` for a never-before-seen
    conversation id at nearly the same time. B's own `store.create` is
    delayed until after A's create-and-claim has already committed, so B's
    `create` raises `ConversationExists`. B must load what A created and
    continue to its own claim, which advances the turn index it just loaded,
    rather than answering a bare 500."""
    app_a = build_app()
    app_b = build_app()

    a_committed = asyncio.Event()
    real_create = app_b.state.studio.store.create

    async def delayed_create(*args: Any, **kwargs: Any) -> Any:
        await a_committed.wait()
        return await real_create(*args, **kwargs)

    app_b.state.studio.store.create = delayed_create

    async with app_client(app_a) as client_a, app_client(app_b) as client_b:
        task_b = asyncio.ensure_future(
            stream_frames(client_b, "/api/studio/turn", studio_turn_body("b"))
        )
        await asyncio.sleep(0)  # let B's request reach the delayed create and start waiting

        first_a = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("a"))
        assert frame_events(first_a)[-1] == "done"

        a_committed.set()
        second_b = await asyncio.wait_for(task_b, timeout=5)

    assert frame_events(second_b)[-1] == "done"
    state = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert state is not None
    assert state.turn_index == 2


async def test_a_composition_edit_on_one_instance_survives_a_concurrent_turns_release() -> None:
    """B's `/composition` pins A's first turn's card while A's SECOND turn
    is still writing its own new one, mid-stream, before A's release. A's
    release finds the ledger has moved (B's pin) and replays A's own
    recorded append onto B's freshly pinned manifest instead of overwriting
    it with A's own stale copy -- B's edit survives."""
    app_b = build_app()

    async with app_client(app_b) as client_b:
        executor = _PinsTheFirstCardFromB(client_b)
        app_a = build_app(
            *card_parts(),
            *card_parts(),
            resolver=canned_search(2),
            executor=executor,
        )
        async with app_client(app_a) as client_a:
            executor.first_manifest = await _conversation_with_component(client_a)
            second = await stream_frames(
                client_a, "/api/studio/turn", studio_turn_body("now for Uganda")
            )
            assert frame_events(second)[-1] == "done"

    reloaded = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None
    blocks = reloaded.composition.blocks
    assert [b.component_id for b in blocks] == ["cmp_01test0001", "cmp_01test0002"]
    assert blocks[0].pinned is True


class _PinsTheFirstCardFromB(ScriptedExecutor):
    """`ScriptedExecutor` over two `_card` turns, the second landing
    `cmp_01test0002`. Its second write, the second turn's, first pins
    the first turn's card (`first_manifest`) through `client_b`, another
    instance, as a concurrent `/composition` call would."""

    def __init__(self, client_b: httpx2.AsyncClient) -> None:
        super().__init__(
            [
                *card_results(),
                *card_results({**COMPONENT, "component_id": "cmp_01test0002"}),
            ]
        )
        self._client_b = client_b
        self.first_manifest: dict[str, Any] = {}
        self.writes = 0

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        if tool == "write_component":
            self.writes += 1
            if self.writes == 2:
                response = await self._client_b.post(
                    "/api/studio/composition",
                    json=mutation_body(
                        self.first_manifest,
                        [
                            {
                                "op": "pin",
                                "component_id": self.first_manifest["blocks"][0]["component_id"],
                            }
                        ],
                    ),
                    headers=AUTH,
                )
                assert response.status_code == 200, response.text
        return await super().__call__(tool=tool, args=args)


async def test_ledger_at_turn_n_with_no_stream_running_lets_the_next_turn_succeed() -> None:
    """A conversation whose ledger holds a completed turn n, with its
    per-turn session `#t{n}` still existing, is idle rather than mid-claim:
    the next `/turn` claims n+1 and succeeds, on a SECOND instance that
    never saw the first."""
    app_a = build_app()
    app_b = build_app()

    async with app_client(app_a) as client_a:
        first = await stream_frames(client_a, "/api/studio/turn", studio_turn_body("first"))
    assert frame_events(first)[-1] == "done"

    async with app_client(app_b) as client_b:
        second = await stream_frames(client_b, "/api/studio/turn", studio_turn_body("second"))
    assert frame_events(second)[-1] == "done"

    state = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert state is not None
    assert state.turn_index == 2


# --- the segment lease wired into the routes --------------------------------


async def test_a_turn_from_another_instance_while_a_streams_is_409_with_retry_after() -> None:
    """B's `/turn` arrives on a separate instance while A's segment is still
    live: the ledger's lease, not A's process-local lock, answers with the
    existing 409, carrying the segment's own remaining TTL as
    `retry_after_seconds`."""
    resolver = _HangingResolver()
    app_a = build_app(*card_parts(), resolver=resolver)
    app_b = build_app()

    async with app_client(app_a) as client_a, app_client(app_b) as client_b:
        stream_task = asyncio.ensure_future(
            stream_frames(client_a, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(resolver.entered.wait(), timeout=5)

        second = await client_b.post(
            "/api/studio/turn", json=studio_turn_body("again"), headers=AUTH
        )

        cancel = await client_a.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
        assert cancel.status_code == 204
        await asyncio.wait_for(stream_task, timeout=5)

    assert second.status_code == 409
    body = second.json()
    assert body["error"] == "transient_unavailable"
    assert 0 < body["retry_after_seconds"] <= segment.SEGMENT_TTL_S


async def test_a_stalled_segments_expiry_lets_another_instance_take_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's segment expires (an injected clock, so the test does not wait
    out the real TTL) while A's stream is still open: B's `/turn` claims
    the conversation and completes, and A's own next heartbeat renewal
    finds itself fenced out, ending A's stream with a stream-fatal
    `transient_unavailable` error rather than `done`. A's renewals stall
    until B's turn is done: a heartbeat that renews first would keep A's
    segment alive, which is not the stalled instance this test is about."""
    clock = await StoreClock.start(shared_engine())
    store_a = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    stalled = asyncio.Event()
    renew_a = store_a.renew

    async def stalled_renew(*args: Any, **kwargs: Any) -> Any:
        await stalled.wait()
        return await renew_a(*args, **kwargs)

    monkeypatch.setattr(store_a, "renew", stalled_renew)
    store_b = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )
    resolver = _HangingResolver()
    app_a = build_app(*card_parts(), resolver=resolver, store=store_a, heartbeat_seconds=0.05)
    app_b = build_app(
        store=store_b,
    )

    async with app_client(app_a) as client_a, app_client(app_b) as client_b:
        stream_task_a = asyncio.ensure_future(
            stream_frames(client_a, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(resolver.entered.wait(), timeout=5)

        await clock.advance(segment.SEGMENT_TTL_S + 1)  # A's segment has expired

        second_b = await stream_frames(client_b, "/api/studio/turn", studio_turn_body("from b"))
        assert frame_events(second_b)[-1] == "done"
        stalled.set()

        frames_a = await asyncio.wait_for(stream_task_a, timeout=5)

    assert frame_events(frames_a)[-1] == "error"
    assert frame_of(frames_a, "error")["error"]["error"] == "transient_unavailable"
    assert "done" not in frame_events(frames_a)


@pytest.mark.parametrize("claim_takes", [0, 13], ids=["prompt-claim", "slow-claim"])
async def test_a_heartbeat_that_cannot_renew_ends_the_stream_once_its_clock_passes_the_deadline(
    monkeypatch: pytest.MonkeyPatch, claim_takes: float
) -> None:
    """`renew` raises on every call: the stream stays open, retried every
    heartbeat interval, for as long as the store's instance clock reads
    before 10 seconds short of a TTL past the load the claim's lease expiry
    was dated from. Moving that clock past the deadline, with no real time
    elapsed, is what ends the stream with a stream-fatal `segment_lost`
    error. A claim whose turn takes `claim_takes` seconds to open
    starts its heartbeat later and keeps the same deadline, since the lease
    expires on the same date."""
    clock = await StoreClock.start(shared_engine())
    loaded_at = clock.at
    store = StudioStore(
        shared_engine(),
        **clock.store_kwargs,
    )

    async def _renew_always_fails(*_args: Any, **_kwargs: Any) -> str:
        raise RuntimeError("renewal unavailable")

    monkeypatch.setattr(store, "renew", _renew_always_fails)
    resolver = _HangingResolver()
    app = build_app(*card_parts(), resolver=resolver, store=store, heartbeat_seconds=0.05)
    real_open_turn = turn_module.open_turn_on

    async def slow_open_turn(*args: Any, **kwargs: Any) -> Any:
        await clock.advance(claim_takes)
        return await real_open_turn(*args, **kwargs)

    monkeypatch.setattr(turn_module, "open_turn_on", slow_open_turn)

    async with app_client(app) as client:
        stream_task = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(resolver.entered.wait(), timeout=5)
        state = store.current(PRINCIPAL, CONVERSATION)
        assert state is not None and state.segment is not None
        deadline = loaded_at + segment.SEGMENT_TTL_S - 10

        await clock.set(deadline - 1)
        await asyncio.sleep(0.2)  # several heartbeat ticks, clock still short of the deadline
        assert not stream_task.done()

        await clock.set(deadline + 1)
        frames = await asyncio.wait_for(stream_task, timeout=5)

    assert frame_events(frames)[-1] == "error"
    assert frame_of(frames, "error")["error"]["error"] == "transient_unavailable"
    assert "done" not in frame_events(frames)
    assert state.turn.recorded is False  # the turn stays as stored for a retry


async def test_cancel_from_another_instance_stops_the_live_stream_within_a_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B, which has never loaded this conversation, POSTs `/cancel`: with no
    local armed event to signal, it falls to `request_cancel`, which finds
    A's live segment and flags it durably. A's next heartbeat renewal (the
    interval shrunk here so the test does not wait out the real one) picks
    the flag up and ends A's stream the same way a same-instance Stop
    does."""
    resolver = _HangingResolver()
    app_a = build_app(*card_parts(), resolver=resolver, heartbeat_seconds=0.05)
    app_b = build_app()

    async with app_client(app_a) as client_a, app_client(app_b) as client_b:
        stream_task = asyncio.ensure_future(
            stream_frames(client_a, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(resolver.entered.wait(), timeout=5)

        cancel = await client_b.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
        assert cancel.status_code == 204

        frames = await asyncio.wait_for(stream_task, timeout=5)

    assert frame_events(frames)[-1] == "error"
    assert frame_of(frames, "error")["error"]["error"] == "cancelled"
    assert "done" not in frame_events(frames)


async def test_composition_after_a_heartbeat_renewal_still_sees_a_remote_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's heartbeat renews its live segment, which leaves
    `entry.state.composition` alone, before B writes the canvas on another
    instance. A's own `/composition` call afterwards must still see B's write
    and build on it: `mutate_composition` always reads the stored canvas, so
    A's live one never stands in for what the store holds."""
    resolver = _HangingResolver()
    app_a = build_app(*card_parts(), resolver=resolver, heartbeat_seconds=0.05)

    async with app_client(app_a) as client_a:
        stream_task = asyncio.ensure_future(
            stream_frames(client_a, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(resolver.entered.wait(), timeout=5)

        state_a = app_a.state.studio.store.current(PRINCIPAL, CONVERSATION)
        segment_id = state_a.segment.id
        first_expires_at = state_a.segment.expires_at

        async def _renewed() -> None:
            while state_a.segment is None or state_a.segment.expires_at == first_expires_at:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(_renewed(), timeout=5)
        assert state_a.segment.id == segment_id  # renewed, not taken over

        store_b = StudioStore(
            shared_engine(),
        )
        await store_b.load(PRINCIPAL, CONVERSATION)
        block = CompositionBlock(
            component_id="cmp_from_b", revision=1, type=ComponentType.LINE_CHART, title="B"
        )
        await store_b.mutate_composition(
            PRINCIPAL,
            CONVERSATION,
            lambda manifest, _components: studio_state_module.next_manifest(
                manifest, [block], actor=CompositionActor.USER
            ),
        )

        response = await client_a.post(
            "/api/studio/composition",
            json={
                "kind": "composition.mutate",
                "schema_version": 1,
                "conversation_id": CONVERSATION,
                "operations": [{"op": "pin", "component_id": "cmp_from_b"}],
            },
            headers=AUTH,
        )

        cancel = await client_a.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
            headers=AUTH,
        )
        assert cancel.status_code == 204
        await asyncio.wait_for(stream_task, timeout=5)

    assert response.status_code == 200, response.text
    pinned = response.json()["blocks"][0]
    assert pinned["component_id"] == "cmp_from_b"
    assert pinned["pinned"] is True

    reloaded = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert reloaded.composition.blocks[0].pinned is True


async def test_a_request_cancelled_while_it_drops_its_claim_still_releases_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/turn` claims, then its turn cannot be opened, and the request is
    cancelled while it drops the lease it claimed. The drop runs to the end,
    and the conversation's lock is released, so the next request on this
    instance is not refused."""
    app = build_app(plain_text_part("Hello."))
    studio = app.state.studio
    store = studio.store

    async def unavailable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the turn cannot be opened")

    started, proceed = asyncio.Event(), asyncio.Event()
    real_drop = store._drop_lease

    async def slow_drop(*args: Any, **kwargs: Any) -> None:
        started.set()
        await proceed.wait()
        await real_drop(*args, **kwargs)

    monkeypatch.setattr(turn_module, "open_turn_on", unavailable)
    monkeypatch.setattr(store, "_drop_lease", slow_drop)
    router = create_studio_router(studio, settings=Settings())
    endpoint = next(
        route.endpoint
        for route in router.routes
        if getattr(route, "path", "") == "/api/studio/turn"
    )
    request = asyncio.ensure_future(
        endpoint(
            TurnRequest.model_validate(studio_turn_body("hi")), authorization=AUTH["Authorization"]
        )
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    request.cancel()
    proceed.set()
    with pytest.raises(asyncio.CancelledError):
        await request

    assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()
    stored = await store.load(PRINCIPAL, CONVERSATION)
    assert stored is not None and stored.segment is None


async def test_a_claim_whose_span_end_raises_still_releases_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/turn` claims, then its turn cannot be opened. Recording the span of
    the claim it lets go of raises; the lock is released all the same."""
    app = build_app(plain_text_part("Hello."))
    studio = app.state.studio

    async def unavailable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the turn cannot be opened")

    def broken_record(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("telemetry is down")

    monkeypatch.setattr(turn_module, "open_turn_on", unavailable)
    monkeypatch.setattr(claim_module, "record_unstreamed_span", broken_record)

    with pytest.raises(RuntimeError, match="telemetry is down"):
        await turn_endpoint(studio)(
            TurnRequest.model_validate(studio_turn_body("hi")), authorization=AUTH["Authorization"]
        )

    assert not studio.store.lock_for(PRINCIPAL, CONVERSATION).locked()


async def test_a_request_cancelled_after_it_let_go_leaves_the_next_request_s_claim_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `/turn` refused as busy lets go of the lock, then waits on the
    export of the span it recorded. Request B takes the lock and a working
    copy, and A is cancelled during that export: B keeps both."""
    app = build_app(plain_text_part("Hello."))
    studio = app.state.studio
    store = studio.store
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))
    other = StudioStore(shared_engine())
    await other.load(PRINCIPAL, CONVERSATION)
    await other.claim_turn_lease(PRINCIPAL, CONVERSATION)
    flushing = asyncio.Event()

    async def held_flush() -> None:
        # Only A's first export waits; a second release by A returns.
        if not flushing.is_set():
            flushing.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(claim_module, "flush_telemetry", held_flush)
    request_a = asyncio.ensure_future(
        turn_endpoint(studio)(
            TurnRequest.model_validate(studio_turn_body("again")),
            authorization=AUTH["Authorization"],
        )
    )
    await asyncio.wait_for(flushing.wait(), timeout=5)
    lock = store.lock_for(PRINCIPAL, CONVERSATION)
    assert not lock.locked()
    await lock.acquire()
    work_b = store.draft(PRINCIPAL, CONVERSATION)

    request_a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request_a

    assert lock.locked()
    draft = store._runtime[(PRINCIPAL, CONVERSATION)].draft
    assert draft is not None and draft[0] is work_b


async def test_a_turn_whose_body_never_starts_leaves_no_lock_or_lease() -> None:
    """Under ASGI spec 2.3 Starlette reads the client's disconnect beside
    the body, so a client already gone ends the response before the body's
    first frame is pulled. The segment's owner runs as a task of its own
    and still ends the segment: the lock is released, the lease cleared and
    the turn left open, and the next `/turn`, on another instance, claims
    and records it `abandoned`."""
    app = build_app(search_call("aid to Kenya"), resolver=_HangingResolver())
    store = app.state.studio.store
    body = json.dumps(studio_turn_body("hi")).encode()
    received = 0

    async def receive() -> dict[str, Any]:
        nonlocal received
        received += 1
        if received == 1:
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        # A server's send yields to the loop, where the disconnect's
        # cancellation lands before the body is pulled.
        await asyncio.sleep(0)
        sent.append(message)

    path = "/api/studio/turn"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"authorization", AUTH["Authorization"].encode()),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 1),
        "server": ("test", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=10)

    assert not any(message.get("body") for message in sent)
    assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()
    stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert stored is not None and stored.segment is None and not stored.turn.recorded
    async with app_client(build_app(plain_text_part("Again."))) as client:
        again = await stream_frames(client, "/api/studio/turn", studio_turn_body("again"))
    assert frame_of(again, "done")
    closed = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert closed is not None and closed.turns[0]["error"] == "abandoned"


async def test_a_pause_frame_is_not_sent_when_its_closing_write_fails() -> None:
    """When the closing write after the pause fails, the stream ends with
    the transient frame and the client never receives `plan.proposed`."""
    app = build_app(*_plan(), tool_surface=ScriptedSurface())
    _close_as(app.state.studio.store, SegmentClose.FAILED)

    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))

    assert frame_events(frames)[-1] == "error"
    assert "plan.proposed" not in frame_events(frames)
    error = frame_of(frames, "error")["error"]
    assert error["error"] == "transient_unavailable"
    assert error["detail"] == classed_sentence("transient_unavailable", "retry_after_delay")
    assert is_user_sentence(error["detail"])


async def test_a_stream_that_lost_its_segment_ends_its_span_as_lost(
    otlp_spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The closing write finds the lease another instance's, so nothing more
    of the turn is stored. The segment's span ends once, `lost` at warning
    level, and is exported before the stream ends."""
    app = build_app(plain_text_part("Hello."))
    ended = _recording_span_ends(monkeypatch)
    exported_at_flush: list[int] = []

    async def flush() -> None:
        exported_at_flush.append(_turn_spans(otlp_spans))

    monkeypatch.setattr(studio_stream_module, "flush_telemetry", flush)
    _close_as(app.state.studio.store, SegmentClose.LOST)

    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("hi"))

    error = frame_of(frames, "error")["error"]
    assert (error["error"], error["retry"]) == ("transient_unavailable", "retry_after_delay")
    assert ended == [("lost", "WARNING")]
    assert exported_at_flush == [1]


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(SegmentLost("taken over"), id="taken-over"),
        pytest.param(
            DatabaseUnavailable("unreachable until the lease's deadline"),
            id="database-unavailable",
        ),
    ],
)
async def test_a_card_fenced_out_by_a_takeover_ends_the_turn_as_transient(
    caplog: pytest.LogCaptureFixture, failure: Exception
) -> None:
    """Another instance took the conversation over while this stream drew a
    card, so the card's canvas write is fenced out. The stream ends as at a
    fenced-out closing write: a transient error, the turn left open for the
    instance that owns it, and no internal fault in the log. A write that
    could not reach the database before the lease's deadline ends it the
    same way, leaving the turn as stored, since no close could be saved."""
    app = build_app(*card_parts(), resolver=canned_search())
    store = app.state.studio.store

    async def taken_over(*args: Any, **kwargs: Any) -> Any:
        raise failure

    store.change_canvas = taken_over  # type: ignore[method-assign]

    with caplog.at_level("WARNING"):
        async with app_client(app) as client:
            frames = await stream_frames(client, "/api/studio/turn", studio_turn_body())

    error = frame_of(frames, "error")["error"]
    assert (error["error"], error["retry"], error["retry_after_seconds"]) == (
        "transient_unavailable",
        "retry_after_delay",
        STREAM_RETRY_AFTER_S,
    )
    stored = await store.load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert not stored.turn.recorded
    assert not [r for r in caplog.records if "studio turn failed" in r.getMessage()]


async def test_an_edited_card_fenced_out_by_a_takeover_ends_the_turn_as_transient(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The Edit Card route's own canvas write, fenced out by a takeover, ends
    its stream as the turn route's does."""
    revised_component = {
        **COMPONENT,
        "revision": 2,
        "fact_summary": {**COMPONENT["fact_summary"], "revision": 2},
    }
    executor = ScriptedExecutor(
        [
            *card_results(write_token=WRITE_TOKEN),
            described_view(),
            VIEW,
            {"outcome": "ok", "frame_refs": [], "component": revised_component},
        ],
        strict=True,
    )
    edit_model = ScriptedEditModel(
        {"text": "Renamed the card.", "patch": {"title": "Aid to Kenya"}, "recreate": None}
    )
    app = build_app(
        *card_parts(), resolver=canned_search(), executor=executor, edit_model=edit_model
    )
    store = app.state.studio.store

    async def taken_over(*args: Any, **kwargs: Any) -> Any:
        raise SegmentLost("taken over")

    async with app_client(app) as client:
        await _conversation_with_component(client)
        store.change_canvas = taken_over  # type: ignore[method-assign]
        with caplog.at_level("WARNING"):
            frames = await stream_frames(client, "/api/studio/turn", edit_body("rename it"))

    error = frame_of(frames, "error")["error"]
    assert (error["error"], error["retry"]) == ("transient_unavailable", "retry_after_delay")
    stored = await store.load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert not stored.turn.recorded
    assert not [r for r in caplog.records if "studio edit turn failed" in r.getMessage()]


async def test_a_remote_composition_write_during_a_stream_reaches_its_done_frame_and_the_ledger() -> (
    None
):
    """A remote instance's `/composition` write, landing mid-stream before
    A's second turn finishes, is merged in by the canvas write of A's
    second card, which reads the canvas as stored
    (`StudioStore.change_canvas`): A's own Done frame carries it, not just a later reload
    from the ledger, pinned on the composition manifest specifically."""
    app_b = build_app()

    async with app_client(app_b) as client_b:
        executor = _PinsTheFirstCardFromB(client_b)
        app_a = build_app(
            *card_parts(),
            *card_parts(),
            resolver=canned_search(2),
            executor=executor,
        )
        async with app_client(app_a) as client_a:
            executor.first_manifest = await _conversation_with_component(client_a)
            second = await stream_frames(
                client_a, "/api/studio/turn", studio_turn_body("now for Uganda")
            )
            assert frame_events(second)[-1] == "done"

    pinned_component_id = executor.first_manifest["blocks"][0]["component_id"]
    done_block = next(
        b
        for b in frame_of(second, "done")["composition"]["blocks"]
        if b["component_id"] == pinned_component_id
    )
    assert done_block["pinned"] is True

    reloaded = await StudioStore(
        shared_engine(),
    ).load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None
    assert reloaded.composition is not None
    ledger_block = next(
        b for b in reloaded.composition.blocks if b.component_id == pinned_component_id
    )
    assert ledger_block.pinned is True


def test_digest_asks_stay_whole_and_older_answers_go_before_the_oldest_turn() -> None:
    state = ConversationState(conversation_id=CONVERSATION)
    for index in range(10):
        state.turns.append({"user": f"q{index} " + "u" * 900, "assistant": "a" * 900})

    digest = state.conversation_digest_state()

    assert digest is not None
    assert len(json.dumps(digest)) <= 5_000
    # Whole asks run about 900 bytes, so once the older answers are gone the
    # 5,000-byte cap keeps the newest four turns, dropping the oldest first.
    assert [turn["user"] for turn in digest["turns"]] == [
        f"q{i} " + "u" * 900 for i in range(6, 10)
    ]
    assert [turn["assistant"] for turn in digest["turns"]] == ["", "", "", "a" * 900]
    assert digest["total_turns"] == 10


# --- seeded turns: Search results handed to Studio -----------------------------


_SEED_ID = spec_id_for(canonicalize({"seed": "education aid"}))

# Education aid from every donor, as dfo-apis describes it and route 6 stores it.
_SEED = StubDataset(
    part=described_part(_SEED_ID, "Education aid from every donor"),
    definition=identity_v2.made(
        shape={"measure": "ODA_Education"}, open_roles=["provider"], window={"kind": "all"}
    ),
)

_RANK = {"verb": "rank", "phrase": "top 5 donors", "over": "origin"}


def _seeded_turn_body(
    message: str, *, operations: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    seed = {**_SEED.seed, "steps": [_RANK] if operations is None else operations}
    return {**studio_turn_body(message), "seed_spec": [seed]}


# A version 1 spec block dfo-apis' recorded answer imports, and one it refuses (422
# `no_family`), as an older Search page handed a part over.
_V1_FIXTURES = Path(__file__).parents[2] / "fixtures"
_V1_IMPORTED: dict[str, Any] = json.loads(
    (_V1_FIXTURES / "agents/dac2a_inclusive_spec_block.json").read_text()
)
_V1_REFUSED: dict[str, Any] = json.loads(
    (_V1_FIXTURES / "turn/family_spec_blocks.json").read_text()
)["unemployment_rate_by_sex_spain"]["parts"][0]["candidates"]["specs"][1]


def _v1_block_seed(block: dict[str, Any] = _V1_IMPORTED) -> dict[str, Any]:
    """`block` handed over as an older Search page hands a part over: its version 1
    spec block, and the operations."""
    return {"spec": block, "operations": [_RANK]}


async def test_a_seeded_turn_describes_its_seed_and_answers_without_searching_or_minting() -> None:
    search = CannedSearch()
    executor = ScriptedExecutor(strict=True)
    surface = DataMcpDefinitions(served=[_SEED])
    app = build_app(resolver=search, executor=executor, definition_surface=surface)
    async with app_client(app) as client:
        frames = await stream_frames(
            client, "/api/studio/turn", _seeded_turn_body("top 5 donors for education aid")
        )

    assert search.calls == []
    assert executor.calls == []
    assert surface.search.posted == [("/v2/search/resolve", {"base": _SEED_ID})]
    steps = [frame for frame in frames if frame["event"] == "activity.step" and frame.get("tool")]
    assert (steps[0]["tool"], steps[0]["status"], steps[0]["label"]) == (
        "receive_seeds",
        "complete",
        "Receive the datasets from Search",
    )
    assert frame_events(frames)[-1] == "done"


async def test_a_single_reference_seed_spec_runs_the_question_and_shows_it_was_not_used() -> None:
    """The shape `seed_spec` was reserved with is accepted, as it was: the turn
    answers the question, and a failed step says the reference seeded nothing."""
    body = {
        **studio_turn_body("life expectancy in Kenya"),
        "seed_spec": {"spec_id": _SEED_ID, "content_version": "cv_" + "0" * 32},
    }
    async with app_client(build_app()) as client:
        frames = await stream_frames(client, "/api/studio/turn", body)

    assert frame_events(frames)[-1] == "done"
    (failed,) = [
        frame
        for frame in frames
        if frame["event"] == "activity.step" and frame["status"] == "failed"
    ]
    assert failed["label"] == "Receive the datasets from Search"
    assert failed["detail"] == (
        "The datasets from Search could not be used, so the answer starts from your question"
    )


async def test_an_older_page_s_spec_block_seed_is_imported_and_keeps_its_series() -> None:
    """A version 1 seed is described as the `/v2` dataset route 5 imports its identity
    to, as a stored conversation's dataset is converted, so the turn starts from the
    series the user saw, with no search."""
    search = CannedSearch()
    imported = recorded_import(_V1_IMPORTED["definition"]["identity"])
    assert isinstance(imported, StubDataset)
    body = {
        **studio_turn_body("top 5 donors for education aid"),
        "seed_spec": [_v1_block_seed()],
    }
    surface = DataMcpDefinitions()
    async with (
        serving_apis(surface.search),
        app_client(build_app(resolver=search, definition_surface=surface)) as client,
    ):
        frames = await stream_frames(client, "/api/studio/turn", body)

    assert surface.search.imported == [_V1_IMPORTED["spec_id"]]
    assert surface.search.described() == [imported.id]
    steps = [frame for frame in frames if frame["event"] == "activity.step"]
    assert [step["status"] for step in steps if step.get("tool") == "receive_seeds"] == ["complete"]
    assert search.calls == []
    assert frame_events(frames)[-1] == "done"


async def test_a_spec_block_seed_whose_import_is_refused_fails_its_step_and_the_turn_answers() -> (
    None
):
    body = {
        **studio_turn_body("top 5 donors for education aid"),
        "seed_spec": [_v1_block_seed(_V1_REFUSED)],
    }
    surface = DataMcpDefinitions()
    async with (
        serving_apis(surface.search),
        app_client(build_app(definition_surface=surface)) as client,
    ):
        frames = await stream_frames(client, "/api/studio/turn", body)

    steps = [frame for frame in frames if frame["event"] == "activity.step"]
    (failed,) = [step for step in steps if step["status"] == "failed"]
    assert failed["label"] == "Receive the datasets from Search"
    assert failed["detail"] == "This Search result was left out"
    assert surface.search.imported == [_V1_REFUSED["spec_id"]]
    assert surface.search.described() == []
    assert frame_events(frames)[-1] == "done"


def _member_paths(value: Any, path: str = "") -> set[str]:
    """The path of every leaf member under `value`, a list's items as `[]`."""
    if isinstance(value, dict):
        return {
            leaf
            for key, member in value.items()
            for leaf in _member_paths(member, f"{path}.{key}" if path else key)
        }
    if isinstance(value, list):
        return {leaf for item in value for leaf in _member_paths(item, f"{path}[]")}
    return {path}


class _OpenedTurns:
    """Records the inputs and opening state of each turn `app` opens."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.turns: list[tuple[dict[str, Any], dict[str, Any]]] = []
        open_turn = turn_module.open_turn_on

        async def recording(*args: Any, **kwargs: Any) -> Any:
            self.turns.append((kwargs["inputs"], kwargs["state"]))
            return await open_turn(*args, **kwargs)

        monkeypatch.setattr(turn_module, "open_turn_on", recording)


async def test_a_seeded_turn_s_session_keeps_only_what_the_seed_node_reads_of_each_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inputs a seeded turn opens with hold each seed's dataset id and steps,
    an older page's seed's block id, identity and operations, and for a seed the
    harness cannot take, the refusal its step fails with at its own index."""
    body = {
        **studio_turn_body("top 5 donors of education aid to Kenya"),
        "seed_spec": [
            {**KENYA.seed, "steps": [_RANK]},
            _v1_block_seed(),
            {"spec": {"spec_id": _SEED_ID, "definition": {"identity": {}}}},
        ],
    }
    surface = DataMcpDefinitions(served=[KENYA])
    app = build_app(definition_surface=surface)
    opened = _OpenedTurns(monkeypatch)
    async with serving_apis(surface.search), app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", body)

    ((inputs, _),) = opened.turns
    kept, older, refused = inputs["seeds"]
    assert _member_paths(kept) == {"dataset.id", "steps[].verb", "steps[].phrase", "steps[].over"}
    assert kept["dataset"]["id"] == KENYA.id
    assert _member_paths(older) == {
        *(
            f"spec.definition.identity.{leaf}"
            for leaf in _member_paths(_V1_IMPORTED["definition"]["identity"])
        ),
        "spec.spec_id",
        "operations[].verb",
        "operations[].phrase",
        "operations[].over",
    }
    assert set(refused) == {"refused"}
    assert refused["refused"]["code"] == "seed_invalid"
    assert refused["refused"]["detail"].startswith("seed 2 cannot be used")
    (failed,) = [
        frame
        for frame in frames
        if frame["event"] == "activity.step" and frame["status"] == "failed"
    ]
    assert failed["detail"] == "This Search result was left out"
    assert frame_events(frames)[-1] == "done"


@pytest.mark.parametrize(
    "malformed",
    [
        {"dataset": {"id": "spec_" + "G" * 32}, "steps": []},
        {"dataset": {"id": _SEED_ID}, "steps": [{"verb": "summarise", "phrase": "sum"}]},
        {"dataset": {"id": "spec_" + "0" * 32}, "steps": []},
    ],
    ids=["not-a-dataset-id", "an-unknown-verb", "a-dataset-dfo-apis-does-not-hold"],
)
async def test_a_seed_the_harness_or_search_cannot_take_fails_its_step_and_the_other_is_kept(
    malformed: dict[str, Any],
) -> None:
    """A seed the harness cannot read is refused as it is taken; one whose
    id dfo-apis holds no dataset under is dropped."""
    search = CannedSearch()
    body = _seeded_turn_body("top 5 donors for education aid")
    body["seed_spec"].insert(0, malformed)
    surface = DataMcpDefinitions(served=[_SEED])
    async with app_client(build_app(resolver=search, definition_surface=surface)) as client:
        frames = await stream_frames(client, "/api/studio/turn", body)

    assert "error" not in frame_events(frames)
    steps = [frame for frame in frames if frame["event"] == "activity.step"]
    (failed,) = [step for step in steps if step["status"] == "failed"]
    assert failed["label"] == "Receive the datasets from Search"
    assert failed["detail"] == "This Search result was left out"
    assert _SEED_ID in surface.search.described()
    assert search.calls == []
    assert frame_events(frames)[-1] == "done"


async def test_a_request_past_the_body_cap_is_refused_before_it_is_parsed() -> None:
    search = CannedSearch()
    executor = ScriptedExecutor()
    body = _seeded_turn_body("top 5 donors for education aid")
    body["seed_spec"][0]["trace"] = {"padding": "x" * MAX_TURN_REQUEST_BYTES}
    async with app_client(build_app(resolver=search, executor=executor)) as client:
        response = await client.post("/api/studio/turn", json=body, headers=AUTH)

    assert response.status_code == 413
    assert response.json()["error"] == "resource_exhausted"
    assert f"{MAX_TURN_REQUEST_BYTES:,}-byte cap" in response.json()["detail"]
    assert executor.calls == []
    assert search.calls == []


def _padded_v1_seed(size: int) -> dict[str, Any]:
    """A version 1 seed whose spec block measures about `size` bytes of compact JSON,
    padded through the block's trace, which the model leaves free."""
    block = {**_V1_IMPORTED, "trace": {"padding": ""}}
    base = len(json.dumps(block, separators=(",", ":")).encode())
    block["trace"] = {"padding": "x" * (size - base)}
    return _v1_block_seed(block)


async def test_a_version_1_seed_of_a_real_block_s_size_is_not_refused_for_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 420 KB block, the size the dev Search API gives a CRS flow, passes the body
    bound and the per-seed cap: the stream runs, and the seeds slot holds the block's
    id and identity without the padding."""
    body = {**studio_turn_body("top 5 donors"), "seed_spec": [_padded_v1_seed(420_000)]}
    assert len(json.dumps(body).encode()) > 400_000
    opened = _OpenedTurns(monkeypatch)
    async with app_client(build_app()) as client:
        response = await client.post("/api/studio/turn", json=body, headers=AUTH)

    assert response.status_code == 200
    ((inputs, _),) = opened.turns
    (seed,) = inputs["seeds"]
    assert "refused" not in seed
    assert seed["spec"]["spec_id"] == _V1_IMPORTED["spec_id"]
    assert "padding" not in json.dumps(seed)


def _oversized_seed(form: str) -> dict[str, Any]:
    """A seed one member past its cap, in a body well under `MAX_TURN_REQUEST_BYTES`."""
    if form == "dataset-href":
        return {**_SEED.seed, "dataset": {**_SEED.seed["dataset"], "href": "/" * 2_049}}
    if form == "v1-identity":
        block = json.loads(json.dumps(_V1_IMPORTED))
        block["definition"]["identity"]["padding"] = "x" * MAX_IDENTITY_BYTES
        return _v1_block_seed(block)
    return _padded_v1_seed(MAX_SEED_SPEC_BYTES + 1_000)


@pytest.mark.parametrize("form", ["v1-spec-block", "v1-identity", "dataset-href"])
async def test_a_seed_past_its_size_cap_is_refused_on_its_own(
    form: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The body is inside the request bound, so the route reads it; the seed is
    refused as `seed_invalid` and the turn runs on."""
    body = {**studio_turn_body("top 5 donors"), "seed_spec": [_oversized_seed(form)]}
    assert len(json.dumps(body).encode()) < MAX_TURN_REQUEST_BYTES
    opened = _OpenedTurns(monkeypatch)
    async with app_client(build_app()) as client:
        response = await client.post("/api/studio/turn", json=body, headers=AUTH)

    assert response.status_code == 200
    ((inputs, _),) = opened.turns
    (seed,) = inputs["seeds"]
    assert seed["refused"]["code"] == "seed_invalid"


# Each bounded route's cap, a request to it, valid in shape, and the status the route
# answers it with for a conversation the store does not hold.
_BOUNDED_BODIES: dict[str, tuple[int, dict[str, Any], int]] = {
    "composition": (
        MAX_COMPOSITION_REQUEST_BYTES,
        {
            "kind": "composition.mutate",
            "schema_version": 1,
            "conversation_id": CONVERSATION,
            "operations": [{"op": "remove", "component_id": "cmp_01"}],
        },
        404,
    ),
    "cancel": (
        MAX_CANCEL_REQUEST_BYTES,
        {"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
        204,
    ),
    "resume": (
        MAX_RESUME_REQUEST_BYTES,
        {
            "kind": "turn.resume",
            "schema_version": 1,
            "conversation_id": CONVERSATION,
            "turn_index": 1,
        },
        404,
    ),
}


# `AUTH` with the JSON content type a raw body needs.
_JSON_AUTH = {**AUTH, "Content-Type": "application/json"}


async def _chunks(body: bytes) -> AsyncIterator[bytes]:
    """`body` in 4 KiB chunks, which a client sends with no `Content-Length`."""
    for start in range(0, len(body), 4_096):
        yield body[start : start + 4_096]


@pytest.mark.parametrize("chunked", [False, True], ids=["content-length", "chunked"])
@pytest.mark.parametrize("past", [0, 1], ids=["at-the-cap", "a-byte-past"])
@pytest.mark.parametrize("route", sorted(_BOUNDED_BODIES))
async def test_a_body_past_its_routes_cap_is_refused_and_one_at_the_cap_is_read(
    route: str,
    past: int,
    chunked: bool,
) -> None:
    """`/composition`, `/cancel` and `/resume` each read a body of up to their cap,
    whether the client declares its length or streams it in chunks, and refuse one a
    byte longer 413 `resource_exhausted`. The bodies differ only in trailing JSON
    whitespace, so the route answers the one at the cap as it answers the request
    unpadded."""
    cap, request, answered = _BOUNDED_BODIES[route]
    compact = json.dumps(request, separators=(",", ":")).encode()
    body = compact + b" " * (cap + past - len(compact))
    app = build_app()
    async with app_client(app) as client:
        unpadded = await client.post(f"/api/studio/{route}", content=compact, headers=_JSON_AUTH)
        response = await client.post(
            f"/api/studio/{route}",
            content=_chunks(body) if chunked else body,
            headers=_JSON_AUTH,
        )

    assert unpadded.status_code == answered
    if past:
        assert response.status_code == 413
        assert response.json()["error"] == "resource_exhausted"
        return
    assert response.status_code == unpadded.status_code
    assert response.content == unpadded.content


@pytest.mark.parametrize(
    ("change", "status", "code"),
    [
        pytest.param(
            {
                "answers": {
                    "q1": {
                        "kind": "options",
                        "option_ids": [f"o{i}" for i in range(MAX_INTERRUPT_REQUEST_BYTES // 6)],
                    }
                }
            },
            413,
            "resource_exhausted",
            id="option-ids-past-the-body-cap",
        ),
        pytest.param(
            {"answers": {"q1": {"kind": "text", "text": "x" * (MAX_INTERRUPT_TEXT_CHARS + 1)}}},
            422,
            "string_too_long",
            id="text-past-its-cap",
        ),
        pytest.param(
            {"answers": {"q1": {"kind": "text", "text": ""}}},
            422,
            "string_too_short",
            id="empty-text",
        ),
        pytest.param(
            {"client_features": [f"f{i}" for i in range(MAX_CLIENT_FEATURES + 1)]},
            422,
            "too_long",
            id="client-features-past-their-cap",
        ),
    ],
)
async def test_an_interrupt_past_its_bounds_is_refused_before_it_touches_the_conversation(
    change: dict[str, Any], status: int, code: str
) -> None:
    """`/interrupt` reads at most `MAX_INTERRUPT_REQUEST_BYTES`, so a client cannot post
    lists of any length, takes at most `MAX_INTERRUPT_TEXT_CHARS` of the user's words,
    and declares at most `MAX_CLIENT_FEATURES` features."""
    app = build_app(*_ask_questions(("Count?", ("A", "B"))))
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        elicitation = frame_of(first, "elicitation.request")
        picked = {"q1": _pick(elicitation["questions"][0]["options"][0]["id"])}
        body = {
            **interrupt_body(elicitation["interrupt_id"], "answer", answers=picked),
            **change,
        }
        response = await client.post("/api/studio/interrupt", json=body, headers=AUTH)

    assert response.status_code == status, response.text
    if status == 413:
        assert response.json()["error"] == code
    else:
        assert [error["type"] for error in response.json()["detail"]] == [code]
    assert (
        elicitation["interrupt_id"]
        in app.state.studio.store.current(PRINCIPAL, CONVERSATION).pending
    )


def test_the_interrupt_schema_states_the_cap_on_the_users_words() -> None:
    """A client built from the schema sees `MAX_INTERRUPT_TEXT_CHARS` on an amendment
    and on a free-text answer."""
    schema = InterruptResponse.model_json_schema()
    (payload,) = [s for s in schema["properties"]["payload"]["anyOf"] if s["type"] == "string"]
    text = schema["$defs"]["TextAnswer"]["properties"]["text"]

    assert payload["maxLength"] == MAX_INTERRUPT_TEXT_CHARS
    assert (text["minLength"], text["maxLength"]) == (1, MAX_INTERRUPT_TEXT_CHARS)


async def test_a_turn_session_is_seeded_with_earlier_readings_and_no_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The turn opens with the earlier turns' readings, warnings and the
    spec_ids it can pin from a stored block, without the block."""
    store = StudioStore(
        shared_engine(),
    )
    app = build_app(store=store)
    opened = _OpenedTurns(monkeypatch)
    spec_id = "spec_" + "a" * 32
    reading = SearchReading(text="aid", status="definite", spec_id=spec_id).model_dump(mode="json")
    conversation = await store.create(PRINCIPAL, CONVERSATION)
    conversation.turn_index = 1
    conversation.turn.recorded = True
    conversation.turns = [
        {
            "user": "q1",
            "assistant": "a1",
            "readings": [reading],
            "specs": {spec_id: {"spec_id": spec_id, "note": "stored block"}},
        }
    ]
    await store.save(PRINCIPAL, CONVERSATION)

    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body())

    ((inputs, state),) = opened.turns
    assert "stored block" not in json.dumps([inputs, state], default=str)
    # The stored turn was recorded before turn records kept
    # `price_decisions`, which the ledger marks.
    assert state.get(ORCHESTRATOR_PRIOR_LEDGER_KEY) == {
        "readings": [reading],
        "warnings": {spec_id: []},
        "spec_ids": [spec_id],
        "prices_before_decisions": True,
    }


def test_the_turn_keeps_the_plan_records_readings_and_spec_blocks_its_events_write() -> None:
    conversation = ConversationState(conversation_id="conv_keep")
    delta = {
        ORCHESTRATOR_PLAN_RECORDS_KEY: [{"plan": 1}],
        ORCHESTRATOR_SEARCHES_KEY: [{"reading": 1}],
        ORCHESTRATOR_SPECS_KEY: {"spec_a": {"spec_id": "spec_a"}},
    }

    keep_turn_records(conversation, delta)

    assert conversation.turn.plans == [{"plan": 1}]
    assert conversation.turn.readings == [{"reading": 1}]
    assert conversation.turn.specs == {"spec_a": {"spec_id": "spec_a"}}


@pytest.mark.parametrize("closer", ["cancel", "next_turn"])
async def test_a_paused_turn_closed_without_a_stream_keeps_its_stored_spec_blocks(
    closer: str,
) -> None:
    """The record a turn paused on a question closes with, by `/cancel` or by
    the next `/turn` abandoning it, holds the spec blocks the turn's rows
    hold, as a turn closed any other way does."""
    app = build_app(
        search_call("aid to Kenya"),
        *_plan("q with forks", *_ask()),
        resolver=CannedSearch(definite_envelope(spec_id=SCRIPTED_SPEC)),
        executor=ScriptedExecutor(),
        tool_surface=ScriptedSurface(),
    )
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        paused = await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )
        assert frame_events(paused)[-1] == "elicitation.request"
        cursor = await app.state.studio.turns.open_cursor(PRINCIPAL, CONVERSATION)
        assert cursor is not None
        stored = await app.state.studio.turns.specs(cursor)
        assert stored

        if closer == "cancel":
            cancel = await client.post(
                "/api/studio/cancel",
                json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION},
                headers=AUTH,
            )
            assert cancel.status_code == 204
        else:
            await stream_frames(client, "/api/studio/turn", studio_turn_body("another question"))

    record = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns[0]
    assert record["error"] == ("cancelled" if closer == "cancel" else "abandoned")
    assert record["specs"] == stored


# The `studio.turn` line and `turn` outcome each committed turn writes, the
# caller each turn's in-process dfo-apis calls name, and the specs a turn
# hears, driven through the Studio routes on `StudioStore`.


def _other_store() -> StudioStore:
    """A second instance's store on the running test's database."""
    return StudioStore(shared_engine())


def _spy_outcomes(
    monkeypatch: pytest.MonkeyPatch, *, paused: bool = False
) -> list[tuple[str, str | None]]:
    """`(trace_id, error)` of each `turn` outcome the store writes as a save
    commits; with `paused`, `(trace_id, paused)` of every outcome instead."""
    outcomes: list[tuple[str, Any]] = []

    def record(trace_id: str, *, error: str | None = None, paused_: bool = False) -> None:
        if paused:
            outcomes.append((trace_id, paused_))
        elif not paused_:
            outcomes.append((trace_id, error))

    monkeypatch.setattr(
        turn_lines,
        "record_turn_outcome",
        lambda trace_id, *, error=None, paused=False, **_: record(
            trace_id, error=error, paused_=paused
        ),
    )
    return outcomes


async def _asgi(
    app: FastAPI,
    path: str,
    body: dict[str, Any],
    *,
    disconnect_after: asyncio.Event | None = None,
    sent: list[str] | None = None,
    spec_version: str = "2.3",
) -> None:
    """Run one POST through `app` as raw ASGI, so the route's task sees the
    client leave: the second `receive` is a disconnect, once
    `disconnect_after` is set when one is given. Each body chunk the route
    sends lands in `sent`. At ASGI `spec_version` 2.4 Starlette reads no
    disconnect, so the client is gone at the first send, which raises
    `OSError` as a server's write to a closed socket does, and Starlette's
    `ClientDisconnect` is expected."""
    encoded = json.dumps(body).encode()
    request_sent = False

    async def receive() -> dict[str, Any]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": encoded, "more_body": False}
        if disconnect_after is not None:
            await disconnect_after.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if spec_version == "2.4":
            raise OSError("the client is gone")
        # A server's send yields to the loop, where a disconnect's
        # cancellation can land before the body's first chunk.
        await asyncio.sleep(0)
        if sent is not None and message.get("body"):
            sent.append(message["body"].decode())

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(encoded)).encode()),
            (b"authorization", AUTH["Authorization"].encode()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("studio.test", 80),
    }
    if spec_version == "2.4":
        with pytest.raises(ClientDisconnect):
            await asyncio.wait_for(app(scope, receive, send), timeout=10)
    else:
        await asyncio.wait_for(app(scope, receive, send), timeout=10)


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("request_kind", ["turn", "edit", "reject", "approve"])
async def test_a_client_gone_before_the_first_chunk_leaves_the_conversation_free(
    otlp_spans: InMemorySpanExporter, request_kind: str, spec_version: str
) -> None:
    """The client of each route that streams a segment is gone before the
    response's first body chunk. The segment's owner runs as a task of its
    own, so it still ends the segment: the lock is let go, the lease
    cleared, and the segment's span ended with the client gone. The next
    turn on the same instance streams."""
    if request_kind == "edit":
        app = build_app(*card_parts(), **_edit_app(Finish.DONE))
    elif request_kind == "turn":
        app = build_app(search_call("aid to Kenya"), resolver=_HangingResolver())
    else:
        app = build_app(*_plan(), tool_surface=ScriptedSurface())
    store = app.state.studio.store
    async with app_client(app) as client:
        if request_kind == "edit":
            await _conversation_with_component(client)
            path, body = "/api/studio/turn", edit_body("rename it")
        elif request_kind == "turn":
            path, body = "/api/studio/turn", studio_turn_body("hi")
        else:
            plan = await _paused_plan(client)
            path = "/api/studio/interrupt"
            body = interrupt_body(plan["interrupt_id"], request_kind)
    sent: list[str] = []

    await _asgi(app, path, body, sent=sent, spec_version=spec_version)

    assert sent == []
    assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()
    stored = await StudioStore(shared_engine()).load(PRINCIPAL, CONVERSATION)
    assert stored is not None and stored.segment is None
    segments = [span for span in otlp_spans.get_finished_spans() if span.name == "turn.segment"]
    assert (segments[-1].attributes or {}).get("dfo.client_gone") == "true"
    async with app_client(build_app(plain_text_part("Again."), store=store)) as client:
        again = await stream_frames(client, "/api/studio/turn", studio_turn_body("again"))
    assert frame_of(again, "done")


class _HangingDataClient:
    """A data-mcp stand-in whose every `call_tool` hangs until cancelled."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()

    async def call_tool(self, tool: str, arguments: dict[str, Any], **_: Any) -> Any:
        self.entered.set()
        await asyncio.Event().wait()


async def test_an_early_retrieval_in_flight_when_its_plan_is_rejected_records_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card's early `get_data`, sent through `McpExecutor.get_data_in_background`,
    is still in flight when the user rejects the card. It runs on, and the
    teardown that cancels it adds one `dfo.tool_result` marked background
    with outcome `cancelled`."""
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append({"name": name, **metadata}),
    )
    data = _HangingDataClient()
    serve_children(monkeypatch, lambda: data)
    executor = McpExecutor(settings=Settings())
    early = EarlyMints(send=executor.get_data_in_background, max_concurrent=4, settle_s=0.05)
    app = build_app(*_plan("q with forks"), tool_surface=ScriptedSurface(), early_mints=early)
    try:
        async with app_client(app) as client:
            first = await stream_frames(
                client, "/api/studio/turn", studio_turn_body("q with forks")
            )
            await asyncio.wait_for(data.entered.wait(), timeout=5)
            plan = frame_of(first, "plan.proposed")
            await stream_frames(
                client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
            )
            assert [event for event in events if event["tool"] == "get_data"] == []
    finally:
        await early.aclose()

    assert [event for event in events if event["tool"] == "get_data"] == [
        {
            "name": "dfo.tool_result",
            "tool": "get_data",
            "outcome": "cancelled",
            "mint": "background",
        }
    ]


_CALLER_PRINCIPAL = "caller-principal-secret"


async def _in_process_dfo_apis_call() -> dict[str, str | None]:
    """The identity headers a dfo-apis call the graph makes in process carries:
    data-mcp's `UpstreamClient` outside any MCP request, as the executor's
    statistics fetch and label lookups make it. Beside them, the caller and
    turn the harness's MCP clients are keyed on and name in their headers."""
    sent: list[httpx2.Request] = []
    version = REF_A["content_version"]
    path = f"/v2/datasets/{SPEC_A}/versions/{version}"

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert (request.method, request.url.path) == ("GET", path)
        sent.append(request)
        return httpx2.Response(200, json=wire_version_facts(SPEC_A, version))

    settings = DataMcpSettings(
        dfo_apis_url="http://apis.test", dfo_caller_principal=_CALLER_PRINCIPAL
    )
    async with UpstreamClient(
        settings=settings, transport=StubTransport(handler, apis="http://apis.test")
    ) as apis:
        await apis.request("GET", path, route="/v2/datasets/{id}/versions/{cv}")
    (request,) = sent
    names = (CALLER_PRINCIPAL_HEADER, CALLER_HEADER, TURN_HEADER, END_CALLER_HEADER)
    return {name: request.headers.get(name) for name in names} | {
        "mcp_clients": str(current_caller_turn())
    }


async def test_the_graphs_in_process_dfo_apis_calls_name_the_conversation_and_turn(
    real_schemas: list[ToolSchema],
) -> None:
    """On a turn and on the resume an approval sends, a dfo-apis call made in
    process, outside any MCP request, carries the conversation's caller and the
    turn's trace id beside the caller principal, and the harness's MCP clients
    are keyed on the same caller and turn. Each call also names the caller the
    request's `x-dfo-caller` identified, a signed-in account on the turn and a
    visitor on the approval, whose allowance dfo-apis counts it under."""
    seen: dict[str, dict[str, str | None]] = {}

    class CallingExecutor(ScriptedExecutor):
        async def __call__(
            self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
        ) -> dict[str, Any]:
            seen.setdefault("turn", await _in_process_dfo_apis_call())
            return await super().__call__(tool=tool, args=args)

    # The turn each plan was proposed in.
    planned_in: list[str | None] = []

    class TurnPlanner(ScriptedPlanner):
        async def __call__(self, **kwargs: Any) -> dict[str, Any]:
            planned_in.append(current_turn_id.get())
            return await super().__call__(**kwargs)

    class CallingSurface:
        async def list_tools(self) -> list[ToolSchema]:
            return real_schemas

        async def call_tool(
            self,
            *,
            op: str,
            arguments: Mapping[str, Any],
            on_progress: ProgressCallback | None = None,
        ) -> ToolCallResult:
            seen.setdefault("resume", await _in_process_dfo_apis_call())
            return ToolCallResult(
                is_error=False, structured_content=_get_data_manifest(), text="fetched"
            )

    caller = conversation_caller(f"{PRINCIPAL}/{CONVERSATION}")

    account = "user:" + "0123456789abcdef" * 2
    visitor = "ip:" + "f" * 32

    def expected(turn: str, end_caller: str) -> dict[str, str | None]:
        return {
            CALLER_PRINCIPAL_HEADER: _CALLER_PRINCIPAL,
            CALLER_HEADER: caller,
            TURN_HEADER: turn,
            END_CALLER_HEADER: end_caller,
            "mcp_clients": str(CallerTurn(caller, turn)),
        }

    settings = Settings(studio_api_token="test-token")
    # Each turn streams in a task of its own, so its context stays out of the
    # resume's, as two requests' contexts do in production.
    turn_app = build_app(
        fetch_call(SPEC_A),
        plain_text_part("Kenya."),
        executor=CallingExecutor(),
        settings=settings,
    )
    async with app_client(turn_app) as client:
        client.headers[CALLER_HEADER] = account
        fetched = await asyncio.create_task(
            stream_frames(client, "/api/studio/turn", studio_turn_body())
        )
    plan_app = build_app(
        *_plan(),
        planner=TurnPlanner(real_schemas),
        tool_surface=CallingSurface(),
        settings=settings,
    )
    async with app_client(plan_app) as client:
        client.headers[CALLER_HEADER] = account
        first = await asyncio.create_task(
            stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        )
        plan = frame_of(first, "plan.proposed")
        (planned_turn,) = planned_in
        client.headers[CALLER_HEADER] = visitor
        await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "approve")
        )

    # The resume continues the turn the plan paused, under that turn's id.
    fetched_turn = frame_of(fetched, "done")["trace_id"]
    assert planned_turn is not None
    assert fetched_turn != planned_turn
    assert seen == {
        "turn": expected(fetched_turn, account),
        "resume": expected(planned_turn, visitor),
    }


async def test_a_turn_that_abandons_a_pause_streams_before_a_slow_flush_ends(
    otlp_spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The claim save that writes an abandoned pause's close starts the
    export and does not wait for it, so a slow backend holds no frame of the
    new turn back. The route runs as raw ASGI, since the test client hands
    back a body only once the response has ended."""
    app = build_app(*_plan(), *_plan())
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert first[-1]["event"] == "plan.proposed"
    release = threading.Event()
    monkeypatch.setattr(telemetry, "_flush_backend", lambda: release.wait(timeout=30))
    body = json.dumps(studio_turn_body("q with forks")).encode()
    first_chunk = asyncio.Event()

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body" and message.get("body"):
            first_chunk.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/studio/turn",
        "raw_path": b"/api/studio/turn",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", b"application/json"),
            *((key.lower().encode(), value.encode()) for key, value in AUTH.items()),
        ],
        "server": ("studio.test", 80),
        "client": ("127.0.0.1", 1),
    }
    response = asyncio.create_task(app(scope, receive, send))
    try:
        await asyncio.wait_for(first_chunk.wait(), timeout=1)
    finally:
        release.set()
    await asyncio.wait_for(response, timeout=15)


async def _wait_until_armed(store: StudioStore) -> None:
    """Until the conversation's turn is streaming with a Stop it can hear."""
    while True:
        live = store.current(PRINCIPAL, CONVERSATION)
        if live is not None and live.renew_now is not None:
            return
        await asyncio.sleep(0.01)


async def test_a_stop_whose_close_raises_still_releases_the_segment_and_the_lock(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A Stop's close of the turn as `cancelled` that raises in the segment's
    owner (`Finish.CANCELLED`) still runs the closing write, which releases
    the segment and the conversation's lock, so the next `/turn` is not
    refused, and records the turn `cancelled` with its one `studio.turn`
    line."""
    caplog.set_level(logging.INFO, logger="harness.turn.conversation.store")
    real_close_turn = studio_state_module.ConversationState.close_turn
    raised: list[str] = []

    def close_turn_raising_once(self: Any, **kwargs: Any) -> None:
        if not raised and kwargs.get("error") == "cancelled":
            raised.append("close")
            raise RuntimeError("the close could not be built")
        real_close_turn(self, **kwargs)

    monkeypatch.setattr(
        studio_state_module.ConversationState, "close_turn", close_turn_raising_once
    )
    app = build_app(*card_parts(), resolver=_HangingResolver())
    store = app.state.studio.store

    async with app_client(app) as client:
        stream_task = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(_wait_until_armed(store), timeout=5)
        await client.post("/api/studio/cancel", json=STOP, headers=AUTH)
        with suppress(RuntimeError):
            await asyncio.wait_for(stream_task, timeout=5)

    assert raised == ["close"]
    assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()
    reloaded = await _other_store().load(PRINCIPAL, CONVERSATION)
    assert reloaded is not None and reloaded.segment is None
    # The closing write closed the record on the live Stop in its place.
    assert [record.get("error") for record in reloaded.turns] == ["cancelled"]
    assert [(line["trace_id"], line["error"]) for line in _turn_log_lines(caplog)] == [
        (reloaded.turns[0]["trace_id"], "cancelled")
    ]


async def test_a_stop_whose_segment_was_taken_over_writes_no_cancelled_line(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another instance takes the segment's lease over in the database while
    a Stop's frames unwind. The Stop's `cancelled` close then reaches no
    commit, since the turn's close and the closing write are both fenced on
    the lost segment. The close writes no `studio.turn` line and no `turn`
    outcome, and the stored turn stays open under the other instance's
    lease, for that instance to close."""
    outcomes = _spy_outcomes(monkeypatch)

    class _TakenOverOnUnwindResolver(_HangingResolver):
        async def __call__(self, **kwargs: Any) -> dict[str, Any]:
            try:
                return await super().__call__(**kwargs)
            except asyncio.CancelledError:
                async with shared_engine().begin() as conn:
                    await conn.execute(
                        text(
                            "UPDATE conversations SET lease_segment_id = 'seg_elsewhere', "
                            "lease_owner = 'elsewhere', "
                            "lease_expires_at = extract(epoch FROM now()) + 600"
                        )
                    )
                raise

    resolver = _TakenOverOnUnwindResolver()
    app = build_app(*card_parts(), resolver=resolver)

    with caplog.at_level(logging.INFO, logger="harness.turn.conversation.store"):
        async with app_client(app) as client:
            stream_task = asyncio.ensure_future(
                stream_frames(client, "/api/studio/turn", studio_turn_body())
            )
            await asyncio.wait_for(resolver.entered.wait(), timeout=5)
            await client.post("/api/studio/cancel", json=STOP, headers=AUTH)
            await asyncio.wait_for(stream_task, timeout=5)

    assert _turn_log_lines(caplog, status=None) == []
    assert outcomes == []
    stored = await _other_store().load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert (stored.turns, stored.turn.recorded) == ([], False)
    assert stored.segment is not None and stored.segment.id == "seg_elsewhere"


async def test_a_turn_whose_record_cannot_be_built_does_not_block_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A paused turn whose abandoned record cannot be built leaves one
    minimal record, and the `/turn` that abandons it runs."""

    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("bad plan record")

    monkeypatch.setattr(studio_state_module, "turn_identities", fail)
    app = build_app(*_plan(), *_plan())
    store = app.state.studio.store
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert first[-1]["event"] == "plan.proposed"
        second = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert second[-1]["event"] == "plan.proposed"

    conversation = store.current(PRINCIPAL, CONVERSATION)
    assert conversation is not None
    assert _bare(conversation.turns) == [
        {
            "turn": 1,
            "user": "q with forks",
            "assistant": "",
            "error": "abandoned",
            "price_decisions": {},
        }
    ]


async def test_a_rejection_whose_client_drops_before_the_first_frame_closes_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A client gone from the `/interrupt` that rejects a plan as soon as the
    route starts leaves the turn closed once by the segment's owner, which
    runs on without it: one `studio.turn` line, naming the record the store
    holds for the turn."""
    app = build_app(*_plan())
    store = app.state.studio.store
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(frames, "plan.proposed")
    live = store.current(PRINCIPAL, CONVERSATION)
    assert live is not None
    trace_id = live.trace_id
    sent: list[str] = []
    with caplog.at_level(logging.INFO, logger="harness.turn.conversation.store"):
        await _asgi(
            app,
            "/api/studio/interrupt",
            interrupt_body(plan["interrupt_id"], "reject"),
            sent=sent,
        )

    lines = _turn_log_lines(caplog)
    assert [line["trace_id"] for line in lines] == [trace_id]
    stored = await _other_store().load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    (record,) = stored.turns
    assert (record["trace_id"], record.get("error")) == (trace_id, lines[0]["error"])


async def test_a_rejected_turn_that_recorded_no_caller_logs_the_conversations_caller(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A paused turn whose stored usage names no one, as one paused before
    `TurnUsage` was stored does, takes its caller from the `/interrupt` that rejects
    it, and its `studio.turn` line names it."""
    app = build_app(*_plan())
    store = app.state.studio.store
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(frames, "plan.proposed")
        conversation = store.current(PRINCIPAL, CONVERSATION)
        assert conversation is not None
        conversation.turn.usage = TurnUsage(trace_id=conversation.trace_id)
        await store.save(PRINCIPAL, CONVERSATION)
        # The in-process transport runs each route in this task's context, so
        # `/turn` left its conversation set here. A request reaching another
        # instance starts without one.
        current_conversation_id.set(NO_CONVERSATION)
        with caplog.at_level(logging.INFO, logger="harness.turn.conversation.store"):
            resumed = await stream_frames(
                client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
            )
        assert resumed[-1]["event"] == "done"

    assert [(line["trace_id"], line["caller"]) for line in _turn_log_lines(caplog)] == [
        (conversation.trace_id, conversation_caller(f"{PRINCIPAL}/{CONVERSATION}"))
    ]


@pytest.mark.parametrize("refusal", ["segment-busy", "stale-claim", "failed-claim-save"])
async def test_a_turn_refused_because_another_instance_holds_the_conversation_writes_no_line(
    refusal: str,
    otlp_spans: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `/turn` on a paused conversation whose claim does not land writes
    no `studio.turn` line and no `turn` outcome, since the instance whose
    claim landed owns the paused turn's close. A segment another instance
    holds (`SegmentBusy`) and a lease claim another instance's write beat
    (`ConversationStale` from `StudioStore.claim_turn_lease`) refuse before
    the claim save. A claim save that fails commits no record and so writes
    no line. Each refusal exports once, for the zero-length segment span its
    claim ends."""
    app = build_app(*_plan())
    store = app.state.studio.store
    other = _other_store()
    outcomes = _spy_outcomes(monkeypatch)
    flushes: list[str] = []

    async def flush() -> None:
        flushes.append("flush")

    async def other_instance_claims() -> None:
        await other.load(PRINCIPAL, CONVERSATION)
        other.claim_segment(PRINCIPAL, CONVERSATION)
        await other.save(PRINCIPAL, CONVERSATION)

    async with app_client(app) as client:
        with caplog.at_level(logging.INFO, logger="harness.turn.conversation.store"):
            paused = await stream_frames(
                client, "/api/studio/turn", studio_turn_body("q with forks")
            )
        assert paused[-1]["event"] == "plan.proposed"
        assert [line["status"] for line in _turn_log_lines(caplog, status=None)] == ["paused"]
        caplog.clear()
        if refusal == "segment-busy":
            await other_instance_claims()
        elif refusal == "stale-claim":
            real_claim = store.claim_turn_lease

            async def claim_after_the_other(*args: Any, **kwargs: Any) -> Any:
                store.claim_turn_lease = real_claim  # type: ignore[method-assign]
                raise ConversationStale(CONVERSATION)

            store.claim_turn_lease = claim_after_the_other  # type: ignore[method-assign]
        else:
            real_save = store.save

            async def failing_save(*args: Any, **kwargs: Any) -> bool:
                store.save = real_save  # type: ignore[method-assign]
                raise RuntimeError("store unavailable")

            store.save = failing_save  # type: ignore[method-assign]
        monkeypatch.setattr(claim_module, "flush_telemetry", flush)
        with caplog.at_level(logging.INFO, logger="harness.turn.conversation.store"):
            if refusal == "failed-claim-save":
                with pytest.raises(RuntimeError, match="store unavailable"):
                    await client.post(
                        "/api/studio/turn", json=studio_turn_body("aid to kenya"), headers=AUTH
                    )
            else:
                response = await client.post(
                    "/api/studio/turn", json=studio_turn_body("aid to kenya"), headers=AUTH
                )
                assert response.status_code == 409

    assert _turn_log_lines(caplog, status=None) == []
    assert outcomes == []
    assert flushes == ["flush"]


@pytest.mark.parametrize("claim", ["committed", "overtaken", "not-committed"])
async def test_a_claim_save_that_raises_writes_the_abandoned_close_only_if_it_committed(
    claim: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `/turn` on a paused conversation whose claim save raises after its
    write committed or before it. A claim that landed wrote the paused
    turn's `abandoned` line and outcome as it committed, even when another
    instance's claim saved on top of it after (`overtaken`), and the route
    releases its lease. One that did not land writes neither. No other claim
    can land between this claim's lease and its save, since the lease is
    claimed first (`StudioStore.claim_turn_lease`)."""
    app = build_app(*_plan())
    store = app.state.studio.store
    outcomes = _spy_outcomes(monkeypatch)
    committed = claim in {"committed", "overtaken"}
    other_traces: list[str] = []

    async def claim_elsewhere() -> None:
        other = _other_store()
        conversation = await other.load(PRINCIPAL, CONVERSATION)
        assert conversation is not None
        other_traces.append(conversation.trace_id)
        work = other.draft(PRINCIPAL, CONVERSATION)
        other.claim_segment(PRINCIPAL, CONVERSATION, work)
        work.begin_turn()
        await other.save(PRINCIPAL, CONVERSATION, work)

    async with app_client(app) as client:
        paused = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert paused[-1]["event"] == "plan.proposed"
        live = store.current(PRINCIPAL, CONVERSATION)
        assert live is not None
        paused_trace_id = live.trace_id
        real_save = store.save

        async def save_then_fail(*args: Any, **kwargs: Any) -> bool:
            store.save = real_save  # type: ignore[method-assign]
            if committed:
                await real_save(*args, **kwargs)
            if claim == "overtaken":
                # The claim's lease lapses, as the route that dies here
                # leaves it, so another instance can claim over it.
                claimed = store.current(PRINCIPAL, CONVERSATION)
                assert claimed is not None and claimed.segment is not None
                await store.drop_lease(PRINCIPAL, CONVERSATION, claimed.segment.id)
            if claim == "overtaken":
                await claim_elsewhere()
            if committed:
                raise asyncio.CancelledError  # a timeout once the write landed
            raise RuntimeError("store unavailable")

        store.save = save_then_fail  # type: ignore[method-assign]
        with (
            caplog.at_level(logging.INFO, logger="harness.turn.conversation.store"),
            pytest.raises(asyncio.CancelledError if committed else RuntimeError),
        ):
            await client.post(
                "/api/studio/turn", json=studio_turn_body("aid to kenya"), headers=AUTH
            )

    lines = [(line["trace_id"], line["error"]) for line in _turn_log_lines(caplog)]
    # The other claim closes what its load found open: this claim's new turn.
    elsewhere = [(trace_id, "abandoned") for trace_id in other_traces]
    expected = {
        "committed": [(paused_trace_id, "abandoned")],
        "overtaken": [(paused_trace_id, "abandoned"), *elsewhere],
        "not-committed": [],
    }[claim]
    assert lines == expected
    assert outcomes == expected
    if claim == "committed":
        # The route released the claim its save committed, lease included.
        stored = await _other_store().load(PRINCIPAL, CONVERSATION)
        assert stored is not None and stored.segment is None


@pytest.mark.parametrize(
    ("committed", "span"),
    [(True, ("cancelled", "WARNING")), (False, ("failed", "ERROR"))],
    ids=["committed", "not-committed"],
)
async def test_an_interrupt_whose_claim_save_raises_releases_what_it_committed(
    otlp_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    committed: bool,
    span: tuple[str, str],
) -> None:
    """An `/interrupt` whose claim save raises, its request cancelled once
    the write committed or the save failing before it. A claim that
    committed is released as one: its lease is dropped and its zero-length
    segment span ends `cancelled` (`harness.studio.routes.claim.release_claim`), a
    cancellation and no failure, so a retry of the same answer resumes at
    once instead of meeting the lease until its TTL lapses. One that did not
    commit ends its working copy's span `failed` and leaves the stored lease
    empty too."""
    app = build_app(*_plan())
    store = app.state.studio.store
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        real_save = store.save
        ended = _recording_span_ends(monkeypatch)

        async def save_then_fail(*args: Any, **kwargs: Any) -> bool:
            store.save = real_save  # type: ignore[method-assign]
            if committed:
                await real_save(*args, **kwargs)
                # The request is cancelled once the write landed.
                task = asyncio.current_task()
                assert task is not None
                task.cancel()
                await asyncio.sleep(0)
            raise RuntimeError("store unavailable")

        store.save = save_then_fail  # type: ignore[method-assign]
        body = interrupt_body(plan["interrupt_id"], "reject")
        with pytest.raises(asyncio.CancelledError if committed else RuntimeError):
            await client.post("/api/studio/interrupt", json=body, headers=AUTH)
        task = asyncio.current_task()
        assert task is not None
        while task.cancelling():
            task.uncancel()

        assert ended == [span]
        stored = await _other_store().load(PRINCIPAL, CONVERSATION)
        assert stored is not None and stored.segment is None
        assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()
        retried = await stream_frames(client, "/api/studio/interrupt", body)

    assert frame_events(retried)[-1] == "done"


@pytest.mark.parametrize("route", ["turn", "interrupt"])
async def test_a_claim_save_that_committed_unseen_still_frees_its_lease(route: str) -> None:
    """A claim save whose write committed but whose bookkeeping never
    reached the live state, as a COMMIT that lands and then times out leaves
    it, raises with the live state not holding the claimed segment. The
    route drops that segment's lease all the same, so the next request is
    not refused until the lease's TTL lapses: a `/turn` claims anew, and an
    `/interrupt` retried with the same answer resumes."""
    app = build_app(*_plan(), plain_text_part("Hello."))
    store = app.state.studio.store
    real_take_draft = store._take_draft
    raised: list[str] = []

    def take_draft_raising_once(*args: Any) -> None:
        if not raised:
            raised.append("bookkeeping")
            raise RuntimeError("the commit's acknowledgement was lost")
        real_take_draft(*args)

    async with app_client(app) as client:
        paused = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(paused, "plan.proposed")
        store._take_draft = take_draft_raising_once  # type: ignore[method-assign]
        if route == "turn":
            path, body = "/api/studio/turn", studio_turn_body("aid to kenya")
        else:
            path, body = "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
        with pytest.raises(RuntimeError, match="acknowledgement was lost"):
            await client.post(path, json=body, headers=AUTH)

        stored = await _other_store().load(PRINCIPAL, CONVERSATION)
        assert stored is not None and stored.segment is None
        assert stored.turn_index == (2 if route == "turn" else 1)
        assert raised == ["bookkeeping"]
        retried = await stream_frames(client, path, body)

    assert frame_events(retried)[-1] == "done"


def _cut_at_commit(
    store: StudioStore, how: str, request: asyncio.Task[Any], cut: list[str]
) -> None:
    """Make the next transaction `store` opens land its COMMIT and cut its
    caller there: cancel `request` while the COMMIT runs (`cancelled`), or
    raise as a lost acknowledgement once the COMMIT landed (`ack-lost`).
    Each cut made is named on `cut`."""
    real_transaction = store._transaction

    @asynccontextmanager
    async def cutting() -> Any:
        store._transaction = real_transaction  # type: ignore[method-assign]
        async with real_transaction() as conn:
            yield conn
            if how == "cancelled":
                cut.append(how)
                request.cancel()
        if how == "ack-lost":
            cut.append(how)
            raise ConnectionResetError("the COMMIT's acknowledgement was lost")

    store._transaction = cutting  # type: ignore[method-assign]


async def _post_cut(client: httpx2.AsyncClient, path: str, body: dict[str, Any], how: str) -> None:
    """POST `body`, which the store's cut ends: cancelled, or raising."""
    with pytest.raises(asyncio.CancelledError if how == "cancelled" else ConnectionResetError):
        await client.post(path, json=body, headers=AUTH)
    task = asyncio.current_task()
    assert task is not None
    while task.cancelling():
        task.uncancel()


@pytest.mark.parametrize("how", ["cancelled", "ack-lost"])
async def test_a_turn_whose_lease_claim_is_cut_at_its_commit_frees_the_lease(how: str) -> None:
    """A `/turn` whose lease claim (`StudioStore.claim_turn_lease`) commits
    and is cut there, its request cancelled during the COMMIT or the COMMIT's
    acknowledgement lost, drops that lease before it lets go, so the next
    `/turn` streams at once instead of meeting the lease until its TTL
    lapses."""
    app = build_app(*_plan(), plain_text_part("Hello."))
    store = app.state.studio.store
    real_claim = store.claim_turn_lease
    cuts: list[str] = []

    async def claim_cut_at_commit(*args: Any, **kwargs: Any) -> Any:
        store.claim_turn_lease = real_claim  # type: ignore[method-assign]
        task = asyncio.current_task()
        assert task is not None
        _cut_at_commit(store, how, task, cuts)
        return await real_claim(*args, **kwargs)

    async with app_client(app) as client:
        paused = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert paused[-1]["event"] == "plan.proposed"
        store.claim_turn_lease = claim_cut_at_commit  # type: ignore[method-assign]
        await _post_cut(client, "/api/studio/turn", studio_turn_body("aid to kenya"), how)

        stored = await _other_store().load(PRINCIPAL, CONVERSATION)
        assert stored is not None and stored.segment is None
        retried = await stream_frames(client, "/api/studio/turn", studio_turn_body("aid to kenya"))

    assert cuts == [how]
    assert frame_events(retried)[-1] == "done"


@pytest.mark.parametrize("how", ["cancelled", "ack-lost"])
async def test_a_stop_whose_claim_save_is_cut_at_its_commit_frees_the_lease(how: str) -> None:
    """A `/cancel` on a paused turn claims a lease of its own with a save
    (`_stop_turn_at`). Cut at that save's COMMIT, its request cancelled or
    the acknowledgement lost, it drops that lease before it lets go, so the
    next `/turn` is not refused until the lease's TTL lapses."""
    app = build_app(*_plan(), plain_text_part("Hello."))
    store = app.state.studio.store
    real_save = store.save
    cuts: list[str] = []

    async def save_cut_at_commit(*args: Any, **kwargs: Any) -> bool:
        if kwargs.get("stopping"):
            store.save = real_save  # type: ignore[method-assign]
            task = asyncio.current_task()
            assert task is not None
            _cut_at_commit(store, how, task, cuts)
        return await real_save(*args, **kwargs)

    async with app_client(app) as client:
        paused = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        assert paused[-1]["event"] == "plan.proposed"
        store.save = save_cut_at_commit  # type: ignore[method-assign]
        await _post_cut(client, "/api/studio/cancel", STOP, how)

        stored = await _other_store().load(PRINCIPAL, CONVERSATION)
        assert stored is not None and stored.segment is None
        retried = await stream_frames(client, "/api/studio/turn", studio_turn_body("aid to kenya"))

    assert cuts == [how]
    assert frame_events(retried)[-1] == "done"


async def test_an_interrupt_that_fails_before_its_claim_save_drops_no_lease(
    otlp_spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An `/interrupt` that fails after it claimed its segment on the working
    copy and before its claim save started stored no lease, so it drops
    none, and ends its span `failed`."""
    app = build_app(*_plan())
    store = app.state.studio.store
    dropped: list[str] = []
    real_drop = store.drop_lease

    async def drop(principal: str, conversation_id: str, segment_id: str, **kwargs: Any) -> None:
        dropped.append(segment_id)
        await real_drop(principal, conversation_id, segment_id, **kwargs)

    def take_identity_raising(self: Any, **_: Any) -> None:
        raise RuntimeError("the identity could not be read")

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        ended = _recording_span_ends(monkeypatch)
        store.drop_lease = drop  # type: ignore[method-assign]
        monkeypatch.setattr(
            studio_state_module.ConversationState, "take_identity", take_identity_raising
        )
        with pytest.raises(RuntimeError, match="identity could not be read"):
            await client.post(
                "/api/studio/interrupt",
                json=interrupt_body(plan["interrupt_id"], "reject"),
                headers=AUTH,
            )

    assert dropped == []
    assert ended == [("failed", "ERROR")]
    assert not store.lock_for(PRINCIPAL, CONVERSATION).locked()


async def test_an_interrupts_claim_save_carries_the_identity_a_turn_recorded_no_one_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A paused turn whose `/turn` recorded no one takes the `/interrupt`
    request's account before that route's claim save, so another instance
    that loads the conversation right after the save sees the account
    beside the claimed segment."""
    monkeypatch.setattr(turn_module, "TurnUsage", lambda **_: TurnUsage())
    account = "a" * 64
    app = build_app(*_plan(), settings=Settings(studio_api_token="test-token"))
    store = app.state.studio.store
    seen: list[tuple[str | None, bool]] = []

    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        live = store.current(PRINCIPAL, CONVERSATION)
        assert live is not None and live.turn.usage.account is None
        real_save = store.save

        async def save_then_reload(*args: Any, **kwargs: Any) -> bool:
            store.save = real_save  # type: ignore[method-assign]
            wrote = await real_save(*args, **kwargs)
            reloaded = await _other_store().load(PRINCIPAL, CONVERSATION)
            assert reloaded is not None
            seen.append((reloaded.turn.usage.account, reloaded.segment is not None))
            return wrote

        store.save = save_then_reload  # type: ignore[method-assign]
        response = await client.post(
            "/api/studio/interrupt",
            json=interrupt_body(plan["interrupt_id"], "reject"),
            headers={**AUTH, "x-dfo-account": account},
        )

    assert response.status_code == 200
    assert seen == [(account, True)]


class _SpecNotingResolver(_HangingResolver):
    """Hangs like `_HangingResolver`, and notes a fetched spec as its
    cancellation unwinds it, as a `get_data` call that lands while the
    stream stops does."""

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        try:
            return await super().__call__(**kwargs)
        except asyncio.CancelledError:
            note_spec_use("fetched", "spec_unwound")
            raise


async def test_a_stopped_turn_logs_the_specs_its_unwind_noted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A Stop closes the turn once the work has unwound, in the segment's
    closing write (`StudioStore.close_segment`), so the turn's one
    `cancelled` line lists a spec noted during the unwind, and the store
    already holds the record the line names: the next turn finds nothing
    open to abandon."""
    caplog.set_level(logging.INFO, logger="harness.turn.conversation.store")
    resolver = _SpecNotingResolver()
    app = build_app(*card_parts(), resolver=resolver)
    async with app_client(app) as client:
        stream_task = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", studio_turn_body())
        )
        await asyncio.wait_for(resolver.entered.wait(), timeout=5)
        cancel = await client.post("/api/studio/cancel", json=STOP, headers=AUTH)
        assert cancel.status_code == 204
        await asyncio.wait_for(stream_task, timeout=5)

    assert [(line["error"], line["fetched_specs"]) for line in _turn_log_lines(caplog)] == [
        ("cancelled", ["spec_unwound"])
    ]
    stored = await _other_store().load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert stored.turn.recorded
    (record,) = stored.turns
    assert (record["error"], record["usage"]["fetched_specs"]) == ("cancelled", ["spec_unwound"])


async def test_a_pause_logs_one_paused_line_and_the_close_logs_its_own(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cursor write that pauses the turn on its plan card
    (`TurnStore.pause`) writes one `studio.turn` line with status `paused`
    and one outcome marked paused. The closing write after it writes no
    second one. The rejection that closes the turn later writes its own
    `closed` line under the same trace id."""
    outcomes = _spy_outcomes(monkeypatch, paused=True)
    caplog.set_level(logging.INFO, logger="harness.turn.conversation.store")
    app = build_app(*_plan())
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("q with forks"))
        plan = frame_of(first, "plan.proposed")
        live = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
        assert live is not None
        trace_id = live.trace_id
        assert [
            (line["trace_id"], line["status"], line["error"])
            for line in _turn_log_lines(caplog, status=None)
        ] == [(trace_id, "paused", None)]
        await stream_frames(
            client, "/api/studio/interrupt", interrupt_body(plan["interrupt_id"], "reject")
        )

    assert [
        (line["trace_id"], line["status"]) for line in _turn_log_lines(caplog, status=None)
    ] == [(trace_id, "paused"), (trace_id, "closed")]
    assert outcomes == [(trace_id, True), (trace_id, False)]


def test_a_spec_use_heard_after_the_conversation_moved_to_another_turn_is_dropped() -> None:
    """The sink a turn's request sets names that turn's trace: a use heard
    while the conversation still holds it lands, one heard once a later turn
    began is dropped."""
    conversation = ConversationState(conversation_id=CONVERSATION)
    conversation.begin_turn()
    store = SimpleNamespace(current=lambda principal, conversation_id: conversation)
    # `current` is all the sink reads of its store.
    note = _spec_use_sink(store, PRINCIPAL, CONVERSATION, conversation.trace_id)  # type: ignore[arg-type]

    note("fetched", "spec_a")
    assert conversation.turn.usage.fetched_specs == ["spec_a"]
    conversation.begin_turn()
    note("fetched", "spec_b")

    assert conversation.turn.usage.fetched_specs == []


def test_a_spec_use_heard_after_the_turn_is_recorded_is_dropped() -> None:
    conversation = ConversationState(conversation_id=CONVERSATION)
    conversation.begin_turn()
    store = SimpleNamespace(current=lambda principal, conversation_id: conversation)
    note = _spec_use_sink(store, PRINCIPAL, CONVERSATION, conversation.trace_id)  # type: ignore[arg-type]

    conversation.close_turn(final_text="done")
    note("fetched", "spec_late")
    note("drawn", "spec_late")

    assert conversation.turn.usage.fetched_specs == []
    assert conversation.turn.usage.drawn_specs == []


# --- the user's licence to read projected years across turns -------------------

# A run of projected years, as a route 4 part's coverage lists it (`held_back_runs`).
_PROJECTED_RUN = {"source": "dc/wb_ids", "start_year": 2026, "end_year": 2030}


def _projected_envelope() -> dict[str, Any]:
    """A search answer reading SPEC_A, whose coverage states IDS's projections."""
    answer = definite_envelope(spec_id=SPEC_A)
    answer["parts"][0]["coverage"]["held_back_runs"] = [_PROJECTED_RUN]
    return answer


def _window(start: int, end: int, *include: str) -> dict[str, Any]:
    window: dict[str, Any] = {"kind": "range", "start_year": start, "end_year": end}
    return {**window, "include": list(include)} if include else window


def _window_edit(window: Mapping[str, Any]) -> dict[str, Any]:
    """The `fetch` edit setting `window`, a range as `_window` states one, as a `/v2`
    definition's window."""
    return {"set": {"window": dataset_window(window)}}


@pytest.mark.parametrize(
    "turns",
    [
        pytest.param(
            [
                (
                    "Kenya debt service 2020 to 2030 including projections",
                    TextReading(named_years=(2020, 2030), projection=True),
                    _window(2020, 2030, "projected"),
                    _window(2020, 2030, "projected"),
                ),
                (
                    "and for Uganda?",
                    TextReading(),
                    _window(2020, 2030, "projected"),
                    _window(2020, 2030, "projected"),
                ),
            ],
            id="a-follow-up-carries-the-licence",
        ),
        pytest.param(
            [
                (
                    "Kenya debt service projections to 2030",
                    TextReading(named_years=(2030,), projection=True),
                    _window(2015, 2030, "projected"),
                    _window(2015, 2030, "projected"),
                ),
                (
                    "just show 2015 to 2020",
                    TextReading(named_years=(2015, 2020)),
                    _window(2015, 2020),
                    _window(2015, 2020),
                ),
                (
                    "and for Uganda?",
                    TextReading(),
                    _window(2015, 2030, "projected"),
                    _window(2015, 2030),
                ),
            ],
            id="a-turn-answered-without-include-withdraws-it",
        ),
    ],
)
async def test_the_licence_the_users_words_set_holds_for_later_turns(
    turns: list[tuple[str, TextReading, dict[str, Any], dict[str, Any]]],
) -> None:
    """Each typed turn reads its words once as it opens and updates the
    conversation's licence, which the turn's close keeps for the next. A
    follow-up naming no year carries it, so "and for Uganda?" is served the
    projections turn 1 asked for. A turn whose words name years without
    asking about the future replaces it even when its own fetch asks for no
    projected year, so a later follow-up is served none."""
    readings = {words: reading for words, reading, _, _ in turns}
    reads: list[list[str]] = []

    async def reader(texts: Sequence[str]) -> list[TextReading]:
        reads.append(list(texts))
        return [readings[text] for text in texts]

    script = [
        part
        for _, _, window, _ in turns
        for part in (
            search_call("debt service"),
            fetch_call(SPEC_A, edit=_window_edit(window)),
            plain_text_part("Here it is."),
        )
    ]
    executor = ScriptedExecutor()
    app = build_app(
        *script,
        resolver=CannedSearch(*[_projected_envelope() for _ in turns]),
        executor=executor,
        stated_scope=reader,
    )
    async with serving_apis(_CopyingApis()), app_client(app) as client:
        for words, *_ in turns:
            frames = await stream_frames(client, "/api/studio/turn", studio_turn_body(words))
            assert frame_events(frames)[-1] == "done"

    sent = [args["scope"]["window"] for args in _fetched(executor)]
    assert sent == [served for *_, served in turns]
    assert reads == [[words] for words, *_ in turns]


async def test_a_turn_that_never_reads_its_licence_still_keeps_it_at_its_close() -> None:
    """The read the seed starts goes on while the turn runs, and a turn
    answered with no fetch, which never reads its licence, takes that read as
    it ends, so its close keeps the licence and the next turn's fetch is
    served the projections the first turn's words asked for."""
    readings = {
        "Kenya debt service projections to 2030": TextReading(named_years=(2030,), projection=True),
        "and for Uganda?": TextReading(),
    }
    reads: list[list[str]] = []

    async def reader(texts: Sequence[str]) -> list[TextReading]:
        reads.append(list(texts))
        return [readings[text] for text in texts]

    executor = ScriptedExecutor()
    app = build_app(
        plain_text_part("Which years should I show?"),
        search_call("debt service"),
        fetch_call(SPEC_A, edit=_window_edit(_window(2015, 2030, "projected"))),
        plain_text_part("Here it is."),
        resolver=CannedSearch(_projected_envelope()),
        executor=executor,
        stated_scope=reader,
    )
    async with serving_apis(_CopyingApis()), app_client(app) as client:
        for words in readings:
            frames = await stream_frames(client, "/api/studio/turn", studio_turn_body(words))
            assert frame_events(frames)[-1] == "done"

    sent = [args["scope"]["window"] for args in _fetched(executor)]
    assert sent == [_window(2015, 2030, "projected")]
    assert reads == [[words] for words in readings]


async def test_a_stated_scope_read_that_raises_licenses_nothing_and_the_turn_answers() -> None:
    """A reader fault outside `LiveApisError`, such as a reading that fails
    validation, is logged as the turn opens and records nothing, so the fetch
    reads the words again. That read's fault is logged too, the fetch is
    served no projected year, and the turn still answers."""
    reads: list[list[str]] = []

    async def reader(texts: Sequence[str]) -> list[TextReading]:
        reads.append(list(texts))
        raise ValueError("a provider option outside the contract")

    executor = ScriptedExecutor()
    app = build_app(
        search_call("debt service"),
        fetch_call(SPEC_A, edit=_window_edit(_window(2020, 2030, "projected"))),
        plain_text_part("Here it is."),
        resolver=CannedSearch(_projected_envelope()),
        executor=executor,
        stated_scope=reader,
    )
    words = "Kenya debt service 2020 to 2030 including projections"
    async with serving_apis(_CopyingApis()), app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", studio_turn_body(words))

    assert frame_events(frames)[-1] == "done"
    sent = [args["scope"]["window"] for args in _fetched(executor)]
    assert sent == [_window(2020, 2030)]
    assert reads == [[words], [words]]


_SECOND = json.loads(json.dumps(COMPONENT).replace("cmp_01test0001", "cmp_01test0002"))


def _swaps_the_card() -> tuple[types.Part, ...]:
    """What the agent does to replace `_card`'s card: it removes it and
    fetches in one response, which is no lone removal the harness answers
    itself, then draws another card."""
    return (
        reply(call_part("remove_cards", {"component_ids": ["cmp_01test0001"]}), fetch_call(SPEC_A)),
        make_charts_call(chart(FRAME_A, type_="stat_card", title="Aid to Uganda")),
        plain_text_part("Swapped."),
    )


class _SearchesThenHangs:
    """Answers the first search with `_search()`'s envelope and hangs on the
    next, setting `entered`, as a slow upstream does while the client
    leaves."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self._first = canned_search()

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        if not self.entered.is_set() and not getattr(self, "_answered", False):
            self._answered = True
            return await self._first(**kwargs)
        self.entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


def _removal_order(frames: list[dict[str, Any]]) -> list[str]:
    """The removal's and the drawing's lines and the canvas updates, in
    stream order, up to the update that follows the removal."""
    order = [
        f"{f['tool']}:{f['status']}" if f["event"] == "activity.step" else f["event"]
        for f in frames
        if f["event"] == "composition.updated"
        or (f["event"] == "activity.step" and f.get("tool") in {"remove_cards", "make_charts"})
    ]
    return order[: order.index("composition.updated") + 1]


_BASE_REMOVAL = ["remove_cards:running", "composition.updated"]
_HELD_REMOVAL = [
    "remove_cards:running",
    "remove_cards:complete",
    "make_charts:running",
    "composition.updated",
]


@pytest.mark.parametrize(
    ("hold", "order"),
    [
        ({}, _BASE_REMOVAL),
        ({"hold_removals": False}, _BASE_REMOVAL),
        ({"hold_removals": True}, _HELD_REMOVAL),
    ],
    ids=["absent", "false", "true"],
)
@pytest.mark.parametrize("route", ["turn", "interrupt", "resume"])
async def test_each_streaming_route_holds_a_removal_only_when_its_body_asks(
    route: str, hold: dict[str, Any], order: list[str]
) -> None:
    """A turn replaces the card an earlier turn drew: it removes it, then
    draws another, on a `/turn`, on the `/interrupt` that answers its
    question, or on the `/resume` of a turn whose client left. Without
    `hold_removals` in that request's body, the canvas update goes out as
    the removal's answer is read, before its line closes. With it, the
    update follows the line that draws the new card."""
    executor = ScriptedExecutor([*card_results(), *card_results(_SECOND)])
    resolver = _SearchesThenHangs()
    before = (*_ask("A", "B"),) if route == "interrupt" else ()
    before += (search_call("aid to Uganda"),) if route == "resume" else ()
    app = build_app(
        *card_parts(), *before, *_swaps_the_card(), resolver=resolver, executor=executor
    )
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body())
        second = studio_turn_body("swap the card")
        match route:
            case "turn":
                frames = await stream_frames(client, "/api/studio/turn", {**second, **hold})
            case "interrupt":
                asked = await stream_frames(client, "/api/studio/turn", second)
                frames = await stream_frames(
                    client, "/api/studio/interrupt", {**_ask_answer(asked, 0), **hold}
                )
            case _:
                await _asgi(app, "/api/studio/turn", second, disconnect_after=resolver.entered)
                body = {
                    "kind": "turn.resume",
                    "schema_version": 1,
                    "conversation_id": CONVERSATION,
                    "turn_index": 2,
                }
                frames = await stream_frames(client, "/api/studio/resume", {**body, **hold})

    assert frame_events(frames)[-1] == "done"
    assert _removal_order(frames) == order
    (removal,) = [
        f
        for f in frames
        if f["event"] == "composition.updated"
        and not any(b["component_id"] == "cmp_01test0002" for b in f["manifest"]["blocks"])
    ]
    assert removal["manifest"]["blocks"] == []


@pytest.mark.parametrize(
    ("hold", "held"),
    [({}, False), ({"hold_removals": True}, True)],
    ids=["absent", "true"],
)
@pytest.mark.parametrize("route", ["interrupt", "resume"])
async def test_a_replayed_pause_takes_hold_removals_from_its_body(
    monkeypatch: pytest.MonkeyPatch, route: str, hold: dict[str, Any], held: bool
) -> None:
    """A pause the client never read is sent again with no node run
    (`_replay_pause`): on `/interrupt`, the retried answer of a stream whose
    closing write kept the answered entry; on `/resume`, a turn whose
    closing write failed. A replay runs no node, so no removal of its own
    orders its frames: its segment takes the body's `hold_removals`, which
    decides how it reports one this instance owes."""
    built: list[tuple[bool, bool]] = []

    class _Seen(runner.SegmentWork):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            built.append((kwargs.get("replay", False), kwargs.get("hold_removals", False)))
            super().__init__(*args, **kwargs)

    clock = await StoreClock.start(shared_engine())
    store = StudioStore(shared_engine(), **clock.store_kwargs)
    script = (*_ask("reading A", "reading B"), *_ask("C", "D"), plain_text_part("Done."))
    app = build_app(*script, store=store)
    real_close = store.close_segment
    closes: list[int] = []

    async def close(*args: Any, **kwargs: Any) -> SegmentClose:
        closes.append(1)
        if route == "resume" and len(closes) == 1:
            return SegmentClose.FAILED
        return await real_close(*args, **kwargs)

    store.close_segment = close  # type: ignore[method-assign]
    async with app_client(app) as client:
        first = await stream_frames(client, "/api/studio/turn", studio_turn_body("ambiguous q"))
        if route == "interrupt":
            body = _ask_answer(first, 1)
            with monkeypatch.context() as patch:
                patch.setattr(ConversationState, "drop_resuming", lambda self, segment_id: None)
                await stream_frames(client, "/api/studio/interrupt", body)
            monkeypatch.setattr(segment_module, "SegmentWork", _Seen)
            replayed = await stream_frames(client, "/api/studio/interrupt", {**body, **hold})
        else:
            assert first[-1]["event"] == "error"
            await clock.advance(segment.SEGMENT_TTL_S + 1)
            monkeypatch.setattr(segment_module, "SegmentWork", _Seen)
            resume = {
                "kind": "turn.resume",
                "schema_version": 1,
                "conversation_id": CONVERSATION,
                "turn_index": 1,
            }
            replayed = await stream_frames(client, "/api/studio/resume", {**resume, **hold})

    assert frame_events(replayed)[-1] == "elicitation.request"
    assert built == [(True, held)]


_THIRD = json.loads(json.dumps(COMPONENT).replace("cmp_01test0001", "cmp_01test0003"))


@pytest.mark.parametrize(
    ("hold", "again", "draws"),
    [
        (False, False, True),
        (True, False, True),
        (True, False, False),
        (True, True, True),
    ],
    ids=["absent", "held-draws", "held-never-draws", "held-two-removals"],
)
async def test_a_held_removal_waits_through_a_multi_step_turn_on_turn(
    hold: bool, again: bool, draws: bool
) -> None:
    """A follow-up removes a card and searches in one response, fetches in
    the next (removing the other card too when `again`), then draws and
    answers, or only answers. With `hold_removals`, one update drops the
    removed cards: right after the drawing line and before the new card,
    or, when nothing is drawn, after the reply's text and before `done`.
    Without it, the update goes out as the removal's answer is read."""
    executor = ScriptedExecutor(
        [
            *card_results(),
            {"outcome": "ok", "frame_refs": [], "component": _SECOND},
            *card_results(_THIRD),
        ]
    )
    removal = ("remove_cards", {"component_ids": ["cmp_01test0001"]})
    second = ("remove_cards", {"component_ids": ["cmp_01test0002"]})
    follow_up = (
        reply(call_part(*removal), search_call("aid to Uganda")),
        reply(*((call_part(*second),) if again else ()), fetch_call(SPEC_A)),
        *(
            (make_charts_call(chart(FRAME_A, type_="stat_card", title="Aid to Uganda")),)
            if draws
            else ()
        ),
        plain_text_part("Swapped." if draws else "Removed."),
    )
    app = build_app(*card_parts(charts=2), *follow_up, resolver=canned_search(2), executor=executor)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body())
        body = {**studio_turn_body("swap the cards"), **({"hold_removals": True} if hold else {})}
        frames = await stream_frames(client, "/api/studio/turn", body)

    order = [
        f"{f['tool']}:{f['status']}" if f["event"] == "activity.step" else f["event"]
        for f in frames
        if f["event"] in {"composition.updated", "component.created", "message.complete", "done"}
        or (f["event"] == "activity.step" and f.get("tool") in {"remove_cards", "make_charts"})
    ]
    removals = [
        index
        for index, f in enumerate(frames)
        if f["event"] == "composition.updated"
        and not any(b["component_id"] == "cmp_01test0003" for b in f["manifest"]["blocks"])
    ]
    assert frame_events(frames)[-1] == "done"
    if not hold:
        assert order[:2] == ["remove_cards:running", "composition.updated"]
        return
    (shown,) = removals
    left = [b["component_id"] for b in frames[shown]["manifest"]["blocks"]]
    assert left == ([] if again else ["cmp_01test0002"])
    update = order.index("composition.updated")
    if draws:
        assert order[update - 1] == "make_charts:running"
        assert order[update + 1] == "component.created"
    else:
        assert order[update - 1 :] == ["message.complete", "composition.updated", "done"]


@pytest.mark.parametrize(
    ("option_id", "user_words"),
    [("prices:constant", True), (SERVED_READING, False), (GO_ON, False)],
    ids=["prices-option", "stated-drop-reading", "going-on-with-some-asks"],
)
def test_a_pick_of_a_code_written_reading_adds_no_words_of_the_users(
    option_id: str, user_words: bool
) -> None:
    """A pick of a prices option is the user's words in the turn's record. A pick of a
    reading of the question about a stated choice Search left out, or of going on with some
    asks, names a label code wrote, which Search would read as scope the user stated, so it is none."""
    label = "bilateral flows to countries and regions, in constant 2024 USD"
    pending = PendingInterrupt(
        adk_id="int_1",
        kind="elicitation",
        questions=(
            PendingQuestion(id="q1", question="Which should this use?", options={option_id: label}),
        ),
    )
    body = InterruptResponse.model_validate(
        interrupt_body("int_1", "answer", answers={"q1": _pick(option_id)})
    )

    assert answer_turn_lines(pending, body) == [(label, user_words)]
