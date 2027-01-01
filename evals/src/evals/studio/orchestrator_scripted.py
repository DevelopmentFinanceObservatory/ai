"""The studio, scripted: real turn graph, real agents, no model.

This builds the studio `harness.server` serves and replaces only what a model or an upstream would
answer. Each `plan` call goes through the served lowering, admission and translation, so the graph's
approval, execution and hand-back nodes run on the plan the planner compiled. Every model request
and tool call is kept in `log`, so a check can read what each model was shown.
"""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2
from analysis_mcp.server import mcp as analysis_mcp
from common.apis.models import StatedScopeEntry, StatedScopeReading
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.search.answer_route import structured_answer
from data_mcp.server import mcp as data_mcp
from fastapi import FastAPI
from google.genai import types
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.host.answers import content_on_spans
from harness.agents.host.events import GraphEvent
from harness.agents.models.gemini_model import gemini_model
from harness.agents.models.settings import AgentSettings
from harness.agents.models.surface import check_studio_models
from harness.agents.orchestrator.agent import orchestrator_agent
from harness.agents.planner.call import PlannerCall
from harness.agents.planner.translate.tool import Translate, build_translate
from harness.graph.workflow import studio_graph
from harness.pipeline.contracts import ResolverError
from harness.pipeline.execution.ledger import InMemoryRunLedger
from harness.pipeline.execution.statistics import no_label_refs
from harness.pipeline.stated_scope import StatedScopeReader, TextReading
from harness.pipeline.surface.context import current_conversation_id
from harness.pipeline.surface.parent import list_tool_schemas
from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
)
from harness.settings import HistorySettings, Settings
from harness.studio.routes.router import create_studio_router
from harness.studio.runner import StudioRunner
from harness.tools.build import build_orchestrator_tools
from harness.turn.budget import current_turn_budget
from harness.turn.conversation.store.live import make_carried_history
from harness.turn.conversation.store.store import StudioStore
from harness.turn.loop import Graph
from harness.turn.store import TurnStore
from harness.wiring import handing_back_planner_failures
from presentation_mcp.assembler import holder
from presentation_mcp.assembler.contract import AdmittedRelease, ChartLimits
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.data_mcp_definitions import SearchStub, StubDataset, serving_apis
from testkit.harness.scripted import (
    ModelRequest,
    ScriptedExecutor,
    ScriptedSurface,
    scripted_client,
    scripted_publish_result,
)
from testkit.harness.scripted_plan import scripted_fetch_series_stats
from testkit.harness.scripted_tools import canned_digest
from testkit.identity_v2 import made

# The run also reports the case as under-scripted, so a turn nothing drove cannot pass.
_EXHAUSTED_TEXT = "done"
# The studio accepts any non-empty token when `Settings` names none.
_TOKEN = "orchestrator-eval"
_ORCHESTRATOR_MODEL = "orchestrator-script"


class Log:
    """What a case recorded, in order: a `kind` of `turn`, `request` or `call` per entry.

    A call's `layer` is `step`, `executor`, `discovery` or `translation`.
    """

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self.exhausted: list[str] = []

    def mark_turn(self, index: int) -> None:
        self.entries.append({"kind": "turn", "index": index})

    def translated(self, answer: Mapping[str, Any]) -> None:
        self.entries.append(
            {
                "kind": "call",
                "layer": "translation",
                "tool": "translate",
                "outcome": answer.get("outcome"),
                "code": answer.get("code"),
                "response": copy.deepcopy(dict(answer)),
            }
        )

    def record_request(self, agent: str, *, system: str, contents: Sequence[types.Content]) -> None:
        self.entries.append(
            {
                "kind": "request",
                "agent": agent,
                "system": system,
                "contents": [
                    content.model_dump(mode="json", exclude_none=True) for content in contents
                ],
            }
        )


def _part_from_step(step: Mapping[str, Any]) -> types.Part:
    if "call" in step:
        return types.Part.from_function_call(name=step["call"], args=dict(step.get("args") or {}))
    return types.Part.from_text(text=step["text"])


class OrchestratorScript:
    def __init__(self, *, script: list[types.Part], log: Log) -> None:
        self._script = script
        self._log = log

    def __call__(self, request: ModelRequest) -> types.Part:
        self._log.record_request(
            "orchestrator", system=request.system_text, contents=request.contents
        )
        if self._script:
            return self._script.pop(0)
        self._log.exhausted.append("orchestrator")
        return types.Part.from_text(text=_EXHAUSTED_TEXT)


class PlannerScript:
    def __init__(self, *, script: list[types.Part], log: Log) -> None:
        self._script = script
        self._log = log

    def __call__(self, request: ModelRequest) -> types.Part:
        self._log.record_request("planner", system=request.system_text, contents=request.contents)
        if self._script:
            return self._script.pop(0)
        self._log.exhausted.append("planner")
        return types.Part.from_text(text=_EXHAUSTED_TEXT)


def search_answer(result: Mapping[str, Any]) -> dict[str, Any]:
    parts = []
    for index, part in enumerate(result["parts"]):
        built: dict[str, Any] = {"index": index, "status": part["status"]}
        if part["status"] == "definite":
            built |= _offered(part) | _served(part)
        elif part["status"] == "candidates":
            built |= {
                "candidates": [_offered(candidate) for candidate in part["candidates"]],
                "names": [],
            }
        else:
            raise ValueError(f"a canned search part is definite or candidates: {part['status']}")
        built["warnings"] = [
            {"code": warning["code"], "severity": "warn", "detail": warning["message"]}
            for warning in part.get("warnings") or []
        ]
        parts.append(built)
    return {"status": parts[0]["status"], "release": "b" * 64, "parts": parts}


def _offered(part: Mapping[str, Any]) -> dict[str, Any]:
    spec_id = part["spec_id"]
    return {
        "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        "sentence": part["sentence"],
    }


def _served(part: Mapping[str, Any]) -> dict[str, Any]:
    first, last = part.get("coverage", [2010, 2024])
    return {
        "coverage": {"kind": "exact", "from": first, "to": last, "rows": last - first + 1},
        "members": {"count": 1, "exact": True, "served": 1},
        "names": [
            {
                "about": "where:",
                "kind": "place",
                "label": label,
                "node": f"country/{label[:3].upper()}",
                "origin": "asked",
            }
            for label in part.get("entities", ["Kenya"])
        ],
        "alternatives": [],
    }


def stored_datasets(scenario: Mapping[str, Any]) -> tuple[StubDataset, ...]:
    parts = {
        part["spec_id"]: part
        for result in [*(scenario.get("search") or ()), *(scenario.get("translator_search") or ())]
        for part in result["parts"]
        if part["status"] == "definite"
    }
    return tuple(
        StubDataset(
            part=search_answer({"parts": [part]})["parts"][0],
            definition=made(
                family="provenance/ScriptedCase@LifeExpectancy_Person",
                shape={"measure": "LifeExpectancy_Person"},
                window={"kind": "range", "from": first, "to": last},
            ),
        )
        for part in parts.values()
        for first, last in [part.get("coverage", [2010, 2024])]
    )


class CannedResolver:
    def __init__(self, results: list[Mapping[str, Any]]) -> None:
        self._results = list(results)

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        if not self._results:
            raise ResolverError("the case scripted no further search result")
        result = self._results.pop(0)
        return await canned_digest(search_answer(result), parts=kwargs.get("parts"))


class LoggingExecutor(ScriptedExecutor):
    def __init__(self, *, log: Log) -> None:
        self._log = log

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None) -> Any:
        result = await super().__call__(tool=tool, args=args, on_progress=on_progress)
        refusal = result.get("refusal") or {}
        self._log.entries.append(
            {
                "kind": "call",
                "layer": "executor",
                "tool": tool,
                "arguments": copy.deepcopy(args),
                "outcome": "ok" if result.get("outcome") == "ok" else "refused",
                "code": refusal.get("code"),
            }
        )
        return result


class LoggingSurface(ScriptedSurface):
    """`real_schemas` are the tool schemas a compiled plan is pinned to."""

    def __init__(
        self, *, log: Log, refusals: Mapping[str, Mapping[str, str]], real_schemas: bool = False
    ) -> None:
        super().__init__()
        self._log = log
        self._refusals = refusals
        self._real_schemas = real_schemas

    async def list_tools(self) -> list[ToolSchema]:
        return await _real_schemas() if self._real_schemas else await super().list_tools()

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        refusal = self._refusals.get(str(arguments.get("spec_id"))) if op == "get_data" else None
        if refusal is not None:
            body = {"fix": {}, "message": "the case's scripted refusal", **refusal}
            result = ToolCallResult(is_error=True, structured_content=body, text=body["message"])
        else:
            result = await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        self._log.entries.append(
            {
                "kind": "call",
                "layer": "step",
                "tool": op,
                "arguments": copy.deepcopy(dict(arguments)),
                "outcome": "refused" if result.is_error else "ok",
                "code": (result.structured_content or {}).get("code") if result.is_error else None,
            }
        )
        return result


class CannedDataSurface(ScriptedSurface):
    """It answers the real servers' schemas, as the case's `LoggingSurface` does, so the compiled
    workflow runs on the scripted executor.
    """

    def __init__(self, *, log: Log, searches: list[Mapping[str, Any]]) -> None:
        super().__init__()
        self._log = log
        self._searches = searches

    async def list_tools(self) -> list[ToolSchema]:
        return await _real_schemas()

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        if op == "describe":
            return ToolCallResult(is_error=True, structured_content={"code": "unavailable"})
        if op != "search":
            return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        if not self._searches:
            raise ToolSurfaceUnavailableError(
                "the case scripted no further translator search", retryable=False
            )
        answer = search_answer(self._searches.pop(0))
        self._log.entries.append(
            {
                "kind": "call",
                "layer": "discovery",
                "tool": "search",
                "arguments": copy.deepcopy(dict(arguments)),
                "outcome": "ok",
                "code": None,
            }
        )
        return ToolCallResult(
            is_error=False,
            structured_content=structured_answer(answer),
            meta={SEARCH_ANSWER_META_KEY: answer},
        )


_STATED_SCOPE_READINGS = (
    Path(__file__).resolve().parents[4]
    / "services/harness/tests/fixtures/agents/stated_scope_readings.json"
)


_RECORDED_RELEASE = (
    Path(__file__).resolve().parents[4] / "services/presentation-mcp/tests/fixtures/release.json"
)


def _recorded_release() -> AdmittedRelease:
    document = json.loads(_RECORDED_RELEASE.read_text())
    return AdmittedRelease(
        catalog_version=document["catalog_version"],
        limits=ChartLimits.from_mapping(document["limits"]),
    )


class CannedStatedScope:
    """A text with no recorded answer fails the call, so a scripted run reads no live route."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self._readings: dict[str, Any] = json.loads(_STATED_SCOPE_READINGS.read_text())["readings"]

    async def __call__(self, texts: Sequence[str]) -> list[TextReading]:
        self.calls.append(list(texts))
        missing = [text for text in texts if text not in self._readings]
        if missing:
            raise LookupError(f"no recorded stated-scope reading for {missing}")
        return [TextReading.of(_reading(self._readings[text])) for text in texts]

    async def aclose(self) -> None:
        return None


def _reading(answer: Mapping[str, Any]) -> StatedScopeReading:
    return StatedScopeReading(
        entries=tuple(
            StatedScopeEntry(
                axis=entry["axis"], option_id=entry["option_id"], words=entry["origin"]["text"]
            )
            for entry in answer["entries"]
        ),
        total=answer["total"],
        sums_providers=answer["sums_providers"],
        mentions=tuple(answer["mentions"]),
    )


def build_stated_scope_reader(settings: Settings) -> CannedStatedScope:
    return CannedStatedScope()


_REAL_SCHEMAS: list[ToolSchema] = []


async def _real_schemas() -> list[ToolSchema]:
    if not _REAL_SCHEMAS:
        _REAL_SCHEMAS.extend(await list_tool_schemas((data_mcp, analysis_mcp)))
    return _REAL_SCHEMAS


def _planner_adapter(
    settings: Settings,
    *,
    surface: ScriptedSurface,
    script: PlannerScript,
    log: Log,
    stated_scope: StatedScopeReader | None = None,
) -> PlannerAdapter:
    return PlannerAdapter(
        settings=settings,
        agent_settings=AgentSettings(),
        surface=surface,
        translate=_logged(build_translate(surface=surface), log),
        client=scripted_client(script),
        stated_scope=stated_scope,
    )


def _logged(translate: Translate, log: Log) -> Translate:
    async def logged(call: PlannerCall) -> dict[str, object]:
        answer = await translate(call)
        log.translated(answer)
        return answer

    return logged


def build_studio(scenario: Mapping[str, Any], *, log: Log, engine: AsyncEngine) -> FastAPI:
    # A scripted call never waits, and a run answers on the one model.
    settings = Settings(studio_fallback_model=None)
    # The scripted agents read the texts written for the one model the served harness runs.
    check_studio_models(
        model_name=settings.model_name,
        planner_model_name=AgentSettings().planner_model_name,
        fallback_model_name=None,
    )
    stated_scope = build_stated_scope_reader(settings)
    orchestrator_genai = scripted_client(
        OrchestratorScript(
            script=[_part_from_step(step) for step in scenario["orchestrator"]], log=log
        )
    )
    resolver = CannedResolver(copy.deepcopy(scenario.get("search") or []))
    surface = LoggingSurface(
        log=log, refusals=scenario.get("get_data_refusals") or {}, real_schemas=True
    )
    script = PlannerScript(
        script=[_part_from_step(step) for step in scenario.get("planner") or []], log=log
    )
    planner = handing_back_planner_failures(
        _planner_adapter(
            settings,
            surface=CannedDataSurface(
                log=log, searches=copy.deepcopy(scenario.get("translator_search") or [])
            ),
            script=script,
            log=log,
            stated_scope=stated_scope,
        )
    )

    run_ledger = InMemoryRunLedger(scope=current_conversation_id.get)

    def create_graph(recorder: Any, surface_recorder: Any) -> Graph[GraphEvent]:
        tools = build_orchestrator_tools(
            resolver=resolver, executor=recorder, surface=surface_recorder
        )
        return studio_graph(
            planner=planner,
            orchestrator=orchestrator_agent(tools, include_content=content_on_spans()),
            model=lambda: gemini_model(
                _ORCHESTRATOR_MODEL,
                client=orchestrator_genai,
                budget=current_turn_budget.get(),
                role="orchestrator",
                passes_text=True,
            ),
            # Read at call time, once `store` below is bound.
            carried=make_carried_history(store),
            tools=tools,
            executor=recorder,
            tool_surface=surface_recorder,
            definition_surface=surface,
            publisher=scripted_publish_result,
            run_ledger=run_ledger,
            max_concurrent_steps=settings.executor_max_concurrent_steps,
            fetch_series_stats=scripted_fetch_series_stats,
            label_refs=no_label_refs,
        )

    store = StudioStore(engine)
    studio = StudioRunner(
        create_graph=create_graph,
        executor=LoggingExecutor(log=log),
        store=store,
        turns=TurnStore(engine, clock=store.now),
        tool_surface=surface,
        history=HistorySettings(),
        model_name=_ORCHESTRATOR_MODEL,
    )
    app = FastAPI()
    app.state.settings = settings
    app.state.stated_scope = stated_scope
    app.include_router(create_studio_router(studio, settings=settings))
    return app


@asynccontextmanager
async def orchestrator_client(
    scenario: Mapping[str, Any], *, engine: AsyncEngine
) -> AsyncGenerator[tuple[httpx2.AsyncClient, Log]]:
    log = Log()
    # The scripted studio writes through `scripted_publish_result`, so the release has no assembler.
    before = holder.held()
    holder.restore((None, _recorded_release()))
    try:
        async with serving_apis(SearchStub(stored_datasets(scenario))):
            app = build_studio(scenario, log=log, engine=engine)
            token = app.state.settings.studio_api_token or _TOKEN
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(
                transport=transport,
                base_url="http://studio-eval.local",
                timeout=30.0,
                headers={"Authorization": f"Bearer {token}"},
            ) as client:
                try:
                    yield client, log
                finally:
                    await app.state.stated_scope.aclose()
    finally:
        holder.restore(before)


__all__ = ["CannedStatedScope", "Log", "build_studio", "orchestrator_client", "search_answer"]
