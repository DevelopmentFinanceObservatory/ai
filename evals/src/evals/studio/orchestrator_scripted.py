"""The studio, scripted: real turn graph, real agents, no model.

This module builds the studio `harness.server` serves and replaces only what
a model or an upstream would answer:

- the orchestrator agent is the real Pydantic AI agent
  (`harness.agents.orchestrator.agent.orchestrator_agent`) on its real model
  (`harness.agents.models.gemini_model.gemini_model`), whose google-genai client
  (`testkit.harness.scripted.scripted_client`) answers from a script of tool calls
  and text, one entry per model call, across every turn of a case;
- the planner is the served one (`harness.agents.host.adapter.PlannerAdapter`),
  its model calls answered by a scripted google-genai client from the case's
  `planner` script, in the planner's own calls (`plan`, `ask_user`, `get_skill`).
  Each `plan` call goes through the served lowering, admission and translation,
  which discovers through the case's canned `translator_search` results and
  compiles against the real servers' tool schemas, so the graph's approval,
  execution and hand-back nodes run on the plan the planner compiled;
- search answers from the case's canned results, each as dfo-apis' route 4 answer,
  run through the digest the served resolver builds
  (`harness.pipeline.answer_digest.recorded_answer_digest`), reading the definition
  route 6 stores for each definite part;
- the tool surface and executor are `testkit.harness.scripted`'s, wrapped to log
  every call and to refuse a retrieval the case names;
- the release presentation-mcp admits at startup is the one it recorded from
  dfo-apis (`services/presentation-mcp/tests/fixtures/release.json`), held for
  the life of the client, so the orchestrator states its chart limits as
  served.

Every model call is recorded as a plain dict (`log`), next to the calls the
plan's steps make and each translation's answer, so `case_checks.py`'s request
checks read what each model was shown without any model having run. The studio
is driven over its own HTTP routes (`create_studio_router`), the surface a
browser uses.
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

# What a model says once its script runs out. The run records the exhaustion
# (`Log.exhausted`) and reports the case as under-scripted, so a turn nothing
# drove cannot pass.
_EXHAUSTED_TEXT = "done"
# The bearer token sent when `Settings` names none: the studio accepts any non-empty one.
_TOKEN = "orchestrator-eval"
# The model name the scripted orchestrator's requests carry.
_ORCHESTRATOR_MODEL = "orchestrator-script"


class Log:
    """What a case recorded, in order: one dict per model request and per tool call.

    A request entry is
    `{"kind": "request", "agent": ..., "system": str, "contents": [Content as JSON]}`;
    a call entry is
    `{"kind": "call", "layer": "step" | "executor", "tool": ..., "arguments": ..., "outcome": "ok" | "refused", "code": ...}`;
    a translation entry is
    `{"kind": "call", "layer": "translation", "tool": "translate", "outcome", "code", "response"}`,
    the whole answer each translation of a `plan` call gave (`translated`); a
    `{"kind": "turn", "index": n}` marker opens each message turn.
    """

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self.exhausted: list[str] = []

    def mark_turn(self, index: int) -> None:
        self.entries.append({"kind": "turn", "index": index})

    def translated(self, answer: Mapping[str, Any]) -> None:
        """Record one translation's whole answer."""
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
    """One script entry: `{"call": tool, "args": {...}}` or `{"text": ...}`."""
    if "call" in step:
        return types.Part.from_function_call(name=step["call"], args=dict(step.get("args") or {}))
    return types.Part.from_text(text=step["text"])


class OrchestratorScript:
    """The orchestrator's model from the case's `orchestrator` script, one part per model call."""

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
    """The planner's model from the case's `planner` script, one part per model call."""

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
    """dfo-apis' route 4 answer for a case's canned search result.

    `result["parts"]` holds one entry per part: `variable`, `status` (`definite` or
    `candidates`), `warnings` (`[{"code", "message"}]`), and for a definite part its
    `spec_id`, the dataset it describes, `sentence`, `coverage`
    (`[first_year, last_year]`) and `entities` (country labels, Kenya when unset), each
    named as asked. A candidates part lists its `candidates`, each shaped as a definite
    part.

    Raises:
        ValueError: A part states another status.
    """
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
    """The dataset `part` names and its sentence, as a route 4 part or candidate states
    them."""
    spec_id = part["spec_id"]
    return {
        "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        "sentence": part["sentence"],
    }


def _served(part: Mapping[str, Any]) -> dict[str, Any]:
    """What a definite route 4 part states of the dataset it describes: its coverage
    over `part`'s years, one member, and each of its countries named as asked."""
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
    """dfo-apis' datasets for every definite part `scenario`'s searches and translator
    searches answer: each part as route 4 describes it, beside the definition route 6
    stores for it, over the part's years."""
    parts = {
        part["spec_id"]: part
        for result in [*(scenario.get("search") or ()), *(scenario.get("translator_search") or ())]
        for part in result["parts"]
        if part["status"] == "definite"
    }
    return tuple(
        StubDataset(
            part=search_answer({"parts": [part]})["parts"][0],
            definition={
                "identity_version": 2,
                "family": "provenance/ScriptedCase@LifeExpectancy_Person",
                "shape": {"measure": "LifeExpectancy_Person"},
                "window": {"kind": "range", "from": first, "to": last},
            },
        )
        for part in parts.values()
        for first, last in [part.get("coverage", [2010, 2024])]
    )


class CannedResolver:
    """`harness.tools.search.Resolver` answering from the case's search results, in order.

    Digests each result's route 4 answer (`search_answer`) as
    `harness.studio.clients.resolver.McpResolver` does (`canned_digest`), with the
    definition route 6 stores for each definite part's dataset (`stored_datasets`).
    """

    def __init__(self, results: list[Mapping[str, Any]]) -> None:
        self._results = list(results)

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        if not self._results:
            raise ResolverError("the case scripted no further search result")
        result = self._results.pop(0)
        return await canned_digest(search_answer(result), parts=kwargs.get("parts"))


class LoggingExecutor(ScriptedExecutor):
    """`ScriptedExecutor` that logs each call."""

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
    """`ScriptedSurface` that logs each plan-step call and refuses `get_data`
    for the spec ids a case names with that refusal's `code` and `retry_mode`.

    With `real_schemas`, it declares the real servers' tool schemas, the ones
    a plan the translator compiled is pinned to."""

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
    """The tool surface the translator discovers and compiles on, for a scripted planner.

    `list_tools` answers the real data-mcp and analysis-mcp schemas, which the
    capability table is pinned to, as the case's `LoggingSurface` does, so
    the compiled workflow runs on the scripted executor.
    `search` answers the case's `translator_search` results in order, each as dfo-apis'
    route 4 answer (`search_answer`) in `_meta`, as data-mcp's `search` does, and logged
    as a `discovery` call. `describe` refuses, which leaves a source undescribed. Everything
    else is `ScriptedSurface`'s.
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


# Search's answers to the stated-scope route for the texts the cases put to it.
_STATED_SCOPE_READINGS = (
    Path(__file__).resolve().parents[4]
    / "services/harness/tests/fixtures/agents/stated_scope_readings.json"
)


# The release document presentation-mcp recorded from dfo-apis.
_RECORDED_RELEASE = (
    Path(__file__).resolve().parents[4] / "services/presentation-mcp/tests/fixtures/release.json"
)


def _recorded_release() -> AdmittedRelease:
    """The `catalog_version` and chart limits `release.json` states."""
    document = json.loads(_RECORDED_RELEASE.read_text())
    return AdmittedRelease(
        catalog_version=document["catalog_version"],
        limits=ChartLimits.from_mapping(document["limits"]),
    )


class CannedStatedScope:
    """Search's reader of stated scope answering each text as dfo-apis' route does
    (`stated_scope_readings.json`), recording each call's texts in `calls`. A text
    with no recorded answer fails the call: a scripted run reads no live route, so it
    holds whatever `DFO_APIS_URL` says."""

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
    """The client's reading of one recorded route answer."""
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
    """The canned reader, as `harness.wiring.build_stated_scope_reader` answers
    for the live route."""
    return CannedStatedScope()


_REAL_SCHEMAS: list[ToolSchema] = []


async def _real_schemas() -> list[ToolSchema]:
    """The real servers' tool schemas, read once from the in-process servers."""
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
    """The served planner's adapter (`harness.wiring.build_planner`), built with
    `settings`, over `surface`, its model calls answered by `script`, and each answer
    of its translation (`harness.agents.planner.translate.tool.build_translate` over `surface`)
    logged. `stated_scope` is the reader of the provider scope the user's words state, as
    production's planner has (`harness.wiring.build_stated_scope_reader`)."""
    return PlannerAdapter(
        settings=settings,
        agent_settings=AgentSettings(),
        surface=surface,
        translate=_logged(build_translate(surface=surface), log),
        client=scripted_client(script),
        stated_scope=stated_scope,
    )


def _logged(translate: Translate, log: Log) -> Translate:
    """`translate`, each answer it gives logged (`Log.translated`)."""

    async def logged(call: PlannerCall) -> dict[str, object]:
        answer = await translate(call)
        log.translated(answer)
        return answer

    return logged


def build_studio(scenario: Mapping[str, Any], *, log: Log, engine: AsyncEngine) -> FastAPI:
    """The studio for one case, its conversations and turns stored on `engine`."""
    # No fallback: a scripted call never waits, and a run answers on the one model.
    settings = Settings(studio_fallback_model=None)
    # The scripted agents read the texts written for the one model the served
    # harness runs (`harness.agents.models.surface`).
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

    # Each conversation's runs are its own, as the served `StudioRunLedger`
    # keeps them.
    run_ledger = InMemoryRunLedger(scope=current_conversation_id.get)

    def create_graph(recorder: Any, surface_recorder: Any) -> Graph[GraphEvent]:
        tools = build_orchestrator_tools(
            resolver=resolver, executor=recorder, surface=surface_recorder
        )
        return studio_graph(
            planner=planner,
            orchestrator=orchestrator_agent(tools, include_content=content_on_spans()),
            # One model per orchestrator run, on the turn's budget, as served.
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
    """An in-process client on the studio for `scenario`, and its log. The
    studio stores its conversations on `engine`, and the recorded release is
    held as the admitted one while the client is open."""
    log = Log()
    # The scripted studio writes through `scripted_publish_result`, so it holds
    # the release with no assembler, as presentation-mcp's lifespan would hold
    # it with one, and puts back what was held before.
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
