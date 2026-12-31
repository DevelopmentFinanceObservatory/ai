"""The Studio routes on the turn graph with a scripted orchestrator, for tests.

`orchestrator_app` serves the studio routes on the turn graph, wired as
`harness.server` wires it, its orchestrator answering from a script
(`ScriptLlm`), and `stream` posts to a route and reads its SSE frames back.
`studio_client` is an in-process client on the routes, `turn_body` a turn
request's body, and `frame_for` the frame a `fetch` of a spec_id registers
when `testkit.harness.scripted.ScriptedExecutor` answers it.

The parts a script holds are built with `testkit.harness.scripted_tools`.
"""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import httpx2
from fastapi import FastAPI
from google.genai import types
from harness.agents.host.answers import content_on_spans
from harness.agents.models.gemini_model import gemini_model
from harness.agents.orchestrator.agent import orchestrator_agent
from harness.cards.frames.provenance import ProvenanceStore
from harness.graph.workflow import studio_graph
from harness.pipeline.execution.ledger import InMemoryRunLedger
from harness.pipeline.stated_scope import StatedScopeReader
from harness.pipeline.surface.context import current_conversation_id
from harness.settings import HistorySettings, Settings
from harness.studio.routes.router import create_studio_router
from harness.studio.runner import HEARTBEAT_INTERVAL_S, StudioRunner
from harness.studio.session_title import WriteTitle
from harness.tools.build import build_orchestrator_tools
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.conversation.store.live import (
    make_carried_history,
    make_recall_part,
    make_remove_cards,
)
from harness.turn.conversation.store.store import StudioStore
from harness.turn.conversation.withdrawals import IsWithdrawn
from harness.turn.ledger import StudioRunLedger
from harness.turn.slots.frames import frame_id_for, frame_store_keys
from harness.turn.store import FrameLineage, TurnStore
from harness.wire.frames import STUDIO_FRAME_ADAPTER
from harness.wiring import handing_back_planner_failures
from pydantic_ai.models.google import GoogleModel
from sqlalchemy.ext.asyncio import AsyncEngine

from testkit.harness.data_mcp_definitions import DataMcpDefinitions, StubDataset
from testkit.harness.scripted import (
    SCRIPTED_CV,
    SCRIPTED_SPEC,
    ScriptedExecutor,
    ScriptedPlannerModel,
    scripted_publish_result,
)
from testkit.harness.scripted_genai import Reply, Request, ScriptedGenai, reply_stream
from testkit.harness.scripted_plan import scripted_fetch_series_stats
from testkit.harness.scripted_tools import no_resolver
from testkit.harness.turn_driver import CONVERSATION, MODEL

AUTH = {"Authorization": "Bearer test-token"}

# A script entry: a part the model answers with, a whole reply, or a function
# of the request that returns either, awaited when it returns an awaitable.
type ScriptEntry = (
    types.Part | Reply | Callable[[Request], types.Part | Reply | Awaitable[types.Part | Reply]]
)


class ScriptLlm(ScriptedGenai):
    """The orchestrator's model client, answering each call with the next
    entry of `script` and recording the request (`requests`). A part is
    answered as one chunk. Once the script runs out it answers "done" in
    plain text, so a turn with no script is a plain-text answer.
    `model` builds the orchestrator's model, `model_name`, on it."""

    def __init__(self, script: Sequence[ScriptEntry] = (), *, model_name: str = MODEL) -> None:
        super().__init__([])
        self.script: list[ScriptEntry] = list(script)
        self.model_name = model_name

    def model(self, *, budget: TurnBudget | None = None) -> GoogleModel:
        """The orchestrator's model (`harness.agents.models.gemini_model.gemini_model`) on this client."""
        return gemini_model(
            self.model_name,
            client=self.client,
            budget=budget,
            role="orchestrator",
            passes_text=True,
        )

    async def _open(self, *, model: str, contents: Any, config: Any = None) -> Any:
        request = Request(
            model=model, contents=copy.deepcopy(contents), config=copy.deepcopy(config)
        )
        self.requests.append(request)
        entry: Any = self.script.pop(0) if self.script else types.Part.from_text(text="done")
        if callable(entry):
            entry = entry(request)
            if asyncio.iscoroutine(entry) or isinstance(entry, Awaitable):
                entry = await entry
        reply = entry if isinstance(entry, Reply) else Reply(chunks=[[entry]])
        if reply.open_error is not None:
            raise reply.open_error
        return reply_stream(reply)


def frame_for(spec_id: str = SCRIPTED_SPEC) -> str:
    """The frame id a `fetch` of `spec_id` registers when
    `testkit.harness.scripted.ScriptedExecutor` answers its `get_data`."""
    return frame_id_for({"spec_id": spec_id, "content_version": SCRIPTED_CV})


def orchestrator_app(
    *script: ScriptEntry,
    resolver: Any = None,
    executor: Any = None,
    planner: Any = None,
    tool_surface: Any = None,
    engine: AsyncEngine | None = None,
    store: StudioStore | None = None,
    settings: Settings | None = None,
    edit_model: Any = None,
    served: Sequence[StubDataset] = (),
    publisher: Any = scripted_publish_result,
    run_ledger: Any = None,
    definition_surface: Any = None,
    early_mints: Any = None,
    stated_scope: StatedScopeReader | None = None,
    heartbeat_seconds: float | None = None,
    provenance: ProvenanceStore | None = None,
    history: HistorySettings | None = None,
    model_name: str = MODEL,
    write_title: WriteTitle | None = None,
    is_withdrawn: IsWithdrawn | None = None,
) -> tuple[FastAPI, ScriptLlm]:
    """The studio routes on the turn graph, and the agent's model client.

    Wired as `harness.server` wires the studio: the agent's tools, its
    `remove_cards` on the conversation store included, and the
    `execute` node run through the studio's recorder, the planner hands its
    failures back to the agent, and turns stream over SSE. The model
    answers from `script`, then "done" in plain text.

    `resolver` answers `search` and fails the test by default. `executor`
    answers `get_data`, `describe_frame` and `write_component`
    (`testkit.harness.scripted.ScriptedExecutor` by default). `planner` drafts
    plans (`ScriptedPlannerModel` by default). `tool_surface` runs an
    approved plan's steps, and with `None` `execute` refuses. `served` are
    the datasets dfo-apis describes to data-mcp's `resolve_definition`
    (`testkit.harness.data_mcp_definitions.SearchStub`), and
    `definition_surface` replaces that surface whole and is the one the
    agent's `fetch` describes a dataset on record through, as the
    server's is.
    `publisher` publishes a run's derived results, all at once by default,
    and `run_ledger` keeps its runs, an in-memory ledger that keeps each
    conversation's runs apart by default. `early_mints` starts each offered
    card's retrievals, none by default. Conversations and their turns are
    stored in `store`, or in a store built on `engine` (the `pg_engine`
    fixture's); one of the two is required. A stream renews its lease every
    `heartbeat_seconds`, the server's interval by default. The turn store
    keeps the lineage `provenance` holds of each frame a turn names, none
    by default. `stated_scope` reads the user's words for the turn's licence
    and admission, none by default. Every turn begins under `history`, read
    from the environment as the app is built by default, as the server reads
    it at startup. The orchestrator runs the model `model_name`, `MODEL` by
    default. `write_title` writes the session's title, none by default. `is_withdrawn`
    answers whether data an earlier turn used was withdrawn, asked nothing by default.
    """
    if store is None:
        if engine is None:
            raise TypeError("orchestrator_app needs a store, or the engine to build one on")
        store = StudioStore(engine)
    resolved_settings = settings or Settings()
    model = ScriptLlm(script, model_name=model_name)
    resolver = resolver or no_resolver
    planner_model = handing_back_planner_failures(planner or ScriptedPlannerModel())
    ledger = (
        run_ledger
        if run_ledger is not None
        else InMemoryRunLedger(scope=current_conversation_id.get)
    )

    def create_graph(recorder: Any, surface_recorder: Any) -> Any:
        tools = build_orchestrator_tools(
            resolver=resolver,
            executor=recorder,
            surface=surface_recorder,
            definition_surface=definition_surface,
            recall_part=make_recall_part(store),
            remove_cards=make_remove_cards(store),
            stated_scope=stated_scope,
        )
        return studio_graph(
            planner=planner_model,
            orchestrator=orchestrator_agent(tools, include_content=content_on_spans()),
            model=lambda: model.model(budget=current_turn_budget.get()),
            carried=make_carried_history(store),
            tools=tools,
            executor=recorder,
            tool_surface=surface_recorder,
            definition_surface=definition_surface or DataMcpDefinitions(served=served),
            publisher=publisher,
            run_ledger=ledger,
            max_concurrent_steps=resolved_settings.executor_max_concurrent_steps,
            fetch_series_stats=scripted_fetch_series_stats,
            early_mints=early_mints,
            stated_scope=stated_scope,
        )

    studio = StudioRunner(
        create_graph=create_graph,
        executor=executor or ScriptedExecutor(),
        store=store,
        turns=TurnStore(
            store.engine,
            clock=store.now,
            lineage=(
                FrameLineage(source=provenance, frame_keys=frame_store_keys)
                if provenance is not None
                else None
            ),
        ),
        tool_surface=tool_surface,
        edit_model=edit_model,
        early_mints=early_mints,
        run_ledger=ledger if isinstance(ledger, StudioRunLedger) else None,
        heartbeat_seconds=(
            heartbeat_seconds if heartbeat_seconds is not None else HEARTBEAT_INTERVAL_S
        ),
        history=history if history is not None else HistorySettings(),
        model_name=model_name,
        write_title=write_title,
        is_withdrawn=is_withdrawn,
    )
    app = FastAPI(telemetry={"tracing": False})
    app.state.studio = studio
    app.include_router(create_studio_router(studio, settings=resolved_settings))
    return app, model


def studio_client(app: FastAPI) -> httpx2.AsyncClient:
    """An in-process client on `app`'s routes."""
    return httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://studio.test"
    )


# What the deployed website declares it renders.
CLIENT_FEATURES = ["unit_question", "multi_select", "session_title"]


def turn_body(message: str, *, conversation_id: str = CONVERSATION) -> dict[str, Any]:
    """A `turn.request` body for `/api/studio/turn`, from a client that
    renders every question form and the session's title (`CLIENT_FEATURES`)."""
    return {
        "kind": "turn.request",
        "schema_version": 1,
        "conversation_id": conversation_id,
        "message": message,
        "client_features": CLIENT_FEATURES,
    }


async def stream(
    client: httpx2.AsyncClient, path: str, body: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """POST `body` to `path` and read the SSE stream to its end, each frame
    validated against the studio wire contract."""
    frames: list[dict[str, Any]] = []
    async with client.stream("POST", path, json=body, headers=AUTH) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                frame = json.loads(line.removeprefix("data: "))
                STUDIO_FRAME_ADAPTER.validate_python(frame)
                frames.append(frame)
    return frames
