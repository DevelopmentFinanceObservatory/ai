"""The Studio app builders, canned searches and stream readers of the Studio route tests."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx2
from fastapi import FastAPI
from google.genai import types
from harness.cards.frames.provenance import ProvenanceStore
from harness.pipeline.early_mint import EarlyMints
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolSurface
from harness.settings import Settings
from harness.studio.routes.router import create_studio_router
from harness.turn.conversation.store.store import StudioStore
from harness.turn.slots.frames import frame_id_for
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.data_mcp_definitions import StubDataset
from testkit.harness.scripted_tools import (
    CannedSearch,
    chart,
    definite_envelope,
    fetch_call,
    make_charts_call,
    search_call,
)
from testkit.harness.studio_routes import (
    AUTH,
    CLIENT_FEATURES,
    orchestrator_app,
    stream,
    studio_client,
    turn_body,
)
from testkit.harness.turn_driver import CONVERSATION

from ..resolved_revision import resolved_revision

SPEC_A = "spec_" + "a" * 32


REF_A = {"spec_id": SPEC_A, "content_version": "cv_" + "1" * 32}


# The frame a `fetch` of SPEC_A registers when `get_data` answers with REF_A.
FRAME_A = frame_id_for(REF_A)


# The PRINCIPAL `AUTH`'s bearer token resolves to.
PRINCIPAL = "u_" + hashlib.sha256(b"test-token").hexdigest()[:16]


# A write token as the platform issues one on a create: the grant a later
# revise of that component must present.
WRITE_TOKEN = "cmw_" + "t" * 22


# A platform-shaped component reply, the wire fields of component.created
# minus event/seq, as write_component's executor returns it.
COMPONENT: dict[str, Any] = {
    "component_id": "cmp_01test0001",
    "revision": 1,
    "type": "stat_card",
    "catalog_version": "2026.8.0",
    "min_catalog_version": "2026.8.0",
    "payload": resolved_revision(
        "stat_card",
        component_id="cmp_01test0001",
        revision=1,
        frame_ref=REF_A,
        title="Aid to Kenya",
    ),
    "fact_summary": {
        "component_id": "cmp_01test0001",
        "revision": 1,
        "series": [{"id": "ken", "label": "Kenya", "point_count": 9}],
        "attribution": {
            "label": "Test source · 1 indicator",
            "source_count": 1,
            "indicator_count": 1,
        },
    },
    "provenance": {
        "inputs": [REF_A],
        "sources": [{"id": "src_test", "name": "Test source", "licence": "CC BY 4.0"}],
        "freshness": {
            "data_through": "2024",
            "last_refreshed": "2026-06-30",
            "partial_period": False,
        },
        "warnings": [],
        "generated_at": "2026-08-28T00:00:00Z",
        "citation": "Test source (2026).",
    },
}


VIEW = {
    "outcome": "ok",
    "frame_refs": [],
    "view": {"dimensions": [{"name": "stat_var", "values": ["dcid:Aid"], "plural": False}]},
}


def view_with(name: str, value: str) -> dict[str, Any]:
    """`_VIEW` with a dimension `name` holding the one `value`, which an edit selects."""
    dimension = {"name": name, "values": [value], "plural": False}
    view = {"dimensions": [*VIEW["view"]["dimensions"], dimension]}
    return {**VIEW, "view": view}


class ScriptedExecutor:
    """Answers each call with the next of `results`, then by tool: `get_data`
    with REF_A, `describe_frame` with `_VIEW`, a create with a copy of
    COMPONENT, anything else with REF_A. `strict=True` fails the test on a
    call past `results`, so a route making calls the script never
    anticipated cannot pass unnoticed."""

    def __init__(
        self, results: list[dict[str, Any]] | None = None, *, strict: bool = False
    ) -> None:
        self.results = results or []
        self.strict = strict
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        self.calls.append({"tool": tool, "args": args})
        if len(self.calls) <= len(self.results):
            result = self.results[len(self.calls) - 1]
            if isinstance(result, BaseException):
                raise result
            return result
        if self.strict:
            raise AssertionError(f"unscripted executor call #{len(self.calls)}: {tool}({args})")
        if tool == "describe_frame":
            return VIEW
        if tool == "write_component":
            return {"outcome": "ok", "frame_refs": [], "component": copy.deepcopy(COMPONENT)}
        return {"outcome": "ok", "frame_refs": [REF_A], "summary": "fetched"}


def card_results(component: Mapping[str, Any] = COMPONENT, **write: Any) -> list[dict[str, Any]]:
    """The executor's answers to one `_card` turn: the fetch, the chart's
    frame description, and the write landing `component` (with `write`'s
    extra keys, e.g. a `write_token`)."""
    return [
        {"outcome": "ok", "frame_refs": [REF_A], "summary": "fetched"},
        VIEW,
        {"outcome": "ok", "frame_refs": [], "component": copy.deepcopy(dict(component)), **write},
    ]


def plain_text_part(text: str) -> types.Part:
    return types.Part.from_text(text=text)


def card_parts(
    *, title: str = "Aid to Kenya", type_: str = "stat_card", charts: int = 1
) -> tuple[types.Part, ...]:
    """A turn that searches, fetches SPEC_A and draws `charts` cards on its
    frame. Its search needs a `_search()` envelope."""
    drawn = [
        chart(FRAME_A, type_=type_, title=title if index == 0 else f"{title} ({index + 1})")
        for index in range(charts)
    ]
    return (
        search_call("aid to Kenya"),
        fetch_call(SPEC_A),
        make_charts_call(*drawn),
        plain_text_part("Here is the card."),
    )


def canned_search(turns: int = 1) -> CannedSearch:
    """Search answering `turns` searches with one definite part reading SPEC_A."""
    return CannedSearch(*[definite_envelope(spec_id=SPEC_A) for _ in range(turns)])


def shared_engine() -> AsyncEngine:
    """The engine every store in the running test is built on, so two stores
    stand for two instances sharing one database."""
    assert Database.engine is not None
    return Database.engine


class Database:
    """The running test's Postgres engine (`database`)."""

    engine: AsyncEngine | None = None


def build_app(
    *script: types.Part,
    resolver: Any = None,
    executor: Any = None,
    planner: Any = None,
    tool_surface: ToolSurface | None = None,
    settings: Settings | None = None,
    edit_model: Any | None = None,
    engine: AsyncEngine | None = None,
    store: StudioStore | None = None,
    served: Sequence[StubDataset] = (),
    definition_surface: Any = None,
    early_mints: EarlyMints | None = None,
    heartbeat_seconds: float | None = None,
    provenance: ProvenanceStore | None = None,
    stated_scope: Any = None,
) -> FastAPI:
    """`orchestrator_app` on this test's database, its agent's model
    answering from `script` and kept as `app.state.model`. The executor
    defaults to this module's `ScriptedExecutor`; the planner to
    `ScriptedPlannerModel`. A cross-instance test passes a second `store`
    on the same engine; a segment TTL scenario passes its own `store` with
    its own clock. A module outside this one, where `database` does not
    run, passes the `engine` of its own `pg_engine`. The turn store keeps
    the lineage `provenance` holds of each frame a turn names."""
    app, model = orchestrator_app(
        *script,
        resolver=resolver,
        executor=executor or ScriptedExecutor(),
        planner=planner,
        tool_surface=tool_surface,
        engine=engine or shared_engine(),
        store=store,
        settings=settings,
        edit_model=edit_model,
        served=served,
        definition_surface=definition_surface,
        early_mints=early_mints,
        heartbeat_seconds=heartbeat_seconds,
        provenance=provenance,
        stated_scope=stated_scope,
    )
    app.state.model = model
    return app


def app_client(app: FastAPI) -> httpx2.AsyncClient:
    return studio_client(app)


def studio_turn_body(message: str = "kenya oda 2023") -> dict[str, Any]:
    return turn_body(message)


def interrupt_body(
    interrupt_id: str,
    decision: str,
    payload: Any = None,
    *,
    answers: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "kind": "interrupt.response",
        "schema_version": 1,
        "conversation_id": CONVERSATION,
        "interrupt_id": interrupt_id,
        "decision": decision,
        "client_features": CLIENT_FEATURES,
    }
    if payload is not None:
        body["payload"] = payload
    if answers is not None:
        body["answers"] = answers
    return body


async def stream_frames(
    client: httpx2.AsyncClient, path: str, body: dict[str, Any]
) -> list[dict[str, Any]]:
    """POST and read the SSE stream to its end; every frame must be
    contract-valid."""
    return await stream(client, path, body)


def frame_events(frames: list[dict[str, Any]]) -> list[str]:
    return [frame["event"] for frame in frames]


def frame_of(frames: list[dict[str, Any]], event: str) -> dict[str, Any]:
    matches = [frame for frame in frames if frame["event"] == event]
    assert matches, f"no {event} frame in {frame_events(frames)}"
    return matches[-1]


def turn_endpoint(studio: Any) -> Callable[..., Any]:
    router = create_studio_router(studio, settings=Settings())
    return next(
        route.endpoint
        for route in router.routes
        if getattr(route, "path", "") == "/api/studio/turn"
    )


async def _sse_frames(chunks: Any) -> list[dict[str, Any]]:
    """The frames of a raw SSE body read so far."""
    frames = []
    for chunk in chunks:
        text = chunk.decode() if isinstance(chunk, bytes) else chunk
        frames += [
            json.loads(line[len("data: ") :])
            for line in text.splitlines()
            if line.startswith("data: ")
        ]
    return frames


async def leave(
    response: Any,
    until: Callable[[list[dict[str, Any]]], bool],
    enough: asyncio.Event | None = None,
) -> list[dict[str, Any]]:
    """Serve `response` as the server does, and leave once `until` holds for
    the frames read, or `enough` is set: the client's disconnect reaches
    the response as `http.disconnect`. Returns the frames read once the
    response has returned."""
    chunks: list[bytes] = []
    enough = enough or asyncio.Event()

    async def receive() -> dict[str, Any]:
        await enough.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if until(await _sse_frames(chunks)):
                enough.set()

    scope = {"type": "http", "asgi": {"spec_version": "2.3"}, "method": "POST", "headers": []}
    await asyncio.wait_for(response(scope, receive, send), timeout=10)
    return await _sse_frames(chunks)


def mutation_body(manifest: dict[str, Any], operations: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "kind": "composition.mutate",
        "schema_version": 1,
        "conversation_id": CONVERSATION,
        "composition_id": manifest["composition_id"],
        "expected_revision": manifest["revision"],
        "operations": operations,
    }


STORED_INTENT = {
    "type": "stat_card",
    "title": "Aid to Kenya",
    "select": {"stat_var": "dcid:Aid"},
    "frame_ref": REF_A,
}


def edit_body(message: str) -> dict[str, Any]:
    return {
        "kind": "turn.request",
        "schema_version": 1,
        "conversation_id": CONVERSATION,
        "message": message,
        "component_ref": {
            "component_id": "cmp_01test0001",
            "revision": 1,
            "intent": "edit",
        },
    }


def described_view(
    revision: int = 1,
    *,
    stored_intent: dict[str, Any] | None = None,
    fact_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "outcome": "ok",
        "frame_refs": [],
        "component_body": {
            "component_id": "cmp_01test0001",
            "revision": revision,
            "stored_intent": stored_intent or STORED_INTENT,
            "fact_summary": fact_summary or COMPONENT["fact_summary"],
        },
    }


def france_kenya_converted() -> dict[str, Any]:
    """Search's answer for aid from France to Kenya, 2015 to 2023 in current US
    dollars, which Search converts into US dollars at a base year from 2000 to
    2023."""
    envelope = json.loads(
        (
            Path(__file__).parents[4]
            / "data-mcp"
            / "tests"
            / "fixtures"
            / "definitions"
            / "resolve_aid_france_kenya.json"
        ).read_text()
    )
    envelope["parts"][0]["spec"]["resolved"].update(
        price_bases=[
            {"prices": "current", "via": "served"},
            {"prices": "constant", "via": "unit_request"},
        ],
        unit_conversion={
            "currencies": [
                {
                    "code": "USD",
                    "noun": "US dollars",
                    "current_years": {"start_year": 2000, "end_year": 2023},
                    "constant_years": {"start_year": 2000, "end_year": 2023},
                    "base_year_min": 2000,
                    "base_year_max": 2023,
                }
            ],
            "default_base_year": 2023,
        },
    )
    return envelope


STOP = {"kind": "turn.cancel", "schema_version": 1, "conversation_id": CONVERSATION}


async def post_stop(client: httpx2.AsyncClient) -> httpx2.Response:
    return await client.post("/api/studio/cancel", json=STOP, headers=AUTH)


def scoped_envelope(scope: dict[str, Any]) -> dict[str, Any]:
    """A search envelope with one definite part, "health aid", compiled as `scope` states."""
    pin = scope["compiled"]["spec_id"]
    block = {
        "spec_id": pin,
        "sentence": "US health aid to Africa",
        "definition": {
            "schema_version": 1,
            "spec_id": pin,
            "identity": scope["compiled"]["identity"],
        },
        "resolved": {"scope_choices": scope},
    }
    part = {"status": "definite", "variable_text": "health aid", "spec": block}
    return {"schema_version": 1, "status": "definite", "parts": [part]}


def chip_body(chip: Mapping[str, Any]) -> dict[str, Any]:
    """The request a click on `chip`, an `apply_choice` suggestion, sends."""
    return {
        "kind": "turn.request",
        "schema_version": 1,
        "conversation_id": CONVERSATION,
        "apply_choice": {key: chip[key] for key in ("choice_id", "option_id", "turn", "spec_id")},
    }
