"""`POST /api/studio/refresh`: the credential, each answer and refusal, and the
route's limits, with dfo-apis' drawing route as `Drawings`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

import httpx2
import pytest
from common.apis.auth import ApisAuthError, IdTokenProvider
from common.apis.client import LiveApisClient
from common.mcp.echoed_text import MAX_DETAIL_CHARS
from common.service.caller import VISITOR_TOKEN_HEADER
from common.service.lifecycle import LIFECYCLE
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from harness import server as server_module
from harness.server import create_app
from harness.settings import (
    LIVE_REFRESH_CALLER_TIMEOUT_S,
    LIVE_REFRESH_DEADLINE_MAX_S,
    Settings,
)
from harness.studio.auth import principal_for
from harness.studio.refresh import (
    NOT_CARRIED_OVER,
    REFRESH_CODES,
    RUN_SPAN,
    RUN_TRACE_SPAN,
    LiveRefresh,
    build_live_refresh,
    create_live_refresh_router,
)
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from testkit.stub_transport import StubTransport
from testkit.v2_contract import component, problem_response

LIVE_PRINCIPAL = "live-refresh-principal-91bc"
CARD, OTHER = (f"comp_{digit * 26}" for digit in "34")
DATASET = "spec_" + "1" * 32
SAVED, DRAWN = (f"cv_{digit * 32}" for digit in "23")
_DRAWING = "/internal/presentation/components/{}/drawing"
STUDIO_TOKEN = "studio-token-55d0"
# A frame an earlier replay stored under its replay key.
SETTINGS = Settings(live_refresh_principal=LIVE_PRINCIPAL, v2_components_enabled=True)
_STATUS = {row.code: row.status for row in REFRESH_CODES}
# The runner's execution identity, as `Drawings`' capabilities document names it.


def drawing(component_id: str, *, revision: int = 1, drawn_on: str = DRAWN) -> dict[str, Any]:
    """The drawing of a live card saved on `SAVED`, as dfo-apis last made it."""
    return component(
        component_id,
        kind="line",
        revision=revision,
        schema="ComponentDrawing",
        source={"dataset": {"id": DATASET, "href": f"/v2/datasets/{DATASET}"}},
        drawn_on={"version": drawn_on},
        revisions=[{"version": SAVED, "revision": revision, "created_at": "2026-12-15T00:00:00Z"}],
        payload={
            "chart": {
                "catalog_version": "test-catalogue",
                "stored_intent": {},
                "resolved_payload": {
                    "component_id": component_id,
                    "revision": revision,
                    "component": {},
                    "provenance": {},
                    "catalog_version": "test-catalogue",
                    "schema_version": 1,
                },
                "fact_summary": {},
                "period_mode": None,
                "period_start": None,
                "period_end": None,
                "period_grain": None,
                "latest_periods": None,
            },
            "rows": [],
        },
    )


class Drawings:
    """dfo-apis' drawing route: `held` maps a path with its query to its answer, and any
    other path answers 404. `gate`, when set, holds every request until it is released."""

    def __init__(self) -> None:
        self.held: dict[str, httpx2.Response | Exception] = {}
        self.requests: list[httpx2.Request] = []
        self.spans: list[trace.SpanContext] = []
        self.gate: asyncio.Event | None = None

    def redrawn(self, component_id: str) -> None:
        self.answers(component_id, httpx2.Response(200, json=drawing(component_id)))

    def answers(self, component_id: str, answer: httpx2.Response | Exception) -> None:
        self.held[f"{_DRAWING.format(component_id)}?revision=1"] = answer

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        self.spans.append(trace.get_current_span().get_span_context())
        assert request.headers["x-dfo-principal"] == LIVE_PRINCIPAL
        if self.gate is not None:
            await self.gate.wait()
        held = self.held.get(request.url.raw_path.decode())
        if held is None:
            return problem_response("not_found")
        if isinstance(held, Exception):
            raise held
        return httpx2.Response(held.status_code, headers=held.headers, content=held.content)

    def client(self) -> LiveApisClient:
        async def no_sleep(_: float) -> None:
            return None

        return LiveApisClient(
            base_url="http://apis",
            native_components=True,
            live_refresh_principal=LIVE_PRINCIPAL,
            transport=StubTransport(self, apis="http://apis"),
            sleep=no_sleep,
        )


@pytest.fixture
def apis() -> Drawings:
    """dfo-apis holding a card it has redrawn since it was saved."""
    fake = Drawings()
    fake.redrawn(CARD)
    return fake


def service_over(fake: Drawings, **overrides: Any) -> LiveRefresh:
    options: dict[str, Any] = {
        "apis": fake.client(),
        "deadline_s": 30.0,
        "requests_per_s": 100.0,
        "burst": 100,
        "max_in_flight": 100,
    }
    return LiveRefresh(**(options | overrides))


def client_of(service: LiveRefresh, *, settings: Settings = SETTINGS) -> httpx2.AsyncClient:
    app = FastAPI()
    app.state.live_refresh = service
    app.include_router(create_live_refresh_router(settings=settings))
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://harness")


async def refresh(
    client: httpx2.AsyncClient,
    *,
    component_id: str = CARD,
    token: str | None = LIVE_PRINCIPAL,
    body: Any = None,
) -> httpx2.Response:
    return await client.post(
        "/api/studio/refresh",
        json=body if body is not None else {"component_id": component_id, "revision": 1},
        headers={"Authorization": f"Bearer {token}"} if token is not None else {},
    )


def assert_refused(response: httpx2.Response, code: str) -> None:
    """`response` is the refusal `code` under the status `REFRESH_CODES` lists for
    it, or 422 for a code passed through from another service."""
    assert (response.status_code, response.json()["code"]) == (_STATUS.get(code, 422), code)
    assert isinstance(response.json()["detail"], str)


# --- the credential -------------------------------------------------------------


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "",
        "Bearer ",
        "Bearer wrong",
        f"Bearer {STUDIO_TOKEN}",
        f"Basic {LIVE_PRINCIPAL}",
        LIVE_PRINCIPAL,
        f"Bearer {LIVE_PRINCIPAL}x",
        "Bearer principál",
    ],
)
async def test_any_other_credential_is_refused_before_dfo_apis_is_asked(
    apis: Drawings, authorization: str | None
) -> None:
    settings = SETTINGS.model_copy(update={"studio_api_token": STUDIO_TOKEN})
    async with client_of(service_over(apis), settings=settings) as client:
        response = await client.post(
            "/api/studio/refresh",
            json={"component_id": CARD, "revision": 1},
            headers={"Authorization": authorization.encode()} if authorization is not None else {},
        )

    assert_refused(response, "unauthorized")
    assert response.headers["www-authenticate"] == "Bearer"
    assert apis.requests == []


@pytest.mark.parametrize("unset", [None, "", "   "])
@pytest.mark.parametrize("token", ["", "anything", "None"])
async def test_an_unset_principal_refuses_every_caller(
    apis: Drawings, unset: str | None, token: str
) -> None:
    settings = Settings(live_refresh_principal=unset)
    async with client_of(service_over(apis), settings=settings) as client:
        response = await refresh(client, token=token)

    assert_refused(response, "unauthorized")
    assert apis.requests == []


def test_a_server_without_the_principal_says_at_startup_that_the_route_is_closed(
    monkeypatch: pytest.MonkeyPatch,
    pg_database_url: str,
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        server_module.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )

    create_app(settings=Settings(database_url=pg_database_url, studio_api_token=STUDIO_TOKEN))
    closed = [w for w in warnings if "LIVE REFRESH IS CLOSED" in w]
    create_app(
        settings=Settings(
            database_url=pg_database_url,
            studio_api_token=STUDIO_TOKEN,
            live_refresh_principal="set",
        )
    )

    assert len(closed) == 1
    assert len([w for w in warnings if "LIVE REFRESH IS CLOSED" in w]) == 1


def test_the_studio_token_does_not_open_the_served_route(pg_database_url: str) -> None:
    app = create_app(
        settings=Settings(
            database_url=pg_database_url,
            studio_api_token=STUDIO_TOKEN,
            live_refresh_principal=LIVE_PRINCIPAL,
        )
    )
    response = TestClient(app).post(
        "/api/studio/refresh",
        json={"component_id": CARD, "revision": 1},
        headers={"Authorization": f"Bearer {STUDIO_TOKEN}"},
    )

    assert (response.status_code, response.json()["code"]) == (401, "unauthorized")


@pytest.mark.parametrize("studio_api_token", [None, STUDIO_TOKEN])
def test_the_live_principal_opens_no_other_studio_route(
    studio_api_token: str | None, pg_database_url: str
) -> None:
    settings = Settings(
        database_url=pg_database_url,
        studio_api_token=studio_api_token,
        live_refresh_principal=LIVE_PRINCIPAL,
    )

    with pytest.raises(HTTPException) as refused:
        principal_for(f"Bearer {LIVE_PRINCIPAL}", settings=settings)
    assert refused.value.status_code == 401

    response = TestClient(create_app(settings=settings)).post(
        "/api/studio/turn",
        json={
            "kind": "turn.request",
            "schema_version": 1,
            "conversation_id": "c_live_refresh",
            "message": "kenya oda 2023",
        },
        headers={"Authorization": f"Bearer {LIVE_PRINCIPAL}"},
    )
    assert response.status_code == 401


def test_one_value_for_both_studio_credentials_fails_at_startup() -> None:
    with pytest.raises(ValueError, match="LIVE_REFRESH_PRINCIPAL"):
        Settings(studio_api_token="same", live_refresh_principal="same")


def test_a_deadline_that_outlasts_the_websites_call_fails_at_startup() -> None:
    assert Settings(live_refresh_deadline_s=LIVE_REFRESH_DEADLINE_MAX_S)
    assert LIVE_REFRESH_DEADLINE_MAX_S < LIVE_REFRESH_CALLER_TIMEOUT_S
    with pytest.raises(ValueError, match="live_refresh_deadline_s"):
        Settings(live_refresh_deadline_s=LIVE_REFRESH_DEADLINE_MAX_S + 0.5)


async def test_neither_principal_reaches_a_log_line(
    apis: Drawings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    async with client_of(service_over(apis)) as client:
        assert (await refresh(client)).json()["status"] == "redrawn"
        apis.answers(CARD, problem_response("component_withdrawn"))
        await refresh(client)
        await refresh(client, token="wrong")

    assert "studio refresh: component=" in caplog.text
    assert LIVE_PRINCIPAL not in caplog.text


# --- the request and the card ---------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {},
        [],
        {"component_id": CARD},
        {"component_id": CARD, "revision": 0},
        {"component_id": CARD, "revision": "1"},
        {"component_id": CARD, "revision": True},
        {"component_id": "../recipes", "revision": 1},
        {"component_id": CARD, "revision": 1, "frame": {}},
    ],
)
async def test_a_malformed_body_is_refused(apis: Drawings, body: Any) -> None:
    async with client_of(service_over(apis)) as client:
        response = await client.post(
            "/api/studio/refresh", json=body, headers={"Authorization": f"Bearer {LIVE_PRINCIPAL}"}
        )

    assert_refused(response, "request_invalid")
    assert apis.requests == []


# --- the roots ------------------------------------------------------------------


# --- the replay and the render --------------------------------------------------


async def test_a_refresh_runs_under_one_span_of_its_own_beside_the_request_that_started_it(
    apis: Drawings, exported_spans: InMemorySpanExporter
) -> None:
    """Every request for the card joins its run, so the run records on none of their
    traces. It opens a span of its own, the root of its trace, which names the card and
    the trace of the request that started it, and its call to dfo-apis nests under it."""
    service = service_over(apis)
    with trace.get_tracer(__name__).start_as_current_span("request") as request:
        answer = await service.answer(component_id=CARD, revision=1)

    assert answer.outcome == "redrawn"
    (run,) = [span for span in exported_spans.get_finished_spans() if span.name == RUN_SPAN]
    assert run.parent is None
    assert run.context.trace_id != request.get_span_context().trace_id
    assert dict(run.attributes or {}) == {
        "dfo.component_id": CARD,
        "dfo.revision": 1,
        "dfo.started_by_trace_id": format(request.get_span_context().trace_id, "032x"),
    }
    assert [(seen_in.trace_id, seen_in.span_id) for seen_in in apis.spans] == [
        (run.context.trace_id, run.context.span_id)
    ]


async def test_each_request_that_waits_on_a_run_names_its_trace(
    apis: Drawings, exported_spans: InMemorySpanExporter
) -> None:
    """The request that started a run and one that joined it each record the run's
    trace on their own, so an operator reading either finds the run."""
    apis.gate = asyncio.Event()
    service = service_over(apis)
    tracer = trace.get_tracer(__name__)

    async def request(name: str) -> trace.SpanContext:
        with tracer.start_as_current_span(name) as span:
            await service.answer(component_id=CARD, revision=1)
        return span.get_span_context()

    started = asyncio.create_task(request("started"))
    while not apis.requests:
        await asyncio.sleep(0)
    joined = asyncio.create_task(request("joined"))
    await asyncio.sleep(0)
    apis.gate.set()
    requests = await asyncio.gather(started, joined)

    spans = exported_spans.get_finished_spans()
    (run,) = [span for span in spans if span.name == RUN_SPAN]
    named = {
        span.parent.span_id: (span.attributes or {}).get("dfo.run_trace_id")
        for span in spans
        if span.name == RUN_TRACE_SPAN and span.parent is not None
    }
    assert len(apis.requests) == 1
    assert named == {request.span_id: format(run.context.trace_id, "032x") for request in requests}


async def test_a_failed_token_mint_is_upstream_unavailable_and_sends_nothing(
    apis: Drawings,
) -> None:
    async def no_token() -> Mapping[str, str]:
        raise ApisAuthError("metadata server answered 500")

    unauthenticated = LiveApisClient(
        base_url="http://apis.test",
        live_refresh_principal=LIVE_PRINCIPAL,
        auth=no_token,
        transport=StubTransport(apis, apis="http://apis.test"),
    )
    async with client_of(service_over(apis, apis=unauthenticated)) as client:
        response = await refresh(client)

    assert_refused(response, "upstream_unavailable")
    assert apis.requests == []


# --- the drawing ----------------------------------------------------------------


@pytest.mark.parametrize("drawn_on", [DRAWN, SAVED], ids=["moved", "as-saved"])
async def test_a_card_answers_the_drawing_dfo_apis_last_made(apis: Drawings, drawn_on: str) -> None:
    """dfo-apis builds a live card's dataset again and redraws it, so one read answers."""
    apis.answers(CARD, httpx2.Response(200, json=drawing(CARD, drawn_on=drawn_on)))
    async with client_of(service_over(apis)) as client:
        response = await refresh(client)

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert len(apis.requests) == 1
    if drawn_on == SAVED:
        assert response.json() == {"status": "current"}
        return
    assert response.json()["status"] == "redrawn"
    render = response.json()["render"]
    assert render["frame"] == {"spec_id": DATASET, "content_version": DRAWN}
    assert (render["component_id"], render["revision"]) == (CARD, 1)


async def test_a_card_from_before_v2_answers_the_drawing_of_the_component_it_became(
    apis: Drawings,
) -> None:
    """dfo-apis moves the read of a card it carried over, whose revision there can be
    another."""
    moved = f"{_DRAWING.format(OTHER)}?revision=4"
    apis.answers("cmp_old", httpx2.Response(308, headers={"location": moved}))
    apis.held[moved] = httpx2.Response(200, json=drawing(OTHER, revision=4))
    async with client_of(service_over(apis)) as client:
        response = await refresh(client, component_id="cmp_old")

    assert response.json()["status"] == "redrawn"
    render = response.json()["render"]
    assert (render["component_id"], render["revision"]) == (OTHER, 4)


@pytest.mark.parametrize("component_id", ["cmp_old", OTHER], ids=["not-carried-over", "unknown"])
async def test_a_card_dfo_apis_holds_no_drawing_of_keeps_its_picture(
    apis: Drawings, component_id: str
) -> None:
    async with client_of(service_over(apis)) as client:
        response = await refresh(client, component_id=component_id)

    assert_refused(response, "component_not_found")
    assert (response.json()["detail"] == NOT_CARRIED_OVER) == (component_id == "cmp_old")


async def test_a_component_id_is_refused_where_components_are_off(apis: Drawings) -> None:
    settings = SETTINGS.model_copy(update={"v2_components_enabled": False})
    async with client_of(service_over(apis), settings=settings) as client:
        response = await refresh(client)

    assert_refused(response, "request_invalid")
    assert apis.requests == []


async def test_without_a_principal_to_present_the_route_says_it_is_not_configured(
    apis: Drawings,
) -> None:
    unconfigured = LiveApisClient(
        base_url="http://apis", transport=StubTransport(apis, apis="http://apis")
    )
    async with client_of(service_over(apis, apis=unconfigured)) as client:
        response = await refresh(client)

    assert_refused(response, "refresh_not_configured")
    assert apis.requests == []


# --- time and load --------------------------------------------------------------


async def test_a_read_that_never_ends_is_cut_at_the_deadline_and_answers_pending(
    apis: Drawings,
) -> None:
    apis.gate = asyncio.Event()
    async with (
        client_of(service_over(apis, deadline_s=0.05)) as client,
        asyncio.timeout(5),
    ):
        response = await refresh(client)

    assert (response.status_code, response.json()) == (
        200,
        {"status": "pending", "retry_after_s": 2.0},
    )


async def test_concurrent_requests_for_one_card_share_one_read(apis: Drawings) -> None:
    apis.gate = asyncio.Event()
    async with client_of(service_over(apis)) as client:
        requests = [asyncio.create_task(refresh(client)) for _ in range(6)]
        while not apis.requests:
            await asyncio.sleep(0)
        # Every request has read the map of runs before the one read ends.
        for _ in range(50):
            await asyncio.sleep(0)
        apis.gate.set()
        responses = await asyncio.gather(*requests)

    assert [response.json()["status"] for response in responses] == ["redrawn"] * 6
    assert len(apis.requests) == 1


async def test_requests_over_the_rate_answer_pending_and_reach_nothing(apis: Drawings) -> None:
    service = service_over(apis, burst=1, requests_per_s=0.5)
    async with client_of(service) as client:
        first = await refresh(client)
        asked = len(apis.requests)
        second = await refresh(client)

    assert first.json()["status"] == "redrawn"
    assert (second.status_code, second.json()) == (200, {"status": "pending", "retry_after_s": 2.0})
    assert len(apis.requests) == asked


async def test_requests_over_the_in_flight_cap_answer_pending(apis: Drawings) -> None:
    apis.redrawn(OTHER)
    apis.gate = asyncio.Event()
    async with client_of(service_over(apis, max_in_flight=1)) as client:
        held = asyncio.create_task(refresh(client))
        while not apis.requests:
            await asyncio.sleep(0)
        over = await refresh(client, component_id=OTHER)
        apis.gate.set()
        first = await held
        after = await refresh(client, component_id=OTHER)

    assert (over.status_code, over.json()) == (200, {"status": "pending", "retry_after_s": 2.0})
    assert first.json()["status"] == "redrawn"
    assert after.json()["status"] == "redrawn"


async def test_a_run_holds_its_in_flight_slot_until_it_ends(apis: Drawings) -> None:
    """The cap counts runs. A request joining a run takes no slot, and a run
    whose callers have all gone keeps its slot until it ends."""
    apis.redrawn(OTHER)
    apis.gate = asyncio.Event()
    service = service_over(apis, max_in_flight=1)

    first = asyncio.create_task(service.answer(component_id=CARD, revision=1))
    while not apis.requests:
        await asyncio.sleep(0)
    joined = asyncio.create_task(service.answer(component_id=CARD, revision=1))
    await asyncio.sleep(0)
    first.cancel()
    joined.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.gather(first, joined)
    async with asyncio.timeout(5):
        over = await service.answer(component_id=OTHER, revision=1)
    run = service._runs[(CARD, 1)]
    apis.gate.set()
    await run
    after = await service.answer(component_id=OTHER, revision=1)

    assert over.outcome == "pending:in_flight"
    assert run.result().answer.outcome == "redrawn"
    assert after.outcome == "redrawn"
    assert len(apis.requests) == 2
    assert service._runs == {}


async def test_the_shutdown_ends_the_refresh_runs_before_its_clients_close(
    apis: Drawings,
) -> None:
    """A run no request waits on any longer still runs at shutdown. The process
    lifecycle's close ends it before the refresh's `aclose` releases the clients the run
    calls through."""
    apis.gate = asyncio.Event()
    run_ended_at_close: list[bool] = []

    async def close() -> None:
        run_ended_at_close.append(run.done())

    service = service_over(apis, closers=[close])
    caller = asyncio.create_task(service.answer(component_id=CARD, revision=1))
    while not apis.requests:
        await asyncio.sleep(0)
    run = service._runs[(CARD, 1)]
    caller.cancel()
    await asyncio.gather(caller, return_exceptions=True)

    await LIFECYCLE.close()
    await service.aclose()

    assert run_ended_at_close == [True]


async def test_a_request_after_the_shutdown_starts_no_run(apis: Drawings) -> None:
    """The process lifecycle closes at shutdown, before the refresh releases the clients
    a run calls through. A request after it starts no run and answers pending,
    retryable at once on another instance."""
    service = service_over(apis)
    await LIFECYCLE.close()

    answer = await service.answer(component_id=CARD, revision=1)

    assert apis.requests == []
    assert answer.outcome == "pending:closed"
    assert (answer.status, answer.body) == (200, {"status": "pending", "retry_after_s": 2.0})


@pytest.mark.parametrize("caller", ["waiting", "cancelled"])
async def test_a_request_whose_run_closes_under_it_answers_pending(
    apis: Drawings, caller: str
) -> None:
    """The process lifecycle's close cancels a run a request still waits on. The request
    answers pending, retryable at once, since its own wait was not cancelled; a request
    that is itself being cancelled is cancelled."""
    apis.gate = asyncio.Event()
    service = service_over(apis)
    request = asyncio.create_task(service.answer(component_id=CARD, revision=1))
    while not apis.requests:
        await asyncio.sleep(0)
    if caller == "cancelled":
        request.cancel()

    await LIFECYCLE.close()
    ended = (await asyncio.gather(request, return_exceptions=True))[0]

    if caller == "cancelled":
        assert request.cancelled()
        return
    assert not isinstance(ended, BaseException), ended
    assert ended.outcome == "pending:run_cancelled"
    assert (ended.status, ended.body) == (200, {"status": "pending", "retry_after_s": 2.0})


@pytest.mark.parametrize("caller_left", [True, False])
async def test_a_failed_run_logs_one_error_as_it_ends(
    apis: Drawings, caplog: pytest.LogCaptureFixture, caller_left: bool
) -> None:
    """A run that fails outside the failures it turns into answers is logged once as it
    ends, on this module's logger, with its exception, whether every caller has gone
    or one still waits; a caller still waiting also raises the failure to its own
    handler."""
    apis.answers(CARD, RuntimeError("a fault"))
    apis.gate = asyncio.Event()
    service = service_over(apis)

    caller = asyncio.create_task(service.answer(component_id=CARD, revision=1))
    while not apis.requests:
        await asyncio.sleep(0)
    run = service._runs[(CARD, 1)]
    if caller_left:
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
    with caplog.at_level(logging.ERROR, logger="harness.studio.refresh"):
        apis.gate.set()
        with pytest.raises(RuntimeError):
            await run
        if not caller_left:
            with pytest.raises(RuntimeError):
                await caller
        await asyncio.sleep(0)

    errors = [
        record
        for record in caplog.records
        if record.name == "harness.studio.refresh" and record.levelno == logging.ERROR
    ]
    assert len(errors) == 1
    for error in errors:
        assert isinstance(error.exc_info, tuple)
        assert isinstance(error.exc_info[1], RuntimeError)


# --- the service built from settings --------------------------------------------


async def test_on_cloud_run_the_refresh_sends_an_id_token_for_dfo_apis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("K_SERVICE", "dfo-dev-ai")
    monkeypatch.setenv("DFO_APIS_URL", "https://presentation-env-only.a.run.app/")
    service = build_live_refresh(
        settings=Settings(
            live_refresh_principal=LIVE_PRINCIPAL,
            dfo_apis_url="https://dfo-dev-apis-abc123.a.run.app/",
        )
    )
    try:
        assert str(service._apis._client.base_url).rstrip("/") == (
            "https://dfo-dev-apis-abc123.a.run.app"
        )
        auth = service._apis._auth
        assert isinstance(auth, IdTokenProvider)
        assert auth.audience == "https://dfo-dev-apis-abc123.a.run.app"
    finally:
        await service.aclose()


# The live-refresh principal the refresh's own dfo-apis client proves a native read with.


async def test_a_refused_native_refresh_fences_the_problems_text(apis: Drawings) -> None:
    """The website sends no visitor token here, and one that arrives is not read."""
    sent: list[httpx2.Request] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return problem_response("request_invalid", detail="No»\n<b>" + "x" * 5_000)

    async with LiveApisClient(
        base_url="http://apis",
        native_components=True,
        live_refresh_principal=LIVE_PRINCIPAL,
        transport=StubTransport(reply, apis="http://apis"),
    ) as native:
        service = service_over(apis, apis=native)
        async with client_of(service) as client:
            response = await client.post(
                "/api/studio/refresh",
                json={"component_id": CARD, "revision": 1},
                headers={
                    "Authorization": f"Bearer {LIVE_PRINCIPAL}",
                    VISITOR_TOKEN_HEADER: "header.claims.signature",
                },
            )

    assert_refused(response, "request_invalid")
    detail = response.json()["detail"]
    assert detail.startswith("«No<b>xxx")
    assert detail.endswith("»")
    assert MAX_DETAIL_CHARS < len(detail) < MAX_DETAIL_CHARS + 50
    (request,) = sent
    assert "authorization" not in request.headers
