from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, cast

import asyncpg
import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.apis.models import PlaceListing
from common.service.lifecycle import LIFECYCLE
from common.telemetry import tracing as telemetry
from fastapi import FastAPI
from fastapi.testclient import TestClient
from harness import __version__
from harness import server as server_module
from harness.agents.models.surface import ModelNameRefusedError, SurfaceRefusedError
from harness.cards.rolling.cards import RollingCards, WindowUnread
from harness.cards.units.place_options import ApisPlaceOptions, PlacesUnavailableError
from harness.public_mcp import combined as combined_module
from harness.server import create_app
from harness.settings import (
    PRESENTATION_MCP_MOUNT_PATH,
    Settings,
)
from harness.studio.clients.early_load import EarlyLoadSurface, start_early_load
from harness.studio.clients.executor import McpExecutor
from harness.studio.stream.stream import SHUTDOWN_WAIT_S
from harness.studio.translate.recording import RecordingSurface
from harness.wire.frames import TURN_INDEX_HEADER
from presentation_mcp import tools
from presentation_mcp.views import assets
from presentation_mcp.views.theme import THEME_CSS, THEME_HASH
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from testkit.asgi import run_lifespan
from testkit.env import clean_env
from testkit.stub_transport import checked_body

_clean_env = clean_env(
    (
        "DATABASE_URL",
        "SESSION_STORE_INSTANCE_CONNECTION_NAME",
        "SESSION_STORE_DATABASE",
        "SESSION_STORE_RUNTIME_DB_USER",
        "SESSION_STORE_POOL_SIZE",
        "SESSION_STORE_MAX_OVERFLOW",
        "SESSION_STORE_CONNECT_TIMEOUT_S",
        "PORT",
    )
)


@pytest.mark.parametrize("database_url", [None, "sqlite+aiosqlite:///:memory:"])
def test_create_app_refuses_a_missing_or_non_postgres_database(database_url: str | None) -> None:
    """The studio stores conversations in Postgres, so an app with no
    database, or one that is not Postgres, is refused at construction."""
    with pytest.raises(RuntimeError, match="Postgres"):
        create_app(settings=Settings(database_url=database_url))


@pytest.mark.parametrize(("model", "writes"), [("gemma-4-31b-it", True), ("", False)])
def test_create_app_builds_the_title_writer_with_no_key(
    monkeypatch: pytest.MonkeyPatch, model: str, writes: bool
) -> None:
    """The writer reaches the runner without a genai client being built, and a
    blank model leaves titles off."""
    for key in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STUDIO_TITLE_MODEL", model)

    app = create_app(settings=Settings(database_url="postgresql+asyncpg://localhost/unused"))

    assert (app.state.studio.write_title is not None) == writes


def test_create_app_refuses_a_title_model_that_takes_no_minimal_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_TITLE_MODEL", "gemini-3.8-flash")

    with pytest.raises(SurfaceRefusedError, match="STUDIO_TITLE_MODEL"):
        create_app(settings=Settings(database_url="postgresql+asyncpg://localhost/unused"))


async def test_the_title_writer_has_a_genai_client_apart_from_the_agents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client is a connection pool, so the title's request cannot take the
    agent's warm connection."""
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    monkeypatch.setenv("STUDIO_TITLE_MODEL", "gemma-4-31b-it")
    built: dict[str, Any] = {}
    graph = server_module.studio_graph

    def recorded(**kwargs: Any) -> Any:
        built.update(kwargs)
        return graph(**kwargs)

    monkeypatch.setattr(server_module, "studio_graph", recorded)
    monkeypatch.setattr(server_module, "gemini_model", lambda *_, client, **__: client)
    app = create_app(settings=Settings(database_url="postgresql+asyncpg://localhost/unused"))

    assert await app.state.studio.write_title._shared_client() is not built["model"]()


async def test_lifespan_shutdown_ends_a_title_before_it_closes_the_titles_client(
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url))
    order: list[str] = []
    started = asyncio.Event()

    class Writer:
        async def aclose(self) -> None:
            order.append("client closed")

    async def title() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            order.append("title ended")

    async with run_lifespan(app):
        app.state.write_title = Writer()
        LIFECYCLE.keep(asyncio.create_task(title()))
        await started.wait()

    assert order == ["title ended", "client closed"]


async def test_lifespan_shutdown_waits_for_the_stream_owners_before_it_closes_the_database(
    pg_database_url: str,
) -> None:
    """A Studio stream's owner still making its closing write at shutdown
    finishes before `_lifespan` closes the database it writes to
    (`harness.studio.stream.stream.LiveOwners`). The early mints are cancelled
    first, which ends an owner's wait for its stream's mints, so the wait
    for the owners is spent on closing writes. The process's gate has shut before
    the mints are cancelled."""
    app = create_app(settings=Settings(database_url=pg_database_url))
    order: list[str] = []
    admitting: list[bool] = []
    close_database = app.state.database_aclose
    cancelled = asyncio.Event()

    class Mints:
        async def aclose(self) -> None:
            admitting.append(LIFECYCLE.admitting)
            order.append("mints cancelled")
            cancelled.set()

    async def recorded_close() -> None:
        order.append("database closed")
        await close_database()

    async def settling() -> None:
        # The closing write, then the wait for the stream's mints, which
        # gives up after a while.
        await asyncio.sleep(0.05)
        await asyncio.wait({asyncio.ensure_future(cancelled.wait())}, timeout=0.5)
        order.append("owner finished")

    app.state.database_aclose = recorded_close
    async with run_lifespan(app):
        app.state.early_mints = Mints()
        app.state.studio.owners.start(settling())

    assert order == ["mints cancelled", "owner finished", "database closed"]
    assert admitting == [False]


@pytest.mark.parametrize("surface", ["studio", "mcp"])
async def test_lifespan_shutdown_ends_rolling_card_work_before_the_refresh_closes_its_apis_client(
    monkeypatch: pytest.MonkeyPatch, pg_database_url: str, surface: str
) -> None:
    """A rolling card's work runs on past the request that started it, and its replay
    calls through the refresh's apis client. The shutdown ends that work, on Studio's
    cards and on `/mcp`'s, before the refresh releases the client."""
    built: dict[str, Any] = {}

    def capturing(*, surface: str) -> RollingCards:
        built["mcp"] = RollingCards(surface=surface)
        return built["mcp"]

    order: list[str] = []
    close_client = LiveApisClient.aclose

    async def recorded_close(client: LiveApisClient) -> None:
        order.append("apis client closed")
        await close_client(client)

    monkeypatch.setattr(combined_module, "RollingCards", capturing)
    app = create_app(settings=Settings(database_url=pg_database_url))
    built["studio"] = app.state.studio.recorder._executor._rolling_cards
    started = asyncio.Event()

    async def hung() -> Any:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            order.append("read ended")

    async with run_lifespan(app):
        # The startup probes use a separate short-lived client.
        monkeypatch.setattr(LiveApisClient, "aclose", recorded_close)
        reading = asyncio.create_task(
            built[surface].kept_window({"spec_id": "spec_a", "content_version": "ocv_a"}, hung)
        )
        await started.wait()

    assert order[:2] == ["read ended", "apis client closed"]
    with pytest.raises(WindowUnread):
        await reading


# Route 7's edit binding the recipient to the United States.
_PLACED = "spec_" + "a" * 32
_USA = {"base": _PLACED, "set": {"roles": {"recipient": ["country/USA"]}}}


async def test_a_place_read_after_the_shutdown_serves_no_kept_places(
    pg_database_url: str,
) -> None:
    """Once the lifespan has shut down, a place read refuses `PlacesUnavailableError`
    and reads nothing, even for a key whose places a read before the shutdown kept."""

    class _Apis:
        def __init__(self) -> None:
            self.reads = 0

        async def read_place_options(
            self, *, dataset_id: str, role: str, limit: int
        ) -> PlaceListing:
            del role, limit
            self.reads += 1
            page = {
                "items": [
                    {
                        "kind": "entity",
                        "id": "country/USA",
                        "label": "United States",
                        "edits": [{"label": "United States", "change": "set", "edit": _USA}],
                    }
                ]
            }
            path = f"/v2/datasets/{dataset_id}/options"
            checked = checked_body("GET", path, 200, {**page, "partial": False})
            return PlaceListing(items=checked["items"], more=False, partial=checked["partial"])

        async def aclose(self) -> None:
            pass

    apis = _Apis()
    app = create_app(settings=Settings(database_url=pg_database_url))
    built = app.state.place_options
    places = ApisPlaceOptions(base_url="http://apis.test", client=cast(LiveApisClient, apis))
    app.state.place_options = places
    async with run_lifespan(app):
        kept = await places(dataset_id=_PLACED, role="recipient")
    await built.aclose()

    assert kept == ((("country/USA", "United States", _USA),), False)
    with pytest.raises(PlacesUnavailableError):
        await places(dataset_id=_PLACED, role="recipient")
    assert apis.reads == 1


async def test_the_app_starts_presentation_mcps_chart_worker_once_and_stops_it(
    monkeypatch: pytest.MonkeyPatch,
    pg_database_url: str,
) -> None:
    """presentation-mcp's lifespan runs for the app and for the combined server,
    and that lifespan, which owns the chart worker, starts it once for both."""
    worker = tools.chart_worker()
    monkeypatch.setattr(worker, "_warm", True)
    app = create_app(settings=Settings(database_url=pg_database_url))

    async with run_lifespan(app):
        assert worker._warming is not None
        await worker._warming
        process = worker._process
        assert process is not None
        pid = process.pid
        assert pid is not None
        assert pid != os.getpid()

    assert worker._process is None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_the_console_script_module_leaves_the_harness_unimported() -> None:
    """A worker process spawned from `harness-server` runs the script's module
    again, so importing it must not import `harness.server`."""
    probe = "import sys, harness.cli; print('harness.server' in sys.modules)"

    ran = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)

    assert ran.stdout.strip() == "False"


def test_a_chart_worker_started_from_the_console_script_module_leaves_the_harness_unimported(
    tmp_path: Path,
) -> None:
    """`spawn` runs the parent's `__main__` file again in the worker, so the
    worker reports `harness.server` imported if `harness.cli` imports it. The
    script is a file, since a `-c` script has no `__main__` to run again."""
    script = tmp_path / "console_script.py"
    script.write_text(
        "import asyncio\n"
        "import logging\n"
        "import sys\n"
        "\n"
        "from harness.cli import main  # noqa: F401\n"
        "from presentation_mcp.charts.chart_worker import ChartWorker\n"
        "\n"
        "\n"
        "async def run() -> None:\n"
        "    worker = ChartWorker(timeout_s=5.0, warm=True)\n"
        "    worker.start()\n"
        "    assert worker._warming is not None\n"
        "    await worker._warming\n"
        "    await worker.stop()\n"
        "\n"
        "\n"
        'if __name__ == "__main__":\n'
        "    logging.basicConfig(level=logging.INFO, stream=sys.stdout)\n"
        "    asyncio.run(run())\n",
        encoding="utf-8",
    )

    ran = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True, timeout=60
    )

    assert "harness.server not imported" in ran.stdout


def test_a_server_without_a_shared_secret_logs_that_auth_is_open(
    monkeypatch: pytest.MonkeyPatch,
    pg_database_url: str,
) -> None:
    # `configure_logging` replaces the root handlers, so the warning is read
    # off the module logger rather than through caplog.
    warnings: list[str] = []
    monkeypatch.setattr(
        server_module.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    create_app(settings=Settings(database_url=pg_database_url, studio_api_token=None))
    assert any("STUDIO AUTH IS OPEN" in w for w in warnings)


def test_a_server_with_a_shared_secret_does_not_log_open_auth(
    monkeypatch: pytest.MonkeyPatch,
    pg_database_url: str,
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        server_module.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    create_app(settings=Settings(database_url=pg_database_url, studio_api_token="s3cret"))
    assert not any("STUDIO AUTH IS OPEN" in w for w in warnings)


def test_the_server_says_at_startup_that_early_mints_are_on(
    monkeypatch: pytest.MonkeyPatch,
    pg_database_url: str,
) -> None:
    """The studio gets early mints, and the server logs it."""
    infos: list[str] = []
    monkeypatch.setattr(server_module.logger, "info", lambda msg, *args: infos.append(msg % args))

    app = create_app(settings=Settings(database_url=pg_database_url))

    assert app.state.studio.early_mints is not None
    assert any(line.startswith("early mints: on") for line in infos)


@pytest.mark.parametrize("on", [True, False])
def test_early_load_decides_whether_a_search_can_start_one(
    monkeypatch: pytest.MonkeyPatch, pg_database_url: str, on: bool
) -> None:
    """On, the early fetch and the model's go through the two sides of one kept answer.
    Off, the tools get nothing to start a load with and the bare definition surface."""
    captured: dict[str, Any] = {}
    real_build = server_module.build_orchestrator_tools

    def _spy(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return real_build(**kwargs)

    monkeypatch.setattr(server_module, "build_orchestrator_tools", _spy)

    create_app(settings=Settings(database_url=pg_database_url, early_load=on))

    early, definitions = captured["early"], captured["definition_surface"]
    if not on:
        assert early is None
        assert definitions is captured["sources_surface"]
        return
    bare = captured["sources_surface"]
    assert early.start is start_early_load
    assert early.executor.__func__ is McpExecutor.early
    assert early.definition_surface == EarlyLoadSurface(bare=bare, early=True)
    assert definitions == EarlyLoadSurface(bare=bare, early=False)


def test_the_execute_node_runs_against_the_recorded_surface(
    monkeypatch: pytest.MonkeyPatch,
    pg_database_url: str,
) -> None:
    """The `execute` node must run the approved plan against the RECORDED
    surface (`harness.studio.translate.recording.RecordingSurface`, wrapping
    `StudioRunner.surface_recorder`),
    not the bare `ToolSurface` `build_studio_surface` returns -- otherwise
    every plan step's `activity.step` frame goes missing on the served path
    and only compose's presentation calls show up. A test that only checked
    the constructor lambda's arity would pass while the feed stayed dark;
    this asserts on the actual object `studio_graph` receives.
    """
    captured: dict[str, Any] = {}
    real_studio_graph = server_module.studio_graph

    def _spy(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return real_studio_graph(**kwargs)

    monkeypatch.setattr(server_module, "studio_graph", _spy)

    app = create_app(settings=Settings(database_url=pg_database_url))

    surface_recorder = app.state.studio.surface_recorder
    assert isinstance(surface_recorder, RecordingSurface)
    assert captured["tool_surface"] is surface_recorder


def test_healthz_returns_service_version_and_telemetry_state(
    monkeypatch: pytest.MonkeyPatch,
    pg_database_url: str,
) -> None:
    monkeypatch.setattr(telemetry, "_backend", None)
    client = TestClient(create_app(settings=Settings(database_url=pg_database_url)))

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"service": "harness", "version": __version__, "telemetry": "off"}


@pytest.mark.parametrize("state", ["langfuse", "otel", "off"])
def test_telemetry_state_is_readable_from_a_route_that_reaches_the_app(
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    pg_database_url: str,
) -> None:
    """Cloud Run answers `/healthz` itself, so the resolved backend is also
    served from `/status/telemetry`, and that route carries only that value."""
    monkeypatch.setattr(telemetry, "_backend", None if state == "off" else state)
    client = TestClient(create_app(settings=Settings(database_url=pg_database_url)))

    response = client.get("/status/telemetry")

    assert response.status_code == 200
    assert response.json() == {"telemetry": state}
    assert client.get("/healthz").json()["telemetry"] == state


_OUTSIDE_CLIENT = ("203.0.113.7", 443)  # TEST-NET-3: an address off this host
_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "outside", "version": "1"},
    },
}


async def test_the_combined_server_serves_an_outside_client(pg_database_url: str) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with (
        run_lifespan(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app, client=_OUTSIDE_CLIENT),
            base_url="http://testserver",
        ) as outside,
    ):
        response = await outside.post(
            "/mcp/",
            json=_INITIALIZE,
            headers={
                "authorization": "Bearer test-token",
                "accept": "application/json, text/event-stream",
            },
        )

    assert response.status_code == 200


async def test_the_presentation_mount_serves_its_stylesheet_alone_and_the_child_mounts_are_gone(
    pg_database_url: str,
) -> None:
    """A view's iframe loads its theme from `<mount>/theme-<hash>.css`, and
    Prefab's renderer and the fonts beside it, from the host's browser, and cannot
    send the bearer, so the paths stay open to an outside client. Nothing else answers under the presentation mount, and
    data-mcp and analysis-mcp have no mount: Studio calls the children in
    process and outside clients use `/mcp/`."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))
    headers = {
        "authorization": "Bearer test-token",
        "accept": "application/json, text/event-stream",
    }

    async with (
        run_lifespan(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app, client=_OUTSIDE_CLIENT),
            base_url="http://testserver",
        ) as outside,
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as local,
    ):
        theme = await outside.get(f"{PRESENTATION_MCP_MOUNT_PATH}/theme-{THEME_HASH}.css")
        renderer = await outside.get(
            f"{PRESENTATION_MCP_MOUNT_PATH}/prefab-{assets.PREFAB_VERSION}/renderer.js"
        )
        font = await outside.get(f"{PRESENTATION_MCP_MOUNT_PATH}/fonts/{min(assets.FONT_FILES)}")
        gone = [
            await client.request(method, f"{mount}{route}", json=body, headers=headers)
            for client in (outside, local)
            for mount in ("/mcp/data", "/mcp/analysis", PRESENTATION_MCP_MOUNT_PATH)
            for method, route, body in (
                ("POST", "/mcp", _INITIALIZE),
                ("GET", "/healthz", None),
            )
        ]

    assert theme.status_code == 200
    assert theme.text == THEME_CSS
    assert theme.headers["content-type"] == "text/css; charset=utf-8"
    assert renderer.status_code == font.status_code == 200
    assert renderer.headers["content-type"] == "text/javascript; charset=utf-8"
    assert font.headers["content-type"] == "font/woff2"
    assert [response.status_code for response in gone] == [404] * len(gone)


def test_studio_routes_are_mounted(pg_database_url: str) -> None:
    """The studio surface is part of the served app: an unauthenticated turn
    against `create_app` hits the auth check and gets a 401."""
    client = TestClient(create_app(settings=Settings(database_url=pg_database_url)))

    response = client.post(
        "/api/studio/turn",
        json={
            "kind": "turn.request",
            "schema_version": 1,
            "conversation_id": "conv_mount_check",
            "message": "hi",
        },
    )

    assert response.status_code == 401


async def test_lifespan_disposes_the_database_on_shutdown(
    monkeypatch, pg_database_url: str
) -> None:
    """The lifespan's shutdown phase disposes the engine `build_database`
    built (`harness.db.engine.DatabaseHandle`), and not before."""
    app = create_app(settings=Settings(database_url=pg_database_url))

    closed: list[bool] = []
    original_aclose = app.state.database_aclose

    async def tracking_aclose() -> None:
        closed.append(True)
        await original_aclose()

    monkeypatch.setattr(app.state, "database_aclose", tracking_aclose)

    async with run_lifespan(app):
        assert closed == []

    assert closed == [True]


async def test_lifespan_applies_the_harness_migrations_on_postgres(
    pg_empty_engine: AsyncEngine,
) -> None:
    """Startup on a Postgres `DATABASE_URL` creates the harness's tables. The
    test database is a throwaway one, since the migrations
    write to whichever schema the connection's `search_path` names."""
    base_url = pg_empty_engine.url
    name = f"t_{uuid.uuid4().hex[:12]}"
    admin = create_async_engine(base_url, isolation_level="AUTOCOMMIT")
    async with admin.connect() as conn:
        await conn.execute(text(f"CREATE DATABASE {name}"))
    url = base_url.set(database=name)
    try:
        app = create_app(settings=Settings(database_url=url.render_as_string(hide_password=False)))
        async with run_lifespan(app):
            engine = app.state.database_engine
            async with engine.connect() as conn:
                tables = set(
                    (
                        await conn.execute(
                            text(
                                "SELECT table_name FROM information_schema.tables "
                                "WHERE table_schema = 'public'"
                            )
                        )
                    ).scalars()
                )
        assert {"conversations", "runs", "harness_schema_migrations"} <= tables
    finally:
        async with admin.connect() as conn:
            await conn.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
        await admin.dispose()


def _fake_clock_and_sleep(
    start: float = 0.0,
) -> tuple[Callable[[], float], Callable[[float], Awaitable[None]]]:
    """A mutable fake clock plus a `sleep` that advances it by the requested
    duration instead of actually waiting -- `_retry_startup_step`'s deadline
    arithmetic runs against this pair, so a test exercises the
    real budget/backoff logic without any real delay."""
    clock = [start]

    def now() -> float:
        return clock[0]

    async def sleep(seconds: float) -> None:
        clock[0] += seconds

    return now, sleep


async def test_a_startup_step_succeeds_after_transient_failures() -> None:
    """A startup step that fails twice then succeeds returns normally,
    having paused between attempts through the injected `sleep` and `now`
    -- no real delay, so the test stays fast."""
    attempts: list[int] = []

    async def flaky_step() -> None:
        attempts.append(len(attempts) + 1)
        if len(attempts) < 3:
            raise RuntimeError("transient connector failure")

    now, sleep = _fake_clock_and_sleep()

    await server_module._retry_startup_step(
        "flaky_step",
        flaky_step,
        budget_s=60.0,
        sleep=sleep,
        now=now,
    )

    assert attempts == [1, 2, 3]


async def test_a_startup_step_raises_after_the_budget_is_exhausted() -> None:
    """A startup step that always fails re-raises the last error once the
    retry budget runs out, rather than retrying forever."""
    attempts: list[int] = []

    async def failing_step() -> None:
        attempts.append(len(attempts) + 1)
        raise RuntimeError(f"connector failure {len(attempts)}")

    now, sleep = _fake_clock_and_sleep()

    with pytest.raises(RuntimeError, match="connector failure"):
        await server_module._retry_startup_step(
            "failing_step",
            failing_step,
            budget_s=3.0,
            sleep=sleep,
            now=now,
        )

    # backoff sequence: 1s, 2s -- a third 4s pause would exceed the 3s
    # budget, so the third attempt's failure is the one that re-raises.
    assert attempts == [1, 2, 3]


async def test_a_slow_migration_is_not_cut_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An attempt has no bound of its own, since `apply_pending` bounds each
    statement, so a slow migration completes on its first attempt."""
    attempts: list[int] = []

    async def slow_apply_pending(engine: object, **_: object) -> list[str]:
        attempts.append(len(attempts) + 1)
        await asyncio.sleep(0.05)
        return []

    async def no_adk_tables(engine: object) -> list[str]:
        return []

    monkeypatch.setattr(server_module, "apply_pending", slow_apply_pending)
    monkeypatch.setattr(server_module, "live_adk_tables", no_adk_tables)

    await server_module._apply_migrations_with_retries(cast(AsyncEngine, object()), budget_s=0.0)

    assert attempts == [1]


async def _preflight(app: FastAPI, origin: str) -> httpx2.Response:
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://cors.test"
    ) as client:
        return await client.options(
            "/api/studio/turn",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )


async def test_cors_origins_setting_admits_listed_origins_only(pg_database_url: str) -> None:
    """The server answers browser preflights for the origins in
    STUDIO_CORS_ORIGINS and for no other; with the list empty (the deployed
    posture) it sends no CORS headers at all. A listed origin may read the
    turn index header a stream names its turn in."""
    listed = "http://localhost:8091"
    app = create_app(settings=Settings(database_url=pg_database_url, studio_cors_origins=[listed]))
    allowed = await _preflight(app, listed)
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == listed
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://cors.test"
    ) as client:
        read = await client.get("/healthz", headers={"Origin": listed})
    assert TURN_INDEX_HEADER in read.headers.get("access-control-expose-headers", "").split(",")
    refused = await _preflight(app, "http://evil.example")
    assert "access-control-allow-origin" not in refused.headers

    closed = await _preflight(create_app(settings=Settings(database_url=pg_database_url)), listed)
    assert "access-control-allow-origin" not in closed.headers


def test_cors_origins_setting_parses_a_comma_separated_env_value() -> None:
    """The env var is a comma-separated list, the shape a shell can set."""
    settings = Settings(studio_cors_origins="http://localhost:8091, http://localhost:3000")  # type: ignore[arg-type]
    assert settings.studio_cors_origins == ["http://localhost:8091", "http://localhost:3000"]
    assert Settings(studio_cors_origins="").studio_cors_origins == []  # type: ignore[arg-type]


# Cloud Run's gap between SIGTERM and SIGKILL.
CLOUD_RUN_SIGKILL_AFTER_S = 10.0


@pytest.mark.parametrize(
    ("name", "resolved"),
    [
        ("gemini-helium", "gemini-helium"),
        ("Gemini:gemini-helium", "gemini-helium"),
        ("gemini:gemini-helium", "gemini-helium"),
        ("models/gemini-helium", "gemini-helium"),
        ("Gemini:models/gemini-helium", "gemini-helium"),
    ],
)
def test_the_model_name_is_resolved_to_the_one_the_developer_api_is_sent(
    name: str, resolved: str
) -> None:
    assert server_module.resolved_model_name(name) == resolved


@pytest.mark.parametrize(
    "name",
    [
        "projects/p/locations/l/publishers/google/models/gemini-helium",
        "Gemini:projects/p/locations/l/publishers/google/models/gemini-helium",
        "claude-sonnet-5-5",
        "Other:gemini-helium",
        "Gemini:",
        "Gemini:models/",
    ],
)
def test_a_model_name_the_developer_api_cannot_serve_refuses_startup(
    name: str, pg_database_url: str
) -> None:
    with pytest.raises(ModelNameRefusedError):
        create_app(settings=Settings(database_url=pg_database_url, model_name=name))


def test_create_app_gives_the_orchestrator_and_edit_card_one_resolved_model_name(
    pg_database_url: str,
) -> None:
    app = create_app(
        settings=Settings(database_url=pg_database_url, model_name="Gemini:gemini-helium")
    )

    assert app.state.studio.edit_model.model_name == "gemini-helium"


@pytest.mark.parametrize("name", ["models/gemini-helium", "Gemini:models/gemini-helium"])
def test_create_app_runs_the_planner_and_orchestrator_on_one_resolved_model_name(
    name: str, pg_database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every name `resolved_model_name` accepts starts the server, and the
    planner and the orchestrator reach the model under the one resolved name."""
    monkeypatch.setenv("PLANNER_MODEL_NAME", name)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    graph: dict[str, Any] = {}
    orchestrated: list[str] = []
    monkeypatch.setattr(server_module, "studio_graph", lambda **kwargs: graph.update(kwargs))
    monkeypatch.setattr(
        server_module,
        "gemini_model",
        lambda model_name, **kwargs: orchestrated.append(model_name),
    )

    app = create_app(settings=Settings(database_url=pg_database_url, model_name=name))
    graph["model"]()

    assert graph["planner"]._planner._model_name == "gemini-helium"
    assert orchestrated == ["gemini-helium"]
    assert app.state.studio.edit_model.model_name == "gemini-helium"


def test_main_bounds_the_request_drain_so_the_owners_close_before_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cloud Run sends SIGKILL 10 s after SIGTERM. Uvicorn's drain, the wait
    for the stream owners' closing writes and the engine close fit inside it,
    with a second to spare."""
    passed: dict[str, Any] = {}

    def fake_app(*, settings: Settings) -> object:
        return object()

    monkeypatch.setattr(server_module, "create_app", fake_app)
    monkeypatch.setattr(server_module.uvicorn, "run", lambda app, **kwargs: passed.update(kwargs))
    monkeypatch.setattr(server_module, "Settings", lambda: Settings(database_url=None))

    server_module.main()

    engine_close_s = 0.5
    assert (
        passed["timeout_graceful_shutdown"] + SHUTDOWN_WAIT_S + engine_close_s
        <= CLOUD_RUN_SIGKILL_AFTER_S - 1.0
    )


def _postgres_error(sqlstate: str | None) -> asyncpg.PostgresError:
    error = asyncpg.PostgresError("failed")
    error.sqlstate = sqlstate
    return error


async def test_a_migration_refusal_is_fatal_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A SQLSTATE beginning `DFA`, a migration's own refusal, is not retried."""
    attempts: list[int] = []

    async def refusing_apply_pending(engine: object, **_: object) -> list[str]:
        attempts.append(len(attempts) + 1)
        raise _postgres_error("DFA04")

    monkeypatch.setattr(server_module, "apply_pending", refusing_apply_pending)
    now, sleep = _fake_clock_and_sleep()

    with pytest.raises(server_module._MigrationRefusedError) as refusal:
        await server_module._apply_migrations_with_retries(
            cast(AsyncEngine, object()), budget_s=60.0, sleep=sleep, now=now
        )

    assert attempts == [1]
    assert refusal.value.sqlstate == "DFA04"


async def test_an_uncleared_adk_ledger_session_refuses_startup_with_nothing_applied(
    pg_empty_engine: AsyncEngine,
) -> None:
    """0003's cutover gate (DFA02) stops startup at the first attempt while an
    ADK ledger session was never imported, and the run applies no migration."""
    async with pg_empty_engine.begin() as conn:
        await conn.execute(
            text(
                "CREATE TABLE sessions (app_name varchar(128) NOT NULL, "
                "user_id varchar(128) NOT NULL, id varchar(128) NOT NULL, state jsonb NOT NULL, "
                "create_time timestamp NOT NULL, update_time timestamp NOT NULL)"
            )
        )
        await conn.execute(
            text(
                "INSERT INTO sessions VALUES ('dfo_analyst_graph.ledger', 'p', 'a-public-id', '{}', "
                "now(), now())"
            )
        )
    now, sleep = _fake_clock_and_sleep()

    with pytest.raises(server_module._MigrationRefusedError) as refusal:
        await server_module._apply_migrations_with_retries(
            pg_empty_engine, budget_s=60.0, sleep=sleep, now=now
        )

    assert refusal.value.sqlstate == "DFA02"
    assert "DFA02 entry" in str(refusal.value)
    assert "a-public-id" not in str(refusal.value)
    async with pg_empty_engine.connect() as conn:
        applied = (
            await conn.execute(text("SELECT count(*) FROM harness_schema_migrations"))
        ).scalar()
        conversations = (await conn.execute(text("SELECT to_regclass('conversations')"))).scalar()
    assert (applied, conversations) == (0, None)


async def test_any_other_migration_failure_retries_and_ends_as_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[int] = []

    async def failing_apply_pending(engine: object, **_: object) -> list[str]:
        attempts.append(len(attempts) + 1)
        raise RuntimeError("the connector found no credentials")

    monkeypatch.setattr(server_module, "apply_pending", failing_apply_pending)
    now, sleep = _fake_clock_and_sleep()

    with pytest.raises(RuntimeError, match="the connector found no credentials"):
        await server_module._apply_migrations_with_retries(
            cast(AsyncEngine, object()), budget_s=10.0, sleep=sleep, now=now
        )

    assert len(attempts) >= 2
