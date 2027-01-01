"""FastAPI app factory and entrypoint for the harness service."""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from analysis_mcp.server import mcp as analysis_mcp
from common.service.auth import apply_gate
from common.service.caller import STUDIO_SURFACE
from common.service.lifecycle import LIFECYCLE
from common.service.logging import configure_logging
from common.telemetry.tracing import backend as telemetry_backend
from common.telemetry.tracing import init_telemetry
from data_mcp.server import mcp as data_mcp
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastmcp.utilities.lifespan import combine_lifespans
from google import genai
from presentation_mcp.server import asset_routes
from presentation_mcp.server import mcp as presentation_mcp
from pydantic_ai.models.google import GoogleModel
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.applications import Starlette

from harness import __version__
from harness.agents.host.answers import content_on_spans
from harness.agents.host.events import GraphEvent
from harness.agents.host.surface import build_studio_surface
from harness.agents.models.gemini_model import gemini_model
from harness.agents.models.settings import AgentSettings
from harness.agents.models.surface import (
    check_studio_models,
    resolved_model_name,
    resolved_title_models,
)
from harness.agents.models.title import TitleWriter
from harness.agents.orchestrator.agent import orchestrator_agent
from harness.cards.frames.provenance import ProvenanceStore
from harness.cards.rolling.cards import RollingCards
from harness.db.adk_archive import PREFIX, archive_state, ledger_resolves, live_adk_tables
from harness.db.engine import DatabaseHandle, build_database, database_url
from harness.db.errors import own_refusal
from harness.db.migrate import MigrationChecksumError, apply_pending
from harness.graph.workflow import studio_graph
from harness.pipeline.early_mint import EarlyMints
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.public_mcp.combined import build_combined_mcp
from harness.public_mcp.server.parent import children_start_once, public_http_app
from harness.settings import (
    COMBINED_MCP_MOUNT_PATH,
    PRESENTATION_MCP_MOUNT_PATH,
    HistorySettings,
    Settings,
)
from harness.studio.clients.early_load import EarlyLoadSurface, start_early_load
from harness.studio.clients.executor import McpExecutor
from harness.studio.clients.resolver import McpResolver
from harness.studio.edit.generative import GeminiEdit
from harness.studio.routes.router import create_studio_router
from harness.studio.runner import StudioRunner
from harness.studio.stream.stream import SHUTDOWN_WAIT_S
from harness.tools.build import build_orchestrator_tools
from harness.tools.early import EarlyFetch
from harness.turn.budget import current_turn_budget
from harness.turn.conversation.store.live import (
    make_canvas_cards,
    make_canvas_series,
    make_carried_history,
    make_cut_titles,
    make_recall_part,
    make_remove_cards,
)
from harness.turn.conversation.store.store import StudioStore
from harness.turn.ledger import StudioRunLedger
from harness.turn.loop import Graph
from harness.turn.slots.frames import frame_store_keys
from harness.turn.store import FrameLineage, TurnStore
from harness.wire.frames import TURN_INDEX_HEADER
from harness.wiring import (
    build_place_options_reader,
    build_planner,
    build_stated_scope_reader,
    build_withdrawals_reader,
    check_api_readers,
    handing_back_planner_failures,
)

logger = logging.getLogger(__name__)

SERVICE_NAME = "harness"


def _stylesheet_app() -> Starlette:
    """presentation-mcp's view files alone. A view's iframe loads them from a browser that cannot
    send a bearer, so the routes are open.
    """
    return Starlette(routes=asset_routes())


# A runtime identity's IAM grant can take minutes to propagate. Must leave the rest of startup room
# inside Cloud Run's 240 s startup probe window.
_STARTUP_DB_RETRY_BUDGET_S = 120.0
_STARTUP_INITIAL_BACKOFF_S = 1.0
_STARTUP_MAX_BACKOFF_S = 30.0


async def _retry_startup_step(
    name: str,
    step: Callable[[], Awaitable[object]],
    *,
    budget_s: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    now: Callable[[], float] = time.monotonic,
    fatal: tuple[type[Exception], ...] = (),
) -> None:
    """Retry with exponential backoff until `budget_s` is spent. An exception in `fatal` is raised
    at once.
    """
    deadline = now() + budget_s
    backoff_s = _STARTUP_INITIAL_BACKOFF_S
    attempt = 0
    while True:
        attempt += 1
        try:
            await step()
            return
        except fatal:
            raise
        except Exception:
            remaining_s = deadline - now()
            if remaining_s <= 0:
                logger.exception(
                    "%s attempt %d failed and the %.0fs retry budget is exhausted",
                    name,
                    attempt,
                    budget_s,
                )
                raise
            logger.exception(
                "%s attempt %d failed, retrying (%.0fs left in the retry budget)",
                name,
                attempt,
                remaining_s,
            )
            await sleep(min(backoff_s, remaining_s))
            backoff_s = min(backoff_s * 2, _STARTUP_MAX_BACKOFF_S)


class _MigrationRefusedError(RuntimeError):
    """A refusal to start that waiting does not change.

    `sqlstate` begins `DFA`, and deploy/README.md lists the manual step for each code. The other
    attributes are for `DFA05`, where `archive_present` decides the step.
    """

    def __init__(
        self,
        sqlstate: str,
        message: str,
        *,
        tables: tuple[str, ...] = (),
        beside: tuple[str, ...] = (),
        archive_present: bool = False,
        foreign_archive_names: tuple[str, ...] = (),
        ledger_present: bool = False,
    ) -> None:
        super().__init__(f"{sqlstate}: {message}")
        self.sqlstate = sqlstate
        self.tables = tables
        self.beside = beside
        self.archive_present = archive_present
        self.foreign_archive_names = foreign_archive_names
        self.ledger_present = ledger_present


async def _refuse_beside_adk_tables(engine: AsyncEngine) -> None:
    """Raise `_MigrationRefusedError` with `DFA05` while any of ADK's tables is live, since an image
    that reads them may be serving, as after a rollback and `restore --apply`. A live table
    beside its archive has only what that image wrote since.
    """
    tables = await live_adk_tables(engine)
    if not tables:
        return
    archive, foreign = await archive_state(engine)
    archived_names = {qualified.rpartition(".")[2] for qualified in archive}
    beside = tuple(t for t in tables if PREFIX + t.rpartition(".")[2] in archived_names)
    named = [
        f"{t} ({'beside' if t in beside else 'without'} {PREFIX + t.rpartition('.')[2]})"
        for t in tables
    ]
    detail = f"The archive resolves: {', '.join(archive)}." if archive else "No archive resolves."
    for qualified in foreign:
        detail += f" {qualified} resolves but is not the archive."
    ledger = await ledger_resolves(engine)
    detail += (
        " adk_ledger_imports resolves under its own name."
        if ledger
        else " adk_ledger_imports does not resolve under its own name."
    )
    raise _MigrationRefusedError(
        "DFA05",
        f"ADK's tables resolve on search_path under their own names: {', '.join(named)}. "
        f"{detail} This image does not start beside them, since an image that reads them "
        "may be serving. deploy/README.md's DFA05 entry gives the step for each case.",
        tables=tuple(tables),
        beside=beside,
        archive_present=bool(archive),
        foreign_archive_names=tuple(foreign),
        ledger_present=ledger,
    )


async def _apply_migrations_with_retries(
    engine: AsyncEngine,
    *,
    budget_s: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    now: Callable[[], float] = time.monotonic,
) -> None:
    """Run the migrations, retried within `budget_s`. `apply_pending` bounds each statement itself
    and takes a transaction-level lock, so a failed attempt leaves none behind. A
    `MigrationChecksumError` or a `DFA` refusal does not change with waiting, so each propagates
    at once.
    """

    async def attempt() -> None:
        try:
            await apply_pending(engine)
        except Exception as exc:
            if (stated := own_refusal(exc)) is not None:
                raise _MigrationRefusedError(*stated) from exc
            raise
        await _refuse_beside_adk_tables(engine)

    await _retry_startup_step(
        "apply_pending",
        attempt,
        budget_s=budget_s,
        sleep=sleep,
        now=now,
        fatal=(MigrationChecksumError, _MigrationRefusedError),
    )


def _postgres_database(settings: Settings) -> DatabaseHandle:
    """Raises `RuntimeError` unless `settings` selects a Postgres database."""
    url = settings.database_url
    postgres = url is None or database_url(url).get_backend_name() == "postgresql"
    database = build_database(settings=settings) if postgres else None
    if database is None:
        raise RuntimeError(
            "the studio stores conversations in Postgres: set DATABASE_URL to a Postgres "
            "URL or the SESSION_STORE_* variables of the Cloud SQL Connector"
        )
    return database


def log_place_options() -> None:
    """Whether apis mounts the `/v2` datasets routes is learnt when route 7 is read, so startup
    reads nothing.
    """
    logger.info("studio place options: on (route 7 is checked when it answers route_group_absent)")


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None]:
    configure_logging()
    await check_api_readers(app.state.settings)
    LIFECYCLE.open()
    # At startup, so an instance that cannot reach its database or lacks a migration fails its
    # startup probe.
    await _apply_migrations_with_retries(
        app.state.database_engine,
        budget_s=_STARTUP_DB_RETRY_BUDGET_S,
    )
    log_place_options()
    yield
    # First, so no entry starts shared work from here and every wait below ends by the shutdown's
    # deadline.
    LIFECYCLE.shut()
    # The early mints go before the child servers they call. Cancelling them ends every stream
    # owner's wait for its mints, so the wait below spends its budget on closing writes alone.
    try:
        await app.state.early_mints.aclose()
    except Exception:
        logger.exception("failed to cancel the early mints during shutdown")
    # Stream owners finish their closing writes before anything they use closes, since the event
    # loop's teardown would cancel an owner mid-write.
    try:
        left_s = LIFECYCLE.deadline() - asyncio.get_running_loop().time()
        await app.state.studio.owners.wait(timeout=max(min(SHUTDOWN_WAIT_S, left_s), 0))
    except Exception:
        logger.exception("failed to wait for the studio stream owners during shutdown")
    # Every task kept past its caller ends before anything it calls through closes.
    try:
        await LIFECYCLE.close()
    except Exception:
        logger.exception("failed to end the kept work during shutdown")
    try:
        await app.state.write_title.aclose()
    except Exception:
        logger.exception("failed to close the title writer during shutdown")
    try:
        await app.state.stated_scope.aclose()
    except Exception:
        logger.exception("failed to close the stated-scope reader during shutdown")
    try:
        await app.state.place_options.aclose()
    except Exception:
        logger.exception("failed to close the place options reader during shutdown")
    try:
        await app.state.withdrawals.aclose()
    except Exception:
        logger.exception("failed to close the withdrawals reader during shutdown")
    try:
        await app.state.database_aclose()
    except Exception:
        logger.exception("failed to close the database during shutdown")


def create_app(
    *,
    settings: Settings | None = None,
) -> FastAPI:
    """Build the harness FastAPI app. The database engine is built here, so a wiring failure
    surfaces at startup.

    The three MCP servers run in this process: one warm Cloud Run instance instead of four, and no
    cold starts on agent tool calls. Each server's lifespan installs the stores its tools share, so
    all of them must run before the first call.
    """
    configure_logging()
    # Before the agents are built: the planner reads, as it is built, whether its spans have message
    # content.
    init_telemetry(service_name=SERVICE_NAME)
    resolved_settings = settings or Settings()
    # Read once, so every turn begins under one reading.
    history = HistorySettings()
    model_name = resolved_model_name(resolved_settings.model_name)
    agent_settings = AgentSettings()
    # Every agent's texts were written for one model, so another refuses startup.
    check_studio_models(
        model_name=resolved_settings.model_name,
        planner_model_name=agent_settings.planner_model_name,
        fallback_model_name=resolved_settings.studio_fallback_model,
    )
    title_models = resolved_title_models(resolved_settings)

    # Before `.http_app()`, which bakes `auth`'s presence into the route table. The first caller of
    # `apply_gate` sets the process-wide policy.
    combined_mcp = build_combined_mcp(settings=resolved_settings)
    for gated in (data_mcp, analysis_mcp, presentation_mcp, combined_mcp):
        apply_gate(
            gated,
            token=resolved_settings.mcp_api_token,
            disabled=resolved_settings.mcp_auth_disabled,
        )

    # Built for their lifespans alone. None is mounted.
    data_mcp_app = data_mcp.http_app(transport="streamable-http")
    analysis_mcp_app = analysis_mcp.http_app(transport="streamable-http")
    presentation_mcp_app = presentation_mcp.http_app(transport="streamable-http")
    combined_mcp_app = public_http_app(combined_mcp)

    app = FastAPI(
        title=SERVICE_NAME,
        # FastAPI would open a span per request. The turn's spans are the only ones the service
        # exports.
        telemetry={"tracing": False},
        # Entered in order. The combined server comes after the three, so `children_start_once` can
        # check that it does not run their lifespans again.
        lifespan=combine_lifespans(
            data_mcp_app.lifespan,
            analysis_mcp_app.lifespan,
            presentation_mcp_app.lifespan,
            children_start_once(combined_mcp_app.lifespan),
            _lifespan,
        ),
    )
    app.state.settings = resolved_settings
    database = _postgres_database(resolved_settings)
    engine = database.engine
    app.state.database_engine = engine
    app.state.database_aclose = database.aclose

    # For a browser page on another port during local testing. Empty sends no CORS headers, as
    # deployed.
    if resolved_settings.studio_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.studio_cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
            # A browser reading a stream directly needs the turn's index.
            expose_headers=[TURN_INDEX_HEADER],
        )
    if resolved_settings.studio_api_token is None:
        # Without the shared secret every non-empty bearer token is accepted, so anyone with the URL
        # can drive the agent. Set `STUDIO_API_TOKEN` on any server others can reach.
        logger.warning(
            "STUDIO AUTH IS OPEN: STUDIO_API_TOKEN is unset, so any non-empty "
            "bearer token is accepted. Set it before exposing this server."
        )
    # One store, since component assembly reads from it whichever wrote the retrieval.
    provenance = ProvenanceStore()
    store = StudioStore(engine, lineage_engine=database.lineage_engine)
    executor = McpExecutor(
        settings=resolved_settings,
        provenance=provenance,
        card_lineages=store,
        rolling_cards=RollingCards(surface=STUDIO_SURFACE),
    )
    early_mints = EarlyMints(
        send=executor.get_data_in_background,
        max_concurrent=resolved_settings.executor_max_concurrent_steps,
        settle_s=resolved_settings.early_mint_wait_s,
    )
    app.state.early_mints = early_mints
    logger.info(
        "early mints: on; a card's stream waits up to %gs for their mint POSTs",
        resolved_settings.early_mint_wait_s,
    )
    # Built once, so the `execute` node and the planner compile against one set of schemas.
    tool_surface = build_studio_surface(settings=resolved_settings)
    # An early fetch keeps its answers, which the orchestrator's `fetch` takes through this surface.
    early: EarlyFetch | None = None
    fetch_definitions: ToolSurface = tool_surface
    if resolved_settings.early_load:
        early = EarlyFetch(
            start=start_early_load,
            executor=executor.early,
            definition_surface=EarlyLoadSurface(bare=tool_surface, early=True),
        )
        fetch_definitions = EarlyLoadSurface(bare=tool_surface, early=False)
    logger.info("early loads: %s", "on" if early is not None else "off")
    # One for the process, since it has a connection pool `_lifespan` closes.
    stated_scope = build_stated_scope_reader(resolved_settings)
    app.state.stated_scope = stated_scope
    place_options = build_place_options_reader(resolved_settings)
    app.state.place_options = place_options
    withdrawals = build_withdrawals_reader(resolved_settings)
    app.state.withdrawals = withdrawals
    logger.info("orchestrator thinking level: %s", resolved_settings.orchestrator_thinking_level)
    logger.info("edit card thinking level: %s", resolved_settings.edit_thinking_level)

    @functools.cache
    def genai_client() -> genai.Client:
        # Built at the first model call, so construction stays keyless.
        return genai.Client()

    def model() -> GoogleModel:
        return gemini_model(
            model_name,
            client=genai_client(),
            budget=current_turn_budget.get(),
            role="orchestrator",
            passes_text=True,
        )

    # Apart from `genai_client`, so the title's request does not take the warm connection from its
    # pool.
    write_title = TitleWriter(model_names=title_models, client=genai.Client)
    app.state.write_title = write_title
    logger.info("session title models: %s", ", ".join(title_models) or "off")

    # A run completes once its derived results are published with their replay recipes.
    run_ledger = StudioRunLedger(store)

    def create_graph(recorder: Any, surface_recorder: Any) -> Graph[GraphEvent]:
        # The recorder and recording surface of the `execute` node, so the tools' steps and cards
        # reach the wire.
        tools = build_orchestrator_tools(
            resolver=McpResolver(settings=resolved_settings),
            executor=recorder,
            surface=surface_recorder,
            sources_surface=tool_surface,
            definition_surface=fetch_definitions,
            recall_part=make_recall_part(store),
            canvas_series=make_canvas_series(store),
            canvas_cards=make_canvas_cards(store),
            cut_titles=make_cut_titles(store),
            remove_cards=make_remove_cards(store),
            stated_scope=stated_scope,
            early=early,
        )
        return studio_graph(
            # A planner that cannot plan hands its reason back to the agent and the turn goes on.
            planner=handing_back_planner_failures(
                build_planner(
                    settings=resolved_settings,
                    agent_settings=agent_settings,
                    surface=tool_surface,
                    stated_scope=stated_scope,
                )
            ),
            orchestrator=orchestrator_agent(
                tools,
                thinking_level=resolved_settings.orchestrator_thinking_level,
                include_content=content_on_spans(),
            ),
            model=model,
            carried=make_carried_history(store),
            tools=tools,
            executor=recorder,
            # The `execute` node must run against the recorder that writes each retrieval's manifest
            # into provenance. The bare `tool_surface` is for what is no plan step.
            tool_surface=surface_recorder,
            definition_surface=tool_surface,
            run_ledger=run_ledger,
            publisher=executor.publish_result,
            max_concurrent_steps=resolved_settings.executor_max_concurrent_steps,
            early_mints=early_mints,
            stated_scope=stated_scope,
        )

    studio = StudioRunner(
        create_graph=create_graph,
        executor=executor,
        store=store,
        turns=TurnStore(
            engine,
            clock=store.now,
            lineage=FrameLineage(source=provenance, frame_keys=frame_store_keys),
            lineage_engine=database.lineage_engine,
        ),
        edit_model=GeminiEdit(
            model_name=model_name,
            timeout_s=resolved_settings.turn_model_time_s,
            thinking_level=resolved_settings.edit_thinking_level,
        ),
        tool_surface=tool_surface,
        provenance=provenance,
        early_mints=early_mints,
        run_ledger=run_ledger,
        place_options=place_options,
        is_withdrawn=withdrawals,
        history=history,
        model_name=model_name,
        write_title=write_title if title_models else None,
    )
    app.state.studio = studio
    app.include_router(create_studio_router(studio, settings=resolved_settings))

    # Starlette matches mounts in registration order, so the combined mount at `/mcp` goes last.
    app.mount(PRESENTATION_MCP_MOUNT_PATH, _stylesheet_app())
    app.mount(COMBINED_MCP_MOUNT_PATH, combined_mcp_app)

    # Cloud Run's front end answers `/healthz` itself, so `/status/telemetry` serves the same value
    # from a path that reaches this app.
    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"service": SERVICE_NAME, "version": __version__, "telemetry": telemetry_backend()}

    @app.get("/status/telemetry")
    async def telemetry_status() -> dict[str, str]:
        return {"telemetry": telemetry_backend()}

    return app


# Seconds `uvicorn` waits for open responses after SIGTERM before it cancels them, which makes each
# stream's owner cut its turn and write its close.
#
# Cloud Run sends SIGKILL after 10 s. This wait takes 1.2 s at most and the bounded waits 7.5 s
# (`SHUTDOWN_BUDGET_S`), so the closes no deadline bounds share the 1.3 s left, and raising either
# value takes from them.
GRACEFUL_SHUTDOWN_S = 1


def main() -> None:
    settings = Settings()
    uvicorn.run(
        create_app(settings=settings),
        host="0.0.0.0",
        port=settings.port,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
    )


if __name__ == "__main__":
    main()
