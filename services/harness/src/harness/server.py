"""FastAPI app factory and entrypoint for the harness service."""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
import uvicorn
from analysis_mcp.server import mcp as analysis_mcp
from common.service.auth import apply_gate
from common.service.caller import MCP_SURFACE, STUDIO_SURFACE
from common.service.lifecycle import LIFECYCLE
from common.service.logging import configure_logging
from common.telemetry.tracing import backend as telemetry_backend
from common.telemetry.tracing import init_telemetry
from data_mcp.server import mcp as data_mcp
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastmcp.utilities.lifespan import combine_lifespans
from google import genai
from presentation_mcp.server import mcp as presentation_mcp
from presentation_mcp.server import theme_css
from pydantic_ai.models.google import GoogleModel
from sqlalchemy import make_url
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.applications import Starlette
from starlette.routing import Route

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
from harness.db.adk_archive import PREFIX, archive_state, ledger_resolves, live_adk_tables
from harness.db.engine import DatabaseHandle, build_database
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
from harness.studio.refresh import build_live_refresh, create_live_refresh_router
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
    handing_back_planner_failures,
)

logger = logging.getLogger(__name__)

SERVICE_NAME = "harness"


def _stylesheet_app() -> Starlette:
    """presentation-mcp's theme stylesheet route alone
    (`presentation_mcp.server.theme_css`), mounted at
    `PRESENTATION_MCP_MOUNT_PATH`, where `PRESENTATION_PUBLIC_URL` names it. A
    view's iframe loads it from the host's browser, which cannot send a bearer,
    so the route is open. Every other path under the mount answers 404."""
    return Starlette(routes=[Route("/theme-{version}.css", theme_css, methods=["GET"])])


# Total wall-clock budget `_lifespan` gives the startup migrations
# (`apply_pending`). A runtime identity's IAM grant can still be propagating
# when a fresh revision starts, taking minutes rather than seconds to land;
# Cloud Run's default startup probe window is 240 s, so this leaves headroom
# for the rest of startup.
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
    """Run the awaitable `step()` returns, retrying with bounded exponential backoff.

    A failed attempt is logged with its exception and followed by a `sleep`
    pause that doubles up to `_STARTUP_MAX_BACKOFF_S`, capped so it
    never pushes the call past `budget_s` total. The last exception is
    re-raised once no time remains in the budget, and an exception in `fatal`
    is re-raised at once. `sleep` and `now` are parameters for tests to
    replace real waiting and a real clock with instant, deterministic fakes.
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
    """A refusal to start that waiting does not change: a SQLSTATE beginning
    `DFA` raised by a migration (`0003_turns.sql`,
    `0005_rename_adk_tables.sql`) or `DFA05` from
    `_refuse_beside_adk_tables`. `sqlstate` holds the code, which deploy/README.md
    lists with each refusal's manual step, and the message leads with it. A
    `DFA05` refusal also carries the `tables` it names; `beside`, those of
    them whose own `adk_archive_<name>` resolves (the rest are without it);
    `archive_present`, whether any `adk_archive_<name>` table resolves,
    which decides the step; `foreign_archive_names`, the tables of an archive
    name that resolve without the archive's columns; and `ledger_present`,
    whether `adk_ledger_imports` resolves under its own name."""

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
    """Raise `_MigrationRefusedError` with `DFA05` while any of ADK's tables
    resolves on `search_path` under its own name with ADK's columns
    (`harness.db.adk_archive.live_adk_tables`). This image does not start
    beside them, since an image that reads them may be serving, as after a
    rollback and `restore --apply`, or as a stray revision that created them
    afresh. The message names, for each such table, whether its own
    `adk_archive_<name>` resolves (`harness.db.adk_archive.archive_state`):
    with it, the live table was created after the archive and holds only
    what that image wrote since; without it, the live table can be restored
    history. It also names each table of an archive name that resolves
    without the archive's columns, and deploy/README.md's `DFA05` entry
    gives the step for each case."""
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
    """Retry `apply_pending` under `_retry_startup_step`'s budget. An
    attempt has no bound of its own. `apply_pending` bounds each statement
    with `statement_timeout`, each lock wait with `lock_timeout` and each
    call it makes with `MIGRATION_CALL_TIMEOUT_S`, this budget, so a
    migration of several statements runs as long as its statements take
    within it.
    A failed attempt leaves no lock behind, because `apply_pending` holds
    a transaction-level lock. Each attempt then runs
    `_refuse_beside_adk_tables`. A `MigrationChecksumError` is a fault in the
    files, and a refusal (a SQLSTATE beginning `DFA`) a fact about the
    database, so each propagates at once."""

    async def attempt() -> None:
        try:
            await apply_pending(engine)
        except asyncpg.PostgresError as exc:
            sqlstate = getattr(exc, "sqlstate", None) or ""
            if sqlstate.startswith("DFA"):
                raise _MigrationRefusedError(sqlstate, str(exc)) from exc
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
    """The database `settings` selects (`harness.db.engine.build_database`).
    Raises `RuntimeError` when it selects none, or a `database_url` for
    another database than Postgres, before building an engine for it."""
    url = settings.database_url
    postgres = url is None or make_url(url).get_backend_name() == "postgresql"
    database = build_database(settings=settings) if postgres else None
    if database is None:
        raise RuntimeError(
            "the studio stores conversations in Postgres: set DATABASE_URL to a Postgres "
            "URL or the SESSION_STORE_* variables of the Cloud SQL Connector"
        )
    return database


def log_place_options() -> None:
    """Log that cards offer a change of places. Whether apis serves the options
    door is learnt when the door is read (`harness.cards.units.place_options.ApisPlaceOptions`),
    so startup reads nothing."""
    logger.info(
        "studio place options: on (apis' options door is checked when it answers "
        "404 or outside its contract)"
    )


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None]:
    configure_logging()
    LIFECYCLE.open()
    # Runs at startup, so an instance that can't reach its database, or whose
    # tables are behind this release's migrations, fails its startup probe.
    # Every studio route needs the conversation tables. `create_app` refuses
    # any database but Postgres.
    await _apply_migrations_with_retries(
        app.state.database_engine,
        budget_s=_STARTUP_DB_RETRY_BUDGET_S,
    )
    log_place_options()
    yield
    # The process's gate shuts first: from here no entry starts or joins shared work,
    # and every wait below ends by the shutdown's deadline (`LIFECYCLE.deadline`).
    LIFECYCLE.shut()
    # Early mints still running are cancelled next, while the child servers
    # they call in process are still up. apis finishes any mint already posted. No closing
    # write reads a mint, and cancelling them ends at once every owner's wait
    # for its stream's mints (`harness.pipeline.early_mint.EarlyMints.settle`), so the
    # wait below spends its budget on closing writes alone.
    try:
        await app.state.early_mints.aclose()
    except Exception:
        logger.exception("failed to cancel the early mints during shutdown")
    # The owners of Studio streams still running finish their closing writes
    # before anything they use closes. Past a graceful-shutdown timeout the
    # server stops waiting for their responses, and the event loop's teardown
    # would cancel an owner mid-write (`harness.studio.stream.stream.LiveOwners`).
    try:
        left_s = LIFECYCLE.deadline() - asyncio.get_running_loop().time()
        await app.state.studio.owners.wait(timeout=max(min(SHUTDOWN_WAIT_S, left_s), 0))
    except Exception:
        logger.exception("failed to wait for the studio stream owners during shutdown")
    # Every task kept past its caller ends before anything it calls through closes:
    # the harness's, and the child servers' mint POSTs and statistics fetches.
    try:
        await LIFECYCLE.close()
    except Exception:
        logger.exception("failed to end the kept work during shutdown")
    try:
        await app.state.write_title.aclose()
    except Exception:
        logger.exception("failed to close the title writer during shutdown")
    try:
        await app.state.live_refresh.aclose()
    except Exception:
        logger.exception("failed to close the live refresh clients during shutdown")
    try:
        await app.state.stated_scope.aclose()
    except Exception:
        logger.exception("failed to close the stated-scope reader during shutdown")
    try:
        await app.state.place_options.aclose()
    except Exception:
        logger.exception("failed to close the place options reader during shutdown")
    # Disposes whatever `build_database` opened: the engine for the
    # plain-`DATABASE_URL` backend, and the engine plus the connector for the
    # Cloud SQL Connector path (`harness.db.engine.DatabaseHandle`). Guarded
    # the same way as the closes above.
    try:
        await app.state.database_aclose()
    except Exception:
        logger.exception("failed to close the database during shutdown")


def create_app(
    *,
    settings: Settings | None = None,
) -> FastAPI:
    """Build the harness FastAPI app.

    Builds the database engine eagerly so wiring failures surface at
    startup rather than on first request, and refuses a missing database or
    one that is not Postgres. `settings` is injectable for
    tests.

    Logging is configured here as well as in the lifespan, so eager
    construction below, which logs its database choice, has its
    output captured ahead of the logging module's pre-configuration
    defaults. `configure_logging` is idempotent, so the lifespan's call is
    a no-op.

    The data-mcp, analysis-mcp, and presentation-mcp FastMCP servers run in
    this process rather than as separate services: one warm Cloud Run instance
    instead of four, and no cold starts on agent tool calls (see
    docs/architecture.md). Studio calls them in process
    (`harness.agents.host.surface`, `harness.studio.clients`), and outside
    MCP clients reach them through the combined server
    (`harness.public_mcp.combined`) at `COMBINED_MCP_MOUNT_PATH`: one FastMCP parent
    over the same three objects. `PRESENTATION_MCP_MOUNT_PATH` serves
    presentation-mcp's theme stylesheet alone (`_stylesheet_app`), which a
    view's iframe loads from the host's browser.

    Each server's lifespan installs the stores its tools share, and
    `combine_lifespans` runs them, the combined server's and the harness's
    together, so the stores are in place before the first call.
    """
    configure_logging()
    # Runs before the agents are built. A backend coming up says whether
    # their spans carry message content (`common.telemetry.tracing`), which the
    # planner reads as it is built (`harness.agents.host.adapter.PlannerAdapter`).
    init_telemetry(service_name=SERVICE_NAME)
    resolved_settings = settings or Settings()
    # Read once. An unknown value or a share outside [0, 1] refuses startup,
    # and every turn begins under this one reading (`StudioRunner.history`).
    history = HistorySettings()
    model_name = resolved_model_name(resolved_settings.model_name)
    # Read once, for the model check here and the planner `build_planner` builds.
    agent_settings = AgentSettings()
    # Every agent's texts were written for one model (`harness.agents.models.surface`), so
    # another refuses startup.
    check_studio_models(
        model_name=resolved_settings.model_name,
        planner_model_name=agent_settings.planner_model_name,
        fallback_model_name=resolved_settings.studio_fallback_model,
    )
    title_models = resolved_title_models(resolved_settings)

    # Every gated `FastMCP(...)` already carries a `BearerTokenVerifier`:
    # the three singletons from import time (`common.service.auth`), the
    # combined parent from `build_combined_mcp`. `apply_gate`
    # resolves the process-wide token/disabled policy (first caller wins, and
    # every call here reads the same `resolved_settings`, so they agree) and
    # only has to act when the override says the gate should come off. This
    # must run before `.http_app()`, which bakes `auth`'s presence into the
    # route table it builds.
    #
    # The refresh is built first, since the combined server replays a rolling frame
    # through it when a chart draws other series than the frame's latest period was
    # taken over, as the studio stack does below. The refresh builds both surfaces'
    # rolling cards; the process lifecycle ends their work before its `aclose` closes
    # the clients the work calls through.
    live_refresh = build_live_refresh(settings=resolved_settings)
    combined_mcp = build_combined_mcp(
        settings=resolved_settings,
        rolling_cards=live_refresh.rolling_cards(
            surface=MCP_SURFACE, max_replays=resolved_settings.live_refresh_max_in_flight
        ),
    )
    for gated in (data_mcp, analysis_mcp, presentation_mcp, combined_mcp):
        apply_gate(
            gated,
            token=resolved_settings.mcp_api_token,
            disabled=resolved_settings.mcp_auth_disabled,
        )

    # Built for their lifespans alone, which install each server's stores; none
    # of them is mounted.
    data_mcp_app = data_mcp.http_app(transport="streamable-http")
    analysis_mcp_app = analysis_mcp.http_app(transport="streamable-http")
    presentation_mcp_app = presentation_mcp.http_app(transport="streamable-http")
    combined_mcp_app = public_http_app(combined_mcp)

    app = FastAPI(
        title=SERVICE_NAME,
        # FastAPI 0.165 opens a span per request on the global tracer provider.
        # The turn's own spans, exported under the turn's trace id, are the
        # only ones the service exports.
        telemetry={"tracing": False},
        # `combine_lifespans` enters these in order. The combined server
        # starts after the three servers, so their lifespans have already run
        # and `children_start_once` can check it does not run them again.
        # `_lifespan` runs last, once every server has started.
        lifespan=combine_lifespans(
            data_mcp_app.lifespan,
            analysis_mcp_app.lifespan,
            presentation_mcp_app.lifespan,
            children_start_once(combined_mcp_app.lifespan),
            _lifespan,
        ),
    )
    app.state.settings = resolved_settings
    # `create_app` needs the `aclose` half too, for `_lifespan`'s shutdown
    # phase.
    database = _postgres_database(resolved_settings)
    engine = database.engine
    app.state.database_engine = engine
    app.state.database_aclose = database.aclose

    app.state.live_refresh = live_refresh

    # The studio stack: the turn graph, its orchestrator agent and planner,
    # behind the v1 wire contract (docs/studio-contract-v1.md).
    # Resolver and executor call the child servers in process; the agents build
    # their genai clients lazily, so construction here stays keyless. A missing
    # GOOGLE_API_KEY fails the first turn, visibly, as a stream-fatal error
    # frame. The planner node is the planner with
    # `harness.agents.planner.translate.tool.build_translate`'s translation run on each
    # `plan` call, behind `harness.agents.host.adapter.PlannerAdapter`.
    # The server allows exactly the origins listed in STUDIO_CORS_ORIGINS (a
    # browser page on another port during local testing); with the list
    # empty it sends no CORS headers, which is the deployed posture.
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
        # PLACEHOLDER ACCESS CONTROL. Without the shared secret every
        # non-empty bearer token is accepted, so anyone who holds the URL
        # can drive the agent. Set STUDIO_API_TOKEN on any server that is
        # reachable beyond the developer's machine.
        logger.warning(
            "STUDIO AUTH IS OPEN: STUDIO_API_TOKEN is unset, so any non-empty "
            "bearer token is accepted. Set it before exposing this server."
        )
    # Shared with `StudioRunner` below (`provenance=provenance`), so the
    # approved-plan path's `get_data` writer (`RecordingSurface`) and
    # `McpExecutor`'s own direct-fetch writer land in the same store
    # component assembly reads from (`harness.cards.frames.provenance`).
    provenance = ProvenanceStore()
    # The store exists before the executor, which reads the lineage stored
    # with each card through it, and before the graph, because the recall
    # function is bound to it (conversation resolved per request via
    # contextvar).
    store = StudioStore(engine, lineage_engine=database.lineage_engine)
    # The executor replays a rolling frame through the refresh's clients when
    # a card draws other series than the frame's latest period was taken over.
    executor = McpExecutor(
        settings=resolved_settings,
        provenance=provenance,
        card_lineages=store,
        rolling_cards=live_refresh.rolling_cards(surface=STUDIO_SURFACE),
    )
    # Each card's retrievals, sent before approval through the executor's
    # own `get_data` clients, as many at once as a run's steps.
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
    # Built once and threaded into both the `execute` node below and
    # `build_planner`'s planner (which reads skills through it and
    # passes it on to the translator), so the two compile against one set
    # of schemas, read once, rather than each fetching its own copy.
    # Opens no connection at construction.
    tool_surface = build_studio_surface(settings=resolved_settings)
    # With early loads on, the orchestrator's `fetch` resolves a definition through a
    # surface that takes the answer an early fetch kept.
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
    # One for the process, since it holds a connection pool `_lifespan` closes.
    stated_scope = build_stated_scope_reader(resolved_settings)
    app.state.stated_scope = stated_scope
    place_options = build_place_options_reader(resolved_settings)
    app.state.place_options = place_options
    logger.info("orchestrator thinking level: %s", resolved_settings.orchestrator_thinking_level)
    logger.info("edit card thinking level: %s", resolved_settings.edit_thinking_level)

    @functools.cache
    def genai_client() -> genai.Client:
        # Built at the first model call, so construction here stays keyless.
        return genai.Client()

    def model() -> GoogleModel:
        # One per orchestrator run, on the turn's budget (`harness.turn.budget`).
        return gemini_model(
            model_name,
            client=genai_client(),
            budget=current_turn_budget.get(),
            role="orchestrator",
            passes_text=True,
        )

    # Its client is apart from `genai_client`, so the title's request, sent beside
    # the agent's first, does not take the warm connection from its pool.
    write_title = TitleWriter(model_names=title_models, client=genai.Client)
    app.state.write_title = write_title
    logger.info("session title models: %s", ", ".join(title_models) or "off")

    # Runs are kept in the conversation's `runs` table, and a run completes
    # once its derived results are published with their replay recipes.
    run_ledger = StudioRunLedger(store)

    def create_graph(recorder: Any, surface_recorder: Any) -> Graph[GraphEvent]:
        # The orchestrator's tools run through the same recorder and
        # recording surface as the `execute` node, so their steps and cards
        # reach the wire.
        tools = build_orchestrator_tools(
            resolver=McpResolver(settings=resolved_settings),
            executor=recorder,
            surface=surface_recorder,
            dfo_faq_surface=tool_surface,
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
            # A planner that cannot plan hands its reason back to the agent
            # and the turn goes on.
            planner=handing_back_planner_failures(
                build_planner(
                    settings=resolved_settings,
                    agent_settings=agent_settings,
                    surface=tool_surface,
                    stated_scope=stated_scope,
                )
            ),
            # Its spans carry the messages as the planner's do
            # (`content_on_spans`).
            orchestrator=orchestrator_agent(
                tools,
                thinking_level=resolved_settings.orchestrator_thinking_level,
                include_content=content_on_spans(),
            ),
            model=model,
            carried=make_carried_history(store),
            tools=tools,
            executor=recorder,
            # The recorded wrapper, not the bare `tool_surface` above: the
            # `execute` node must run against the recorder that writes each
            # retrieval's manifest into provenance and links each answer
            # frame's lineage (`RecordingSurface`), and a call made through
            # it outside a plan shows as a line of its own. The bare
            # surface is the one `build_planner` compiles schemas against and
            # the planner reads skills through; neither is a plan step. The
            # `seed` node stores definitions through the bare surface, off the
            # Activity feed.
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
        history=history,
        model_name=model_name,
        write_title=write_title if title_models else None,
    )
    app.state.studio = studio
    app.include_router(create_studio_router(studio, settings=resolved_settings))

    # `POST /api/studio/refresh` sits on a router of its own: it takes the
    # live-refresh principal as its bearer and runs no model.
    if resolved_settings.live_refresh_principal is None:
        logger.warning(
            "LIVE REFRESH IS CLOSED: LIVE_REFRESH_PRINCIPAL is unset, so "
            "POST /api/studio/refresh refuses every caller with 401."
        )
    app.include_router(create_live_refresh_router(settings=resolved_settings))

    # The combined server's `/mcp/healthz` reports its children's. Starlette
    # matches mounts in registration order, so the combined mount at `/mcp`
    # goes last.
    app.mount(PRESENTATION_MCP_MOUNT_PATH, _stylesheet_app())
    app.mount(COMBINED_MCP_MOUNT_PATH, combined_mcp_app)

    # `telemetry` is the backend `init_telemetry` resolved at startup:
    # "langfuse", "otel" or "off". Cloud Run's Google Frontend answers the
    # exact path `/healthz` itself, so a request there never reaches this
    # app; `/status/telemetry` serves the same one value from a path that does.
    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"service": SERVICE_NAME, "version": __version__, "telemetry": telemetry_backend()}

    @app.get("/status/telemetry")
    async def telemetry_status() -> dict[str, str]:
        return {"telemetry": telemetry_backend()}

    return app


# Seconds `uvicorn` waits for open responses after SIGTERM before it cancels
# them, which makes each stream's owner cut its turn and write its close.
# Cloud Run sends SIGKILL 10 s after SIGTERM. uvicorn 0.55 sees the signal at its
# next 0.1 s tick, gives connections 0.1 s to take the shutdown, waits up to this
# 1 s for open responses, then cancels the rest and starts the lifespan shutdown in
# the same step: 1.2 s at most. `_lifespan` exits first and shuts the process's gate,
# and every wait from there ends by `SHUTDOWN_BUDGET_S` (7.5 s,
# `common.service.lifecycle`) later: the early mints' unwinding, the owners' closing
# writes (at most `SHUTDOWN_WAIT_S`, 7 s, of it), the kept work `LIFECYCLE.close`
# ends, the chart worker's stop in presentation-mcp's lifespan, and each GCS store's
# wait for its worker threads in data-mcp's and analysis-mcp's. That is 8.7 s. The
# closes no deadline bounds (each client, store client and database engine, and the
# chart worker's kill) share the 1.3 s left. After the lifespan, `asyncio.run`'s
# teardown joins every worker thread still running: a decode `RowClaim.hold_through`
# leaves running (`asyncio.to_thread`), and a GCS store call its close stopped waiting
# for. Such a thread writes nothing, and Cloud Run's SIGKILL at 10 s ends the
# process if it runs that long.
GRACEFUL_SHUTDOWN_S = 1


def main() -> None:
    """Entry point for the `harness-server` console script."""
    settings = Settings()
    uvicorn.run(
        create_app(settings=settings),
        host="0.0.0.0",
        port=settings.port,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
    )


if __name__ == "__main__":
    main()
