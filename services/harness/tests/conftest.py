"""Fixtures shared across the harness suites.

`decision` and `requirement` build a valid `Decision` and `DatasetRequirement`
with any field overridden, so a test that cares about one field states only
that field. `pinning_decision` builds a `Decision`, resolved by the user by
default, whose `fixes` records a pinned `source_spec_id`, as a stored plan
states it. `derived_requirement` builds a valid
`AggregateRequirement` on top of `requirement`'s dataset, and `requirements`
pairs the two into a plan's minimal, valid `evidence_requirements`. None of
these are trivially constructible -- a `Decision`'s `chosen` value has to be
one of `options`, a requirement has to cite a decision by slot, and a plan's
dataset requirements each have to be read by a derived one -- so an inline
literal in every test would repeat those pairings.

The autouse fixtures run every test with the studio shared secret unset, and
reset `common.auth`'s process-wide bearer-token policy after every test.
Every test runs with `STUDIO_HISTORY=digest` unless it sets the variable
itself, so the recorded request fixtures, whose conversations would otherwise
take an arm from a hash of their ids under the code default `split`, pin the
digest opening.
A developer who has set `STUDIO_API_TOKEN` in the shell would otherwise have
every test request's bearer token refused. A blank value is the setting unset.
No `.env` file reaches `Settings`, since the root conftest's `_isolate_dotenv`
chdirs every test into an empty `tmp_path`.

The workspace-root `conftest.py` carries the same `common.auth` reset, but
`services/harness/pyproject.toml` sets `[tool.pytest.ini_options]`, which
makes pytest's rootdir `services/harness` whenever this suite is invoked
from that directory without `--confcutdir` pointed at the workspace root.
conftest.py collection stops at the rootdir in that case, so the
workspace-root fixture never runs and `common.auth`'s first-caller-wins
policy leaks from whichever test resolves it first into every test that
follows in the same process. Resetting it here too makes this suite
self-isolating regardless of how it is invoked.

`source` builds the `SelectedSource` a discovered dataset resolves to, for the
compiler, translator and executor suites alike.

`running_lifespan` and `mounted_mcp_transport` drive the composed FastAPI
app's lifespan by hand and reach the combined MCP server through it, for tests
that cross the boundary between services. Both are fixtures rather than
importable helpers because a test module importing its own conftest by name is
ambiguous when the workspace root has one too.

The autouse `runner` fixture answers every call the analysis verbs make to
dfo-apis' analysis runner, and every read of a frame it stored, from the replies
recorded in `fixtures/runner_replies.json`, through analysis-mcp's own replay
(`services/analysis-mcp/tests/runner_replay.py`, which says how to record more).

The autouse `_admitted_release` holds `chart_limits.RELEASE` as the release
presentation-mcp admitted, so every chart decision reads its limits;
`chart_limits.admit` holds another table for one test.

`pg_empty_engine` and `pg_engine` give a test its own Postgres schema on a
database each xdist worker (or the one process) gets for the run, on the
server `HARNESS_TEST_DATABASE_URL` names (an asyncpg SQLAlchemy URL, see
`just pg-up`): `pg_empty_engine` has no tables, `pg_engine` has the harness
tables applied. A database per worker, because the migrations' advisory lock
covers a whole database, and workers sharing one would wait on and time out
against each other's migrations. Every connection of the engine resolves
unqualified names in that schema, which is dropped when the test ends.
`pg_database_url` is a fresh database on the same server, copied from a
template with the harness tables applied, for a test that builds the app
with `Settings(database_url=...)`. The variable is separate from
`DATABASE_URL` because `Settings` reads that one and would route every test's
app to Postgres. Without the variable a test using any of these fixtures
fails, so no run passes by skipping them.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import os
import sys
import uuid
from collections.abc import (
    AsyncIterator,
    Callable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import httpx2
import pytest
from analysis_mcp.runner_client import runner_holder
from common.moves.rules import jev_settings
from common.service import auth as mcp_auth
from common.service.caller import set_supplied_caller, set_supplied_turn
from compiler.sources import member_digest
from data_mcp import node_lookup, resolution
from data_mcp.graph_wire import NotHeldEntry
from fastapi import FastAPI
from fastmcp.client.transports import StreamableHttpTransport
from harness.conversation import (
    NO_CONVERSATION,
    current_conversation_id,
    current_conversation_key,
    current_history,
    current_turn_id,
)
from harness.db.migrate import apply_pending
from harness.settings import Settings
from harness.studio_translate import _Records, current_segment
from harness.surface import FLASH_SURFACE, HYDROGEN_SURFACE, set_studio_surface
from mcp.shared._httpx_utils import McpHttpClientFactory
from planner.plan import (
    AggregateRequirement,
    DatasetRequirement,
    Decision,
    DecisionFixes,
    Entity,
    EvidenceRequirement,
    GroupBy,
    Period,
    Reduction,
    ResolvedBy,
    SpecId,
    Unit,
)
from planner.settings import AgentSettings
from planner.workflow import ResolvedEntity, SelectedSource
from presentation_mcp.settings import settings as presentation_settings
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from .chart_limits import LIMITS, admit

SPEC_KENYA = "spec_" + "a" * 32

_RUNNER_REPLIES = Path(__file__).resolve().parent / "fixtures" / "runner_replies.json"


def _load_runner_replay() -> ModuleType:
    """analysis-mcp's `runner_replay`, loaded from its file: that suite's tests are
    no package another suite imports from."""
    path = Path(__file__).resolve().parents[2] / "analysis-mcp" / "tests" / "runner_replay.py"
    spec = importlib.util.spec_from_file_location("harness_tests_runner_replay", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_runner_replay = _load_runner_replay()


@pytest.fixture(autouse=True)
def runner(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The analysis runner the verbs call and the derived frames the harness reads,
    answering from the replies recorded for this suite, so no test reaches a
    network."""
    yield _runner_replay.replayed_runner(monkeypatch, replies_path=_RUNNER_REPLIES)
    runner_holder.set(None)


@pytest.fixture
def in_a_segment(monkeypatch: pytest.MonkeyPatch) -> Iterator[object]:
    """Run the test's recorder calls inside a running segment, as a Studio work's
    `begin` opens one (`harness.studio._open_recorders`), for a test that drives a
    recorder (`harness.studio_translate._Records`) with no work around it. Each
    conversation's segment opens under the fixture's token on the recorder's first
    look at it, and `release` ends it as it ends any segment: a later call under the
    token is dropped."""
    segment = object()
    token = current_segment.set(segment)
    running, forget = _Records.running, _Records.forget
    ended: dict[int, set[str]] = {}

    def opened(self: _Records, conversation: str) -> object | None:
        if conversation not in ended.get(id(self), set()) and running(self, conversation) is None:
            self.open(conversation, segment)
        return running(self, conversation)

    def forgotten(self: _Records, conversation: str) -> None:
        forget(self, conversation)
        ended.setdefault(id(self), set()).add(conversation)

    monkeypatch.setattr(_Records, "running", opened)
    monkeypatch.setattr(_Records, "forget", forgotten)
    yield segment
    current_segment.reset(token)


# An address nothing listens on, which every dfo-apis origin a test does not set reads.
# A developer's local dfo-apis proxy listens on the settings' default, `localhost:8083`.
_UNREACHABLE_APIS = "http://127.0.0.1:9"


@pytest.fixture(autouse=True)
def _no_dfo_apis(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point every dfo-apis origin a test does not set at `_UNREACHABLE_APIS`, so a
    test reaches no dfo-apis on any machine. Every settings object reads
    `DFO_APIS_URL`; presentation-mcp caches its own (`presentation_mcp.settings.settings`),
    so the cache is cleared before the test and after it, and the next read sees the
    origin the test runs under. A test that needs a platform patches
    `presentation_mcp.server.PlatformAssembler` or sets the origin itself."""
    monkeypatch.setenv("DFO_APIS_URL", _UNREACHABLE_APIS)
    presentation_settings.cache_clear()
    yield
    presentation_settings.cache_clear()


@pytest.fixture(autouse=True)
def _admitted_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold `chart_limits.RELEASE` as the release presentation-mcp admitted, so
    `harness.model_facing_limits.limits()` reads its table in a test that runs
    no presentation-mcp lifespan. A lifespan a test runs replaces it while it
    runs; the hold is undone after every test."""
    admit(monkeypatch, LIMITS)


@pytest.fixture(autouse=True)
def _no_shared_secret_from_the_developer_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test with `STUDIO_API_TOKEN` unset."""
    monkeypatch.setenv("STUDIO_API_TOKEN", "")


@pytest.fixture(autouse=True)
def _no_jev_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No test reaches Jev. A blank `DFO_JEV_API_KEY` reads as unset
    (`common.next_moves.JevSettings`) and outranks a `.env` file's key."""
    monkeypatch.setenv("DFO_JEV_API_KEY", "")
    jev_settings.cache_clear()
    yield
    jev_settings.cache_clear()


@pytest.fixture(autouse=True)
def _digest_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test on the `digest` history arm unless it sets
    `STUDIO_HISTORY` itself (`harness.settings.HistorySettings`)."""
    monkeypatch.setenv("STUDIO_HISTORY", "digest")
    monkeypatch.delenv("STUDIO_HISTORY_FULL_SHARE", raising=False)


@pytest.fixture(autouse=True)
def _no_graph_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve no entity name through the graph unless a test says how.

    The translator resolves names that match no label in process
    (`translator.discovery.resolve_entity_refs`), which would otherwise reach
    whatever upstream the process holds. A test that wants outcomes patches
    `data_mcp.resolution.resolve_entities` itself.
    """

    async def resolve_nothing(
        scope: Mapping[str, Sequence[str]],
    ) -> dict[str, dict[str, resolution.ResolutionOutcome]]:
        return {
            role: {name: resolution.NotFound(near_matches=[]) for name in names}
            for role, names in scope.items()
        }

    monkeypatch.setattr(resolution, "resolve_entities", resolve_nothing)


@pytest.fixture(autouse=True)
def _no_graph_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Name no entity through the graph unless a test says how.

    A run asks the graph for the names of the entities of its short series
    that the approved source labels none for (`executor.run.default_label_refs`),
    which would otherwise reach whatever upstream the process holds. A test
    that wants names patches `executor.run.describe_nodes` itself.
    """

    async def describe_nothing(dcids: Sequence[str]) -> dict[str, Any]:
        del dcids
        return {}

    monkeypatch.setattr("executor.run.describe_nodes", describe_nothing)


@pytest.fixture(autouse=True)
def _no_graph_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read no node through the graph unless a test says how.

    The translator climbs a breakdown's named codes up their hierarchy through
    the node door in process (`translator.discovery.fetch_code_paths`), which
    would otherwise reach whatever upstream the process holds. Every dcid reads
    as not held; a test that wants nodes passes `describe_nodes` or patches
    `data_mcp.node_lookup.describe_nodes` itself.
    """

    async def hold_nothing(dcids: Sequence[str]) -> dict[str, node_lookup.NodeOutcome]:
        return {dcid: NotHeldEntry(ref=dcid, status="not_held") for dcid in dcids}

    monkeypatch.setattr(node_lookup, "describe_nodes", hold_nothing)


@pytest.fixture(autouse=True)
def _reset_mcp_auth_gate() -> Any:
    """Give every test a known starting state for `common.auth`'s policy.

    `common.auth` resolves its bearer-token policy once per process, first
    caller wins, and this suite (like every workspace member's) can run in
    the same process as every other test file. A test that resolves it
    (directly, or by building any FastMCP app that calls `apply_gate`) must
    not leave that resolution for a later test to see -- see this module's
    docstring for why the workspace-root conftest's own reset doesn't
    reliably cover this suite.
    """
    yield
    mcp_auth.reset()


@pytest.fixture(autouse=True)
def _no_owed_work_left() -> Iterator[None]:
    """Leave no owed work of a cut segment held after a test
    (`harness.turn.loop.pending_owed_work`). Each test runs on a loop of its
    own, so a task one test left behind could never finish under the next,
    and the shutdown wait (`harness.studio_stream.LiveOwners.wait`) would
    see it. A test run that never imported the loop has none."""
    yield
    turn_loop = sys.modules.get("harness.turn.loop")
    if turn_loop is None:
        return
    for task in turn_loop.pending_owed_work():
        # The test's loop may be closed by now; the task then never runs on.
        with contextlib.suppress(RuntimeError):
            task.cancel()
    turn_loop._OWED_WORK.clear()


@pytest.fixture(autouse=True)
def _reset_studio_surface(monkeypatch: pytest.MonkeyPatch) -> Any:
    """`harness.surface` holds one surface per process, so a surface a test
    sets, directly or through `create_app` or an eval's studio, must not reach a
    later test. The next `studio_surface()` resolves it again from settings.

    Every test also starts with `MODEL_NAME` and `PLANNER_MODEL_NAME` set to the
    code defaults, so a shell that sets either cannot change the surface a test
    that pins none gets. The root conftest's `_isolate_dotenv` chdirs every test
    into an empty `tmp_path`, so no `.env` file reaches `Settings`.
    Autouse fixtures run before the others, so `flash_studio`,
    `hydrogen_studio` and a test's own `setenv` still win.
    """
    monkeypatch.setenv("MODEL_NAME", Settings.model_fields["model_name"].default)
    monkeypatch.setenv(
        "PLANNER_MODEL_NAME", AgentSettings.model_fields["planner_model_name"].default
    )
    yield
    set_studio_surface(None)


@pytest.fixture
def flash_studio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the test as a Studio on `gemini-3.8-flash`: both model settings name
    it and the process surface is Flash's. The recorded orchestrator and planner
    requests pin Flash's bytes, which a change to the default model must leave
    alone."""
    monkeypatch.setenv("MODEL_NAME", "gemini-3.8-flash")
    monkeypatch.setenv("PLANNER_MODEL_NAME", "gemini-3.8-flash")
    set_studio_surface(FLASH_SURFACE)


@pytest.fixture
def hydrogen_studio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the test as a Studio on `gemini-4-hydrogen`, the default model, named
    explicitly so a shell that sets either model setting cannot move what the
    test measures."""
    monkeypatch.setenv("MODEL_NAME", "gemini-4-hydrogen")
    monkeypatch.setenv("PLANNER_MODEL_NAME", "gemini-4-hydrogen")
    set_studio_surface(HYDROGEN_SURFACE)


@pytest.fixture(autouse=True)
def _reset_conversation_identity() -> Any:
    """Leave no conversation, turn, or supplied caller or turn set after a test.

    A test function that is not a coroutine runs in the session's own context,
    so a `current_conversation_id.set(...)` it makes would name that
    conversation on every MCP call of the tests after it.
    """
    yield
    current_conversation_id.set(NO_CONVERSATION)
    current_conversation_key.set(None)
    current_turn_id.set(None)
    current_history.set(None)
    set_supplied_caller(None)
    set_supplied_turn(None)


@pytest.fixture
def decision() -> Callable[..., Decision]:
    """Return a factory for a valid `Decision` with overridable fields."""

    def _decision(**overrides: Any) -> Decision:
        fields: dict[str, Any] = {
            "slot": "measure",
            "description": "What to measure Kenya's dependence by.",
            "options": ["annual debt service", "total debt stock"],
            "chosen": "annual debt service",
            "resolved_by": ResolvedBy.PLANNER_DEFAULT,
            "rationale": "Debt service is the standard measure for near-term dependence.",
        }
        return Decision(**(fields | overrides))

    return _decision


@pytest.fixture
def pinning_decision(decision: Callable[..., Decision]) -> Callable[..., Decision]:
    """Return a factory for a `Decision`, resolved by the user by default, that fixes a pinned `source_spec_id`.

    A pin needs no decision; this one records the pin in `fixes`, the way
    a stored plan or `propose_plan`'s own measure decision states it.
    A `DecisionDraft` never names `source_spec_id`, so `decision_drafts.drafts`
    drops it.
    """

    def _pinning_decision(spec_id: SpecId, **overrides: Any) -> Decision:
        fields: dict[str, Any] = {
            "resolved_by": ResolvedBy.USER,
            "fixes": DecisionFixes(source_spec_id=spec_id),
        }
        return decision(**(fields | overrides))

    return _pinning_decision


@pytest.fixture
def requirement() -> Callable[..., DatasetRequirement]:
    """Return a factory for a valid `DatasetRequirement` citing the `measure` decision."""

    def _requirement(**overrides: Any) -> DatasetRequirement:
        fields: dict[str, Any] = {
            "id": "annual_debt_service",
            "decision_ids": ["measure"],
            "measure": "external debt service paid",
            "entities": [Entity(name="Kenya", role="debtor")],
            "period": Period(start=2015, end=2024),
            "unit": Unit(currency="USD", prices="current"),
        }
        return DatasetRequirement(**(fields | overrides))

    return _requirement


@pytest.fixture
def derived_requirement() -> Callable[..., AggregateRequirement]:
    """Return a factory for a valid `AggregateRequirement` reading `requirement`'s dataset."""

    def _derived_requirement(**overrides: Any) -> AggregateRequirement:
        fields: dict[str, Any] = {
            "id": "annual_totals",
            "decision_ids": ["measure"],
            "input_id": "annual_debt_service",
            "reduction": Reduction.SUM,
            "group_by": (GroupBy.PERIOD,),
        }
        return AggregateRequirement(**(fields | overrides))

    return _derived_requirement


@pytest.fixture
def requirements(
    requirement: Callable[..., DatasetRequirement],
    derived_requirement: Callable[..., AggregateRequirement],
) -> tuple[EvidenceRequirement, ...]:
    """Return a minimal, valid pair: a dataset requirement and one that reads it."""
    return (requirement(), derived_requirement())


KENYA = ResolvedEntity(role="destination", ref="country/KEN", label="Kenya")
GHANA = ResolvedEntity(role="destination", ref="country/GHA", label="Ghana")


@pytest.fixture
def stored_with_member_list() -> Callable[[SelectedSource], dict[str, Any]]:
    """Return a function dumping a source as the release that listed members stored it.

    That release's `SelectedSource` held `stat_vars`, `stat_var_truncated`
    and `pinned`, which the current one rejects, and no `served_count`.
    """

    def _stored(source: SelectedSource) -> dict[str, Any]:
        stored = source.model_dump(mode="json")
        del stored["served_count"]
        return stored | {
            "stat_vars": ["DebtServicePaid"],
            "stat_var_truncated": False,
            "pinned": None,
        }

    return _stored


@pytest.fixture
def source() -> Callable[..., SelectedSource]:
    """Return a factory for a discovered source resolving Kenya alone, 2010-2024, in USD.

    Kenya alone because the shared `requirement` names Kenya alone: the
    compiler reports a source resolving entities the requirement does not
    name (`source_wider_than_requirement`), so the default source has to be
    exactly as wide as the default requirement. `wide_source` is the one
    that resolves Ghana too.
    """

    def _source(**overrides: Any) -> SelectedSource:
        fields: dict[str, Any] = {
            "spec_id": SPEC_KENYA,
            "sentence": "external debt service paid by Kenya, 2010 to 2024",
            "confidence": "high",
            "has_data": True,
            "served_count": 1,
            "shape_member_count": 1,
            "shape_member_digest": member_digest(["DebtServicePaid"]),
            "entities": (KENYA,),
            "unit_ref": "usd",
            "unit_label": "US dollars",
            "coverage_window": Period(start=2010, end=2024),
            "identity": {"stat_var": "DebtServicePaid"},
        }
        return SelectedSource(**(fields | overrides))

    return _source


@pytest.fixture
def wide_source(source: Callable[..., SelectedSource]) -> Callable[..., SelectedSource]:
    """Return a factory for a source resolving Kenya and Ghana: wider than the default requirement."""

    def _wide_source(**overrides: Any) -> SelectedSource:
        fields: dict[str, Any] = {
            "sentence": "external debt service paid by Kenya and Ghana, 2010 to 2024",
            "entities": (KENYA, GHANA),
        }
        return source(**(fields | overrides))

    return _wide_source


@pytest.fixture
def running_lifespan() -> Callable[[FastAPI], Any]:
    """Return an async context manager driving `app`'s ASGI lifespan by hand.

    `httpx2.ASGITransport` never forwards lifespan events, but a mounted FastMCP
    app's session manager only starts inside its own lifespan, so an in-process
    MCP handshake needs the lifespan run explicitly.
    """

    @asynccontextmanager
    async def _running(app: FastAPI) -> AsyncIterator[None]:
        receive_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        startup_complete = asyncio.Event()
        shutdown_complete = asyncio.Event()

        async def receive() -> MutableMapping[str, Any]:
            return await receive_queue.get()

        async def send(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "lifespan.startup.complete":
                startup_complete.set()
            elif message["type"] == "lifespan.shutdown.complete":
                shutdown_complete.set()

        task = asyncio.create_task(app({"type": "lifespan", "state": {}}, receive, send))
        await receive_queue.put({"type": "lifespan.startup"})
        await asyncio.wait(
            {task, asyncio.ensure_future(startup_complete.wait())},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if task.done():
            task.result()  # surface a startup failure instead of hanging forever
        try:
            yield
        finally:
            await receive_queue.put({"type": "lifespan.shutdown"})
            await asyncio.wait(
                {task, asyncio.ensure_future(shutdown_complete.wait())},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not task.done():
                await task

    return _running


@pytest.fixture
def mounted_mcp_transport() -> Callable[..., StreamableHttpTransport]:
    """Return a factory for a fastmcp transport that talks MCP to a path mounted on `app`,
    such as the combined server at `/mcp/`.

    `token`, when given, is carried as the transport's own bearer auth, so the
    client reaches a mount `common.auth.apply_gate` has gated. `statuses`, when given, collects the
    HTTP status of every response: mcp's client raises a non-2xx answer as
    `MCPError(INTERNAL_ERROR)` without its status, so a test reads a 401 off
    this list.
    """

    def _transport(
        app: FastAPI,
        mounted_path: str,
        *,
        token: str | None = None,
        statuses: list[int] | None = None,
    ) -> StreamableHttpTransport:
        recorded = statuses if statuses is not None else []

        async def record(response: httpx2.Response) -> None:
            recorded.append(response.status_code)

        def factory(**kwargs: Any) -> httpx2.AsyncClient:
            return httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                base_url="http://testserver",
                event_hooks={"response": [record]},
                **kwargs,
            )

        return StreamableHttpTransport(
            url=f"http://testserver{mounted_path}",
            auth=token,
            httpx_client_factory=cast(McpHttpClientFactory, factory),
        )

    return _transport


TEST_DATABASE_URL_VAR = "HARNESS_TEST_DATABASE_URL"


def _test_database_url() -> str:
    url = os.environ.get(TEST_DATABASE_URL_VAR)
    if url:
        return url
    pytest.fail(f"{TEST_DATABASE_URL_VAR} is not set; run `just pg-up` and use its URL")


@pytest.fixture(scope="session")
def _pg_worker_database(testrun_uid: str, worker_id: str) -> Iterator[str]:
    """The URL of this worker's own database, created for the session and
    dropped at its end. xdist's `testrun_uid` is in the name as well as its
    `worker_id` (`gw0`, ... or `master`), so two runs against one server, from
    two checkouts sharing `just pg-up`'s container, never meet."""
    base = make_url(_test_database_url())
    name = f"w_{testrun_uid[:12]}_{worker_id}"

    async def admin(statement: str) -> None:
        engine = create_async_engine(base, isolation_level="AUTOCOMMIT")
        async with engine.connect() as conn:
            await conn.execute(text(statement))
        await engine.dispose()

    asyncio.run(admin(f"CREATE DATABASE {name}"))
    try:
        yield base.set(database=name).render_as_string(hide_password=False)
    finally:
        asyncio.run(admin(f"DROP DATABASE {name} WITH (FORCE)"))


@pytest.fixture
async def pg_empty_engine(_pg_worker_database: str) -> AsyncIterator[AsyncEngine]:
    """An engine on a fresh, empty Postgres schema of this worker's database,
    dropped after the test. Its pool of two connections without overflow
    matches the deployed session-store pool."""
    url = _pg_worker_database
    schema = f"t_{uuid.uuid4().hex[:12]}"
    admin = create_async_engine(url)
    async with admin.begin() as conn:
        await conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_async_engine(
        url,
        pool_size=2,
        max_overflow=0,
        connect_args={"server_settings": {"search_path": schema}},
    )
    try:
        yield engine
    finally:
        await engine.dispose()
        async with admin.begin() as conn:
            await conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        await admin.dispose()


@pytest.fixture
async def pg_engine(pg_empty_engine: AsyncEngine) -> AsyncEngine:
    """`pg_empty_engine` with the harness migrations applied."""
    await apply_pending(pg_empty_engine)
    return pg_empty_engine


@pytest.fixture(scope="session")
def _pg_template_database() -> Iterator[str]:
    """The name of a database holding the harness migrations, built once per
    session and dropped at its end, which every `pg_database_url` database is
    copied from. Copying a template takes tens of milliseconds where applying
    the migrations takes seconds."""
    base = make_url(_test_database_url())
    name = f"tmpl_{uuid.uuid4().hex[:12]}"

    async def build() -> None:
        admin = create_async_engine(base, isolation_level="AUTOCOMMIT")
        async with admin.connect() as conn:
            await conn.execute(text(f"CREATE DATABASE {name}"))
        await admin.dispose()
        engine = create_async_engine(base.set(database=name))
        try:
            await apply_pending(engine)
        finally:
            await engine.dispose()

    async def drop() -> None:
        admin = create_async_engine(base, isolation_level="AUTOCOMMIT")
        async with admin.connect() as conn:
            await conn.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
        await admin.dispose()

    asyncio.run(build())
    try:
        yield name
    finally:
        asyncio.run(drop())


@pytest.fixture
async def pg_database_url(_pg_template_database: str) -> AsyncIterator[str]:
    """The URL of a fresh Postgres database, dropped after the test, for a test
    that builds the app through `Settings(database_url=...)`. A whole database
    rather than a schema, because the app's own startup applies its migrations
    to the URL's default schema. It is a copy of a template that already has
    them, so that startup finds nothing left to apply."""
    base = make_url(_test_database_url())
    name = f"t_{uuid.uuid4().hex[:12]}"
    admin = create_async_engine(base, isolation_level="AUTOCOMMIT")
    async with admin.connect() as conn:
        await conn.execute(text(f"CREATE DATABASE {name} TEMPLATE {_pg_template_database}"))
    try:
        yield base.set(database=name).render_as_string(hide_password=False)
    finally:
        async with admin.connect() as conn:
            await conn.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
        await admin.dispose()
