"""Fixtures shared across the harness suites.

The Postgres fixtures use `HARNESS_TEST_DATABASE_URL`, since `Settings` reads `DATABASE_URL` and
would route every test's app to Postgres. Without it a test using them fails, so no run passes by
skipping them.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any, cast

import httpx2
import pytest
from common.apis.client import LiveApisClient
from fastapi import FastAPI
from fastmcp.client.transports import StreamableHttpTransport
from harness import wiring
from harness.db.migrate import apply_pending
from harness.plan.model.decisions import Decision, DecisionFixes, ResolvedBy
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    Unit,
)
from harness.plan.search.families import member_digest
from harness.plan.terms.records import GroupBy, Period, Reduction, SpecId
from harness.plan.terms.workflow import ResolvedEntity, SelectedSource
from harness.studio.translate.recording import _Records, current_segment
from mcp.shared._httpx_utils import McpHttpClientFactory
from sqlalchemy.ext.asyncio import create_async_engine
from testkit.asgi import run_lifespan
from testkit.env import no_jev_key  # noqa: F401 -- a fixture, found by name
from testkit.harness.fixtures import helium_studio, pg_engine  # noqa: F401 -- fixtures, found by name
from testkit.harness.guards import *  # noqa: F403 -- the autouse guards, found by name
from testkit.postgres import create_database, database_url, drop_database, server_url
from testkit.stub_transport import StubTransport

from .support.startup import startup_handler

SPEC_KENYA = "spec_" + "a" * 32


@pytest.fixture(autouse=True)
def _startup_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    def client(**kwargs: Any) -> LiveApisClient:
        handler = startup_handler(
            [], publish=kwargs["datasets_principal"], refresh=kwargs["live_refresh_principal"]
        )
        return LiveApisClient(**kwargs, transport=StubTransport(handler, apis=kwargs["base_url"]))

    monkeypatch.setattr(wiring, "LiveApisClient", client)


@pytest.fixture(autouse=True)
def _publish_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    """`create_app` refuses to start without the variable. A test of the unset case deletes it."""
    monkeypatch.setenv("DATASETS_FIRST_PARTY_PRINCIPAL", "test-publish-principal")


@pytest.fixture
def in_a_segment(monkeypatch: pytest.MonkeyPatch) -> Iterator[object]:
    """Open a segment for recorder calls made with no work around them. After `release` a later call
    under the fixture's token is dropped.
    """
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


@pytest.fixture
def decision() -> Callable[..., Decision]:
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
    """A factory for a `Decision` whose `fixes` records a pinned `source_spec_id`, as a stored plan
    states it. A `DecisionDraft` never names it, so `decision_drafts.drafts` drops it.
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
    return (requirement(), derived_requirement())


KENYA = ResolvedEntity(role="destination", ref="country/KEN", label="Kenya")
GHANA = ResolvedEntity(role="destination", ref="country/GHA", label="Ghana")


@pytest.fixture
def stored_with_member_list() -> Callable[[SelectedSource], dict[str, Any]]:
    """A function dumping a source in the shape of the release that listed members."""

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
    """A factory for a source resolving Kenya alone, 2010-2024, in USD.

    It is exactly as wide as the shared `requirement`, since the compiler reports a wider one
    (`source_wider_than_requirement`).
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
        spec_id = overrides.get("spec_id", SPEC_KENYA)
        if spec_id != SPEC_KENYA:
            # A dataset id is its definition's: another id is another series.
            fields["identity"] = {**fields["identity"], "provenance": spec_id}
        return SelectedSource(**(fields | overrides))

    return _source


@pytest.fixture
def wide_source(source: Callable[..., SelectedSource]) -> Callable[..., SelectedSource]:
    def _wide_source(**overrides: Any) -> SelectedSource:
        fields: dict[str, Any] = {
            "sentence": "external debt service paid by Kenya and Ghana, 2010 to 2024",
            "entities": (KENYA, GHANA),
        }
        return source(**(fields | overrides))

    return _wide_source


@pytest.fixture
def running_lifespan() -> Callable[[FastAPI], Any]:
    """`httpx2.ASGITransport` never forwards lifespan events, but a mounted FastMCP app's session
    manager starts only inside its lifespan, so an MCP handshake has to run it.
    """
    return run_lifespan


@pytest.fixture
def mounted_mcp_transport() -> Callable[..., StreamableHttpTransport]:
    """A factory for a fastmcp transport to a path mounted on `app`, with `token` as its bearer
    auth.

    `statuses` collects every HTTP status, since mcp's client raises a non-2xx answer as `MCPError`
    without it.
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


@pytest.fixture(scope="session")
def _pg_template_database() -> Iterator[str]:
    """Each `pg_database_url` database is a copy of this one, which takes milliseconds where the
    migrations take seconds.
    """
    base = server_url()
    name = f"tmpl_{uuid.uuid4().hex[:12]}"

    async def build() -> None:
        await create_database(base, name)
        engine = create_async_engine(base.set(database=name))
        try:
            await apply_pending(engine)
        finally:
            await engine.dispose()

    asyncio.run(build())
    try:
        yield name
    finally:
        asyncio.run(drop_database(base, name))


@pytest.fixture
async def pg_database_url(_pg_template_database: str) -> AsyncIterator[str]:
    """A whole database and not a schema, because the app's startup applies its migrations to the
    URL's default schema.
    """
    base = server_url()
    name = f"t_{uuid.uuid4().hex[:12]}"
    await create_database(base, name, template=_pg_template_database)
    try:
        yield database_url(base, name)
    finally:
        await drop_database(base, name)
