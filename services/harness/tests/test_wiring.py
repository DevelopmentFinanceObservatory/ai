"""Tests for `harness.wiring`: which implementation stands behind the planner.

`build_planner` is a thin assembly function; its own behaviour worth pinning
is what it does with `surface` -- pass it straight to `PlannerAdapter` so the
planner's translator compiles against the one set of schemas
`harness.server.create_app` already built for the `execute` node, rather
than fetching its own copy through a surface of its own.
"""

from __future__ import annotations

from typing import Any

import httpx2
import pytest
from common.apis.client import PRINCIPAL_HEADER, LiveApisClient
from common.apis.errors import LiveApisError
from common.service.settings import Readers, readers
from harness.agents.models.settings import AgentSettings
from harness.pipeline.stated_scope import ApisStatedScopeReader, apis_stated_scope_reader
from harness.pipeline.surface.tool_surface import FixtureSurface
from harness.settings import Settings
from harness.wiring import build_planner, build_stated_scope_reader, probe_readers
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

from .support.startup import (
    COMPONENT_CHECK,
    GRANT_CHECK,
    GRAPH_CHECK,
    STATED_SCOPE,
    startup_handler,
)


def test_threads_the_given_surface_into_the_planner_adapter(monkeypatch: Any) -> None:
    """The stub stands in for `PlannerAdapter`, so no planner is built."""
    captured: dict[str, Any] = {}

    class _RecordingAdapter:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("harness.wiring.PlannerAdapter", _RecordingAdapter)
    surface = FixtureSurface(schemas=[])

    build_planner(settings=Settings(), agent_settings=AgentSettings(), surface=surface)

    assert captured["surface"] is surface


async def test_the_stated_scope_reader_needs_no_presentation_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`PRESENTATION_PUBLIC_URL` is presentation-mcp's, and a process that builds only
    the planner (the planner eval) does not set it."""
    monkeypatch.delenv("PRESENTATION_PUBLIC_URL", raising=False)
    monkeypatch.setenv("DFO_APIS_URL", "http://apis.example.test:9123")
    built: list[str] = []

    def _record(*, base_url: str, **_: object) -> ApisStatedScopeReader:
        built.append(base_url)
        return apis_stated_scope_reader(base_url=base_url)

    monkeypatch.setattr("harness.wiring.apis_stated_scope_reader", _record)

    reader = build_stated_scope_reader(Settings())

    assert reader is not None
    await reader.aclose()
    assert built == ["http://apis.example.test:9123"]


async def test_closing_the_stated_scope_reader_closes_its_client() -> None:
    """The reader holds the connection pool the app closes at shutdown."""
    closed: list[bool] = []

    class _Client:
        async def aclose(self) -> None:
            closed.append(True)

    await ApisStatedScopeReader(_Client()).aclose()  # ty: ignore[invalid-argument-type] -- a stub client

    assert closed == [True]


async def test_the_stated_scope_reader_reads_the_first_party_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATASETS_FIRST_PARTY_PRINCIPAL", "publish-secret")
    seen: dict[str, Any] = {}

    def _record(**kwargs: Any) -> ApisStatedScopeReader:
        seen.update(kwargs)
        return apis_stated_scope_reader(base_url=kwargs["base_url"])

    monkeypatch.setattr("harness.wiring.apis_stated_scope_reader", _record)

    reader = build_stated_scope_reader(Settings())
    await reader.aclose()

    assert seen["first_party"] is True
    assert seen["first_party_principal"] == "publish-secret"


@pytest.mark.parametrize("first_party", [True, False])
async def test_the_native_reader_uses_the_protected_route(first_party: bool) -> None:
    await assert_scope_route(first_party, True, "/internal/search/stated-scope")


async def assert_scope_route(first_party: bool, native: bool, path: str) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                "readings": [
                    {
                        "entries": [],
                        "total": True,
                        "sums_providers": False,
                        "mentions": [],
                        "named_years": [],
                        "projection": False,
                    }
                ]
            },
        )

    client = LiveApisClient(
        base_url="http://apis.test",
        datasets_principal="publish-secret",
        transport=StubTransport(handler, apis="http://apis.test"),
    )
    readers.set(Readers(native=native))
    async with client:
        scope = await ApisStatedScopeReader(client, first_party=first_party)(["total ODA"])

    (request,) = requests
    assert request.url.path == path
    assert request.method == "POST"
    assert request.headers.get(PRINCIPAL_HEADER) == (
        "publish-secret" if native or first_party else None
    )
    assert [reading.total for reading in scope] == [True]


async def test_a_first_party_403_and_a_404_reach_the_planner_as_apis_errors() -> None:
    """The internal reader propagates refusals without probing public Search."""
    route = "/internal/search/stated-scope"
    answers = iter([problem_response("forbidden"), problem_response("not_found")])

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == route
        return next(answers)

    client = LiveApisClient(
        base_url="http://apis.test",
        datasets_principal="publish-secret",
        transport=StubTransport(handler, apis="http://apis.test"),
        max_attempts=1,
    )
    readers.set(Readers(native=True))
    async with client:
        reader = ApisStatedScopeReader(client, first_party=True)
        with pytest.raises(LiveApisError) as forbidden:
            await reader(["x"])
        with pytest.raises(LiveApisError) as missing:
            await reader(["x"])

    assert (forbidden.value.status, forbidden.value.code) == (403, "forbidden")
    assert (missing.value.status, missing.value.code) == (404, "not_found")


def test_the_first_party_read_refuses_to_start_without_the_principal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATASETS_FIRST_PARTY_PRINCIPAL", raising=False)

    with pytest.raises(RuntimeError, match="DATASETS_FIRST_PARTY_PRINCIPAL"):
        build_stated_scope_reader(Settings())


@pytest.mark.parametrize(
    ("missing", "code", "reads"),
    [
        (None, None, [STATED_SCOPE, GRANT_CHECK, GRAPH_CHECK, COMPONENT_CHECK]),
        (STATED_SCOPE, "not_found", [STATED_SCOPE]),
        ("publish_grant", "forbidden", [STATED_SCOPE]),
        (GRANT_CHECK, "not_found", [STATED_SCOPE, GRANT_CHECK]),
        ("refresh_grant", "forbidden", [STATED_SCOPE, GRANT_CHECK]),
        (GRAPH_CHECK, "not_found", [STATED_SCOPE, GRANT_CHECK, GRAPH_CHECK]),
        (COMPONENT_CHECK, "not_found", [STATED_SCOPE, GRANT_CHECK, GRAPH_CHECK, COMPONENT_CHECK]),
    ],
)
async def test_native_startup_requires_both_grants_and_every_route_group_and_reads_no_route_list(
    missing: str | None, code: str | None, reads: list[str]
) -> None:
    seen: list[str] = []
    handler = startup_handler(
        seen, publish="publish-secret", refresh="refresh-secret", missing=missing
    )
    readers.set(Readers(native=True))
    async with LiveApisClient(
        base_url="http://apis.test",
        datasets_principal="publish-secret",
        live_refresh_principal="refresh-secret",
        transport=StubTransport(handler, apis="http://apis.test"),
    ) as client:
        if code is None:
            await probe_readers(client)
        else:
            with pytest.raises(LiveApisError) as refused:
                await probe_readers(client)
            assert refused.value.code == code
    assert seen == reads
