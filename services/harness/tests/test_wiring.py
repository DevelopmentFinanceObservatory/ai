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
from harness.agents.models.settings import AgentSettings
from harness.pipeline.stated_scope import ApisStatedScopeReader, apis_stated_scope_reader
from harness.pipeline.surface.tool_surface import FixtureSurface
from harness.settings import Settings
from harness.wiring import build_planner, build_stated_scope_reader
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response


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
    monkeypatch.setenv("V2_GRAPH_ENABLED", "true")
    seen: dict[str, Any] = {}

    def _record(**kwargs: Any) -> ApisStatedScopeReader:
        seen.update(kwargs)
        return apis_stated_scope_reader(base_url=kwargs["base_url"])

    monkeypatch.setattr("harness.wiring.apis_stated_scope_reader", _record)

    reader = build_stated_scope_reader(Settings())
    await reader.aclose()

    assert seen["first_party"] is seen["v2_enabled"] is True
    assert seen["first_party_principal"] == "publish-secret"


@pytest.mark.parametrize(
    ("first_party", "v2_enabled", "path"),
    [
        (False, False, "/api/search/stated-scope"),
        (True, False, "/api/search/stated-scope-read"),
        (True, True, "/internal/search/stated-scope"),
    ],
    ids=["v1", "rollback", "internal"],
)
async def test_the_reader_posts_the_route_it_is_built_for(
    first_party: bool, v2_enabled: bool, path: str
) -> None:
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
    async with client:
        readings = await ApisStatedScopeReader(
            client, first_party=first_party, v2_enabled=v2_enabled
        )(["total ODA"])

    (request,) = requests
    assert request.url.path == path
    assert request.method == "POST"
    assert request.headers.get(PRINCIPAL_HEADER) == ("publish-secret" if first_party else None)
    assert [reading.total for reading in readings] == [True]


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
    async with client:
        reader = ApisStatedScopeReader(client, first_party=True, v2_enabled=True)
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
