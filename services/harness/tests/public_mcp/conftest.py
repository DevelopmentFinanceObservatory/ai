"""Fixtures the public MCP tests share: dfo-apis answering from a map, a
materialisation store of a test's own, the app's logging set up, and the secret a
public chart keys its write token with."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx2
import pytest
from common.materialisation.stores.holder import get_store as get_frame_store
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.logging import configure_logging
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from testkit.stub_transport import StubTransport

# The `DFO_CALLER_PRINCIPAL` the public chart's content-keyed creates derive their
# write token from (`presentation_mcp.assembler.content_key`).
CHART_PRINCIPAL = "test-chart-principal"


@pytest.fixture(autouse=True)
def _chart_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set `DFO_CALLER_PRINCIPAL`, without which a public chart's create, which
    `presentation_mcp.server.PUBLIC_SHAPES` keys on its content, refuses to run."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", CHART_PRINCIPAL)


@pytest.fixture
def apis() -> Any:
    """dfo-apis answering each path with the JSON `answers` holds for it, and 404
    otherwise, through a real `UpstreamClient`."""

    def install(answers: Mapping[str, Any]) -> list[str]:
        requested: list[str] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            requested.append(request.url.path)
            if request.url.path in answers:
                return httpx2.Response(200, json=answers[request.url.path])
            return httpx2.Response(404, json={"code": "snapshot_not_found"})

        client_holder.set_client(
            UpstreamClient(
                settings=DataMcpSettings(),
                transport=StubTransport(handler, apis=DataMcpSettings().dfo_apis_url),
            )
        )
        return requested

    yield install
    client_holder.set_client(None)


@pytest.fixture
async def records() -> Any:
    """A materialisation store of its own, holding no mint record until a test puts one."""
    store = InMemoryMaterialisationStore()
    previous = get_frame_store()
    set_store(store)
    yield store
    set_store(previous)


@pytest.fixture
def logging_configured() -> None:
    """Run `create_app`'s `configure_logging` before the test body. It replaces
    the root logger's handlers the first time it runs in a process; run during
    setup, it leaves the handler `caplog` adds for the test body in place."""
    configure_logging()
