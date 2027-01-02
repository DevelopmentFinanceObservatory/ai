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

# The public chart's content-keyed creates derive their write token from this.
CHART_PRINCIPAL = "test-chart-principal"


@pytest.fixture(autouse=True)
def _chart_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A public chart's create refuses to run without this variable."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", CHART_PRINCIPAL)


@pytest.fixture
def apis() -> Any:
    def install(answers: Mapping[str, Any]) -> list[str]:
        requested: list[str] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            requested.append(request.url.path)
            if request.url.path in answers:
                return httpx2.Response(200, json=answers[request.url.path])
            return httpx2.Response(404, json={"code": "not_found"})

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
    store = InMemoryMaterialisationStore()
    previous = get_frame_store()
    set_store(store)
    yield store
    set_store(previous)


@pytest.fixture
def logging_configured() -> None:
    """Run during setup, `configure_logging` leaves the handler `caplog` adds for the test body."""
    configure_logging()
