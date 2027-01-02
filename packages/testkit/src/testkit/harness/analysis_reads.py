"""Keeps analysis-mcp's reads of dfo-apis off the network in a test."""

from __future__ import annotations

from collections.abc import Mapping

import httpx2
import pytest
from analysis_mcp.runner import derived
from analysis_mcp.runner.derived import RunnerClient, runner_holder

from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

_APIS = "http://runner.test"


async def _no_token() -> Mapping[str, str]:
    return {}


def _held_nowhere(request: httpx2.Request) -> httpx2.Response:
    if request.method == "GET":
        return problem_response("dataset_unknown")
    return problem_response("service_unavailable")


def hold_no_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server's lifespan closes its client on shutdown, and the next call builds another the same
    way, so this patches every client analysis-mcp builds.
    """

    def client() -> RunnerClient:
        return RunnerClient(
            base_url=_APIS,
            timeout_s=5.0,
            read_timeout_s=5.0,
            caller_principal=None,
            auth=_no_token,
            transport=StubTransport(_held_nowhere, apis=_APIS),
        )

    monkeypatch.setattr(derived, "_default_client", client)
    runner_holder.set(None)
