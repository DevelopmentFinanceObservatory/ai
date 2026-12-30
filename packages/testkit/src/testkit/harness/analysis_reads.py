"""dfo-apis as analysis-mcp's own reads see it in a test that installs no client.

analysis-mcp reads a bare dataset id (route 6) and the names of the graph nodes a digest
prints through one client of its own (`analysis_mcp.runner.derived.runner_holder`).
`hold_no_dataset` makes every such client one of a dfo-apis that holds no dataset and names
no node, so no test reaches a network. A test of either read installs its own client.
"""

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
    """Make every client analysis-mcp builds for its own reads one of a dfo-apis that holds
    nothing. A server's lifespan closes its client on shutdown, and the next call builds
    another the same way."""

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
