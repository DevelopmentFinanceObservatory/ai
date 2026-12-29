"""`explain_dfo` when the guide packaged with data-mcp cannot be read."""

from __future__ import annotations

import pytest
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.skills import tool as skills_tool
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from harness.tools.reference import DFO_FAQ_NOT_READ
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

from .test_orchestrator_tools import _stated, _tools

pytestmark = pytest.mark.usefixtures("native_readers")


async def test_an_unread_guide_is_said_plainly_and_may_be_asked_for_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unread(_package: str) -> None:
        raise OSError("the guide's file is unreadable")

    monkeypatch.setattr(skills_tool, "files", unread)
    settings = DataMcpSettings()
    transport = StubTransport(
        lambda _: problem_response("service_unavailable", retry_after=0),
        apis=settings.dfo_apis_url,
    )
    tools, _ = _tools()

    async def no_wait(_: float) -> None:
        return None

    async with UpstreamClient(settings=settings, transport=transport, sleep=no_wait) as client:
        client_holder.set_client(client)
        try:
            answered = await tools["explain_dfo"]()
        finally:
            client_holder.set_client(None)

    assert answered["error"] == DFO_FAQ_NOT_READ
    assert _stated(answered) == ("transient_unavailable", "retry_after_delay")
