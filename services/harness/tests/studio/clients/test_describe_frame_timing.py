"""What `describe_frame` answers when dfo-apis cannot state a frame's timing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream.client import UpstreamClient
from harness.settings import Settings
from harness.studio.clients.executor import McpExecutor
from harness.studio.clients.resolver import DESCRIBE_PENDING_MESSAGE, DESCRIBE_REFUSED_MESSAGE
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response

from .test_executor import (
    _children_answer_as_the_stand_in,  # noqa: F401 -- autouse fixture
    _ScriptedMcpClient,
    _Sleeps,
    _tool_result,
)
from .test_executor import (
    scripted_presentation_client as scripted_presentation_client,  # noqa: PLC0414
)

pytestmark = pytest.mark.usefixtures("native_readers")

_FRAME = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "2" * 32}


def _unavailable() -> httpx2.Response:
    return problem_response("service_unavailable", retry_after=0)


def _no_timing() -> httpx2.Response:
    return off_contract(
        httpx2.Response(
            200, json={"dataset": _FRAME["spec_id"], "version": _FRAME["content_version"]}
        ),
        reason="a reference asked for its timing that states none",
    )


@pytest.mark.parametrize(
    ("answer", "code", "retry_mode", "message"),
    [
        pytest.param(
            _unavailable,
            "transient_unavailable",
            "retry_after_delay",
            DESCRIBE_PENDING_MESSAGE,
            id="unavailable",
        ),
        pytest.param(
            _no_timing,
            "rolling_replay_refused",
            "do_not_retry",
            DESCRIBE_REFUSED_MESSAGE,
            id="no-timing",
        ),
    ],
)
async def test_a_frame_whose_timing_goes_unread_is_not_described(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
    answer: Callable[[], httpx2.Response],
    code: str,
    retry_mode: str,
    message: str,
) -> None:
    """Whether the frame follows the latest data is not known, so its description is
    refused, to be asked for again only where a later read may pass. The refusal speaks of
    the description, since no card was asked for."""
    # `describe_frame` answers each time; the executor repeats a refusal that may pass.
    scripted_presentation_client([_tool_result({"columns": []}) for _ in range(5)])
    settings = DataMcpSettings()

    async with UpstreamClient(
        settings=settings,
        transport=StubTransport(lambda _: answer(), apis=settings.dfo_apis_url),
        sleep=_Sleeps(),
    ) as data:
        monkeypatch.setattr("harness.cards.rolling.cards.data_client", lambda: data)
        executor = McpExecutor(settings=Settings(), sleep=_Sleeps())
        result = await executor(tool="describe_frame", args={"frame_ref": _FRAME})

    assert result["outcome"] == "refusal"
    refusal = result["refusal"]
    assert (refusal["code"], refusal["retry_mode"], refusal["message"]) == (
        code,
        retry_mode,
        message,
    )
