"""The reads analysis-mcp's own client makes at dfo-apis: how each names its caller, and how
a call that gets no answer refuses."""

from __future__ import annotations

from collections.abc import Callable

import httpx2
import pytest
from analysis_mcp.runner import verbs
from analysis_mcp.runner.derived import (
    DerivedUnread,
    RunnerClient,
    read_graph_nodes,
    runner_holder,
)
from common.apis.auth import ApisAuthError, AuthProvider
from common.apis.parsers import DEFAULT_RETRY_AFTER_S
from common.service.caller import supplied_caller
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response

pytestmark = pytest.mark.usefixtures("native_readers")

_SPEC = "spec_" + "1" * 32


async def _no_token() -> dict[str, str]:
    return {}


def _install_answering(
    handle: Callable[[httpx2.Request], httpx2.Response],
    *,
    auth: AuthProvider = _no_token,
    caller_principal: str | None = None,
) -> None:
    """Install a client of the dfo-apis `handle` answers."""
    runner_holder.set(
        RunnerClient(
            base_url="http://runner.test",
            timeout_s=5.0,
            read_timeout_s=5.0,
            caller_principal=caller_principal,
            auth=auth,
            live_refresh_principal="live-refresh-principal",
            transport=StubTransport(handle, apis="http://runner.test"),
        )
    )


@pytest.mark.parametrize(
    ("answer", "retryable"),
    [
        (httpx2.Response(503), True),
        (httpx2.Response(429), True),
        (httpx2.Response(403), False),
    ],
    ids=["503", "429", "403"],
)
async def test_a_graph_names_read_answered_with_no_problem_is_read_by_its_status(
    answer: httpx2.Response, retryable: bool
) -> None:
    _install_answering(lambda _request: off_contract(answer, reason="a proxy's answer"))

    with pytest.raises(DerivedUnread) as raised:
        await read_graph_nodes(["country/KEN"])

    assert (raised.value.code, raised.value.retryable) == ("upstream_error", retryable)


async def _unmintable() -> dict[str, str]:
    raise ApisAuthError("metadata server answered 500")


@pytest.mark.parametrize(
    ("failure", "auth"),
    [
        (httpx2.ConnectError("refused"), _no_token),
        (httpx2.ReadTimeout("no answer"), _no_token),
        (AssertionError("a call with no credential is not sent"), _unmintable),
    ],
    ids=["unreachable", "timed-out", "no-credential"],
)
async def test_a_dfo_apis_that_gives_no_answer_refuses_with_a_wait(
    failure: Exception, auth: AuthProvider
) -> None:
    def unanswered(_request: httpx2.Request) -> httpx2.Response:
        raise failure

    _install_answering(unanswered, auth=auth)

    result = await verbs.aggregate(frame_ref={"spec_id": _SPEC}, aggregation="sum")

    refusal = result.structured_content
    assert refusal is not None
    assert (refusal["code"], refusal["retry_mode"]) == ("upstream_error", "retry_after_delay")
    assert refusal["retry_after_s"] == DEFAULT_RETRY_AFTER_S
    assert refusal["fix"]["kind"] == "service_failure"


_CONVERSATION = "conversation:" + "b" * 32


@pytest.mark.parametrize(
    ("principal", "named"),
    [
        ("secret", {"x-dfo-caller-principal": "secret", "x-dfo-caller": _CONVERSATION}),
        # Without the principal dfo-apis has no reason to believe the name.
        (None, {}),
    ],
)
async def test_a_dataset_read_names_the_caller_beside_the_principal(
    principal: str | None, named: dict[str, str]
) -> None:
    reads: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        reads.append(request)
        return problem_response("dataset_unknown")

    _install_answering(handle, caller_principal=principal)
    with supplied_caller(_CONVERSATION):
        await verbs.aggregate(frame_ref={"spec_id": _SPEC}, aggregation="sum")

    (read,) = reads
    assert {name: value for name, value in read.headers.items() if "caller" in name} == named
