import asyncio
import contextlib
import json
import logging
import re
import socket
import struct
from collections.abc import AsyncIterator, Iterator, Mapping

import httpx2
import pytest
from common.service.call_limit import CallDeadline
from common.service.caller import (
    CALLER_HEADER,
    CALLER_PRINCIPAL_HEADER,
    MCP_CLIENT_HEADER,
    SURFACE_HEADER,
    USER_AGENT_HEADER,
)
from common.service.logging import JSON_FIELDS
from data_mcp.upstream.client import DEFAULT_ACCEPT_HEADER, UpstreamClient
from data_mcp.upstream.errors import (
    UpstreamError,
    UpstreamTransportError,
)
from fastmcp.server.http import set_http_request
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.requests import Request
from testkit.clock import FakeClock
from testkit.stub_transport import off_contract
from testkit.v2_contract import dataset, problem_response

from ..support.upstream_client import (
    _client,
    _counting_handler,
    _recording_sleep,
    _settings,
)

_SPEC = "spec_" + "1" * 32
_DATASET = f"/v2/datasets/{_SPEC}"
_DATASET_ROUTE = "/v2/datasets/{id}"


async def test_per_call_timeout_override_reaches_the_request() -> None:
    requests, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))

    async with _client(handler) as client:
        await client.request("GET", _DATASET, route=_DATASET_ROUTE, timeout=42.5)

    # Assert all four deadlines, not just `read`. `httpx2` expands a bare
    # float into every deadline at once, so an override that only pinned
    # `read` would silently raise `connect` to match and leave an
    # unreachable apis hanging for a full read timeout per attempt.
    # `read` is `min(attempt_timeout, remaining)` against the call's
    # wall-clock deadline, and 42.5 exceeds the default retry budget, so
    # `remaining` is chosen: 42.5 less the real time elapsed since the
    # deadline was set, which a loaded machine can stretch past any relative
    # tolerance, and which stays far under a second.
    timeout = requests[0].extensions["timeout"]
    assert timeout["connect"] == 1.0
    assert 41.5 < timeout["read"] <= 42.5
    assert timeout["write"] == 1.0
    assert timeout["pool"] == 1.0


async def test_default_timeout_uses_the_configured_read_deadline() -> None:
    """Omitting `timeout` leaves `upstream_read_timeout_s` in force."""
    requests, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))
    settings = _settings(upstream_connect_timeout_s=2.0, upstream_read_timeout_s=7.0)

    async with _client(handler, settings=settings) as client:
        await client.request("GET", _DATASET, route=_DATASET_ROUTE)

    assert requests[0].extensions["timeout"] == {
        "connect": 2.0,
        "read": 7.0,
        "write": 2.0,
        "pool": 2.0,
    }


async def test_transport_error_every_attempt_raises_after_max_attempts() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("boom", request=request)

    delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3)

    async with _client(handler, settings=settings, sleep=sleep) as client:
        with pytest.raises(UpstreamTransportError) as exc_info:
            await client.request("GET", _DATASET, route=_DATASET)

    assert exc_info.value.status is None
    assert exc_info.value.code is None
    assert len(delays) == settings.upstream_max_attempts - 1


@pytest.mark.parametrize(
    ("status", "attempts"), [(408, 2), (429, 2), (500, 2), (501, 2), (425, 1), (403, 1)]
)
async def test_an_answer_with_no_problem_body_is_read_by_its_status(
    status: int, attempts: int
) -> None:
    """A proxy's 408 or 429, and any 5xx, is repeated after the wait its `Retry-After`
    states; any other 4xx stops."""
    proxy = httpx2.Response(status, content=b"slow down", headers={"Retry-After": "1"})
    calls, handler = _counting_handler(off_contract(proxy, reason="a proxy's reply, not dfo-apis'"))
    delays, sleep = _recording_sleep()

    async with _client(
        handler,
        settings=_settings(upstream_max_attempts=2, upstream_backoff_base_s=1.0),
        sleep=sleep,
    ) as client:
        with pytest.raises(UpstreamError) as exc_info:
            await client.request("POST", "/v2/datasets", route="/v2/datasets")

    error = exc_info.value
    assert len(calls) == attempts
    assert list(delays) == [1.0] * (attempts - 1)
    assert (error.status, error.retryable, error.retry_after_s) == (status, attempts == 2, 1.0)


async def test_an_attempt_that_outlives_the_budget_stops_the_loop() -> None:
    """A single attempt run past the call's wall-clock budget is cut off rather than left to retry to exhaustion.

    The handler awaits for real, since a synchronous one returns instantly
    regardless of how long `upstream_read_timeout_s` or
    `upstream_retry_budget_s` are configured and could never reproduce an
    attempt actually overrunning the budget.
    """
    calls = 0

    async def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.2)
        return httpx2.Response(200, json=dataset(_SPEC))

    _delays, sleep = _recording_sleep()
    settings = _settings(
        upstream_max_attempts=5,
        upstream_backoff_base_s=0.0,
        upstream_read_timeout_s=0.05,
        upstream_retry_budget_s=0.05,
    )

    async with _client(handler, settings=settings, sleep=sleep) as client:
        with pytest.raises(UpstreamTransportError) as exc_info:
            await client.request("GET", _DATASET, route=_DATASET)

    assert calls == 1
    assert exc_info.value.attempts == 1


async def test_mint_route_passes_retry_false_and_is_attempted_once() -> None:
    calls, handler = _counting_handler(problem_response("service_unavailable"))

    async with _client(handler) as client:
        with pytest.raises(UpstreamError):
            await client.request(
                "POST",
                "/v2/datasets",
                route="/v2/datasets",
                json={"kind": "csv"},
                retry=False,
                timeout=125.0,
            )

    assert len(calls) == 1
    # `pytest.approx`, not exact, for the same reason as
    # `test_per_call_timeout_override_reaches_the_request`. 125.0 exceeds
    # the default retry budget, so the read timeout actually sent is
    # `remaining`, trimmed by whatever real time already elapsed.
    assert calls[0].extensions["timeout"]["read"] == pytest.approx(125.0)


async def test_backoff_delays_use_full_jitter_up_to_the_exponential_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pin jitter to its upper bound so the recorded delays are deterministic.
    monkeypatch.setattr("common.http.random.uniform", lambda _low, high: high)
    calls, handler = _counting_handler(problem_response("service_unavailable"))
    delays, sleep = _recording_sleep()
    settings = _settings(
        upstream_max_attempts=3, upstream_backoff_base_s=1.0, upstream_retry_budget_s=100.0
    )

    async with _client(handler, settings=settings, sleep=sleep) as client:
        with pytest.raises(UpstreamError):
            await client.request("GET", _DATASET, route=_DATASET)

    assert len(calls) == 3
    assert delays == [1.0, 2.0]


@pytest.mark.parametrize(
    ("stated", "left_s", "sleeps"),
    [
        pytest.param(1, None, [1.0, 1.0], id="within-the-backoff"),
        pytest.param(2, None, [], id="past-the-backoff"),
        pytest.param(1, 0.5, [], id="past-the-deadline"),
    ],
)
async def test_a_v2_problem_is_repeated_no_sooner_than_the_wait_it_states(
    monkeypatch: pytest.MonkeyPatch, stated: int, left_s: float | None, sleeps: list[float]
) -> None:
    monkeypatch.setattr("common.http.random.uniform", lambda low, _high: low)
    calls, handler = _counting_handler(problem_response("service_unavailable", retry_after=stated))
    delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3, upstream_backoff_base_s=1.0)
    deadline = None if left_s is None else CallDeadline.after(left_s)

    async with _client(handler, settings=settings, sleep=sleep) as client:
        with pytest.raises(UpstreamError) as raised:
            await client.request("GET", _DATASET, route=_DATASET_ROUTE, deadline=deadline)

    assert raised.value.retry_after_s == stated
    assert delays == sleeps
    assert len(calls) == len(sleeps) + 1


async def test_auth_callable_adds_header_default_adds_none() -> None:
    requests, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))

    async with _client(handler) as client:
        await client.request("GET", _DATASET, route=_DATASET)

    assert "authorization" not in requests[0].headers

    requests, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))

    async def auth() -> Mapping[str, str]:
        return {"Authorization": "Bearer test-token"}

    async with _client(handler, auth=auth) as client:
        await client.request("GET", _DATASET, route=_DATASET)

    assert requests[0].headers["authorization"] == "Bearer test-token"


async def test_default_accept_header_requests_the_buffered_body() -> None:
    """The parsed door serves SSE or a buffered body from one route, chosen by `Accept`."""
    requests, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))

    async with _client(handler) as client:
        await client.request("GET", _DATASET, route=_DATASET)

    assert requests[0].headers["accept"] == DEFAULT_ACCEPT_HEADER == "application/json"
    # dfo-apis logs a client of this form alone, and the usage counts match the name.
    assert re.fullmatch(r"dfo-data-mcp/[^\s()]+", requests[0].headers["x-dfo-client"])


async def test_call_span_carries_the_status_when_the_call_fails(
    exported_spans: InMemorySpanExporter,
) -> None:
    """The failure path is the one worth tracing, so it carries the status too."""
    _, handler = _counting_handler(problem_response("request_invalid"))

    async with _client(handler) as client:
        with pytest.raises(UpstreamError):
            await client.request("POST", "/v2/datasets", route="/v2/datasets")

    call_span = next(s for s in exported_spans.get_finished_spans() if s.name == "upstream.request")
    assert call_span.attributes is not None
    assert call_span.attributes["http.response.status_code"] == 400
    assert call_span.attributes["url.template"] == "/v2/datasets"


async def test_error_carries_what_the_call_already_spent() -> None:
    """`retry_after_delay`'s interval derives from the attempts and the time spent."""
    calls, handler = _counting_handler(
        problem_response("service_unavailable", headers={"Retry-After": "0"})
    )
    _delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3)

    async with _client(handler, settings=settings, sleep=sleep) as client:
        with pytest.raises(UpstreamError) as exc_info:
            await client.request("GET", _DATASET, route=_DATASET)

    assert exc_info.value.attempts == len(calls) == 3
    # A lower bound of zero would hold for any float, including the 0.0 the
    # field is initialised to, so it would pass even if the retry loop never
    # filled it in. The clock is monotonic and three round trips separate the
    # two readings, so a strict bound is what actually proves it was set.
    assert exc_info.value.elapsed_s > 0.0


async def test_a_near_zero_budget_still_raises_a_typed_error() -> None:
    """Every failure leaves this client as an `UpstreamError`, misconfiguration included.

    `Settings` refuses a literal `0.0` for `upstream_retry_budget_s` /
    `upstream_read_timeout_s` (both are wait bounds, per `Settings`' own docstring),
    so this exercises the smallest value it still accepts: real wall-clock time
    spent constructing `budget` already exceeds it, the same "expired before any
    attempt" path a literal zero used to reach.
    """
    calls, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))
    settings = _settings(upstream_retry_budget_s=1e-9, upstream_read_timeout_s=1e-9)

    async with _client(handler, settings=settings) as client:
        with pytest.raises(UpstreamTransportError):
            await client.request("GET", _DATASET, route=_DATASET)

    assert calls == []


async def test_a_first_attempt_failure_reports_one_attempt() -> None:
    """A refusal raised immediately is distinguishable from one that exhausted retries."""
    calls, handler = _counting_handler(problem_response("request_invalid"))

    async with _client(handler) as client:
        with pytest.raises(UpstreamError) as exc_info:
            await client.request("POST", "/v2/datasets", route="/v2/datasets")

    assert len(calls) == 1
    assert exc_info.value.attempts == 1


async def test_deadline_shorter_than_the_attempt_timeout_cuts_the_read_timeout() -> None:
    requests, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))
    deadline = CallDeadline.after(2.0, clock=FakeClock())

    async with _client(handler) as client:
        await client.request("GET", _DATASET, route=_DATASET, timeout=50.0, deadline=deadline)

    # Exact: the fake clock stands still, so the deadline leaves exactly 2s,
    # well inside the call's own ~50s budget.
    assert requests[0].extensions["timeout"]["read"] == 2.0


async def test_deadline_shortens_a_non_retryable_mint_below_its_own_timeout() -> None:
    requests, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))
    deadline = CallDeadline.after(30.0, clock=FakeClock())

    async with _client(handler) as client:
        await client.request(
            "POST",
            "/v2/datasets",
            route="/v2/datasets",
            retry=False,
            timeout=125.0,
            deadline=deadline,
        )

    assert requests[0].extensions["timeout"]["read"] == 30.0


async def test_deadline_stops_retries_the_retry_budget_would_allow() -> None:
    """Each attempt spends a second on the fake clock, so a 2.5s deadline admits three."""
    clock = FakeClock()
    calls = 0

    def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        clock.now += 1.0
        return problem_response("service_unavailable", headers={"Retry-After": "0"})

    _delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=10, upstream_backoff_base_s=0.0)
    deadline = CallDeadline.after(2.5, clock=clock)

    async with _client(handler, settings=settings, sleep=sleep) as client:
        with pytest.raises(UpstreamError) as exc_info:
            await client.request("GET", _DATASET, route=_DATASET, deadline=deadline)

    assert calls == 3
    assert exc_info.value.attempts == 3
    # The last real refusal survives; the deadline only stopped a fourth try.
    assert exc_info.value.status == 503


async def test_a_passed_deadline_raises_a_transport_error_without_calling_upstream() -> None:
    requests, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))
    clock = FakeClock()
    deadline = CallDeadline.after(1.0, clock=clock)
    clock.now += 2.0

    async with _client(handler) as client:
        with pytest.raises(UpstreamTransportError) as exc_info:
            await client.request("GET", _DATASET, route=_DATASET, deadline=deadline)

    assert requests == []
    assert exc_info.value.attempts == 0
    assert exc_info.value.detail == "the call deadline expired before any attempt"


async def test_an_attempt_that_outlives_the_deadline_raises_a_transport_error() -> None:
    """The handler awaits for real, since `MockTransport` ignores httpx2's own timeouts."""
    calls = 0

    async def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(1.0)
        return httpx2.Response(200, json=dataset(_SPEC))

    async with _client(handler) as client:
        with pytest.raises(UpstreamTransportError) as exc_info:
            await client.request(
                "GET",
                _DATASET,
                route=_DATASET,
                deadline=CallDeadline.after(0.05),
            )

    assert calls == 1
    assert exc_info.value.detail == "attempt exceeded the call deadline"
    assert exc_info.value.elapsed_s is not None
    assert exc_info.value.elapsed_s < 0.5


# The caller ------------------------------------------------------------------------

_PRINCIPAL = "caller-principal-secret"
_ADDRESS = "ip:" + "0123456789abcdef" * 2
_CONVERSATION = "conversation:" + "fedcba9876543210" * 2
_USER_AGENT = "claude-user/1.0 (+https://claude.ai)"
_IDENTITY_HEADERS = (
    CALLER_PRINCIPAL_HEADER,
    CALLER_HEADER,
    SURFACE_HEADER,
    USER_AGENT_HEADER,
    MCP_CLIENT_HEADER,
)


def _inbound(caller: str) -> Request:
    """The MCP request a tool call arrived on, from `caller` with `_USER_AGENT`."""
    headers = [(CALLER_HEADER, caller), ("user-agent", _USER_AGENT)]
    return Request({"type": "http", "headers": [(k.encode(), v.encode()) for k, v in headers]})


def _identity(request: httpx2.Request) -> dict[str, str]:
    return {name: request.headers[name] for name in _IDENTITY_HEADERS if name in request.headers}


_EXTERNAL = {
    CALLER_PRINCIPAL_HEADER: _PRINCIPAL,
    CALLER_HEADER: _ADDRESS,
    SURFACE_HEADER: "mcp",
    USER_AGENT_HEADER: _USER_AGENT,
}
# dfo-apis reads Studio from the caller's prefix, so a conversation sends no surface.
_STUDIO = {
    CALLER_PRINCIPAL_HEADER: _PRINCIPAL,
    CALLER_HEADER: _CONVERSATION,
}


@pytest.mark.parametrize(
    ("caller", "principal", "sent"),
    [
        (_ADDRESS, _PRINCIPAL, _EXTERNAL),
        (_CONVERSATION, _PRINCIPAL, _STUDIO),
        (_ADDRESS, None, {}),
        ("user:edge", _PRINCIPAL, {}),
    ],
    ids=["mcp-client", "studio", "mcp-client-unset", "other-caller"],
)
async def test_a_dfo_apis_call_names_its_caller_beside_the_principal(
    caller: str, principal: str | None, sent: dict[str, str]
) -> None:
    """`request` attaches `caller_headers`. The caller-form table is in
    `common`'s `test_caller`."""
    requests, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))

    async with _client(handler, settings=_settings(dfo_caller_principal=principal)) as client:
        with set_http_request(_inbound(caller)):
            await client.request("GET", _DATASET, route=_DATASET_ROUTE)

    assert [_identity(request) for request in requests] == [sent]


# `on_sent` over a real socket: httpx's own transport and httpcore, with no stub.


async def _read_request(reader: asyncio.StreamReader) -> None:
    """Read one whole HTTP/1.1 request, its body sized by `Content-Length`."""
    head = await reader.readuntil(b"\r\n\r\n")
    length = next(
        (
            int(line.split(b":", 1)[1])
            for line in head.split(b"\r\n")
            if line.lower().startswith(b"content-length:")
        ),
        0,
    )
    await reader.readexactly(length)


@contextlib.asynccontextmanager
async def _silent_server() -> AsyncIterator[tuple[int, asyncio.Event]]:
    """A local HTTP server that reads each whole request and never answers. Yields its
    port and an event set once a request body has arrived."""
    received = asyncio.Event()
    writers: list[asyncio.StreamWriter] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writers.append(writer)
        await _read_request(reader)
        received.set()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield port, received
    finally:
        for writer in writers:
            writer.close()
        server.close()


@contextlib.contextmanager
def _refusing_port() -> Iterator[int]:
    """A local port held by a bound socket that never listens, so every connection to
    it is refused and no other test can take the port while it is held."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
        held.bind(("127.0.0.1", 0))
        yield held.getsockname()[1]


async def _post_reporting_sent(port: int, *, timeout: float, sent: list[str]) -> httpx2.Response:
    settings = _settings(
        dfo_apis_url=f"http://127.0.0.1:{port}",
        upstream_connect_timeout_s=0.5,
        upstream_read_timeout_s=timeout,
    )
    async with UpstreamClient(settings=settings) as client:
        return await client.request(
            "POST",
            "/v2/datasets",
            route="/v2/datasets",
            json={"input": {"spec_id": "spec_" + "a" * 32}},
            retry=False,
            timeout=timeout,
            on_sent=lambda: sent.append("sent"),
        )


async def test_on_sent_fires_once_the_body_is_written_and_a_read_times_out() -> None:
    sent: list[str] = []
    async with asyncio.timeout(5.0), _silent_server() as (port, received):
        with pytest.raises(UpstreamTransportError):
            await _post_reporting_sent(port, timeout=0.3, sent=sent)

    assert received.is_set()
    assert sent == ["sent"]


async def test_on_sent_has_fired_when_a_call_is_cancelled_after_the_body_is_written() -> None:
    sent: list[str] = []
    async with asyncio.timeout(5.0), _silent_server() as (port, received):
        posting = asyncio.create_task(_post_reporting_sent(port, timeout=30.0, sent=sent))
        await received.wait()
        posting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await posting

    assert sent == ["sent"]


async def test_on_sent_never_fires_when_the_connection_is_refused() -> None:
    sent: list[str] = []
    with _refusing_port() as port:
        async with asyncio.timeout(5.0):
            with pytest.raises(UpstreamTransportError):
                await _post_reporting_sent(port, timeout=0.3, sent=sent)

    assert sent == []


_DATASET_BODY = json.dumps(dataset(_SPEC)).encode()
_OK = (
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
    + f"Content-Length: {len(_DATASET_BODY)}\r\n\r\n".encode()
    + _DATASET_BODY
)


@contextlib.asynccontextmanager
async def _server_dropping_idle_connections(*, reset: bool) -> AsyncIterator[tuple[int, list[int]]]:
    """A local HTTP/1.1 server that answers the first request on each connection 200
    and keeps the connection alive, then reads the next request on it whole and closes
    the connection with no answer, as a server does that drops an idle keep-alive
    connection just as a request is written onto it. `reset` closes with a TCP reset,
    and otherwise with a FIN. Yields its port and the requests each connection read."""
    requests_read: list[int] = []
    writers: list[asyncio.StreamWriter] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writers.append(writer)
        requests_read.append(0)
        connection = len(requests_read) - 1
        await _read_request(reader)
        requests_read[connection] += 1
        writer.write(_OK)
        await writer.drain()
        with contextlib.suppress(asyncio.IncompleteReadError):
            await _read_request(reader)
            requests_read[connection] += 1
        if reset:
            writer.get_extra_info("socket").setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
            writer.transport.abort()
        else:
            writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    try:
        yield server.sockets[0].getsockname()[1], requests_read
    finally:
        for writer in writers:
            writer.close()
        server.close()


async def test_a_retried_get_on_a_dropped_pooled_connection_logs_no_unanswered_body(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only a request that reports its body sent (`on_sent`) is counted by the
    `upstream.body_unanswered` line, which is the mint case. A GET the server dropped
    is retried on a new connection and logs nothing."""
    caplog.set_level(logging.WARNING, logger="data_mcp.upstream.client")
    async with (
        asyncio.timeout(5.0),
        _server_dropping_idle_connections(reset=False) as (port, requests_read),
    ):
        settings = _settings(dfo_apis_url=f"http://127.0.0.1:{port}")
        async with UpstreamClient(settings=settings) as client:
            await client.request("GET", _DATASET, route=_DATASET_ROUTE)
            response = await client.request("GET", _DATASET, route=_DATASET_ROUTE)

    assert response.status_code == 200
    assert requests_read[0] == 2
    assert [
        record
        for record in caplog.records
        if record.name == "data_mcp.upstream.client" and hasattr(record, JSON_FIELDS)
    ] == []


@pytest.mark.parametrize(
    ("reset", "error"),
    [(False, "RemoteProtocolError"), (True, "ReadError")],
    ids=["fin", "reset"],
)
async def test_a_post_onto_a_pooled_connection_the_server_dropped_counts_as_sent_and_is_logged(
    caplog: pytest.LogCaptureFixture, reset: bool, error: str
) -> None:
    """A body written onto a reused keep-alive connection the server then closes, with
    no response byte, may have reached apis, so `on_sent` reports it and the mint keeps
    its slot. The POST is not sent again, and one `upstream.body_unanswered` line names
    the reused connection, so the case can be counted."""
    caplog.set_level(logging.WARNING, logger="data_mcp.upstream.client")
    sent: list[str] = []
    async with (
        asyncio.timeout(5.0),
        _server_dropping_idle_connections(reset=reset) as (
            port,
            requests_read,
        ),
    ):
        settings = _settings(dfo_apis_url=f"http://127.0.0.1:{port}")
        async with UpstreamClient(settings=settings) as client:
            await client.request("GET", _DATASET, route=_DATASET_ROUTE)
            with pytest.raises(UpstreamTransportError):
                await client.request(
                    "POST",
                    "/v2/datasets",
                    route="/v2/datasets",
                    json={"input": {"spec_id": "spec_" + "a" * 32}},
                    retry=False,
                    on_sent=lambda: sent.append("sent"),
                )

    assert requests_read == [2]
    assert sent == ["sent"]
    assert [
        getattr(record, JSON_FIELDS)
        for record in caplog.records
        if record.name == "data_mcp.upstream.client" and hasattr(record, JSON_FIELDS)
    ] == [
        {
            "event": "upstream.body_unanswered",
            "method": "POST",
            "route": "/v2/datasets",
            "reused_connection": True,
            "error": error,
        }
    ]
