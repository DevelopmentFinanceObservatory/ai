"""How `UpstreamClient` reads a refused `/v2` call: which it repeats, and what it keeps."""

from collections.abc import Mapping

import httpx2
import pytest
from common.apis.auth import ApisAuthError
from data_mcp.refusals.refusal import from_upstream_error
from data_mcp.upstream.client import _ERROR_BODY_CAP_BYTES
from data_mcp.upstream.errors import UpstreamError
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from testkit.stub_transport import off_contract
from testkit.v2_contract import dataset, problem, problem_response

from ..support.upstream_client import _client, _counting_handler, _recording_sleep, _settings

pytestmark = pytest.mark.usefixtures("native_readers")

_SPEC = "spec_" + "1" * 32
_DATASET = f"/v2/datasets/{_SPEC}"
_ROUTE = "/v2/datasets/{id}"


async def test_the_base_url_comes_from_settings() -> None:
    requests, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))
    settings = _settings(dfo_apis_url="https://dfo-apis.internal")

    async with _client(handler, settings=settings) as client:
        await client.request("GET", _DATASET, route=_ROUTE)

    assert str(requests[0].url) == f"https://dfo-apis.internal{_DATASET}"


@pytest.mark.parametrize(
    ("method", "path", "code", "attempts"),
    [
        ("GET", _DATASET, "service_unavailable", 3),
        ("POST", f"{_DATASET}/versions", "upstream_error", 3),
        # Its action is `retry`, and the caller decides when.
        ("GET", _DATASET, "rate_limited", 1),
        ("GET", _DATASET, "internal_error", 1),
        # Its action is `fix`: the same request gets the same answer.
        ("POST", "/v2/datasets", "request_invalid", 1),
        ("POST", f"{_DATASET}/versions", "too_many_rows", 1),
    ],
)
async def test_only_a_502_503_or_504_problem_whose_action_is_retry_is_repeated(
    method: str, path: str, code: str, attempts: int
) -> None:
    # The versions route states a wait on its 502 too.
    headers = {"Retry-After": "1"} if code == "upstream_error" else None
    calls, handler = _counting_handler(problem_response(code, headers=headers))
    _delays, sleep = _recording_sleep()

    async with _client(
        handler, settings=_settings(upstream_backoff_base_s=1.0), sleep=sleep
    ) as client:
        with pytest.raises(UpstreamError) as raised:
            await client.request(method, path, route=path)

    assert len(calls) == attempts
    assert raised.value.code == code


async def test_json_that_is_no_problem_document_is_read_by_its_status() -> None:
    """A proxy can answer well-formed JSON on a 503. Read as a problem it would state no
    `retry`, and a passing failure would not be repeated."""
    calls, handler = _counting_handler(
        off_contract(httpx2.Response(503, json={"error": "unavailable"}), reason="a proxy's reply")
    )
    _delays, sleep = _recording_sleep()

    async with _client(handler, sleep=sleep) as client:
        with pytest.raises(UpstreamError) as raised:
            await client.request("GET", _DATASET, route=_ROUTE)

    assert len(calls) == 3
    assert (raised.value.code, raised.value.retryable) == (None, True)


async def test_the_members_a_problem_adds_reach_the_error() -> None:
    _calls, handler = _counting_handler(
        problem_response("request_invalid", pointer="/filters/place")
    )

    async with _client(handler) as client:
        with pytest.raises(UpstreamError) as raised:
            await client.request("POST", "/v2/datasets", route="/v2/datasets")

    assert raised.value.extensions == {"pointer": "/filters/place"}


async def test_an_oversized_problem_keeps_its_code_and_drops_its_added_members() -> None:
    """The cap bounds what is retained: the code is read before the body is cut."""
    document = problem("request_invalid", detail="x" * (80 * 1024), pointer="/filters/place")
    _calls, handler = _counting_handler(
        httpx2.Response(400, json=document, headers={"content-type": "application/problem+json"})
    )

    async with _client(handler) as client:
        with pytest.raises(UpstreamError) as raised:
            await client.request("POST", "/v2/datasets", route="/v2/datasets")

    assert raised.value.code == "request_invalid"
    assert len(raised.value.body) == _ERROR_BODY_CAP_BYTES == 64 * 1024
    assert raised.value.extensions == {}


async def test_one_call_span_with_a_child_span_per_attempt(
    exported_spans: InMemorySpanExporter,
) -> None:
    replies = iter(
        [
            problem_response("service_unavailable", retry_after=0),
            httpx2.Response(200, json=dataset(_SPEC)),
        ]
    )
    settings = _settings(upstream_backoff_base_s=0.0)

    async with _client(lambda _request: next(replies), settings=settings) as client:
        await client.request("GET", _DATASET, route=_ROUTE)

    spans = exported_spans.get_finished_spans()
    [call] = [span for span in spans if span.name == "upstream.request"]
    attempts = [span for span in spans if span.name == "upstream.attempt"]
    assert call.attributes is not None
    assert call.attributes["url.template"] == _ROUTE
    assert call.attributes["http.response.status_code"] == 200
    assert call.attributes["http.request.resend_count"] == 1
    assert [span.parent.span_id for span in attempts if span.parent] == [call.context.span_id] * 2


async def test_a_call_whose_credential_cannot_be_made_sends_nothing_and_can_be_repeated() -> None:
    calls, handler = _counting_handler(httpx2.Response(200, json=dataset(_SPEC)))

    async def no_token() -> Mapping[str, str]:
        raise ApisAuthError("metadata server answered 500")

    async with _client(handler, auth=no_token) as client:
        with pytest.raises(UpstreamError) as raised:
            await client.request("GET", _DATASET, route=_ROUTE)

    refusal = from_upstream_error(raised.value, tool="get_data")
    assert (refusal.code, refusal.retry_mode) == ("service_unavailable", "retry_after_delay")
    assert calls == []
