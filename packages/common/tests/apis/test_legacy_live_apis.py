"""Rollback coverage for the common client and record readers."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.auth import SERVICE_TOKEN_HEADER, TOKEN_HEADER, ApisAuthError
from common.apis.client import (
    PRINCIPAL_HEADER,
    SPEC_NOT_FOUND,
    LiveApisClient,
)
from common.apis.errors import (
    RESPONSE_INVALID,
    LiveApisError,
    LiveApisNotConfigured,
    LiveApisTransportError,
    LiveApisUnreadableAnswerError,
)
from common.apis.legacy.datasets import legacy_datasets
from common.apis.legacy.search import read_legacy_search_doors, read_legacy_stated_scopes
from common.apis.models import (
    Current,
    FramePair,
    Moved,
    Pending,
    StatedScopeEntry,
    StatedScopeReading,
)
from common.service.settings import Readers, readers
from testkit import v2_contract
from testkit.stub_transport import off_contract

from .test_live_apis import (
    CV,
    DATASETS_PRINCIPAL,
    FRAME,
    LIVE_PRINCIPAL,
    SPEC,
    Calls,
    body_of,
    make_client,
    ok,
    problem,
)


async def _refresh(client: LiveApisClient) -> None:
    await legacy_datasets(client).refresh_frame(spec_id=SPEC, content_version=CV)


class CountingAuth:
    """An auth hook that counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self) -> Mapping[str, str]:
        self.calls += 1
        return {TOKEN_HEADER: f"Bearer token-{self.calls}"}


VERSION_MANIFEST: dict[str, Any] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "dfo_apis_definition_manifest.json").read_text()
)


VERSION_DEFINITION: dict[str, Any] = {
    "schema_version": 1,
    "spec_id": VERSION_MANIFEST["definition"]["spec_id"],
    "content_version": VERSION_MANIFEST["content_version"],
    "definition": VERSION_MANIFEST["definition"],
}


async def test_read_version_definition_returns_the_manifests_definition_with_no_credential() -> (
    None
):
    spec_id = VERSION_MANIFEST["definition"]["spec_id"]
    content_version = VERSION_MANIFEST["content_version"]
    calls = Calls(ok(VERSION_DEFINITION))

    async with make_client(calls, datasets_principal=None, live_refresh_principal=None) as client:
        definition = await legacy_datasets(client).read_version_definition(
            spec_id=spec_id, content_version=content_version
        )

    (request,) = calls.requests
    assert (request.method, request.url.path) == (
        "GET",
        f"/api/datasets/{spec_id}/{content_version}/definition",
    )
    assert PRINCIPAL_HEADER not in request.headers
    assert definition == VERSION_MANIFEST["definition"]
    assert definition["identity"]["requested_window"] == {"kind": "latest"}


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (404, "snapshot_not_found"),
        (404, SPEC_NOT_FOUND),
        (410, "snapshot_revoked"),
        (410, "artifact_expired"),
    ],
)
async def test_read_version_definition_raises_a_version_apis_does_not_hold(
    status: int, code: str
) -> None:
    async with make_client(Calls(problem(status, code))) as client:
        with pytest.raises(LiveApisError) as raised:
            await legacy_datasets(client).read_version_definition(spec_id=SPEC, content_version=CV)

    assert (raised.value.status, raised.value.code) == (status, code)


@pytest.mark.parametrize(
    "answer",
    [
        {**VERSION_DEFINITION, "definition": None},
        {**VERSION_DEFINITION, "definition": {"spec_id": SPEC}},
        [],
    ],
    ids=["no-definition", "no-identity", "not-an-object"],
)
async def test_read_version_definition_answer_outside_the_contract_is_invalid(
    answer: object,
) -> None:
    async with make_client(Calls(ok(answer))) as client:
        with pytest.raises(LiveApisError) as raised:
            await legacy_datasets(client).read_version_definition(spec_id=SPEC, content_version=CV)

    assert raised.value.code == RESPONSE_INVALID


@pytest.mark.parametrize(
    ("call", "answer", "status", "code", "retryable"),
    [
        (_refresh, httpx2.Response(502, content=b"bad gateway"), 502, None, True),
        (
            lambda client: legacy_datasets(client).refresh_frame(spec_id=SPEC, content_version=CV),
            problem(403, "refresh_not_permitted"),
            403,
            "refresh_not_permitted",
            False,
        ),
        (
            lambda client: read_legacy_stated_scopes(client, texts=["x" * 2001]),
            problem(400, "request_invalid"),
            400,
            "request_invalid",
            False,
        ),
    ],
    ids=[
        "refresh_frame-502-unparsed",
        "refresh_frame-403",
        "read_stated_scopes-400",
    ],
)
async def test_each_route_raises_the_refusal_apis_answers(
    call: Callable[[LiveApisClient], Awaitable[object]],
    answer: httpx2.Response,
    status: int,
    code: str | None,
    retryable: bool,
) -> None:
    calls = Calls(answer)

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await call(client)

    assert (raised.value.status, raised.value.code, raised.value.retryable) == (
        status,
        code,
        retryable,
    )


async def test_refresh_frame_sends_the_pair_with_the_live_principal() -> None:
    calls = Calls(ok({"status": "current", "frame": FRAME.as_json()}))

    async with make_client(calls) as client:
        await legacy_datasets(client).refresh_frame(spec_id=SPEC, content_version=CV)

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("POST", "/api/datasets/frames/refresh")
    assert request.headers[PRINCIPAL_HEADER] == LIVE_PRINCIPAL
    assert body_of(request) == {"spec_id": SPEC, "content_version": CV}


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"status": "current", "frame": FRAME.as_json()}, Current(FRAME)),
        ({"status": "moved", "frame": {"spec_id": SPEC, "content_version": "cv_new"}}, None),
        ({"status": "pending", "operation_id": "op_1", "retry_after_s": 6}, Pending("op_1", 6)),
    ],
)
async def test_refresh_frame_parses_each_status(answer: dict[str, Any], expected: object) -> None:
    calls = Calls(ok(answer))

    async with make_client(calls) as client:
        result = await legacy_datasets(client).refresh_frame(spec_id=SPEC, content_version=CV)

    if expected is None:
        assert result == Moved(FramePair(SPEC, "cv_new"))
    else:
        assert result == expected


@pytest.mark.parametrize(
    "answer",
    [
        {"status": "stale", "frame": FRAME.as_json()},
        {"status": "moved"},
        {"status": "pending", "operation_id": "op_1"},
        {"status": "pending", "operation_id": "op_1", "retry_after_s": True},
        ["current"],
    ],
)
async def test_refresh_frame_answer_outside_the_contract_is_invalid(answer: object) -> None:
    calls = Calls(ok(answer))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await legacy_datasets(client).refresh_frame(spec_id=SPEC, content_version=CV)

    assert raised.value.code == RESPONSE_INVALID


NET_BILATERAL = {
    "entries": [
        {
            "axis": "measure_basis",
            "option_id": "measure_basis:net",
            "origin": {"kind": "text", "text": "net", "start": 0, "end": 3},
        },
        {
            "axis": "flow_scope",
            "option_id": "flow_scope:bilateral",
            "origin": {"kind": "text", "text": "bilateral", "start": 4, "end": 13},
        },
    ],
    "total": False,
    "sums_providers": False,
    "mentions": ["flow_scope:bilateral"],
}


TOTAL_ODA = {"entries": [], "total": True, "sums_providers": False, "mentions": []}


async def test_read_stated_scopes_reads_each_text_in_order_with_no_principal() -> None:
    calls = Calls(ok({"readings": [NET_BILATERAL, TOTAL_ODA]}))

    async with make_client(calls) as client:
        readings = await read_legacy_stated_scopes(client, texts=["net bilateral ODA", "total ODA"])

    (request,) = calls.requests
    assert (request.method, request.url.path) == ("POST", "/api/search/stated-scope")
    assert PRINCIPAL_HEADER not in request.headers
    assert body_of(request) == {"texts": ["net bilateral ODA", "total ODA"]}
    assert readings == (
        StatedScopeReading(
            entries=(
                StatedScopeEntry(axis="measure_basis", option_id="measure_basis:net", words="net"),
                StatedScopeEntry(
                    axis="flow_scope", option_id="flow_scope:bilateral", words="bilateral"
                ),
            ),
            total=False,
            sums_providers=False,
            mentions=("flow_scope:bilateral",),
        ),
        StatedScopeReading(entries=(), total=True, sums_providers=False, mentions=()),
    )


async def test_read_stated_scopes_reads_named_years_and_projection() -> None:
    projected = {**TOTAL_ODA, "named_years": [2025, 2030], "projection": True}
    calls = Calls(ok({"readings": [projected, TOTAL_ODA]}))

    async with make_client(calls) as client:
        with_fields, without = await read_legacy_stated_scopes(client, texts=["a", "b"])

    assert (with_fields.named_years, with_fields.projection) == ((2025, 2030), True)
    assert (without.named_years, without.projection) == ((), False)


async def test_read_stated_scopes_first_party_posts_the_read_route_with_the_principal() -> None:
    """The same body and the same parsed readings as the v1 route, on the first-party
    path and with the datasets principal."""
    answer = ok({"readings": [NET_BILATERAL, TOTAL_ODA]})
    v1, first_party = Calls(answer), Calls(answer)

    async with make_client(v1) as client:
        expected = await read_legacy_stated_scopes(client, texts=["net bilateral ODA", "total ODA"])
    async with make_client(first_party) as client:
        readings = await read_legacy_stated_scopes(
            client, texts=["net bilateral ODA", "total ODA"], first_party=True
        )

    (request,) = first_party.requests
    assert (request.method, request.url.path) == ("POST", "/api/search/stated-scope-read")
    assert request.headers[PRINCIPAL_HEADER] == DATASETS_PRINCIPAL
    assert body_of(request) == body_of(v1.requests[0])
    assert readings == expected


async def test_read_stated_scopes_first_party_needs_the_datasets_principal() -> None:
    calls = Calls(ok({"readings": [TOTAL_ODA]}))

    async with make_client(calls, datasets_principal=None) as client:
        with pytest.raises(LiveApisNotConfigured):
            await read_legacy_stated_scopes(client, texts=["total ODA"], first_party=True)

    assert calls.requests == []


@pytest.mark.parametrize(
    ("answer", "code"),
    [(problem(403, "forbidden"), "forbidden"), (problem(404, "not_found"), "not_found")],
    ids=["not-the-publish-principal", "v2-search-mount-off"],
)
async def test_read_stated_scopes_first_party_refusals_raise_the_apis_error(
    answer: httpx2.Response, code: str
) -> None:
    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await read_legacy_stated_scopes(client, texts=["total ODA"], first_party=True)

    assert (raised.value.status, raised.value.code) == (answer.status_code, code)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"readings": [NET_BILATERAL]}, id="one-reading-short"),
        pytest.param(
            {"readings": [NET_BILATERAL, {**TOTAL_ODA, "named_years": ["2025"]}]}, id="named-years"
        ),
        pytest.param(
            {"readings": [NET_BILATERAL, {**TOTAL_ODA, "projection": "yes"}]}, id="projection"
        ),
        pytest.param({"readings": [NET_BILATERAL, {**TOTAL_ODA, "total": "yes"}]}, id="total"),
        pytest.param({"readings": [NET_BILATERAL, {**TOTAL_ODA, "mentions": [1]}]}, id="mention"),
        pytest.param(
            {"readings": [NET_BILATERAL, {**TOTAL_ODA, "sums_providers": None}]},
            id="sums-providers",
        ),
        pytest.param(
            {"readings": [{**NET_BILATERAL, "entries": [{"axis": "flow_scope"}]}, TOTAL_ODA]},
            id="entry",
        ),
        pytest.param({"read": []}, id="no-readings"),
    ],
)
async def test_read_stated_scopes_answer_outside_the_contract_is_invalid(answer: object) -> None:
    calls = Calls(ok(answer))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await read_legacy_stated_scopes(client, texts=["net bilateral ODA", "total ODA"])

    assert raised.value.code == RESPONSE_INVALID


@pytest.mark.parametrize("principal", [None, "", "  "])
async def test_a_refresh_refuses_an_unset_live_principal_before_any_request(
    principal: str | None,
) -> None:
    calls = Calls(ok({}))
    auth = CountingAuth()

    async with make_client(calls, live_refresh_principal=principal, auth=auth) as client:
        with pytest.raises(LiveApisNotConfigured, match="LIVE_REFRESH_PRINCIPAL"):
            await legacy_datasets(client).refresh_frame(spec_id=SPEC, content_version=CV)

    assert calls.requests == []
    assert auth.calls == 0


async def test_a_refresh_sends_the_invoker_id_token_beside_the_principal() -> None:
    calls = Calls(ok({"status": "current", "frame": FRAME.as_json()}))

    async def cloud_run_auth() -> Mapping[str, str]:
        return {TOKEN_HEADER: "Bearer header.payload.signature"}

    async with make_client(calls, auth=cloud_run_auth) as client:
        await _refresh(client)

    (request,) = calls.requests
    assert request.headers[PRINCIPAL_HEADER] == LIVE_PRINCIPAL
    assert request.headers[SERVICE_TOKEN_HEADER] == "header.payload.signature"
    assert request.headers[TOKEN_HEADER] == "Bearer header.payload.signature"


async def test_no_principal_value_reaches_an_error_message_or_repr() -> None:
    answers: list[tuple[httpx2.Response | Exception, Callable[[LiveApisClient], Any]]] = [
        (
            problem(403, "refresh_not_permitted"),
            lambda c: legacy_datasets(c).refresh_frame(spec_id=SPEC, content_version=CV),
        ),
        (
            problem(403, "publish_not_permitted"),
            lambda c: read_legacy_stated_scopes(c, texts=["aid"], first_party=True),
        ),
        (httpx2.ConnectError("refused"), _refresh),
        (httpx2.Response(502, content=b"bad gateway"), _refresh),
    ]
    for answer, call in answers:
        async with make_client(Calls(answer)) as client:
            with pytest.raises(LiveApisError) as raised:
                await call(client)
            texts = [
                str(raised.value),
                repr(raised.value),
                repr(client),
                *map(str, raised.value.args),
            ]
            assert all(
                DATASETS_PRINCIPAL not in text and LIVE_PRINCIPAL not in text for text in texts
            )


async def test_auth_headers_ride_every_route_once_per_call_beside_the_principal() -> None:
    calls = Calls(
        problem(503, "service_unavailable", retryable=True),
        ok({"status": "current", "frame": FRAME.as_json()}),
        ok({"doors": []}),
    )
    auth = CountingAuth()

    async with make_client(calls, auth=auth, max_attempts=3) as client:
        await legacy_datasets(client).refresh_frame(spec_id=SPEC, content_version=CV)
        await read_legacy_search_doors(client)

    sent = [
        (
            r.url.path.rsplit("/", 1)[-1],
            r.headers.get(TOKEN_HEADER),
            r.headers.get(PRINCIPAL_HEADER),
        )
        for r in calls.requests
    ]
    assert sent == [
        ("refresh", "Bearer token-1", LIVE_PRINCIPAL),
        ("refresh", "Bearer token-1", LIVE_PRINCIPAL),
        ("capabilities", "Bearer token-2", None),
    ]


async def _failing_auth() -> Mapping[str, str]:
    raise ApisAuthError("metadata server answered 500")


async def test_a_failed_mint_is_unreachable_and_sends_nothing() -> None:
    calls = Calls(ok({"status": "current", "frame": FRAME.as_json()}))

    async with make_client(calls, auth=_failing_auth, max_attempts=3) as client:
        with pytest.raises(LiveApisTransportError) as raised:
            await _refresh(client)

    assert (raised.value.status, raised.value.retryable) == (None, True)
    assert isinstance(raised.value.__cause__, ApisAuthError)
    assert calls.requests == []


async def test_transport_failure_raises_unreachable_after_the_attempts() -> None:
    calls = Calls(httpx2.ConnectError("refused"))

    async with make_client(calls, max_attempts=3) as client:
        with pytest.raises(LiveApisTransportError) as raised:
            await legacy_datasets(client).refresh_frame(spec_id=SPEC, content_version=CV)

    assert (raised.value.status, raised.value.code, raised.value.retryable) == (None, None, True)
    assert len(calls.requests) == 3


async def test_an_id_cannot_alter_the_route() -> None:
    calls = Calls(problem(404, SPEC_NOT_FOUND))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError):
            await legacy_datasets(client).read_version_definition(
                spec_id="spec_x/../ops_y", content_version=CV
            )

    assert calls.requests[0].url.raw_path == (
        f"/api/datasets/spec_x%2F..%2Fops_y/{CV}/definition".encode()
    )


@pytest.mark.parametrize(
    "answer",
    [
        problem(409, "render_target_mismatch"),
        problem(500, "internal_error"),
        httpx2.Response(425, text="too early"),
        httpx2.Response(429, headers={"Retry-After": "30"}, text="slow down"),
    ],
    ids=["refusal-4xx", "non-retryable-5xx", "bare-4xx", "wait-past-the-backoff"],
)
async def test_a_refusal_that_repeats_is_not_retried(answer: httpx2.Response) -> None:
    calls = Calls(answer)

    async with make_client(calls, max_attempts=3) as client:
        with pytest.raises(LiveApisError):
            await _refresh(client)

    assert len(calls.requests) == 1


@pytest.mark.parametrize(
    "answer",
    [
        httpx2.Response(429, headers={"Retry-After": "1"}, text="slow down"),
        problem(429, "rate_limited", retryable=True),
        httpx2.Response(408, text="timeout"),
        problem(503, "service_unavailable", retryable=True),
    ],
    ids=["429-retry-after", "429-problem", "408", "503-problem"],
)
async def test_a_transient_answer_is_retried_after_the_jittered_backoff(
    answer: httpx2.Response,
) -> None:
    """A retryable 5xx, or a 408 or 429, is retried in place after the jittered backoff (up
    to 1 s here), and no sooner than the `Retry-After` of an answer with no problem body."""
    calls = Calls(answer, ok({"status": "current", "frame": FRAME.as_json()}))
    slept: list[float] = []

    async with make_client(calls, max_attempts=3, slept=slept) as client:
        result = await legacy_datasets(client).refresh_frame(spec_id=SPEC, content_version=CV)

    assert result == Current(FRAME)
    assert len(calls.requests) == 2
    assert len(slept) == 1
    assert float(answer.headers.get("Retry-After", 0)) <= slept[0] <= 1.0


@pytest.mark.parametrize(
    "fault",
    [httpx2.DecodingError("bad gzip"), httpx2.TooManyRedirects("loop")],
    ids=["undecodable-body", "redirect-loop"],
)
async def test_an_answer_no_retry_mends_raises_response_invalid_at_once(
    fault: httpx2.HTTPError,
) -> None:
    calls = Calls(fault)

    async with make_client(calls, max_attempts=3) as client:
        with pytest.raises(LiveApisUnreadableAnswerError) as raised:
            await legacy_datasets(client).refresh_frame(spec_id=SPEC, content_version=CV)

    assert (raised.value.code, raised.value.retryable) == (RESPONSE_INVALID, False)
    assert len(calls.requests) == 1


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(429, True), (408, True), (503, True), (400, False), (404, False), (403, False)],
)
async def test_a_refusal_with_no_problem_document_is_retryable_where_it_can_pass(
    status: int, retryable: bool
) -> None:
    calls = Calls(httpx2.Response(status, text="Too Many Requests"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await read_legacy_stated_scopes(client, texts=["total ODA"])

    assert (raised.value.status, raised.value.code, raised.value.retryable) == (
        status,
        None,
        retryable,
    )


async def test_rollback_rolling_definition_follows_a_legacy_redirect() -> None:
    readers.set(Readers(native=False))
    calls = Calls(
        off_contract(
            httpx2.Response(308, headers={"Location": f"/api/datasets/{SPEC}"}),
            reason="the redirect crosses the legacy boundary",
        ),
        httpx2.Response(200, json=v2_contract.dataset(SPEC)),
    )
    async with LiveApisClient(
        base_url="https://apis.test", transport=httpx2.MockTransport(calls)
    ) as client:
        assert await client.read_rolling_definition(dataset_id=SPEC) is None
    assert [request.url.path for request in calls.requests] == [
        f"/v2/datasets/{SPEC}",
        f"/api/datasets/{SPEC}",
    ]
