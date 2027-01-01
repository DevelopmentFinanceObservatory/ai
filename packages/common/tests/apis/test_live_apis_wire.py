"""How `LiveApisClient` sends any call and reads any failure: its credentials, its attempts
and what it raises. `test_live_apis.py` covers each route's own body."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import httpx2
import pytest
from common.apis.auth import SERVICE_TOKEN_HEADER, TOKEN_HEADER, ApisAuthError
from common.apis.client import PRINCIPAL_HEADER, LiveApisClient
from common.apis.errors import (
    RESPONSE_INVALID,
    LiveApisError,
    LiveApisNotConfigured,
    LiveApisTransportError,
    LiveApisUnreadableAnswerError,
)
from common.apis.models import StatedScopeEntry, StatedScopeReading
from common.materialisation.frame_ref import FrameRef
from testkit.stub_transport import off_contract
from testkit.v2_contract import problem_response, version_facts

from .test_live_apis import (
    DATASETS_PRINCIPAL,
    LIVE_PRINCIPAL,
    SPEC,
    Calls,
    body_of,
    make_client,
    ok,
)

pytestmark = pytest.mark.usefixtures("native_readers")

type Call = Callable[[LiveApisClient], Awaitable[object]]


_VERSION = FrameRef(spec_id=SPEC, content_version="cv_" + "d" * 32)
_FACTS = version_facts(_VERSION.spec_id, _VERSION.content_version)


def _bare(status: int, **headers: str) -> httpx2.Response:
    """A reply with no problem document, as a gateway in front of dfo-apis sends."""
    return off_contract(
        httpx2.Response(status, headers=headers, text="no problem document"),
        reason="a gateway's own answer",
    )


async def _read(client: LiveApisClient) -> dict[str, Any]:
    return await client.read_dataset_version(
        dataset_id=_VERSION.spec_id, content_version=_VERSION.content_version
    )


async def _read_scopes(client: LiveApisClient) -> tuple[StatedScopeReading, ...]:
    return await client.read_stated_scopes(texts=["net bilateral ODA", "total ODA"])


async def _read_saved(client: LiveApisClient) -> FrameRef:
    return await client.read_saved_frame(_VERSION)


class CountingAuth:
    """An auth hook that counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self) -> Mapping[str, str]:
        self.calls += 1
        return {TOKEN_HEADER: f"Bearer header.payload.{self.calls}"}


# credentials


@pytest.mark.parametrize("principal", [None, "", "  "])
@pytest.mark.parametrize(
    ("call", "setting"),
    [
        (_read_scopes, "DATASETS_FIRST_PARTY_PRINCIPAL"),
        (_read_saved, "LIVE_REFRESH_PRINCIPAL"),
        (LiveApisClient.check_refresh_grant, "LIVE_REFRESH_PRINCIPAL"),
        (LiveApisClient.check_mounted_routes, "LIVE_REFRESH_PRINCIPAL"),
    ],
    ids=["stated-scopes", "saved-frame", "refresh-grant", "mounted-routes"],
)
async def test_a_call_with_neither_a_principal_nor_a_token_is_refused_unsent(
    call: Call, setting: str, principal: str | None
) -> None:
    calls = Calls(ok({}))

    async with make_client(
        calls, datasets_principal=principal, live_refresh_principal=principal
    ) as client:
        with pytest.raises(LiveApisNotConfigured, match=setting):
            await call(client)

    assert calls.requests == []


@pytest.mark.parametrize("principal", [None, "  "])
@pytest.mark.parametrize(
    "call",
    [
        _read_scopes,
        _read_saved,
        LiveApisClient.check_refresh_grant,
        LiveApisClient.check_mounted_routes,
    ],
    ids=["stated-scopes", "saved-frame", "refresh-grant", "mounted-routes"],
)
async def test_the_token_alone_proves_an_internal_call(call: Call, principal: str | None) -> None:
    calls = Calls(problem_response("forbidden"))

    async with make_client(
        calls,
        datasets_principal=principal,
        live_refresh_principal=principal,
        auth=CountingAuth(),
    ) as client:
        with pytest.raises(LiveApisError):
            await call(client)

    first = calls.requests[0]
    assert first.url.path.startswith("/internal/")
    assert first.headers[TOKEN_HEADER] == f"Bearer {first.headers[SERVICE_TOKEN_HEADER]}"
    assert PRINCIPAL_HEADER not in first.headers


@pytest.mark.parametrize("call", [_read_scopes, _read_saved], ids=["stated-scopes", "saved-frame"])
@pytest.mark.parametrize(
    "answer",
    [problem_response("forbidden"), httpx2.ConnectError("refused"), _bare(502)],
    ids=["refused", "unreachable", "gateway"],
)
async def test_no_principal_value_reaches_an_error_message_or_repr(
    call: Call, answer: httpx2.Response | Exception
) -> None:
    async with make_client(Calls(answer)) as client:
        with pytest.raises(LiveApisError) as raised:
            await call(client)
        texts = [str(raised.value), repr(raised.value), repr(client), *map(str, raised.value.args)]

    assert all(DATASETS_PRINCIPAL not in text and LIVE_PRINCIPAL not in text for text in texts)


async def test_the_attempts_of_one_call_share_a_token_and_the_next_call_takes_its_own() -> None:
    calls = Calls(problem_response("service_unavailable"), ok(_FACTS))
    auth = CountingAuth()

    async with make_client(calls, auth=auth, max_attempts=3) as client:
        await _read(client)
        await _read(client)

    assert [request.headers[TOKEN_HEADER] for request in calls.requests] == [
        "Bearer header.payload.1",
        "Bearer header.payload.1",
        "Bearer header.payload.2",
    ]


async def test_a_token_that_cannot_be_minted_is_unreachable_and_sends_nothing() -> None:
    async def failing() -> Mapping[str, str]:
        raise ApisAuthError("metadata server answered 500")

    calls = Calls(ok(_FACTS))

    async with make_client(calls, auth=failing, max_attempts=3) as client:
        with pytest.raises(LiveApisTransportError) as raised:
            await _read(client)

    assert (raised.value.status, raised.value.retryable) == (None, True)
    assert isinstance(raised.value.__cause__, ApisAuthError)
    assert calls.requests == []


# the request


async def test_an_id_cannot_alter_the_route() -> None:
    calls = Calls(problem_response("dataset_unknown"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError):
            await client.read_dataset_definition(dataset_id="spec_x/../ops_y")

    assert calls.requests[0].url.raw_path == b"/v2/datasets/spec_x%2F..%2Fops_y"


# failures and attempts


async def test_a_transport_failure_raises_unreachable_after_the_attempts() -> None:
    calls = Calls(httpx2.ConnectError("refused"))

    async with make_client(calls, max_attempts=3) as client:
        with pytest.raises(LiveApisTransportError) as raised:
            await _read(client)

    assert (raised.value.status, raised.value.code, raised.value.retryable) == (None, None, True)
    assert len(calls.requests) == 3


@pytest.mark.parametrize(
    "answer",
    [
        problem_response("version_unknown"),
        problem_response("version_withdrawn"),
        _bare(425),
        _bare(429, **{"Retry-After": "30"}),
    ],
    ids=["404-problem", "410-problem", "bare-4xx", "wait-past-the-backoff"],
)
async def test_a_refusal_that_repeats_is_not_retried(answer: httpx2.Response) -> None:
    calls = Calls(answer)

    async with make_client(calls, max_attempts=3) as client:
        with pytest.raises(LiveApisError):
            await _read(client)

    assert len(calls.requests) == 1


@pytest.mark.parametrize(
    "answer",
    [
        _bare(429, **{"Retry-After": "1"}),
        _bare(408),
        _bare(502),
        problem_response("rate_limited", retry_after=1),
        problem_response("service_unavailable", retry_after=1),
    ],
    ids=["bare-429-retry-after", "bare-408", "bare-502", "429-problem", "503-problem"],
)
async def test_a_transient_answer_is_retried_after_the_jittered_backoff(
    answer: httpx2.Response,
) -> None:
    """The backoff is up to 1 s here, and no shorter than the wait a bare answer states."""
    calls = Calls(answer, ok(_FACTS))
    slept: list[float] = []

    async with make_client(calls, max_attempts=3, slept=slept) as client:
        assert await _read(client) == _FACTS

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
            await _read(client)

    assert (raised.value.code, raised.value.retryable) == (RESPONSE_INVALID, False)
    assert len(calls.requests) == 1


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(429, True), (408, True), (502, True), (400, False), (404, False), (403, False)],
)
async def test_a_refusal_with_no_problem_document_is_retryable_where_it_can_pass(
    status: int, retryable: bool
) -> None:
    async with make_client(Calls(_bare(status))) as client:
        with pytest.raises(LiveApisError) as raised:
            await _read(client)

    assert (raised.value.status, raised.value.code, raised.value.retryable) == (
        status,
        None,
        retryable,
    )


# read_stated_scopes

_NET_BILATERAL = {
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
    "named_years": [2025, 2030],
    "projection": True,
}
_TOTAL_ODA = {
    "entries": [],
    "total": True,
    "sums_providers": False,
    "mentions": [],
    "named_years": [],
    "projection": False,
}


async def test_stated_scopes_are_read_for_each_text_in_order() -> None:
    calls = Calls(ok({"readings": [_NET_BILATERAL, _TOTAL_ODA]}))

    async with make_client(calls) as client:
        readings = await _read_scopes(client)

    (request,) = calls.requests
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
            named_years=(2025, 2030),
            projection=True,
        ),
        StatedScopeReading(entries=(), total=True, sums_providers=False, mentions=()),
    )


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"readings": [_NET_BILATERAL]}, id="one-reading-short"),
        pytest.param({"read": []}, id="no-readings"),
        *(
            pytest.param({"readings": [_NET_BILATERAL, {**_TOTAL_ODA, **changed}]}, id=member)
            for member, changed in {
                "named-years": {"named_years": ["2025"]},
                "projection": {"projection": "yes"},
                "total": {"total": "yes"},
                "mention": {"mentions": [1]},
                "sums-providers": {"sums_providers": None},
                "entry": {"entries": [{"axis": "flow_scope"}]},
            }.items()
        ),
    ],
)
async def test_a_stated_scope_answer_outside_the_contract_is_invalid(answer: object) -> None:
    calls = Calls(off_contract(ok(answer), reason="a body the client refuses"))

    async with make_client(calls) as client:
        with pytest.raises(LiveApisError) as raised:
            await _read_scopes(client)

    assert raised.value.code == RESPONSE_INVALID


async def test_the_route_check_fails_on_an_answer_to_a_read_the_route_should_refuse() -> None:
    async with make_client(
        Calls(off_contract(ok({}), reason="an answer where a refusal is due"))
    ) as client:
        with pytest.raises(RuntimeError, match="/internal/graph/codes"):
            await client.check_mounted_routes()
