"""`PlatformAssembler` tests: the wire shape of each of the five calls, the
`WriteReply`/`Refusal` translation, and the retry loop. `testkit.stub_transport.StubTransport`
throughout, so `testkit.net`'s `no_network` fixture is what proves no test
here reaches a real socket rather than merely relying on the mock.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import re
from collections.abc import Awaitable, Callable, Coroutine, Generator, Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.auth import SERVICE_TOKEN_HEADER, TOKEN_HEADER, ApisAuthError
from common.apis.client import LiveApisClient
from common.apis.parsers import DEFAULT_RETRY_AFTER_S
from common.materialisation.frame_name import KIND_COLUMNS, frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import set_record_lookup
from common.materialisation.records.record_verdict import frame_verdict
from common.materialisation.store import FrameIntegrityError
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import RetryMode
from common.service.caller import (
    CALLER_HEADER,
    CALLER_PRINCIPAL_HEADER,
    MCP_CLIENT_HEADER,
    MCP_SURFACE,
    SURFACE_HEADER,
    TURN_HEADER,
    USER_AGENT_HEADER,
    supplied_caller,
)
from fastmcp.server.http import set_http_request
from presentation_mcp import tools
from presentation_mcp.assembler import client, content_key, refusals
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.assembler.contract import (
    FRAME_NOTE_KEY,
    AdmittedRelease,
    Caller,
    ChartLimits,
    Refusal,
    WriteReply,
)
from presentation_mcp.assembler.errors import PlatformError, PlatformTransportError
from presentation_mcp.assembler.holder import set_assembler
from presentation_mcp.assembler.refusals import PRINCIPAL_HEADER, WRITE_TOKEN_HEADER
from presentation_mcp.settings import Settings
from pydantic import SecretStr
from starlette.requests import Request
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import check_body, problem_response, version_facts


@pytest.fixture
def materialisation_store() -> Iterator[InMemoryMaterialisationStore]:
    """A fresh in-process frame store for one test, torn down after --
    `common.materialisation`'s own holder is a process-wide singleton, so a
    test that installs one must clear it, or a later test in this same
    module would inherit it.
    """
    store = InMemoryMaterialisationStore()
    set_store(store)
    try:
        yield store
    finally:
        set_store(None)


Handler = (
    Callable[[httpx2.Request], httpx2.Response]
    | Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]
)

FRAME_REF = {"spec_id": "spec_7c2f91", "content_version": "cv_4a91e2"}

_INVALID_COMPONENT_IDS = (
    "",
    "   ",
    "component_1",
    "../../datasets/spec_1/cv_1",
    "cmp_bad/segment",
    "cmp_bad?revision=1",
    "cmp_bad#fragment",
    "cmp_%2Fdatasets",
    f"cmp_{'a' * 65}",
)
_INVALID_SPEC_IDS = (
    "",
    "spec_../components/cmp_1",
    "spec_bad/segment",
    "spec_bad?query=1",
    "spec_bad#fragment",
    "spec_%2Fcomponents",
    f"spec_{'a' * 65}",
)
_INVALID_CONTENT_VERSIONS = (
    "",
    "cv_../components/cmp_1",
    "cv_bad/segment",
    "cv_bad?query=1",
    "cv_bad#fragment",
    "cv_%2Fcomponents",
    f"cv_{'a' * 65}",
)

INTENT = {
    "type": "line_chart",
    "frame_ref": FRAME_REF,
    "select": {"statvar": "health_oda", "recipient": "country/ETH"},
}

# The platform's stamped envelope, abridged. The client forwards it unread.
ENVELOPE = {
    "schema_version": 1,
    "catalog_version": "2026.8.0",
    "component_id": "cmp_1",
    "revision": 1,
    "provenance": {"inputs": [FRAME_REF]},
    "component": {"type": "line_chart", "series": [{"points": [["2015", 1.5]]}]},
}

WRITE_TOKEN = "cmw_Zm9vYmFyYmF6cXV4cXV1"

# What `create_component` mints: `cmw_` and 22 url-safe characters.
_CREATE_TOKEN_PATTERN = re.compile(r"^cmw_[A-Za-z0-9_-]{22}$")

WRITE_BODY = {
    "component_id": "cmp_1",
    "revision": 1,
    "catalog_version": "2026.8.0",
    "composition_id": "comp_1",
    "composition_revision": 3,
    "changed": [],
    "fact_summary": {"recipient": "country/ETH"},
    "resolved_payload": ENVELOPE,
    "affordance": (
        "Revise this component with PATCH /api/presentation/components/cmp_1, "
        "sending only the fields to change, or read it back with GET "
        "/api/presentation/components/cmp_1."
    ),
}


_PUBLISH_PRINCIPAL = "presentation-mcp"
_LIVE_PRINCIPAL = "live-refresh"


_APIS = Settings().dfo_apis_url


def _settings(
    *,
    upstream_connect_timeout_s: float = 1.0,
    upstream_read_timeout_s: float = 1.0,
    upstream_retry_budget_s: float = 10.0,
    upstream_max_attempts: int = 3,
    upstream_backoff_base_s: float = 0.01,
    datasets_first_party_principal: str | None = _PUBLISH_PRINCIPAL,
    dfo_caller_principal: str | None = None,
    live_refresh_principal: str | None = _LIVE_PRINCIPAL,
) -> Settings:
    """Configured with the publish principal by default, as Studio's deployment
    is. `test_a_component_write_names_whose_card_allowance_it_spends` covers
    the principal unset.
    """
    return Settings(
        upstream_connect_timeout_s=upstream_connect_timeout_s,
        upstream_read_timeout_s=upstream_read_timeout_s,
        upstream_retry_budget_s=upstream_retry_budget_s,
        upstream_max_attempts=upstream_max_attempts,
        upstream_backoff_base_s=upstream_backoff_base_s,
        datasets_first_party_principal=datasets_first_party_principal,
        dfo_caller_principal=dfo_caller_principal,
        live_refresh_principal=live_refresh_principal,
    )


def _recording_sleep() -> tuple[list[float], Callable[[float], Awaitable[None]]]:
    delays: list[float] = []

    async def sleep(seconds: float) -> None:
        delays.append(seconds)

    return delays, sleep


def _assembler(
    handler: Handler,
    *,
    settings: Settings | None = None,
    sleep: Callable[[float], Awaitable[None]] | None = None,
) -> PlatformAssembler:
    settings = _settings() if settings is None else settings
    transport = StubTransport(handler, apis=settings.dfo_apis_url)
    if sleep is None:
        return PlatformAssembler(settings=settings, transport=transport)
    return PlatformAssembler(
        settings=settings,
        sleep=sleep,
        transport=transport,
    )


def _counting_handler(response: httpx2.Response) -> tuple[list[httpx2.Request], Handler]:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return response

    return requests, handler


def _problem_body(*, code: str, retryable: bool, **extra: object) -> bytes:
    payload: dict[str, object] = {
        "type": f"/codes/{code}",
        "title": "refused",
        "status": 400,
        "detail": "because",
        "code": code,
        "retryable": retryable,
        "trace_id": "trace-1",
        "capability_version": "v1",
        **extra,
    }
    return json.dumps(payload).encode()


# --- wire shape, one test per call ------------------------------------------


async def test_create_component_posts_intent_and_write_token_no_composition_id() -> None:
    requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY))

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, WriteReply)
    assert reply.changed == ()
    request = requests[0]
    assert request.method == "POST"
    assert request.url.path == "/api/presentation/components"
    body = json.loads(request.content)
    assert set(body) == {"intent", "write_token"}
    assert body["intent"] == INTENT
    assert _CREATE_TOKEN_PATTERN.fullmatch(body["write_token"])


@pytest.mark.parametrize(
    "patch",
    [{"title": "New"}, {"frame_ref": {"spec_id": "spec_2"}}],
    ids=["title", "bare-spec-id"],
)
async def test_revise_component_patches_the_component_id(patch: dict[str, Any]) -> None:
    """A patch goes to the platform unchanged, including a frame_ref that names
    only a spec_id. `frame_ref` is create-only, so dfo-apis refuses that patch."""
    requests, handler = _counting_handler(httpx2.Response(200, json=WRITE_BODY | {"revision": 2}))

    async with _assembler(handler) as assembler:
        reply = await assembler.revise_component(
            component_id="cmp_1", patch=patch, write_token=WRITE_TOKEN, caller=Caller.FIRST_PARTY
        )

    assert isinstance(reply, WriteReply)
    assert reply.revision == 2
    request = requests[0]
    assert request.method == "PATCH"
    assert request.url.path == "/api/presentation/components/cmp_1"
    assert json.loads(request.content) == {"intent": patch}
    assert request.headers[WRITE_TOKEN_HEADER] == WRITE_TOKEN


# --- the write token --------------------------------------------------------


async def test_a_create_reply_carries_the_write_token_and_sends_no_token_header() -> None:
    requests, handler = _counting_handler(
        httpx2.Response(201, json=WRITE_BODY | {"write_token": WRITE_TOKEN})
    )

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, WriteReply)
    assert reply.write_token == WRITE_TOKEN
    assert WRITE_TOKEN_HEADER not in requests[0].headers


async def test_a_revise_reply_carries_no_write_token() -> None:
    _, handler = _counting_handler(httpx2.Response(200, json=WRITE_BODY | {"revision": 2}))

    async with _assembler(handler) as assembler:
        reply = await assembler.revise_component(
            component_id="cmp_1", patch={}, write_token=WRITE_TOKEN, caller=Caller.EXTERNAL
        )

    assert isinstance(reply, WriteReply)
    assert reply.write_token is None


# The apis service's write_refused problem body: its detail names the write-token
# header and folds in a fix that names its REST routes.
WRITE_REFUSED_PROBLEM = _problem_body(
    code="write_refused",
    retryable=False,
    status=403,
    detail=(
        "the x-dfo-write-token sent does not grant writing component 'cmp_1' fix: create a "
        "new component with POST /api/presentation/components; read this one first with "
        "GET /api/presentation/components/cmp_1 to reuse its intent"
    ),
)


async def test_write_refused_maps_to_a_refusal_whose_fix_is_a_new_component() -> None:
    problem = WRITE_REFUSED_PROBLEM
    requests, handler = _counting_handler(httpx2.Response(403, content=problem))

    async with _assembler(handler) as assembler:
        reply = await assembler.revise_component(
            component_id="cmp_1", patch={}, write_token="cmw_wrong", caller=Caller.EXTERNAL
        )

    assert isinstance(reply, Refusal)
    assert reply.error == "write_refused"
    assert reply.retry == RetryMode.DO_NOT_RETRY
    assert reply.fix is not None
    assert "Create a new component" in reply.fix
    assert "describe_component" in reply.fix
    assert "write_token" in reply.detail
    assert "write_component" in reply.detail
    assert "describe_component" in reply.detail
    for text in (reply.detail, reply.fix):
        assert "/api/" not in text
        assert "x-dfo-" not in text
    assert len(requests) == 1


@pytest.mark.parametrize("write_token", ["", "cmw_", "cmp_1", "cmw_bad\r\nx-evil: 1"])
async def test_revise_component_refuses_a_malformed_write_token_locally(write_token: str) -> None:
    calls, handler = _counting_handler(httpx2.Response(200, json=WRITE_BODY))

    async with _assembler(handler) as assembler:
        reply = await assembler.revise_component(
            component_id="cmp_1", patch={}, write_token=write_token, caller=Caller.EXTERNAL
        )

    assert isinstance(reply, Refusal)
    assert reply.pointer == "/write_token"
    assert reply.retry == RetryMode.DO_NOT_RETRY
    assert calls == []


async def test_get_frame_view_builds_the_path_and_forwards_narrowing_params() -> None:
    requests, handler = _counting_handler(
        httpx2.Response(200, json={"spec_id": FRAME_REF["spec_id"], "dimensions": {}})
    )

    async with _assembler(handler) as assembler:
        view = await assembler.get_frame_view(
            frame_ref=FRAME_REF, dimension="recipient", query="ken"
        )

    assert not isinstance(view, Refusal)
    request = requests[0]
    assert request.method == "GET"
    assert request.url.path == "/api/presentation/frames/spec_7c2f91/cv_4a91e2"
    assert dict(request.url.params) == {"dimension": "recipient", "query": "ken"}


async def test_get_frame_view_omits_absent_narrowing_params() -> None:
    requests, handler = _counting_handler(httpx2.Response(200, json={"spec_id": "x"}))

    async with _assembler(handler) as assembler:
        await assembler.get_frame_view(frame_ref=FRAME_REF)

    assert dict(requests[0].url.params) == {}


async def test_get_frame_view_reaches_the_platform_for_an_analysis_minted_ref() -> None:
    """An `ops_`/`ocv_` pair, the shape an analysis-mcp verb mints, is not
    refused locally: it builds the same path shape as a `spec_`/`cv_` ref and
    reaches the platform, which is the only party that decides whether the
    frame exists.
    """
    op_frame_ref = {"spec_id": "ops_7c2f91", "content_version": "ocv_4a91e2"}
    requests, handler = _counting_handler(
        httpx2.Response(200, json={"spec_id": op_frame_ref["spec_id"], "dimensions": {}})
    )

    async with _assembler(handler) as assembler:
        view = await assembler.get_frame_view(frame_ref=op_frame_ref)

    assert not isinstance(view, Refusal)
    assert requests[0].url.path == "/api/presentation/frames/ops_7c2f91/ocv_4a91e2"


_ROOT_REF = FrameRef(spec_id="spec_" + "1" * 32, content_version="cv_" + "c" * 32)
_DERIVED_REF = FrameRef(spec_id=_ROOT_REF.spec_id, content_version="cv_" + "d" * 32)


async def _frame_ref_on_the_wire(call: str, frame_ref: FrameRef) -> dict[str, str]:
    """The pair the platform receives when `call` is made with `frame_ref`."""
    ref = frame_ref.model_dump()
    requests, handler = _counting_handler(
        httpx2.Response(200, json=WRITE_BODY | {"dimensions": {}})
    )
    async with _assembler(handler) as assembler:
        match call:
            case "get_frame_view":
                reply = await assembler.get_frame_view(frame_ref=ref)
                assert not isinstance(reply, Refusal)
                _, _, spec_id, content_version = requests[0].url.path.rsplit("/", 3)
                return {"spec_id": spec_id, "content_version": content_version}
            case "create_component":
                reply = await assembler.create_component(
                    intent={"frame_ref": ref}, caller=Caller.EXTERNAL
                )
            case _:
                reply = await assembler.revise_component(
                    component_id="cmp_1",
                    patch={"frame_ref": ref},
                    write_token=WRITE_TOKEN,
                    caller=Caller.EXTERNAL,
                )
    assert not isinstance(reply, Refusal)
    return json.loads(requests[0].content)["intent"]["frame_ref"]


@pytest.mark.parametrize("call", ["get_frame_view", "create_component", "revise_component"])
@pytest.mark.parametrize(
    ("record", "called", "sent"),
    [
        pytest.param(
            MintRecord(frame=_DERIVED_REF, dataset=_ROOT_REF, options={"columns": ["x"]}),
            _DERIVED_REF,
            _ROOT_REF,
            id="derived pair goes as its dataset pair",
        ),
        pytest.param(
            MintRecord(frame=_ROOT_REF, dataset=_ROOT_REF, options={"layout": "frame"}),
            _ROOT_REF,
            _ROOT_REF,
            id="pair equal to its dataset pair goes unchanged",
        ),
        pytest.param(
            None, _DERIVED_REF, _DERIVED_REF, id="pair with no mint record goes unchanged"
        ),
    ],
)
async def test_a_spec_pair_goes_to_the_platform_as_the_dataset_pair_its_mint_record_names(
    materialisation_store: InMemoryMaterialisationStore,
    call: str,
    record: MintRecord | None,
    called: FrameRef,
    sent: FrameRef,
) -> None:
    if record is not None:
        await materialisation_store.put_mint_record(record)

    # A revise's patch names a create-only field the platform refuses, so it goes as given.
    expected = called if call == "revise_component" else sent
    assert await _frame_ref_on_the_wire(call, called) == expected.model_dump()


@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
async def test_a_spec_pair_whose_mint_record_does_not_decode_goes_to_the_platform_unchanged(
    materialisation_store: InMemoryMaterialisationStore,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
) -> None:
    async def failing_get_mint_record(ref: FrameRef) -> MintRecord | None:
        raise FrameIntegrityError(_DERIVED_REF, reason="sha256_mismatch")

    monkeypatch.setattr(materialisation_store, "get_mint_record", failing_get_mint_record)
    caplog.set_level(logging.WARNING, logger=client.__name__)

    assert await _frame_ref_on_the_wire(call, _DERIVED_REF) == _DERIVED_REF.model_dump()

    [record] = [r for r in caplog.records if r.name == "presentation_mcp.assembler.client"]
    assert record.levelno == logging.WARNING
    assert _DERIVED_REF.spec_id in record.getMessage()


@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
async def test_a_spec_pair_whose_mint_record_read_fails_refuses_retryably_unsent(
    materialisation_store: InMemoryMaterialisationStore,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
) -> None:
    """A store that failed a read may serve it on a retry, so the call refuses retryably
    rather than send a pair the platform may never have held."""

    async def failing_get_mint_record(ref: FrameRef) -> MintRecord | None:
        raise OSError("storage unreachable")

    monkeypatch.setattr(materialisation_store, "get_mint_record", failing_get_mint_record)
    caplog.set_level(logging.WARNING, logger=client.__name__)
    requests, handler = _counting_handler(httpx2.Response(200, json=WRITE_BODY))
    ref = _DERIVED_REF.model_dump()

    async with _assembler(handler) as assembler:
        if call == "get_frame_view":
            reply = await assembler.get_frame_view(frame_ref=ref)
        else:
            reply = await assembler.create_component(
                intent={"frame_ref": ref}, caller=Caller.EXTERNAL
            )

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry) == ("transient_unavailable", RetryMode.RETRY_AFTER_DELAY)
    assert requests == []
    [record] = [r for r in caplog.records if r.name == "presentation_mcp.assembler.client"]
    assert isinstance(record.exc_info and record.exc_info[1], OSError)


async def test_a_cancelled_mint_record_lookup_propagates(
    materialisation_store: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def cancelled_get_mint_record(ref: FrameRef) -> MintRecord | None:
        raise asyncio.CancelledError

    monkeypatch.setattr(materialisation_store, "get_mint_record", cancelled_get_mint_record)

    with pytest.raises(asyncio.CancelledError):
        await _frame_ref_on_the_wire("get_frame_view", _DERIVED_REF)


_CALLER_PRINCIPAL = "website-secret"
_ADDRESS_CALLER = "ip:" + "0123456789abcdef" * 2
_ACCOUNT_CALLER = "user:" + "fedcba9876543210" * 2
_MCP_USER_AGENT = "claude-user/1.0"


@pytest.mark.parametrize(
    ("caller", "publish_principal", "caller_principal", "named", "sent"),
    [
        pytest.param(
            Caller.FIRST_PARTY,
            _PUBLISH_PRINCIPAL,
            _CALLER_PRINCIPAL,
            _ADDRESS_CALLER,
            {PRINCIPAL_HEADER: _PUBLISH_PRINCIPAL},
            id="first-party-exempt",
        ),
        pytest.param(
            Caller.FIRST_PARTY, None, _CALLER_PRINCIPAL, _ADDRESS_CALLER, {}, id="first-party-unset"
        ),
        pytest.param(
            Caller.EXTERNAL,
            _PUBLISH_PRINCIPAL,
            _CALLER_PRINCIPAL,
            _ADDRESS_CALLER,
            {
                CALLER_PRINCIPAL_HEADER: _CALLER_PRINCIPAL,
                CALLER_HEADER: _ADDRESS_CALLER,
                SURFACE_HEADER: MCP_SURFACE,
                USER_AGENT_HEADER: _MCP_USER_AGENT,
            },
            id="external-named-by-website",
        ),
        pytest.param(
            Caller.EXTERNAL,
            _PUBLISH_PRINCIPAL,
            _CALLER_PRINCIPAL,
            _ACCOUNT_CALLER,
            {
                CALLER_PRINCIPAL_HEADER: _CALLER_PRINCIPAL,
                CALLER_HEADER: _ACCOUNT_CALLER,
                SURFACE_HEADER: MCP_SURFACE,
                USER_AGENT_HEADER: _MCP_USER_AGENT,
            },
            id="external-account-named-by-website",
        ),
        pytest.param(
            Caller.EXTERNAL,
            _PUBLISH_PRINCIPAL,
            None,
            _ADDRESS_CALLER,
            {},
            id="external-no-caller-principal",
        ),
        pytest.param(
            Caller.EXTERNAL,
            _PUBLISH_PRINCIPAL,
            None,
            _ACCOUNT_CALLER,
            {},
            id="external-account-no-caller-principal",
        ),
        pytest.param(
            Caller.EXTERNAL,
            _PUBLISH_PRINCIPAL,
            _CALLER_PRINCIPAL,
            "conversation:" + "0" * 32,
            {},
            id="external-not-a-website-caller",
        ),
        pytest.param(
            Caller.EXTERNAL,
            _PUBLISH_PRINCIPAL,
            _CALLER_PRINCIPAL,
            "user:" + "g" * 32,
            {},
            id="external-malformed-user-not-hex",
        ),
        pytest.param(
            Caller.EXTERNAL, _PUBLISH_PRINCIPAL, _CALLER_PRINCIPAL, None, {}, id="external-unnamed"
        ),
    ],
)
@pytest.mark.parametrize("call", ["create", "revise"])
async def test_a_component_write_names_whose_card_allowance_it_spends(
    call: str,
    caller: Caller,
    publish_principal: str | None,
    caller_principal: str | None,
    named: str | None,
    sent: dict[str, str],
) -> None:
    """dfo-apis spends a per-caller card allowance on a create or revise and
    exempts the publish principal. Only a first-party write carries it. An
    external write names the website's caller beside the caller principal, or
    nothing, so dfo-apis counts it against this service's address."""
    requests, handler = _counting_handler(httpx2.Response(200, json=WRITE_BODY))
    settings = _settings(
        datasets_first_party_principal=publish_principal, dfo_caller_principal=caller_principal
    )

    mcp_request = Request({"type": "http", "headers": [(b"user-agent", _MCP_USER_AGENT.encode())]})
    with (
        set_http_request(mcp_request),
        supplied_caller(named) if named is not None else contextlib.nullcontext(),
    ):
        async with _assembler(handler, settings=settings) as assembler:
            if call == "create":
                reply = await assembler.create_component(intent=INTENT, caller=caller)
            else:
                reply = await assembler.revise_component(
                    component_id="cmp_1",
                    patch={"title": "New"},
                    write_token=WRITE_TOKEN,
                    caller=caller,
                )

    assert isinstance(reply, WriteReply)
    allowance_headers = (
        PRINCIPAL_HEADER,
        CALLER_PRINCIPAL_HEADER,
        CALLER_HEADER,
        SURFACE_HEADER,
        USER_AGENT_HEADER,
        MCP_CLIENT_HEADER,
    )
    assert {
        name: requests[0].headers[name] for name in allowance_headers if name in requests[0].headers
    } == sent


async def test_an_over_ceiling_result_keeps_the_advice_and_no_retry_merges_the_ceiling() -> None:
    """apis' advice stays display text in the message and `_meta.advice`; the ceiling's
    kind, cap and count ride in `_meta.ceiling`, outside the envelope `fix` and the
    `values` a retry merges into its arguments."""
    problem = {
        "code": "over_ceiling",
        "retryable": False,
        "detail": "apis wording",
        "ceiling_kind": "rows",
        "cap": 250_000,
        "count": 300_000,
        "constraint_id": "frame_rows",
    }
    async with _assembler(lambda request: httpx2.Response(200, json={})) as assembler:
        refused = assembler._refusal(
            assembler._to_platform_error(httpx2.Response(422, json=problem))
        )

    result = tools._refusal_result(refused, tool="describe_frame")
    assert result.structured_content is not None
    assert result.meta is not None
    meta = result.meta[REFUSAL_META_KEY]
    assert result.structured_content["code"] == "over_ceiling"
    assert result.structured_content["fix"] == {}
    assert "'frame_rows'" in result.structured_content["message"]
    assert meta["advice"] == "violates constraint 'frame_rows'"
    assert meta["values"] is None
    assert meta["ceiling"] == {"kind": "rows", "cap": 250_000, "count": 300_000}


async def test_ceiling_members_are_read_only_from_an_over_ceiling_problem() -> None:
    async with _assembler(lambda request: httpx2.Response(200, json={})) as assembler:
        problem = {"retryable": False, "ceiling_kind": "rows", "cap": 5, "count": 9}
        other = assembler._to_platform_error(
            httpx2.Response(422, json={"code": "binding_invalid", **problem})
        )
        ceiling = assembler._to_platform_error(
            httpx2.Response(422, json={"code": "over_ceiling", **problem})
        )

    assert (other.ceiling_kind, other.cap, other.count) == (None, None, None)
    assert (ceiling.ceiling_kind, ceiling.cap, ceiling.count) == ("rows", 5, 9)


async def test_get_component_builds_the_path_and_forwards_revision() -> None:
    requests, handler = _counting_handler(
        httpx2.Response(200, json={"component_id": "cmp_1", "revision": 3, "intent": {}})
    )

    async with _assembler(handler) as assembler:
        document = await assembler.get_component(component_id="cmp_1", revision=3)

    assert not isinstance(document, Refusal)
    request = requests[0]
    assert request.method == "GET"
    assert request.url.path == "/api/presentation/components/cmp_1"
    assert dict(request.url.params) == {"revision": "3"}


async def test_get_component_forwards_the_resolved_payload_unread() -> None:
    body = {"component_id": "cmp_1", "revision": 1, "resolved_payload": ENVELOPE}
    requests, handler = _counting_handler(httpx2.Response(200, json=body))

    async with _assembler(handler) as assembler:
        document = await assembler.get_component(component_id="cmp_1")

    assert document == body
    assert dict(requests[0].url.params) == {}


async def test_release_returns_the_whole_document() -> None:
    requests, handler = _counting_handler(httpx2.Response(200, json=WRITE_BODY))

    async with _assembler(handler) as assembler:
        document = await assembler.release()

    assert document == WRITE_BODY
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/api/presentation/release"


_CATALOGUE = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "release.json").read_text(encoding="utf-8")
)


async def test_v2_release_reads_the_first_party_catalogue() -> None:
    check_body("PresentationCatalogue", _CATALOGUE)
    requests, handler = _counting_handler(httpx2.Response(200, json=_CATALOGUE))
    settings = Settings(
        v2_presentation_enabled=True, live_refresh_principal=SecretStr(_LIVE_PRINCIPAL)
    )

    async with _assembler(handler, settings=settings) as assembler:
        document = await assembler.release()

    assert document == _CATALOGUE
    (request,) = requests
    assert request.method == "GET"
    assert request.url.path == "/internal/presentation/catalogue"
    assert not request.url.query
    assert request.headers[PRINCIPAL_HEADER] == _LIVE_PRINCIPAL


async def test_v2_release_fails_closed_when_the_catalogue_is_not_an_object() -> None:
    requests, handler = _counting_handler(
        off_contract(
            httpx2.Response(200, json=[_CATALOGUE]),
            reason="a catalogue that is no object, which the client must refuse",
        )
    )
    settings = Settings(
        v2_presentation_enabled=True, live_refresh_principal=SecretStr(_LIVE_PRINCIPAL)
    )

    async with _assembler(handler, settings=settings) as assembler:
        with pytest.raises(PlatformError, match="code=response_invalid"):
            await assembler.release()

    assert [request.url.path for request in requests] == ["/internal/presentation/catalogue"]


_CHANGED = [{"field": "title", "prior": "Aid", "new": "Health aid", "disclosed": True}]
_LOGGED_TWICE = [("2026.9.0", "2026.8.0"), ("2026.10.0", "2026.8.0")]


@pytest.mark.parametrize(
    ("write", "body", "logged"),
    [
        pytest.param("create", {}, _LOGGED_TWICE, id="create"),
        pytest.param("revise", {"changed": _CHANGED}, _LOGGED_TWICE, id="minted-revise"),
        # A revise that changed nothing answers with the stored revision, under the
        # release that minted it.
        pytest.param("revise", {"changed": []}, [], id="no-op-revise"),
        pytest.param("create", {"catalog_version": None}, [], id="no-catalog-version"),
    ],
)
async def test_a_write_minted_under_another_catalog_version_logs_an_error_once_per_value(
    caplog: pytest.LogCaptureFixture,
    write: str,
    body: dict[str, Any],
    logged: list[tuple[str, str]],
) -> None:
    """The harness holds the limits of the release it admitted at startup, so a write the
    platform mints under another release logs, once for each version it names. A reply
    that minted nothing, or names no version, logs nothing."""
    versions = iter(["2026.8.0", "2026.9.0", "2026.9.0", "2026.10.0", "2026.8.0"])

    def handler(request: httpx2.Request) -> httpx2.Response:
        reply = WRITE_BODY | {"catalog_version": next(versions)} | body
        if reply["catalog_version"] is None:
            del reply["catalog_version"]
        return httpx2.Response(200, json=reply)

    limits = ChartLimits(
        line_chart_series=8, series_per_component=24, table_rows=2000, points_per_series=500
    )
    caplog.set_level(logging.DEBUG, logger=client.__name__)
    async with _assembler(handler) as assembler:
        set_assembler(assembler, AdmittedRelease(catalog_version="2026.8.0", limits=limits))
        try:
            for _ in range(5):
                if write == "create":
                    reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)
                else:
                    reply = await assembler.revise_component(
                        component_id="cmp_1",
                        patch={"title": "Health aid"},
                        write_token=WRITE_TOKEN,
                        caller=Caller.FIRST_PARTY,
                    )
                assert isinstance(reply, WriteReply)
        finally:
            set_assembler(None)

    records = [r for r in caplog.records if r.name == "presentation_mcp.assembler.client"]
    assert [(r.levelno, r.args) for r in records] == [(logging.ERROR, args) for args in logged]


# --- identity headers ------------------------------------------------------


async def test_no_session_header_goes_to_the_platform() -> None:
    """The component id and its write token are the grants, so no call
    carries a session, and only the revise carries the token."""
    requests, handler = _counting_handler(httpx2.Response(200, json=WRITE_BODY))

    async with _assembler(handler) as assembler:
        await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)
        await assembler.revise_component(
            component_id="cmp_1", patch={}, write_token=WRITE_TOKEN, caller=Caller.EXTERNAL
        )
        await assembler.get_frame_view(frame_ref=FRAME_REF)
        await assembler.get_component(component_id="cmp_1")
        await assembler.release()

    assert len(requests) == 5
    for request in requests:
        assert not any("session" in key.lower() for key in request.headers)
    assert [WRITE_TOKEN_HEADER in request.headers for request in requests] == [
        False,
        True,
        False,
        False,
        False,
    ]


async def test_a_first_party_write_sends_no_caller() -> None:
    """The caller kind stays local, and a first-party write names no caller."""
    requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY))

    async with _assembler(handler) as assembler:
        await assembler.create_component(intent=INTENT, caller=Caller.FIRST_PARTY)

    request = requests[0]
    assert "caller" not in json.loads(request.content)
    assert not any("caller" in key.lower() for key in request.headers)


async def test_published_component_sends_the_same_workload_id_token_beside_its_secret() -> None:
    requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY))

    async def cloud_run_auth() -> Mapping[str, str]:
        return {TOKEN_HEADER: "Bearer workload.email.signature"}

    async with PlatformAssembler(
        settings=_settings(), auth=cloud_run_auth, transport=StubTransport(handler, apis=_APIS)
    ) as assembler:
        await assembler.create_component(intent=INTENT, caller=Caller.FIRST_PARTY)
        await assembler.get_component(component_id="cmp_1")

    assert requests[0].headers[PRINCIPAL_HEADER]
    assert requests[0].headers[SERVICE_TOKEN_HEADER] == "workload.email.signature"
    assert requests[0].headers[TOKEN_HEADER] == "Bearer workload.email.signature"
    assert SERVICE_TOKEN_HEADER not in requests[1].headers


async def test_a_first_party_read_keeps_authorization_for_the_visitor() -> None:
    """On `/internal/` an auth hook's `Authorization` moves to the Cloud Run header, as on
    `/v2`, so the visitor's token in `Authorization` reaches dfo-apis beside the principal
    and the workload's service-token proof."""
    requests, handler = _counting_handler(httpx2.Response(200, json=_CATALOGUE))

    async def auth() -> Mapping[str, str]:
        return {"Authorization": "Bearer workload.email.signature"}

    async with PlatformAssembler(
        settings=_settings(), auth=auth, transport=StubTransport(handler, apis=_APIS)
    ) as assembler:
        await assembler.request(
            "GET",
            "/internal/presentation/catalogue",
            route="/internal/presentation/catalogue",
            headers={"Authorization": "Bearer visitor"},
        )

    (request,) = requests
    assert request.headers["authorization"] == "Bearer visitor"
    assert request.headers[TOKEN_HEADER] == "Bearer workload.email.signature"
    assert request.headers[SERVICE_TOKEN_HEADER] == "workload.email.signature"
    assert request.headers[PRINCIPAL_HEADER] == _LIVE_PRINCIPAL


# --- WriteReply mapping ------------------------------------------------------


async def test_write_reply_maps_and_drops_composition_and_affordance_fields() -> None:
    _requests, handler = _counting_handler(
        httpx2.Response(
            201,
            json=WRITE_BODY
            | {"changed": [{"field": "title", "prior": "Old", "new": "New"}, {"field": "select"}]},
        )
    )

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, WriteReply)
    assert reply.component_id == "cmp_1"
    assert reply.revision == 1
    assert reply.fact_summary == {"recipient": "country/ETH"}
    assert reply.changed == (
        {"field": "title", "prior": "Old", "new": "New"},
        {"field": "select"},
    )
    assert "affordance" not in dataclasses.asdict(reply)
    field_names = {f.name for f in dataclasses.fields(WriteReply)}
    assert "catalog_version" not in field_names
    assert "composition_id" not in field_names
    assert "composition_revision" not in field_names
    assert "affordance" not in field_names


@pytest.mark.parametrize(
    ("sent", "kept"),
    [
        (
            {
                "period_mode": "rolling",
                "period_start": "2020",
                "period_end": "2024",
                "latest_periods": 5,
                "period_grain": "year",
            },
            {
                "period_mode": "rolling",
                "period_start": "2020",
                "period_end": "2024",
                "latest_periods": 5,
                "period_grain": "year",
            },
        ),
        (
            {"period_mode": "fixed", "latest_periods": None, "period_grain": None},
            {"period_mode": "fixed", "latest_periods": None, "period_grain": None},
        ),
        (
            {"period_start": "2020", "period_end": None},
            {"period_start": None, "period_end": None},
        ),
        ({}, {"period_mode": None, "latest_periods": None, "period_grain": None}),
        (
            {"period_mode": "sliding", "latest_periods": 0, "period_grain": "quarter"},
            {"period_mode": None, "latest_periods": None, "period_grain": None},
        ),
        (
            {"period_mode": "rolling", "latest_periods": True, "period_grain": "month"},
            {"period_mode": "rolling", "latest_periods": None, "period_grain": "month"},
        ),
        (
            {"latest_periods": "5", "period_grain": 1},
            {"period_mode": None, "latest_periods": None, "period_grain": None},
        ),
    ],
    ids=[
        "rolling",
        "fixed",
        "one-sided-window",
        "absent",
        "unknown-values",
        "bool-count",
        "wrong-types",
    ],
)
async def test_write_reply_keeps_only_the_period_members_it_knows(
    sent: dict[str, object], kept: dict[str, object]
) -> None:
    _requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY | sent))

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, WriteReply)
    assert {key: getattr(reply, key) for key in kept} == kept


async def test_write_reply_keeps_the_resolved_payload_verbatim() -> None:
    _requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY))

    async with _assembler(handler) as assembler:
        created = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)
        revised = await assembler.revise_component(
            component_id="cmp_1",
            patch={"title": "New"},
            write_token=WRITE_TOKEN,
            caller=Caller.EXTERNAL,
        )

    assert isinstance(created, WriteReply)
    assert isinstance(revised, WriteReply)
    assert created.resolved_payload == ENVELOPE
    assert revised.resolved_payload == ENVELOPE


async def test_write_reply_without_a_resolved_payload_carries_none() -> None:
    body = {k: v for k, v in WRITE_BODY.items() if k != "resolved_payload"}
    _requests, handler = _counting_handler(httpx2.Response(201, json=body))

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, WriteReply)
    assert reply.resolved_payload is None


# --- Refusal translation -----------------------------------------------------


async def test_retryable_problem_composes_a_retry_mode_from_the_cached_release_table() -> None:
    release_body = {"retry_modes": {"binding_invalid": "correct_and_retry"}}
    responses = iter(
        [
            httpx2.Response(200, json=release_body),
            httpx2.Response(400, content=_problem_body(code="binding_invalid", retryable=True)),
        ]
    )

    def handler(_request: httpx2.Request) -> httpx2.Response:
        return next(responses)

    async with _assembler(handler) as assembler:
        await assembler.release()
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.error == "binding_invalid"
    assert reply.retry == RetryMode.CORRECT_AND_RETRY
    assert reply.detail == "because"


async def test_a_platform_refusal_leaves_the_platforms_trace_id_out_of_the_reply_and_logs_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The platform's `trace_id` stays out of the refusal on the wire and lands
    in a warning with the error code. `asdict` with `None` dropped is the shape
    `harness.agents.host.answers.reply` puts on the wire."""
    body = json.dumps(
        {
            "code": "internal_error",
            "detail": "Internal error",
            "trace_id": "41d94ed2",
            "retryable": False,
        }
    ).encode()
    _requests, handler = _counting_handler(httpx2.Response(500, content=body))
    caplog.set_level(logging.WARNING, logger=client.__name__)

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, Refusal)
    assert reply.error == "internal_error"
    assert reply.retry == RetryMode.DO_NOT_RETRY
    wire = {key: value for key, value in dataclasses.asdict(reply).items() if value is not None}
    assert wire == {
        "error": "internal_error",
        "retry": RetryMode.DO_NOT_RETRY,
        "detail": "Internal error",
    }
    assert "41d94ed2" not in json.dumps(wire)
    [record] = [r for r in caplog.records if r.name == "presentation_mcp.assembler.client"]
    assert "41d94ed2" in record.getMessage()
    assert "internal_error" in record.getMessage()


@pytest.mark.parametrize(
    "trace_id",
    [
        pytest.param("", id="empty"),
        pytest.param(41, id="not-a-string"),
        pytest.param(None, id="null"),
    ],
)
async def test_a_platform_refusal_without_a_usable_trace_id_logs_nothing(
    trace_id: object, caplog: pytest.LogCaptureFixture
) -> None:
    body = _problem_body(code="binding_invalid", retryable=False, trace_id=trace_id)
    _requests, handler = _counting_handler(httpx2.Response(400, content=body))
    caplog.set_level(logging.WARNING, logger=client.__name__)

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert [r for r in caplog.records if r.name == "presentation_mcp.assembler.client"] == []


@pytest.mark.parametrize(
    ("problem", "retry", "warned"),
    [
        # The body states the mode for this occurrence, whatever `retryable` and the table say.
        pytest.param(
            {"code": "resource_exhausted", "retryable": False, "retry_mode": "correct_and_retry"},
            RetryMode.CORRECT_AND_RETRY,
            [],
            id="stated-correct-and-retry",
        ),
        pytest.param(
            {"code": "not_found", "retryable": False, "retry_mode": "do_not_retry"},
            RetryMode.DO_NOT_RETRY,
            [],
            id="stated-do-not-retry",
        ),
        # A platform that states no mode: `retryable` false is do_not_retry, whatever the
        # table says.
        pytest.param(
            {"code": "not_found", "retryable": False},
            RetryMode.DO_NOT_RETRY,
            [],
            id="unstated-not-retryable",
        ),
        # ... and `retryable` true takes the table's mode.
        pytest.param(
            {"code": "frame_unavailable", "retryable": True},
            RetryMode.REFRESH_THEN_RETRY,
            [],
            id="unstated-retryable",
        ),
        # A mode this client does not know falls back the same way.
        pytest.param(
            {"code": "not_found", "retryable": False, "retry_mode": "retry_someday"},
            RetryMode.DO_NOT_RETRY,
            [("retry_someday", "not_found")],
            id="unknown-stated-mode",
        ),
    ],
)
async def test_a_refusal_takes_the_problems_retry_mode_else_retryable_and_the_table(
    problem: dict[str, object],
    retry: RetryMode,
    warned: list[tuple[str, str]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    release_body = {
        "retry_modes": {"not_found": "correct_and_retry", "frame_unavailable": "refresh_then_retry"}
    }
    code = str(problem.pop("code"))
    retryable = bool(problem.pop("retryable"))
    responses = iter(
        [
            httpx2.Response(200, json=release_body),
            httpx2.Response(404, content=_problem_body(code=code, retryable=retryable, **problem)),
        ]
    )

    def handler(_request: httpx2.Request) -> httpx2.Response:
        return next(responses)

    caplog.set_level(logging.WARNING, logger=client.__name__)

    async with _assembler(handler) as assembler:
        await assembler.release()
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.retry == retry
    # Only a mode this client does not know is logged, as a warning naming it and the code.
    assert [
        record.args
        for record in caplog.records
        if record.name == client.__name__
        and record.levelno == logging.WARNING
        and "retry_mode" in record.msg
    ] == warned


async def test_unknown_code_falls_back_to_retry_after_delay() -> None:
    _requests, handler = _counting_handler(
        httpx2.Response(503, content=_problem_body(code="service_unavailable", retryable=True))
    )

    async with _assembler(handler) as assembler:
        # No release() call: the retry-mode table stays empty.
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.error == "service_unavailable"
    assert reply.retry == RetryMode.RETRY_AFTER_DELAY


async def test_unparseable_5xx_refuses_transient_unavailable() -> None:
    _requests, handler = _counting_handler(httpx2.Response(500, content=b"<html>oops</html>"))
    settings = _settings(upstream_max_attempts=1)

    async with _assembler(handler, settings=settings) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.error == "transient_unavailable"
    assert reply.retry == RetryMode.RETRY_AFTER_DELAY


async def test_unparseable_4xx_refuses_request_invalid() -> None:
    _requests, handler = _counting_handler(httpx2.Response(400, content=b"plain text"))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.error == "request_invalid"
    assert reply.retry == RetryMode.DO_NOT_RETRY


async def test_unclassified_sub_500_status_detail_carries_no_status_code() -> None:
    """`_refusal`'s no-problem-body branch keeps `detail` free of the
    numeric status code. `detail` carries prose for an integrator to read.
    """
    _requests, handler = _counting_handler(httpx2.Response(307))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.error == "request_invalid"
    assert not any(char.isdigit() for char in reply.detail)


async def test_unclassified_500_or_more_status_detail_carries_no_status_code() -> None:
    settings = _settings(upstream_max_attempts=1)
    _requests, handler = _counting_handler(httpx2.Response(503))

    async with _assembler(handler, settings=settings) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.error == "transient_unavailable"
    assert not any(char.isdigit() for char in reply.detail)


async def test_fix_renders_alternatives_issues_constraint_and_truncation() -> None:
    problem = _problem_body(
        code="binding_invalid",
        retryable=True,
        constraint_id="log_scale_requires_positive_values",
        alternatives=[
            {"ref": "country/USA", "label": "United States"},
            {"ref": "country/COD", "label": "country/COD"},
        ],
        issues=[
            {
                "axis": "recipient",
                "alternatives": [{"ref": "country/KEN", "label": "Kenya"}],
            }
        ],
        truncated=True,
    )
    _requests, handler = _counting_handler(httpx2.Response(400, content=problem))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.fix is not None
    assert "log_scale_requires_positive_values" in reply.fix
    # A retry's select names refs, so each value carries its ref beside a
    # label that differs from it.
    assert "United States (country/USA), country/COD" in reply.fix
    assert "recipient: Kenya (country/KEN)" in reply.fix
    assert "more values exist" in reply.fix


async def test_issues_render_their_own_truncation_independent_of_the_top_level_flag() -> None:
    problem = _problem_body(
        code="binding_invalid",
        retryable=True,
        truncated=False,
        issues=[
            {
                "axis": "recipient",
                "alternatives": [{"ref": "country/KEN", "label": "country/KEN"}],
                "truncated": True,
            },
            {
                "axis": "prices",
                "alternatives": [{"ref": "constant", "label": "constant"}],
                "truncated": False,
            },
        ],
    )
    _requests, handler = _counting_handler(httpx2.Response(400, content=problem))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.fix is not None
    recipient_part, prices_part = (part.strip() for part in reply.fix.split(";"))
    assert "recipient" in recipient_part and "more values exist" in recipient_part
    assert "prices" in prices_part and "more values exist" not in prices_part


async def test_pointer_passes_through_unrepaired() -> None:
    problem = _problem_body(code="binding_invalid", retryable=True, pointer="/select/recipient")
    _requests, handler = _counting_handler(httpx2.Response(400, content=problem))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.pointer == "/select/recipient"


# The body dfo-apis' components door answers for a table of 20 series over 240
# months, read from its `POST /api/presentation/components` (spec-kit 45e8bc1).
_TABLE_ROWS_PROBLEM = {
    "title": "Resource Exhausted",
    "status": 400,
    "detail": (
        "selection resolves to 20 series x 240 periods = 4800 rows, over the maximum of 2000; "
        "bind the select to at most 8 series over these periods, or narrow the window to at "
        "most 100 periods"
    ),
    "pointer": "/select",
    "limit_name": "MAX_TABLE_ROWS",
    "retry_mode": "correct_and_retry",
    "trace_id": "e066941a9a9342559b035104fadaa3ba",
    "capability_version": "pres_690dba17a75b1f97",
}


@pytest.mark.parametrize(
    ("code", "extra", "limit_name", "retry"),
    [
        (
            "resource_exhausted",
            {"limit_name": "MAX_LINE_CHART_SERIES"},
            "MAX_LINE_CHART_SERIES",
            RetryMode.DO_NOT_RETRY,
        ),
        ("resource_exhausted", _TABLE_ROWS_PROBLEM, "MAX_TABLE_ROWS", RetryMode.CORRECT_AND_RETRY),
        ("schema_invalid", {"pointer": "/select"}, None, RetryMode.DO_NOT_RETRY),
    ],
    # The first body comes from a platform that states no retry_mode.
    ids=["line-chart-series-no-stated-mode", "dfo-apis-table-rows", "another-code"],
)
async def test_a_create_refused_for_a_limit_carries_the_limit_its_body_names(
    code: str, extra: dict[str, object], limit_name: str | None, retry: RetryMode
) -> None:
    problem = _problem_body(code=code, retryable=False, **extra)
    _requests, handler = _counting_handler(httpx2.Response(400, content=problem))

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, Refusal)
    assert (reply.limit_name, reply.retry) == (limit_name, retry)


# --- local refusal: malformed route segments ---------------------------------


async def test_a_bare_ops_id_refuses_frame_ref_incomplete_without_a_call() -> None:
    """An ops_ frame_ref with no content_version, to describe_frame or in a
    create's intent, refuses before any request, since the platform resolves only
    a spec_ id passed alone."""
    calls, handler = _counting_handler(httpx2.Response(200, json={}))
    intent = {"type": "line_chart", "frame_ref": {"spec_id": "ops_1"}, "select": {}}

    async with _assembler(handler) as assembler:
        replies = [
            await assembler.get_frame_view(frame_ref={"spec_id": "ops_1"}),
            await assembler.create_component(intent=intent, caller=Caller.EXTERNAL),
        ]

    for reply in replies:
        assert isinstance(reply, Refusal)
        assert reply.error == "frame_ref_incomplete"
        assert reply.retry == RetryMode.CORRECT_AND_RETRY
        assert reply.pointer == "/frame_ref/content_version"
    assert calls == []


def test_a_bare_ops_id_is_echoed_capped() -> None:
    detail = refusals.frame_ref_incomplete("ops_" + "x" * 5000).detail

    assert "...(truncated)" in detail
    assert len(detail) < 500


BARE_SPEC_ID = "spec_" + "0123456789abcdef" * 2


async def test_get_frame_view_reads_a_bare_spec_id_from_its_newest_version() -> None:
    """A spec_ id alone goes to the newest-version route, with no publish, and
    the view names the content_version apis read."""
    body = {"spec_id": BARE_SPEC_ID, "content_version": "cv_9", "dimensions": {}}
    requests, handler = _counting_handler(httpx2.Response(200, json=body))

    async with _assembler(handler) as assembler:
        view = await assembler.get_frame_view(
            frame_ref={"spec_id": BARE_SPEC_ID}, dimension="recipient", query="ken"
        )

    assert view == body
    (request,) = requests
    assert request.method == "GET"
    assert request.url.path == f"/api/presentation/frames/{BARE_SPEC_ID}"
    assert dict(request.url.params) == {"dimension": "recipient", "query": "ken"}


class _UnwritableMintRecords(InMemoryMaterialisationStore):
    async def put_mint_record(self, record: MintRecord) -> None:
        raise OSError("store unreachable")


_NEWEST_REF = FrameRef(spec_id=_ROOT_REF.spec_id, content_version="cv_" + "9" * 32)


async def test_a_bare_read_keeps_its_view_when_its_record_cannot_be_written() -> None:
    set_store(_UnwritableMintRecords())
    body = {**_NEWEST_REF.model_dump(), "dimensions": {}}
    _requests, handler = _counting_handler(httpx2.Response(200, json=body))

    try:
        async with _assembler(handler) as assembler:
            view = await assembler.get_frame_view(frame_ref={"spec_id": _NEWEST_REF.spec_id})
    finally:
        set_store(None)

    assert view == body


async def test_get_frame_view_relays_a_bare_spec_ids_frame_unavailable() -> None:
    problem = _problem_body(code="frame_unavailable", retryable=False, status=404)
    _requests, handler = _counting_handler(httpx2.Response(404, content=problem))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_frame_view(frame_ref={"spec_id": BARE_SPEC_ID})

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry) == ("frame_unavailable", RetryMode.DO_NOT_RETRY)


async def test_create_component_forwards_a_bare_spec_id_unchanged() -> None:
    """The platform resolves a spec_ id passed alone and stores the pair, so
    the create carries the intent as sent and publishes nothing first."""
    requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY))
    intent = {**INTENT, "frame_ref": {"spec_id": BARE_SPEC_ID}}

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=intent, caller=Caller.EXTERNAL)

    assert isinstance(reply, WriteReply)
    (request,) = requests
    assert request.url.path == "/api/presentation/components"
    assert json.loads(request.content)["intent"] == intent


# apis' refusals of a pair it no longer holds, lost or expired (apis marks an
# expired frame retryable).
def _frame_unavailable(cause: str, *, retryable: bool = False) -> bytes:
    return _problem_body(
        code="frame_unavailable", retryable=retryable, status=404, cause={"code": cause}
    )


_VERSION_LOST = _frame_unavailable("unknown")
_FRAME_EXPIRED = _frame_unavailable("expired", retryable=True)
_LOST_BODIES = [
    pytest.param(_VERSION_LOST, id="lost"),
    pytest.param(_frame_unavailable("ops_unsupported", retryable=True), id="ops_unsupported"),
    pytest.param(_FRAME_EXPIRED, id="expired"),
]
# A `spec_` frame whose stored frame file expired beside a later file of its version.
_LOST_SPEC_BODIES = [
    *_LOST_BODIES,
    pytest.param(_frame_unavailable("missing_rendering"), id="missing_rendering"),
]


_DERIVED_PATH = f"/api/presentation/frames/{_DERIVED_REF.spec_id}/{_DERIVED_REF.content_version}"


@pytest.mark.parametrize("lost", _LOST_SPEC_BODIES)
@pytest.mark.parametrize(
    ("record", "pair_path"),
    [
        pytest.param(
            MintRecord(frame=_DERIVED_REF, dataset=_DERIVED_REF, options={}),
            _DERIVED_PATH,
            id="mint record of the default rendering",
        ),
        pytest.param(
            MintRecord(frame=_DERIVED_REF, dataset=_ROOT_REF, options={"columns": ["x"]}),
            f"/api/presentation/frames/{_ROOT_REF.spec_id}/{_ROOT_REF.content_version}",
            id="mint record whose dataset pair is lost",
        ),
    ],
)
async def test_get_frame_view_reads_a_lost_spec_pair_at_its_newest_version(
    materialisation_store: InMemoryMaterialisationStore,
    record: MintRecord,
    pair_path: str,
    lost: bytes,
) -> None:
    """With `rebuild_lost_frames`, a spec_ pair apis no longer holds is read
    through the newest-version route, and the view names the version asked
    for and the one read."""
    await materialisation_store.put_mint_record(record)
    body = {"spec_id": _DERIVED_REF.spec_id, "content_version": "cv_9", "dimensions": {}}
    requests, handler = _sequence_handler(
        httpx2.Response(404, content=lost), httpx2.Response(200, json=body)
    )

    async with _assembler(handler) as assembler:
        view = await assembler.get_frame_view(
            frame_ref=_DERIVED_REF.model_dump(), dimension="recipient", rebuild_lost_frames=True
        )

    assert not isinstance(view, Refusal)
    assert {k: v for k, v in view.items() if k != FRAME_NOTE_KEY} == body
    assert _DERIVED_REF.content_version in view[FRAME_NOTE_KEY]
    assert f"{_DERIVED_REF.spec_id}, cv_9" in view[FRAME_NOTE_KEY]
    assert [request.url.path for request in requests] == [
        pair_path,
        f"/api/presentation/frames/{_DERIVED_REF.spec_id}",
    ]
    assert all(dict(r.url.params) == {"dimension": "recipient"} for r in requests)


@pytest.mark.parametrize("lost", _LOST_SPEC_BODIES)
async def test_create_component_draws_a_lost_spec_pair_at_its_newest_version(
    materialisation_store: InMemoryMaterialisationStore, lost: bytes
) -> None:
    """With `rebuild_lost_frames`, a create whose spec_ pair apis no longer
    holds is sent again with the spec_id alone under the same write token,
    and the reply names both versions."""
    await materialisation_store.put_mint_record(
        MintRecord(frame=_DERIVED_REF, dataset=_DERIVED_REF, options={})
    )
    envelope = {
        **ENVELOPE,
        "provenance": {"inputs": [{"spec_id": _DERIVED_REF.spec_id, "content_version": "cv_9"}]},
    }
    requests, handler = _sequence_handler(
        httpx2.Response(404, content=lost),
        httpx2.Response(201, json={**WRITE_BODY, "resolved_payload": envelope}),
    )
    intent = {**INTENT, "frame_ref": _DERIVED_REF.model_dump()}

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(
            intent=intent, caller=Caller.EXTERNAL, rebuild_lost_frames=True
        )

    assert isinstance(reply, WriteReply)
    first, second = (json.loads(request.content) for request in requests)
    assert first["intent"] == intent
    assert second["intent"] == {**INTENT, "frame_ref": {"spec_id": _DERIVED_REF.spec_id}}
    assert second["write_token"] == first["write_token"]
    assert reply.frame_note is not None
    assert _DERIVED_REF.content_version in reply.frame_note
    assert f"{_DERIVED_REF.spec_id}, cv_9" in reply.frame_note


async def _lost_spec_reply(call: str) -> tuple[Mapping[str, Any] | WriteReply | Refusal, int]:
    """`call` with `rebuild_lost_frames` on `_DERIVED_REF`, which apis refuses as lost,
    and how many requests reached apis."""
    requests, handler = _counting_handler(httpx2.Response(404, content=_VERSION_LOST))
    async with _assembler(handler) as assembler:
        if call == "get_frame_view":
            reply = await assembler.get_frame_view(
                frame_ref=_DERIVED_REF.model_dump(), rebuild_lost_frames=True
            )
        else:
            reply = await assembler.create_component(
                intent={**INTENT, "frame_ref": _DERIVED_REF.model_dump()},
                caller=Caller.EXTERNAL,
                rebuild_lost_frames=True,
            )
    return reply, len(requests)


@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
async def test_a_spec_pair_with_an_option_no_read_carries_refuses_before_the_platform(
    materialisation_store: InMemoryMaterialisationStore, call: str
) -> None:
    """The platform holds the record's dataset pair in its own rendering, which is not
    the frame's, so the frame refuses before the platform is sent anything."""
    await materialisation_store.put_mint_record(
        MintRecord(frame=_DERIVED_REF, dataset=_DERIVED_REF, options={"currency": "EUR"})
    )

    reply, requests = await _lost_spec_reply(call)

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry) == ("rendering_not_recorded", RetryMode.CORRECT_AND_RETRY)
    assert "get_data" in str(reply.fix)
    # The detail names the option the record holds.
    assert "currency" in reply.detail
    assert requests == 0


_REFRESH_PATH = "/api/datasets/frames/refresh"
_MOVED_REF = FrameRef(spec_id=_ROOT_REF.spec_id, content_version="cv_" + "8" * 32)


def _moved_frame(options: Mapping[str, Any]) -> FrameRef:
    """The pair `get_data` names the rendering `options` of `_MOVED_REF` by."""
    return frame_ref_for(
        **_MOVED_REF.model_dump(),
        columns=tuple(options.get("columns") or ()),
        groupby=options.get("groupby"),
        without_party_totals=options.get("without_party_totals") is True,
    )


async def _rebuilt_spec(
    call: str,
    refresh: Handler,
    *,
    lost: bytes = _VERSION_LOST,
    settings: Settings | None = None,
) -> tuple[Mapping[str, Any] | WriteReply | Refusal, list[httpx2.Request]]:
    """`call` with `rebuild_lost_frames` on `_DERIVED_REF`: apis refuses the first request
    as `lost`, `refresh` answers the refresh route, and any other request succeeds."""
    requests: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx2.Response(404, content=lost)
        if request.url.path == _REFRESH_PATH:
            answer = refresh(request)
            return answer if isinstance(answer, httpx2.Response) else await answer
        if request.method == "POST":
            return httpx2.Response(201, json=WRITE_BODY)
        return httpx2.Response(200, json={"dimensions": {}})

    async with _assembler(handler, settings=settings, sleep=_no_sleep) as assembler:
        if call == "get_frame_view":
            reply = await assembler.get_frame_view(
                frame_ref=_DERIVED_REF.model_dump(), rebuild_lost_frames=True
            )
        else:
            reply = await assembler.create_component(
                intent={**INTENT, "frame_ref": _DERIVED_REF.model_dump()},
                caller=Caller.EXTERNAL,
                rebuild_lost_frames=True,
            )
    return reply, requests


async def _no_sleep(_seconds: float) -> None:
    return None


def _refresh_answers(response: httpx2.Response) -> Handler:
    return lambda _request: response


def _refreshed_pair(status: str, pair: FrameRef) -> Handler:
    return _refresh_answers(
        httpx2.Response(200, json={"status": status, "frame": pair.model_dump()})
    )


@pytest.mark.parametrize("lost", _LOST_SPEC_BODIES)
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    ("status", "answered"),
    [
        pytest.param("current", _ROOT_REF, id="current"),
        pytest.param("moved", _MOVED_REF, id="moved"),
    ],
)
@pytest.mark.parametrize(
    ("record", "sent"),
    [
        pytest.param(None, _DERIVED_REF, id="no mint record"),
        pytest.param(
            MintRecord(
                frame=_DERIVED_REF, dataset=_ROOT_REF, options={"groupby": {"by": ["stat_var"]}}
            ),
            _ROOT_REF,
            id="summed",
        ),
        pytest.param(
            MintRecord(
                frame=_DERIVED_REF, dataset=_ROOT_REF, options={"without_party_totals": True}
            ),
            _ROOT_REF,
            id="party totals cut",
        ),
    ],
)
async def test_a_lost_spec_pair_a_bare_read_would_not_stand_for_is_refreshed(
    materialisation_store: InMemoryMaterialisationStore,
    record: MintRecord | None,
    sent: FrameRef,
    status: str,
    answered: FrameRef,
    call: str,
    lost: bytes,
) -> None:
    """The refresh route gets the pair apis holds, under the live-refresh principal, and
    the frame is read at the pair it answers. Only a moved frame earns a note."""
    if record is not None:
        await materialisation_store.put_mint_record(record)

    reply, requests = await _rebuilt_spec(call, _refreshed_pair(status, answered), lost=lost)

    assert not isinstance(reply, Refusal)
    _refused, refresh, rebuilt = requests
    assert refresh.url.path == _REFRESH_PATH
    assert json.loads(refresh.content) == sent.model_dump()
    assert refresh.headers[PRINCIPAL_HEADER] == _LIVE_PRINCIPAL
    if call == "get_frame_view":
        assert rebuilt.url.path == (
            f"/api/presentation/frames/{answered.spec_id}/{answered.content_version}"
        )
        note = reply.get(FRAME_NOTE_KEY)
    else:
        assert isinstance(reply, WriteReply)
        assert json.loads(rebuilt.content)["intent"]["frame_ref"] == answered.model_dump()
        note = reply.frame_note
    if status == "current":
        assert note is None
    else:
        named = _moved_frame(record.options) if record is not None else _MOVED_REF
        assert _DERIVED_REF.content_version in note
        assert f"{named.spec_id}, {named.content_version}" in note


@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"groupby": {"by": ["stat_var"]}}, id="summed"),
        pytest.param({"without_party_totals": True}, id="party totals cut"),
        pytest.param(
            {"without_party_totals": True, "columns": list(KIND_COLUMNS)}, id="cut with kinds"
        ),
    ],
)
async def test_a_moved_frame_is_named_apart_with_the_lost_frames_rendering(
    materialisation_store: InMemoryMaterialisationStore, options: dict[str, Any], call: str
) -> None:
    """The moved pair may be the raw head, the pair of the plain frame, so the rendering is
    recorded under the pair `get_data` names it by, and a plain record there stands."""
    plain = MintRecord(frame=_MOVED_REF, dataset=_MOVED_REF, options={})
    await materialisation_store.put_mint_record(plain)
    await materialisation_store.put_mint_record(
        MintRecord(
            frame=_DERIVED_REF,
            dataset=_ROOT_REF,
            options=options,
            scope={"provider": "country/GBR"},
            stat_var_count=2,
            enrichment_stamp="stamp_of_the_old_file",
            artifact_digest="sha256:" + "0" * 64,
        )
    )

    await _rebuilt_spec(call, _refreshed_pair("moved", _MOVED_REF))

    named = _moved_frame(options)
    assert named != _MOVED_REF
    assert await materialisation_store.get_mint_record(_MOVED_REF) == plain
    assert await materialisation_store.get_mint_record(named) == MintRecord(
        frame=named,
        dataset=_MOVED_REF,
        options=options,
        scope={"provider": "country/GBR"},
    )


@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    ("status", "options"),
    [
        pytest.param("current", {"groupby": {"by": ["stat_var"]}}, id="current"),
        pytest.param("moved", None, id="moved with no record"),
    ],
)
async def test_a_refreshed_pair_with_nothing_to_record_gets_no_record(
    materialisation_store: InMemoryMaterialisationStore,
    status: str,
    options: dict[str, Any] | None,
    call: str,
) -> None:
    if options is not None:
        await materialisation_store.put_mint_record(
            MintRecord(frame=_DERIVED_REF, dataset=_ROOT_REF, options=options)
        )
    answered = _ROOT_REF if status == "current" else _MOVED_REF

    await _rebuilt_spec(call, _refreshed_pair(status, answered))

    assert await materialisation_store.get_mint_record(answered) is None
    assert await materialisation_store.get_mint_record(_moved_frame(options or {})) is None


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
async def test_a_lost_spec_pair_whose_refresh_is_queued_refuses_with_its_delay(call: str) -> None:
    pending = httpx2.Response(
        200, json={"status": "pending", "operation_id": "op_1", "retry_after_s": 7.5}
    )

    reply, requests = await _rebuilt_spec(call, _refresh_answers(pending))

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry, reply.retry_after_s) == (
        "transient_unavailable",
        RetryMode.RETRY_AFTER_DELAY,
        7.5,
    )
    assert requests[-1].url.path == _REFRESH_PATH


def _refresh_refused(status: int, code: str, *, retryable: bool = False) -> Handler:
    problem = _problem_body(code=code, retryable=retryable, status=status)
    return _refresh_answers(httpx2.Response(status, content=problem))


def _refresh_unreachable(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("boom", request=request)


async def _refresh_hangs(_request: httpx2.Request) -> httpx2.Response:
    await asyncio.sleep(5)
    return httpx2.Response(200, json={})


_HUNG_REFRESH_SETTINGS = {"upstream_retry_budget_s": 0.01, "upstream_read_timeout_s": 0.01}


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    ("refresh", "settings"),
    [
        pytest.param(_refresh_unreachable, {}, id="transport failure"),
        pytest.param(_refresh_refused(503, "service_unavailable", retryable=True), {}, id="503"),
        pytest.param(_refresh_hangs, _HUNG_REFRESH_SETTINGS, id="over the call budget"),
    ],
)
async def test_a_lost_spec_pair_whose_refresh_fails_retryably_refuses_retryably(
    refresh: Handler, settings: dict[str, float], call: str
) -> None:
    reply, requests = await _rebuilt_spec(call, refresh, settings=_settings(**settings))

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry, reply.retry_after_s) == (
        "transient_unavailable",
        RetryMode.RETRY_AFTER_DELAY,
        DEFAULT_RETRY_AFTER_S,
    )
    assert requests[-1].url.path == _REFRESH_PATH


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    "refused",
    [
        pytest.param(_refresh_refused(404, "snapshot_not_found"), id="snapshot_not_found"),
        pytest.param(_refresh_refused(404, "spec_not_found"), id="spec_not_found"),
        pytest.param(_refresh_refused(422, "rendering_not_recorded"), id="rendering_not_recorded"),
        pytest.param(_refresh_refused(403, "refresh_not_permitted"), id="refresh_not_permitted"),
        pytest.param(_refresh_refused(500, "internal_error"), id="queued rebuild failed"),
    ],
)
async def test_a_lost_spec_pair_the_refresh_refuses_names_get_data(
    refused: Handler, call: str
) -> None:
    reply, requests = await _rebuilt_spec(call, refused)

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry) == ("rendering_not_recorded", RetryMode.CORRECT_AND_RETRY)
    assert "get_data" in str(reply.fix)
    assert len(requests) == 2


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
async def test_a_deployment_with_no_refresh_principal_refuses_before_the_route(call: str) -> None:
    reply, requests = await _rebuilt_spec(
        call,
        _refresh_refused(403, "refresh_not_permitted"),
        settings=_settings(live_refresh_principal=None),
    )

    assert isinstance(reply, Refusal)
    assert reply.error == "rendering_not_recorded"
    assert len(requests) == 1


def _lookup_answering(answer: Callable[[httpx2.Request], httpx2.Response]) -> list[str]:
    """Install a record lookup whose rendering name route answers with `answer`, and
    return the paths it is asked."""
    asked: list[str] = []

    def route(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        return answer(request)

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(route, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    return asked


def _lookup_problem(status: int, code: str) -> Callable[[httpx2.Request], httpx2.Response]:
    """A lookup whose version 1 renderings route answers `code`, over a pair that is no
    `/v2` version."""
    body = {"code": code, "retryable": False, "detail": code}

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/v2/"):
            return problem_response("version_unknown")
        return httpx2.Response(status, json=body)

    return answer


def _lookup_unreachable(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("refused", request=request)


def _v2_trace(ref: FrameRef, *, version: str | None) -> MaterialisationTrace:
    """The trace `get_data` stores with a frame it read from the `/v2` version `version`
    of `ref`'s dataset (`data_mcp.get_data.version_path`), which it keeps no mint record
    of."""
    return MaterialisationTrace(
        upstream_trace={},
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        dataset_content_version=version,
        v2_version=True,
    )


@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    ("trace", "sent"),
    [
        pytest.param(
            _v2_trace(_DERIVED_REF, version=_DERIVED_REF.content_version),
            _DERIVED_REF,
            id="canonical frame goes as given",
        ),
    ],
)
async def test_a_spec_pair_with_no_record_goes_as_its_stored_version_asking_dfo_apis_nothing(
    materialisation_store: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
    trace: MaterialisationTrace | None,
    sent: FrameRef,
) -> None:
    """A `spec_` pair the store keeps no mint record of was read from a `/v2` version,
    which the frame store's trace names as the frame's own pair, so the platform is sent
    that pair and dfo-apis' version 1 rendering name route is never asked."""

    async def held_trace(ref: FrameRef) -> MaterialisationTrace | None:
        return trace

    monkeypatch.setattr(materialisation_store, "get_trace", held_trace)
    asked = _lookup_answering(_lookup_unreachable)
    try:
        on_the_wire = await _frame_ref_on_the_wire(call, _DERIVED_REF)
    finally:
        set_record_lookup(None)

    assert (on_the_wire, asked) == (sent.model_dump(), [])


def _v2_lookup(version: httpx2.Response) -> Callable[[httpx2.Request], httpx2.Response]:
    """A lookup whose `/v2` version route answers `version` and whose version 1
    renderings route names nothing."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/v2/"):
            return version
        return httpx2.Response(404, json={"code": "snapshot_not_found", "retryable": False})

    return answer


_V2_VERSION_PATH = f"/v2/datasets/{_DERIVED_REF.spec_id}/versions/{_DERIVED_REF.content_version}"
_RENDERINGS_PATH = f"/api/datasets/{_DERIVED_REF.spec_id}/renderings/{_DERIVED_REF.content_version}"


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    ("version", "sent", "paths"),
    [
        pytest.param(
            httpx2.Response(
                200,
                json=version_facts(_ROOT_REF.spec_id, _ROOT_REF.content_version),
            ),
            _ROOT_REF,
            [_V2_VERSION_PATH],
            id="v2 version goes as itself",
        ),
        pytest.param(
            problem_response("version_unknown"),
            _DERIVED_REF,
            [_V2_VERSION_PATH, _RENDERINGS_PATH],
            id="no v2 version asks the version 1 name",
        ),
    ],
)
async def test_a_spec_pair_the_store_lost_is_asked_of_the_v2_version_route_first(
    call: str, version: httpx2.Response, sent: FrameRef, paths: list[str]
) -> None:
    """A `spec_` pair the store holds nothing for is read on dfo-apis' `/v2` version
    route first. A version it serves goes as that version's pair, and no version 1
    route is asked. Any other pair is asked of the version 1 rendering name route."""
    asked = _lookup_answering(_v2_lookup(version))
    try:
        on_the_wire = await _frame_ref_on_the_wire(call, _DERIVED_REF)
    finally:
        set_record_lookup(None)

    assert on_the_wire == sent.model_dump()
    assert asked[: len(paths)] == paths


@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
async def test_a_place_types_rendering_of_a_version_goes_as_the_version(
    materialisation_store: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
) -> None:
    """A frame `get_data` read with `place_types` is a rendering of its `/v2` version,
    which the trace names under another pair. It holds the version's rows, so the
    platform is sent the version's pair, the pair it holds the canonical frame under."""

    async def held_trace(ref: FrameRef) -> MaterialisationTrace | None:
        return _v2_trace(_DERIVED_REF, version=_ROOT_REF.content_version)

    monkeypatch.setattr(materialisation_store, "get_trace", held_trace)
    asked = _lookup_answering(_lookup_unreachable)
    try:
        on_the_wire = await _frame_ref_on_the_wire(call, _DERIVED_REF)
    finally:
        set_record_lookup(None)

    assert (on_the_wire, asked) == (_ROOT_REF.model_dump(), [])


@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
async def test_a_spec_pair_whose_frame_read_fails_refuses_retryably_unsent(
    materialisation_store: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
) -> None:
    """A store that failed the read of a frame with no record may serve it on a retry,
    so the call refuses retryably rather than send a pair the platform may not hold."""

    async def failing_get_trace(ref: FrameRef) -> MaterialisationTrace | None:
        raise OSError("storage unreachable")

    monkeypatch.setattr(materialisation_store, "get_trace", failing_get_trace)
    requests, handler = _counting_handler(httpx2.Response(200, json=WRITE_BODY))
    ref = _DERIVED_REF.model_dump()

    async with _assembler(handler) as assembler:
        if call == "get_frame_view":
            reply = await assembler.get_frame_view(frame_ref=ref)
        else:
            reply = await assembler.create_component(
                intent={"frame_ref": ref}, caller=Caller.EXTERNAL
            )

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry) == ("transient_unavailable", RetryMode.RETRY_AFTER_DELAY)
    assert requests == []


@pytest.mark.usefixtures("materialisation_store")
async def test_a_revise_sends_its_patch_frame_ref_as_given_with_no_lookup() -> None:
    """The platform refuses a patch naming `frame_ref` whatever pair it names, so a
    failed lookup must not stand in for that refusal."""
    asked = _lookup_answering(_lookup_unreachable)
    requests, handler = _counting_handler(httpx2.Response(200, json=WRITE_BODY))
    try:
        async with _assembler(handler) as assembler:
            await assembler.revise_component(
                component_id="cmp_1",
                patch={"frame_ref": _DERIVED_REF.model_dump()},
                write_token=WRITE_TOKEN,
                caller=Caller.EXTERNAL,
            )
    finally:
        set_record_lookup(None)

    assert asked == []
    assert json.loads(requests[0].content)["intent"]["frame_ref"] == _DERIVED_REF.model_dump()


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
async def test_a_lost_spec_pair_with_no_record_asks_dfo_apis_for_its_name(call: str) -> None:
    """The pair goes to the platform as given, which refuses it as lost, and the rebuild
    reads the verdict the send read. dfo-apis serves no `/v2` version and names no frame
    under the pair, the refresh route is asked for the pair and refuses it, and the
    frame refuses as one whose rendering no record states."""
    asked = _lookup_answering(_lookup_problem(404, "snapshot_not_found"))
    try:
        reply, requests = await _lost_spec_reply(call)
    finally:
        set_record_lookup(None)

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry, reply.retry_after_s) == (
        "rendering_not_recorded",
        RetryMode.CORRECT_AND_RETRY,
        None,
    )
    # The send the platform refuses and the refresh route's call.
    assert requests == 2
    assert set(asked) == {_V2_VERSION_PATH, _RENDERINGS_PATH}


@pytest.mark.usefixtures("materialisation_store")
async def test_create_component_without_rebuild_lost_frames_relays_frame_unavailable() -> None:
    requests, handler = _counting_handler(httpx2.Response(404, content=_VERSION_LOST))
    intent = {**INTENT, "frame_ref": _DERIVED_REF.model_dump()}

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=intent, caller=Caller.EXTERNAL)

    assert isinstance(reply, Refusal)
    assert reply.error == "frame_unavailable"
    (request,) = requests
    assert json.loads(request.content)["intent"] == intent


_LOST_OPS = FrameRef(spec_id="ops_" + "e" * 32, content_version="ocv_" + "e" * 32)
_REPLAYED_OPS = FrameRef(spec_id="ops_" + "f" * 32, content_version="ocv_" + "f" * 32)
_REPLAY_READY = httpx2.Response(
    200,
    json={
        "ref": {
            "members": [
                {
                    "spec": {"spec_id": _REPLAYED_OPS.spec_id},
                    "content_version": _REPLAYED_OPS.content_version,
                }
            ]
        }
    },
)


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    ("ref", "body"),
    [
        *(
            pytest.param(ref, body, id=f"{kind}-{cause}")
            for kind, ref in (("spec_", _DERIVED_REF), ("ops_", _LOST_OPS))
            for cause, body in (
                ("revoked", _frame_unavailable("revoked")),
                ("quarantined", _frame_unavailable("quarantined")),
                ("digest_mismatch", _frame_unavailable("digest_mismatch")),
                ("recipe_pending", _frame_unavailable("recipe_pending", retryable=True)),
                (
                    "no cause",
                    _problem_body(code="frame_unavailable", retryable=False, status=404),
                ),
            )
        ),
        pytest.param(_LOST_OPS, _frame_unavailable("missing_rendering"), id="ops_-over_row_bound"),
    ],
)
async def test_a_frame_the_platform_refuses_to_serve_stays_its_refusal(
    ref: FrameRef, body: bytes, call: str
) -> None:
    requests, handler = _counting_handler(httpx2.Response(404, content=body))

    async with _assembler(handler) as assembler:
        if call == "get_frame_view":
            reply = await assembler.get_frame_view(
                frame_ref=ref.model_dump(), rebuild_lost_frames=True
            )
        else:
            reply = await assembler.create_component(
                intent={**INTENT, "frame_ref": ref.model_dump()},
                caller=Caller.EXTERNAL,
                rebuild_lost_frames=True,
            )

    assert isinstance(reply, Refusal)
    assert reply.error == "frame_unavailable"
    assert len(requests) == 1


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize(
    ("status", "code", "retryable", "rebuild_lost_frames"),
    [
        pytest.param(404, "frame_unavailable", False, False, id="without rebuild_lost_frames"),
        pytest.param(503, "service_unavailable", True, True, id="503 service_unavailable"),
        pytest.param(404, "spec_not_found", False, True, id="another code"),
    ],
)
@pytest.mark.parametrize("ref", [_DERIVED_REF, _LOST_OPS], ids=["spec_", "ops_"])
async def test_get_frame_view_relays_a_refusal_it_does_not_rebuild(
    ref: FrameRef, status: int, code: str, retryable: bool, rebuild_lost_frames: bool
) -> None:
    problem = _problem_body(code=code, retryable=retryable, status=status)
    requests, handler = _counting_handler(httpx2.Response(status, content=problem))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_frame_view(
            frame_ref=ref.model_dump(), rebuild_lost_frames=rebuild_lost_frames
        )

    assert isinstance(reply, Refusal)
    assert reply.error == code
    assert {request.url.path for request in requests} == {
        f"/api/presentation/frames/{ref.spec_id}/{ref.content_version}"
    }


def _replaying_handler(
    replay: httpx2.Response, refused: httpx2.Response
) -> tuple[list[httpx2.Request], Handler]:
    """apis refusing `_LOST_OPS` with `refused`, answering its replay with
    `replay`, and holding the pair a replay computes."""
    requests: list[httpx2.Request] = []
    view = {**_REPLAYED_OPS.model_dump(), "dimensions": {}}

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.url.path == "/api/datasets/analysis":
            return replay
        lost = _LOST_OPS.content_version in (
            request.url.path if request.method == "GET" else request.content.decode()
        )
        if lost:
            return refused
        return (
            httpx2.Response(200, json=view)
            if request.method == "GET"
            else (httpx2.Response(201, json=WRITE_BODY))
        )

    return requests, handler


async def _rebuilt_ops(
    call: str, replay: httpx2.Response, lost: bytes = _VERSION_LOST
) -> tuple[Mapping[str, Any] | WriteReply | Refusal, list[httpx2.Request]]:
    """`call` with `rebuild_lost_frames` on `_LOST_OPS`, which apis refuses with
    the 404 problem `lost`, and the requests it made."""
    requests, handler = _replaying_handler(replay, httpx2.Response(404, content=lost))
    async with _assembler(handler) as assembler:
        if call == "get_frame_view":
            reply = await assembler.get_frame_view(
                frame_ref=_LOST_OPS.model_dump(), rebuild_lost_frames=True
            )
        else:
            reply = await assembler.create_component(
                intent={**INTENT, "frame_ref": _LOST_OPS.model_dump()},
                caller=Caller.EXTERNAL,
                rebuild_lost_frames=True,
            )
    return reply, requests


_STUDIO_CALLER = "conversation:" + "0" * 32
_STUDIO_TURN = "tr_" + "0" * 16


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize(
    ("headers", "sent"),
    [
        pytest.param(
            [(CALLER_HEADER, _STUDIO_CALLER), (TURN_HEADER, _STUDIO_TURN)],
            {
                CALLER_PRINCIPAL_HEADER: _CALLER_PRINCIPAL,
                CALLER_HEADER: _STUDIO_CALLER,
                TURN_HEADER: _STUDIO_TURN,
            },
            id="studio",
        ),
        pytest.param(
            [(CALLER_HEADER, _ADDRESS_CALLER), ("user-agent", _MCP_USER_AGENT)],
            {
                CALLER_PRINCIPAL_HEADER: _CALLER_PRINCIPAL,
                CALLER_HEADER: _ADDRESS_CALLER,
                SURFACE_HEADER: MCP_SURFACE,
                USER_AGENT_HEADER: _MCP_USER_AGENT,
            },
            id="mcp-client",
        ),
    ],
)
async def test_a_frame_replay_names_the_caller_and_turn_to_the_analysis_door(
    headers: list[tuple[str, str]], sent: dict[str, str]
) -> None:
    """The analysis door logs a delivery for the replay, so it names the caller and
    turn as every other analysis call does, a Studio conversation's included."""
    requests, handler = _replaying_handler(
        _REPLAY_READY, httpx2.Response(404, content=_VERSION_LOST)
    )
    mcp_request = Request(
        {"type": "http", "headers": [(k.encode(), v.encode()) for k, v in headers]}
    )
    identity = (CALLER_PRINCIPAL_HEADER, CALLER_HEADER, TURN_HEADER, SURFACE_HEADER)
    identity += (USER_AGENT_HEADER, MCP_CLIENT_HEADER)

    with set_http_request(mcp_request):
        async with _assembler(
            handler, settings=_settings(dfo_caller_principal=_CALLER_PRINCIPAL)
        ) as assembler:
            reply = await assembler.get_frame_view(
                frame_ref=_LOST_OPS.model_dump(), rebuild_lost_frames=True
            )

    assert not isinstance(reply, Refusal)
    (replay,) = [r for r in requests if r.url.path == "/api/datasets/analysis"]
    assert {name: replay.headers[name] for name in identity if name in replay.headers} == sent


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("lost", _LOST_BODIES)
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
async def test_a_lost_ops_pair_is_replayed_and_read_at_the_pair_the_replay_names(
    call: str, lost: bytes
) -> None:
    reply, requests = await _rebuilt_ops(call, _REPLAY_READY, lost)

    assert not isinstance(reply, Refusal)
    note = reply.frame_note if isinstance(reply, WriteReply) else reply[FRAME_NOTE_KEY]
    assert note is not None
    assert _LOST_OPS.content_version in note
    assert f"{_REPLAYED_OPS.spec_id}, {_REPLAYED_OPS.content_version}" in note
    replay, rebuilt = requests[-2:]
    assert json.loads(replay.content) == {"tree": _LOST_OPS.model_dump(), "latest": True}
    if call == "get_frame_view":
        assert rebuilt.url.path == (
            f"/api/presentation/frames/{_REPLAYED_OPS.spec_id}/{_REPLAYED_OPS.content_version}"
        )
    else:
        assert json.loads(rebuilt.content)["intent"]["frame_ref"] == _REPLAYED_OPS.model_dump()


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    ("replay", "error", "retry", "retry_after_s"),
    [
        pytest.param(
            httpx2.Response(202, json={"retry_after_s": 4.0}),
            "transient_unavailable",
            RetryMode.RETRY_AFTER_DELAY,
            4.0,
            id="pending",
        ),
        pytest.param(
            httpx2.Response(503, content=_problem_body(code="service_unavailable", retryable=True)),
            "transient_unavailable",
            RetryMode.RETRY_AFTER_DELAY,
            5.0,
            id="busy",
        ),
        pytest.param(
            httpx2.Response(500, content=_problem_body(code="internal_error", retryable=False)),
            "frame_unavailable",
            RetryMode.DO_NOT_RETRY,
            None,
            id="failed",
        ),
    ],
)
async def test_a_lost_ops_pair_whose_replay_computes_nothing_refuses(
    call: str,
    replay: httpx2.Response,
    error: str,
    retry: RetryMode,
    retry_after_s: float | None,
) -> None:
    """A replay that must wait refuses with its delay. One that failed refuses as
    the lost pair did."""
    reply, requests = await _rebuilt_ops(call, replay)

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry, reply.retry_after_s) == (error, retry, retry_after_s)
    assert requests[-1].url.path == "/api/datasets/analysis"


@pytest.mark.parametrize("component_id", _INVALID_COMPONENT_IDS)
async def test_get_component_refuses_invalid_component_id_locally_without_a_call(
    component_id: str,
) -> None:
    calls, handler = _counting_handler(httpx2.Response(200, json={}))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id=component_id)

    assert isinstance(reply, Refusal)
    assert reply.error == "request_invalid"
    assert reply.retry == RetryMode.DO_NOT_RETRY
    assert reply.pointer == "/component_id"
    assert calls == []


@pytest.mark.parametrize("component_id", _INVALID_COMPONENT_IDS)
async def test_revise_component_refuses_invalid_component_id_locally_without_a_call(
    component_id: str,
) -> None:
    calls, handler = _counting_handler(httpx2.Response(200, json=WRITE_BODY))

    async with _assembler(handler) as assembler:
        reply = await assembler.revise_component(
            component_id=component_id,
            patch={"title": "New"},
            write_token=WRITE_TOKEN,
            caller=Caller.EXTERNAL,
        )

    assert isinstance(reply, Refusal)
    assert reply.error == "request_invalid"
    assert reply.retry == RetryMode.DO_NOT_RETRY
    assert reply.pointer == "/component_id"
    assert calls == []


async def test_get_component_with_a_well_formed_unknown_id_still_calls_the_platform() -> None:
    """A well-formed but unrecognized id still reaches the platform."""
    problem = _problem_body(code="not_found", retryable=False)
    calls, handler = _counting_handler(httpx2.Response(404, content=problem))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id="cmp_missing")

    assert isinstance(reply, Refusal)
    assert reply.error == "not_found"
    assert len(calls) == 1


async def test_frame_ref_missing_spec_id_refuses_locally_without_a_call() -> None:
    calls, handler = _counting_handler(httpx2.Response(200, json={}))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_frame_view(frame_ref={"content_version": "cv_1"})

    assert isinstance(reply, Refusal)
    assert reply.error == "request_invalid"
    assert calls == []


@pytest.mark.parametrize(
    ("field", "value"),
    [("spec_id", value) for value in _INVALID_SPEC_IDS]
    + [("content_version", value) for value in _INVALID_CONTENT_VERSIONS],
)
async def test_frame_ref_with_an_invalid_path_segment_refuses_locally_without_a_call(
    field: str,
    value: str,
) -> None:
    calls, handler = _counting_handler(httpx2.Response(200, json={}))
    frame_ref = FRAME_REF | {field: value}

    async with _assembler(handler) as assembler:
        reply = await assembler.get_frame_view(frame_ref=frame_ref)

    assert isinstance(reply, Refusal)
    assert reply.error == "request_invalid"
    assert reply.retry == RetryMode.DO_NOT_RETRY
    assert reply.pointer == f"/frame_ref/{field}"
    assert calls == []


# --- retry behaviour ----------------------------------------------------------


async def test_transport_errors_retry_up_to_max_attempts() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("boom", request=request)

    delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3)

    async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert reply.error == "transient_unavailable"
    assert reply.retry == RetryMode.RETRY_AFTER_DELAY
    assert len(delays) == settings.upstream_max_attempts - 1


async def test_non_retryable_5xx_is_attempted_once() -> None:
    calls, handler = _counting_handler(
        httpx2.Response(503, content=_problem_body(code="release_mismatch", retryable=False))
    )

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert len(calls) == 1


async def test_4xx_is_never_retried() -> None:
    calls, handler = _counting_handler(
        httpx2.Response(400, content=_problem_body(code="schema_invalid", retryable=True))
    )
    _delays, sleep = _recording_sleep()

    async with _assembler(handler, sleep=sleep) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert len(calls) == 1


async def test_backoff_delays_use_full_jitter_up_to_the_exponential_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("common.http.random.uniform", lambda _low, high: high)
    calls, handler = _counting_handler(
        httpx2.Response(503, content=_problem_body(code="service_unavailable", retryable=True))
    )
    delays, sleep = _recording_sleep()
    settings = _settings(
        upstream_max_attempts=3, upstream_backoff_base_s=1.0, upstream_retry_budget_s=100.0
    )

    async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert len(calls) == 3
    assert delays == [1.0, 2.0]


# --- create's retry policy ----------------------------------------------------


def _raising_handler(
    exc_factory: Callable[[httpx2.Request], Exception],
) -> tuple[list[httpx2.Request], Handler]:
    """A handler that always raises, recording every request it saw first."""
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        raise exc_factory(request)

    return requests, handler


def _sequence_handler(
    *outcomes: httpx2.Response | Exception,
) -> tuple[list[httpx2.Request], Handler]:
    """A handler that answers each request with the next outcome, raising exceptions."""
    requests: list[httpx2.Request] = []
    remaining = iter(outcomes)

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        outcome = next(remaining)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return requests, handler


def _write_tokens(requests: list[httpx2.Request]) -> list[str]:
    return [json.loads(request.content)["write_token"] for request in requests]


async def test_create_retries_a_connect_phase_transport_error() -> None:
    calls, handler = _raising_handler(lambda request: httpx2.ConnectError("boom", request=request))
    _delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3)

    async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, Refusal)
    assert len(calls) == settings.upstream_max_attempts


async def test_a_failed_token_mint_refuses_transient_unavailable_and_sends_nothing() -> None:
    calls, handler = _raising_handler(lambda request: httpx2.ConnectError("boom", request=request))

    async def no_token() -> Mapping[str, str]:
        raise ApisAuthError("metadata server answered 500")

    async with PlatformAssembler(
        settings=_settings(), auth=no_token, transport=StubTransport(handler, apis=_APIS)
    ) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry) == ("transient_unavailable", RetryMode.RETRY_AFTER_DELAY)
    assert calls == []


async def test_create_retries_a_read_phase_transport_error_with_the_same_token() -> None:
    requests, handler = _sequence_handler(
        httpx2.ReadTimeout("boom", request=httpx2.Request("POST", "http://test")),
        httpx2.Response(201, json=WRITE_BODY),
    )
    _delays, sleep = _recording_sleep()

    async with _assembler(handler, sleep=sleep) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, WriteReply)
    tokens = _write_tokens(requests)
    assert len(tokens) == 2
    assert tokens[0] == tokens[1]
    assert _CREATE_TOKEN_PATTERN.fullmatch(tokens[0])


async def test_create_retries_a_timeout_504_with_the_same_token_and_returns_the_201() -> None:
    requests, handler = _sequence_handler(
        httpx2.Response(504, content=_problem_body(code="timeout", retryable=True)),
        httpx2.Response(201, json=WRITE_BODY | {"write_token": WRITE_TOKEN}),
    )
    _delays, sleep = _recording_sleep()

    async with _assembler(handler, sleep=sleep) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, WriteReply)
    assert reply.component_id == "cmp_1"
    assert reply.write_token == WRITE_TOKEN
    tokens = _write_tokens(requests)
    assert len(tokens) == 2
    assert tokens[0] == tokens[1]
    assert _CREATE_TOKEN_PATTERN.fullmatch(tokens[0])


async def test_separate_creates_send_different_tokens() -> None:
    requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY))

    async with _assembler(handler) as assembler:
        await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)
        await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    first, second = _write_tokens(requests)
    assert first != second


async def test_revise_component_retries_a_read_phase_transport_error() -> None:
    calls, handler = _raising_handler(lambda request: httpx2.ReadTimeout("boom", request=request))
    _delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3)

    async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
        reply = await assembler.revise_component(
            component_id="cmp_1",
            patch={"title": "New"},
            write_token=WRITE_TOKEN,
            caller=Caller.EXTERNAL,
        )

    assert isinstance(reply, Refusal)
    assert len(calls) == settings.upstream_max_attempts


async def test_get_component_retries_a_read_phase_transport_error() -> None:
    calls, handler = _raising_handler(lambda request: httpx2.ReadTimeout("boom", request=request))
    _delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3)

    async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
        reply = await assembler.get_component(component_id="cmp_1")

    assert isinstance(reply, Refusal)
    assert len(calls) == settings.upstream_max_attempts


async def test_create_retries_a_retryable_5xx_problem_response() -> None:
    calls, handler = _counting_handler(
        httpx2.Response(503, content=_problem_body(code="service_unavailable", retryable=True))
    )
    _delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3)

    async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, Refusal)
    assert reply.error == "service_unavailable"
    assert len(calls) == settings.upstream_max_attempts


# --- request()'s own exceptions (used directly by callers other than the five) --


async def test_request_raises_platform_error_on_a_terminal_failure() -> None:
    _calls, handler = _counting_handler(
        httpx2.Response(422, content=_problem_body(code="over_ceiling", retryable=False))
    )

    async with _assembler(handler) as assembler:
        with pytest.raises(PlatformError) as exc_info:
            await assembler.request(
                "GET",
                "/api/presentation/release",
                route="/api/presentation/release",
            )

    assert exc_info.value.status == 422
    assert exc_info.value.code == "over_ceiling"


async def test_request_raises_platform_transport_error_when_every_attempt_fails() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("boom", request=request)

    _delays, sleep = _recording_sleep()

    async with _assembler(handler, sleep=sleep) as assembler:
        with pytest.raises(PlatformTransportError):
            await assembler.request(
                "GET",
                "/api/presentation/release",
                route="/api/presentation/release",
            )


def _serving_as_v2(ref: FrameRef) -> Callable[[httpx2.Request], httpx2.Response]:
    """A record lookup whose `/v2` version route serves `ref` as a `/v2` version and
    knows no other pair, and whose version 1 renderings route names nothing."""
    path = f"/v2/datasets/{ref.spec_id}/versions/{ref.content_version}"

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == path:
            return httpx2.Response(200, json=version_facts(ref.spec_id, ref.content_version))
        if request.url.path.startswith("/v2/"):
            return problem_response("version_unknown")
        return httpx2.Response(404, json={"code": "snapshot_not_found", "retryable": False})

    return answer


async def _bare_record_written(
    store: InMemoryMaterialisationStore,
    lookup: Callable[[httpx2.Request], httpx2.Response] | None,
    call: Callable[[], Awaitable[object]],
) -> bool:
    """Whether `call`, run with `lookup` installed where given, left the store a mint
    record of the default rendering under `_NEWEST_REF`."""
    if lookup is not None:
        _lookup_answering(lookup)
    try:
        await call()
    finally:
        set_record_lookup(None)
    record = await store.get_mint_record(_NEWEST_REF)
    if record is None:
        return False
    answer = await frame_verdict(
        _NEWEST_REF.spec_id, _NEWEST_REF.content_version, logger=logging.getLogger("caller")
    )
    assert answer.stated is not None
    return answer.stated.default_rows


# A bare id's pair gets the record a default `get_data` writes, unless it is a `/v2`
# version or the version read fails (`common.materialisation.rendering.record_bare_read`).
_BARE_LOOKUPS = [
    pytest.param(None, True, id="v1-pair"),
    pytest.param(_serving_as_v2(_NEWEST_REF), False, id="v2-version"),
    pytest.param(_lookup_unreachable, False, id="version-unread"),
]


@pytest.mark.parametrize(("lookup", "written"), _BARE_LOOKUPS)
async def test_the_pair_a_bare_read_names_gets_a_mint_record_of_the_default_rendering(
    materialisation_store: InMemoryMaterialisationStore,
    lookup: Callable[[httpx2.Request], httpx2.Response] | None,
    written: bool,
) -> None:
    body = {**_NEWEST_REF.model_dump(), "dimensions": {}}
    _requests, handler = _counting_handler(httpx2.Response(200, json=body))

    async def read() -> None:
        async with _assembler(handler) as assembler:
            await assembler.get_frame_view(frame_ref={"spec_id": _NEWEST_REF.spec_id})

    assert await _bare_record_written(materialisation_store, lookup, read) is written


@pytest.mark.parametrize(("lookup", "written"), _BARE_LOOKUPS)
async def test_the_pair_a_bare_create_draws_gets_a_mint_record_of_the_default_rendering(
    materialisation_store: InMemoryMaterialisationStore,
    lookup: Callable[[httpx2.Request], httpx2.Response] | None,
    written: bool,
) -> None:
    envelope = {**ENVELOPE, "provenance": {"inputs": [_NEWEST_REF.model_dump()]}}
    _requests, handler = _counting_handler(
        httpx2.Response(201, json={**WRITE_BODY, "resolved_payload": envelope})
    )

    async def create() -> None:
        async with _assembler(handler) as assembler:
            await assembler.create_component(
                intent={**INTENT, "frame_ref": {"spec_id": _NEWEST_REF.spec_id}},
                caller=Caller.EXTERNAL,
            )

    assert await _bare_record_written(materialisation_store, lookup, create) is written


@pytest.mark.parametrize(("lookup", "written"), _BARE_LOOKUPS)
async def test_the_pair_a_lost_spec_frame_is_read_at_gets_a_mint_record_of_the_default_rendering(
    materialisation_store: InMemoryMaterialisationStore,
    lookup: Callable[[httpx2.Request], httpx2.Response] | None,
    written: bool,
) -> None:
    """With `rebuild_lost_frames`, a lost `spec_` pair read at its Spec's newest version
    records that version's pair as a bare read does. The lost pair's own stored record
    decides its read with no dfo-apis call, so only the newest pair's version read
    decides whether it gets a record: a `/v2` pair never does."""
    await materialisation_store.put_mint_record(
        MintRecord(frame=_DERIVED_REF, dataset=_DERIVED_REF, options={})
    )
    body = {**_NEWEST_REF.model_dump(), "dimensions": {}}
    _requests, handler = _sequence_handler(
        httpx2.Response(404, content=_VERSION_LOST), httpx2.Response(200, json=body)
    )

    async def rebuild() -> None:
        async with _assembler(handler) as assembler:
            view = await assembler.get_frame_view(
                frame_ref=_DERIVED_REF.model_dump(), rebuild_lost_frames=True
            )
        assert not isinstance(view, Refusal)

    assert await _bare_record_written(materialisation_store, lookup, rebuild) is written


# --- a content-keyed create -------------------------------------------------

_CHART_PRINCIPAL = "caller-principal"
_LIMITS = ChartLimits(
    line_chart_series=8, series_per_component=24, table_rows=2000, points_per_series=500
)


@contextlib.contextmanager
def _admitted(assembler: PlatformAssembler, catalog_version: str = "2026.8.0") -> Generator[None]:
    """`assembler` held under a release admitted as `catalog_version`, as the lifespan
    holds it."""
    set_assembler(assembler, AdmittedRelease(catalog_version=catalog_version, limits=_LIMITS))
    try:
        yield
    finally:
        set_assembler(None)


async def _keyed_tokens(
    *intents: Mapping[str, Any],
    principal: str = _CHART_PRINCIPAL,
    catalog_version: str = "2026.8.0",
) -> list[str]:
    """The write token each content-keyed create of `intents` sends, in order."""
    requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY))
    settings = _settings(dfo_caller_principal=principal)
    async with _assembler(handler, settings=settings) as assembler:
        with _admitted(assembler, catalog_version):
            for intent in intents:
                reply = await assembler.create_component(
                    intent=intent, caller=Caller.EXTERNAL, content_keyed=True
                )
                assert isinstance(reply, WriteReply)
    return [json.loads(request.content)["write_token"] for request in requests]


async def test_identical_content_keyed_creates_send_one_token() -> None:
    first, second = await _keyed_tokens(INTENT, json.loads(json.dumps(INTENT)))

    assert first == second
    assert refusals.WRITE_TOKEN_PATTERN.fullmatch(first)
    assert _CREATE_TOKEN_PATTERN.fullmatch(first)


@pytest.mark.parametrize(
    ("intent", "principal", "catalog_version"),
    [
        pytest.param({**INTENT, "title": "Health aid"}, _CHART_PRINCIPAL, "2026.8.0", id="intent"),
        pytest.param(
            {**INTENT, "frame_ref": {**FRAME_REF, "content_version": "cv_5b02f3"}},
            _CHART_PRINCIPAL,
            "2026.8.0",
            id="frame",
        ),
        pytest.param(INTENT, _CHART_PRINCIPAL, "2026.9.0", id="release"),
        pytest.param(INTENT, "another-principal", "2026.8.0", id="key"),
    ],
)
async def test_a_content_keyed_token_changes_with_the_create_release_and_key(
    intent: Mapping[str, Any], principal: str, catalog_version: str
) -> None:
    (baseline,) = await _keyed_tokens(INTENT)
    (changed,) = await _keyed_tokens(intent, principal=principal, catalog_version=catalog_version)

    assert changed != baseline
    assert _CREATE_TOKEN_PATTERN.fullmatch(changed)


def test_a_content_keyed_token_changes_with_the_composition_id() -> None:
    key = content_key.chart_key(_CHART_PRINCIPAL)
    tokens = {
        content_key.content_keyed_token(
            key, release="2026.8.0", composition_id=composition_id, intent=INTENT
        )
        for composition_id in (None, "comp_1", "comp_2")
    }

    assert len(tokens) == 3


async def test_an_unkeyed_create_sends_a_new_token_each_time() -> None:
    requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY))
    settings = _settings(dfo_caller_principal=_CHART_PRINCIPAL)
    async with _assembler(handler, settings=settings) as assembler:
        with _admitted(assembler):
            for _ in range(2):
                await assembler.create_component(intent=INTENT, caller=Caller.FIRST_PARTY)

    first, second = (json.loads(request.content)["write_token"] for request in requests)
    assert first != second


async def _keyed_rebuild_tokens(newest: FrameRef) -> list[str]:
    """The write token of each create a content-keyed rebuild of the lost `_DERIVED_REF`
    sends when apis reads its Spec's newest version as `newest`: the refused create's,
    then the rebuilt one's, which names `newest` as its frame."""
    requests, handler = _sequence_handler(
        httpx2.Response(404, content=_VERSION_LOST),
        httpx2.Response(200, json={**newest.model_dump(), "dimensions": {}}),
        httpx2.Response(201, json=WRITE_BODY),
    )
    settings = _settings(dfo_caller_principal=_CHART_PRINCIPAL)
    async with _assembler(handler, settings=settings) as assembler:
        with _admitted(assembler):
            reply = await assembler.create_component(
                intent={**INTENT, "frame_ref": _DERIVED_REF.model_dump()},
                caller=Caller.EXTERNAL,
                rebuild_lost_frames=True,
                content_keyed=True,
            )
    assert isinstance(reply, WriteReply)
    assert reply.frame_note is not None
    assert f"{newest.spec_id}, {newest.content_version}" in reply.frame_note
    lost, view, rebuilt = requests
    assert view.url.path == f"/api/presentation/frames/{_DERIVED_REF.spec_id}"
    assert json.loads(rebuilt.content)["intent"] == {**INTENT, "frame_ref": newest.model_dump()}
    return [json.loads(request.content)["write_token"] for request in (lost, rebuilt)]


async def test_a_content_keyed_rebuild_is_keyed_on_the_newest_version_it_draws(
    materialisation_store: InMemoryMaterialisationStore,
) -> None:
    """A lost frame a content-keyed create rebuilds at its Spec's newest version names
    that version's pair, read before the create: identical rebuilds drawing the same
    version send one token, and a newer version another."""
    await materialisation_store.put_mint_record(
        MintRecord(frame=_DERIVED_REF, dataset=_DERIVED_REF, options={})
    )
    newer = FrameRef(spec_id=_ROOT_REF.spec_id, content_version="cv_" + "8" * 32)

    lost, rebuilt = await _keyed_rebuild_tokens(_NEWEST_REF)
    lost_again, rebuilt_again = await _keyed_rebuild_tokens(_NEWEST_REF)
    _, rebuilt_newer = await _keyed_rebuild_tokens(newer)

    assert (lost_again, rebuilt_again) == (lost, rebuilt)
    assert len({lost, rebuilt, rebuilt_newer}) == 3
    assert _CREATE_TOKEN_PATTERN.fullmatch(rebuilt)


@pytest.mark.parametrize(
    ("intent", "pointer_id"),
    [
        pytest.param({**INTENT, "frame_ref": {"spec_id": "spec_7c2f91"}}, "spec_7c2f91", id="bare"),
        pytest.param(
            {**INTENT, "frame_ref": {"spec_id": "spec_7c2f91", "content_version": None}},
            "spec_7c2f91",
            id="null-version",
        ),
        pytest.param({k: v for k, v in INTENT.items() if k != "frame_ref"}, None, id="absent"),
    ],
)
async def test_a_content_keyed_create_without_a_whole_pair_refuses_before_any_call(
    intent: Mapping[str, Any], pointer_id: str | None
) -> None:
    requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY))
    settings = _settings(dfo_caller_principal=_CHART_PRINCIPAL)
    async with _assembler(handler, settings=settings) as assembler:
        with _admitted(assembler):
            reply = await assembler.create_component(
                intent=intent, caller=Caller.EXTERNAL, content_keyed=True
            )

    assert isinstance(reply, Refusal)
    assert reply.error == "frame_ref_incomplete"
    assert reply.retry is RetryMode.CORRECT_AND_RETRY
    assert reply.pointer == "/frame_ref/content_version"
    assert (pointer_id or "frame_ref") in reply.detail
    assert requests == []


async def test_a_content_keyed_create_with_no_caller_principal_raises_before_any_call() -> None:
    requests, handler = _counting_handler(httpx2.Response(201, json=WRITE_BODY))
    async with _assembler(handler) as assembler:
        with _admitted(assembler), pytest.raises(RuntimeError, match="DFO_CALLER_PRINCIPAL"):
            await assembler.create_component(
                intent=INTENT, caller=Caller.EXTERNAL, content_keyed=True
            )

    assert requests == []
