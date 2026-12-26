"""`PlatformAssembler` tests: the wire shape of each of the five calls, the
`WriteReply`/`Refusal` translation, and the retry loop. `testkit.stub_transport.StubTransport`
throughout, so `testkit.net`'s `no_network` fixture is what proves no test
here reaches a real socket rather than merely relying on the mock.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import json
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine, Generator, Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.auth import SERVICE_TOKEN_HEADER, TOKEN_HEADER
from common.apis.client import LiveApisClient
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import set_record_lookup
from common.materialisation.store import FrameIntegrityError
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import RetryMode
from common.service.caller import (
    current_visitor_token,
    supplied_caller,
)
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
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import check_body, component, dataset, problem_response, version_facts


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

FRAME_REF = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "4" * 32}
_COMPONENT_ID = "comp_" + "7" * 26
_COMPONENT_PATH = f"/v2/components/{_COMPONENT_ID}"
_COMPONENT_DRAWING = f"/internal/presentation/components/{_COMPONENT_ID}/drawing"
_RELEASE_PATH = "/internal/presentation/catalogue"
_NOTE = {"kind": "note", "text": "A note"}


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
    "component_id": _COMPONENT_ID,
    "revision": 1,
    "provenance": {"inputs": [FRAME_REF]},
    "component": {"type": "line_chart", "series": [{"points": [["2015", 1.5]]}]},
}

WRITE_TOKEN = "cmw_Zm9vYmFyYmF6cXV4cXV1"

WRITE_BODY = {
    "component_id": "cmp_1",
    "revision": 1,
    "catalog_version": "2026.8.0",
    "changed": [],
    "fact_summary": {"recipient": "country/ETH"},
    "resolved_payload": ENVELOPE,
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


def _no_request(request: httpx2.Request) -> httpx2.Response:
    pytest.fail(f"unexpected request: {request.method} {request.url}")


def _bad_proxy(response: httpx2.Response) -> httpx2.Response:
    return off_contract(response, reason="exercise handling of an intermediary's non-Problem reply")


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


def _drawing_path(ref: FrameRef) -> str:
    return f"/internal/presentation/datasets/{ref.spec_id}/versions/{ref.content_version}/drawing"


def _version_drawing(ref: FrameRef) -> httpx2.Response:
    body = version_facts(ref.spec_id, ref.content_version)
    return httpx2.Response(
        200, json={**body, "presentation": {**ref.model_dump(), "dimensions": {}}}
    )


def _latest_dataset(ref: FrameRef) -> httpx2.Response:
    version_path = f"/v2/datasets/{ref.spec_id}/versions/{ref.content_version}"
    latest = {
        "id": ref.content_version,
        "href": version_path,
        "retention": "kept",
        "built_at": "2026-12-15T00:00:00Z",
    }
    return httpx2.Response(200, json=dataset(ref.spec_id, latest_version=latest))


def _component_drawing(revision: int) -> httpx2.Response:
    return httpx2.Response(
        200,
        json=component(
            _COMPONENT_ID,
            kind="line",
            revision=revision,
            schema="ComponentDrawing",
            payload={
                "rows": [],
                "chart": {
                    "resolved_payload": ENVELOPE,
                    "stored_intent": {},
                    "fact_summary": {},
                    "catalog_version": ENVELOPE["catalog_version"],
                    "period_mode": None,
                    "period_start": None,
                    "period_end": None,
                    "period_grain": None,
                    "latest_periods": None,
                },
            },
        ),
    )


def _note_created() -> httpx2.Response:
    return httpx2.Response(
        201,
        json=component(_COMPONENT_ID, kind="note", revision=1, text=_NOTE["text"]),
        headers={"Location": _COMPONENT_PATH, "ETag": '"0123456789abcdef"'},
    )


@pytest.mark.parametrize("narrow", [False, True])
async def test_get_frame_view_forwards_only_supplied_narrowing_params(narrow: bool) -> None:
    requests, handler = _counting_handler(_version_drawing(_ROOT_REF))
    narrowing = {"dimension": "recipient", "query": "ken"} if narrow else {}
    async with _assembler(handler) as assembler:
        view = await assembler.get_frame_view(frame_ref=_ROOT_REF.model_dump(), **narrowing)

    assert view == {**_ROOT_REF.model_dump(), "dimensions": {}}
    (request,) = requests
    assert (request.method, request.url.path) == ("GET", _drawing_path(_ROOT_REF))
    assert dict(request.url.params) == ({"dimension": "recipient", "q": "ken"} if narrow else {})


def _reference_path(ref: FrameRef) -> str:
    return f"/internal/presentation/datasets/{ref.spec_id}/versions/{ref.content_version}/reference"


async def test_get_frame_view_refuses_an_unmapped_analysis_minted_ref() -> None:
    calls, handler = _counting_handler(problem_response("version_unknown"))

    async with _assembler(handler) as assembler:
        view = await assembler.get_frame_view(frame_ref=_LOST_OPS.model_dump())

    assert isinstance(view, Refusal)
    assert (view.error, view.retry) == ("version_unknown", RetryMode.CORRECT_AND_RETRY)
    assert [request.url.path for request in calls] == [_reference_path(_LOST_OPS)]


_ROOT_REF = FrameRef(spec_id="spec_" + "1" * 32, content_version="cv_" + "c" * 32)
_DERIVED_REF = FrameRef(spec_id=_ROOT_REF.spec_id, content_version="cv_" + "d" * 32)


async def _frame_ref_on_the_wire(call: str, frame_ref: FrameRef) -> dict[str, str]:
    requests, handler = _counting_handler(problem_response("not_found"))
    async with _assembler(handler) as assembler:
        if call == "get_frame_view":
            reply = await assembler.get_frame_view(frame_ref=frame_ref.model_dump())
        else:
            reply = await assembler.create_component(
                intent={**INTENT, "frame_ref": frame_ref.model_dump()}, caller=Caller.EXTERNAL
            )

    assert isinstance(reply, Refusal)
    assert reply.error == "not_found"
    (request,) = requests
    if call == "get_frame_view":
        dataset_id, _, version_id, _ = request.url.path.rsplit("/", 4)[-4:]
        return {"spec_id": dataset_id, "content_version": version_id}
    assert request.url.path == "/v2/components"
    source = json.loads(request.content)["source"]
    return {"spec_id": source["dataset"], "content_version": source["version"]}


@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    "record",
    [
        MintRecord(frame=_DERIVED_REF, dataset=_ROOT_REF, options={"columns": ["x"]}),
        MintRecord(frame=_ROOT_REF, dataset=_ROOT_REF, options={"layout": "frame"}),
        None,
    ],
    ids=["different-recorded-pair", "same-recorded-pair", "unrecorded-pair"],
)
async def test_a_version_1_mint_record_does_not_authorise_a_v2_read(
    materialisation_store: InMemoryMaterialisationStore, call: str, record: MintRecord | None
) -> None:
    if record is None:
        assert await _frame_ref_on_the_wire(call, _DERIVED_REF) == _DERIVED_REF.model_dump()
        return
    await materialisation_store.put_mint_record(record)
    requests, handler = _counting_handler(problem_response("version_unknown"))
    async with _assembler(handler) as assembler:
        if call == "get_frame_view":
            reply = await assembler.get_frame_view(frame_ref=record.frame.model_dump())
        else:
            reply = await assembler.create_component(
                intent={**INTENT, "frame_ref": record.frame.model_dump()}, caller=Caller.EXTERNAL
            )

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry) == ("version_unknown", RetryMode.CORRECT_AND_RETRY)
    assert [request.url.path for request in requests] == [_reference_path(record.frame)]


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
    requests, handler = _counting_handler(_component_drawing(3))
    async with _assembler(handler) as assembler:
        document = await assembler.get_component(component_id=_COMPONENT_ID, revision=3)

    assert not isinstance(document, Refusal)
    assert document["revision"] == 3
    (request,) = requests
    assert (request.method, request.url.path) == ("GET", _COMPONENT_DRAWING)
    assert dict(request.url.params) == {"revision": "3"}


async def test_get_component_forwards_the_resolved_payload_unread() -> None:
    requests, handler = _counting_handler(_component_drawing(1))
    async with _assembler(handler) as assembler:
        document = await assembler.get_component(component_id=_COMPONENT_ID)

    assert not isinstance(document, Refusal)
    assert document["resolved_payload"] == ENVELOPE
    (request,) = requests
    assert dict(request.url.params) == {}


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

    limits = ChartLimits(
        line_chart_series=8, series_per_component=24, table_rows=2000, points_per_series=500
    )
    caplog.set_level(logging.DEBUG, logger=client.__name__)
    async with _assembler(_no_request) as assembler:
        set_assembler(assembler, AdmittedRelease(catalog_version="2026.8.0", limits=limits))
        try:
            for _ in range(5):
                reply_body = {**WRITE_BODY, "catalog_version": next(versions), **body}
                is_unchanged = write == "revise" and not reply_body["changed"]
                reply = assembler._write_reply(reply_body, stored=is_unchanged)
                assert isinstance(reply, WriteReply)
        finally:
            set_assembler(None)

    records = [r for r in caplog.records if r.name == "presentation_mcp.assembler.client"]
    assert [(r.levelno, r.args) for r in records] == [(logging.ERROR, args) for args in logged]


# --- identity headers ------------------------------------------------------


async def test_no_session_or_legacy_write_token_goes_to_the_platform() -> None:
    requests, handler = _sequence_handler(
        _note_created(),
        _version_drawing(_ROOT_REF),
        _component_drawing(1),
        httpx2.Response(200, json=_CATALOGUE),
    )
    async with _assembler(handler) as assembler:
        await assembler.create_component(intent=_NOTE, caller=Caller.EXTERNAL)
        await assembler.get_frame_view(frame_ref=_ROOT_REF.model_dump())
        await assembler.get_component(component_id=_COMPONENT_ID)
        await assembler.release()

    assert [r.url.path for r in requests] == [
        "/v2/components",
        _drawing_path(_ROOT_REF),
        _COMPONENT_DRAWING,
        _RELEASE_PATH,
    ]
    for request in requests:
        assert not any("session" in key.lower() for key in request.headers)
        assert WRITE_TOKEN_HEADER not in request.headers


async def test_an_unnamed_first_party_write_sends_no_caller() -> None:
    requests, handler = _counting_handler(_note_created())
    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=_NOTE, caller=Caller.FIRST_PARTY)

    assert isinstance(reply, WriteReply)
    (request,) = requests
    assert "caller" not in json.loads(request.content)
    assert not any("caller" in key.lower() for key in request.headers)


async def test_only_the_first_party_component_drawing_sends_workload_proof() -> None:
    requests, handler = _sequence_handler(_note_created(), _component_drawing(1))

    async def cloud_run_auth() -> Mapping[str, str]:
        return {TOKEN_HEADER: "Bearer workload.email.signature"}

    async with PlatformAssembler(
        settings=_settings(), auth=cloud_run_auth, transport=StubTransport(handler, apis=_APIS)
    ) as assembler:
        await assembler.create_component(intent=_NOTE, caller=Caller.FIRST_PARTY)
        await assembler.get_component(component_id=_COMPONENT_ID)

    created, drawn = requests
    assert SERVICE_TOKEN_HEADER not in created.headers
    assert drawn.headers[PRINCIPAL_HEADER] == _LIVE_PRINCIPAL
    assert drawn.headers[SERVICE_TOKEN_HEADER] == "workload.email.signature"
    assert drawn.headers[TOKEN_HEADER] == "Bearer workload.email.signature"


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
    async with _assembler(_no_request) as assembler:
        reply = assembler._write_reply(WRITE_BODY | sent)

    assert isinstance(reply, WriteReply)
    assert {key: getattr(reply, key) for key in kept} == kept


async def test_write_reply_keeps_the_resolved_payload_verbatim() -> None:
    async with _assembler(_no_request) as assembler:
        reply = assembler._write_reply(WRITE_BODY)

    assert reply.resolved_payload == ENVELOPE


async def test_write_reply_without_a_resolved_payload_carries_none() -> None:
    async with _assembler(_no_request) as assembler:
        reply = assembler._write_reply({"component_id": _COMPONENT_ID, "revision": 1})

    assert reply.resolved_payload is None


# --- Refusal translation -----------------------------------------------------


async def test_retryable_problem_composes_a_retry_mode_from_the_cached_release_table() -> None:
    release_body = {**_CATALOGUE, "retry_modes": {"binding_invalid": "correct_and_retry"}}
    _, handler = _counting_handler(httpx2.Response(200, json=release_body))
    async with _assembler(handler) as assembler:
        await assembler.release()
        reply = assembler._refusal(
            assembler._to_platform_error(
                httpx2.Response(400, content=_problem_body(code="binding_invalid", retryable=True))
            )
        )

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
    caplog.set_level(logging.WARNING, logger=client.__name__)

    async with _assembler(_no_request) as assembler:
        reply = assembler._refusal(assembler._to_platform_error(httpx2.Response(500, content=body)))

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
    caplog.set_level(logging.WARNING, logger=client.__name__)

    async with _assembler(_no_request) as assembler:
        reply = assembler._refusal(assembler._to_platform_error(httpx2.Response(400, content=body)))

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
        **_CATALOGUE,
        "retry_modes": {
            "not_found": "correct_and_retry",
            "frame_unavailable": "refresh_then_retry",
        },
    }
    code = str(problem.pop("code"))
    retryable = bool(problem.pop("retryable"))
    caplog.set_level(logging.WARNING, logger=client.__name__)
    _, handler = _counting_handler(httpx2.Response(200, json=release_body))
    async with _assembler(handler) as assembler:
        await assembler.release()
        reply = assembler._refusal(
            assembler._to_platform_error(
                httpx2.Response(
                    404, content=_problem_body(code=code, retryable=retryable, **problem)
                )
            )
        )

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
    async with _assembler(_no_request) as assembler:
        reply = assembler._refusal(
            assembler._to_platform_error(
                httpx2.Response(
                    503, content=_problem_body(code="service_unavailable", retryable=True)
                )
            )
        )

    assert isinstance(reply, Refusal)
    assert reply.error == "service_unavailable"
    assert reply.retry == RetryMode.RETRY_AFTER_DELAY


async def test_unparseable_5xx_refuses_transient_unavailable() -> None:
    _requests, handler = _counting_handler(
        _bad_proxy(httpx2.Response(500, content=b"<html>oops</html>"))
    )
    settings = _settings(upstream_max_attempts=1)

    async with _assembler(handler, settings=settings) as assembler:
        reply = await assembler.get_component(component_id=_COMPONENT_ID)

    assert isinstance(reply, Refusal)
    assert reply.error == "transient_unavailable"
    assert reply.retry == RetryMode.RETRY_AFTER_DELAY


async def test_unparseable_4xx_refuses_request_invalid() -> None:
    _requests, handler = _counting_handler(_bad_proxy(httpx2.Response(400, content=b"plain text")))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id=_COMPONENT_ID)

    assert isinstance(reply, Refusal)
    assert reply.error == "request_invalid"
    assert reply.retry == RetryMode.DO_NOT_RETRY


async def test_unclassified_sub_500_status_detail_carries_no_status_code() -> None:
    """`_refusal`'s no-problem-body branch keeps `detail` free of the
    numeric status code. `detail` carries prose for an integrator to read.
    """
    _requests, handler = _counting_handler(_bad_proxy(httpx2.Response(307)))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id=_COMPONENT_ID)

    assert isinstance(reply, Refusal)
    assert reply.error == "request_invalid"
    assert not any(char.isdigit() for char in reply.detail)


async def test_unclassified_500_or_more_status_detail_carries_no_status_code() -> None:
    settings = _settings(upstream_max_attempts=1)
    _requests, handler = _counting_handler(_bad_proxy(httpx2.Response(503)))

    async with _assembler(handler, settings=settings) as assembler:
        reply = await assembler.get_component(component_id=_COMPONENT_ID)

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
    async with _assembler(_no_request) as assembler:
        reply = assembler._refusal(
            assembler._to_platform_error(httpx2.Response(400, content=problem))
        )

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
    async with _assembler(_no_request) as assembler:
        reply = assembler._refusal(
            assembler._to_platform_error(httpx2.Response(400, content=problem))
        )

    assert isinstance(reply, Refusal)
    assert reply.fix is not None
    recipient_part, prices_part = (part.strip() for part in reply.fix.split(";"))
    assert "recipient" in recipient_part and "more values exist" in recipient_part
    assert "prices" in prices_part and "more values exist" not in prices_part


async def test_pointer_passes_through_unrepaired() -> None:
    problem = _problem_body(code="binding_invalid", retryable=True, pointer="/select/recipient")
    async with _assembler(_no_request) as assembler:
        reply = assembler._refusal(
            assembler._to_platform_error(httpx2.Response(400, content=problem))
        )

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
    async with _assembler(_no_request) as assembler:
        reply = assembler._refusal(
            assembler._to_platform_error(httpx2.Response(400, content=problem))
        )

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


async def test_a_malformed_saved_pair_refuses_before_contacting_the_reference_route() -> None:
    malformed = {"spec_id": _LOST_OPS.spec_id, "content_version": "ocv_short"}

    async with _assembler(_no_request) as assembler:
        view = await assembler.get_frame_view(frame_ref=malformed)

    assert isinstance(view, Refusal)
    assert (view.error, view.pointer) == ("request_invalid", "/frame_ref")


def test_a_bare_ops_id_is_echoed_capped() -> None:
    detail = refusals.frame_ref_incomplete("ops_" + "x" * 5000).detail

    assert "...(truncated)" in detail
    assert len(detail) < 500


BARE_SPEC_ID = "spec_" + "0123456789abcdef" * 2


async def test_get_frame_view_reads_a_bare_spec_id_from_its_newest_version() -> None:
    requests, handler = _sequence_handler(
        _latest_dataset(_NEWEST_REF), _version_drawing(_NEWEST_REF)
    )
    async with _assembler(handler) as assembler:
        view = await assembler.get_frame_view(
            frame_ref={"spec_id": _NEWEST_REF.spec_id}, dimension="recipient", query="ken"
        )

    assert view == {**_NEWEST_REF.model_dump(), "dimensions": {}}
    discovery, drawing = requests
    assert (discovery.method, discovery.url.path) == ("GET", f"/v2/datasets/{_NEWEST_REF.spec_id}")
    assert (drawing.method, drawing.url.path) == ("GET", _drawing_path(_NEWEST_REF))
    assert dict(drawing.url.params) == {"dimension": "recipient", "q": "ken"}


_NEWEST_REF = FrameRef(spec_id=_ROOT_REF.spec_id, content_version="cv_" + "9" * 32)


async def test_get_frame_view_relays_a_bare_spec_ids_frame_unavailable() -> None:
    requests, handler = _counting_handler(problem_response("dataset_unknown"))
    async with _assembler(handler) as assembler:
        reply = await assembler.get_frame_view(frame_ref={"spec_id": BARE_SPEC_ID})

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry) == ("dataset_unknown", RetryMode.CORRECT_AND_RETRY)
    assert [r.url.path for r in requests] == [f"/v2/datasets/{BARE_SPEC_ID}"]


async def _lost_spec_reply(call: str) -> tuple[Mapping[str, Any] | WriteReply | Refusal, int]:
    """`call` with `rebuild_lost_frames` on `_DERIVED_REF`, which apis refuses as lost,
    and how many requests reached apis."""
    requests, handler = _counting_handler(problem_response("version_expired"))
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
async def test_a_saved_spec_option_requires_exact_certification(
    materialisation_store: InMemoryMaterialisationStore, call: str
) -> None:
    await materialisation_store.put_mint_record(
        MintRecord(frame=_DERIVED_REF, dataset=_DERIVED_REF, options={"currency": "EUR"})
    )
    requests, handler = _counting_handler(problem_response("version_unknown"))

    async with _assembler(handler) as assembler:
        if call == "get_frame_view":
            reply = await assembler.get_frame_view(frame_ref=_DERIVED_REF.model_dump())
        else:
            reply = await assembler.create_component(
                intent={**INTENT, "frame_ref": _DERIVED_REF.model_dump()}, caller=Caller.EXTERNAL
            )

    assert isinstance(reply, Refusal)
    assert (reply.error, reply.retry) == ("version_unknown", RetryMode.CORRECT_AND_RETRY)
    assert "get_data" in str(reply.fix)
    assert [request.url.path for request in requests] == [_reference_path(_DERIVED_REF)]


def _lookup_answering(answer: Callable[[httpx2.Request], httpx2.Response]) -> list[str]:
    """Install a v2 record lookup and return the paths it is asked."""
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
    that pair without querying dfo-apis."""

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
    def answer(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == _V2_VERSION_PATH
        return version

    return answer


_V2_VERSION_PATH = f"/v2/datasets/{_DERIVED_REF.spec_id}/versions/{_DERIVED_REF.content_version}"


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize(
    ("version", "sent", "paths"),
    [
        pytest.param(
            httpx2.Response(
                200,
                json=version_facts(_DERIVED_REF.spec_id, _DERIVED_REF.content_version),
            ),
            _DERIVED_REF,
            [_V2_VERSION_PATH],
            id="v2 version goes as itself",
        ),
        pytest.param(
            problem_response("version_unknown"),
            _DERIVED_REF,
            [_V2_VERSION_PATH],
            id="no v2 version does not ask a legacy route",
        ),
    ],
)
async def test_a_spec_pair_the_store_lost_is_asked_of_the_v2_version_route_first(
    call: str, version: httpx2.Response, sent: FrameRef, paths: list[str]
) -> None:
    """A `spec_` pair the store holds nothing for is read on dfo-apis' `/v2` version
    route first. A canonical pair it serves is used for the drawing. A miss leaves
    the requested v2-shaped pair for the selected operation to verify."""
    asked = _lookup_answering(_v2_lookup(version))
    try:
        on_the_wire = await _frame_ref_on_the_wire(call, _DERIVED_REF)
    finally:
        set_record_lookup(None)

    assert on_the_wire == sent.model_dump()
    assert asked == paths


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
async def test_create_component_without_rebuild_relays_version_expiry() -> None:
    requests, handler = _counting_handler(problem_response("version_expired"))
    intent = {**INTENT, "frame_ref": _DERIVED_REF.model_dump()}

    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(intent=intent, caller=Caller.EXTERNAL)

    assert isinstance(reply, Refusal)
    assert reply.error == "version_expired"
    (request,) = requests
    assert request.url.path == "/v2/components"
    assert json.loads(request.content)["source"] == {
        "dataset": _DERIVED_REF.spec_id,
        "version": _DERIVED_REF.content_version,
    }


_LOST_OPS = FrameRef(spec_id="ops_" + "e" * 32, content_version="ocv_" + "e" * 32)


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize("call", ["get_frame_view", "create_component"])
@pytest.mark.parametrize("code", ["version_withdrawn", "version_replaced", "not_found"])
async def test_a_v2_frame_the_platform_refuses_to_serve_stays_its_refusal(
    call: str, code: str
) -> None:
    requests, handler = _counting_handler(problem_response(code))

    async with _assembler(handler) as assembler:
        if call == "get_frame_view":
            reply = await assembler.get_frame_view(
                frame_ref=_DERIVED_REF.model_dump(),
                rebuild_lost_frames=True,
            )
        else:
            reply = await assembler.create_component(
                intent={**INTENT, "frame_ref": _DERIVED_REF.model_dump()},
                caller=Caller.EXTERNAL,
                rebuild_lost_frames=True,
            )

    assert isinstance(reply, Refusal)
    assert reply.error == code
    expected = _drawing_path(_DERIVED_REF) if call == "get_frame_view" else "/v2/components"
    assert [request.url.path for request in requests] == [expected]


@pytest.mark.usefixtures("materialisation_store")
@pytest.mark.parametrize(
    ("code", "rebuild"),
    [("version_expired", False), ("service_unavailable", True), ("not_found", True)],
)
@pytest.mark.parametrize("ref", [_DERIVED_REF, _LOST_OPS], ids=["version", "legacy-ops"])
async def test_get_frame_view_relays_a_refusal_it_does_not_rebuild(
    ref: FrameRef, code: str, rebuild: bool
) -> None:
    if ref == _LOST_OPS and code == "version_expired":
        requests, handler = _sequence_handler(
            httpx2.Response(
                200, json={"dataset": _DERIVED_REF.spec_id, "version": _DERIVED_REF.content_version}
            ),
            problem_response(code),
        )
        expected = [_reference_path(ref), _drawing_path(_DERIVED_REF)]
    else:
        requests, handler = _counting_handler(problem_response(code))
        expected = [_reference_path(ref)] if ref == _LOST_OPS else [_drawing_path(ref)]

    async with _assembler(handler, settings=_settings(upstream_max_attempts=1)) as assembler:
        reply = await assembler.get_frame_view(
            frame_ref=ref.model_dump(), rebuild_lost_frames=rebuild
        )

    assert isinstance(reply, Refusal)
    assert reply.error == code
    assert [request.url.path for request in requests] == expected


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
    calls, handler = _counting_handler(problem_response("not_found"))

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id=_COMPONENT_ID)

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
        reply = await assembler.get_component(component_id=_COMPONENT_ID)

    assert isinstance(reply, Refusal)
    assert reply.error == "transient_unavailable"
    assert reply.retry == RetryMode.RETRY_AFTER_DELAY
    assert len(delays) == settings.upstream_max_attempts - 1


async def test_non_retryable_5xx_is_attempted_once() -> None:
    calls, handler = _counting_handler(
        _bad_proxy(
            httpx2.Response(503, content=_problem_body(code="release_mismatch", retryable=False))
        )
    )

    async with _assembler(handler) as assembler:
        reply = await assembler.get_component(component_id=_COMPONENT_ID)

    assert isinstance(reply, Refusal)
    assert len(calls) == 1


async def test_4xx_is_never_retried() -> None:
    calls, handler = _counting_handler(problem_response("request_invalid"))
    _delays, sleep = _recording_sleep()

    async with _assembler(handler, sleep=sleep) as assembler:
        reply = await assembler.get_component(component_id=_COMPONENT_ID)

    assert isinstance(reply, Refusal)
    assert len(calls) == 1


async def test_backoff_delays_use_full_jitter_up_to_the_exponential_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("common.http.random.uniform", lambda _low, high: high)
    calls, handler = _counting_handler(problem_response("service_unavailable"))
    delays, sleep = _recording_sleep()
    settings = _settings(
        upstream_max_attempts=3, upstream_backoff_base_s=1.0, upstream_retry_budget_s=100.0
    )

    async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
        reply = await assembler.get_component(component_id=_COMPONENT_ID)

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


async def test_create_retries_a_connect_phase_transport_error() -> None:
    calls, handler = _raising_handler(lambda request: httpx2.ConnectError("boom", request=request))
    _delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3)

    async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
        reply = await assembler.create_component(intent=INTENT, caller=Caller.EXTERNAL)

    assert isinstance(reply, Refusal)
    assert len(calls) == settings.upstream_max_attempts


@pytest.mark.parametrize(
    "first",
    [
        httpx2.ReadTimeout("boom", request=httpx2.Request("POST", "http://test")),
        _bad_proxy(httpx2.Response(504)),
    ],
    ids=["read-timeout", "gateway-timeout"],
)
async def test_create_retries_with_the_same_idempotency_key(
    first: httpx2.Response | Exception,
) -> None:
    requests, handler = _sequence_handler(first, _note_created())
    _delays, sleep = _recording_sleep()
    async with _assembler(handler, sleep=sleep) as assembler:
        reply = await assembler.create_component(intent=_NOTE, caller=Caller.EXTERNAL)

    assert isinstance(reply, WriteReply)
    assert (reply.component_id, reply.write_token) == (_COMPONENT_ID, None)
    timed_out, saved = requests
    assert timed_out.headers["Idempotency-Key"] == saved.headers["Idempotency-Key"]
    assert timed_out.content == saved.content
    assert all(r.url.path == "/v2/components" for r in requests)


async def test_an_owner_read_before_revision_retries_a_transport_error() -> None:
    calls, handler = _raising_handler(lambda request: httpx2.ReadTimeout("boom", request=request))
    _delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3, dfo_caller_principal=_CHART_PRINCIPAL)
    owner = (
        base64.urlsafe_b64encode(
            json.dumps({"tier": "user", "exp": int(time.time()) + 600}).encode()
        )
        .decode()
        .rstrip("=")
    )
    marker = current_visitor_token.set(f"header.{owner}.signature")
    try:
        with supplied_caller("conversation:" + "4" * 32):
            async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
                reply = await assembler.revise_component(
                    component_id=_COMPONENT_ID,
                    patch={"title": "New"},
                    write_token="",
                    caller=Caller.FIRST_PARTY,
                )
    finally:
        current_visitor_token.reset(marker)

    assert isinstance(reply, Refusal)
    assert reply.error == "transient_unavailable"
    assert [(r.method, r.url.path) for r in calls] == [
        ("GET", _COMPONENT_PATH)
    ] * settings.upstream_max_attempts


async def test_get_component_retries_a_read_phase_transport_error() -> None:
    calls, handler = _raising_handler(lambda request: httpx2.ReadTimeout("boom", request=request))
    _delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3)

    async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
        reply = await assembler.get_component(component_id=_COMPONENT_ID)

    assert isinstance(reply, Refusal)
    assert len(calls) == settings.upstream_max_attempts


async def test_create_retries_a_retryable_5xx_problem_response() -> None:
    calls, handler = _counting_handler(problem_response("service_unavailable"))
    _delays, sleep = _recording_sleep()
    settings = _settings(upstream_max_attempts=3, upstream_backoff_base_s=1)

    async with _assembler(handler, settings=settings, sleep=sleep) as assembler:
        reply = await assembler.create_component(intent=_NOTE, caller=Caller.EXTERNAL)

    assert isinstance(reply, Refusal)
    assert reply.error == "service_unavailable"
    assert len(calls) == settings.upstream_max_attempts


# --- request()'s own exceptions (used directly by callers other than the five) --


async def test_request_raises_platform_error_on_a_terminal_failure() -> None:
    _calls, handler = _counting_handler(problem_response("forbidden"))

    async with _assembler(handler) as assembler:
        with pytest.raises(PlatformError) as exc_info:
            await assembler.request(
                "GET",
                _RELEASE_PATH,
                route=_RELEASE_PATH,
            )

    assert exc_info.value.status == 403
    assert exc_info.value.code == "forbidden"


async def test_request_raises_platform_transport_error_when_every_attempt_fails() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("boom", request=request)

    _delays, sleep = _recording_sleep()

    async with _assembler(handler, sleep=sleep) as assembler:
        with pytest.raises(PlatformTransportError):
            await assembler.request(
                "GET",
                _RELEASE_PATH,
                route=_RELEASE_PATH,
            )


async def test_a_bare_v2_read_never_writes_a_legacy_mint_record(
    materialisation_store: InMemoryMaterialisationStore,
) -> None:
    requests, handler = _sequence_handler(
        _latest_dataset(_NEWEST_REF), _version_drawing(_NEWEST_REF)
    )
    asked = _lookup_answering(_lookup_unreachable)
    try:
        async with _assembler(handler) as assembler:
            view = await assembler.get_frame_view(frame_ref={"spec_id": _NEWEST_REF.spec_id})
    finally:
        set_record_lookup(None)

    assert view == {**_NEWEST_REF.model_dump(), "dimensions": {}}
    assert [r.url.path for r in requests] == [
        f"/v2/datasets/{_NEWEST_REF.spec_id}",
        _drawing_path(_NEWEST_REF),
    ]
    assert asked == []
    assert await materialisation_store.get_mint_record(_NEWEST_REF) is None


async def test_a_bare_v2_create_writes_the_version_it_discovered(
    materialisation_store: InMemoryMaterialisationStore,
) -> None:
    dataset_path = f"/v2/datasets/{_NEWEST_REF.spec_id}"
    created = httpx2.Response(
        201,
        json=component(_COMPONENT_ID, kind="line", revision=1),
        headers={"Location": _COMPONENT_PATH, "ETag": '"0123456789abcdef"'},
    )
    requests, handler = _sequence_handler(
        _latest_dataset(_NEWEST_REF), created, _component_drawing(1)
    )
    async with _assembler(handler) as assembler:
        reply = await assembler.create_component(
            intent={**INTENT, "frame_ref": {"spec_id": _NEWEST_REF.spec_id}},
            caller=Caller.EXTERNAL,
        )

    assert isinstance(reply, WriteReply)
    assert [r.url.path for r in requests] == [dataset_path, "/v2/components", _COMPONENT_DRAWING]
    assert json.loads(requests[1].content)["source"] == {
        "dataset": _NEWEST_REF.spec_id,
        "version": _NEWEST_REF.content_version,
    }
    assert await materialisation_store.get_mint_record(_NEWEST_REF) is None


async def test_a_rebuilt_v2_frame_does_not_mint_a_legacy_record(
    materialisation_store: InMemoryMaterialisationStore,
) -> None:
    facts = version_facts(_NEWEST_REF.spec_id, _NEWEST_REF.content_version)
    requests, handler = _sequence_handler(
        problem_response("version_expired"),
        httpx2.Response(200, json=facts),
        _version_drawing(_NEWEST_REF),
    )
    async with _assembler(handler) as assembler:
        view = await assembler.get_frame_view(
            frame_ref=_DERIVED_REF.model_dump(), rebuild_lost_frames=True
        )

    assert not isinstance(view, Refusal)
    assert view["content_version"] == _NEWEST_REF.content_version
    assert _DERIVED_REF.content_version in view[FRAME_NOTE_KEY]
    assert [r.url.path for r in requests] == [
        _drawing_path(_DERIVED_REF),
        f"/v2/datasets/{_NEWEST_REF.spec_id}/versions",
        _drawing_path(_NEWEST_REF),
    ]
    assert await materialisation_store.get_mint_record(_NEWEST_REF) is None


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


def test_a_content_keyed_token_changes_with_the_composition_id() -> None:
    key = content_key.chart_key(_CHART_PRINCIPAL)
    tokens = {
        content_key.content_keyed_token(
            key, release="2026.8.0", composition_id=composition_id, intent=INTENT
        )
        for composition_id in (None, "comp_1", "comp_2")
    }

    assert len(tokens) == 3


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
