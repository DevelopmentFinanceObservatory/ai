"""Tests for the `export_data` tool against a faked dfo-apis exports door."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import set_record_lookup
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.frame_line import frame_line
from common.mcp.meta_keys import EXPORT_META_KEY
from common.service.caller import (
    CALLER_HEADER,
    CALLER_PRINCIPAL_HEADER,
    SURFACE_HEADER,
    conversation_caller,
    supplied_caller,
)
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.deadline import EXTERNAL_CALL_BUDGET, use_call_budget
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.upstream_client import SyncHandler, _client, _problem_body, _settings, text_of

SITE = "https://developmentfinance.org"
EXPORT_ID = "exp_" + "a" * 32
SIGNED = "https://storage.googleapis.com/pinned/sha256:abc?X-Goog-Signature=secret"
PRINCIPAL = "principal-secret"
ADDRESS = "ip:" + "0" * 32
ACCOUNT = "user:" + "1" * 32

FETCHED = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "2" * 32}
DERIVED = {"spec_id": "ops_" + "3" * 32, "content_version": "ocv_" + "4" * 32}
# The version the exports door resolves a bare spec_id to: the newest it holds.
NEWEST = "cv_" + "5" * 32

_MEDIA_TYPES = {
    "csv": "text/csv",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "parquet": "application/vnd.apache.parquet",
}


def _facts(body: dict[str, Any]) -> dict[str, Any]:
    """The 200 body the exports door answers for the prepare `body`."""
    file_format = body.get("format", "csv")
    bundle = body.get("bundle", False)
    return {
        "export_id": EXPORT_ID,
        "url_path": f"/api/datasets/exports/{EXPORT_ID}",
        "file_name": f"oda-ghana.{'zip' if bundle else file_format}",
        "media_type": "application/zip" if bundle else _MEDIA_TYPES[file_format],
        "format": file_format,
        "bundle": bundle,
        "bytes": 48213,
        "rows": 1240,
        "columns": 14,
        "sha256": "f" * 64,
        "frame": {"content_version": NEWEST, **body["frame"]},
        "citation": "OECD (2026), Creditor Reporting System.",
        "licences": [
            {
                "source": "dc/s/Oecd",
                "label": "OECD CRS",
                "licence": "OECD Terms and Conditions",
                "url": "https://www.oecd.org/terms",
            },
            {"source": "dc/s/WorldBank", "label": "World Bank WDI", "licence": None, "url": None},
        ],
        "pinned": True,
    }


# What dfo-apis answers a `/v2` read of an id or pair it holds no version under.
_NO_VERSION = {"code": "not_found", "action": "stop", "status": 404}


def _no_version(request: httpx2.Request) -> httpx2.Response | None:
    """The `/v2` answer of a dfo-apis that holds no `/v2` version under the frame, so
    the export goes to the version 1 door; `None` for any other path."""
    if request.url.path.startswith("/v2/"):
        return httpx2.Response(404, json=_NO_VERSION)
    return None


def _door(requests: list[httpx2.Request]) -> SyncHandler:
    """The exports door: the prepare answers its facts, and the link answers 302 to a
    signed URL, which the tool must never request. It holds no `/v2` version."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        if (answer := _no_version(request)) is not None:
            return answer
        requests.append(request)
        if request.method == "GET" and request.url.path.startswith("/api/datasets/exports/"):
            return httpx2.Response(302, headers={"Location": SIGNED})
        assert (request.method, request.url.path) == ("POST", "/api/datasets/exports")
        return httpx2.Response(200, json=_facts(json.loads(request.content)))

    return handler


def _refusing(status: int, code: str, **extra: object) -> SyncHandler:
    headers = extra.pop("headers", {})
    assert isinstance(headers, dict)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if (answer := _no_version(request)) is not None:
            return answer
        # The probe a `not_found` sends to tell an unmounted surface from a missing id.
        if request.url.path == "/api/datasets/capabilities":
            return httpx2.Response(200, json={})
        return httpx2.Response(
            status,
            content=_problem_body(code=code, retryable=status >= 500, **extra),
            headers=headers,
        )

    return handler


@pytest.fixture(autouse=True)
async def _fetched_frame_recorded() -> AsyncIterator[None]:
    """`FETCHED` has the mint record `get_data` writes for a default mint."""
    store = InMemoryMaterialisationStore()
    await store.put_mint_record(
        MintRecord(
            frame=FrameRef(**FETCHED),
            dataset=FrameRef(**FETCHED),
            options={"format": "parquet", "bundle": False, "layout": "frame"},
        )
    )
    set_store(store)
    yield
    set_store(None)


async def _call(
    handler: SyncHandler, arguments: dict[str, Any], **settings: object
) -> CallToolResult:
    async with _client(handler, settings=_settings(dfo_site_origin=SITE, **settings)) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            return await client.call_tool("export_data", arguments, raise_on_error=False)


async def test_a_prepare_gets_the_time_left_in_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given: list[float] = []
    request = UpstreamClient.request

    async def spied(self: UpstreamClient, *args: Any, **kwargs: Any) -> httpx2.Response:
        given.append(kwargs["deadline"].remaining())
        return await request(self, *args, **kwargs)

    monkeypatch.setattr(UpstreamClient, "request", spied)
    with use_call_budget(replace(EXTERNAL_CALL_BUDGET, deadline_s=30.0)):
        await _call(_door([]), {"frame_ref": FETCHED})

    assert 0 < given[0] <= 30.0


@pytest.mark.parametrize("bundle", [False, True], ids=["file", "bundle"])
@pytest.mark.parametrize("file_format", ["csv", "xlsx", "parquet"])
@pytest.mark.parametrize("frame", [FETCHED, DERIVED], ids=["fetched", "derived"])
async def test_an_export_answers_the_public_link_and_the_file_facts(
    frame: dict[str, str], file_format: str, bundle: bool
) -> None:
    requests: list[httpx2.Request] = []

    result = await _call(
        _door(requests), {"frame_ref": frame, "format": file_format, "bundle": bundle}
    )

    assert not result.is_error
    assert [json.loads(r.content) for r in requests] == [
        {"frame": frame, "format": file_format, "bundle": bundle}
    ]
    url = f"{SITE}/api/datasets/exports/{EXPORT_ID}"
    facts = _facts({"frame": frame, "format": file_format, "bundle": bundle})
    assert result.structured_content == {
        "url": url,
        "file_name": facts["file_name"],
        "media_type": facts["media_type"],
        "bytes": 48213,
        "rows": 1240,
        "columns": 14,
        "sha256": "f" * 64,
        "frame_ref": frame,
        "exported_frame_ref": frame,
        "citation": facts["citation"],
        "licences": facts["licences"],
        "pinned": True,
    }
    assert [block.type for block in result.content] == ["text"]
    digest = text_of(result)
    assert url in digest
    (columns,) = [line for line in digest.splitlines() if line.startswith("Columns:")]
    assert ("_label column beside" in columns) == frame["spec_id"].startswith("spec_")


@pytest.mark.parametrize(
    ("frame", "bundle", "file_line", "columns_line"),
    [
        (
            DERIVED,
            False,
            "File: oda-ghana.csv (1,240 rows, 14 columns, 47.1 KB)",
            "Columns: as the computed result holds them, with no _label columns.",
        ),
        (
            FETCHED,
            True,
            "File: oda-ghana.zip (CSV in a zip with README.md, datapackage.json and "
            "CITATION.cff; 1,240 rows, 14 columns, 47.1 KB)",
            "Columns: one row per observation, with a _label column beside each code.",
        ),
    ],
    ids=["derived-file", "fetched-bundle"],
)
async def test_the_digest_states_the_file_its_link_citation_licences_and_columns(
    frame: dict[str, str], bundle: bool, file_line: str, columns_line: str
) -> None:
    """The file with its shape and size, the link, the exported frame, the citation, each
    licence, then the columns it holds. The hash stays in `structuredContent`."""
    result = await _call(_door([]), {"frame_ref": frame, "bundle": bundle})

    assert text_of(result) == "\n".join(
        [
            file_line,
            f"Link: {SITE}/api/datasets/exports/{EXPORT_ID} (no key needed, no expiry)",
            frame_line(**frame),
            "Citation: OECD (2026), Creditor Reporting System.",
            "Licences:",
            "- OECD CRS: OECD Terms and Conditions (https://www.oecd.org/terms)",
            "- World Bank WDI: licence not stated",
            columns_line,
        ]
    )


async def test_no_signed_url_reaches_the_result() -> None:
    requests: list[httpx2.Request] = []

    result = await _call(_door(requests), {"frame_ref": FETCHED})

    assert [r.method for r in requests] == ["POST"]
    dumped = json.dumps(result.structured_content) + "".join(
        str(block.model_dump()) for block in result.content
    )
    assert "storage.googleapis.com" not in dumped
    assert "Signature" not in dumped


async def test_a_bare_spec_id_exports_the_version_the_platform_resolves() -> None:
    requests: list[httpx2.Request] = []

    result = await _call(_door(requests), {"frame_ref": {"spec_id": FETCHED["spec_id"]}})

    assert not result.is_error
    assert [json.loads(r.content)["frame"] for r in requests] == [{"spec_id": FETCHED["spec_id"]}]
    resolved = {"spec_id": FETCHED["spec_id"], "content_version": NEWEST}
    assert result.structured_content is not None
    assert result.structured_content["frame_ref"] == resolved
    assert text_of(result).count(frame_line(**resolved)) == 1
    url = f"{SITE}/api/datasets/exports/{EXPORT_ID}"
    assert text_of(result).count(url) == 1
    assert (result.meta or {})[EXPORT_META_KEY] == {
        "link": {
            "type": "resource_link",
            "uri": url,
            "name": "oda-ghana.csv",
            "mimeType": "text/csv",
            "size": 48213,
        },
        "frame_ref": resolved,
        "exported_frame_ref": resolved,
    }


async def test_the_pair_a_bare_export_names_exports_on_a_later_call() -> None:
    store = InMemoryMaterialisationStore()
    named = {"spec_id": FETCHED["spec_id"], "content_version": NEWEST}
    requests: list[httpx2.Request] = []

    set_store(store)
    bare = await _call(_door(requests), {"frame_ref": {"spec_id": named["spec_id"]}})
    # The server's lifespan closes the store it found.
    set_store(store)
    later = await _call(_door(requests), {"frame_ref": named})

    assert bare.structured_content is not None
    assert later.structured_content is not None
    assert later.structured_content["frame_ref"] == bare.structured_content["frame_ref"] == named
    assert [json.loads(r.content)["frame"] for r in requests] == [
        {"spec_id": named["spec_id"]},
        named,
    ]


async def test_a_bare_derived_id_refuses_frame_ref_incomplete_without_a_call() -> None:
    requests: list[httpx2.Request] = []

    result = await _call(_door(requests), {"frame_ref": {"spec_id": DERIVED["spec_id"]}})

    assert result.is_error
    assert result.structured_content is not None
    assert result.structured_content["code"] == "frame_ref_incomplete"
    assert result.structured_content["retry_mode"] == "correct_and_retry"
    assert requests == []


@pytest.mark.parametrize(
    ("caller", "principal", "sent"),
    [
        (
            ADDRESS,
            PRINCIPAL,
            {CALLER_PRINCIPAL_HEADER: PRINCIPAL, CALLER_HEADER: ADDRESS, SURFACE_HEADER: "mcp"},
        ),
        (
            ACCOUNT,
            PRINCIPAL,
            {CALLER_PRINCIPAL_HEADER: PRINCIPAL, CALLER_HEADER: ACCOUNT, SURFACE_HEADER: "mcp"},
        ),
        (ADDRESS, None, {}),
        (ACCOUNT, None, {}),
        (
            conversation_caller("c1"),
            PRINCIPAL,
            {CALLER_PRINCIPAL_HEADER: PRINCIPAL, CALLER_HEADER: conversation_caller("c1")},
        ),
    ],
    ids=[
        "website-caller",
        "account-caller",
        "no-principal",
        "no-principal-account",
        "harness-caller",
    ],
)
async def test_the_prepare_names_its_caller_beside_the_principal(
    caller: str, principal: str | None, sent: dict[str, str]
) -> None:
    requests: list[httpx2.Request] = []

    with supplied_caller(caller):
        await _call(_door(requests), {"frame_ref": FETCHED}, dfo_caller_principal=principal)

    (request,) = requests
    named = {
        name: request.headers[name]
        for name in (CALLER_PRINCIPAL_HEADER, CALLER_HEADER, SURFACE_HEADER)
        if name in request.headers
    }
    assert named == sent


@pytest.mark.parametrize(
    ("handler", "code", "retry_mode", "fix", "retry_after_s"),
    [
        (
            _refusing(422, "over_ceiling", ceiling_kind="rows", count=300000, cap=250000),
            "over_ceiling",
            "correct_and_retry",
            {"format": "parquet"},
            None,
        ),
        (
            _refusing(429, "allowance_exhausted", headers={"Retry-After": "3600"}),
            "allowance_exhausted",
            "do_not_retry",
            {},
            3600.0,
        ),
        (
            _refusing(503, "service_unavailable", headers={"Retry-After": "7"}),
            "service_unavailable",
            "retry_after_delay",
            None,
            7.0,
        ),
        (
            _refusing(422, "provenance_unavailable"),
            "provenance_unavailable",
            "do_not_retry",
            {},
            None,
        ),
        (
            _refusing(403, "licence_not_redistributable"),
            "licence_not_redistributable",
            "do_not_retry",
            {},
            None,
        ),
    ],
    ids=[
        "over_ceiling",
        "allowance_exhausted",
        "service_unavailable",
        "provenance_unavailable",
        "licence_not_redistributable",
    ],
)
async def test_a_refused_prepare_maps_to_the_envelope(
    handler: SyncHandler,
    code: str,
    retry_mode: str,
    fix: dict[str, Any] | None,
    retry_after_s: float | None,
) -> None:
    result = await _call(handler, {"frame_ref": FETCHED, "format": "csv"})

    assert result.is_error
    envelope = result.structured_content
    assert envelope is not None
    assert (envelope["code"], envelope["retry_mode"]) == (code, retry_mode)
    if retry_after_s is None:
        assert "retry_after_s" not in envelope
    else:
        assert envelope["retry_after_s"] == retry_after_s
    if fix is not None:
        assert envelope["fix"] == fix
    assert text_of(result) == envelope["message"]


@pytest.mark.parametrize(
    ("status", "upstream_code"),
    [
        (404, "snapshot_not_found"),
        (410, "artifact_expired"),
        (410, "snapshot_revoked"),
        (404, "spec_not_found"),
    ],
)
@pytest.mark.parametrize(
    ("frame", "fix"),
    [(FETCHED, {"next_step": "get_data"}), (DERIVED, {})],
    ids=["fetched", "derived"],
)
async def test_a_frame_the_platform_cannot_export_refuses_frame_unavailable(
    status: int, upstream_code: str, frame: dict[str, str], fix: dict[str, str]
) -> None:
    requests: list[httpx2.Request] = []
    refuse = _refusing(status, upstream_code)

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return refuse(request)

    result = await _call(handler, {"frame_ref": frame})

    envelope = result.structured_content
    assert envelope is not None
    assert (
        envelope["code"],
        envelope["retry_mode"],
        envelope["upstream_code"],
        envelope["fix"],
    ) == (
        "frame_unavailable",
        "refresh_then_retry",
        upstream_code,
        fix,
    )
    # No fallback to another version. The one prepare is the only export call.
    assert [r.method for r in requests if r.url.path == "/api/datasets/exports"] == ["POST"]


async def test_an_answer_with_no_content_version_refuses_upstream_response_unusable() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        facts = _facts(json.loads(request.content))
        facts["frame"] = {"spec_id": FETCHED["spec_id"]}
        return httpx2.Response(200, json=facts)

    result = await _call(handler, {"frame_ref": FETCHED})

    envelope = result.structured_content
    assert envelope is not None
    assert (envelope["code"], envelope["retry_mode"]) == ("upstream_error", "do_not_retry")


async def test_a_prepare_route_that_answers_not_found_refuses_capability_unavailable() -> None:
    """A deployment without the exports route answers 404 `not_found` on its path while the
    Datasets surface is mounted. The frame itself is not in question."""
    result = await _call(_refusing(404, "not_found"), {"frame_ref": FETCHED})

    envelope = result.structured_content
    assert envelope is not None
    assert (envelope["code"], envelope["retry_mode"]) == (
        "capability_unavailable",
        "do_not_retry",
    )


async def test_a_frame_fetched_with_options_exports_the_dataset_version_its_mint_record_names() -> (
    None
):
    """A get_data frame with type columns is held under a pair dfo-apis never stored. The
    prepare names the dataset pair, the text names the version exported, and the result's
    `_meta` names both."""
    held = {"spec_id": FETCHED["spec_id"], "content_version": "cv_" + "6" * 32}
    store = InMemoryMaterialisationStore()
    await store.put_mint_record(
        MintRecord(
            frame=FrameRef(**held),
            dataset=FrameRef(**FETCHED),
            options={
                "format": "parquet",
                "bundle": False,
                "layout": "frame",
                "columns": ["observationAbout_type"],
            },
        )
    )
    set_store(store)
    requests: list[httpx2.Request] = []

    result = await _call(_door(requests), {"frame_ref": held})

    assert [json.loads(r.content)["frame"] for r in requests] == [FETCHED]
    assert result.structured_content is not None
    assert (
        result.structured_content["frame_ref"],
        result.structured_content["exported_frame_ref"],
    ) == (held, FETCHED)
    digest = text_of(result)
    assert held["content_version"] not in digest
    assert digest.count(frame_line(**FETCHED)) == 1
    export = (result.meta or {})[EXPORT_META_KEY]
    assert (export["frame_ref"], export["exported_frame_ref"]) == (held, FETCHED)


class _UnreadableMintRecords(InMemoryMaterialisationStore):
    async def get_mint_record(self, ref: FrameRef) -> MintRecord | None:
        raise OSError("store unreachable")


async def test_a_frame_no_record_names_is_exported_as_given() -> None:
    """A pair neither the store nor dfo-apis names goes to dfo-apis as given, as every
    other reader sends it."""
    held = {"spec_id": FETCHED["spec_id"], "content_version": "cv_" + "6" * 32}
    set_store(InMemoryMaterialisationStore())
    requests: list[httpx2.Request] = []

    result = await _call(_door(requests), {"frame_ref": held})

    assert [json.loads(r.content)["frame"] for r in requests] == [held]
    assert result.structured_content is not None
    assert result.structured_content["exported_frame_ref"] == held


async def test_a_frame_whose_record_names_an_option_no_root_reads_refuses_without_a_prepare() -> (
    None
):
    held = {"spec_id": FETCHED["spec_id"], "content_version": "cv_" + "6" * 32}
    store = InMemoryMaterialisationStore()
    options = {"format": "parquet", "currency": "EUR"}
    await store.put_mint_record(
        MintRecord(frame=FrameRef(**held), dataset=FrameRef(**FETCHED), options=options)
    )
    set_store(store)
    requests: list[httpx2.Request] = []

    result = await _call(_door(requests), {"frame_ref": held})

    envelope = result.structured_content
    assert envelope is not None
    assert (envelope["code"], envelope["retry_mode"], envelope["fix"]) == (
        "rendering_not_recorded",
        "correct_and_retry",
        {"next_step": "get_data", "options": ["currency"]},
    )
    assert requests == []


async def test_a_failed_read_of_the_mint_record_refuses_retryably_without_a_prepare() -> None:
    set_store(_UnreadableMintRecords())
    requests: list[httpx2.Request] = []

    result = await _call(_door(requests), {"frame_ref": FETCHED})

    envelope = result.structured_content
    assert envelope is not None
    assert (envelope["code"], envelope["retry_mode"]) == (
        "service_unavailable",
        "retry_after_delay",
    )
    assert requests == []


def _refused_name(_request: httpx2.Request) -> httpx2.Response:
    revoked = {"code": "snapshot_revoked", "retryable": False, "detail": "taken down"}
    return httpx2.Response(410, json=revoked)


def _file_gone(_request: httpx2.Request) -> httpx2.Response:
    expired = {"code": "artifact_expired", "retryable": False, "detail": "aged out"}
    return httpx2.Response(410, json=expired)


def _unreachable(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("refused", request=request)


@pytest.mark.parametrize(
    ("answer", "code", "service"),
    [
        (_refused_name, "frame_unavailable", None),
        (_file_gone, "frame_unavailable", None),
        (_unreachable, "service_unavailable", "dfo-apis"),
    ],
    ids=["revoked", "file-gone", "unreachable"],
)
async def test_a_frame_dfo_apis_cannot_name_refuses_without_a_prepare(
    answer: Callable[[httpx2.Request], httpx2.Response], code: str, service: str | None
) -> None:
    held = {"spec_id": FETCHED["spec_id"], "content_version": "cv_" + "6" * 32}
    set_store(InMemoryMaterialisationStore())
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test", transport=httpx2.MockTransport(answer), max_attempts=1
        )
    )
    requests: list[httpx2.Request] = []
    try:
        result = await _call(_door(requests), {"frame_ref": held})
    finally:
        set_record_lookup(None)

    envelope = result.structured_content
    assert envelope is not None
    assert envelope["code"] == code
    assert envelope["fix"].get("service") == service
    assert requests == []


@pytest.mark.parametrize(
    "groupby",
    [{"by": ["sector_level1"]}, {"by": ["stat_var"]}],
    ids=["breakdown", "stat-vars-sum"],
)
async def test_a_summed_frame_exports_the_pair_its_mint_record_names(
    groupby: dict[str, Any],
) -> None:
    held = {"spec_id": FETCHED["spec_id"], "content_version": "cv_" + "6" * 32}
    store = InMemoryMaterialisationStore()
    await store.put_mint_record(
        MintRecord(
            frame=FrameRef(**held),
            dataset=FrameRef(**FETCHED),
            options={"format": "parquet", "bundle": False, "layout": "frame", "groupby": groupby},
        )
    )
    set_store(store)
    requests: list[httpx2.Request] = []

    result = await _call(_door(requests), {"frame_ref": held})

    assert [json.loads(r.content)["frame"] for r in requests] == [FETCHED]
    assert result.structured_content is not None
    assert result.structured_content["exported_frame_ref"] == FETCHED
