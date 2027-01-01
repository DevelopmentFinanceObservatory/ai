"""Tests for `download_data` on a frame a dfo-apis `/v2` dataset version holds."""

from __future__ import annotations

import base64
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import LEGACY_TRACE_FORMAT, MaterialisationTrace
from common.mcp.frame_line import frame_line
from common.mcp.meta_keys import EXPORT_META_KEY
from common.service.caller import current_visitor_token, set_supplied_caller
from data_mcp.export import version_file
from data_mcp.export.tool import download_data
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import check_body, problem_response, route_codes

from ..support.upstream_client import SyncHandler, _client, _settings, text_of

SITE = "https://developmentfinance.org"
DATASET = "spec_" + "1" * 32
VERSION = "cv_" + "2" * 32
# The pair `get_data` registers a version's frame read with the places' types under.
RENDERING = "cv_" + "3" * 32
VERSION_PATH = f"/v2/datasets/{DATASET}/versions/{VERSION}"


def _facts(**overrides: Any) -> dict[str, Any]:
    """Version facts as dfo-apis' route 10 answers them, held to the contract's
    `VersionFacts`."""
    files: dict[str, dict[str, Any]] = {
        "csv": {
            "href": f"{VERSION_PATH}/data?format=csv",
            "bytes": 1895,
            "sha256": "a" * 64,
            "state": "stored",
        },
        "parquet": {
            "href": f"{VERSION_PATH}/data?format=parquet",
            "bytes": 4201,
            "sha256": "b" * 64,
            "state": "stored",
        },
        "xlsx": {"href": f"{VERSION_PATH}/data?format=xlsx", "state": "pending"},
        "bundle": {"href": f"{VERSION_PATH}/data?format=bundle", "state": "pending"},
    }
    facts = {
        "id": VERSION,
        "dataset": {"id": DATASET, "href": f"/v2/datasets/{DATASET}"},
        "built_at": "2026-12-16T11:00:41Z",
        "cite_as": f"https://data.example/v/{VERSION}",
        "coverage": {"to": 2022, "from": 2018, "rows": 5, "places": 1, "series": 1},
        "citation": [
            {
                "url": "https://data-explorer.oecd.org/vis?tm=dac2a",
                "source": "OECD DAC2A",
                "licence": "OECD Terms and Conditions",
            }
        ],
        "rows_sha256": "c" * 64,
        "series": [],
        "series_total": 1,
        "files": files,
        **({} if "retention" in overrides else _RETENTION),
        **overrides,
    }
    check_body("VersionFacts", facts)
    return facts


_RETENTION = {"retention": "temporary", "expires_at": "2027-01-15T11:00:41Z"}
DATA_PATH = f"{VERSION_PATH}/data"
# Route 11's answer for a stored file: a redirect to a signed storage URL, which no
# test serves, so a client that followed it would fail the test.
STORED = httpx2.Response(302, headers={"Location": "https://storage.test/signed?sig=1"})


def _v2_door(
    requests: list[httpx2.Request],
    *,
    version: dict[str, Any] | httpx2.Response | None = None,
    retention: dict[str, Any] | None = None,
    file: httpx2.Response = STORED,
) -> SyncHandler:
    """dfo-apis serving the `/v2` version `VERSION` on routes 10 and 11, which answers
    `version` on route 10, a body or a whole reply, or its facts with the `retention` members given, and `file` on
    route 11. Every other request, the version list (route 9), the version request
    (route 8), the version 1 exports door and a storage URL included, fails the test."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        path = request.url.path
        if (request.method, path) == ("GET", VERSION_PATH):
            if isinstance(version, httpx2.Response):
                return version
            return httpx2.Response(
                200, json=version or (_facts(**retention) if retention else _facts())
            )
        if (request.method, path) == ("GET", DATA_PATH):
            return file
        raise AssertionError(f"unexpected {request.method} {path}")

    return handler


@pytest.fixture
async def store() -> AsyncIterator[InMemoryMaterialisationStore]:
    held = InMemoryMaterialisationStore()
    set_store(held)
    yield held
    set_store(None)


def _holds(
    store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch, *, rendering: str
) -> None:
    """The store holds `{DATASET, rendering}` with no mint record, under the trace
    `get_data` writes for a frame it read from `VERSION`."""

    async def get_trace(ref: FrameRef) -> MaterialisationTrace | None:
        if ref != FrameRef(spec_id=DATASET, content_version=rendering):
            return None
        return MaterialisationTrace(
            upstream_trace={},
            spec_id=DATASET,
            content_version=rendering,
            dataset_content_version=VERSION,
            v2_version=True,
        )

    monkeypatch.setattr(store, "get_trace", get_trace)


async def _call(handler: SyncHandler, arguments: dict[str, Any]) -> CallToolResult:
    async with _client(handler, settings=_settings(dfo_site_origin=SITE)) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            return await client.call_tool("download_data", arguments, raise_on_error=False)


@pytest.mark.parametrize(
    ("file_format", "bundle", "key", "name", "size"),
    [
        ("csv", False, "csv", f"{VERSION}.csv", 1895),
        ("parquet", False, "parquet", f"{VERSION}.parquet", 4201),
        ("xlsx", False, "xlsx", f"{VERSION}.xlsx", None),
        ("csv", True, "bundle", f"{VERSION}.zip", None),
    ],
)
@pytest.mark.parametrize("rendering", [RENDERING, VERSION], ids=["rendering", "canonical"])
async def test_a_frame_read_from_a_version_exports_the_link_to_its_stored_file(
    store: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
    rendering: str,
    file_format: str,
    bundle: bool,
    key: str,
    name: str,
    size: int | None,
) -> None:
    """A frame `get_data` read from a `/v2` version, held with no mint record, exports
    the route 11 link of the version its trace names, on the public site, read from
    routes 10 and 9: no version 1 exports door. A file the facts give no bytes and
    SHA-256 for, written after the build, is asked of route 11 once, its redirect
    unfollowed."""
    _holds(store, monkeypatch, rendering=rendering)
    requests: list[httpx2.Request] = []
    frame = {"spec_id": DATASET, "content_version": rendering}

    result = await _call(
        _v2_door(requests), {"frame_ref": frame, "format": file_format, "bundle": bundle}
    )

    assert not result.is_error, text_of(result)
    probed = [("GET", DATA_PATH, key)] if size is None else []
    assert [(r.method, r.url.path, r.url.params.get("format")) for r in requests] == [
        ("GET", VERSION_PATH, None),
        *probed,
    ]
    url = f"{SITE}{VERSION_PATH}/data?format={key}"
    exported = {"spec_id": DATASET, "content_version": VERSION}
    structured = result.structured_content
    assert structured is not None
    assert {k: structured[k] for k in ("url", "file_name", "bytes", "rows", "expires_at")} == {
        "url": url,
        "file_name": name,
        "bytes": size,
        "rows": 5,
        "expires_at": _RETENTION["expires_at"],
    }
    assert (structured["frame_ref"], structured["exported_frame_ref"]) == (frame, exported)
    assert result.meta is not None
    assert result.meta[EXPORT_META_KEY]["link"]["uri"] == url
    digest = text_of(result)
    assert frame_line(**frame) in digest
    assert ("Dataset version:" in digest) == (frame != exported)
    if frame != exported:
        assert f"content_version={VERSION}" in digest.split("Dataset version:")[1]
        assert frame_line(**exported) not in digest


async def test_a_version_pair_the_store_does_not_hold_exports_that_version(
    store: InMemoryMaterialisationStore,
) -> None:
    """The pair dfo-apis names a version by, passed as the frame, exports that version."""
    requests: list[httpx2.Request] = []
    frame = {"spec_id": DATASET, "content_version": VERSION}

    result = await _call(_v2_door(requests), {"frame_ref": frame})

    assert not result.is_error, text_of(result)
    structured = result.structured_content
    assert structured is not None
    assert structured["exported_frame_ref"] == frame


async def test_a_pinned_version_1_pair_exports_the_version_it_is_kept_as(
    store: InMemoryMaterialisationStore,
) -> None:
    """Route 10 answers a pinned version 1 pair with 308 to the version it is stored as,
    which the export follows to that version's own dataset."""
    old = f"/v2/datasets/{'spec_' + '9' * 32}/versions/{'cv_' + '8' * 32}"
    requests: list[httpx2.Request] = []
    door = _v2_door(requests)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == old:
            requests.append(request)
            return httpx2.Response(308, headers={"Location": VERSION_PATH})
        return door(request)

    frame = {"spec_id": "spec_" + "9" * 32, "content_version": "cv_" + "8" * 32}
    result = await _call(handler, {"frame_ref": frame})

    assert not result.is_error, text_of(result)
    assert [(r.method, r.url.path) for r in requests] == [
        ("GET", old),
        ("GET", VERSION_PATH),
    ]
    structured = result.structured_content
    assert structured is not None
    assert structured["exported_frame_ref"] == {"spec_id": DATASET, "content_version": VERSION}


async def test_a_legacy_trace_exports_the_version_dfo_apis_serves_under_its_pair(
    store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frame held under a trace stored before it kept `v2_version` cannot say whether a
    `/v2` version holds it. The version route redirects its pair to the version it is
    kept as, and that version is the one exported."""

    async def get_trace(ref: FrameRef) -> MaterialisationTrace | None:
        return MaterialisationTrace(
            upstream_trace={},
            spec_id=DATASET,
            content_version=RENDERING,
            dataset_content_version=VERSION,
            format_version=LEGACY_TRACE_FORMAT,
        )

    monkeypatch.setattr(store, "get_trace", get_trace)

    old = f"/v2/datasets/{DATASET}/versions/{RENDERING}"

    def redirected(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == old
        return httpx2.Response(308, headers={"Location": VERSION_PATH})

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(redirected, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    requests: list[httpx2.Request] = []
    door = _v2_door(requests)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == old:
            requests.append(request)
            return redirected(request)
        return door(request)

    try:
        result = await _call(
            handler, {"frame_ref": {"spec_id": DATASET, "content_version": RENDERING}}
        )
    finally:
        await reset_record_lookup()

    assert not result.is_error, text_of(result)
    assert [(r.method, r.url.path) for r in requests] == [
        ("GET", old),
        ("GET", VERSION_PATH),
    ]
    structured = result.structured_content
    assert structured is not None
    assert structured["exported_frame_ref"] == {"spec_id": DATASET, "content_version": VERSION}


@pytest.mark.parametrize(
    ("code", "refused"),
    [
        ("version_expired", ("frame_unavailable", "version_expired")),
        ("version_unknown", ("frame_unavailable", "version_unknown")),
        ("not_found", ("frame_unavailable", "not_found")),
        ("version_withdrawn", ("version_withdrawn", None)),
    ],
)
async def test_a_frame_whose_version_dfo_apis_no_longer_serves_refuses_by_why(
    store: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    refused: tuple[str, str | None],
) -> None:
    """A frame the store names a version for, which dfo-apis answers as gone or
    unknown, refuses `frame_unavailable` with dfo-apis' code, and a withdrawn one, which
    `get_data` cannot read again, as that. No version 1 door is asked."""
    _holds(store, monkeypatch, rendering=RENDERING)
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return problem_response(code)

    result = await _call(handler, {"frame_ref": {"spec_id": DATASET, "content_version": RENDERING}})

    assert result.is_error
    assert result.structured_content is not None
    stated = result.structured_content
    assert (stated["code"], stated.get("upstream_code")) == refused
    assert [r.url.path for r in requests] == [VERSION_PATH]


def test_a_version_is_read_as_not_held_or_gone_only_on_codes_its_route_lists() -> None:
    codes = version_file._NOT_HELD_CODES | version_file._GONE_CODES
    assert codes <= route_codes("GET", "/v2/datasets/{id}/versions/{cv}")


async def test_a_failed_frame_read_refuses_retryably_without_a_call(
    store: InMemoryMaterialisationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def get_trace(ref: FrameRef) -> MaterialisationTrace | None:
        raise OSError("storage unreachable")

    monkeypatch.setattr(store, "get_trace", get_trace)
    requests: list[httpx2.Request] = []

    result = await _call(
        _v2_door(requests), {"frame_ref": {"spec_id": DATASET, "content_version": RENDERING}}
    )

    assert result.is_error
    assert result.structured_content is not None
    assert result.structured_content["code"] == "service_unavailable"
    assert requests == []


@pytest.mark.parametrize(
    ("retention", "stated", "said"),
    [
        (_RETENTION, "temporary", "it opens until the version expires on 2027-01-15"),
        ({"retention": "kept"}, "kept", "it opens while DFO keeps this version"),
        ({"retention": "permanent"}, "permanent", "no key needed, no expiry"),
        ({"retention": "archived"}, "temporary", "the version states no expiry date"),
    ],
    ids=["expires", "kept", "permanent", "unknown"],
)
async def test_the_link_line_states_how_long_the_version_keeps_the_file(
    store: InMemoryMaterialisationStore, retention: dict[str, Any], stated: str, said: str
) -> None:
    """The link line says until when the version's file is served: its `expires_at`
    date, while it is kept, or with no expiry once it is permanent. A retention the
    contract does not list reads as temporary with no known expiry."""
    requests: list[httpx2.Request] = []
    frame = {"spec_id": DATASET, "content_version": VERSION}

    unlisted = None
    if retention["retention"] == "archived":
        unlisted = off_contract(
            httpx2.Response(200, json={**_facts(retention="kept"), **retention}),
            reason="a retention the contract does not list, which reads as temporary",
        )

    result = await _call(
        _v2_door(requests, version=unlisted, retention=retention), {"frame_ref": frame}
    )

    assert not result.is_error, text_of(result)
    (link_line,) = [line for line in text_of(result).splitlines() if line.startswith("Link: ")]
    assert said in link_line
    assert result.structured_content is not None
    assert result.structured_content["retention"] == stated
    assert "kept" not in result.structured_content


@pytest.mark.parametrize(
    ("file_format", "bundle", "name"),
    [("xlsx", False, f"{VERSION}.xlsx"), ("csv", True, f"{VERSION}.zip")],
    ids=["xlsx", "bundle"],
)
async def test_a_file_still_being_written_refuses_with_route_11s_wait_and_no_link(
    store: InMemoryMaterialisationStore, file_format: str, bundle: bool, name: str
) -> None:
    """Route 10 lists the xlsx and bundle links whatever their file jobs' state. Route
    11 answering `503 file_pending` refuses `operation_still_processing` with its wait,
    and the result links nothing."""
    requests: list[httpx2.Request] = []
    pending = problem_response(
        "service_unavailable", cause="file_pending", retry_after=8, headers={"Retry-After": "8"}
    )
    frame = {"spec_id": DATASET, "content_version": VERSION}

    result = await _call(
        _v2_door(requests, file=pending),
        {"frame_ref": frame, "format": file_format, "bundle": bundle},
    )

    assert result.is_error
    structured = result.structured_content
    assert structured is not None
    assert (structured["code"], structured["retry_mode"], structured["retry_after_s"]) == (
        "operation_still_processing",
        "retry_after_delay",
        8.0,
    )
    assert structured["fix"] == {"file_name": name}
    assert "Link:" not in text_of(result)
    assert SITE not in text_of(result)
    assert not (result.meta or {}).get(EXPORT_META_KEY)
    # One unretried probe.
    assert [r.url.path for r in requests].count(DATA_PATH) == 1


async def test_a_file_route_11_refuses_maps_its_problem() -> None:
    """A route 11 refusal other than `file_pending` refuses as its problem maps, with no
    link."""
    requests: list[httpx2.Request] = []
    refused = problem_response("not_found")
    frame = {"spec_id": DATASET, "content_version": VERSION}

    result = await _call(_v2_door(requests, file=refused), {"frame_ref": frame, "format": "xlsx"})

    assert result.is_error
    structured = result.structured_content
    assert structured is not None
    assert structured["upstream_code"] == "not_found"
    assert structured["code"] != "operation_still_processing"
    assert "Link:" not in text_of(result)


async def test_every_read_of_a_studio_visitors_download_carries_the_visitors_token(
    store: InMemoryMaterialisationStore,
) -> None:
    """The version's facts and the check of a file written after the build are `/v2`
    reads, so each carries the token; storage, whose redirect is unfollowed,
    gets none."""
    claims = base64.urlsafe_b64encode(
        json.dumps({"tier": "user", "exp": int(time.time()) + 120}).encode()
    )
    token = f"header.{claims.decode().rstrip('=')}.signature"
    requests: list[httpx2.Request] = []
    settings = _settings(dfo_site_origin=SITE, dfo_caller_principal="relay")
    marker = current_visitor_token.set(token)
    set_supplied_caller("conversation:" + "4" * 32)
    try:
        async with _client(_v2_door(requests), settings=settings) as upstream:
            client_holder.set_client(upstream)
            result = await download_data(
                frame_ref={"spec_id": DATASET, "content_version": VERSION}, format="xlsx"
            )
    finally:
        set_supplied_caller(None)
        current_visitor_token.reset(marker)

    assert result.structured_content is not None
    assert result.structured_content["url"] == f"{SITE}{VERSION_PATH}/data?format=xlsx"
    assert [request.url.path for request in requests][-1] == DATA_PATH
    assert {request.headers.get("authorization") for request in requests} == {f"Bearer {token}"}
