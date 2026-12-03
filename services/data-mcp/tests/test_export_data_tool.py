"""Tests for the `export_data` tool against a faked dfo-apis exports door."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from typing import Any

import httpx2
import pytest
from common.call_limit import CallDeadline, use_call_deadline
from common.caller import (
    CALLER_HEADER,
    CALLER_PRINCIPAL_HEADER,
    SURFACE_HEADER,
    conversation_caller,
    supplied_caller,
)
from common.live_apis import LiveApisClient
from common.materialisation import (
    FrameRef,
    InMemoryMaterialisationStore,
    MintRecord,
    set_record_lookup,
    set_store,
)
from data_mcp import client_holder
from data_mcp.client import UpstreamClient
from data_mcp.deadline import EXTERNAL_CALL_BUDGET, use_call_budget
from data_mcp.server import mcp
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from mcp.types import ResourceLink

from .net_guard import no_network  # noqa: F401 -- imported for its autouse fixture
from .test_client import _client, _problem_body, _settings, text_of

Handler = Callable[[httpx2.Request], httpx2.Response]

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
# The export file's digest, as the version lists it.
EXPORTED_FILE = "sha256:" + "f" * 64
PREPARE = "/api/datasets/exports"
# The host the pin reply names, which differs from `SITE`, so the tool must carry the
# reply's `url` and build none of its own.
PAGES = "https://pages.example"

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


def _snapshot_path(frame: dict[str, str]) -> str:
    return f"/api/datasets/{frame['spec_id']}/{frame['content_version']}"


def _pin_reply(request: httpx2.Request) -> httpx2.Response:
    """The pin door's 200, its `url` the version page on `PAGES`."""
    _, _, _, spec_id, content_version, _ = request.url.path.split("/")
    pinned = {
        "id": spec_id,
        "content_version": content_version,
        "artifact_digest": json.loads(request.content)["artifact_digest"],
        "pinned_at": "2026-12-03T10:00:00Z",
        "url": f"{PAGES}/data?spec={spec_id}&v={content_version}",
    }
    return httpx2.Response(200, json={"schema_version": 1, "pinned": pinned})


def _door(
    requests: list[httpx2.Request],
    *,
    listed: list[dict[str, str]] | None = None,
    listing: Handler | None = None,
    pin: Handler = _pin_reply,
) -> Handler:
    """The exports door, the snapshot door and the pin door: the prepare answers its facts,
    the link answers 302 to a signed URL, which the tool must not request, a version lists
    `listed` (by default the export's file, pinned) unless `listing` answers in its place,
    and a pin answers `pin`."""
    files = listed if listed is not None else [{"artifact_digest": EXPORTED_FILE, "tier": "pinned"}]

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.method == "GET" and request.url.path.startswith("/api/datasets/exports/"):
            return httpx2.Response(302, headers={"Location": SIGNED})
        if request.url.path.endswith("/pin"):
            return pin(request)
        if request.method == "GET":
            if listing is not None:
                return listing(request)
            return httpx2.Response(200, json={"artifacts": files})
        assert (request.method, request.url.path) == ("POST", PREPARE)
        return httpx2.Response(200, json=_facts(json.loads(request.content)))

    return handler


def _prepares(requests: list[httpx2.Request]) -> list[dict[str, Any]]:
    """The body of each prepare among `requests`."""
    return [json.loads(r.content) for r in requests if r.url.path == PREPARE]


def _pins(requests: list[httpx2.Request]) -> list[tuple[str, dict[str, Any]]]:
    """The path and body of each pin among `requests`."""
    return [(r.url.path, json.loads(r.content)) for r in requests if r.url.path.endswith("/pin")]


def _refusing(status: int, code: str, **extra: object) -> Handler:
    headers = extra.pop("headers", {})
    assert isinstance(headers, dict)

    def handler(request: httpx2.Request) -> httpx2.Response:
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


async def _call(handler: Handler, arguments: dict[str, Any], **settings: object) -> CallToolResult:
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

    # The prepare, the listing and the pin share the call's one deadline.
    prepare, listing, pin = given
    assert 0 < prepare <= 30.0
    assert 0 < pin <= listing <= prepare


async def test_a_prepare_that_leaves_no_time_sends_no_pin() -> None:
    requests: list[httpx2.Request] = []
    door = _door(requests)

    def slow(request: httpx2.Request) -> httpx2.Response:
        # The fake answers whenever it is asked, so the prepare outlasts the deadline.
        time.sleep(0.2)
        return door(request)

    with use_call_deadline(CallDeadline.after(0.1)):
        result = await _call(slow, {"frame_ref": FETCHED})

    assert not result.is_error
    assert [r.url.path for r in requests] == [PREPARE]
    structured = result.structured_content
    assert structured is not None
    assert (structured["cite"], "snapshot_url" in structured) == ("url", False)
    assert structured["snapshot_note"]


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
    assert _prepares(requests) == [{"frame": frame, "format": file_format, "bundle": bundle}]
    url = f"{SITE}/api/datasets/exports/{EXPORT_ID}"
    facts = _facts({"frame": frame, "format": file_format, "bundle": bundle})
    fetched = frame["spec_id"].startswith("spec_")
    # A fetched frame pins its version and cites its page. A derived frame sends no pin
    # and cites its file.
    snapshot_url = f"{PAGES}/data?spec={frame['spec_id']}&v={frame['content_version']}"
    assert [(r.method, r.url.path) for r in requests] == [
        ("POST", PREPARE),
        *([("GET", _snapshot_path(frame)), ("POST", f"{_snapshot_path(frame)}/pin")] * fetched),
    ]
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
        **({"snapshot_url": snapshot_url, "cite": "snapshot_url"} if fetched else {"cite": "url"}),
    }
    (link,) = [block for block in result.content if isinstance(block, ResourceLink)]
    assert (str(link.uri), link.mime_type, link.size) == (url, facts["media_type"], 48213)
    digest = text_of(result)
    assert url in digest
    (columns,) = [line for line in digest.splitlines() if line.startswith("Columns:")]
    assert ("_label" in columns) == fetched
    (cite,) = [line for line in digest.splitlines() if line.startswith("Cite:")]
    assert (snapshot_url in cite) == fetched


async def test_the_digest_states_the_file_facts_in_order() -> None:
    """File name, format, rows and columns, size, link, citation, each licence, how long the
    file is kept, then the columns it holds."""
    result = await _call(_door([]), {"frame_ref": DERIVED})

    lines = text_of(result).splitlines()
    labels = [line.split(":", 1)[0] for line in lines if not line.startswith("- ")]
    assert labels == [
        "File",
        "Format",
        "Rows and columns",
        "Size",
        "SHA-256",
        "Link",
        "Cite",
        "Citation",
        "Licences",
        "Kept",
        "Frame",
        "Columns",
    ]
    licence_lines = [line for line in lines if line.startswith("- ")]
    assert lines.index(licence_lines[0]) == labels.index("Licences") + 1
    assert len(licence_lines) == 2
    assert f"SHA-256: {'f' * 64}" in lines


async def test_no_signed_url_reaches_the_result() -> None:
    requests: list[httpx2.Request] = []

    result = await _call(_door(requests), {"frame_ref": FETCHED})

    assert not [r for r in requests if r.url.path.startswith(f"{PREPARE}/")]
    dumped = json.dumps(result.structured_content) + "".join(
        str(block.model_dump()) for block in result.content
    )
    assert "storage.googleapis.com" not in dumped
    assert "Signature" not in dumped


async def test_a_bare_spec_id_exports_the_version_the_platform_resolves() -> None:
    requests: list[httpx2.Request] = []

    result = await _call(_door(requests), {"frame_ref": {"spec_id": FETCHED["spec_id"]}})

    assert not result.is_error
    assert [body["frame"] for body in _prepares(requests)] == [{"spec_id": FETCHED["spec_id"]}]
    resolved = {"spec_id": FETCHED["spec_id"], "content_version": NEWEST}
    # The pin names the version dfo-apis resolved the bare id to.
    assert [path for path, _ in _pins(requests)] == [f"{_snapshot_path(resolved)}/pin"]
    assert result.structured_content is not None
    assert result.structured_content["frame_ref"] == resolved
    assert f"Frame: {FETCHED['spec_id']} at content_version {NEWEST}" in text_of(result)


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
    assert [body["frame"] for body in _prepares(requests)] == [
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

    # The prepare and the pin each spend the caller's allowance, so each names it.
    posts = [r for r in requests if r.method == "POST"]
    assert [r.url.path for r in posts] == [PREPARE, f"{_snapshot_path(FETCHED)}/pin"]
    for request in posts:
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
    handler: Handler,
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
    assert json.loads(text_of(result).rsplit("\n\n", 1)[1])["code"] == code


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
    prepare names the dataset pair, and the result names both."""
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

    assert [body["frame"] for body in _prepares(requests)] == [FETCHED]
    # The pin names the dataset version the mint record holds the frame's rows under.
    assert _pins(requests) == [
        (f"{_snapshot_path(FETCHED)}/pin", {"schema_version": 1, "artifact_digest": EXPORTED_FILE})
    ]
    assert result.structured_content is not None
    assert (
        result.structured_content["frame_ref"],
        result.structured_content["exported_frame_ref"],
        result.structured_content["snapshot_url"],
    ) == (
        held,
        FETCHED,
        f"{PAGES}/data?spec={FETCHED['spec_id']}&v={FETCHED['content_version']}",
    )
    digest = text_of(result)
    assert f"Frame: {held['spec_id']} at content_version {held['content_version']}" in digest
    assert (
        f"Exported version: {FETCHED['spec_id']} at content_version {FETCHED['content_version']}"
        in digest
    )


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

    assert [body["frame"] for body in _prepares(requests)] == [held]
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

    assert [body["frame"] for body in _prepares(requests)] == [FETCHED]
    assert result.structured_content is not None
    assert result.structured_content["exported_frame_ref"] == FETCHED


RECORDED_FILE = "sha256:" + "7" * 64
OTHER_FILE = "sha256:" + "8" * 64
PINNED_FILE = "sha256:" + "9" * 64


@pytest.mark.parametrize(
    ("listed", "pinned"),
    [
        (
            [
                {"artifact_digest": OTHER_FILE, "tier": "working"},
                {"artifact_digest": PINNED_FILE, "tier": "pinned"},
                {"artifact_digest": RECORDED_FILE, "tier": "working"},
                {"artifact_digest": EXPORTED_FILE, "tier": "working"},
            ],
            EXPORTED_FILE,
        ),
        (
            [
                {"artifact_digest": OTHER_FILE, "tier": "working"},
                {"artifact_digest": RECORDED_FILE, "tier": "working"},
                {"artifact_digest": PINNED_FILE, "tier": "pinned"},
            ],
            PINNED_FILE,
        ),
        (
            [
                {"artifact_digest": OTHER_FILE, "tier": "working"},
                {"artifact_digest": RECORDED_FILE, "tier": "working"},
            ],
            RECORDED_FILE,
        ),
        ([{"artifact_digest": OTHER_FILE, "tier": "working"}], OTHER_FILE),
    ],
    ids=["export-file", "pinned-file", "recorded-file", "first-file"],
)
async def test_the_pin_names_the_file_that_spends_least(
    listed: list[dict[str, str]], pinned: str
) -> None:
    """The export's own file, else a pinned one, spends nothing. Else the file the frame was
    read from, else the first listed."""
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
            artifact_digest=RECORDED_FILE,
        )
    )
    set_store(store)
    requests: list[httpx2.Request] = []

    await _call(_door(requests, listed=listed), {"frame_ref": held})

    assert [body["artifact_digest"] for _, body in _pins(requests)] == [pinned]


def _unpinned(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        429,
        content=_problem_body(code="allowance_exhausted", retryable=False),
        headers={"Retry-After": "3600"},
    )


def _no_url(request: httpx2.Request) -> httpx2.Response:
    """A pin door that predates the reply's `url`."""
    reply = json.loads(_pin_reply(request).content)
    del reply["pinned"]["url"]
    return httpx2.Response(200, json=reply)


def _pin_unavailable(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        503,
        content=_problem_body(code="service_unavailable", retryable=False),
        headers={"Retry-After": "7"},
    )


def _pin_unreachable(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("refused", request=request)


def _relative_url(request: httpx2.Request) -> httpx2.Response:
    """A pin reply whose `url` is no absolute link."""
    reply = json.loads(_pin_reply(request).content)
    reply["pinned"]["url"] = "/data?spec=x&v=y"
    return httpx2.Response(200, json=reply)


def _unreadable_listing(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json={"files": []})


@pytest.mark.parametrize(
    ("listed", "listing", "pin"),
    [
        (None, None, _unpinned),
        (None, None, _pin_unavailable),
        (None, None, _pin_unreachable),
        (None, None, _no_url),
        (None, None, _relative_url),
        ([], None, _pin_reply),
        (None, _pin_unavailable, _pin_reply),
        (None, _unreadable_listing, _pin_reply),
    ],
    ids=[
        "allowance-spent",
        "budget-spent",
        "unreachable",
        "no-url",
        "relative-url",
        "no-file-listed",
        "listing-unavailable",
        "listing-unreadable",
    ],
)
async def test_a_pin_that_makes_no_page_leaves_the_export_standing(
    listed: list[dict[str, str]] | None, listing: Handler | None, pin: Handler
) -> None:
    requests: list[httpx2.Request] = []

    door = _door(requests, listed=listed, listing=listing, pin=pin)
    result = await _call(door, {"frame_ref": FETCHED})

    assert not result.is_error
    structured = result.structured_content
    assert structured is not None
    url = f"{SITE}/api/datasets/exports/{EXPORT_ID}"
    assert (structured["url"], structured["cite"]) == (url, "url")
    assert "snapshot_url" not in structured
    assert structured["snapshot_note"]
    assert [str(block.uri) for block in result.content if isinstance(block, ResourceLink)] == [url]
    (cite,) = [line for line in text_of(result).splitlines() if line.startswith("Cite:")]
    assert PAGES not in cite
