"""Rollback-only server coverage for the original component and frame doors."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx2
import pytest
from common.apis.auth import AuthProvider
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.meta_keys import (
    VIEW_SHELL_META_KEY,
)
from fastmcp.apps import UI_EXTENSION_ID, UI_MIME_TYPE
from mcp.types import (
    TextContent,
)
from presentation_mcp import server
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.settings import Settings
from presentation_mcp.views.app_view import notice_view
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport

from .test_server import (
    _BASE_URL,
    RELEASE,
    _assert_refusal_envelope,
    _call_result,
    _client,
    _content_refusal,
    _mock_platform_assembler,
    _session,
)


def _write_refusing_platform_assembler() -> Any:
    """A factory for `presentation_mcp.assembler.client.PlatformAssembler` whose platform serves the
    release and answers every revise with the apis service's write_refused body,
    whose detail names the write-token header and REST routes."""
    problem = {
        "type": "/codes/write_refused",
        "title": "Write Refused",
        "status": 403,
        "detail": (
            "the x-dfo-write-token sent does not grant writing component 'cmp_1' fix: "
            "create a new component with POST /api/presentation/components; read this one "
            "first with GET /api/presentation/components/cmp_1 to reuse its intent"
        ),
        "code": "write_refused",
        "retryable": False,
        "trace_id": "trace-1",
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/presentation/release":
            return httpx2.Response(200, json=RELEASE)
        assert request.method == "PATCH"
        return httpx2.Response(403, json=problem)

    def factory(*, settings: Settings, auth: AuthProvider | None = None) -> PlatformAssembler:
        return PlatformAssembler(
            settings=settings,
            auth=auth,
            transport=StubTransport(handler, apis=settings.dfo_apis_url),
        )

    return factory


@pytest.mark.parametrize("apps_host", [True, False], ids=["apps-host", "plain-host"])
async def test_a_write_refused_reply_names_tools_and_no_platform_route_or_header(
    monkeypatch: pytest.MonkeyPatch, apps_host: bool
) -> None:
    """The refusal's content, its structuredContent and an Apps host's
    notice speak of write_component's arguments, never the apis service's REST
    routes or its write-token header."""
    monkeypatch.setattr(server, "PlatformAssembler", _write_refusing_platform_assembler())

    ui = {UI_EXTENSION_ID: {"mimeTypes": [UI_MIME_TYPE]}}
    async with _session(extensions=ui if apps_host else None) as session:
        refused = await session.call_tool(
            "write_component",
            {"component_id": "cmp_1", "write_token": "cmw_wrong", "intent": {"title": "New"}},
        )

    assert refused.is_error
    (block,) = refused.content
    assert isinstance(block, TextContent)
    refusal = _content_refusal(refused)
    assert refusal["code"] == "write_refused"
    assert "write_token" in refusal["message"]
    assert "write_component" in refusal["message"]
    assert "describe_component" in refusal["message"]
    assert "Create a new component" in refusal["message"]
    assert refused.structured_content == refusal
    notice = (refused.meta or {}).get(VIEW_SHELL_META_KEY)
    if apps_host:
        assert notice == notice_view(
            f"The request was refused: {refusal['message']}", base_url=_BASE_URL
        )
    else:
        assert notice is None
    for text in (block.text, json.dumps(refused.structured_content), json.dumps(notice)):
        assert "/api/" not in text
        assert "x-dfo-" not in text


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("describe_frame", {"frame_ref": {"spec_id": "ops_1"}}),
        (
            "write_component",
            {"intent": {"type": "table", "frame_ref": {"spec_id": "ops_1"}, "select": {}}},
        ),
    ],
    ids=["describe_frame", "write_component"],
)
async def test_a_bare_ops_id_refuses_frame_ref_incomplete_in_the_envelope(
    name: str, arguments: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "PlatformAssembler", _mock_platform_assembler(RELEASE))

    async with _client() as client:
        result = await client.call_tool(name, arguments, raise_on_error=False)

    envelope = _assert_refusal_envelope(result)
    assert (envelope["code"], envelope["retry_mode"]) == (
        "frame_ref_incomplete",
        "correct_and_retry",
    )
    assert envelope["fix"] == {"pointer": "/frame_ref/content_version"}
    # The message opens with the argument's name as the schema writes it.
    assert envelope["message"].startswith("frame_ref names ops_1 ")


_SPEC_ID = "spec_" + "0123456789abcdef" * 2


_LOST_VERSION = "cv_" + "d" * 32


_NEWEST_VIEW = {"spec_id": _SPEC_ID, "content_version": "cv_9", "dimensions": {}}


_LOST = {
    "code": "frame_unavailable",
    "retryable": False,
    "detail": "gone",
    "cause": {"code": "unknown"},
}


def _frame_platform_assembler(
    frame_requests: list[httpx2.Request], *frame_replies: httpx2.Response
) -> Any:
    """A factory for `presentation_mcp.assembler.client.PlatformAssembler` whose platform serves the
    release and answers each other request, recorded in `frame_requests`, with
    the next of `frame_replies`."""
    replies = iter(frame_replies)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/presentation/release":
            return httpx2.Response(200, json=RELEASE)
        frame_requests.append(request)
        return next(replies)

    def factory(*, settings: Settings, auth: AuthProvider | None = None) -> PlatformAssembler:
        return PlatformAssembler(
            settings=settings,
            auth=auth,
            transport=StubTransport(handler, apis=settings.dfo_apis_url),
        )

    return factory


@pytest.fixture
def frame_store() -> Iterator[InMemoryMaterialisationStore]:
    """An in-process frame store, so a `spec_` pair's mint record lookup finds none."""
    store = InMemoryMaterialisationStore()
    set_store(store)
    try:
        yield store
    finally:
        set_store(None)


@pytest.mark.parametrize(
    ("arguments", "frame_replies", "named"),
    [
        pytest.param(
            {"frame_ref": {"spec_id": _SPEC_ID}},
            (httpx2.Response(200, json=_NEWEST_VIEW),),
            ("cv_9",),
            id="bare spec_id",
        ),
        pytest.param(
            {
                "frame_ref": {"spec_id": _SPEC_ID, "content_version": _LOST_VERSION},
                "rebuild_lost_frames": True,
            },
            (httpx2.Response(404, json=_LOST), httpx2.Response(200, json=_NEWEST_VIEW)),
            ("cv_9", _LOST_VERSION),
            id="pair apis no longer holds",
        ),
    ],
)
async def test_describe_frame_names_the_version_it_read(
    frame_store: InMemoryMaterialisationStore,
    arguments: dict[str, Any],
    frame_replies: tuple[httpx2.Response, ...],
    named: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = FrameRef(spec_id=_SPEC_ID, content_version=_LOST_VERSION)
    await frame_store.put_mint_record(MintRecord(frame=frame, dataset=frame, options={}))
    monkeypatch.setattr(server, "PlatformAssembler", _frame_platform_assembler([], *frame_replies))

    async with _client() as client:
        result = await _call_result(client, "describe_frame", arguments)

    (block,) = [block for block in result.content if isinstance(block, TextContent)]
    text = block.text
    assert (result.structured_content or {})["content_version"] == "cv_9"
    assert "content_version=cv_9" in text
    for named_version in named:
        assert named_version in text


def _lost_pair_call(name: str, frame_ref: dict[str, str]) -> dict[str, Any]:
    if name == "describe_frame":
        return {"frame_ref": frame_ref}
    return {"intent": {"type": "table", "frame_ref": frame_ref, "select": {}}}


@pytest.mark.usefixtures("frame_store")
@pytest.mark.parametrize("name", ["describe_frame", "write_component"])
@pytest.mark.parametrize(
    "frame_ref",
    [
        pytest.param({"spec_id": _SPEC_ID, "content_version": _LOST_VERSION}, id="spec_"),
        pytest.param(
            {"spec_id": "ops_" + "e" * 32, "content_version": "ocv_" + "e" * 32}, id="ops_"
        ),
    ],
)
async def test_the_mount_refuses_a_lost_pair_frame_unavailable(
    name: str, frame_ref: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The harness's call sets no `rebuild_lost_frames`, so a lost pair reaches
    it as `frame_unavailable` after one request, and its own replay answers."""
    frame_requests: list[httpx2.Request] = []
    monkeypatch.setattr(
        server,
        "PlatformAssembler",
        _frame_platform_assembler(frame_requests, httpx2.Response(404, json=_LOST)),
    )

    async with _client() as client:
        result = await client.call_tool(
            name, _lost_pair_call(name, frame_ref), raise_on_error=False
        )

    assert _assert_refusal_envelope(result)["code"] == "frame_unavailable"
    assert len(frame_requests) == 1
