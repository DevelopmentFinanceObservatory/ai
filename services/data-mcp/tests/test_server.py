"""Server-scaffold tests for the FastMCP surface: registration, healthz, and the shutdown lifespan."""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any

import httpx2
import pytest
from analysis_mcp import server as analysis_server
from analysis_mcp.server import mcp as analysis_mcp
from common.materialisation import content_version as content_version_module
from common.materialisation.content_version import ContentVersionDeriverUnregistered
from common.materialisation.records import record_lookup
from common.materialisation.records.record_lookup import aclose_record_lookup, install_record_lookup
from common.materialisation.stores import factory as materialisation_factory
from common.materialisation.stores.holder import get_store as get_frame_store
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.holder import store_is_set as frame_store_is_set
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.moves import jev
from data_mcp import server
from data_mcp.get_data.tool import STORES, get_data
from data_mcp.search.tool import SEARCH_PARTS_RULE
from data_mcp.server import PUBLIC_SHAPES, mcp
from data_mcp.skills.resources import SKILL_FILE_TEMPLATE
from fastmcp import Client
from pydantic import ValidationError
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture


async def test_server_exposes_its_eight_tools() -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()

    assert [tool.name for tool in tools] == [
        "search",
        "get_data",
        "describe",
        "get_skill",
        "sources",
        "download_data",
        "resolve_definition",
        "read_version_types",
    ]


async def test_every_tool_declares_a_version() -> None:
    tools = await mcp.list_tools(run_middleware=False)

    versions = {tool.name: tool.version for tool in tools}
    assert versions == {
        "search": "1",
        "get_data": "1",
        "describe": "1",
        "get_skill": "1",
        "sources": "1",
        "download_data": "1",
        "resolve_definition": "1",
        "read_version_types": "1",
    }
    assert all(tool.output_schema is None for tool in tools)


_CATALOGUE_TOOLS = (
    "search",
    "get_data",
    "describe",
    "get_skill",
    "sources",
    "download_data",
)


def _nodes(schema: Any) -> list[dict[str, Any]]:
    if isinstance(schema, list):
        return [node for item in schema for node in _nodes(item)]
    if not isinstance(schema, dict):
        return []
    return [schema, *(node for value in schema.values() for node in _nodes(value))]


def _long_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+", " ".join(text.split()))
    return [sentence for sentence in sentences if len(sentence.split()) >= 7]


@pytest.mark.parametrize("run_middleware", [True, False], ids=["client", "registered"])
@pytest.mark.parametrize("name", _CATALOGUE_TOOLS)
async def test_a_catalogue_tool_declares_a_plain_inline_schema(
    name: str, run_middleware: bool
) -> None:
    (tool,) = [t for t in await mcp.list_tools(run_middleware=run_middleware) if t.name == name]
    nodes = _nodes(tool.parameters)

    assert [node for node in nodes if {"$comment", "$ref", "$defs"} & node.keys()] == []
    assert [node for node in nodes if node.get("required") == []] == []
    assert [node for node in nodes if {"type": "null"} in node.get("anyOf", [])] == []
    sentences = _long_sentences(tool.description or "") + [
        sentence
        for node in nodes
        if isinstance(node.get("description"), str)
        for sentence in _long_sentences(node["description"])
    ]
    assert [s for s, count in Counter(sentences).items() if count > 1] == []


async def test_search_lists_how_a_question_divides_into_parts() -> None:
    (tool,) = [t for t in await mcp.list_tools() if t.name == "search"]

    assert tool.parameters["properties"]["parts"]["description"] == SEARCH_PARTS_RULE
    assert PUBLIC_SHAPES["search"].fields["parts"] == SEARCH_PARTS_RULE


async def test_server_registers_only_the_skill_file_template() -> None:
    async with Client(mcp) as client:
        templates = await client.list_resource_templates()

    assert [t.uri_template for t in templates] == [SKILL_FILE_TEMPLATE]


async def test_healthz_custom_route() -> None:
    app = mcp.http_app(transport="http")
    transport = httpx2.ASGITransport(app=app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        response = await http_client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_lifespan_still_closes_client_and_store_when_the_body_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    async def fake_aclose_client() -> None:
        closed.append("client")

    async def fake_aclose_frame_store() -> None:
        closed.append("frame_store")

    monkeypatch.setattr(server, "aclose_client", fake_aclose_client)
    monkeypatch.setattr(server, "aclose_frame_store", fake_aclose_frame_store)

    with pytest.raises(RuntimeError, match="boom"):
        async with server._lifespan(mcp):
            raise RuntimeError("boom")

    assert closed == ["client", "frame_store"]


async def test_lifespan_closes_the_other_stores_when_the_jev_close_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    async def fake_aclose_jev_client() -> None:
        raise RuntimeError("jev")

    async def fake_aclose_frame_store() -> None:
        closed.append("frame_store")

    monkeypatch.setattr(server, "aclose_jev_client", fake_aclose_jev_client)
    monkeypatch.setattr(server, "aclose_frame_store", fake_aclose_frame_store)

    with pytest.raises(RuntimeError, match="jev"):
        async with server._lifespan(mcp):
            pass

    assert closed == ["frame_store"]


class _FakeGcsMaterialisationStore:
    def __init__(
        self,
        *,
        bucket_name: str,
        verify_content_version_on_read: bool = False,
        derive_content_version: object | None = None,
        **_kwargs: object,
    ) -> None:
        self.bucket_name = bucket_name
        self.verify_content_version_on_read = verify_content_version_on_read
        self.derive_content_version = derive_content_version

    async def aclose(self) -> None:
        pass


async def test_lifespan_closes_the_jev_client() -> None:
    async with server._lifespan(mcp):
        client = await jev._shared_client()

    assert client.is_closed


async def test_lifespan_does_not_touch_the_frame_store_when_no_bucket_is_configured() -> None:
    """An unseeded default could reach the shared holder before the better-configured store of
    analysis-mcp.
    """
    async with server._lifespan(mcp):
        assert frame_store_is_set() is False


@pytest.mark.parametrize(
    ("setting", "enabled"),
    [(None, True), ("true", True), ("false", False)],
    ids=["unset", "on", "off"],
)
async def test_lifespan_logs_whether_search_sends_the_conversation_context(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    setting: str | None,
    enabled: bool,
) -> None:
    if setting is None:
        monkeypatch.delenv("SEARCH_SENDS_CONVERSATION_CONTEXT", raising=False)
    else:
        monkeypatch.setenv("SEARCH_SENDS_CONVERSATION_CONTEXT", setting)

    with caplog.at_level(logging.INFO, logger="data_mcp.server"):
        async with server._lifespan(mcp):
            pass

    assert f"search_sends_conversation_context={enabled}" in caplog.text


async def test_lifespan_installs_a_durable_frame_store_when_a_bucket_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        materialisation_factory, "GcsMaterialisationStore", _FakeGcsMaterialisationStore
    )
    monkeypatch.setenv("FRAME_STORE_BUCKET", "my-bucket")

    async with server._lifespan(mcp):
        installed = get_frame_store()

    assert isinstance(installed, _FakeGcsMaterialisationStore)
    assert installed.bucket_name == "my-bucket"


@pytest.mark.parametrize("installed_before", [False, True], ids=["installs", "shared"])
@pytest.mark.parametrize("bucket", [None, "my-bucket"], ids=["no-bucket", "bucket"])
async def test_lifespan_closes_the_record_lookup_only_when_no_other_service_holds_it(
    monkeypatch: pytest.MonkeyPatch, installed_before: bool, bucket: str | None
) -> None:
    monkeypatch.setattr(
        materialisation_factory, "GcsMaterialisationStore", _FakeGcsMaterialisationStore
    )
    if bucket is None:
        monkeypatch.delenv("FRAME_STORE_BUCKET", raising=False)
    else:
        monkeypatch.setenv("FRAME_STORE_BUCKET", bucket)
    if installed_before:
        install_record_lookup(base_url="http://apis.test", names_frames=False)
    earlier = record_lookup._installed.client
    try:
        async with server._lifespan(mcp):
            during = record_lookup._installed.client
            names_frames = record_lookup._installed.names_frames
        after = record_lookup._installed.client
    finally:
        await aclose_record_lookup()

    assert during is not None
    assert names_frames is (bucket is not None)
    assert (during is earlier) is installed_before
    assert after is earlier
    assert (after is None) is not installed_before


async def test_lifespan_does_not_replace_a_frame_store_already_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    already_installed = InMemoryMaterialisationStore()
    set_frame_store(already_installed)
    monkeypatch.setattr(
        materialisation_factory, "GcsMaterialisationStore", _FakeGcsMaterialisationStore
    )
    monkeypatch.setenv("FRAME_STORE_BUCKET", "my-bucket")

    async with server._lifespan(mcp):
        assert get_frame_store() is already_installed


async def test_composed_order_installs_one_store_with_analysis_mcps_own_verify_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`combine_lifespans` enters this service's lifespan before analysis-mcp's, so its
    `verify_content_version_on_read` must be on.
    """
    monkeypatch.setattr(
        materialisation_factory, "GcsMaterialisationStore", _FakeGcsMaterialisationStore
    )
    monkeypatch.setenv("FRAME_STORE_BUCKET", "shared-bucket")
    monkeypatch.setenv("FRAME_STORE_VERIFY_CONTENT_VERSION", "true")

    async with server._lifespan(mcp), analysis_server._lifespan(analysis_mcp):
        installed = get_frame_store()

    assert isinstance(installed, _FakeGcsMaterialisationStore)
    assert installed.bucket_name == "shared-bucket"
    assert installed.verify_content_version_on_read is True
    assert installed.derive_content_version is not None


async def test_standalone_lifespan_refuses_to_start_when_verify_is_on_with_no_deriver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only analysis-mcp registers a deriver. The test forces that state, since another test may
    have imported `analysis_mcp`.
    """
    monkeypatch.setattr(
        materialisation_factory, "GcsMaterialisationStore", _FakeGcsMaterialisationStore
    )
    monkeypatch.setattr(content_version_module, "_deriver", None)
    monkeypatch.setenv("FRAME_STORE_BUCKET", "my-bucket")
    monkeypatch.setenv("FRAME_STORE_VERIFY_CONTENT_VERSION", "true")

    with pytest.raises(ContentVersionDeriverUnregistered):
        async with server._lifespan(mcp):
            pass


async def test_lifespan_refuses_to_start_on_cloud_run_without_a_site_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("K_SERVICE", "dfo-dev-ai")
    monkeypatch.delenv("DFO_SITE_ORIGIN", raising=False)

    with pytest.raises(ValidationError, match="DFO_SITE_ORIGIN"):
        async with server._lifespan(mcp):
            pass


def test_get_data_says_what_it_stores_in_each_of_its_descriptions() -> None:
    assert STORES in " ".join((get_data.__doc__ or "").split())
    assert STORES in PUBLIC_SHAPES["get_data"].paragraphs
