"""The combined MCP server at `/mcp/`, served beside the per-server mounts.

Each MCP test runs once per protocol revision: `mode="legacy"` negotiates
2025-11-25 through the initialize handshake, and `"2026-07-28"` adopts the
sessionless revision directly.

Every test runs presentation-mcp against `_StubPlatform` in place of apis,
so its three tools mount whatever listens on the platform's address.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import hashlib
import importlib.metadata
import json
import logging
import re
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    MutableMapping,
)
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from itertools import pairwise, product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, override

import httpx2
import jsonschema
import langfuse
import pytest
import tiktoken
from analysis_mcp import server as analysis_server
from analysis_mcp import tool_errors as analysis_tool_errors
from analysis_mcp.fixtures import seed_fixture_store
from analysis_mcp.output_shape import output_shape
from analysis_mcp.runner_client import RunnerClient, runner_holder
from analysis_mcp.summary import VerbSummary
from analysis_mcp.verbs import FOLLOWS_TREE
from common import auth as mcp_auth
from common import next_moves, telemetry
from common import refusal as refusal_module
from common.breakdown_labels import CellLabels
from common.call_limit import EXTERNAL_CALL_LIMIT_S
from common.logging import JSON_FIELDS, configure_logging
from common.materialisation import FrameRef, MintRecord
from common.materialisation import get_store as get_frame_store
from common.move_facts import MoveFacts
from common.next_moves import (
    MOVES_META_KEY,
    FrameFacts,
    JevSettings,
    identity_operations,
    jev_settings,
    moves_meta,
    project,
    tier_one_line,
    valid_moves,
)
from common.refusal import internal_error_message, refusal_meta
from common.uri_redaction import UriRedactingExporter
from data_mcp import (
    artifact_resource,
    client_holder,
    definition_registration,
    get_data_tool,
    skills_resources,
)
from data_mcp import server as data_server
from data_mcp import tool_errors as data_tool_errors
from data_mcp.client import UpstreamClient
from data_mcp.deadline import (
    DEADLINE_RETRY_AFTER_S,
    DIRECT_CALL_BUDGET,
    EXTERNAL_CALL_BUDGET,
    CallBudget,
)
from data_mcp.definition_store import (
    DefinitionStoreUnavailable,
    InMemoryDefinitionStore,
    StoredDefinition,
    get_store,
    set_store,
)
from data_mcp.definition_store.identity import canonicalize, spec_id_for
from data_mcp.frame_materialisation import (
    MaterialisationOutcome,
    _read_outcome,
    frame_from_parquet_bytes,
)
from data_mcp.mint_ledger import MintLedger
from data_mcp.search_result import SEARCH_ENVELOPE_META_KEY
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.skills_extension import SKILLS_EXTENSION_ID, SkillsGetParams, SkillsListParams
from dfo_spec_kit.registry import REGISTRY
from fastmcp import Client, FastMCP
from fastmcp.apps import UI_EXTENSION_ID, UI_MIME_TYPE
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.server.providers import FastMCPProvider, LocalProvider
from fastmcp.tools.base import ToolResult
from fastmcp.utilities.lifespan import combine_lifespans
from harness import combined_mcp, public_parent
from harness.combined_mcp import (
    COMBINED_MCP_INSTRUCTIONS,
    HARNESS_ONLY_TOOLS,
    build_combined_mcp,
)
from harness.next_line import NextLine
from harness.public_parent import children_start_once, public_http_app
from harness.server import create_app
from harness.settings import (
    ANALYSIS_MCP_MOUNT_PATH,
    DATA_MCP_MOUNT_PATH,
    MCP_V2_MOUNT_PATH,
    PRESENTATION_MCP_MOUNT_PATH,
    Settings,
)
from mcp import MCPError
from mcp import types as mt
from mcp.client import advertise
from mcp.server import _streamable_http_modern as streamable_http_modern
from mcp.shared._httpx_utils import McpHttpClientFactory
from mcp_types import INTERNAL_ERROR, INVALID_PARAMS
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode, format_trace_id
from opentelemetry.util._once import Once
from presentation_mcp import server as presentation_server
from presentation_mcp.client import WRITE_TOKEN_HEADER, PlatformAssembler
from presentation_mcp.platform_contract import (
    RESOLVED_PAYLOAD_META_KEY,
    VIEW_STATE_META_KEY,
    Caller,
    Refusal,
    RetryMode,
    WriteReply,
)
from presentation_mcp.projection import ROWLESS_NOTICE, UNKNOWN_HOST_ROWLESS_NOTICE
from pydantic import BaseModel, ConfigDict, field_validator
from pydantic import ValidationError as PydanticValidationError
from sse_starlette import EventSourceResponse
from starlette.applications import Starlette
from starlette.types import ASGIApp, Receive, Scope, Send

from .move_facts_cases import AXES, move_facts_cases
from .resolved_revision import resolved_revision

TOKEN = "test-token"
COMBINED = "/mcp/"
DIRECT = (
    f"{DATA_MCP_MOUNT_PATH}/mcp",
    f"{ANALYSIS_MCP_MOUNT_PATH}/mcp",
    f"{PRESENTATION_MCP_MOUNT_PATH}/mcp",
)
PRESENTATION_TOOLS = ("write_component", "describe_frame", "describe_component")
ROLLING_ARGUMENT_TOOLS = ("growth", "rank", "filter")
# The public verbs, each listed without `rolling_follows_tree` and
# `rebuild_lost_frames` and called with both on.
PUBLIC_VERBS = ("aggregate", "compare", "growth", "rank", "share_of", "join", "filter")
# The public list: what an outside client sees at `/mcp/`.
PUBLIC_TOOLS = {
    "search",
    "get_data",
    "describe",
    "sources",
    "get_skill",
    "export_data",
    "aggregate",
    "compare",
    "growth",
    "rank",
    "share_of",
    "join",
    "filter",
    *PRESENTATION_TOOLS,
}

REVISIONS = pytest.mark.parametrize(
    ("mode", "revision"),
    [("legacy", "2025-11-25"), ("2026-07-28", "2026-07-28")],
    ids=["2025-11-25", "2026-07-28"],
)

# A call `get_data` refuses in its own body, before it reads the store or reaches apis:
# "sum" totals the whole family, which leaves no code to break it down by.
CONTRADICTORY_GET_DATA = {
    "spec_id": "spec_" + "0" * 32,
    "stat_vars": "sum",
    "breakdown": {"code_system": "crsPurpose", "level": 0},
}
UNHELD_FRAME = {"spec_id": "spec_" + "0" * 32, "content_version": "cv_" + "0" * 32}
# A derived frame named without its content_version, which every verb refuses
# before it reads the store or reaches apis.
_BARE_OPS = "ops_" + "0" * 32


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate tests from any of these vars set in the ambient environment."""
    for var in (
        "DATA_MCP_URL",
        "ANALYSIS_MCP_URL",
        "PRESENTATION_MCP_URL",
        "DATABASE_URL",
        "SESSION_STORE_INSTANCE_CONNECTION_NAME",
        "SESSION_STORE_DATABASE",
        "SESSION_STORE_RUNTIME_DB_USER",
        "PORT",
    ):
        monkeypatch.delenv(var, raising=False)


# The least release document presentation-mcp's lifespan admits and assembles
# its tool schemas from: one member type whose shared `$defs` carries a
# `frame_ref`.
_RELEASE: dict[str, Any] = {
    "schema_version": 1,
    "catalog_version": "test",
    "intent_schemas_tolerant": {
        "line_chart": {
            "$defs": {
                "frame_ref": {
                    "type": "object",
                    "properties": {
                        "spec_id": {"type": "string"},
                        "content_version": {"type": "string"},
                    },
                }
            },
            "type": "object",
            "properties": {
                "type": {"const": "line_chart"},
                "frame_ref": {"$ref": "#/$defs/frame_ref"},
            },
        }
    },
}

LINE_CHART_INTENT = {
    "type": "line_chart",
    "frame_ref": {"spec_id": "spec_1", "content_version": "cv_1"},
}


class _StubPlatform:
    """Stands in for `presentation_mcp.server.PlatformAssembler`: serves `_RELEASE`,
    mints `cmp_1` and its write token for any create, refuses `not_found` for
    any revise, and answers any describe `transient_unavailable`, as the
    assembler does when the platform cannot be reached."""

    def __init__(self, *, settings: object, auth: object = None) -> None:
        del settings, auth

    async def release(self) -> dict[str, Any]:
        return _RELEASE

    async def create_component(
        self, *, intent: dict[str, Any], caller: Caller, rebuild_lost_frames: bool = False
    ) -> WriteReply:
        del intent, caller, rebuild_lost_frames
        return WriteReply(
            component_id="cmp_1",
            revision=1,
            fact_summary={},
            resolved_payload=resolved_revision("line_chart", component_id="cmp_1", revision=1),
            write_token="cmw_stub1",
        )

    async def revise_component(
        self, *, component_id: str, patch: dict[str, Any], write_token: str, caller: Caller
    ) -> Refusal:
        del patch, write_token, caller
        return Refusal(
            error="not_found",
            retry=RetryMode.CORRECT_AND_RETRY,
            detail=f"Component {component_id!r} is not held by this assembler.",
            fix="Use an id a previous reply returned.",
        )

    async def get_component(self, *, component_id: str, revision: int | None) -> Refusal:
        del component_id, revision
        return Refusal(
            error="transient_unavailable",
            retry=RetryMode.RETRY_AFTER_DELAY,
            detail="The platform call failed before a response arrived.",
        )

    async def aclose(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _stub_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(presentation_server, "PlatformAssembler", _StubPlatform)


@pytest.fixture
def logging_configured() -> None:
    """Run `create_app`'s `configure_logging` before the test body. It replaces
    the root logger's handlers the first time it runs in a process; run during
    setup, it leaves the handler `caplog` adds for the test body in place."""
    configure_logging()


def _described(tools: list[mt.Tool]) -> dict[str, tuple[str | None, dict[str, Any]]]:
    return {tool.name: (tool.description, tool.input_schema) for tool in tools}


@REVISIONS
async def test_the_combined_server_lists_what_the_direct_mounts_list(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        direct_tools: list[mt.Tool] = []
        direct_templates: list[mt.ResourceTemplate] = []
        for path in DIRECT:
            async with Client(mounted_mcp_transport(app, path, token=TOKEN), mode=mode) as client:
                direct_tools += await client.list_tools()
                direct_templates += await client.list_resource_templates()
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client:
            assert client.protocol_version == revision
            combined_tools = await client.list_tools()
            combined_templates = await client.list_resource_templates()

    assert {tool.name for tool in direct_tools} >= HARNESS_ONLY_TOOLS
    direct_tools = [tool for tool in direct_tools if tool.name not in HARNESS_ONLY_TOOLS]
    assert len(combined_tools) == len(direct_tools)
    assert {"search", "get_data", "aggregate", *PRESENTATION_TOOLS} <= _described(
        combined_tools
    ).keys()
    # `get_data` is listed without `place_types`, every verb, `write_component` and
    # `describe_frame` without `rebuild_lost_frames`, every verb without
    # `rolling_follows_tree`, and `growth`, `rank` and `filter` without the
    # harness's rolling arguments
    # (`test_the_public_get_data_lists_the_type_columns_in_place_of_place_types`,
    # `test_the_public_list_leaves_out_the_harness_rolling_arguments`).
    combined_described, direct_described = _described(combined_tools), _described(direct_tools)
    assert [
        name for name in combined_described if combined_described[name] != direct_described[name]
    ] == ["get_data", *PUBLIC_VERBS, "write_component", "describe_frame"]
    assert any(tool.output_schema is not None for tool in direct_tools)
    assert [tool.output_schema for tool in combined_tools] == [None] * len(combined_tools)
    assert combined_templates == direct_templates
    assert [template.uri_template for template in combined_templates] == [
        "dfo://artifact/{subject_id}/{content_version}/{artifact_digest}",
        "skill://{skill_id}/{path*}",
        "ui://presentation-mcp/renderer-{version}.html",
    ]


async def test_the_parent_mounts_the_three_children_and_serves_only_their_tools() -> None:
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    mounted = [p.server for p in combined.providers if isinstance(p, FastMCPProvider)]
    others = [type(p) for p in combined.providers if not isinstance(p, FastMCPProvider)]
    served = {tool.name for tool in await combined.list_tools(run_middleware=False)}
    children = {
        tool.name
        for server in (data_server.mcp, analysis_server.mcp, presentation_server.mcp)
        for tool in await server.list_tools(run_middleware=False)
    }

    assert mounted == [data_server.mcp, analysis_server.mcp, presentation_server.mcp]
    assert others == [LocalProvider]
    assert children >= HARNESS_ONLY_TOOLS
    assert served == children - HARNESS_ONLY_TOOLS


@REVISIONS
async def test_the_combined_server_refuses_as_the_direct_mounts_do(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """One refusal from each child, neither of which reaches an upstream."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    calls = (
        (DIRECT[0], "get_data", CONTRADICTORY_GET_DATA),
        (DIRECT[1], "aggregate", {"frame_ref": {"spec_id": _BARE_OPS}, "aggregation": "sum"}),
    )

    async with running_lifespan(app):
        pairs = []
        for direct_path, tool, arguments in calls:
            results = []
            for path in (direct_path, COMBINED):
                transport = mounted_mcp_transport(app, path, token=TOKEN)
                async with Client(transport, mode=mode) as client:
                    assert client.protocol_version == revision
                    results.append(await client.call_tool(tool, arguments, raise_on_error=False))
            pairs.append(results)

    for direct, combined in pairs:
        assert direct.is_error is True
        assert combined.is_error is True
        assert combined.content == direct.content
    assert '"code":"request_invalid"' in pairs[0][1].content[0].text


def _envelope(result: Any) -> dict[str, Any]:
    """The refusal envelope a model reads: the last line of the result's text."""
    return json.loads(result.content[0].text.splitlines()[-1])


@REVISIONS
async def test_a_success_through_the_combined_server_carries_only_the_digest(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        handles = await seed_fixture_store(get_frame_store())
        arguments = {
            "frame_ref": handles.plain_single_unit,
            "aggregation": "sum",
            "group_by": ["reporter"],
        }
        results = []
        for path in (DIRECT[1], COMBINED):
            async with Client(mounted_mcp_transport(app, path, token=TOKEN), mode=mode) as client:
                assert client.protocol_version == revision
                results.append(await client.call_tool("aggregate", arguments))
    direct, combined = results

    # The child writes the digest and its moves; the combined server adds the line.
    assert direct.structured_content is not None
    assert MOVES_META_KEY in (direct.meta or {})
    assert combined.is_error is False
    assert combined.structured_content is None
    assert MOVES_META_KEY not in (combined.meta or {})
    [direct_text], [combined_text] = direct.content, combined.content
    assert isinstance(direct_text, mt.TextContent) and isinstance(combined_text, mt.TextContent)
    body, _, line = combined_text.text.rpartition("\n\n")
    assert body == direct_text.text
    assert line.startswith("Next: ")


async def test_a_tool_a_child_adds_is_shaped_without_being_named(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """Every tool the parent serves is shaped, so a new data-mcp tool loses
    its output schema and structured content with no change here."""

    def tally() -> dict[str, int]:
        return {"count": 1}

    data_server.mcp.tool(tally)
    try:
        app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client,
        ):
            listed = {tool.name: tool for tool in await client.list_tools()}
            result = await client.call_tool("tally", {})
    finally:
        data_server.mcp.local_provider.remove_tool("tally")

    assert listed["tally"].output_schema is None
    assert result.is_error is False
    assert result.structured_content is None
    assert json.loads(result.content[0].text) == {"count": 1}


async def test_the_search_envelope_in_meta_stays_behind_the_combined_server(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """The harness reads `search`'s envelope from the direct mount; an
    outside client gets the digest and the rest of `_meta`."""

    def enveloped() -> ToolResult:
        return ToolResult(
            content="digest",
            meta={SEARCH_ENVELOPE_META_KEY: {"parts": []}, "org.one.dfo/other": 1},
        )

    data_server.mcp.tool(enveloped)
    try:
        app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
        results = []
        async with running_lifespan(app):
            for path in (DIRECT[0], COMBINED):
                async with Client(mounted_mcp_transport(app, path, token=TOKEN)) as client:
                    results.append(await client.call_tool("enveloped", {}))
    finally:
        data_server.mcp.local_provider.remove_tool("enveloped")
    direct, combined = results

    assert direct.meta is not None
    assert direct.meta[SEARCH_ENVELOPE_META_KEY] == {"parts": []}
    assert combined.meta is not None
    assert SEARCH_ENVELOPE_META_KEY not in combined.meta
    assert combined.meta["org.one.dfo/other"] == 1


# An MCP Apps host declares the UI extension among its client capabilities.
_APPS_HOST = [advertise(UI_EXTENSION_ID, {"mimeTypes": [UI_MIME_TYPE]})]


@REVISIONS
async def test_the_presentation_tools_are_listed_with_their_view(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
    ):
        assert client.protocol_version == revision
        listed = {tool.name: tool for tool in await client.list_tools()}

    view = {"resourceUri": presentation_server._RENDERER_URI}
    assert {name: (listed[name].meta or {}).get("ui") for name in PRESENTATION_TOOLS} == {
        "write_component": view,
        "describe_frame": None,
        "describe_component": view,
    }


@REVISIONS
async def test_every_listed_tool_has_a_title_and_explicit_annotations(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
    ):
        assert client.protocol_version == revision
        tools = await client.list_tools()

    for tool in tools:
        assert tool.title, tool.name
        assert tool.annotations is not None, tool.name
        assert tool.annotations.title == tool.title, tool.name
        for hint in ("read_only_hint", "destructive_hint", "open_world_hint"):
            assert isinstance(getattr(tool.annotations, hint), bool), (tool.name, hint)
    assert {t.name for t in tools if t.annotations.read_only_hint is False} == {
        "write_component",
        "export_data",
    }
    assert not {t.name for t in tools if t.annotations.open_world_hint}
    (export_data,) = [t for t in tools if t.name == "export_data"]
    assert (export_data.annotations.destructive_hint, export_data.annotations.idempotent_hint) == (
        False,
        True,
    )


@REVISIONS
async def test_the_combined_server_announces_its_instructions_and_the_harness_version(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
    ):
        assert client.protocol_version == revision
        if mode == "legacy":
            # The initialize result carries both.
            instructions = client.instructions
            server_info = client.server_info
            assert server_info is not None
            version = server_info.version
        else:
            # The 2026-07-28 revision has no initialize. `server/discover` carries the
            # instructions, and every result's `_meta` carries the server info.
            discovered = await client.session.send_discover(revision)
            instructions = discovered["instructions"]
            version = discovered["_meta"][_SERVER_INFO]["version"]
        listed = {tool.name for tool in await client.list_tools()}

    assert instructions == COMBINED_MCP_INSTRUCTIONS
    assert version == importlib.metadata.version("harness")
    named = set(re.findall(r"`(\w+)`", instructions))
    assert named == listed, (
        f"named but not listed: {sorted(named - listed)}; "
        f"listed but not named: {sorted(listed - named)}"
    )


async def _through_each(
    app: Any,
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    *,
    mode: str,
    arguments: dict[str, Any],
) -> list[Any]:
    """write_component called with `arguments` by an MCP Apps host, on the
    presentation-mcp mount and then on the combined server."""
    results = []
    for path in (DIRECT[2], COMBINED):
        transport = mounted_mcp_transport(app, path, token=TOKEN)
        async with Client(transport, mode=mode, extensions=_APPS_HOST) as client:
            results.append(
                await client.call_tool("write_component", arguments, raise_on_error=False)
            )
    return results


# The `_meta` key naming the server that answered, which differs by mount.
_SERVER_INFO = "io.modelcontextprotocol/serverInfo"


def _without_server_info(meta: dict[str, Any] | None) -> dict[str, Any]:
    return {key: value for key, value in (meta or {}).items() if key != _SERVER_INFO}


@REVISIONS
async def test_a_view_passes_the_combined_server_whole_within_its_call_limit(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """write_component's result keeps the view's layout in `structuredContent`
    and the values it binds in `_meta`, and finishes inside the
    `EXTERNAL_CALL_LIMIT_S` the combined server allows a call.

    The content differs in one line on 2025-11-25: the combined server
    answers that revision's requests without a session, so presentation-mcp
    cannot see the host's capabilities and says so in its rowless notice.
    """
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        started = time.monotonic()
        direct, combined = await _through_each(
            app, mounted_mcp_transport, mode=mode, arguments={"intent": LINE_CHART_INTENT}
        )
        elapsed = time.monotonic() - started

    assert elapsed < EXTERNAL_CALL_LIMIT_S
    assert combined.is_error is False
    assert combined.structured_content is not None
    assert combined.structured_content == direct.structured_content
    assert combined.meta is not None
    assert combined.meta[VIEW_STATE_META_KEY]
    assert combined.meta[RESOLVED_PAYLOAD_META_KEY]["component_id"] == "cmp_1"
    assert _without_server_info(combined.meta) == _without_server_info(direct.meta)
    notice = UNKNOWN_HOST_ROWLESS_NOTICE if revision == "2025-11-25" else ROWLESS_NOTICE
    direct_text = [block.text for block in direct.content]
    assert ROWLESS_NOTICE in direct_text[0]
    assert [block.text for block in combined.content] == [
        direct_text[0].replace(ROWLESS_NOTICE, notice),
        *direct_text[1:],
    ]


@REVISIONS
async def test_a_view_tools_refusal_passes_the_combined_server_whole(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """The refusal's notice view stays in `structuredContent` for the host to draw."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    arguments = {"intent": {"title": "Aid"}, "component_id": "cmp_9"}

    async with running_lifespan(app):
        direct, combined = await _through_each(
            app, mounted_mcp_transport, mode=mode, arguments=arguments
        )

    assert combined.is_error is True
    assert combined.structured_content is not None
    assert "cmp_9" in json.dumps(combined.structured_content)
    assert (combined.content, combined.structured_content) == (
        direct.content,
        direct.structured_content,
    )
    assert _without_server_info(combined.meta) == _without_server_info(direct.meta)


@REVISIONS
async def test_the_renderer_page_reads_through_the_combined_server(
    mode: str,
    revision: str,
    logging_configured: None,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """The listed URI and any other version's, each through the request log."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    uris = (presentation_server._RENDERER_URI, "ui://presentation-mcp/renderer-0.html")

    async with running_lifespan(app):
        async with Client(mounted_mcp_transport(app, DIRECT[2], token=TOKEN), mode=mode) as client:
            [direct] = await client.read_resource(uris[0])
        with caplog.at_level(logging.INFO, logger="harness.combined_mcp"):
            async with Client(
                mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode
            ) as client:
                listed = [str(resource.uri) for resource in await client.list_resources()]
                read = [content for uri in uris for content in await client.read_resource(uri)]

    assert uris[0] in listed
    assert [content.mime_type for content in read] == [UI_MIME_TYPE] * 2
    assert direct.meta is not None
    assert direct.meta["ui"]["csp"]
    assert [content.meta for content in read] == [direct.meta] * 2
    logged = [
        r.getMessage()
        for r in caplog.records
        if r.name == "harness.combined_mcp" and r.getMessage().startswith("combined mcp call")
    ]
    assert [message.split(" revision=")[0] for message in logged] == [
        "combined mcp call resource_list outcome=ok",
        *["combined mcp call resource outcome=ok"] * 2,
    ]
    assert " uri=" not in logged[0]
    assert [message.split(" uri=")[1].rsplit(" user_agent=", 1)[0] for message in logged[1:]] == [
        json.dumps(uri) for uri in uris
    ]


@REVISIONS
async def test_a_resource_reads_query_and_fragment_stay_out_of_the_request_log(
    mode: str,
    revision: str,
    logging_configured: None,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """The client parses the URI, which gives an `https` host an empty path (`/`) before
    the query; a `dfo` host keeps its query and fragment against the bare host."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
    ):
        with (
            caplog.at_level(logging.INFO, logger="harness.combined_mcp"),
            pytest.raises(MCPError),
        ):
            await client.read_resource("dfo://artifact?token=secret#frag")

    [logged] = [
        r.getMessage()
        for r in caplog.records
        if r.name == "harness.combined_mcp" and r.getMessage().startswith("combined mcp call")
    ]
    assert logged.rsplit(" user_agent=", 1)[0].endswith(" uri=" + json.dumps("dfo://artifact"))
    assert "secret" not in logged


@REVISIONS
async def test_the_rate_limit_counts_tool_calls_alone(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """A bucket of twelve, the least `/mcp/v2/`'s `run_steps` builds with, admits
    twelve tool calls after any number of other requests. A session DELETE never
    reaches middleware."""
    app = create_app(
        settings=Settings(
            database_url=pg_database_url,
            mcp_api_token=TOKEN,
            combined_mcp_requests_per_s=0.001,
            combined_mcp_burst=12,
        )
    )
    arguments = {"frame_ref": UNHELD_FRAME, "aggregation": "sum"}

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
    ):
        assert client.protocol_version == revision
        for _ in range(3):
            await client.list_tools()
            await client.list_resources()
            await client.read_resource(presentation_server._RENDERER_URI)
            if mode == "legacy":  # the 2026-07-28 revision has no ping
                await client.ping()
        admitted = [
            await client.call_tool("aggregate", arguments, raise_on_error=False) for _ in range(12)
        ]
        refused = await client.call_tool("aggregate", arguments, raise_on_error=False)

    assert {_envelope(answer)["code"] for answer in admitted} == {"rendering_not_recorded"}
    assert _envelope(refused)["code"] == "rate_limited"


@REVISIONS
async def test_an_unknown_tool_refuses_with_the_tools_the_server_serves(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """No child sees a call the parent cannot route, so analysis-mcp's own
    unknown-verb message never runs."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
    ):
        assert client.protocol_version == revision
        tools = sorted(tool.name for tool in await client.list_tools())
        result = await client.call_tool("summarise", {}, raise_on_error=False)

    assert result.is_error is True
    assert result.content[0].text.startswith(
        f"No tool is named 'summarise'. Call one of: {tools[0]}"
    )
    assert _envelope(result) == {
        "code": "tool_not_found",
        "retry_mode": "correct_and_retry",
        "fix": {"tools": tools},
    }


@REVISIONS
async def test_an_outside_client_cannot_call_a_harness_only_tool(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """data-mcp's own mount serves `resolve_definition`, refusing an identity that
    does not hash to its spec_id before it asks Search; the combined server refuses
    the same call as a tool it does not serve."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    arguments = {
        "spec_id": "spec_" + "0" * 32,
        "identity": {"identity_version": "spec1", "seed": "outside"},
    }

    async with running_lifespan(app):
        results = []
        for path in (DIRECT[0], COMBINED):
            async with Client(mounted_mcp_transport(app, path, token=TOKEN), mode=mode) as client:
                assert client.protocol_version == revision
                results.append(
                    await client.call_tool("resolve_definition", arguments, raise_on_error=False)
                )
    direct, combined = results

    assert _envelope(direct)["code"] == "request_invalid"
    assert _envelope(combined)["code"] == "tool_not_found"
    assert "resolve_definition" not in _envelope(combined)["fix"]["tools"]


@REVISIONS
async def test_arguments_that_fail_the_input_schema_refuse_in_the_envelope(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """The direct mount keeps fastmcp's bare validation text."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    arguments = {"frame_ref": UNHELD_FRAME}  # `aggregation` is required

    async with running_lifespan(app):
        results = []
        for path in (DIRECT[1], COMBINED):
            async with Client(mounted_mcp_transport(app, path, token=TOKEN), mode=mode) as client:
                assert client.protocol_version == revision
                results.append(await client.call_tool("aggregate", arguments, raise_on_error=False))
    direct, combined = results

    assert direct.is_error is True
    assert '"code"' not in direct.content[0].text
    assert combined.is_error is True
    assert combined.content[0].text.startswith(
        "The arguments to aggregate do not match its input schema: "
    )
    envelope = _envelope(combined)
    assert (envelope["code"], envelope["retry_mode"]) == ("request_invalid", "correct_and_retry")
    assert envelope["fix"]["tool"] == "aggregate"
    assert [problem.split(":")[0] for problem in envelope["fix"]["problems"]] == ["aggregation"]
    aggregate = await analysis_server.mcp.get_tool("aggregate")
    assert aggregate is not None
    hidden = analysis_server.PUBLIC_SHAPES["aggregate"].hidden
    assert envelope["fix"]["accepted"] == [
        name for name in aggregate.parameters["properties"] if name not in hidden
    ]


@REVISIONS
async def test_an_operation_outside_the_enum_names_the_values_it_takes(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """`accepted` is the listed schema's: `growth` without `rolling` and `anchor_key`."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
    ):
        assert client.protocol_version == revision
        compare = await client.call_tool(
            "compare", {"frame_ref": UNHELD_FRAME, "operation": "product"}, raise_on_error=False
        )
        growth = await client.call_tool(
            "growth", {"frame_ref": UNHELD_FRAME, "window_start": "2020"}, raise_on_error=False
        )
        long_operation = await client.call_tool(
            "compare", {"frame_ref": UNHELD_FRAME, "operation": "x" * 5000}, raise_on_error=False
        )
        long_name = await client.call_tool("x" * 5000, {}, raise_on_error=False)
        listed = {tool.name: tool for tool in await client.list_tools()}

    assert _envelope(compare)["code"] == "request_invalid"
    assert _envelope(compare)["fix"]["problems"] == [
        "operation: must be one of difference, sum, not 'product'"
    ]
    assert "...(truncated)" in long_operation.content[0].text
    assert "...(truncated)" in long_name.content[0].text
    assert _envelope(growth)["fix"]["accepted"] == list(listed["growth"].input_schema["properties"])
    assert not {"rolling", "anchor_key"} & set(_envelope(growth)["fix"]["accepted"])


@REVISIONS
@pytest.mark.parametrize(
    ("name", "fix"),
    [
        ("sum_of", {"tool": "compare", "operation": "sum"}),
        ("quotient_of", {"tool": "share_of", "operation": "quotient"}),
        ("get_skill_file", {"tool": "get_skill", "argument": "path"}),
    ],
)
async def test_a_merged_name_refuses_naming_the_listed_call(
    mode: str,
    revision: str,
    name: str,
    fix: dict[str, str],
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """A client holding a list from before the merge recovers in one call."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
    ):
        assert client.protocol_version == revision
        result = await client.call_tool(name, {"frame_ref": UNHELD_FRAME}, raise_on_error=False)

    assert result.is_error is True
    assert _envelope(result) == {
        "code": "tool_not_found",
        "retry_mode": "correct_and_retry",
        "fix": fix,
    }
    assert result.content[0].text.startswith(f"No tool is named {name!r}. Call {fix['tool']} ")


# presentation-mcp's recorded release document, whose `write_component` schema is the
# size the deployed one is.
_RECORDED_RELEASE = Path(__file__).resolve().parents[2] / (
    "presentation-mcp/tests/fixtures/release.json"
)

# The most o200k tokens the public tool list may cost as a client hands it to its
# model (the compact JSON of each tool's name, description and input schema). Every
# client pays it on every turn. The bound is the measured count, 19,146, rounded up
# to the next 500. The list must stay within 20,000. Lower the bound as it shrinks.
_PUBLIC_LIST_TOKEN_BOUND = 19_500


async def _public_list(monkeypatch: pytest.MonkeyPatch) -> list[mt.Tool]:
    """The combined server's `tools/list`, presentation-mcp's tools assembled from
    `_RECORDED_RELEASE`."""
    release = json.loads(_RECORDED_RELEASE.read_text())

    class _RecordedPlatform(_StubPlatform):
        @override
        async def release(self) -> dict[str, Any]:
            return release

    monkeypatch.setattr(presentation_server, "PlatformAssembler", _RecordedPlatform)
    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        return await client.list_tools()


async def test_the_public_list_stays_within_its_token_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoding = tiktoken.get_encoding("o200k_base")
    counted = {
        tool.name: len(
            encoding.encode(
                json.dumps(
                    {
                        "name": tool.name,
                        "description": tool.description or "",
                        "inputSchema": tool.input_schema,
                    },
                    separators=(",", ":"),
                )
            )
        )
        for tool in await _public_list(monkeypatch)
    }

    assert sum(counted.values()) <= _PUBLIC_LIST_TOKEN_BOUND, counted


def _schema_faults(node: object, path: str = "") -> Iterator[str]:
    """Where `node`, a JSON schema, holds what a client's model reads as noise or
    drops: a `$comment`, `$ref` or `$defs`, an empty `required`, or an `anyOf` with
    a null branch beside a `default` of null, where null says what omission says."""
    if isinstance(node, list):
        for index, item in enumerate(node):
            yield from _schema_faults(item, f"{path}[{index}]")
        return
    if not isinstance(node, dict):
        return
    for key in ("$comment", "$ref", "$defs"):
        if key in node:
            yield f"{path}/{key}"
    if node.get("required") == []:
        yield f"{path}/required"
    branches = node.get("anyOf")
    if (
        isinstance(branches, list)
        and {"type": "null"} in branches
        and "default" in node
        and node["default"] is None
    ):
        yield f"{path}/anyOf"
    for key, value in node.items():
        yield from _schema_faults(value, f"{path}/{key}")


async def test_no_public_schema_holds_noise_or_a_redundant_null_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    faults = {
        tool.name: faults
        for tool in await _public_list(monkeypatch)
        if (faults := list(_schema_faults(tool.input_schema)))
    }

    assert faults == {}


async def test_the_public_write_component_takes_a_patch_that_clears_a_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = {tool.name: tool for tool in await _public_list(monkeypatch)}

    jsonschema.validate(
        {"intent": {"title": None}, "component_id": "cmp_existing", "write_token": "cmw_existing"},
        tools["write_component"].input_schema,
    )


# The harness's tools and arguments, and the tools the merged ones replaced, none of
# which an outside client can use.
_HARNESS_NAMES = re.compile(
    r"\b(place_types|rolling|anchor_key|resolve_anchor|sum_of|quotient_of|get_skill_file)\b"
)


async def test_no_public_description_or_schema_names_a_harness_tool_or_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    named = {
        tool.name: sorted(set(found))
        for tool in await _public_list(monkeypatch)
        if (
            found := _HARNESS_NAMES.findall(
                json.dumps([tool.description, tool.input_schema, tool.title])
            )
        )
    }

    assert named == {}


class _ForwardedArguments(Middleware):
    """The innermost middleware. It records each call's arguments as the parent
    forwards them to a child, and answers without running the tool."""

    def __init__(self) -> None:
        self.arguments: list[dict[str, Any]] = []

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        self.arguments.append(dict(context.message.arguments or {}))
        return ToolResult(content="recorded")


@pytest.mark.parametrize("sent", [{"place_types": False}, {}], ids=["false", "absent"])
async def test_a_public_get_data_always_asks_for_the_type_columns(sent: dict[str, bool]) -> None:
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    forwarded = _ForwardedArguments()
    combined.add_middleware(forwarded)
    arguments = {"spec_id": "spec_" + "0" * 32, **sent}

    async with Client(combined) as client:
        await client.call_tool("get_skill", {"skill_id": "oda"})
        await client.call_tool("get_data", arguments)
        await client.call_tool("aggregate", {"frame_ref": UNHELD_FRAME, "aggregation": "sum"})

    assert forwarded.arguments == [
        {"skill_id": "oda"},
        {**arguments, "place_types": True},
        {
            "frame_ref": UNHELD_FRAME,
            "aggregation": "sum",
            FOLLOWS_TREE: True,
            "rebuild_lost_frames": True,
        },
    ]


_GROWTH = {"frame_ref": UNHELD_FRAME, "window_start": "2015"}


@pytest.mark.parametrize(
    ("sent", "forwarded_as", "refused"),
    [
        (
            {**_GROWTH, "rebuild_lost_frames": False},
            {**_GROWTH, FOLLOWS_TREE: True, "rebuild_lost_frames": True},
            None,
        ),
        ({**_GROWTH, "rolling": {"x": 1}}, None, "rolling"),
    ],
    ids=["forced", "hidden"],
)
async def test_a_public_call_refuses_a_hidden_argument_and_overwrites_a_forced_one(
    sent: dict[str, Any], forwarded_as: dict[str, Any] | None, refused: str | None
) -> None:
    """A forced argument is accepted with the forced value written over it. A hidden
    one the public form does not force is refused as unknown before the child's
    schema reads it, and the call never runs."""
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    forwarded = _ForwardedArguments()
    combined.add_middleware(forwarded)

    async with Client(combined) as client:
        listed = {listed.name: listed for listed in await client.list_tools()}
        result = await client.call_tool("growth", sent, raise_on_error=False)

    if refused is None:
        assert result.is_error is False
        assert forwarded.arguments == [forwarded_as]
        return
    envelope = _envelope(result)
    assert (envelope["code"], envelope["retry_mode"]) == ("request_invalid", "correct_and_retry")
    assert envelope["fix"] == {
        "tool": "growth",
        "problems": [f"{refused}: Unexpected keyword argument"],
        "accepted": list(listed["growth"].input_schema["properties"]),
    }
    assert forwarded.arguments == []


_LOST_SPEC = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "d" * 32}
_BARE_UNSTORED = "spec_" + "e" * 32
_LOST_OPS = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "d" * 32}


def test_a_validation_message_quoting_the_caller_is_capped() -> None:
    class Sent(BaseModel):
        frame: str

        @field_validator("frame")
        @classmethod
        def refused(cls, value: str) -> str:
            raise ValueError(value)

    with pytest.raises(PydanticValidationError) as caught:
        Sent(frame="x" * 5000)
    raised = public_parent.ValidationError("refused")
    raised.__cause__ = caught.value

    (problem,) = public_parent._problems(raised, {})

    assert len(problem) < 300


def _rebuilt_pair(lost: dict[str, str]) -> dict[str, str]:
    """The pair `_losing_platform` builds `lost` again as."""
    return {**lost, "content_version": lost["content_version"][:-32] + "9" * 32}


def _losing_platform(
    requests: list[httpx2.Request], lost: dict[str, str], *, status: int, retryable: bool
) -> Callable[..., PlatformAssembler]:
    """A factory for `presentation_mcp.server.PlatformAssembler` over a platform that
    serves `_RELEASE`, refuses `lost` as `frame_unavailable` with `status` and
    `retryable`, and holds `_rebuilt_pair` of it. That is the Spec's newest version,
    read or drawn when the spec_id comes alone, or the pair the analysis runner's
    replay computes. `requests` records every call but the release."""
    refused = httpx2.Response(
        status,
        json={
            "code": "frame_unavailable",
            "retryable": retryable,
            "detail": "gone",
            "cause": {"code": "expired" if retryable else "unknown"},
        },
    )
    rebuilt = _rebuilt_pair(lost)
    envelope = resolved_revision("line_chart", component_id="cmp_1", revision=1)
    envelope = {**envelope, "provenance": {**envelope["provenance"], "inputs": [rebuilt]}}

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/presentation/release":
            return httpx2.Response(200, json=_RELEASE)
        requests.append(request)
        if request.method == "GET":
            if request.url.path.endswith(lost["content_version"]):
                return refused
            return httpx2.Response(200, json={**rebuilt, "dimensions": {}})
        if request.url.path == "/api/datasets/analysis":
            member = {
                "spec": {"spec_id": rebuilt["spec_id"]},
                "content_version": rebuilt["content_version"],
            }
            return httpx2.Response(200, json={"ref": {"members": [member]}})
        if json.loads(request.content)["intent"]["frame_ref"] == lost:
            return refused
        body = {
            "component_id": "cmp_1",
            "revision": 1,
            "fact_summary": {},
            "resolved_payload": envelope,
            "write_token": "cmw_stub1",
        }
        return httpx2.Response(201, json=body)

    def factory(*, settings: Any, auth: Any = None) -> PlatformAssembler:
        return PlatformAssembler(
            settings=settings, auth=auth, transport=httpx2.MockTransport(handler)
        )

    return factory


def _lost_frame_arguments(name: str, lost: dict[str, str]) -> dict[str, Any]:
    if name == "describe_frame":
        return {"frame_ref": lost}
    return {"intent": {**LINE_CHART_INTENT, "frame_ref": lost}}


_SEARCHED_IDENTITY: dict[str, Any] = {"dataset": "DAC1", "fixed": {"measure": "ODA"}}
_SEARCHED_SPEC = spec_id_for(canonicalize(_SEARCHED_IDENTITY))
_BARE_CALLS: dict[str, tuple[dict[str, Any], str]] = {
    "aggregate": (
        {"frame_ref": {"spec_id": _SEARCHED_SPEC}, "aggregation": "sum"},
        "/api/datasets/analysis",
    ),
    "describe_frame": ({"frame_ref": {"spec_id": _SEARCHED_SPEC}}, "/api/presentation/frames"),
    "write_component": (
        {"intent": {**LINE_CHART_INTENT, "frame_ref": {"spec_id": _SEARCHED_SPEC}}},
        "/api/presentation/components",
    ),
    "export_data": ({"frame_ref": {"spec_id": _SEARCHED_SPEC}}, "/api/datasets/exports"),
}


async def _no_token() -> dict[str, str]:
    return {}


@asynccontextmanager
async def _bare_call_client(
    handler: Callable[[httpx2.Request], httpx2.Response],
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[Client]:
    """A client of the combined server whose three upstream clients answer through
    `handler`, with the release answered, and `_SEARCHED_SPEC` as `search` stores it."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/presentation/release":
            return httpx2.Response(200, json=_RELEASE)
        return handler(request)

    definition_registration._registered.clear()
    transport = httpx2.MockTransport(answer)
    monkeypatch.setattr(
        presentation_server,
        "PlatformAssembler",
        lambda *, settings, auth=None: PlatformAssembler(
            settings=settings, auth=auth, transport=transport
        ),
    )
    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        store = InMemoryDefinitionStore()
        await store.put_many(
            [
                StoredDefinition(
                    spec_id=_SEARCHED_SPEC,
                    schema_version=1,
                    canonical_bytes=canonicalize(_SEARCHED_IDENTITY),
                )
            ]
        )
        set_store(store)
        client_holder.set_client(UpstreamClient(settings=DataMcpSettings(), transport=transport))
        runner_holder.set(
            RunnerClient(
                base_url="http://runner.test",
                timeout_s=5.0,
                read_timeout_s=5.0,
                caller_principal=None,
                auth=_no_token,
                transport=transport,
            )
        )
        yield client


@pytest.mark.parametrize("name", _BARE_CALLS)
async def test_a_bare_spec_fresh_from_search_is_registered_before_its_call_runs(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dfo-apis refuses an id it has not registered, and `search` registers none."""
    arguments, path = _BARE_CALLS[name]
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json={})

    async with _bare_call_client(handler, monkeypatch) as client:
        await client.call_tool(name, arguments, raise_on_error=False)

    register, called, *_ = requests
    assert json.loads(register.content) == {
        "schema_version": 1,
        "definition": {
            "schema_version": 1,
            "spec_id": _SEARCHED_SPEC,
            "identity": _SEARCHED_IDENTITY,
        },
    }
    assert (register.method, register.url.path) == ("POST", "/api/datasets/register")
    assert called.url.path.startswith(path)


async def test_a_spec_dfo_apis_will_not_register_refuses_in_the_calling_tools_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            422, json={"code": "spec_id_mismatch", "detail": "differs", "retryable": False}
        )

    arguments, _ = _BARE_CALLS["aggregate"]
    async with _bare_call_client(handler, monkeypatch) as client:
        result = await client.call_tool("aggregate", arguments, raise_on_error=False)

    assert result.is_error is True
    envelope = _envelope(result)
    assert (envelope["code"], envelope["fix"]["tool"]) == ("upstream_error", "aggregate")
    assert [request.url.path for request in requests] == ["/api/datasets/register"]


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.Response(
            500, json={"code": "identity_quarantined", "detail": "held", "retryable": False}
        ),
        httpx2.TimeoutException("slow"),
    ],
    ids=["5xx", "timeout"],
)
async def test_a_failed_registration_a_retry_may_mend_lets_the_call_run(
    failure: httpx2.Response | Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dfo-apis may already hold the id, so its answer stands."""
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.url.path != "/api/datasets/register":
            return httpx2.Response(200, json={})
        if isinstance(failure, Exception):
            raise failure
        return failure

    arguments, path = _BARE_CALLS["aggregate"]
    async with _bare_call_client(handler, monkeypatch) as client:
        await client.call_tool("aggregate", arguments, raise_on_error=False)

    assert requests[-1].url.path == path


async def test_each_bare_id_of_a_call_registers_once_in_a_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other_identity = {**_SEARCHED_IDENTITY, "dataset": "DAC2A"}
    other = spec_id_for(canonicalize(other_identity))
    registered: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets/register":
            registered.append(json.loads(request.content)["definition"]["spec_id"])
        return httpx2.Response(200, json={})

    arguments = {"frame_ref": {"spec_id": _SEARCHED_SPEC}, "right_frame_ref": {"spec_id": other}}
    async with _bare_call_client(handler, monkeypatch) as client:
        await get_store().put_many(
            [
                StoredDefinition(
                    spec_id=other, schema_version=1, canonical_bytes=canonicalize(other_identity)
                )
            ]
        )
        await client.call_tool("compare", arguments, raise_on_error=False)
        await client.call_tool("compare", arguments, raise_on_error=False)

    assert sorted(registered) == sorted([_SEARCHED_SPEC, other])


@pytest.mark.parametrize("store_reads", [True, False], ids=["unheld", "store-down"])
async def test_a_spec_this_service_cannot_read_is_left_for_dfo_apis_to_answer(
    store_reads: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            404, json={"code": "spec_not_found", "detail": "unknown", "retryable": False}
        )

    async def store_down(*_: object, **__: object) -> None:
        raise DefinitionStoreUnavailable("down")

    if not store_reads:
        monkeypatch.setattr(InMemoryDefinitionStore, "get", store_down)
    async with _bare_call_client(handler, monkeypatch) as client:
        result = await client.call_tool(
            "aggregate",
            {"frame_ref": {"spec_id": _BARE_UNSTORED}, "aggregation": "sum"},
            raise_on_error=False,
        )

    assert [request.url.path for request in requests] == ["/api/datasets/analysis"]
    assert _envelope(result)["code"] == "frame_not_held"


@pytest.mark.parametrize("name", ["describe_frame", "write_component"])
@pytest.mark.parametrize("retryable", [False, True], ids=["lost", "expired"])
@pytest.mark.parametrize(
    ("lost", "calls"),
    [
        # The refused call, then the newest version's read or create.
        pytest.param(_LOST_SPEC, 2, id="spec_"),
        # The refused call, the replay, then the replayed pair's read or create.
        pytest.param(_LOST_OPS, 3, id="ops_"),
    ],
)
async def test_a_public_presentation_call_builds_a_lost_frame_again(
    name: str,
    retryable: bool,
    lost: dict[str, str],
    calls: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public server forces `rebuild_lost_frames` and lists the tool without it,
    so a frame the platform no longer holds is built again, a `spec_` frame at its
    newest version and an `ops_` frame by replaying its recipe, and the reply names
    both versions. The harness's mount keeps `frame_unavailable`
    (presentation-mcp's `test_the_mount_refuses_a_lost_pair_frame_unavailable`)."""
    requests: list[httpx2.Request] = []
    monkeypatch.setattr(
        presentation_server,
        "PlatformAssembler",
        _losing_platform(requests, lost, status=404, retryable=retryable),
    )

    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        if lost is _LOST_SPEC:
            frame = FrameRef(**lost)
            await get_frame_store().put_mint_record(
                MintRecord(frame=frame, dataset=frame, options={})
            )
        listed = {tool.name: tool for tool in await client.list_tools()}
        result = await client.call_tool(
            name, _lost_frame_arguments(name, lost), raise_on_error=False
        )

    assert "rebuild_lost_frames" not in listed[name].input_schema["properties"]
    assert result.is_error is False
    text = "\n".join(block.text for block in result.content if isinstance(block, mt.TextContent))
    assert lost["content_version"] in text
    assert _rebuilt_pair(lost)["content_version"] in text
    assert len(requests) == calls


@pytest.mark.parametrize("name", ["describe_frame", "write_component"])
@pytest.mark.parametrize("lost", [_LOST_SPEC, _LOST_OPS], ids=["spec_", "ops_"])
async def test_a_public_presentation_call_passes_back_a_503_frame_unavailable(
    name: str, lost: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 503 `frame_unavailable` is a failed read, so the public call refuses it as
    retryable and builds nothing."""
    requests: list[httpx2.Request] = []
    monkeypatch.setattr(
        presentation_server,
        "PlatformAssembler",
        _losing_platform(requests, lost, status=503, retryable=True),
    )

    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        result = await client.call_tool(
            name, _lost_frame_arguments(name, lost), raise_on_error=False
        )

    envelope = _envelope(result)
    assert (envelope["code"], envelope["retry_mode"]) == ("frame_unavailable", "retry_after_delay")
    first = requests[0]
    assert all(
        (request.method, request.url.path) == (first.method, first.url.path) for request in requests
    )


async def test_the_public_get_data_lists_the_type_columns_in_place_of_place_types() -> None:
    """data-mcp's own mount keeps `place_types` for the harness. The public listing
    omits the argument and any sentence about it, and its description names
    the columns and party kinds every public frame carries."""
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))

    async with Client(combined) as client:
        listed = {tool.name: tool for tool in await client.list_tools()}
    served = await data_server.mcp.get_tool("get_data")

    assert served is not None
    assert "place_types" in served.parameters["properties"]
    get_data = listed["get_data"]
    assert set(get_data.input_schema["properties"]) == set(served.parameters["properties"]) - {
        "place_types"
    }
    description = get_data.description or ""
    for named in (
        "observationAbout_type",
        "financingProvider_party_kind",
        "financingRecipient_party_kind",
        "party, residual, or total",
    ):
        assert named in description, named


async def test_the_public_list_leaves_out_the_harness_rolling_arguments() -> None:
    """analysis-mcp's own mount keeps `rolling`, `anchor_key`, `rolling_follows_tree`
    and `rebuild_lost_frames` for the harness, and the public list has none of them.
    A window bound and a `time_period` threshold take a year relative to the latest
    in their place."""
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))

    async with Client(combined) as client:
        listed = {tool.name: tool for tool in await client.list_tools()}
    served = {tool.name: tool for tool in await analysis_server.mcp.list_tools()}

    for name in PUBLIC_VERBS:
        hidden = {FOLLOWS_TREE, "rebuild_lost_frames"}
        if name in ROLLING_ARGUMENT_TOOLS:
            hidden |= {"rolling", "anchor_key"}
        assert set(listed[name].input_schema["properties"]) == (
            set(served[name].parameters["properties"]) - hidden
        ), name
        assert hidden <= set(served[name].parameters["properties"]), name
    assert {"rolling", "anchor_key"} <= set(served["growth"].parameters["properties"])
    relative = {"anchor": {"const": "latest"}, "offset": {"type": "integer", "maximum": 0}}
    for name, bound in product(("growth", "rank"), ("window_start", "window_end")):
        branches = listed[name].input_schema["properties"][bound]["anyOf"]
        assert [branch.get("properties") for branch in branches] == [None, relative], name
    (threshold,) = [
        item
        for item in listed["filter"].input_schema["properties"]["predicates"]["items"]["anyOf"]
        if item["properties"]["kind"].get("const") == "ordered_threshold"
    ]
    assert threshold["properties"]["value"]["anyOf"][-1]["properties"] == relative
    assert listed.keys() == PUBLIC_TOOLS
    assert listed["compare"].input_schema["properties"]["operation"]["enum"] == [
        "difference",
        "sum",
    ]
    assert listed["share_of"].input_schema["properties"]["operation"]["enum"] == [
        "share",
        "quotient",
    ]


_KNOWN_TRACE_ID = "0af7651916cd43dd8448eb211c80319c"

# An exception text naming what an outside caller must never see.
_SECRET_FAILURE = (
    "403 reading gs://dfo-prod-frames/private/frame.parquet as "
    "serviceAccount:runtime@dfo-prod.iam.gserviceaccount.com"
)


def _assert_no_secret(replied: str) -> None:
    assert "gs://" not in replied
    assert "dfo-prod" not in replied
    assert "iam.gserviceaccount.com" not in replied


def _assert_logged_under(
    caplog: pytest.LogCaptureFixture, trace_id: str, *, logger: str = "harness.combined_mcp"
) -> None:
    """One ERROR record from `logger` names `trace_id` and carries the
    exception, whose chain holds the secret text."""
    [record] = [r for r in caplog.records if r.name == logger and r.levelno >= logging.ERROR]
    assert f"trace_id={trace_id}" in record.getMessage()
    assert record.exc_info is not None
    raised = record.exc_info[1]
    chain = [raised, raised.__cause__ if raised is not None else None]
    assert any(_SECRET_FAILURE in str(exc) for exc in chain if exc is not None)


async def test_a_tool_that_raises_refuses_with_no_trace_id_and_none_of_its_text(
    logging_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """The exception's text can name a bucket or a service account, so the
    refusal carries neither, and the log line carries the trace id and the
    exception. The direct mount, which answers loopback clients alone, keeps
    fastmcp's own text."""

    def explode() -> str:
        raise RuntimeError(_SECRET_FAILURE)

    data_server.mcp.tool(explode)
    monkeypatch.setattr(refusal_module, "current_trace_id", lambda: _KNOWN_TRACE_ID)
    try:
        app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
        async with running_lifespan(app):
            results = []
            with caplog.at_level(logging.ERROR, logger="harness.combined_mcp"):
                for path in (DIRECT[0], COMBINED):
                    async with Client(mounted_mcp_transport(app, path, token=TOKEN)) as client:
                        results.append(await client.call_tool("explode", {}, raise_on_error=False))
    finally:
        data_server.mcp.local_provider.remove_tool("explode")
    direct, combined = results

    assert direct.is_error is True
    assert direct.content[0].text == f"Error calling tool 'explode': {_SECRET_FAILURE}"
    assert combined.is_error is True
    envelope = _envelope(combined)
    assert envelope == {
        "code": "internal_error",
        "retry_mode": "do_not_retry",
        "fix": {"tool": "explode"},
    }
    message = internal_error_message(subject="explode")
    assert combined.content[0].text.startswith(f"{message}\n\n")
    assert combined.structured_content is not None
    assert combined.structured_content["message"] == message
    replied = combined.content[0].text + json.dumps(combined.structured_content)
    assert _KNOWN_TRACE_ID not in replied
    _assert_no_secret(replied)
    _assert_logged_under(caplog, _KNOWN_TRACE_ID)


async def test_a_resource_read_that_raises_fails_with_no_trace_id_and_none_of_its_text(
    logging_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """An unexpected exception inside the artifact resource fails with fixed
    text, logged by data-mcp with its trace id, while the resource's
    own refusals, written for the caller, pass through unchanged."""

    def unreachable() -> UpstreamClient:
        raise RuntimeError(_SECRET_FAILURE)

    monkeypatch.setattr(artifact_resource, "get_client", unreachable)
    monkeypatch.setattr(refusal_module, "current_trace_id", lambda: _KNOWN_TRACE_ID)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client,
    ):
        with (
            caplog.at_level(logging.ERROR, logger="data_mcp.artifact_resource"),
            pytest.raises(MCPError) as raised,
        ):
            await client.read_resource(_ARTIFACT_URI)
        with pytest.raises(MCPError) as refused:
            await client.read_resource(_ARTIFACT_URI.replace("/cv_1/", "/not-a-content-version/"))

    message = str(raised.value)
    assert message == "internal_error: " + internal_error_message(subject="Reading this resource")
    assert _KNOWN_TRACE_ID not in message
    _assert_no_secret(message)
    _assert_logged_under(caplog, _KNOWN_TRACE_ID, logger="data_mcp.artifact_resource")
    assert str(refused.value).startswith(
        "request_invalid: content_version 'not-a-content-version' does not look like a cv_ id"
    )


def test_every_server_writes_the_same_refusal_text_for_the_same_fields() -> None:
    """data-mcp, analysis-mcp and the combined server render the envelope
    through one helper, so one set of fields gives one text."""
    message = "The frame failed its integrity check."
    fix = {"frame_ref": UNHELD_FRAME}
    data = data_tool_errors.to_tool_result(
        data_tool_errors.ToolRefusal(
            code=data_tool_errors.ToolErrorCode.FRAME_INTEGRITY_FAILED, message=message, fix=fix
        )
    )
    analysis = analysis_tool_errors.to_tool_result(
        analysis_tool_errors.ToolRefusal(
            code=analysis_tool_errors.ToolErrorCode.FRAME_INTEGRITY_FAILED,
            message=message,
            fix=fix,
        )
    )
    combined = public_parent._refusal(
        code="frame_integrity_failed",
        retry_mode=RetryMode.DO_NOT_RETRY,
        message=message,
        fix=fix,
    )

    texts = [result.content[0].text for result in (data, analysis, combined)]
    assert texts[0] == (
        f"{message}\n\n"
        '{"code":"frame_integrity_failed","retry_mode":"do_not_retry",'
        f'"fix":{{"frame_ref":{json.dumps(UNHELD_FRAME, separators=(",", ":"))}}}}}'
    )
    assert texts[1] == texts[0]
    assert texts[2] == texts[0]


@REVISIONS
async def test_get_data_through_the_combined_server_runs_under_the_external_budget(
    mode: str,
    revision: str,
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    read: dict[str, list[CallBudget]] = {}
    current_call_budget = get_data_tool.current_call_budget
    path_now = ""

    def recording() -> CallBudget:
        budget = current_call_budget()
        read.setdefault(path_now, []).append(budget)
        return budget

    monkeypatch.setattr(get_data_tool, "current_call_budget", recording)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        for path_now in (COMBINED, DIRECT[0]):
            async with Client(
                mounted_mcp_transport(app, path_now, token=TOKEN), mode=mode
            ) as client:
                assert client.protocol_version == revision
                await client.call_tool("get_data", CONTRADICTORY_GET_DATA, raise_on_error=False)

    assert set(read) == {COMBINED, DIRECT[0]}
    assert set(read[COMBINED]) == {EXTERNAL_CALL_BUDGET}
    assert set(read[DIRECT[0]]) == {DIRECT_CALL_BUDGET}


@REVISIONS
async def test_a_tool_call_over_the_rate_limit_refuses_in_the_envelope(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """A bucket of twelve, the least `/mcp/v2/`'s `run_steps` builds with, that
    refills once in 1000 s admits twelve tool calls. The direct mount is not limited."""
    app = create_app(
        settings=Settings(
            database_url=pg_database_url,
            mcp_api_token=TOKEN,
            combined_mcp_requests_per_s=0.001,
            combined_mcp_burst=12,
        )
    )
    arguments = {"frame_ref": UNHELD_FRAME, "aggregation": "sum"}

    async with running_lifespan(app):
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client:
            assert client.protocol_version == revision
            results = [
                await client.call_tool("aggregate", arguments, raise_on_error=False)
                for _ in range(13)
            ]
        async with Client(mounted_mcp_transport(app, DIRECT[1], token=TOKEN), mode=mode) as client:
            direct = await client.call_tool("aggregate", arguments, raise_on_error=False)

    assert _envelope(results[0])["code"] == "rendering_not_recorded"
    assert (
        results[-1]
        .content[0]
        .text.startswith(
            "This server is receiving more calls than it accepts across all of its callers."
        )
    )
    assert _envelope(results[-1]) == {
        "code": "rate_limited",
        "retry_mode": "retry_after_delay",
        "fix": {},
        "retry_after_s": 1000.0,
    }
    assert _envelope(direct)["code"] == "frame_not_held"


# A call limit short enough for a test to reach, in place of `EXTERNAL_CALL_LIMIT_S`.
LIMIT_S = 0.5

# How long a test's client waits on a call the limit should stop, so a server that
# fails to stop it fails the test instead of hanging it.
_CLIENT_TIMEOUT_S = 10

_ARTIFACT_URI = f"dfo://artifact/spec_{'5' * 32}/cv_1/sha256:{'1' * 64}"
# A spec the definition store does not hold, which a public `get_data` mints on the
# registry-fallback path.
_UNSTORED_IDENTITY = {
    "identity_version": "spec1",
    "shape": {"id": "LimitTestShape", "kind": "stat_var"},
    "entities": {"reporter": ["country/KEN"]},
    "facets": {},
    "requested_window": {"kind": "all"},
    "slots": [],
}
_UNSTORED_SPEC = spec_id_for(canonicalize(_UNSTORED_IDENTITY))


class _StalledUpstream:
    """apis holding every request until `release` is set, recording the path of each
    request whose wait was cancelled. Once released, it answers 400."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.cancelled: list[str] = []

    async def handler(self, request: httpx2.Request) -> httpx2.Response:
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.append(request.url.path)
            raise
        return httpx2.Response(400)


@pytest.fixture
def stalled_upstream() -> Iterator[_StalledUpstream]:
    """data-mcp's upstream client, answering through a `_StalledUpstream`."""
    upstream = _StalledUpstream()
    client_holder.set_client(
        UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(upstream.handler))
    )
    try:
        yield upstream
    finally:
        upstream.release.set()
        client_holder.set_client(None)


@pytest.fixture
def empty_mint_ledger(monkeypatch: pytest.MonkeyPatch) -> MintLedger:
    """A fresh mint ledger, so a mint one test holds is not held in the next."""
    ledger = MintLedger()
    monkeypatch.setattr(get_data_tool, "_mint_ledger", ledger)
    return ledger


def _limited_app(*, call_limit_s: float = LIMIT_S, **settings: Any) -> Any:
    """The combined server's app, alone, with a short call limit."""
    combined = build_combined_mcp(
        settings=Settings(mcp_api_token=TOKEN, **settings), call_limit_s=call_limit_s
    )
    mcp_auth.apply_gate(combined, token=TOKEN, disabled=False)
    return public_http_app(combined)


def _stopped_envelope(tool: str, limit_s: float = LIMIT_S) -> dict[str, Any]:
    return {
        "code": "service_unavailable",
        "retry_mode": "retry_after_delay",
        "fix": {"tool": tool, "limit_s": limit_s},
        "retry_after_s": 5.0,
    }


def test_the_combined_server_stops_calls_at_the_external_call_limit_by_default() -> None:
    """`get_data`'s own deadline is sized to end inside this limit
    (`common.call_limit.EXTERNAL_CALL_MARGIN_S`)."""
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    [limit] = [m for m in combined.middleware if isinstance(m, public_parent._CallLimit)]

    assert limit._limit_s == EXTERNAL_CALL_LIMIT_S
    assert EXTERNAL_CALL_BUDGET.deadline_s is not None
    assert EXTERNAL_CALL_BUDGET.deadline_s < EXTERNAL_CALL_LIMIT_S


@REVISIONS
async def test_a_stalled_search_is_stopped_at_the_limit_on_the_combined_server_alone(
    mode: str,
    revision: str,
    stalled_upstream: _StalledUpstream,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """`search` runs under the upstream client's own retry budget, which is longer
    than the limit. Through the combined server the call is cancelled at the limit,
    its upstream request with it; through data-mcp directly it runs on."""
    app = _limited_app()
    arguments = {"parts": [{"variable": "aid to Kenya"}]}

    async with running_lifespan(app):
        async with Client(
            mounted_mcp_transport(app, "/", token=TOKEN), mode=mode, timeout=_CLIENT_TIMEOUT_S
        ) as client:
            assert client.protocol_version == revision
            started = time.monotonic()
            stopped = await client.call_tool("search", arguments, raise_on_error=False)
            stopped_after = time.monotonic() - started
        cancelled = list(stalled_upstream.cancelled)

        async with Client(data_server.mcp) as client:
            direct = asyncio.create_task(
                client.call_tool("search", arguments, raise_on_error=False)
            )
            await asyncio.sleep(3 * LIMIT_S)
            still_running = not direct.done()
            stalled_upstream.release.set()
            answered = await direct

    assert stopped.is_error is True
    assert stopped.content[0].text.startswith(
        f"search did not finish within the {LIMIT_S:g}s this server allows a call, so the "
        "call was stopped. Repeat it unchanged after 5s."
    )
    assert _envelope(stopped) == _stopped_envelope("search")
    assert LIMIT_S <= stopped_after < LIMIT_S + 1.0
    assert cancelled == ["/api/search/resolve"]
    assert still_running is True
    assert answered.structured_content is not None
    assert answered.structured_content["code"] == "upstream_error"


async def test_a_stalled_resource_read_is_stopped_at_the_limit(
    stalled_upstream: _StalledUpstream,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    app = _limited_app()

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN), timeout=_CLIENT_TIMEOUT_S) as client,
    ):
        with pytest.raises(MCPError) as raised:
            await client.read_resource(_ARTIFACT_URI)

    assert str(raised.value) == (
        f"service_unavailable: reading this resource did not finish within the {LIMIT_S:g}s "
        "this server allows a request, so it was stopped. Read it again after 5s."
    )
    assert stalled_upstream.cancelled == [f"/api/datasets/spec_{'5' * 32}/cv_1"]


async def test_a_get_data_mint_stopped_at_the_limit_keeps_its_mint_ledger_slot(
    stalled_upstream: _StalledUpstream,
    empty_mint_ledger: MintLedger,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """apis keeps running a mint whose client went away, so the slot the
    cancelled POST took stays held, and a repeat of the call refuses rather than
    starting the same mint twice."""
    app = _limited_app()

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN), timeout=_CLIENT_TIMEOUT_S) as client,
    ):
        stopped = await client.call_tool(
            "get_data", {"spec_id": _UNSTORED_SPEC}, raise_on_error=False
        )
        repeated = await client.call_tool(
            "get_data", {"spec_id": _UNSTORED_SPEC}, raise_on_error=False
        )

    assert _envelope(stopped) == _stopped_envelope("get_data")
    assert stalled_upstream.cancelled == ["/api/datasets"]
    assert len(empty_mint_ledger._held) == 1
    assert repeated.structured_content is not None
    assert _envelope(repeated)["code"] == "service_unavailable"
    assert _envelope(repeated)["fix"]["spec_id"] == _UNSTORED_SPEC


class _JumpingClock:
    """Real monotonic time plus an offset a test moves forward."""

    def __init__(self) -> None:
        self.offset = 0.0

    def __call__(self) -> float:
        return time.monotonic() + self.offset


@pytest.mark.parametrize(
    ("poll_time_left_s", "outcome"),
    [(0.2, "operation_still_processing"), (3.0, "stopped")],
    ids=["deadline inside the limit", "deadline past the limit"],
)
async def test_get_data_refuses_on_its_own_deadline_before_the_limit_stops_it(
    poll_time_left_s: float,
    outcome: str,
    monkeypatch: pytest.MonkeyPatch,
    empty_mint_ledger: MintLedger,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """apis accepts the mint as a background operation that never finishes.
    When the POST is answered, the call's deadline clock jumps so its poll has
    `poll_time_left_s` of real time left. With that inside the limit, `get_data`
    answers its own refusal; past it, the limit stops the call."""
    limit_s = 1.5
    clock = _JumpingClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    operation = {
        "operation_id": "op_" + "0" * 64,
        "status": "running",
        "poll": "/api/datasets/operations/op_" + "0" * 64,
        "retry_after_ms": 50,
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            assert EXTERNAL_CALL_BUDGET.deadline_s is not None
            clock.offset += (
                EXTERNAL_CALL_BUDGET.deadline_s
                - EXTERNAL_CALL_BUDGET.post_mint_reserve_s
                - poll_time_left_s
            )
            return httpx2.Response(202, json={"operation": operation})
        assert request.url.path == operation["poll"]
        return httpx2.Response(200, json={"operation": operation})

    client_holder.set_client(
        UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(handler))
    )
    app = _limited_app(call_limit_s=limit_s)
    try:
        async with (
            running_lifespan(app),
            Client(
                mounted_mcp_transport(app, "/", token=TOKEN), timeout=_CLIENT_TIMEOUT_S
            ) as client,
        ):
            started = time.monotonic()
            result = await client.call_tool(
                "get_data", {"spec_id": _UNSTORED_SPEC}, raise_on_error=False
            )
            answered_after = time.monotonic() - started
    finally:
        client_holder.set_client(None)

    if outcome == "stopped":
        assert _envelope(result) == _stopped_envelope("get_data", limit_s)
        assert answered_after >= limit_s
    else:
        assert _envelope(result)["code"] == "operation_still_processing"
        assert answered_after < limit_s


@REVISIONS
async def test_an_address_caller_reaches_dfo_apis_with_its_surface_and_user_agent(
    mode: str, revision: str, running_lifespan: Callable[..., Any]
) -> None:
    """The caller, surface and User-Agent a client sends to `/mcp/` arrive at
    dfo-apis beside the principal, with its `clientInfo` name where the revision
    delivers it on a call. A 2025-11-25 client names itself on initialize alone,
    which this stateless server does not keep for the call."""
    caller = "ip:" + "ab" * 16
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(400)

    client_holder.set_client(
        UpstreamClient(
            settings=DataMcpSettings(dfo_caller_principal="principal-secret"),
            transport=httpx2.MockTransport(handler),
        )
    )
    app = _limited_app()
    transport = StreamableHttpTransport(
        url="http://testserver/",
        auth=TOKEN,
        headers={"x-dfo-caller": caller, "user-agent": "claude-user/1.0"},
        httpx_client_factory=cast(
            McpHttpClientFactory,
            lambda **kwargs: httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url="http://testserver", **kwargs
            ),
        ),
    )
    try:
        async with (
            running_lifespan(app),
            Client(
                transport,
                timeout=_CLIENT_TIMEOUT_S,
                mode=mode,
                client_info=mt.Implementation(name="Anthropic/ClaudeAI", version="1.0"),
            ) as client,
        ):
            await client.call_tool("get_data", {"spec_id": _UNSTORED_SPEC}, raise_on_error=False)
    finally:
        client_holder.set_client(None)

    mcp_client = "Anthropic/ClaudeAI" if revision == "2026-07-28" else None
    assert seen
    for request in seen:
        assert request.headers["x-dfo-caller"] == caller
        assert request.headers["x-dfo-surface"] == "mcp"
        assert request.headers["x-dfo-user-agent"] == "claude-user/1.0"
        assert request.headers.get("x-dfo-mcp-client") == mcp_client


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


async def test_the_in_flight_cap_refuses_the_next_call_at_once_and_admits_after_one_ends(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    probe = FastMCP(name="probe")
    started: list[str] = []
    releases = {key: asyncio.Event() for key in ("first", "second", "third")}

    @probe.tool
    async def hold(key: str) -> str:
        started.append(key)
        await releases[key].wait()
        return key

    combined = build_combined_mcp(
        settings=Settings(mcp_api_token=TOKEN, combined_mcp_max_in_flight=2)
    )
    combined.mount(probe)
    mcp_auth.apply_gate(combined, token=TOKEN, disabled=False)
    app = public_http_app(combined)

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client,
    ):
        first = asyncio.create_task(client.call_tool("hold", {"key": "first"}))
        second = asyncio.create_task(client.call_tool("hold", {"key": "second"}))
        await _until(lambda: len(started) == 2)
        refused = await client.call_tool("hold", {"key": "third"}, raise_on_error=False)
        started_when_refused = sorted(started)
        releases["first"].set()
        await first
        third = asyncio.create_task(client.call_tool("hold", {"key": "third"}))
        await _until(lambda: "third" in started)
        releases["second"].set()
        releases["third"].set()
        answers = [(await task).content[0].text for task in (second, third)]

    assert started_when_refused == ["first", "second"]
    assert refused.content[0].text.startswith(
        "This server is already running as many calls as it runs at once (2). Repeat the "
        "call unchanged after 5s."
    )
    assert _envelope(refused) == {
        "code": "rate_limited",
        "retry_mode": "retry_after_delay",
        "fix": {"max_in_flight": 2},
        "retry_after_s": 5.0,
    }
    assert answers == ["second", "third"]


def _probe_app(*, call_limit_s: float = EXTERNAL_CALL_LIMIT_S, max_in_flight: int = 16) -> Any:
    """The combined server with `_PROBE` mounted beside its children, and its
    in-flight limit, for tests that need tools with a known behaviour."""
    settings = Settings(mcp_api_token=TOKEN, combined_mcp_max_in_flight=max_in_flight)
    limits = public_parent.PublicLimits.from_settings(settings)
    combined = build_combined_mcp(settings=settings, limits=limits, call_limit_s=call_limit_s)
    combined.mount(_PROBE)
    mcp_auth.apply_gate(combined, token=TOKEN, disabled=False)
    return public_http_app(combined), limits.in_flight


_PROBE = FastMCP(name="probe")
_PROBE_STARTED: list[str] = []


@_PROBE.tool
async def hold() -> str:
    """Runs until cancelled."""
    _PROBE_STARTED.append("hold")
    await asyncio.Event().wait()
    return "unreachable"


@_PROBE.tool
def quick() -> str:
    return "done"


@_PROBE.tool
def explode() -> str:
    raise RuntimeError(_SECRET_FAILURE)


@_PROBE.tool
def times_out() -> str:
    raise TimeoutError("the upstream read timed out")


def _data_refusal(code: data_tool_errors.ToolErrorCode, **fields: Any) -> ToolResult:
    """A refusal as data-mcp's `to_tool_result` writes it."""
    return data_tool_errors.to_tool_result(
        data_tool_errors.ToolRefusal(code=code, message=code.value, fix={}, **fields)
    )


@_PROBE.tool
def refuses_upstream() -> ToolResult:
    """Refuses as data-mcp does when apis fails the call."""
    return _data_refusal(data_tool_errors.ToolErrorCode.UPSTREAM_ERROR, upstream_code="bad_shape")


@_PROBE.tool
def refuses_release_mismatch() -> ToolResult:
    """Refuses as presentation-mcp does for a release the platform does not serve."""
    return ToolResult(
        content="release_mismatch", meta=refusal_meta(code="release_mismatch"), is_error=True
    )


@_PROBE.tool
def refuses_caller() -> ToolResult:
    """Refuses as data-mcp does for a definition this deployment does not hold."""
    return _data_refusal(data_tool_errors.ToolErrorCode.DEFINITION_NOT_HELD)


@_PROBE.tool
def still_processing() -> ToolResult:
    """Refuses as `get_data` does when its deadline passes with the mint still running."""
    return _data_refusal(data_tool_errors.ToolErrorCode.OPERATION_STILL_PROCESSING)


@pytest.fixture(autouse=True)
def _clear_probe_starts() -> None:
    _PROBE_STARTED.clear()


async def test_the_in_flight_count_returns_to_zero_after_a_stopped_and_a_raised_call(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """With a cap of one, each call below is admitted only if the one before it
    released its slot, whichever way it ended."""
    app, in_flight = _probe_app(call_limit_s=LIMIT_S, max_in_flight=1)

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN), timeout=_CLIENT_TIMEOUT_S) as client,
    ):
        stopped = await client.call_tool("hold", {}, raise_on_error=False)
        after_stopped = in_flight.count
        raised = await client.call_tool("explode", {}, raise_on_error=False)
        after_raised = in_flight.count
        admitted = await client.call_tool("quick", {}, raise_on_error=False)

    assert _envelope(stopped) == _stopped_envelope("hold")
    assert after_stopped == 0
    assert _envelope(raised)["code"] == "internal_error"
    assert after_raised == 0
    assert admitted.is_error is False
    assert in_flight.count == 0


async def test_a_client_that_disconnects_mid_call_frees_its_in_flight_slot(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """The limit is the default 45 s, so only the disconnect itself can free the slot
    within the 5 s this test waits."""
    app, in_flight = _probe_app(max_in_flight=1)

    async with running_lifespan(app):
        async with Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client:
            call = asyncio.create_task(client.call_tool("hold", {}))
            await _until(lambda: _PROBE_STARTED == ["hold"])
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
        await _until(lambda: in_flight.count == 0)
        async with Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client:
            admitted = await client.call_tool("quick", {}, raise_on_error=False)

    assert admitted.is_error is False


async def test_a_resource_read_over_the_in_flight_cap_fails_at_once(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    app, _ = _probe_app(call_limit_s=LIMIT_S * 4, max_in_flight=1)

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN), timeout=_CLIENT_TIMEOUT_S) as client,
    ):
        held = asyncio.create_task(client.call_tool("hold", {}, raise_on_error=False))
        await _until(lambda: _PROBE_STARTED == ["hold"])
        started = time.monotonic()
        with pytest.raises(MCPError) as refused:
            await client.read_resource(_ARTIFACT_URI)
        refused_after = time.monotonic() - started
        await held

    assert str(refused.value) == (
        "rate_limited: This server is already running as many calls as it runs at once (1). "
        "Read the resource again after 5s."
    )
    assert refused_after < LIMIT_S


async def test_a_timeout_error_a_tool_raises_itself_is_an_internal_error(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """Only the limit's own expiry answers the limit's refusal."""
    app, _ = _probe_app()

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client,
    ):
        result = await client.call_tool("times_out", {}, raise_on_error=False)

    assert _envelope(result)["code"] == "internal_error"
    assert _envelope(result)["fix"]["tool"] == "times_out"


def _logged_trace_id(caplog: pytest.LogCaptureFixture) -> str:
    """The trace id on the one ERROR record `harness.combined_mcp` logged."""
    [record] = [
        r for r in caplog.records if r.name == "harness.combined_mcp" and r.levelno >= logging.ERROR
    ]
    match = re.search(r"trace_id=([0-9a-f]{32})", record.getMessage())
    assert match is not None
    return match[1]


async def test_an_internal_errors_logged_trace_id_is_the_calls_recorded_trace(
    exported_spans: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """With a tracer provider set, the logged exception names the trace of
    fastmcp's one SERVER span for the call, and the combined server adds no
    second one."""
    app, _ = _probe_app()

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client,
    ):
        with caplog.at_level(logging.ERROR, logger="harness.combined_mcp"):
            result = await client.call_tool("explode", {}, raise_on_error=False)

    assert "trace_id" not in _envelope(result)["fix"]
    trace_id = _logged_trace_id(caplog)
    [server_span] = [
        span
        for span in exported_spans.get_finished_spans()
        if span.kind is SpanKind.SERVER
        and span.attributes is not None
        and span.attributes.get("fastmcp.server.name") == combined_mcp.COMBINED_MCP_NAME
        and span.attributes.get("mcp.method.name") == "tools/call"
    ]
    assert server_span.context is not None
    assert trace_id == format_trace_id(server_span.context.trace_id)


@pytest.fixture
def no_tracer_provider() -> Iterator[None]:
    """No global tracer provider, as in a process with telemetry off."""
    saved_provider = otel_trace._TRACER_PROVIDER
    saved_once = otel_trace._TRACER_PROVIDER_SET_ONCE
    otel_trace._TRACER_PROVIDER = None
    otel_trace._TRACER_PROVIDER_SET_ONCE = Once()
    try:
        yield
    finally:
        otel_trace._TRACER_PROVIDER = saved_provider
        otel_trace._TRACER_PROVIDER_SET_ONCE = saved_once


async def test_without_a_tracer_provider_the_logged_exception_and_the_request_line_share_one_trace_id(
    no_tracer_provider: None,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    app, _ = _probe_app()

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client,
    ):
        with caplog.at_level(logging.INFO, logger="harness.combined_mcp"):
            result = await client.call_tool("explode", {}, raise_on_error=False)

    assert "trace_id" not in _envelope(result)["fix"]
    trace_id = _logged_trace_id(caplog)
    assert re.fullmatch(r"[0-9a-f]{32}", trace_id)
    [request_line] = [
        r.getMessage()
        for r in caplog.records
        if r.name == "harness.combined_mcp"
        and r.levelno == logging.INFO
        and r.getMessage().startswith("combined mcp call")
    ]
    assert "tool=explode outcome=internal_error " in request_line
    assert f" trace_id={trace_id} " in request_line


@pytest.fixture
def langfuse_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """The Langfuse backend, with a stub client whose observations record their
    updates: one `(name, updates)` entry per observation opened, in order."""
    opened: list[tuple[str, list[dict[str, Any]]]] = []

    def start_as_current_observation(*, name: str, as_type: str) -> Any:
        updates: list[dict[str, Any]] = []
        opened.append((name, updates))
        return nullcontext(SimpleNamespace(update=lambda **fields: updates.append(fields)))

    client = SimpleNamespace(start_as_current_observation=start_as_current_observation)
    monkeypatch.setattr(langfuse, "get_client", lambda: client)
    monkeypatch.setattr(telemetry, "_backend", "langfuse")
    return opened


async def test_each_calls_observation_records_its_outcome_under_langfuse(
    langfuse_observations: list[tuple[str, list[dict[str, Any]]]],
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    app, _ = _probe_app()

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client,
    ):
        for tool in (
            "quick",
            "no_such_tool",
            "still_processing",
            "refuses_upstream",
            "refuses_release_mismatch",
            "explode",
        ):
            await client.call_tool(tool, {}, raise_on_error=False)
        with pytest.raises(MCPError):
            await client.read_resource("ui://no-such-view")

    assert langfuse_observations == [
        ("combined mcp tools/call quick", []),
        (
            "combined mcp tools/call no_such_tool",
            [{"level": "WARNING", "status_message": "tool_not_found"}],
        ),
        (
            "combined mcp tools/call still_processing",
            [{"level": "DEFAULT", "status_message": "operation_still_processing"}],
        ),
        (
            "combined mcp tools/call refuses_upstream",
            [{"level": "ERROR", "status_message": "upstream_error: bad_shape"}],
        ),
        (
            "combined mcp tools/call refuses_release_mismatch",
            [{"level": "ERROR", "status_message": "release_mismatch"}],
        ),
        (
            "combined mcp tools/call explode",
            [{"level": "ERROR", "status_message": "internal_error"}],
        ),
        (
            "combined mcp resources/read",
            [{"level": "ERROR", "status_message": "ResourceError"}],
        ),
    ]


async def test_a_refusal_the_server_caused_marks_the_calls_server_span_as_an_error(
    exported_spans: InMemorySpanExporter,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """Under plain OTel the call's span is fastmcp's SERVER span. A refusal the
    caller caused leaves its status unset."""
    app, _ = _probe_app()

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client,
    ):
        for tool in ("refuses_upstream", "refuses_release_mismatch", "refuses_caller"):
            await client.call_tool(tool, {}, raise_on_error=False)

    statuses = {
        span.attributes.get("gen_ai.tool.name"): (span.status.status_code, span.status.description)
        for span in exported_spans.get_finished_spans()
        if span.kind is SpanKind.SERVER
        and span.attributes is not None
        and span.attributes.get("fastmcp.server.name") == combined_mcp.COMBINED_MCP_NAME
        and span.attributes.get("mcp.method.name") == "tools/call"
    }
    assert statuses == {
        "refuses_upstream": (StatusCode.ERROR, "upstream_error: bad_shape"),
        "refuses_release_mismatch": (StatusCode.ERROR, "release_mismatch"),
        "refuses_caller": (StatusCode.UNSET, None),
    }


@pytest.mark.parametrize("apps_host", [True, False], ids=["apps-host", "plain-host"])
async def test_a_presentation_refusal_records_its_code_with_or_without_a_view(
    apps_host: bool,
    langfuse_observations: list[tuple[str, list[dict[str, Any]]]],
    logging_configured: None,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """presentation-mcp names its code `code` in `structuredContent`, and an MCP
    Apps host gets a notice view there instead. The span and the log line name
    the code either way: the platform's `not_found` is the caller's to correct,
    and `transient_unavailable`, a platform the assembler could not reach, is
    the server's failure."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    transport = mounted_mcp_transport(app, COMBINED, token=TOKEN)

    async with (
        running_lifespan(app),
        Client(
            transport, mode="2026-07-28", extensions=_APPS_HOST if apps_host else None
        ) as client,
    ):
        with caplog.at_level(logging.INFO, logger="harness.combined_mcp"):
            revised = await client.call_tool(
                "write_component",
                {"intent": {"title": "Aid"}, "component_id": "cmp_9", "write_token": "cmw_1"},
                raise_on_error=False,
            )
            described = await client.call_tool(
                "describe_component", {"component_id": "cmp_9"}, raise_on_error=False
            )

    for result in (revised, described):
        assert result.is_error is True
        assert ("code" in (result.structured_content or {})) is not apps_host
    assert langfuse_observations == [
        (
            "combined mcp tools/call write_component",
            [{"level": "WARNING", "status_message": "not_found"}],
        ),
        (
            "combined mcp tools/call describe_component",
            [{"level": "ERROR", "status_message": "transient_unavailable"}],
        ),
    ]
    outcomes = [
        match.group(1)
        for record in caplog.records
        if record.name == "harness.combined_mcp"
        and (match := re.match(r"combined mcp call tool=\S+ outcome=(\S+) ", record.getMessage()))
    ]
    assert outcomes == ["not_found", "transient_unavailable"]


@pytest.mark.parametrize(
    ("code", "level"),
    [
        ("upstream_error", "ERROR"),
        ("service_unavailable", "ERROR"),
        ("internal_error", "ERROR"),
        ("frame_integrity_failed", "ERROR"),
        ("transient_unavailable", "ERROR"),
        ("timeout", "ERROR"),
        ("release_mismatch", "ERROR"),
        ("capability_unavailable", "ERROR"),
        ("upstream_version_changed", "WARNING"),
        (None, "ERROR"),
        ("operation_still_processing", "DEFAULT"),
        ("rate_limited", "WARNING"),
        ("request_invalid", "WARNING"),
        ("definition_not_held", "WARNING"),
        ("spec_not_exportable", "WARNING"),
        ("binding_invalid", "WARNING"),
        ("write_refused", "WARNING"),
    ],
)
def test_a_refusals_code_sets_its_level(code: str | None, level: str) -> None:
    assert public_parent._refusal_level(code) == level


@REVISIONS
@pytest.mark.parametrize(
    ("path", "surface", "outcomes"),
    [
        (COMBINED, "", ("ok", "rendering_not_recorded")),
        # `/mcp/v2/` lists no `aggregate`, so both calls refuse, and each line ends
        # with the parent's surface.
        (f"{MCP_V2_MOUNT_PATH}/", " surface=v2", ("tool_not_found", "tool_not_found")),
    ],
    ids=["mcp", "v2"],
)
async def test_each_call_through_the_combined_server_is_logged(
    mode: str,
    revision: str,
    path: str,
    surface: str,
    outcomes: tuple[str, str],
    logging_configured: None,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    pg_database_url: str,
) -> None:
    """Each line of `/mcp/` keeps the shape dfo-analytics' `stg_mcp_calls.sql` parses,
    and a `/mcp/v2/` line adds its surface as the last field."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    transport = StreamableHttpTransport(
        url=f"http://testserver{path}",
        auth=TOKEN,
        headers={"x-dfo-caller": "ip:test", "user-agent": "claude-user/1.0 (+https://claude.ai)"},
        httpx_client_factory=cast(
            McpHttpClientFactory,
            lambda **kwargs: httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url="http://testserver", **kwargs
            ),
        ),
    )

    async with running_lifespan(app):
        handles = await seed_fixture_store(get_frame_store())
        with caplog.at_level(logging.INFO, logger="harness.combined_mcp"):
            async with Client(transport, mode=mode) as client:
                await client.call_tool(
                    "aggregate",
                    {"frame_ref": handles.plain_single_unit, "aggregation": "sum"},
                    raise_on_error=False,
                )
                await client.call_tool(
                    "aggregate",
                    {"frame_ref": UNHELD_FRAME, "aggregation": "sum"},
                    raise_on_error=False,
                )

    records = [record for record in caplog.records if record.name == "harness.combined_mcp"]
    messages = [record.getMessage() for record in records]
    # fastmcp's own client names itself `mcp` and declares no MCP Apps extension.
    # A 2025-11-25 client says so on initialize alone.
    host = 'client="mcp" client_version="0.1.0" views=undeclared view_mime_types=None'
    # Every request carries the user agent, so a 2025-11-25 client's calls, which
    # log no client, still name it by its whole User-Agent.
    user_agent = 'user_agent="claude-user/1.0 (+https://claude.ai)"'
    initialize = [
        f"combined mcp initialize outcome=ok revision={revision} caller=ip:test {host} "
        f"{user_agent}{surface}"
    ]
    unseen = "client=None client_version=None views=unknown view_mime_types=None"
    call_host = unseen if revision == "2025-11-25" else host
    assert [re.sub(r"trace_id=[0-9a-f]{32}", "trace_id=<id>", message) for message in messages] == [
        *(initialize if revision == "2025-11-25" else []),
        *(
            f"combined mcp call tool=aggregate outcome={outcome} revision={revision} "
            f"caller=ip:test trace_id=<id> {call_host} {user_agent}{surface}"
            for outcome in outcomes
        ),
    ]
    trace_ids = [re.findall(r"trace_id=([0-9a-f]{32})", message) for message in messages]
    assert trace_ids[-2] != trace_ids[-1]
    assert getattr(records[-1], JSON_FIELDS).get("surface") == (
        surface.removeprefix(" surface=") or None
    )


_HEADER_WRITE_TOKEN = "cmw_header" + "7" * 24
_ARGUMENT_WRITE_TOKEN = "cmw_argument" + "8" * 24


@REVISIONS
@pytest.mark.parametrize("apps_host", [True, False], ids=["apps-host", "plain-host"])
async def test_the_request_log_names_the_host_and_what_it_declared_about_views(
    mode: str,
    revision: str,
    apps_host: bool,
    logging_configured: None,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    pg_database_url: str,
) -> None:
    """Each line carries the client's name and version and its MCP Apps
    declaration where the revision delivers them, a resource read's URI with an
    artifact URI cut to its scheme and host, and no header, argument or token.

    A 2025-11-25 client declares itself on initialize alone, so its calls to
    this stateless server log `views=unknown`, the reading presentation-mcp
    answers them by. A client name is capped and written as a JSON string.
    """
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    name = 'host" views=declared\n' + "n" * 300
    transport = StreamableHttpTransport(
        url=f"http://testserver{COMBINED}",
        auth=TOKEN,
        headers={
            "x-dfo-caller": "ip:test",
            WRITE_TOKEN_HEADER: _HEADER_WRITE_TOKEN,
            "user-agent": "Host/2.5",
        },
        httpx_client_factory=cast(
            McpHttpClientFactory,
            lambda **kwargs: httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url="http://testserver", **kwargs
            ),
        ),
    )
    artifact = f"dfo://artifact/spec_{'1' * 32}/cv_{'2' * 32}/sha256_{'3' * 64}"

    async with running_lifespan(app):
        with caplog.at_level(logging.INFO):
            async with Client(
                transport,
                mode=mode,
                client_info=mt.Implementation(name=name, version="2.5.0"),
                extensions=_APPS_HOST if apps_host else None,
            ) as client:
                await client.call_tool(
                    "write_component",
                    {
                        "intent": {"title": "Aid"},
                        "component_id": "cmp_9",
                        "write_token": _ARGUMENT_WRITE_TOKEN,
                    },
                    raise_on_error=False,
                )
                await client.read_resource(presentation_server._RENDERER_URI)
                with pytest.raises(MCPError):
                    await client.read_resource(artifact)

    messages = [r.getMessage() for r in caplog.records if r.name == "harness.combined_mcp"]
    views = "declared" if apps_host else "undeclared"
    mime_types = json.dumps([UI_MIME_TYPE]) if apps_host else "None"
    declared = f'client={json.dumps(name[:128])} client_version="2.5.0" views={views} ' + (
        f"view_mime_types={mime_types}"
    )
    unseen = "client=None client_version=None views=unknown view_mime_types=None"
    initialize = [
        f"combined mcp initialize outcome=ok revision={revision} caller=ip:test "
        f'{declared} user_agent="Host/2.5"'
    ]
    call_host = unseen if revision == "2025-11-25" else declared
    user_agent = 'user_agent="Host/2.5"'
    assert [re.sub(r" trace_id=[0-9a-f]{32}", "", message) for message in messages] == [
        *(initialize if revision == "2025-11-25" else []),
        f"combined mcp call tool=write_component outcome=not_found revision={revision} "
        f"caller=ip:test {call_host} {user_agent}",
        f"combined mcp call resource outcome=ok revision={revision} caller=ip:test {call_host} "
        f"uri={json.dumps(presentation_server._RENDERER_URI)} {user_agent}",
        f"combined mcp call resource outcome=ArtifactRefusalError revision={revision} caller=ip:test "
        f'{call_host} uri="dfo://artifact" {user_agent}',
    ]
    # Each call record also carries the message's keys as structured fields, text
    # decoded and absent values `None`.
    call_fields = [
        getattr(r, JSON_FIELDS)
        for r in caplog.records
        if r.name == "harness.combined_mcp" and r.getMessage().startswith("combined mcp call")
    ]
    seen = revision != "2025-11-25"
    host = {
        "client": name[:128] if seen else None,
        "client_version": "2.5.0" if seen else None,
        "views": ("declared" if apps_host else "undeclared") if seen else "unknown",
        "view_mime_types": [UI_MIME_TYPE] if seen and apps_host else None,
    }
    common = {"revision": revision, "caller": "ip:test", "user_agent": "Host/2.5", **host}
    assert [{k: v for k, v in fields.items() if k != "trace_id"} for fields in call_fields] == [
        {"tool": "write_component", "outcome": "not_found", **common},
        {"outcome": "ok", "uri": presentation_server._RENDERER_URI, **common},
        {"outcome": "ArtifactRefusalError", "uri": "dfo://artifact", **common},
    ]
    assert all(re.fullmatch(r"[0-9a-f]{32}", fields["trace_id"]) for fields in call_fields)
    # dfo-analytics' `dbt/models/staging/stg_mcp_calls.sql` (`mcp_line`) reads these lines
    # into mcp_daily, and `stg_mcp_call_lines.sql` reads their fields one by one. A line
    # `mcp_line` does not match counts as `unparsed`. The pattern is copied from
    # stg_mcp_calls.sql, with BigQuery's `r'...'` quoting removed.
    mcp_line = re.compile(
        r'(?s)^combined mcp (?:call (tool=(?:[A-Za-z0-9_.-]+|"(?:[^"\\]|\\.)*")|resource|resource_list) outcome=(.*?) revision=\S* caller=(.*?) trace_id=\S*|(initialize) outcome=(.*?) revision=\S* caller=(.*?)) client=(None|"(?:[^"\\]|\\.)*") client_version=.*$'
    )
    assert messages
    assert all(mcp_line.match(message) for message in messages)
    logged = "\n".join(
        f"{record.getMessage()} {record.args!r} {record.exc_text or ''}"
        for record in caplog.records
    )
    for secret in (TOKEN, _HEADER_WRITE_TOKEN, _ARGUMENT_WRITE_TOKEN):
        assert secret not in logged
    assert all(artifact.split("/", 3)[3] not in message for message in messages)


@REVISIONS
async def test_a_client_supplied_tool_name_cannot_forge_a_log_field(
    mode: str,
    revision: str,
    logging_configured: None,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """A plain tool name is logged bare, and any other name, which the server
    may not know, as a capped JSON string."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    odd = 'x "y=z\nw'

    async with running_lifespan(app):
        with caplog.at_level(logging.INFO, logger="harness.combined_mcp"):
            async with Client(
                mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode
            ) as client:
                await client.call_tool(odd, {}, raise_on_error=False)
                await client.call_tool("summarise", {}, raise_on_error=False)
                await client.call_tool("n" * 300, {}, raise_on_error=False)

    records = [
        r
        for r in caplog.records
        if r.name == "harness.combined_mcp" and r.getMessage().startswith("combined mcp call")
    ]
    lines = [r.getMessage() for r in records]
    assert [line.split(" outcome=")[0] for line in lines] == [
        f"combined mcp call tool={json.dumps(odd)}",
        "combined mcp call tool=summarise",
        f"combined mcp call tool={json.dumps('n' * 128)}",
    ]
    assert all(line.count(" outcome=") == 1 and "\n" not in line for line in lines)
    # The `tool` field is the message's value decoded: quotes and newlines intact,
    # a long name cut to 128 characters.
    shown = [line.split(" outcome=")[0].removeprefix("combined mcp call tool=") for line in lines]
    decoded = [json.loads(v) if v.startswith('"') else v for v in shown]
    assert decoded == [odd, "summarise", "n" * 128]
    assert [getattr(r, JSON_FIELDS)["tool"] for r in records] == decoded


@pytest.mark.parametrize(
    ("uri", "logged"),
    [
        ("dfo://[x/y", '"dfo://[x"'),
        ("dfo://user:pw@artifact/a/b", '"dfo://artifact"'),
        ("artifact/spec_1", '""'),
    ],
)
async def test_a_malformed_resource_uri_is_logged_and_the_read_fails_as_usual(
    uri: str,
    logged: str,
    logging_configured: None,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    pg_database_url: str,
) -> None:
    """The line names the URI's scheme and host without any userinfo, and the
    read fails with the error it would have without the log. The request is
    raw, since the MCP client refuses a malformed URI before sending it."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    request = {"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": uri}}

    async with (
        running_lifespan(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as http,
    ):
        with caplog.at_level(logging.INFO, logger="harness.combined_mcp"):
            response = await http.post(
                COMBINED,
                json=request,
                headers={
                    "Authorization": f"Bearer {TOKEN}",
                    "Accept": "application/json, text/event-stream",
                },
            )

    assert "error" in response.text
    [line] = [
        r.getMessage()
        for r in caplog.records
        if r.name == "harness.combined_mcp" and r.getMessage().startswith("combined mcp call")
    ]
    assert line.startswith("combined mcp call resource outcome=ResourceError ")
    assert line.rsplit(" user_agent=", 1)[0].endswith(f" uri={logged}")
    assert "pw" not in line


# A servable artifact, and one whose snapshot apis refuses.
_SERVED_PATH = f"spec_{'6' * 32}/cv_served/sha256:{'6' * 64}"
_REFUSED_PATH = f"spec_{'6' * 32}/cv_refused/sha256:{'7' * 64}"


def _snapshot(request: httpx2.Request) -> httpx2.Response:
    """apis' snapshot route: `cv_served` lists the served artifact
    under its stable link, and any other content version is not found."""
    subject_id, content_version, digest = _SERVED_PATH.split("/")
    if not request.url.path.endswith(f"/{content_version}"):
        return httpx2.Response(
            404,
            json={"code": "snapshot_not_found", "title": "refused", "retryable": False},
            headers={"content-type": "application/problem+json"},
        )
    return httpx2.Response(
        200,
        json={
            "schema_version": 1,
            "definition": {"schema_version": 1, "spec_id": subject_id, "identity": {}},
            "content_version": content_version,
            "coverage": {"rows": 1, "dimensions": []},
            "citation": {"text": "OECD", "sources": [{"ref": "OECD", "label": "OECD"}]},
            "trace": {},
            "warnings": [],
            "artifacts": [
                {
                    "artifact_digest": digest,
                    "rendering": {"bundle": False, "format": "parquet", "layout": "frame"},
                    "bytes": 100,
                    "media_type": "application/octet-stream",
                    "created_at": "2026-08-11T00:00:00+00:00",
                    "tier": "working",
                    "url": f"/api/datasets/{subject_id}/{content_version}/files/{digest}",
                }
            ],
        },
    )


class _Records(logging.Handler):
    """Keeps every record a logger emits, whatever its propagation."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def every_record() -> Iterator[list[logging.LogRecord]]:
    """Every record from fastmcp's logger, which does not propagate, and from the
    root logger, at every level."""
    handler = _Records()
    loggers = [logging.getLogger("fastmcp"), logging.getLogger()]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
    try:
        yield handler.records
    finally:
        for logger, level in zip(loggers, levels, strict=True):
            logger.removeHandler(handler)
            logger.setLevel(level)


async def _read_artifacts(app: Any, *, mode: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Read the served artifact, the refused one, and one whose read raises,
    through the combined server, and return the text of each failure."""
    transport = StreamableHttpTransport(
        url=f"http://testserver{COMBINED}",
        auth=TOKEN,
        httpx_client_factory=cast(
            McpHttpClientFactory,
            lambda **kwargs: httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url="http://testserver", **kwargs
            ),
        ),
    )

    def unreachable() -> UpstreamClient:
        raise RuntimeError(_SECRET_FAILURE)

    failures: list[str] = []
    async with Client(transport, mode=mode) as client:
        await client.read_resource(f"dfo://artifact/{_SERVED_PATH}")
        with pytest.raises(MCPError) as refused:
            await client.read_resource(f"dfo://artifact/{_REFUSED_PATH}")
        failures.append(str(refused.value))
        monkeypatch.setattr(artifact_resource, "get_client", unreachable)
        with pytest.raises(MCPError) as raised:
            await client.read_resource(f"dfo://artifact/{_SERVED_PATH}")
        failures.append(str(raised.value))
    return failures


@pytest.fixture
def snapshot_upstream() -> Iterator[None]:
    """data-mcp's upstream client, answering the snapshot route through `_snapshot`."""
    client_holder.set_client(
        UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(_snapshot))
    )
    try:
        yield
    finally:
        client_holder.set_client(None)


def _holds_an_artifact_path(text: str) -> bool:
    return any(
        part in text
        for path in (_SERVED_PATH, _REFUSED_PATH)
        for part in (path, path.rsplit("/", 1)[1], path.rsplit(":", 1)[1])
    )


@REVISIONS
async def test_an_artifact_uri_reaches_no_log_record_or_failure_text(
    mode: str,
    revision: str,
    logging_configured: None,
    every_record: list[logging.LogRecord],
    snapshot_upstream: None,
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    pg_database_url: str,
) -> None:
    """A `dfo://artifact` URI is a bearer credential. fastmcp logs a failed
    read's whole URI with its traceback, from its own logger, in both the
    mounted data-mcp server and the combined server. Both lines stay at DEBUG,
    data-mcp logs each failure without the URI, and no record at INFO or above,
    nor any failure text, holds an artifact's path."""
    del revision
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        failures = await _read_artifacts(app, mode=mode, monkeypatch=monkeypatch)

    assert failures[0].startswith("snapshot_not_found: ")
    assert failures[1].startswith("internal_error: Reading this resource failed")
    fastmcp_lines = [r for r in every_record if r.getMessage().startswith("Error reading resource")]
    assert len(fastmcp_lines) == 4
    assert {r.levelno for r in fastmcp_lines} == {logging.DEBUG}
    assert all(_holds_an_artifact_path(r.getMessage()) for r in fastmcp_lines)
    [refused, raised] = [r for r in every_record if r.name == "data_mcp.artifact_resource"]
    assert refused.levelno == logging.WARNING
    assert refused.getMessage().startswith("artifact read refused code=snapshot_not_found ")
    assert raised.levelno == logging.ERROR
    assert raised.exc_info is not None
    assert _SECRET_FAILURE in str(raised.exc_info[1])
    formatter = logging.Formatter()
    for record in every_record:
        if record.levelno < logging.INFO:
            continue
        logged = record.getMessage()
        if record.exc_info:
            logged += formatter.formatException(record.exc_info)
        assert not _holds_an_artifact_path(logged), record.name
    assert not any(_holds_an_artifact_path(failure) for failure in failures)


async def test_an_artifact_uri_reaches_no_exported_span(
    exported_spans: InMemorySpanExporter,
    snapshot_upstream: None,
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    pg_database_url: str,
) -> None:
    """fastmcp names a read's whole URI on its spans; `UriRedactingExporter`,
    which the OTLP backend exports through, cuts each to `dfo://artifact`."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        await _read_artifacts(app, mode="2026-07-28", monkeypatch=monkeypatch)

    recorded = exported_spans.get_finished_spans()
    assert any(_holds_an_artifact_path(span.to_json()) for span in recorded)
    exported = InMemorySpanExporter()
    UriRedactingExporter(exported).export(recorded)
    spans = exported.get_finished_spans()
    assert len(spans) == len(recorded)
    assert not any(_holds_an_artifact_path(span.to_json()) for span in spans)
    uris = {
        span.attributes["mcp.resource.uri"]
        for span in spans
        if span.attributes and "mcp.resource.uri" in span.attributes
    }
    assert uris == {"dfo://artifact"}


def _timing_bodies(app: ASGIApp, sent: list[tuple[float, bytes]]) -> ASGIApp:
    """`app`, recording when each response body chunk is sent and what it holds."""

    async def timed(scope: Scope, receive: Receive, send: Send) -> None:
        async def recording(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.body":
                sent.append((time.monotonic(), message.get("body", b"")))
            await send(message)

        await app(scope, receive, recording)

    return timed


# The ping test's clock runs at this fraction of real time, so a 21 s call
# takes 5.25 s. The 5 s between the 15 s ping interval and the 20 s deadline
# scales to 1.25 s, which absorbs scheduler delay under parallel workers.
_PING_TIME_SCALE = 0.25


@REVISIONS
async def test_a_slow_call_is_kept_alive_with_pings_under_20s_apart(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proxy on the way cuts a response after 100 s without a byte. Both
    revisions send an SSE ping comment every 15 s while a call runs.

    The deadline, the call and both revisions' ping intervals run at
    `_PING_TIME_SCALE`: the 2025-11-25 revision's, which each sse-starlette
    `EventSourceResponse` sets, and the 2026-07-28 revision's, which the SDK's
    modern transport reads from its module. Each interval is recorded before it
    is scaled and must sit under the unscaled 20 s. A ping that came from an
    unscaled interval would arrive long after the scaled call ends."""
    chosen = [streamable_http_modern._SSE_PING_INTERVAL]
    monkeypatch.setattr(
        streamable_http_modern,
        "_SSE_PING_INTERVAL",
        streamable_http_modern._SSE_PING_INTERVAL * _PING_TIME_SCALE,
    )
    init = EventSourceResponse.__init__

    def scaled_init(self: EventSourceResponse, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        chosen.append(self.ping_interval)
        self.ping_interval = self.ping_interval * _PING_TIME_SCALE

    monkeypatch.setattr(EventSourceResponse, "__init__", scaled_init)
    deadline = 20 * _PING_TIME_SCALE
    probe = FastMCP(name="probe")

    @probe.tool
    async def slow() -> str:
        await asyncio.sleep(21 * _PING_TIME_SCALE)
        return "done"

    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    combined.mount(probe)
    mcp_auth.apply_gate(combined, token=TOKEN, disabled=False)
    app = public_http_app(combined)
    sent: list[tuple[float, bytes]] = []

    async with running_lifespan(app):
        transport = mounted_mcp_transport(_timing_bodies(app, sent), "/", token=TOKEN)
        async with Client(transport, mode=mode, timeout=60) as client:
            assert client.protocol_version == revision
            sent.clear()
            started = time.monotonic()
            result = await client.call_tool("slow", {})
            ended = time.monotonic()

    pings = [at for at, body in sent if body.startswith(b": ping")]
    marks = [started, *pings, ended]
    assert result.content[0].text == "done"  # shaped: the text alone
    assert max(chosen) < 20
    assert ended - started > deadline
    assert pings
    assert max(later - earlier for earlier, later in pairwise(marks)) < deadline


async def test_the_combined_server_refuses_an_unauthenticated_request(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        statuses: list[int] = []
        transport = mounted_mcp_transport(app, COMBINED, statuses=statuses)
        with pytest.raises(MCPError):
            async with Client(transport) as client:
                await client.list_tools()

    assert set(statuses) == {401}


async def test_healthz_reports_each_mounted_server(
    running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        response = await client.get("/mcp/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "servers": {
            "data-mcp": {"status": "ok"},
            "analysis-mcp": {"status": "ok"},
            "presentation-mcp": {"status": "ok"},
        },
    }


async def test_healthz_is_degraded_when_a_child_reports_degraded_with_200(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """presentation-mcp answers its own `/healthz` 200 with a degraded body
    when it cannot reach the platform; the combined check reads the body."""
    degraded = {"status": "degraded", "reason": "could not reach the platform: boom"}
    monkeypatch.setattr(presentation_server, "_health", degraded)
    app = public_http_app(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN)))

    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        response = await client.get("/healthz")

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "servers": {
            "data-mcp": {"status": "ok"},
            "analysis-mcp": {"status": "ok"},
            "presentation-mcp": degraded,
        },
    }


def test_no_child_custom_route_reaches_the_combined_app() -> None:
    """Every child registers `/healthz`, and presentation-mcp its theme
    stylesheet. FastMCP would copy each onto the parent's app, outside the
    auth gate; the parent serves only its MCP endpoint and its own `/healthz`."""
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    app = public_http_app(combined)

    assert [getattr(route, "path", None) for route in app.routes] == ["/", "/healthz"]


class _Alternating(httpx2.AsyncBaseTransport):
    """Sends each request to whichever app `target` names at that moment,
    recording every request's headers."""

    def __init__(self, apps: dict[str, Any]) -> None:
        self._transports = {name: httpx2.ASGITransport(app=app) for name, app in apps.items()}
        self.target = next(iter(apps))
        self.served: list[tuple[str, httpx2.Headers]] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.served.append((self.target, request.headers))
        return await self._transports[self.target].handle_async_request(request)


async def test_a_2025_client_is_served_by_any_instance_without_a_session(
    running_lifespan: Callable[..., Any],
    runner: Any,
    pg_database_url: str,
) -> None:
    """Two app instances share the process's frame store, as Cloud Run
    instances share one bucket. A 2025-11-25 client initializes against
    one and chains a call to the other, and neither issues a session. The
    chained public call over a derived input lets its rolling years follow the
    call's tree."""
    first = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    second = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    alternating = _Alternating({"first": first, "second": second})
    response_headers: list[httpx2.Headers] = []

    async def record(response: httpx2.Response) -> None:
        response_headers.append(response.headers)

    def factory(**kwargs: Any) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(
            transport=alternating,
            base_url="http://testserver",
            event_hooks={"response": [record]},
            **kwargs,
        )

    transport = StreamableHttpTransport(
        url=f"http://testserver{COMBINED}",
        auth=TOKEN,
        httpx_client_factory=cast(McpHttpClientFactory, factory),
    )

    async with running_lifespan(first), running_lifespan(second):
        handles = await seed_fixture_store(get_frame_store())
        async with Client(transport, mode="legacy") as client:
            assert client.protocol_version == "2025-11-25"
            aggregated = await client.call_tool(
                "aggregate",
                {
                    "frame_ref": handles.plain_single_unit,
                    "aggregation": "sum",
                    "group_by": ["reporter"],
                },
            )
            alternating.target = "second"
            # The combined server returns only the digest, which names the frame.
            named = re.search(r"spec_id=(\w+), content_version=(\w+)", aggregated.content[0].text)
            assert named is not None
            frame_ref = {"spec_id": named[1], "content_version": named[2]}
            chained = await client.call_tool(
                "aggregate", {"frame_ref": frame_ref, "aggregation": "sum"}
            )

    assert chained.is_error is False
    assert runner.requests[-1]["rolling"] == "tree"
    assert {name for name, _ in alternating.served} == {"first", "second"}
    assert not any("mcp-session-id" in headers for _, headers in alternating.served)
    assert not any("mcp-session-id" in headers for headers in response_headers)


_ENTRY: ContextVar[str] = ContextVar("entry", default="direct")


class _MarkEntry(Middleware):
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        token = _ENTRY.set("combined")
        try:
            return await call_next(context)
        finally:
            _ENTRY.reset(token)


@REVISIONS
async def test_a_contextvar_set_in_parent_middleware_reaches_a_mounted_childs_tool(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """A parent `on_call_tool` is how a call through the combined server
    tells a child's tool which entry point it came in by. The child reached
    directly never runs the parent's middleware."""
    probe = FastMCP(name="probe")

    @probe.tool
    def entry() -> str:
        return _ENTRY.get()

    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    combined.mount(probe)
    combined.add_middleware(_MarkEntry())
    mcp_auth.apply_gate(combined, token=TOKEN, disabled=False)
    app = public_http_app(combined)

    async with running_lifespan(app):
        transport = mounted_mcp_transport(app, "/", token=TOKEN)
        async with Client(transport, mode=mode) as client:
            assert client.protocol_version == revision
            through_parent = await client.call_tool("entry", {})
    async with Client(probe) as client:
        direct = await client.call_tool("entry", {})

    assert through_parent.content[0].text == "combined"  # shaped: the text alone
    assert direct.data == "direct"


async def test_startup_refuses_a_combined_server_that_replaces_a_childs_store() -> None:
    """The check itself, against a lifespan that swaps the definition store."""

    @asynccontextmanager
    async def replacing(_app: object) -> AsyncIterator[None]:
        set_store(InMemoryDefinitionStore())
        yield

    set_store(InMemoryDefinitionStore())
    try:
        with pytest.raises(RuntimeError, match="replaced the definition store"):
            async with children_start_once(replacing)(object()):
                pass
    finally:
        set_store(None)


async def test_startup_refuses_a_parent_that_mounts_a_second_copy_of_a_child() -> None:
    """A second `FastMCP` built with data-mcp's lifespan keeps its own
    reference count, so the parent runs that lifespan again."""
    direct_app = data_server.mcp.http_app(transport="streamable-http")
    parent = FastMCP(name="parent")
    parent.mount(FastMCP(name="data-mcp", lifespan=data_server._lifespan))
    parent_app = public_http_app(parent)
    lifespan = combine_lifespans(direct_app.lifespan, children_start_once(parent_app.lifespan))

    with pytest.RaisesGroup(
        pytest.RaisesExc(RuntimeError, match="replaced the definition store"),
        flatten_subgroups=True,
    ):
        async with lifespan(Starlette()):
            pass


# Skills: the `skill://` resources data-mcp serves, and the Skills over MCP
# extension the parent registers.

_SKILL_MD = "---\nname: oda-concepts\ndescription: Core ODA concepts.\n---\n\n# ODA concepts\n"
_SKILL_MAX_AGE_S = 300


def _skill_entry(skill_id: str, *, attached: bool = True, excluded: bool = False) -> dict[str, Any]:
    """One Skills API list entry, whose manifest holds `SKILL.md` alone."""
    return {
        "id": skill_id,
        "frontmatter": {"name": skill_id, "description": "Core ODA concepts."},
        "attached": attached,
        "excluded": excluded,
        "resources": [
            {
                "path": "SKILL.md",
                "size": len(_SKILL_MD.encode()),
                "digest": "sha256:" + "a" * 64,
                "media_type": "text/markdown",
            }
        ],
    }


_SKILL_CATALOGUE = [
    _skill_entry("dfo-faq", attached=False),
    _skill_entry("oda-channels", excluded=True),
    _skill_entry("oda-concepts"),
]


def _skills_api(request: httpx2.Request) -> httpx2.Response:
    """A Skills API serving `_SKILL_CATALOGUE`, whose `oda-concepts` holds `SKILL.md` alone."""
    cache = {"cache-control": f"public, max-age={_SKILL_MAX_AGE_S}"}
    path = request.url.path
    if path == "/api/skills":
        return httpx2.Response(
            200, json={"skills": _SKILL_CATALOGUE, "warnings": []}, headers=cache
        )
    if path == "/api/skills/oda-concepts":
        return httpx2.Response(
            200, json={**_skill_entry("oda-concepts"), "content_text": _SKILL_MD}, headers=cache
        )
    if path == "/api/skills/oda-concepts/resources/SKILL.md":
        body = {
            "skill_id": "oda-concepts",
            **_skill_entry("oda-concepts")["resources"][0],
            "content_text": _SKILL_MD,
        }
        return httpx2.Response(200, json=body, headers=cache)
    if path == "/api/skills/healthz":
        return httpx2.Response(200, json={"status": "ok"})
    if path.startswith("/api/skills/oda-concepts/resources/"):
        return _skills_refusal(404, "skill_resource_not_found")
    return _skills_refusal(404, "skill_not_found")


def _skills_refusal(status: int, code: str) -> httpx2.Response:
    return httpx2.Response(
        status,
        json={"code": code, "title": "refused", "detail": "because", "retryable": status >= 500},
        headers={"content-type": "application/problem+json"},
    )


def _skills_unmounted(request: httpx2.Request) -> httpx2.Response:
    del request
    return _skills_refusal(404, "not_found")


def _skills_building(request: httpx2.Request) -> httpx2.Response:
    del request
    return _skills_refusal(503, "service_unavailable")


@contextmanager
def _skills_upstream(handler: Callable[[httpx2.Request], httpx2.Response]) -> Iterator[None]:
    """data-mcp's upstream client, answering through `handler`."""
    client_holder.set_client(
        UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(handler))
    )
    try:
        yield
    finally:
        client_holder.set_client(None)


class _AnyResult(BaseModel):
    """Any result, every field kept as sent."""

    model_config = ConfigDict(extra="allow")


async def _extension_request(client: Client, method: str, **params: Any) -> dict[str, Any]:
    """`method` sent as its SEP-2640 params model, without the result's `_meta`."""
    params_type = SkillsGetParams if method == "skills/get" else SkillsListParams
    result = await client.session.send_request(
        mt.Request(method=method, params=params_type.model_validate(params)),
        _AnyResult,
    )
    return {key: value for key, value in (result.model_extra or {}).items() if key != "_meta"}


@REVISIONS
async def test_the_combined_server_lists_the_skills_search_can_name(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with _skills_upstream(_skills_api):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
        ):
            assert client.protocol_version == revision
            listed = [str(r.uri) for r in await client.list_resources()]
            [skill_md] = await client.read_resource("skill://oda-concepts/SKILL.md")

    assert [uri for uri in listed if uri.startswith("skill://")] == [
        "skill://oda-concepts/SKILL.md",
        "skill://oda-concepts/_manifest",
    ]
    assert isinstance(skill_md, mt.TextResourceContents)
    assert (skill_md.text, skill_md.mime_type) == (_SKILL_MD, "text/markdown")


@REVISIONS
@pytest.mark.parametrize(
    ("handler", "uri", "message"),
    [
        (
            _skills_api,
            "skill://no-such-skill/SKILL.md",
            "skill_not_found: No skill has the id 'no-such-skill'.",
        ),
        (
            _skills_api,
            "skill://oda-concepts/references/missing.md",
            "skill_resource_not_found: Skill 'oda-concepts' has no file "
            "'references/missing.md'; get_skill lists its files.",
        ),
        (
            _skills_unmounted,
            "skill://oda-concepts/_manifest",
            "capability_unavailable: This deployment serves no skills.",
        ),
        (
            _skills_building,
            "skill://oda-concepts/SKILL.md",
            "service_unavailable: The skill catalogue is still loading; retry shortly.",
        ),
    ],
    ids=["unknown-skill", "unknown-file", "unmounted", "building"],
)
async def test_each_skills_api_refusal_reaches_an_outside_client_as_written(
    mode: str,
    revision: str,
    handler: Callable[[httpx2.Request], httpx2.Response],
    uri: str,
    message: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with _skills_upstream(handler):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
        ):
            assert client.protocol_version == revision
            with pytest.raises(MCPError) as refused:
                await client.read_resource(uri)

    assert str(refused.value) == message


async def test_a_2025_11_25_client_sees_resources_and_no_extensions(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode="legacy") as client,
    ):
        initialized = client.initialize_result

    assert initialized is not None
    assert initialized.protocol_version == "2025-11-25"
    assert initialized.capabilities.resources is not None
    assert initialized.capabilities.extensions is None


async def test_a_2026_07_28_clients_discovery_declares_the_skills_extension(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode="2026-07-28") as client,
    ):
        discovered = await client.session.send_discover("2026-07-28")

    capabilities = discovered["capabilities"]
    assert "resources" in capabilities
    assert capabilities["extensions"][SKILLS_EXTENSION_ID] == {}


async def test_skills_list_and_skills_get_answer_through_the_combined_server(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    entry = {
        "uri": "skill://oda-concepts/SKILL.md",
        "frontmatter": {"name": "oda-concepts", "description": "Core ODA concepts."},
        "resources": [
            {
                "uri": "skill://oda-concepts/SKILL.md",
                "digest": "sha256:" + "a" * 64,
                "size": len(_SKILL_MD.encode()),
            }
        ],
    }
    cache = {"ttlMs": _SKILL_MAX_AGE_S * 1000, "cacheScope": "public"}

    with _skills_upstream(_skills_api):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode="2026-07-28") as client,
        ):
            listed = await _extension_request(client, "skills/list")
            got = await _extension_request(
                client, "skills/get", uri="skill://oda-concepts/SKILL.md"
            )

    assert listed == {"resultType": "complete", "skills": [entry], **cache}
    assert got == {"resultType": "complete", "skill": entry, **cache}


@pytest.mark.parametrize(
    ("handler", "method", "uri", "code", "message"),
    [
        (
            _skills_api,
            "skills/get",
            "skill://oda-concepts/_manifest",
            INVALID_PARAMS,
            "request_invalid: 'skill://oda-concepts/_manifest' is not a skill URI; skills/get takes "
            "skill://{id}/SKILL.md, as skills/list names it.",
        ),
        (
            _skills_api,
            "skills/get",
            "skill://no-such-skill/SKILL.md",
            INVALID_PARAMS,
            "skill_not_found: No skill has the id 'no-such-skill'.",
        ),
        (
            _skills_unmounted,
            "skills/list",
            None,
            INTERNAL_ERROR,
            "capability_unavailable: This deployment serves no skills.",
        ),
        (
            _skills_building,
            "skills/get",
            "skill://oda-concepts/SKILL.md",
            INTERNAL_ERROR,
            "service_unavailable: The skill catalogue is still loading; retry shortly.",
        ),
    ],
    ids=["malformed-uri", "unknown-skill", "unmounted", "building"],
)
async def test_the_extension_fails_with_the_json_rpc_code_sep_2640_names(
    handler: Callable[[httpx2.Request], httpx2.Response],
    method: str,
    uri: str | None,
    code: int,
    message: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with _skills_upstream(handler):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode="2026-07-28") as client,
        ):
            with pytest.raises(MCPError) as refused:
                await _extension_request(client, method, **({"uri": uri} if uri else {}))

    assert (refused.value.code, refused.value.message) == (code, message)


async def test_an_extension_method_over_the_in_flight_cap_fails_at_once(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """The extension shares the in-flight cap tool calls and resource reads count against."""
    app, _ = _probe_app(max_in_flight=1)

    with _skills_upstream(_skills_api):
        async with (
            running_lifespan(app),
            Client(
                mounted_mcp_transport(app, "/", token=TOKEN),
                mode="2026-07-28",
                timeout=_CLIENT_TIMEOUT_S,
            ) as client,
        ):
            held = asyncio.create_task(client.call_tool("hold", {}, raise_on_error=False))
            await _until(lambda: _PROBE_STARTED == ["hold"])
            with pytest.raises(MCPError) as refused:
                await _extension_request(client, "skills/list")
            held.cancel()

    assert (refused.value.code, refused.value.message) == (
        INTERNAL_ERROR,
        "rate_limited: This server is already running as many calls as it runs at once (1). "
        "Repeat the request after 5s.",
    )


async def test_stalled_concurrent_resource_listings_take_slots_one_at_a_time_and_stop_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """`resources/list` reads the skill catalogue upstream, so it takes an in-flight
    slot and runs within the skills read limit. Of two concurrent listings whose
    upstream read stalls, with a cap of one, one is refused at once and the other
    is stopped at the limit, and only one upstream read starts."""
    started: list[str] = []

    async def stalled_list() -> Any:
        started.append("list")
        await asyncio.Event().wait()

    monkeypatch.setattr(skills_resources, "fetch_skill_list", stalled_list)
    monkeypatch.setattr(public_parent, "_SKILLS_READ_LIMIT_S", LIMIT_S)
    app, in_flight = _probe_app(max_in_flight=1)

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN), timeout=_CLIENT_TIMEOUT_S) as client,
    ):
        began = time.monotonic()
        outcomes = await asyncio.gather(
            client.list_resources(), client.list_resources(), return_exceptions=True
        )
        answered_after = time.monotonic() - began
        after = in_flight.count

    assert all(isinstance(outcome, MCPError) for outcome in outcomes)
    assert sorted(str(outcome) for outcome in outcomes) == [
        "rate_limited: This server is already running as many calls as it runs at once (1). "
        "List the resources again after 5s.",
        f"service_unavailable: listing resources did not finish within the {LIMIT_S:g}s this "
        f"server allows it, so it was stopped. List them again after {DEADLINE_RETRY_AFTER_S:g}s.",
    ]
    assert started == ["list"]
    assert LIMIT_S <= answered_after < LIMIT_S * 4
    assert after == 0


# `_guard_extension_method`, called directly.


def _guarded(
    handler: Callable[..., Awaitable[Any]],
    in_flight: public_parent.InFlightSlots,
    *,
    surface: str = public_parent.MCP_SURFACE,
) -> Callable[..., Awaitable[Any]]:
    return public_parent._guard_extension_method(
        handler, method="skills/list", in_flight=in_flight, surface=surface
    )


@pytest.mark.parametrize(
    ("surface", "name"),
    [
        (public_parent.MCP_SURFACE, "combined mcp skills/list"),
        ("v2", "combined mcp v2 skills/list"),
    ],
)
async def test_the_guard_runs_the_handler_in_a_request_span_and_an_in_flight_slot(
    monkeypatch: pytest.MonkeyPatch, surface: str, name: str
) -> None:
    spans: list[str] = []
    real_span = public_parent.use_request_span

    @contextmanager
    def recording_span(name: str) -> Iterator[Any]:
        spans.append(name)
        with real_span(name) as span:
            yield span

    monkeypatch.setattr(public_parent, "use_request_span", recording_span)
    in_flight = public_parent.InFlightSlots(max_in_flight=2)
    seen: list[tuple[list[str], bool]] = []

    async def handler(ctx: Any, params: Any) -> dict[str, Any]:
        del ctx, params
        seen.append((list(spans), in_flight.count == 1))
        return {"resultType": "complete"}

    result = await _guarded(handler, in_flight, surface=surface)(None, None)

    assert result == {"resultType": "complete"}
    assert seen == [([name], True)]
    assert in_flight.count == 0


async def test_the_guard_refuses_at_once_over_the_in_flight_cap() -> None:
    in_flight = public_parent.InFlightSlots(max_in_flight=1)
    called: list[bool] = []

    async def handler(ctx: Any, params: Any) -> None:
        del ctx, params
        called.append(True)

    with in_flight.slot(), pytest.raises(MCPError) as refused:
        await _guarded(handler, in_flight)(None, None)

    assert called == []
    assert refused.value.code == INTERNAL_ERROR
    assert refused.value.message.startswith("rate_limited: ")


async def test_the_guard_stops_a_handler_at_its_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(public_parent, "_SKILLS_READ_LIMIT_S", 0.05)
    in_flight = public_parent.InFlightSlots(max_in_flight=1)

    async def handler(ctx: Any, params: Any) -> None:
        del ctx, params
        await asyncio.Event().wait()

    with pytest.raises(MCPError) as stopped:
        await _guarded(handler, in_flight)(None, None)

    assert (stopped.value.code, stopped.value.message) == (
        INTERNAL_ERROR,
        "service_unavailable: skills/list did not finish within the 0.05s this server allows "
        f"it, so it was stopped. Repeat it after {DEADLINE_RETRY_AFTER_S:g}s.",
    )
    assert in_flight.count == 0


_SURFACE_ROWS = [
    pytest.param(public_parent.MCP_SURFACE, "", id="mcp"),
    pytest.param("v2", " surface=v2", id="v2"),
]


@pytest.mark.parametrize(("surface", "field"), _SURFACE_ROWS)
async def test_the_tool_stop_line_ends_with_the_parents_surface_field(
    caplog: pytest.LogCaptureFixture, surface: str, field: str
) -> None:
    async def never(context: Any) -> Any:
        del context
        await asyncio.Event().wait()

    context: Any = SimpleNamespace(message=SimpleNamespace(name="search"))
    limit = public_parent._CallLimit(limit_s=0.05, surface=surface)
    with caplog.at_level(logging.WARNING, logger="harness.combined_mcp"):
        await limit.on_call_tool(context, never)

    [record] = [r for r in caplog.records if r.name == "harness.combined_mcp"]
    assert (
        record.getMessage() == f"combined mcp: tool search stopped at the 0.05s call limit{field}"
    )


@pytest.mark.parametrize(("surface", "field"), _SURFACE_ROWS)
async def test_the_unexpected_error_subject_ends_with_the_parents_surface_field(
    caplog: pytest.LogCaptureFixture, surface: str, field: str
) -> None:
    async def explodes(context: Any) -> Any:
        del context
        raise RuntimeError(_SECRET_FAILURE)

    context: Any = SimpleNamespace(message=SimpleNamespace(name="explode"))
    middleware = public_parent._RefuseRaisedErrors(
        server=FastMCP(name="probe"), merged_names={}, surface=surface
    )
    with caplog.at_level(logging.ERROR, logger="harness.combined_mcp"):
        await middleware.on_call_tool(context, explodes)

    [record] = [r for r in caplog.records if r.name == "harness.combined_mcp"]
    assert record.getMessage().startswith(
        f"combined mcp: tool explode{field} raised an unexpected error trace_id="
    )


def test_the_skills_read_deadline_is_ten_seconds() -> None:
    assert public_parent._SKILLS_READ_LIMIT_S == 10.0


async def test_the_guard_passes_an_mcp_error_and_hides_any_other_exception() -> None:
    in_flight = public_parent.InFlightSlots(max_in_flight=1)

    async def refuses(ctx: Any, params: Any) -> None:
        del ctx, params
        raise MCPError(code=INVALID_PARAMS, message="written for the caller")

    async def explodes(ctx: Any, params: Any) -> None:
        del ctx, params
        raise TimeoutError(_SECRET_FAILURE)

    with pytest.raises(MCPError) as refused:
        await _guarded(refuses, in_flight)(None, None)
    with pytest.raises(MCPError) as raised:
        await _guarded(explodes, in_flight)(None, None)

    assert (refused.value.code, refused.value.message) == (INVALID_PARAMS, "written for the caller")
    assert raised.value.code == INTERNAL_ERROR
    assert raised.value.message.startswith("internal_error: skills/list failed")
    _assert_no_secret(raised.value.message)


def _keyword_string_literals(source: str, *, keyword: str, callee: str | None = None) -> set[str]:
    """The string literals passed as `keyword=` in the calls `source` makes, to
    `callee` only when one is named."""
    return {
        argument.value.value
        for call in ast.walk(ast.parse(source))
        if isinstance(call, ast.Call)
        and (callee is None or (isinstance(call.func, ast.Name) and call.func.id == callee))
        for argument in call.keywords
        if argument.arg == keyword
        and isinstance(argument.value, ast.Constant)
        and isinstance(argument.value.value, str)
    }


def _presentation_refusal_codes() -> set[str]:
    """Every literal `error=` of a `Refusal(...)` in presentation-mcp. A code
    taken from an apis problem document (`error=exc.code`) is not a literal and
    is left to the platform that wrote it."""
    package = Path(presentation_server.__file__).parent
    return set().union(
        *(
            _keyword_string_literals(path.read_text(), keyword="error", callee="Refusal")
            for path in package.rglob("*.py")
        )
    )


def _combined_refusal_codes() -> set[str]:
    """Every literal `code=` a public parent passes to a refusal."""
    return _keyword_string_literals(Path(public_parent.__file__).read_text(), keyword="code")


@pytest.mark.parametrize(
    "codes",
    [
        pytest.param({code.value for code in data_tool_errors.ToolErrorCode}, id="data-mcp"),
        pytest.param(
            {code.value for code in analysis_tool_errors.ToolErrorCode}, id="analysis-mcp"
        ),
        pytest.param(_presentation_refusal_codes(), id="presentation-mcp"),
        pytest.param(_combined_refusal_codes(), id="combined-mcp"),
    ],
)
def test_every_refusal_code_a_server_writes_is_in_the_pinned_registry(codes: set[str]) -> None:
    assert codes
    unmapped = {
        code
        for code in codes
        if code not in REGISTRY
        or not REGISTRY[code].permits(endpoint="mcp.tools", channel="mcp_refusal")
    }
    assert unmapped == set()


_NEXT_SPEC = FrameRef(
    spec_id="spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
    content_version="cv_f4a81c22d9075e3ba61c2ee98f83b405",
)
_NEXT_OPS = FrameRef(
    spec_id="ops_0a1b2c3d4e5f60718293a4b5c6d7e8f9",
    content_version="ocv_00112233445566778899aabbccddeeff",
)


def _next_facts(
    frame_ref: FrameRef,
    rows: int,
    *,
    roles: dict[str, int],
    first: str,
    through: str,
    calls: list[dict[str, Any]],
    ordinal: bool = False,
) -> FrameFacts:
    """A frame whose move facts state `calls`, each one that runs, as the engine states
    them (`common.move_facts`)."""
    return FrameFacts(
        frame_ref=frame_ref,
        rows=rows,
        move_facts=MoveFacts.model_validate(
            {
                "version": 2,
                "periods": {
                    "count": int(through) - int(first) + 1,
                    "first": first,
                    "last": through,
                    "complete_through": through,
                },
                "units": 1,
                "stat_vars": 1,
                "facets_uniform": True,
                "additive_across_entities": not ordinal,
                "dimensionless": False,
                "ordinal": ordinal,
                "composed_unit": False,
                "sum_all": None,
                "roles": [
                    {"column": column, "count": count, "sum_over": None}
                    for column, count in roles.items()
                ],
                "calls": [{**call, "code": None} for call in calls],
            }
        ),
    )


def _next_rank(role: str, year: str) -> dict[str, Any]:
    return {
        "verb": "rank",
        "arguments": {
            "rank_by": [role],
            "aggregation": "sum",
            "window_start": year,
            "window_end": year,
        },
    }


def _next_growth(*roles: str, change: str = "relative") -> dict[str, Any]:
    return {
        "verb": "growth",
        "arguments": {
            "window_start": "2015",
            "window_end": "2022",
            "entity_by": list(roles),
            "change": change,
        },
    }


# One frame per complete-call shape: rank, growth with `entity_by` and without, and
# growth of a relative and an absolute change. No frame offers a complete aggregate.
_NEXT_FRAMES = {
    "many-roles-many-years": _next_facts(
        _NEXT_SPEC,
        240,
        roles={"financingProvider": 30, "financingRecipient": 12},
        first="2015",
        through="2022",
        calls=[
            _next_rank("financingProvider", "2022"),
            _next_rank("financingRecipient", "2022"),
            _next_growth("financingProvider", "financingRecipient"),
        ],
    ),
    "one-role-no-entity-growth": _next_facts(
        _NEXT_SPEC,
        8,
        roles={"financingProvider": 1},
        first="2015",
        through="2022",
        calls=[_next_rank("financingProvider", "2022"), _next_growth()],
    ),
    "derived-one-year-rank": _next_facts(
        _NEXT_OPS,
        30,
        roles={"financingProvider": 30, "financingRecipient": 1},
        first="2022",
        through="2022",
        calls=[_next_rank("financingProvider", "2022"), _next_rank("financingRecipient", "2022")],
    ),
    "ordinal-growth-with-change": _next_facts(
        _NEXT_OPS,
        60,
        roles={"financingProvider": 30, "financingRecipient": 12},
        first="2015",
        through="2022",
        ordinal=True,
        calls=[_next_growth("financingProvider", "financingRecipient", change="absolute")],
    ),
}


def _complete_calls(line: str) -> list[tuple[str, dict[str, Any]]]:
    """Each complete call of a `Next:` line as its tool name and JSON arguments."""
    decoder = json.JSONDecoder()
    calls: list[tuple[str, dict[str, Any]]] = []
    for part in line.removeprefix("Next: ").split(" · "):
        opened = re.match(r"(\w+)\(", part)
        if opened is None:
            continue
        arguments: dict[str, Any] = {}
        at = opened.end()
        while part[at] != ")":
            name, equals, _ = part[at:].partition("=")
            assert equals and name.isidentifier(), part
            value, end = decoder.raw_decode(part, at + len(name) + 1)
            arguments[name] = value
            at = end + 2 if part[end] == "," else end
        calls.append((opened.group(1), arguments))
    return calls


_ANALYSIS_REPLIES = (
    Path(__file__).resolve().parents[2]
    / "analysis-mcp"
    / "tests"
    / "fixtures"
    / "runner_replies.json"
)


def _recorded_summaries() -> list[VerbSummary]:
    """The summary of every runner reply analysis-mcp's tests replay, with the move
    facts dfo-apis' runner recorded for its result."""
    replies = json.loads(_ANALYSIS_REPLIES.read_text())
    # The revisions the replies were recorded at, which analysis-mcp's
    # `runner_replay.recorded_replies` leaves out the same way.
    replies.pop("recorded_with", None)
    return [
        VerbSummary.parse(reply["body"]["summary"])
        for reply in replies.values()
        if isinstance(reply["body"], dict) and "summary" in reply["body"]
    ]


def _lines_of(facts: Iterable[FrameFacts]) -> list[str]:
    lines = [tier_one_line(valid_moves(one)) for one in facts]
    return [line for line in lines if line is not None]


async def _rendered_calls_and_schemas(
    monkeypatch: pytest.MonkeyPatch,
    facts: Iterable[FrameFacts],
    *,
    corrupt: str | None = None,
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
    schemas = {tool.name: tool.input_schema for tool in await _public_list(monkeypatch)}
    calls = []
    for line in _lines_of(facts):
        calls.extend(_complete_calls(line.replace(corrupt, "window_begin") if corrupt else line))
    return calls, schemas


async def test_every_complete_next_call_validates_against_the_public_tool_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, schemas = await _rendered_calls_and_schemas(monkeypatch, _NEXT_FRAMES.values())

    assert {name for name, _ in calls} == {"rank", "growth"}
    for name, arguments in calls:
        jsonschema.validate(arguments, schemas[name])
    # `change` is the optional shape the frames above cover.
    assert any("change" in arguments for name, arguments in calls if name == "growth")


async def test_every_complete_call_over_analysis_mcps_recorded_results_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summaries = _recorded_summaries()
    facts = [output_shape(summary) for summary in summaries]

    calls, schemas = await _rendered_calls_and_schemas(monkeypatch, facts)

    assert len(summaries) > 10
    assert calls, "no recorded result renders a complete call"
    for name, arguments in calls:
        jsonschema.validate(arguments, schemas[name])


async def test_a_next_call_naming_an_unknown_argument_fails_the_public_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, schemas = await _rendered_calls_and_schemas(
        monkeypatch, _NEXT_FRAMES.values(), corrupt="window_start"
    )

    with pytest.raises(jsonschema.ValidationError):
        for name, arguments in calls:
            jsonschema.validate(arguments, schemas[name])


_DATA_FIXTURES = Path(__file__).resolve().parents[2] / "data-mcp" / "tests" / "fixtures"


def _minted_with_a_scalar_rank_by() -> tuple[dict[str, Any], bytes]:
    """data-mcp's recorded every-party mint and its kinds frame, stating a `rank` whose
    `rank_by` is one column where the public `rank` takes a list."""
    manifest = json.loads((_DATA_FIXTURES / "mint_crs_health_every_party.json").read_text())[
        "kinds"
    ]["manifest"]
    manifest["move_facts"] = {
        "version": 2,
        "rows": manifest["coverage"]["rows"],
        "periods": {"count": 1, "first": "2023", "last": "2023", "complete_through": "2023"},
        "units": 1,
        "stat_vars": 1,
        "facets_uniform": True,
        "additive_across_entities": True,
        "dimensionless": False,
        "ordinal": False,
        "composed_unit": False,
        "summed_read": None,
        "sum_all": None,
        "roles": None,
        "calls": [
            {
                "verb": "rank",
                "arguments": {
                    "rank_by": "financingProvider",
                    "aggregation": "sum",
                    "window_start": "2023",
                    "window_end": "2023",
                },
                "code": None,
            }
        ],
    }
    frame = (_DATA_FIXTURES / "mint_crs_health_every_party_kinds.parquet").read_bytes()
    return manifest, frame


async def _get_data_served(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
    *,
    path: str = COMBINED,
    goal: str | None = None,
) -> Any:
    """`get_data` of `_minted_with_a_scalar_rank_by`'s mint, called on the public parent
    at `path`."""
    manifest, frame = _minted_with_a_scalar_rank_by()
    identity = manifest["definition"]["identity"]
    spec_id = manifest["definition"]["spec_id"]
    ref = FrameRef.model_construct(spec_id=spec_id, content_version=manifest["content_version"])

    async def materialise(**_: Any) -> MaterialisationOutcome:
        outcome = _read_outcome(frame_from_parquet_bytes(frame), ref=ref, attempts=1)
        return dataclasses.replace(outcome, frame_ref=ref)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=manifest)
        return httpx2.Response(404, json={})

    monkeypatch.setattr(get_data_tool, "materialise_and_register", materialise)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    arguments: dict[str, Any] = {"spec_id": spec_id}
    if goal is not None:
        arguments["goal"] = goal

    async with running_lifespan(app):
        store = InMemoryDefinitionStore()
        await store.put_many(
            [
                StoredDefinition(
                    spec_id=spec_id, schema_version=1, canonical_bytes=canonicalize(identity)
                )
            ]
        )
        set_store(store)
        client_holder.set_client(
            UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(handler))
        )
        try:
            async with Client(mounted_mcp_transport(app, path, token=TOKEN)) as client:
                return await client.call_tool("get_data", arguments)
        finally:
            client_holder.set_client(None)


async def test_the_combined_server_renders_a_get_data_line_against_its_listed_schemas(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    result = await _get_data_served(
        monkeypatch, running_lifespan, mounted_mcp_transport, pg_database_url
    )

    # The public `rank` takes `rank_by` as a list, so the stated scalar one is named.
    line = result.content[0].text.rpartition("\n\n")[2]
    assert line.startswith("Next: ")
    assert "rank(" not in line
    assert "rank" in line.removeprefix("Next: ").split(", ")
    assert MOVES_META_KEY not in (result.meta or {})


# What the labelled render adds to `get_data`'s digest in
# `test_jev_reads_the_label_free_get_data_digest_during_the_label_read`.
_LABELLED = "Labelled cells."


@pytest.mark.parametrize("path", [COMBINED, f"{MCP_V2_MOUNT_PATH}/"], ids=["mcp", "v2"])
async def test_jev_reads_the_label_free_get_data_digest_during_the_label_read(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
    path: str,
) -> None:
    """Jev reads the digest `get_data` renders before its breakdown labels, the body
    data-mcp sent Jev when it rendered the line itself, and the exchange starts while
    the label read is still waiting: the read does not return until Jev is asked."""
    reading = asyncio.Event()
    asked = asyncio.Event()
    asked_while_reading: list[bool] = []
    sent: list[dict[str, Any]] = []

    async def labels(*_: Any, **__: Any) -> CellLabels:
        reading.set()
        await asyncio.wait_for(asked.wait(), 5)
        reading.clear()
        return CellLabels({("stat_var_sector", "sector/x"): "Sector"})

    real_render = get_data_tool.render_get_data_digest

    def render(**kwargs: Any) -> str:
        digest = real_render(**kwargs)
        cell_labels = kwargs.get("cell_labels")
        return f"{digest}\n\n{_LABELLED}" if cell_labels and cell_labels.labels else digest

    def jev(request: httpx2.Request) -> httpx2.Response:
        asked_while_reading.append(reading.is_set())
        asked.set()
        body = json.loads(request.content)
        sent.append(body)
        return httpx2.Response(
            200, json={"answers": {verb: {"noul": 0.5} for verb in body["questions"]}}
        )

    jev_client = httpx2.AsyncClient(transport=httpx2.MockTransport(jev))

    async def shared() -> httpx2.AsyncClient:
        return jev_client

    monkeypatch.setattr(next_moves, "_shared_client", shared)
    monkeypatch.setattr(next_moves, "jev_settings", lambda: JevSettings(dfo_jev_api_key="k"))
    monkeypatch.setattr(get_data_tool, "_fetch_breakdown_labels", labels)
    monkeypatch.setattr(get_data_tool, "render_get_data_digest", render)
    result = await _get_data_served(
        monkeypatch,
        running_lifespan,
        mounted_mcp_transport,
        pg_database_url,
        path=path,
        goal="top donors",
    )

    digest, _, line = result.content[0].text.rpartition("\n\n")
    assert line.startswith("Next: ")
    label_free = digest.removesuffix(f"\n\n{_LABELLED}")
    assert label_free != digest
    [body] = sent
    assert body["state"] == {"user_question": "top donors", "frame_digest": label_free}
    assert asked_while_reading == [True]


# The `Next:` line of every recorded runner reply's result, by fixture and the first 16
# hex digits of the reply key's SHA-256, as data-mcp and analysis-mcp wrote it into their
# own digests before the combined server rendered it.
_RECORDED_LINES = json.loads(
    (Path(__file__).parent / "fixtures" / "next_lines_recorded.json").read_text()
)
# The digest a recorded result's line follows.
DIGEST_BODY = "Retrieved the recorded frame."
_REPLY_FIXTURES = {
    "analysis-mcp": _ANALYSIS_REPLIES,
    "harness": Path(__file__).parent / "fixtures" / "runner_replies.json",
}


async def _line_through(next_line: NextLine, facts: FrameFacts) -> str | None:
    """The line `next_line` adds to a result of `DIGEST_BODY` carrying the moves of
    `facts` in `_meta`, read back after a JSON trip, with no goal."""
    meta = json.loads(json.dumps(moves_meta(facts)))

    async def answer(_context: MiddlewareContext[mt.CallToolRequestParams]) -> ToolResult:
        return ToolResult(content=DIGEST_BODY, meta=meta)

    result = await next_line.on_call_tool(
        MiddlewareContext(message=mt.CallToolRequestParams(name="t", arguments={})), answer
    )
    text = result.content[0]
    assert isinstance(text, mt.TextContent)
    return text.text.removeprefix(DIGEST_BODY).removeprefix("\n\n") or None


async def test_the_combined_servers_next_line_renders_every_recorded_line_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each recorded result's moves, carried in `_meta` and read back after a JSON trip,
    render through the `NextLine` the combined server registers to the line the services
    wrote."""
    release = json.loads(_RECORDED_RELEASE.read_text())

    class _RecordedPlatform(_StubPlatform):
        @override
        async def release(self) -> dict[str, Any]:
            return release

    monkeypatch.setattr(presentation_server, "PlatformAssembler", _RecordedPlatform)
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    rendered: dict[str, dict[str, str | None]] = {}
    (next_line,) = [ware for ware in combined.middleware if isinstance(ware, NextLine)]
    async with Client(combined):
        for fixture, path in _REPLY_FIXTURES.items():
            replies = json.loads(path.read_text())
            replies.pop("recorded_with", None)
            for key, reply in replies.items():
                body = reply.get("body")
                if not (isinstance(body, dict) and "summary" in body):
                    continue
                facts = output_shape(VerbSummary.parse(body["summary"]))
                line = await _line_through(next_line, facts)
                digest = hashlib.sha256(key.encode()).hexdigest()[:16]
                rendered.setdefault(fixture, {})[digest] = line

    assert rendered == _RECORDED_LINES
    assert sum("(" in (line or "") for lines in rendered.values() for line in lines.values()) > 80


async def test_the_combined_servers_next_line_renders_valid_moves_for_any_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """For every drawn move facts payload, malformed and twin calls included, the line
    the registered `NextLine` renders is the line of `valid_moves`, offered under the
    public tool list (`project`). The recorded lines above pin the text; this pins the
    plumbing on inputs no recording holds. 3,000 cases take under a second."""
    tools = await _public_list(monkeypatch)
    operations = identity_operations({tool.name: tool.input_schema for tool in tools})
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    (next_line,) = [ware for ware in combined.middleware if isinstance(ware, NextLine)]
    cases = move_facts_cases(seed=20261201, count=3000)
    frames = [
        FrameFacts(frame_ref=_NEXT_SPEC, rows=240, move_facts=MoveFacts.model_validate(c.payload))
        for c in cases
    ]
    frames += [
        FrameFacts(frame_ref=_NEXT_SPEC, rows=240, move_facts=None),
        FrameFacts(frame_ref=_NEXT_SPEC, rows=0, move_facts=frames[0].move_facts),
    ]

    rendered: list[str | None] = []
    expected: list[str | None] = []
    async with Client(combined):
        for facts in frames:
            rendered.append(await _line_through(next_line, facts))
            expected.append(tier_one_line(project(valid_moves(facts), operations)))

    assert rendered == expected
    drawn = {(axis, value) for case in cases for axis, value in case.axes.items()}
    assert drawn == {(axis, value) for axis, values in AXES.items() for value in values}
    assert any("Next: rank(" in (line or "") for line in rendered)
    assert any("growth(" in (line or "") for line in rendered)


def test_a_dotenv_jev_key_reaches_no_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("DFO_JEV_API_KEY=live-key\n")
    monkeypatch.chdir(tmp_path)
    jev_settings.cache_clear()

    assert jev_settings().dfo_jev_api_key is None
