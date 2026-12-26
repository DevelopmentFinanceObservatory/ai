"""The combined MCP server at `/mcp/`, the one MCP endpoint the harness serves.

Each MCP test runs once per protocol revision: `mode="legacy"` negotiates
2025-11-25 through the initialize handshake, and `"2026-07-28"` adopts the
sessionless revision directly.

Every test runs presentation-mcp against `StubPlatform` in place of apis,
so its three tools mount whatever listens on the platform's address.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import importlib.metadata
import io
import json
import logging
import re
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterator,
    MutableMapping,
    Sequence,
)
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from itertools import pairwise, product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, override

import fastmcp
import httpx2
import langfuse
import pytest
from analysis_mcp import server as analysis_server
from analysis_mcp.errors import codes as errors_codes
from analysis_mcp.errors import refusal as errors_refusal
from analysis_mcp.frames.seed import seed_fixture_store
from analysis_mcp.runner.derived import RunnerClient, runner_holder
from analysis_mcp.runner.verbs import FOLLOWS_TREE
from common.apis.auth import TOKEN_HEADER
from common.apis.client import LiveApisClient
from common.materialisation.frame_codec import (
    frame_from_verified_parquet_bytes,
    frame_to_parquet_bytes,
)
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import record_lookup_swapped, set_record_lookup
from common.materialisation.stores.holder import get_store as get_frame_store
from common.materialisation.trace import MaterialisationTrace
from common.mcp import refusal as refusal_module
from common.mcp.meta_keys import (
    COMPONENT_META_KEY,
    DECLARED,
    HARNESS_ONLY,
    REFUSAL_META_KEY,
    RESOLVED_PAYLOAD_META_KEY,
    VIEW_SHELL_META_KEY,
    VIEW_STATE_META_KEY,
)
from common.mcp.refusal import RetryMode, internal_error_message, refusal_meta
from common.moves import rules as next_moves
from common.moves.jev import jev_settings
from common.moves.rules import FrameMoves
from common.service import auth as mcp_auth
from common.service.call_limit import EXTERNAL_CALL_LIMIT_S
from common.service.caller import supplied_caller
from common.service.logging import JSON_FIELDS
from common.telemetry import tracing as telemetry
from data_mcp import server as data_server
from data_mcp.definitions.holder import set_store
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import DefinitionStoreUnavailable, StoredDefinition
from data_mcp.get_data import tool as get_data_tool
from data_mcp.get_data import version_path
from data_mcp.refusals import codes as refusals_codes
from data_mcp.refusals import refusal as refusals_refusal
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.skills import resources as skills_resources
from data_mcp.skills.client import frontmatter_block
from data_mcp.skills.extension import SKILLS_EXTENSION_ID
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.deadline import (
    DEADLINE_RETRY_AFTER_S,
    DIRECT_CALL_BUDGET,
    EXTERNAL_CALL_BUDGET,
    CallBudget,
)
from dfo_frame_grammar import Frame, frame_sha256
from dfo_spec_kit.registry import REGISTRY
from fastmcp import Client, FastMCP
from fastmcp.apps import UI_EXTENSION_ID, UI_MIME_TYPE
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.server.providers import FastMCPProvider, LocalProvider
from fastmcp.skills import SkillsClientExtension
from fastmcp.tools.base import ToolResult
from fastmcp.utilities.lifespan import combine_lifespans
from harness.public_mcp import combined as combined_mcp
from harness.public_mcp.catalogue import DESCRIBE_SCHEMA, MAYBE_STORED, read_catalogue
from harness.public_mcp.codes import PUBLIC_CODES
from harness.public_mcp.combined import (
    CHILDREN,
    COMBINED_MCP_INSTRUCTIONS,
    PUBLIC_TOOLS,
    build_combined_mcp,
)
from harness.public_mcp.ops.executor import ChildExecutor
from harness.public_mcp.ops.refusals import PUBLIC_REFUSALS, public_message
from harness.public_mcp.server import admission, middleware, request_log
from harness.public_mcp.server import parent as public_parent
from harness.public_mcp.server.admission import UNIT_TOOL_COST
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.server.next_line import NextLine
from harness.public_mcp.server.parent import children_start_once, public_http_app
from harness.public_mcp.tools.steps.validate import schema_problems
from harness.server import create_app
from harness.settings import Settings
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
from presentation_mcp import server
from presentation_mcp.assembler import holder
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.assembler.contract import ChartLimits, Refusal
from presentation_mcp.assembler.refusals import WRITE_TOKEN_HEADER
from presentation_mcp.settings import Settings as PresentationSettings
from presentation_mcp.views import theme
from pydantic import BaseModel, field_validator
from pydantic import ValidationError as PydanticValidationError
from sse_starlette import EventSourceResponse
from starlette.applications import Starlette
from starlette.types import ASGIApp, Receive, Scope, Send
from testkit.apis_clients import only_v2_apis_requests
from testkit.clock import until
from testkit.env import clean_env
from testkit.harness.chart_limits import admit
from testkit.harness.data_mcp_definitions import (
    SearchStub,
    StubDataset,
    problem,
    recorded_import,
)
from testkit.identity_v2 import made
from testkit.stub_transport import StubTransport
from testkit.v2_contract import (
    check_body,
    check_header,
    component,
    problem_codes,
    problem_response,
    version_facts,
)
from testkit.v2_contract import dataset as v2_dataset
from testkit.v2_contract import job as v2_job

from ..support.public_mcp.presentation_refusal_codes import presentation_refusal_codes
from ..support.public_mcp.public_mcp_server import (
    COMBINED,
    RECORDED_RELEASE,
    STUB_RELEASE,
    TOKEN,
    StubPlatform,
    envelope_of,
    minted_with_a_scalar_rank_by,
    recorded_release_platform,
)
from ..support.public_mcp.public_mcp_skills import (
    ADVERTISED,
    SKILL_MAX_AGE_S,
    SKILL_MD,
    SKILL_REFERENCE,
    SKILL_REFERENCE_MD,
    extension_request,
    skills_api,
    skills_building,
    skills_refusal,
    skills_unmounted,
    skills_upstream,
)
from ..support.resolved_revision import resolved_revision

# The child servers themselves, reached in memory: what each answers before the
# combined server shapes it.
DIRECT = (data_server.mcp, analysis_server.mcp, server.mcp)
PRESENTATION_TOOLS = ("write_component", "describe_frame", "describe_component")
ROLLING_ARGUMENT_TOOLS = ("growth", "rank", "filter")
# The verbs a `run_steps` step runs, each in its catalogue without `rolling_follows_tree`
# and `rebuild_lost_frames` and called with both on.
PUBLIC_VERBS = ("aggregate", "compare", "growth", "rank", "share_of", "join", "filter")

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


def _reach(
    app: Any,
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    where: FastMCP | str,
) -> FastMCP | StreamableHttpTransport:
    """What a `Client` reaches `where` through: a child server in memory, or the
    combined server mounted at the path `where` on `app`."""
    return where if isinstance(where, FastMCP) else mounted_mcp_transport(app, where, token=TOKEN)


_clean_env = clean_env(
    (
        "DATABASE_URL",
        "SESSION_STORE_INSTANCE_CONNECTION_NAME",
        "SESSION_STORE_DATABASE",
        "SESSION_STORE_RUNTIME_DB_USER",
        "PORT",
    )
)


LINE_CHART_INTENT = {
    "type": "line_chart",
    "frame_ref": {"spec_id": "spec_1", "content_version": "cv_1"},
}


@pytest.fixture(autouse=True)
def _stub_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "PlatformAssembler", StubPlatform)


def _described(tools: list[mt.Tool]) -> dict[str, tuple[str | None, dict[str, Any]]]:
    return {tool.name: (tool.description, tool.input_schema) for tool in tools}


@REVISIONS
async def test_the_combined_server_lists_its_tools_and_the_direct_mounts_templates(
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
        for child in DIRECT:
            async with Client(child, mode=mode) as client:
                direct_tools += await client.list_tools()
                direct_templates += await client.list_resource_templates()
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client:
            assert client.protocol_version == revision
            combined_tools = await client.list_tools()
            combined_templates = await client.list_resource_templates()

    assert sorted(tool.name for tool in combined_tools) == sorted(PUBLIC_TOOLS)
    assert any(tool.output_schema is not None for tool in direct_tools)
    assert [tool.output_schema for tool in combined_tools] == [None] * len(combined_tools)
    assert combined_templates == direct_templates
    [download] = [tool for tool in combined_tools if tool.name == "download_data"]
    assert download.input_schema["properties"]["frame_ref"]["required"] == [
        "spec_id",
        "content_version",
    ]
    assert [template.uri_template for template in combined_templates] == [
        "skill://{skill_id}/{path*}",
        "ui://presentation-mcp/renderer-{version}.html",
    ]


_CHART_LISTING = json.loads(
    (
        Path(__file__).parents[1] / "fixtures" / "public_mcp" / "public_mcp_chart_listing.json"
    ).read_text()
)
_RECIPE_TODAY = (
    "trend: over time, up to 8 series; ranked_bar: entities at one period, up to 24; "
    "headline: one value and its change; table: detail, up to 24 series and 2000 rows."
)
_RECIPE_LOWERED = (
    "trend: over time, up to 3 series; ranked_bar: entities at one period, up to 5; "
    "headline: one value and its change; table: detail, up to 5 series and 40 rows."
)


@pytest.mark.parametrize(
    ("limits", "recipe"),
    [((8, 24, 2000, 500), _RECIPE_TODAY), ((3, 5, 40, 7), _RECIPE_LOWERED)],
    ids=["today", "lowered"],
)
async def test_mcp_states_the_admitted_release_chart_limits_from_its_first_request(
    limits: tuple[int, int, int, int],
    recipe: str,
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """The first `tools/list` after startup lists `chart`, its schema stating the limits
    of the release presentation-mcp admitted, and `describe("op:chart")` states the
    same. Under today's limits both are byte for byte the pinned forms."""
    names = (
        "MAX_LINE_CHART_SERIES",
        "MAX_SERIES_PER_COMPONENT",
        "MAX_TABLE_ROWS",
        "MAX_POINTS_PER_SERIES",
    )
    monkeypatch.setitem(STUB_RELEASE, "limits", dict(zip(names, limits, strict=True)))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client,
    ):
        listed = {tool.name: tool for tool in await client.list_tools()}
        described = await client.call_tool("describe", {"ref": "op:chart"})

    schema = json.dumps(listed["chart"].input_schema, separators=(",", ":"), ensure_ascii=False)
    [text] = [block.text for block in described.content if isinstance(block, mt.TextContent)]
    assert schema == _CHART_LISTING["chart_input_schema"].replace(_RECIPE_TODAY, recipe)
    assert text == _CHART_LISTING["describe_op_chart"].replace(_RECIPE_TODAY, recipe)
    assert schema.count(recipe) == 1
    assert text.count(recipe) == 1
    # No placeholder survives: Studio's limit tokens and the model's unstated recipe
    # description each open with "<", which neither pinned form holds.
    assert "<" not in schema
    assert "<" not in text


async def test_mcp_restarted_under_another_release_states_the_new_chart_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parent that stops and starts again lists `chart`, and describes `op:chart`, with
    the limits of the release admitted at the second start."""
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))

    async def started_under(limits: dict[str, int]) -> tuple[str, str]:
        monkeypatch.setitem(STUB_RELEASE, "limits", limits)
        admit(monkeypatch, ChartLimits.from_mapping(limits))
        async with Client(combined) as client:
            listed = {tool.name: tool for tool in await client.list_tools()}
            described = await client.call_tool("describe", {"ref": "op:chart"})
        [text] = [block.text for block in described.content if isinstance(block, mt.TextContent)]
        return json.dumps(listed["chart"].input_schema, ensure_ascii=False), text

    today = await started_under(
        {
            "MAX_LINE_CHART_SERIES": 8,
            "MAX_SERIES_PER_COMPONENT": 24,
            "MAX_TABLE_ROWS": 2000,
            "MAX_POINTS_PER_SERIES": 500,
        }
    )
    lowered = await started_under(
        {
            "MAX_LINE_CHART_SERIES": 3,
            "MAX_SERIES_PER_COMPONENT": 5,
            "MAX_TABLE_ROWS": 40,
            "MAX_POINTS_PER_SERIES": 7,
        }
    )

    assert [_RECIPE_TODAY in part for part in today] == [True, True]
    assert [_RECIPE_LOWERED in part for part in lowered] == [True, True]
    assert [_RECIPE_TODAY in part for part in lowered] == [False, False]


class _UnreachablePlatform(StubPlatform):
    """A platform whose release cannot be fetched, so presentation-mcp starts without its
    tools when its release is not required."""

    @override
    async def release(self) -> dict[str, Any]:
        raise ConnectionError("unreachable")


async def test_mcp_with_no_release_admitted_serves_everything_but_chart(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """With no release admitted, `/mcp` lists no `chart`, and `run_steps` still runs an
    analysis step while a `chart` step, like `describe("op:chart")`, refuses as an op it
    does not run."""
    monkeypatch.setattr(server, "PlatformAssembler", _UnreachablePlatform)
    # Drop the suite's release, so the release presentation-mcp's lifespan admits is the
    # only one that could be held.
    monkeypatch.setattr(holder.holder, "_release", None)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        handles = await seed_fixture_store(get_frame_store())
        arguments = {
            "frame_ref": handles.plain_single_unit,
            "aggregation": "sum",
            "group_by": ["reporter"],
        }
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client:
            listed = {tool.name for tool in await client.list_tools()}
            ran = await client.call_tool("run_steps", _one_step("aggregate", arguments))
            charted = await client.call_tool(
                "run_steps",
                _one_step("chart", {"frame_ref": handles.plain_single_unit}),
                raise_on_error=False,
            )
            described = await client.call_tool(
                "describe", {"ref": "op:chart"}, raise_on_error=False
            )

    assert listed == set(PUBLIC_TOOLS) - {"chart"}
    assert ran.is_error is False
    assert charted.is_error is True
    [problem] = _refusal_of(charted)["fix"]["problems"]
    assert problem["code"] == "op_unknown"
    assert _refusal_of(described)["code"] == "op_unknown"
    assert "chart" not in _refusal_of(described)["fix"]["ops"]


async def test_the_parent_mounts_the_three_children_and_serves_only_the_public_tools() -> None:
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    mounted = [p.server for p in combined.providers if isinstance(p, FastMCPProvider)]
    others = [type(p) for p in combined.providers if not isinstance(p, FastMCPProvider)]
    # The parent registers `chart` when it starts.
    async with Client(combined):
        served = {tool.name for tool in await combined.list_tools(run_middleware=False)}

    assert mounted == [data_server.mcp, analysis_server.mcp, server.mcp]
    # The one other provider is FastMCP's own, holding tools the parent adds itself.
    assert len(others) == 1
    assert issubclass(others[0], LocalProvider)
    assert served == set(PUBLIC_TOOLS)


@REVISIONS
async def test_the_combined_server_refuses_as_the_direct_mounts_do(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """A child's refusal, which reaches no upstream, passes the parent unchanged."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    calls = ((DIRECT[0], "get_data", CONTRADICTORY_GET_DATA),)

    async with running_lifespan(app):
        pairs = []
        for direct_path, tool, arguments in calls:
            results = []
            for path in (direct_path, COMBINED):
                transport = _reach(app, mounted_mcp_transport, path)
                async with Client(transport, mode=mode) as client:
                    assert client.protocol_version == revision
                    results.append(await client.call_tool(tool, arguments, raise_on_error=False))
            pairs.append(results)

    for direct, combined in pairs:
        assert direct.is_error is True
        assert combined.is_error is True
        assert combined.content == direct.content
    assert envelope_of(pairs[0][1])["code"] == "request_invalid"


def _one_step(op: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The `run_steps` plan of one `op` step with `arguments`, the call an outside
    client makes to run an analysis verb on `/mcp/`."""
    return {"steps": [{"id": "s", "op": op, "args": arguments}]}


def _also_serve(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """List and serve `names`, tools a test adds to a child, on the `/mcp/` the test
    builds next, beside its own tools, each costing one slot and one token."""
    served = {**PUBLIC_TOOLS, **dict.fromkeys(names, UNIT_TOOL_COST)}
    monkeypatch.setattr(combined_mcp, "PUBLIC_TOOLS", served)


async def test_a_tool_a_child_adds_is_neither_listed_nor_called(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """The parent serves `PUBLIC_TOOLS` alone, so a new data-mcp tool stays
    Studio's until it is added there."""

    def tally() -> dict[str, int]:
        return {"count": 1}

    data_server.mcp.tool(tally)
    try:
        app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client,
        ):
            listed = {tool.name for tool in await client.list_tools()}
            result = await client.call_tool("tally", {}, raise_on_error=False)
    finally:
        data_server.mcp.local_provider.remove_tool("tally")

    assert listed == set(PUBLIC_TOOLS)
    assert envelope_of(result)["code"] == "tool_not_found"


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
    assert envelope_of(result) == {
        "code": "tool_not_found",
        "retry_mode": "correct_and_retry",
        "fix": {"tools": tools},
    }


async def test_a_tool_the_parent_serves_is_shaped_without_being_named(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """Every tool the parent serves is shaped, so a data-mcp tool added to its list
    loses its output schema and structured content with no other change."""

    def tally() -> dict[str, int]:
        return {"count": 1}

    data_server.mcp.tool(tally)
    _also_serve(monkeypatch, "tally")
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


# An MCP Apps host declares the UI extension among its client capabilities.
_APPS_HOST = [advertise(UI_EXTENSION_ID, {"mimeTypes": [UI_MIME_TYPE]})]


# The three clients a success is shaped for: each protocol revision, and an MCP Apps host.
PROFILES = pytest.mark.parametrize(
    ("mode", "extensions"),
    [("legacy", None), ("2026-07-28", None), ("2026-07-28", _APPS_HOST)],
    ids=["2025-11-25", "2026-07-28", "2026-07-28-apps-host"],
)

# Route 4's answer for a measure it could not resolve, one of the generated `/v2`
# answers data-mcp's tests hold.
_NO_MATCH = json.loads(
    (
        Path(__file__).parents[3]
        / "data-mcp/tests/fixtures-v2"
        / "aggregate--aggregate-cumulative-debt-flows-china-kenya--recording.searches_1_envelope.json"
    ).read_text()
)
# A frame the platform describes and draws, and a component it holds.
_DRAWN_FRAME = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "2" * 32}

# A dataset whose latest version dfo-apis holds, which `get_data` reads through the
# `/v2` version routes: the version request answers its facts, and its rows route
# redirects to each of its files at a signed storage URL, the canonical Parquet and the
# CSV apis writes beside it, the same rows then each place's label, code and type.
_STORED_DATASET = "spec_" + "7" * 32
_STORED_CV = "cv_" + "7" * 32
_STORED_VERSIONS = f"/v2/datasets/{_STORED_DATASET}/versions"
_STORED_ROWS = f"{_STORED_VERSIONS}/{_STORED_CV}/data"
_STORED_PLACES = (("country/KEN", "Kenya", "KEN", 1.5), ("country/UGA", "Uganda", "UGA", 2.5))
_STORED_FRAME = Frame.build(
    role_keys=["observationAbout"],
    rows=[
        {"stat_var": "dcid:Test", "observationAbout": place, "time_period": "2023", "value": value}
        for place, _, _, value in _STORED_PLACES
    ],
)


def _stored_csv() -> bytes:
    """The CSV apis writes beside `_STORED_FRAME`'s Parquet file."""
    text = io.StringIO()
    writer = csv.writer(text)
    columns = list(_STORED_FRAME.columns)
    places = ("label", "code", "type")
    writer.writerow([*columns, *(f"observationAbout_{field}" for field in places)])
    for row, (_, label, code, _) in zip(
        _STORED_FRAME.table.to_pylist(), _STORED_PLACES, strict=True
    ):
        cells = ["" if row[column] is None else row[column] for column in columns]
        writer.writerow([*cells, label, code, "Country"])
    return text.getvalue().encode()


_STORED_FILES = {
    "parquet": frame_to_parquet_bytes(_STORED_FRAME),
    "csv": _stored_csv(),
}
_STORED_SIGNED_URLS = {
    file_format: f"https://storage.test/working/stored.{file_format}?ttl=300"
    for file_format in _STORED_FILES
}
_STORED_FORMATS = {url: file_format for file_format, url in _STORED_SIGNED_URLS.items()}
_STORED_FACTS = version_facts(
    _STORED_DATASET,
    _STORED_CV,
    sentence="Aid to Kenya and Uganda in 2023.",
    rows_sha256=frame_sha256(frame_from_verified_parquet_bytes(_STORED_FILES["parquet"])),
    coverage={"places": 2, "from": 2023, "to": 2023, "series": 1, "rows": 2},
    citation=[{"source": "OECD DAC2a"}],
    files={
        file_format: {
            "href": f"{_STORED_ROWS}?format={file_format}",
            "sha256": hashlib.sha256(data).hexdigest(),
            "state": "stored",
            "bytes": len(data),
        }
        for file_format, data in _STORED_FILES.items()
    },
)
_HELD_COMPONENT = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"


def _drawing_platform() -> type[Any]:
    """The recorded release's platform, describing `_DRAWN_FRAME`, minting `cmp_1`, and
    holding every component it is asked for as a line chart."""
    view = {
        "dimensions": [
            {"name": "stat_var", "values": ["dcid:Oda"], "total_count": 1},
            {"name": "financingProvider", "values": ["country/DEU"], "total_count": 1},
        ],
        "coverage": ["2015", "2024"],
        "series_count": 1,
    }

    class _Platform(recorded_release_platform()):
        async def get_frame_view(self, **_: Any) -> dict[str, Any]:
            return view

        @override
        async def get_component(self, *, component_id: str, revision: int | None) -> dict[str, Any]:
            return {
                "component_id": component_id,
                "revision": revision or 1,
                "stored_intent": {"type": "line_chart", "frame_ref": _DRAWN_FRAME},
                "fact_summary": {},
                "resolved_payload": resolved_revision(
                    "line_chart", component_id=component_id, revision=revision or 1
                ),
            }

    return _Platform


@asynccontextmanager
async def _serving_every_tool(
    monkeypatch: pytest.MonkeyPatch, running_lifespan: Callable[..., Any], pg_database_url: str
) -> AsyncIterator[tuple[Any, dict[str, tuple[str, dict[str, Any]]]]]:
    """The harness app, under a running lifespan, on which each call it yields succeeds:
    dfo-apis answers search, one stored version with its file link, and a snapshot,
    the analysis fixture frames are held, and the platform draws charts and holds
    components."""
    manifest, _ = minted_with_a_scalar_rank_by()
    spec_id = manifest["definition"]["spec_id"]
    ref = FrameRef.model_construct(spec_id=spec_id, content_version=manifest["content_version"])
    snapshot = f"/api/datasets/{spec_id}/{manifest['content_version']}"
    digest = "sha256:" + "d" * 64

    snapshot_entry = {"artifact_digest": digest, "move_facts": manifest["move_facts"]}
    # Each path's status and response arguments, built into a fresh response per request.
    answers: dict[str, tuple[int, dict[str, Any]]] = {
        "/v2/search/resolve": (200, {"json": _NO_MATCH}),
        _STORED_VERSIONS: (200, {"json": _STORED_FACTS}),
        snapshot: (200, {"json": {"artifacts": [snapshot_entry]}}),
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if path.startswith("/api/skills"):
            return skills_api(request)
        if path == _STORED_ROWS:
            location = _STORED_SIGNED_URLS[request.url.params["format"]]
            return httpx2.Response(302, headers={"Location": location})
        if request.method == "GET" and path == f"{_STORED_VERSIONS}/{_STORED_CV}":
            return httpx2.Response(200, json=_STORED_FACTS)
        status, response = answers.get(path, (404, {"json": {}}))
        return httpx2.Response(status, **response)

    monkeypatch.setattr(
        version_path,
        "storage_transport",
        StubTransport(
            lambda request: httpx2.Response(
                200, content=_STORED_FILES[_STORED_FORMATS[str(request.url)]]
            ),
            apis=None,
        ),
    )
    monkeypatch.setattr(server, "PlatformAssembler", _drawing_platform())
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        identity = manifest["definition"]["identity"]
        definitions = InMemoryDefinitionStore()
        await definitions.put_many(
            [
                StoredDefinition(
                    spec_id=spec_id, schema_version=1, canonical_bytes=canonicalize(identity)
                )
            ]
        )
        set_store(definitions)
        await get_frame_store().put_mint_record(
            MintRecord(frame=ref, dataset=ref, options={}, artifact_digest=digest)
        )
        handles = await seed_fixture_store(get_frame_store())
        client_holder.set_client(
            UpstreamClient(
                settings=DataMcpSettings(),
                transport=StubTransport(handler, apis=DataMcpSettings().dfo_apis_url),
            )
        )
        aggregate = {
            "frame_ref": handles.plain_single_unit,
            "aggregation": "sum",
            "group_by": ["reporter"],
        }
        chart = {"frame_ref": _DRAWN_FRAME, "recipe": "trend"}
        calls = {
            "search": ("search", {"parts": [{"variable": "number of lighthouses"}]}),
            "get_data": ("get_data", {"spec_id": _STORED_DATASET}),
            "get_methodology": ("get_methodology", {"skill_id": "oda-concepts"}),
            "download_data": (
                "download_data",
                {"frame_ref": {"spec_id": _STORED_DATASET, "content_version": _STORED_CV}},
            ),
            "run_steps": ("run_steps", _one_step("aggregate", aggregate)),
            "run_steps chart step": ("run_steps", _one_step("chart", chart)),
            "chart": ("chart", chart),
            "describe component": ("describe", {"ref": _HELD_COMPONENT}),
            "describe op": ("describe", {"ref": "op:chart"}),
            "describe frame": ("describe", {"ref": _DRAWN_FRAME}),
        }
        try:
            yield app, calls
        finally:
            client_holder.set_client(None)


def _refusal_of(result: Any) -> dict[str, Any]:
    """The refusal envelope a public result carries in `_meta`."""
    return (result.meta or {})[REFUSAL_META_KEY]


def _is_json_payload(text: str) -> bool:
    """Whether `text` parses as a JSON object or array."""
    try:
        return isinstance(json.loads(text), dict | list)
    except ValueError:
        return False


_SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"


@PROFILES
@pytest.mark.parametrize(
    "call",
    [
        "search",
        "get_data",
        "get_methodology",
        "download_data",
        "run_steps",
        "run_steps chart step",
        "chart",
        "describe component",
        "describe op",
        "describe frame",
    ],
)
async def test_every_public_success_carries_model_text_and_host_meta_alone(
    call: str,
    mode: str,
    extensions: Any,
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """No text block of a success is a JSON payload, no success carries
    `structuredContent`, no write token appears in its text or `_meta`, a chart's and a
    chart step's included, and `_meta` holds only keys a host reads
    (`common.mcp.meta_keys.DECLARED` less `HARNESS_ONLY`)."""
    async with _serving_every_tool(monkeypatch, running_lifespan, pg_database_url) as (
        app,
        calls,
    ):
        tool, arguments = calls[call]
        transport = mounted_mcp_transport(app, COMBINED, token=TOKEN)
        async with Client(transport, mode=mode, extensions=extensions) as client:
            result = await client.call_tool(tool, arguments, raise_on_error=False)

    texts = [block.text for block in result.content if isinstance(block, mt.TextContent)]
    assert result.is_error is False, texts
    assert [text for text in texts if _is_json_payload(text)] == []
    assert result.structured_content is None
    assert [text for text in texts if "cmw_" in text] == []
    assert "cmw_" not in json.dumps(result.meta or {})
    assert "write_token" not in json.dumps(result.meta or {})
    allowed = set(DECLARED) - HARNESS_ONLY | {_SERVER_INFO_KEY}
    assert set(result.meta or {}) <= allowed, sorted(set(result.meta or {}) - allowed)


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

    # Every tool states readOnly, destructive and openWorld as booleans, as the
    # directories require. `get_data`, `run_steps` and `chart` store copies of public
    # data, keyed by the call, so each is a non-destructive, idempotent write. The rest
    # are read-only, so idempotentHint, which means something only on a tool that
    # writes, is left unset.
    hints = {}
    for tool in tools:
        assert tool.title, tool.name
        assert tool.annotations is not None, tool.name
        assert tool.annotations.title == tool.title, tool.name
        hints[tool.name] = (
            tool.annotations.read_only_hint,
            tool.annotations.destructive_hint,
            tool.annotations.open_world_hint,
            tool.annotations.idempotent_hint,
        )
    stores = {"get_data", "run_steps", "chart"}
    assert hints == {
        name: (False, False, False, True) if name in stores else (True, False, False, None)
        for name in PUBLIC_TOOLS
    }
    # data-mcp's `get_skill` is listed under the name and title of what it reads here.
    assert {tool.name: tool.title for tool in tools}["get_methodology"] == (
        "Get a methodology guide"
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
    """write_component called with `arguments` by an MCP Apps host, on
    presentation-mcp itself and then on the combined server, which serves it for the
    test (`_also_serve`) as the MCP App tool `chart` answers through."""
    results = []
    for path in (DIRECT[2], COMBINED):
        transport = _reach(app, mounted_mcp_transport, path)
        async with Client(transport, mode=mode, extensions=_APPS_HOST) as client:
            results.append(
                await client.call_tool("write_component", arguments, raise_on_error=False)
            )
    return results


# The `_meta` key naming the server that answered, which differs by server.
_SERVER_INFO = "io.modelcontextprotocol/serverInfo"


def _without_server_info(meta: dict[str, Any] | None) -> dict[str, Any]:
    return {key: value for key, value in (meta or {}).items() if key != _SERVER_INFO}


@REVISIONS
async def test_a_view_passes_the_combined_server_whole_within_its_call_limit(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """write_component's result keeps the view's layout and the values it binds in
    `_meta`, with no `structuredContent`, drops the `_meta` keys only the harness
    reads, answers with the text it answers directly, and finishes inside the
    `EXTERNAL_CALL_LIMIT_S` the combined server allows a call."""
    _also_serve(monkeypatch, "write_component")
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        started = time.monotonic()
        direct, combined = await _through_each(
            app, mounted_mcp_transport, mode=mode, arguments={"intent": LINE_CHART_INTENT}
        )
        elapsed = time.monotonic() - started

    assert elapsed < EXTERNAL_CALL_LIMIT_S
    assert combined.is_error is False
    assert combined.structured_content is None
    assert direct.structured_content is None
    assert combined.meta is not None
    assert combined.meta[VIEW_SHELL_META_KEY]
    assert combined.meta[VIEW_STATE_META_KEY]
    assert combined.meta[COMPONENT_META_KEY] == {"component_id": "cmp_1", "revision": 1}
    assert direct.meta is not None
    assert direct.meta[RESOLVED_PAYLOAD_META_KEY]["component_id"] == "cmp_1"
    assert _without_server_info(combined.meta) == {
        key: value
        for key, value in _without_server_info(direct.meta).items()
        if key not in HARNESS_ONLY
    }
    assert [block.text for block in combined.content] == [block.text for block in direct.content]


@REVISIONS
async def test_a_charts_refusal_to_a_view_host_is_the_charts_own(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """presentation-mcp answers an MCP Apps host's refused write with a notice view in
    `structuredContent`; `chart` reads the refusal from its envelope and answers it as
    its own, naming no child tool and saying the chart may be stored."""

    class _Refusing(_drawing_platform()):
        @override
        async def create_component(self, **_: Any) -> Refusal:  # ty: ignore[invalid-method-override]
            return Refusal(
                error="transient_unavailable",
                retry=RetryMode.RETRY_AFTER_DELAY,
                detail="The platform call failed before a response arrived.",
            )

    monkeypatch.setattr(server, "PlatformAssembler", _Refusing)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    arguments = {"frame_ref": _DRAWN_FRAME, "title": "Aid"}

    async with running_lifespan(app):
        transport = mounted_mcp_transport(app, COMBINED, token=TOKEN)
        async with Client(transport, mode=mode, extensions=_APPS_HOST) as client:
            charted = await client.call_tool("chart", arguments, raise_on_error=False)

    assert charted.is_error is True
    envelope = envelope_of(charted)
    assert (envelope["code"], envelope["fix"]["tool"]) == ("transient_unavailable", "chart")
    assert (envelope["retry_mode"], envelope.get("retry_after_s")) == ("retry_after_delay", None)
    assert charted.structured_content is None
    refused = public_message(
        "write_component",
        "transient_unavailable",
        name="chart",
        mode=RetryMode.RETRY_AFTER_DELAY,
    )
    assert _refusal_of(charted)["message"] == f"{refused} {MAYBE_STORED}"
    texts = [block.text for block in charted.content if isinstance(block, mt.TextContent)]
    assert not re.search(r"\bwrite_component\b", "\n".join(texts))


@REVISIONS
async def test_a_view_tools_refusal_reaches_a_client_without_its_view(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """A refusal reaches a client with no `structuredContent`, a view tool's notice view
    included, its text as the child wrote it, and its envelope in `_meta`: the child's
    `structuredContent` envelope under the entry the child's `_meta` states
    (`harness.public_mcp.server.admission.envelope_in_meta`)."""
    _also_serve(monkeypatch, "write_component")
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    arguments = {"intent": {"title": "Aid"}, "component_id": "cmp_9"}

    async with running_lifespan(app):
        direct, combined = await _through_each(
            app, mounted_mcp_transport, mode=mode, arguments=arguments
        )

    assert combined.is_error is True
    assert direct.structured_content is not None
    assert combined.structured_content is None
    assert combined.content == direct.content
    served, written = _without_server_info(combined.meta), _without_server_info(direct.meta)
    assert served[REFUSAL_META_KEY] == {
        **direct.structured_content,
        **written[REFUSAL_META_KEY],
    }
    assert {k: v for k, v in served.items() if k != REFUSAL_META_KEY} == {
        k: v for k, v in written.items() if k != REFUSAL_META_KEY
    }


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
    uris = (server.renderer_page_uri(), "ui://presentation-mcp/renderer-0.html")

    async with running_lifespan(app):
        async with Client(DIRECT[2], mode=mode) as client:
            [direct] = await client.read_resource(uris[0])
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client:
            hinted = await client.read_resource_mcp(uris[0])
        caplog.clear()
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
    # Each surface's page re-reads a component with the tool that surface lists.
    assert _reread_of(direct) == theme.OWN_REREAD
    assert [_reread_of(content) for content in read] == [server.PUBLIC_REREAD] * 2
    # The child's cache hint on the current URI reaches clients through the parent on
    # 2026-07-28. A 2025-11-25 result carries no hint, so the client reads the defaults.
    hint = (server.RENDERER_TTL_MS, "public") if mode != "legacy" else (0, "private")
    assert (hinted.ttl_ms, hinted.cache_scope) == hint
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


def _reread_of(content: Any) -> dict[str, Any]:
    """The re-read call the renderer page `content` holds names, from its config."""
    text = content.text if isinstance(content, mt.TextResourceContents) else content
    config = re.search(r"const DFO = (\{.*?\});\n", text)
    assert config is not None
    return json.loads(config.group(1))["reread"]


def _pin(result: Any) -> tuple[str, int]:
    """The component id and revision a chart's or component read's `_meta` names, as
    `view_hydration.js` reads them."""
    pin = (result.meta or {})[COMPONENT_META_KEY]
    return pin["component_id"], pin["revision"]


async def test_a_chart_drawn_through_mcp_is_read_again_through_describe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A view drawn by `/mcp`'s `chart` re-reads its component with `PUBLIC_REREAD`, a
    call to a public tool its schema admits, and the answer carries the view's shell in
    `_meta` alone, since `describe` declares no view."""
    view = {
        "dimensions": [
            {"name": "stat_var", "values": ["dcid:Oda"], "total_count": 1},
            {"name": "financingProvider", "values": ["country/DEU"], "total_count": 1},
        ],
        "coverage": ["2015", "2024"],
        "series_count": 1,
    }

    class _Platform(recorded_release_platform()):
        async def get_frame_view(self, **_: Any) -> dict[str, Any]:
            return view

        @override
        async def get_component(self, *, component_id: str, revision: int | None) -> dict[str, Any]:
            return {
                "component_id": component_id,
                "revision": revision,
                "intent": {"type": "line_chart"},
                "resolved_payload": resolved_revision(
                    "line_chart", component_id=component_id, revision=revision or 1
                ),
            }

    monkeypatch.setattr(server, "PlatformAssembler", _Platform)
    frame = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "2" * 32}
    reread = server.PUBLIC_REREAD

    async with Client(
        build_combined_mcp(settings=Settings(mcp_api_token=TOKEN)), extensions=_APPS_HOST
    ) as client:
        charted = await client.call_tool(
            "chart", {"frame_ref": frame, "recipe": "trend"}, raise_on_error=False
        )
        component_id, revision = _pin(charted)
        arguments = {reread["id"]: component_id, "revision": revision, **reread["extra"]}
        read = await client.call_tool(reread["tool"], arguments, raise_on_error=False)

    assert charted.is_error is False, charted.content
    assert reread["tool"] in PUBLIC_TOOLS
    assert schema_problems(DESCRIBE_SCHEMA, arguments, prefix="") == []
    assert read.is_error is False, read.content
    assert read.structured_content is None
    assert isinstance((read.meta or {})[VIEW_SHELL_META_KEY]["view"], dict)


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
async def test_an_outside_client_cannot_call_a_harness_only_tool(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """data-mcp itself serves `resolve_definition`, posting the edit to dfo-apis' route
    5 and refusing in its envelope what route 5 refuses; the combined server refuses
    the same call as a tool it does not serve, with nothing sent to dfo-apis."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    arguments = {"spec_id": "spec_" + "0" * 32, "clear": ["roles.recipient"]}
    posted: list[str] = []

    def route5(request: httpx2.Request) -> httpx2.Response:
        posted.append(request.url.path)
        return problem_response("request_invalid", pointer="/base")

    async with running_lifespan(app):
        client_holder.set_client(
            UpstreamClient(
                settings=DataMcpSettings(),
                transport=StubTransport(route5, apis=DataMcpSettings().dfo_apis_url),
            )
        )
        results = []
        try:
            for path in (DIRECT[0], COMBINED):
                async with Client(_reach(app, mounted_mcp_transport, path), mode=mode) as client:
                    assert client.protocol_version == revision
                    results.append(
                        await client.call_tool(
                            "resolve_definition", arguments, raise_on_error=False
                        )
                    )
        finally:
            client_holder.set_client(None)
    direct, combined = results

    assert posted == ["/v2/datasets"]
    assert envelope_of(direct)["code"] == "request_invalid"
    assert envelope_of(direct)["fix"]["tool"] == "resolve_definition"
    assert envelope_of(combined)["code"] == "tool_not_found"
    assert "resolve_definition" not in envelope_of(combined)["fix"]["tools"]


@REVISIONS
async def test_arguments_that_fail_the_input_schema_refuse_in_the_envelope(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """data-mcp itself keeps fastmcp's bare validation text."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    arguments = {"format": "csv"}  # `frame_ref` is required

    async with running_lifespan(app):
        results = []
        for path in (DIRECT[0], COMBINED):
            async with Client(_reach(app, mounted_mcp_transport, path), mode=mode) as client:
                assert client.protocol_version == revision
                results.append(
                    await client.call_tool("download_data", arguments, raise_on_error=False)
                )
    direct, combined = results

    assert direct.is_error is True
    assert '"code"' not in direct.content[0].text
    assert combined.is_error is True
    assert combined.content[0].text.startswith(
        "The arguments to download_data do not match its input schema: "
    )
    envelope = envelope_of(combined)
    assert (envelope["code"], envelope["retry_mode"]) == ("request_invalid", "correct_and_retry")
    assert envelope["fix"]["tool"] == "download_data"
    assert [problem.split(":")[0] for problem in envelope["fix"]["problems"]] == ["frame_ref"]
    download_data = await data_server.mcp.get_tool("download_data")
    assert download_data is not None
    assert envelope["fix"]["accepted"] == list(download_data.parameters["properties"])


async def test_a_search_part_carrying_operations_is_refused_before_search_runs(
    exported_spans: InMemorySpanExporter,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """The listed search schema offers no `operations`, and a caller that sends one
    in a part is told which key to drop, with nothing sent to dfo-apis. The call's span
    still records the keys and the operation's verb."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    paths: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        return httpx2.Response(404, json={})

    part = {
        "variable": "aid",
        "operations": [{"verb": "rank", "phrase": "top 5"}],
        "jane_doe_passport": 1,
    }

    async with running_lifespan(app):
        client_holder.set_client(
            UpstreamClient(
                settings=DataMcpSettings(),
                transport=StubTransport(handler, apis=DataMcpSettings().dfo_apis_url),
            )
        )
        try:
            async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client:
                listed = {tool.name: tool for tool in await client.list_tools()}
                result = await client.call_tool("search", {"parts": [part]}, raise_on_error=False)
        finally:
            client_holder.set_client(None)

    assert "operations" not in json.dumps(listed["search"].input_schema)
    assert result.is_error is True
    envelope = envelope_of(result)
    assert (envelope["code"], envelope["retry_mode"]) == ("request_invalid", "correct_and_retry")
    assert envelope["fix"]["tool"] == "search"
    assert "parts.0.operations: Extra inputs are not permitted" in envelope["fix"]["problems"]
    assert "/v2/search/resolve" not in paths
    (span,) = [
        span
        for span in exported_spans.get_finished_spans()
        if span.kind is SpanKind.SERVER
        and span.attributes is not None
        and span.attributes.get("gen_ai.tool.name") == "search"
        and span.attributes.get("mcp.method.name") == "tools/call"
    ]
    assert span.attributes is not None
    assert {k: v for k, v in span.attributes.items() if k.startswith("dfo.search.")} == {
        "dfo.search.argument_keys": ("parts",),
        "dfo.search.part_keys": ("?,operations,variable",),
        "dfo.search.operation_verbs": ("rank",),
        "dfo.search.operation_overs": ("none",),
    }


@REVISIONS
async def test_an_operation_outside_the_enum_names_the_values_it_takes(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """A value outside an enum names the values it takes, and a caller's long value
    or tool name is cut in the text it is quoted in."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
    ):
        assert client.protocol_version == revision
        product = await client.call_tool(
            "download_data", {"frame_ref": UNHELD_FRAME, "format": "product"}, raise_on_error=False
        )
        long_format = await client.call_tool(
            "download_data", {"frame_ref": UNHELD_FRAME, "format": "x" * 5000}, raise_on_error=False
        )
        long_name = await client.call_tool("x" * 5000, {}, raise_on_error=False)

    assert envelope_of(product)["code"] == "request_invalid"
    assert envelope_of(product)["fix"]["problems"] == [
        "format: must be one of csv, xlsx, parquet, not 'product'"
    ]
    assert "...(truncated)" in long_format.content[0].text
    assert "...(truncated)" in long_name.content[0].text


@REVISIONS
@pytest.mark.parametrize(
    ("name", "fix"),
    [
        ("get_skill", {"tool": "get_methodology", "argument": "skill_id"}),
        ("get_skill_file", {"tool": "get_methodology", "argument": "path"}),
        ("rank", {"tool": "run_steps", "op": "rank"}),
        ("growth", {"tool": "run_steps", "op": "growth"}),
        ("write_component", {"tool": "chart"}),
        ("describe_frame", {"tool": "describe", "argument": "ref"}),
        ("describe_component", {"tool": "describe", "argument": "ref"}),
        ("sources", {"tool": "describe", "argument": "ref"}),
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
    assert envelope_of(result) == {
        "code": "tool_not_found",
        "retry_mode": "correct_and_retry",
        "fix": fix,
    }
    assert result.content[0].text.startswith(f"No tool is named {name!r}. Call {fix['tool']} ")


async def _public_list(monkeypatch: pytest.MonkeyPatch) -> list[mt.Tool]:
    """The combined server's `tools/list`, presentation-mcp's tools assembled from
    `RECORDED_RELEASE`."""
    monkeypatch.setattr(server, "PlatformAssembler", recorded_release_platform())
    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        return await client.list_tools()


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


# The harness's tools and arguments, and the tools the merged ones replaced, none of
# which an outside client can use.
_HARNESS_NAMES = re.compile(
    r"\b(place_types|rolling|anchor_key|resolve_anchor|sum_of|quotient_of|get_skill|get_skill_file)\b"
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
    """Records each call's arguments as they reach it, and answers without running the
    tool: innermost on a parent, the arguments it forwards to a child, and outermost
    on a child, the arguments the child is sent."""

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
        await client.call_tool("get_methodology", {"skill_id": "oda"})
        await client.call_tool("get_data", arguments)

    assert forwarded.arguments == [{"skill_id": "oda"}, {**arguments, "place_types": True}]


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
async def test_a_step_refuses_a_hidden_argument_and_overwrites_a_forced_one(
    sent: dict[str, Any],
    forwarded_as: dict[str, Any] | None,
    refused: str | None,
) -> None:
    """`run_steps` calls a verb as a public call does (`ChildExecutor`). A forced
    argument is accepted with the forced value written over it. A hidden one the
    public form does not force is refused as unknown before the child's schema reads
    it, and the call never runs."""
    forwarded = _ForwardedArguments()
    analysis_server.mcp.middleware.insert(0, forwarded)
    try:
        result = await ChildExecutor(servers=CHILDREN).call("growth", sent)
    finally:
        analysis_server.mcp.middleware.remove(forwarded)

    if refused is None:
        assert result.ok
        assert forwarded.arguments == [forwarded_as]
        return
    assert result.child is not None
    assert (result.child.code, result.child.retry_mode, result.child.argument) == (
        "request_invalid",
        "correct_and_retry",
        refused,
    )
    assert forwarded.arguments == []


async def test_mcp_refuses_the_vouched_rolling_argument() -> None:
    """`/mcp` builds its executor under the public profile, so `rolling` reaches no
    child through it: a call naming the verb refuses `request_invalid`, a
    `run_steps` step refuses it against the op's schema, and only the step the schema
    admits reaches the child, with the public form's forced arguments."""
    forwarded = _ForwardedArguments()
    analysis_server.mcp.middleware.insert(0, forwarded)
    admitted = {**_GROWTH, "window_end": "2020"}
    rolling = {**admitted, "rolling": {"x": 1}}
    try:
        async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
            direct = await client.call_tool("growth", rolling, raise_on_error=False)
            step = await client.call_tool(
                "run_steps", _one_step("growth", rolling), raise_on_error=False
            )
            await client.call_tool("run_steps", _one_step("growth", admitted), raise_on_error=False)
    finally:
        analysis_server.mcp.middleware.remove(forwarded)

    assert envelope_of(direct)["code"] == "request_invalid"
    assert envelope_of(direct)["fix"]["tool"] == "growth"
    assert envelope_of(step)["code"] == "steps_invalid"
    assert [(p["step"], p["field"]) for p in envelope_of(step)["fix"]["problems"]] == [
        ("s", "args.rolling")
    ]
    assert forwarded.arguments == [{**admitted, FOLLOWS_TREE: True, "rebuild_lost_frames": True}]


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
    raised = middleware.ValidationError("refused")
    raised.__cause__ = caught.value

    (problem,) = middleware._problems(raised, {})

    assert len(problem) < 300


def _rebuilt_pair(lost: dict[str, str]) -> dict[str, str]:
    """The pair `_losing_platform` builds `lost` again as."""
    return {**lost, "content_version": lost["content_version"][:-32] + "9" * 32}


def _losing_platform(
    requests: list[httpx2.Request], lost: dict[str, str], *, status: int, retryable: bool
) -> Callable[..., PlatformAssembler]:
    """A factory for `presentation_mcp.assembler.client.PlatformAssembler` over a platform that
    serves `STUB_RELEASE`, refuses `lost` as `frame_unavailable` with `status` and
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
            return httpx2.Response(200, json=STUB_RELEASE)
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
            settings=settings,
            auth=auth,
            transport=StubTransport(handler, apis=settings.dfo_apis_url),
        )

    return factory


class _CardUnits:
    """dfo-apis's components door as `presentation_api.doors.components` answers a create:
    a new write token mints a component and spends one card unit; a token it holds,
    sent with the same request, replays the first reply and spends none."""

    def __init__(self) -> None:
        self.tokens: list[str] = []
        self.minted: dict[str, tuple[Any, dict[str, Any]]] = {}

    @property
    def spent(self) -> int:
        return len(self.minted)

    def answer(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/presentation/release":
            return httpx2.Response(200, json=STUB_RELEASE)
        body = json.loads(request.content)
        token = body["write_token"]
        self.tokens.append(token)
        if token in self.minted:
            sent, reply = self.minted[token]
            if sent != body["intent"]:
                return httpx2.Response(400, json={"code": "request_invalid", "detail": "reused"})
            return httpx2.Response(200, json=reply)
        component_id = f"cmp_{len(self.minted) + 1}"
        reply = {
            "component_id": component_id,
            "revision": 1,
            "fact_summary": {},
            "resolved_payload": resolved_revision(
                "line_chart", component_id=component_id, revision=1
            ),
            "write_token": token,
        }
        self.minted[token] = (body["intent"], reply)
        return httpx2.Response(201, json=reply)


def _card_unit_platform(units: _CardUnits) -> Callable[..., PlatformAssembler]:
    """A factory for `PlatformAssembler` over `units`, describing `_DRAWN_FRAME` as
    `_drawing_platform` does."""
    view = {
        "dimensions": [
            {"name": "stat_var", "values": ["dcid:Oda"], "total_count": 1},
            {"name": "financingProvider", "values": ["country/DEU"], "total_count": 1},
        ],
        "coverage": ["2015", "2024"],
        "series_count": 1,
    }

    class _Viewing(PlatformAssembler):
        @override
        async def get_frame_view(self, **_: Any) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
            return view

    def factory(*, settings: Any, auth: Any = None) -> PlatformAssembler:
        return _Viewing(
            settings=settings,
            auth=auth,
            transport=StubTransport(units.answer, apis=settings.dfo_apis_url),
        )

    return factory


_DRAWN_CHART = {"frame_ref": _DRAWN_FRAME, "recipe": "trend", "title": "Aid from Germany"}


async def _store_native_drawn_frame() -> None:
    frame = Frame.build(
        role_keys=["financingProvider"],
        rows=[
            {
                "stat_var": "dcid:Oda",
                "financingProvider": "country/DEU",
                "time_period": period,
                "value": value,
            }
            for period, value in [("2015", 1.0), ("2024", 2.0)]
        ],
    )
    trace = MaterialisationTrace(
        upstream_trace={},
        dataset_content_version=_DRAWN_FRAME["content_version"],
        v2_version=True,
        **_DRAWN_FRAME,
    )
    await get_frame_store().put(FrameRef(**_DRAWN_FRAME), frame=frame, trace=trace, writer="")


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("chart", _DRAWN_CHART), ("run_steps", _one_step("chart", _DRAWN_CHART))],
    ids=["chart", "run_steps chart step"],
)
async def test_two_identical_public_charts_are_one_component_and_one_card_unit(
    tool: str, arguments: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A public create keys its write token on the body it posts
    (`presentation_mcp.server.PUBLIC_SHAPES` forces `content_keyed`), so the same call
    sent twice posts one token, dfo-apis replays the first create, and both answers name
    one `cmp_` id at revision 1 for one card unit. Neither names the token."""
    units = _CardUnits()
    monkeypatch.setattr(server, "PlatformAssembler", _card_unit_platform(units))

    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        frame = FrameRef(**_DRAWN_FRAME)
        await get_frame_store().put_mint_record(MintRecord(frame=frame, dataset=frame, options={}))
        results = [await client.call_tool(tool, arguments, raise_on_error=False) for _ in range(2)]

    texts = [
        "\n".join(b.text for b in result.content if isinstance(b, mt.TextContent))
        for result in results
    ]
    assert [result.is_error for result in results] == [False, False], texts
    assert len(units.tokens) == 2
    assert len(set(units.tokens)) == 1
    assert units.spent == 1
    assert [re.findall(r"\bcmp_\w+", text)[:1] for text in texts] == [["cmp_1"], ["cmp_1"]]
    assert all("revision 1" in text or tool == "run_steps" for text in texts), texts
    for result, text in zip(results, texts, strict=True):
        assert units.tokens[0] not in text
        assert "cmw_" not in text
        assert "cmw_" not in json.dumps([result.meta, result.structured_content])


class _NativeComponents(_CardUnits):
    """dfo-apis's `/v2/components` door: a create whose caller, `Idempotency-Key` and body
    it holds replays the component it stored for them, and the drawing of each component,
    the one read that serves its chart (`drawings`, by path)."""

    def __init__(self) -> None:
        super().__init__()
        self.drawings: dict[str, dict[str, Any]] = {}

    @override
    def answer(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET" and request.url.path in self.drawings:
            return httpx2.Response(200, json=self.drawings[request.url.path])
        if request.url.path == "/internal/presentation/catalogue":
            return httpx2.Response(200, json=json.loads(RECORDED_RELEASE.read_text()))
        assert (request.method, request.url.path) == ("POST", "/v2/components")
        body = json.loads(request.content)
        check_body("ComponentCreateRequest", body)
        assert body["source"] == {
            "dataset": _DRAWN_FRAME["spec_id"],
            "version": _DRAWN_FRAME["content_version"],
        }
        token = check_header("IdempotencyKey", request)
        self.tokens.append(token)
        key = "\n".join((request.headers.get("x-dfo-caller", ""), token, request.content.decode()))
        replayed = key in self.minted
        if not replayed:
            component_id = f"comp_{len(self.minted) + 1:026d}"
            drawn = resolved_revision("line_chart", component_id=component_id, revision=1)
            intent = {"select": {}}
            chart = {
                "catalog_version": drawn["catalog_version"],
                "stored_intent": intent,
                "resolved_payload": drawn,
                "fact_summary": {},
                "period_mode": None,
                "period_start": None,
                "period_end": None,
                "period_grain": None,
                "latest_periods": None,
            }
            select = {"intent": intent}
            self.minted[key] = (None, component(component_id, kind="line", select=select))
            path = f"/internal/presentation/components/{component_id}/drawing"
            self.drawings[path] = component(
                component_id,
                kind="line",
                schema="ComponentDrawing",
                select=select,
                payload={"chart": chart, "rows": []},
            )
        stored = self.minted[key][1]
        headers = {
            "etag": '"0000000000000001"',
            "location": f"/v2/components/{stored['id']}",
        }
        return httpx2.Response(200 if replayed else 201, json=stored, headers=headers)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("chart", _DRAWN_CHART), ("run_steps", _one_step("chart", _DRAWN_CHART))],
    ids=["chart", "run_steps chart step"],
)
async def test_two_identical_public_charts_are_one_native_component(
    tool: str, arguments: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `V2_COMPONENTS_ENABLED` the public chart is a native component: the same call
    names one `comp_` id, and the public schema and answer carry no write token."""
    units = _NativeComponents()
    monkeypatch.setenv("V2_COMPONENTS_ENABLED", "true")
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "principal-secret")
    monkeypatch.setattr(server, "PlatformAssembler", _card_unit_platform(units))
    with only_v2_apis_requests() as paths:
        async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
            listed = {t.name: t for t in await client.list_tools()}
            await _store_native_drawn_frame()
            results = [
                await client.call_tool(tool, arguments, raise_on_error=False) for _ in range(2)
            ]

    assert paths.count("/v2/components") == 2
    schema = listed["chart"].input_schema["properties"]
    assert not {"component_id", "write_token"} & set(schema)
    component_id = f"comp_{1:026d}"
    key, repeated = units.tokens
    assert key == repeated
    assert units.spent == 1
    for result in results:
        text = "\n".join(b.text for b in result.content if isinstance(b, mt.TextContent))
        assert not result.is_error, text
        assert f"`{component_id}`" in text
        served = json.dumps([text, result.meta, result.structured_content])
        assert "write_token" not in served
        assert key not in served


class _RefusedCredential(_CardUnits):
    """dfo-apis refusing this server's credential on `/v2/components` under `code`."""

    def __init__(self, code: str) -> None:
        super().__init__()
        self.code = code
        self.requests: list[httpx2.Request] = []

    @override
    def answer(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/internal/presentation/catalogue":
            return httpx2.Response(200, json=json.loads(RECORDED_RELEASE.read_text()))
        assert (request.method, request.url.path) == ("POST", "/v2/components")
        self.requests.append(request)
        return problem_response(self.code, detail="No credential.")


@pytest.mark.parametrize("code", ["unauthenticated", "invalid_api_key"])
async def test_a_public_chart_asks_for_no_correction_of_a_refused_credential(
    code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The contract's action is `fix`, and no argument of the call mends the credential,
    which is the server's, so the platform's code is kept as `upstream_code`."""
    credential = "Bearer fixture-platform-credential"

    async def auth() -> dict[str, str]:
        return {"Authorization": credential}

    units = _RefusedCredential(code)
    monkeypatch.setenv("V2_COMPONENTS_ENABLED", "true")
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "principal-secret")
    monkeypatch.setattr(server, "apis_auth_provider", lambda **_: auth)
    monkeypatch.setattr(server, "PlatformAssembler", _card_unit_platform(units))
    with only_v2_apis_requests() as paths:
        async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
            await _store_native_drawn_frame()
            result = await client.call_tool("chart", _DRAWN_CHART, raise_on_error=False)

    assert paths.count("/v2/components") == 1
    (request,) = units.requests
    assert request.headers[TOKEN_HEADER] == credential
    assert "Authorization" not in request.headers
    assert result.is_error
    refusal = result.meta[REFUSAL_META_KEY]
    assert (refusal["code"], refusal["retry_mode"]) == ("internal_error", "do_not_retry")
    assert refusal["upstream_code"] == code


async def test_only_a_public_write_is_keyed_on_its_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same create sent twice through the public path (`ChildExecutor`, which applies
    `PublicShape.forced`) spends one card unit; sent twice to presentation-mcp directly,
    as Studio sends it, it draws a random token each time and spends two."""
    units = _CardUnits()
    monkeypatch.setattr(server, "PlatformAssembler", _card_unit_platform(units))
    intent = {**LINE_CHART_INTENT, "frame_ref": _DRAWN_FRAME}

    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))):
        frame = FrameRef(**_DRAWN_FRAME)
        await get_frame_store().put_mint_record(MintRecord(frame=frame, dataset=frame, options={}))
        for _ in range(2):
            written = await ChildExecutor(servers=CHILDREN).call(
                "write_component", {"intent": intent}
            )
            assert written.ok, written.text
        public = units.spent
        for _ in range(2):
            await server.mcp.call_tool("write_component", {"intent": intent})

    assert public == 1
    assert units.spent == 3


def _lost_frame_arguments(name: str, lost: dict[str, str]) -> dict[str, Any]:
    if name == "describe_frame":
        return {"frame_ref": lost}
    return {"intent": {**LINE_CHART_INTENT, "frame_ref": lost}}


# The version 1 definitions `search` stores: one dfo-apis' recorded answer imports
# (`testkit.harness.data_mcp_definitions.recorded_import`), and one its importer
# refuses (422 `no_family`).
_FIXTURES = Path(__file__).parents[1] / "fixtures"
_SEARCHED_IDENTITY: dict[str, Any] = json.loads(
    (_FIXTURES / "agents/dac2a_inclusive_spec_block.json").read_text()
)["definition"]["identity"]
_SEARCHED_SPEC = spec_id_for(canonicalize(_SEARCHED_IDENTITY))
_REFUSED_BLOCK: dict[str, Any] = json.loads(
    (_FIXTURES / "turn/family_spec_blocks.json").read_text()
)["unemployment_rate_by_sex_spain"]["parts"][0]["candidates"]["specs"][1]
_REFUSED_IDENTITY: dict[str, Any] = _REFUSED_BLOCK["definition"]["identity"]
_REFUSED_SPEC = spec_id_for(canonicalize(_REFUSED_IDENTITY))
_BARE_CALLS: dict[str, tuple[dict[str, Any], str]] = {
    # The imported id names a `/v2` dataset, which the verb reads before it refuses.
    "aggregate": (
        {"frame_ref": {"spec_id": _SEARCHED_SPEC}, "aggregation": "sum"},
        "/v2/datasets/",
    ),
    "describe_frame": ({"frame_ref": {"spec_id": _SEARCHED_SPEC}}, "/v2/datasets/"),
}


async def _no_token() -> dict[str, str]:
    return {}


async def _call_public(client: Client, name: str, arguments: dict[str, Any]) -> Any:
    """`name` called as an outside client reaches it: on `/mcp/` when the parent lists
    it, else as a `run_steps` or `chart` step sends it, through `ChildExecutor`."""
    if name in PUBLIC_TOOLS:
        return await client.call_tool(name, arguments, raise_on_error=False)
    return await ChildExecutor(servers=CHILDREN).call(name, arguments)


@asynccontextmanager
async def _bare_call_client(
    handler: Callable[[httpx2.Request], httpx2.Response],
    monkeypatch: pytest.MonkeyPatch,
    search: SearchStub | None = None,
) -> AsyncIterator[Client]:
    """A client of the combined server whose three upstream clients answer through
    `handler`, with the release answered, `_SEARCHED_SPEC` and `_REFUSED_SPEC` as `search`
    stores them, and `search` as the process's dfo-apis `/v2` client, a `SearchStub`
    answering dfo-apis' recorded imports by default."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/internal/presentation/catalogue":
            return httpx2.Response(200, json=json.loads(RECORDED_RELEASE.read_text()))
        return handler(request)

    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "principal-secret")
    middleware._imported.clear()
    transport = StubTransport(answer, apis=PresentationSettings().dfo_apis_url)
    monkeypatch.setattr(
        server,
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
                    spec_id=spec_id, schema_version=1, canonical_bytes=canonicalize(identity)
                )
                for spec_id, identity in (
                    (_SEARCHED_SPEC, _SEARCHED_IDENTITY),
                    (_REFUSED_SPEC, _REFUSED_IDENTITY),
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
        apis = LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(search or SearchStub(), apis="http://apis.test"),
            max_attempts=1,
        )
        async with record_lookup_swapped(apis):
            yield client


def _dataset_or_empty(request: httpx2.Request) -> httpx2.Response:
    """Route 6's dataset for the id `request` reads, and an empty object for any other
    route."""
    dataset_id = request.url.path.removeprefix("/v2/datasets/")
    found = dataset_id != request.url.path
    return httpx2.Response(200, json=v2_dataset(dataset_id, definition=made()) if found else {})


def test_dataset_stub_returns_the_requested_v2_identity() -> None:
    dataset_id = "spec_" + "a" * 32
    response = _dataset_or_empty(
        httpx2.Request("GET", f"https://apis.test/v2/datasets/{dataset_id}")
    )
    assert response.status_code == 200
    assert response.json()["id"] == dataset_id


def _names(request: httpx2.Request) -> str:
    """Everything `request` sends that can name a dataset: its URL and its body."""
    return f"{request.url} {request.content.decode()}"


@pytest.mark.parametrize("name", _BARE_CALLS)
async def test_a_bare_version_1_spec_runs_on_the_v2_dataset_dfo_apis_imports_it_to(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `spec_` id fresh from `search` is a version 1 id; route 5 imports its stored
    definition, and the call reads the `/v2` dataset."""
    arguments, path = _BARE_CALLS[name]
    requests: list[httpx2.Request] = []
    search = SearchStub()

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return _dataset_or_empty(request)

    async with _bare_call_client(handler, monkeypatch, search) as client:
        await _call_public(client, name, arguments)

    imported = recorded_import(_SEARCHED_IDENTITY)
    assert isinstance(imported, StubDataset)
    assert search.imported == [_SEARCHED_SPEC]
    assert search.edited() == [{"import": _SEARCHED_IDENTITY}]
    called, *_ = requests
    assert called.url.path.startswith(path)
    assert imported.id in _names(called)
    assert all(_SEARCHED_SPEC not in _names(request) for request in requests)


async def test_a_spec_dfo_apis_importer_refuses_refuses_in_the_calling_tools_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json={})

    arguments = {"frame_ref": {"spec_id": _REFUSED_SPEC}, "aggregation": "sum"}
    async with _bare_call_client(handler, monkeypatch) as client:
        result = await _call_public(client, "aggregate", arguments)

    envelope = envelope_of(result)
    assert (envelope["code"], envelope["fix"]["tool"]) == ("upstream_error", "aggregate")
    assert envelope["retry_mode"] == RetryMode.DO_NOT_RETRY.value
    assert requests == []


# A call to each of `/mcp`'s own tools, and to download_data, that passes
# `_SEARCHED_SPEC` alone where the tool's own checks refuse it, and to a child tool
# `/mcp` does not list, with the code each answers and the tool its `fix.tool` names,
# none for an unlisted name or for download_data, whose fix names the argument.
_OWN_TOOL_BARE_CALLS: dict[str, tuple[dict[str, Any], str, str | None]] = {
    "chart": (
        {"frame_ref": {"spec_id": _SEARCHED_SPEC}, "recipe": "trend"},
        "frame_ref_incomplete",
        "chart",
    ),
    "describe": (
        {"ref": "country/KEN", "frame_ref": {"spec_id": _SEARCHED_SPEC}},
        "request_invalid",
        "describe",
    ),
    "run_steps": (
        {
            "steps": [{"id": "a", "op": "rank", "args": {"rank_by": ["financingProvider"]}}],
            "frame_ref": {"spec_id": _SEARCHED_SPEC},
        },
        "steps_invalid",
        "run_steps",
    ),
    # download_data writes nothing: a bare id refuses before any route 5 import.
    "download_data": (
        {"frame_ref": {"spec_id": _SEARCHED_SPEC}},
        "frame_ref_incomplete",
        None,
    ),
    "rank": (
        {"frame_ref": {"spec_id": _SEARCHED_SPEC}, "rank_by": ["financingProvider"]},
        "tool_not_found",
        "run_steps",
    ),
}


@pytest.mark.parametrize("name", _OWN_TOOL_BARE_CALLS)
async def test_mcps_own_tools_check_a_bare_spec_before_any_import(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`chart`, `describe`, `run_steps` and `download_data` refuse a call their checks
    refuse in their own name, and a name `/mcp` no longer lists refuses `tool_not_found`
    naming the call that does its work, each importing nothing."""
    arguments, code, tool = _OWN_TOOL_BARE_CALLS[name]
    requests: list[httpx2.Request] = []
    search = SearchStub()

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return _dataset_or_empty(request)

    async with _bare_call_client(handler, monkeypatch, search) as client:
        result = await client.call_tool(name, arguments, raise_on_error=False)

    envelope = envelope_of(result)
    assert (envelope["code"], envelope["fix"].get("tool")) == (code, tool)
    assert (requests, search.imported, search.edited()) == ([], [], [])


@pytest.mark.parametrize("installed", [True, False], ids=["5xx", "no-client"])
async def test_an_import_dfo_apis_did_not_answer_refuses_the_call_to_retry(
    installed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The version 1 id runs nowhere: the call is refused `service_unavailable`, to retry."""
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json={})

    search = SearchStub(
        imports={_SEARCHED_SPEC: problem(503, "service_unavailable", "retry", "busy")}
    )
    arguments, _ = _BARE_CALLS["aggregate"]
    async with _bare_call_client(handler, monkeypatch, search) as client:
        if not installed:
            set_record_lookup(None)
        result = await _call_public(client, "aggregate", arguments)

    envelope = envelope_of(result)
    assert envelope["code"] == "service_unavailable"
    assert envelope["retry_mode"] == RetryMode.RETRY_AFTER_DELAY.value
    assert requests == []


async def test_each_bare_id_imports_once_in_a_process(monkeypatch: pytest.MonkeyPatch) -> None:
    search = SearchStub()

    arguments = {
        "frame_ref": {"spec_id": _SEARCHED_SPEC},
        "right_frame_ref": {"spec_id": _SEARCHED_SPEC},
    }
    async with _bare_call_client(_dataset_or_empty, monkeypatch, search) as client:
        await _call_public(client, "compare", arguments)
        await _call_public(client, "compare", arguments)

    assert search.imported == [_SEARCHED_SPEC]


@pytest.mark.parametrize("store_reads", [True, False], ids=["v2-or-unheld", "store-down"])
async def test_a_spec_this_service_cannot_read_is_left_for_dfo_apis_to_answer(
    store_reads: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An id the definition store does not hold, a `/v2` dataset's among them, runs as
    sent."""
    requests: list[httpx2.Request] = []
    search = SearchStub()

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.url.path.startswith("/v2/datasets/"):
            return problem_response("dataset_unknown")
        return httpx2.Response(
            404, json={"code": "spec_not_found", "detail": "unknown", "retryable": False}
        )

    async def store_down(*_: object, **__: object) -> None:
        raise DefinitionStoreUnavailable("down")

    if not store_reads:
        monkeypatch.setattr(InMemoryDefinitionStore, "get", store_down)
    async with _bare_call_client(handler, monkeypatch, search) as client:
        result = await _call_public(
            client, "aggregate", {"frame_ref": {"spec_id": _BARE_UNSTORED}, "aggregation": "sum"}
        )

    # dfo-apis serves no `/v2` dataset under the id, so it goes to the runner as a Spec.
    assert [request.url.path for request in requests] == [
        f"/v2/datasets/{_BARE_UNSTORED}",
        "/api/datasets/analysis",
    ]
    assert _BARE_UNSTORED in _names(requests[-1])
    assert search.imported == []
    assert envelope_of(result)["code"] == "frame_not_held"


@pytest.mark.parametrize("name", ["describe_frame", "write_component"])
@pytest.mark.parametrize("retryable", [False, True], ids=["lost", "expired"])
@pytest.mark.parametrize(
    ("lost", "calls"),
    [
        # The refused call, then the newest version's read or create. A public create is
        # content-keyed, so it reads the newest version's pair before it creates.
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
    """A public call forces `rebuild_lost_frames`, which the tool's public shape leaves
    out, so a frame the platform no longer holds is built again, a `spec_` frame at its
    newest version and an `ops_` frame by replaying its recipe, and the reply names
    both versions. Studio's call keeps `frame_unavailable`
    (presentation-mcp's `test_the_mount_refuses_a_lost_pair_frame_unavailable`)."""
    requests: list[httpx2.Request] = []
    monkeypatch.setattr(
        server,
        "PlatformAssembler",
        _losing_platform(requests, lost, status=404, retryable=retryable),
    )

    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        if lost is _LOST_SPEC:
            frame = FrameRef(**lost)
            await get_frame_store().put_mint_record(
                MintRecord(frame=frame, dataset=frame, options={})
            )
        result = await _call_public(client, name, _lost_frame_arguments(name, lost))
        served = await server.mcp.get_tool(name)

    assert served is not None
    assert "rebuild_lost_frames" not in public_tool(served).parameters["properties"]
    assert result.ok
    text = "\n".join(block.text for block in result.content if isinstance(block, mt.TextContent))
    assert lost["content_version"] in text
    assert _rebuilt_pair(lost)["content_version"] in text
    keyed_read = name == "write_component" and lost is _LOST_SPEC
    assert len(requests) == calls + keyed_read


@pytest.mark.parametrize("name", ["describe_frame", "write_component"])
@pytest.mark.parametrize("lost", [_LOST_SPEC, _LOST_OPS], ids=["spec_", "ops_"])
async def test_a_public_presentation_call_passes_back_a_503_frame_unavailable(
    name: str, lost: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 503 `frame_unavailable` is a failed read, so the public call refuses it as
    retryable and builds nothing."""
    requests: list[httpx2.Request] = []
    monkeypatch.setattr(
        server,
        "PlatformAssembler",
        _losing_platform(requests, lost, status=503, retryable=True),
    )

    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        result = await _call_public(client, name, _lost_frame_arguments(name, lost))

    envelope = envelope_of(result)
    assert (envelope["code"], envelope["retry_mode"]) == ("frame_unavailable", "retry_after_delay")
    first = requests[0]
    assert all(
        (request.method, request.url.path) == (first.method, first.url.path) for request in requests
    )


async def test_the_public_get_data_lists_the_type_columns_in_place_of_place_types() -> None:
    """data-mcp itself keeps `place_types` for the harness. The public listing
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
    ):
        assert named in description, named
    # Each party kind a filter can read is named as a word.
    for kind in ("party", "residual", "total"):
        assert re.search(rf"\b{kind}\b", description), kind


async def test_no_step_takes_the_harness_rolling_arguments() -> None:
    """analysis-mcp itself keeps `rolling`, `anchor_key`, `rolling_follows_tree`
    and `rebuild_lost_frames` for the harness, and no `run_steps` op schema has any of
    them. A window bound and a `time_period` threshold take a year relative to the
    latest in their place."""
    catalogue = await read_catalogue(CHILDREN, shape=public_tool)
    served = {tool.name: tool for tool in await analysis_server.mcp.list_tools()}

    for name in PUBLIC_VERBS:
        hidden = {FOLLOWS_TREE, "rebuild_lost_frames"}
        if name in ROLLING_ARGUMENT_TOOLS:
            hidden |= {"rolling", "anchor_key"}
        assert set(catalogue.op_schema(name)["properties"]) == (
            set(served[name].parameters["properties"]) - hidden - {"goal"}
        ), name
        assert hidden <= set(served[name].parameters["properties"]), name
    assert {"rolling", "anchor_key"} <= set(served["growth"].parameters["properties"])
    relative = {"anchor": {"const": "latest"}, "offset": {"type": "integer", "maximum": 0}}
    for name, bound in product(("growth", "rank"), ("window_start", "window_end")):
        branches = catalogue.op_schema(name)["properties"][bound]["anyOf"]
        assert [branch.get("properties") for branch in branches] == [None, relative], name
    (threshold,) = [
        item
        for item in catalogue.op_schema("filter")["properties"]["predicates"]["items"]["anyOf"]
        if item["properties"]["kind"].get("const") == "ordered_threshold"
    ]
    assert threshold["properties"]["value"]["anyOf"][-1]["properties"] == relative
    assert catalogue.op_schema("compare")["properties"]["operation"]["enum"] == [
        "difference",
        "sum",
    ]
    assert catalogue.op_schema("share_of")["properties"]["operation"]["enum"] == [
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
    exception. data-mcp itself keeps fastmcp's own text."""

    def explode() -> str:
        raise RuntimeError(_SECRET_FAILURE)

    data_server.mcp.tool(explode)
    _also_serve(monkeypatch, "explode")
    monkeypatch.setattr(refusal_module, "current_trace_id", lambda: _KNOWN_TRACE_ID)
    try:
        app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
        async with running_lifespan(app):
            results = []
            with caplog.at_level(logging.ERROR, logger="harness.combined_mcp"):
                for path in (DIRECT[0], COMBINED):
                    async with Client(_reach(app, mounted_mcp_transport, path)) as client:
                        results.append(await client.call_tool("explode", {}, raise_on_error=False))
    finally:
        data_server.mcp.local_provider.remove_tool("explode")
    direct, combined = results

    assert direct.is_error is True
    assert direct.content[0].text == f"Error calling tool 'explode': {_SECRET_FAILURE}"
    assert combined.is_error is True
    envelope = envelope_of(combined)
    assert envelope == {
        "code": "internal_error",
        "retry_mode": "do_not_retry",
        "fix": {"tool": "explode"},
    }
    message = internal_error_message(subject="explode")
    assert combined.content[0].text == message
    assert combined.structured_content is None
    assert _refusal_of(combined)["message"] == message
    replied = combined.content[0].text + json.dumps(combined.meta)
    assert _KNOWN_TRACE_ID not in replied
    _assert_no_secret(replied)
    _assert_logged_under(caplog, _KNOWN_TRACE_ID)


def test_every_server_writes_the_same_refusal_text_for_the_same_fields() -> None:
    """data-mcp, analysis-mcp and the combined server render a refusal through one
    helper, so one set of fields gives one text: the message alone, the envelope left
    to `_meta`."""
    message = "The frame failed its integrity check."
    fix = {"frame_ref": UNHELD_FRAME}
    data = refusals_refusal.to_tool_result(
        refusals_refusal.ToolRefusal(
            code=refusals_codes.ToolErrorCode.FRAME_INTEGRITY_FAILED, message=message, fix=fix
        )
    )
    analysis = errors_refusal.to_tool_result(
        errors_refusal.ToolRefusal(
            code=errors_codes.ToolErrorCode.FRAME_INTEGRITY_FAILED,
            message=message,
            fix=fix,
        )
    )
    combined = admission.refusal(
        code="frame_integrity_failed",
        retry_mode=RetryMode.DO_NOT_RETRY,
        message=message,
        fix=fix,
    )

    texts = [result.content[0].text for result in (data, analysis, combined)]
    assert texts == [message] * 3


@REVISIONS
async def test_get_data_through_the_combined_server_runs_under_the_external_budget(
    mode: str,
    revision: str,
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    read: dict[FastMCP | str, list[CallBudget]] = {}
    current_call_budget = get_data_tool.current_call_budget
    path_now: FastMCP | str = ""

    def recording() -> CallBudget:
        budget = current_call_budget()
        read.setdefault(path_now, []).append(budget)
        return budget

    monkeypatch.setattr(get_data_tool, "current_call_budget", recording)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        for path_now in (COMBINED, DIRECT[0]):
            async with Client(_reach(app, mounted_mcp_transport, path_now), mode=mode) as client:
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
    """A bucket of twelve, the least `run_steps` builds with, that refills once in
    1000 s admits twelve tool calls after any number of other requests. data-mcp
    itself is not limited."""
    app = create_app(
        settings=Settings(
            database_url=pg_database_url,
            mcp_api_token=TOKEN,
            combined_mcp_requests_per_s=0.001,
            combined_mcp_burst=12,
        )
    )

    async with running_lifespan(app):
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client:
            assert client.protocol_version == revision
            for _ in range(3):
                await client.list_tools()
                await client.list_resources()
                await client.read_resource(server.renderer_page_uri())
                if mode == "legacy":  # the 2026-07-28 revision has no ping
                    await client.ping()
            results = [
                await client.call_tool("get_data", CONTRADICTORY_GET_DATA, raise_on_error=False)
                for _ in range(13)
            ]
        async with Client(DIRECT[0], mode=mode) as client:
            direct = await client.call_tool(
                "get_data", CONTRADICTORY_GET_DATA, raise_on_error=False
            )

    assert {envelope_of(answer)["code"] for answer in results[:12]} == {"request_invalid"}
    assert (
        results[-1]
        .content[0]
        .text.startswith(
            "This server is receiving more calls than it accepts across all of its callers."
        )
    )
    assert envelope_of(results[-1]) == {
        "code": "rate_limited",
        "retry_mode": "retry_after_delay",
        "fix": {},
        "retry_after_s": 1000.0,
    }
    assert envelope_of(direct)["code"] == "request_invalid"


# A call limit short enough for a test to reach, in place of `EXTERNAL_CALL_LIMIT_S`.
LIMIT_S = 0.5

# The limit of a test that sees the upstream request cancelled. The path from the
# limit's start to the upstream request takes about 10 ms on an idle machine and has
# taken over 0.5 s on a loaded CI runner, where the limit then stopped a call that had
# sent nothing; this limit outlasts that path.
STALL_LIMIT_S = 2.0

# How long a test's client waits on a call the limit should stop, so a server that
# fails to stop it fails the test instead of hanging it.
_CLIENT_TIMEOUT_S = 10

_SKILL_URI = "skill://oda-dac1/SKILL.md"
# A spec the definition store does not hold, whose stored version a public `get_data`
# requests by its id.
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
    request whose wait was cancelled. Once released, it answers 400
    `request_invalid`. It has received
    each request, so it reports the body written out to the request's trace extension,
    as httpcore does before it waits for a response."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.received: list[str] = []
        self.cancelled: list[str] = []

    async def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.received.append(request.url.path)
        trace = request.extensions.get("trace")
        if trace is not None:
            await trace("http11.send_request_body.complete", {"request": request})
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.append(request.url.path)
            raise
        return problem_response("request_invalid")


@pytest.fixture
def stalled_upstream() -> Iterator[_StalledUpstream]:
    """data-mcp's upstream client, answering through a `_StalledUpstream`."""
    upstream = _StalledUpstream()
    client_holder.set_client(
        UpstreamClient(
            settings=DataMcpSettings(),
            transport=StubTransport(upstream.handler, apis=DataMcpSettings().dfo_apis_url),
        )
    )
    try:
        yield upstream
    finally:
        upstream.release.set()
        client_holder.set_client(None)


def _limited_app(*, call_limit_s: float = LIMIT_S, **settings: Any) -> Any:
    """The combined server's app, alone, with a short call limit."""
    combined = build_combined_mcp(
        settings=Settings(mcp_api_token=TOKEN, **settings), call_limit_s=call_limit_s
    )
    mcp_auth.apply_gate(combined, token=TOKEN, disabled=False)
    return public_http_app(combined)


def _overrun_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every call the standard `get_data` deadline whatever the limit, so a call that
    overruns its own deadline reaches the limit's stop, the safety net a server's own
    deadline normally sits inside (`harness.public_mcp.server.admission.external_deadline_s`)."""
    assert EXTERNAL_CALL_BUDGET.deadline_s is not None
    monkeypatch.setattr(
        public_parent, "external_deadline_s", lambda _: EXTERNAL_CALL_BUDGET.deadline_s
    )


def _stopped_envelope(tool: str, limit_s: float = LIMIT_S) -> dict[str, Any]:
    return {
        "code": "service_unavailable",
        "retry_mode": "retry_after_delay",
        "fix": {"tool": tool, "limit_s": limit_s},
        "retry_after_s": 5.0,
    }


def test_the_combined_server_stops_calls_at_the_external_call_limit_by_default() -> None:
    """`get_data`'s own deadline is sized to end inside this limit
    (`common.service.call_limit.EXTERNAL_CALL_MARGIN_S`)."""
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    [limit] = [m for m in combined.middleware if isinstance(m, admission.CallLimit)]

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
    app = _limited_app(call_limit_s=STALL_LIMIT_S)
    arguments = {"parts": [{"variable": "aid to Kenya"}]}

    async with running_lifespan(app):
        async with Client(
            mounted_mcp_transport(app, "/", token=TOKEN), mode=mode, timeout=_CLIENT_TIMEOUT_S
        ) as client:
            assert client.protocol_version == revision
            started = time.monotonic()
            stopped = await client.call_tool("search", arguments, raise_on_error=False)
            stopped_after = time.monotonic() - started
        received = list(stalled_upstream.received)
        cancelled = list(stalled_upstream.cancelled)

        async with Client(data_server.mcp) as client:
            direct = asyncio.create_task(
                client.call_tool("search", arguments, raise_on_error=False)
            )
            await asyncio.sleep(STALL_LIMIT_S + LIMIT_S)
            still_running = not direct.done()
            stalled_upstream.release.set()
            answered = await direct

    assert stopped.is_error is True
    assert stopped.content[0].text.startswith(
        f"search did not finish within the {STALL_LIMIT_S:g} seconds this server allows a call, so the "
        "call was stopped. Repeat it unchanged after 5 seconds."
    )
    assert envelope_of(stopped) == _stopped_envelope("search", STALL_LIMIT_S)
    assert STALL_LIMIT_S <= stopped_after < STALL_LIMIT_S + 1.0
    assert received == ["/v2/search/resolve"]
    assert cancelled == ["/v2/search/resolve"]
    assert still_running is True
    assert answered.structured_content is not None
    assert answered.structured_content["code"] == "request_invalid"


async def test_a_stalled_resource_read_is_stopped_at_the_limit(
    stalled_upstream: _StalledUpstream,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    app = _limited_app(call_limit_s=STALL_LIMIT_S)

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN), timeout=_CLIENT_TIMEOUT_S) as client,
    ):
        with pytest.raises(MCPError) as raised:
            await client.read_resource(_SKILL_URI)

    assert str(raised.value) == (
        f"service_unavailable: reading this resource did not finish within the {STALL_LIMIT_S:g} seconds "
        "this server allows a request, so it was stopped. Read it again after 5 seconds."
    )
    assert stalled_upstream.received == ["/api/skills/oda-dac1/resources/SKILL.md"]
    assert stalled_upstream.cancelled == ["/api/skills/oda-dac1/resources/SKILL.md"]


class _JumpingClock:
    """Real monotonic time plus an offset a test moves forward."""

    def __init__(self) -> None:
        self.offset = 0.0

    def __call__(self) -> float:
        return time.monotonic() + self.offset


@pytest.mark.parametrize(
    ("poll_time_left_s", "outcome"),
    [(0.2, "operation_still_processing"), (3.0, "stopped")],
    ids=["poll deadline inside the limit", "overrun past the limit"],
)
async def test_get_data_refuses_on_its_own_deadline_before_the_limit_stops_it(
    poll_time_left_s: float,
    outcome: str,
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """apis answers the version request with a job that never ends. When the POST is
    answered, the call's deadline clock jumps so its job reads have `poll_time_left_s`,
    and less than a second more, of real time left. With that inside the limit, `get_data` answers its own refusal;
    past it, the limit stops the call. The call's deadline is the standard one
    (`_overrun_the_limit`), past this short limit."""
    _overrun_the_limit(monkeypatch)
    limit_s = 1.5
    clock = _JumpingClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    job = v2_job("running")

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == f"/v2/datasets/{_UNSTORED_SPEC}/versions":
            # `Prefer: wait` is the call's time left, less one second, in whole seconds.
            waited = int(request.headers["Prefer"].removeprefix("wait="))
            clock.offset += waited + 1 - poll_time_left_s
            sent = {"location": f"/v2/jobs/{job['id']}", "retry-after": "1"}
            return httpx2.Response(202, json=job, headers=sent)
        assert request.url.path == f"/v2/jobs/{job['id']}"
        return httpx2.Response(200, json=job)

    client_holder.set_client(
        UpstreamClient(
            settings=DataMcpSettings(),
            transport=StubTransport(handler, apis=DataMcpSettings().dfo_apis_url),
        )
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
        assert envelope_of(result) == _stopped_envelope("get_data", limit_s)
        assert answered_after >= limit_s
    else:
        assert envelope_of(result)["code"] == "operation_still_processing"
        assert answered_after < limit_s


async def test_get_data_at_a_short_limit_refuses_on_its_own_deadline(
    stalled_upstream: _StalledUpstream,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """At a short limit the call's deadline is scaled inside it, so a version request
    apis does not answer ends with `get_data`'s own refusal, not the limit's stop."""
    app = _limited_app()

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN), timeout=_CLIENT_TIMEOUT_S) as client,
    ):
        refused = await client.call_tool(
            "get_data", {"spec_id": _UNSTORED_SPEC}, raise_on_error=False
        )

    envelope = envelope_of(refused)
    assert envelope != _stopped_envelope("get_data")
    assert envelope["code"] == "service_unavailable"
    assert envelope["fix"]["service"] == "dfo-apis"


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
        return problem_response("request_invalid")

    client_holder.set_client(
        UpstreamClient(
            settings=DataMcpSettings(dfo_caller_principal="principal-secret"),
            transport=StubTransport(handler, apis=DataMcpSettings().dfo_apis_url),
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

    parent = _probe_parent(_probe_limits(max_in_flight=2))
    parent.mount(probe)
    app = public_http_app(parent)

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client,
    ):
        first = asyncio.create_task(client.call_tool("hold", {"key": "first"}))
        second = asyncio.create_task(client.call_tool("hold", {"key": "second"}))
        await until(lambda: len(started) == 2)
        refused = await client.call_tool("hold", {"key": "third"}, raise_on_error=False)
        started_when_refused = sorted(started)
        releases["first"].set()
        await first
        third = asyncio.create_task(client.call_tool("hold", {"key": "third"}))
        await until(lambda: "third" in started)
        releases["second"].set()
        releases["third"].set()
        answers = [(await task).content[0].text for task in (second, third)]

    assert started_when_refused == ["first", "second"]
    assert refused.content[0].text.startswith(
        "This server is already running as many calls as it runs at once (2). Repeat the "
        "call unchanged after 5 seconds."
    )
    assert envelope_of(refused) == {
        "code": "rate_limited",
        "retry_mode": "retry_after_delay",
        "fix": {"max_in_flight": 2},
        "retry_after_s": 5.0,
    }
    assert answers == ["second", "third"]


async def _as_carried(carried: FrameMoves) -> Sequence[next_moves.Move]:
    """Each move offered as the child names it."""
    return carried.offered()


def _probe_parent(
    limits: admission.PublicLimits, *, call_limit_s: float = EXTERNAL_CALL_LIMIT_S
) -> FastMCP:
    """A public parent over the three children, built as `/mcp/`'s is, that serves every
    tool mounted under it, gated by `TOKEN`. A test mounts the tools it needs beside the
    children, whose limits `/mcp/`'s own tools would not fit, such as a cap of one."""
    parent = public_parent.build_public_parent(
        name=combined_mcp.COMBINED_MCP_NAME,
        instructions="",
        limits=limits,
        costs={},
        merged_names={},
        next_line=NextLine(offer=_as_carried),
        call_limit_s=call_limit_s,
    )
    mcp_auth.apply_gate(parent, token=TOKEN, disabled=False)
    return parent


def _probe_limits(*, max_in_flight: int = 16) -> admission.PublicLimits:
    """The limits `Settings` sizes with an in-flight cap of `max_in_flight`."""
    settings = Settings(mcp_api_token=TOKEN, combined_mcp_max_in_flight=max_in_flight)
    return admission.PublicLimits.from_settings(settings)


def _probe_app(*, call_limit_s: float = EXTERNAL_CALL_LIMIT_S, max_in_flight: int = 16) -> Any:
    """A public parent with `_PROBE` mounted beside its children (`_probe_parent`), and
    its in-flight limit, for tests that need tools with a known behaviour."""
    limits = _probe_limits(max_in_flight=max_in_flight)
    parent = _probe_parent(limits, call_limit_s=call_limit_s)
    parent.mount(_PROBE)
    return public_http_app(parent), limits.in_flight


_PROBE = FastMCP(name="probe")
_PROBE_STARTED: list[str] = []


@_PROBE.tool
async def hold() -> str:
    """Runs until cancelled."""
    _PROBE_STARTED.append("hold")
    await asyncio.Event().wait()
    return "unreachable"


_SEARCH_PROBE = FastMCP(name="search_probe")


@_SEARCH_PROBE.tool
def search(parts: list[Any] | None = None) -> str:
    """Stands in for the search tool, whose arguments the span test sends."""
    return "done"


@_PROBE.tool
def quick() -> str:
    return "done"


@_PROBE.tool
def explode() -> str:
    raise RuntimeError(_SECRET_FAILURE)


@_PROBE.tool
def times_out() -> str:
    raise TimeoutError("the upstream read timed out")


def _data_refusal(code: refusals_codes.ToolErrorCode, **fields: Any) -> ToolResult:
    """A refusal as data-mcp's `to_tool_result` writes it."""
    return refusals_refusal.to_tool_result(
        refusals_refusal.ToolRefusal(code=code, message=code.value, fix={}, **fields)
    )


@_PROBE.tool
def refuses_upstream() -> ToolResult:
    """Refuses as data-mcp does when apis fails the call."""
    return _data_refusal(refusals_codes.ToolErrorCode.UPSTREAM_ERROR, upstream_code="bad_shape")


@_PROBE.tool
def refuses_release_mismatch() -> ToolResult:
    """Refuses as presentation-mcp does for a release the platform does not serve."""
    return ToolResult(
        content="release_mismatch", meta=refusal_meta(code="release_mismatch"), is_error=True
    )


@_PROBE.tool
def refuses_caller() -> ToolResult:
    """Refuses as data-mcp does for a definition this deployment does not hold."""
    return _data_refusal(refusals_codes.ToolErrorCode.DEFINITION_NOT_HELD)


@_PROBE.tool
def still_processing() -> ToolResult:
    """Refuses as `get_data` does when its deadline passes with the mint still running."""
    return _data_refusal(refusals_codes.ToolErrorCode.OPERATION_STILL_PROCESSING)


@pytest.fixture(autouse=True)
def _clear_probe_starts() -> None:
    _PROBE_STARTED.clear()


async def test_the_in_flight_count_returns_to_zero_after_a_stopped_and_a_raised_call(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """With a cap of one, each call below is admitted only if the one before it
    released its slot, whichever way it ended. Only the held call runs under the short
    limit, since a slow machine can take longer than that to answer the others."""
    limits = _probe_limits(max_in_flight=1)
    in_flight = limits.in_flight
    parent = _probe_parent(limits, call_limit_s=LIMIT_S)
    parent.mount(_PROBE)
    [limit] = [m for m in parent.middleware if isinstance(m, admission.CallLimit)]
    app = public_http_app(parent)

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN), timeout=_CLIENT_TIMEOUT_S) as client,
    ):
        stopped = await client.call_tool("hold", {}, raise_on_error=False)
        after_stopped = in_flight.count
        limit._limit_s = EXTERNAL_CALL_LIMIT_S
        raised = await client.call_tool("explode", {}, raise_on_error=False)
        after_raised = in_flight.count
        admitted = await client.call_tool("quick", {}, raise_on_error=False)

    assert envelope_of(stopped) == _stopped_envelope("hold")
    assert after_stopped == 0
    assert envelope_of(raised)["code"] == "internal_error"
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
            await until(lambda: _PROBE_STARTED == ["hold"])
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
        await until(lambda: in_flight.count == 0)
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
        await until(lambda: _PROBE_STARTED == ["hold"])
        started = time.monotonic()
        with pytest.raises(MCPError) as refused:
            await client.read_resource(_SKILL_URI)
        refused_after = time.monotonic() - started
        await held

    assert str(refused.value) == (
        "rate_limited: This server is already running as many calls as it runs at once (1). "
        "Read the resource again after 5 seconds."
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

    assert envelope_of(result)["code"] == "internal_error"
    assert envelope_of(result)["fix"]["tool"] == "times_out"


def _logged_trace_id(caplog: pytest.LogCaptureFixture) -> str:
    """The trace id on the one ERROR record `harness.public_mcp.combined` logged."""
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

    assert "trace_id" not in envelope_of(result)["fix"]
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

    assert "trace_id" not in envelope_of(result)["fix"]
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


async def test_a_search_calls_observation_carries_its_argument_keys_in_metadata_under_langfuse(
    langfuse_observations: list[tuple[str, list[dict[str, Any]]]],
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """Under Langfuse the `dfo.search.*` keys reach the request observation's
    metadata, since `RequestSpan.set_attributes` writes them there as well as on the span."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    part = {"variable": "aid", "operations": [{"verb": "rank", "phrase": "top 5"}]}

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client,
    ):
        await client.call_tool("search", {"parts": [part]}, raise_on_error=False)

    ((name, updates),) = [
        entry for entry in langfuse_observations if entry[0] == "combined mcp tools/call search"
    ]
    assert name == "combined mcp tools/call search"
    assert {
        "metadata": {
            "dfo.search.argument_keys": ("parts",),
            "dfo.search.part_keys": ("operations,variable",),
            "dfo.search.operation_verbs": ("rank",),
            "dfo.search.operation_overs": ("none",),
        }
    } in updates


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


async def test_a_search_calls_span_records_the_argument_names_and_operation_verbs(
    exported_spans: InMemorySpanExporter,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """The recording happens before any validation and keeps names only. A value outside
    the verb and `over` vocabularies is `other`, and a key the tool does not declare is `?`, never its name."""
    limits = _probe_limits()
    parent = _probe_parent(limits)
    parent.mount(_SEARCH_PROBE)
    app = public_http_app(parent)
    plain = {"entities": ["Kenya"], "variable": "oda"}
    operated = {
        "variable": "oda",
        "operations": [
            {"verb": "rank", "over": "origin", "phrase": "secret"},
            {"verb": "invented"},
            {"verb": "growth", "over": "free text"},
        ],
        "jane_doe_passport": 1,
    }

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client,
    ):
        await client.call_tool("search", {"parts": [plain]}, raise_on_error=False)
        await client.call_tool("search", {"parts": [operated, "text"]}, raise_on_error=False)

    recorded = [
        dict(span.attributes)
        for span in exported_spans.get_finished_spans()
        if span.kind is SpanKind.SERVER
        and span.attributes is not None
        and span.attributes.get("gen_ai.tool.name") == "search"
        and span.attributes.get("mcp.method.name") == "tools/call"
    ]
    keyed = [
        {k: v for k, v in attributes.items() if k.startswith("dfo.search.")}
        for attributes in recorded
    ]
    assert "jane_doe_passport" not in json.dumps(recorded, default=str)
    assert keyed == [
        {
            "dfo.search.argument_keys": ("parts",),
            "dfo.search.part_keys": ("entities,variable",),
        },
        {
            "dfo.search.argument_keys": ("parts",),
            "dfo.search.part_keys": ("?,operations,variable", "string"),
            "dfo.search.operation_verbs": ("rank", "other", "growth"),
            "dfo.search.operation_overs": ("origin", "none", "other"),
        },
    ]


@pytest.mark.parametrize("apps_host", [True, False], ids=["apps-host", "plain-host"])
async def test_a_presentation_refusal_records_its_code_with_or_without_a_view(
    monkeypatch: pytest.MonkeyPatch,
    apps_host: bool,
    langfuse_observations: list[tuple[str, list[dict[str, Any]]]],
    logging_configured: None,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """A presentation-mcp refusal reaches a client, an MCP Apps host or not, with its
    code in `_meta` and no `structuredContent`. The span and the log line name the code
    either way: the platform's `not_found` is the caller's to correct,
    and `transient_unavailable`, a platform the assembler could not reach, is
    the server's failure."""
    _also_serve(monkeypatch, "write_component", "describe_component")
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
        assert result.structured_content is None
        assert "code" in _refusal_of(result)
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
        ("steps_not_run", "ERROR"),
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
    assert request_log._refusal_level(code) == level


@REVISIONS
async def test_each_call_through_the_combined_server_is_logged(
    mode: str,
    revision: str,
    logging_configured: None,
    caplog: pytest.LogCaptureFixture,
    running_lifespan: Callable[..., Any],
    pg_database_url: str,
) -> None:
    """Each line of `/mcp/` keeps the shape dfo-analytics' `stg_mcp_calls.sql` parses."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    transport = StreamableHttpTransport(
        url=f"http://testserver{COMBINED}",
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
                for frame_ref in (handles.plain_single_unit, UNHELD_FRAME):
                    await client.call_tool(
                        "run_steps",
                        _one_step("aggregate", {"frame_ref": frame_ref, "aggregation": "sum"}),
                        raise_on_error=False,
                    )

    records = [record for record in caplog.records if record.name == "harness.combined_mcp"]
    messages = [record.getMessage() for record in records]
    # fastmcp's own client names itself `fastmcp` at its package version and
    # declares no MCP Apps extension. A 2025-11-25 client says so on initialize alone.
    host = (
        f'client="fastmcp" client_version="{fastmcp.__version__}" '
        "views=undeclared view_mime_types=None"
    )
    # Every request carries the user agent, so a 2025-11-25 client's calls, which
    # log no client, still name it by its whole User-Agent.
    user_agent = 'user_agent="claude-user/1.0 (+https://claude.ai)"'
    initialize = [
        f"combined mcp initialize outcome=ok revision={revision} caller=ip:test {host} {user_agent}"
    ]
    unseen = "client=None client_version=None views=unknown view_mime_types=None"
    call_host = unseen if revision == "2025-11-25" else host
    assert [re.sub(r"trace_id=[0-9a-f]{32}", "trace_id=<id>", message) for message in messages] == [
        *(initialize if revision == "2025-11-25" else []),
        *(
            f"combined mcp call tool=run_steps outcome={outcome} revision={revision} "
            f"caller=ip:test trace_id=<id> {call_host} {user_agent}"
            for outcome in ("ok", "frame_not_held")
        ),
    ]
    trace_ids = [re.findall(r"trace_id=([0-9a-f]{32})", message) for message in messages]
    assert trace_ids[-2] != trace_ids[-1]
    assert "surface" not in getattr(records[-1], JSON_FIELDS)


_HEADER_WRITE_TOKEN = "cmw_header" + "7" * 24
_ARGUMENT_WRITE_TOKEN = "cmw_argument" + "8" * 24


@REVISIONS
@pytest.mark.parametrize("apps_host", [True, False], ids=["apps-host", "plain-host"])
async def test_the_request_log_names_the_host_and_what_it_declared_about_views(
    monkeypatch: pytest.MonkeyPatch,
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
    _also_serve(monkeypatch, "write_component")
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
                await client.read_resource(server.renderer_page_uri())
                with pytest.raises(MCPError):
                    await client.read_resource(artifact)

    messages = [
        r.getMessage()
        for r in caplog.records
        if r.name == "harness.combined_mcp"
        and r.getMessage().startswith(("combined mcp call", "combined mcp initialize"))
    ]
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
        f"uri={json.dumps(server.renderer_page_uri())} {user_agent}",
        f"combined mcp call resource outcome=ResourceError revision={revision} caller=ip:test "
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
        {"outcome": "ok", "uri": server.renderer_page_uri(), **common},
        {"outcome": "ResourceError", "uri": "dfo://artifact", **common},
    ]
    assert all(re.fullmatch(r"[0-9a-f]{32}", fields["trace_id"]) for fields in call_fields)
    # dfo-analytics' staging model of the MCP calls (`mcp_line`) reads these lines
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
    ("caller", "logged"),
    [
        ("ip:test", "ip:test"),
        ("conversation:" + "c" * 32, "conversation:" + "c" * 32),
        ('x trace_id=0 client="forged"', r'"x\u0020trace_id=0\u0020client=\"forged\""'),
        ("x trace_id=0 client=None", r'"x\u0020trace_id=0\u0020client=None"'),
        pytest.param("ip:" + "a" * 300, "ip:" + "a" * 125, id="long-token"),
        pytest.param("x " + "a" * 300, '"x\\u0020' + "a" * 126 + '"', id="long-text"),
    ],
)
async def test_a_caller_header_cannot_forge_a_log_field(
    caller: str, logged: str, logging_configured: None, caplog: pytest.LogCaptureFixture
) -> None:
    """A plain caller is logged bare, and any other `x-dfo-caller` value as a JSON
    string, so the line's `trace_id` and `client` are the server's own. Either is cut
    to 128 characters first."""
    with supplied_caller(caller), caplog.at_level(logging.INFO, logger="harness.combined_mcp"):
        async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
            await client.call_tool("summarise", {}, raise_on_error=False)

    [line] = [
        r.getMessage()
        for r in caplog.records
        if r.name == "harness.combined_mcp" and r.getMessage().startswith("combined mcp call")
    ]
    assert f" caller={logged} trace_id=" in line
    assert line.count(" client=") == line.count(" trace_id=") == 1
    assert logged == caller[:128] or json.loads(logged) == caller[:128]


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

    combined = _probe_parent(_probe_limits())
    combined.mount(probe)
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
    monkeypatch.setattr(server, "_health", degraded)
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
                "run_steps",
                _one_step(
                    "aggregate",
                    {
                        "frame_ref": handles.plain_single_unit,
                        "aggregation": "sum",
                        "group_by": ["reporter"],
                    },
                ),
            )
            alternating.target = "second"
            # The combined server returns only the digest, which names the frame.
            named = re.search(r"spec_id=(\w+), content_version=(\w+)", aggregated.content[0].text)
            assert named is not None
            frame_ref = {"spec_id": named[1], "content_version": named[2]}
            chained = await client.call_tool(
                "run_steps", _one_step("aggregate", {"frame_ref": frame_ref, "aggregation": "sum"})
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

    combined = _probe_parent(_probe_limits())
    combined.mount(probe)
    combined.add_middleware(_MarkEntry())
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


@REVISIONS
async def test_the_combined_server_lists_only_advertised_skills_and_reads_any(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with skills_upstream(skills_api):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
        ):
            assert client.protocol_version == revision
            listed = [str(r.uri) for r in await client.list_resources()]
            [skill_md] = await client.read_resource("skill://oda-concepts/SKILL.md")
            [reference] = await client.read_resource(f"skill://oda-concepts/{SKILL_REFERENCE}")
            loaded = await client.call_tool("get_methodology", {"skill_id": "oda-concepts"})

    # The Skills API's advertised skill, then the parent's own `dfo` skill
    # (`test_public_mcp_skill`). `oda-concepts` is not advertised.
    assert [uri for uri in listed if uri.startswith("skill://")] == [
        "skill://oda-guide/SKILL.md",
        "skill://oda-guide/_manifest",
        "skill://dfo/SKILL.md",
        "skill://dfo/_manifest",
    ]
    assert isinstance(skill_md, mt.TextResourceContents)
    assert (skill_md.text, skill_md.mime_type) == (SKILL_MD, "text/markdown")
    assert isinstance(reference, mt.TextResourceContents)
    assert reference.text == SKILL_REFERENCE_MD
    assert loaded.is_error is False
    assert isinstance(loaded.content[0], mt.TextContent)
    # `get_methodology` reads past the front matter; the resource serves the file whole.
    body = SKILL_MD[len(frontmatter_block(SKILL_MD) or "") :].lstrip("\n")
    assert loaded.content[0].text.startswith(body)


@REVISIONS
@pytest.mark.parametrize(
    ("handler", "uri", "message"),
    [
        (
            skills_api,
            "skill://no-such-skill/SKILL.md",
            "skill_not_found: No skill has the id 'no-such-skill'.",
        ),
        (
            skills_api,
            "skill://oda-concepts/references/missing.md",
            "skill_resource_not_found: Skill 'oda-concepts' has no file "
            "'references/missing.md'; get_methodology lists its files.",
        ),
        (
            skills_unmounted,
            "skill://oda-concepts/_manifest",
            "capability_unavailable: This deployment serves no skills.",
        ),
        (
            skills_building,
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

    with skills_upstream(handler):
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

    def entry(skill_id: str, **frontmatter: Any) -> dict[str, Any]:
        return {
            "uri": f"skill://{skill_id}/SKILL.md",
            "frontmatter": {"name": skill_id, "description": "Core ODA concepts.", **frontmatter},
            "resources": [
                {
                    "uri": f"skill://{skill_id}/SKILL.md",
                    "digest": "sha256:" + "a" * 64,
                    "size": len(SKILL_MD.encode()),
                },
                {
                    "uri": f"skill://{skill_id}/{SKILL_REFERENCE}",
                    "digest": "sha256:" + "b" * 64,
                    "size": len(SKILL_REFERENCE_MD.encode()),
                },
            ],
        }

    cache = {"ttlMs": SKILL_MAX_AGE_S * 1000, "cacheScope": "public"}

    with skills_upstream(skills_api):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode="2026-07-28") as client,
        ):
            listed = await extension_request(client, "skills/list")
            got = await extension_request(client, "skills/get", uri="skill://oda-concepts/SKILL.md")

    # The parent's own `dfo` skill comes first (`test_public_mcp_skill`). `oda-concepts`
    # is not advertised, so skills/list leaves it out and skills/get serves it.
    [dfo, *skills] = listed.pop("skills")
    assert dfo["uri"] == "skill://dfo/SKILL.md"
    assert {**listed, "skills": skills} == {
        "resultType": "complete",
        "skills": [entry("oda-guide", **ADVERTISED)],
        **cache,
    }
    assert got == {"resultType": "complete", "skill": entry("oda-concepts"), **cache}


# A `SKILL.md` whose front matter holds a number and a boolean, which the Skills
# API serves as the strings they were written as.
_TYPED_SKILL_MD = (
    "---\nname: oda-concepts\ndescription: Core ODA concepts.\nversion: 1.10\n"
    "metadata:\n  dfo-advertised: true\n---\n\n# ODA concepts\n"
)


def _typed_frontmatter_skills_api(request: httpx2.Request) -> httpx2.Response:
    """A Skills API holding one advertised skill, `_TYPED_SKILL_MD` and its real digest."""
    cache = {"cache-control": f"public, max-age={SKILL_MAX_AGE_S}"}
    manifest = {
        "path": "SKILL.md",
        "size": len(_TYPED_SKILL_MD.encode()),
        "digest": "sha256:" + hashlib.sha256(_TYPED_SKILL_MD.encode()).hexdigest(),
        "media_type": "text/markdown",
    }
    entry = {
        "id": "oda-concepts",
        "frontmatter": {
            "name": "oda-concepts",
            "description": "Core ODA concepts.",
            "version": "1.10",
            **ADVERTISED,
        },
        "frontmatter_text": _TYPED_SKILL_MD.split("\n\n", 1)[0] + "\n",
        "attached": True,
        "excluded": False,
        "resources": [manifest],
    }
    bodies = {
        "/api/skills": {"skills": [entry], "warnings": []},
        "/api/skills/oda-concepts": {**entry, "content_text": _TYPED_SKILL_MD},
        "/api/skills/oda-concepts/resources/SKILL.md": {
            "skill_id": "oda-concepts",
            **manifest,
            "content_text": _TYPED_SKILL_MD,
        },
        "/api/skills/healthz": {"status": "ok"},
    }
    if request.url.path in bodies:
        return httpx2.Response(200, json=bodies[request.url.path], headers=cache)
    return skills_refusal(404, "skill_not_found")


async def test_fastmcps_skills_client_reads_a_listed_skill_through_the_combined_server(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    # `read_skill` checks the downloaded `SKILL.md`'s parsed front matter against
    # the `skills/get` entry's, so the entries carry `version` and the mark as the
    # parse gives them.
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with skills_upstream(_typed_frontmatter_skills_api):
        async with (
            running_lifespan(app),
            Client(
                mounted_mcp_transport(app, COMBINED, token=TOKEN),
                mode="auto",
                extensions=[SkillsClientExtension()],
            ) as client,
        ):
            # The parent's own `dfo` skill comes first (`test_public_mcp_skill`).
            [_, listed] = await client.list_skills()
            skill = await client.read_skill("skill://oda-concepts/SKILL.md")

    assert listed.uri == "skill://oda-concepts/SKILL.md"
    assert skill.files == {"SKILL.md": _TYPED_SKILL_MD.encode()}
    assert skill.frontmatter.root["version"] == 1.1
    assert skill.frontmatter.root["metadata"] == {"dfo-advertised": True}
    assert listed.frontmatter.root == skill.frontmatter.root


@pytest.mark.parametrize(
    ("handler", "method", "uri", "code", "refusal"),
    [
        (
            skills_api,
            "skills/get",
            "skill://oda-concepts/_manifest",
            INVALID_PARAMS,
            "request_invalid",
        ),
        (
            skills_api,
            "skills/get",
            "skill://no-such-skill/SKILL.md",
            INVALID_PARAMS,
            "skill_not_found",
        ),
        (skills_unmounted, "skills/list", None, INTERNAL_ERROR, "capability_unavailable"),
        (
            skills_building,
            "skills/get",
            "skill://oda-concepts/SKILL.md",
            INTERNAL_ERROR,
            "service_unavailable",
        ),
    ],
    ids=["malformed-uri", "unknown-skill", "unmounted", "building"],
)
async def test_the_extension_fails_with_the_json_rpc_code_sep_2640_names(
    handler: Callable[[httpx2.Request], httpx2.Response],
    method: str,
    uri: str | None,
    code: int,
    refusal: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with skills_upstream(handler):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode="2026-07-28") as client,
        ):
            with pytest.raises(MCPError) as refused:
                await extension_request(client, method, **({"uri": uri} if uri else {}))

    # The message leads with the refusal code data-mcp wrote, passed through as written.
    assert refused.value.code == code
    assert refused.value.message.startswith(f"{refusal}: ")


async def test_an_extension_method_over_the_in_flight_cap_fails_at_once(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """The extension shares the in-flight cap tool calls and resource reads count against."""
    app, _ = _probe_app(max_in_flight=1)

    with skills_upstream(skills_api):
        async with (
            running_lifespan(app),
            Client(
                mounted_mcp_transport(app, "/", token=TOKEN),
                mode="2026-07-28",
                timeout=_CLIENT_TIMEOUT_S,
            ) as client,
        ):
            held = asyncio.create_task(client.call_tool("hold", {}, raise_on_error=False))
            await until(lambda: _PROBE_STARTED == ["hold"])
            with pytest.raises(MCPError) as refused:
                await extension_request(client, "skills/list")
            held.cancel()

    assert (refused.value.code, refused.value.message) == (
        INTERNAL_ERROR,
        "rate_limited: This server is already running as many calls as it runs at once (1). "
        "Repeat the request after 5 seconds.",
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
    monkeypatch.setattr(admission, "_SKILLS_READ_LIMIT_S", LIMIT_S)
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
        "List the resources again after 5 seconds.",
        f"service_unavailable: listing resources did not finish within the {LIMIT_S:g} seconds this "
        f"server allows it, so it was stopped. List them again after {DEADLINE_RETRY_AFTER_S:g} seconds.",
    ]
    assert started == ["list"]
    assert LIMIT_S <= answered_after < LIMIT_S * 4
    assert after == 0


# `harness.public_mcp.server.admission.guard_extension_method`, called directly.


def _guarded(
    handler: Callable[..., Awaitable[Any]], in_flight: admission.InFlightSlots
) -> Callable[..., Awaitable[Any]]:
    return admission.guard_extension_method(handler, method="skills/list", in_flight=in_flight)


async def test_the_guard_runs_the_handler_in_a_request_span_and_an_in_flight_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spans: list[str] = []
    real_span = admission.use_request_span

    @contextmanager
    def recording_span(name: str) -> Iterator[Any]:
        spans.append(name)
        with real_span(name) as span:
            yield span

    monkeypatch.setattr(admission, "use_request_span", recording_span)
    in_flight = admission.InFlightSlots(max_in_flight=2)
    seen: list[tuple[list[str], bool]] = []

    async def handler(ctx: Any, params: Any) -> dict[str, Any]:
        del ctx, params
        seen.append((list(spans), in_flight.count == 1))
        return {"resultType": "complete"}

    result = await _guarded(handler, in_flight)(None, None)

    assert result == {"resultType": "complete"}
    assert seen == [(["combined mcp skills/list"], True)]
    assert in_flight.count == 0


async def test_the_guard_refuses_at_once_over_the_in_flight_cap() -> None:
    in_flight = admission.InFlightSlots(max_in_flight=1)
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
    monkeypatch.setattr(admission, "_SKILLS_READ_LIMIT_S", 0.05)
    in_flight = admission.InFlightSlots(max_in_flight=1)

    async def handler(ctx: Any, params: Any) -> None:
        del ctx, params
        await asyncio.Event().wait()

    with pytest.raises(MCPError) as stopped:
        await _guarded(handler, in_flight)(None, None)

    assert (stopped.value.code, stopped.value.message) == (
        INTERNAL_ERROR,
        "service_unavailable: skills/list did not finish within the 0.05 seconds this server allows "
        f"it, so it was stopped. Repeat it after {DEADLINE_RETRY_AFTER_S:g} seconds.",
    )
    assert in_flight.count == 0


async def test_the_guard_passes_an_mcp_error_and_hides_any_other_exception() -> None:
    in_flight = admission.InFlightSlots(max_in_flight=1)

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


def _presentation_codes() -> set[str]:
    """The codes presentation-mcp states for itself. A `PlatformError` it raises in the
    platform's place may state a code of the `/v2` problems, which the platform registers."""
    raised = presentation_refusal_codes("PlatformError") - set(problem_codes())
    return presentation_refusal_codes("Refusal") | raised


@pytest.mark.parametrize(
    "codes",
    [
        pytest.param({code.value for code in refusals_codes.ToolErrorCode}, id="data-mcp"),
        pytest.param({code.value for code in errors_codes.ToolErrorCode}, id="analysis-mcp"),
        pytest.param(_presentation_codes(), id="presentation-mcp"),
    ],
)
def test_every_refusal_code_a_child_writes_is_one_mcp_can_send(codes: set[str]) -> None:
    replaced = {code for (_, code), row in PUBLIC_REFUSALS.items() if row.sends is not None}
    assert codes
    assert codes - PUBLIC_CODES - replaced == set()


def test_every_public_code_is_the_registrys() -> None:
    """`/mcp` sends a code no row replaces only when `PublicCode` lists it, so the list
    holds each code the pinned registry maps to `mcp.tools`, and no other."""
    registered = {
        entry.code
        for entry in REGISTRY
        if entry.permits(endpoint="mcp.tools", channel="mcp_refusal")
    }

    assert registered == PUBLIC_CODES


def test_a_dotenv_jev_key_reaches_no_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("DFO_JEV_API_KEY=live-key\n")
    monkeypatch.chdir(tmp_path)
    jev_settings.set(None)

    assert jev_settings().dfo_jev_api_key is None
