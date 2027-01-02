"""The machinery of the public MCP parent: the builder, the admission limits, each
tool's admission cost, and the public call helpers.

The public parent is a FastMCP server that mounts data-mcp's, analysis-mcp's and
presentation-mcp's server objects unnamespaced and serves the tools it lists to
outside MCP clients. `harness.public_mcp.combined` builds the one at `/mcp/`. It mounts the
very objects whose lifespans `harness.server.create_app` runs and Studio calls in
process. FastMCP reference-counts a server's lifespan per object, so a child whose
lifespan the app runs and that is mounted under the parent starts once. A second
`FastMCP` built with a child's lifespan would keep its own count and run that
lifespan again, replacing the stores the first run installed. `children_start_once`
refuses startup when that happens.

`mount()` runs a child's tool in process through the child's own middleware, with no
second MCP session. Middleware added to a parent runs only for calls that enter
through it. Studio's in-process call runs its child's own middleware alone, so a
parent's chain is where behaviour for outside callers goes. `build_public_parent`
adds it outermost first:

- `ExternalCallBudget` runs each call under data-mcp's
  `EXTERNAL_CALL_BUDGET`, whose `get_data` deadline ends 3 s inside the
  call limit.
- `_RecordReads` runs each tool call under one
  `common.materialisation.records.record_verdict.lookups_for_call`, so the call reads each
  frame's mint record once and every reader in it, in-process children included, answers
  the same verdict.
- `_PublicSurface` runs each resource read as a public one
  (`common.mcp.public_shape.on_public_surface`), so presentation-mcp's view page names
  the parent's `describe` as the call its view re-reads a component with.
- `RequestLog` runs each tool call, resource read and resource listing in a span the
  telemetry backend records, marks a refusal or a raised exception on that
  span, and logs its tool or resource URI, outcome code, protocol revision,
  caller, trace id, and the client's name, version and MCP Apps declaration.
  It logs each initialize request with the same client fields.
- `InFlightLimit` refuses a tool call whose slots do not fit beside the calls already
  running on this instance, and a resource read or resource listing while
  `Settings.combined_mcp_max_in_flight` calls run.
- `ToolCallRateLimit` draws each tool call's tokens from one token bucket, of which one
  named caller gets at most half.
- `CallLimit` cancels a tool call or resource read still running at
  `EXTERNAL_CALL_LIMIT_S`, 45 s, and a resource listing, which reads the
  skill catalogue upstream (`data_mcp.skills.resources`), at
  `_SKILLS_READ_LIMIT_S`, 10 s.
- `NextLine` appends the `Next:` line of the moves a result's
  `_meta` carries, as the parent offers them (`Offer`), and drops
  them from `_meta`.
- `ShapeResults` answers each call with `shape_result`, and drops `outputSchema`
  from `tools/list`.
- `PublicArguments` lists each tool as `public_tool` declares it and calls it with
  `public_arguments`.
- `ImportBareSpecs` calls each mounted child tool the caller names (`imported_tools`)
  with the arguments `import_bare_specs` moves to `/v2` datasets.
- `RefuseRaisedErrors` answers a call that raised with a refusal: an
  unknown tool name, arguments that fail the tool's input schema, or an
  exception from the tool itself. A resource read that raised an
  unexpected exception fails with fixed text.

One `PublicLimits` holds the parent's in-flight count and token bucket. Each tool
declares its admission cost beside it (`ToolCost`): the in-flight slots it holds and
the tokens it draws. A tool with no declared cost holds one slot and draws one token.
A parent refuses to build with a cost whose most does not fit
`combined_mcp_max_in_flight` and `combined_mcp_burst`. A call whose cost does not fit
is refused whole before it runs: the in-flight check sits outside the token bucket, so a
call it refuses spends no token, and a call the bucket refuses gives its slots back as
it returns.

The parent registers the Skills over MCP extension
(`data_mcp.skills.extension.SkillsExtension`), since a mounted child's
extensions do not reach it. Middleware sees no extension method, so
`guard_extension_method` wraps each of its handlers in the request span, one slot of
the shared in-flight count, and `_SKILLS_READ_LIMIT_S`. The token bucket is left out.
Each method makes one Skills API read. The bound holds without the bucket: a host calls
each method about once per session, the in-flight count admits a fixed number at once,
and `_SKILLS_READ_LIMIT_S` ends a slow one.

The two admission checks sit outside the call limit, so a refusal they
write is immediate and spends no time from it.

The refusals a parent writes itself (`rate_limited`, `service_unavailable`,
`tool_not_found`, `request_invalid`, `internal_error`) carry their envelope
in the text, and their code in `_meta`, through `common.mcp.refusal_result.refusal_result`,
as data-mcp's and analysis-mcp's `to_tool_result` do. A resource read has no envelope, so
its failures put the code at the head of the `ResourceError` text, as
`"<code>: <prose>"`, as data-mcp's artifact resource does.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from importlib import metadata
from typing import override

from analysis_mcp.server import healthz as analysis_healthz
from analysis_mcp.server import mcp as analysis_mcp
from common.materialisation.records.record_verdict import lookups_for_call
from common.materialisation.stores.holder import get_store as get_frame_store
from common.mcp.public_shape import on_public_surface
from common.service.auth import BearerTokenVerifier
from data_mcp.definitions.holder import get_store as get_definition_store
from data_mcp.server import healthz as data_healthz
from data_mcp.server import mcp as data_mcp
from data_mcp.skills.extension import HandlerGuard, SkillsExtension
from fastmcp import FastMCP
from fastmcp.resources.base import ResourceResult
from fastmcp.server.extensions import ServerExtension
from fastmcp.server.http import StarletteWithLifespan
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult
from mcp import types as mt
from presentation_mcp.server import healthz as presentation_healthz
from presentation_mcp.server import mcp as presentation_mcp
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import BaseRoute
from starlette.types import Lifespan, StatelessLifespan

from harness.public_mcp.server.admission import (
    CallLimit,
    ExternalCallBudget,
    InFlightLimit,
    PublicLimits,
    ToolCallRateLimit,
    ToolCost,
    check_costs_fit,
    external_deadline_s,
    guard_extension_method,
)
from harness.public_mcp.server.middleware import (
    ImportBareSpecs,
    MergedName,
    PublicArguments,
    RefuseRaisedErrors,
    ShapeResults,
)
from harness.public_mcp.server.next_line import NextLine
from harness.public_mcp.server.request_log import RequestLog

# Each mounted child with its own `/healthz` handler, which the parent's `/healthz`
# calls in process. An outside client reaches `write_component` only through `chart`,
# which holds each write to the rules for a card whose period follows the latest data
# (`harness.cards.rolling.cards`) as `harness.studio.clients.executor.McpExecutor` does for
# Studio's.
_CHILDREN: tuple[tuple[FastMCP, Callable[[Request], Awaitable[Response]]], ...] = (
    (data_mcp, data_healthz),
    (analysis_mcp, analysis_healthz),
    (presentation_mcp, presentation_healthz),
)


class _PublicParent(FastMCP):
    """A FastMCP parent whose HTTP app carries only the routes it registers.

    FastMCP copies every mounted child's `@custom_route` onto the parent's
    app, after the gated MCP route and outside the auth gate
    (`TransportMixin._get_additional_http_routes`). Every child registers
    `/healthz`, so each would sit, unreachable, under the parent's own.
    presentation-mcp's view files (`presentation_mcp.server.asset_routes`: the theme
    stylesheet, Prefab's renderer files and the fonts) are served apart, under
    `harness.settings.PRESENTATION_MCP_MOUNT_PATH`, at the URL
    `PRESENTATION_PUBLIC_URL` names.
    """

    @override
    def _get_additional_http_routes(self) -> list[BaseRoute]:
        return list(self._additional_http_routes)


def _skills_api_extension(guard: HandlerGuard) -> ServerExtension:
    return SkillsExtension(guard=guard)


def build_public_parent(
    *,
    name: str,
    instructions: str,
    limits: PublicLimits,
    costs: Mapping[str, ToolCost],
    merged_names: Mapping[str, MergedName],
    next_line: NextLine,
    call_limit_s: float,
    skills_extension: Callable[[HandlerGuard], ServerExtension] = _skills_api_extension,
    imported_tools: frozenset[str] = frozenset(),
    lifespan: Callable[[FastMCP], AbstractAsyncContextManager[None]] | None = None,
) -> FastMCP:
    """A public parent named `name` over data-mcp's, analysis-mcp's and
    presentation-mcp's server objects, listing every tool they serve.

    The caller hides the tools it does not serve, with `disable` and `enable`, since
    presentation-mcp mounts its tools at startup. The parent carries its own
    `BearerTokenVerifier`; a child's `auth` is never consulted under a parent. Call
    `common.service.auth.apply_gate` on the result before building its app, as for every
    other mount.

    `limits` holds the in-flight count and token bucket the parent admits calls
    under, and the Skills over MCP extension's methods take their slots from it too.
    `costs` names each tool's admission cost; a tool it does not name costs
    `UNIT_TOOL_COST`. A cost whose most does not fit `limits` raises `ValueError` naming
    the tool, since every call to it would be refused.
    `merged_names` maps each name no tool carries whose work a listed tool does, such
    as a tool `/mcp` once listed, to the call that does it (`MergedName`); a call to one
    refuses `tool_not_found` naming that call. `next_line` renders the `Next:` line of each
    result's moves as the parent offers them.
    `call_limit_s` is the longest a tool call or resource read runs.
    `data_mcp.skills.extension` builds the Skills over MCP extension from the guard each of its
    handlers runs under; by default it serves the Skills API's skills alone.
    `imported_tools` names the mounted child tools a call to which moves each version 1
    `spec_` id it passes alone to the `/v2` dataset dfo-apis imports it to first
    (`ImportBareSpecs`); a call to any other name imports none.
    `lifespan` is the parent's own, which FastMCP enters when the parent starts and
    before the children's; where `harness.server.create_app` serves the children on
    their own mounts first, they have started by then.

    `/healthz` reports each child's own `/healthz` payload under the child's
    name. It answers 200 with `status: "ok"` when every child answered 200
    with `status: "ok"` in its body, and 503 with `status: "degraded"`
    otherwise. presentation-mcp answers 200 with `status: "degraded"` when
    it started without the platform's tools, which it does only with
    `PRESENTATION_RELEASE_REQUIRED` false; otherwise it fails startup.
    """
    check_costs_fit(costs, limits)
    parent = _PublicParent(
        name=name,
        instructions=instructions,
        version=metadata.version("harness"),
        auth=BearerTokenVerifier(),
        lifespan=lifespan,
    )
    for child, _ in _CHILDREN:
        parent.mount(child)
    for middleware in (
        ExternalCallBudget(deadline_s=external_deadline_s(call_limit_s)),
        _RecordReads(),
        _PublicSurface(),
        RequestLog(),
        InFlightLimit(slots=limits.in_flight, costs=costs),
        ToolCallRateLimit(bucket=limits.bucket, costs=costs),
        CallLimit(limit_s=call_limit_s),
        next_line,
        ShapeResults(server=parent),
        RefuseRaisedErrors(server=parent, merged_names=merged_names),
        PublicArguments(),
        ImportBareSpecs(tools=imported_tools),
    ):
        parent.add_middleware(middleware)
    parent.add_extension(
        skills_extension(
            lambda method, handler: guard_extension_method(
                handler, method=method, in_flight=limits.in_flight
            )
        )
    )

    @parent.custom_route("/healthz", methods=["GET"])
    async def healthz(request: Request) -> JSONResponse:
        servers: dict[str, object] = {}
        healthy = True
        for child, child_healthz in _CHILDREN:
            response = await child_healthz(request)
            body = json.loads(bytes(response.body))
            servers[child.name] = body
            healthy = healthy and response.status_code == 200 and body.get("status") == "ok"
        return JSONResponse(
            {"status": "ok" if healthy else "degraded", "servers": servers},
            status_code=200 if healthy else 503,
        )

    return parent


class _RecordReads(Middleware):
    """Runs each tool call under one
    `common.materialisation.records.record_verdict.lookups_for_call`, so every read of a
    frame's mint record in it, the macros', `chart`'s and each in-process child verb's,
    reads the store and dfo-apis once per pair and answers one verdict."""

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        with lookups_for_call():
            return await call_next(context)


class _PublicSurface(Middleware):
    """Runs each resource read as a public one
    (`common.mcp.public_shape.on_public_surface`). A read on a child server directly, as
    Studio's in-process calls make, runs as that server's own."""

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        with on_public_surface():
            return await call_next(context)


def public_http_app(parent: FastMCP) -> StarletteWithLifespan:
    """The ASGI app serving `parent` at the root of whatever prefix mounts it.

    `path="/"` puts the MCP endpoint at the mount prefix itself, such as `/mcp/`;
    FastMCP's default path would stack a second `/mcp` under it. A bare
    prefix gets a 307 to the prefix with a trailing slash, so clients use the
    trailing slash. `stateless_http=True` serves a 2025-revision client without an
    `Mcp-Session-Id`, as the 2026-07-28 revision always is, so any instance
    serves any request. `json_response=False` keeps SSE responses.
    """
    return parent.http_app(
        transport="streamable-http", path="/", stateless_http=True, json_response=False
    )


def _installed_stores() -> dict[str, object]:
    """The process-wide stores the children's lifespans install at startup.

    data-mcp's lifespan sets the definition store on every entry, and
    analysis-mcp's (or data-mcp's, with a frame-store bucket) installs the
    frame store. data-mcp's upstream client holder is written only at
    shutdown, so a second entry could not change it at startup.
    """
    return {"definition store": get_definition_store(), "frame store": get_frame_store()}


def children_start_once[AppT](lifespan: Lifespan[AppT]) -> StatelessLifespan[AppT]:
    """Wrap a public parent's app `lifespan` to refuse startup if it re-ran a child's
    lifespan.

    Enter the wrapped lifespan after every child server's own, so the stores
    are installed before it starts. Each store must be the same
    object after the parent starts as before.
    """

    @asynccontextmanager
    async def checked(app: AppT) -> AsyncGenerator[None]:
        before = _installed_stores()
        async with lifespan(app):
            replaced = [
                name for name, store in _installed_stores().items() if store is not before[name]
            ]
            if replaced:
                raise RuntimeError(
                    f"a public MCP parent replaced the {' and '.join(replaced)} when it "
                    "started: it ran a child's lifespan a second time. Mount the same FastMCP "
                    "objects whose lifespans the app runs."
                )
            yield

    return checked
