"""The public MCP parent: a FastMCP server that mounts the children for outside clients.

It mounts the objects whose lifespans the app runs, since FastMCP counts a lifespan per object. A
second `FastMCP` with a child's lifespan would run it again and close the shared stores twice.

A parent's middleware runs only for calls that enter through it, so Studio's in-process calls never
meet it. The in-flight check is outside the token bucket, so a call it refuses spends no token, and
both are outside the call limit. A mounted child's extensions do not reach the parent, so it
registers the Skills over MCP extension itself.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from importlib import metadata
from typing import override

from analysis_mcp.server import healthz as analysis_healthz
from analysis_mcp.server import mcp as analysis_mcp
from common.materialisation.records.record_lookup import record_lookup_owners
from common.materialisation.records.record_verdict import lookups_for_call
from common.mcp.public_shape import on_public_surface
from common.service.auth import BearerTokenVerifier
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
    MergedName,
    PublicArguments,
    RefuseRaisedErrors,
    ShapeResults,
)
from harness.public_mcp.server.next_line import NextLine
from harness.public_mcp.server.request_log import RequestLog

# Each child with its `/healthz` handler. An outside client reaches `write_component` only through
# `chart`, which applies the rules for a card whose period follows the latest data.
_CHILDREN: tuple[tuple[FastMCP, Callable[[Request], Awaitable[Response]]], ...] = (
    (data_mcp, data_healthz),
    (analysis_mcp, analysis_healthz),
    (presentation_mcp, presentation_healthz),
)


class _PublicParent(FastMCP):
    """A FastMCP parent whose HTTP app has only the routes it registers.

    FastMCP copies every mounted child's `@custom_route` onto the parent's app, outside the auth
    gate. Each child's `/healthz` would also sit there unreachable.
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
    lifespan: Callable[[FastMCP], AbstractAsyncContextManager[None]] | None = None,
) -> FastMCP:
    """A public parent over the three children, listing every tool they serve.

    The caller hides the tools it does not serve, since presentation-mcp mounts its tools at
    startup. Call `common.service.auth.apply_gate` on the result before building its app. A child's
    `auth` is never consulted under a parent. `/healthz` answers 503 unless every child is `ok`.

    Raises:
        ValueError: A tool's cost does not fit `limits`.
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
    """Runs each tool call under one set of frame record reads.

    Every reader in it, in-process children included, then gets one verdict per frame.
    """

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        with lookups_for_call():
            return await call_next(context)


class _PublicSurface(Middleware):
    """Marks each resource read as public, so a view page names the parent's tools."""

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

    FastMCP's default path would stack a second `/mcp` under the prefix. A bare prefix gets a 307,
    so clients use the trailing slash. Stateless, so any instance serves any request.
    """
    return parent.http_app(
        transport="streamable-http", path="/", stateless_http=True, json_response=False
    )


def children_start_once[AppT](lifespan: Lifespan[AppT]) -> StatelessLifespan[AppT]:
    """Wrap `lifespan` to refuse startup if it ran a child's lifespan again.

    Each child's lifespan installs the process's dfo-apis client once, so the number of its holders
    has to stay the same.
    """

    @asynccontextmanager
    async def checked(app: AppT) -> AsyncGenerator[None]:
        before = record_lookup_owners()
        async with lifespan(app):
            if record_lookup_owners() != before:
                raise RuntimeError(
                    "a public MCP parent ran a child's lifespan a second time when it "
                    "started. Mount the same FastMCP objects whose lifespans the app runs."
                )
            yield

    return checked
