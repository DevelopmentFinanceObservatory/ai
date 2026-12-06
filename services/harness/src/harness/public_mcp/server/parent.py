"""The machinery of the public MCP parent: the builder, the admission limits, each
tool's admission cost, and the public call helpers.

The public parent is a FastMCP server that mounts data-mcp's, analysis-mcp's and
presentation-mcp's server objects unnamespaced and serves the tools it lists to
outside MCP clients. `harness.combined_mcp` builds the one at `/mcp/`. It mounts the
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

- `_ExternalCallBudget` runs each call under data-mcp's
  `EXTERNAL_CALL_BUDGET`, whose `get_data` deadline ends 3 s inside the
  call limit.
- `_RecordReads` runs each tool call under one `common.materialisation.records.record_verdict.lookups_for_call`,
  so the call reads each frame's mint record once and every reader in it, in-process
  children included, answers the same verdict.
- `_PublicSurface` runs each resource read as a public one
  (`common.mcp.public_shape.on_public_surface`), so presentation-mcp's view page names
  the parent's `describe` as the call its view re-reads a component with.
- `_RequestLog` runs each tool call, resource read and resource listing in a span the
  telemetry backend records, marks a refusal or a raised exception on that
  span, and logs its tool or resource URI, outcome code, protocol revision,
  caller, trace id, and the client's name, version and MCP Apps declaration.
  It logs each initialize request with the same client fields.
- `_InFlightLimit` refuses a tool call whose slots do not fit beside the calls already
  running on this instance, and a resource read or resource listing while
  `Settings.combined_mcp_max_in_flight` calls run.
- `_ToolCallRateLimit` draws each tool call's tokens from one token bucket.
- `_CallLimit` cancels a tool call or resource read still running at
  `EXTERNAL_CALL_LIMIT_S`, 45 s, and a resource listing, which reads the
  skill catalogue upstream (`data_mcp.skills.resources`), at
  `_SKILLS_READ_LIMIT_S`, 10 s.
- `harness.next_line.NextLine` appends the `Next:` line of the moves a result's
  `_meta` carries, as the parent offers them (`harness.next_line.Offer`), and drops
  them from `_meta`.
- `_ShapeResults` answers each call with `shape_result`, and drops `outputSchema`
  from `tools/list`.
- `_PublicArguments` lists each tool as `public_tool` declares it and calls it with
  `public_arguments`.
- `_RegisterBareSpecs` runs `register_bare_specs` before each call to a mounted child
  tool the caller names (`registered_tools`).
- `_RefuseRaisedErrors` answers a call that raised with a refusal: an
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
`_guard_extension_method` wraps each of its handlers in the request span, one slot of
the shared in-flight count, and `_SKILLS_READ_LIMIT_S`. The token bucket is left out.
Each method makes one Skills API read. The bound holds without the bucket: a host calls
each method about once per session, the in-flight count admits a fixed number at once,
and `_SKILLS_READ_LIMIT_S` ends a slow one.

The two admission checks sit outside the call limit, so a refusal they
write is immediate and spends no time from it.

The refusals a parent writes itself (`rate_limited`, `service_unavailable`,
`tool_not_found`, `request_invalid`, `internal_error`) carry their envelope
in the text, and their code in `_meta`, through `common.mcp.refusal_result.refusal_result`,
as data-mcp's and analysis-mcp's `to_tool_result` do. A resource read has no envelope, so its
failures put the code at the head of the `ResourceError` text, as
`"<code>: <prose>"`, as data-mcp's artifact resource does.

data-mcp limits the apis mint slots outside callers hold, since only it
knows when an upstream mint has ended (`data_mcp.get_data.ledger`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Generator,
    Mapping,
    Sequence,
)
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
from dataclasses import dataclass
from importlib import metadata
from typing import Any, override

from analysis_mcp.server import PUBLIC_SHAPES as ANALYSIS_PUBLIC_SHAPES
from analysis_mcp.server import healthz as analysis_healthz
from analysis_mcp.server import mcp as analysis_mcp
from common.materialisation.records.record_verdict import lookups_for_call
from common.materialisation.stores.holder import get_store as get_frame_store
from common.mcp.echoed_text import truncate_value
from common.mcp.public_shape import PublicShape, on_public_surface
from common.mcp.refusal import (
    REFUSAL_META_KEY,
    RetryMode,
    internal_error_message,
    log_unexpected_error,
)
from common.mcp.refusal_result import refusal_result
from common.service.auth import BearerTokenVerifier
from common.service.call_limit import EXTERNAL_CALL_MARGIN_S
from common.service.caller import MCP_CLIENT_NAME_LIMIT, current_caller, current_user_agent
from common.service.logging import JSON_FIELDS
from common.telemetry.tracing import EventLevel, RequestSpan, current_trace_id, use_request_span
from common.telemetry.uri_redaction import loggable_uri
from data_mcp.definitions.holder import get_store as get_definition_store
from data_mcp.definitions.registration import register_held_definition
from data_mcp.definitions.writes import SPEC_ID_PATTERN
from data_mcp.search.digest import render_digest
from data_mcp.search.result import (
    SEARCH_DOCUMENTS_META_KEY,
    SEARCH_ENVELOPE_META_KEY,
    SEARCH_REFUSED_META_KEY,
)
from data_mcp.server import PUBLIC_SHAPES as DATA_PUBLIC_SHAPES
from data_mcp.server import healthz as data_healthz
from data_mcp.server import mcp as data_mcp
from data_mcp.skills.extension import HandlerGuard, SkillsExtension
from data_mcp.upstream.deadline import (
    DEADLINE_RETRY_AFTER_S,
    EXTERNAL_CALL_BUDGET,
    CallBudget,
    use_call_budget,
)
from fastmcp import FastMCP
from fastmcp.apps import UI_EXTENSION_ID
from fastmcp.exceptions import FastMCPError, NotFoundError, ResourceError, ValidationError
from fastmcp.resources.base import Resource, ResourceResult
from fastmcp.server.extensions import ExtensionRequestHandler, ServerExtension
from fastmcp.server.http import StarletteWithLifespan
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.server.middleware.rate_limiting import TokenBucketRateLimiter
from fastmcp.tools.base import Tool, ToolResult
from mcp import types as mt
from mcp.server.context import ServerRequestContext
from mcp.shared.exceptions import MCPError
from mcp.types import TextContent
from mcp_types import INTERNAL_ERROR
from presentation_mcp.server import PUBLIC_SHAPES as PRESENTATION_PUBLIC_SHAPES
from presentation_mcp.server import healthz as presentation_healthz
from presentation_mcp.server import mcp as presentation_mcp
from presentation_mcp.tools import view_support
from pydantic import ValidationError as PydanticValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import BaseRoute
from starlette.types import Lifespan, StatelessLifespan

from harness.public_mcp.server.next_line import NextLine
from harness.settings import Settings

# The public parent logs under the logger name `/mcp`'s request lines have always
# carried, so a reader that selects them by logger keeps finding them.
logger = logging.getLogger("harness.combined_mcp")


# How the public parent shows and calls each tool whose form differs from its
# child's, listed on `/mcp` or run by a `run_steps` step or `chart`, as each child
# declares it beside the tool.
_PUBLIC_SHAPES: dict[str, PublicShape] = {
    **DATA_PUBLIC_SHAPES,
    **ANALYSIS_PUBLIC_SHAPES,
    **PRESENTATION_PUBLIC_SHAPES,
}

# Where `search`'s digest on the parent says to read what DFO holds: the parent lists no
# `sources` tool, and `describe` reads that catalogue.
PUBLIC_SOURCES_POINTER = (
    'To see what DFO holds and how each dataset is made, call `describe` with ref "sources".'
)

# The wait a caller is told before repeating a call the in-flight cap refused. A call
# runs for up to `EXTERNAL_CALL_LIMIT_S`, and most finish within a few seconds.
_IN_FLIGHT_RETRY_AFTER_S = 5.0

# The longest an extension method or a `resources/list` runs. Each makes one Skills
# API GET, which data-mcp does not cache, so this sits well above a slow read and
# well below the call limit. Omitting the token bucket holds because the in-flight
# count and this limit bound the reads a caller can have open, and a host lists once
# per session.
_SKILLS_READ_LIMIT_S = 10.0

# Each mounted child with its own `/healthz` handler, which the parent's `/healthz`
# calls in process. An outside client reaches `write_component` only through `chart`,
# which holds each write to the rules for a card whose period follows the latest data
# (`harness.rolling_cards`) as `harness.mcp_client.McpExecutor` does for Studio's.
_CHILDREN: tuple[tuple[FastMCP, Callable[[Request], Awaitable[Response]]], ...] = (
    (data_mcp, data_healthz),
    (analysis_mcp, analysis_healthz),
    (presentation_mcp, presentation_healthz),
)


@dataclass(frozen=True, slots=True)
class AdmissionCost:
    """What one tool call takes from the shared limits before it runs: `slots` of the
    in-flight count, held until it returns, and `tokens` from the token bucket."""

    slots: int = 1
    tokens: int = 1

    def __post_init__(self) -> None:
        if self.slots < 1 or self.tokens < 1:
            raise ValueError(f"an admission cost takes at least one of each, not {self}")


UNIT_COST = AdmissionCost()


@dataclass(frozen=True, slots=True)
class ToolCost:
    """A tool's admission cost: `most`, the most one call to it can take, and `of`,
    which reads a call's cost from the arguments its caller sent, before they are
    validated against the tool's input schema. Without `of`, every call costs `most`.

    `build_public_parent` refuses a cost whose `most` does not fit the shared limits,
    since every call to that tool would be refused. A call `of` prices over `most`
    raises `ValueError`.
    """

    most: AdmissionCost
    of: Callable[[Mapping[str, Any]], AdmissionCost] | None = None

    def __call__(self, arguments: Mapping[str, Any]) -> AdmissionCost:
        if self.of is None:
            return self.most
        cost = self.of(arguments)
        if cost.slots > self.most.slots or cost.tokens > self.most.tokens:
            raise ValueError(f"a call priced {cost} is over its tool's most, {self.most}")
        return cost


# The cost of a tool that runs one piece of work: one slot and one token, whatever the
# arguments.
UNIT_TOOL_COST = ToolCost(most=UNIT_COST)


@dataclass(frozen=True, slots=True)
class PublicLimits:
    """The admission limits the public parent draws from: one in-flight count and one
    token bucket."""

    in_flight: InFlightSlots
    bucket: TokenBucketRateLimiter

    @classmethod
    def from_settings(cls, settings: Settings) -> PublicLimits:
        """Limits sized by `settings`' `combined_mcp_max_in_flight`,
        `combined_mcp_requests_per_s` and `combined_mcp_burst`."""
        return cls(
            in_flight=InFlightSlots(max_in_flight=settings.combined_mcp_max_in_flight),
            bucket=TokenBucketRateLimiter(
                capacity=settings.combined_mcp_burst,
                refill_rate=settings.combined_mcp_requests_per_s,
            ),
        )


class _PublicParent(FastMCP):
    """A FastMCP parent whose HTTP app carries only the routes it registers.

    FastMCP copies every mounted child's `@custom_route` onto the parent's
    app, after the gated MCP route and outside the auth gate
    (`TransportMixin._get_additional_http_routes`). Every child registers
    `/healthz`, so each would sit, unreachable, under the parent's own.
    presentation-mcp's `/theme-{version}.css` is served apart, under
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
    registered_tools: frozenset[str] = frozenset(),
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
    under, and the Skills over MCP extension's methods take their slots from it too. `costs` names each
    tool's admission cost; a tool it does not name costs `UNIT_TOOL_COST`. A cost whose
    most does not fit `limits` raises `ValueError` naming the tool, since every call to
    it would be refused.
    `merged_names` maps each name no tool carries whose work a listed tool does, such
    as a tool `/mcp` once listed, to the call that does it (`MergedName`); a call to one
    refuses `tool_not_found` naming that call. `next_line` renders the `Next:` line of each result's moves as the
    parent offers them.
    `call_limit_s` is the longest a tool call or resource read runs.
    `data_mcp.skills.extension` builds the Skills over MCP extension from the guard each of its
    handlers runs under; by default it serves the Skills API's skills alone.
    `registered_tools` names the mounted child tools a call to which registers each bare
    `spec_` id it passes first (`_RegisterBareSpecs`); a call to any other name
    registers none.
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
    _check_costs_fit(costs, limits)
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
        _ExternalCallBudget(deadline_s=external_deadline_s(call_limit_s)),
        _RecordReads(),
        _PublicSurface(),
        _RequestLog(),
        _InFlightLimit(slots=limits.in_flight, costs=costs),
        _ToolCallRateLimit(bucket=limits.bucket, costs=costs),
        _CallLimit(limit_s=call_limit_s),
        next_line,
        _ShapeResults(server=parent),
        _RefuseRaisedErrors(server=parent, merged_names=merged_names),
        _PublicArguments(),
        _RegisterBareSpecs(tools=registered_tools),
    ):
        parent.add_middleware(middleware)
    parent.add_extension(
        skills_extension(
            lambda method, handler: _guard_extension_method(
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


def _check_costs_fit(costs: Mapping[str, ToolCost], limits: PublicLimits) -> None:
    """Raise `ValueError` naming the first tool in `costs` whose most takes more
    in-flight slots than `limits` holds or more tokens than its bucket holds."""
    max_in_flight = limits.in_flight.max_in_flight
    burst = limits.bucket.capacity
    for tool, cost in costs.items():
        if cost.most.slots > max_in_flight:
            raise ValueError(
                f"tool {tool!r} can take {cost.most.slots} in-flight slots, more than "
                f"combined_mcp_max_in_flight ({max_in_flight}), so it would always be refused"
            )
        if cost.most.tokens > burst:
            raise ValueError(
                f"tool {tool!r} can draw {cost.most.tokens} tokens, more than "
                f"combined_mcp_burst ({burst}), so it would always be refused"
            )


def _cost_of(
    costs: Mapping[str, ToolCost], context: MiddlewareContext[mt.CallToolRequestParams]
) -> AdmissionCost:
    """The admission cost of the call `context` carries."""
    return costs.get(context.message.name, UNIT_TOOL_COST)(context.message.arguments or {})


def _refusal(
    *,
    code: str,
    retry_mode: RetryMode,
    message: str,
    fix: dict[str, Any],
    retry_after_s: float | None = None,
) -> ToolResult:
    """A refusal the parent writes itself, built by `common.mcp.refusal_result.refusal_result`
    as the children's `to_tool_result` build theirs."""
    return refusal_result(
        code=code,
        retry_mode=retry_mode,
        message=message,
        fix=fix,
        retry_after_s=retry_after_s,
    )


def external_deadline_s(call_limit_s: float) -> float:
    """The deadline of a call through the server, which ends `EXTERNAL_CALL_MARGIN_S`
    before `call_limit_s` (half of it for a limit under twice the margin), so the
    refusal of what ran to the deadline reaches the caller before `_CallLimit` cancels the
    call. `get_data`'s budget and the chart's default deadline both follow it."""
    return max(call_limit_s - EXTERNAL_CALL_MARGIN_S, call_limit_s / 2)


class _ExternalCallBudget(Middleware):
    """Runs each tool call under `EXTERNAL_CALL_BUDGET` with the deadline `deadline_s`,
    which `get_data` reads to size its own. Studio's in-process call keeps the
    direct budget.

    That deadline ends `EXTERNAL_CALL_MARGIN_S` before the call limit, so `get_data`'s
    own refusal at its deadline reaches the caller before `_CallLimit` cancels the
    call."""

    def __init__(self, *, deadline_s: float) -> None:
        # The deadline is the server's own, never longer than its limit, so the standard
        # budget's reserves are scaled to fit it (all of them, so the standard deadline
        # keeps the standard reserves). `CallBudget` raises for a deadline no budget fits,
        # when the server is built.
        standard = EXTERNAL_CALL_BUDGET
        assert standard.deadline_s is not None
        scale = deadline_s / standard.deadline_s
        post = standard.post_mint_reserve_s * scale
        least_mint = standard.min_mint_timeout_s * scale
        self._budget = CallBudget(
            deadline_s=deadline_s,
            pre_mint_reserve_s=post + least_mint,
            mint_timeout_s=deadline_s - post,
            min_mint_timeout_s=least_mint,
            post_mint_reserve_s=post,
        )

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        with use_call_budget(self._budget):
            return await call_next(context)


class _RecordReads(Middleware):
    """Runs each tool call under one `common.materialisation.records.record_verdict.lookups_for_call`, so every
    read of a frame's mint record in it, the macros', `chart`'s and each in-process
    child verb's, reads the store and dfo-apis once per pair and answers one verdict."""

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        with lookups_for_call():
            return await call_next(context)


class _PublicSurface(Middleware):
    """Runs each resource read as a public one (`common.mcp.public_shape.on_public_surface`).
    A read on a child server directly, as Studio's in-process calls make, runs as
    that server's own."""

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        with on_public_surface():
            return await call_next(context)


class _RequestLog(Middleware):
    """Runs each tool call, resource read and resource listing in a recorded span,
    and logs one line for it: the tool, the outcome, the protocol revision, the
    caller, the trace id, the user agent, and the host fields. Logs one line for
    each initialize request too, with the same fields.

    `user_agent` is the request's whole `User-Agent`
    (`common.service.caller.current_user_agent`, cut to 256 characters), as a JSON
    string, or `None`. Every request carries it, so it names the client on the
    calls of a stateless session that log no `clientInfo`. The initialize line
    pairs it with `clientInfo`. It is the last field on both lines, because the
    log parser in dfo-analytics (`stg_mcp_calls.sql`) matches `client=`
    straight after the caller and absorbs everything after `client_version=` as a tail.

    The host fields name the client (`clientInfo`'s name and version) and say
    what it declared about drawing MCP Apps views. `views` is
    `presentation_mcp.tools.view_support` of its capabilities, the reading
    presentation-mcp's tools answer by, and `view_mime_types` the mime types
    it listed under the `io.modelcontextprotocol/ui` extension. A 2025-11-25
    client sends both on initialize, and its later requests reach this
    stateless server with neither, so they log no client and `views=unknown`.
    A 2026-07-28 client sends its capabilities on every request, and its
    client info when it chooses to. Every client-supplied string is cut to
    `_CLIENT_TEXT_LIMIT` characters and written as a JSON string, so it cannot
    forge another field. The caller is written bare when it is a plain token, and
    otherwise as a JSON string with no space in it (`_loggable_caller`). A resource read logs its URI as `uri`: a `ui://` URI
    whole, and any other URI as its scheme and host alone.

    fastmcp opens a SERVER span per request around this whole chain, and an
    `internal_error`'s logged trace id (`common.mcp.refusal.log_unexpected_error`) is
    that span's trace. `common.telemetry.tracing.use_request_span` covers the two cases where
    that trace would not open in the backend: under Langfuse, which exports
    only its own spans, it adds a Langfuse observation in the same trace; with
    no tracer provider it makes one random id current, so the log lines of one
    call still agree. A tool call's observation is named for the tool as
    the log line writes it; a resource read's has a fixed name, since a
    `dfo://artifact` URI is a bearer credential.

    The outcome is `ok`, the refusal's code, or the name of the exception the
    call raised. A refusal's code is the one every mounted service writes in
    the result's `_meta` under `REFUSAL_META_KEY` (`common.mcp.refusal.refusal_meta`),
    since presentation-mcp's `structuredContent` names it `error`, or holds a
    view in its place for an MCP Apps host. No line carries a header other than
    the caller and the user agent, a tool's arguments or its result.
    The span records a refusal at the level `_refusal_level` gives its code,
    and `use_request_span` records a raised exception as an `ERROR`. A call
    that succeeds keeps the default level.
    """

    @override
    async def on_initialize(
        self,
        context: MiddlewareContext[mt.InitializeRequest],
        call_next: CallNext[mt.InitializeRequest, mt.InitializeResult | None],
    ) -> mt.InitializeResult | None:
        params = context.message.params if context.message is not None else None
        try:
            result = await call_next(context)
        except Exception as exc:
            _log_initialize(params, outcome=type(exc).__name__, revision=None)
            raise
        revision = result.protocol_version if result is not None else None
        _log_initialize(params, outcome="ok", revision=revision)
        return result

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        raw_name = context.message.name[:_CLIENT_TEXT_LIMIT]
        name = _loggable_tool_name(context.message.name)
        subject = f"tool={name}"
        with use_request_span(f"combined mcp tools/call {name}") as span:
            try:
                result = await call_next(context)
            except Exception as exc:
                _log_request(context, subject=subject, outcome=type(exc).__name__, tool=raw_name)
                raise
            outcome = _record_refusal(span, result) if result.is_error else "ok"
            _log_request(context, subject=subject, outcome=outcome, tool=raw_name)
            return result

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        uri = loggable_uri(str(context.message.uri))
        with use_request_span("combined mcp resources/read"):
            try:
                result = await call_next(context)
            except Exception as exc:
                _log_request(context, subject="resource", outcome=type(exc).__name__, uri=uri)
                raise
            _log_request(context, subject="resource", outcome="ok", uri=uri)
            return result

    @override
    async def on_list_resources(
        self,
        context: MiddlewareContext[mt.ListResourcesRequest],
        call_next: CallNext[mt.ListResourcesRequest, Sequence[Resource]],
    ) -> Sequence[Resource]:
        with use_request_span("combined mcp resources/list"):
            try:
                result = await call_next(context)
            except Exception as exc:
                _log_request(context, subject="resource_list", outcome=type(exc).__name__)
                raise
            _log_request(context, subject="resource_list", outcome="ok")
            return result


# Refusal codes a call's span records as an `ERROR`: the server or a service behind
# it failed. presentation-mcp answers `transient_unavailable` when the platform
# could not be reached or failed, and passes on the platform's `timeout`. The
# platform's `release_mismatch` is a catalogue release this deployment does not
# serve, or a stored payload awaiting migration (503), and `capability_unavailable`
# a surface or format this deployment does not mount (501).
# `service_unavailable` includes a call the frame row budget (`common.service.row_budget`)
# had no room for, which marks an instance sized below its load, as data-mcp's
# `mint_slots_full` does for apis mint slots. `run_steps` answers `steps_not_run` when
# the call's deadline cut a step of a plan none of whose steps refused.
# `operation_still_processing` is a call still running, which the caller collects
# later, so it keeps the default level. Every other refusal answers something the
# caller can change or wait out, and is a `WARNING`.
_ERROR_CODES = frozenset(
    {
        "upstream_error",
        "service_unavailable",
        "internal_error",
        "frame_integrity_failed",
        "transient_unavailable",
        "timeout",
        "release_mismatch",
        "capability_unavailable",
        "steps_not_run",
    }
)


def _refusal_level(code: str | None) -> EventLevel:
    """The level a refusal with `code` gives its call's span. A refusal with no
    code breaks the envelope every tool writes, so it is an `ERROR`."""
    if code is None or code in _ERROR_CODES:
        return "ERROR"
    if code == "operation_still_processing":
        return "DEFAULT"
    return "WARNING"


def _record_refusal(span: RequestSpan, result: ToolResult) -> str:
    """Mark `span` with the refusal `result` carries and return its code, `error`
    for a refusal with none. The code and the upstream service's own are read
    from `result`'s `_meta` under `REFUSAL_META_KEY`. The status message is the
    code, followed by `: <upstream_code>` when the refusal names one."""
    refusal = (result.meta or {}).get(REFUSAL_META_KEY) or {}
    raw_code = refusal.get("code")
    code = str(raw_code) if raw_code else None
    upstream_code = refusal.get("upstream_code")
    outcome = code or "error"
    span.record_outcome(
        level=_refusal_level(code),
        status_message=f"{outcome}: {upstream_code}" if upstream_code else outcome,
    )
    return outcome


# The longest client-supplied string a log line carries, and the most mime types.
_CLIENT_TEXT_LIMIT = MCP_CLIENT_NAME_LIMIT
_MIME_TYPES_LIMIT = 8
# A tool name the log line writes bare.
_TOOL_NAME = re.compile(rf"[A-Za-z0-9_.\-]{{1,{_CLIENT_TEXT_LIMIT}}}")
# A caller the log line writes bare.
_CALLER_TOKEN = re.compile(r"[A-Za-z0-9_.:@/+\-]+")


def _log_request(
    context: MiddlewareContext[Any],
    *,
    subject: str,
    outcome: str,
    uri: str | None = None,
    tool: str | None = None,
) -> None:
    """Log one call. The message is the line dfo-analytics' `stg_mcp_calls.sql` and
    `stg_mcp_call_lines.sql` read. The record also carries each key of it as a
    `JSON_FIELDS` field of the same name, with the value decoded (a string unquoted, an
    absent value `None`). `tool` is the name cut to `_CLIENT_TEXT_LIMIT` characters. It
    is `None` outside a tool call, and then the `tool` field is left out."""
    fastmcp_context = context.fastmcp_context
    request_context = fastmcp_context.request_context if fastmcp_context else None
    try:
        session = fastmcp_context.session if fastmcp_context else None
    except RuntimeError:
        session = None
    if session is None:
        # A call with no session is answered as `UNDECLARED`, which empty capabilities give.
        client_info = None
        capabilities = mt.ClientCapabilities()
    else:
        client_info = session.client_params.client_info if session.client_params else None
        capabilities = session.client_capabilities
    revision = request_context.protocol_version if request_context else None
    caller = current_caller()
    trace_id = current_trace_id()
    host = _host_values(client_info=client_info, capabilities=capabilities)
    user_agent = current_user_agent()
    fields: dict[str, Any] = {
        **({"tool": tool} if tool is not None else {}),
        "outcome": outcome,
        "revision": revision,
        "caller": caller,
        "trace_id": trace_id,
        **host,
        **({"uri": uri[:_CLIENT_TEXT_LIMIT]} if uri is not None else {}),
        "user_agent": user_agent,
    }
    logger.info(
        "combined mcp call %s outcome=%s revision=%s caller=%s trace_id=%s %s%s user_agent=%s",
        subject,
        outcome,
        revision,
        _loggable_caller(caller),
        trace_id,
        _format_host(host),
        f" uri={_client_text(uri)}" if uri is not None else "",
        _user_agent(),
        extra={JSON_FIELDS: fields},
    )


def _log_initialize(
    params: mt.InitializeRequestParams | None,
    *,
    outcome: str,
    revision: str | None,
) -> None:
    """Log an initialize request, whose `params` carry a 2025-11-25 client's
    `clientInfo` and capabilities. `revision` is the one the server answered with."""
    logger.info(
        "combined mcp initialize outcome=%s revision=%s caller=%s %s user_agent=%s",
        outcome,
        revision,
        _loggable_caller(current_caller()),
        _host_fields(
            client_info=params.client_info if params else None,
            capabilities=params.capabilities if params else None,
        ),
        _user_agent(),
    )


def _host_fields(
    *,
    client_info: mt.Implementation | None,
    capabilities: mt.ClientCapabilities | None,
) -> str:
    """The `client`, `client_version`, `views` and `view_mime_types` message keys."""
    return _format_host(_host_values(client_info=client_info, capabilities=capabilities))


def _host_values(
    *,
    client_info: mt.Implementation | None,
    capabilities: mt.ClientCapabilities | None,
) -> dict[str, Any]:
    """The `client`, `client_version`, `views` and `view_mime_types` values, cut
    to their limits and not yet quoted; absent ones are `None`.

    `views` is `view_support(capabilities)`.
    `view_mime_types` lists what the client put under the MCP Apps
    extension's `mimeTypes`, and is `None` when it listed none.
    """
    settings = (capabilities.extensions or {}).get(UI_EXTENSION_ID) if capabilities else None
    mime_types = settings.get("mimeTypes") if isinstance(settings, dict) else None
    listed = (
        [str(mime)[:_CLIENT_TEXT_LIMIT] for mime in mime_types[:_MIME_TYPES_LIMIT]]
        if isinstance(mime_types, list)
        else None
    )
    return {
        "client": client_info.name[:_CLIENT_TEXT_LIMIT] if client_info else None,
        "client_version": client_info.version[:_CLIENT_TEXT_LIMIT] if client_info else None,
        "views": view_support(capabilities),
        "view_mime_types": listed,
    }


def _format_host(host: dict[str, Any]) -> str:
    """`host` (from `_host_values`) as the message keys, text as JSON strings."""
    name = None if host["client"] is None else json.dumps(host["client"])
    version = None if host["client_version"] is None else json.dumps(host["client_version"])
    listed = None if host["view_mime_types"] is None else json.dumps(host["view_mime_types"])
    return f"client={name} client_version={version} views={host['views']} view_mime_types={listed}"


def _user_agent() -> str | None:
    """The `user_agent` field: `current_user_agent` as a JSON string, or `None`."""
    user_agent = current_user_agent()
    return None if user_agent is None else json.dumps(user_agent)


def _client_text(text: str) -> str:
    """`text`, cut to `_CLIENT_TEXT_LIMIT` characters, as a JSON string."""
    return json.dumps(text[:_CLIENT_TEXT_LIMIT])


def _loggable_caller(caller: str | None) -> str | None:
    """`caller`, cut to `_CLIENT_TEXT_LIMIT` characters, bare when it is a plain token,
    such as `ip:...` or `conversation:...`, and otherwise as a JSON string with its
    spaces escaped, since a client sets the header and the log parser splits fields at
    ` trace_id=` and ` client=`."""
    if caller is None:
        return None
    caller = caller[:_CLIENT_TEXT_LIMIT]
    if _CALLER_TOKEN.fullmatch(caller):
        return caller
    return json.dumps(caller).replace(" ", "\\u0020")


def _loggable_tool_name(name: str) -> str:
    """`name` bare when it is a plain tool name, and as a JSON string otherwise,
    since a client can send any string, including one that is no tool's."""
    return name if _TOOL_NAME.fullmatch(name) else _client_text(name)


class InFlightSlots:
    """The count of calls running on this instance, out of `max_in_flight`.

    The check and the count's update run on the event loop with no await between
    them, so concurrent calls need no lock. Every public parent in a process holds
    the same one (`PublicLimits`).
    """

    def __init__(self, *, max_in_flight: int) -> None:
        self.max_in_flight = max_in_flight
        self.count = 0

    def fits(self, slots: int = 1) -> bool:
        """Whether `slots` more fit beside the calls running."""
        return self.count + slots <= self.max_in_flight

    def full_prose(self) -> str:
        """The sentence a refusal over the cap opens with."""
        return (
            f"This server is already running as many calls as it runs at once "
            f"({self.max_in_flight})."
        )

    def refused(self, *, retry: str) -> MCPError:
        """The `-32603` a JSON-RPC request over the cap fails with; `retry` opens
        the sentence naming the wait."""
        return MCPError(
            code=INTERNAL_ERROR,
            message=f"rate_limited: {self.full_prose()} {retry} after "
            f"{_IN_FLIGHT_RETRY_AFTER_S:g}s.",
        )

    @contextmanager
    def slot(self, slots: int = 1) -> Generator[None]:
        """Count the block as `slots` calls in flight."""
        self.count += slots
        try:
            yield
        finally:
            self.count -= slots


class _InFlightLimit(Middleware):
    """Refuses a tool call whose slots do not fit in `slots`, and a resource read or
    resource listing while it is full.

    The token bucket limits how often calls start; this limits how many run at
    once on this instance. A tool call holds the slots its `ToolCost` in `costs`
    names. Over the cap, a tool call refuses `rate_limited` and a resource read fails
    with a `ResourceError` marked `rate_limited`. A resource listing fails with
    `-32603` marked the same way, as does an extension method, which takes its slot
    through `_guard_extension_method`. FastMCP answers any other exception a listing
    raises with fixed text. None waits for a slot, since a queued call would spend
    its own time limit waiting.
    """

    def __init__(self, *, slots: InFlightSlots, costs: Mapping[str, ToolCost]) -> None:
        self._slots = slots
        self._costs = costs

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        slots = _cost_of(self._costs, context).slots
        if not self._slots.fits(slots):
            return _refusal(
                code="rate_limited",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
                message=f"{self._slots.full_prose()} Repeat the call unchanged after "
                f"{_IN_FLIGHT_RETRY_AFTER_S:g}s.",
                fix={"max_in_flight": self._slots.max_in_flight},
                retry_after_s=_IN_FLIGHT_RETRY_AFTER_S,
            )
        with self._slots.slot(slots):
            return await call_next(context)

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        if not self._slots.fits():
            raise ResourceError(
                f"rate_limited: {self._slots.full_prose()} Read the resource again after "
                f"{_IN_FLIGHT_RETRY_AFTER_S:g}s."
            )
        with self._slots.slot():
            return await call_next(context)

    @override
    async def on_list_resources(
        self,
        context: MiddlewareContext[mt.ListResourcesRequest],
        call_next: CallNext[mt.ListResourcesRequest, Sequence[Resource]],
    ) -> Sequence[Resource]:
        if not self._slots.fits():
            logger.warning("combined mcp: resources/list refused over the in-flight cap")
            raise self._slots.refused(retry="List the resources again")
        with self._slots.slot():
            return await call_next(context)


def _guard_extension_method(
    handler: ExtensionRequestHandler, *, method: str, in_flight: InFlightSlots
) -> ExtensionRequestHandler:
    """`handler` run as middleware runs a resource read: in a request span, in a slot of
    `in_flight`, and within `_SKILLS_READ_LIMIT_S`.

    Over the in-flight cap it fails at once with `-32603`, as does a call the
    limit stops. An exception that is not an `MCPError`, which the handler
    raises with text written for the caller, fails with fixed `internal_error`
    text, and the exception is logged under a trace id.
    """

    async def guarded(ctx: ServerRequestContext[Any, Any], params: Any) -> Any:
        with use_request_span(f"combined mcp {method}"):
            if not in_flight.fits():
                raise in_flight.refused(retry="Repeat the request")
            with in_flight.slot():
                limit = asyncio.timeout(_SKILLS_READ_LIMIT_S)
                try:
                    async with limit:
                        return await handler(ctx, params)
                except MCPError:
                    raise
                except Exception as exc:
                    if isinstance(exc, TimeoutError) and limit.expired():
                        raise _extension_method_stopped(method) from None
                    log_unexpected_error(logger, f"combined mcp: {method}")
                    raise MCPError(
                        code=INTERNAL_ERROR,
                        message="internal_error: " + internal_error_message(subject=method),
                    ) from None

    return guarded


def _extension_method_stopped(method: str) -> MCPError:
    logger.warning("combined mcp: %s stopped at the %gs limit", method, _SKILLS_READ_LIMIT_S)
    return MCPError(
        code=INTERNAL_ERROR,
        message=(
            f"service_unavailable: {method} did not finish within the "
            f"{_SKILLS_READ_LIMIT_S:g}s this server allows it, so it was stopped. "
            f"Repeat it after {DEADLINE_RETRY_AFTER_S:g}s."
        ),
    )


class _ToolCallRateLimit(Middleware):
    """Draws each tool call's tokens from `bucket`, and refuses a call whose tokens
    the bucket does not hold `rate_limited`. The call draws all of them or none.

    The bucket is shared by every caller on this instance. Only `tools/call`
    draws on it. Initialize, `tools/list`, resource reads and pings pass
    untouched, since a host sends several of them around each tool call, and
    a session DELETE never reaches middleware.
    """

    def __init__(self, *, bucket: TokenBucketRateLimiter, costs: Mapping[str, ToolCost]) -> None:
        self._bucket = bucket
        self._costs = costs

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        if not await self._bucket.consume(_cost_of(self._costs, context).tokens):
            retry_after_s = max(1.0, 1 / self._bucket.refill_rate)
            return _refusal(
                code="rate_limited",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
                message=(
                    "This server is receiving more calls than it accepts across all of "
                    f"its callers. Repeat the call unchanged after {retry_after_s:.1f}s."
                ),
                fix={},
                retry_after_s=retry_after_s,
            )
        return await call_next(context)


class _CallLimit(Middleware):
    """Cancels a tool call or resource read still running after `limit_s` seconds,
    and a resource listing after `_SKILLS_READ_LIMIT_S`.

    A tool call over the limit refuses `service_unavailable` with
    `retry_after_delay`, naming the tool and the limit, as data-mcp refuses
    work its own deadline left no time for. A resource read over it fails with
    a `ResourceError` marked `service_unavailable`, and a listing with `-32603`
    marked the same way.

    A listing's one slow part is data-mcp's read of the skill catalogue, the
    same Skills API read an extension method makes, so it shares that
    method's limit and stays well inside the upstream client's 120 s retry budget.

    Cancelling unwinds the call. The upstream client's connection pool closes
    the connection a cancelled request held, and a `get_data` mint POST
    cancelled while it waits keeps its mint-ledger slot until apis has
    stopped running the mint (`data_mcp.mint_ledger`). Work a tool handed to
    a thread runs to its end, and its result is dropped.
    """

    def __init__(self, *, limit_s: float) -> None:
        self._limit_s = limit_s

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        result = await self._within_limit(call_next(context))
        if not isinstance(result, _Stopped):
            return result
        name = context.message.name
        logger.warning("combined mcp: tool %s stopped at the %gs call limit", name, self._limit_s)
        return _refusal(
            code="service_unavailable",
            retry_mode=RetryMode.RETRY_AFTER_DELAY,
            message=(
                f"{name} did not finish within the {self._limit_s:g}s this server allows "
                f"a call, so the call was stopped. Repeat it unchanged after "
                f"{DEADLINE_RETRY_AFTER_S:g}s."
            ),
            fix={"tool": name, "limit_s": self._limit_s},
            retry_after_s=DEADLINE_RETRY_AFTER_S,
        )

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        result = await self._within_limit(call_next(context))
        if not isinstance(result, _Stopped):
            return result
        logger.warning("combined mcp: resource read stopped at the %gs call limit", self._limit_s)
        raise ResourceError(
            f"service_unavailable: reading this resource did not finish within the "
            f"{self._limit_s:g}s this server allows a request, so it was stopped. Read it "
            f"again after {DEADLINE_RETRY_AFTER_S:g}s."
        )

    @override
    async def on_list_resources(
        self,
        context: MiddlewareContext[mt.ListResourcesRequest],
        call_next: CallNext[mt.ListResourcesRequest, Sequence[Resource]],
    ) -> Sequence[Resource]:
        result = await self._within_limit(call_next(context), limit_s=_SKILLS_READ_LIMIT_S)
        if not isinstance(result, _Stopped):
            return result
        logger.warning(
            "combined mcp: resources/list stopped at the %gs limit", _SKILLS_READ_LIMIT_S
        )
        raise MCPError(
            code=INTERNAL_ERROR,
            message=f"service_unavailable: listing resources did not finish within the "
            f"{_SKILLS_READ_LIMIT_S:g}s this server allows it, so it was stopped. List them "
            f"again after {DEADLINE_RETRY_AFTER_S:g}s.",
        )

    async def _within_limit[T](
        self, call: Awaitable[T], *, limit_s: float | None = None
    ) -> T | _Stopped:
        """`call`'s result, or `_Stopped` when the limit cancelled it. `limit_s`
        defaults to this middleware's call limit.

        A `TimeoutError` the call raised itself, rather than the limit's, is
        re-raised.
        """
        timeout = asyncio.timeout(self._limit_s if limit_s is None else limit_s)
        try:
            async with timeout:
                return await call
        except TimeoutError:
            if not timeout.expired():
                raise
        return _Stopped()


class _Stopped:
    """What `_CallLimit._within_limit` returns for a call the limit cancelled."""


def shape_result(result: ToolResult, *, tool: Tool | None) -> ToolResult:
    """`result` of a call to `tool` as a public parent answers it: without
    `structuredContent` and without `search`'s envelope in `_meta`, and `search`'s
    digest rendered again from that envelope for the parent's own calls
    (`PUBLIC_SOURCES_POINTER`).

    The digest in `content` is the surface built for a model. A tool whose
    `tools/list` entry declares `_meta.ui.resourceUri` is an MCP App tool: its result
    carries the view's layout in `structuredContent` and the values the view binds in
    `_meta`, which the host's renderer reads. Its results pass whole, found from the
    tool's declaration, so a new app tool needs no change here. Refusals pass whole
    from every tool. `search` puts the whole upstream envelope in its result's `_meta`
    under `SEARCH_ENVELOPE_META_KEY` for the harness's own readers, which call
    data-mcp in process. An outside client has no reader for it, and it runs to
    tens of kilobytes, so the rest of `_meta` passes and that key does not. The
    documentation of the sources a catalogue answer names
    (`SEARCH_DOCUMENTS_META_KEY`) and the codes of the reads that were refused
    (`SEARCH_REFUSED_META_KEY`) go into the digest rendered again, and their keys
    leave `_meta` too.
    """
    if result.is_error or _declares_app_view(tool):
        return result
    meta = {
        key: value
        for key, value in (result.meta or {}).items()
        if key not in (SEARCH_ENVELOPE_META_KEY, SEARCH_DOCUMENTS_META_KEY, SEARCH_REFUSED_META_KEY)
    }
    envelope = (result.meta or {}).get(SEARCH_ENVELOPE_META_KEY)
    documents = (result.meta or {}).get(SEARCH_DOCUMENTS_META_KEY)
    refused = (result.meta or {}).get(SEARCH_REFUSED_META_KEY)
    content = result.content
    if tool is not None and tool.name == "search" and isinstance(envelope, Mapping):
        digest = render_digest(
            envelope,
            sources_pointer=PUBLIC_SOURCES_POINTER,
            documents=documents if isinstance(documents, Mapping) else None,
            refused=refused if isinstance(refused, Mapping) else None,
        )
        content = [TextContent(type="text", text=digest)]
    return ToolResult(content=content, meta=meta or None)


def public_arguments(name: str, sent: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments the child's tool `name` runs with when a public caller sends
    `sent`: `sent` with its `PublicShape.forced` arguments written over it.

    `sent` naming an argument the public form hides and does not force raises the
    `ValidationError` an unlisted name raises, which a public parent refuses as
    `request_invalid` before the child validates or runs the call. A forced argument
    the caller sends is accepted and overwritten, since clients send `get_data`'s
    `place_types`.
    """
    shape = _PUBLIC_SHAPES.get(name)
    if shape is None:
        return dict(sent)
    if hidden := [
        argument for argument in sent if argument in shape.hidden and argument not in shape.forced
    ]:
        raise ValidationError(f"{name} takes no {', '.join(hidden)}") from (
            PydanticValidationError.from_exception_data(
                name,
                [
                    {
                        "type": "unexpected_keyword_argument",
                        "loc": (argument,),
                        "input": sent[argument],
                    }
                    for argument in hidden
                ],
            )
        )
    return {**sent, **shape.forced}


async def register_bare_specs(name: str, arguments: Mapping[str, Any]) -> ToolResult | None:
    """Register with dfo-apis the definition of each `spec_` id `arguments` pass
    alone, before tool `name` runs with them, so an id fresh from `search` reads as
    `get_data` would mint it (`data_mcp.definitions.registration`).

    Each id registers once a process. A failure a retry may mend lets the call run,
    and the refusal of a registration dfo-apis refuses with a 4xx is returned, in
    `name`'s name, to answer the call. Studio goes through `get_data`, which
    registers as it mints.
    """
    outcomes = await asyncio.gather(
        *(register_held_definition(spec_id, tool=name) for spec_id in _bare_spec_ids(arguments))
    )
    return next((outcome for outcome in outcomes if outcome is not None), None)


class _ShapeResults(Middleware):
    """Answers each call with `shape_result`, and drops `outputSchema` from
    `tools/list`.

    A TypeScript-SDK client rejects a result without structured content from a tool
    that declares an output schema, so `tools/list` drops every tool's schema. Both
    apply to every tool the parent serves: a mounted child's, and a tool the parent
    registers itself, such as `run_steps`, `chart` and `describe`.
    """

    def __init__(self, *, server: FastMCP) -> None:
        self._server = server

    @override
    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        return [
            tool.model_copy(update={"output_schema": None}) for tool in await call_next(context)
        ]

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        result = await call_next(context)
        if result.is_error:
            return result
        return shape_result(result, tool=await self._server.get_tool(context.message.name))


class _PublicArguments(Middleware):
    """Lists each tool as `public_tool` declares it, and calls it with
    `public_arguments`.

    The `ValidationError` `public_arguments` raises for a hidden argument reaches
    `_RefuseRaisedErrors`, which refuses it as `request_invalid`."""

    @override
    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        return [public_tool(tool) for tool in await call_next(context)]

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        sent = context.message.arguments or {}
        arguments = public_arguments(context.message.name, sent)
        if arguments == sent:
            return await call_next(context)
        message = context.message.model_copy(update={"arguments": arguments})
        return await call_next(context.copy(message=message))


# The arguments that name a frame, and the intent member of `write_component` that does.
_FRAME_ARGUMENTS = ("frame_ref", "right_frame_ref", "denominator_frame_ref")
_BARE_SPEC_ID = re.compile(SPEC_ID_PATTERN)


def _bare_spec_ids(arguments: Mapping[str, Any]) -> list[str]:
    """The `spec_` ids `arguments` pass alone, each once."""
    intent = arguments.get("intent")
    frames = [
        *(arguments.get(name) for name in _FRAME_ARGUMENTS),
        intent.get("frame_ref") if isinstance(intent, dict) else None,
    ]
    return list(
        dict.fromkeys(
            spec_id
            for frame in frames
            if isinstance(frame, dict)
            and frame.get("content_version") is None
            and isinstance(spec_id := frame.get("spec_id"), str)
            and _BARE_SPEC_ID.match(spec_id)
        )
    )


class _RegisterBareSpecs(Middleware):
    """Runs `register_bare_specs` before each call to one of `tools`, mounted child tools
    the parent lists. A registration dfo-apis refuses with a 4xx answers the call. A name
    outside them, disabled or misspelt, never reaches dfo-apis. The parent's own tools,
    such as `run_steps`, `chart` and `describe`, check their arguments first, and their
    `harness.public_mcp.ops.ChildExecutor` registers before each child call it sends.
    """

    def __init__(self, *, tools: frozenset[str]) -> None:
        self._tools = tools

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        if context.message.name not in self._tools:
            return await call_next(context)
        refused = await register_bare_specs(context.message.name, context.message.arguments or {})
        if refused is not None:
            return refused
        return await call_next(context)


def public_tool(tool: Tool) -> Tool:
    """`tool` as a public parent lists it, under its child's `PublicShape`:
    the shape's paragraphs after the child's description, and every property the
    shape hides left out wherever the schema holds one. A tool with no shape is
    listed as its server declares it. Each tool's annotations carry its title."""
    if tool.annotations is not None and tool.title:
        tool = tool.model_copy(
            update={"annotations": tool.annotations.model_copy(update={"title": tool.title})}
        )
    shape = _PUBLIC_SHAPES.get(tool.name)
    if shape is None:
        return tool
    return tool.model_copy(
        update={
            "description": "\n\n".join((tool.description or "", *shape.paragraphs)),
            "parameters": shape.parameters(tool.parameters),
        }
    )


def _declares_app_view(tool: Tool | None) -> bool:
    """Whether `tool` declares an MCP App view, `_meta.ui.resourceUri`, in `tools/list`."""
    ui = (tool.meta or {}).get("ui") if tool is not None else None
    return isinstance(ui, dict) and bool(ui.get("resourceUri"))


class _RefuseRaisedErrors(Middleware):
    """Answers a tool call that raised with a refusal in the envelope a model reads.

    fastmcp reports a raised call to the client as bare text with no code or
    retry mode. This middleware sits inside every other but `_PublicArguments`,
    so it sees what the call raised and what `_PublicArguments` raised for it:

    - `NotFoundError`, a name no tool carries: `tool_not_found`, naming the
      tools `server` serves. The parent resolves the name before any child
      sees the call. A name in `merged_names` is answered with the listed
      call that does its work instead.
    - `ValidationError`, arguments that fail the tool's input schema:
      `request_invalid`, whose `fix` holds `problems`, one `field: problem`
      line per error pydantic found, and `accepted`, the arguments the tool's
      listing (`public_tool`) declares.
    - Any other exception, which fastmcp has already wrapped in a `ToolError`
      for an exception the tool raised: `internal_error`, which repeating the
      call will not clear. Its text can hold a bucket path or a service
      account, so the exception is logged under a trace id and the refusal
      carries fixed text.

    A resource read that raised gets the same split. fastmcp raises an error
    written for the caller (an unknown URI, and every failure of data-mcp's
    artifact resource, which logs its own) as is, and wraps any other
    exception in a `ResourceError` raised from it. An error with a `__cause__`
    is therefore one fastmcp wrapped, and fails with fixed `internal_error`
    text.
    Log lines leave out the URI, since a `dfo://artifact` URI is a bearer
    credential.

    A call made on a child server directly, as Studio's in-process calls are,
    never passes through here and keeps fastmcp's own reporting.
    """

    def __init__(
        self,
        *,
        server: FastMCP,
        merged_names: Mapping[str, MergedName],
    ) -> None:
        self._server = server
        self._merged_names = merged_names

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        name = context.message.name
        try:
            return await call_next(context)
        except NotFoundError:
            if name in self._merged_names:
                return _merged_name_refusal(name, self._merged_names[name])
            tools = sorted(
                tool.name for tool in await self._server.list_tools(run_middleware=False)
            )
            return _refusal(
                code="tool_not_found",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=(
                    f"No tool is named {truncate_value(name)!r}. Call one of: {', '.join(tools)}."
                ),
                fix={"tools": tools},
            )
        except ValidationError as exc:
            tool = await self._server.get_tool(name)
            parameters = public_tool(tool).parameters if tool is not None else {}
            problems = _problems(exc, parameters)
            return _refusal(
                code="request_invalid",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=(
                    f"The arguments to {name} do not match its input schema: "
                    f"{'; '.join(problems)}. Correct them and call again."
                ),
                fix={
                    "tool": name,
                    "problems": problems,
                    "accepted": list(parameters.get("properties", {})),
                },
            )
        except Exception:
            log_unexpected_error(logger, f"combined mcp: tool {name}")
            return _refusal(
                code="internal_error",
                retry_mode=RetryMode.DO_NOT_RETRY,
                message=internal_error_message(subject=name),
                fix={"tool": name},
            )

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        try:
            return await call_next(context)
        except Exception as exc:
            if isinstance(exc, FastMCPError) and exc.__cause__ is None:
                raise
            log_unexpected_error(logger, "combined mcp: resource read")
            raise ResourceError(
                "internal_error: " + internal_error_message(subject="Reading this resource")
            ) from None


@dataclass(frozen=True)
class MergedName:
    """The listed call that does the work of a name no tool carries.

    Attributes:
        call: The sentence naming that call, opening with "Call <tool> ".
        fix: The refusal's `fix`: `tool`, the listed tool, and `op` or `argument`, the
            `run_steps` op or the argument that selects the work.
    """

    call: str
    fix: Mapping[str, str]


def _merged_name_refusal(name: str, merged: MergedName) -> ToolResult:
    """`tool_not_found` for `name`, naming `merged`, the listed call that does its
    work."""
    return _refusal(
        code="tool_not_found",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message=f"No tool is named {name!r}. {merged.call}",
        fix=dict(merged.fix),
    )


def _problems(exc: ValidationError, parameters: dict[str, Any]) -> list[str]:
    """One `field: problem` line per error in the pydantic `ValidationError` fastmcp
    raised `exc` from. A value outside a top-level enum in `parameters` names the
    values the enum allows. What the caller sent, an argument's name included, and
    pydantic's message, which can quote it, are echoed capped
    (`echoed_text.truncate_value`)."""
    cause = exc.__cause__
    if not isinstance(cause, PydanticValidationError):
        return [str(exc)]
    properties = parameters.get("properties", {})
    problems = []
    for error in cause.errors(include_url=False):
        field = truncate_value(".".join(str(part) for part in error["loc"]))
        allowed = properties.get(field, {}).get("enum")
        if error["type"] == "literal_error" and allowed:
            values = ", ".join(str(value) for value in allowed)
            sent = truncate_value(repr(error["input"]))
            problems.append(f"{field}: must be one of {values}, not {sent}")
        else:
            problems.append(f"{field}: {truncate_value(error['msg'])}")
    return problems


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
