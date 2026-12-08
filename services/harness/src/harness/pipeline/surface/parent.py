"""The tool surface Studio reaches the child servers on, in process.

`ParentSurface` serves `harness.pipeline.surface.tool_surface.ToolSurface` over data-mcp and
analysis-mcp, the child servers the public parent mounts, with no MCP transport
between: `list_tools` reads each child's tools as the child lists them, and
`call_tool` runs one on the child whose listing serves its op, through the
`ChildCaller` `harness.agents` passes in, a
`harness.pipeline.surface.vouched.VouchedExecutor` (`vouched_executor`), which sends
Studio's arguments as the child takes them and answers with the child's whole
result. The schemas it lists are the ones `harness.pipeline.surface.capabilities` pins, since
they are the child's own, unchanged.

A call carries four things in its context and arguments that an MCP request
carries in its headers and body:

- The caller and turn. Each call runs on a task whose context names the caller
  and turn `caller` returns (`common.service.caller.set_supplied_caller`,
  `common.service.caller.set_supplied_turn`), where an MCP client names them in the
  `x-dfo-caller` and `x-dfo-turn` headers. Shared work names no caller, so its
  call runs in `common.service.caller.shared_work_context` for its surface, beside its
  turn.
- The request `_meta` and progress token: `common.service.supplied_call`.
- The turn's Langfuse session, user and tags: sent as the supplied `_meta`
  (`common.telemetry.tracing.turn_call_meta`). The task also copies the caller's
  OpenTelemetry context, so the child's spans nest in the turn's trace.
- The deadline. Each call is bounded by its tool's deadline (`CallDeadlines`),
  and a call past it, or one its caller cancels, is cancelled in the child. A
  mint already posted to dfo-apis runs on there. A call the child cancels
  itself, its caller not cancelled, raises a retryable
  `ToolSurfaceUnavailableError`.

`call_child` runs one such call, and is the one place the caller, `_meta`,
progress, deadline and cancel are applied: `ParentSurface.call_tool` calls it, and
so do `harness.studio.clients`'s `McpResolver` and `McpExecutor`. A call that ends
with no result raises what an MCP client raises for the same end
(`ChildCallError.client_error`), so the readers of a failure
(`harness.pipeline.surface.tool_surface.retryable_failure`,
`harness.pipeline.surface.tool_surface.failure_outcome`) read one exception shape.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, Protocol

from common.service.caller import (
    current_shared_surface,
    in_shared_work,
    set_supplied_caller,
    set_supplied_turn,
    shared_work_context,
)
from common.service.supplied_call import ProgressSink
from common.telemetry.tracing import turn_call_meta
from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from fastmcp.utilities.versions import dedupe_with_versions
from mcp import MCPError
from mcp.server.runner import modern_error_data
from mcp.types import INTERNAL_ERROR, REQUEST_TIMEOUT, TextContent

from harness.pipeline.surface.capabilities import call_timeouts
from harness.pipeline.surface.tool_surface import (
    DEFAULT_CALL_TIMEOUT_S,
    DEFAULT_LIST_TIMEOUT_S,
    DuplicateToolNameError,
    ListingTimeoutError,
    ProgressCallback,
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
    mcp_progress_handler,
    record_call_failure,
    record_tool_failure,
    record_tool_result,
    retryable_failure,
    tool_schema,
)

logger = logging.getLogger(__name__)


class CallerTurn(NamedTuple):
    """Whom a child call is made for: the caller, the Studio turn it serves, and
    for shared work, the surface the work serves.

    `caller=None` is a call outside any conversation. `turn=None` is a call
    outside any Studio turn. `surface=None` is a call outside shared work; a
    surface counts only beside `caller=None`.
    """

    caller: str | None
    turn: str | None = None
    surface: str | None = None


class CallDeadlines:
    """The deadlines of the harness's child calls: each tool's row in
    `harness.pipeline.surface.capabilities.call_timeouts()`, else `default_call_timeout_s`, and
    `list_timeout_s` for reading a server's tools.

    `harness.pipeline.surface.capabilities.call_timeouts()` pins `data-mcp.search`,
    `data-mcp.describe` and `data-mcp.get_data` (180 s, against its mint's own
    125 s budget). Every analysis-mcp verb and the three presentation-mcp tools
    (`describe_frame`, `write_component`, `describe_component`) take the
    default: none declares a budget of its own, and presentation-mcp's calls are
    synchronous CRUD against the ONE platform, the same shape as an analysis
    verb. `harness.agents.host.surface.studio_deadlines` builds the harness's from its
    settings, for `ParentSurface` and `harness.studio.clients` alike.
    """

    def __init__(
        self,
        *,
        default_call_timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
        list_timeout_s: float = DEFAULT_LIST_TIMEOUT_S,
    ) -> None:
        # Keyed by op: a call names its op alone. A name two servers serve is
        # refused at listing (`DuplicateToolNameError`) and routes nowhere.
        self.call_timeouts: dict[str, float] = {
            tool.name: seconds for tool, seconds in call_timeouts().items()
        }
        self.default_call_timeout_s = default_call_timeout_s
        self.list_timeout_s = list_timeout_s

    def call_timeout_s(self, tool: str) -> float:
        """The deadline `tool` gets: its pinned row, or the general default."""
        return self.call_timeouts.get(tool, self.default_call_timeout_s)


class ChildCaller(Protocol):
    """Runs one child server's tools as the harness's own calls, answering as the
    child's mount answers an MCP client: `harness.pipeline.surface.vouched.VouchedExecutor`,
    which `harness.agents` passes in."""

    async def raw_call(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        meta: Mapping[str, Any] | None = None,
        on_progress: ProgressSink | None = None,
    ) -> ToolResult:
        """Run `tool` with `arguments`, its `_meta` `meta`, its progress to
        `on_progress`."""
        ...


def _no_caller() -> CallerTurn:
    """The caller of a surface built without one: none, in no turn."""
    return CallerTurn(None)


class Listing(NamedTuple):
    """What the covered servers list: each tool name one server serves, as its
    schema, each such name's server, and each name more than one server serves."""

    schemas: list[ToolSchema]
    routes: dict[str, str]
    shared: frozenset[str]


async def read_listing(
    servers: Sequence[FastMCP], *, list_timeout_s: float = DEFAULT_LIST_TIMEOUT_S
) -> Listing:
    """What `servers` list, read from every server at once, each within
    `list_timeout_s`.

    Raises:
        ToolSurfaceUnavailableError: If a server's tools cannot be read; the
            first such server in `servers` order names the error, once every
            read has ended. `ListingTimeoutError` when that read ran past
            `list_timeout_s`.
    """
    listings = await asyncio.gather(
        *(_listed(server, list_timeout_s) for server in servers), return_exceptions=True
    )
    schemas: dict[str, ToolSchema] = {}
    shared: set[str] = set()
    for server, listed in zip(servers, listings, strict=True):
        if isinstance(listed, BaseException):
            raise listed
        for tool in dedupe_with_versions(list(listed), lambda t: t.name):
            if tool.name in schemas:
                shared.add(tool.name)
            else:
                schemas[tool.name] = tool_schema(server.name, tool.to_mcp_tool(name=tool.name))
    unique = [schema for name, schema in schemas.items() if name not in shared]
    return Listing(
        schemas=unique,
        routes={schema.name: schema.server for schema in unique},
        shared=frozenset(shared),
    )


def unique_schemas(listing: Listing) -> list[ToolSchema]:
    """`listing`'s schemas, every tool name served by one server.

    Raises:
        DuplicateToolNameError: If two servers serve the same tool name.
    """
    if listing.shared:
        raise DuplicateToolNameError(
            f"tool {min(listing.shared)!r} is served by more than one covered server"
        )
    return listing.schemas


async def list_tool_schemas(
    servers: Sequence[FastMCP], *, list_timeout_s: float = DEFAULT_LIST_TIMEOUT_S
) -> list[ToolSchema]:
    """Every tool `servers` serve (`read_listing`). Reading needs no call executor,
    so a caller that only lists imports none.

    Raises:
        ToolSurfaceUnavailableError: If a server's tools cannot be read, as
            `read_listing` raises it. A read that fails outranks a shared name.
        DuplicateToolNameError: If two servers serve the same tool name.
    """
    return unique_schemas(await read_listing(servers, list_timeout_s=list_timeout_s))


async def _listed(server: FastMCP, list_timeout_s: float) -> Sequence[Any]:
    """The tools `server` lists, within `list_timeout_s`.

    Raises:
        ToolSurfaceUnavailableError: If they cannot be read in time.
    """
    name = server.name
    try:
        async with asyncio.timeout(list_timeout_s) as limit:
            return await server.list_tools()
    except TimeoutError as exc:
        if not limit.expired():
            raise ToolSurfaceUnavailableError(
                f"could not read the tools of {name!r}: {exc}",
                retryable=retryable_failure(exc),
            ) from exc
        raise ListingTimeoutError(
            f"reading the tools of {name!r} did not finish within {list_timeout_s:g}s"
        ) from exc
    except Exception as exc:
        raise ToolSurfaceUnavailableError(
            f"could not read the tools of {name!r}: {exc}",
            retryable=retryable_failure(exc),
        ) from exc


class ParentSurface:
    """A `ToolSurface` over child servers called in process under the vouched profile.

    A call is routed by its op's name to the one child that lists it, read from
    the covered servers' listing (`read_listing`, each `ToolSchema.server`). A
    name two children list routes nowhere, and every other name still routes.
    The surface holds the routes of its latest listing: `list_tools` replaces
    them on every call, and `call_tool` lists only when it holds none, so a child
    that adds or removes tools is routed as the latest listing found it. A
    listing that could not be read is never held. One that was read is held even
    when it holds a name more than one child lists, which `list_tools` raises
    `DuplicateToolNameError` for: a call to that name is refused, and every other
    op routes.

    Args:
        servers: The child servers it covers, each keyed by its own name, which is
            the `ToolSchema.server` its tools are listed under.
        executor: Builds the `ChildCaller` that runs one server's tools.
        call_timeouts: Each op's deadline, as `CallDeadlines.call_timeouts` states
            it; an op absent from it gets `default_call_timeout_s`.
        default_call_timeout_s: The deadline of an op `call_timeouts` leaves out.
        list_timeout_s: The deadline of reading one server's tools.
        caller: The caller and turn each call is made for.
        request_meta: The `_meta` each call sends beside the turn's session, read at
            the call, such as how a verb's digest prints its lists
            (`common.mcp.meta_keys.DIGEST_LISTS_META_KEY`).
    """

    def __init__(
        self,
        *,
        servers: Sequence[FastMCP],
        executor: Callable[[FastMCP], ChildCaller],
        call_timeouts: Mapping[str, float] | None = None,
        default_call_timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
        list_timeout_s: float = DEFAULT_LIST_TIMEOUT_S,
        caller: Callable[[], CallerTurn] = _no_caller,
        request_meta: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        self._servers = {server.name: server for server in servers}
        self._executors = {server.name: executor(server) for server in servers}
        self._call_timeouts = dict(call_timeouts or {})
        self._default_call_timeout_s = default_call_timeout_s
        self._list_timeout_s = list_timeout_s
        self._caller = caller
        self._request_meta = request_meta
        # The latest listing, or `None` before one.
        self._listing: Listing | None = None

    async def aclose(self) -> None:
        """Release nothing: a call holds no connection past its own end. Kept so a
        holder of a `ToolSurface` can close it (`harness.studio.refresh.LiveRefresh`)."""

    async def _read(self) -> Listing:
        """Read the covered servers' listing and route later calls by it.

        Raises:
            ToolSurfaceUnavailableError: If a server's tools cannot be read.
        """
        self._listing = await read_listing(
            tuple(self._servers.values()), list_timeout_s=self._list_timeout_s
        )
        return self._listing

    async def list_tools(self) -> list[ToolSchema]:
        """Return every tool the covered servers serve, and route later calls by
        what it found. A listing holding a name more than one server lists is held
        before `DuplicateToolNameError` is raised, so later calls route every other
        op and refuse that name.

        Raises:
            ToolSurfaceUnavailableError: If a server's tools cannot be read.
            DuplicateToolNameError: If two servers serve the same tool name.
        """
        return unique_schemas(await self._read())

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        """Call the op `op` on the one server that lists it, in process.

        A refusal is an answer: it comes back with `is_error` set. `on_progress`
        hears the tool's progress reports while the call runs.

        Raises:
            ToolSurfaceUnavailableError: If no server, or more than one, lists the
                op (not retryable, recorded `unrouted_op`); if the servers' tools
                could not be read to route it, the call raised, or it ran past
                its deadline.
            ValueError: The call names another surface than the shared work it
                runs in (`call_child`).
        """
        try:
            listing = self._listing or await self._read()
        except ToolSurfaceUnavailableError as exc:
            # A listing past `list_timeout_s` is recorded `timeout` (`failure_outcome`).
            record_call_failure(op, exc)
            raise ToolSurfaceUnavailableError(
                f"could not call {op!r}: {exc}", retryable=exc.retryable
            ) from exc
        except asyncio.CancelledError as exc:
            record_call_failure(op, exc)
            raise
        except Exception as exc:
            # A fault reading the listing outside a server's own read, such as a
            # tool `tool_schema` cannot convert.
            record_call_failure(op, exc)
            raise ToolSurfaceUnavailableError(
                f"could not call {op!r}: {exc}", retryable=retryable_failure(exc)
            ) from exc
        if op in listing.shared:
            record_tool_failure(op, outcome="unrouted_op")
            raise ToolSurfaceUnavailableError(
                f"could not call {op!r}: more than one covered server lists it",
                retryable=False,
            )
        server = listing.routes.get(op)
        if server is None:
            record_tool_failure(op, outcome="unrouted_op")
            raise ToolSurfaceUnavailableError(
                f"no covered server lists {op!r}; covered: {sorted(self._executors)!r}",
                retryable=False,
            )
        try:
            result = await call_child(
                self._executors[server],
                tool=op,
                arguments=arguments,
                timeout_s=self._call_timeouts.get(op, self._default_call_timeout_s),
                caller=self._caller,
                meta={
                    **turn_call_meta(),
                    **(self._request_meta() if self._request_meta is not None else {}),
                },
                on_progress=on_progress,
            )
        except ChildCallError as exc:
            failed: ChildCallError | None = exc
        except asyncio.CancelledError as exc:
            record_call_failure(op, exc)
            raise
        else:
            failed = None
        if failed is not None:
            # Recorded and raised from the MCP client's exception for the same
            # end, so `harness.pipeline.surface.tool_surface.transient` walks the chain an MCP client
            # failure carries. Raised outside the handler, so no
            # `ChildCallError` rides along.
            error = failed.client_error
            record_call_failure(op, error)
            raise ToolSurfaceUnavailableError(
                f"could not call {op!r} at {server!r}: {error}",
                retryable=retryable_failure(error),
            ) from error
        structured = result.structured_content
        content = dict(structured) if isinstance(structured, Mapping) else None
        record_tool_result(op, is_error=result.is_error, structured_content=content)
        return ToolCallResult(
            is_error=result.is_error,
            structured_content=content,
            meta=dict(result.meta) if result.meta else None,
            text="\n".join(
                block.text for block in result.content if isinstance(block, TextContent)
            ),
        )


# What the MCP client raises for a call past its deadline
# (`mcp.shared.jsonrpc_dispatcher.JSONRPCDispatcher.send_raw_request`).
_TIMEOUT_MESSAGE = "Request 'tools/call' timed out"

# What the MCP client raises when the server answers a request with an HTTP error
# (`mcp.client.streamable_http`), as an MCP server does for a handler that ended
# with no answer.
_ERROR_RESPONSE_MESSAGE = "Server returned an error response"


class ChildCallError(Exception):
    """An in-process call (`call_child`) that ended with no result.

    `client_error` is what an MCP client raises for the same end of a call to the
    child over HTTP, which each surface wraps and records
    (`harness.pipeline.surface.tool_surface.failure_outcome`). `reached_child` is `False` for a
    caller that could not be named, before the child was called, and `client_error` is
    then what naming the caller raised."""

    def __init__(self, client_error: BaseException, *, reached_child: bool = True) -> None:
        super().__init__(str(client_error))
        self.client_error = client_error
        self.reached_child = reached_child


def _server_error(exc: Exception) -> MCPError:
    """The error an MCP server answers with for `exc`, escaped from its tool
    (`mcp.server.runner.modern_error_data`, which logs `exc`), as the MCP client
    raises it."""
    error = modern_error_data(exc)
    return MCPError(code=error.code, message=error.message, data=error.data)


async def call_child(
    executor: ChildCaller,
    *,
    tool: str,
    arguments: Mapping[str, object],
    timeout_s: float,
    caller: Callable[[], CallerTurn],
    meta: Mapping[str, Any] | None,
    on_progress: ProgressCallback | None,
) -> ToolResult:
    """Run `tool` on `executor`'s child server, in process: named for
    `caller()` (`_call_context`), its `_meta` `meta`, its progress to
    `on_progress`, and bounded by `timeout_s`.

    `ParentSurface.call_tool` and `harness.studio.clients`'s calls both run through
    here. A refusal is an answer: the child's whole result, with `is_error` set.

    Raises:
        ChildCallError: The call ended with no result: the caller could not be
            named, the call ran past `timeout_s` (the child's tool was
            cancelled), the child raised, or the child cancelled itself with its
            caller not cancelled.
        ValueError: The call names another surface than the shared work it runs in
            (`_call_context`); nothing was sent.
        asyncio.CancelledError: The awaiting task was cancelled; the child's tool
            was cancelled too.
    """
    try:
        named = caller()
    except Exception as exc:
        raise ChildCallError(exc, reached_child=False) from exc
    # A surface other than the shared work's is a fault of this process, raised as it is.
    context = _call_context(named)
    # Compared on a cancel, as `asyncio.timeout` compares: only a cancel of this
    # task made while the call runs is the caller's.
    task = asyncio.current_task()
    cancelling = task.cancelling() if task is not None else 0
    call = asyncio.create_task(
        executor.raw_call(
            tool, dict(arguments), meta=meta, on_progress=mcp_progress_handler(on_progress)
        ),
        context=context,
    )
    limit = asyncio.timeout(timeout_s)
    # Past the deadline the call has timed out, whatever the child then raises or
    # returns.
    timed_out = MCPError(code=REQUEST_TIMEOUT, message=_TIMEOUT_MESSAGE)
    try:
        async with limit:
            # A cancel of this task, or the limit's, cancels `call` too.
            result = await call
    except asyncio.CancelledError as exc:
        if task is not None and task.cancelling() > cancelling:
            raise
        if limit.expired():
            raise ChildCallError(timed_out) from exc
        # The child cancelled itself, such as shared work it joined that was
        # cancelled at shutdown: over HTTP its handler would end with no
        # answer, and the server would answer the request with an HTTP error.
        raise ChildCallError(
            MCPError(code=INTERNAL_ERROR, message=_ERROR_RESPONSE_MESSAGE)
        ) from exc
    except Exception as exc:
        if limit.expired():
            raise ChildCallError(timed_out) from exc
        raise ChildCallError(_server_error(exc)) from exc
    if limit.expired():
        raise ChildCallError(timed_out)
    return result


def _call_context(caller: CallerTurn) -> contextvars.Context:
    """A copy of the current context that names `caller` to the child servers: its
    caller and turn, or for shared work, which names no caller, its surface
    (`common.service.caller.shared_work_context`) and turn. A call made inside shared
    work copies that work's context, so it nests under the work's own spans; a
    caller naming a surface outside shared work gets a fresh shared context.

    Raises:
        ValueError: The call names another surface than the shared work it runs in.
    """
    if caller.caller is None and caller.surface is not None:
        if not in_shared_work():
            context = shared_work_context(surface=caller.surface)
        elif caller.surface == current_shared_surface():
            context = contextvars.copy_context()
        else:
            raise ValueError(
                f"a call naming the surface {caller.surface!r} inside shared work of "
                f"{current_shared_surface()!r}"
            )
    else:
        context = contextvars.copy_context()
        context.run(set_supplied_caller, caller.caller)
    context.run(set_supplied_turn, caller.turn)
    return context
