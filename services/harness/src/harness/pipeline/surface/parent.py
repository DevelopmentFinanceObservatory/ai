"""The tool surface Studio reaches the child servers on, in process, with no MCP transport between.

`call_child` is the one place a call gets what an MCP request has in its headers and body: the
caller and turn, `_meta`, progress and the deadline. A call past its deadline, or one its caller
cancels, is cancelled in the child, though a mint already posted to dfo-apis runs on there. A call
that ends with no result raises what an MCP client raises for the same end, so readers of a failure
see one exception shape.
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
    """Whom a child call is made for. `caller=None` is a call outside any conversation and
    `turn=None` one outside any Studio turn. `surface` names shared work, and counts only beside
    `caller=None`.
    """

    caller: str | None
    turn: str | None = None
    surface: str | None = None


class CallDeadlines:
    """The deadlines of the harness's child calls. The presentation-mcp tools take the default:
    their calls are synchronous CRUD against the ONE platform.
    """

    def __init__(
        self,
        *,
        default_call_timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
        list_timeout_s: float = DEFAULT_LIST_TIMEOUT_S,
    ) -> None:
        # Keyed by op: a name two servers serve routes nowhere.
        self.call_timeouts: dict[str, float] = {
            tool.name: seconds for tool, seconds in call_timeouts().items()
        }
        self.default_call_timeout_s = default_call_timeout_s
        self.list_timeout_s = list_timeout_s

    def call_timeout_s(self, tool: str) -> float:
        return self.call_timeouts.get(tool, self.default_call_timeout_s)


class ChildCaller(Protocol):
    """Runs one child server's tools as the harness's calls, answering as the child answers an MCP
    client.
    """

    async def raw_call(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        meta: Mapping[str, Any] | None = None,
        on_progress: ProgressSink | None = None,
    ) -> ToolResult: ...


def _no_caller() -> CallerTurn:
    return CallerTurn(None)


class Listing(NamedTuple):
    """The schema of each tool name one server serves, that server, and each name more than one
    serves.
    """

    schemas: list[ToolSchema]
    routes: dict[str, str]
    shared: frozenset[str]


async def read_listing(
    servers: Sequence[FastMCP], *, list_timeout_s: float = DEFAULT_LIST_TIMEOUT_S
) -> Listing:
    """What `servers` list, read from all at once.

    Raises:
        ToolSurfaceUnavailableError: If a server's tools cannot be read, naming the first
            such in `servers` order. `ListingTimeoutError` when it ran past `list_timeout_s`.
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
    """Raises:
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
    """Raises:
    ToolSurfaceUnavailableError: If a server's tools cannot be read, which outranks a shared name.
    DuplicateToolNameError: If two servers serve the same tool name.
    """
    return unique_schemas(await read_listing(servers, list_timeout_s=list_timeout_s))


async def _listed(server: FastMCP, list_timeout_s: float) -> Sequence[Any]:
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
    """A `ToolSurface` over child servers called in process.

    Calls are routed by the latest listing, which `list_tools` replaces and `call_tool` reads only
    when there is none. A listing with a name two children list is kept too: a call to that name is
    refused, and every other op routes. One that could not be read is never kept.

    `request_meta` is read at each call.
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
        self._listing: Listing | None = None

    async def aclose(self) -> None:
        """A call keeps no connection past its end. Here so a holder of a `ToolSurface` can close
        it.
        """

    async def _read(self) -> Listing:
        self._listing = await read_listing(
            tuple(self._servers.values()), list_timeout_s=self._list_timeout_s
        )
        return self._listing

    async def list_tools(self) -> list[ToolSchema]:
        """Every tool the covered servers serve. The listing is kept before `DuplicateToolNameError`
        is raised, so later calls route every other op.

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
        """Call `op` on the one server that lists it. A refusal is an answer, with `is_error` set.

        Raises:
            ToolSurfaceUnavailableError: If not exactly one server lists the op (not retryable), the
                listing could not be read, or the call raised or ran past its deadline.
            ValueError: The call names another surface than the shared work it runs in.
        """
        try:
            listing = self._listing or await self._read()
        except ToolSurfaceUnavailableError as exc:
            record_call_failure(op, exc)
            raise ToolSurfaceUnavailableError(
                f"could not call {op!r}: {exc}", retryable=exc.retryable
            ) from exc
        except asyncio.CancelledError as exc:
            record_call_failure(op, exc)
            raise
        except Exception as exc:
            # A fault outside a server's read, such as a tool `tool_schema` cannot convert.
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
            # Raised from the MCP client's exception for the same end, so `transient` walks the
            # chain an MCP client failure has, and outside the handler, so no `ChildCallError` rides
            # along.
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


# What the MCP client raises for a call past its deadline.
_TIMEOUT_MESSAGE = "Request 'tools/call' timed out"

# What the MCP client raises for a handler that ended with no answer.
_ERROR_RESPONSE_MESSAGE = "Server returned an error response"


class ChildCallError(Exception):
    """An in-process call that ended with no result.

    `client_error` is what an MCP client raises for the same end over HTTP. `reached_child` is
    `False` when the caller could not be named, and `client_error` is then what naming it raised.
    """

    def __init__(self, client_error: BaseException, *, reached_child: bool = True) -> None:
        super().__init__(str(client_error))
        self.client_error = client_error
        self.reached_child = reached_child


def _server_error(exc: Exception) -> MCPError:
    """The error an MCP server answers with for `exc`, as the MCP client raises it."""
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
    """Run `tool` on `executor`'s child server, in process. A refusal is an answer, with `is_error`
    set.

    Raises:
        ChildCallError: The caller could not be named, the call ran past `timeout_s`, or the
            child raised or cancelled itself.
        ValueError: The call names another surface than the shared work it runs in; nothing was sent.
        asyncio.CancelledError: The awaiting task was cancelled, and the child's tool with it.
    """
    try:
        named = caller()
    except Exception as exc:
        raise ChildCallError(exc, reached_child=False) from exc
    # A surface other than the shared work's is a fault of this process, raised as it is.
    context = _call_context(named)
    # Compared on a cancel: only a cancel of this task made while the call runs is the caller's.
    task = asyncio.current_task()
    cancelling = task.cancelling() if task is not None else 0
    call = asyncio.create_task(
        executor.raw_call(
            tool, dict(arguments), meta=meta, on_progress=mcp_progress_handler(on_progress)
        ),
        context=context,
    )
    limit = asyncio.timeout(timeout_s)
    # Past the deadline the call has timed out, whatever the child then raises or returns.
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
        # The child cancelled itself, such as shared work it joined that was cancelled at shutdown.
        # Over HTTP the server would answer with an HTTP error.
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
    """A copy of the current context that names `caller` to the child servers. A call inside shared
    work copies that work's context, so it nests under the work's spans.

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
