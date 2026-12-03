"""The tool surface Studio reaches the child servers on in process.

`ParentSurface` serves `compiler.surface.ToolSurface` over data-mcp and
analysis-mcp, the child servers the public parent mounts, with no MCP transport
between: `list_tools` reads each child's tools as its mount lists them, and
`call_tool` runs one through the `ChildCaller` `harness.agents` passes in, a
vouched `harness.public_mcp.ops.ChildExecutor` (`vouched_executor`), which sends
Studio's arguments as the child's own mount takes them and answers with the
child's whole result. The schemas it lists are the ones
`compiler.capabilities` pins, since a mount lists the child's schema unchanged.

A loopback call carried four things in its request that a direct call carries in
its context instead:

- The caller and turn. Each call runs on a task whose context names the caller
  and turn `caller` returns (`common.caller.set_supplied_caller`,
  `common.caller.set_supplied_turn`), as the `x-dfo-caller` and `x-dfo-turn`
  headers name them over loopback. Shared work names no caller, so its call runs
  in `common.caller.shared_work_context` for its surface, as the `x-dfo-surface`
  header names it, beside its turn.
- The request `_meta` and progress token: `common.supplied_call`.
- The turn's Langfuse session, user and tags: sent as the supplied `_meta`
  (`common.telemetry.turn_call_meta`), as `McpSurface` sends them over loopback.
  The task also copies the caller's OpenTelemetry context, so the child's spans
  nest in the turn's trace.
- The deadline. Each call is bounded by its tool's `call_timeouts` entry, or
  `default_call_timeout_s`, and a call past it, or one its caller cancels, is
  cancelled in the child. A loopback call ends the same way: the client abandons
  the request at its timeout and the server cancels the tool
  (`tests/test_parent_surface.py` measures both on a `get_data` that outlives its
  deadline). A mint already posted to dfo-apis runs on there either way. A call
  the child cancels itself, its caller not cancelled, raises a retryable
  `ToolSurfaceUnavailableError` from the server's error response, as the same
  fault does over loopback.

`call_child` runs one such call, and is the one place the caller, `_meta`,
progress, deadline and cancel are applied: `ParentSurface.call_tool` calls it, and
so do `harness.mcp_client`'s `McpResolver` and `McpExecutor` in process.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from common.caller import set_supplied_caller, set_supplied_turn, shared_work_context
from common.supplied_call import ProgressSink
from common.telemetry import turn_call_meta
from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from fastmcp.utilities.versions import dedupe_with_versions
from mcp import MCPError
from mcp.server.runner import modern_error_data
from mcp.types import INTERNAL_ERROR, REQUEST_TIMEOUT, TextContent
from planner.workflow import ToolId

from compiler.caller_clients import CallerTurn
from compiler.surface import (
    DEFAULT_CALL_TIMEOUT_S,
    DEFAULT_LIST_TIMEOUT_S,
    DuplicateToolNameError,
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


class ChildCaller(Protocol):
    """Runs one child server's tools as the harness's own calls, answering as the
    child's mount answers an MCP client: `harness.public_mcp.ops.ChildExecutor`
    under `Profile.VOUCHED`, which `harness.agents` passes in, since `harness`
    imports `compiler` and not the reverse."""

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


class ParentSurface:
    """A `ToolSurface` over child servers called in process under the vouched profile.

    Args:
        servers: The child servers it covers, each keyed by its own name, which is
            how a `ToolId` names the server a tool belongs to.
        executor: Builds the `ChildCaller` that runs one server's tools.
        call_timeouts: Each tool's deadline, as `compiler.capabilities.call_timeouts`
            states it; a tool absent from it gets `default_call_timeout_s`.
        default_call_timeout_s: The deadline of a tool `call_timeouts` leaves out.
        list_timeout_s: The deadline of reading one server's tools.
        caller: The caller and turn each call is made for.
        labels: How a failed call names each server, by name: its mount's URL,
            as `compiler.surface.McpSurface` names the source it calls over
            loopback. A server absent from it is named by its own name.
    """

    def __init__(
        self,
        *,
        servers: Sequence[FastMCP],
        executor: Callable[[FastMCP], ChildCaller],
        call_timeouts: Mapping[ToolId, float] | None = None,
        default_call_timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
        list_timeout_s: float = DEFAULT_LIST_TIMEOUT_S,
        caller: Callable[[], CallerTurn] = _no_caller,
        labels: Mapping[str, str] | None = None,
    ) -> None:
        self._servers = {server.name: server for server in servers}
        self._labels = dict(labels or {})
        self._executors = {server.name: executor(server) for server in servers}
        self._call_timeouts = dict(call_timeouts or {})
        self._default_call_timeout_s = default_call_timeout_s
        self._list_timeout_s = list_timeout_s
        self._caller = caller

    async def aclose(self) -> None:
        """Release nothing: a call holds no connection past its own end. Kept so a
        caller closes either surface `harness.agents.build_studio_surface` builds."""

    async def list_tools(self) -> list[ToolSchema]:
        """Return every tool the covered servers serve, as their mounts list them.

        Raises:
            ToolSurfaceUnavailableError: If a server's tools cannot be read.
            DuplicateToolNameError: If two servers serve the same tool name.
        """
        schemas: dict[str, ToolSchema] = {}
        for name, server in self._servers.items():
            try:
                async with asyncio.timeout(self._list_timeout_s) as limit:
                    listed = await server.list_tools()
            except TimeoutError as exc:
                if not limit.expired():
                    raise ToolSurfaceUnavailableError(
                        f"could not read the tools of {name!r}: {exc}",
                        retryable=retryable_failure(exc),
                    ) from exc
                raise ToolSurfaceUnavailableError(
                    f"reading the tools of {name!r} did not finish within "
                    f"{self._list_timeout_s:g}s",
                    retryable=True,
                ) from exc
            except Exception as exc:
                raise ToolSurfaceUnavailableError(
                    f"could not read the tools of {name!r}: {exc}",
                    retryable=retryable_failure(exc),
                ) from exc
            for tool in dedupe_with_versions(list(listed), lambda t: t.name):
                if tool.name in schemas:
                    raise DuplicateToolNameError(
                        f"tool {tool.name!r} is served by more than one covered server"
                    )
                schemas[tool.name] = tool_schema(name, tool.to_mcp_tool(name=tool.name))
        return list(schemas.values())

    async def call_tool(
        self,
        *,
        tool: ToolId,
        arguments: Mapping[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        """Call `tool` on the server that serves it, in process.

        A refusal is an answer: it comes back with `is_error` set. `on_progress`
        hears the tool's progress reports while the call runs.

        Raises:
            ToolSurfaceUnavailableError: If the server is not covered, the call
                raised, or it ran past its deadline.
        """
        executor = self._executors.get(tool.server)
        if executor is None:
            record_tool_failure(tool.name, outcome="uncovered_server")
            raise ToolSurfaceUnavailableError(
                f"no server named {tool.server!r} is covered; covered: {sorted(self._executors)!r}",
                retryable=False,
            )
        try:
            result = await call_child(
                executor,
                server=tool.server,
                tool=tool.name,
                arguments=arguments,
                timeout_s=self._call_timeouts.get(tool, self._default_call_timeout_s),
                caller=self._caller,
                meta=turn_call_meta(),
                on_progress=on_progress,
            )
        except ChildCallError as exc:
            failed: ChildCallError | None = exc
        except asyncio.CancelledError as exc:
            record_call_failure(tool.name, exc)
            raise
        else:
            failed = None
        if failed is not None:
            # Recorded and raised as `McpSurface.call_tool` records and raises
            # the client's exception over loopback, from it, so
            # `compiler.surface.transient` walks the same chain on both. Raised
            # outside the handler, so no `ChildCallError` rides along.
            error = failed.client_error
            record_call_failure(tool.name, error)
            raise ToolSurfaceUnavailableError(
                f"could not call {tool.name!r} at "
                f"{self._labels.get(tool.server, tool.server)!r}: {error}",
                retryable=retryable_failure(error),
            ) from error
        structured = result.structured_content
        content = dict(structured) if isinstance(structured, Mapping) else None
        record_tool_result(tool.name, is_error=result.is_error, structured_content=content)
        return ToolCallResult(
            is_error=result.is_error,
            structured_content=content,
            meta=dict(result.meta) if result.meta else None,
            text="\n".join(
                block.text for block in result.content if isinstance(block, TextContent)
            ),
        )


# What the MCP client raises for a loopback call past its deadline
# (`mcp.shared.jsonrpc_dispatcher.JSONRPCDispatcher.send_raw_request`).
LOOPBACK_TIMEOUT_MESSAGE = "Request 'tools/call' timed out"

# What the MCP client raises when the server answers a request with an HTTP error
# (`mcp.client.streamable_http`), as a mount does for a handler that ended with
# no answer.
_ERROR_RESPONSE_MESSAGE = "Server returned an error response"


class ChildCallError(Exception):
    """An in-process call (`call_child`) that ended with no result.

    `client_error` is what the MCP client raises for the same end of a loopback
    call to the child's mount, which each surface wraps as it wraps the client's
    exception over loopback, and records as it records it
    (`compiler.surface.failure_outcome`). `reached_child` is `False` for a caller
    that could not be named: a loopback call fails on that looking up its held
    client (`compiler.caller_clients.CallerClients.get`), before any request, so
    `client_error` is what naming the caller raised."""

    def __init__(self, client_error: BaseException, *, reached_child: bool = True) -> None:
        super().__init__(str(client_error))
        self.client_error = client_error
        self.reached_child = reached_child


def _server_error(exc: Exception) -> MCPError:
    """The error a mount answers with for `exc`, escaped from its child
    (`mcp.server.runner.modern_error_data`, which logs `exc`), as the MCP client
    raises it."""
    error = modern_error_data(exc)
    return MCPError(code=error.code, message=error.message, data=error.data)


async def call_child(
    executor: ChildCaller,
    *,
    server: str,
    tool: str,
    arguments: Mapping[str, object],
    timeout_s: float,
    caller: Callable[[], CallerTurn],
    meta: Mapping[str, Any] | None,
    on_progress: ProgressCallback | None,
) -> ToolResult:
    """Run `tool` on `executor`, the child server `server`, in process, as a
    loopback call to its mount runs: named for `caller()` (`_call_context`), its
    `_meta` `meta`, its progress to `on_progress`, and bounded by `timeout_s`.

    `ParentSurface.call_tool` and `harness.mcp_client`'s in-process calls both run
    through here, and each records the outcome its loopback counterpart records.
    A refusal is an answer: the child's whole result, with `is_error` set.

    Raises:
        ChildCallError: The call ended with no result: the caller could not be
            named, the call ran past `timeout_s` (the child's tool was
            cancelled), the child raised, or the child cancelled itself with its
            caller not cancelled.
        asyncio.CancelledError: The awaiting task was cancelled; the child's tool
            was cancelled too.
    """
    try:
        context = _call_context(caller())
    except Exception as exc:
        raise ChildCallError(exc, reached_child=False) from exc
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
    # Past the deadline a loopback client has given up on the request, whatever
    # the child then raises or returns.
    timed_out = MCPError(code=REQUEST_TIMEOUT, message=LOOPBACK_TIMEOUT_MESSAGE)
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
        # cancelled at shutdown: its mount's handler ends with no answer, and
        # the server answers the request with an HTTP error.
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
    """A copy of the current context that names `caller` to the child servers as
    the loopback headers name it: its caller and turn, or for shared work, which
    names no caller, its surface (`common.caller.shared_work_context`) and turn."""
    if caller.caller is None and caller.surface is not None:
        context = shared_work_context(surface=caller.surface)
    else:
        context = contextvars.copy_context()
        context.run(set_supplied_caller, caller.caller)
    context.run(set_supplied_turn, caller.turn)
    return context
