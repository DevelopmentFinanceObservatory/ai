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
  `ToolSurfaceUnavailableError`, as the same fault does over loopback.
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
from mcp.types import TextContent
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
    ) -> None:
        self._servers = {server.name: server for server in servers}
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
        timeout = self._call_timeouts.get(tool, self._default_call_timeout_s)
        try:
            context = _call_context(self._caller())
        except Exception as exc:
            record_tool_failure(tool.name, outcome="transport_failed")
            raise ToolSurfaceUnavailableError(
                f"could not name the caller of {tool.name!r} on {tool.server!r}: {exc}",
                retryable=retryable_failure(exc),
            ) from exc
        # Compared on a cancel, as `asyncio.timeout` compares: only a cancel of this
        # task made while the call runs is the caller's.
        task = asyncio.current_task()
        cancelling = task.cancelling() if task is not None else 0
        call = asyncio.create_task(
            executor.raw_call(
                tool.name,
                dict(arguments),
                meta=turn_call_meta(),
                on_progress=mcp_progress_handler(on_progress),
            ),
            context=context,
        )
        try:
            async with asyncio.timeout(timeout) as limit:
                # A cancel of this task, or the limit's, cancels `call` too.
                result = await call
        except TimeoutError as exc:
            if not limit.expired():
                record_call_failure(tool.name, exc)
                raise ToolSurfaceUnavailableError(
                    f"could not call {tool.name!r} on {tool.server!r}: {exc}",
                    retryable=retryable_failure(exc),
                ) from exc
            record_tool_failure(tool.name, outcome="timeout")
            raise ToolSurfaceUnavailableError(
                f"{tool.name!r} did not finish within {timeout:g}s", retryable=True
            ) from exc
        except asyncio.CancelledError as exc:
            if task is not None and task.cancelling() > cancelling:
                record_call_failure(tool.name, exc)
                raise
            # The child cancelled itself, such as shared work it joined that was
            # cancelled at shutdown: over loopback the server answers that request in
            # error, which the client raises as a transport failure.
            record_tool_failure(tool.name, outcome="transport_failed")
            raise ToolSurfaceUnavailableError(
                f"could not call {tool.name!r} on {tool.server!r}: the call was cancelled",
                retryable=True,
            ) from exc
        except Exception as exc:
            logger.warning("%r on %r failed", tool.name, tool.server, exc_info=True)
            record_call_failure(tool.name, exc)
            raise ToolSurfaceUnavailableError(
                f"could not call {tool.name!r} on {tool.server!r}: {exc}",
                retryable=retryable_failure(exc),
            ) from exc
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
