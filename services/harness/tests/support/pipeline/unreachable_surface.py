"""A data-mcp whose every read and call fails, as `ParentSurface` meets it."""

from typing import override

import mcp.types as mt
from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import Tool, ToolResult
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.vouched import vouched_executor


class _Refused(Middleware):
    """Refuses every tool listing and call with the error a dropped connection
    raises."""

    @override
    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, list[Tool]],
    ) -> list[Tool]:
        raise ConnectionRefusedError("data-mcp refused the connection")

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        raise ConnectionRefusedError("data-mcp refused the connection")


def refusing_data_mcp() -> FastMCP:
    """A data-mcp that fails every read and call."""
    server = FastMCP(name="data-mcp")
    server.add_middleware(_Refused())
    return server


def unreachable_surface() -> ParentSurface:
    """A real `ParentSurface` over a data-mcp that fails every read and call. Its
    `list_tools` and `call_tool` raise the `ToolSurfaceUnavailableError` a failing
    data-mcp gives, marked retryable because a later attempt may find it well."""
    return ParentSurface(servers=(refusing_data_mcp(),), executor=vouched_executor)
