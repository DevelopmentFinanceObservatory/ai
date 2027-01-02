from typing import override

import mcp.types as mt
from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import Tool, ToolResult
from harness.agents.host.surface import child_executor
from harness.pipeline.surface.parent import ParentSurface


class _Refused(Middleware):
    """Refuses every tool listing and call with the error a dropped connection raises."""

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
    server = FastMCP(name="data-mcp")
    server.add_middleware(_Refused())
    return server


def unreachable_surface() -> ParentSurface:
    """A real `ParentSurface` over a data-mcp that fails every call, which raises a retryable
    `ToolSurfaceUnavailableError`.
    """
    return ParentSurface(servers=(refusing_data_mcp(),), executor=child_executor)
