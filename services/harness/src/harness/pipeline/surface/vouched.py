"""Studio's calls to a child server in process. The public `/mcp` surface runs its ops through
another executor, which applies the public call helpers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from common.service.supplied_call import ProgressSink, supplying_call
from fastmcp import FastMCP
from fastmcp.exceptions import DisabledError, FastMCPError, NotFoundError
from fastmcp.server.telemetry import seam_span
from fastmcp.tools.base import ToolResult
from mcp.types import TextContent


class VouchedExecutor:
    """Runs a child tool in process on the first of `servers` that serves it. Arguments pass as
    sent, so those only the harness may set, such as `anchor_key` and `rebuild_lost_frames`,
    reach the child.
    """

    def __init__(self, *, servers: Sequence[FastMCP]) -> None:
        self._servers = tuple(servers)
        self._by_tool: dict[str, FastMCP] = {}

    async def raw_call(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        meta: Mapping[str, Any] | None = None,
        on_progress: ProgressSink | None = None,
    ) -> ToolResult:
        """Run the child tool `tool` and answer as the child answers an MCP client.

        The call runs inside a SERVER span, as over HTTP, so the child's middleware writes its input
        and output there and leaves the caller's span alone.

        A name no server claims is sent to the one server an executor holds, whose middleware
        answers it. An error fastmcp returns to a client as a result answers with `is_error` set.
        Any other exception is raised.
        """
        server = await self._server_of(tool)
        if server is None and len(self._servers) == 1:
            server = self._servers[0]
        if server is None:
            return _wire_error(f"Unknown tool: {tool!r}")
        try:
            with (
                supplying_call(meta=meta, on_progress=on_progress),
                seam_span("tools/call", server.name),
            ):
                return await server.call_tool(tool, dict(arguments))
        except (DisabledError, NotFoundError):
            return _wire_error(f"Unknown tool: {tool!r}")
        except FastMCPError as exc:
            return _wire_error(str(exc))

    async def _server_of(self, tool: str) -> FastMCP | None:
        if tool not in self._by_tool:
            for server in self._servers:
                if await server.get_tool(tool) is not None:
                    self._by_tool[tool] = server
                    break
        return self._by_tool.get(tool)


def _wire_error(text: str) -> ToolResult:
    return ToolResult(content=[TextContent(type="text", text=text)], is_error=True)


def vouched_executor(server: FastMCP) -> VouchedExecutor:
    return VouchedExecutor(servers=[server])
