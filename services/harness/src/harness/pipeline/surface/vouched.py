"""The harness's own calls to a child server in process: Studio's vouched executor.

Studio calls data-mcp, analysis-mcp and presentation-mcp in process through a
`VouchedExecutor`'s `raw_call` (`harness.pipeline.surface.parent.call_child`, for
`harness.pipeline.surface.parent.ParentSurface` and for `McpResolver` and `McpExecutor` in
`harness.studio.clients`), which sends its arguments as the child takes them and answers
with the child's whole result. It implements `harness.pipeline.surface.parent.ChildCaller`.
A call of data-mcp's `search` runs `data_mcp.server.harness_search`, the resolve route
whatever data-mcp's `search_reads_v2_answer` says, since the harness's readers read the
search envelope; outside clients reach the `search` data-mcp lists.
The public `/mcp` surface runs its ops through its own executor
(`harness.public_mcp.ops.executor.ChildExecutor`), which applies the public call helpers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from common.service.supplied_call import ProgressSink, supplying_call
from data_mcp.server import harness_search
from data_mcp.server import mcp as data_mcp
from fastmcp import FastMCP
from fastmcp.exceptions import DisabledError, FastMCPError, NotFoundError
from fastmcp.server.telemetry import seam_span
from fastmcp.tools.base import ToolResult
from mcp.types import TextContent


class VouchedExecutor:
    """Runs a child tool in process on the first of `servers` that serves it, as the
    harness's own call: arguments pass as sent, as the child takes them, so `rolling`
    and `anchor_key` reach `growth`, `rank` and `filter`, `rebuild_lost_frames` and
    `rolling_follows_tree` stay as Studio set them, and `place_types` is Studio's.
    Nothing is registered before a call.

    Args:
        servers: The child servers it calls.
        entries: The server each tool name named here runs on, in place of the one of
            `servers` that serves it.
    """

    def __init__(
        self, *, servers: Sequence[FastMCP], entries: Mapping[str, FastMCP] | None = None
    ) -> None:
        self._servers = tuple(servers)
        self._by_tool: dict[str, FastMCP] = dict(entries or {})

    async def raw_call(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        meta: Mapping[str, Any] | None = None,
        on_progress: ProgressSink | None = None,
    ) -> ToolResult:
        """Run the child tool `tool` with `arguments` as the harness's own call, and
        answer as the child answers an MCP client.

        The call is marked as the harness's (`common.service.supplied_call`). `meta` is
        the call's `_meta` and `on_progress` hears its progress. It runs inside a SERVER
        span of its own, opened as fastmcp's HTTP seam opens one
        (`fastmcp.server.telemetry.seam_span`), so the child's middleware writes its input
        and output on the call's span and leaves the caller's alone.

        A refusal is the child's whole result, text, blocks and `_meta` included. A
        name no server claims is sent to the one server an executor holds, whose
        middleware answers it as it answers over the wire, such as analysis-mcp
        naming its verbs. An error fastmcp returns to a client as a result, such as
        arguments the schema refuses or a name an executor of several servers
        cannot place, answers as fastmcp answers it on the wire: `is_error` set and
        the error's text as the one block. Any other exception is raised, as the
        wire raises it to the client.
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
    """The error result fastmcp sends a client for a call it could not run: `text` as
    the one block and no structured content."""
    return ToolResult(content=[TextContent(type="text", text=text)], is_error=True)


def vouched_executor(server: FastMCP) -> VouchedExecutor:
    """A `VouchedExecutor` over `server` alone: the harness's own calls in process
    (`harness.pipeline.surface.parent.ParentSurface` and `McpResolver` and `McpExecutor`
    in `harness.studio.clients`). Over data-mcp, `search` runs on
    `data_mcp.server.harness_search`."""
    entries = {"search": harness_search} if server is data_mcp else None
    return VouchedExecutor(servers=[server], entries=entries)
