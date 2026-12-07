"""Child servers that answer `harness.studio.clients`'s in-process calls from a stand-in.

A stand-in is any object with fastmcp `Client.call_tool`'s signature, such as a
scripted client or a fake platform. `serve_children` makes every child server
`McpResolver` and `McpExecutor` call in process (`harness.studio.clients.resolver._child_server`)
answer through it, so a test scripts the child's answers and still runs the
executor's real call path: the vouched executor, the call's deadline, its caller
and its `_meta`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, override

import mcp.types as mt
import pytest
from common.service.supplied_call import supplied_call_meta
from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from harness.studio.clients import resolver
from mcp import MCPError
from mcp.types import REQUEST_TIMEOUT


class _Answers(Middleware):
    """Answers every call a child is sent with `client()`'s answer, returned to the
    caller as it is, its `_meta` the call's supplied `_meta`. A scripted request
    timeout hangs the child, which only the call's own deadline ends, as a timeout
    is reached in process."""

    def __init__(self, client: Callable[[], Any]) -> None:
        self._client = client

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        try:
            return await self._client().call_tool(
                context.message.name,
                dict(context.message.arguments or {}),
                meta=dict(supplied_call_meta() or {}),
                progress_handler=None,
                raise_on_error=False,
            )
        except MCPError as exc:
            if exc.error.code != REQUEST_TIMEOUT:
                raise
            await asyncio.Event().wait()
            raise


def stand_in_child(name: str, client: Callable[[], Any]) -> FastMCP:
    """A child server named `name` that answers every call through `client()`,
    read at each call."""
    server = FastMCP(name=name)
    server.add_middleware(_Answers(client))
    return server


def serve_children(monkeypatch: pytest.MonkeyPatch, client: Callable[[], Any]) -> None:
    """Answer every in-process call of a resolver or executor built after this
    through `client()`. A resolver or executor picks its child servers as it is
    built."""
    monkeypatch.setattr(resolver, "_child_server", lambda name: stand_in_child(name, client))
