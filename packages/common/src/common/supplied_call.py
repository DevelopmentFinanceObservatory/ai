"""The harness's own tool calls made in process: their mark, `_meta` and progress sink.

A call over MCP carries its `_meta` on the request (`fastmcp_request_ctx`), hears
its progress through the request's progress token, and is marked as the harness's
own by the loopback mark on its HTTP request (`common.mcp_telemetry.LOOPBACK_SCOPE_KEY`).
A call the harness makes on a child server directly has no MCP request, so
`supplying_call` states all three for the duration of the call. Its one producer is
`harness.public_mcp.ops.ChildExecutor.raw_call`, which `compiler.parent_surface.
call_child` calls under the vouched profile for `compiler.parent_surface.ParentSurface`
and for `harness.mcp_client`'s `McpResolver` and `McpExecutor` in process.

- `in_process_call`: the call is the harness's own. Only code in this process can
  set it, so it is trusted as the loopback mark is, and
  `common.mcp_telemetry.from_harness` reads it as that mark.
- `supplied_call_meta`: the `_meta` the call would have sent over loopback.
  Every in-process call sends the turn's Langfuse session, user and tags, as
  `compiler.surface.McpSurface` and `harness.mcp_client` send them over loopback,
  and `common.mcp_telemetry.LangfuseSessionMiddleware` reads them. `McpResolver`
  adds the search context and `McpExecutor` an early mint's admission, which
  data-mcp reads through `common.mcp_telemetry.call_meta`.
- `supplied_progress`: where the call's progress goes. `get_data` reports to it in
  place of `Context.report_progress`, which has no progress token to send on.

Outside `supplying_call`, and in work several requests join
(`common.caller.shared_work_context`), the mark is off and the other two are
`None`, so every reader falls back to the MCP request.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

# Hears one progress report: elapsed progress, the total when known, and a message.
# The arguments are the ones `fastmcp.Context.report_progress` takes.
type ProgressSink = Callable[[float, float | None, str | None], Awaitable[None]]

# The `clientInfo` name the harness's loopback client sends: fastmcp's `Client`
# default, since `compiler.surface.McpSurface` names none of its own.
HARNESS_MCP_CLIENT = "fastmcp"

_in_process: ContextVar[bool] = ContextVar("in_process_call", default=False)
_call_meta: ContextVar[Mapping[str, Any] | None] = ContextVar("supplied_call_meta", default=None)
_progress: ContextVar[ProgressSink | None] = ContextVar("supplied_progress", default=None)


def in_process_call() -> bool:
    """Whether the call running now is one the harness makes in process."""
    return _in_process.get()


def supplied_call_meta() -> Mapping[str, Any] | None:
    """The `_meta` of the in-process call running now, `None` outside one."""
    return _call_meta.get()


def supplied_progress() -> ProgressSink | None:
    """Where the in-process call running now reports progress, `None` when nobody
    listens or outside one."""
    return _progress.get()


def clear_supplied_call() -> None:
    """End any in-process call for the rest of the current context: the mark off,
    no `_meta` and no progress sink. For work several requests join
    (`common.caller.shared_work_context`), which belongs to no one call."""
    _in_process.set(False)
    _call_meta.set(None)
    _progress.set(None)


@contextmanager
def supplying_call(
    *, meta: Mapping[str, Any] | None, on_progress: ProgressSink | None
) -> Iterator[None]:
    """Run the block as the harness's own in-process call, carrying `meta` and
    reporting progress to `on_progress`. A nested call states its own; none of the
    three leaks past the block."""
    mark_token = _in_process.set(True)
    meta_token = _call_meta.set(meta)
    progress_token = _progress.set(on_progress)
    try:
        yield
    finally:
        _progress.reset(progress_token)
        _call_meta.reset(meta_token)
        _in_process.reset(mark_token)
