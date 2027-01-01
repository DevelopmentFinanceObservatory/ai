"""What a tool call the harness makes in process has in place of an MCP request: its `_meta`, its
progress sink, and a mark that the call is the harness's.

Only code in this process can set the mark, so it is trusted. Outside `supplying_call`, and in work
several requests join (`common.service.caller.shared_work_context`), the mark is off and the other
two are `None`, so every reader falls back to the MCP request.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

# Progress so far, the total when known, and a message, as `fastmcp.Context.report_progress` takes
# them.
type ProgressSink = Callable[[float, float | None, str | None], Awaitable[None]]

# The `clientInfo` name of the harness's in-process calls: fastmcp's `Client` default.
HARNESS_MCP_CLIENT = "fastmcp"

_in_process: ContextVar[bool] = ContextVar("in_process_call", default=False)
_call_meta: ContextVar[Mapping[str, Any] | None] = ContextVar("supplied_call_meta", default=None)
_progress: ContextVar[ProgressSink | None] = ContextVar("supplied_progress", default=None)


def in_process_call() -> bool:
    return _in_process.get()


def supplied_call_meta() -> Mapping[str, Any] | None:
    return _call_meta.get()


def supplied_progress() -> ProgressSink | None:
    return _progress.get()


@contextmanager
def supplying_call(
    *, meta: Mapping[str, Any] | None, on_progress: ProgressSink | None
) -> Generator[None]:
    """Run the block as the harness's in-process call. A nested call states all three values again,
    and none of them leaks past the block.
    """
    mark_token = _in_process.set(True)
    meta_token = _call_meta.set(meta)
    progress_token = _progress.set(on_progress)
    try:
        yield
    finally:
        _progress.reset(progress_token)
        _call_meta.reset(meta_token)
        _in_process.reset(mark_token)
