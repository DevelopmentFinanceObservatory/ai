"""The operations a `run_steps` plan runs, and the executor each one runs through.

`ChildExecutor` calls a child server directly, through the child's middleware, so the public
parent's admission, call limit and `Next:` line do not run again for an op. The op still runs under
the `run_steps` call's deadline.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol

from analysis_mcp.summary.result import IMPLEMENTATION_VERSIONS
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import RetryMode, log_unexpected_error
from fastmcp import FastMCP
from fastmcp.exceptions import ValidationError
from fastmcp.tools.base import ToolResult
from mcp.types import ContentBlock, TextContent
from pydantic import ValidationError as SchemaValidationError

from harness.public_mcp.ops.refusals import ChildRefusal, narrowed
from harness.public_mcp.server.middleware import public_arguments

logger = logging.getLogger(__name__)

# Every write `/mcp` sends is a create.
_WRITE_TOOL = "write_component"
type WriteSink = Callable[[], None]
_WRITE_SINK: ContextVar[WriteSink | None] = ContextVar("write_sink", default=None)


def note_write() -> None:
    """Record that this op is sending a write, so a step cut after it knows the write may have
    landed.
    """
    if (sink := _WRITE_SINK.get()) is not None:
        sink()


@contextmanager
def recording_writes(sink: WriteSink) -> Generator[None]:
    token = _WRITE_SINK.set(sink)
    try:
        yield
    finally:
        _WRITE_SINK.reset(token)


@dataclass(frozen=True)
class OpWarning:
    """A caveat an op's result states. `detail` is `None` where the result states the code alone."""

    code: str
    detail: str | None = None


@dataclass(frozen=True, kw_only=True)
class OpResult:
    """What one op answered.

    Attributes:
        content: Empty on a refusal, whose text is rendered at the boundary.
        refusal: The public refusal envelope, when the refusal is the public tool's or converted.
        child: A child's refusal not yet converted.
        child_code: The code the child refused with, kept once its refusal is converted.
        upstream_code: The code behind a converted refusal, stated in `_meta` alone.
        expansion: The child tools the op ran, in order.
    """

    op: str
    content: Sequence[ContentBlock]
    refusal: Mapping[str, Any] | None = None
    child: ChildRefusal | None = None
    child_code: str | None = None
    upstream_code: str | None = None
    frame_ref: Mapping[str, str] | None = None
    meta: Mapping[str, Any] | None = None
    structured_content: Mapping[str, Any] | None = None
    expansion: tuple[str, ...] = ()
    warnings: tuple[OpWarning, ...] = ()
    component: Mapping[str, str] | None = None

    @property
    def ok(self) -> bool:
        return self.refusal is None and self.child is None

    @property
    def code(self) -> str | None:
        if self.child is not None:
            return self.child.code
        return None if self.refusal is None else self.refusal.get("code")

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.content if isinstance(block, TextContent))


class OpExecutor(Protocol):
    """Runs one child tool in process, without charging the public limits a second time."""

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        """Run `tool` with `arguments` as a public caller would send them.

        A refusal, or arguments the tool rejects, is returned with `child` set and never raised.
        """
        ...


# Runs one op on its arguments, with frame arguments already resolved to pairs.
type OpHandler = Callable[[Mapping[str, Any], OpExecutor], Awaitable[OpResult]]


class ChildExecutor:
    """Runs a child tool in process on the first of `servers` that serves it.

    A tool no server serves refuses `capability_unavailable`, since presentation-mcp mounts no tools
    when it starts degraded.
    """

    def __init__(self, *, servers: Sequence[FastMCP]) -> None:
        self._servers = tuple(servers)
        self._by_tool: dict[str, FastMCP] = {}

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        server = await self._server_of(tool)
        if server is None:
            return _refused_child(tool, "capability_unavailable", RetryMode.DO_NOT_RETRY)
        try:
            result = await self._send(server, tool, arguments)
        except ValidationError as exc:
            return _refused_child(
                tool, "request_invalid", RetryMode.CORRECT_AND_RETRY, argument=_argument_of(exc)
            )
        except Exception:
            log_unexpected_error(logger, f"run_steps: op {tool}")
            return _refused_child(tool, "internal_error", RetryMode.DO_NOT_RETRY)
        return op_result(tool, result)

    async def _send(self, server: FastMCP, tool: str, arguments: Mapping[str, Any]) -> ToolResult:
        sent = public_arguments(tool, arguments)
        if tool == _WRITE_TOOL:
            # Noted after every check of the executor, so a step cut before this point sent nothing.
            note_write()
        return await server.call_tool(tool, sent)

    async def _server_of(self, tool: str) -> FastMCP | None:
        if tool not in self._by_tool:
            for server in self._servers:
                if await server.get_tool(tool) is not None:
                    self._by_tool[tool] = server
                    break
        return self._by_tool.get(tool)


def _refused_child(
    tool: str, code: str, retry_mode: RetryMode, *, argument: str | None = None
) -> OpResult:
    child = ChildRefusal(
        tool=tool,
        code=code,
        retry_mode=retry_mode,
        retry_after_s=None,
        upstream_code=None,
        data={},
        argument=argument,
    )
    return OpResult(op=tool, content=[], child=child, expansion=(tool,))


def _argument_of(exc: ValidationError) -> str | None:
    """The argument the first schema error names."""
    cause = exc.__cause__
    if not isinstance(cause, SchemaValidationError):
        return None
    for error in cause.errors():
        if error["loc"]:
            return str(error["loc"][0])
    return None


def op_result(op: str, result: ToolResult) -> OpResult:
    """A child tool's answer as an `OpResult`.

    A refusal keeps only its narrowed envelope: its text, blocks and other `_meta` are dropped here.
    """
    if result.is_error:
        stated = (result.meta or {}).get(REFUSAL_META_KEY) or {}
        envelope = _child_envelope(result)
        child = narrowed(
            op,
            envelope,
            upstream_code=envelope.get("upstream_code"),
            detail=stated.get("detail"),
        )
        return OpResult(op=op, content=[], child=child, expansion=(op,))
    return OpResult(
        op=op,
        content=result.content,
        frame_ref=_frame_of(op, result),
        meta=result.meta,
        structured_content=result.structured_content,
        expansion=(op,),
    )


def _child_envelope(result: ToolResult) -> dict[str, Any]:
    """The refusal envelope every child states in `_meta`, whatever its `structuredContent` is."""
    stated = (result.meta or {}).get(REFUSAL_META_KEY) or {}
    envelope = {
        key: stated[key]
        for key in ("code", "retry_mode", "fix", "retry_after_s", "upstream_code")
        if key in stated
    }
    if not envelope.get("code"):
        envelope["code"] = "internal_error"
    return envelope


def verb_handler(verb: str) -> OpHandler:
    async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        return await executor.call(verb, arguments)

    return handler


def _frame_of(op: str, result: ToolResult) -> Mapping[str, str] | None:
    """The frame an analysis verb produced, `None` for every other tool.

    It is read from `structuredContent`, so a result with no moves in `_meta` still names it.
    """
    if op not in IMPLEMENTATION_VERSIONS:
        return None
    structured = result.structured_content or {}
    spec_id, content_version = structured.get("spec_id"), structured.get("content_version")
    if isinstance(spec_id, str) and isinstance(content_version, str):
        return {"spec_id": spec_id, "content_version": content_version}
    return None
