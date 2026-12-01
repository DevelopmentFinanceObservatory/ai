"""The operations a `run_steps` plan runs, and the executor each one runs through.

A step names an op of the catalogue (`harness.public_mcp.catalogue.OPS`) and its
arguments, with every frame argument already resolved to the `{spec_id,
content_version}` pair a result returned. An `OpHandler` runs one op. An analysis
verb's handler sends one call to the child tool of the same name; a macro's sends
several, and a chart's sends presentation-mcp's. Every handler reaches a child only
through the `OpExecutor` it is handed, which runs one child tool in process and
answers with an `OpResult`. An executor never raises for a refusal: a child's refusal,
and arguments the child rejects, come back as an `OpResult` whose `refusal` is set.

`in_public_terms` rewrites the refusal of a public tool that answers from its child
calls, `chart` and `describe`, so every `fix` names the tool the caller called.

`OpResult.expansion` names the child tools an op ran, in order, so a macro's result
says which verbs it split into: `("rank",)` for `rank`, and for a macro the verb of
each call it sent.

`ChildExecutor` is the executor `run_steps` hands its handlers. It calls the child
server that serves a tool directly, through that child's own middleware, as `mount()`
does, so the public parent's admission, call limit and `Next:` line do not run again
for an op. It applies the public call helpers of `harness.public_parent` as a public
call does: `public_arguments` writes each forced argument over what the step sent, and
`register_bare_specs` registers a `spec_` id passed alone. The op runs under the
`run_steps` call's own deadline (`common.call_limit.current_call_deadline`), which the
context it runs in carries.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from analysis_mcp.result import IMPLEMENTATION_VERSIONS
from common.move_facts import MoveFacts
from common.next_moves import frame_moves
from common.refusal import (
    REFUSAL_META_KEY,
    RetryMode,
    internal_error_message,
    log_unexpected_error,
    refusal_text,
)
from common.refusal_result import refusal_result
from fastmcp import FastMCP
from fastmcp.exceptions import ValidationError
from fastmcp.tools.base import ToolResult
from mcp.types import ContentBlock, TextContent
from pydantic import ValidationError as SchemaValidationError

from harness.public_parent import public_arguments, register_bare_specs

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class OpResult:
    """What one op answered.

    Attributes:
        op: The op the step named.
        content: The content blocks the op answered with; the first text block is its
            digest, or a refusal's text.
        refusal: The refusal envelope, `{code, retry_mode, message, fix, ...}`, when the
            op refused, else `None`.
        frame_ref: The `{spec_id, content_version}` pair of the frame the op produced,
            `None` for an op that produced none or refused.
        meta: The `_meta` the child's result carried, such as its frame's moves.
        structured_content: The `structuredContent` a success carried, such as an MCP
            App view's layout; a refusal's is its `refusal`.
        expansion: The child tools the op ran, in the order it ran them.
    """

    op: str
    content: Sequence[ContentBlock]
    refusal: Mapping[str, Any] | None = None
    frame_ref: Mapping[str, str] | None = None
    meta: Mapping[str, Any] | None = None
    structured_content: Mapping[str, Any] | None = None
    expansion: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.refusal is None

    @property
    def code(self) -> str | None:
        """The refusal's code, `None` when the op ran."""
        return None if self.refusal is None else self.refusal.get("code")

    @property
    def facts(self) -> MoveFacts | None:
        """The move facts dfo-apis states over `frame_ref`, as the child's result carries
        them beside its moves (`common.next_moves.FrameMoves.facts`); `None` when it
        carries none, or carries them in a shape outside the contract."""
        try:
            carried = frame_moves(self.meta)
        except SchemaValidationError:
            return None
        return None if carried is None else carried.facts

    @property
    def text(self) -> str:
        """Every text block of `content`, joined by newlines."""
        return "\n".join(block.text for block in self.content if isinstance(block, TextContent))


class OpExecutor(Protocol):
    """Runs one child tool in process, inside the `run_steps` call that admitted the
    plan, so nothing it runs is charged against the public limits a second time."""

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        """Run the child tool `tool` with `arguments` as a public caller would send
        them. The result's `op` is `tool` and its `expansion` is `(tool,)`.

        A refusal, and arguments the tool rejects, answer as an `OpResult` with
        `refusal` set; nothing a child refuses is raised.
        """
        ...


# Runs one op of a step: its arguments, frame arguments resolved to pairs, and the
# executor its child calls go through.
type OpHandler = Callable[[Mapping[str, Any], OpExecutor], Awaitable[OpResult]]


class ChildExecutor:
    """Runs a child tool in process on the first of `servers` that serves it.

    Args:
        servers: The child servers a public parent mounts, such as analysis-mcp's.
    """

    def __init__(self, *, servers: Sequence[FastMCP]) -> None:
        self._servers = tuple(servers)
        self._by_tool: dict[str, FastMCP] = {}

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        server = await self._server_of(tool)
        if server is None:
            return refused_op(
                tool,
                code="tool_not_found",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=f"No child server runs {tool!r}.",
                fix={"tool": tool},
            )
        try:
            sent = public_arguments(tool, arguments)
            refused = await register_bare_specs(tool, sent)
            result = refused or await server.call_tool(tool, sent)
        except ValidationError as exc:
            return refused_op(
                tool,
                code="request_invalid",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=f"The arguments to {tool} do not match its input schema: {exc}",
                fix={"tool": tool},
            )
        except Exception:
            log_unexpected_error(logger, f"run_steps: op {tool}")
            return refused_op(
                tool,
                code="internal_error",
                retry_mode=RetryMode.DO_NOT_RETRY,
                message=internal_error_message(subject=tool),
                fix={"tool": tool},
            )
        return op_result(tool, result)

    async def _server_of(self, tool: str) -> FastMCP | None:
        if tool not in self._by_tool:
            for server in self._servers:
                if await server.get_tool(tool) is not None:
                    self._by_tool[tool] = server
                    break
        return self._by_tool.get(tool)


def op_result(op: str, result: ToolResult) -> OpResult:
    """`result`, a child tool's answer to the call `op` sent, as an `OpResult` whose
    `expansion` is `(op,)`. A refusal's envelope is its `structuredContent`; a success's
    frame is the pair an analysis verb's `structuredContent` names (`_frame_of`)."""
    if result.is_error:
        envelope = dict(result.structured_content or {})
        if "code" not in envelope:
            refusal_meta = (result.meta or {}).get(REFUSAL_META_KEY) or {}
            envelope["code"] = refusal_meta.get("code") or "internal_error"
        return OpResult(
            op=op, content=result.content, refusal=envelope, meta=result.meta, expansion=(op,)
        )
    return OpResult(
        op=op,
        content=result.content,
        frame_ref=_frame_of(op, result),
        meta=result.meta,
        structured_content=result.structured_content,
        expansion=(op,),
    )


def refused_op(
    op: str, *, code: str, retry_mode: RetryMode, message: str, fix: dict[str, Any]
) -> OpResult:
    """An `OpResult` refusing `op` with `code`, built as a child builds its refusals
    (`common.refusal_result.refusal_result`)."""
    return op_result(op, refusal_result(code=code, retry_mode=retry_mode, message=message, fix=fix))


def verb_handler(verb: str) -> OpHandler:
    """The handler of an analysis verb: one call to the child tool of its name."""

    async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        return await executor.call(verb, arguments)

    return handler


def _frame_of(op: str, result: ToolResult) -> Mapping[str, str] | None:
    """The frame an analysis verb produced: the `{spec_id, content_version}` pair its
    `structuredContent` (`analysis_mcp.result.VerbResult`) names. `None` for every other
    tool, whose result produces no frame. The moves `_meta` only feeds the `Next:` line,
    so a result without it still names its frame."""
    if op not in IMPLEMENTATION_VERSIONS:
        return None
    structured = result.structured_content or {}
    spec_id, content_version = structured.get("spec_id"), structured.get("content_version")
    if isinstance(spec_id, str) and isinstance(content_version, str):
        return {"spec_id": spec_id, "content_version": content_version}
    return None


def in_public_terms(result: OpResult, *, tool: str, accepted: Sequence[str]) -> OpResult:
    """`result`, the answer the public tool `tool` gives from its child calls, with every
    refusal `fix` that names another tool naming `tool`, the one the caller called, and
    listing `accepted`, `tool`'s arguments, where it listed the child's. A refusal a
    child's refusal nests, such as a chart's `fix.upstream`, is rewritten the same way.
    The content is rendered again from the rewritten envelope; an answer whose every
    `fix` already names `tool` passes unchanged."""
    if result.refusal is None:
        return result
    envelope = _renamed(result.refusal, tool=tool, accepted=accepted)
    if envelope == result.refusal:
        return result
    retry_after_s = envelope.get("retry_after_s")
    text = refusal_text(
        message=str(envelope.get("message") or ""),
        code=str(envelope.get("code")),
        retry_mode=str(envelope.get("retry_mode") or RetryMode.CORRECT_AND_RETRY.value),
        fix=dict(envelope.get("fix") or {}),
        retry_after_s=retry_after_s if isinstance(retry_after_s, int | float) else None,
    )
    return dataclasses.replace(
        result, content=[TextContent(type="text", text=text)], refusal=envelope
    )


def _renamed(node: Any, *, tool: str, accepted: Sequence[str]) -> Any:
    if not isinstance(node, Mapping):
        return node
    out = {key: _renamed(value, tool=tool, accepted=accepted) for key, value in node.items()}
    fix = out.get("fix")
    if isinstance(fix, dict) and "tool" in fix and fix["tool"] != tool:
        fix["tool"] = tool
        if "accepted" in fix:
            fix["accepted"] = list(accepted)
    return out
