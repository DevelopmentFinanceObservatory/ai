"""The operations a `run_steps` plan runs, and the executor each one runs through.

A step names an op of the catalogue (`harness.public_mcp.catalogue.OPS`) and its
arguments, with every frame argument already resolved to the `{spec_id,
content_version}` pair a result returned. An `OpHandler` runs one op. An analysis
verb's handler sends one call to the child tool of the same name; a macro's sends
several, and a chart's sends presentation-mcp's. Every handler reaches a child only
through the `OpExecutor` it is handed, which runs one child tool in process and
answers with an `OpResult`. An executor never raises for a refusal: a child's refusal,
and arguments the child rejects, come back as an `OpResult` whose `refusal` is set.

A public tool or op answers a child's refusal with one it builds (`public_refusal`), in
`/mcp`'s terms (`harness.public_mcp.refusals`), so nothing a child wrote for its own
callers reaches a caller of `/mcp` as text.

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
import json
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

from harness.public_mcp.refusals import PublicCaller, public_envelope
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
                message="No server runs this call.",
                fix={},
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
                message="The arguments do not match the input schema.",
                fix={"problems": _schema_problems(exc)},
            )
        except Exception:
            log_unexpected_error(logger, f"run_steps: op {tool}")
            return refused_op(
                tool,
                code="internal_error",
                retry_mode=RetryMode.DO_NOT_RETRY,
                message=internal_error_message(subject="This call"),
                fix={},
            )
        return op_result(tool, result)

    async def _server_of(self, tool: str) -> FastMCP | None:
        if tool not in self._by_tool:
            for server in self._servers:
                if await server.get_tool(tool) is not None:
                    self._by_tool[tool] = server
                    break
        return self._by_tool.get(tool)


def _schema_problems(exc: ValidationError) -> list[str]:
    """Each argument the schema refused, as `field: problem`, from the pydantic errors
    `exc` was raised from."""
    cause = exc.__cause__
    if not isinstance(cause, SchemaValidationError):
        return []
    return [
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in cause.errors()
    ]


def op_result(op: str, result: ToolResult) -> OpResult:
    """`result`, a child tool's answer to the call `op` sent, as an `OpResult` whose
    `expansion` is `(op,)`. A success's frame is the pair an analysis verb's
    `structuredContent` names (`_frame_of`). A refusal's envelope is read from the
    refusal itself (`_child_envelope`)."""
    if result.is_error:
        return OpResult(
            op=op,
            content=result.content,
            refusal=_child_envelope(result),
            meta=result.meta,
            expansion=(op,),
        )
    return OpResult(
        op=op,
        content=result.content,
        frame_ref=_frame_of(op, result),
        meta=result.meta,
        structured_content=result.structured_content,
        expansion=(op,),
    )


def _child_envelope(result: ToolResult) -> dict[str, Any]:
    """The refusal envelope of `result`, a child's refusal: its `structuredContent`
    when that is the envelope, else the envelope line its refusal text ends with
    (`common.refusal.refusal_text`). presentation-mcp answers a client that draws views,
    or may, with a notice view in `structuredContent` and the envelope in the text
    alone. The code is the one `_meta` carries under `REFUSAL_META_KEY`, which every
    child's refusal states."""
    structured = result.structured_content
    if isinstance(structured, dict) and "code" in structured and "retry_mode" in structured:
        envelope = dict(structured)
    else:
        envelope = _text_envelope(result.content) or {}
    stated = (result.meta or {}).get(REFUSAL_META_KEY) or {}
    if stated.get("code"):
        envelope["code"] = stated["code"]
    envelope.setdefault("code", "internal_error")
    return envelope


def _text_envelope(content: Sequence[ContentBlock]) -> dict[str, Any] | None:
    """The envelope line the last refusal text in `content` ends with, `None` when no
    block ends with one."""
    for block in reversed(content):
        if isinstance(block, TextContent) and (line := _envelope_line(block.text)) is not None:
            return line
    return None


def _envelope_line(text: str) -> dict[str, Any] | None:
    """The refusal envelope `text`'s last paragraph holds, `None` when it holds none."""
    try:
        line = json.loads(text.rpartition("\n\n")[2])
    except ValueError:
        return None
    return line if isinstance(line, dict) and "code" in line else None


def public_refusal(
    result: OpResult,
    *,
    caller: PublicCaller,
    sent: Mapping[str, Any] | None = None,
    path: str | None = None,
) -> OpResult:
    """`result`, a child tool's answer, as the public tool or op `caller` answers it: a
    success unchanged, and a refusal as `caller`'s own
    (`harness.public_mcp.refusals.public_envelope`). The content keeps every block of the
    child's answer but its refusal text, the preamble before it included, so a partial
    result stays; the refusal text is rendered from the public envelope. `sent` and
    `path` are a macro's, for the call in its expansion that refused."""
    if result.refusal is None:
        return result
    envelope = public_envelope(result.refusal, child=result.op, caller=caller, sent=sent, path=path)
    retry_after_s = envelope.get("retry_after_s")
    text = refusal_text(
        message=envelope["message"],
        code=envelope["code"],
        retry_mode=envelope["retry_mode"],
        fix=envelope["fix"],
        retry_after_s=retry_after_s if isinstance(retry_after_s, int | float) else None,
    )
    kept = _kept_blocks(result.content, message=result.refusal.get("message"))
    return dataclasses.replace(
        result,
        op=caller.name,
        content=[*kept, TextContent(type="text", text=text)],
        refusal=envelope,
        structured_content=None,
    )


def _kept_blocks(content: Sequence[ContentBlock], *, message: Any) -> list[ContentBlock]:
    """Every block of a child's refusal but its refusal text: the last text block that
    ends with the envelope line. A preamble that text carries before `message`, the
    child's message, stays as a block of its own. A refusal with no envelope line keeps
    nothing, since none of it can be told apart from the child's message."""
    blocks = list(content)
    for index in range(len(blocks) - 1, -1, -1):
        block = blocks[index]
        if not isinstance(block, TextContent) or _envelope_line(block.text) is None:
            continue
        head = block.text.rpartition("\n\n")[0]
        preamble = ""
        if isinstance(message, str) and message and head.endswith(message):
            preamble = head.removesuffix(message).removesuffix("\n\n")
        kept = [TextContent(type="text", text=preamble)] if preamble else []
        return [*blocks[:index], *kept, *blocks[index + 1 :]]
    return []


def refused_op(
    op: str, *, code: str, retry_mode: RetryMode, message: str, fix: dict[str, Any]
) -> OpResult:
    """An `OpResult` refusing `op` with `code`, built as a child builds its refusals
    (`common.refusal_result.refusal_result`)."""
    return op_result(op, refusal_result(code=code, retry_mode=retry_mode, message=message, fix=fix))


def verb_handler(verb: str) -> OpHandler:
    """The handler of an analysis verb: one call to the child tool of its name, whose
    refusal it answers as the op (`public_refusal`)."""
    caller = PublicCaller(name=verb, kind="op", accepted=None)

    async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        return public_refusal(await executor.call(verb, arguments), caller=caller)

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
