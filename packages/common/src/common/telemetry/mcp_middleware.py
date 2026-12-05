"""FastMCP middleware that puts a harness turn's Langfuse session on an MCP
server's spans.

The harness calls its own MCP servers in process, and each call's spans start in
the server's own context, so they carry none of the turn's attributes.
`common.telemetry.tracing.turn_call_meta` sends the session, user and tags in the call's
supplied `_meta` (`common.service.supplied_call`), and `LangfuseSessionMiddleware`
honours them only on the harness's own call (`from_harness`, the in-process
mark). A call through the public combined `/mcp/` server never has the mark, so
an outside client cannot stamp a session on spans.

`LangfuseToolIoMiddleware` puts the harness's call's arguments and result on its
SERVER span as the Langfuse observation's input and output, on the same trust
boundary: a public caller's arguments are not exported. The exported values
carry no component write token: `WRITE_TOKEN_KEY` is dropped at any depth of
the arguments and structured content, and the line naming the token is cut
from text. The exported arguments carry no `goal` either: it only orders a
digest's `Next:` line, and `common.moves.jev` sends it to Jev and writes it
nowhere.

This module imports fastmcp. `import common` and `common.telemetry.tracing` do not.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping
from typing import Any

import mcp.types as mt
from fastmcp.server.dependencies import fastmcp_request_ctx
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from opentelemetry import trace

from common.service.supplied_call import in_process_call, supplied_call_meta
from common.telemetry.tracing import (
    SESSION_META_KEY,
    TAGS_META_KEY,
    USER_META_KEY,
    use_call_session,
)
from common.telemetry.uri_redaction import redact_uris

logger = logging.getLogger(__name__)

# The span attributes Langfuse reads as an observation's input and output, each
# a JSON string: https://langfuse.com/integrations/native/opentelemetry
OBSERVATION_INPUT = "langfuse.observation.input"
OBSERVATION_OUTPUT = "langfuse.observation.output"

# The most characters `LangfuseToolIoMiddleware` puts in one attribute, the
# truncation marker included.
IO_ATTRIBUTE_LIMIT = 16 * 1024
TRUNCATION_MARKER = "...[truncated]"

# The field presentation-mcp returns a component's write token under, top level
# in a create's structured content, and the argument a revise sends it back as.
# The token is a bearer secret granting revises of that component.
WRITE_TOKEN_KEY = "write_token"

# The line presentation-mcp ends a create's token text block with.
_WRITE_TOKEN_LINE = re.compile(rf"\n?^{WRITE_TOKEN_KEY}: \S+[ \t]*$", re.MULTILINE)


def from_harness() -> bool:
    """Whether the call running now is the harness's own, one it makes in process
    (`common.service.supplied_call.in_process_call`). `False` for any call that arrived
    over HTTP."""
    return in_process_call()


def call_meta() -> Mapping[str, Any] | None:
    """The `_meta` of the tool call running now: an in-process call's supplied
    `_meta` (`common.service.supplied_call`), else the MCP request's. `None` when the call
    carries none, or outside both."""
    if in_process_call():
        return supplied_call_meta()
    request_context = fastmcp_request_ctx.get()
    return request_context.meta if request_context is not None else None


def _harness_call_attributes() -> dict[str, Any]:
    """The `use_call_session` arguments the harness's call carries in its supplied
    `_meta` (`common.service.supplied_call`): `session_id` (a string under
    `SESSION_META_KEY`), `user_id` (a string under `USER_META_KEY`) and `tags` (a
    list of strings under `TAGS_META_KEY`), each present only when well formed.
    `{}` for a call not the harness's own (`from_harness`), whatever `_meta` its
    request carries. Never raises."""
    try:
        if not from_harness():
            return {}
        meta = supplied_call_meta()
        if not meta:
            return {}
        session, user, tags = (
            meta.get(SESSION_META_KEY),
            meta.get(USER_META_KEY),
            meta.get(TAGS_META_KEY),
        )
    except Exception:
        logger.debug("failed to read the call session -- continuing", exc_info=True)
        return {}
    attributes: dict[str, Any] = {}
    if isinstance(session, str):
        attributes["session_id"] = session
    if isinstance(user, str):
        attributes["user_id"] = user
    if isinstance(tags, list) and all(isinstance(tag, str) for tag in tags):
        attributes["tags"] = tags
    return attributes


class LangfuseSessionMiddleware(Middleware):
    """Runs each tool call inside `use_call_session` for the session, user and
    tags the harness sent in `_meta` (`from_harness`), so the call's SERVER span and
    everything it opens carry `session.id`, `user.id` and the trace tags.

    The session is read from the call's supplied `_meta` (`common.service.supplied_call`).
    Add it before any middleware that can refuse a call, so a refused call's
    span carries the session too. A call with no session proceeds untouched.
    """

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        attributes = _harness_call_attributes()
        with use_call_session(attributes.pop("session_id", None), **attributes):
            return await call_next(context)


def _bounded(text: str) -> str:
    """`text` with the credentials in its URIs cut out, then cut to
    `IO_ATTRIBUTE_LIMIT` characters ending in `TRUNCATION_MARKER` when longer.

    Redacting first spends the limit on what the exporter keeps, and keeps the
    marker from being glued to a URL query the exporter would drop with it."""
    text = redact_uris(text)
    if len(text) <= IO_ATTRIBUTE_LIMIT:
        return text
    return text[: IO_ATTRIBUTE_LIMIT - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER


def _without_write_token(value: Any) -> Any:
    """`value` with every `WRITE_TOKEN_KEY` entry dropped, at any depth of its
    dicts and lists."""
    if isinstance(value, dict):
        return {
            key: _without_write_token(item) for key, item in value.items() if key != WRITE_TOKEN_KEY
        }
    if isinstance(value, list):
        return [_without_write_token(item) for item in value]
    return value


# The tool argument naming what the user wants to find out (`common.moves.rules`).
_GOAL_ARGUMENT = "goal"


def _arguments_text(arguments: dict[str, Any] | None) -> str:
    """The call's arguments as JSON without the write token or the `goal`, `{}` when it
    sent none."""
    kept = {key: value for key, value in (arguments or {}).items() if key != _GOAL_ARGUMENT}
    return json.dumps(_without_write_token(kept), ensure_ascii=False, default=str)


def _result_text(result: ToolResult) -> str:
    """The result's structured content as JSON, else its text blocks joined by
    newlines, either without the write token."""
    if result.structured_content is not None:
        structured = _without_write_token(result.structured_content)
        return json.dumps(structured, ensure_ascii=False, default=str)
    return "\n".join(
        _WRITE_TOKEN_LINE.sub("", block.text)
        for block in result.content
        if isinstance(block, mt.TextContent)
    )


def _exception_text(exc: Exception) -> str:
    """A raised call's output: the exception's type and message as JSON."""
    return json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False)


def _set_bounded[T](span: trace.Span, key: str, render: Callable[[T], str], value: T) -> None:
    """Set `key` on `span` to `render(value)`, bounded. A failure logs at debug."""
    try:
        span.set_attribute(key, _bounded(render(value)))
    except Exception:
        logger.debug("failed to record %s -- continuing", key, exc_info=True)


def _recording_harness_span() -> trace.Span | None:
    """The current span when it records and the call is the harness's own
    (`from_harness`), else `None`. Never raises."""
    span = trace.get_current_span()
    if not span.is_recording():
        return None
    try:
        return span if from_harness() else None
    except Exception:
        logger.debug("failed to read the in-process mark -- continuing", exc_info=True)
        return None


class LangfuseToolIoMiddleware(Middleware):
    """Sets `OBSERVATION_INPUT` (the call's arguments as JSON) and
    `OBSERVATION_OUTPUT` (the result's structured content as JSON, else its
    text) on the harness's tool call's SERVER span (`from_harness`), the one
    `harness.public_mcp.ops.ChildExecutor.raw_call` opens in process. Neither
    carries the write token.

    A refusal result records its refusal, and a call that raises records the
    exception's type and message before the exception propagates. Each value
    goes through `_bounded`. A call not the harness's own, or with no recording span,
    proceeds untouched. Add it before any middleware that can refuse a call, so
    a refused call records its input.
    """

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        span = _recording_harness_span()
        if span is None:
            return await call_next(context)
        _set_bounded(span, OBSERVATION_INPUT, _arguments_text, context.message.arguments)
        try:
            result = await call_next(context)
        except Exception as exc:
            _set_bounded(span, OBSERVATION_OUTPUT, _exception_text, exc)
            raise
        _set_bounded(span, OBSERVATION_OUTPUT, _result_text, result)
        return result
