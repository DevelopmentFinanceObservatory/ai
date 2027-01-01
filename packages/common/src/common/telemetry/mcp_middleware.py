"""FastMCP middleware that puts a harness turn's Langfuse session, and each call's input and output,
on an MCP server's spans.

Both act only on a call the harness makes in process, so an outside client cannot stamp a session on
spans. `import common` and `common.telemetry.tracing` must not import this module, since it imports
fastmcp.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from typing import Any

import mcp.types as mt
from fastmcp.server.dependencies import fastmcp_request_ctx
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from opentelemetry import trace

from common.mcp.meta_keys import (
    COMPONENT_REPLY_META_KEY,
    SESSION_META_KEY,
    TAGS_META_KEY,
    USER_META_KEY,
)
from common.service.supplied_call import in_process_call, supplied_call_meta
from common.telemetry.tracing import use_call_session
from common.telemetry.uri_redaction import redact_uris

logger = logging.getLogger(__name__)

# The span attributes Langfuse reads as an observation's input and output, each a JSON string.
OBSERVATION_INPUT = "langfuse.observation.input"
OBSERVATION_OUTPUT = "langfuse.observation.output"

# Characters in one attribute, the truncation marker included.
IO_ATTRIBUTE_LIMIT = 16 * 1024
TRUNCATION_MARKER = "...[truncated]"

# The field presentation-mcp returns a component's write token under, and the argument a revise
# sends it back as. The token is a bearer secret granting revises of that component, so no span has
# it.
WRITE_TOKEN_KEY = "write_token"


def from_harness() -> bool:
    return in_process_call()


def call_meta() -> Mapping[str, Any] | None:
    if in_process_call():
        return supplied_call_meta()
    request_context = fastmcp_request_ctx.get()
    return request_context.meta if request_context is not None else None


def _harness_call_attributes() -> dict[str, Any]:
    """The `use_call_session` arguments in the supplied `_meta`, each present only when well formed.
    `{}` for a call that is not the harness's, whatever its request says. Never raises.
    """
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
    """Runs each of the harness's tool calls inside `use_call_session`. Add it before any middleware
    that can refuse a call, so a refused call's span has the session too.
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
    """`text` with the credentials in its URIs cut out, then cut to `IO_ATTRIBUTE_LIMIT`. Redacting
    first keeps the truncation marker off a URL query, which the exporter would drop with the
    marker.
    """
    text = redact_uris(text)
    if len(text) <= IO_ATTRIBUTE_LIMIT:
        return text
    return text[: IO_ATTRIBUTE_LIMIT - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER


def _without_write_token(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_write_token(item) for key, item in value.items() if key != WRITE_TOKEN_KEY
        }
    if isinstance(value, list):
        return [_without_write_token(item) for item in value]
    return value


_GOAL_ARGUMENT = "goal"


def _arguments_text(arguments: dict[str, Any] | None) -> str:
    """The `goal` is left out because it only orders a digest's `Next:` line and goes to Jev alone."""
    kept = {key: value for key, value in (arguments or {}).items() if key != _GOAL_ARGUMENT}
    return json.dumps(_without_write_token(kept), ensure_ascii=False, default=str)


def _result_text(result: ToolResult) -> str:
    """The structured content, else the component payload presentation-mcp's write and describe
    replies have in `_meta`, both without the write token, else the text blocks.
    """
    if result.structured_content is not None:
        structured = _without_write_token(result.structured_content)
        return json.dumps(structured, ensure_ascii=False, default=str)
    if (reply := (result.meta or {}).get(COMPONENT_REPLY_META_KEY)) is not None:
        return json.dumps(_without_write_token(reply), ensure_ascii=False, default=str)
    return "\n".join(block.text for block in result.content if isinstance(block, mt.TextContent))


def _exception_text(exc: Exception) -> str:
    return json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False)


def _set_bounded[T](span: trace.Span, key: str, render: Callable[[T], str], value: T) -> None:
    try:
        span.set_attribute(key, _bounded(render(value)))
    except Exception:
        logger.debug("failed to record %s -- continuing", key, exc_info=True)


def _recording_harness_span() -> trace.Span | None:
    span = trace.get_current_span()
    if not span.is_recording():
        return None
    try:
        return span if from_harness() else None
    except Exception:
        logger.debug("failed to read the in-process mark -- continuing", exc_info=True)
        return None


class LangfuseToolIoMiddleware(Middleware):
    """Sets the harness's tool call's input and output on its SERVER span, without the write token.
    A call that raises records the exception before it propagates. Add it before any middleware
    that can refuse a call, so a refused call records its input.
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
