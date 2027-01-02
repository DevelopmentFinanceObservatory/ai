"""The public parent's request log."""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import Sequence
from typing import Any, override

from common.mcp.meta_keys import REFUSAL_META_KEY
from common.service.caller import MCP_CLIENT_NAME_LIMIT, current_caller, current_user_agent
from common.service.logging import JSON_FIELDS
from common.telemetry.tracing import EventLevel, RequestSpan, current_trace_id, use_request_span
from common.telemetry.uri_redaction import loggable_uri
from data_mcp.search.tool import SearchPart
from data_mcp.search.tool import search as search_tool
from fastmcp.apps import UI_EXTENSION_ID
from fastmcp.resources.base import Resource, ResourceResult
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult
from mcp import types as mt
from presentation_mcp.tools import view_support

# The name is fixed: readers select `/mcp`'s request lines by it.
logger = logging.getLogger("harness.combined_mcp")


class RequestLog(Middleware):
    """Runs each call, resource read and listing in a recorded span and logs one line for it.

    dfo-analytics' `stg_mcp_calls.sql` matches `client=` straight after the caller and takes
    everything after `client_version=` as a tail, so `user_agent` stays last. Every client string is
    cut and written as a JSON string, so it cannot forge a field. No line has a tool's arguments or
    result, and only a `ui://` URI is logged whole, since a `dfo://artifact` URI is a bearer
    credential.

    A 2025-11-25 client names itself on initialize alone, so its later calls log no client.
    """

    @override
    async def on_initialize(
        self,
        context: MiddlewareContext[mt.InitializeRequest],
        call_next: CallNext[mt.InitializeRequest, mt.InitializeResult | None],
    ) -> mt.InitializeResult | None:
        params = context.message.params if context.message is not None else None
        try:
            result = await call_next(context)
        except Exception as exc:
            _log_initialize(params, outcome=type(exc).__name__, revision=None)
            raise
        revision = result.protocol_version if result is not None else None
        _log_initialize(params, outcome="ok", revision=revision)
        return result

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        raw_name = context.message.name[:_CLIENT_TEXT_LIMIT]
        name = _loggable_tool_name(context.message.name)
        subject = f"tool={name}"
        with use_request_span(f"combined mcp tools/call {name}") as span:
            if context.message.name == "search":
                _record_search_arguments(span, context.message.arguments)
            try:
                result = await call_next(context)
            except Exception as exc:
                _log_request(context, subject=subject, outcome=type(exc).__name__, tool=raw_name)
                raise
            outcome = _record_refusal(span, result) if result.is_error else "ok"
            _log_request(context, subject=subject, outcome=outcome, tool=raw_name)
            return result

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        uri = loggable_uri(str(context.message.uri))
        with use_request_span("combined mcp resources/read"):
            try:
                result = await call_next(context)
            except Exception as exc:
                _log_request(context, subject="resource", outcome=type(exc).__name__, uri=uri)
                raise
            _log_request(context, subject="resource", outcome="ok", uri=uri)
            return result

    @override
    async def on_list_resources(
        self,
        context: MiddlewareContext[mt.ListResourcesRequest],
        call_next: CallNext[mt.ListResourcesRequest, Sequence[Resource]],
    ) -> Sequence[Resource]:
        with use_request_span("combined mcp resources/list"):
            try:
                result = await call_next(context)
            except Exception as exc:
                _log_request(context, subject="resource_list", outcome=type(exc).__name__)
                raise
            _log_request(context, subject="resource_list", outcome="ok")
            return result


# Codes that say the server or a service behind it failed, so the span is an `ERROR`.
#
# `service_unavailable` includes a call the frame row budget had no room for, and `steps_not_run` a
# plan the deadline cut. `operation_still_processing` is a call still running, so it keeps the
# default level. Every other refusal is a `WARNING`, as the caller can change it or wait it out.
_ERROR_CODES = frozenset(
    {
        "upstream_error",
        "service_unavailable",
        "internal_error",
        "frame_integrity_failed",
        "transient_unavailable",
        "timeout",
        "release_mismatch",
        "capability_unavailable",
        "steps_not_run",
    }
)


def _refusal_level(code: str | None) -> EventLevel:
    """The span level of a refusal. One with no code breaks the envelope, so it is an `ERROR`."""
    if code is None or code in _ERROR_CODES:
        return "ERROR"
    if code == "operation_still_processing":
        return "DEFAULT"
    return "WARNING"


def _record_refusal(span: RequestSpan, result: ToolResult) -> str:
    """Mark `span` with the refusal in `result` and return its code, `error` for one with none."""
    refusal = (result.meta or {}).get(REFUSAL_META_KEY) or {}
    raw_code = refusal.get("code")
    code = str(raw_code) if raw_code else None
    upstream_code = refusal.get("upstream_code")
    outcome = code or "error"
    span.record_outcome(
        level=_refusal_level(code),
        status_message=f"{outcome}: {upstream_code}" if upstream_code else outcome,
    )
    return outcome


# Any other value is recorded as `other`, since the span must not have caller text.
_OPERATION_VERBS = frozenset(
    {"rank", "aggregate", "growth", "share_of", "explain", "forecast", "report"}
)
_OPERATION_OVERS = frozenset({"place", "origin", "destination", "category", "year"})
# The names `search` declares, with the retired `operations` and `raw_query`. Any other is recorded
# as `?`, since a caller can name a key after a private identifier.
_SEARCH_KEY_NAMES = frozenset(
    {
        *inspect.signature(search_tool).parameters,
        *SearchPart.model_fields,
        "operations",
        "raw_query",
    }
)
_MAX_KEYS = 16
_MAX_PARTS = 6
_MAX_OPERATIONS = 8


def _key_names(value: Any) -> list[str]:
    """The sorted names of the first `_MAX_KEYS` keys of `value`, empty when it is no object."""
    if not isinstance(value, dict):
        return []
    keys = [
        k if isinstance(k, str) and k in _SEARCH_KEY_NAMES else "?" for k in list(value)[:_MAX_KEYS]
    ]
    return sorted(keys)


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "array" if isinstance(value, list) else "object"


def _closed(value: Any, allowed: frozenset[str]) -> str:
    return value if isinstance(value, str) and value in allowed else "other"


def _record_search_arguments(span: RequestSpan, arguments: Any) -> None:
    """Record which argument names a `search` call sent, before validation. Never raises.

    Names, verbs and `over` values come only from the closed sets above, and a part that is no
    object is recorded as its JSON type.
    """
    try:
        attributes: dict[str, Any] = {"dfo.search.argument_keys": tuple(_key_names(arguments))}
        parts = arguments.get("parts") if isinstance(arguments, dict) else None
        if isinstance(parts, list):
            parts = parts[:_MAX_PARTS]
            attributes["dfo.search.part_keys"] = tuple(
                ",".join(_key_names(part)) if isinstance(part, dict) else _json_type(part)
                for part in parts
            )
            verbs: list[str] = []
            overs: list[str] = []
            for part in parts:
                operations = part.get("operations") if isinstance(part, dict) else None
                if not isinstance(operations, list):
                    continue
                for operation in operations[:_MAX_OPERATIONS]:
                    fields = operation if isinstance(operation, dict) else {}
                    verbs.append(_closed(fields.get("verb"), _OPERATION_VERBS))
                    over = fields.get("over")
                    overs.append("none" if over is None else _closed(over, _OPERATION_OVERS))
            if verbs:
                attributes["dfo.search.operation_verbs"] = tuple(verbs)
                attributes["dfo.search.operation_overs"] = tuple(overs)
        span.set_attributes(attributes)
    except Exception:
        logger.debug("failed to record a search call's argument names -- continuing", exc_info=True)


# The longest client-supplied string a log line has, and the most mime types it lists.
_CLIENT_TEXT_LIMIT = MCP_CLIENT_NAME_LIMIT
_MIME_TYPES_LIMIT = 8
_TOOL_NAME = re.compile(rf"[A-Za-z0-9_.\-]{{1,{_CLIENT_TEXT_LIMIT}}}")
_CALLER_TOKEN = re.compile(r"[A-Za-z0-9_.:@/+\-]+")


def _log_request(
    context: MiddlewareContext[Any],
    *,
    subject: str,
    outcome: str,
    uri: str | None = None,
    tool: str | None = None,
) -> None:
    """Log one call, as the line dfo-analytics' `stg_mcp_calls.sql` and `stg_mcp_call_lines.sql`
    read.

    The record also has each key as a `JSON_FIELDS` field, with its value decoded.
    """
    fastmcp_context = context.fastmcp_context
    request_context = fastmcp_context.request_context if fastmcp_context else None
    try:
        session = fastmcp_context.session if fastmcp_context else None
    except RuntimeError:
        session = None
    if session is None:
        # A call with no session is answered as `UNDECLARED`, which empty capabilities give.
        client_info = None
        capabilities = mt.ClientCapabilities()
    else:
        client_info = session.client_params.client_info if session.client_params else None
        capabilities = session.client_capabilities
    revision = request_context.protocol_version if request_context else None
    caller = current_caller()
    trace_id = current_trace_id()
    host = _host_values(client_info=client_info, capabilities=capabilities)
    user_agent = current_user_agent()
    fields: dict[str, Any] = {
        **({"tool": tool} if tool is not None else {}),
        "outcome": outcome,
        "revision": revision,
        "caller": caller,
        "trace_id": trace_id,
        **host,
        **({"uri": uri[:_CLIENT_TEXT_LIMIT]} if uri is not None else {}),
        "user_agent": user_agent,
    }
    logger.info(
        "combined mcp call %s outcome=%s revision=%s caller=%s trace_id=%s %s%s user_agent=%s",
        subject,
        outcome,
        revision,
        _loggable_caller(caller),
        trace_id,
        _format_host(host),
        f" uri={_client_text(uri)}" if uri is not None else "",
        _user_agent(),
        extra={JSON_FIELDS: fields},
    )


def _log_initialize(
    params: mt.InitializeRequestParams | None,
    *,
    outcome: str,
    revision: str | None,
) -> None:
    """Log an initialize request. `revision` is the one the server answered with."""
    logger.info(
        "combined mcp initialize outcome=%s revision=%s caller=%s %s user_agent=%s",
        outcome,
        revision,
        _loggable_caller(current_caller()),
        _host_fields(
            client_info=params.client_info if params else None,
            capabilities=params.capabilities if params else None,
        ),
        _user_agent(),
    )


def _host_fields(
    *,
    client_info: mt.Implementation | None,
    capabilities: mt.ClientCapabilities | None,
) -> str:
    return _format_host(_host_values(client_info=client_info, capabilities=capabilities))


def _host_values(
    *,
    client_info: mt.Implementation | None,
    capabilities: mt.ClientCapabilities | None,
) -> dict[str, Any]:
    """The client and view values, cut to their limits and not yet quoted.

    `view_mime_types` is `None` when the client listed none.
    """
    settings = (capabilities.extensions or {}).get(UI_EXTENSION_ID) if capabilities else None
    mime_types = settings.get("mimeTypes") if isinstance(settings, dict) else None
    listed = (
        [str(mime)[:_CLIENT_TEXT_LIMIT] for mime in mime_types[:_MIME_TYPES_LIMIT]]
        if isinstance(mime_types, list)
        else None
    )
    return {
        "client": client_info.name[:_CLIENT_TEXT_LIMIT] if client_info else None,
        "client_version": client_info.version[:_CLIENT_TEXT_LIMIT] if client_info else None,
        "views": view_support(capabilities),
        "view_mime_types": listed,
    }


def _format_host(host: dict[str, Any]) -> str:
    name = None if host["client"] is None else json.dumps(host["client"])
    version = None if host["client_version"] is None else json.dumps(host["client_version"])
    listed = None if host["view_mime_types"] is None else json.dumps(host["view_mime_types"])
    return f"client={name} client_version={version} views={host['views']} view_mime_types={listed}"


def _user_agent() -> str | None:
    user_agent = current_user_agent()
    return None if user_agent is None else json.dumps(user_agent)


def _client_text(text: str) -> str:
    return json.dumps(text[:_CLIENT_TEXT_LIMIT])


def _loggable_caller(caller: str | None) -> str | None:
    """`caller` bare when it is a plain token, else as a JSON string with its spaces escaped.

    A client sets the header, and the log parser splits fields at ` trace_id=` and ` client=`.
    """
    if caller is None:
        return None
    caller = caller[:_CLIENT_TEXT_LIMIT]
    if _CALLER_TOKEN.fullmatch(caller):
        return caller
    return json.dumps(caller).replace(" ", "\\u0020")


def _loggable_tool_name(name: str) -> str:
    """`name` bare when it is a plain tool name, else as a JSON string, since a client sets it."""
    return name if _TOOL_NAME.fullmatch(name) else _client_text(name)
