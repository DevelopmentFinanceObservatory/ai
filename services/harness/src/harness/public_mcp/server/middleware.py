"""The public parent's middleware: result shaping, argument checks, and refusal of
raised errors."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

from analysis_mcp.server import PUBLIC_SHAPES as ANALYSIS_PUBLIC_SHAPES
from common.mcp.echoed_text import truncate_value
from common.mcp.frame_line import frame_line
from common.mcp.meta_keys import (
    DECLARED,
    FRAME_REF_META_KEY,
    HOST_KEYS,
    MOVES_META_KEY,
    SEARCH_ANSWER_META_KEY,
    SEARCH_YEARS_ASKED_META_KEY,
)
from common.mcp.public_shape import PublicShape
from common.mcp.refusal import RetryMode, internal_error_message, log_unexpected_error
from common.reading.version_notes import citation_note
from data_mcp.get_data.question import unread_answer_text
from data_mcp.search.tool import render_answer_digest
from data_mcp.server import PUBLIC_SHAPES as DATA_PUBLIC_SHAPES
from fastmcp import FastMCP
from fastmcp.exceptions import FastMCPError, NotFoundError, ResourceError, ValidationError
from fastmcp.resources.base import ResourceResult
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import Tool, ToolResult
from mcp import types as mt
from mcp.types import TextContent
from presentation_mcp.server import PUBLIC_SHAPES as PRESENTATION_PUBLIC_SHAPES
from pydantic import ValidationError as PydanticValidationError

from harness.public_mcp.server.admission import envelope_in_meta, refusal

# The logger name is fixed: readers select `/mcp`'s request lines by it.
logger = logging.getLogger("harness.combined_mcp")

# How the public parent shows and calls each tool whose form differs from its
# child's, listed on `/mcp` or run by a `run_steps` step or `chart`, as each child
# declares it beside the tool.
_PUBLIC_SHAPES: dict[str, PublicShape] = {
    **DATA_PUBLIC_SHAPES,
    **ANALYSIS_PUBLIC_SHAPES,
    **PRESENTATION_PUBLIC_SHAPES,
}

# Where `search`'s digest on the parent says to read what DFO holds: the parent lists no
# `sources` tool, and `describe` reads that catalogue.
PUBLIC_SOURCES_POINTER = (
    'To see what DFO holds and how each dataset is made, call `describe` with ref "sources".'
)


# The `_meta` keys `shape_result` keeps: every key whose audience is the host, and the
# moves, which `harness.public_mcp.server.next_line.NextLine`, the middleware outside
# `ShapeResults`, reads for the `Next:` line and then drops.
_KEPT_META_KEYS = HOST_KEYS | {MOVES_META_KEY}

# The undeclared `_meta` keys `shape_result` has logged, each logged once a process.
_LOGGED_UNDECLARED: set[str] = set()


def _kept_meta(meta: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The entries of a child's result `_meta` a public parent answers with
    (`_KEPT_META_KEYS`). An undeclared key is dropped and logged the first time."""
    kept = {}
    for key, value in (meta or {}).items():
        if key in _KEPT_META_KEYS:
            kept[key] = value
        elif key not in DECLARED and key not in _LOGGED_UNDECLARED:
            _LOGGED_UNDECLARED.add(key)
            logger.warning("dropped an undeclared _meta key from a child's result: %s", key)
    return kept or None


def shape_result(result: ToolResult, *, tool: Tool | None) -> ToolResult:
    """`result` of a call to `tool` as a public parent answers it: without
    `structuredContent`, with only the `_meta` keys whose audience is the host
    (`common.mcp.meta_keys.HOST_KEYS`) and the moves `NextLine` reads, a refusal with its envelope in `_meta`
    (`envelope_in_meta`), `search`'s digest rendered again from its
    `/v2` answer for the parent's own calls (`PUBLIC_SOURCES_POINTER`), and `get_data`'s
    digest ending with the link that cites its version (`citation_note`) and its frame line
    (`frame_reference_line`).

    The digest in `content` is the surface built for a model. A tool whose
    `tools/list` entry declares `_meta.ui.resourceUri` is an MCP App tool: its result
    carries the view's layout in `structuredContent` and the values the view binds in
    `_meta`, which the host's renderer reads, so its `structuredContent` passes, found
    from the tool's declaration, and a new app tool needs no change here. A refusal
    carries no `structuredContent` from any tool, an app tool's included. `search` puts its
    `/v2` answer in its result's `_meta` under `SEARCH_ANSWER_META_KEY` for the harness's
    own readers, which call data-mcp in process, with, per part, whether the request named
    a closed range of years under `SEARCH_YEARS_ASKED_META_KEY`, and the digest is
    rendered again from those. `get_data`
    names its frame in `_meta` (`FRAME_REF_META_KEY`), and the line a model copies the
    pair from is written here, last in the digest, before the `Next:` line
    `NextLine` appends. The pair names the frame this server holds, a rendering of the stored
    version with the places' types (`PublicShape.forced`), which dfo-apis serves under no id,
    so the version's link stands beside it.
    """
    if result.is_error:
        shaped = envelope_in_meta(result)
        return ToolResult(content=shaped.content, meta=_kept_meta(shaped.meta), is_error=True)
    meta = _kept_meta(result.meta)
    if _declares_app_view(tool):
        return ToolResult(
            content=result.content, structured_content=result.structured_content, meta=meta
        )
    content = list(result.content)
    if tool is not None and tool.name == "search":
        digest = _public_search_digest(result.meta or {})
        if digest is not None:
            content = [TextContent(type="text", text=digest)]
    if tool is not None and tool.name == "get_data":
        # The answer to a question `get_data` read no data for.
        answer = (result.meta or {}).get(SEARCH_ANSWER_META_KEY)
        if isinstance(answer, Mapping):
            text = unread_answer_text(answer, sources_pointer=PUBLIC_SOURCES_POINTER)
            content = [TextContent(type="text", text=text)]
    pair = (result.meta or {}).get(FRAME_REF_META_KEY)
    first = content[0] if content else None
    if isinstance(pair, Mapping) and isinstance(first, TextContent):
        version = (result.structured_content or {}).get("version")
        cited = citation_note(version) if isinstance(version, Mapping) else None
        lines = [line for line in (first.text, cited, frame_reference_line(pair)) if line]
        content[0] = first.model_copy(update={"text": "\n\n".join(lines)})
    return ToolResult(content=content, meta=meta)


def _public_search_digest(meta: Mapping[str, Any]) -> str | None:
    """`search`'s digest from its result's `_meta`, with `PUBLIC_SOURCES_POINTER` as its
    pointer to what DFO holds: from the `/v2` answer; `None` when `meta` holds no
    answer."""
    answer = meta.get(SEARCH_ANSWER_META_KEY)
    if not isinstance(answer, Mapping):
        return None
    asked = meta.get(SEARCH_YEARS_ASKED_META_KEY)
    return render_answer_digest(
        answer,
        years_asked=[a is True for a in asked] if isinstance(asked, list) else None,
        sources_pointer=PUBLIC_SOURCES_POINTER,
    )


def frame_reference_line(pair: Mapping[str, Any]) -> str:
    """The line naming a frame's `{spec_id, content_version}` pair, which a model passes
    to the next tool (`common.mcp.frame_line.frame_line`)."""
    return frame_line(
        spec_id=str(pair.get("spec_id")), content_version=str(pair.get("content_version"))
    )


def public_arguments(name: str, sent: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments the child's tool `name` runs with when a public caller sends
    `sent`: `sent` with its `PublicShape.forced` arguments written over it.

    `sent` naming an argument the public form hides and does not force raises the
    `ValidationError` an unlisted name raises, which a public parent refuses as
    `request_invalid` before the child validates or runs the call. A forced argument
    the caller sends is accepted and overwritten, since clients send `get_data`'s
    `place_types`.
    """
    shape = _PUBLIC_SHAPES.get(name)
    if shape is None:
        return dict(sent)
    if hidden := [
        argument for argument in sent if argument in shape.hidden and argument not in shape.forced
    ]:
        raise ValidationError(f"{name} takes no {', '.join(hidden)}") from (
            PydanticValidationError.from_exception_data(
                name,
                [
                    {
                        "type": "unexpected_keyword_argument",
                        "loc": (argument,),
                        "input": sent[argument],
                    }
                    for argument in hidden
                ],
            )
        )
    return {**sent, **shape.forced}


class ShapeResults(Middleware):
    """Answers each call with `shape_result`, and drops `outputSchema` from
    `tools/list`.

    A TypeScript-SDK client rejects a result without structured content from a tool
    that declares an output schema, so `tools/list` drops every tool's schema. Both
    apply to every tool the parent serves: a mounted child's, and a tool the parent
    registers itself, such as `run_steps`, `chart` and `describe`.
    """

    def __init__(self, *, server: FastMCP) -> None:
        self._server = server

    @override
    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        return [
            tool.model_copy(update={"output_schema": None}) for tool in await call_next(context)
        ]

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        result = await call_next(context)
        return shape_result(result, tool=await self._server.get_tool(context.message.name))


class PublicArguments(Middleware):
    """Lists each tool as `public_tool` declares it, and calls it with
    `public_arguments`.

    The `ValidationError` `public_arguments` raises for a hidden argument reaches
    `RefuseRaisedErrors`, which refuses it as `request_invalid`."""

    @override
    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        return [public_tool(tool) for tool in await call_next(context)]

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        sent = context.message.arguments or {}
        arguments = public_arguments(context.message.name, sent)
        if arguments == sent:
            return await call_next(context)
        message = context.message.model_copy(update={"arguments": arguments})
        return await call_next(context.copy(message=message))


def public_tool(tool: Tool) -> Tool:
    """`tool` as a public parent lists it, under its child's `PublicShape`:
    the shape's summary in place of the child's description when it has one, its
    paragraphs after that, every property the shape hides left out wherever the
    schema holds one, and each property it names described by its public text. A
    tool with no shape is listed as its server declares it. Each tool's annotations
    carry its title."""
    if tool.annotations is not None and tool.title:
        tool = tool.model_copy(
            update={"annotations": tool.annotations.model_copy(update={"title": tool.title})}
        )
    shape = _PUBLIC_SHAPES.get(tool.name)
    if shape is None:
        return tool
    return tool.model_copy(
        update={
            "description": "\n\n".join(
                (shape.summary or tool.description or "", *shape.paragraphs)
            ),
            "parameters": shape.parameters(tool.parameters),
        }
    )


def _declares_app_view(tool: Tool | None) -> bool:
    """Whether `tool` declares an MCP App view, `_meta.ui.resourceUri`, in `tools/list`."""
    ui = (tool.meta or {}).get("ui") if tool is not None else None
    return isinstance(ui, dict) and bool(ui.get("resourceUri"))


class RefuseRaisedErrors(Middleware):
    """Answers a tool call that raised with a refusal in the envelope a model reads.

    fastmcp reports a raised call to the client as bare text with no code or
    retry mode. This middleware sits inside every other but `PublicArguments`,
    so it sees what the call raised and what `PublicArguments` raised for it:

    - `NotFoundError`, a name no tool carries: `tool_not_found`, naming the
      tools `server` serves. The parent resolves the name before any child
      sees the call. A name in `merged_names` is answered with the listed
      call that does its work instead.
    - `ValidationError`, arguments that fail the tool's input schema:
      `request_invalid`, whose `fix` holds `problems`, one `field: problem`
      line per error pydantic found, and `accepted`, the arguments the tool's
      listing (`public_tool`) declares.
    - Any other exception, which fastmcp has already wrapped in a `ToolError`
      for an exception the tool raised: `internal_error`, which repeating the
      call will not clear. Its text can hold a bucket path or a service
      account, so the exception is logged under a trace id and the refusal
      carries fixed text.

    A resource read that raised gets the same split. fastmcp raises an error
    written for the caller (an unknown URI, and every failure of data-mcp's
    artifact resource, which logs its own) as is, and wraps any other
    exception in a `ResourceError` raised from it. An error with a `__cause__`
    is therefore one fastmcp wrapped, and fails with fixed `internal_error`
    text.
    Log lines leave out the URI, since a `dfo://artifact` URI is a bearer
    credential.

    A call made on a child server directly, as Studio's in-process calls are,
    never passes through here and keeps fastmcp's own reporting.
    """

    def __init__(
        self,
        *,
        server: FastMCP,
        merged_names: Mapping[str, MergedName],
    ) -> None:
        self._server = server
        self._merged_names = merged_names

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        name = context.message.name
        try:
            return await call_next(context)
        except NotFoundError:
            if name in self._merged_names:
                return _merged_name_refusal(name, self._merged_names[name])
            tools = sorted(
                tool.name for tool in await self._server.list_tools(run_middleware=False)
            )
            return refusal(
                code="tool_not_found",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=(
                    f"No tool is named {truncate_value(name)!r}. Call one of: {', '.join(tools)}."
                ),
                fix={"tools": tools},
            )
        except ValidationError as exc:
            tool = await self._server.get_tool(name)
            parameters = public_tool(tool).parameters if tool is not None else {}
            problems = _problems(exc, parameters)
            return refusal(
                code="request_invalid",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=(
                    f"The arguments to {name} do not match its input schema: "
                    f"{'; '.join(problems)}. Correct them and call again."
                ),
                fix={
                    "tool": name,
                    "problems": problems,
                    "accepted": list(parameters.get("properties", {})),
                },
            )
        except Exception:
            log_unexpected_error(logger, f"combined mcp: tool {name}")
            return refusal(
                code="internal_error",
                retry_mode=RetryMode.DO_NOT_RETRY,
                message=internal_error_message(subject=name),
                fix={"tool": name},
            )

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        try:
            return await call_next(context)
        except Exception as exc:
            if isinstance(exc, FastMCPError) and exc.__cause__ is None:
                raise
            log_unexpected_error(logger, "combined mcp: resource read")
            raise ResourceError(
                "internal_error: " + internal_error_message(subject="Reading this resource")
            ) from None


@dataclass(frozen=True)
class MergedName:
    """The listed call that does the work of a name no tool carries.

    Attributes:
        call: The sentence naming that call, opening with "Call <tool> ".
        fix: The refusal's `fix`: `tool`, the listed tool, and `op` or `argument`, the
            `run_steps` op or the argument that selects the work.
    """

    call: str
    fix: Mapping[str, str]


def _merged_name_refusal(name: str, merged: MergedName) -> ToolResult:
    """`tool_not_found` for `name`, naming `merged`, the listed call that does its
    work."""
    return refusal(
        code="tool_not_found",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message=f"No tool is named {name!r}. {merged.call}",
        fix=dict(merged.fix),
    )


def _problems(exc: ValidationError, parameters: dict[str, Any]) -> list[str]:
    """One `field: problem` line per error in the pydantic `ValidationError` fastmcp
    raised `exc` from. A value outside a top-level enum in `parameters` names the
    values the enum allows. What the caller sent, an argument's name included, and
    pydantic's message, which can quote it, are echoed capped
    (`echoed_text.truncate_value`)."""
    cause = exc.__cause__
    if not isinstance(cause, PydanticValidationError):
        return [str(exc)]
    properties = parameters.get("properties", {})
    problems = []
    for error in cause.errors(include_url=False):
        field = truncate_value(".".join(str(part) for part in error["loc"]))
        allowed = properties.get(field, {}).get("enum")
        if error["type"] == "literal_error" and allowed:
            values = ", ".join(str(value) for value in allowed)
            sent = truncate_value(repr(error["input"]))
            problems.append(f"{field}: must be one of {values}, not {sent}")
        else:
            problems.append(f"{field}: {truncate_value(error['msg'])}")
    return problems
