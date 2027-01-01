"""The public parent's middleware: result shaping, argument checks, the import of a
version 1 `spec_` id passed alone, and refusal of raised errors."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

from analysis_mcp.server import PUBLIC_SHAPES as ANALYSIS_PUBLIC_SHAPES
from common.apis.errors import LiveApisError, LiveApisNotConfigured
from common.materialisation.records.record_lookup import record_lookup_client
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
from data_mcp.definitions.holder import get_store
from data_mcp.definitions.identity import IdentityMismatch
from data_mcp.definitions.protocol import SCHEMA_VERSION, DefinitionStoreUnavailable
from data_mcp.definitions.writes import SPEC_ID_PATTERN
from data_mcp.get_data.question import unread_answer_text
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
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

from harness.plan.search.dataset_definition import importer_refused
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


async def import_bare_specs(name: str, arguments: Mapping[str, Any]) -> dict[str, Any] | ToolResult:
    """The arguments tool `name` runs with when a caller passes `arguments`: each
    `spec_` id passed alone that is a version 1 id moved to the `/v2` dataset dfo-apis
    imports it to (`v2_dataset_id`), every other argument as sent.

    A version 1 id fresh from `search` names a definition data-mcp's definition store
    holds, and dfo-apis imports it (`{"import": definition}`), so the
    call runs on the `/v2` dataset. An id the store does not hold, a `/v2` dataset id
    among them, passes as sent. Returns the refusal, in `name`'s name, of the first id
    that cannot be imported in place of the arguments. Studio goes through `get_data`,
    and its conversations hold `/v2` datasets once loaded.
    """
    spec_ids = _bare_spec_ids(arguments)
    moved = await asyncio.gather(*(v2_dataset_id(spec_id, tool=name) for spec_id in spec_ids))
    if refused := next((one for one in moved if isinstance(one, ToolResult)), None):
        return refused
    moves = {
        spec_id: dataset_id
        for spec_id, dataset_id in zip(spec_ids, moved, strict=True)
        if isinstance(dataset_id, str) and dataset_id != spec_id
    }
    return _with_spec_ids(arguments, moves)


# What one id may take of a call: the store read.
_STORE_READ_LIMIT_S = 2.0
# How long a caller waits before retrying an import dfo-apis did not answer.
_IMPORT_RETRY_AFTER_S = 2.0
# The `/v2` dataset each version 1 id this process imported moved to, oldest first.
# dfo-apis answers an id it imported before with the same dataset.
_IMPORTED_LIMIT = 10_000
_imported: dict[str, str] = {}


async def v2_dataset_id(spec_id: str, *, tool: str) -> str | ToolResult:
    """The id tool `tool` reads `spec_id` under: the `/v2` dataset dfo-apis
    imports it to when data-mcp's definition store holds it as a version 1 definition,
    else `spec_id` itself, logged when the store could not answer.

    Returns the refusal of `tool` for an import that did not land:
    `ToolRefusal.spec_not_registered` where dfo-apis' importer refuses the definition
    (`harness.plan.search.dataset_definition.importer_refused`), which the same id
    meets again, else `ToolRefusal.service_unavailable`, to retry.
    """
    if (held := _imported.get(spec_id)) is not None:
        return held
    definition = await _held_definition(spec_id)
    if definition is None:
        return spec_id
    client = record_lookup_client()
    if client is None:
        logger.warning("no dfo-apis client imports %s", spec_id)
        return _import_unavailable(tool, detail=None)
    try:
        dataset = await client.import_dataset(definition=definition)
    except (LiveApisError, LiveApisNotConfigured) as exc:
        logger.warning("dfo-apis did not import %s: %r", spec_id, exc)
        if isinstance(exc, LiveApisNotConfigured):
            code = None
        elif importer_refused(exc):
            return to_tool_result(
                ToolRefusal.spec_not_registered(
                    tool=tool, spec_id=spec_id, upstream_code=exc.code, detail=exc.detail
                )
            )
        else:
            code = exc.code
        return _import_unavailable(tool, detail=code)
    dataset_id = str(dataset["id"])
    _imported[spec_id] = dataset_id
    while len(_imported) > _IMPORTED_LIMIT:
        del _imported[next(iter(_imported))]
    return dataset_id


async def _held_definition(spec_id: str) -> dict[str, Any] | None:
    """The version 1 definition data-mcp's definition store holds for `spec_id`, `None`
    where it holds none or could not answer, which is logged."""
    try:
        async with asyncio.timeout(_STORE_READ_LIMIT_S):
            stored = await get_store().get(spec_id, schema_version=SCHEMA_VERSION)
    except (TimeoutError, DefinitionStoreUnavailable, IdentityMismatch):
        logger.warning("definition of %s unread; passed as sent", spec_id, exc_info=True)
        return None
    return json.loads(stored.canonical_bytes) if stored is not None else None


def _import_unavailable(tool: str, *, detail: str | None) -> ToolResult:
    """`tool`'s refusal of an id whose import dfo-apis did not answer, to retry."""
    return to_tool_result(
        ToolRefusal.service_unavailable(
            service=f"{tool}'s dataset import",
            retry_after_s=_IMPORT_RETRY_AFTER_S,
            detail=detail,
        )
    )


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


# The arguments that name a frame, and the intent member of `write_component` that does.
_FRAME_ARGUMENTS = ("frame_ref", "right_frame_ref", "denominator_frame_ref")
_BARE_SPEC_ID = re.compile(SPEC_ID_PATTERN)


def _bare_spec_ids(arguments: Mapping[str, Any]) -> list[str]:
    """The `spec_` ids `arguments` pass alone, each once."""
    intent = arguments.get("intent")
    frames = [
        *(arguments.get(name) for name in _FRAME_ARGUMENTS),
        intent.get("frame_ref") if isinstance(intent, dict) else None,
    ]
    return list(
        dict.fromkeys(
            spec_id
            for frame in frames
            if isinstance(frame, dict)
            and frame.get("content_version") is None
            and isinstance(spec_id := frame.get("spec_id"), str)
            and _BARE_SPEC_ID.match(spec_id)
        )
    )


def _with_spec_ids(arguments: Mapping[str, Any], moves: Mapping[str, str]) -> dict[str, Any]:
    """`arguments` with each frame that passes a `spec_` id of `moves` alone naming the
    id it moves to."""

    def moved(frame: object) -> object:
        if (
            isinstance(frame, dict)
            and frame.get("content_version") is None
            and isinstance(spec_id := frame.get("spec_id"), str)
            and spec_id in moves
        ):
            return {**frame, "spec_id": moves[spec_id]}
        return frame

    out = {
        name: moved(value) if name in _FRAME_ARGUMENTS else value
        for name, value in arguments.items()
    }
    intent = out.get("intent")
    if isinstance(intent, dict) and "frame_ref" in intent:
        out["intent"] = {**intent, "frame_ref": moved(intent["frame_ref"])}
    return out


class ImportBareSpecs(Middleware):
    """Calls each of `tools`, mounted child tools the parent lists, with the arguments
    `import_bare_specs` moves to `/v2` datasets, or answers the call with its refusal. A
    name outside them, disabled or misspelt, never reaches dfo-apis. The parent's own
    tools, such as `run_steps`, `chart` and `describe`, check their arguments first, and
    their `harness.public_mcp.ops.executor.ChildExecutor` imports before each child call
    it sends.
    """

    def __init__(self, *, tools: frozenset[str]) -> None:
        self._tools = tools

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        if context.message.name not in self._tools:
            return await call_next(context)
        sent = context.message.arguments or {}
        arguments = await import_bare_specs(context.message.name, sent)
        if isinstance(arguments, ToolResult):
            return arguments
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
