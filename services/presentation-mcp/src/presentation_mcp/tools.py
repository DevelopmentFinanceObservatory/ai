"""The `write_component`, `describe_frame` and `describe_component` tools and the reply helpers they call."""

from __future__ import annotations

import functools
import logging
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import asdict
from enum import StrEnum
from typing import Any, Literal

from common.apis.components import COMPONENT_ID
from common.mcp.echoed_text import fenced_value
from common.mcp.frame_line import frame_line
from common.mcp.meta_keys import (
    COMPONENT_META_KEY,
    COMPONENT_REPLY_META_KEY,
    PERIOD_META_KEY,
    RESOLVED_PAYLOAD_META_KEY,
    VIEW_SHELL_META_KEY,
    VIEW_STATE_META_KEY,
)
from common.mcp.refusal import (
    RefusalEnvelope,
    RetryMode,
    detail_sentence,
    internal_error_message,
    log_unexpected_error,
)
from common.mcp.refusal_result import refusal_result
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY, from_harness
from fastmcp import Context
from fastmcp.apps import UI_EXTENSION_ID
from fastmcp.server.dependencies import get_context
from fastmcp.tools import ToolResult
from fastmcp.utilities.types import Image
from mcp.types import ClientCapabilities, ImageContent, TextContent

from presentation_mcp.assembler.contract import (
    FRAME_NOTE_KEY,
    PERIOD_KEYS,
    Caller,
    Refusal,
    WriteReply,
    period_members,
)
from presentation_mcp.assembler.holder import get_assembler
from presentation_mcp.assembler.tool_schema import ARGUMENT_OF_PARAMETER
from presentation_mcp.charts.chart_worker import ChartWorker
from presentation_mcp.projection.frame_words import frame_words
from presentation_mcp.projection.projection import (
    delta_projection,
    text_projection,
    values_unchanged,
)
from presentation_mcp.settings import settings
from presentation_mcp.views.app_view import app_shell, notice_view, plots_as_chart, view_state

logger = logging.getLogger(__name__)

# The `write_component` argument that keys a create's write token on the body it
# posts (`PlatformAssembler.create_component`), so an identical create returns the
# component the first one stored. The public form forces it on
# (`presentation_mcp.server.PUBLIC_SHAPES`); Studio's calls leave it off.
CONTENT_KEYED = "content_keyed"


def _transport_caller() -> Caller:
    """Who is writing, read from the transport the request arrived on.

    `FIRST_PARTY` for the harness's own call (`common.telemetry.mcp_middleware.from_harness`),
    one Studio makes in process (`common.service.supplied_call`). `EXTERNAL` for every
    other call: one through the harness's combined server, a standalone
    deployment of this server, or one with no HTTP request behind it that the
    harness did not mark as its own.
    """
    return Caller.FIRST_PARTY if from_harness() else Caller.EXTERNAL


# Whether a successful write_component or describe_component result for an MCP Apps
# client also carries its view shell in `structuredContent`. The shell always rides in
# `_meta[VIEW_SHELL_META_KEY]`, which `view_hydration.js` lifts into place. A client
# that sees `structuredContent` sends it to the model in place of the text (Claude Code
# does), so it stays empty; set this to True to send the shell there as well.
SHELL_IN_STRUCTURED_CONTENT = False

type IncludeProjection = Literal["auto", "full", "none"]


@functools.cache
def chart_worker() -> ChartWorker:
    """Draws the chart images, in a worker process the lifespan starts and stops."""
    return ChartWorker(
        timeout_s=settings().chart_render_timeout_s, warm=settings().chart_worker_warm
    )


def _reply(reply: Mapping[str, Any] | Refusal, *, tool: str) -> ToolResult:
    """A describe_frame reply as a `ToolResult`: a refusal as `_refusal_result`, and a
    view as its words in `content` (`frame_words`) and the view itself in
    `structuredContent`, which the harness's readers take, with `is_error` false and no
    `_meta`."""
    if isinstance(reply, Refusal):
        return _refusal_result(reply, tool=tool)
    payload = dict(reply)
    return ToolResult(
        content=[TextContent(type="text", text=_frame_text(payload))], structured_content=payload
    )


def _frame_text(view: Mapping[str, Any]) -> str:
    """`frame_words` of `view`, or, when the view has a shape the words cannot read, the
    frame's pair alone (`frame_line`), so a fault in the words leaves the call's data
    standing. The fault is logged."""
    try:
        return frame_words(view)
    except Exception:
        log_unexpected_error(logger, "presentation-mcp frame_words")
        spec_id, content_version = view.get("spec_id"), view.get("content_version")
        if isinstance(spec_id, str) and isinstance(content_version, str):
            return frame_line(spec_id=spec_id, content_version=content_version)
        return ""


# Each registered tool's public arguments (`_public_arguments`), which a
# `request_invalid` refusal's `fix.accepted` lists. `_register_tools` fills it.
accepted_arguments: dict[str, tuple[str, ...]] = {}


def _refusal_result(
    refusal: Refusal, *, tool: str, view: dict[str, Any] | None = None
) -> ToolResult:
    """`refusal` from `tool` as an MCP error result in the DFO refusal envelope.

    `structuredContent` is the envelope, `{code, retry_mode, message, fix}`
    and `retry_after_s` when set, or `view` when given and
    `SHELL_IN_STRUCTURED_CONTENT` is set. `view` rides in `_meta` under
    `VIEW_SHELL_META_KEY` either way. `content` is
    `common.mcp.refusal.refusal_text` of it. The message is `refusal.detail`,
    followed by `refusal.fix` when that is display text. `fix` holds only
    what a corrected call can use. For `request_invalid` that is `tool`, one
    `field: problem` line and the arguments `tool` accepts, as the combined
    server's validation refusal does, with the `parameter` the refusal names. Otherwise it is `refusal.fix` when that
    is a mapping, and `{}`, with `pointer` or `parameter` beside it when the refusal
    names one, a parameter as the tool argument it carries (`ARGUMENT_OF_PARAMETER`).

    `_meta` is `refusal_meta` of the code, beside `detail`, `advice` and
    `values`. These are the refusal's detail, display-text fix and mapping fix
    as the assembler gave them, which the harness reads, so a Studio retry merges
    `values` alone and no `pointer` into its arguments. A `resource_exhausted`
    refusal that names its limit adds `limit_name` there, and an `over_ceiling`
    refusal that names its ceiling adds `ceiling`, its `kind` with the `cap` and
    `count` the refusal states. Neither goes in `values`, which a retry would merge
    into the call's arguments.
    """
    advice = refusal.fix if isinstance(refusal.fix, str) else None
    values = dict(refusal.fix) if isinstance(refusal.fix, Mapping) else None
    message = _refusal_message(refusal)
    if refusal.error == "request_invalid":
        fix: dict[str, Any] = _request_invalid_fix(refusal, tool=tool)
    else:
        named = {
            key: value
            for key, value in (("pointer", refusal.pointer), ("parameter", _argument(refusal)))
            if value
        }
        fix = {**(values or {}), **named}
    ceiling = (
        None
        if refusal.ceiling is None
        else {key: value for key, value in asdict(refusal.ceiling).items() if value is not None}
    )
    result = refusal_result(
        RefusalEnvelope(
            code=refusal.error,
            retry_mode=refusal.retry,
            message=message,
            fix=fix,
            retry_after_s=refusal.retry_after_s,
        ),
        structured_content=view if SHELL_IN_STRUCTURED_CONTENT else None,
        meta_extra={"detail": refusal.detail, "advice": advice, "values": values}
        | ({} if refusal.limit_name is None else {"limit_name": refusal.limit_name})
        | ({} if ceiling is None else {"ceiling": ceiling}),
    )
    if view is not None:
        result.meta = {**(result.meta or {}), VIEW_SHELL_META_KEY: view}
    return result


def _request_invalid_fix(refusal: Refusal, *, tool: str) -> dict[str, Any]:
    """The fix of a `request_invalid` refusal, holding `tool`, its accepted
    arguments, one problem, and as `parameter` the argument `refusal.parameter` carries.

    The problem names the field `refusal.pointer` points at when the pointer
    starts at one of `tool`'s arguments. With no pointer it names the argument the query
    parameter `refusal.parameter` carries (`ARGUMENT_OF_PARAMETER`), or the parameter
    itself when the table has no row for it. A pointer elsewhere, such as into a publish
    body the caller never wrote, leaves the detail alone.
    """
    accepted = accepted_arguments.get(tool, ())
    argument = _argument(refusal)
    if refusal.pointer is None and argument is not None:
        problem = f"{argument}: {refusal.detail}"
    elif (segments := (refusal.pointer or "").strip("/").split("/"))[0] in accepted:
        problem = f"{'.'.join(segments)}: {refusal.detail}"
    else:
        problem = refusal.detail
    fix: dict[str, Any] = {"tool": tool, "problems": [problem], "accepted": list(accepted)}
    return fix if argument is None else {**fix, "parameter": argument}


def _argument(refusal: Refusal) -> str | None:
    """The tool argument the query parameter `refusal` names carries, the wire name when
    `ARGUMENT_OF_PARAMETER` has no row for it, `None` when it names none."""
    if refusal.parameter is None:
        return None
    return ARGUMENT_OF_PARAMETER.get(refusal.parameter, refusal.parameter)


def _refusal_message(refusal: Refusal) -> str:
    """`refusal.detail`, followed by `refusal.fix` when that is display text."""
    advice = refusal.fix if isinstance(refusal.fix, str) else None
    return " ".join(detail_sentence(text) for text in (refusal.detail, advice) if text)


class ViewSupport(StrEnum):
    """What the calling client declared about drawing MCP Apps views."""

    DECLARED = "declared"
    UNDECLARED = "undeclared"
    UNKNOWN = "unknown"


def current_view_support() -> ViewSupport:
    """What the client of the request being served declared about the MCP Apps
    extension (`_view_support`), `UNDECLARED` outside any request."""
    try:
        ctx = get_context()
    except RuntimeError:
        return ViewSupport.UNDECLARED
    return _view_support(ctx)


def _view_support(ctx: Context) -> ViewSupport:
    """What the calling client declared about the MCP Apps extension.

    A 2025-11-25 client declares its capabilities on `initialize`, and a
    2026-07-28 client declares them in every request's `_meta`, with or
    without its client info. The combined server at `/mcp/` is stateless, so
    a 2025-11-25 request there carries no initialize params, and its
    capabilities are `UNKNOWN`. A call with no session at all is answered as
    `UNDECLARED`.
    """
    try:
        session = ctx.session
    except RuntimeError:
        return ViewSupport.UNDECLARED
    return view_support(session.client_capabilities)


def view_support(capabilities: ClientCapabilities | None) -> ViewSupport:
    """What `capabilities` declare about the MCP Apps extension, or `UNKNOWN`
    when the server holds none for the client."""
    if capabilities is None:
        return ViewSupport.UNKNOWN
    if UI_EXTENSION_ID in (capabilities.extensions or {}):
        return ViewSupport.DECLARED
    return ViewSupport.UNDECLARED


def _write_result(
    payload: dict[str, Any],
    *,
    write_token: str | None,
    lead: str | None = None,
    image: ImageContent | None = None,
    view: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
    structured: dict[str, Any] | None = None,
) -> ToolResult:
    """A successful write_component or describe_component result.

    `content` is the text a model reads: `lead` when given, the payload's `frame_note`
    when a lost frame was built again, then `image` when given. `view`, the Prefab
    shell or a notice view for an Apps client, rides in `_meta` under
    `VIEW_SHELL_META_KEY`, and in `structuredContent` only when
    `SHELL_IN_STRUCTURED_CONTENT` is set. `_meta` also adds two keys to `meta`:
    `COMPONENT_REPLY_META_KEY`, the whole `payload` with a create's write token at its
    top level, which the harness reads and the public parent drops; and
    `COMPONENT_META_KEY`, the `{component_id, revision}` the payload names, which a view
    reads. No other place carries the token: the harness's `chart` names it in its
    answer's first line, the one place a model reads it.
    """
    content: list[TextContent | ImageContent] = []
    if lead is not None:
        content.append(TextContent(type="text", text=lead))
    if isinstance(note := payload.get(FRAME_NOTE_KEY), str):
        content.append(TextContent(type="text", text=note))
    if image is not None:
        content.append(image)
    reply = payload if write_token is None else {**payload, WRITE_TOKEN_KEY: write_token}
    handle = {key: payload[key] for key in ("component_id", "revision") if key in payload}
    shell = {} if view is None else {VIEW_SHELL_META_KEY: view}
    return ToolResult(
        content=content,
        structured_content=structured or (view if SHELL_IN_STRUCTURED_CONTENT else None),
        meta={
            **(meta or {}),
            **shell,
            COMPONENT_REPLY_META_KEY: reply,
            COMPONENT_META_KEY: handle,
        },
    )


async def _component_reply(
    reply: Mapping[str, Any] | WriteReply | Refusal,
    *,
    tool: str,
    views: ViewSupport,
    include_projection: IncludeProjection,
    revise: bool = False,
    attach_image: bool = False,
) -> ToolResult:
    """A write_component or describe_component reply, from `tool`, as a `ToolResult`.

    A successful reply's `resolved_payload` leaves the payload and rides in
    `_meta` under `RESOLVED_PAYLOAD_META_KEY`. A write reply's period members
    (`period_members`) ride in `_meta` under `PERIOD_META_KEY`; a read's body keeps
    them. The rest of the payload, with a create's write token, rides in `_meta`
    under `COMPONENT_REPLY_META_KEY` (`_write_result`). `content` is the projection
    `_projection` picks, when it picks one. An Apps client, one whose `views` is
    `DECLARED` or `UNKNOWN`, gets the envelope's Prefab shell in `_meta` under
    `VIEW_SHELL_META_KEY` and, since the shell holds no data value, `view_state` of the
    envelope under `VIEW_STATE_META_KEY`, the values the shell binds. No result carries
    `structuredContent` unless `SHELL_IN_STRUCTURED_CONTENT` is set. Only a
    `WriteReply` carries a write token. A `write_component` reply, and a describe whose
    caller sets `attach_image`, to a client whose `views` is `UNDECLARED` gets
    `_chart_image` in `content`; any other describe attaches no image.

    The write has already committed when this runs, and refusing it would
    invite a duplicate, so a reply without an envelope, or one whose envelope fails
    to render, still succeeds with no projection and logs why. For those replies and
    for a refusal, an Apps client's renderer draws a `notice_view` saying why there
    is nothing to draw, and `content` is unchanged.
    """
    app = views is not ViewSupport.UNDECLARED
    if isinstance(reply, Refusal):
        return _refusal_result(
            reply,
            tool=tool,
            view=_notice(app, f"The request was refused: {_refusal_message(reply)}"),
        )
    payload = _payload(reply)
    structured = _caller_content(payload)
    if isinstance(payload.get("native_component"), dict):
        return _native_component_result(
            payload, structured=structured, include_projection=include_projection
        )
    _drop_unread_description(payload)
    write_token = payload.pop(WRITE_TOKEN_KEY, None) if isinstance(reply, WriteReply) else None
    envelope = payload.pop("resolved_payload", None)
    # A write reply's period members leave the component payload for their own `_meta`
    # key (`PERIOD_META_KEY`). A read keeps the platform's body whole.
    period = period_members(payload) if isinstance(reply, WriteReply) else {}
    if isinstance(reply, WriteReply):
        for key in PERIOD_KEYS:
            payload.pop(key, None)
    period_meta = {PERIOD_META_KEY: period} if period else {}
    component_id = payload.get("component_id")
    if envelope is None:
        logger.warning("platform reply for %s carried no resolved_payload", component_id)
        return _write_result(
            payload,
            write_token=write_token,
            view=_notice(app, "The platform returned no revision of this component to draw."),
            meta=period_meta or None,
            structured=structured,
        )
    meta = {RESOLVED_PAYLOAD_META_KEY: envelope, **period_meta}
    try:
        lead = _projection(
            envelope,
            _fenced_changes(payload, structured),
            include_projection=include_projection,
            revise=revise,
        )
        if not app:
            image = None
            if tool == "write_component" or attach_image:
                image = await _chart_image(
                    envelope, include_projection=include_projection, component_id=component_id
                )
            return _write_result(
                payload,
                write_token=write_token,
                lead=lead,
                image=image,
                meta=meta,
                structured=structured,
            )
        return _write_result(
            payload,
            write_token=write_token,
            lead=lead,
            view=app_shell(envelope, base_url=settings().presentation_public_url),
            meta={**meta, VIEW_STATE_META_KEY: view_state(envelope)},
            structured=structured,
        )
    except Exception:
        log_unexpected_error(
            logger, f"presentation-mcp rendering the resolved revision of {component_id}"
        )
        return _write_result(
            payload,
            write_token=write_token,
            view=_notice(app, "This revision of the component could not be drawn."),
            meta=meta,
            structured=structured,
        )


def _drop_unread_description(payload: dict[str, Any]) -> None:
    """Take a `description` that is no object off `payload`, so the card goes out without
    one. The log names the component and the type, and none of the value. A null is a
    component without a description, so it is taken off and not logged."""
    description = payload.get("description")
    if isinstance(description, dict):
        return
    payload.pop("description", None)
    if description is not None:
        logger.warning(
            "component %s, revision %s: the platform's description is no object but %s; "
            "the card goes out without it",
            payload.get("component_id"),
            payload.get("revision"),
            type(description).__name__,
        )


def _caller_content(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    text = payload.get("caller_text")
    if not isinstance(text, dict) or not text:
        return None
    return {
        "component_id": payload["component_id"],
        "revision": payload["revision"],
        **text,
    }


def _fenced_changes(payload: Mapping[str, Any], structured: Mapping[str, Any] | None) -> Any:
    changed = payload.get("changed", ())
    if structured is None:
        return changed
    return [
        {
            key: fenced_value(value)
            if key in {"prior", "new"} and isinstance(value, str)
            else value
            for key, value in item.items()
        }
        if item.get("field") in {"title", "text"}
        else item
        for item in changed
    ]


def _native_component_result(
    payload: dict[str, Any],
    *,
    structured: dict[str, Any] | None,
    include_projection: IncludeProjection,
) -> ToolResult:
    lead = None
    if include_projection != "none":
        lead = f"Component {payload['component_id']}, revision {payload['revision']}."
        if structured:
            text = [
                fenced_value(value["text"])
                for value in structured.values()
                if isinstance(value, dict)
            ]
            if text:
                lead += " Caller-provided text " + " ".join(text)
    return _write_result(payload, write_token=None, lead=lead, structured=structured)


async def _chart_image(
    envelope: Mapping[str, Any],
    *,
    include_projection: IncludeProjection,
    component_id: object,
) -> ImageContent | None:
    """The envelope's chart as a PNG content block, or `None` for none.

    The caller has already limited this to a client that cannot draw the
    view. `include_projection="none"` asks for no lead, and the image counts
    as one. Only an envelope that `plots_as_chart` goes to `chart_worker`,
    so a table, a stat card, or a log-axis chart skips the worker's queue
    and its envelope stays in the server process. The render runs in the
    worker's process, off the event loop, and a chart past `chart_image`'s
    size limits, a render past `settings().chart_render_timeout_s`, which
    kills the worker, or a worker that died leaves the result without the
    image. The write has committed, so a render that raises is logged and
    the result goes out without the image too.
    """
    if include_projection == "none":
        return None
    try:
        if not plots_as_chart(envelope):
            return None
        png = await chart_worker().render(envelope, component_id=component_id)
    except Exception:
        log_unexpected_error(logger, f"presentation-mcp drawing the chart of {component_id}")
        return None
    if png is None:
        return None
    return Image(data=png, format="png").to_image_content()


def _projection(
    envelope: Mapping[str, Any],
    changed: Sequence[Mapping[str, Any]],
    *,
    include_projection: IncludeProjection,
    revise: bool,
) -> str | None:
    """The text leading `content`, or `None` for none.

    `auto` and `full` alike return the one-line delta on a revise that left the
    values as they were (`values_unchanged`), and the projection on a create, on a
    describe, and on every other revise. `none` suppresses it. Every client gets the
    same text; no projection carries a table of values.
    """
    if include_projection == "none":
        return None
    if revise and values_unchanged(envelope["component"]["type"], changed):
        return delta_projection(envelope, changed)
    return text_projection(envelope)


def _notice(app: bool, text: str) -> dict[str, Any] | None:
    """`notice_view(text)` for an Apps client, else `None`."""
    return notice_view(text, base_url=settings().presentation_public_url) if app else None


def _payload(reply: Mapping[str, Any] | WriteReply) -> dict[str, Any]:
    if isinstance(reply, WriteReply):
        return {k: v for k, v in asdict(reply).items() if v is not None}
    return dict(reply)


async def _safely(call: Awaitable[Any]) -> Any:
    """The safety net: an unexpected exception leaves as an `internal_error`
    refusal that carries none of its text; the exception is logged."""
    try:
        return await call
    except Exception:
        log_unexpected_error(logger, "presentation-mcp assembler call")
        return Refusal(
            error="internal_error",
            retry=RetryMode.DO_NOT_RETRY,
            detail=internal_error_message(subject="This call"),
        )


def _missing_write_token(component_id: str) -> Refusal:
    """The local refusal for a revise that names no write token."""
    return Refusal(
        error="request_invalid",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail=f"Revising {component_id} needs the write_token its create returned.",
        fix=(
            "Pass that write_token with component_id. Without it, create a new "
            "component: call write_component without component_id. "
            "describe_component on this id returns its intent to start from."
        ),
        pointer="/write_token",
    )


async def write_component(
    intent: dict[str, Any],
    ctx: Context,
    component_id: str | None = None,
    write_token: str | None = None,
    include_projection: IncludeProjection = "auto",
    rebuild_lost_frames: bool = False,
    content_keyed: bool = False,
) -> ToolResult:
    """Write a component: one of the platform's six typed members, line_chart, stat_card, bar_chart, table, note_narration, or source_card.

    Omitting component_id creates a new component from a complete intent.
    Passing component_id and write_token, which the component's create
    returned, edits that component from intent as a patch holding only the
    changed fields.
    An edit adds a revision. Earlier revisions stay stored, and
    describe_component reads one by its number.

    The reply's fact_summary.change populates only for a stat_card whose
    intent authors a change object with a basis. line_chart, bar_chart,
    table, note_narration, and source_card carry no change property,
    whatever the intent sends.

    The component_id a reply returns is the only way back to that component.
    A create's reply also returns a write_token, in its _meta beside the
    component's stored intent and fact_summary. A revise needs the token,
    and the component_id alone lets anyone read the component. Use the token
    only in later tool calls and leave it out of replies to the user, since
    anyone who sees it can revise the component. Mention the component_id
    only when the user asks for it. Without the token, create a new
    component; describe_component returns the old one's intent to start from.

    intent's frame_ref is the spec_id and content_version pair a data tool's
    reply returned. A frame_ref whose spec_id starts with ops_ and whose
    content_version starts with ocv_ names an Analysis Toolkit result, and
    is presentable like any other frame_ref.

    A create's reply leads with one line naming what the component shows,
    then a summary of its values: first, latest, lowest and highest values and
    the change per series, a bar's largest and smallest, or a stat card's value.
    An edit whose patch changes only title, scale, or range leads with one line
    naming what changed instead. A client that does not draw views also gets
    the chart as a PNG. include_projection none leaves the text out; full and
    auto send the same text.
    """
    assembler = get_assembler()
    caller = _transport_caller()
    if component_id is None:
        reply = await _safely(
            assembler.create_component(
                intent=intent,
                caller=caller,
                rebuild_lost_frames=rebuild_lost_frames,
                content_keyed=content_keyed,
            )
        )
    elif write_token is None and not (
        settings().api_readers.native and COMPONENT_ID.fullmatch(component_id)
    ):
        reply = _missing_write_token(component_id)
    else:
        reply = await _safely(
            assembler.revise_component(
                component_id=component_id,
                patch=intent,
                write_token=write_token or "",
                caller=caller,
            )
        )
    return await _component_reply(
        reply,
        tool="write_component",
        views=_view_support(ctx),
        include_projection=include_projection,
        revise=component_id is not None,
    )


async def describe_frame(
    frame_ref: dict[str, Any],
    dimension: str | None = None,
    query: str | None = None,
    rebuild_lost_frames: bool = False,
) -> ToolResult:
    """Describe a frame: its dimensions, their values, and the periods it covers.

    frame_ref is the spec_id and content_version pair a data tool's reply
    returned. Any caller holding a frame_ref can use it, whichever caller
    minted it. A spec_id alone reads the newest version, and the reply names
    its content_version.

    Use it before write_component, to see a frame's dimensions and values and
    choose what to chart.
    """
    reply = await _safely(
        get_assembler().get_frame_view(
            frame_ref=frame_ref,
            dimension=dimension,
            query=query,
            rebuild_lost_frames=rebuild_lost_frames,
        )
    )
    return _reply(reply, tool="describe_frame")


async def describe_component(
    component_id: str,
    ctx: Context,
    revision: int | None = None,
    include_projection: IncludeProjection = "auto",
    attach_image: bool = False,
) -> ToolResult:
    """Describe a stored component: its intent and fact_summary, at the current revision or an older one.

    revision is the count the platform increments on every write, starting
    at 1 on create. Omit it to read the current revision.

    component_id is the id a previous write_component reply returned.

    The reply leads with one line naming what the component shows, then a
    summary of its values. include_projection none leaves the text out; full
    and auto send the same text. attach_image true also gives a client that
    does not draw views the chart as a PNG, as a write does.
    """
    reply = await _safely(
        get_assembler().get_component(component_id=component_id, revision=revision)
    )
    return await _component_reply(
        reply,
        tool="describe_component",
        views=_view_support(ctx),
        include_projection=include_projection,
        attach_image=attach_image,
    )
