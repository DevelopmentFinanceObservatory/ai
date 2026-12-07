"""The `write_component`, `describe_frame` and `describe_component` tools and the reply helpers they call."""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import asdict
from enum import StrEnum
from typing import Any, Literal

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
from fastmcp.tools import ToolResult
from fastmcp.utilities.types import Image
from mcp.types import ClientCapabilities, ImageContent, TextContent

from presentation_mcp.assembler.contract import (
    PERIOD_KEYS,
    PERIOD_META_KEY,
    RESOLVED_PAYLOAD_META_KEY,
    VIEW_STATE_META_KEY,
    Caller,
    Refusal,
    WriteReply,
    period_members,
)
from presentation_mcp.assembler.holder import get_assembler
from presentation_mcp.charts.chart_worker import ChartWorker
from presentation_mcp.projection.projection import (
    ROWLESS_NOTICE,
    UNKNOWN_HOST_ROWLESS_NOTICE,
    delta_projection,
    text_projection,
)
from presentation_mcp.settings import settings
from presentation_mcp.views.app_view import app_shell, notice_view, plots_as_chart, view_state

logger = logging.getLogger(__name__)


def _transport_caller() -> Caller:
    """Who is writing, read from the transport the request arrived on.

    `FIRST_PARTY` for the harness's own call (`common.telemetry.mcp_middleware.from_harness`),
    one Studio makes in process (`common.service.supplied_call`). `EXTERNAL` for every
    other call: one through the harness's combined server, a standalone
    deployment of this server, or one with no HTTP request behind it that the
    harness did not mark as its own.
    """
    return Caller.FIRST_PARTY if from_harness() else Caller.EXTERNAL


# Per member type, the intent fields in the catalogue's intent schemas that
# change how a component looks and none of the facts it shows: `title` on
# every member that has one, and `scale` and `range` on the value axis of
# line_chart and bar_chart. Under `include_projection="auto"`, a revise that
# changed only these returns a one-line delta. A revise that changed any
# other field returns the full text projection, whether the field is
# `select`, `window`, a stat_card's `change`, a note_narration's `text`, or
# one a later catalogue adds, and so does any revise of a member type this
# map does not name.
_PRESENTATION_ONLY_FIELDS: dict[str, frozenset[str]] = {
    "line_chart": frozenset({"title", "scale", "range"}),
    "bar_chart": frozenset({"title", "scale", "range"}),
    "table": frozenset({"title"}),
    "stat_card": frozenset({"title"}),
    "note_narration": frozenset(),
    "source_card": frozenset(),
}

type IncludeProjection = Literal["auto", "full", "none"]


@functools.cache
def chart_worker() -> ChartWorker:
    """Draws the chart images, in a worker process the lifespan starts and stops."""
    return ChartWorker(
        timeout_s=settings().chart_render_timeout_s, warm=settings().chart_worker_warm
    )


def _reply(reply: Mapping[str, Any] | Refusal, *, tool: str) -> ToolResult:
    """A describe_frame reply as a `ToolResult`: a refusal as
    `_refusal_result`, and a mapping as its JSON in both `content` and
    `structuredContent`, with `is_error` false and no `_meta`."""
    if isinstance(reply, Refusal):
        return _refusal_result(reply, tool=tool)
    payload = dict(reply)
    return ToolResult(content=payload, structured_content=payload)


# Each registered tool's public arguments (`_public_arguments`), which a
# `request_invalid` refusal's `fix.accepted` lists. `_register_tools` fills it.
accepted_arguments: dict[str, tuple[str, ...]] = {}


def _refusal_result(
    refusal: Refusal, *, tool: str, view: dict[str, Any] | None = None
) -> ToolResult:
    """`refusal` from `tool` as an MCP error result in the DFO refusal envelope.

    `structuredContent` is the envelope, `{code, retry_mode, message, fix}`
    and `retry_after_s` when set, or `view` when given. `content` is
    `common.mcp.refusal.refusal_text` of it. The message is `refusal.detail`,
    followed by `refusal.fix` when that is display text. `fix` holds only
    what a corrected call can use. For `request_invalid` that is `tool`, one
    `field: problem` line and the arguments `tool` accepts, as the combined
    server's validation refusal does. Otherwise it is `refusal.fix` when that
    is a mapping, and `{}`, with `pointer` beside it when the refusal names one.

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
        fix = {**(values or {}), **({"pointer": refusal.pointer} if refusal.pointer else {})}
    ceiling = (
        None
        if refusal.ceiling is None
        else {key: value for key, value in asdict(refusal.ceiling).items() if value is not None}
    )
    return refusal_result(
        RefusalEnvelope(
            code=refusal.error,
            retry_mode=refusal.retry,
            message=message,
            fix=fix,
            retry_after_s=refusal.retry_after_s,
        ),
        structured_content=view,
        meta_extra={"detail": refusal.detail, "advice": advice, "values": values}
        | ({} if refusal.limit_name is None else {"limit_name": refusal.limit_name})
        | ({} if ceiling is None else {"ceiling": ceiling}),
    )


def _request_invalid_fix(refusal: Refusal, *, tool: str) -> dict[str, Any]:
    """The fix of a `request_invalid` refusal, holding `tool`, its accepted
    arguments, and one problem.

    The problem names the field `refusal.pointer` points at when the pointer
    starts at one of `tool`'s arguments. A pointer elsewhere, such as into a
    publish body the caller never wrote, leaves the detail alone.
    """
    accepted = accepted_arguments.get(tool, ())
    segments = (refusal.pointer or "").strip("/").split("/")
    if segments[0] in accepted:
        problem = f"{'.'.join(segments)}: {refusal.detail}"
    else:
        problem = refusal.detail
    return {"tool": tool, "problems": [problem], "accepted": list(accepted)}


def _refusal_message(refusal: Refusal) -> str:
    """`refusal.detail`, followed by `refusal.fix` when that is display text."""
    advice = refusal.fix if isinstance(refusal.fix, str) else None
    return " ".join(detail_sentence(text) for text in (refusal.detail, advice) if text)


class ViewSupport(StrEnum):
    """What the calling client declared about drawing MCP Apps views."""

    DECLARED = "declared"
    UNDECLARED = "undeclared"
    UNKNOWN = "unknown"


# The notice standing in for the data table, per client that gets the
# projection without it.
_ROWLESS_NOTICES = {
    ViewSupport.DECLARED: ROWLESS_NOTICE,
    ViewSupport.UNKNOWN: UNKNOWN_HOST_ROWLESS_NOTICE,
}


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


def _write_token_text(write_token: str) -> str:
    """The content block carrying a create's write token on its last line."""
    return (
        "A revise needs this write_token with the component_id. Use the token only "
        "in later tool calls and leave it out of replies to the user, since anyone "
        "who sees it can revise the component. Mention the component_id only when "
        "the user asks for it. Without the token, create a new component.\n"
        f"{WRITE_TOKEN_KEY}: {write_token}"
    )


def _write_result(
    payload: dict[str, Any],
    *,
    write_token: str | None,
    lead: str | None = None,
    image: ImageContent | None = None,
    view: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> ToolResult:
    """A successful write_component or describe_component result.

    `content` is `lead` when given, then `payload` as JSON, then, on a
    create, `_write_token_text`, so the token is the last line of the text
    every client reads. `image`, when given, sits between the payload and the
    token block. `structuredContent` is `view` when given, the Prefab
    shell or a notice view for an Apps client, and otherwise `payload` with
    the write token at its top level. Neither the view nor `meta` ever
    carries the token.
    """
    vocabulary = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    content = [TextContent(type="text", text=vocabulary)]
    if lead is not None:
        content.insert(0, TextContent(type="text", text=lead))
    structured = payload
    if image is not None:
        content.append(image)
    if write_token is not None:
        content.append(TextContent(type="text", text=_write_token_text(write_token)))
        structured = {**payload, WRITE_TOKEN_KEY: write_token}
    return ToolResult(
        content=content,
        structured_content=structured if view is None else view,
        meta=meta,
    )


async def _component_reply(
    reply: Mapping[str, Any] | WriteReply | Refusal,
    *,
    tool: str,
    views: ViewSupport,
    include_projection: IncludeProjection,
    revise: bool = False,
) -> ToolResult:
    """A write_component or describe_component reply, from `tool`, as a `ToolResult`.

    A successful reply's `resolved_payload` leaves the payload and rides in
    `_meta` under `RESOLVED_PAYLOAD_META_KEY`. A write reply's period members
    (`period_members`) ride in `_meta` under `PERIOD_META_KEY`, out of the
    model vocabulary; a read's body reaches the model whole. `content` is the projection
    `_projection` picks, when it picks one, then the payload, the model
    vocabulary, as JSON, then a create's write token (`_write_result`).
    `structuredContent` is the envelope's Prefab shell for an Apps client,
    one whose `views` is `DECLARED` or `UNKNOWN`, and the payload otherwise.
    The shell holds no data value, so for an Apps client `_meta` also
    carries `view_state` of the envelope under `VIEW_STATE_META_KEY`, the
    values the shell binds. Only a `WriteReply` carries a write token. A
    client whose `views` is `UNDECLARED` gets `_chart_image` in `content`.

    The write has already committed when this runs, and refusing it would
    invite a duplicate, so a reply without an envelope, or one whose
    envelope fails to render, still succeeds with the model vocabulary
    alone and logs why. For those replies and for a refusal, an Apps
    client's renderer draws a `notice_view` saying why there is nothing to
    draw, and `content` is unchanged.
    """
    app = views is not ViewSupport.UNDECLARED
    if isinstance(reply, Refusal):
        return _refusal_result(
            reply,
            tool=tool,
            view=_notice(app, f"The request was refused: {_refusal_message(reply)}"),
        )
    payload = _payload(reply)
    write_token = payload.pop(WRITE_TOKEN_KEY, None) if isinstance(reply, WriteReply) else None
    envelope = payload.pop("resolved_payload", None)
    # A write reply's period members leave the model vocabulary for `_meta`. A read passes
    # the platform's body to the model whole.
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
        )
    meta = {RESOLVED_PAYLOAD_META_KEY: envelope, **period_meta}
    try:
        lead = _projection(
            envelope,
            payload.get("changed", ()),
            include_projection=include_projection,
            revise=revise,
            views=views,
        )
        if not app:
            image = await _chart_image(
                envelope, include_projection=include_projection, component_id=component_id
            )
            return _write_result(
                payload, write_token=write_token, lead=lead, image=image, meta=meta
            )
        return _write_result(
            payload,
            write_token=write_token,
            lead=lead,
            view=app_shell(envelope, base_url=settings().presentation_public_url),
            meta={**meta, VIEW_STATE_META_KEY: view_state(envelope)},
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
        )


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
    views: ViewSupport,
) -> str | None:
    """The text leading `content`, or `None` for none.

    `auto` returns the one-line delta on a revise whose `changed` fields
    all fall in the component type's `_PRESENTATION_ONLY_FIELDS` entry, and
    the projection on a create, on a describe, on every other revise, and on
    any revise of a type the map does not name. That projection leaves out
    the data table for a client that declared it draws views, and for one
    whose capabilities are unknown, each with its own notice in the table's
    place (`_ROWLESS_NOTICES`). `full` forces the projection with its table
    for any client, and `none` suppresses it.
    """
    if include_projection == "none":
        return None
    if include_projection == "full":
        return text_projection(envelope)
    touched = {entry.get("field") for entry in changed}
    presentation_only = _PRESENTATION_ONLY_FIELDS.get(envelope["component"]["type"])
    if revise and presentation_only is not None and touched <= presentation_only:
        return delta_projection(envelope, changed)
    return text_projection(envelope, rowless_notice=_ROWLESS_NOTICES.get(views))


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
    A create's reply also returns a write_token. A revise needs the token,
    and the component_id alone lets anyone read the component. Use the token
    only in later tool calls and leave it out of replies to the user, since
    anyone who sees it can revise the component. Mention the component_id
    only when the user asks for it. Without the token, create a new
    component; describe_component returns the old one's intent to start from.

    intent's frame_ref is the spec_id and content_version pair a data tool's
    reply returned. A frame_ref whose spec_id starts with ops_ and whose
    content_version starts with ocv_ names an Analysis Toolkit result, and
    is presentable like any other frame_ref.

    A create's reply leads with a Markdown table of the component's data,
    and so does an edit. An edit whose patch changes only title, scale, or
    range leads with one line naming what changed instead. A client that
    draws the component as an interactive view gets that lead without the
    table, and so does a client whose capabilities the server cannot see.
    include_projection overrides this: full always sends the table, none
    leaves it out.
    """
    assembler = get_assembler()
    caller = _transport_caller()
    if component_id is None:
        reply = await _safely(
            assembler.create_component(
                intent=intent, caller=caller, rebuild_lost_frames=rebuild_lost_frames
            )
        )
    elif write_token is None:
        reply = _missing_write_token(component_id)
    else:
        reply = await _safely(
            assembler.revise_component(
                component_id=component_id, patch=intent, write_token=write_token, caller=caller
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
) -> ToolResult:
    """Describe a stored component: its intent and fact_summary, at the current revision or an older one.

    revision is the count the platform increments on every write, starting
    at 1 on create. Omit it to read the current revision.

    component_id is the id a previous write_component reply returned.

    The reply leads with a Markdown table of the component's data. A client
    that draws the component as an interactive view gets that lead without
    the table, and so does a client whose capabilities the server cannot
    see. include_projection overrides this: full always sends the table,
    none leaves it out.
    """
    reply = await _safely(
        get_assembler().get_component(component_id=component_id, revision=revision)
    )
    return await _component_reply(
        reply,
        tool="describe_component",
        views=_view_support(ctx),
        include_projection=include_projection,
    )
