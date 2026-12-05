"""The tool surface: three pass-through tools over the assembler.

The server publishes the tools, forwards each call with the
caller's type attached, and returns the reply unchanged, with one exception.
A write_component or describe_component result also carries the platform's
resolved revision in its `_meta` under `RESOLVED_PAYLOAD_META_KEY`. Its
`content` leads with the text projection, or a one-line delta for a revise
that changed only presentation fields. A client that declared the MCP Apps
extension, or whose capabilities the server cannot see (`_view_support`),
gets the projection without its data table, and a Prefab shell as
`structuredContent` in place of the model vocabulary: the component's layout
and labels without its data. The data rides in `_meta` under
`VIEW_STATE_META_KEY`, which the renderer page merges into the shell's state,
so the view needs no further call. A client that declared nothing about
the extension (`ViewSupport.UNDECLARED`) cannot draw the view, and gets a
line or bar chart as a PNG `ImageContent` block (`_chart_image`) after the
payload and before the write token, unless `include_projection` is `none`
or the chart's value axis is logarithmic.
The component id the platform mints lets any call describe the component.
Revising it also needs the write token the create returned. A create's
result carries the token on the last line of its `content`, and at the top
level of `structuredContent` when that is the model vocabulary, and never in
`_meta` or a Prefab shell. The server never asks who is calling.
The assembler validates intents and answers with typed refusals.
The server owns two behaviours of its own: the safety net, which turns an
unexpected exception into an `internal_error` refusal instead of a raw
error, logged under the trace id, and the startup wiring, which
fetches the platform's release, admits it, and mounts the tools before the
server answers a request. A platform that cannot be reached is retried
until a deadline, and startup fails past it, or at once when the release
answers and cannot be admitted. Local development can opt out and come up
tool-less instead.

Refusals leave as MCP error results (`isError: true`) in the envelope
data-mcp and analysis-mcp answer with: `structuredContent` is `{code,
retry_mode, message, fix}`, with `retry_after_s` when the refusal names a
wait, and `content` is `common.mcp.refusal.refusal_text` of it. write_component
and describe_component send a client `_view_support` answers as an MCP Apps
host a one-line Prefab notice view in `structuredContent` instead. Every
refusal also carries its code in `_meta` (`common.mcp.refusal.refusal_meta`),
where the harness's combined server reads it.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict
from enum import StrEnum
from typing import Any, Literal

from common.apis.auth import apis_auth_provider
from common.materialisation.records.record_lookup import aclose_record_lookup, install_record_lookup
from common.materialisation.stores.factory import install_store_if_unset
from common.mcp.declaration import declared_schema
from common.mcp.public_shape import PublicShape, is_public_surface
from common.mcp.refusal import (
    detail_sentence,
    internal_error_message,
    log_unexpected_error,
)
from common.mcp.refusal_result import refusal_result
from common.mcp.tool_annotations import READ_ONLY_CATALOGUE
from common.service.auth import BearerTokenVerifier, apply_gate
from common.service.logging import configure_logging
from common.telemetry.mcp_middleware import (
    WRITE_TOKEN_KEY,
    LangfuseSessionMiddleware,
    LangfuseToolIoMiddleware,
    from_harness,
)
from common.telemetry.tracing import init_telemetry
from fastmcp import Context, FastMCP
from fastmcp.apps import (
    UI_EXTENSION_ID,
    UI_MIME_TYPE,
    AppConfig,
    ResourceCSP,
    app_config_to_meta_dict,
)
from fastmcp.resources import ResourceContent, ResourceResult
from fastmcp.tools import Tool, ToolResult
from fastmcp.utilities.types import Image
from mcp.types import ClientCapabilities, ImageContent, TextContent, ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from presentation_mcp.charts.chart_worker import ChartWorker
from presentation_mcp.platform.client import PlatformAssembler
from presentation_mcp.platform.contract import (
    PERIOD_KEYS,
    PERIOD_META_KEY,
    RESOLVED_PAYLOAD_META_KEY,
    VIEW_STATE_META_KEY,
    AdmittedRelease,
    Caller,
    ChartLimits,
    Refusal,
    RetryMode,
    WriteReply,
    period_members,
)
from presentation_mcp.platform.holder import get_assembler, held, restore, set_assembler
from presentation_mcp.platform.tool_schema import (
    REBUILD_LOST_FRAMES,
    describe_component_schema,
    describe_frame_schema,
    write_component_schema,
)
from presentation_mcp.projection.projection import (
    ROWLESS_NOTICE,
    UNKNOWN_HOST_ROWLESS_NOTICE,
    delta_projection,
    text_projection,
)
from presentation_mcp.settings import settings
from presentation_mcp.views import theme
from presentation_mcp.views.app_view import app_shell, notice_view, plots_as_chart, view_state
from presentation_mcp.views.theme import (
    THEME_CSS,
    THEME_HASH,
    renderer_csp,
    renderer_html,
    renderer_uri,
)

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


# The `ui://` resource serving Prefab's CDN renderer page, a stub that loads
# renderer.js and renderer.css from jsDelivr at the installed prefab-ui version,
# with the script that merges a result's view state into the view. Its URI
# carries a hash of the Prefab version, the CSP, and the page, so a host that
# caches resources by URI fetches a changed page or CSP. The CSP admits
# jsDelivr, the font hosts, and the origin `settings().presentation_public_url`
# names, where the view's iframe loads the theme stylesheet from.
# write_component and describe_component open it, declaring it in their listing's
# `_meta` (`app_meta`), and so does the harness's `/mcp` `chart`, which writes
# through write_component.
def renderer_page_uri() -> str:
    """The renderer page's current `ui://` URI, from `settings().presentation_public_url`."""
    return renderer_uri(settings().presentation_public_url)


def app_meta() -> dict[str, Any]:
    """The `_meta` a tool that opens the renderer page declares in its listing."""
    return {"ui": app_config_to_meta_dict(AppConfig(resource_uri=renderer_page_uri()))}


# `write_component` creates a component or appends a revision to one, and
# earlier revisions stay readable, so the write is additive. A second call
# with the same arguments can store a second draft, so the write is not
# idempotent. The write goes only to DFO's own component store, so the tool
# is closed-world, like `export_data`.
_WRITE_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=False,
)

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

# The public form of each tool `/mcp`'s `chart` calls, where it differs from this
# server's own (`common.mcp.public_shape`). A public describe_frame or create builds a frame
# the platform no longer holds again. The harness keeps `frame_unavailable` and
# replays the frame itself.
_PUBLIC_FRAME_TOOL = PublicShape(
    hidden=frozenset({REBUILD_LOST_FRAMES}), forced={REBUILD_LOST_FRAMES: True}
)
PUBLIC_SHAPES: Mapping[str, PublicShape] = dict.fromkeys(
    ("write_component", "describe_frame"), _PUBLIC_FRAME_TOOL
)
# The call a view read through `/mcp` re-reads its component with: `/mcp`'s
# `describe`, since `/mcp` lists none of this server's tools.
PUBLIC_REREAD = theme.PUBLIC_REREAD


@functools.cache
def _chart_worker() -> ChartWorker:
    """Draws the chart images, in a worker process the lifespan starts and stops."""
    return ChartWorker(
        timeout_s=settings().chart_render_timeout_s, warm=settings().chart_worker_warm
    )


# What `/healthz` reports, mutated in place by the lifespan so the route
# closure always reads the current state.
_health: dict[str, Any] = {"status": "starting"}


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
_accepted_arguments: dict[str, tuple[str, ...]] = {}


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
        code=refusal.error,
        retry_mode=refusal.retry,
        message=message,
        fix=fix,
        retry_after_s=refusal.retry_after_s,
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
    accepted = _accepted_arguments.get(tool, ())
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
    # the platform's body to the model whole, as it did before writes stated them.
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
    as one. Only an envelope that `plots_as_chart` goes to `_chart_worker`,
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
        png = await _chart_worker().render(envelope, component_id=component_id)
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


def _public_arguments(tool: Tool) -> tuple[str, ...]:
    """The arguments `tool`'s public listing declares, which a
    `request_invalid` refusal's `fix.accepted` lists."""
    shape = PUBLIC_SHAPES.get(tool.name, PublicShape())
    return tuple(name for name in tool.parameters["properties"] if name not in shape.hidden)


def _register_tools(
    *,
    write_schema: dict[str, Any],
    frame_schema: dict[str, Any],
    describe_schema: dict[str, Any],
) -> tuple[str, ...]:
    """Publish the three tools from already-assembled schemas.

    FastMCP keeps parsing incoming arguments against the function signatures,
    which stay permissive on purpose. Only what is advertised changes. Each
    advertised schema is `common.mcp.declaration.declared_schema` of the
    assembled one, against the tool's own description.

    write_component and describe_component are Prefab app tools. Their
    listing carries `_meta.ui.resourceUri`, `renderer_page_uri()`.

    Schema assembly happens in the caller, before any tool is added here.
    What this function can still fail partway through is registration
    itself. On any such failure it unregisters whatever of the three it had
    already added before re-raising, so a partial failure never leaves `mcp`
    with, say, `write_component` mounted but not the others.

    Returns:
        The registered tools' names, so the lifespan can unregister exactly
        these on shutdown.
    """
    registered: list[str] = []
    try:
        write_tool = Tool.from_function(
            write_component,
            title="Create or revise a chart, table or card",
            annotations=_WRITE_ANNOTATIONS,
            meta=app_meta(),
        )
        write_tool.parameters = declared_schema(
            write_schema, description=write_tool.description or ""
        )
        mcp.add_tool(write_tool)
        _accepted_arguments[write_tool.name] = _public_arguments(write_tool)
        registered.append(write_tool.name)

        frame_tool = Tool.from_function(
            describe_frame,
            title="Describe a result",
            annotations=READ_ONLY_CATALOGUE,
        )
        frame_tool.parameters = declared_schema(
            frame_schema, description=frame_tool.description or ""
        )
        mcp.add_tool(frame_tool)
        _accepted_arguments[frame_tool.name] = _public_arguments(frame_tool)
        registered.append(frame_tool.name)

        describe_tool = Tool.from_function(
            describe_component,
            title="Describe a saved component",
            annotations=READ_ONLY_CATALOGUE,
            meta=app_meta(),
        )
        describe_tool.parameters = declared_schema(
            describe_schema, description=describe_tool.description or ""
        )
        mcp.add_tool(describe_tool)
        _accepted_arguments[describe_tool.name] = _public_arguments(describe_tool)
        registered.append(describe_tool.name)
    except Exception:
        for name in registered:
            mcp.local_provider.remove_tool(name)
        raise
    return tuple(registered)


class _ReleaseNotAdmittedError(Exception):
    """The platform answered, and its release cannot be mounted. Retrying
    does not help, unlike a failure to reach the platform."""


def _set_health(status: str, reason: str | None = None) -> None:
    _health.clear()
    _health.update(status=status)
    if reason is not None:
        _health.update(reason=reason)


async def _mount(assembler: PlatformAssembler) -> tuple[str, ...]:
    """Fetch the platform's release, admit it, register the tools, and wire
    `assembler` for them.

    Raises whatever `release()` raises when the platform cannot be reached,
    and `_ReleaseNotAdmittedError` when it answers with a release this
    deployment cannot mount: a `schema_version` that is malformed or outruns
    `settings().max_schema_version`, a `catalog_version` that is not a string,
    a `limits` table missing one of the four chart limits or stating one as
    other than a positive int (`ChartLimits.from_mapping`), member schemas whose `$defs` diverge
    (`tool_schema.py`'s `ValueError`), or a registration failure. On
    `_ReleaseNotAdmittedError` no tool stays registered and the holder keeps
    what it held before startup (nothing, in a deployment).

    Returns:
        The registered tools' names, for the lifespan to unregister on
        shutdown.
    """
    release = await assembler.release()
    try:
        schema_version = release["schema_version"]
        version_too_new = schema_version > settings().max_schema_version
    except (KeyError, TypeError) as exc:
        msg = f"platform release document carries a malformed schema_version: {exc}"
        raise _ReleaseNotAdmittedError(msg) from exc
    if version_too_new:
        msg = (
            f"platform schema_version {schema_version} exceeds this deployment's "
            f"max_schema_version {settings().max_schema_version}"
        )
        raise _ReleaseNotAdmittedError(msg)
    admitted = _admitted_release(release)
    try:
        write_schema = write_component_schema(release=release)
        frame_schema = describe_frame_schema(release=release)
        describe_schema = describe_component_schema()
        tool_names = _register_tools(
            write_schema=write_schema, frame_schema=frame_schema, describe_schema=describe_schema
        )
    except Exception as exc:
        msg = f"could not mount the platform's tools: {exc}"
        raise _ReleaseNotAdmittedError(msg) from exc
    set_assembler(assembler, admitted)
    return tool_names


def _admitted_release(release: Mapping[str, Any]) -> AdmittedRelease:
    """The `catalog_version` and chart limits `release` states. Raises
    `_ReleaseNotAdmittedError` when its `catalog_version` is not a string, its
    `limits` is missing or not an object, or `ChartLimits.from_mapping` refuses it."""
    catalog_version = release.get("catalog_version")
    if not isinstance(catalog_version, str):
        msg = (
            f"platform release document carries no catalog_version string, got {catalog_version!r}"
        )
        raise _ReleaseNotAdmittedError(msg)
    limits = release.get("limits")
    if not isinstance(limits, Mapping):
        msg = f"platform release document carries no limits object, got {limits!r}"
        raise _ReleaseNotAdmittedError(msg)
    try:
        chart_limits = ChartLimits.from_mapping(limits)
    except ValueError as exc:
        msg = f"platform release document carries malformed limits: {exc}"
        raise _ReleaseNotAdmittedError(msg) from exc
    return AdmittedRelease(catalog_version=catalog_version, limits=chart_limits)


async def _mount_within_deadline(
    assembler: PlatformAssembler,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[str, ...]:
    """Retry `_mount` until the platform answers or
    `settings().release_startup_deadline_s` passes.

    Waits `settings().release_retry_base_s` after the first failed fetch and
    doubles the wait after each later one, up to `settings().release_retry_max_s`.
    No fetch starts after the deadline, and one still in flight at the
    deadline is cancelled. A release that answers and fails admission raises
    `_ReleaseNotAdmittedError` at once, since asking again returns the same
    document. `sleep` is replaced in tests.

    Returns:
        The registered tools' names, as `_mount` returns them.

    Raises:
        RuntimeError: No fetch reached the platform before the deadline,
            chained from the last fetch's error.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + settings().release_startup_deadline_s
    delay = settings().release_retry_base_s
    attempt = 0
    while True:
        attempt += 1
        try:
            async with asyncio.timeout_at(deadline):
                return await _mount(assembler)
        except _ReleaseNotAdmittedError:
            raise
        except Exception as exc:
            if loop.time() + delay >= deadline:
                msg = (
                    f"could not reach the platform within {settings().release_startup_deadline_s:g}s "
                    f"(fetches: {attempt}; last error: {exc!r})"
                )
                raise RuntimeError(msg) from exc
            logger.warning(
                "could not fetch the platform's release (attempt %d); retrying in %.1fs: %r",
                attempt,
                delay,
                exc,
            )
        await sleep(delay)
        delay = min(delay * 2, settings().release_retry_max_s)


@asynccontextmanager
async def _lifespan(_server: FastMCP) -> AsyncGenerator[None]:
    """Reads the settings, starts the chart worker, registers the renderer page
    (`_add_renderer`), then wires the platform (`_platform_lifespan`). Shutdown
    removes the renderer page and stops the worker last.

    The worker refuses a second start, so an entry that overlaps a running one fails
    before it registers anything, and leaves the running entry's page in place.

    Settings that fail validation, such as an unset `PRESENTATION_PUBLIC_URL`, fail
    startup here, before anything else starts: importing this module reads none.

    This lifespan, not `main()`, is what actually runs in production: the
    harness runs this app's lifespan via `combine_lifespans` and never
    calls `main()`. The harness's combined server at `/mcp/` mounts the same
    `mcp` object, and FastMCP counts a server's lifespan entries per object,
    so the worker starts once for both. The worker starts first so it boots
    while the release is fetched, and startup ends only once its warm-up has:
    Cloud Run throttles an instance's CPU outside requests once startup ends,
    and a warm-up still running then starves until it times out.
    """
    settings()
    worker = _chart_worker()
    worker.start()
    try:
        page_uri = _add_renderer()
        try:
            async with _platform_lifespan():
                await worker.warmed()
                yield
        finally:
            _remove_renderer(page_uri)
    finally:
        await worker.stop()


@asynccontextmanager
async def _platform_lifespan() -> AsyncGenerator[None]:
    """Wires the platform assembler, admits its release, and mounts the tools.

    Startup finishes, and the server answers its first request, only once
    the three tools are mounted or the attempt to mount them has failed for
    good, so no `tools/list` ever answers from a half-started server.

    With `settings().presentation_release_required` set, the default, the
    release fetch is retried until `settings().release_startup_deadline_s`
    (`_mount_within_deadline`), and any failure to reach the platform, admit
    its release, or mount its tools fails startup and exits the process.
    Unset, which only local development and tests do, the release is
    fetched once, and any failure brings the server up tool-less with
    `/healthz` reporting `degraded` until its next restart. Shutdown
    unregisters whatever mounted, puts back what the holder held before startup
    (nothing, in a deployment), and closes the client.

    `settings().frame_store_bucket` set installs the shared frame
    materialisation store here too, mirroring `data_mcp.server`'s own
    guarded `install_store_if_unset` call: in this service's own deployment
    (run in the harness's process alongside data-mcp and analysis-mcp,
    `harness.server.create_app`), one of those two services' lifespans has
    already installed it before this one runs (`combine_lifespans` enters
    every service's lifespan in order), so this call is normally a
    no-op; it only does real work for a hypothetical standalone deployment
    of this service against a durable bucket. This service never installs
    the in-memory fallback itself and never closes what it did not
    install -- reading through the holder's own lazy default (`get_store()`)
    is enough for the mint record a bare read writes, and whichever of the other two
    services' lifespans installed a real store also owns closing it. The dfo-apis client
    that resolves a frame the store holds no mint record for
    (`common.materialisation.records.record_lookup.install_record_lookup`) is held with the same bucket, under
    its own startup failure, and released on shutdown after the platform client closes,
    even when building or closing that client raises; the services of one process share
    it, and the last to exit closes it.

    That install can raise `ContentVersionDeriverUnregistered` -- a
    standalone deployment with `frame_store_verify_content_version` set has
    no `analysis_mcp` in the process to register a deriver (`settings.py`'s
    own field docstring). It runs before the platform is reached, fails
    startup under `settings().presentation_release_required`, and otherwise
    degrades `/healthz` with no tools.
    """
    config = settings()
    before = held()
    async with AsyncExitStack() as releases:
        if config.frame_store_bucket is not None:
            try:
                install_store_if_unset(
                    bucket_name=config.frame_store_bucket,
                    verify_content_version_on_read=config.frame_store_verify_content_version,
                )
            except Exception as exc:
                logger.exception(
                    "could not install the shared frame materialisation store at startup"
                )
                if config.presentation_release_required:
                    raise
                _set_health("degraded", f"could not install the frame store: {exc}")
                yield
                return
            try:
                install_record_lookup(base_url=config.dfo_apis_url)
            except Exception as exc:
                logger.exception("could not install the dfo-apis record lookup at startup")
                if config.presentation_release_required:
                    raise
                _set_health("degraded", f"could not install the record lookup: {exc}")
                yield
                return
            # Released last, after the assembler, even when building or closing it raises.
            releases.push_async_callback(aclose_record_lookup)

        running = PlatformAssembler(
            settings=config, auth=apis_auth_provider(base_url=config.dfo_apis_url)
        )
        releases.push_async_callback(running.aclose)
        mounted: tuple[str, ...] = ()
        try:
            try:
                if config.presentation_release_required:
                    mounted = await _mount_within_deadline(running)
                else:
                    mounted = await _mount(running)
            except _ReleaseNotAdmittedError as exc:
                logger.exception("the platform's release could not be mounted at startup")
                if config.presentation_release_required:
                    raise RuntimeError(str(exc)) from exc
                _set_health("degraded", str(exc))
            except Exception as exc:
                logger.exception("could not fetch the platform's release at startup")
                if config.presentation_release_required:
                    raise
                _set_health("degraded", f"could not reach the platform: {exc}")
            else:
                _set_health("ok")
            yield
        finally:
            for name in mounted:
                mcp.local_provider.remove_tool(name)
            restore(before)


mcp = FastMCP(name="presentation-mcp", lifespan=_lifespan, auth=BearerTokenVerifier())
mcp.add_middleware(LangfuseSessionMiddleware())
mcp.add_middleware(LangfuseToolIoMiddleware())


def _renderer_result() -> ResourceResult:
    """The current renderer page, as `text/html;profile=mcp-app` with the CSP
    `renderer_csp` declares in the content's `_meta.ui.csp`. The page's script
    and stylesheet, and the payload's stylesheets, load from those origins. Read
    through a public parent (`common.mcp.public_shape.is_public_surface`), the page's
    re-read calls the parent's `describe`."""
    csp = ResourceCSP.model_validate(renderer_csp(settings().presentation_public_url))
    return ResourceResult(
        [
            ResourceContent(
                renderer_html(settings().presentation_public_url, public=is_public_surface()),
                mime_type=UI_MIME_TYPE,
                meta={"ui": {"csp": csp.model_dump(by_alias=True, exclude_none=True)}},
            )
        ]
    )


# The listing's description of `renderer`, kept apart from its docstring.
_RENDERER_DESCRIPTION = "The renderer page under its current URI."


def renderer() -> ResourceResult:
    """The renderer page under its current URI, `renderer_page_uri()`."""
    return _renderer_result()


_ANY_VERSION_RENDERER = "ui://presentation-mcp/renderer-{version}.html"


def renderer_at_any_version(version: str) -> ResourceResult:
    """The current renderer page under any `renderer-{version}.html` URI.

    A host may keep the URI from when its user added the app and read it after
    the server has moved to a new page, so an old URI answers with the
    current page and CSP, and the view still draws."""
    del version
    return _renderer_result()


def _add_renderer() -> str:
    """Register the renderer page under its current URI and under any version.

    Registered at startup, since the URI and the CSP the listing declares both
    derive from `settings().presentation_public_url`.

    Returns:
        The current URI, for `_remove_renderer`.
    """
    uri = renderer_page_uri()
    app = AppConfig(
        csp=ResourceCSP.model_validate(renderer_csp(settings().presentation_public_url))
    )
    mcp.resource(
        uri,
        name="Prefab renderer",
        description=_RENDERER_DESCRIPTION,
        mime_type=UI_MIME_TYPE,
        app=app,
    )(renderer)
    mcp.resource(
        _ANY_VERSION_RENDERER,
        name="Prefab renderer at any version",
        mime_type=UI_MIME_TYPE,
        app=app,
    )(renderer_at_any_version)
    return uri


def _remove_renderer(uri: str) -> None:
    """Unregister what `_add_renderer` registered under `uri`."""
    mcp.local_provider.remove_resource(uri)
    mcp.local_provider.remove_template(_ANY_VERSION_RENDERER)


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(_request: Request) -> JSONResponse:
    return JSONResponse(_health)


@mcp.custom_route("/theme-{version}.css", methods=["GET"])
async def theme_css(request: Request) -> Response:
    """The theme stylesheet the views' payloads name (`theme.theme_url`).

    A custom route sits outside the MCP bearer gate, as `/healthz` does, which
    the view's iframe needs since it cannot send the token. The current hash
    is immutable for a year. Any other hash is a view saved under an older
    theme, and still gets the current CSS, but is revalidated every time.
    """
    current = request.path_params["version"] == THEME_HASH
    cache = "public, max-age=31536000, immutable" if current else "no-cache"
    return Response(
        THEME_CSS,
        media_type="text/css",
        headers={"Cache-Control": cache, "Access-Control-Allow-Origin": "*"},
    )


def main() -> None:
    """Console-script entry point: run presentation-mcp over streamable HTTP."""
    configure_logging()
    init_telemetry(service_name="presentation-mcp")
    apply_gate(mcp, token=settings().mcp_api_token, disabled=settings().mcp_auth_disabled)
    logger.info("Starting presentation-mcp on port %d", settings().port)
    mcp.run(transport="streamable-http", host="0.0.0.0", port=settings().port)


if __name__ == "__main__":
    main()
