"""The tool surface: three pass-through tools over the assembler.

The server publishes the tools, forwards each call with the
caller's type attached, and returns the reply unchanged, with one exception.
A write_component or describe_component result also carries the platform's
resolved revision in its `_meta` under `RESOLVED_PAYLOAD_META_KEY`, and the
reply's payload under `COMPONENT_REPLY_META_KEY`. Its `content` leads with the
text projection (`projection.text_projection`): one line naming the component, its
pin and what it shows, then a summary of its values, the same for every client; a
revise that changed only presentation fields gets a one-line delta instead. No
success carries `structuredContent` (`tools.SHELL_IN_STRUCTURED_CONTENT`). A client
that declared the MCP Apps extension, or whose capabilities the server cannot see
(`tools.current_view_support`), gets a Prefab shell in `_meta` under
`VIEW_SHELL_META_KEY`, the component's layout and labels without its data, and the
data under `VIEW_STATE_META_KEY`; the renderer page lifts the shell into place and
merges the data into its state, so the view needs no further call. A client that
declared nothing about the extension (`ViewSupport.UNDECLARED`) cannot draw the view,
and a write_component it sends gets a line or bar chart as a PNG `ImageContent` block
after the projection, unless `include_projection` is `none` or the chart's value axis
is logarithmic.
The component id the platform mints lets any call describe the component.
Revising it also needs the write token the create returned, which the create's
result carries in `_meta` under `COMPONENT_REPLY_META_KEY` alone, never in `content`
or a Prefab shell. The server never asks who is calling.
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
data-mcp and analysis-mcp answer with: `structuredContent` is `{code, retry_mode, message, fix}`,
with `retry_after_s` when the refusal names a wait, and `content` is
`common.mcp.refusal.refusal_text` of its message. Every refusal also carries its
envelope in `_meta` (`common.mcp.refusal_result.refusal_result`), where the harness's
combined server reads it. write_component and describe_component send a client
`current_view_support` answers as an MCP Apps host a one-line Prefab notice view in
`_meta` under `VIEW_SHELL_META_KEY` beside it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from common.apis.auth import apis_auth_provider
from common.materialisation.records.record_lookup import aclose_record_lookup, install_record_lookup
from common.materialisation.stores.factory import install_store_if_unset
from common.mcp.bootstrap import install_middleware, serve, start_process
from common.mcp.declaration import declared_schema
from common.mcp.public_shape import PublicShape, is_public_surface
from common.mcp.tool_annotations import READ_ONLY_CATALOGUE
from common.service.auth import BearerTokenVerifier
from common.service.lifecycle import LIFECYCLE
from fastmcp import FastMCP
from fastmcp.apps import UI_MIME_TYPE, AppConfig, ResourceCSP, app_config_to_meta_dict
from fastmcp.resources import ResourceContent, ResourceResult
from fastmcp.tools import Tool
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.assembler.contract import AdmittedRelease, ChartLimits
from presentation_mcp.assembler.holder import held, restore, set_assembler
from presentation_mcp.assembler.tool_schema import (
    REBUILD_LOST_FRAMES,
    describe_component_schema,
    describe_frame_schema,
    write_component_schema,
)
from presentation_mcp.settings import settings
from presentation_mcp.tools import (
    CONTENT_KEYED,
    accepted_arguments,
    chart_worker,
    describe_component,
    describe_frame,
    write_component,
)
from presentation_mcp.views import assets, theme
from presentation_mcp.views.theme import (
    THEME_CSS,
    THEME_HASH,
    renderer_csp,
    renderer_html,
    renderer_uri,
)

logger = logging.getLogger(__name__)


# The `ui://` resource serving the renderer page, which loads Prefab's
# renderer.js and renderer.css from this service's `/prefab-<version>/` route,
# with the script that merges a result's view state into the view. Its URI
# carries a hash of the Prefab version, the CSP, and the page, so a host that
# caches resources by URI fetches a changed page or CSP. The CSP admits only
# the origin `settings().presentation_public_url` names, where the view's
# iframe loads the renderer, the theme stylesheet, and its fonts from.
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
# is closed-world, like `download_data`.
_WRITE_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=False,
)

# The public form of each tool `/mcp`'s `chart` calls, where it differs from this
# server's own (`common.mcp.public_shape`). A public describe_frame or create builds a frame
# the platform does not hold again. The harness keeps `frame_unavailable` and
# replays the frame itself. A public create keys its write token on the body it posts
# (`content_keyed`), so the same chart call returns the same component at revision 1. A
# native create sends an `Idempotency-Key` in its place (`PlatformAssembler.create_component`).
PUBLIC_SHAPES: Mapping[str, PublicShape] = {
    "write_component": PublicShape(
        hidden=frozenset({REBUILD_LOST_FRAMES, CONTENT_KEYED}),
        forced={REBUILD_LOST_FRAMES: True, CONTENT_KEYED: True},
    ),
    "describe_frame": PublicShape(
        hidden=frozenset({REBUILD_LOST_FRAMES}), forced={REBUILD_LOST_FRAMES: True}
    ),
}
# The call a view read through `/mcp` re-reads its component with: `/mcp`'s
# `describe`, since `/mcp` lists none of this server's tools.
PUBLIC_REREAD = theme.PUBLIC_REREAD


# What `/healthz` reports, mutated in place by the lifespan so the route
# closure always reads the current state.
_health: dict[str, Any] = {"status": "starting"}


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
        accepted_arguments[write_tool.name] = _public_arguments(write_tool)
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
        accepted_arguments[frame_tool.name] = _public_arguments(frame_tool)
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
        accepted_arguments[describe_tool.name] = _public_arguments(describe_tool)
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
    (`assembler/tool_schema.py`'s `ValueError`), or a registration failure. On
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
        write_schema = write_component_schema(release=release, native=settings().api_readers.native)
        frame_schema = describe_frame_schema(release=release)
        describe_schema = describe_component_schema(native=settings().api_readers.native)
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

    This lifespan, not `main()`, is what runs in production: the
    harness runs this app's lifespan via `combine_lifespans` and never
    calls `main()`. The harness's combined server at `/mcp/` mounts the same
    `mcp` object, and FastMCP counts a server's lifespan entries per object,
    so the worker starts once for both. The worker starts first so it boots
    while the release is fetched, and startup ends only once its warm-up has:
    Cloud Run throttles an instance's CPU outside requests once startup ends,
    and a warm-up still running then starves until it times out.
    """
    settings()
    worker = chart_worker()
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
    (nothing, in a deployment), and closes the client. It opens the process lifecycle
    (`common.service.lifecycle.LIFECYCLE`) as it starts and closes it before it
    unregisters a tool, puts back the holder or releases anything, so every kept task
    ends while the release it read is still admitted and before a client closes.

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
    install: reading through the holder's own lazy default (`get_store()`)
    is enough for the mint record a bare read writes, and whichever of the other two
    services' lifespans installed a real store also owns closing it. The dfo-apis client
    that resolves a frame the store holds no mint record for
    (`common.materialisation.records.record_lookup.install_record_lookup`) is held with
    a bucket and without one, under its own startup failure, and released on shutdown
    after the platform client closes, even when building or closing that client raises; the services of one process share
    it, and the last to exit closes it.

    That install raises `ContentVersionDeriverUnregistered` in a standalone
    deployment with `frame_store_verify_content_version` set, which has no
    `analysis_mcp` in the process to register a deriver (`settings.py`'s
    own field docstring). It runs before the platform is reached, fails
    startup under `settings().presentation_release_required`, and otherwise
    degrades `/healthz` with no tools.
    """
    config = settings()
    before = held()
    LIFECYCLE.open()
    async with AsyncExitStack() as releases:
        # Closed first, on every path out: the process's gate shuts and its kept work
        # ends before the stack releases the assembler and the record lookup.
        try:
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
                principal, live = config.dfo_caller_principal, config.live_refresh_principal
                install_record_lookup(
                    base_url=config.dfo_apis_url,
                    names_frames=config.frame_store_bucket is not None,
                    caller_principal=None if principal is None else principal.get_secret_value(),
                    live_refresh_principal=None if live is None else live.get_secret_value(),
                )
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
                await LIFECYCLE.close()
                for name in mounted:
                    mcp.local_provider.remove_tool(name)
                restore(before)
        finally:
            # Startup's early exits skip the close above; a second close returns at once.
            await LIFECYCLE.close()


mcp = FastMCP(name="presentation-mcp", lifespan=_lifespan, auth=BearerTokenVerifier())
install_middleware(mcp)


# How long a host may keep the renderer page it read under the current URI, and
# share it between users. After a release, a host that kept the page under the
# previous URI draws with it for up to this long, where `renderer_at_any_version`
# would give it the new page; five minutes is about as long as a rollout already
# serves the old and new revisions side by side.
RENDERER_TTL_MS = 300_000


def _renderer_result(*, cacheable: bool) -> ResourceResult:
    """The current renderer page, as `text/html;profile=mcp-app` with the CSP
    `renderer_csp` declares in the content's `_meta.ui.csp`. The page's script
    and stylesheet, and the payload's stylesheets, load from those origins. Read
    through a public parent (`common.mcp.public_shape.is_public_surface`), the page's
    re-read calls the parent's `describe`.

    `cacheable` marks the read `cacheScope: "public"` for `RENDERER_TTL_MS`. The
    page is the same for every user of one surface."""
    csp = ResourceCSP.model_validate(renderer_csp(settings().presentation_public_url))
    hints: dict[str, Any] = (
        {"ttl_ms": RENDERER_TTL_MS, "cache_scope": "public"} if cacheable else {}
    )
    return ResourceResult(
        [
            ResourceContent(
                renderer_html(settings().presentation_public_url, public=is_public_surface()),
                mime_type=UI_MIME_TYPE,
                meta={"ui": {"csp": csp.model_dump(by_alias=True, exclude_none=True)}},
            )
        ],
        **hints,
    )


# The listing's description of `renderer`, separate from its docstring.
_RENDERER_DESCRIPTION = "The renderer page under its current URI."


def renderer() -> ResourceResult:
    """The renderer page under its current URI, `renderer_page_uri()`, marked
    cacheable, since that URI names this page alone."""
    return _renderer_result(cacheable=True)


_ANY_VERSION_RENDERER = "ui://presentation-mcp/renderer-{version}.html"


def renderer_at_any_version(version: str) -> ResourceResult:
    """The current renderer page under any `renderer-{version}.html` URI.

    A host may keep the URI from when its user added the app and read it after
    the server has moved to a new page, so an old URI answers with the
    current page and CSP, and the view still draws. The read carries no cache
    hint, since the page an old URI returns changes with each new page."""
    del version
    return _renderer_result(cacheable=False)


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
    cache = assets.IMMUTABLE if current else "no-cache"
    return Response(
        THEME_CSS,
        media_type="text/css",
        headers={"Cache-Control": cache, "Access-Control-Allow-Origin": "*"},
    )


def _asset(name: str, body: bytes | None) -> Response:
    """A vendored file `body` named `name`, or 404 when there is none.

    The view's iframe has an opaque origin and loads `renderer.js` as a
    `crossorigin` module script and the fonts in CORS mode, so every file is
    sent with `Access-Control-Allow-Origin: *`.
    """
    if body is None:
        return Response(status_code=404)
    return Response(
        body,
        media_type=assets.content_type(name),
        headers={"Cache-Control": assets.IMMUTABLE, "Access-Control-Allow-Origin": "*"},
    )


@mcp.custom_route("/prefab-{version}/{name}", methods=["GET"])
async def prefab_asset(request: Request) -> Response:
    """A file of Prefab's renderer the renderer page loads (`views.assets`), at
    the vendored prefab-ui version only. Open without the bearer, like the theme."""
    name = request.path_params["name"]
    return _asset(name, assets.prefab_file(request.path_params["version"], name))


@mcp.custom_route("/fonts/{name}", methods=["GET"])
async def font_asset(request: Request) -> Response:
    """A font file the theme's `@font-face` rules name (`views.assets`). Open
    without the bearer, like the theme."""
    name = request.path_params["name"]
    return _asset(name, assets.font_file(name))


def asset_routes() -> list[Route]:
    """The routes a view's iframe loads files from: the theme stylesheet,
    Prefab's renderer files, and the fonts. The harness mounts these alone at
    the path `PRESENTATION_PUBLIC_URL` names."""
    return [
        Route("/theme-{version}.css", theme_css, methods=["GET"]),
        Route("/prefab-{version}/{name}", prefab_asset, methods=["GET"]),
        Route("/fonts/{name}", font_asset, methods=["GET"]),
    ]


def main() -> None:
    """Console-script entry point: run presentation-mcp over streamable HTTP."""
    start_process(service_name="presentation-mcp")
    serve(
        mcp,
        settings=settings(),
        logger=logger,
        start_message="Starting presentation-mcp on port %d",
    )


if __name__ == "__main__":
    main()
