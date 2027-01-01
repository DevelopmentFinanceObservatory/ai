"""The tool surface: three pass-through tools over the assembler, and the startup that admits the
platform's release before it mounts them.

A write_component or describe_component success has no `structuredContent`, since some clients send
it to the model in place of the text.
The model reads the text projection. The view's shell, its data and the platform's revision go in
`_meta`. A client that declared nothing about the MCP Apps extension gets a chart as an image.

An unexpected exception leaves as an `internal_error` refusal.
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


# The `ui://` resource serving the renderer page. Its URI has a hash of the Prefab version, the CSP
# and the page, so that a host that caches by URI fetches a changed one. The CSP admits only the
# origin of `presentation_public_url`.
def renderer_page_uri() -> str:
    return renderer_uri(settings().presentation_public_url)


def app_meta() -> dict[str, Any]:
    return {"ui": app_config_to_meta_dict(AppConfig(resource_uri=renderer_page_uri()))}


# Additive, since earlier revisions stay readable. Not idempotent, since a second call can store a
# second draft. Closed-world, since it writes only to DFO's store.
_WRITE_ANNOTATIONS = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=False,
)

# The public form of each tool `/mcp`'s `chart` calls. A public call builds a lost frame again,
# while the harness replays it itself. A public create needs a whole frame pair, so that the same
# call returns the same component.
PUBLIC_SHAPES: Mapping[str, PublicShape] = {
    "write_component": PublicShape(
        hidden=frozenset({REBUILD_LOST_FRAMES, CONTENT_KEYED}),
        forced={REBUILD_LOST_FRAMES: True, CONTENT_KEYED: True},
    ),
    "describe_frame": PublicShape(
        hidden=frozenset({REBUILD_LOST_FRAMES}), forced={REBUILD_LOST_FRAMES: True}
    ),
}
# `/mcp`'s `describe`, since `/mcp` lists none of this server's tools.
PUBLIC_REREAD = theme.PUBLIC_REREAD


# Mutated in place by the lifespan, so that the `/healthz` route always reads the current state.
_health: dict[str, Any] = {"status": "starting"}


def _public_arguments(tool: Tool) -> tuple[str, ...]:
    shape = PUBLIC_SHAPES.get(tool.name, PublicShape())
    return tuple(name for name in tool.parameters["properties"] if name not in shape.hidden)


def _register_tools(
    *,
    write_schema: dict[str, Any],
    frame_schema: dict[str, Any],
    describe_schema: dict[str, Any],
) -> tuple[str, ...]:
    """Publish the three tools, and return their names.

    FastMCP parses arguments against the function signatures, which are permissive on purpose. Only
    what is advertised changes. On a failure every tool already added is unregistered, so that `mcp`
    never has only some of them.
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
    """The platform answered, and its release cannot be mounted. Retrying does not help."""


def _set_health(status: str, reason: str | None = None) -> None:
    _health.clear()
    _health.update(status=status)
    if reason is not None:
        _health.update(reason=reason)


async def _mount(assembler: PlatformAssembler) -> tuple[str, ...]:
    """Admit the platform's release, register the tools and set `assembler`. Returns the tools'
    names.

    Raises what `release()` raises when the platform cannot be reached, and
    `_ReleaseNotAdmittedError` when its release cannot be mounted. No tool then stays registered.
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
    """Retry `_mount` until the platform answers or the deadline passes, then raise `RuntimeError`.
    A release that fails admission raises at once, since asking again returns the same document.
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
    """Start the chart worker, register the renderer page, then wire the platform.

    This lifespan, not `main()`, runs in production. The harness's combined server mounts the same
    `mcp`, and FastMCP counts lifespan entries per object, so the worker starts once. A second start
    fails before it registers anything.

    Startup waits for the worker's warm-up: Cloud Run throttles an instance's CPU outside requests
    once startup ends, and the warm-up would starve.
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
    """Admit the platform's release and mount the tools before the server answers a request, so that
    no `tools/list` comes from a half-started server.

    Any failure fails startup. With `presentation_release_required` unset, for local development and
    tests, the server comes up with no tools instead and `/healthz` reports `degraded`.

    The process lifecycle closes first, so that every kept task ends while the release it read is
    admitted and before a client closes. This service never closes a frame store it did not install.
    """
    config = settings()
    before = held()
    LIFECYCLE.open()
    async with AsyncExitStack() as releases:
        # Closed first, on every path out, so that kept work ends before the assembler and the
        # record lookup are released.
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
            # Released last, even when building or closing the assembler raises.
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
            # Startup's early exits skip the close above. A second close returns at once.
            await LIFECYCLE.close()


mcp = FastMCP(name="presentation-mcp", lifespan=_lifespan, auth=BearerTokenVerifier())
install_middleware(mcp)


# How long a host may keep the renderer page, and share it between users. After a release it may
# draw with the earlier page for this long, about as long as a rollout serves both revisions.
RENDERER_TTL_MS = 300_000


def _renderer_result(*, cacheable: bool) -> ResourceResult:
    """The current renderer page with its CSP. `cacheable` is safe to share, since the page is the
    same for every user of one surface.
    """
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


_RENDERER_DESCRIPTION = "The renderer page under its current URI."


def renderer() -> ResourceResult:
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
    """Registered at startup, since the URI and the CSP come from
    `settings().presentation_public_url`.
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
    mcp.local_provider.remove_resource(uri)
    mcp.local_provider.remove_template(_ANY_VERSION_RENDERER)


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(_request: Request) -> JSONResponse:
    return JSONResponse(_health)


@mcp.custom_route("/theme-{version}.css", methods=["GET"])
async def theme_css(request: Request) -> Response:
    """The theme stylesheet. It is outside the MCP bearer gate, since the view's iframe cannot send
    the token. A view saved under an older theme has another hash, and gets the current CSS,
    revalidated every time.
    """
    current = request.path_params["version"] == THEME_HASH
    cache = assets.IMMUTABLE if current else "no-cache"
    return Response(
        THEME_CSS,
        media_type="text/css",
        headers={"Cache-Control": cache, "Access-Control-Allow-Origin": "*"},
    )


def _asset(name: str, body: bytes | None) -> Response:
    """The view's iframe has an opaque origin and loads the script and fonts in CORS mode, so every
    file is sent with `Access-Control-Allow-Origin: *`.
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
    name = request.path_params["name"]
    return _asset(name, assets.prefab_file(request.path_params["version"], name))


@mcp.custom_route("/fonts/{name}", methods=["GET"])
async def font_asset(request: Request) -> Response:
    name = request.path_params["name"]
    return _asset(name, assets.font_file(name))


def asset_routes() -> list[Route]:
    return [
        Route("/theme-{version}.css", theme_css, methods=["GET"]),
        Route("/prefab-{version}/{name}", prefab_asset, methods=["GET"]),
        Route("/fonts/{name}", font_asset, methods=["GET"]),
    ]


def main() -> None:
    start_process(service_name="presentation-mcp")
    serve(
        mcp,
        settings=settings(),
        logger=logger,
        start_message="Starting presentation-mcp on port %d",
    )


if __name__ == "__main__":
    main()
