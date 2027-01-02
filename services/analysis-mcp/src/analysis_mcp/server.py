"""The FastMCP server of analysis-mcp: the nine verbs and `calculate`.

Every anticipated failure gets a typed refusal. An exception the typed handling missed becomes an
`internal_error` refusal, caught inside the tool boundary, so that an unknown tool name or an
argument fastmcp refuses still reports itself as a protocol error.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import mcp.types as mt
from common.materialisation.records.record_lookup import aclose_record_lookup, install_record_lookup
from common.materialisation.store import MaterialisationStore
from common.materialisation.stores.factory import build_store
from common.materialisation.stores.holder import aclose_store, set_store, store_is_set
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.bootstrap import add_healthz, install_middleware, serve, start_process
from common.mcp.declaration import declared_tool
from common.mcp.public_shape import PublicShape
from common.mcp.refusal import log_unexpected_error
from common.mcp.tool_annotations import READ_ONLY_CATALOGUE
from common.moves.jev import aclose_jev_client
from common.service.auth import BearerTokenVerifier
from common.service.lifecycle import LIFECYCLE
from fastmcp import FastMCP
from fastmcp.exceptions import NotFoundError, ToolError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import Tool, ToolResult

# Registers the frame store's content_version deriver, which `_build_store` needs when
# `frame_store_verify_content_version` is set.
import analysis_mcp.frames.resolution  # noqa: F401
from analysis_mcp.derive.sources import derived_apis_holder
from analysis_mcp.errors.refusal import ToolRefusal, to_tool_result
from analysis_mcp.frames.seed import seed_fixture_store
from analysis_mcp.runner.derived import runner_holder
from analysis_mcp.runner.verbs import (
    FOLLOWS_TREE,
    REBUILD_LOST_FRAMES,
    aggregate,
    calculate,
    compare,
    filter_verb,
    growth,
    join,
    quotient_of,
    rank,
    share_of,
    sum_of,
)
from analysis_mcp.settings import Settings, settings
from analysis_mcp.summary.result import IMPLEMENTATION_VERSIONS, VERB_OUTPUT_SCHEMA
from analysis_mcp.tools.calculate import CALCULATE_VERSION

logger = logging.getLogger(__name__)


def _with_internal_error_backstop(
    fn: Callable[..., Awaitable[ToolResult]], wire_name: str
) -> Callable[..., Awaitable[ToolResult]]:
    """The broad `except` catches what the typed handling could not enumerate. The refusal has none
    of the exception's text.

    `functools.wraps` is required: fastmcp builds the tool's schema from the signature that
    `inspect.signature` follows through `__wrapped__`.
    """

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> ToolResult:
        try:
            return await fn(*args, **kwargs)
        except Exception:
            log_unexpected_error(logger, f"analysis-mcp tool {wire_name}")
            return to_tool_result(ToolRefusal.internal_error(tool=wire_name))

    return wrapper


async def _build_store(settings: Settings) -> MaterialisationStore:
    """Fixtures go only into the in-memory store, so a durable bucket never receives them."""
    store = build_store(
        bucket_name=settings.frame_store_bucket,
        verify_content_version_on_read=settings.frame_store_verify_content_version,
    )
    if settings.seed_fixture_frames and isinstance(store, InMemoryMaterialisationStore):
        seeded = await seed_fixture_store(store)
        logger.info("Seeded fixture pairs: %s", seeded)
    return store


@asynccontextmanager
async def _lifespan(_server: FastMCP) -> AsyncGenerator[None]:
    """Build the store on startup, unless one is installed, and close it on shutdown either way.

    In production the harness runs every service's lifespan in one process, and data-mcp's may
    already have installed a durable store over the same bucket, which this must not replace. The
    record lookup client is installed with a durable store and without one.
    """
    LIFECYCLE.open()
    config = settings()
    if not store_is_set():
        set_store(await _build_store(config))
    principal, live = config.dfo_caller_principal, config.live_refresh_principal
    install_record_lookup(
        base_url=config.dfo_apis_url,
        names_frames=config.frame_store_bucket is not None,
        caller_principal=None if principal is None else principal.get_secret_value(),
        live_refresh_principal=None if live is None else live.get_secret_value(),
    )
    # Callbacks run last-in first, so each close runs even when an earlier one raises.
    async with AsyncExitStack() as closers:
        closers.push_async_callback(aclose_record_lookup)
        closers.push_async_callback(aclose_store)
        closers.push_async_callback(aclose_jev_client)
        closers.push_async_callback(runner_holder.aclose)
        closers.push_async_callback(derived_apis_holder.aclose)
        # Pushed last, so it runs first: kept work ends before any store or client closes.
        closers.push_async_callback(LIFECYCLE.close)
        yield


mcp = FastMCP(name="analysis-mcp", lifespan=_lifespan, auth=BearerTokenVerifier())


_TITLES: Mapping[str, str] = {
    "aggregate": "Aggregate by group",
    "compare": "Subtract or add two series",
    "growth": "Calculate growth",
    "rank": "Rank entities",
    "share_of": "Calculate a share or a ratio",
    "join": "Join two results",
    "filter": "Filter rows",
    "sum_of": "Add two series",
    "quotient_of": "Divide two series",
}


def _register(fn: Callable[..., Awaitable[ToolResult]], wire_name: str) -> None:
    """`output_schema` is passed explicitly because `-> ToolResult` suppresses fastmcp's schema
    derivation.
    """
    tool = Tool.from_function(
        _with_internal_error_backstop(fn, wire_name),
        name=wire_name,
        version=IMPLEMENTATION_VERSIONS[wire_name],
        title=_TITLES[wire_name],
        annotations=READ_ONLY_CATALOGUE,
        output_schema=VERB_OUTPUT_SCHEMA,
    )
    mcp.add_tool(declared_tool(tool))


_register(aggregate, "aggregate")
_register(compare, "compare")
_register(growth, "growth")
_register(rank, "rank")
_register(share_of, "share_of")
_register(join, "join")
_register(filter_verb, "filter")
_register(sum_of, "sum_of")
_register(quotient_of, "quotient_of")

# `calculate` answers as the last verb it runs does.

mcp.add_tool(
    declared_tool(
        Tool.from_function(
            _with_internal_error_backstop(calculate, "calculate"),
            name="calculate",
            version=CALCULATE_VERSION,
            title="Run several steps as one calculation",
            annotations=READ_ONLY_CATALOGUE,
            output_schema=VERB_OUTPUT_SCHEMA,
        )
    )
)


# Where a verb's public form differs from this server's. A rolling call needs `resolve_anchor`'s
# `anchor_key`, and only the harness calls `resolve_anchor` and `calculate`.
_PUBLIC_FLAGS = {FOLLOWS_TREE: True, REBUILD_LOST_FRAMES: True}
_PUBLIC_VERB = PublicShape(hidden=frozenset(_PUBLIC_FLAGS), forced=_PUBLIC_FLAGS)
_PUBLIC_ROLLING_VERB = PublicShape(
    hidden=frozenset({"rolling", "anchor_key", *_PUBLIC_FLAGS}), forced=_PUBLIC_FLAGS
)
PUBLIC_SHAPES: Mapping[str, PublicShape] = {
    **dict.fromkeys(("aggregate", "compare", "share_of", "join"), _PUBLIC_VERB),
    **dict.fromkeys(("growth", "rank", "filter"), _PUBLIC_ROLLING_VERB),
}


class _NameUnknownVerbsMiddleware(Middleware):
    """Names the registered verbs when the tool name is unknown.

    It must raise a `ToolError`: the MCP SDK's `call_tool` handler catches `NotFoundError` past this
    point and replaces its message with a fixed one.
    """

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        try:
            return await call_next(context)
        except NotFoundError as exc:
            verbs = sorted(tool.name for tool in await mcp.list_tools(run_middleware=False))
            raise ToolError(
                f"{exc} -- analysis-mcp registers these verbs: {', '.join(verbs)}. "
                "Call tools/list to see the current set."
            ) from exc


install_middleware(mcp)
mcp.add_middleware(_NameUnknownVerbsMiddleware())
healthz = add_healthz(mcp)


def main() -> None:
    config = settings()
    start_process(service_name="analysis-mcp")
    serve(mcp, settings=config, logger=logger, start_message="Starting analysis-mcp on port %d")


if __name__ == "__main__":
    main()
