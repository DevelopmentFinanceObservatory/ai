"""FastMCP server scaffold for analysis-mcp.

Holds infrastructure: the FastMCP instance, the `/healthz` liveness route,
the fixture-store lifespan, and the console-script entry point (settings,
logging, telemetry, transport). Registers the closed nine-verb set, one
tool per verb, each under an explicit wire name, and `resolve_anchor`, which
finds the latest period rolling calls follow and computes no frame. Every
registered tool (`verbs`) computes in dfo-apis' analysis runner. `filter` needs
the explicit name because the Python function backing it cannot be called
`filter` without shadowing the builtin (see `tools/filter.py`'s own docstring).

Refusal policy: every anticipated failure gets its own typed refusal, built
and returned via `to_tool_result`: an op-spec that does not validate, a frame
the runner cannot be sent (`analysis_mcp.runner.legacy.tree`), and each runner refusal
(`analysis_mcp.runner.legacy.client`). Underneath all nine sits the
backstop: `_with_internal_error_backstop` wraps each verb at its
registration site, so an exception the verb's own typed handling missed
becomes an `internal_error` refusal instead of a raw traceback crossing the
MCP wire. Wrapping the verb puts that backstop inside the tool boundary,
after `fastmcp` has resolved the tool and validated its arguments, which
leaves a bad argument to report itself as the protocol error it is. An
unknown tool name is also left to report itself as a protocol error, but
`_NameUnknownVerbsMiddleware` names the nine registered verbs and points
the caller at `tools/list` in that error's text.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from importlib.util import find_spec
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

# Imported for its registration of the frame store's content_version deriver, which
# `_build_store` needs when `frame_store_verify_content_version` is set.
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
    """Wrap a verb function so an exception its own typed handling missed
    becomes an `internal_error` refusal rather than escaping raw. The broad
    `except` is the point: it catches what the typed handling could not
    enumerate in advance. The exception is logged under a trace id, and the
    refusal carries none of the exception's text.

    `functools.wraps` sets the `__wrapped__` attribute that
    `inspect.signature` follows by default, and that signature is what
    `fastmcp.tools.function_parsing` reads to build a tool's schema, so a
    verb registered through this wrapper produces the schema the bare
    function would.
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
    """Build the materialisation store this process serves: a
    `GcsMaterialisationStore` when `settings.frame_store_bucket` names a
    bucket, an in-process `InMemoryMaterialisationStore` otherwise (see
    `common.materialisation.stores.factory.build_store`).

    Fixture seeding (`settings.seed_fixture_frames`, default off) targets only
    the in-memory store: the fixtures are for local development against the
    restart-losing default backend, and a durable bucket never receives them.
    """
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
    """Build the materialisation store on startup, unless one is already installed;
    closes it on shutdown regardless of which side installed it.

    In production the harness runs this lifespan via `combine_lifespans` and
    never calls `main()`. `combine_lifespans` runs every service's lifespan
    before the composed app starts serving, and data-mcp's may run first and
    already have installed a durable store over the same bucket (see
    `common.materialisation.stores.factory.install_store_if_unset` for the
    ownership rule). `store_is_set()` is this lifespan's side of that rule: it
    skips building, and with it fixture seeding, rather than replace the
    installed store.

    The store serves `get_data`'s mint records, which name each root the
    runner reads, and `resolve_anchor`'s anchor records. The dfo-apis client that
    resolves a frame the store holds no mint record for, and reads the definitions of
    `/v2` datasets, is installed with a durable store and without one
    (`common.materialisation.records.record_lookup.install_record_lookup`) and
    released on shutdown, which closes it once no service of the process holds
    it. The runner client (`analysis_mcp.runner.derived.runner_holder`), the client of
    the `/v2` datasets (`analysis_mcp.derive.sources.derived_apis_holder`) and the Jev
    client (`common.moves.jev`) close on shutdown too.

    It opens the process lifecycle (`common.service.lifecycle.LIFECYCLE`) as it starts
    and closes it first as it shuts down, so every kept task ends before a store or
    client closes.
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
        # Pushed last, so it runs first: the process's gate shuts and its kept work
        # ends before any store or client closes.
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
    """Register one verb under its wire name, behind the internal-error
    backstop, declaring its `_TITLES` and `IMPLEMENTATION_VERSIONS` entries and
    `VERB_OUTPUT_SCHEMA` -- the schema `result.VerbResult` derives and
    `analysis_mcp.runner.pipeline.run_on_runner` builds every successful payload
    from. `-> ToolResult` on the wrapped function suppresses fastmcp's own
    schema derivation, so `output_schema` is passed explicitly here rather
    than left to be derived. The input schema is `common.mcp.declaration`'s.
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

# The anchor tool is shipped with the legacy runner and retains its schema there.
if find_spec("analysis_mcp.runner.legacy") is not None:
    from analysis_mcp.runner.legacy.resolve_anchor import (
        RESOLVE_ANCHOR_OUTPUT_SCHEMA,
        RESOLVE_ANCHOR_VERSION,
        resolve_anchor_tool,
    )

    mcp.add_tool(
        declared_tool(
            Tool.from_function(
                _with_internal_error_backstop(resolve_anchor_tool, "resolve_anchor"),
                name="resolve_anchor",
                version=RESOLVE_ANCHOR_VERSION,
                title="Find the latest period",
                annotations=READ_ONLY_CATALOGUE,
                output_schema=RESOLVE_ANCHOR_OUTPUT_SCHEMA,
            )
        )
    )
elif not settings().api_readers.native:
    raise RuntimeError("The legacy analysis runner is required with V2_GRAPH_ENABLED off.")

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


# The public form of each verb, as `/mcp`'s `run_steps` lists it as an op and calls
# it, where it differs from this server's own (`common.mcp.public_shape`). A rolling call needs `resolve_anchor`'s
# `anchor_key`, and only the harness calls `resolve_anchor` and `calculate`. Every public verb lets
# a derived input's rolling years follow the call's tree, and rebuilds a frame the
# runner no longer holds.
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
    """On an unknown tool name, replaces fastmcp's bare `NotFoundError` with
    a `ToolError` that also names the server's registered verbs and points
    the caller at `tools/list`.

    `FastMCP.call_tool` runs middleware before it resolves the tool name, so
    `call_next` raises `NotFoundError` for a name no tool is registered
    under, and this handler is the one place that sees that failure before
    it crosses the MCP wire as the caller's error text. The replacement is
    a `ToolError`: the MCP SDK's own `call_tool` handler catches
    `NotFoundError` past this point and discards its message in favour of a
    fixed `Unknown tool: {name!r}`, which would erase everything this
    handler adds.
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
    """Console-script entry point: run analysis-mcp over streamable HTTP."""
    config = settings()
    start_process(service_name="analysis-mcp")
    serve(mcp, settings=config, logger=logger, start_message="Starting analysis-mcp on port %d")


if __name__ == "__main__":
    main()
