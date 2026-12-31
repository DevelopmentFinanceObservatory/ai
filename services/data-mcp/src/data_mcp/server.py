"""FastMCP server scaffold for data-mcp: the composition root.

Holds infrastructure: the FastMCP instance, the `/healthz` liveness route,
the shutdown lifespan, and the console-script entry point (settings,
logging, telemetry, transport). Tool modules define plain functions with no
knowledge of `mcp`; this module imports each one and registers it
explicitly against the module-level `mcp` instance.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager

from common.materialisation.records.record_lookup import aclose_record_lookup, install_record_lookup
from common.materialisation.stores.factory import install_store_if_unset
from common.materialisation.stores.holder import aclose_store as aclose_frame_store
from common.mcp.bootstrap import add_healthz, install_middleware, serve, start_process
from common.mcp.declaration import declared_tool
from common.mcp.public_shape import PublicShape
from common.mcp.tool_annotations import READ_ONLY_CATALOGUE, STORES_PUBLIC_COPIES
from common.moves.jev import aclose_jev_client
from common.service.auth import BearerTokenVerifier
from common.service.lifecycle import LIFECYCLE
from fastmcp import FastMCP
from fastmcp.tools import Tool
from mcp.types import ToolAnnotations

from data_mcp.definitions.caching import CachingDefinitionStore
from data_mcp.definitions.gcs import GCSDefinitionStore
from data_mcp.definitions.holder import aclose_store, set_store
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import DefinitionStore
from data_mcp.definitions.resolve_tool import resolve_definition
from data_mcp.describe.tool import describe
from data_mcp.export.tool import download_data
from data_mcp.get_data.tool import TYPE_COLUMNS, get_data
from data_mcp.get_data.version_types_tool import read_version_types
from data_mcp.refusals.result_bound import ResultBoundMiddleware
from data_mcp.search import tool as search_tool
from data_mcp.settings import Settings, settings
from data_mcp.skills.resources import SkillsProvider
from data_mcp.skills.tool import get_skill
from data_mcp.sources.tool import sources
from data_mcp.upstream.holder import aclose_client, build_client, set_client

logger = logging.getLogger(__name__)


def _build_store(settings: Settings) -> DefinitionStore:
    """Build the definition store this process serves, per `settings.definition_store_bucket`.

    No bucket means an in-memory store. On a Cloud Run instance (`K_SERVICE`
    set) that is a deliberate local choice logged as a warning: a second
    instance can't see it, so a `get_data` against this instance's own
    unregistered id refuses `definition_not_held`, whose message tells the
    model the store is up and to search again -- true of the store, false of
    why the id is missing.
    """
    if settings.definition_store_bucket is None:
        if os.environ.get("K_SERVICE"):
            logger.warning(
                "DEFINITION_STORE_BUCKET is unset on a Cloud Run instance "
                "(K_SERVICE=%s); falling back to an in-memory definition store "
                "that other instances can't see.",
                os.environ["K_SERVICE"],
            )
        inner: DefinitionStore = InMemoryDefinitionStore()
    else:
        inner = GCSDefinitionStore(bucket_name=settings.definition_store_bucket)
    return CachingDefinitionStore(inner, max_entries=settings.definition_store_cache_max_entries)


@asynccontextmanager
async def _lifespan(_server: FastMCP) -> AsyncGenerator[None]:
    """Builds the definition store on startup; closes the store, the upstream client, the
    Jev client (`common.moves.jev`), and the shared frame materialisation store on
    shutdown.

    This lifespan, not `main()`, is what actually runs in production: the
    harness runs this app's lifespan via `combine_lifespans` and never
    calls `main()`. This service never seeds the frame store itself -- `get_data`
    resolves it at request time via `common.materialisation.stores.holder.get_store()`.

    `settings.frame_store_bucket` unset leaves the frame-store holder untouched: a
    standalone deploy falls through to the holder's own lazy in-memory default, and
    a deploy running alongside analysis-mcp relies on that service's own lifespan
    instead. Set, this lifespan installs a durable store itself via
    `install_store_if_unset` -- see that function's own docstring for the ownership
    rule. `settings.frame_store_verify_content_version` is threaded through
    unconditionally on that call, so the installed store is configured identically
    regardless of which service's lifespan wins the install race. With or without the
    bucket it installs the dfo-apis client that resolves a frame reference the store holds
    no mint record for and reads the definitions of `/v2` datasets
    (`common.materialisation.records.record_lookup.install_record_lookup`), and releases it on
    shutdown, which closes it once no service of the process holds it.

    It opens the process lifecycle (`common.service.lifecycle.LIFECYCLE`) as it starts
    and closes it first as it shuts down, so every kept task ends before a store or
    client closes.
    """
    LIFECYCLE.open()
    config = settings()
    logger.info("search_sends_conversation_context=%s", config.search_sends_conversation_context)
    # `_build_store` can construct a real `storage.Client()`, which touches
    # ADC and possibly the metadata server -- `to_thread` crosses that onto a
    # worker thread instead of blocking the event loop at startup, matching
    # every other GCS call in `gcs.py`.
    set_store(await asyncio.to_thread(_build_store, config))
    if config.frame_store_bucket is not None:
        install_store_if_unset(
            bucket_name=config.frame_store_bucket,
            verify_content_version_on_read=config.frame_store_verify_content_version,
        )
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
        closers.push_async_callback(aclose_frame_store)
        closers.push_async_callback(aclose_store)
        closers.push_async_callback(aclose_jev_client)
        closers.push_async_callback(aclose_client)
        # Pushed last, so it runs first: the process's gate shuts and its kept work
        # ends before any store or client closes.
        closers.push_async_callback(LIFECYCLE.close)
        yield


mcp = FastMCP(name="data-mcp", lifespan=_lifespan, auth=BearerTokenVerifier())
install_middleware(mcp)
mcp.add_middleware(ResultBoundMiddleware())
healthz = add_healthz(mcp)


def _add_declared(
    fn: Callable[..., object],
    *,
    title: str,
    description: str | None = None,
    annotations: ToolAnnotations = READ_ONLY_CATALOGUE,
) -> None:
    """Register `fn` as a tool whose listed schema is `declared_tool`'s, described by its
    docstring unless `description` is given."""
    tool = Tool.from_function(
        fn, version="1", title=title, description=description, annotations=annotations
    )
    mcp.add_tool(declared_tool(tool))


# Each tool's declared implementation version, read by
# `harness.pipeline.surface.tool_surface._declared_version` and pinned per row in
# `harness.pipeline.surface.capabilities`, which lists `get_skill` among the tools no
# workflow step calls. No `output_schema=`: each tool's
# structured result is the full `Manifest`, and deriving and validating that
# schema on every call is a risk left untaken here. `resolve_definition` and
# `read_version_types` are the harness's: the combined server outside clients reach
# leaves them out (`harness.public_mcp.combined`).
_add_declared(
    search_tool.search, title="Search DFO data", description=search_tool.search_description()
)
_add_declared(get_data, title="Get data", annotations=STORES_PUBLIC_COPIES)
_add_declared(describe, title="Explain a data identifier")
_add_declared(get_skill, title="Get a DFO guide")
_add_declared(sources, title="List data sources")
_add_declared(download_data, title="Download data")
mcp.tool(resolve_definition, version="1")
mcp.tool(read_version_types, version="1")

# The public form of each tool the combined server lists differently from this
# server's own (`common.mcp.public_shape`). Every public `get_data` frame carries the type
# columns, and the harness asks for them per call. The combined server lists each field
# description cut to its first sentence; where the cut would drop the clause that
# carries an argument's rule, `fields` gives a short public text that keeps it. The
# combined server lists `get_skill` as `get_methodology`, with texts of its own
# (`harness.public_mcp.combined`).
PUBLIC_SHAPES: Mapping[str, PublicShape] = {
    "search": PublicShape(
        summary=(
            "Find what data and indicators exist, for several measures or the readings of one. "
            "For one measure's figures, `get_data` takes the question itself."
        ),
        fields={
            "parts": search_tool.SEARCH_PARTS_RULE,
            "parts.entities.members": (
                "true when text names a set of places and the ask is for each member: "
                "'African countries' is {text: 'Africa', members: true}."
            ),
            "parts.entities.name": (
                "the full name when text could name two entities, e.g. "
                "{text: 'Congo', name: 'Republic of the Congo'}."
            ),
            "parts.unit": "the unit or price basis the user stated, e.g. 'constant 2015 US dollars'.",
            "parts.open_roles": (
                "a flow side the ask lists member by member, as a role word, e.g. "
                "['creditor'] for 'by creditor'."
            ),
            "parts.sources": (
                "publishers or datasets the user names, with exclude for one to leave out."
            ),
            "parts.sources.ref": (
                "the ref of the candidate the user chose from a source_ambiguous refusal."
            ),
            "parts.separate": (
                "true on each part of a comparison sent as several parts, such as health "
                "versus education aid."
            ),
        },
    ),
    "get_data": PublicShape(
        summary=(
            "Get the data for a question about one measure in one call: send `question`, with "
            "no search first. For a dataset a result named, send its `spec_id`."
        ),
        paragraphs=(TYPE_COLUMNS,),
        hidden=frozenset({"place_types"}),
        forced={"place_types": True},
        fields={
            "question": (
                "A question about one measure in the user's words, in place of spec_id, such as "
                "'ODA from Germany to Kenya since 2015'; several readings come back to choose "
                "from, with no data read."
            ),
            "scope": (
                "Changes who and when before reading. Each member given (entities, window, "
                "facets) replaces that whole member, so restate every role to keep."
            ),
            "stat_vars": (
                '"separate" returns each measure of a spec covering several; "sum" returns '
                "their total per year and per provider, recipient or place."
            ),
            "breakdown": (
                "Adds the measures up to one level of a code system, for a spec covering "
                "several of its codes, or one code and a level below it."
            ),
            "breakdown.level": (
                "The depth to roll codes up to: 0 is the top level, such as crsPurpose's "
                "ten sector groups."
            ),
        },
    ),
}

# Every skill file as a `skill://` resource (`skills/resources.py`). The
# Skills over MCP extension that reads through the same client is registered
# by the combined server, since a mounted server's extensions do not reach it.
mcp.add_provider(SkillsProvider())


def main() -> None:
    """Console-script entry point: run data-mcp over streamable HTTP."""
    config = settings()
    start_process(service_name="data-mcp")
    set_client(build_client(config))
    serve(mcp, settings=config, logger=logger, start_message="Starting data-mcp on port %d")


if __name__ == "__main__":
    main()
