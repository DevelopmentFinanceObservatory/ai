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
from common.mcp.tool_annotations import READ_ONLY_CATALOGUE
from common.moves.jev import aclose_jev_client
from common.service.auth import BearerTokenVerifier
from common.service.lifecycle import LIFECYCLE
from fastmcp import FastMCP
from fastmcp.tools import Tool

from data_mcp.definitions.caching import CachingDefinitionStore
from data_mcp.definitions.gcs import GCSDefinitionStore
from data_mcp.definitions.holder import aclose_store, set_store
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import DefinitionStore
from data_mcp.definitions.resolve_tool import resolve_definition
from data_mcp.describe.tool import describe
from data_mcp.export.artifact_resource import serve_artifact
from data_mcp.export.tool import export_data
from data_mcp.get_data.manifest import ARTIFACT_URI_TEMPLATE
from data_mcp.get_data.tool import TYPE_COLUMNS, get_data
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
    regardless of which service's lifespan wins the install race. With the bucket set it
    also installs the dfo-apis client that resolves a frame reference the store holds no
    mint record for (`common.materialisation.records.record_lookup.install_record_lookup`), and releases it on
    shutdown, which closes it once no service of the process holds it.

    It opens the process lifecycle (`common.service.lifecycle.LIFECYCLE`) as it starts
    and closes it first as it shuts down, so every kept task, the mint POSTs and
    statistics fetches among them, ends before a store or client closes.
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
    holds_lookup = config.frame_store_bucket is not None
    if holds_lookup:
        install_record_lookup(base_url=config.dfo_apis_url)
    # Callbacks run last-in first, so each close runs even when an earlier one raises.
    async with AsyncExitStack() as closers:
        if holds_lookup:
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


def _add_declared(fn: Callable[..., object], *, title: str, description: str | None = None) -> None:
    """Register `fn` as a tool whose listed schema is `declared_tool`'s, described by its
    docstring unless `description` is given."""
    tool = Tool.from_function(
        fn, version="1", title=title, description=description, annotations=READ_ONLY_CATALOGUE
    )
    mcp.add_tool(declared_tool(tool))


# Each tool's declared implementation version, read by
# `harness.pipeline.surface.tool_surface._declared_version` and pinned per row in
# `harness.pipeline.surface.capabilities`, which lists `get_skill` among the tools no
# workflow step calls. No `output_schema=`: each tool's
# structured result is the full `Manifest`, and deriving and validating that
# schema on every call is a risk left untaken here. `resolve_definition` is the
# harness's: the combined server outside clients reach leaves it out (`harness.public_mcp.combined`).
_add_declared(
    search_tool.search, title="Search DFO data", description=search_tool.search_description()
)
_add_declared(get_data, title="Get data")
_add_declared(describe, title="Explain a data identifier")
_add_declared(get_skill, title="Load a skill")
_add_declared(sources, title="List data sources")
_add_declared(export_data, title="Export data as a file")
mcp.tool(resolve_definition, version="1")

# The server the harness's own in-process `search` runs on while
# `Settings.search_reads_v2_answer` is off (`harness.agents.host.surface.child_executor`):
# `search_tool.search_v1` under the name `search`, behind `mcp`'s own middleware list, so
# a middleware added to `mcp` runs on it too. With the setting on, the harness calls
# `mcp`'s `search` and reads the `/v2` answer. No client lists it, and it needs no
# lifespan of its own: the harness runs `mcp`'s, which installs the stores and the
# upstream client this tool reads.
harness_search = FastMCP(name=mcp.name)
harness_search.middleware = mcp.middleware
harness_search.add_tool(
    Tool.from_function(
        search_tool.search_v1,
        name="search",
        version="1",
        title="Search DFO data",
        annotations=READ_ONLY_CATALOGUE,
    )
)

# The public form of each tool the combined server lists differently from this
# server's own (`common.mcp.public_shape`). Every public `get_data` frame carries the type
# columns, and the harness asks for them per call. The combined server lists each field
# description cut to its first sentence; where the cut would drop the clause that
# carries an argument's rule, `fields` gives a short public text that keeps it.
PUBLIC_SHAPES: Mapping[str, PublicShape] = {
    "search": PublicShape(
        fields={
            "parts": "One entry per variable asked about, at most 6.",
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
        paragraphs=(TYPE_COLUMNS,),
        hidden=frozenset({"place_types"}),
        forced={"place_types": True},
        fields={
            "scope": "Changes to who and when.",
            "scope.entities": (
                'Replaces every role\'s entities: {"provider": ["France"], "recipient": ["Togo"]}.'
            ),
            "scope.facets": (
                "Replaces all facets, keyed by axis: provenance (source), measurementMethod "
                'or unit, e.g. {"unit":{"ref":"CurrencyUSD"}}.'
            ),
            "stat_vars": (
                'For a spec covering several measures, "separate" returns each and "sum" '
                "their total."
            ),
            "without_party_totals": (
                "On a flow frame, leave group totals such as the G7 out of each side the "
                "spec names no party on."
            ),
            "breakdown": (
                'Sum the family up to one level of a code system, e.g. {"code_system": '
                '"crsPurpose", "level": 0} for sector groups.'
            ),
            "breakdown.level": (
                "The depth to roll codes up to: 0 is the top level, such as crsPurpose's "
                "ten sector groups."
            ),
        },
    ),
    "get_skill": PublicShape(
        fields={
            "skill_id": '"dfo", or a skill id a search result names.',
            "digest": "The digest a page's closing line names.",
        },
    ),
}

# A templated resource, not a tool -- it surfaces only via
# `resources/templates/list` discovery, not `resources/list`, so the harness's
# MCP client cannot reach it (see `export/artifact_resource.py`'s module docstring). A
# raw MCP client that already has the URI, from a `get_data` result's resource
# link, can still read it.
mcp.resource(
    ARTIFACT_URI_TEMPLATE,
    name="artifact",
    mime_type="application/json",
    description=(
        "Read this to obtain the download URL for one artifact. The URL does not "
        "expire: a GET on it answers 302 to a download link that lasts a few minutes, "
        "so follow redirects and fetch the bytes when you need them."
    ),
)(serve_artifact)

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
