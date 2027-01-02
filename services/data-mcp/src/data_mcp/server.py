"""The composition root of data-mcp. Tool modules define plain functions with no knowledge of `mcp`,
and this module registers them.
"""

from __future__ import annotations

import logging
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
from mcp.types import ToolAnnotations

from data_mcp.definitions.resolve_tool import resolve_definition
from data_mcp.describe.tool import describe
from data_mcp.export.tool import download_data
from data_mcp.get_data.tool import STORES, TYPE_COLUMNS, get_data
from data_mcp.get_data.version_types_tool import read_version_types
from data_mcp.refusals.result_bound import ResultBoundMiddleware
from data_mcp.search import tool as search_tool
from data_mcp.settings import settings
from data_mcp.skills.resources import SkillsProvider
from data_mcp.skills.tool import get_skill
from data_mcp.sources.tool import sources
from data_mcp.upstream.holder import aclose_client, build_client, set_client

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(_server: FastMCP) -> AsyncGenerator[None]:
    """Installs the process's stores and clients, and closes them on shutdown.

    The harness runs this lifespan and never calls `main()`, so what production needs is set here.
    With `settings.frame_store_bucket` unset, the frame-store holder is left alone: a standalone
    deploy gets its in-memory default, and a deploy beside analysis-mcp uses the store that service
    installs. `frame_store_verify_content_version` is always passed, so the store is configured the
    same whichever service installs it first.
    """
    LIFECYCLE.open()
    config = settings()
    logger.info("search_sends_conversation_context=%s", config.search_sends_conversation_context)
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
        closers.push_async_callback(aclose_jev_client)
        closers.push_async_callback(aclose_client)
        # Pushed last, so it runs first: kept work ends before any store or client closes.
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
    """`fn`'s docstring describes the tool unless `description` is given."""
    tool = Tool.from_function(
        fn, version="1", title=title, description=description, annotations=annotations
    )
    mcp.add_tool(declared_tool(tool))


# The harness pins each tool's version in `harness.pipeline.surface.capabilities`. No
# `output_schema=`: deriving and validating the full `Manifest`'s schema on every call is a risk
# left untaken. `resolve_definition` and `read_version_types` are the harness's, and the combined
# server must leave them out.
_add_declared(
    search_tool.search, title="Search DFO data", description=search_tool.search_description()
)
_add_declared(get_data, title="Get data")
_add_declared(describe, title="Explain a data identifier")
_add_declared(get_skill, title="Get a DFO guide")
_add_declared(sources, title="List data sources")
_add_declared(download_data, title="Download data")
mcp.tool(resolve_definition, version="1")
mcp.tool(read_version_types, version="1")

# The public form of each tool the combined server lists differently. It cuts each field description
# to its first sentence. Where that would drop the clause with an argument's rule, `fields` gives a
# short text that keeps it.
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
        paragraphs=(TYPE_COLUMNS, STORES),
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

# A mounted server's extensions do not reach the server that mounts it, so the combined server
# registers the Skills extension.
mcp.add_provider(SkillsProvider())


def main() -> None:
    config = settings()
    start_process(service_name="data-mcp")
    set_client(build_client(config))
    serve(mcp, settings=config, logger=logger, start_message="Starting data-mcp on port %d")


if __name__ == "__main__":
    main()
