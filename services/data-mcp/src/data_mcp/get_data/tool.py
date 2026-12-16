"""The `get_data` tool: retrieves the data behind a spec_id a prior `search` minted.

`search` resolves an ask into a spec_id but never fetches the underlying data.
`get_data` reads the dataset as stored through dfo-apis' `/v2` version routes
(`data_mcp.get_data.version_path`) and returns a frame reference plus a digest. A call
that asks for a derived dataset, a changed `scope`, a sum, a `breakdown` or a cut of party
totals, refuses `derived_dataset_unavailable` before any request, since those routes
build no derived dataset and dfo-apis' v1 mint door refuses a `/v2` dataset id. A
background call from the harness (`data_mcp.get_data.admission`) posts its mint to the
v1 mint door (`data_mcp.get_data.mint.attempt_mint`).
"""

from __future__ import annotations

import functools
import time
from typing import Annotated

from common.moves.rules import GOAL_DESCRIPTION
from common.service.call_limit import CallDeadline, Clock
from common.service.caller import current_writer
from fastmcp import Context
from fastmcp.tools import ToolResult
from opentelemetry import trace
from pydantic import Field

from data_mcp.get_data import version_path
from data_mcp.get_data.admission import BACKGROUND_MINT_SPAN_ATTRIBUTE, requested_admission
from data_mcp.get_data.mint import (
    StatVarsReading,
    attempt_mint,
    load_identity_or_refuse,
    posted_in_background,
)
from data_mcp.get_data.models import Breakdown, GetDataScope
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.settings import settings
from data_mcp.upstream.deadline import current_call_budget
from data_mcp.upstream.holder import get_client

# `data_mcp.definitions.identity.spec_id_for` mints "spec_" + 32
# lowercase hex chars.
SPEC_ID_PATTERN = r"^spec_[0-9a-f]{32}$"

# The clock a call's deadline reads. Tests replace it to move time without sleeping.
_deadline_clock: Clock = time.monotonic

# The combined server sends each call with `place_types` set and lists the tool without
# it (`server.PUBLIC_SHAPES`), so every public `get_data` frame carries these columns.
TYPE_COLUMNS = (
    "A frame carries observationAbout_type on places, or financingProvider_party_kind and "
    "financingRecipient_party_kind (party, residual or total) on a flow."
)


async def get_data(
    spec_id: Annotated[
        str,
        Field(
            pattern=SPEC_ID_PATTERN,
            description="The spec_id from a prior `search` digest, or from this tool's own frame reference.",
        ),
    ],
    scope: Annotated[
        GetDataScope | None,
        Field(
            default=None, description="Overrides to apply before minting; see the tool description."
        ),
    ] = None,
    stat_vars: Annotated[
        StatVarsReading,
        Field(
            description=(
                "How to return a spec that covers several StatVars (a family, such as "
                "every CRS purpose and flow-type code under one aid flow). "
                '"separate" returns one series per StatVar. "sum" returns the family\'s '
                "total: dfo-apis adds the StatVars' values for each year and entity, and "
                "the frame holds one StatVar ref, dcid:<spec_id>, standing for the whole "
                "family. Provider and recipient columns are kept, so a yearly total across "
                'all recipients still needs an aggregate by period. Use "sum" when the '
                'question asks for the family\'s total and "separate" when it compares or '
                "breaks down the StatVars. A spec with one StatVar returns the same frame "
                "either way. A family that cannot be added up safely (gross and net "
                "amounts together, for example) refuses with rollup_not_summable; do not "
                "retry it."
            )
        ),
    ] = "separate",
    place_types: Annotated[
        bool,
        Field(
            description=(
                "Add the Data Commons types of each place the frame names as an "
                'observationAbout_type column. Values are comma-joined ("Country", '
                '"AdministrativeArea1,State", "Place" for Earth), and "untyped" for a place '
                "with none. On a flow frame it adds each party side's type and three cells "
                "named for the side instead: financingProvider_type, financingRecipient_type, "
                "financingProvider_party_kind, financingRecipient_party_kind and so on. "
                "party_kind is party, residual, or total for a group total such as "
                '"Africa, Total", which sums and ranks leave out; party_class is official, '
                'private or residual; party_whole is "true" on the published total of a whole population '
                'such as "Official Donors, Total", and "false" elsewhere. Whole totals add up '
                "with each other when they are the only rows. Beside members of a class a whole "
                "total does not hold, it stays: summed with them on a side a sum pools, and as "
                "its own row on a side an operation groups by. A whole total that may hold a "
                "member is left out of a grouped side and refuses on a pooled one. A side an "
                'operation ranks leaves every total out beside its members. A cell reads "untyped" '
                "where the party has no value. Set it for a spec that "
                "names no place: its frame holds every place with data, at every level, so a filter "
                "(a place_level predicate on observationAbout_type, such as Country) can keep one "
                "level before a rank or a total."
            )
        ),
    ] = False,
    without_party_totals: Annotated[
        bool,
        Field(
            description=(
                "On a flow frame, leave out the group totals (kind total, such as DAC Countries "
                "Total or the G7) from each side the spec names no party on, and add the party "
                "cells, so the side's members can be compared or ranked without totals among "
                "them. A sum of these members can differ from the source's published total. "
                'For a total across the whole side, search naming the population ("all '
                'donors") with no operation over that side. A side the spec names, or one '
                "holding only totals, keeps every row, and the digest names what was left out. "
                "A spec that names no party on either side has its totals cut on both. On a "
                "table with no provider or recipient column it leaves the rows as they are."
            )
        ),
    ] = False,
    breakdown: Annotated[
        Breakdown | None,
        Field(
            default=None,
            description=(
                "Break the family down by one hierarchical code system, rolled up to one "
                'level, e.g. {"code_system": "crsPurpose", "level": 0} for aid by sector '
                "group. Every StatVar is summed into its code's ancestor at that level, "
                "per year and entity, and the frame's stat_var_<code_system> column names "
                'that ancestor. Use it with stat_vars "separate"; "sum" totals the '
                "whole family and refuses beside it. A deployment that cannot roll codes "
                "up refuses capability_unavailable; do not retry with breakdown then."
            ),
        ),
    ] = None,
    # Read by the combined server, which orders the digest's `Next:` line for it
    # (`harness.public_mcp.server.next_line`).
    goal: Annotated[str | None, Field(default=None, description=GOAL_DESCRIPTION)] = None,
    *,
    ctx: Context,
) -> ToolResult:
    """Retrieve the data behind a spec_id a prior `search` call minted.

    Call this after `search` has given you a spec_id: it mints the underlying
    dataset and returns a frame reference -- `{spec_id, content_version}` --
    that identifies this exact retrieval for downstream tools to use. A
    `scope` change re-mints under a new identity, so the returned spec_id
    then differs from the one you passed in; only the returned id names the
    definition actually served.

    This deployment reads a dataset as stored: a call that sets `scope`,
    `stat_vars` "sum", `breakdown` or `without_party_totals` refuses
    `derived_dataset_unavailable`.

    `scope` narrows or widens WHO and WHEN, never WHAT is measured -- a
    change to the variable itself belongs to `search`. Each
    top-level member you supply (`entities`, `window`, `facets`) REPLACES
    that whole member on the stored definition; anything you omit stays as
    it was. This means an addition must restate what it keeps: to add Ghana
    to a spec whose recipients are Togo, with France as provider, send
    `entities: {"provider": ["France"], "recipient": ["Togo", "Ghana"]}`.
    Sending `{"recipient": ["Togo", "Ghana"]}` alone silently drops the
    provider binding and mints a broader spec -- "all providers to Togo and
    Ghana" -- instead of adding one country to the spec you had. An empty
    map, `entities: {}`, is a deliberate clear, not a no-op.

    Entities are supplied as names, exactly as spoken ("France", "Sub-Saharan
    Africa"). A dcid is also accepted and skips resolution entirely: a value
    marked `dcid:` (e.g. "dcid:GroupOfSeven", as an `entity_ambiguous`
    refusal's candidates carry it) or an unmarked `namespace/id` (e.g.
    "country/GEO") is a dcid, and anything else is a name. Copy a dcid from
    a refusal or another tool's output; never invent one. Countries,
    subregions, continents, continental unions, places below a country,
    organisations such as the World Bank, DAC aggregates and membership
    groups such as the G7 resolve; a group or region scopes its member
    countries. "World" resolves to the world as one place.
    `entity_ambiguous` fires only when a name matches two or more distinct
    entities' own canonical or alias names.
    "Guinea" resolves silently because it is Guinea's own name, while
    "Congo" is ambiguous because it names both the Democratic Republic of
    the Congo and the Republic of the Congo. Resolution calls out to this
    deployment's graph and can take longer than usual when that graph is
    degraded.

    A spec that names no place covers every place with data, at every
    level: the world, regions, World Bank groups, countries and their
    subdivisions.

    `breakdown` sums the family within each code of one hierarchical code
    system rolled up to one level, so a question such as "which sectors got
    the most aid" reads one series per sector group and entity. The frame's
    `stat_var` column holds `dcid:<spec_id>` and `stat_var_<code_system>`
    names each row's code at that level.

    Args:
        spec_id: The spec_id from a prior `search` digest, or from this
            tool's own frame reference on a previous call.
        scope: Overrides to apply before minting, replacing whole top-level
            members (`entities`, `window`, `facets`) as described above.
            Omit entirely to retrieve the stored definition unchanged.
        stat_vars: "sum" for a family's total as one series, "separate"
            (the default) for one series per StatVar.
        place_types: Whether to add the places' types (`observationAbout_type`), or
            each party's type and its kind, class and whole cells on a flow frame, for a
            spec that names no place.
        without_party_totals: Whether a flow frame leaves out the group totals of each side
            the spec names no party on, both sides for a spec that names no party, to compare
            or rank its members, and adds the party cells. On a table with no provider or
            recipient column it leaves the rows as they are.
        breakdown: The code system and hierarchy level to sum the family
            within, as described above.
        goal: What the user wants to find out.

    Returns:
        A digest: an acknowledgement of what was retrieved, its coverage,
        the frame reference `{spec_id, content_version}` for downstream
        tools, then the citation and any dropped-role notes. On `/mcp` the
        public server appends a `Next:` line of the calls the frame admits. The
        artifact resource is a URI template, listed by
        resources/templates/list and absent from resources/list.
    """
    config = settings()
    admission = requested_admission()
    if admission is not None:
        # So a count of a turn's retrievals can leave out the mints no run asked for.
        trace.get_current_span().set_attribute(BACKGROUND_MINT_SPAN_ATTRIBUTE, True)
    budget_deadline_s = current_call_budget().deadline_s
    deadline_s = config.get_data_deadline_s if budget_deadline_s is None else budget_deadline_s
    deadline = CallDeadline.after(deadline_s, clock=_deadline_clock)
    if breakdown is not None and stat_vars == "sum":
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="get_data",
                pointer="/stat_vars",
                detail='"sum" totals the whole family into one series, which leaves no '
                'code to break it down by; use "separate" with breakdown',
            )
        )
    asks = version_path.derived_asks(
        scope=scope,
        stat_vars=stat_vars,
        breakdown=breakdown,
        without_party_totals=without_party_totals,
    )
    if asks:
        # dfo-apis serves `/v2` datasets on the version routes alone, which build no
        # derived dataset, and its v1 mint door refuses a `/v2` id.
        return to_tool_result(ToolRefusal.derived_dataset_unavailable(asks=asks))
    if admission is None:
        return await version_path.read_stored_version(
            client=get_client(),
            dataset_id=spec_id,
            settings=config,
            writer=current_writer(),
            deadline=deadline,
            place_types=place_types,
        )
    # A background call asks dfo-apis' v1 mint door to build the frame ahead of the run
    # (`harness.pipeline.early_mint`). It answers once its POST is out, and the POST stays
    # open in a task.
    identity = await load_identity_or_refuse(spec_id, deadline=deadline)
    if isinstance(identity, ToolResult):
        return identity
    mint = functools.partial(
        attempt_mint,
        client=get_client(),
        spec_id=spec_id,
        identity=identity,
        wire_scope={},
        stat_vars=stat_vars,
        breakdown=None,
        place_types=place_types,
        without_party_totals=False,
        entity_labels={},
        dropped_roles=[],
        settings=config,
        deadline=deadline,
        # A background mint never polls, and its task outlives the request, so it holds
        # no reference to the request's `ctx`.
        on_poll=None,
        admission=admission,
    )
    return await posted_in_background(mint, spec_id=spec_id)
