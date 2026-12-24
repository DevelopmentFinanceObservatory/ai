"""The `get_data` tool: retrieves the data behind a spec_id a prior `search` minted.

`search` resolves an ask into a spec_id but never fetches the underlying data.
`get_data` reads the dataset as stored through dfo-apis' `/v2` version routes
(`data_mcp.get_data.version_path`) and returns a frame reference plus a digest. A call
that asks for a derived dataset, a changed `scope`, a sum, a `breakdown` or a cut of party
totals, refuses `derived_dataset_unavailable` before any request, since those routes
build no derived dataset and dfo-apis' v1 mint door refuses a `/v2` dataset id. A
background call from the harness (`data_mcp.get_data.admission`) asks dfo-apis to build
the latest version and answers at once (`version_path.request_in_background`).
"""

from __future__ import annotations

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
from data_mcp.get_data.admission import (
    BACKGROUND_ADMISSION,
    BACKGROUND_LOAD,
    BACKGROUND_MINT_SPAN_ATTRIBUTE,
    requested_admission,
)
from data_mcp.get_data.models import Breakdown, GetDataScope, StatVarsReading
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.settings import settings
from data_mcp.upstream.deadline import current_call_budget
from data_mcp.upstream.holder import get_client

# `data_mcp.definitions.identity.spec_id_for` mints "spec_" + 32
# lowercase hex chars.
SPEC_ID_PATTERN = r"^spec_[0-9a-f]{32}$"

# The clock a call's deadline reads. Tests replace it to move time without sleeping.
_deadline_clock: Clock = time.monotonic

# What a field that asks for a derived dataset states (`version_path.derived_asks`).
_NEEDS_DERIVED = (
    "Needs a derived dataset, which this deployment cannot build: a call that sets it "
    "refuses derived_dataset_unavailable."
)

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
        Field(default=None, description=f"Changes who and when. {_NEEDS_DERIVED}"),
    ] = None,
    stat_vars: Annotated[
        StatVarsReading,
        Field(
            description=(
                '"separate" (the default) returns one series per StatVar of a spec that '
                f'covers several. "sum" returns their total. {_NEEDS_DERIVED}'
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
    breakdown: Annotated[
        Breakdown | None,
        Field(
            default=None,
            description=(
                "Sum the family up to one level of a hierarchical code system, e.g. "
                f'{{"code_system": "crsPurpose", "level": 0}}. {_NEEDS_DERIVED}'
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

    Call this after `search` has given you a spec_id: it reads the dataset as
    stored and returns a frame reference -- `{spec_id, content_version}` --
    that identifies this exact retrieval for downstream tools to use.

    This deployment reads a dataset as stored. A call that sets `scope`,
    `stat_vars` "sum" or `breakdown` needs a derived dataset and refuses
    `derived_dataset_unavailable`. For other places,
    years or measures, search again.

    A spec that names no place covers every place with data, at every
    level: the world, regions, World Bank groups, countries and their
    subdivisions.

    Args:
        spec_id: The spec_id from a prior `search` digest, or from this
            tool's own frame reference on a previous call.
        scope: Who and when to change; refuses `derived_dataset_unavailable`.
        stat_vars: "separate" (the default) for one series per StatVar;
            "sum" refuses `derived_dataset_unavailable`.
        place_types: Whether to add the places' types (`observationAbout_type`), or
            each party's type and its kind, class and whole cells on a flow frame, for a
            spec that names no place.
        breakdown: A code system and level to sum the family within; refuses
            `derived_dataset_unavailable`.
        goal: What the user wants to find out.

    Returns:
        A digest: an acknowledgement of what was retrieved, its coverage,
        the frame reference `{spec_id, content_version}` for downstream
        tools, then the citation and any notes. On `/mcp` the
        public server appends a `Next:` line of the calls the frame admits.
    """
    config = settings()
    admission = requested_admission()
    if admission is not None:
        # Marks a retrieval code started early. An early load's is marked whether or not
        # the model went on to use it, so a count of the retrievals a model asked for reads
        # the harness's unmarked `dfo.tool_result` observations.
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
    )
    if asks:
        # dfo-apis serves `/v2` datasets on the version routes alone, which build no
        # derived dataset, and its v1 mint door refuses a `/v2` id.
        return to_tool_result(ToolRefusal.derived_dataset_unavailable(asks=asks))
    if admission == BACKGROUND_ADMISSION:
        # This call asks dfo-apis to build the version ahead of the run
        # (`harness.pipeline.early_mint`) and answers once dfo-apis has answered.
        return await version_path.request_in_background(
            client=get_client(), dataset_id=spec_id, deadline=deadline
        )
    return await version_path.read_stored_version(
        client=get_client(),
        dataset_id=spec_id,
        settings=config,
        writer=current_writer(),
        deadline=deadline,
        place_types=place_types,
        wait_for_build=admission != BACKGROUND_LOAD,
    )
