"""The `get_data` tool: retrieves the data behind a spec_id a prior `search` minted.

`search` resolves an ask into a spec_id but never fetches the underlying data;
`get_data` reads the definition for that id (the local store first, falling
back to apis' own permanent registry on a store miss), mints it through
apis' Datasets door, and returns a frame reference plus a digest. Entity
names in the caller's `scope` are resolved to dcids through
`data_mcp.upstream.resolution` before the mint call; the mint call itself and the
resulting manifest never carry a name, only dcids and, later, a spec_id.

The mint posts the spec_id and its identity only. apis resolves the
family's members from the graph on every mint, so no caller supplies them.

Rendering the manifest into a digest lives in `data_mcp.get_data.digest`; the
shared upstream client lives in `data_mcp.upstream.holder`.
"""

from __future__ import annotations

import asyncio
import functools
import time
from collections.abc import Mapping, Sequence
from typing import Annotated, Any

from common.apis.identity_view import engine_view
from common.mcp.refusal import shape_mismatch_detail, unparsed_detail
from common.moves.rules import GOAL_DESCRIPTION
from common.service.call_limit import CallDeadline, Clock
from common.service.caller import current_writer
from common.service.supplied_call import supplied_progress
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
    pre_mint_deadline_refusal,
)
from data_mcp.get_data.models import Breakdown, GetDataScope, entity_dcid
from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.refusals.upstream_map import EntityCandidate
from data_mcp.settings import Settings, settings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.deadline import current_call_budget
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.holder import get_client
from data_mcp.upstream.operations import OnPoll, PollUpdate
from data_mcp.upstream.resolution import (
    Ambiguous,
    InvalidName,
    NotFound,
    NotHeld,
    ResolutionOutcome,
    ResolvedEntity,
    ResolvedRegion,
    resolve_entities,
)

# `data_mcp.definitions.identity.spec_id_for` mints "spec_" + 32
# lowercase hex chars.
SPEC_ID_PATTERN = r"^spec_[0-9a-f]{32}$"

# The `GET /api/datasets/capabilities` field that lists the code systems
# `options.groupby.levels` rolls up. A deployment without it serves no `breakdown`.
_GROUPBY_LEVEL_AXES_FIELD = "groupby_level_axes"
_CAPABILITIES_PATH = "/api/datasets/capabilities"

# The clock a call's deadline reads. Tests replace it to move time without sleeping.
_deadline_clock: Clock = time.monotonic

# The combined server sends each call with `place_types` set and lists the tool without
# it (`server.PUBLIC_SHAPES`), so every public `get_data` frame carries these columns.
TYPE_COLUMNS = (
    "A frame carries observationAbout_type on places, or financingProvider_party_kind and "
    "financingRecipient_party_kind (party, residual or total) on a flow."
)


async def _breakdown_refusal(
    client: UpstreamClient, breakdown: Breakdown, *, deadline: CallDeadline
) -> ToolResult | None:
    """Refuse `breakdown` unless the deployed apis advertises a level roll-up of its
    code system, or `None` to proceed.

    The capabilities document lists the code systems `groupby.levels` accepts under
    `_GROUPBY_LEVEL_AXES_FIELD`. A deployment whose document lacks the field refuses
    `capability_unavailable` naming the option, and one that lists other code systems
    refuses `request_invalid` at `/breakdown/code_system`. The read must finish while
    the current `CallBudget.pre_mint_reserve_s` of `deadline` remains.
    """
    reserve_s = current_call_budget().pre_mint_reserve_s
    try:
        response = await client.request(
            "GET",
            _CAPABILITIES_PATH,
            route=_CAPABILITIES_PATH,
            deadline=deadline.reserving(reserve_s),
        )
        document = response.json()
    except UpstreamError as exc:
        return to_tool_result(from_upstream_error(exc, tool="get_data"))
    except ValueError as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=unparsed_detail("capabilities response body", exc)
            )
        )
    if not isinstance(document, dict):
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail="the capabilities response is not a JSON object"
            )
        )
    capability_version = document.get("capability_version")
    capability_version = capability_version if isinstance(capability_version, str) else None
    axes = document.get(_GROUPBY_LEVEL_AXES_FIELD)
    if not isinstance(axes, list):
        return to_tool_result(
            ToolRefusal.capability_unavailable(
                option="breakdown",
                detail="this dfo-apis deployment does not advertise groupby.levels, "
                "so no total can be broken down by a code level",
                capability_version=capability_version,
            )
        )
    if breakdown.code_system not in axes:
        listed = ", ".join(sorted(str(axis) for axis in axes)) or "none"
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="get_data",
                pointer="/breakdown/code_system",
                detail=f"{breakdown.code_system!r} cannot be rolled up to a level; "
                f"this deployment rolls up {listed}",
                capability_version=capability_version,
            )
        )
    return None


def _refusal_for_unresolved_outcome(
    outcome: ResolutionOutcome, *, role: str, query: str
) -> ToolResult | None:
    """Build the refusal for a resolution outcome that can't proceed to mint.

    Returns `None` for `ResolvedEntity` and `ResolvedRegion`, which `_resolve_scope_entities`
    handles itself by appending their dcids.
    """
    if isinstance(outcome, Ambiguous):
        return to_tool_result(
            ToolRefusal.entity_ambiguous(
                role=role,
                query=query,
                candidates=[
                    EntityCandidate(dcid=c.dcid, label=c.name, type=c.entity_type)
                    for c in outcome.candidates
                ],
            )
        )
    if isinstance(outcome, NotFound):
        return to_tool_result(
            ToolRefusal.entity_not_found(
                role=role, query=query, near_matches=[m.name for m in outcome.near_matches]
            )
        )
    if isinstance(outcome, NotHeld):
        return to_tool_result(
            ToolRefusal.entity_not_found(role=role, query=query, near_matches=[], not_held=True)
        )
    if isinstance(outcome, InvalidName):
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="get_data", pointer=f"/scope/entities/{role}", role=role, detail=outcome.reason
            )
        )
    return None


async def _resolve_scope_entities(
    entities: Mapping[str, Sequence[str]],
) -> tuple[dict[str, list[str]], dict[str, str]] | ToolResult:
    """Resolve every name in `entities` into dcids for the mint request.

    A value `data_mcp.get_data.models.entity_dcid` reads as a dcid is sent as that dcid and never
    reaches the resolve
    door: one behind the `dcid:` marker, as this tool's own `entity_ambiguous` refusal names its
    candidates, or an unmarked namespaced dcid copied from another tool's output. Everything
    else is resolved by name.

    Returns `(wire_entities, entity_labels)` on full success: `wire_entities`
    is role -> bare dcids, order-preserving-deduped so the same dcid reached twice under one
    role (a region and one of its own members, both named) mints once rather than twice --
    upstream preserves this list verbatim into the hashed identity document, so an undeduped
    list would mint two different spec_ids for one logical question depending on phrasing;
    and `entity_labels` is dcid -> name for every entity and region member this call resolved
    by name (a passthrough dcid gets no entry, so the digest renders it as itself).

    Returns a refusal `ToolResult` in place of the tuple on the first name that isn't cleanly
    usable. `role` always names the failed name's own role, per the platform contract's
    entity-refusal requirement; every pointer this function builds names this tool's own
    `scope.entities.{role}` argument path -- the frame a caller who called `get_data` itself
    reads pointers in, not apis' `/input`-wrapped wire pointer.
    """
    names_to_resolve = {
        role: [name for name in names if entity_dcid(name) is None]
        for role, names in entities.items()
    }
    outcomes = await resolve_entities(names_to_resolve)
    wire_entities: dict[str, list[str]] = {}
    entity_labels: dict[str, str] = {}
    for role, names in entities.items():
        dcids: list[str] = []
        for name in names:
            if (dcid := entity_dcid(name)) is not None:
                dcids.append(dcid)
                continue
            outcome = outcomes[role][name]
            if isinstance(outcome, ResolvedEntity):
                dcids.append(outcome.dcid)
                entity_labels[outcome.dcid] = outcome.name
            elif isinstance(outcome, ResolvedRegion):
                if not outcome.members:
                    # A group or region with no member country (a region of
                    # territories only) would scope this role to zero dcids;
                    # it refuses instead.
                    return to_tool_result(
                        ToolRefusal.entity_not_found(
                            role=role,
                            query=name,
                            near_matches=[],
                            memberless_kind=outcome.entity_type,
                        )
                    )
                for member in outcome.members:
                    dcids.append(member.dcid)
                    entity_labels[member.dcid] = member.name
            else:
                refusal = _refusal_for_unresolved_outcome(outcome, role=role, query=name)
                if refusal is not None:
                    return refusal
        wire_entities[role] = list(dict.fromkeys(dcids))
    return wire_entities, entity_labels


async def _resolve_entities_or_refuse(
    entities: Mapping[str, Sequence[str]], *, deadline: CallDeadline
) -> tuple[dict[str, list[str]], dict[str, str]] | ToolResult:
    """Wrap `_resolve_scope_entities` with the resolve door's own failure modes.

    `resolve_entities` deliberately lets `UpstreamError` propagate (see its own docstring);
    nothing else in the call path catches it, so without this wrapper a routine 503 from a
    degraded graph would escape as a raw exception -- `is_error=True` with no code, retry
    mode, or wait -- instead of this refusal grammar. A 2xx body this service still can't use
    raises `ValueError`, never a `ToolError`: the generated `ResolveResponse` model raises
    `pydantic.ValidationError` (a `ValueError`) for a body off the wire's schema, such as an
    unrecognised status, and `_outcome_from_result` raises `ValueError` for a result missing a
    field its status sets. `KeyError` and `TypeError` cover a body that is not a JSON object.
    Each means the resolve call itself succeeded and only its body couldn't be used, the same
    class of failure `upstream_response_unusable` already names for the mint call.

    Resolution must finish while the current `CallBudget.pre_mint_reserve_s` of
    `deadline` remains; past that it refuses retryably, before anything is minted.
    """
    reserve_s = current_call_budget().pre_mint_reserve_s
    try:
        async with asyncio.timeout(deadline.reserving(reserve_s).remaining()):
            return await _resolve_scope_entities(entities)
    except TimeoutError:
        return pre_mint_deadline_refusal(service="dfo-apis", step="entity resolution")
    except UpstreamError as exc:
        return to_tool_result(from_upstream_error(exc, tool="get_data"))
    except (ValueError, KeyError, TypeError) as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=shape_mismatch_detail("resolve response", exc)
            )
        )


# An operation's status as a Studio user reads it in the Activity feed.
_POLL_STATUS_WORDS = {
    "pending": "queued",
    "running": "in progress",
    "done": "ready",
    "failed": "failed",
}


def _report_progress(ctx: Context) -> OnPoll:
    """An `OnPoll` that relays each `data_mcp.upstream.operations.PollUpdate` as an MCP
    progress notification.

    `progress` is elapsed seconds: an operation's own remaining time isn't known
    upstream, so there's nothing to report as `total`. The message is shown to a
    Studio user as it stands, so it names no service and no raw status. An
    in-process call's supplied sink (`common.service.supplied_call.supplied_progress`) hears
    it in place of `Context.report_progress`, which is a no-op when this call
    carried no progress token, and `resolve_operation_response`'s own `on_poll` wrapper already logs
    and swallows anything this raises -- a Studio user who can't see progress
    never turns into a failed mint.
    """

    async def on_poll(update: PollUpdate) -> None:
        status = _POLL_STATUS_WORDS[update.status]
        message = f"Preparing the dataset ({status}, {update.elapsed_s:.0f}s)"
        if (supplied := supplied_progress()) is not None:
            await supplied(update.elapsed_s, None, message)
            return
        await ctx.report_progress(progress=update.elapsed_s, total=None, message=message)

    return on_poll


async def _version_read(
    spec_id: str, *, config: Settings, deadline: CallDeadline
) -> ToolResult | None:
    """`get_data`'s result for `spec_id` through the `/v2` version routes, or `None` when
    dfo-apis holds no dataset under it (`version_path.NotServed`), so the call goes on to
    the v1 mint, which sends the identity the definition store holds. That mint needs
    its pre-mint reserve (`CallBudget.pre_mint_reserve_s`) of `deadline` left, and the
    call refuses retryably when the version read left less."""
    read = await version_path.read_stored_version(
        client=get_client(),
        dataset_id=spec_id,
        settings=config,
        writer=current_writer(),
        deadline=deadline,
    )
    if not isinstance(read, version_path.NotServed):
        return read
    if deadline.remaining() <= current_call_budget().pre_mint_reserve_s:
        return pre_mint_deadline_refusal(service="dfo-apis", step="the version read")
    return None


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
    if config.get_data_reads_v2_versions and version_path.serves(
        scope=scope,
        stat_vars=stat_vars,
        breakdown=breakdown,
        place_types=place_types,
        without_party_totals=without_party_totals,
        background=admission is not None,
    ):
        read = await _version_read(spec_id, config=config, deadline=deadline)
        if read is not None:
            return read
    if breakdown is not None and stat_vars == "sum":
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="get_data",
                pointer="/stat_vars",
                detail='"sum" totals the whole family into one series, which leaves no '
                'code to break it down by; use "separate" with breakdown',
            )
        )
    if breakdown is not None:
        refused = await _breakdown_refusal(get_client(), breakdown, deadline=deadline)
        if refused is not None:
            return refused
    identity = await load_identity_or_refuse(spec_id, deadline=deadline)
    if isinstance(identity, ToolResult):
        return identity

    wire_scope: dict[str, Any] = {}
    entity_labels: dict[str, str] = {}
    dropped_roles: list[str] = []

    if scope is not None and scope.entities is not None:
        resolved = await _resolve_entities_or_refuse(scope.entities, deadline=deadline)
        if isinstance(resolved, ToolResult):
            return resolved
        wire_entities, entity_labels = resolved
        wire_scope["entities"] = wire_entities
        if scope.entities and identity is not None:
            # An explicitly empty map is a deliberate clear, not an omission
            # -- nothing was silently dropped, so no role is named here. On
            # the registry-fallback path (`identity is None`, above) there is
            # no base identity to diff against -- the response the model
            # eventually sees carries the post-scope-surgery identity the
            # registry served, never the base -- so `dropped_roles` stays
            # empty there rather than guessed at. An open role binds no
            # entity and is not reported dropped. apis closes one the scope
            # binds and keeps every other open.
            base_roles = set((engine_view(identity).get("entities") or {}).keys())
            dropped_roles = sorted(base_roles - set(scope.entities.keys()))

    if scope is not None and scope.window is not None:
        wire_scope["window"] = scope.window
    if scope is not None and scope.facets is not None:
        wire_scope["facets"] = scope.facets

    mint = functools.partial(
        attempt_mint,
        client=get_client(),
        spec_id=spec_id,
        identity=identity,
        wire_scope=wire_scope,
        stat_vars=stat_vars,
        breakdown=breakdown,
        place_types=place_types,
        without_party_totals=without_party_totals,
        entity_labels=entity_labels,
        dropped_roles=dropped_roles,
        settings=config,
        deadline=deadline,
        # A background mint never polls, and its task outlives the request,
        # so it holds no reference to the request's `ctx`.
        on_poll=_report_progress(ctx) if admission is None else None,
        admission=admission,
    )
    # A background mint answers once its POST is out. The POST stays open in a task.
    return await (mint() if admission is None else posted_in_background(mint, spec_id=spec_id))
