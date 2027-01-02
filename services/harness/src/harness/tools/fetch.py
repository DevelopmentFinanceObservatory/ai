"""The orchestrator's `fetch` tool and its helpers: edits, spec blocks, the fetch record and the roles a search part leaves open."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from types import FunctionType
from typing import TYPE_CHECKING, Any, Final, Literal

import httpx2
from common.apis.edit import ClearPath, EditWindow
from data_mcp.get_data.models import Breakdown
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.search.tool import SearchPart
from mcp import MCPError
from mcp.types import REQUEST_TIMEOUT
from pydantic import BaseModel, ConfigDict, Field

from harness.cards.records.text import SearchReading, SiblingReading
from harness.pipeline.contracts import HarnessCode, chosen_part
from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import PartNotResolvedError, resolved_spec
from harness.pipeline.translation.discovery.resolution import resolve_definition
from harness.pipeline.window_copy import EDIT_ARG, read_as_stored
from harness.plan.search.alternatives import answered_part, settled_alternatives
from harness.plan.search.dataset_definition import definition_role, read_dataset_definition
from harness.plan.search.dataset_edit import described_count, described_count_block
from harness.plan.search.part_reads import count_block
from harness.plan.state.plan_slots import (
    dataset_window,
    earlier_block,
    recorded_identity,
    requested_window,
    scope_unread,
)
from harness.plan.state.slot import SessionState, Slot, view_of_dict
from harness.plan.state.standing import with_blocks
from harness.plan.terms.parties import open_party, party_role
from harness.tools.budgets import (
    budgets,
    licensed_window,
    spend,
    stated_frames,
    used,
    within,
)
from harness.tools.call import OrchestratorCall
from harness.turn.conversation.store.convert import HistoryOnlyError, canonical_in
from harness.turn.price_gate import fetched_money, lacked_prices, moved_prices, serve_part
from harness.turn.slots.budgets import pending_action
from harness.turn.slots.frames import (
    DescribedFrame,
    forget_plan_steps,
    frame_id_for,
    named_as,
    register_frames,
    variables_numbered,
)
from harness.turn.slots.keys import (
    CONVERSATION_IDS_SLOT,
    ORCHESTRATOR_ASKED_MENUS_SLOT,
    ORCHESTRATOR_COPY_BLOCKS_SLOT,
    ORCHESTRATOR_DEFINITIONS_SLOT,
    ORCHESTRATOR_FRAMES_SLOT,
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
    ORCHESTRATOR_SEARCHES_SLOT,
    ORCHESTRATOR_SPEC_WARNINGS_SLOT,
    ORCHESTRATOR_SPECS_SLOT,
    ORCHESTRATOR_UNAVAILABLE_SLOT,
)
from harness.turn.slots.units import show_money

if TYPE_CHECKING:
    from harness.tools.build import ToolContext

logger = logging.getLogger(__name__)

# The turn's completed fetches by `_fetch_key`, a fetch that served no observations kept as its
# refusal.
_FETCHES_KEY = "orchestrator:fetches"
_FETCHES_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(_FETCHES_KEY, load=view_of_dict)


class FetchFacets(BaseModel):
    """The facet axes a fetch's edit binds, each to one node; an axis left out stays as
    the dataset binds it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provenance: str | None = Field(default=None, description="Source node.")
    measurement_method: str | None = Field(default=None, description="Method node.")
    unit: str | None = Field(default=None, description="Unit node.")


class FetchSet(BaseModel):
    """What a fetch's edit sets: the members of route 5's `set`
    (`common.apis.edit.EditSet`) the model writes. A unit, a currency or party totals
    are Studio's to set, so the model's declaration carries none of their schemas. Names
    and nodes are plain text here; route 5's own constraints hold them when the fetch
    reads (`read_as_stored`), which refuses an edit outside them to correct and retry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    roles: dict[str, list[str]] | None = Field(default=None, description="Role -> place node ids.")
    open_roles: list[str] | None = Field(default=None, description="Roles listed member by member.")
    window: EditWindow | None = Field(default=None, description="The years.")
    facets: FetchFacets | None = Field(default=None, description="Facet axis -> node id.")


class FetchEdit(BaseModel):
    """An edit of the searched dataset, with the semantics of dfo-apis' route 5: `set`
    replaces the roles and facet axes it names and keeps the rest, and replaces the
    window whole; `clear` returns the roles, open roles or facet axes it names to
    unstated. The fetch reads the dataset route 5 stores for the edit
    (`read_as_stored`), which holds it to route 5's contract
    (`common.apis.edit.DatasetEdit`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    set: FetchSet | None = Field(
        default=None,
        description="What to change. Places are node ids as a search answer lists them; "
        "for a place not yet searched, search first.",
    )
    clear: list[ClearPath] | None = Field(
        default=None,
        min_length=1,
        description="Paths to unstate: roles.<role>, open_roles.<role> or facets.<axis>.",
    )


def _edit_arg(edit: FetchEdit, definition: Mapping[str, Any] | None) -> dict[str, Any]:
    """`edit` as a `get_data` call's edit, its roles keyed by the nouns a `/v2` definition uses.

    Route 5 asks for each role the edit binds to be cleared from `open_roles`, unless the edit
    replaces them whole. That is done where `definition` has the role open or could not be read,
    since clearing a role that is not open changes nothing.
    """
    stated = edit.model_dump(mode="json", by_alias=True, exclude_unset=True)
    edit_set = dict(stated.get("set") or {})
    if roles := edit_set.get("roles"):
        edit_set["roles"] = {definition_role(role): refs for role, refs in roles.items()}
    if (open_roles := edit_set.get("open_roles")) is not None:
        edit_set["open_roles"] = list(dict.fromkeys(definition_role(r) for r in open_roles))
    if edit_set:
        stated["set"] = edit_set
    cleared = [_definition_path(path) for path in stated.get("clear") or ()]
    if edit_set.get("roles") and "open_roles" not in edit_set:
        held_open = None if definition is None else set(definition.get("open_roles") or ())
        cleared += [
            f"open_roles.{role}"
            for role in edit_set["roles"]
            if held_open is None or role in held_open
        ]
    if cleared:
        stated["clear"] = list(dict.fromkeys(cleared))
    return stated


def _definition_path(path: str) -> str:
    member, name = path.split(".", 1)
    return f"{member}.{definition_role(name)}" if member in ("roles", "open_roles") else path


def fetched_spec_ids(state: SessionState) -> set[str]:
    """Every spec_id whose data this turn's fetches have, earlier segments included: those the model
    fetched and the series that served them. A refused fetch counts only where its answer is
    kept, as an empty one is.
    """
    asked = {entry["spec_id"] for entry in _FETCHES_SLOT.read(state).values()}
    frames = ORCHESTRATOR_FRAMES_SLOT.read(state).values()
    return asked | {frame["fetch_args"]["spec_id"] for frame in frames if "fetch_args" in frame}


def _spec_block(call: OrchestratorCall, spec_id: str) -> Mapping[str, Any] | None:
    """This turn's block for `spec_id`, else the one an earlier turn stored."""
    block = ORCHESTRATOR_SPECS_SLOT.read(call.state).get(spec_id)
    return block if block is not None else earlier_block(spec_id)


async def _offered_count_block(call: OrchestratorCall, spec_id: str) -> Mapping[str, Any] | None:
    """The block of `spec_id` where the newest reading offering it offers it as another count of its
    part, else `None`.

    It is the part route 4 describes, or the offering block's alternative where dfo-apis describes
    none. An earlier turn may have stored no offering block, and then only route 4 is read. The
    count is described with no words, so its block keeps the sources the offering block says its
    part was asked for.
    """
    found = _offering(_newest_first(call.state), spec_id)
    if found is None or found[1] is None:
        return None
    offering = _spec_block(call, found[1].spec_id)
    if offering is None:
        return await described_count_block(spec_id)
    counted = count_block(offering, spec_id)
    if counted is None:
        return None
    block = await described_count(spec_id, counted)
    if "_resolved_sources" in offering:
        return {**block, "_resolved_sources": offering["_resolved_sources"]}
    return block


async def _recorded_block(surface: ToolSurface | None, spec_id: str) -> Mapping[str, Any] | None:
    """The spec block dfo-apis describes `spec_id` with now, or `None` when no identity of it is on
    record.

    Raises:
        DefinitionNotResolvedError: If data-mcp or Search could not be
            reached, Search refused the definition, or there is no surface
            to ask it through.
        PartNotResolvedError: If Search answers it with anything but that
            one dataset.
    """
    recorded = recorded_identity(spec_id)
    if recorded is None:
        return None
    if surface is None:
        raise DefinitionNotResolvedError(
            "this server has no data-mcp surface to resolve it through", retryable=False
        )
    part = await resolve_definition(surface, spec_id=spec_id)
    block = resolved_spec(part, spec_id=spec_id)
    mentions = getattr(recorded, "resolved_sources", ())
    return (
        {**block, "_resolved_sources": [mention.model_dump(mode="json") for mention in mentions]}
        if mentions
        else block
    )


@dataclass(frozen=True)
class _Fetched:
    """A `fetch` result before the one rename at its return point. `series` is the spec_id a price
    default served the part through, which the result names as the part. `attach` says whether
    the result is added to the part's readings.
    """

    result: dict[str, Any]
    series: str | None = None
    attach: bool = True
    args: Mapping[str, Any] | None = None


def _copies_named(value: Any, copies: Mapping[str, str]) -> Any:
    """Name the dataset each copy over a window copies, since no surface the model reads names a
    copy.
    """
    for copied, origin in copies.items():
        value = named_as(value, copied, origin)
    return value


def _unresolved_refusal(
    spec_id: str, exc: DefinitionNotResolvedError | PartNotResolvedError
) -> dict[str, Any]:
    if isinstance(exc, DefinitionNotResolvedError) and exc.retryable:
        return {
            "spec_id": spec_id,
            "refusal": f"Search could not be reached to read {spec_id} just now ({exc}). Fetch "
            "it again, or answer without this data.",
            "code": HarnessCode.TRANSIENT_UNAVAILABLE.value,
        }
    reason = str(exc) if isinstance(exc, DefinitionNotResolvedError) else exc.fault.value
    return {
        "spec_id": spec_id,
        "refusal": f"Search no longer reads {spec_id} as one dataset ({reason}), so it cannot "
        "be fetched. Fetch a spec_id this turn's search returned, or search again.",
        "code": ToolErrorCode.DEFINITION_NOT_HELD.value,
    }


def _history_only_refusal(exc: HistoryOnlyError) -> dict[str, Any]:
    """The refusal of a dataset dfo-apis refused to import when the conversation was converted to
    `/v2` datasets.
    """
    return {
        "spec_id": exc.spec_id,
        "refusal": f"{exc.spec_id} is no longer served ({exc.refused}), so it cannot be "
        "fetched. Search again for the data.",
        "code": ToolErrorCode.DEFINITION_NOT_HELD.value,
    }


def _empty_outcome(data: dict[str, Any]) -> dict[str, Any]:
    warning = next(
        (w for w in data.get("warnings") or [] if w.get("code") == HarnessCode.EMPTY_RESULT), {}
    )
    said = f" ({warning['detail']})" if warning.get("detail") else ""
    message = (
        f"This data holds no observations for the places and period asked{said}. Fetching it "
        "again unchanged returns nothing: change the places or period, or answer without it."
    )
    return {
        "outcome": "refusal",
        "refusal": {"code": HarnessCode.EMPTY_RESULT.value, "message": message},
    }


def _breakdown_note(outcome: Mapping[str, Any]) -> dict[str, str]:
    note = outcome.get("breakdown_note")
    return {} if note is None else {"breakdown_note": note}


def _attach_fetch(
    call: OrchestratorCall,
    result: dict[str, Any],
    *,
    args: Mapping[str, Any] | None = None,
    series: str | None = None,
) -> None:
    """Add a `fetch` result to every stored reading of its spec_id, with the arguments that shape
    its frame and the scope alternatives of `series`, the series a price default served it
    through.

    A spec_id only offered, as a candidate or another count, first gains a reading from its block.
    It takes the text, skills, departures and asked parties of the newest reading offering it, this
    turn's first, and that reading's warnings when the turn has none for it. One offered as another
    count also names the count Search elected, unless it is the elected count or some reading's
    count already.
    """
    spec_id = result["spec_id"]
    state = call.state
    gain_reading(call, spec_id)
    searches = [
        SearchReading.model_validate(stored) for stored in ORCHESTRATOR_SEARCHES_SLOT.read(state)
    ]
    series_options = settled_alternatives(_spec_block(call, series)) if series else None
    ORCHESTRATOR_SEARCHES_SLOT.write(
        state,
        [
            (
                reading.with_fetch(result, args=args, series_options=series_options)
                if reading.spec_id == spec_id
                else reading
            ).model_dump(mode="json")
            for reading in searches
        ],
    )


def gain_reading(call: OrchestratorCall, spec_id: str) -> None:
    """Give `spec_id`, offered as a candidate or another count, a reading of this turn where it has
    a block and no reading yet.
    """
    state = call.state
    searches = [
        SearchReading.model_validate(stored) for stored in ORCHESTRATOR_SEARCHES_SLOT.read(state)
    ]
    newest_first = _newest_first(state)
    block = _spec_block(call, spec_id)
    found = _offering(newest_first, spec_id)
    if not block or found is None or any(r.spec_id == spec_id for r in searches):
        return
    offered, link = found
    if link is not None:
        root = _elected_count(newest_first, offered)
        elected = root == spec_id or any(
            r.spec_id == spec_id and r.other_count_of is None for r in newest_first
        )
        link = None if elected else link.model_copy(update={"spec_id": root})
    warnings = ORCHESTRATOR_SPEC_WARNINGS_SLOT.read(state).get(spec_id)
    if warnings is None:
        warnings = [w.model_dump() for w in offered.warnings_of(spec_id)]
    chosen = SearchReading.from_part(
        {**chosen_part(block, variable=offered.text), "warnings": warnings},
        skills=offered.skills,
        observed_at=datetime.now(UTC),
    )
    update: dict[str, Any] = {
        "separate": offered.separate,
        "departures": offered.departures,
        "asked_roles": offered.asked_roles,
        "open_roles": offered.open_roles,
    }
    if link is not None:
        update |= {"sibling_of": link, "counted_as": link.label}
    searches.append(chosen.model_copy(update=update))
    ORCHESTRATOR_SEARCHES_SLOT.write(state, [r.model_dump(mode="json") for r in searches])


def _choice_unsettled(call: OrchestratorCall, spec_id: str) -> dict[str, Any] | None:
    """The refusal of a `fetch` of one meaning of a name the user wrote, before they answered a
    question asked since the search offered it. `None` for any other dataset, and for one that
    has a reading.
    """
    readings = _newest_first(call.state)
    this_turn = readings[: len(ORCHESTRATOR_SEARCHES_SLOT.read(call.state))]
    menus = [r for r in this_turn if r.users_choice]
    menu = next((r for r in menus if spec_id in {c.spec_id for c in r.candidates}), None)
    if menu is None or any(r.spec_id == spec_id for r in readings):
        return None
    asked = spec_id in ORCHESTRATOR_ASKED_MENUS_SLOT.read(call.state)
    if asked and pending_action(call.state) is None:
        return None
    can_ask = used(call, "ask_user") < budgets(call)["ask_user"]
    step = (
        "ask with ask_user, these candidates as its options"
        if can_ask
        else "no question is left this turn, so end it by telling them what the name can mean"
    )
    return {
        "spec_id": spec_id,
        "refusal": f"{menu.sentence or 'A name in the question has several meanings.'} Which one "
        f"is meant is the user's choice: {step}. Only where the user's own "
        "words, now or earlier, name one, search again with that name.",
        "code": HarnessCode.CHOICE_IS_THE_USERS.value,
        "candidates": [{"spec_id": c.spec_id, "label": c.label} for c in menu.candidates],
    }


def _newest_first(state: Any) -> list[SearchReading]:
    searches = [
        SearchReading.model_validate(stored) for stored in ORCHESTRATOR_SEARCHES_SLOT.read(state)
    ]
    earlier = [
        SearchReading.model_validate(stored)
        for stored in ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("readings") or ()
    ]
    return [*reversed(searches), *reversed(earlier)]


def open_roles(part: SearchPart) -> list[str]:
    """The flow parties `part` asks to hold open. A word for one kind of flow gives its
    `PARTY_ROLES` word, and a word for a side alone its role column, so "lenders" gives
    "creditor" and "from" gives "origin".
    """
    return list(dict.fromkeys(role for word in part.open_roles or () if (role := open_party(word))))


def _offering(
    readings: Sequence[SearchReading], spec_id: str
) -> tuple[SearchReading, SiblingReading | None] | None:
    """The first of `readings` offering `spec_id`, with a `SiblingReading` link for another count
    and `None` for a candidate. Each reading's candidates and counts are read together, so the
    newest reading offering it wins.
    """
    for reading in readings:
        if any(candidate.spec_id == spec_id for candidate in reading.candidates):
            return reading, None
        if reading.spec_id is None:
            continue
        label = next(
            (offer.label for offer in reading.alternatives if offer.spec_id == spec_id), None
        )
        if label is not None:
            return reading, SiblingReading(spec_id=reading.spec_id, axis="what", label=label)
    return None


def _elected_count(readings: Sequence[SearchReading], offering: SearchReading) -> str:
    """The spec_id of the count Search elected for the part `offering` reads. A stored reading can
    name another count in place of the elected one, so the links are followed back to a reading
    that is no other count. A link that loops or leaves `readings` ends at the last spec_id
    named.
    """
    assert offering.spec_id is not None
    current, seen = offering, {offering.spec_id}
    while (previous := current.other_count_of) is not None and previous not in seen:
        seen.add(previous)
        found = next((r for r in readings if r.spec_id == previous), None)
        if found is None:
            return previous
        current = found
    assert current.spec_id is not None
    return current.spec_id


def asked_roles(part: SearchPart) -> list[str]:
    """The flow parties `part` asks for, as `PARTY_ROLES` words."""
    words = [entity.role for entity in part.entities or () if entity.role]
    words += part.open_roles or []
    return list(dict.fromkeys(role for word in words if (role := party_role(word))))


def _fetch_key(args: Mapping[str, Any], *, definition: Mapping[str, Any] | None) -> str:
    """A canonical JSON key of what a `get_data` call retrieves. The identity with the edit applied
    replaces the spec_id, so two spec_ids whose identities agree once edited share a key. A spec
    with no definition on record keys on its spec_id.
    """
    if definition is None:
        return json.dumps(args, sort_keys=True)
    retrieved = {key: value for key, value in args.items() if key not in ("spec_id", EDIT_ARG)}
    identity = _edited(definition, args.get(EDIT_ARG) or {})
    return json.dumps({**retrieved, "identity": identity}, sort_keys=True)


def _edited(definition: Mapping[str, Any], edit: Mapping[str, Any]) -> dict[str, Any]:
    """`definition` as route 5 edits it: `roles` and `facets` merge by key, every other member set
    is replaced whole, and each cleared path is unstated.
    """
    edited = dict(definition)
    for member, value in (edit.get("set") or {}).items():
        if member in ("roles", "facets"):
            edited[member] = {**(definition.get(member) or {}), **value}
        else:
            edited[member] = value
    for path in edit.get("clear") or ():
        member, name = str(path).split(".", 1)
        if member == "open_roles":
            edited[member] = [role for role in edited.get(member) or () if role != name]
        else:
            edited[member] = {k: v for k, v in (edited.get(member) or {}).items() if k != name}
    return edited


def _states_years(definition: Mapping[str, Any]) -> bool:
    window = definition.get("window")
    return isinstance(window, Mapping) and window.get("kind") == "range"


def build_fetch(ctx: ToolContext) -> FunctionType:
    executor, definition_surface, stated_scope, deciding = (
        ctx.executor,
        ctx.definition_surface,
        ctx.stated_scope,
        ctx.deciding,
    )

    async def _fetch_once(  # noqa: PLR0911 -- one distinct refusal per way a fetch fails
        spec_id: str,
        call: OrchestratorCall,
        edit: FetchEdit | None,
        stat_vars: Literal["sum", "separate"] | None,
        breakdown: Breakdown | None,
    ) -> _Fetched:
        unavailable = ORCHESTRATOR_UNAVAILABLE_SLOT.read(call.state).get(spec_id)
        if unavailable is not None:
            return _Fetched(
                {
                    "spec_id": spec_id,
                    "refusal": f"This data was refused earlier this turn: {unavailable} Fetching "
                    "it again, with or without that option, does not answer the part that "
                    "needed it.",
                    "code": ToolErrorCode.CAPABILITY_UNAVAILABLE.value,
                },
                attach=False,
            )
        spent = spend(call, "fetch")
        if spent:
            return _Fetched(spent, attach=False)
        # Kept on the reading, so a chip fetches the switched reading the same way.
        shaped: dict[str, Any] = {}
        if edit is not None:
            shaped["edit"] = edit.model_dump(mode="json", by_alias=True, exclude_unset=True)
        if stat_vars is not None:
            shaped["stat_vars"] = stat_vars
        if breakdown is not None:
            shaped["breakdown"] = breakdown.model_dump()
        args: dict[str, Any] = {"spec_id": spec_id}
        block = _spec_block(call, spec_id)
        if block is None:
            block = await _offered_count_block(call, spec_id)
            if block is None:
                try:
                    block = await _recorded_block(definition_surface, spec_id)
                except (DefinitionNotResolvedError, PartNotResolvedError) as exc:
                    logger.warning("fetch: no block for %s on record: %s", spec_id, exc)
                    return _Fetched(_unresolved_refusal(spec_id, exc), attach=False)
            if block is not None:
                ORCHESTRATOR_SPECS_SLOT.write(
                    call.state,
                    with_blocks(ORCHESTRATOR_SPECS_SLOT.read(call.state), {spec_id: block}),
                )
        definition = (
            await read_dataset_definition(spec_id)
            if block is not None and answered_part(block) is not None
            else None
        )
        if definition is not None:
            ORCHESTRATOR_DEFINITIONS_SLOT.write(
                call.state, {**ORCHESTRATOR_DEFINITIONS_SLOT.read(call.state), spec_id: definition}
            )
        window_note: dict[str, str] = {}
        years_asked = _states_years(definition or {})
        if edit is not None:
            # Route 5 applies the edit whatever is read here, so a failed read only leaves an edit
            # unchecked.
            held = definition if definition is not None else await read_dataset_definition(spec_id)
            stated = _edit_arg(edit, held)
            # The definition's window is sent as it stands. Only a window the model wrote is held to
            # the turn's licence.
            window = requested_window((stated.get("set") or {}).get("window"))
            if window is not None:
                licensed, note = await licensed_window(call, window, block, stated_scope)
                if licensed != window:
                    stated["set"] = {**stated["set"], "window": dataset_window(licensed)}
                    shaped["edit"] = {**shaped["edit"], "set": stated["set"]}
                window_note = {"window_note": note} if note else {}
            # An edit that leaves the definition as it stands reads the dataset itself.
            if held is None or _edited(held, stated) != held:
                args[EDIT_ARG] = stated
            years_asked = _states_years(_edited(held or {}, stated))
        if stat_vars is not None:
            args["stat_vars"] = stat_vars
        if breakdown is not None:
            args["breakdown"] = breakdown.model_dump()

        def answered_earlier(key: str) -> _Fetched | None:
            earlier = _FETCHES_SLOT.read(call.state).get(key)
            if earlier is None:
                return None
            # A plan may have returned these frames since. Handed out by this fetch, they come from
            # no plan step.
            forget_plan_steps(call.state, earlier.get("frames") or ())
            frames = ORCHESTRATOR_FRAMES_SLOT.read(call.state)
            # A replayed refusal names this fetch's unit.
            kept = {k: v for k, v in earlier.items() if k != "unit_served"}
            found = (
                {**kept, "spec_id": spec_id, "same_data_as": earlier["spec_id"]}
                if earlier.get("refusal")
                else {
                    "spec_id": spec_id,
                    "summary": earlier["summary"],
                    **_breakdown_note(earlier),
                    "frames": [{"frame": f, "view": frames[f]["view"]} for f in earlier["frames"]],
                    "same_data_as": earlier["spec_id"],
                    **window_note,
                }
            )
            return _Fetched(found, args=shaped)

        # The price gate reads the decision on the part's prices before anything else, so `get_data`
        # gets the part as asked or the series that serves it in the unit decided.

        def key_of(sent: Mapping[str, Any], key_block: Mapping[str, Any] | None) -> str:
            held = definition if key_block is not None and key_block is block else None
            return _fetch_key(sent, definition=held)

        def read_earlier(sent: dict[str, Any], key_block: Mapping[str, Any] | None) -> Any:
            return answered_earlier(key_of(sent, key_block))

        # Each copy a read was answered from, and the dataset its frames are named as.
        copies: dict[str, str] = {}

        async def stored(read: dict[str, Any]) -> dict[str, Any]:
            return await executor(tool="get_data", args=read)

        async def get_data(sent: dict[str, Any], seconds: float | None) -> dict[str, Any]:
            data, copied = await within(read_as_stored(sent, stored), seconds)
            if copied is not None:
                copies[copied.spec_id] = sent["spec_id"]
                # Kept so a card drawn on the copy can read its definition and offer its changes.
                ORCHESTRATOR_DEFINITIONS_SLOT.write(
                    call.state,
                    {
                        **ORCHESTRATOR_DEFINITIONS_SLOT.read(call.state),
                        copied.spec_id: copied.identity,
                    },
                )
                if copied.block is not None:
                    ORCHESTRATOR_COPY_BLOCKS_SLOT.write(
                        call.state,
                        {
                            **ORCHESTRATOR_COPY_BLOCKS_SLOT.read(call.state),
                            copied.spec_id: scope_unread(copied.block),
                        },
                    )
            return data

        gated = await serve_part(
            call.state,
            part=spec_id,
            block=block,
            args=args,
            surface=definition_surface,
            get_data=get_data,
            block_of=lambda wanted: _spec_block(call, wanted),
            deciding=deciding,
            turn=call.turn_id,
            answered_earlier=read_earlier,
        )
        served_entry = gated.entry
        if gated.refusal is not None:
            return _Fetched(gated.refusal)
        if gated.replayed is not None:
            replayed: _Fetched = gated.replayed
            return replace(
                replayed,
                result={**replayed.result, **served_entry},
                series=gated.served.spec_id if gated.served is not None else None,
            )
        args = gated.args
        key = key_of(args, gated.key_block)
        named = gated.served.spec_id if gated.served is not None else None
        if gated.error is not None:
            exc = gated.error
            if not isinstance(
                exc, MCPError | httpx2.TransportError | ToolSurfaceUnavailableError | TimeoutError
            ):
                raise exc
            logger.warning("fetch: get_data(%s) did not complete: %s", spec_id, exc, exc_info=exc)
            refused: dict[str, Any]
            if isinstance(exc, TimeoutError) or (
                isinstance(exc, MCPError) and exc.error.code == REQUEST_TIMEOUT
            ):
                refused = {
                    "spec_id": spec_id,
                    "refusal": "get_data ran past its deadline. Do not repeat the same "
                    "fetch unchanged: narrow it, or answer without this data.",
                    "code": HarnessCode.DEADLINE_EXCEEDED.value,
                }
            elif isinstance(exc, ToolSurfaceUnavailableError) and not exc.retryable:
                refused = {
                    "spec_id": spec_id,
                    "refusal": "get_data is not available on this server. Answer without "
                    "this data.",
                    "code": HarnessCode.TOOL_NOT_CONFIGURED.value,
                }
            else:
                refused = {
                    "spec_id": spec_id,
                    "refusal": "get_data could not reach data-mcp just now. Fetch it "
                    "again, or answer without this data.",
                    "code": HarnessCode.TRANSIENT_UNAVAILABLE.value,
                }
            return _Fetched({**refused, **served_entry})
        data = gated.data
        assert data is not None
        if data.get("outcome") == "ok" and data.get("rows") == 0:
            data = _empty_outcome(data)
        if data.get("outcome") != "ok":
            refusal = data.get("refusal") or {}
            refused = {
                "spec_id": spec_id,
                "refusal": refusal.get("message")
                or "get_data refused this fetch and gave no reason.",
                "code": refusal.get("code"),
            }
            refused.update({k: refusal[k] for k in ("retry_mode", "fix") if refusal.get(k)})
            refused.update(served_entry)
            if refused["code"] == ToolErrorCode.CAPABILITY_UNAVAILABLE.value:
                ORCHESTRATOR_UNAVAILABLE_SLOT.write(
                    call.state,
                    {
                        **ORCHESTRATOR_UNAVAILABLE_SLOT.read(call.state),
                        spec_id: refused["refusal"],
                    },
                )
            elif refused["code"] == HarnessCode.EMPTY_RESULT:
                _FETCHES_SLOT.write(
                    call.state,
                    {
                        **_FETCHES_SLOT.read(call.state),
                        key: refused,
                    },
                )
            return _Fetched(_copies_named(refused, copies), series=named)
        described: list[DescribedFrame] = []
        held_values: dict[str, dict[str, str]] = {}
        unavailable: list[str] = []
        for ref, store_ref in stated_frames(data):
            view = await executor(tool="describe_frame", args={"frame_ref": ref})
            if view.get("outcome") == "ok":
                # The view the turn keeps names each variable by number, as the result does.
                numbered, variables = variables_numbered(view.get("view") or {})
                shown = _copies_named(numbered, copies)
                shown = named_as(shown, named, spec_id) if named else shown
                described.append((ref, shown, store_ref))
                held_values[frame_id_for(ref)] = variables
            else:
                unavailable.append((view.get("refusal") or {}).get("message") or "not described")
        found: dict[str, Any] = {
            "spec_id": spec_id,
            "summary": data.get("summary"),
            **_breakdown_note(data),
            "frames": register_frames(
                call.state,
                described,
                fetch_args=args,
                years_asked=years_asked,
                held_values=held_values,
                part=spec_id,
            ),
            **window_note,
            **served_entry,
        }
        if described:
            money = fetched_money(call.state, gated, spec_id, block)
            if said := [
                *lacked_prices(call.state, money),
                *moved_prices(call.state, money)[:1],
            ]:
                found["prices_note"] = " ".join(said)
            show_money(call.state, money)
        if unavailable:
            found["frames_unavailable"] = unavailable
        else:
            fetches = dict(_FETCHES_SLOT.read(call.state))
            fetches[key] = {
                "spec_id": spec_id,
                "summary": found["summary"],
                **_breakdown_note(found),
                "frames": [entry["frame"] for entry in found["frames"]],
            }
            _FETCHES_SLOT.write(call.state, fetches)
        return _Fetched(_copies_named(found, copies), series=named, args=shaped)

    async def fetch(
        spec_id: str,
        call: OrchestratorCall,
        edit: FetchEdit | None = None,
        stat_vars: Literal["sum", "separate"] | None = None,
        breakdown: Breakdown | None = None,
    ) -> dict[str, Any]:
        """Retrieve the data behind a spec_id a search returned.

        Reads the dataset as stored, one series per indicator. An `edit` reads
        a copy of the dataset with other places, years or facets: `set` replaces
        the roles and facet axes it names and keeps the rest, and replaces the
        window whole; `clear` unstates the paths it names. Places are node ids
        as a search answer lists them, so the same data for a place not yet
        searched is a search first. A `stat_vars` "sum" or a
        `breakdown` is computed from the dataset, which can take up to a minute the
        first time.

        Returns a one-line summary and the frames the data landed in, each
        with an id to chart and a view listing its dimensions and their values,
        a `breakdown_note` when a `breakdown` has one group, saying whether the
        code system or only this data has nothing below it, a `window_note`
        when the window's `include` asked for years the user's words do not,
        which were left out, and `unit_served`, naming the unit served when the
        harness chose the prices; or
        a refusal with its `code` and reason, and the platform's
        `retry_mode` and `fix` (its details and the values to change to) when
        it gave them. The code `capability_unavailable` means this deployment
        cannot do what the call asked; `empty_result` means the data holds no
        observations for the places and period asked; `unit_not_served` means
        this conversation keeps the data in one unit, and the edit names another
        or the data could not be fetched in it, as the reason says; `choice_is_the_users` means the user has
        to say which of the `candidates` they mean. A fetch of the same data
        as an earlier fetch this turn returns that fetch's result, with
        `same_data_as` naming its spec_id.
        """
        # The id may be one the conversation had before its conversion, which fetches the `/v2`
        # dataset it became.
        try:
            spec_id = canonical_in(CONVERSATION_IDS_SLOT.read(call.state), spec_id)
        except HistoryOnlyError as exc:
            return _history_only_refusal(exc)
        if (unsettled := _choice_unsettled(call, spec_id)) is not None:
            return unsettled
        fetched = await _fetch_once(spec_id, call, edit, stat_vars, breakdown)
        # The one point a fetch returns. No surface the model reads names a default's series, so
        # every mention of it names the part.
        result = (
            named_as(fetched.result, fetched.series, spec_id)
            if fetched.series is not None
            else fetched.result
        )
        if fetched.attach:
            _attach_fetch(
                call,
                result,
                args=fetched.args,
                series=fetched.series if fetched.series != spec_id else None,
            )
        return result

    return fetch
