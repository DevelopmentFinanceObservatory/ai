"""The reads and swaps a card change and an edit share: the part read, the drawn readings, the basis and year moves, and the card swap."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, get_args

from common.apis.edit import EditSet, EditWindow

from harness.cards.charts.cuts import CardRecord
from harness.cards.charts.facts import ChartType
from harness.cards.frames.provenance import ProvenanceStore
from harness.cards.records.text import TURN_CARD_RUNS, SearchReading, held_back_line
from harness.cards.units.card import (
    CARD_UNIT_KEY,
    ConversationBlocks,
    ScopeYears,
    SummedFrame,
    UnitCard,
    encoded,
    stored_block,
    unit_card,
)
from harness.cards.units.changes import (
    basis_window,
    card_changes,
    card_unit_change,
    drawn_window,
    facets_held,
    kept_card,
    scope_needs_years,
    years_held,
)
from harness.cards.units.moves import ChangeMove, UnitMove
from harness.cards.units.series import Served, default_entry
from harness.cards.units.switch import UnitResubmitted, scope_years
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.surface.context import current_conversation_id
from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import PartNotResolvedError, resolved_spec
from harness.pipeline.translation.discovery.resolution import resolve_definition
from harness.plan.search.dataset_definition import definition_role
from harness.plan.search.envelope import with_origin_showing_keys
from harness.plan.search.scope_choices import mark_planner_axes
from harness.plan.state.plan_slots import WindowedPin
from harness.studio.edit.events import CardSwap, EditClosed, EditEvent, SwapLanded
from harness.studio.translate.fatal import failure_detail
from harness.studio.translate.recording import RecordingExecutor
from harness.turn.conversation.digest import (
    PLAN_LINK_KEY,
    REPLACED_CARD_KEY,
    block_title,
    card_runs,
    digest_entry,
    keep_card_record,
    turn_component_entry,
)
from harness.turn.conversation.state import ConversationState, block_index, replace_block
from harness.turn.slots.keys import ORCHESTRATOR_SEARCHES_SLOT
from harness.turn.slots.searches import store_search
from harness.wire.frames import ActivityStep, StepProduced, StepStatus, component_created
from harness.wire.units import UnitChoice, WindowChange

logger = logging.getLogger(__name__)
# The component types `harness.cards.charts.intent` decides: each draws a chart of a frame.
CHART_TYPES: frozenset[ChartType] = frozenset(get_args(ChartType.__value__))


# The key of a card's digest entry naming the `get_data` arguments that draw
# a card drawing route 5's copy of its spec, which the model reads, so a follow-up
# fetch draws what the card shows.
FETCHED_KEY = "fetched_with"

# The key of a card's digest entry naming the unit the part its
# `FETCHED_KEY` names is served in, where the card was drawn on a series a
# fetch served by default: as `fetch`'s `unit_served` says it.
UNIT_SERVED_KEY = "unit_served"

# The key of the digest entry of a card on a sum naming the analysis step that
# made its frame from that fetch, with the arguments it was called with
# besides the frame, which the model reads beside `FETCHED_KEY`.
SUMMED_KEY = "summed_with"
# The step and closing sentence of a retrieval that holds no figures for the
# years or places asked.
NO_DATA = "The data holds no figures for that choice."
# The step and closing sentence of a sum that could not be worked out again
# over the new data: analysis-mcp unreachable, or its answer or the
# retrieval's lineage unread.
SUM_UNREAD = "The total for that choice could not be worked out."

# The analysis-mcp tool a card on a sum is summed again by.
_AGGREGATE = "aggregate"


@dataclass(frozen=True)
class Read:
    """What a change reads its data as: the spec whose Search block the card reads
    (`spec_id`), the dataset `get_data` reads (`dataset`, `None` for that spec) under
    `edit`, route 5's `set` and `clear` of it (`EDIT_ARG`, `None` for none), the
    Search blocks and readings it adds to the turn, and its words for the step label
    and the record ("in constant 2023 US dollars", "for 2010 to 2024"). `copy` is the
    dataset route 5 stored for the edit, with its definition, once the gate read it
    (`harness.pipeline.window_copy.read_as_stored`)."""

    spec_id: str
    edit: dict[str, Any] | None
    specs: dict[str, Any]
    readings: list[dict[str, Any]]
    phrase: str
    dataset: str | None = None
    copy: WindowedPin | None = None
    # For a card drawn on a series a fetch served by default, the part it
    # stood for and the unit it is served in, which name the change in the
    # series' place (`DefaultedPart`), and the series the change fetches
    # (`harness.cards.units.series.series_args`).
    part: DefaultedPart | None = None
    served: Served | None = None


@dataclass(frozen=True)
class DefaultedPart:
    """The part a card's series stood for, `spec_id`, its `unit_served`
    entry as `fetch` gives one, and the facets the part is fetched over,
    the series' link's (`harness.cards.units.series.Served.link`), `None` for
    none."""

    spec_id: str
    unit_served: dict[str, Any]
    facets: dict[str, Any] | None = None


def default_of(
    conversation: ConversationState, spec_id: str
) -> tuple[Mapping[str, Any], dict[str, Any], UnitChoice] | None:
    """The newest link of `spec_id`, a series a fetch or a card change served
    by default (`ConversationState.unit_defaults`), the block of the part it
    names, and the unit it serves the part in; `None` for any other spec, or
    one whose part the conversation does not hold."""
    links = conversation.unit_defaults().get(spec_id)
    if not links:
        return None
    link = links[-1]
    part_block = ConversationBlocks(conversation.turn.specs, conversation.turns, None).get(
        link["part"]
    )
    if part_block is None or not link.get("unit"):
        logger.warning("card: the part of default series %s is not held", spec_id)
        return None
    return link, dict(part_block), UnitChoice.model_validate(link["unit"])


def _defaulted_part(conversation: ConversationState, spec_id: str) -> DefaultedPart | None:
    """The part a card on `spec_id`, a series a fetch served by default,
    names, served in the series' unit (`default_of`); `None` for any other."""
    held = default_of(conversation, spec_id)
    if held is None:
        return None
    link, part_block, unit = held
    facets = link.get("facets")
    return DefaultedPart(
        link["part"],
        default_entry(part_block, unit, currencies=conversation.held_currencies()),
        dict(facets) if facets else None,
    )


async def summed_again(  # noqa: PLR0911 -- one sentence per way the sum fails
    surface: ToolSurface,
    provenance: ProvenanceStore | None,
    total: SummedFrame,
    fetched: Mapping[str, Any],
) -> tuple[dict[str, str], SummedFrame] | str:
    """The sum `total` over the retrieval `fetched` gave: analysis-mcp's
    `aggregate` called with the parameters `total` recorded and the
    retrieval's frame, as the store holds it (`store_refs`), in place of the
    one it read. Its frame comes back with the sum it is, and its lineage is
    written into `provenance` as the new retrieval's, with the count of
    StatVars the old sum's lineage holds. Otherwise the sentence the change
    ends on: no figures for a sum with no rows, else `SUM_UNREAD`, or the
    sentence for the code `aggregate` refused with."""
    refs = fetched.get("store_refs") or fetched.get("frame_refs") or []
    root = refs[0] if refs and isinstance(refs[0], Mapping) else {}
    root_pair = (root.get("spec_id"), root.get("content_version"))
    shown = (fetched.get("frame_refs") or [{}])[0]
    served = (shown.get("spec_id"), shown.get("content_version"))
    if not all(isinstance(part, str) and part for part in (*root_pair, *served)):
        return SUM_UNREAD
    try:
        answer = await surface.call_tool(
            op=_AGGREGATE, arguments={**total.parameters, "frame_ref": dict(root)}
        )
    except ToolSurfaceUnavailableError as exc:
        logger.warning("a card's sum was not worked out again: %s", exc)
        return SUM_UNREAD
    result = answer.structured_content or {}
    if answer.is_error:
        logger.info("a card's sum was refused (%s): %s", result.get("code"), result.get("message"))
        return failure_detail(result)
    spec_id, content_version = result.get("spec_id"), result.get("content_version")
    if not isinstance(spec_id, str) or not isinstance(content_version, str):
        return SUM_UNREAD
    if result.get("rows") == 0:
        return NO_DATA
    if provenance is not None:
        conversation = current_conversation_id.get()
        old_spec_id, old_content_version = total.frame
        linked = provenance.alias(
            conversation=conversation,
            spec_id=spec_id,
            content_version=content_version,
            sources=[(str(root_pair[0]), str(root_pair[1]))],
            stat_var_count=provenance.stat_var_count(
                conversation=conversation,
                spec_id=old_spec_id,
                content_version=old_content_version,
            ),
        )
        if not linked:
            return SUM_UNREAD
    summed = SummedFrame(
        frame=(spec_id, content_version),
        root=(str(root_pair[0]), str(root_pair[1])),
        served=(str(served[0]), str(served[1])),
        parameters=dict(total.parameters),
    )
    return {"spec_id": spec_id, "content_version": content_version}, summed


def drawn_period(described: Mapping[str, Any]) -> str | None:
    """The period a stat card's stored revision draws, as its resolved payload
    (`describe_component`'s `resolved_payload`) states it: `2022`, `2022-06` or
    `2022-06-15`; `None` for any other card, or a read that carried none."""
    envelope = described.get("resolved_payload")
    drawn = envelope.get("component") if isinstance(envelope, Mapping) else None
    if not isinstance(drawn, Mapping) or drawn.get("type") != "stat_card":
        return None
    period = drawn.get("period")
    return period if isinstance(period, str) else None


def basis_move(
    move: UnitMove | ChangeMove,
    stored: Mapping[str, Any],
    conversation: ConversationState,
    *,
    drawn: str | None,
) -> tuple[UnitMove | ChangeMove, int | None]:
    """`move` with its fetch widened to the periods the change of a key number
    stored as `stored` compares (`harness.cards.units.changes.basis_window`), and the
    year the card draws, which its redraw must still draw; `move` as given and
    `None` for any other move. A key number shows one year, so a change of its
    years or places fetches that year alone, and its change would have no
    earlier period to compare.

    Only a key number drawn at a year (`drawn`, the period its stored revision
    draws) widens: a month's or a day's is fetched by its year, which draws the
    latest month or day the new year holds, not the one stored. A key number on a
    sum (`UnitCard.total`) does not, since its members can differ from year to
    year and its change would compare unlike totals. The fetch widens only where
    it binds every facet the card was drawn with (`harness.cards.units.changes.facets_held`),
    and, for a series a fetch served by default, where the default's link binds
    them (`default_of`), so the data API elects no other over the wider years."""
    if not isinstance(move, ChangeMove) or not move.card.single or move.card.total is not None:
        return move, None
    definition = conversation.held_definition(move.edit.base)
    edit_set = move.edit.set or EditSet()
    # A change of places reads route 7's edit of the dataset pinned to the drawn year,
    # whose window the edit leaves as it stands.
    drawn_year = drawn_window(move.card, definition)
    window = edit_set.window or (
        EditWindow.model_validate(drawn_year) if drawn_year is not None else None
    )
    if (
        stored.get("type") != "stat_card"
        or not isinstance(stored.get("change"), Mapping)
        or window is None
        or not isinstance(drawn_at := window.to, int)
        or not isinstance(window.from_, int)
        or drawn is None
        or not (len(drawn) == 4 and drawn.isdigit())
    ):
        return move, None
    block = stored_block(conversation.turn.specs, conversation.turns, move.card.spec_id)
    if not facets_held(move.card, definition):
        return move, None
    if (held := default_of(conversation, move.card.spec_id)) is not None and not set(
        move.card.facets or {}
    ) <= set(held[0].get("facets") or {}):
        return move, None
    offered = move.offer.window
    years = years_held(block) if block is not None else None
    first_year = offered.first_year if offered is not None else years[0] if years else None
    widened = basis_window(
        {"start_year": window.from_, "end_year": drawn_at},
        stored,
        years_moved=isinstance(move.change, WindowChange),
        first_year=first_year,
    )
    wider = window.model_copy(update={"from_": widened["start_year"]})
    edit = move.edit.model_copy(update={"set": edit_set.model_copy(update={"window": wider})})
    return replace(move, edit=edit), drawn_at


async def with_years(
    surface: ToolSurface, conversation: ConversationState, card: UnitCard, read: Read
) -> UnitCard:
    """`card` with the years its spec holds over the places its copy binds, when its
    copy binds other places than the spec's block and the card holds none for them.

    They are the years route 4 stated for the copy the change read (`read.copy`) where
    that copy is the card's spec with those places set and nothing else changed, by the
    spec's definition on record (`_scope_copy`) or else by the edit the copy was stored
    for (`_placed_copy`), so the change's one route 5 edit serves both. Otherwise Search is
    read for them (`harness.cards.units.switch.scope_years`): one route 5 edit of the
    card's spec setting those places as its roles, described on route 4. A read that
    fails leaves the card with no years, and it offers none
    (`harness.cards.units.changes.card_changes`)."""
    block = read.specs.get(read.spec_id) or stored_block(
        conversation.turn.specs, conversation.turns, read.spec_id
    )
    if block is None:
        return card
    entities = scope_needs_years(card, block)
    if entities is None:
        return replace(card, years=None)
    held = card.years
    if (
        held is not None
        and held.spec_id == card.spec_id
        and {r: sorted(v) for r, v in held.entities.items()}
        == {r: sorted(v) for r, v in entities.items()}
    ):
        return card
    copy = _scope_copy(
        read.copy, conversation.held_definition(card.spec_id), entities
    ) or _placed_copy(read.copy, read.edit, card.spec_id, entities)
    if copy is not None and copy.block is not None:
        held_years = years_held(copy.block)
        years = (
            (held_years[0], held_years[1], tuple(held_years[2])) if held_years is not None else None
        )
    else:
        years = await scope_years(surface, base=card.spec_id, roles=entities)
    if years is None:
        return replace(card, years=None)
    first, last, gaps = years
    return replace(
        card,
        years=ScopeYears(
            spec_id=card.spec_id, entities=entities, first=first, last=last, gaps=gaps
        ),
    )


def _scope_copy(
    copy: WindowedPin | None,
    definition: Mapping[str, Any] | None,
    entities: Mapping[str, list[str]],
) -> WindowedPin | None:
    """`copy` where its definition is `definition`, the card's spec's, with the places
    `entities` set on its roles and nothing else changed: the dataset route 5 stores for
    the edit `scope_years` would post, since route 5 names a dataset by its definition.
    `None` for any other copy, or with no definition on record."""
    if copy is None or definition is None:
        return None
    roles = {
        **{definition_role(r): sorted(refs) for r, refs in (definition.get("roles") or {}).items()},
        **{definition_role(r): sorted(refs) for r, refs in entities.items()},
    }
    stored = dict(copy.identity)
    stored_roles = {
        definition_role(r): sorted(refs) for r, refs in (stored.pop("roles", None) or {}).items()
    }
    expected = {k: v for k, v in definition.items() if k != "roles"}
    return copy if stored == expected and stored_roles == roles else None


def _placed_copy(
    copy: WindowedPin | None,
    edit: Mapping[str, Any] | None,
    base: str,
    entities: Mapping[str, list[str]],
) -> WindowedPin | None:
    """`copy` where route 5 stored it for `edit`, an edit of `base` (`EDIT_ARG`) that
    sets the places on roles and the facets the card was drawn in and nothing else, and
    it binds the places `entities` on each of their roles: the dataset `scope_years`
    would post for, read with no definition of `base` on record. `None` otherwise."""
    if copy is None or copy.windowed_from != base or not edit:
        return None
    edit_set = edit.get("set")
    if set(edit) != {"set"} or not isinstance(edit_set, Mapping):
        return None
    if "roles" not in edit_set or set(edit_set) - {"roles", "facets"}:
        return None
    bound = {
        definition_role(r): sorted(refs) for r, refs in (copy.identity.get("roles") or {}).items()
    }
    return (
        copy
        if all(bound.get(definition_role(r)) == sorted(refs) for r, refs in entities.items())
        else None
    )


def carried_edit(drawn: Mapping[str, Any]) -> dict[str, Any] | None:
    """The route 5 `set` (`EDIT_ARG`) that reads another dataset under the places, the
    roles left open and the window `drawn`, the `/v2` definition of the copy a card
    draws, states: each replaces its member of the other dataset's definition, the
    places role by role. `None` where it states none of them."""
    edit_set = {
        member: drawn[member]
        for member in ("roles", "open_roles", "window")
        if drawn.get(member) is not None
    }
    return {"set": edit_set} if edit_set else None


def _places_edit(card: UnitCard) -> dict[str, Any] | None:
    """The route 5 `set` (`EDIT_ARG`) binding the places `card` draws, each role under
    its `/v2` definition noun; `None` where the card states none."""
    if not card.places:
        return None
    roles = {definition_role(role): list(refs) for role, refs in card.places.items()}
    return {"set": {"roles": roles}}


def read_again(move: UnitMove, resubmitted: UnitResubmitted) -> list[dict[str, Any]]:
    """The readings, as JSON, of the part Search answered for the card's spec
    in the new unit, named and asked as the reading it replaces."""
    reading = move.reading
    return _part_readings(
        resubmitted.part,
        reading=reading,
        variable=(reading.text if reading is not None else None) or move.title,
    )


# How long the read again of a changed card's retrieval may take. The card has
# landed, and the read only adds a reading to the turn's record, so it must not
# hold the turn open for long.
DRAWN_READ_DEADLINE_S = 10.0


async def drawn_readings(
    surface: ToolSurface,
    *,
    spec_id: str,
    origin: Mapping[str, Any],
    reading: Callable[[], SearchReading | None],
    variable: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """The readings, as JSON, and the block of the part Search answers for the
    retrieval a changed card drew, the stored dataset `spec_id`: one
    `resolve_definition` call within `DRAWN_READ_DEADLINE_S` describing it (route 4's
    `{"base": spec_id}`), its part read as `_part_readings` reads one, named `variable`
    and asked as `reading` gives. The block keeps the rows of `origin`'s search, the
    block of the card's own spec, that still name the parties the drawn part binds
    (`harness.plan.search.envelope.with_origin_showing_keys`). `None`, with a warning
    naming `spec_id` and the reason, when Search refuses it, cannot answer in time, or
    answers a part that is not `definite` under `spec_id` (`resolved_spec`), or when
    anything else raises: the card has landed, so no fault here fails the turn."""
    try:
        async with asyncio.timeout(DRAWN_READ_DEADLINE_S):
            part = await resolve_definition(surface, spec_id=spec_id)
        resolved = resolved_spec(part, spec_id=spec_id)
        block = with_origin_showing_keys(resolved, origin=origin)
        return _part_readings(part, reading=reading(), variable=variable), block
    except TimeoutError:
        logger.warning(
            "the retrieval %s a changed card drew was not read again within %s s; "
            "the turn records no reading of it",
            spec_id,
            DRAWN_READ_DEADLINE_S,
        )
    except DefinitionNotResolvedError as exc:
        logger.warning(
            "the retrieval %s a changed card drew was not read again (code=%s, retryable=%s): "
            "%s; the turn records no reading of it",
            spec_id,
            exc.code,
            exc.retryable,
            exc,
        )
    except PartNotResolvedError as exc:
        logger.warning(
            "Search answered the retrieval %s a changed card drew as %s (spec_id %s); "
            "the turn records no reading of it",
            spec_id,
            exc.fault.value,
            exc.answered,
        )
    except Exception:
        logger.warning(
            "the retrieval %s a changed card drew was not read again; "
            "the turn records no reading of it",
            spec_id,
            exc_info=True,
        )
    return None


def _part_readings(
    part: Mapping[str, Any], *, reading: SearchReading | None, variable: str
) -> list[dict[str, Any]]:
    """The readings, as JSON, of `part`, a part Search answered, named
    `variable` and asked as `reading` was, when given."""
    digest = answer_digest({"parts": [dict(part)]}, skill_descriptions={})
    for read in digest.get("part_digests") or ():
        read["variable"] = variable
    if reading is not None:
        mark_planner_axes(digest, reading.planner_axes)
    state: dict[str, Any] = {}
    store_search(
        state,
        digest,
        asked=[reading.asked_roles] if reading is not None else (),
        held_open=[reading.open_roles] if reading is not None else (),
    )
    return list(ORCHESTRATOR_SEARCHES_SLOT.read(state))


def swapped(
    recorder: RecordingExecutor,
    conversation: ConversationState,
    *,
    component: dict[str, Any],
    old_component_id: str,
    step_id: str,
    step_label: str,
    closed: EditClosed,
    specs: Mapping[str, Any] | None = None,
    also: Callable[[ConversationState], None] | None = None,
    rewrite: Callable[[str, str], str | None] | None = None,
    unit: bool = False,
    places: bool = False,
    gone: tuple[ActivityStep, EditClosed] | None = None,
    reframed: bool = False,
    card: UnitCard | None = None,
    intent: Mapping[str, Any] | None = None,
    closes: bool = True,
    landed: asyncio.Future[SwapLanded] | None = None,
    fetched: Mapping[str, Any] | None = None,
    unit_served: Mapping[str, Any] | None = None,
    cut: bool | None = None,
    record: CardRecord,
) -> CardSwap:
    """The swap of `component`, a card written to take card
    `old_component_id`'s slot, ending the edit on `closed`: the step
    `step_id`, labelled `step_label`, that produced it, its
    `component.created` naming that step, and the write that swaps it in,
    with its digest entry, turn line and write token. The entry of a card
    that took the slot names the old card (`REPLACED_CARD_KEY`), as its
    `component.created` does in `replaces`. The new card names the plan step
    the old card's entry names (`PLAN_LINK_KEY`), in its `created_from` and
    its entry, since it draws that step's result in a new form. A card that
    can change carries its `unit_change` and `card_changes` and keeps its
    `UnitCard` with its entry (`harness.cards.units.card`), its Search block read
    from `specs` and else from the conversation, places among its offers
    where `places` says the places read (route 7) is on. `card` is the `UnitCard` a
    change fetched the new card as, or the old card's for an Edit Card
    rebuild, which draws the same frame. Without it the card is read off its
    frame (`unit_card`). Its encoding follows `intent`, the new card's
    written intent (`harness.cards.units.card.encoded`). A card drawing route 5's
    copy of its spec names the `get_data` arguments that read the copy in its entry
    (`FETCHED_KEY`), which the next turn's model reads. `also` makes the
    write's other changes, and `specs` joins the turn's blocks once it
    commits. `rewrite` rewrites the words of the slot's card meta for a
    change of the card in place, and `unit` marks a unit change, which drops
    the card from a `comparison` hint (`replace_block`). Given `gone`, the
    swap needs the old card's slot: a canvas that no longer holds it, read
    under the write's lock, takes only the new card's write token, so the
    conversation keeps the card it wrote off the canvas, and the edit ends on
    `gone`. A `closed` that is shown carries the held line (`held_line`),
    `reframed` saying whether the new card draws another window or frame than
    the old. A swap that does not `closes` leaves the edit open for the
    `ChangeRecorded` that ends it on `closed`, and sets `landed` once its
    write commits. `fetched`, when given, is the card's `FETCHED_KEY` in
    place of the dataset it draws, and `unit_served` the unit it is served
    in where it names the part a default's series stood for
    (`UNIT_SERVED_KEY`). `cut` says whether an edit cut the new card to its
    largest members, None to keep the card's own (`harness.cards.units.card.encoded`), and
    `record` is what the new card keeps of how it was drawn (`CARD_RECORD_KEY`)."""
    plan = (conversation.components.get(old_component_id) or {}).get(PLAN_LINK_KEY)
    created = component_created(component, step_id=step_id, plan=plan)
    token = recorder.write_token(component)
    lineage = recorder.card_lineage(component)
    blocks = ConversationBlocks(
        conversation.turn.specs,
        conversation.turns,
        specs,
        definitions=conversation.held_definition,
    )
    # A card on a sum reads its sum off the card it was fetched or rebuilt
    # as, which names the frame the sum gave and the retrieval it read: the
    # lineage of the written card must name both.
    drawn = unit_card(component, lineage, blocks, total=card.total if card is not None else None)
    # A card stored with no encoding (`UnitCard.roles` is `None`) keeps none:
    # whether it was cut to its largest members cannot be read, and a
    # rebuild or a unit change through `write_component` ranks no members,
    # so the new card's cut state is not known either (`card_changes`).
    unencoded = card is not None and card.roles is None
    card = card if card is not None and drawn is not None else drawn
    if card is not None:
        block = blocks.get(card.spec_id)
        if not unencoded:
            card = encoded(card, block, intent=intent, cut=cut, component=component)
        created.unit_change = card_unit_change(
            card, block, currencies=conversation.held_currencies()
        )
        created.card_changes = card_changes(
            card, block, fact_summary=component.get("fact_summary"), places=places
        )
    kept = (
        card.as_json()
        if card is not None
        and kept_card(
            card,
            blocks.get(card.spec_id),
            fact_summary=component.get("fact_summary"),
            currencies=conversation.held_currencies(),
        )
        else None
    )
    runs = card_runs(component, lineage)
    if closed.shown:
        held_text = held_line(
            conversation, component_id=old_component_id, runs=runs, reframed=reframed
        )
        closed = replace(closed, held_line=held_text)

    def swap(work: ConversationState) -> SwapLanded:
        if token:
            work.write_tokens = {**work.write_tokens, created.component_id: token}
        if (
            gone is not None
            and block_index(work.composition, old_component_id) is None
            and block_index(work.composition, created.component_id) is None
        ):
            return SwapLanded.GONE
        entry = digest_entry(component)
        if kept is not None:
            entry[CARD_UNIT_KEY] = kept
        if fetched is not None:
            entry[FETCHED_KEY] = dict(fetched)
            if unit_served is not None:
                entry[UNIT_SERVED_KEY] = dict(unit_served)
        elif card is not None and card.dataset_id:
            named = _defaulted_part(work, card.spec_id)
            # A card names the dataset it draws, which binds its places, years and
            # facets.
            if named is None:
                entry[FETCHED_KEY] = card.fetch_args(card.dataset_id)
            else:
                # A card on a default's series names the part it stood for, under the
                # places, roles left open and window of the copy it draws, or the
                # places it draws where no turn holds that copy's definition.
                drawn = work.held_definition(card.dataset_id)
                entry[FETCHED_KEY] = card.fetch_args(
                    named.spec_id,
                    edit=carried_edit(drawn) if drawn is not None else _places_edit(card),
                )
                entry[UNIT_SERVED_KEY] = named.unit_served
        if card is not None and card.total is not None:
            entry[SUMMED_KEY] = {"tool": "aggregate", "arguments": dict(card.total.parameters)}
        if plan is not None:
            entry[PLAN_LINK_KEY] = plan
        keep_card_record(entry, record)
        work.components[created.component_id] = entry
        work.turn.components.append(
            turn_component_entry(
                component_id=created.component_id,
                type=created.type,
                title=block_title(component),
                action="recreated",
                window=entry.get("time"),
                runs=runs,
            )
        )
        if also is not None:
            also(work)
        swapped = replace_block(
            work,
            old_component_id=old_component_id,
            component=component,
            rewrite=rewrite,
            unit=unit,
        )
        if not swapped:
            return SwapLanded.HELD
        entry[REPLACED_CARD_KEY] = old_component_id
        return SwapLanded.SWAPPED

    return CardSwap(
        step=step(
            step_id,
            step_label,
            produced=StepProduced(component_id=created.component_id, revision=created.revision),
        ),
        created=created,
        replaces=old_component_id,
        swap=swap,
        lineage=lineage,
        specs=specs,
        closed=closed,
        gone=gone,
        closes=closes,
        landed=landed,
    )


def step(
    step_id: str,
    label: str,
    *,
    failed: str | None = None,
    produced: StepProduced | None = None,
) -> ActivityStep:
    """A finished step, failed when `failed` gives the sentence it shows."""
    return ActivityStep(
        event="activity.step",
        seq=0,
        step_id=step_id,
        label=label,
        status=StepStatus.FAILED if failed else StepStatus.COMPLETE,
        detail=failed,
        produced=produced,
    )


def close(text: str) -> list[EditEvent]:
    return [EditClosed(text)]


def held_line(
    conversation: ConversationState,
    *,
    component_id: str,
    runs: Mapping[str, Any],
    reframed: bool,
) -> str | None:
    """The sentences on the partial and projected years the edited card
    draws or left out (`harness.cards.records.text.held_back_line` over its
    `runs`, `harness.turn.conversation.digest.card_runs`), as a turn drawing the card
    closes. They are said only where the edit changed what the card reads:
    its window or frame (`reframed`), or the runs it states, against the
    latest turn entry of card `component_id`. A title-only edit reads no
    data and says none."""
    if not reframed and runs.get(TURN_CARD_RUNS) == _entry_runs(conversation, component_id):
        return None
    return held_back_line([runs], projection_asked=False)


def _entry_runs(conversation: ConversationState, component_id: str) -> Any:
    """The runs (`TURN_CARD_RUNS`) of the latest turn entry of card
    `component_id`, the open turn's last; `None` when no entry states any."""
    records = [record.get("cards") or [] for record in conversation.turns]
    entries = [
        card
        for cards in [*records, conversation.turn.components]
        for card in cards
        if isinstance(card, Mapping) and card.get("component_id") == component_id
    ]
    return entries[-1].get(TURN_CARD_RUNS) if entries else None


def refused(step_id: str, label: str, lead: str, result: dict[str, Any]) -> list[EditEvent]:
    """The failed step and the closing message of a call that was refused.
    Both give the sentence for the refusal's code, or the `sentence` the result
    carries in its place (`_edit_refused`). Its message, which is written for a
    model, goes to the log."""
    refusal = result.get("refusal")
    refusal = refusal if isinstance(refusal, dict) else {}
    logger.info("card edit refused (%s): %s", refusal.get("code"), refusal.get("message"))
    sentence = result.get("sentence") or failure_detail(refusal)
    return [
        step(step_id, label, failed=sentence),
        *close(" ".join(part for part in (lead, sentence) if part)),
    ]


def closing(text: str, sentence: str) -> str:
    """`text`, an edit's reply, followed by the code's `sentence` on what it drew."""
    return f"{text} {sentence}" if sentence else text
