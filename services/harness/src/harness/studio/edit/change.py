"""The Edit Card route: `component_ref.intent: "edit"`.

No resolve, no plan, no agent run: the card is described, the model
decides between a revise patch (title / select / order) and a full recreate
(type, window, frame_ref), and the platform write streams back as
`component.revised` or `component.created`. A recreated component takes
the replaced block's slot on the canvas.

A card on a frame whose period follows the latest data stands on the frame of
the series it draws (`harness.rolling_cards`, applied by the executor to every
write). A revise cannot move a card to another frame, so when the executor
refuses one `rolling_select_needs_new_frame` the edit is written as a new card
from the stored intent with the patch merged in, on the frame the executor
picks, and takes the old block's slot.

A revise needs the write token the platform issued when this conversation
created the card (`ConversationState.write_tokens`). A card the
conversation holds no token for (one it did not create, or one created
before tokens existed) is rebuilt as a new card from its stored intent
with the patch merged in, so the edit still lands in the card's slot. The
new card has a new id and a fresh revision history, and the reply says so.

Failures serialise into the stream as a stream-fatal error frame, as
they do in a turn.

The edit runs as two halves (`harness.studio_stream.Work`). `edit_events`
makes the edit's calls in the work's drive and reads the conversation. It
emits what the edit sends and changes as events, with its frames unnumbered,
and leaves every write to the other half. `edit_event_frames` turns each
event into frames in the stream owner's task, which numbers them, records
the turn, and writes the card to the canvas (`StudioStore.change_canvas`).
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import re
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, get_args

from common.materialisation.records.record_verdict import lookups_for_call
from common.mcp.refusal import RetryMode, internal_error_message
from common.reading.lists import joined
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY
from mcp import MCPError
from pydantic import BaseModel

from harness.cards.charts import limits as model_facing_limits
from harness.cards.charts.binding import frame_span, period_inside
from harness.cards.charts.facts import (
    ChangeDropped,
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    ChartType,
    Order,
    Placement,
    series_unit,
    stated_change,
    stored_stated_change,
)
from harness.cards.charts.intent import window_of
from harness.cards.charts.read_protocol import decide_with_reads
from harness.cards.charts.revise import (
    CLEARED,
    Edit,
    Named,
    frame_moves_periods,
    members_order,
    new_headline_change,
    revise_patch,
    revised_change,
    revised_request,
    same_select,
    stored_order,
)
from harness.cards.frames.provenance import (
    CARD_FRAME_KEY,
    CardLineage,
    ProvenanceStore,
    retrieval_frame_ref,
)
from harness.cards.frames.rows import (
    FrameUnread,
    KindsUnread,
    PlacementFacts,
    PlacementQuery,
    kinds_known,
    member_kinds,
    placement_facts,
    reads_kinds,
)
from harness.cards.plan_card.sentences import advises_asking_again, failure_cause
from harness.cards.records.plan import RecordedIdentity
from harness.cards.records.text import TURN_CARD_RUNS, SearchReading, held_back_line
from harness.cards.units.card import (
    CARD_UNIT_KEY,
    ConversationBlocks,
    ScopeYears,
    SummedFrame,
    UnitCard,
    bound_facets,
    drawn_places,
    drawn_year,
    encoded,
    root_facets,
    select_entry,
    stored_block,
    strayed_facets,
    unit_card,
    unlike_series,
)
from harness.cards.units.changes import (
    basis_window,
    card_changes,
    card_unit_change,
    facets_held,
    kept_card,
    kept_window,
    place_labels,
    scope_needs_years,
    years_held,
    years_identity,
)
from harness.cards.units.moves import (
    UNIT_GONE_NOTE,
    ChangeMove,
    UnitMove,
    retitled,
    stored_reading,
    unit_pattern,
)
from harness.cards.units.offer import ref_unit, served_unit, unit_words
from harness.cards.units.price_decisions import (
    decided,
    decision_keys,
    merged_decisions,
    merged_links,
)
from harness.cards.units.series import (
    Served,
    default_entry,
    facet_ref,
)
from harness.cards.units.switch import UnitRefused, UnitResubmitted, resubmit_unit, scope_years
from harness.db.best_effort import bounded_read
from harness.pipeline.contracts import (
    REFUSAL_ORIGIN_HARNESS,
    HarnessCode,
    harness_refusal,
    resolver_digest,
)
from harness.pipeline.surface.context import current_conversation_id, current_conversation_key
from harness.pipeline.surface.tool_surface import (
    ToolSurface,
    ToolSurfaceUnavailableError,
    transient,
)
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import PartNotResolvedError, resolved_spec
from harness.pipeline.translation.discovery.resolution import resolve_definition
from harness.plan.search.scope_choices import mark_planner_axes
from harness.studio.store.store import StudioStore
from harness.studio.translate.details import _cut_sentence
from harness.studio.translate.fatal import _stream_fatal, closed_on_reply, failure_detail
from harness.studio.translate.recording import _RecordingExecutor
from harness.tools.budgets import _served_pairs
from harness.turn.conversation.digest import (
    PLAN_LINK_KEY,
    REPLACED_CARD_KEY,
    _block_title,
    _digest_entry,
    _turn_component_entry,
    card_runs,
    drawn_series_ids,
)
from harness.turn.conversation.state import (
    ConversationState,
    _block_index,
    _next_manifest,
    _replace_block,
)
from harness.turn.price_gate import PartRead, part_unit, serve_part, turn_time_left
from harness.turn.slots.frames import frame_store_ref
from harness.turn.slots.keys import (
    ORCHESTRATOR_PRICE_DECISIONS_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPECS_KEY,
    ORCHESTRATOR_UNIT_DEFAULTS_KEY,
)
from harness.turn.slots.searches import store_search
from harness.wire.cards import CompositionActor
from harness.wire.frames import (
    ActivityStep,
    ComponentCreated,
    CompositionUpdated,
    StepProduced,
    StepStatus,
    component_created,
    component_revised,
)
from harness.wire.units import CardChanges, PlacesChange, UnitChoice, WindowChange

logger = logging.getLogger(__name__)

# Intent fields a revise patch may not name, as apis
# `assembler.merge.merge_intent` refuses them.
_CREATE_ONLY_FIELDS = ("type", "frame_ref")
# The component types `harness.cards.charts.intent` decides: each draws a chart of a frame.
_CHART_TYPES: frozenset[ChartType] = frozenset(get_args(ChartType.__value__))
# The component types whose intent takes an `order`.
_ORDERED_TYPES = frozenset({"line_chart", "bar_chart", "table"})

# What a closing message says before the sentence for a refused edit's code.
_EDIT_REFUSED = "The edit was refused."

# What a closing message says before the sentence for a rebuild whose stored
# card the harness cannot read. The canvas keeps the card it showed.
_UNREADABLE_LEAD = "The card on the canvas is unchanged."

# The same for a revise. The platform's head holds the change, the canvas shows
# the earlier version, and the next edit starts from the saved change.
_UNREADABLE_REVISE_LEAD = (
    "Your change was saved, but the card cannot be shown with it, so the canvas still "
    "shows the earlier version. Your next edit builds on the saved change."
)

_REBUILT_TEXT = (
    "This conversation holds no edit access to this card, so I could not update it in "
    "place. I rebuilt it as a new card with your change: it has a new id and starts a "
    "fresh revision history, and the original card is unchanged."
)


@dataclass(frozen=True)
class EditClosed:
    """The edit ends on `text`, its reply, and `done`. A reply that is not
    `shown` is kept in the turn's record only, and the stream sends no
    `message.complete`. `user_display` is the line a state read shows as the
    user's message, when the record's own line is written for a model.
    `held_line` is the code's sentences on the partial and projected years
    the card draws or left out (`harness.turn_records.held_back_line`),
    shown after `text` and recorded under its own key."""

    text: str
    shown: bool = True
    user_display: str | None = None
    held_line: str | None = None


@dataclass(frozen=True)
class EditFailed:
    """The edit ends on the stream-fatal frame for `error`."""

    error: Exception


@dataclass(frozen=True)
class CanvasChange:
    """A card write. `change` runs on the canvas as stored and returns
    whether it changed the canvas (`StudioStore.change_canvas`), and
    `lineage`, the written card's frame lineage, commits with it."""

    change: Callable[[ConversationState], bool]
    lineage: CardLineage | None = None
    # Search blocks the turn read, by spec_id, joined to the conversation's
    # `turn_specs` once the write commits: process-local, so outside the write.
    specs: Mapping[str, Any] | None = None


class SwapLanded(Enum):
    """Where a card written to take another's slot (`CardSwap`) landed."""

    # In the old card's slot, which it now holds.
    SWAPPED = "swapped"
    # Nowhere: the old card holds no block (held, or removed), and the new
    # card is kept off the canvas.
    HELD = "held"
    # Nowhere and not kept: the old card left the canvas and the swap needed its slot.
    GONE = "gone"


@dataclass(frozen=True)
class CardSwap:
    """A card written to take card `replaces`' slot. `swap` runs on the
    canvas as stored and makes the write (`StudioStore.change_canvas`), with
    `lineage` and `specs` as `CanvasChange` has them. Only once it commits are
    `step`, the step that produced the card, and `created`, its
    `component.created`, published, `created` naming `replaces` when the card
    took its slot, and the edit ends on `closed`. A swap that does not
    `closes` is followed by the `ChangeRecorded` that ends the edit on
    `closed`, and sets `landed`, when given, to where the card landed once
    its write commits; a write that raises cancels it. A swap that finds the
    slot gone, when `gone` is given, writes nothing and the edit ends on
    `gone`, a failed step and its closing, with nothing published."""

    step: ActivityStep
    created: ComponentCreated
    replaces: str
    swap: Callable[[ConversationState], SwapLanded]
    lineage: CardLineage | None
    specs: Mapping[str, Any] | None
    closed: EditClosed
    gone: tuple[ActivityStep, EditClosed] | None = None
    closes: bool = True
    landed: asyncio.Future[SwapLanded] | None = None


@dataclass(frozen=True)
class ChangeRecorded:
    """The end of a card change whose `CardSwap` did not close the edit.
    Its swap wrote the record line and the served identity of the retrieval
    the card drew. `change`, given when Search read that identity again,
    adds the reading of the part it answered to the turn's readings as the
    canvas write `CanvasChange` makes, `specs` joins that part's block to the
    turn's blocks once it commits, and the edit ends on `closed`. Without
    `change` the turn keeps no reading or block of it. A turn its swap
    already closed, on finding the card's slot gone, writes and sends nothing
    more."""

    closed: EditClosed
    change: Callable[[ConversationState], bool] | None = None
    specs: Mapping[str, Any] | None = None


# An edit emits a frame to number or one of the events above.
type EditEvent = BaseModel | EditClosed | EditFailed | CanvasChange | CardSwap | ChangeRecorded


async def edit_events(
    *,
    recorder: _RecordingExecutor,
    edit_model: Any,
    conversation: ConversationState,
    component_id: str,
    message: str,
    places: bool = False,
    write_deadline_s: float,
) -> AsyncGenerator[EditEvent]:
    """The Edit Card route's events: no resolve, no plan. A recreated card
    offers its places where `places` says Search's places door is on, and
    `write_deadline_s` is the deadline of each write the edit makes
    (`Settings.mcp_call_timeout_s`).

    Failures serialise into the stream as a stream-fatal error frame, as
    they do in a turn, so a malformed model draft cannot end the transport
    without an error frame."""
    try:
        async for event in _edit_flow(
            recorder=recorder,
            edit_model=edit_model,
            conversation=conversation,
            component_id=component_id,
            message=message,
            places=places,
            write_deadline_s=write_deadline_s,
        ):
            yield event
    except Exception as exc:
        logger.exception("studio edit turn failed (trace_id=%s)", conversation.trace_id)
        yield EditFailed(exc)


async def edit_event_frames(  # noqa: PLR0911 -- one ending per kind of event
    event: EditEvent, *, conversation: ConversationState, store: StudioStore
) -> list[BaseModel]:
    """The frames of `event`, numbered, with what it changes written: the
    turn's record for its end, and the card for a card write. A card swap's
    frames follow its write (`_swap_frames`). A card write
    fenced out by another instance's takeover, or one that cannot reach the
    database before the lease's deadline, raises `SegmentLost` or
    `DatabaseUnavailable`, and the stream ends as a lost lease does."""
    c = conversation
    match event:
        case EditClosed():
            return _closed_frames(c, event)
        case EditFailed(error=error):
            return [_stream_fatal(c, error)]
        case CanvasChange(change=change, lineage=lineage, specs=specs):
            key = current_conversation_key.get()
            assert key is not None, "an edit runs only inside a conversation's stream"
            changed = await store.change_canvas(*key, change, lineage=lineage)
            if specs:
                c.turn_specs = {**c.turn_specs, **specs}
            if not changed:
                return []
            assert c.composition is not None, "a changed canvas holds a composition"
            return [
                CompositionUpdated(
                    event="composition.updated", seq=c.next_seq(), manifest=c.composition
                )
            ]
        case CardSwap():
            return await _swap_frames(event, conversation=c, store=store)
        case ChangeRecorded():
            return await _recorded_frames(event, conversation=c, store=store)
        case _:
            return [event.model_copy(update={"seq": c.next_seq()})]


async def _swap_frames(
    event: CardSwap, *, conversation: ConversationState, store: StudioStore
) -> list[BaseModel]:
    """The frames of `event`, a card swap, once its write commits: none of the
    card's before it, so a client never shows a card the canvas does not
    hold. A write that raises publishes nothing."""
    c = conversation
    key = current_conversation_key.get()
    assert key is not None, "an edit runs only inside a conversation's stream"
    try:
        landed = await store.change_canvas(
            *key,
            event.swap,
            lineage=event.lineage,
            landed=lambda landed: landed is SwapLanded.SWAPPED,
        )
    except BaseException:
        if event.landed is not None:
            event.landed.cancel()
        raise
    if event.landed is not None and not event.landed.done():
        event.landed.set_result(landed)
    if landed is SwapLanded.GONE:
        assert event.gone is not None, "only a swap that needs its slot finds it gone"
        step, closed = event.gone
        return [step.model_copy(update={"seq": c.next_seq()}), *_closed_frames(c, closed)]
    if event.specs:
        c.turn_specs = {**c.turn_specs, **event.specs}
    replaces = event.replaces if landed is SwapLanded.SWAPPED else None
    frames: list[BaseModel] = [
        event.step.model_copy(update={"seq": c.next_seq()}),
        event.created.model_copy(update={"seq": c.next_seq(), "replaces": replaces}),
    ]
    if landed is SwapLanded.SWAPPED:
        assert c.composition is not None, "a swapped card sits in a composition"
        frames.append(
            CompositionUpdated(
                event="composition.updated", seq=c.next_seq(), manifest=c.composition
            )
        )
    return [*frames, *(_closed_frames(c, event.closed) if event.closes else ())]


async def _recorded_frames(
    event: ChangeRecorded, *, conversation: ConversationState, store: StudioStore
) -> list[BaseModel]:
    """The frames that end a card change on `event`, once its write commits:
    none for a turn already closed, as one whose swap found the slot gone is."""
    c = conversation
    if c.turn_recorded:
        return []
    if event.change is not None:
        key = current_conversation_key.get()
        assert key is not None, "an edit runs only inside a conversation's stream"
        await store.change_canvas(*key, event.change)
        if event.specs:
            c.turn_specs = {**c.turn_specs, **event.specs}
    return _closed_frames(c, event.closed)


def _closed_frames(conversation: ConversationState, closed: EditClosed) -> list[BaseModel]:
    """The frames that end the edit on `closed`, with the turn recorded."""
    return [
        *closed_on_reply(
            conversation,
            closed.text,
            suggestions=True,
            say=closed.shown,
            user_display=closed.user_display,
            held_line=closed.held_line,
        )
    ]


async def change_events(
    *,
    recorder: _RecordingExecutor,
    surface: ToolSurface | None,
    conversation: ConversationState,
    move: UnitMove | ChangeMove,
    places: bool = False,
    provenance: ProvenanceStore | None = None,
    write_deadline_s: float,
) -> AsyncGenerator[EditEvent]:
    """The events of a card's change in code with no model call: its unit
    (`TurnRequest.apply_unit`, a `UnitMove`), or its years or places
    (`TurnRequest.apply_change`, a `ChangeMove`).

    Every change reads the card, reads its data and redraws it
    (`_change_flow`). A unit change has Search read the card's spec in the
    new unit (`harness.unit_switch.resubmit_unit`, through `surface`). A
    change of years or places reads the card's spec over the new `scope`.
    Either way `get_data` fetches the spec with the arguments that shaped the
    card's frame (`harness.card_unit.UnitCard.args`) and the scope the card
    carries, and the card is written again from its stored intent on the new
    frame and takes its own slot, as an Edit Card recreate does. Its select,
    window, order and change are decided as a create of the same request on
    the new frame is, over the frame's view and rows (`_redrawn`), each read
    bounded so the write still fits within `write_deadline_s`
    (`Settings.mcp_call_timeout_s`); a frame that cannot be described, or a
    request `decide` refuses, ends the change with the card unchanged. A unit
    change names the new unit in its title and meta where they named the old
    (`harness.card_unit.retitled`). A change of years or places builds its
    title again from its parts and drops the meta words that may name the
    old ones (`_redrawn_intent`). The new card carries fresh offers, places
    among them where `places` says Search's places door is on, and the scope
    it was fetched over, so a later change keeps this one.

    A card on a sum of its retrieval (`harness.card_unit.UnitCard.total`)
    changes its years or places the same way, with one more call: once the
    retrieval is fetched, analysis-mcp's `aggregate` is called through
    `surface` with the parameters the sum's recipe recorded and the new
    frame, and the card is redrawn on that sum. The sum's lineage is written
    into `provenance` from the new retrieval's, so the card's write finds its
    sources. A sum refused, or one whose lineage cannot be written, ends the
    change as a refused fetch does.

    The turn's record (`ConversationState.turn_user_message`) names the
    change and the `get_data` arguments that draw the new card, which its
    entry keeps too (`FETCHED_KEY`), and the reading of the retrieval it drew
    joins the turn's readings with its block, so the next turn's model and
    planner read the card as it is. A unit change of a card with no scope
    reads that retrieval from Search before the fetch (`resubmit_unit`). A
    card fetched over a scope is served under a spec of its own, which its
    lineage names with its identity: the record line and the card's entry
    name that spec with the card's arguments, and the turn keeps its
    identity (`ConversationState.turn_identities`), all written with the
    card. A lineage that states no served identity leaves the record naming
    the card's spec over its scope, with the change's own readings. A change
    of years or places reads the part the card is drawn on through the price
    gate (`_gated_fetch`), which follows the decision on its prices: a card
    on a default's series, or on a part decided in another unit, fetches the
    series in that unit over the new scope, and the change is refused when
    that series cannot be served. Where a series serves it, the record line
    and the entry name the part with the card's arguments and the unit
    served (`UNIT_SERVED_KEY`), and the turn keeps no identity or reading of
    the retrieval drawn, so no surface the model reads names the series.
    Once the
    card has landed and its frames are sent, Search reads that
    identity again within `DRAWN_READ_DEADLINE_S` (`_drawn_readings`), and
    the edit closes only then. A read Search refuses, cannot answer in time,
    or answers otherwise, and a fault reading its answer, leave the change
    made, with a warning and no reading or block of it. A card whose slot was
    gone is not read. A Stop or a client leaving during the read ends the
    turn as it ends any edit stopped or left, with the change, its line and
    its identity recorded. A step Search or the
    platform refuses, and a retrieval that holds no figures, ends the turn on
    its sentence, the card unchanged. Failures serialise as `edit_events`'
    do."""
    try:
        async for event in _change_flow(
            recorder=recorder,
            surface=surface,
            conversation=conversation,
            move=move,
            places=places,
            provenance=provenance,
            write_deadline_s=write_deadline_s,
        ):
            yield event
    except Exception as exc:
        logger.exception("studio card change failed (trace_id=%s)", conversation.trace_id)
        yield EditFailed(exc)


# The key of a card's digest entry naming the `get_data` arguments that draw
# a card a change fetched over a scope, which the model reads, so a follow-up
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


# What a closing message says before the reason for a change that did not land.
_UNIT_UNCHANGED = "The card is unchanged."
# The step and closing sentence of a retrieval that holds no figures for the
# years or places asked.
_NO_DATA = "The data holds no figures for that choice."
# The closing sentence of a redraw whose data counts another source, method or
# unit than the card did, which binding the card's facets rules out.
_OTHER_BASIS = "The data for that choice is counted another way."
# The step and closing sentence of a sum whose new retrieval holds two units,
# sources or methods, which the sum would add together.
_MIXED_BASIS = "The data for that choice is counted more than one way, so it cannot be totalled."
# The step and closing sentence of a sum that could not be worked out again
# over the new data: analysis-mcp unreachable, or its answer or the
# retrieval's lineage unread.
_SUM_UNREAD = "The total for that choice could not be worked out."
# The step and closing sentence of a card whose stored chart names no chart type,
# which its redraw is decided as.
_UNTYPED_CARD = "The card's stored chart names no type it can be drawn again as."

# The analysis-mcp tool a card on a sum is summed again by.
_AGGREGATE = "aggregate"


@dataclass(frozen=True)
class _Read:
    """What a change reads its data as: the spec and scope `get_data`
    fetches, the Search blocks and readings it adds to the turn, and its words
    for the step label and the record ("in constant 2023 US dollars",
    "for 2010 to 2024")."""

    spec_id: str
    scope: dict[str, Any] | None
    specs: dict[str, Any]
    readings: list[dict[str, Any]]
    phrase: str
    # For a card drawn on a series a fetch served by default, the part it
    # stood for and the unit it is served in, which name the change in the
    # series' place (`_DefaultedPart`), and the series the change fetches
    # (`harness.cards.units.series.series_args`).
    part: _DefaultedPart | None = None
    served: Served | None = None


@dataclass(frozen=True)
class _DefaultedPart:
    """The part a card's series stood for, `spec_id`, its `unit_served`
    entry as `fetch` gives one, and the facets the part is fetched over,
    the series' link's (`harness.unit_series.Served.link`), `None` for
    none."""

    spec_id: str
    unit_served: dict[str, Any]
    facets: dict[str, Any] | None = None


async def _read_change(
    surface: ToolSurface, move: UnitMove | ChangeMove, conversation: ConversationState
) -> _Read | UnitRefused:
    """What `move` fetches, each read through the price gate (`_gated_fetch`):
    a unit change resubmits the card's spec in the new unit and keeps the
    card's scope; a change of years or places reads the card's spec over its
    new scope."""
    if isinstance(move, ChangeMove):
        return _Read(
            spec_id=move.card.spec_id,
            scope=move.scope,
            specs={},
            readings=[],
            phrase=f"for {move.words}",
        )
    words = unit_words(move.unit, move.offer)
    resubmitted = await resubmit_unit(
        surface,
        reading=move.reading,
        block=move.block,
        unit=move.unit.model_dump(mode="json", exclude_none=True),
        label=move.title,
        facets=move.card.bindable_facets,
    )
    if isinstance(resubmitted, UnitRefused):
        return resubmitted
    return _Read(
        spec_id=resubmitted.spec_id,
        scope=move.card.scope,
        specs={resubmitted.spec_id: dict(resubmitted.spec)},
        readings=_read_again(move, resubmitted),
        phrase=f"in {words[:1].lower()}{words[1:]}",
    )


def _default_of(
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
    part_block = ConversationBlocks(conversation.turn_specs, conversation.turns, None).get(
        link["part"]
    )
    if part_block is None or not link.get("unit"):
        logger.warning("card: the part of default series %s is not held", spec_id)
        return None
    return link, dict(part_block), UnitChoice.model_validate(link["unit"])


def _defaulted_part(conversation: ConversationState, spec_id: str) -> _DefaultedPart | None:
    """The part a card on `spec_id`, a series a fetch served by default,
    names, served in the series' unit (`_default_of`); `None` for any other."""
    held = _default_of(conversation, spec_id)
    if held is None:
        return None
    link, part_block, unit = held
    facets = link.get("facets")
    return _DefaultedPart(
        link["part"], default_entry(part_block, unit), dict(facets) if facets else None
    )


def _price_view(conversation: ConversationState) -> dict[str, Any]:
    """The session state the price gate reads for a card change in
    `conversation`: the earlier turns' decisions and links (the prior
    ledger), and the open turn's."""
    return {
        ORCHESTRATOR_PRIOR_LEDGER_KEY: conversation.prior_ledger_state() or {},
        ORCHESTRATOR_PRICE_DECISIONS_KEY: dict(conversation.turn_price_decisions),
        ORCHESTRATOR_UNIT_DEFAULTS_KEY: dict(conversation.turn_unit_defaults),
        ORCHESTRATOR_SPECS_KEY: {},
    }


async def _gated_fetch(
    surface: ToolSurface,
    recorder: _RecordingExecutor,
    conversation: ConversationState,
    move: UnitMove | ChangeMove,
    card: Any,
    read: _Read,
    facets: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], _Read] | str:
    """The `get_data` answer for `move`, a change of `card`, read through the
    price gate (`harness.price_gate.serve_part`), which follows the decision
    on the prices of the part the card is drawn on.

    A unit change reads the spec Search answered in the unit (`read`), the
    unit picked decided `user` for it and for the card's spec first, as the
    change's record writes it (`ConversationState.user_prices`). A change of
    years or places reads the card's own spec, or the part a default's
    series stood for, over the series' facets (`ConversationState.
    unit_defaults`), and decides nothing. Returns the answer with `read`
    naming the series that served it, or the sentence the user reads for
    the gate's refusal (`failure_detail`)."""
    blocks = ConversationBlocks(conversation.turn_specs, conversation.turns, None)

    def block_of(spec_id: str) -> Mapping[str, Any] | None:
        return read.specs.get(spec_id) or blocks.get(spec_id)

    view = _price_view(conversation)
    part_facets = dict(facets) if facets else None
    if isinstance(move, UnitMove):
        part = read.spec_id
        part_block = block_of(part)
        keys = decision_keys([move.card.spec_id, part], block_of, conversation.unit_defaults())
        view[ORCHESTRATOR_PRICE_DECISIONS_KEY] = merged_decisions(
            view[ORCHESTRATOR_PRICE_DECISIONS_KEY],
            {key: decided(move.unit, source="user") for key in keys},
        )
    elif (held := _default_of(conversation, move.card.spec_id)) is not None:
        link, part_block, _ = held
        part = str(link["part"])
        linked = link.get("facets")
        part_facets = dict(linked) if linked else None
    else:
        part = move.card.spec_id
        part_block = stored_block(conversation.turn_specs, conversation.turns, part)
    part_facets = _decision_unit_facets(view, part, part_block, part_facets)
    args = card.fetch_args(part, read.scope, facets=part_facets)

    async def get_data(sent: dict[str, Any], _seconds: float | None) -> dict[str, Any]:
        return await recorder(tool="get_data", args=sent)

    gated = await serve_part(
        view,
        part=part,
        block=part_block,
        args=args,
        surface=surface,
        get_data=get_data,
        block_of=block_of,
        decides=False,
    )
    if gated.refusal is not None:
        # The user reads the sentence for the refusal's code; its message,
        # written for a model, goes to the log, as `_refused` does.
        logger.info(
            "card change refused (%s): %s", gated.refusal.get("code"), gated.refusal.get("refusal")
        )
        return failure_detail(gated.refusal)
    if gated.error is not None:
        raise gated.error
    assert gated.data is not None
    if gated.served is None:
        return gated.data, replace(read, spec_id=part, scope=args.get("scope"))
    unit = UnitChoice.model_validate(gated.served.link["unit"])
    entry = gated.entry.get("unit_served") or {
        **default_entry(part_block or {}, unit),
        "source": "user",
    }
    specs = {**read.specs, **view[ORCHESTRATOR_SPECS_KEY]}
    return gated.data, replace(
        read,
        spec_id=gated.served.spec_id,
        scope=gated.served.scope,
        specs=specs,
        part=_DefaultedPart(part, entry, part_facets),
        served=gated.served,
    )


def _decision_unit_facets(
    view: dict[str, Any],
    part: str,
    block: Mapping[str, Any] | None,
    facets: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """`facets`, the facets a change reads `part` over, less the unit axis
    when the part holds a `user` or `default` decision in another unit than
    that axis names (`harness.price_gate.part_unit` over `view`), so
    the decision picks the unit the gate reads it in. A unit axis in the
    unit decided, or on a part no such decision holds, is kept, so the
    data API elects no other."""
    if not facets or "unit" not in facets:
        return facets
    decision = part_unit(view, PartRead(part, block=block), None).decision or {}
    held = decision.get("unit") if decision.get("source") in ("user", "default") else None
    if not held:
        return facets
    if ref_unit(facet_ref(facets["unit"])) == UnitChoice.model_validate(held):
        return facets
    return {axis: facet for axis, facet in facets.items() if axis != "unit"} or None


def _gated_card(card: UnitCard, read: _Read, block_of: Callable[[str], Any]) -> UnitCard:
    """`card` redrawn on `read`, what the price gate read for the change: its
    spec and scope, the unit facet it was drawn in dropped when the unit
    read is another (the series' link's, else the unit `read`'s block is
    served in)."""
    served = (
        UnitChoice.model_validate(read.served.link["unit"])
        if read.served is not None
        else served_unit(block)
        if (block := block_of(read.spec_id))
        else None
    )
    facets = card.facets
    if facets and "unit" in facets and served is not None and ref_unit(facets["unit"]) != served:
        facets = {axis: ref for axis, ref in facets.items() if axis != "unit"} or None
    return replace(card, spec_id=read.spec_id, scope=read.scope, facets=facets)


def _served_words(unit_served: Mapping[str, Any]) -> str:
    """A `unit_served` entry in words for a change's record: "served in
    constant 2024 US dollars"."""
    label = str(unit_served.get("label") or "")
    return f"served in {label[:1].lower()}{label[1:]}"


def _redrawn_intent(
    stored: Mapping[str, Any],
    frame_ref: Any,
    move: UnitMove | ChangeMove,
    *,
    family: tuple[Any, Any] | None = None,
) -> tuple[dict[str, Any], Callable[[str, str], str | None]]:
    """The intent `move` redraws its card from, on `frame_ref`, and how it
    rewrites each word of the card's meta, by name (`None` drops it).

    `family` is the spec the old retrieval was served under and the spec the
    new one is. apis names a summed retrieval's series by its family ref,
    `dcid:<spec_id>` of that spec (`data_mcp.frames.register
    .holds_family_ref`), so a `stat_var` entry naming the old one names the
    new one, which the new frame holds in its place.

    A unit change names the new unit in the title and the meta where they
    named the old (`harness.card_unit.retitled`, built from the unit offer's
    own words). A change of years or places builds the title again from its
    parts (`_changed_title`) and drops the model's meta words that may name
    the old years or places (`_changed_meta`). A change of places names the
    new places in the role's own `select` entry where it named the role's old
    ones (`_reselected`); an entry of another role keeps its places, even one
    naming the same place, since the new frame keeps that role's places. The
    window, order and change are the stored ones: `decide` works them out on
    the new frame (`_redrawn_edit`)."""
    intent = {**stored, "frame_ref": frame_ref}
    select = intent.get("select")
    old_spec, new_spec = family or (None, None)
    if isinstance(select, Mapping) and isinstance(old_spec, str) and isinstance(new_spec, str):
        named = select.get("stat_var")
        if named is not None:
            reselected = _reselected(named, {old_spec}, [new_spec])
            intent["select"] = {**select, "stat_var": reselected}
    title = stored.get("title")
    match move:
        case UnitMove():

            def retitle(text: str) -> str:
                return retitled(text, old=move.served, new=move.unit, offer=move.offer)

            if isinstance(title, str):
                intent["title"] = retitle(title)

            def rewrite(_name: str, text: str) -> str | None:
                return retitle(text)

        case ChangeMove(change=WindowChange()):
            intent["title"] = _changed_title(title, move)
            rewrite = functools.partial(
                _changed_meta,
                shown=_shown_labels(move),
                unit=_unit_said(move),
                summed=move.card.total is not None,
            )
        case ChangeMove(change=PlacesChange() as change):
            places = next(p for p in move.offer.places or () if p.role == change.role)
            old = {o.id for o in places.chosen}
            select = intent.get("select")
            if isinstance(select, Mapping):
                # A select is keyed by the frame's columns, so a flow role's
                # places sit under its party column.
                entry = select_entry(select, change.role)
                intent["select"] = {
                    key: _reselected(value, old, change.entities) if key == entry else value
                    for key, value in select.items()
                }
            intent["title"] = _changed_title(title, move)
            rewrite = functools.partial(
                _changed_meta,
                shown=_shown_labels(move),
                unit=_unit_said(move),
                summed=move.card.total is not None,
            )
    return intent, rewrite


def _reselected(value: Any, old: set[str], new: list[str]) -> Any:
    """`value`, a `select` entry, naming the places `new` where it names any of
    `old`, the places a role showed: a list for a list or several places, in
    the entry's own `dcid:` form."""
    values = value if isinstance(value, list) else [value]
    if not any(isinstance(v, str) and v.removeprefix("dcid:") in old for v in values):
        return value
    marked = any(isinstance(v, str) and v.startswith("dcid:") for v in values)
    named = [f"dcid:{ref}" if marked else ref for ref in new]
    return named if isinstance(value, list) or len(named) > 1 else named[0]


# The period `orchestrator_tools._card_title` ends a title on: ", 2015 to 2023",
# ", 2023", ", 2015/16", ", latest year", ", last 5 years", and the dashed
# range a model writes, ", 1960-2024" or with an en dash.
_PERIOD_TAIL = re.compile(
    r",\s+(?:\d{4}(?:/\d{2,4})?(?:(?:\s+to\s+|\s*[-\u2013]\s*)\d{4}(?:/\d{2,4})?)?"
    r"|latest \w+|last \d+ \w+)$"
)
_ANY_YEAR = re.compile(r"(?<!\d)\d{4}(?!\d)")
# The longest title `orchestrator_tools._card_title` writes.
_TITLE_CHARS = 120


def period_words(start: int, end: int) -> str:
    """A period as a card title states it: "2023", "2010 to 2024"."""
    return str(start) if start == end else f"{start} to {end}"


def _unit_said(move: ChangeMove) -> str | None:
    """The pattern of the phrases that name the unit the card is served in
    (`harness.card_unit.unit_pattern`), so the year in "constant 2023 US
    dollars" reads as no period. It names the unit by the offer's words where
    the unit can change, else by the served unit's (`served_unit`) with its
    currency by code. `None` where the block states no unit."""
    change = card_unit_change(move.card, move.block)
    if change is not None:
        return unit_pattern(change.offer.start, change.offer)
    served = served_unit(move.block)
    return unit_pattern(served, None) if served is not None else None


def _names_a_year(text: str, unit: str | None) -> bool:
    """Whether `text` names a four-digit year outside the unit's own words."""
    if unit is not None:
        text = re.sub(unit, " ", text, flags=re.IGNORECASE)
    return _ANY_YEAR.search(text) is not None


def _title_subject(title: str, unit: str | None = None) -> str | None:
    """`title` without the period `make_charts` ended it on, or the whole title
    when it ends on none. `None` when what is left still names a year outside
    the unit's words (`unit`, `_unit_said`), such as a cut's suffix or a
    period the title words in its own way."""
    subject = _PERIOD_TAIL.sub("", title, count=1)
    return None if _names_a_year(subject, unit) else subject


def _cut_words(text: str, room: int) -> str:
    """`text` cut at a word boundary to at most `room` characters."""
    if len(text) <= room:
        return text
    cut = text[: max(room, 0) + 1].rsplit(" ", 1)[0].rstrip(" ,")
    return cut if len(cut) <= room else text[: max(room, 0)]


def _changed_title(title: Any, move: ChangeMove) -> str:
    """The title of the card `move` redraws, so it names no year or place the
    card no longer shows.

    A change of years keeps the subject the title opened on
    (`_title_subject`) and states the new period after it, whole. A change
    of places renames the places in the title where it can
    (`_renamed_places`), else builds the title from the Search block's
    facts (`_composed_title`) with the period the title ended on, or the
    card's years where it ended on none (its offer's, else the ones it draws). A title whose subject cannot be
    read, or a card with no title, is built from the block's facts too.

    A card on a sum (`harness.card_unit.UnitCard.total`) whose title counts
    the members it adds up (`_counts_members`, "from 32 donors") is built
    from the block's facts, with the new period or the one its title ended
    on, since other years or places can add up another number."""
    text = title if isinstance(title, str) else ""
    card = replace(move.card, scope=move.scope)
    summed = move.card.total is not None and _counts_members(text, move)
    if isinstance(move.change, WindowChange):
        period = period_words(move.change.start_year, move.change.end_year)
        subject = _title_subject(text, _unit_said(move)) if text and not summed else None
        if subject:
            return f"{_cut_words(subject, _TITLE_CHARS - len(period) - 2)}, {period}"
        return _composed_title(move.block, card, period)
    renamed = None if summed else _renamed_places(text, move)
    if renamed is not None:
        return renamed
    tail = _PERIOD_TAIL.search(text)
    window = move.offer.window
    if tail is not None:
        period = tail.group(0).removeprefix(",").strip()
    elif window is not None:
        period = period_words(window.start_year, window.end_year)
    elif move.drawn is not None:
        period = period_words(*move.drawn)
    else:
        period = None
    return _composed_title(move.block, card, period)


def _counts_members(title: str, move: ChangeMove) -> bool:
    """Whether `title`, before the period it ends on and outside the unit's
    words (`_unit_said`, so "constant 2023 US dollars" counts nothing), holds
    a number other than a year the card's offer spans: a count ("32 donors",
    "8 largest of 36") that another sum may not share."""
    subject = _PERIOD_TAIL.sub("", title)
    if (unit := _unit_said(move)) is not None:
        subject = re.sub(unit, " ", subject, flags=re.IGNORECASE)
    window = move.offer.window
    years = range(window.first_year, window.last_year + 1) if window is not None else range(0)
    return any(int(number) not in years for number in re.findall(r"\b\d+\b", subject))


def _named(label: str) -> str:
    """The pattern of `label` as a whole word or phrase."""
    return rf"(?<!\w){re.escape(label)}(?!\w)"


def _renamed_places(title: str, move: ChangeMove) -> str | None:
    """`title` naming the places the role now shows where it named the ones it
    showed (`move.old`, `move.new`): their words as a reader lists them
    (`joined`) replaced whole; else, for a change swapping places one
    for one, each place it left named once in the title replaced by the one
    that took its place. `None` when neither holds, when the title already
    names a place the change brings, or when a place the card left is still
    named after it."""
    old, new = list(move.old), list(move.new)
    if not title or not old:
        return None
    left = [label for label in old if label not in new]
    arrived = [label for label in new if label not in old]
    if any(re.search(_named(label), title) for label in arrived):
        # "Aid to Kenya compared with Uganda" would read "Uganda compared
        # with Uganda".
        return None
    listed = joined(old, oxford=False)
    renamed: str | None = None
    if re.search(_named(listed), title):
        renamed = re.sub(_named(listed), lambda _: joined(new, oxford=False), title, count=1)
    elif (
        len(old) == len(new)
        and len(left) == len(arrived)
        and all(len(re.findall(_named(label), title)) == 1 for label in left)
    ):
        renamed = title
        for gone, came in zip(left, arrived, strict=True):
            renamed = re.sub(_named(gone), lambda _, came=came: came, renamed, count=1)
    if renamed is None or len(renamed) > _TITLE_CHARS:
        return None
    if any(re.search(_named(label), renamed) for label in left):
        return None
    return renamed


def _composed_title(block: Mapping[str, Any], card: UnitCard, period: str | None) -> str:
    """A title from `block`'s facts: what it measures (the words its sentence
    opens on, its `sentence_plan`'s `what` slot, else `concept_label`, else
    `measure_label`, else its shape's label), the places `card` shows, and
    `period`, whole and last, in at most `_TITLE_CHARS`. The places give way
    before the subject does: listed as far as they fit, then counted ("12
    places"), then left out, as they are when a place has no name
    (`_places_words`). The subject is cut, at a word, only when it alone
    leaves no room for the period."""
    resolved = block.get("resolved") or {}
    heading = next(
        (
            part.get("text")
            for part in resolved.get("sentence_plan") or ()
            if isinstance(part, Mapping) and part.get("axis") == "what"
        ),
        None,
    )
    measure = (
        (heading if isinstance(heading, str) and heading.strip() else None)
        or resolved.get("concept_label")
        or resolved.get("measure_label")
        or (resolved.get("shape") or {}).get("label")
    )
    measure = str(measure) if measure else "The data"
    subject = measure[:1].upper() + measure[1:]
    tail = f", {period}" if period else ""
    room = _TITLE_CHARS - len(tail)
    places = _places_words(card, block, room=room - len(subject) - 2)
    head = f"{subject}, {places}" if places else _cut_words(subject, room) or subject[:room]
    return head + tail


def _fitting(labels: list[str], room: int) -> str | None:
    """`labels` as a reader lists them in at most `room` characters: every one
    where they fit, else the first ones and "and N others". `None` when not
    even one fits."""
    whole = joined(labels, oxford=False)
    if len(whole) <= room:
        return whole
    for kept in range(len(labels) - 1, 0, -1):
        rest = len(labels) - kept
        words = joined([*labels[:kept], f"{rest} other" + ("s" if rest > 1 else "")], oxford=False)
        if len(words) <= room:
            return words
    return None


def _places_words(
    card: UnitCard, block: Mapping[str, Any], *, room: int = _TITLE_CHARS
) -> str | None:
    """The places `card` shows as a title states them in at most `room`
    characters: "France to Kenya" for a flow from one party to another, else
    every role's places in a list, each list cut to what fits (`_fitting`);
    where that does not fit, their count ("12 places"). `None` where even the
    count does not fit, or where a place has no name, since a title never
    shows a place by its ref."""
    labels = {**place_labels(block), **(card.labels or {})}
    shown = {role: refs for role, refs in drawn_places(card, block).items() if refs}
    if any(not labels.get(ref) for refs in shown.values() for ref in refs):
        return None
    named = {role: [labels[ref] for ref in refs] for role, refs in shown.items()}
    words: str | None
    whole_flow = (
        f"{joined(named.get('origin', []), oxford=False)} to "
        f"{joined(named.get('destination', []), oxford=False)}"
    )
    if set(named) == {"origin", "destination"} and len(whole_flow) <= room:
        words = whole_flow
    elif set(named) == {"origin", "destination"}:
        origin = _fitting(named["origin"], max((room - 4) // 2, 0))
        destination = (
            _fitting(named["destination"], room - 4 - len(origin)) if origin is not None else None
        )
        words = f"{origin} to {destination}" if origin and destination else None
    else:
        words = _fitting([label for labels_ in named.values() for label in labels_], room)
    if words is not None and len(words) <= room:
        return words
    count = sum(len(labels_) for labels_ in named.values())
    counted = f"{count} place" + ("s" if count != 1 else "")
    return counted if count and len(counted) <= room else None


def _shown_labels(move: ChangeMove) -> set[str]:
    """The labels of every place the card showed before `move`."""
    return {o.label for p in move.offer.places or () for o in p.chosen} | set(move.old)


def _changed_meta(
    name: str, text: str, *, shown: set[str], unit: str | None = None, summed: bool = False
) -> str | None:
    """A word of the card's meta after a change of years or places: the
    subtitle and the description, which the model wrote about the old years
    and places, are dropped, and an axis label is kept only when it names no
    year outside the unit's words (`unit`, `_unit_said`) and none of the
    places in `shown`, the ones the card showed. On a card on a sum
    (`summed`) an axis label naming any number outside the unit's words is
    dropped too, since it can count the members the old sum added up."""
    if name in {"subtitle", "description"}:
        return None
    bare = re.sub(unit, " ", text, flags=re.IGNORECASE) if unit is not None else text
    if summed and re.search(r"\d", bare):
        return None
    if _names_a_year(text, unit) or any(
        re.search(rf"(?<!\w){re.escape(label)}(?!\w)", text) for label in shown if label
    ):
        return None
    return text


async def _change_flow(  # noqa: PLR0911 -- one ending per step that can refuse the change
    *,
    recorder: _RecordingExecutor,
    surface: ToolSurface | None,
    conversation: ConversationState,
    move: UnitMove | ChangeMove,
    places: bool,
    provenance: ProvenanceStore | None,
    write_deadline_s: float,
) -> AsyncGenerator[EditEvent]:
    """`change_events`' steps, their frames numbered by `edit_event_frames`."""
    if surface is None:
        for event in _close("Changing a card in place is not enabled on this deployment."):
            yield event
        return
    described = await recorder(tool="describe_component", args={"component_id": move.component_id})
    if described.get("outcome") != "ok":
        for event in _refused("u1", "Read the card", _UNIT_UNCHANGED, described):
            yield event
        return
    stored = (described.get("component_body") or {}).get("stored_intent") or {}
    if stored.get("type") not in _CHART_TYPES:
        # The card is redrawn as a create of its stored chart, which names its type.
        logger.warning(
            "card change: %s stores no chart type (%r)", move.component_id, stored.get("type")
        )
        yield _step("u1", "Read the card", failed=_UNTYPED_CARD)
        for event in _close(f"{_UNIT_UNCHANGED} {_UNTYPED_CARD}"):
            yield event
        return
    yield _step("u1", "Read the card")

    move, drawn_at = _basis_move(move, stored, conversation, drawn=_drawn_period(described))
    read = await _read_change(surface, move, conversation)
    if isinstance(read, UnitRefused):
        if isinstance(move, UnitMove):
            words = unit_words(move.unit, move.offer)
            label = f"Read the data in {words[:1].lower()}{words[1:]}"
        else:
            label = f"Read the data for {move.words}"
        yield _step("u2", label, failed=read.reason)
        for event in _close(f"{_UNIT_UNCHANGED} {read.reason}"):
            yield event
        return
    label = f"Read the data {read.phrase}"
    # A unit change binds the card's other facets on the spec Search answered
    # (`resubmit_unit`); a change of years or places binds them all on the
    # fetch, so the data API elects none of them again.
    card = _changed_card(move, read)
    # The years held over the new places depend on the spec and its scope
    # alone, so Search reads them while the data is fetched. A change refused
    # meanwhile drops them with the card.
    years = asyncio.create_task(_with_years(surface, conversation, card, read))
    years.add_done_callback(lambda task: task.cancelled() or task.exception())
    try:
        if card.total is not None:
            # A card on a sum keeps the facets its retrieval was counted in,
            # read from that retrieval's frame, since the sum's own series may
            # not name them. The frame is described by the pair it is served
            # under, which the store's pair need not be.
            root = {"spec_id": card.total.served[0], "content_version": card.total.served[1]}
            viewed = await recorder(tool="describe_frame", args={"frame_ref": root})
            view = viewed.get("view") if viewed.get("outcome") == "ok" else None
            kept = root_facets(card, view) if isinstance(view, Mapping) else None
            if kept is None:
                refused = _SUM_UNREAD if not isinstance(view, Mapping) else _OTHER_BASIS
                yield _step("u2", label, failed=refused)
                for event in _close(f"{_UNIT_UNCHANGED} {refused}"):
                    yield event
                return
            card = replace(card, facets=kept or None)
        facets = (
            bound_facets(
                card, stored_block(conversation.turn_specs, conversation.turns, card.spec_id)
            )
            if isinstance(move, ChangeMove)
            else None
        )
        gated = await _gated_fetch(surface, recorder, conversation, move, card, read, facets)
        if isinstance(gated, str):
            yield _step("u2", label, failed=gated)
            for event in _close(f"{_UNIT_UNCHANGED} {gated}"):
                yield event
            return
        fetched, read = gated
        card = _gated_card(
            card,
            read,
            lambda spec_id: (
                read.specs.get(spec_id)
                or stored_block(conversation.turn_specs, conversation.turns, spec_id)
            ),
        )
        frame_refs = fetched.get("frame_refs") or []
        if fetched.get("outcome") != "ok" or not frame_refs:
            for event in _refused("u2", label, _UNIT_UNCHANGED, fetched):
                yield event
            return
        if fetched.get("rows") == 0:
            yield _step("u2", label, failed=_NO_DATA)
            for event in _close(f"{_UNIT_UNCHANGED} {_NO_DATA}"):
                yield event
            return
        frame_ref = frame_refs[0]
        # The spec each retrieval is served under, whose family ref a summed
        # retrieval's series carry (`_redrawn_intent`).
        family = (
            move.card.total.served[0]
            if move.card.total is not None
            else (stored.get("frame_ref") or {}).get("spec_id"),
            frame_ref.get("spec_id"),
        )
        if card.total is not None:
            # The new retrieval is summed only when its series share the unit,
            # source and method the card's sum was drawn with, since `aggregate`
            # would add two methods' figures, or label a sum of another unit as the
            # card's.
            viewed = await recorder(tool="describe_frame", args={"frame_ref": frame_ref})
            view = viewed.get("view") if viewed.get("outcome") == "ok" else None
            unlike = unlike_series(card, view) if isinstance(view, Mapping) else "unread"
            summed = (
                {"mixed": _MIXED_BASIS, "other": _OTHER_BASIS, "unread": _SUM_UNREAD}[unlike]
                if unlike is not None
                else await _summed_again(surface, provenance, card.total, fetched)
            )
            if isinstance(summed, str):
                yield _step("u2", label, failed=summed)
                for event in _close(f"{_UNIT_UNCHANGED} {summed}"):
                    yield event
                return
            frame_ref, total = summed
            card = replace(card, total=total)
        card = replace(card, years=(await years).years)
    finally:
        years.cancel()
    yield _step("u2", label)

    # The card left the canvas while its data was read. The change is
    # refused as the route refuses a card off the canvas, and nothing is
    # written.
    gone = (_step("u3", "Redraw the card", failed=UNIT_GONE_NOTE), EditClosed(UNIT_GONE_NOTE))
    if _block_index(conversation.composition, move.component_id) is None:
        for event in gone:
            yield event
        return

    draft, retitle = _redrawn_intent(stored, frame_ref, move, family=family)
    # A retrieval's rows are read at the pair the store holds them under, as
    # `make_charts` reads a fetched frame's; a sum's at its own pair.
    store_refs = fetched.get("store_refs") or [None]
    pair = (
        frame_store_ref({"ref": frame_ref, "store_ref": store_refs[0]})
        if card.total is None
        else dict(frame_ref)
    )
    decided = await _redrawn(
        recorder,
        stored=stored,
        draft=draft,
        move=move,
        frame_ref=frame_ref,
        pair=pair,
        write_deadline_s=write_deadline_s,
        drawn_at=drawn_at,
    )
    if isinstance(decided, str):
        yield _step("u3", "Redraw the card", failed=decided)
        for event in _close(f"{_UNIT_UNCHANGED} {decided}"):
            yield event
        return
    if not isinstance(decided, _EditDecided):
        for event in _refused("u3", "Redraw the card", _UNIT_UNCHANGED, decided):
            yield event
        return
    intent = decided.written
    written = await recorder(tool="write_component", args={"intent": intent})
    if written.get("outcome") != "ok" or not written.get("component"):
        for event in _refused("u3", "Redraw the card", _UNIT_UNCHANGED, written):
            yield event
        return
    if strayed_facets(card, written["component"].get("fact_summary")):
        yield _step("u3", "Redraw the card", failed=_OTHER_BASIS)
        for event in _close(f"{_UNIT_UNCHANGED} {_OTHER_BASIS}"):
            yield event
        return
    # A fetch widened to the periods a key number's change compares can hold
    # the year before the one asked and not that year for the series the card
    # selects, and the platform then draws the year before under a title
    # naming the year asked. A stat card always states the year it draws, so
    # one that states none is refused too.
    if drawn_at is not None and drawn_year(written["component"]) != drawn_at:
        yield _step("u3", "Redraw the card", failed=_NO_DATA)
        for event in _close(f"{_UNIT_UNCHANGED} {_NO_DATA}"):
            yield event
        return
    shown = read.phrase.removeprefix("in ").removeprefix("for ")
    # The record names the arguments that draw the card, so the next turn's
    # model fetches what the card draws.
    summed_with = (
        ""
        if card.total is None
        else f", then aggregate {json.dumps(card.total.parameters, sort_keys=True)}"
    )

    def line(fetch_args: Mapping[str, Any]) -> str:
        return (
            f"Changed {move.title} to {shown} "
            f"(get_data {json.dumps(fetch_args, sort_keys=True)}{summed_with})."
        )

    # A card fetched over a scope is served under a spec of its own, which its
    # lineage names. The record and the card's entry name that spec with the
    # card's arguments, and the turn keeps its identity, as the card is
    # written, so a turn cut after the card lands still names it.
    served = (
        _served_retrieval(recorder.card_lineage(written["component"]))
        if read.scope is not None and read.part is None
        else None
    )
    fetched_with = card.fetch_args(served[0], None) if served is not None else None
    unit_served: dict[str, Any] | None = None
    if read.part is not None:
        # A card drawn on a default's series is named by the part the series
        # stood for and the unit it is served in, so no surface the model
        # reads names the series.
        asked = move.scope if isinstance(move, ChangeMove) else move.card.scope
        fetched_with = card.fetch_args(read.part.spec_id, asked, facets=read.part.facets)
        unit_served = read.part.unit_served
        record_line = (
            f"Changed {move.title} to {shown} "
            f"(get_data {json.dumps(fetched_with, sort_keys=True)}{summed_with}; "
            f"{_served_words(unit_served)})."
        )
    elif fetched_with is not None:
        record_line = line(fetched_with)
    elif read.scope is None:
        record_line = f"Changed {move.title} to {shown} ({read.spec_id})."
    else:
        record_line = line(card.fetch_args(read.spec_id, read.scope, facets=facets))
    display_line = f"Change {move.title} to {shown}."
    held = (
        {served[0]: RecordedIdentity(identity=dict(served[1])).model_dump(mode="json")}
        if served is not None
        else {}
    )

    def record(work: ConversationState) -> None:
        work.turn_user_message = record_line
        if served is None:
            work.turn_readings = [*work.turn_readings, *read.readings]
        if isinstance(move, UnitMove):
            # The unit picked decides the prices of the card's spec, of the
            # part a default's series on it stood for, of the spec Search read
            # in the unit and of the retrieval a scope-served card draws,
            # whether or not Search reads that retrieval again below.
            linked = [link["part"] for link in work.unit_defaults().get(move.card.spec_id, ())]
            work.user_prices(
                [
                    move.card.spec_id,
                    *linked,
                    read.spec_id,
                    *([served[0]] if served is not None else []),
                ],
                move.unit,
            )
        if held:
            work.turn_identities = {**work.turn_identities, **held}
        if read.served is not None:
            # The series the change resolved is linked to its part, as a
            # fetch links the series it resolves.
            work.turn_unit_defaults = merged_links(
                work.turn_unit_defaults, {read.served.spec_id: [read.served.link]}
            )

    # The card shows the change. The record keeps the sentence and the
    # spec_id for the next turn's model, and a state read shows neither.
    closed = EditClosed(
        _closing(f"The card now shows {shown}.", decided.sentence),
        shown=False,
        user_display=display_line,
    )
    landed: asyncio.Future[SwapLanded] | None = (
        asyncio.get_running_loop().create_future() if held else None
    )
    swap = _swapped(
        recorder,
        conversation,
        component=written["component"],
        old_component_id=move.component_id,
        step_id="u3",
        step_label="Redraw the card",
        closed=closed,
        specs=read.specs or None,
        also=record,
        rewrite=retitle,
        unit=isinstance(move, UnitMove),
        places=places,
        # The card left the canvas while it was written.
        gone=gone,
        card=card,
        intent=intent,
        closes=landed is None,
        landed=landed,
        fetched=fetched_with,
        unit_served=unit_served,
        cut=decided.cut,
    )
    yield swap
    if landed is None or served is None:
        return
    spec_id, identity = served
    # The card's frames are sent before the read below starts, and a card
    # that never landed is not read.
    if await landed is SwapLanded.GONE:
        yield ChangeRecorded(closed=swap.closed)
        return
    title = intent.get("title")
    drawn = await _drawn_readings(
        surface,
        spec_id=spec_id,
        identity=identity,
        origin=move.block,
        reading=lambda: (
            move.reading
            if isinstance(move, UnitMove)
            else stored_reading(conversation.turn_readings, conversation.turns, move.card.spec_id)
        ),
        variable=title if isinstance(title, str) and title else move.title,
    )
    if drawn is None:
        yield ChangeRecorded(closed=swap.closed)
        return
    readings, block = drawn

    def recorded(work: ConversationState) -> bool:
        work.turn_readings = [*work.turn_readings, *readings]
        return False

    yield ChangeRecorded(closed=swap.closed, change=recorded, specs={spec_id: block})


async def _summed_again(  # noqa: PLR0911 -- one sentence per way the sum fails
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
    ends on: no figures for a sum with no rows, else `_SUM_UNREAD`, or the
    sentence for the code `aggregate` refused with."""
    refs = fetched.get("store_refs") or fetched.get("frame_refs") or []
    root = refs[0] if refs and isinstance(refs[0], Mapping) else {}
    root_pair = (root.get("spec_id"), root.get("content_version"))
    shown = (fetched.get("frame_refs") or [{}])[0]
    served = (shown.get("spec_id"), shown.get("content_version"))
    if not all(isinstance(part, str) and part for part in (*root_pair, *served)):
        return _SUM_UNREAD
    try:
        answer = await surface.call_tool(
            op=_AGGREGATE, arguments={**total.parameters, "frame_ref": dict(root)}
        )
    except ToolSurfaceUnavailableError as exc:
        logger.warning("a card's sum was not worked out again: %s", exc)
        return _SUM_UNREAD
    result = answer.structured_content or {}
    if answer.is_error:
        logger.info("a card's sum was refused (%s): %s", result.get("code"), result.get("message"))
        return failure_detail(result)
    spec_id, content_version = result.get("spec_id"), result.get("content_version")
    if not isinstance(spec_id, str) or not isinstance(content_version, str):
        return _SUM_UNREAD
    if result.get("rows") == 0:
        return _NO_DATA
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
            return _SUM_UNREAD
    summed = SummedFrame(
        frame=(spec_id, content_version),
        root=(str(root_pair[0]), str(root_pair[1])),
        served=(str(served[0]), str(served[1])),
        parameters=dict(total.parameters),
    )
    return {"spec_id": spec_id, "content_version": content_version}, summed


def _drawn_period(described: Mapping[str, Any]) -> str | None:
    """The period a stat card's stored revision draws, as its resolved payload
    (`describe_component`'s `resolved_payload`) states it: `2022`, `2022-06` or
    `2022-06-15`; `None` for any other card, or a read that carried none."""
    envelope = described.get("resolved_payload")
    drawn = envelope.get("component") if isinstance(envelope, Mapping) else None
    if not isinstance(drawn, Mapping) or drawn.get("type") != "stat_card":
        return None
    period = drawn.get("period")
    return period if isinstance(period, str) else None


def _basis_move(
    move: UnitMove | ChangeMove,
    stored: Mapping[str, Any],
    conversation: ConversationState,
    *,
    drawn: str | None,
) -> tuple[UnitMove | ChangeMove, int | None]:
    """`move` with its fetch widened to the periods the change of a key number
    stored as `stored` compares (`harness.card_unit.basis_window`), and the
    year the card draws, which its redraw must still draw; `move` as given and
    `None` for any other move. A key number shows one year, so a change of its
    years or places fetches that year alone, and its change would have no
    earlier period to compare.

    Only a key number drawn at a year (`drawn`, the period its stored revision
    draws) widens: a month's or a day's is fetched by its year, which draws the
    latest month or day the new year holds, not the one stored. A key number on a
    sum (`UnitCard.total`) does not, since its members can differ from year to
    year and its change would compare unlike totals. The fetch widens only where
    it binds every facet the card was drawn with (`harness.card_unit.facets_held`),
    and, for a series a fetch served by default, where the default's link binds
    them (`_default_of`), so the data API elects no other over the wider years."""
    if not isinstance(move, ChangeMove) or not move.card.single or move.card.total is not None:
        return move, None
    window = move.scope.get("window")
    if (
        stored.get("type") != "stat_card"
        or not isinstance(stored.get("change"), Mapping)
        or not isinstance(window, Mapping)
        or not isinstance(drawn_at := window.get("end_year"), int)
        or drawn is None
        or not (len(drawn) == 4 and drawn.isdigit())
    ):
        return move, None
    block = stored_block(conversation.turn_specs, conversation.turns, move.card.spec_id)
    if not facets_held(move.card, block):
        return move, None
    if (held := _default_of(conversation, move.card.spec_id)) is not None and not set(
        move.card.facets or {}
    ) <= set(held[0].get("facets") or {}):
        return move, None
    offered = move.offer.window
    years = years_held(block) if block is not None else None
    first_year = offered.first_year if offered is not None else years[0] if years else None
    widened = basis_window(
        window,
        stored,
        years_moved=isinstance(move.change, WindowChange),
        first_year=first_year,
    )
    return replace(move, scope={**move.scope, "window": widened}), drawn_at


def _changed_card(move: UnitMove | ChangeMove, read: _Read) -> UnitCard:
    """The card `move` redraws, reading `read`'s spec over its scope. A unit
    change drops the unit the card was drawn in from its bound facets, which
    the new card's own drawn facets replace (`encoded`)."""
    facets = move.card.facets
    if isinstance(move, UnitMove) and facets:
        facets = {axis: ref for axis, ref in facets.items() if axis != "unit"} or None
    return replace(move.card, spec_id=read.spec_id, scope=read.scope, facets=facets)


async def _with_years(
    surface: ToolSurface, conversation: ConversationState, card: UnitCard, read: _Read
) -> UnitCard:
    """`card` with the years its spec holds over the places its scope names,
    read from Search (`harness.unit_switch.scope_years`) when its scope names
    other places than the spec's block and the card holds none for them: one
    Search read of the card's spec over those places, with the facets and
    `include` its fetch binds (`harness.card_unit.years_identity`), made only
    after a change that leaves the card on other places than its block's. A
    read that fails leaves the card with no years, and it offers none
    (`harness.card_unit.card_changes`)."""
    block = read.specs.get(read.spec_id) or stored_block(
        conversation.turn_specs, conversation.turns, read.spec_id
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
    years = await scope_years(surface, identity=years_identity(card, block))
    if years is None:
        return replace(card, years=None)
    first, last, gaps = years
    return replace(
        card,
        years=ScopeYears(
            spec_id=card.spec_id, entities=entities, first=first, last=last, gaps=gaps
        ),
    )


def _read_again(move: UnitMove, resubmitted: UnitResubmitted) -> list[dict[str, Any]]:
    """The readings, as JSON, of the part Search answered for the card's spec
    in the new unit, named and asked as the reading it replaces."""
    reading = move.reading
    return _part_readings(
        resubmitted.part,
        reading=reading,
        variable=(reading.text if reading is not None else None) or move.title,
    )


def _served_retrieval(lineage: CardLineage | None) -> tuple[str, Mapping[str, Any]] | None:
    """The spec_id the one retrieval a written card's `lineage` reads is
    served under, and its identity, as `harness.card_unit.unit_card` reads
    them: the member's served spec_id and its manifest's
    `definition.identity`. `None` for a card on more than one retrieval, and
    for a member that states either not at all, since a served spec with no
    identity on record cannot be read again or resubmitted later."""
    if lineage is None or len(lineage.lineage) != 1:
        return None
    (member,) = lineage.lineage
    spec_id = member.served_ref["spec_id"]
    if not isinstance(spec_id, str) or not spec_id:
        return None
    identity = (member.manifest.get("definition") or {}).get("identity")
    if not isinstance(identity, Mapping):
        logger.info(
            "the lineage of %s states no identity, so the turn names the card's own spec", spec_id
        )
        return None
    return spec_id, identity


# How long the read again of a changed card's retrieval may take. The card has
# landed, and the read only adds a reading to the turn's record, so it must not
# hold the turn open for long.
DRAWN_READ_DEADLINE_S = 10.0


async def _drawn_readings(
    surface: ToolSurface,
    *,
    spec_id: str,
    identity: Mapping[str, Any],
    origin: Mapping[str, Any],
    reading: Callable[[], SearchReading | None],
    variable: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """The readings, as JSON, and the block of the part Search answers for
    `identity`, the one a changed card's retrieval is served under as
    `spec_id`: one `resolve_definition` call within
    `DRAWN_READ_DEADLINE_S`, its part read as `_part_readings` reads one,
    named `variable` and asked as `reading` gives. `None`, with a warning
    naming `spec_id` and the reason, when Search refuses it, cannot answer in
    time, or answers a part that is not `definite` under `spec_id` with its
    identity (`resolved_spec`), or when anything else raises: the card has
    landed, so no fault here fails the turn.

    The block and the readings hold the rows and source constraints of the
    search that served `origin`, the block of the card's own spec, where they
    still name the parties Search answers for `identity`
    (`translator.discovery.resolve_definition_at`): a change of years keeps
    them all, and a change of places drops the rows of the side it moves."""
    try:
        async with asyncio.timeout(DRAWN_READ_DEADLINE_S):
            part = await resolve_definition(
                surface, spec_id=spec_id, identity=identity, named_by=origin
            )
        resolved = resolved_spec(part, spec_id=spec_id)
        return _part_readings(part, reading=reading(), variable=variable), dict(resolved)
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
    digest = resolver_digest({"parts": [dict(part)]})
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
        share_sides=[reading.share_over] if reading is not None else (),
    )
    return list(state.get(ORCHESTRATOR_SEARCHES_KEY) or ())


async def _edit_flow(  # noqa: PLR0911 -- one ending per refusal of the edit
    *,
    recorder: _RecordingExecutor,
    edit_model: Any,
    conversation: ConversationState,
    component_id: str,
    message: str,
    places: bool,
    write_deadline_s: float,
) -> AsyncGenerator[EditEvent]:
    """A revise patches the card's title, select, window, order and change; a type
    or `frame_ref` recreates it, and the studio replaces the block in place. The old
    component stays readable at its prior revisions.

    An edit naming anything the card draws is decided over its frame's rows as a
    create is (`_decided_edit`): the select, window, order and change it writes pass
    the rules a create meets, and the reply ends on a code-written sentence for a cut
    or a dropped change. An edit naming nothing drawn, such as a title alone, is
    written as drafted and reads no rows. `write_deadline_s` bounds each write, which
    the reads before them leave time for (`_read_bound`).

    Its frames carry `seq` 0 until `edit_event_frames` numbers them, in the
    order this yields them.
    """
    c = conversation

    described = await recorder(tool="describe_component", args={"component_id": component_id})
    if described.get("outcome") != "ok":
        for frame in _refused("e1", "Read the card", "I couldn't open that card.", described):
            yield frame
        return
    body = described.get("component_body") or {}
    stored = body.get("stored_intent") or {}
    current_revision = int(body.get("revision") or 1)
    yield _step("e1", "Read the card")

    viewed: dict[str, Any] | None = None
    if isinstance(stored.get("frame_ref"), Mapping):
        viewed = await _described(recorder, stored["frame_ref"])
    frame_view = _view_of(viewed) or {}

    if edit_model is None:
        for frame in _close("Card edits are not enabled on this deployment."):
            yield frame
        return
    drafted = await edit_model(message=message, stored_intent=stored, frame_view=frame_view)
    patch = drafted.get("patch")
    recreate = drafted.get("recreate")
    text = str(drafted.get("text") or "")
    if not patch and not recreate:
        for frame in _close(text or "That edit isn't possible for this card's data."):
            yield frame
        return
    if recreate and not patch:
        recreate = _retyped(recreate, stored)
    edit = _drafted_edit(stored, patch=patch, recreate=None if patch else recreate)
    if patch:
        patch = _named_patch(patch, edit)
        if not patch:
            # The patch named only an order the card cannot take.
            for frame in _close("That edit isn't possible for this card's data."):
                yield frame
            return

    decided: _EditDecided | None = None
    # A narration note or a source card draws no chart, so its draft goes to the
    # platform as drafted, which states what such a card takes.
    if edit.draws and stored.get("type") in _CHART_TYPES:
        made = await _decided_edit(
            recorder,
            component_id=component_id,
            stored=stored,
            edit=edit,
            drafted=patch or recreate,
            recreate=not patch,
            viewed=viewed,
            write_deadline_s=write_deadline_s,
        )
        if made is not None and not isinstance(made, _EditDecided):
            for frame in _refused("e2", "Apply the edit", _EDIT_REFUSED, made):
                yield frame
            return
        decided = made
        if patch and decided is not None:
            patch = decided.patch or {
                # Sent as stored, so the platform answers with its head, which catches a
                # canvas behind it up (`_canvas_is_behind`).
                key: stored.get(key)
                for key in patch
                if key in (*_DECIDED_KEYS, "title")
            }
    if decided is None and patch:
        # Written as drafted, so the patch states its change itself: one it names from
        # the stored frame's view, and for an edit drawing nothing, such as a title
        # alone, the stored change as `/mcp`'s `chart` states it on a title revise.
        if edit.draws or "change" in patch:
            patch = _stated_draft(patch, patch.get("select", stored.get("select")), frame_view)
        elif (change := stored_stated_change(stored, body.get("fact_summary"))) is not None:
            patch["change"] = change
    sentence = decided.sentence if decided is not None else ""
    cut = decided.cut if decided is not None else None

    write_token = c.write_tokens.get(component_id)
    # Set when the revise was refused because the new select needs another frame.
    moved = False
    if patch and write_token:
        revise_args: dict[str, Any] = {
            "intent": patch,
            "component_id": component_id,
            WRITE_TOKEN_KEY: write_token,
        }
        if stored.get("frame_ref"):
            # The executor reads the card's lineage by this frame, which the
            # card's stored intent read above names.
            revise_args[CARD_FRAME_KEY] = stored["frame_ref"]
        written = await recorder(tool="write_component", args=revise_args)
        moved = (written.get("refusal") or {}).get(
            "code"
        ) == HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME
    if patch and write_token and not moved:
        if written.get("outcome") != "ok" or not written.get("component"):
            frames = _refused(
                "e2",
                "Apply the edit",
                _refused_lead(written, unreadable=_UNREADABLE_REVISE_LEAD),
                written,
            )
        elif _is_no_op(written["component"], current_revision) and not _canvas_is_behind(
            conversation, component_id, written["component"]
        ):
            # The platform treats an effectively-equal patch as a no-op.
            yield _step("e2", "Apply the edit")
            frames = _close(
                _closing("The card already looks like that; nothing changed.", sentence)
            )
        else:
            component = written["component"]
            token = recorder.write_token(component)
            revised = component_revised(component, component_id, patch)
            yield _step(
                "e2",
                "Apply the edit",
                produced=StepProduced(component_id=component_id, revision=revised.revision),
            )
            caught_up = _is_no_op(component, current_revision)
            title = _block_title(component) if caught_up else patch.get("title")
            lineage = recorder.card_lineage(component)
            runs = card_runs(component, lineage)
            offered = _revised_card(
                c,
                component_id,
                component,
                lineage,
                _merge_patch(stored, patch),
                places=places,
                cut=cut,
            )
            revised = revised.model_copy(update={"card_changes": offered.changes})
            frames: list[EditEvent] = [revised]

            def revise(work: ConversationState) -> bool:
                if token:
                    work.write_tokens = {**work.write_tokens, component_id: token}
                _record_revision(
                    work,
                    component_id=component_id,
                    component=component,
                    revision=revised.revision,
                    title=title,
                    runs=runs,
                )
                entry = work.components[component_id]
                if offered.card is None:
                    entry.pop(CARD_UNIT_KEY, None)
                else:
                    entry[CARD_UNIT_KEY] = offered.card
                return _refresh_block(
                    work, component_id=component_id, revision=revised.revision, title=title
                )

            frames.append(CanvasChange(revise, lineage=lineage))
            held_line = _held_line(
                conversation,
                component_id=component_id,
                runs=runs,
                reframed=_reframes(stored, _merge_patch(stored, patch)),
            )
            closing = _closing(text or "Done -- the card was updated.", sentence)
            frames.append(EditClosed(closing, held_line=held_line))
        for frame in frames:
            yield frame
        return

    if patch:
        named = next((field for field in _CREATE_ONLY_FIELDS if field in patch), None)
        if named is not None:
            create_only = harness_refusal(
                code=HarnessCode.FIELD_CREATE_ONLY,
                message=f"{named!r} is create-only and cannot be revised",
            )
            for frame in _refused("e2", "Apply the edit", _EDIT_REFUSED, {"refusal": create_only}):
                yield frame
            return
        intent = decided.written if decided is not None else _merge_patch(stored, patch)
        if moved:
            step_label = "Rebuild the card"
            closing = _closing(text or "Done -- the card was rebuilt with your change.", sentence)
        else:
            step_label = "Rebuild as a new card"
            # The model drafted `text` for an in-place revise; this is a new card.
            closing = _closing(_REBUILT_TEXT, sentence)
    else:
        if decided is not None:
            intent = decided.written
        else:
            intent = {
                **_stated_draft(recreate, recreate.get("select"), frame_view),
                "frame_ref": stored.get("frame_ref"),
            }
        step_label = "Rebuild the card"
        closing = _closing(text or "Done -- the card was rebuilt with your change.", sentence)
    written = await recorder(tool="write_component", args={"intent": intent})
    if written.get("outcome") != "ok" or not written.get("component"):
        lead = _refused_lead(written, unreadable=_UNREADABLE_LEAD)
        for frame in _refused("e2", step_label, lead, written):
            yield frame
        return
    yield _swapped(
        recorder,
        c,
        component=written["component"],
        old_component_id=component_id,
        step_id="e2",
        step_label=step_label,
        closed=EditClosed(closing),
        places=places,
        reframed=_reframes(stored, intent),
        # The rebuild draws the old card's frame, so it reads what the old
        # card read: its scope, the labels a change set, and its places.
        card=UnitCard.from_json((c.components.get(component_id) or {}).get(CARD_UNIT_KEY)),
        intent=intent,
        cut=cut,
    )


def _swapped(
    recorder: _RecordingExecutor,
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
    `UnitCard` with its entry (`harness.card_unit`), its Search block read
    from `specs` and else from the conversation, places among its offers
    where `places` says Search's places door is on. `card` is the `UnitCard` a
    change fetched the new card as, or the old card's for an Edit Card
    rebuild, which draws the same frame. Without it the card is read off its
    frame (`unit_card`). Its encoding follows `intent`, the new card's
    written intent (`harness.card_unit.encoded`). A card that a change
    fetched over a scope names its `get_data` arguments in its entry
    (`FETCHED_KEY`), which the next turn's model reads. `also` makes the
    write's other changes, and `specs` joins the turn's blocks once it
    commits. `rewrite` rewrites the words of the slot's card meta for a
    change of the card in place, and `unit` marks a unit change, which drops
    the card from a `comparison` hint (`_replace_block`). Given `gone`, the
    swap needs the old card's slot: a canvas that no longer holds it, read
    under the write's lock, takes only the new card's write token, so the
    conversation keeps the card it wrote off the canvas, and the edit ends on
    `gone`. A `closed` that is shown carries the held line (`_held_line`),
    `reframed` saying whether the new card draws another window or frame than
    the old. A swap that does not `closes` leaves the edit open for the
    `ChangeRecorded` that ends it on `closed`, and sets `landed` once its
    write commits. `fetched`, when given, is the card's `FETCHED_KEY` in
    place of its spec over its scope, and `unit_served` the unit it is served
    in where it names the part a default's series stood for
    (`UNIT_SERVED_KEY`). `cut` says whether an edit cut the new card to its
    largest members, None to keep the card's own (`harness.card_unit.encoded`)."""
    plan = (conversation.components.get(old_component_id) or {}).get(PLAN_LINK_KEY)
    created = component_created(component, step_id=step_id, plan=plan)
    token = recorder.write_token(component)
    lineage = recorder.card_lineage(component)
    blocks = ConversationBlocks(conversation.turn_specs, conversation.turns, specs)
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
        created.unit_change = card_unit_change(card, block)
        created.card_changes = card_changes(
            card, block, fact_summary=component.get("fact_summary"), places=places
        )
    # The facets a later fetch of the card binds, which the next turn's model
    # reads with the rest of its `get_data` arguments.
    fetched_facets = bound_facets(card, blocks.get(card.spec_id)) if card is not None else None
    kept = (
        card.as_json()
        if card is not None
        and kept_card(card, blocks.get(card.spec_id), fact_summary=component.get("fact_summary"))
        else None
    )
    runs = card_runs(component, lineage)
    if closed.shown:
        held_line = _held_line(
            conversation, component_id=old_component_id, runs=runs, reframed=reframed
        )
        closed = replace(closed, held_line=held_line)

    def swap(work: ConversationState) -> SwapLanded:
        if token:
            work.write_tokens = {**work.write_tokens, created.component_id: token}
        if (
            gone is not None
            and _block_index(work.composition, old_component_id) is None
            and _block_index(work.composition, created.component_id) is None
        ):
            return SwapLanded.GONE
        entry = _digest_entry(component)
        if kept is not None:
            entry[CARD_UNIT_KEY] = kept
        if fetched is not None:
            entry[FETCHED_KEY] = dict(fetched)
            if unit_served is not None:
                entry[UNIT_SERVED_KEY] = dict(unit_served)
        elif card is not None and card.scope:
            named = _defaulted_part(work, card.spec_id)
            if named is None:
                entry[FETCHED_KEY] = card.fetch_args(
                    card.spec_id, card.scope, facets=fetched_facets
                )
            else:
                # A card on a default's series names the part it stood for.
                entry[FETCHED_KEY] = card.fetch_args(named.spec_id, card.scope, facets=named.facets)
                entry[UNIT_SERVED_KEY] = named.unit_served
        if card is not None and card.total is not None:
            entry[SUMMED_KEY] = {"tool": "aggregate", "arguments": dict(card.total.parameters)}
        if plan is not None:
            entry[PLAN_LINK_KEY] = plan
        work.components[created.component_id] = entry
        work.turn_components.append(
            _turn_component_entry(
                component_id=created.component_id,
                type=created.type,
                title=_block_title(component),
                action="recreated",
                window=entry.get("time"),
                runs=runs,
            )
        )
        if also is not None:
            also(work)
        swapped = _replace_block(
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
        step=_step(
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


def _step(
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


def _close(text: str) -> list[EditEvent]:
    return [EditClosed(text)]


def _held_line(
    conversation: ConversationState,
    *,
    component_id: str,
    runs: Mapping[str, Any],
    reframed: bool,
) -> str | None:
    """The sentences on the partial and projected years the edited card
    draws or left out (`harness.turn_records.held_back_line` over its
    `runs`, `harness.studio_state.card_runs`), as a turn drawing the card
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
        for cards in [*records, conversation.turn_components]
        for card in cards
        if isinstance(card, Mapping) and card.get("component_id") == component_id
    ]
    return entries[-1].get(TURN_CARD_RUNS) if entries else None


def _reframes(stored: Mapping[str, Any], intent: Mapping[str, Any]) -> bool:
    """Whether `intent` draws another window or frame than the card's
    `stored` intent."""
    return any(intent.get(key) != stored.get(key) for key in ("window", "frame_ref"))


def _refused(step_id: str, label: str, lead: str, result: dict[str, Any]) -> list[EditEvent]:
    """The failed step and the closing message of a call that was refused.
    Both give the sentence for the refusal's code, or the `sentence` the result
    carries in its place (`_edit_refused`). Its message, which is written for a
    model, goes to the log."""
    refusal = result.get("refusal")
    refusal = refusal if isinstance(refusal, dict) else {}
    logger.info("card edit refused (%s): %s", refusal.get("code"), refusal.get("message"))
    sentence = result.get("sentence") or failure_detail(refusal)
    return [
        _step(step_id, label, failed=sentence),
        *_close(" ".join(part for part in (lead, sentence) if part)),
    ]


def _is_no_op(component: dict[str, Any], current_revision: int) -> bool:
    """Whether a revise left the card at the revision it held."""
    revision = component.get("revision")
    return isinstance(revision, int) and revision <= current_revision


def _canvas_is_behind(
    conversation: ConversationState, component_id: str, head: dict[str, Any]
) -> bool:
    """Whether the conversation shows an older revision than `head`, a readable
    head the platform stored for an earlier edit. That edit's reply never
    reached the harness (a timeout), or its canvas write failed. The card is
    behind when its digest entry, or its canvas block where it has one, is
    below the head. A no-op write over such a head is applied as a revise, so
    the card catches up. A card with no block (held, or removed) is judged by
    its digest entry alone."""
    head_revision = head["revision"]
    recorded = (conversation.components.get(component_id) or {}).get("revision")
    if isinstance(recorded, int) and recorded < head_revision:
        return True
    composition = conversation.composition
    blocks = composition.blocks if composition is not None else []
    return any(
        block.component_id == component_id and block.revision < head_revision for block in blocks
    )


def _refused_lead(result: dict[str, Any], *, unreadable: str) -> str:
    """What a closing message says before the sentence for a refused write. It is
    `unreadable` when the platform stored a card the harness cannot read."""
    code = (result.get("refusal") or {}).get("code")
    return unreadable if code == HarnessCode.STORED_CARD_UNREADABLE else _EDIT_REFUSED


def _merge_patch(stored: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """`patch` applied to `stored` as apis `assembler.merge.merge_intent`
    applies a revise patch (RFC 7386 as the platform names it), at the top
    level only: absent keys survive, `null` deletes, and any other value
    replaces whole, objects and arrays included."""
    merged = dict(stored)
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


# The intent fields `decide` works out on an edit; the edit's other fields go around it.
_DECIDED_KEYS = ("select", "window", "order", "change")

# The longest one read before an edit's write may take: the card's lineage, or its
# frame's rows; a kinds read runs under `_time_before_writes` instead. The edit
# request's outer limit is its turn budget's wall bound (`Settings.turn_wall_s`, 600 s,
# started for the request by `harness.studio.routes._set_turn_context`), inside Cloud Run's
# 900 s request timeout; the website's Studio proxy sets none. A read is cut shorter so
# that the edit's writes still fit inside the wall bound: the revise, then the rebuild
# that follows a revise refused for another frame (`_EDIT_WRITES`), each bounded by
# `Settings.mcp_call_timeout_s` (`write_component` names no deadline of its own). A
# card's change of unit, years or places (`change_events`) reads under the same bound:
# it makes one write, then reads its retrieval again within `DRAWN_READ_DEADLINE_S`,
# which the second write's reserve covers.
_EDIT_READ_S = 20.0
_EDIT_WRITES = 2

# Lineage reads that ran past their bound, held until they finish their cleanup, and
# kinds reads the edit stopped waiting for, left to run on so a `get_data` mint they
# sent ends.
_ABANDONED_READS: set[asyncio.Task[Any]] = set()


def _change_sentence(refused: ChartRefusal) -> bool:
    """Whether a card change `decide` refused as `refused` reads `_refusal_sentence`:
    only where the change's own controls can meet it, a shorter span of years, as a
    chart's points over the limit and a table's rows over the limit ask. Every other
    rule asks for an edit of the places or measures named, which a change of unit,
    years or places cannot make, so it reads its code's sentence."""
    fix = refused.refusal.get("fix") or {}
    return refused.rule == "points_over_limit" or (
        refused.rule == "over_limit" and fix.get("limit") == "MAX_TABLE_ROWS"
    )


# Why a headline's change was dropped (`harness.cards.charts.intent.ChangeDropped`), in the
# words the edit's reply ends on.
_CHANGE_DROPPED: dict[ChangeDropped, str] = {
    "no_earlier_period": "the data holds no period before the one it shows",
    "one_period": "the data covers one period",
    "unread": "the data could not be read just now to check it",
    "not_held": "the data holds no value at one of the periods it compares",
    "not_positive": "the data holds no positive value at the period it would compare against",
}

# Why a window the edit asked for was left out (`ChartIntent.window_dropped`): the
# card's data covers one span, which the card shows whole.
_WINDOW_DROPPED = (
    "The card shows the whole span its data covers, so the years asked for were left out."
)


def _read_bound(write_deadline_s: float) -> float:
    """How long one read of an edited card's lineage or rows may take
    (`_EDIT_READ_S`): no longer than `_time_before_writes`, and none at all when that
    leaves no time."""
    left = _time_before_writes(write_deadline_s)
    return _EDIT_READ_S if left is None else min(_EDIT_READ_S, left)


def _time_before_writes(write_deadline_s: float) -> float | None:
    """The turn's time left (`turn_time_left`) less the deadlines of the edit's writes,
    none below zero; None when the turn states no bound. A kinds read runs under it
    alone, as `make_charts` bounds its own by the turn's time left, since a cold
    re-mint can take longer than `_EDIT_READ_S`."""
    left = turn_time_left()
    return None if left is None else max(0.0, left - _EDIT_WRITES * write_deadline_s)


def _drafted_order(order: Any, *, type_: Any) -> Order | None:
    """The `Order` a drafted `order` names on a `type_` card: None on a type that takes
    no order (`_ORDERED_TYPES`), and for an order whose shape the platform refuses,
    which is logged."""
    if type_ not in _ORDERED_TYPES:
        return None
    valid = (
        isinstance(order, dict)
        and set(order) <= {"by", "direction", "period"}
        and order.get("by") == "value"
        and order.get("direction") in {"ascending", "descending"}
        and ("period" not in order or (isinstance(order["period"], str) and order["period"]))
    )
    if not valid:
        logger.warning("card edit dropped an invalid order: %r", order)
        return None
    return Order(order["direction"], order.get("period"))


def _patched[T](patch: Mapping[str, Any], key: str, value: T | None) -> Named[T]:
    """What a patch names of `key`: not named when absent, cleared when null, else
    `value`, the field as the edit reads it."""
    if key not in patch:
        return None
    if patch[key] is None:
        return CLEARED
    return value


def _retyped(recreate: Mapping[str, Any], stored: Mapping[str, Any]) -> Mapping[str, Any]:
    """`recreate`, a draft rebuilding the `stored` card, with the change a stat card built
    from another type states (`harness.chart_intent.new_headline_change`), as `/mcp`'s
    headline recipe does: the one the draft names, none for a draft naming `change`
    null, which asks for the value alone, or else the default. Every write of the
    rebuild carries it, stated in the unit of the frame that write reads: `decide`
    states it from the rows it reads, and a draft written as drafted from its frame's
    view (`_stated_draft`). Any other draft is `recreate` as it is."""
    if recreate.get("type") != "stat_card" or stored.get("type") == "stat_card":
        return recreate
    asked = recreate.get("change")
    named = CLEARED if "change" in recreate and asked is None else asked
    return {**recreate, "change": new_headline_change(named)}


def _stated_draft(draft: Mapping[str, Any], select: Any, view: Mapping[str, Any]) -> dict[str, Any]:
    """`draft`, an intent or patch written as drafted with no `decide`, with the change
    it names stated in the unit `view`, the view of the frame it is written on, gives
    `select` (`harness.chart_intent.stated_change`, `series_unit`); as it is when it
    names no change."""
    change = draft.get("change")
    if not isinstance(change, Mapping):
        return dict(draft)
    unit = series_unit(view, select if isinstance(select, Mapping) else {})
    return {**draft, "change": stated_change(change, unit)}


def _drafted_edit(
    stored: Mapping[str, Any],
    *,
    patch: Mapping[str, Any] | None,
    recreate: Mapping[str, Any] | None,
) -> Edit:
    """The `harness.chart_intent.Edit` a draft names of the `stored` intent. A patch
    names each field it holds, null clearing it and an order the card's type cannot
    take (`_drafted_order`) left unnamed; a `type` in a patch is no edit of the type,
    and is refused as create-only. A patch naming other members and no order names
    the order `harness.chart_intent.members_order` gives, as `/mcp`'s `chart` does. A
    recreate is a full intent: it names every field, a field it leaves out cleared,
    a restated order `Order` cannot state left unnamed, and a type only when it differs
    from the stored one. Studio names members through `select`, never `compare` or
    `show`."""
    type_ = stored.get("type")
    if patch is not None:
        order = patch.get("order")
        drafted = _drafted_order(order, type_=type_) if order is not None else None
        named: Named[Order] = (
            None if order is not None and drafted is None else _patched(patch, "order", drafted)
        )
        select = patch.get("select")
        if (
            "order" not in patch
            and isinstance(select, Mapping)
            and type_ in _CHART_TYPES
            and not same_select(stored.get("select") or {}, select)
        ):
            named = members_order(stored, type_=type_)
        return Edit(
            select=_patched(patch, "select", select),
            window=_patched(patch, "window", patch.get("window")),
            order=named,
        )
    assert recreate is not None
    type_ = recreate.get("type")
    select = recreate.get("select")
    window = recreate.get("window")
    drafted_order = (
        _drafted_order(recreate["order"], type_=type_) if recreate.get("order") else None
    )
    restated = recreate.get("order") and recreate["order"] == stored.get("order")
    if drafted_order is None and restated and type_ in _ORDERED_TYPES:
        # A recreate restating a stored order `Order` cannot state, such as one by
        # label, names none, so the order stays as stored.
        recreated: Named[Order] = None
    else:
        recreated = drafted_order or CLEARED
    return Edit(
        type=None if type_ == stored.get("type") else type_,
        select=dict(select) if isinstance(select, Mapping) and select else CLEARED,
        window=dict(window) if isinstance(window, Mapping) and window else CLEARED,
        order=recreated,
    )


def _redrawn_edit(
    stored: Mapping[str, Any],
    draft: Mapping[str, Any],
    move: UnitMove | ChangeMove,
    *,
    drawn_at: int | None = None,
) -> Edit:
    """The `harness.chart_intent.Edit` a card's change `move` names of the `stored`
    intent, redrawn from `draft` (`_redrawn_intent`) on a new frame, which
    `revised_request` reads as a create: it names every field. The select is the
    draft's, `{}` read as every series. The window is the stored one, cleared by a
    change of years, whose new years the fetch bounds, unless the fetch was widened
    to a key number's change (`drawn_at`, the year it draws) whose start the window
    keeps (`harness.card_unit.kept_window`). The order is the stored one,
    unnamed when an `Order` cannot state it, so it stays as stored; a change of places
    that selects other members orders as an Edit Card naming them does
    (`harness.chart_intent.members_order`)."""
    select = draft.get("select")
    window = window_of(stored.get("window"))
    order: Named[Order] = stored_order(stored)
    if (
        isinstance(move, ChangeMove)
        and isinstance(move.change, PlacesChange)
        and isinstance(select, Mapping)
        and not same_select(stored.get("select") or {}, select)
        and (named := members_order(stored, type_=stored["type"])) is not None
    ):
        order = named
    if isinstance(move, ChangeMove) and isinstance(move.change, WindowChange):
        window = kept_window(stored, drawn_at) if drawn_at is not None else None
    return Edit(
        select=dict(select) if isinstance(select, Mapping) and select else CLEARED,
        window=window if window is not None else CLEARED,
        order=order,
        new_frame=True,
    )


def _named_patch(patch: Mapping[str, Any], edit: Edit) -> dict[str, Any]:
    """`patch` less an order `edit` leaves unnamed: one the card's type cannot take."""
    if "order" in patch and patch["order"] is not None and edit.order is None:
        return {key: value for key, value in patch.items() if key != "order"}
    return dict(patch)


def _decided_intent(
    card: ChartIntent,
    *,
    type_: str,
    frame_ref: Mapping[str, Any],
    carried: Mapping[str, Any],
) -> dict[str, Any]:
    """The intent of the card `decide` gave, a `type_` card on `frame_ref`: its select,
    window, order and change, and the `carried` fields `decide` does not work out (a
    title, a `scale`), each but a null one."""
    intent = {
        key: value
        for key, value in carried.items()
        if value is not None and key not in (*_DECIDED_KEYS, "type", "frame_ref")
    }
    intent |= {"type": type_, "frame_ref": dict(frame_ref), "select": card.select}
    for key in ("window", "order", "change"):
        if (value := getattr(card, key)) is not None:
            intent[key] = value
    return intent


def _frame_key(ref: Mapping[str, Any]) -> tuple[Any, Any]:
    return (ref.get("spec_id"), ref.get("content_version"))


def _edit_frame_ref(
    stored_ref: Mapping[str, Any], lineage: CardLineage | None, *, other_members: bool
) -> dict[str, Any]:
    """The frame an edit of a card stored on `stored_ref` decides over. A card on a
    rolling frame is written on a replay of it holding the card's own series
    (`harness.rolling_cards`): its stored frame is the one its lineage was drawn from,
    and its lineage names the rolling frame it asked for (`CardLineage.requested`). An
    edit naming `other_members` reads that rolling frame, which holds every series.
    Any other edit reads the stored frame."""
    rolling = (
        lineage is not None
        and lineage.requested is not None
        and _frame_key(stored_ref) == lineage.frame
    )
    if other_members and rolling:
        assert lineage is not None and lineage.requested is not None
        spec_id, content_version = lineage.requested
        return {"spec_id": spec_id, "content_version": content_version}
    return dict(stored_ref)


def _row_pair(frame_ref: Mapping[str, Any], lineage: CardLineage | None) -> dict[str, Any]:
    """The pair the materialisation store holds the rows of `frame_ref` under, as
    `make_charts` reads a registered frame's (`harness.graph.state.frame_store_ref`).
    A retrieval minted with columns of its own is stored under the pair its result
    states (`retrieval_frame_ref`), which the card's lineage member keeps; a derived
    frame, or one the lineage does not hold, is read by its own pair."""
    key = _frame_key(frame_ref)
    for member in lineage.lineage if lineage is not None else ():
        if key in ((member.spec_id, member.content_version), _frame_key(member.served_ref)):
            entry = {"ref": dict(frame_ref), "store_ref": retrieval_frame_ref(member.manifest)}
            return frame_store_ref(entry)
    return dict(frame_ref)


async def _stored_lineage(
    recorder: _RecordingExecutor, component_id: str, *, write_deadline_s: float
) -> CardLineage | None:
    """The lineage card `component_id`'s write committed, read once within
    `_read_bound`; None when none is stored, or the read fails, runs out or has no
    time."""
    key = current_conversation_key.get()
    bound = _read_bound(write_deadline_s)
    if key is None or bound <= 0:
        return None
    return await bounded_read(
        recorder.store.card_lineage(*key, component_id=component_id),
        budget_s=bound,
        held=_ABANDONED_READS,
        logger=logger,
        what=lambda: f"card edit: reading the lineage of {component_id}",
    )


@dataclass(frozen=True, kw_only=True)
class _EditReader:
    """An edit's reads of its card's frame for `decide_with_reads`: the rows the store
    holds under `pair` (`placement_facts`) within `_read_bound`, a read that fails or
    runs out leaving them unread, logged with `frame_ref` and `pair` and kept in
    `unread`; the members' kinds, minted again through `get_data` (`member_kinds`),
    and whether they can be read (`reads_kinds`), each within `_time_before_writes`,
    or `write_deadline_s` (`Settings.mcp_call_timeout_s`, one call's deadline) when
    the turn states no bound, and shielded, so a `get_data` mint sent goes on to its
    end and a repeat of the edit finds it; either refuses for now when it fails or
    runs out (`KindsUnread`); and whether the frame rolls, which `view` says."""

    component_id: str
    frame_ref: Mapping[str, Any]
    pair: Mapping[str, Any]
    view: Mapping[str, Any]
    recorder: _RecordingExecutor
    write_deadline_s: float
    unread: list[str] = field(default_factory=list)

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None:
        bound = _read_bound(self.write_deadline_s)
        facts: PlacementFacts | FrameUnread | None = None
        why = "no time left before the writes"
        if bound > 0:
            try:
                async with asyncio.timeout(bound):
                    facts = await placement_facts(self.pair, query)
            except TimeoutError:
                why = f"past {bound:g}s"
        if isinstance(facts, PlacementFacts):
            return facts
        if isinstance(facts, FrameUnread):
            why = facts.reason
        self.unread.append(why)
        logger.warning(
            "card edit: the rows of %s's frame %s, stored under %s, were unread (%s)",
            self.component_id,
            dict(self.frame_ref),
            dict(self.pair),
            why,
        )
        return None

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None:
        read = functools.partial(_served_pairs, self.recorder)
        return await self._shielded(member_kinds(self.pair, read), "the members' kinds")

    async def rolls(self) -> bool:
        return bool(self.view.get("rolling"))

    async def reads_kinds(self) -> bool:
        return await self._shielded(reads_kinds(self.pair, self.view), "whether kinds read")

    async def _shielded[T](self, read: Coroutine[Any, Any, T], what: str) -> T:
        left = _time_before_writes(self.write_deadline_s)
        if left is None:
            # A turn with no bound waits as long as one call may take.
            left = self.write_deadline_s
        if left <= 0:
            read.close()
            raise KindsUnread(f"{what} of {dict(self.pair)}: no time left before the writes")
        task = asyncio.ensure_future(read)
        try:
            async with asyncio.timeout(left):
                return await asyncio.shield(task)
        except TimeoutError:
            if not task.done() or task.cancelled():
                _run_on(task)
                raise KindsUnread(f"{what} of {dict(self.pair)}: past {left:g}s") from None
        except asyncio.CancelledError:
            _run_on(task)
            raise
        # The read has ended, by its own timeout or in the step the edit's time ran out
        # in, so it ends as it would have had the edit waited, its error retrieved here.
        if (raised := task.exception()) is None:
            return task.result()
        if isinstance(raised, TimeoutError):
            raise KindsUnread(f"{what} of {dict(self.pair)}: {raised!r}") from raised
        raise raised

    @property
    def refusals(self) -> tuple[type[Exception], ...]:
        # A failed read leaves the rows unread or refuses as `KindsUnread`.
        return ()


def _run_on(task: asyncio.Task[Any]) -> None:
    """Hold `task`, a kinds read the edit stopped waiting for, in `_ABANDONED_READS`
    until it ends, and log how a failed one ended, which no waiter logs."""
    _ABANDONED_READS.add(task)
    task.add_done_callback(_kinds_read_ended)


def _kinds_read_ended(task: asyncio.Task[Any]) -> None:
    _ABANDONED_READS.discard(task)
    if not task.cancelled() and (raised := task.exception()) is not None:
        logger.info("card edit: a kinds read ended after its edit with %r", raised)


def _kinds_unread() -> dict[str, Any]:
    """The refusal of an edit whose cut needed its members' kinds, which could not be
    read just now: `transient_unavailable`, to repeat after a wait, as a create's is
    refused."""
    return harness_refusal(
        code=HarnessCode.TRANSIENT_UNAVAILABLE,
        message="The edit could not read this frame's members just now to draw the "
        "largest of them. Edit the card again, or name the members to draw.",
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
    )


@dataclass(frozen=True, kw_only=True)
class _EditDecided:
    """An edit `decide` drew. `patch` is what a revise in place sends, and `written`
    the intent every path writes: the stored intent with `patch` merged in as the
    platform merges a revise (`_merge_patch`), on the frame it was decided over, which
    a rebuild sends whole (`_written_edit`). `cut` is the card's cut mark: True when
    `decide` cut it, False when it draws other members `decide` did not cut, and None
    to keep the card's own. `sentence` is what the reply ends on for a cut or a dropped
    change."""

    patch: dict[str, Any]
    written: dict[str, Any]
    cut: bool | None
    sentence: str


def _written_edit(
    card: ChartIntent,
    *,
    stored: Mapping[str, Any],
    drafted: Mapping[str, Any],
    recreate: bool,
    edit: Edit,
    request: ChartRequest,
    frame_ref: Mapping[str, Any],
    span: str | None,
    periods_moved: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The revise patch and the written intent of `card`, the card `decide` gave for
    `drafted`, an edit of the `stored` intent, on `frame_ref`.

    The patch is `harness.chart_intent.revise_patch` of the decided intent
    (`_decided_intent`): it keeps a change `decide` could not check over unread rows
    and an order `Order` cannot state, as stored, the change only while the frame's
    periods have not moved (`periods_moved`). A patch draft adds its keys `decide`
    does not work out (a `scale`, and a create-only `type` or `frame_ref`, which the
    platform or the rebuild refuses). A recreate is a full intent, so the patch also
    sets or clears every other key that differs from the stored one. The written
    intent is the stored one with the patch merged in, on `frame_ref`, so a revise in
    place, a rebuild for want of a write token, a rebuild on another frame and a
    recreate all write the same card."""
    carried = dict(drafted) if recreate else {**stored, **drafted}
    intent = _decided_intent(card, type_=request.type, frame_ref=frame_ref, carried=carried)
    patch = revise_patch(
        intent,
        stored,
        order_named=edit.order is not None,
        asked_change=card.asked_change,
        change_dropped=card.change_dropped,
        periods_moved=periods_moved,
        span=span,
    )
    if recreate:
        others = (set(intent) | set(stored)) - {"select", "frame_ref", *_DECIDED_KEYS, "title"}
        patch |= {key: intent.get(key) for key in others if intent.get(key) != stored.get(key)}
    else:
        patch |= {
            key: value for key, value in drafted.items() if key not in (*_DECIDED_KEYS, "title")
        }
    written = {**_merge_patch(dict(stored), patch), "frame_ref": dict(frame_ref)}
    return patch, written


def _members(count: Any) -> str:
    """`count` members, in words: "one member" for one."""
    return "one member" if count == 1 else f"{count} members"


# The card types a frame of one span draws, as an edit names them
# (`chart_intent._span_type_refusal`).
_SPAN_TYPES = {"bar_chart": "a bar chart", "table": "a table", "stat_card": "a stat card"}


# The rules `decide` refuses an edit by whose words the user can act on, in the words
# of an edit (the turn's sentences are written for a model that corrects its call). It
# returns once a rule, hence PLR0911.
def _refusal_sentence(refused: ChartRefusal, *, type_: str) -> str | None:  # noqa: PLR0911
    """What the user reads for an edit `decide` refused, naming what to change. Every
    rule `decide` refuses an edit by has one: a list of members past what the card
    draws, a chart over a limit, a window past the periods a series draws, a select
    the frame holds no row of, one of a shape the card cannot draw, and every series
    asked for where no select covers them. An edit whose rows went unread is written as
    drafted (`_decided_edit`), so `rows_unread` reads no sentence.
    `headline_unshown` and `compare_unbindable` come only of a `compare` or `show`,
    which Studio never sends; they read sentences too, for a draft that reaches them.
    None for a rule with no sentence of its own, which reads its code's
    (`failure_detail`)."""
    fix = refused.refusal.get("fix") or {}
    kind = type_.replace("_", " ")
    cap, count = fix.get("cap"), fix.get("count")
    fewer = f"so name {'one' if cap == 1 else f'{cap} or fewer'}"
    match refused.rule:
        case "listed_over_cap":
            return (
                f"This {kind} shows at most {_members(cap)}, and the edit names "
                f"{fix.get('listed')}, {fewer}."
            )
        case "moving_over_cap":
            return (
                f"This {kind} follows the latest data, which may change its largest "
                f"members, {fewer}."
            )
        case "uncut_over_cap":
            return (
                f"This {kind} shows at most {_members(cap)}, and its data gives no ranking "
                f"to choose the largest by, {fewer}."
            )
        case "compare_unbindable":
            return f"This {kind} shows at most {_members(cap)}, {fewer}."
        case "over_limit" if fix.get("limit") == "MAX_TABLE_ROWS":
            return (
                f"This table would hold {count} rows, more than the {cap} it shows, so "
                "name fewer members or a shorter period."
            )
        case "over_limit":
            return (
                f"This {kind} would show {count} series, more than the {cap} it shows, so "
                "name fewer members."
            )
        case "points_over_limit":
            return (
                f"This window spans more than the {cap} periods a chart shows, so choose "
                "a shorter period."
            )
        case "matches_no_row":
            return (
                "The card's data holds nothing for that selection, so choose places or "
                "measures the data holds."
            )
        case "select_shape" if fix.get("dimensions"):
            return (
                "The edit names something the card's data does not hold, so choose among "
                "the places and measures it holds."
            )
        case "select_shape" | "headline_unshown" if type_ == "stat_card":
            return "A stat card shows one value, so name one place and one measure."
        case "select_shape":
            return (
                f"This {kind} cannot draw the edit's selection as named, so name the "
                "places or measures to show."
            )
        case "no_covering_select":
            return (
                f"This {kind} cannot show every series of its data at once, so name the "
                "places or measures to show."
            )
        case "one_span" if fix.get("argument") == "window":
            return (
                f"The card's data covers one span, {fix.get('span')}, so choose years "
                "that hold all of it."
            )
        case "one_span":
            named = [_SPAN_TYPES[one] for one in fix.get("types") or []]
            shown = joined(named, conjunction="or")
            return f"This {kind}'s data covers one span, so change the card type to {shown}."
    return None


def _edit_refused(refusal: Mapping[str, Any], *, sentence: str | None = None) -> dict[str, Any]:
    """The result of an edit refused before any write, read by `_refused`: `refusal`,
    and the `sentence` the user reads in place of its code's when one is given."""
    return {"refusal": dict(refusal), **({"sentence": sentence} if sentence else {})}


async def _decided_edit(
    recorder: _RecordingExecutor,
    *,
    component_id: str,
    stored: Mapping[str, Any],
    edit: Edit,
    drafted: Mapping[str, Any],
    recreate: bool,
    viewed: Mapping[str, Any] | None,
    write_deadline_s: float,
) -> _EditDecided | dict[str, Any] | None:
    """The card `edit` draws of the `stored` intent, decided over its frame's rows as a
    create is (`harness.chart_intent.revised_request`, `decide_with_reads`); the result
    whose refusal stops the edit before any write; or None for an edit written as
    drafted.

    The frame is the stored one (`viewed` is its `describe_frame` reply), or for an
    edit naming other members of a rolling card the rolling frame (`_edit_frame_ref`),
    described again. An edit with no frame, or no view of it, is refused, logged with
    the card and its frame. The change the card keeps is the `drafted` one on a
    recreate and the stored one on a patch, its stored basis dropped when the edit moves
    the window (`harness.chart_intent.revised_change`); a stat card built from another
    type carries the change `_retyped` gave its draft. It goes through `decide`, which
    can drop it.

    Two edits are written as drafted, each with a WARNING, with no rule of `decide`
    applied; the platform enforces the size caps on the write, so a draft over a cap is
    refused there:

    - A select `decide` needs the rows for (`rows_unread`), such as every series, over
      rows that went unread for now.
    - Other members of a card on a rolling frame whose lineage cannot be read: the
      replay frame the card is stored on holds only its own series, so no decision over
      it stands, and the platform refuses the revise `rolling_select_needs_new_frame`,
      which rebuilds the card with the draft merged in, on the frame the executor
      picks. Its order and cut mark are the draft's."""
    stored_ref = stored.get("frame_ref")
    view = _view_of(viewed)
    if not isinstance(stored_ref, Mapping) or view is None:
        logger.warning(
            "card edit: %s on frame %s has no view to decide over (%s)",
            component_id,
            stored_ref,
            "no frame" if not isinstance(stored_ref, Mapping) else (viewed or {}).get("outcome"),
        )
        refused = (viewed or {}).get("refusal") if viewed else None
        return _edit_refused(refused) if isinstance(refused, Mapping) else {}
    lineage = await _stored_lineage(recorder, component_id, write_deadline_s=write_deadline_s)
    members = edit.select if isinstance(edit.select, Mapping) else {}
    other_members = edit.select is not None and not same_select(stored.get("select") or {}, members)
    if lineage is None and other_members and view.get("rolling"):
        logger.warning(
            "card edit: %s on the rolling frame %s names other members and its lineage was "
            "not read; the edit is written as drafted",
            component_id,
            dict(stored_ref),
        )
        return None
    frame_ref = _edit_frame_ref(stored_ref, lineage, other_members=other_members)
    if frame_ref != dict(stored_ref):
        viewed = await _described(recorder, frame_ref)
        view = _view_of(viewed)
        if view is None:
            logger.warning(
                "card edit: %s's rolling frame %s has no view to decide over",
                component_id,
                frame_ref,
            )
            refused = viewed.get("refusal")
            return _edit_refused(refused) if isinstance(refused, Mapping) else {}
    request = revised_request(stored, edit, view)
    assert request is not None, "an edit that draws gives a request"
    stored_change = stored.get("change")
    kept = drafted.get("change") if recreate else drafted.get("change", stored_change)
    restated = (
        isinstance(kept, Mapping)
        and isinstance(stored_change, Mapping)
        and kept.get("basis") == stored_change.get("basis")
    )
    if restated:
        kept = revised_change(kept, stored=stored, window=request.window)
    request = replace(request, change=dict(kept) if isinstance(kept, Mapping) else None)
    return await _decided_on(
        recorder,
        component_id=component_id,
        stored=stored,
        edit=edit,
        request=request,
        drafted=drafted,
        recreate=recreate,
        frame_ref=frame_ref,
        pair=_row_pair(frame_ref, lineage),
        view=view,
        write_deadline_s=write_deadline_s,
    )


async def _decided_on(
    recorder: _RecordingExecutor,
    *,
    component_id: str,
    stored: Mapping[str, Any],
    edit: Edit,
    request: ChartRequest,
    drafted: Mapping[str, Any],
    recreate: bool,
    frame_ref: Mapping[str, Any],
    pair: Mapping[str, Any],
    view: dict[str, Any],
    write_deadline_s: float,
    periods_moved: bool = False,
    worded: Callable[[ChartRefusal], bool] | None = None,
) -> _EditDecided | dict[str, Any] | None:
    """The card `request` draws, `edit` of the `stored` intent drafted as `drafted`,
    decided by `decide_with_reads` over `frame_ref`, which `view` describes and whose
    rows the store holds under `pair` (`_EditReader`); the result whose refusal stops
    the edit before any write; or None when the select needs rows that went unread
    (`rows_unread`), for the caller to write as drafted. `periods_moved` says the frame
    may not hold the periods the stored card states (`_written_edit`). A refused rule
    reads `_refusal_sentence`'s words when `worded` holds for it, or for any rule when
    `worded` is None. Otherwise, on a card change, it reads its code's sentence, the
    cause alone for a code whose sentence advises asking again
    (`advises_asking_again`).
    Studio's Edit Card (`_decided_edit`) and a card's change (`_redrawn`) both decide
    here."""
    reader = _EditReader(
        component_id=component_id,
        frame_ref=frame_ref,
        pair=pair,
        view=view,
        recorder=recorder,
        write_deadline_s=write_deadline_s,
    )
    facts = ChartFacts(rolls=bool(view.get("rolling")), reads_kinds=kinds_known(pair, view))
    try:
        with lookups_for_call():
            card, _ = await decide_with_reads(
                request,
                view,
                facts,
                Placement(),
                reader=reader,
                frame_ref=frame_ref,
                limits=model_facing_limits.limits(),
            )
    except KindsUnread as unread:
        logger.warning(
            "card edit: the kinds of %s's frame %s were not read: %s",
            component_id,
            dict(pair),
            unread,
        )
        return _edit_refused(_kinds_unread())
    if isinstance(card, ChartRefusal) and card.rule == "rows_unread":
        # The select needs the rows to be decided, and they went unread for now:
        # the edit is written as drafted, as an unread row read always writes.
        logger.warning(
            "card edit: %s needs the unread rows of %s to decide its select; the edit is "
            "written as drafted",
            component_id,
            dict(frame_ref),
        )
        return None
    if isinstance(card, ChartRefusal):
        logger.info(
            "card edit: %s on frame %s refused (%s)", component_id, dict(frame_ref), card.rule
        )
        code = card.refusal.get("code")
        if worded is None or worded(card):
            sentence = _refusal_sentence(card, type_=request.type)
        elif advises_asking_again(code):
            sentence = failure_cause(code, card.refusal.get("fix"))
        else:
            sentence = None
        return _edit_refused(card.refusal, sentence=sentence)
    assert card is not None, "decide gives every request a card or a refusal"
    patch, written = _written_edit(
        card,
        stored=stored,
        drafted=drafted,
        recreate=recreate,
        edit=edit,
        request=request,
        frame_ref=frame_ref,
        periods_moved=periods_moved,
        span=frame_span(view),
    )
    sentences = []
    if card.cut is not None:
        cut = card.cut
        sentences.append(
            _cut_sentence(
                {
                    "drawn": len(cut.members),
                    "with_a_value": cut.holding,
                    "period": cut.period,
                    "other_kinds": cut.other_kinds,
                    "unvalued": len(cut.unvalued),
                }
            )
        )
    dropped = card.change_dropped
    dropped_now = dropped is not None and request.change is not None and "change" not in written
    if dropped_now:
        assert dropped is not None
        sentences.append(f"The card shows its value with no change: {_CHANGE_DROPPED[dropped]}.")
    if card.window_dropped is not None and isinstance(edit.window, Mapping):
        # A window only the stored card holds is written as none without a word: the
        # edit asked for no years.
        sentences.append(_WINDOW_DROPPED)
    if reader.unread:
        logger.warning(
            "card edit: %s over the unread rows of %s writes %s%s",
            component_id,
            dict(frame_ref),
            patch,
            f"; its change was dropped ({dropped})" if dropped_now else "",
        )
    if card.cut is not None:
        mark: bool | None = True
    # A card on a sum reaches this only uncut: `card_changes` offers a cut card no years
    # or places, and `card_unit_change` offers a card on a sum, whose select a change
    # renames, no unit. Both offers are computed on the server, so a cut card on a sum
    # is offered no change.
    elif not same_select(stored.get("select") or {}, written.get("select") or {}):
        mark = False
    else:
        mark = None
    return _EditDecided(patch=patch, written=written, cut=mark, sentence=" ".join(sentences))


async def _redrawn(
    recorder: _RecordingExecutor,
    *,
    stored: Mapping[str, Any],
    draft: Mapping[str, Any],
    move: UnitMove | ChangeMove,
    frame_ref: Mapping[str, Any],
    pair: Mapping[str, Any],
    write_deadline_s: float,
    drawn_at: int | None = None,
) -> _EditDecided | dict[str, Any] | str:
    """The card a change `move` redraws of the `stored` intent on `frame_ref`, the new
    frame, decided as a create of the same request is: `draft` (`_redrawn_intent`) as
    `_redrawn_edit` names it, over the frame's view and its rows, which the store holds
    under `pair` (`_decided_on`); or the result whose refusal ends the change before
    any write, as a frame that cannot be described does.

    The change kept is the stored one (`harness.chart_intent.revised_change`). Where
    the request writes a window other than the stored one, as a change of years does
    over a stored window, or the new frame's coverage may not hold a period the stored
    card states, its change's basis, window or order's period (`frame_moves_periods`),
    the basis drops and `decide` works the change out again, and an order `Order`
    cannot state loses its period; otherwise the basis stays. A
    select that needs rows that went unread is written as drafted, with the window and
    order the request names; on such a frame it is written without its change, ending
    on the sentence for unread rows, and an order `Order` cannot state without its
    period. A rule `decide` refuses by ends the change on the sentence for its code,
    or on `_refusal_sentence`'s where the change's own controls can meet it
    (`_change_sentence`).

    A fetch widened to a key number's change ends at `drawn_at`, the year the card
    draws; a frame whose coverage ends before it holds no figures for that year, and
    the change ends on `_NO_DATA`, returned as its sentence, before any write. Where
    that year is the one the card drew (`UnitCard.drawn_year`), the card draws it
    again, so the periods of its basis that are labels (`_fixed_ends`) are judged
    against the frame's coverage alone, over rows read or unread: the basis is kept
    where the coverage holds each of them, and the change is dropped, ending on the
    sentence for a period the data does not hold, or for data covering one period,
    where it misses one. The card's other periods are judged by `frame_moves_periods`
    as on any change."""
    viewed = await _described(recorder, frame_ref)
    view = _view_of(viewed)
    if view is None:
        logger.warning(
            "card change: %s's new frame %s has no view to decide over (%s)",
            move.component_id,
            dict(frame_ref),
            viewed.get("outcome"),
        )
        refused = viewed.get("refusal")
        return _edit_refused(refused) if isinstance(refused, Mapping) else {}
    # Coverage is compared by year, as the fetch is bounded: a quarterly frame's ends
    # on `2020-Q2`.
    coverage = [str(label) for label in view.get("coverage") or []]
    last = coverage[1][:4] if len(coverage) == 2 else ""
    if drawn_at is not None and last.isdigit() and int(last) < drawn_at:
        return _NO_DATA
    edit = _redrawn_edit(stored, draft, move, drawn_at=drawn_at)
    request = revised_request(stored, edit, view)
    assert request is not None, "a redraw on a new frame gives a request"
    fixed = _fixed_ends(stored)
    basis_held: bool | None = None
    if drawn_at is not None and drawn_at == move.card.drawn_year and fixed:
        # The card draws its stored year again, so its fixed basis compares the
        # periods it compared, and stands exactly where the frame's coverage holds
        # each of them, over rows read or unread. `frame_moves_periods` judges the
        # card's other periods.
        basis_held = len(coverage) == 2 and all(
            period_inside(label, (coverage[0], coverage[1])) for label in fixed
        )
    moved = frame_moves_periods(
        _without_basis(stored) if basis_held is not None else stored,
        view,
        window=request.window,
        new_frame=edit.new_frame,
    )
    # Whether the change is lost with the periods it states: a decided basis stands
    # or falls on its coverage, and the window alone does not drop it.
    change_moved = moved if basis_held is None else not basis_held
    stored_change = stored.get("change")
    if basis_held is None:
        kept = revised_change(
            stored_change, stored=stored, window=request.window, periods_moved=moved
        )
    else:
        kept = dict(stored_change) if basis_held and isinstance(stored_change, Mapping) else None
    request = replace(request, change=kept)
    # A frame covering one period is the more specific reason, as `decide` gives it.
    reason: ChangeDropped = (
        "one_period" if len(coverage) == 2 and coverage[0] == coverage[1] else "not_held"
    )
    unheld = (
        f"The card shows its value with no change: {_CHANGE_DROPPED[reason]}."
        if basis_held is False
        else ""
    )
    decided = await _decided_on(
        recorder,
        component_id=move.component_id,
        stored=stored,
        edit=edit,
        request=request,
        drafted={key: draft[key] for key in ("title", "select") if key in draft},
        recreate=False,
        frame_ref=frame_ref,
        pair=pair,
        view=view,
        write_deadline_s=write_deadline_s,
        periods_moved=change_moved,
        worded=_change_sentence,
    )
    if isinstance(decided, _EditDecided) and unheld:
        return replace(decided, sentence=" ".join(filter(None, (decided.sentence, unheld))))
    if decided is not None:
        return decided
    written = {
        key: value
        for key, value in draft.items()
        if key != "window" and not (change_moved and key == "change")
    }
    if request.window is not None:
        written["window"] = dict(request.window)
    if request.order is not None:
        order = {"by": "value", "direction": request.order.direction}
        written["order"] = order | (
            {"period": request.order.period} if request.order.period is not None else {}
        )
    elif stored_order(stored) is not None:
        written.pop("order", None)
    elif moved and isinstance(held := written.get("order"), Mapping) and "period" in held:
        written["order"] = {key: value for key, value in held.items() if key != "period"}
    dropped = change_moved and isinstance(draft.get("change"), Mapping)
    sentence = unheld or (
        f"The card shows its value with no change: {_CHANGE_DROPPED['unread']}." if dropped else ""
    )
    return _EditDecided(patch={}, written=written, cut=None, sentence=sentence)


def _fixed_ends(stored: Mapping[str, Any]) -> list[str]:
    """The ends of the `stored` card's change basis that are period labels, each as
    text; an end counted from the latest moves with the data and is left out."""
    change = stored.get("change")
    basis = change.get("basis") if isinstance(change, Mapping) else None
    if not isinstance(basis, list):
        return []
    return [str(end) for end in basis if isinstance(end, str | int) and not isinstance(end, bool)]


def _without_basis(stored: Mapping[str, Any]) -> dict[str, Any]:
    """The `stored` intent with its change's basis left out, for `frame_moves_periods`
    to judge the periods it states besides a basis already judged."""
    change = stored.get("change")
    if not isinstance(change, Mapping):
        return dict(stored)
    return {**stored, "change": {key: value for key, value in change.items() if key != "basis"}}


async def _described(recorder: _RecordingExecutor, frame_ref: Mapping[str, Any]) -> dict[str, Any]:
    """`describe_frame`'s reply for `frame_ref`. A call that fails is answered as a
    refusal: one `compiler.surface.transient` reads as transient, a wrapped one
    included, such as fastmcp's `RuntimeError` over a refused connection, refuses to
    repeat after a wait, as `/mcp`'s `chart` refuses one; an error the server or the
    surface answered for good (`MCPError`, `ToolSurfaceUnavailableError`), such as an
    internal error, refuses `internal_error`, not to repeat. Any other exception is a
    fault of the harness and raises."""
    try:
        return await recorder(tool="describe_frame", args={"frame_ref": dict(frame_ref)})
    except Exception as exc:
        if transient(exc):
            logger.warning("card edit: describing %s failed: %r", dict(frame_ref), exc)
            refusal = harness_refusal(
                code=HarnessCode.TRANSIENT_UNAVAILABLE,
                message="The card's frame could not be described just now.",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
            )
            return {"outcome": "refusal", "refusal": refusal}
        if not isinstance(exc, (MCPError, ToolSurfaceUnavailableError)):
            raise
        logger.warning("card edit: describing %s failed for good", dict(frame_ref), exc_info=True)
        refusal = {
            "code": "internal_error",
            "retry_mode": RetryMode.DO_NOT_RETRY.value,
            "fix": None,
            "origin": REFUSAL_ORIGIN_HARNESS,
            "message": internal_error_message(subject="describe_frame"),
        }
        return {"outcome": "refusal", "refusal": refusal}


def _view_of(viewed: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The view a `describe_frame` reply carries, None for a refusal or an empty one."""
    if viewed is None or viewed.get("outcome") != "ok":
        return None
    view = viewed.get("view")
    return dict(view) if isinstance(view, Mapping) and view else None


def _closing(text: str, sentence: str) -> str:
    """`text`, an edit's reply, followed by the code's `sentence` on what it drew."""
    return f"{text} {sentence}" if sentence else text


@dataclass(frozen=True)
class _RevisedOffers:
    """The offers of a card revised in place, worked out again from the
    revision: `card` is the `UnitCard` to store for it, `None` when it offers
    no change, and `changes` the `card_changes` it offers."""

    card: dict[str, Any] | None
    changes: CardChanges | None


def _revised_card(
    conversation: ConversationState,
    component_id: str,
    component: dict[str, Any],
    lineage: CardLineage | None,
    intent: Mapping[str, Any],
    *,
    places: bool,
    cut: bool | None = None,
) -> _RevisedOffers:
    """The offers of `component_id` after a revise in place drew `component`
    from `intent`, read as `_swapped` reads a new card: the card the old one
    was stored as, encoded again from the revised card, so its offers name
    the places and years the revision draws, and a card cut to its largest
    members stays cut. The card is stored by `kept_card`, as a written or
    swapped card is, and `places` (Search's places door) applies only to
    the offers served. A revised card that cannot be read as one that
    offers changes offers none, since the offers the old card held describe
    a card the canvas no longer shows. `cut` says whether the edit cut the card to
    its largest members, None to keep the card's own (`harness.card_unit.encoded`)."""
    held = UnitCard.from_json((conversation.components.get(component_id) or {}).get(CARD_UNIT_KEY))
    blocks = ConversationBlocks(conversation.turn_specs, conversation.turns)
    drawn = unit_card(component, lineage, blocks, total=held.total if held is not None else None)
    if drawn is None:
        return _RevisedOffers(card=None, changes=None)
    card = held if held is not None else drawn
    block = blocks.get(card.spec_id)
    # A card stored with no encoding keeps none, since whether it was cut to
    # its largest members cannot be read, so it offers no years or places.
    if card.roles is not None or held is None:
        card = encoded(card, block, intent=intent, cut=cut, component=component)
    fact_summary = component.get("fact_summary")
    if not kept_card(card, block, fact_summary=fact_summary):
        return _RevisedOffers(card=None, changes=None)
    changes = card_changes(card, block, fact_summary=fact_summary, places=places)
    return _RevisedOffers(card=card.as_json(), changes=changes)


def _record_revision(
    conversation: ConversationState,
    *,
    component_id: str,
    component: dict[str, Any],
    revision: int,
    title: str | None,
    runs: Mapping[str, Any] | None = None,
) -> None:
    """Bring a landed revise's digest entry up to `revision` and add its turn
    record, with the card's partial and projected runs (`runs`,
    `harness.studio_state.card_runs`). `title` is the card's new title, None
    when the edit left it. The
    entry is a new dict, since the store runs this on a one-level copy of the
    live state (`StudioStore.change_canvas`)."""
    entry = dict(conversation.components.get(component_id) or _digest_entry(component))
    entry["revision"] = revision
    entry["fact_summary"] = component.get("fact_summary") or entry.get("fact_summary")
    entry.update(drawn_series_ids(component))
    if title:
        entry["title"] = title
    conversation.components[component_id] = entry
    conversation.turn_components.append(
        _turn_component_entry(
            component_id=component_id,
            type=entry.get("type"),
            title=entry.get("title"),
            action="revised",
            window=entry.get("time"),
            runs=runs,
        )
    )


def _refresh_block(
    conversation: ConversationState,
    *,
    component_id: str,
    revision: int,
    title: str | None,
) -> bool:
    """Bring the edited component's block up to `revision`, and `title` when
    given; True iff a block changed. A card that is not composed, or whose
    block already shows `revision` and `title`, mints no empty manifest
    revision. `StudioStore.change_canvas` runs it once per committed
    write."""
    previous = conversation.composition
    if previous is None:
        return False
    blocks = [block.model_copy(deep=True) for block in previous.blocks]
    changed = False
    for block in blocks:
        if block.component_id == component_id and (
            block.revision != revision or (title and block.title != title)
        ):
            block.revision = revision
            if title:
                block.title = title
            changed = True
    if not changed:
        return False
    conversation.composition = _next_manifest(previous, blocks, actor=CompositionActor.MODEL)
    return True
