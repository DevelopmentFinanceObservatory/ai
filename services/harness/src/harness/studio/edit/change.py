"""The Edit Card route: `component_ref.intent: "edit"`.

No resolve, no plan, no agent run: the card is described, the model
decides between a revise patch (title / select / order) and a full recreate
(type, window, frame_ref), and the platform write streams back as
`component.revised` or `component.created`. A recreated component takes
the replaced block's slot on the canvas.

A card on a frame whose period follows the latest data stands on the frame of
the series it draws (`harness.cards.rolling.cards`, applied by the executor to every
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

The edit runs as two halves (`harness.studio.stream.stream.Work`). `edit_events`
makes the edit's calls in the work's drive and reads the conversation. It
emits what the edit sends and changes as events, with its frames unnumbered,
and leaves every write to the other half. `edit_event_frames` turns each
event into frames in the stream owner's task, which numbers them, records
the turn, and writes the card to the canvas (`StudioStore.change_canvas`).
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Mapping
from dataclasses import replace
from typing import Any

from harness.cards.frames.provenance import ProvenanceStore
from harness.cards.records.plan import RecordedIdentity
from harness.cards.units.card import (
    UnitCard,
    bound_facets,
    drawn_year,
    root_facets,
    stored_block,
    strayed_facets,
    unlike_series,
)
from harness.cards.units.moves import UNIT_GONE_NOTE, ChangeMove, UnitMove, stored_reading
from harness.cards.units.offer import served_unit, unit_words
from harness.cards.units.price_decisions import merged_links
from harness.cards.units.switch import UnitRefused
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.plan.search.dataset_definition import currency_items, read_currency_offer
from harness.studio.edit.decide import EditDecided, redrawn
from harness.studio.edit.events import ChangeRecorded, EditClosed, EditEvent, EditFailed, SwapLanded
from harness.studio.edit.gate import (
    MIXED_BASIS,
    OTHER_BASIS,
    UNIT_UNCHANGED,
    UNTYPED_CARD,
    changed_card,
    gated_card,
    gated_fetch,
    read_change,
    redrawn_intent,
    served_words,
)
from harness.studio.edit.reads import (
    CHART_TYPES,
    NO_DATA,
    SUM_UNREAD,
    Read,
    basis_move,
    close,
    closing,
    drawn_period,
    drawn_readings,
    refused,
    step,
    summed_again,
    swapped,
    with_years,
)
from harness.studio.translate.recording import RecordingExecutor
from harness.turn.conversation.state import ConversationState, block_index
from harness.turn.slots.frames import frame_store_ref
from harness.turn.slots.units import ShownMoney, with_money
from harness.wire.units import UnitChoice, WindowChange

logger = logging.getLogger(__name__)


async def change_events(
    *,
    recorder: RecordingExecutor,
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
    new unit (`harness.cards.units.switch.resubmit_unit`, through `surface`). A
    change of years or places reads route 5's edit of the dataset the card draws
    (`harness.cards.units.moves.ChangeMove.edit`). Either way `get_data` fetches with
    the arguments that shaped the card's frame
    (`harness.cards.units.card.UnitCard.args`), and the card is written again from
    its stored intent on the new frame and takes its own slot, as an Edit Card recreate does. Its select,
    window, order and change are decided as a create of the same request on
    the new frame is, over the frame's view and rows (`redrawn`), each read
    bounded so the write still fits within `write_deadline_s`
    (`Settings.mcp_call_timeout_s`); a frame that cannot be described, or a
    request `decide` refuses, ends the change with the card unchanged. A unit
    change names the new unit in its title and meta where they named the old
    (`harness.cards.units.moves.retitled`). A change of years or places builds its
    title again from its parts and drops the meta words that may name the
    old ones (`redrawn_intent`). The new card carries fresh offers, places
    among them where `places` says the places read (route 7) is on, and the dataset
    it draws, so a later change keeps this one.

    A card on a sum of its retrieval (`harness.cards.units.card.UnitCard.total`)
    changes its years or places the same way, with one more call: once the
    retrieval is fetched, analysis-mcp's `aggregate` is called through
    `surface` with the parameters the sum's recipe recorded and the new
    frame, and the card is redrawn on that sum. The sum's lineage is written
    into `provenance` from the new retrieval's, so the card's write finds its
    sources. A sum refused, or one whose lineage cannot be written, ends the
    change as a refused fetch does.

    The turn's record (`TurnDraft.user_message`) names the
    change and the `get_data` arguments that draw the new card, which its
    entry keeps too (`FETCHED_KEY`), and the reading of the retrieval it drew
    joins the turn's readings with its block, so the next turn's model and
    planner read the card as it is. A unit change of a card drawing its spec
    reads that retrieval from Search before the fetch (`resubmit_unit`). A
    card read under an edit draws route 5's copy, which the gate read with its
    definition (`Read.copy`): the record line and the card's entry name that copy
    with the card's arguments, and the turn keeps its definition
    (`TurnDraft.identities`), all written with the card. A change
    of years or places reads the part the card is drawn on through the price
    gate (`gated_fetch`), which follows the decision on its prices: a card
    on a default's series, or on a part decided in another unit, fetches the
    series in that unit under the change's edit, and the change is refused when
    that series cannot be served. Where a series serves it, the record line
    and the entry name the part with the card's arguments and the unit
    served (`UNIT_SERVED_KEY`), and the turn keeps no identity or reading of
    the retrieval drawn, so no surface the model reads names the series.
    Once the
    card has landed and its frames are sent, Search reads that
    identity again within `DRAWN_READ_DEADLINE_S` (`drawn_readings`), and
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


async def _change_flow(  # noqa: PLR0911 -- one ending per step that can refuse the change
    *,
    recorder: RecordingExecutor,
    surface: ToolSurface | None,
    conversation: ConversationState,
    move: UnitMove | ChangeMove,
    places: bool,
    provenance: ProvenanceStore | None,
    write_deadline_s: float,
) -> AsyncGenerator[EditEvent]:
    """`change_events`' steps, their frames numbered by `edit_event_frames`."""
    if surface is None:
        for event in close("Changing a card in place is not enabled on this deployment."):
            yield event
        return
    described = await recorder(tool="describe_component", args={"component_id": move.component_id})
    if described.get("outcome") != "ok":
        for event in refused("u1", "Read the card", UNIT_UNCHANGED, described):
            yield event
        return
    stored = (described.get("component_body") or {}).get("stored_intent") or {}
    if stored.get("type") not in CHART_TYPES:
        # The card is redrawn as a create of its stored chart, which names its type.
        logger.warning(
            "card change: %s stores no chart type (%r)", move.component_id, stored.get("type")
        )
        yield step("u1", "Read the card", failed=UNTYPED_CARD)
        for event in close(f"{UNIT_UNCHANGED} {UNTYPED_CARD}"):
            yield event
        return
    yield step("u1", "Read the card")

    move, drawn_at = basis_move(move, stored, conversation, drawn=drawn_period(described))
    read = await read_change(surface, move, conversation)
    if isinstance(read, UnitRefused):
        if isinstance(move, UnitMove):
            words = unit_words(move.unit, move.offer)
            label = f"Read the data in {words[:1].lower()}{words[1:]}"
        else:
            label = f"Read the data for {move.words}"
        yield step("u2", label, failed=read.reason)
        for event in close(f"{UNIT_UNCHANGED} {read.reason}"):
            yield event
        return
    label = f"Read the data {read.phrase}"
    # A unit change binds the card's other facets on the spec Search answered
    # (`resubmit_unit`); a change of years or places binds them all on the
    # fetch, so the data API elects none of them again.
    card = changed_card(move, read)
    # The years held over the new places, read once the data is fetched, so the
    # copy route 5 stored for the change's edit serves them where it is the spec
    # over those places (`with_years`). A change refused meanwhile drops them with
    # the card.
    years: asyncio.Task[UnitCard] | None = None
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
                refusal = SUM_UNREAD if not isinstance(view, Mapping) else OTHER_BASIS
                yield step("u2", label, failed=refusal)
                for event in close(f"{UNIT_UNCHANGED} {refusal}"):
                    yield event
                return
            card = replace(card, facets=kept or None)
        facets = (
            bound_facets(card, conversation.held_definition(read.dataset or read.spec_id))
            if isinstance(move, ChangeMove)
            else None
        )
        gated = await gated_fetch(surface, recorder, conversation, move, card, read, facets)
        if isinstance(gated, str):
            yield step("u2", label, failed=gated)
            for event in close(f"{UNIT_UNCHANGED} {gated}"):
                yield event
            return
        fetched, read = gated
        await _read_copy_currencies(conversation, read)
        card = gated_card(
            card,
            read,
            lambda spec_id: (
                read.specs.get(spec_id)
                or stored_block(conversation.turn.specs, conversation.turns, spec_id)
            ),
        )
        years = asyncio.create_task(with_years(surface, conversation, card, read))
        years.add_done_callback(lambda task: task.cancelled() or task.exception())
        frame_refs = fetched.get("frame_refs") or []
        if fetched.get("outcome") != "ok" or not frame_refs:
            for event in refused("u2", label, UNIT_UNCHANGED, fetched):
                yield event
            return
        if fetched.get("rows") == 0:
            yield step("u2", label, failed=NO_DATA)
            for event in close(f"{UNIT_UNCHANGED} {NO_DATA}"):
                yield event
            return
        frame_ref = frame_refs[0]
        # The spec each retrieval is served under, whose family ref a summed
        # retrieval's series carry (`redrawn_intent`).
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
                {"mixed": MIXED_BASIS, "other": OTHER_BASIS, "unread": SUM_UNREAD}[unlike]
                if unlike is not None
                else await summed_again(surface, provenance, card.total, fetched)
            )
            if isinstance(summed, str):
                yield step("u2", label, failed=summed)
                for event in close(f"{UNIT_UNCHANGED} {summed}"):
                    yield event
                return
            frame_ref, total = summed
            card = replace(card, total=total)
        card = replace(card, years=(await years).years)
    finally:
        if years is not None:
            years.cancel()
    yield step("u2", label)

    # The card left the canvas while its data was read. The change is
    # refused as the route refuses a card off the canvas, and nothing is
    # written.
    gone = (step("u3", "Redraw the card", failed=UNIT_GONE_NOTE), EditClosed(UNIT_GONE_NOTE))
    if block_index(conversation.composition, move.component_id) is None:
        for event in gone:
            yield event
        return

    draft, retitle = redrawn_intent(stored, frame_ref, move, family=family)
    # A retrieval's rows are read at the pair the store holds them under, as
    # `make_charts` reads a fetched frame's; a sum's at its own pair.
    store_refs = fetched.get("store_refs") or [None]
    pair = (
        frame_store_ref({"ref": frame_ref, "store_ref": store_refs[0]})
        if card.total is None
        else dict(frame_ref)
    )
    decided = await redrawn(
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
        yield step("u3", "Redraw the card", failed=decided)
        for event in close(f"{UNIT_UNCHANGED} {decided}"):
            yield event
        return
    if not isinstance(decided, EditDecided):
        for event in refused("u3", "Redraw the card", UNIT_UNCHANGED, decided):
            yield event
        return
    intent = decided.written
    written = await recorder(tool="write_component", args={"intent": intent})
    if written.get("outcome") != "ok" or not written.get("component"):
        for event in refused("u3", "Redraw the card", UNIT_UNCHANGED, written):
            yield event
        return
    if strayed_facets(card, written["component"].get("fact_summary")):
        yield step("u3", "Redraw the card", failed=OTHER_BASIS)
        for event in close(f"{UNIT_UNCHANGED} {OTHER_BASIS}"):
            yield event
        return
    # A fetch widened to the periods a key number's change compares can hold
    # the year before the one asked and not that year for the series the card
    # selects, and the platform then draws the year before under a title
    # naming the year asked. A stat card always states the year it draws, so
    # one that states none is refused too.
    if drawn_at is not None and drawn_year(written["component"]) != drawn_at:
        yield step("u3", "Redraw the card", failed=NO_DATA)
        for event in close(f"{UNIT_UNCHANGED} {NO_DATA}"):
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

    # A card read under an edit draws the copy route 5 stored for it, which the gate
    # read with its definition. The record and the card's entry name that copy with
    # the card's arguments, and the turn keeps its definition, as the card is
    # written, so a turn cut after the card lands still names it.
    served = (
        (read.copy.spec_id, read.copy.identity)
        if read.copy is not None and read.part is None
        else None
    )
    fetched_with = card.fetch_args(served[0]) if served is not None else None
    unit_served: dict[str, Any] | None = None
    if read.part is not None:
        # A card drawn on a default's series is named by the part the series
        # stood for, under the edit read, and the unit it is served in, so no
        # surface the model reads names the series.
        fetched_with = card.fetch_args(read.part.spec_id, edit=read.edit)
        unit_served = read.part.unit_served
        record_line = (
            f"Changed {move.title} to {shown} "
            f"(get_data {json.dumps(fetched_with, sort_keys=True)}{summed_with}; "
            f"{served_words(unit_served)})."
        )
    elif fetched_with is not None:
        record_line = line(fetched_with)
    else:
        record_line = f"Changed {move.title} to {shown} ({read.spec_id})."
    display_line = f"Change {move.title} to {shown}."
    held = (
        {served[0]: RecordedIdentity(identity=dict(served[1])).model_dump(mode="json")}
        if served is not None
        else {}
    )

    def record(work: ConversationState) -> None:
        work.turn.user_message = record_line
        if served is None:
            work.turn.readings = [*work.turn.readings, *read.readings]
        if isinstance(move, UnitMove):
            # The unit picked decides the prices of the card's spec, of the
            # part a default's series on it stood for, of the spec Search read
            # in the unit and of the copy a card read under an edit draws,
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
        work.turn.money_shown = with_money(work.turn.money_shown, _changed_money(work, move, read))
        if held:
            work.turn.identities = {**work.turn.identities, **held}
        if read.served is not None:
            # The series the change resolved is linked to its part, as a
            # fetch links the series it resolves.
            work.turn.unit_defaults = merged_links(
                work.turn.unit_defaults, {read.served.spec_id: [read.served.link]}
            )

    # The card shows the change. The record keeps the sentence and the
    # spec_id for the next turn's model, and a state read shows neither.
    closed = EditClosed(
        closing(f"The card now shows {shown}.", decided.sentence),
        shown=False,
        user_display=display_line,
    )
    landed: asyncio.Future[SwapLanded] | None = (
        asyncio.get_running_loop().create_future() if held else None
    )
    swap = swapped(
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
    spec_id, _ = served
    # The card's frames are sent before the read below starts, and a card
    # that never landed is not read.
    if await landed is SwapLanded.GONE:
        yield ChangeRecorded(closed=swap.closed)
        return
    title = intent.get("title")
    drawn = await drawn_readings(
        surface,
        spec_id=spec_id,
        origin=move.block,
        reading=lambda: (
            move.reading
            if isinstance(move, UnitMove)
            else stored_reading(conversation.turn.readings, conversation.turns, move.card.spec_id)
        ),
        variable=title if isinstance(title, str) and title else move.title,
    )
    if drawn is None:
        yield ChangeRecorded(closed=swap.closed)
        return
    readings, block = drawn

    def recorded(work: ConversationState) -> bool:
        work.turn.readings = [*work.turn.readings, *readings]
        return False

    yield ChangeRecorded(closed=swap.closed, change=recorded, specs={spec_id: block})


async def _read_copy_currencies(conversation: ConversationState, read: Read) -> None:
    """The currencies dfo-apis converts the copy `read` drew to (route 7,
    `read_currency_offer`), joined to the open turn's (`TurnDraft.currencies`) unless
    the conversation holds them, so the redrawn card offers the copy's units."""
    copy = read.copy
    if copy is None or copy.spec_id in conversation.held_currencies():
        return
    if (currencies := await read_currency_offer(copy.spec_id)) is not None:
        conversation.turn.currencies = {
            **conversation.turn.currencies,
            copy.spec_id: currency_items(currencies),
        }


def _changed_money(
    work: ConversationState, move: UnitMove | ChangeMove, read: Read
) -> list[ShownMoney]:
    """The money the card shows after `move`. A change of years or places leaves its unit, only
    the default for one year where the last turn's was and the card still draws one."""
    if isinstance(move, UnitMove):
        return [ShownMoney(unit=move.unit)]
    if read.served is not None:
        return [ShownMoney(unit=UnitChoice.model_validate(read.served.link["unit"]))]
    block = stored_block(work.turn.specs, work.turns, move.card.spec_id)
    unit = served_unit(block) if block else None
    if unit is None:
        return []
    earlier = [
        ShownMoney.model_validate(each)
        for each in (work.prior_ledger_state() or {}).get("money_shown") or ()
    ]
    change = move.change
    years = (change.start_year, change.end_year) if isinstance(change, WindowChange) else move.drawn
    by_default = (
        years is not None
        and years[0] == years[1]
        and any(each.unit == unit and each.by_default for each in earlier)
    )
    return [ShownMoney(unit=unit, by_default=by_default)]
