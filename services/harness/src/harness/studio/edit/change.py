"""The Edit Card route and a card's change of unit, years or places, none of which resolves, plans
or runs an agent.

A card the conversation has no write token for is rebuilt as a new card, so the edit still lands in
the card's slot. An edit's events only read the conversation. Every write belongs to
`edit_event_frames`, in the stream owner's task.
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
from harness.cards.units.offer import unit_words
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
    changed_money,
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
from harness.turn.conversation.digest import card_record
from harness.turn.conversation.state import ConversationState, block_index
from harness.turn.slots.frames import frame_store_ref
from harness.turn.slots.units import with_money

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
    """The events of a card's change of unit, years or places, made with no model call.

    A step that refuses ends the turn with the card unchanged. Where a default's series serves the
    part, the record and the entry name the part, so no surface the model reads names the series. A
    failed read by Search after the card landed leaves the change made, with a warning.
    """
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
        # The card is redrawn as a create, so its stored chart must name its type.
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
    # The card's other facets are bound, so the data API elects none of them again.
    card = changed_card(move, read)
    # After the fetch, so the copy route 5 stored for the change's edit can serve the years.
    years: asyncio.Task[UnitCard] | None = None
    try:
        if card.total is not None:
            # A card on a sum takes its facets from its retrieval's frame, since the sum's series
            # may not name them.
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
        # A summed retrieval's series have the family ref of the spec it is served under.
        family = (
            move.card.total.served[0]
            if move.card.total is not None
            else (stored.get("frame_ref") or {}).get("spec_id"),
            frame_ref.get("spec_id"),
        )
        if card.total is not None:
            # `aggregate` would add two methods' figures, or label a sum of another unit as the
            # card's, so the series must share the unit, source and method the sum was drawn with.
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

    # The card left the canvas while its data was read, so nothing is written.
    gone = (step("u3", "Redraw the card", failed=UNIT_GONE_NOTE), EditClosed(UNIT_GONE_NOTE))
    if block_index(conversation.composition, move.component_id) is None:
        for event in gone:
            yield event
        return

    draft, retitle = redrawn_intent(stored, frame_ref, move, family=family)
    # A retrieval's rows are read at the pair the store has them under, a sum's at the sum's pair.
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
        record=card_record(conversation.components.get(move.component_id)),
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
    # A widened fetch can lack the year asked, and the platform then draws the year before under a
    # title naming the year asked. A stat card always states the year it draws, so one that states
    # none is refused too.
    if drawn_at is not None and drawn_year(written["component"]) != drawn_at:
        yield step("u3", "Redraw the card", failed=NO_DATA)
        for event in close(f"{UNIT_UNCHANGED} {NO_DATA}"):
            yield event
        return
    shown = read.phrase.removeprefix("in ").removeprefix("for ")
    # The next turn's model must fetch what the card draws.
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

    # Written with the card, so a turn cut after the card lands still names the copy it draws.
    served = (
        (read.copy.spec_id, read.copy.identity)
        if read.copy is not None and read.part is None
        else None
    )
    fetched_with = card.fetch_args(served[0]) if served is not None else None
    unit_served: dict[str, Any] | None = None
    if read.part is not None:
        # Named by the part the series stood for, so no surface the model reads names the series.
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
            # The unit picked decides the prices of every spec the card rests on, whether or not
            # Search reads it again.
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
        work.turn.money_shown = with_money(work.turn.money_shown, changed_money(work, move, read))
        if held:
            work.turn.identities = {**work.turn.identities, **held}
        if read.served is not None:
            # As a fetch links the series it resolves.
            work.turn.unit_defaults = merged_links(
                work.turn.unit_defaults, {read.served.spec_id: [read.served.link]}
            )

    # Kept in the record for the next turn's model. The card already shows the change.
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
        gone=gone,
        card=card,
        intent=intent,
        closes=landed is None,
        landed=landed,
        fetched=fetched_with,
        unit_served=unit_served,
        cut=decided.cut,
        record=decided.record,
    )
    yield swap
    if landed is None or served is None:
        return
    spec_id, _ = served
    # The card's frames are sent before the read below starts, and a card that never landed is not
    # read.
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
    """So the redrawn card offers the copy's units."""
    copy = read.copy
    if copy is None or copy.spec_id in conversation.held_currencies():
        return
    if (currencies := await read_currency_offer(copy.spec_id)) is not None:
        conversation.turn.currencies = {
            **conversation.turn.currencies,
            copy.spec_id: currency_items(currencies),
        }
