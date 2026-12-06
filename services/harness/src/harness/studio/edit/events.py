"""The edit events a card change or edit emits, and the Studio frames each becomes."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel

from harness.cards.frames.provenance import CardLineage
from harness.pipeline.surface.context import current_conversation_key
from harness.studio.store.store import StudioStore
from harness.studio.translate.fatal import _stream_fatal, closed_on_reply
from harness.turn.conversation.state import ConversationState
from harness.wire.frames import ActivityStep, ComponentCreated, CompositionUpdated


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
