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
from harness.studio.translate.fatal import closed_on_reply, stream_fatal
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.store import StudioStore
from harness.wire.frames import ActivityStep, ComponentCreated, CompositionUpdated


@dataclass(frozen=True)
class EditClosed:
    """The edit ends on `text`, its reply. A reply that is not `shown` is kept in the turn's record
    only. `user_display` is the user's message as a state read shows it, when the record's line
    is written for a model. `held_line` is shown after `text` and recorded under a separate key.
    """

    text: str
    shown: bool = True
    user_display: str | None = None
    held_line: str | None = None


@dataclass(frozen=True)
class EditFailed:
    error: Exception


@dataclass(frozen=True)
class CanvasChange:
    """A card write. `change` runs on the canvas as stored and returns whether it changed it, and
    `lineage` commits with it.
    """

    change: Callable[[ConversationState], bool]
    lineage: CardLineage | None = None
    # Search blocks by `spec_id`, joined to the conversation once the write commits. They are
    # process-local, so outside the write.
    specs: Mapping[str, Any] | None = None


class SwapLanded(Enum):
    """Where a card written to take another's slot (`CardSwap`) landed."""

    SWAPPED = "swapped"
    # The old card has no block, and the new card is kept off the canvas.
    HELD = "held"
    # Not kept: the old card left the canvas and the swap needed its slot.
    GONE = "gone"


@dataclass(frozen=True)
class CardSwap:
    """A card written to take card `replaces`' slot. `step` and `created` are published only once
    the write commits.

    A swap that does not `closes` is followed by the `ChangeRecorded` that ends the edit. `landed`
    is set to where the card landed, and cancelled by a write that raises. With `gone` given, a swap
    that finds the slot gone writes nothing and the edit ends on `gone`.
    """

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
    """The end of a card change whose `CardSwap` did not close the edit. `change`, given when Search
    read the dataset again, adds that reading to the turn, and `specs` its block. A turn its swap
    already closed writes and sends nothing more.
    """

    closed: EditClosed
    change: Callable[[ConversationState], bool] | None = None
    specs: Mapping[str, Any] | None = None


type EditEvent = BaseModel | EditClosed | EditFailed | CanvasChange | CardSwap | ChangeRecorded


async def edit_event_frames(  # noqa: PLR0911 -- one ending per kind of event
    event: EditEvent, *, conversation: ConversationState, store: StudioStore
) -> list[BaseModel]:
    """The numbered frames of `event`, with what it changes written first. A card write another
    instance's takeover fenced out raises `SegmentLost`, and one that cannot reach the database
    before the lease's deadline `DatabaseUnavailable`.
    """
    c = conversation
    match event:
        case EditClosed():
            return _closed_frames(c, event)
        case EditFailed(error=error):
            return [stream_fatal(c, error)]
        case CanvasChange(change=change, lineage=lineage, specs=specs):
            key = current_conversation_key.get()
            assert key is not None, "an edit runs only inside a conversation's stream"
            changed = await store.change_canvas(*key, change, lineage=lineage)
            if specs:
                c.turn.specs = {**c.turn.specs, **specs}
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
    """No frame of the card precedes its write, so a client never shows a card the canvas does not
    have.
    """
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
        c.turn.specs = {**c.turn.specs, **event.specs}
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
    """None for a turn already closed, as one whose swap found the slot gone is."""
    c = conversation
    if c.turn.recorded:
        return []
    if event.change is not None:
        key = current_conversation_key.get()
        assert key is not None, "an edit runs only inside a conversation's stream"
        await store.change_canvas(*key, event.change)
        if event.specs:
            c.turn.specs = {**c.turn.specs, **event.specs}
    return _closed_frames(c, event.closed)


def _closed_frames(conversation: ConversationState, closed: EditClosed) -> list[BaseModel]:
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
