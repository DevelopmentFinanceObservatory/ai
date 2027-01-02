"""The frames that close a segment that ran to its end, and the turn's chip telemetry."""

from __future__ import annotations

import functools
import logging
from typing import Any

from common.telemetry.tracing import record_event

from harness.cards.records.chips import basis_line, chip_kept, scope_chips
from harness.cards.records.text import (
    drawn_datasets,
    held_back_line,
    loose_match_notes,
    projection_chip,
)
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.usage import SET_ASIDE_REPLY
from harness.wire.frames import (
    ApplyChoiceSuggestion,
    Done,
    MessageComplete,
    MessageDelta,
    Suggestions,
)

logger = logging.getLogger(__name__)


def closing_frames(
    conversation: ConversationState,
    *,
    final_text: str,
    narration: list[str],
    new_question: str | None,
) -> tuple[list[Any], str]:
    """The frames that close a segment that did not pause: its reply, the
    turn's chips and the turn closed on `conversation`; with the final text
    as the reply leaves it."""
    frames: list[Any] = []
    set_aside = bool(new_question)
    if new_question:
        # The planner ended the turn before the agent answered: the reply
        # says the plan was set aside, for a client that does not read
        # `done.new_question`.
        final_text = SET_ASIDE_REPLY
    if not final_text.strip():
        final_text = ""
    # A turn whose cards answer it, the agent closing with no text, shows the
    # user what it streamed beside its calls, and closes with the same notes,
    # line and chips as one with text. Its record keeps the cards as its answer
    # (`cards_answer`), for a later turn's model, and the narration as what a
    # reload shows (`shown_answer`).
    shown_cards = bool(conversation.turn_cards_shown()) and not set_aside
    answer, shown = final_text, None
    if not final_text and shown_cards:
        shown = final_text = "\n\n".join(narration)
        answer = conversation.cards_answer()
    notes, basis, held = None, None, None
    # A set-aside turn's reply is the code's own, with no figures to note.
    answered = (bool(final_text) or shown_cards) and not set_aside
    # Every line on the turn's data speaks for the parts its cards draw, or for every part
    # used where there is no card or one draws data no part names.
    cards = conversation.turn_cards_described()
    drawn = drawn_datasets(
        cards,
        conversation.turn.readings,
        plans=conversation.turn.plans,
    )
    if answered or final_text:
        notes = (
            None
            if not answered
            else " ".join(
                loose_match_notes(
                    conversation.turn.readings,
                    specs=conversation.turn.specs,
                    plans=conversation.turn.plans,
                    drawn=drawn,
                    charted=conversation.turn.charted,
                )
            )
            or None
        )
        basis = (
            basis_line(
                conversation.turn.readings,
                specs=conversation.turn.specs,
                plans=conversation.turn.plans,
                drawn=drawn,
                cards=cards,
            )
            if answered
            else None
        )
        held = (
            held_back_line(
                conversation.turn_cards_shown(),
                projection_asked=conversation.turn.projection_asked,
            )
            if answered
            else None
        )
        blocks = [block for block in (notes, basis, held) if block]
        closing = "".join(f"\n\n{block}" for block in blocks) if final_text else "\n\n".join(blocks)
        if closing:
            final_text += closing
            frames.append(
                MessageDelta(event="message.delta", seq=conversation.next_seq(), text=closing)
            )
    if final_text:
        conversation.turn.final_text = final_text
        frames.append(
            MessageComplete(
                event="message.complete",
                seq=conversation.next_seq(),
                text=final_text,
            )
        )
    # `close_turn` below appends this turn's record, so its number is the
    # count of records before it, plus one.
    turn = len(conversation.turns) + 1
    chips = (
        [
            ApplyChoiceSuggestion(kind="apply_choice", turn=turn, **chip._asdict())
            for chip in scope_chips(
                conversation.turn.readings, specs=conversation.turn.specs, drawn=drawn
            )
        ]
        if answered
        else []
    )
    _record_chips(conversation, chips)
    projection = (
        projection_chip(
            conversation.turn_cards_shown(),
            block_of=functools.partial(_block_of, conversation),
            projection_asked=conversation.turn.projection_asked,
        )
        if answered
        else None
    )
    conversation.close_turn(
        final_text=answer,
        match_notes=notes,
        basis_line=basis,
        held_line=held,
        new_question=new_question,
        shown_answer=shown,
    )
    frames.append(
        Suggestions(
            event="suggestions",
            seq=conversation.next_seq(),
            items=[*([projection] if projection is not None else []), *chips],
        )
    )
    frames.append(
        Done(
            event="done",
            seq=conversation.next_seq(),
            trace_id=conversation.trace_id,
            composition=conversation.composition,
            new_question=new_question or None,
        )
    )
    return frames, final_text


def _record_chips(conversation: ConversationState, chips: list[ApplyChoiceSuggestion]) -> None:
    """Record the turn's chip events in telemetry, each a `scope_choice.*` event.

    `applied` or `not_applied` for a turn asked to apply a chip
    (`TurnDraft.applied_choice`), by whether the `seed` node
    applied it; `kept` or `reversed` when the turn before applied one, by
    whether this turn moved its choice back
    (`harness.cards.records.chips.chip_kept`); and `chips_shown` when the answer
    offers `chips`.
    """
    asked = conversation.turn.applied_choice
    if asked:
        outcome = "applied" if asked.get("spec_id") else "not_applied"
        logger.info("scope choice %s: choice_id=%s", outcome, asked.get("choice_id"))
        record_event(
            f"scope_choice.{outcome}",
            level="DEFAULT",
            metadata={key: str(value) for key, value in asked.items()},
        )
    _record_chip_kept(conversation)
    if chips:
        logger.info("scope chips shown: %d", len(chips))
        record_event(
            "scope_choice.chips_shown",
            level="DEFAULT",
            metadata={
                "count": len(chips),
                "choice_ids": ",".join(dict.fromkeys(chip.choice_id for chip in chips)),
                "option_ids": ",".join(chip.option_id for chip in chips),
            },
        )


def _record_chip_kept(conversation: ConversationState) -> None:
    """Record whether this turn kept the chip the turn before it applied
    (`harness.cards.records.chips.chip_kept`), as `scope_choice.kept` or
    `scope_choice.reversed`. Nothing when that turn applied none."""
    turns = conversation.turns
    applied = turns[-1].get("applied_choice") if turns else None
    if not applied or not applied.get("spec_id"):
        return
    kept = chip_kept(applied, conversation.turn.readings)
    outcome = "kept" if kept else "reversed"
    logger.info("scope choice %s: choice_id=%s", outcome, applied.get("choice_id"))
    record_event(
        f"scope_choice.{outcome}",
        level="DEFAULT",
        metadata={
            "choice_id": str(applied.get("choice_id")),
            "option_id": str(applied.get("option_id")),
        },
    )


def _block_of(conversation: ConversationState, spec_id: str) -> dict[str, Any] | None:
    """The spec block of `spec_id`: this turn's, else an earlier turn's."""
    return conversation.turn.specs.get(spec_id) or conversation.earlier_block(spec_id)
