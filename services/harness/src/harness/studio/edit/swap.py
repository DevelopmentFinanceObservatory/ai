"""`edit_events` and the generative edit flow that swaps a card for its edited draft."""

from __future__ import annotations

import functools
import logging
from collections.abc import AsyncGenerator, Mapping
from dataclasses import replace
from typing import Any

from common.apis.components import COMPONENT_ID
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY

from harness.cards.charts.cuts import CardRecord
from harness.cards.charts.facts import stored_stated_change
from harness.cards.charts.revise import same_select
from harness.cards.frames.provenance import CARD_FRAME_KEY
from harness.cards.units.card import CARD_UNIT_KEY, UnitCard
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.studio.edit.decide import (
    DECIDED_KEYS,
    EditDecided,
    decided_edit,
    described,
    drafted_edit,
    edited_record,
    merge_patch,
    named_patch,
    record_revision,
    refresh_block,
    retyped,
    revised_card,
    stated_draft,
    titled_draft,
    view_of,
)
from harness.studio.edit.events import CanvasChange, EditClosed, EditEvent, EditFailed
from harness.studio.edit.reads import (
    CHART_TYPES,
    close,
    closing,
    held_line,
    refused,
    step,
    swapped,
)
from harness.studio.translate.recording import RecordingExecutor
from harness.turn.conversation.digest import (
    block_title,
    card_record,
    card_runs,
    keep_card_record,
)
from harness.turn.conversation.state import ConversationState
from harness.wire.frames import StepProduced, component_revised, revised_warnings

logger = logging.getLogger(__name__)

# Intent fields a revise patch may not name, as apis
# `assembler.merge.merge_intent` refuses them.
_CREATE_ONLY_FIELDS = ("type", "frame_ref")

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


async def edit_events(
    *,
    recorder: RecordingExecutor,
    edit_model: Any,
    conversation: ConversationState,
    component_id: str,
    message: str,
    places: bool = False,
    write_deadline_s: float,
) -> AsyncGenerator[EditEvent]:
    """The Edit Card route's events: no resolve, no plan. A recreated card
    offers its places where `places` says the places read (route 7) is on, and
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


async def _edit_flow(  # noqa: PLR0911 -- one ending per refusal of the edit
    *,
    recorder: RecordingExecutor,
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
    create is (`decided_edit`): the select, window, order and change it writes pass
    the rules a create meets, and the reply ends on a code-written sentence for a cut
    or a dropped change. An edit naming nothing drawn, such as a title alone, is
    written as drafted and reads no rows. `write_deadline_s` bounds each write, which
    the reads before them leave time for (`_read_bound`).

    Its frames carry `seq` 0 until `edit_event_frames` numbers them, in the
    order this yields them.
    """
    c = conversation

    description = await recorder(tool="describe_component", args={"component_id": component_id})
    if description.get("outcome") != "ok":
        for frame in refused("e1", "Read the card", "I couldn't open that card.", description):
            yield frame
        return
    body = description.get("component_body") or {}
    stored = body.get("stored_intent") or {}
    current_revision = int(body.get("revision") or 1)
    yield step("e1", "Read the card")

    viewed: dict[str, Any] | None = None
    if isinstance(stored.get("frame_ref"), Mapping):
        viewed = await described(recorder, stored["frame_ref"])
    frame_view = view_of(viewed) or {}

    if edit_model is None:
        for frame in close("Card edits are not enabled on this deployment."):
            yield frame
        return
    drafted = await edit_model(message=message, stored_intent=stored, frame_view=frame_view)
    patch = drafted.get("patch")
    recreate = drafted.get("recreate")
    text = str(drafted.get("text") or "")
    if not patch and not recreate:
        for frame in close(text or "That edit isn't possible for this card's data."):
            yield frame
        return
    if recreate and not patch:
        recreate = retyped(recreate, stored)
    kept_record = card_record(c.components.get(component_id))
    edit = drafted_edit(
        stored, patch=patch, recreate=None if patch else recreate, record=kept_record
    )
    if patch:
        patch = named_patch(patch, edit)
        if not patch:
            # The patch named only an order the card cannot take.
            for frame in close("That edit isn't possible for this card's data."):
                yield frame
            return

    decided: EditDecided | None = None
    # A narration note or a source card draws no chart, so its draft goes to the
    # platform as drafted, which states what such a card takes.
    if edit.draws and stored.get("type") in CHART_TYPES:
        made = await decided_edit(
            recorder,
            component_id=component_id,
            stored=stored,
            edit=edit,
            drafted=patch or recreate,
            recreate=not patch,
            viewed=viewed,
            write_deadline_s=write_deadline_s,
            record=kept_record,
        )
        if made is not None and not isinstance(made, EditDecided):
            for frame in refused("e2", "Apply the edit", _EDIT_REFUSED, made):
                yield frame
            return
        decided = made
        if patch and decided is not None:
            patch = decided.patch or {
                # Sent as stored, so the platform answers with its head, which catches a
                # canvas behind it up (`_canvas_is_behind`).
                key: stored.get(key)
                for key in patch
                if key in (*DECIDED_KEYS, "title")
            }
    if decided is None:
        # The cut the card's record holds is of the members it draws now.
        members = {"select": stored.get("select"), **patch} if patch else recreate or {}
        same = same_select(stored.get("select") or {}, members.get("select") or {})
        stating = kept_record if same else replace(kept_record, title=None)
        patch = titled_draft(patch, stating) if patch else patch
        recreate = titled_draft(recreate, stating) if recreate else recreate
    if decided is None and patch:
        # Written as drafted, so the patch states its change itself: one it names from
        # the stored frame's view, and for an edit drawing nothing, such as a title
        # alone, the stored change as `/mcp`'s `chart` states it on a title revise.
        if edit.draws or "change" in patch:
            patch = stated_draft(patch, patch.get("select", stored.get("select")), frame_view)
        elif (change := stored_stated_change(stored, body.get("fact_summary"))) is not None:
            patch["change"] = change
    sentence = decided.sentence if decided is not None else ""
    cut = decided.cut if decided is not None else None
    record = decided.record if decided is not None else edited_record(kept_record, edit)

    write_token = c.write_tokens.get(component_id)
    can_revise = bool(write_token) or COMPONENT_ID.fullmatch(component_id) is not None
    # Set when the revise was refused because the new select needs another frame.
    moved = False
    if patch and can_revise:
        revise_args: dict[str, Any] = {
            "intent": patch,
            "component_id": component_id,
        }
        if write_token:
            revise_args[WRITE_TOKEN_KEY] = write_token
        if stored.get("frame_ref"):
            # The executor reads the card's lineage by this frame, which the
            # card's stored intent read above names.
            revise_args[CARD_FRAME_KEY] = stored["frame_ref"]
        written = await recorder(tool="write_component", args=revise_args)
        moved = (written.get("refusal") or {}).get(
            "code"
        ) == HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME
    if patch and can_revise and not moved:
        if written.get("outcome") != "ok" or not written.get("component"):
            frames = refused(
                "e2",
                "Apply the edit",
                _refused_lead(written, unreadable=_UNREADABLE_REVISE_LEAD),
                written,
            )
        elif _is_no_op(written["component"], current_revision) and not _canvas_is_behind(
            conversation, component_id, written["component"]
        ):
            # The platform treats an effectively-equal patch as a no-op.
            yield step("e2", "Apply the edit")
            if record != kept_record:
                # An order the user chose that the card is already drawn in.
                yield CanvasChange(functools.partial(_keep_record, component_id, record))
            frames = close(closing("The card already looks like that; nothing changed.", sentence))
        else:
            component = written["component"]
            token = recorder.write_token(component)
            revised = component_revised(component, component_id, patch)
            yield step(
                "e2",
                "Apply the edit",
                produced=StepProduced(component_id=component_id, revision=revised.revision),
            )
            caught_up = _is_no_op(component, current_revision)
            title = block_title(component) if caught_up else patch.get("title")
            lineage = recorder.card_lineage(component)
            runs = card_runs(component, lineage)
            offered = revised_card(
                c,
                component_id,
                component,
                lineage,
                merge_patch(stored, patch),
                places=places,
                cut=cut,
            )
            held = c.components.get(component_id) or {}
            revised = revised.model_copy(
                update={
                    "card_changes": offered.changes,
                    "warnings": revised_warnings(component, held.get("warnings")),
                }
            )
            frames: list[EditEvent] = [revised]

            def revise(work: ConversationState) -> bool:
                if token:
                    work.write_tokens = {**work.write_tokens, component_id: token}
                record_revision(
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
                keep_card_record(entry, record)
                return refresh_block(
                    work, component_id=component_id, revision=revised.revision, title=title
                )

            frames.append(CanvasChange(revise, lineage=lineage))
            held_text = held_line(
                conversation,
                component_id=component_id,
                runs=runs,
                reframed=_reframes(stored, merge_patch(stored, patch)),
            )
            closing_text = closing(text or "Done -- the card was updated.", sentence)
            frames.append(EditClosed(closing_text, held_line=held_text))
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
            for frame in refused("e2", "Apply the edit", _EDIT_REFUSED, {"refusal": create_only}):
                yield frame
            return
        intent = decided.written if decided is not None else merge_patch(stored, patch)
        if moved:
            step_label = "Rebuild the card"
            closing_text = closing(
                text or "Done -- the card was rebuilt with your change.", sentence
            )
        else:
            step_label = "Rebuild as a new card"
            # The model drafted `text` for an in-place revise; this is a new card.
            closing_text = closing(_REBUILT_TEXT, sentence)
    else:
        if decided is not None:
            intent = decided.written
        else:
            intent = {
                **stated_draft(recreate, recreate.get("select"), frame_view),
                "frame_ref": stored.get("frame_ref"),
            }
        step_label = "Rebuild the card"
        closing_text = closing(text or "Done -- the card was rebuilt with your change.", sentence)
    written = await recorder(tool="write_component", args={"intent": intent})
    if written.get("outcome") != "ok" or not written.get("component"):
        lead = _refused_lead(written, unreadable=_UNREADABLE_LEAD)
        for frame in refused("e2", step_label, lead, written):
            yield frame
        return
    yield swapped(
        recorder,
        c,
        component=written["component"],
        old_component_id=component_id,
        step_id="e2",
        step_label=step_label,
        closed=EditClosed(closing_text),
        places=places,
        reframed=_reframes(stored, intent),
        # The rebuild draws the old card's frame, so it reads what the old
        # card read: its scope, the labels a change set, and its places.
        card=UnitCard.from_json((c.components.get(component_id) or {}).get(CARD_UNIT_KEY)),
        intent=intent,
        cut=cut,
        record=record,
    )


def _keep_record(component_id: str, record: CardRecord, work: ConversationState) -> bool:
    """Keep `record` on the stored entry of card `component_id` (`CanvasChange`), which
    leaves the canvas as it is."""
    if (held := work.components.get(component_id)) is not None:
        entry = dict(held)
        keep_card_record(entry, record)
        work.components[component_id] = entry
    return False


def _reframes(stored: Mapping[str, Any], intent: Mapping[str, Any]) -> bool:
    """Whether `intent` draws another window or frame than the card's
    `stored` intent."""
    return any(intent.get(key) != stored.get(key) for key in ("window", "frame_ref"))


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
