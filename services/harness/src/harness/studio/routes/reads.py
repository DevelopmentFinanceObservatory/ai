"""The read routes (`/state`, `/places`), the stored conversation they project, and the refusals the write routes share with them."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from types import FunctionType
from typing import Any

from common.mcp.refusal import RetryMode, render_validation_errors_without_input
from fastapi import Header, Query
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from harness.cards.units.card import bound_facets
from harness.cards.units.changes import drawn_set, stored_card_changes, stored_unit_change
from harness.cards.units.moves import PLACES_UNREAD_NOTE, changeable
from harness.cards.units.place_options import (
    PlaceOptionsReader,
    PlacesNotServedError,
    PlacesRefusedError,
    PlacesUnavailableError,
    drawn_dataset,
    places_offered,
    read_role_places,
)
from harness.settings import Settings
from harness.studio.answers import (
    places_not_served_response,
    places_refusal,
    places_unavailable_response,
)
from harness.studio.auth import conversation_principal
from harness.studio.routes.claim import name_callers, studio_caller
from harness.studio.runner import StudioRunner
from harness.turn.conversation.digest import PLAN_LINK_KEY, REPLACED_CARD_KEY
from harness.turn.conversation.state import ConversationState, recorded_reply, tool_error_response
from harness.turn.conversation.store.standing import (
    Standing,
    StoredConversation,
    TurnStanding,
    pause_entry,
    turn_standing,
)
from harness.wire.base import ErrorCode, ToolError
from harness.wire.cards import FactSummary
from harness.wire.frames import (
    MAX_CLOSED_SINCE,
    CardChangeMark,
    ClosedTurn,
    ConversationRead,
    PendingPause,
    PlanApproved,
    StoredCard,
    TurnState,
    TurnStatusName,
)
from harness.wire.requests import ClientFeature
from harness.wire.units import PlaceOption, PlacesOptions

logger = logging.getLogger("harness.studio")


def _stored_card(
    component_id: str,
    entry: Mapping[str, Any],
    state: ConversationState,
    *,
    swapped: bool,
    places: bool,
) -> StoredCard | None:
    """The card `entry`, a stored component of `state`
    (`ConversationState.components`), for the state read. A card on the
    canvas carries the unit its stored `UnitCard` can change within
    (`stored_unit_change`) and the changes it offers (`stored_card_changes`),
    as `apply_unit` and `apply_change`, which refuse a card off the
    canvas, reads it. A card `swapped` in by the turn being read names the
    card whose slot it took (`REPLACED_CARD_KEY`), and a card drawn on a plan
    step's frame names that plan and step (`PLAN_LINK_KEY`). A `fact_summary`
    or a unit offer that cannot be read is left out and logged, and an entry
    with no type or title gives no card."""
    if not entry.get("type") or not entry.get("title"):
        return None
    try:
        summary = (
            FactSummary.model_validate(entry["fact_summary"])
            if entry.get("fact_summary") is not None
            else None
        )
    except ValidationError as exc:
        logger.warning(
            "studio state: component %s's stored fact summary does not validate: %s",
            component_id,
            render_validation_errors_without_input(exc, FactSummary),
        )
        summary = None
    unit_change = card_changes = None
    if _on_canvas(state, component_id):
        try:
            unit_change = stored_unit_change(
                entry, state.turn.specs, state.turns, currencies=state.held_currencies()
            )
            card_changes = stored_card_changes(entry, state.turn.specs, state.turns, places=places)
        except Exception:
            logger.warning(
                "studio state: component %s's stored offers cannot be read",
                component_id,
                exc_info=True,
            )
    replaces = entry.get(REPLACED_CARD_KEY) if swapped else None
    plan = entry.get(PLAN_LINK_KEY)
    linked = (
        isinstance(plan, Mapping)
        and isinstance(plan.get("plan_version_id"), str)
        and isinstance(plan.get("plan_step_id"), str)
    )
    return StoredCard(
        component_id=component_id,
        type=str(entry["type"]),
        title=str(entry["title"]),
        revision=int(entry.get("revision") or 1),
        fact_summary=summary,
        warnings=entry.get("warnings"),
        unit_change=unit_change,
        card_changes=card_changes,
        replaces=replaces if isinstance(replaces, str) else None,
        plan_version_id=plan["plan_version_id"] if linked else None,
        plan_step_id=plan["plan_step_id"] if linked else None,
    )


def _on_canvas(state: ConversationState, component_id: str) -> bool:
    """Whether `state`'s canvas holds card `component_id`."""
    blocks = state.composition.blocks if state.composition is not None else []
    return any(block.component_id == component_id for block in blocks)


def _open_user_message(state: ConversationState) -> str:
    """The latest turn's message as `_closed_turn` words it: the display line
    its record keeps once it closed with one, else the turn's own line."""
    if state.turn.recorded and state.turns:
        display = state.turns[-1].get("user_display")
        if isinstance(display, str) and display:
            return display
    return state.turn.user_message


def _closed_turn(turn_index: int, state: ConversationState, *, places: bool = False) -> ClosedTurn:
    """Turn `turn_index` of `state` as its stored record holds it, with the
    stored card of each card it made (`_stored_card`). The reply is the
    answer the user was shown with the notes and the basis line the stream
    appended to it (`harness.turn.conversation.state.recorded_reply`), as its
    `message.complete` sent it, and empty for a record whose stream sent none
    (`reply_shown: false`).
    The user's message is the record's display line where it keeps one
    (`user_display`), else its `user` line."""
    record = state.turns[turn_index - 1]
    reply = "" if record.get("reply_shown") is False else recorded_reply(record)
    listed = [
        card
        for card in record.get("cards") or []
        if isinstance(card, Mapping) and isinstance(card.get("component_id"), str)
    ]
    component_ids = [card["component_id"] for card in listed]
    # The cards this turn swapped into another card's slot
    # (`harness.studio.edit.reads.swapped`).
    swapped = {card["component_id"] for card in listed if card.get("action") == "recreated"}
    cards = [
        card
        for component_id in component_ids
        if (entry := state.components.get(component_id)) is not None
        and (
            card := _stored_card(
                component_id, entry, state, swapped=component_id in swapped, places=places
            )
        )
        is not None
    ]
    return ClosedTurn(
        turn_index=turn_index,
        user_message=record.get("user_display") or record.get("user") or "",
        reply=reply,
        component_ids=component_ids,
        cards=cards,
        approved=_approved_plans(record.get("approved")),
        error=record.get("error"),
        new_question=record.get("new_question"),
        card_change=_read_card_change(record.get("card_change")),
    )


def offering(studio: StudioRunner) -> PlaceOptionsReader | None:
    """The places reader while cards offer places (`places_offered`), else `None`."""
    reader = studio.place_options
    return reader if places_offered(reader) else None


def _read_card_change(stored: Any) -> CardChangeMark | None:
    """The `CardChangeMark` a turn record or the open turn keeps, `None` for
    none or one that does not validate, which is logged."""
    if not isinstance(stored, Mapping):
        return None
    try:
        return CardChangeMark.model_validate(stored)
    except ValidationError as exc:
        logger.warning(
            "studio state: a stored card change mark does not validate: %s",
            render_validation_errors_without_input(exc, CardChangeMark),
        )
        return None


def _approved_plans(stored: Any) -> list[PlanApproved] | None:
    """The `plan.approved` frames a turn recorded (`TurnDraft.approved`),
    for the state read, `None` when it recorded none. One
    that does not validate is left out."""
    approved: list[PlanApproved] = []
    for frame in stored if isinstance(stored, list) else ():
        try:
            approved.append(PlanApproved.model_validate(frame))
        except ValidationError as exc:
            logger.warning(
                "studio state: a stored approved plan does not validate: %s",
                render_validation_errors_without_input(exc, PlanApproved),
            )
    return approved or None


def _stored_standing(stored: StoredConversation) -> TurnStanding:
    """Where `stored`'s latest turn stands (`turn_standing`)."""
    return turn_standing(
        cursor_status=stored.turn_status,
        pause_id=stored.pause_id,
        lease_live=stored.lease_seconds is not None,
        state=stored.state,
    )


def _read_status(standing: TurnStanding) -> TurnStatusName:
    """The status the state read gives a turn of `standing`: a closed turn's
    own, `paused` for one whose pause awaits an answer, and `running` for
    the rest, which a page waits out (`HELD`) or carries on with `/resume`
    (`RESUMABLE`, `CARRY`, `REPLAY`)."""
    match standing.standing:
        case Standing.CLOSED:
            assert standing.closed is not None
            return TurnStatusName(standing.closed.value)
        case Standing.AWAITING_ANSWER:
            return TurnStatusName.PAUSED
        case Standing.HELD | Standing.RESUMABLE | Standing.CARRY | Standing.REPLAY:
            return TurnStatusName.RUNNING


def _conversation_read(
    stored: StoredConversation, *, since: int | None, places: bool = False
) -> ConversationRead:
    """`GET /api/studio/state`'s answer for `stored`: the turn, the closed
    turns after `since` (none when it is `None`), the open pause, and the
    canvas, its cards offering their places where `places` says places are
    offered. A conversation's records are kept one per turn in turn order
    (`ConversationState.close_turn`), so record `n - 1` is turn `n`'s."""
    state = stored.state
    standing = _stored_standing(stored) if state.turn_index else None
    status = _read_status(standing) if standing is not None else None
    turn = (
        TurnState(
            index=state.turn_index,
            status=status,
            trace_id=state.trace_id,
            user_message=_open_user_message(state),
            approved=(
                _approved_plans(state.turn.approved)
                if status in (TurnStatusName.RUNNING, TurnStatusName.PAUSED)
                else None
            ),
            card_change=_read_card_change(state.turn.card_change),
            lease_live=stored.lease_seconds is not None,
            retry_after_seconds=(
                math.ceil(stored.lease_seconds) if stored.lease_seconds is not None else None
            ),
        )
        if status is not None
        else None
    )
    indexes = range(since + 1, len(state.turns) + 1) if since is not None else range(0)
    closed = [_closed_turn(index, state, places=places) for index in indexes[:MAX_CLOSED_SINCE]]
    pause = None
    if standing is not None and standing.standing is Standing.AWAITING_ANSWER:
        found = pause_entry(state.pending, stored.pause_id)
        assert found is not None  # a turn awaits an answer on the entry that holds its pause
        _, entry = found
        pause = PendingPause.model_validate(
            {"interrupt_id": entry.adk_id, "kind": entry.kind, "frames": entry.frames}
        )
    return ConversationRead(
        conversation_id=state.conversation_id,
        title=state.title if ClientFeature.SESSION_TITLE in state.client_features else None,
        turn=turn,
        closed_since=closed,
        closed_total=len(state.turns),
        pause=pause,
        manifest=state.composition,
    )


def unknown_conversation_response(conversation_id: str) -> JSONResponse:
    """The 404 every route answers with for a conversation id its store
    does not hold. The wire has no "new conversation" signal, so this is
    what tells a lost or mistyped id apart from a fresh one (`/turn` is the
    only route that creates)."""
    return tool_error_response(
        ToolError(
            error=ErrorCode.NOT_FOUND,
            retry=RetryMode.DO_NOT_RETRY,
            detail=f"no conversation {conversation_id!r}",
            pointer="/conversation_id",
        ),
        status_code=404,
    )


def build_state(studio: StudioRunner, *, settings: Settings) -> FunctionType:
    """The `GET /api/studio/state` handler, bound to `studio` and `settings`."""

    async def state(
        conversation_id: str,
        since: int | None = Query(default=None, ge=0),
        authorization: str | None = Header(default=None),
        x_dfo_caller: str | None = Header(default=None),
    ) -> Response:
        """The conversation as stored (`harness.wire.ConversationRead`), read
        with no lock and no lease (`StudioStore.peek`), so it answers while a
        turn streams on any instance and changes nothing. `since` names the
        last turn the client holds; the closed turns after it come back,
        oldest first, at most `MAX_CLOSED_SINCE`. An unknown conversation
        answers 404 `not_found`. Members with no value are left out, as a
        stream's frames leave them out. A conversion the read makes names the
        conversation's caller and the `x-dfo-caller` the request carries
        (`harness.studio.routes.claim.studio_caller`)."""
        principal = await conversation_principal(
            studio.store, authorization, conversation_id, settings=settings
        )
        stored = await studio.store.peek(
            principal,
            conversation_id,
            end_caller=studio_caller(caller=x_dfo_caller, settings=settings),
        )
        if stored is None:
            return unknown_conversation_response(conversation_id)
        read = _conversation_read(stored, since=since, places=places_offered(studio.place_options))
        return JSONResponse(content=json.loads(read.model_dump_json(exclude_none=True)))

    return state


def build_places(studio: StudioRunner, *, settings: Settings) -> FunctionType:
    """The `GET /api/studio/places` handler, bound to `studio` and `settings`."""

    async def places(  # noqa: PLR0911 -- one distinct refusal per documented answer
        conversation_id: str,
        component_id: str,
        role: str,
        authorization: str | None = Header(default=None),
        x_dfo_caller: str | None = Header(default=None),
    ) -> Response:
        """The places role `role` of card `component_id` can change to
        (`harness.wire.PlacesOptions`), read from route 7 for the dataset the card draws
        (`harness.cards.units.place_options.read_role_places`), with no lock and no
        lease, as `/state` reads. Nothing is posted, but for a card showing one year of
        its dataset or facets its definition leaves unstated, which lists the places of
        route 5's copy pinning them (`harness.cards.units.place_options.drawn_dataset`).

        An unknown conversation answers 404 `not_found`; a card off the
        canvas or offering no change 422 `scope_choice_stale`, pointer
        `/component_id`; a role the card does not offer 422
        `change_not_offered`, pointer `/role`, and so does a role whose
        places route 7 refuses to list (a 400, 404 or 422); a read that fails or
        misses its deadline 503 `transient_unavailable`
        (`place_options_unavailable`), to retry; and an apis learnt to mount no
        `/v2` datasets routes (`harness.cards.units.place_options.places_offered`),
        503 `capability_unavailable`. The route 5 post, and a conversion the read makes,
        name the conversation's caller and the `x-dfo-caller` the request carries."""
        principal = await conversation_principal(
            studio.store, authorization, conversation_id, settings=settings
        )
        end_caller = studio_caller(caller=x_dfo_caller, settings=settings)
        name_callers(principal, conversation_id, end_caller)
        stored = await studio.store.peek(principal, conversation_id, end_caller=end_caller)
        if stored is None:
            return unknown_conversation_response(conversation_id)
        reader = offering(studio)
        if reader is None:
            return places_not_served_response()
        state = stored.state
        held = changeable(
            state.composition,
            state.components,
            state.turn.specs,
            state.turns,
            component_id,
            None,
            places=True,
        )
        if len(held) == 2:
            constraint, detail = held
            return places_refusal(constraint, detail, pointer="/component_id")
        card, _, offer, _ = held
        if not any(p.role == role for p in offer.places or ()):
            return places_refusal(
                "change_not_offered",
                "The places of this card cannot change there.",
                pointer="/role",
            )
        definition = state.held_definition(card.drawn)
        try:
            listed = await read_role_places(
                reader,
                dataset_id=await drawn_dataset(
                    card.drawn,
                    drawn_set(card, definition, bound_facets(card, definition)),
                    conversation_id=conversation_id,
                    component_id=component_id,
                ),
                role=role,
                conversation_id=conversation_id,
                component_id=component_id,
            )
        except PlacesNotServedError:
            return places_not_served_response()
        except PlacesRefusedError as exc:
            return places_refusal("change_not_offered", exc.told, pointer="/role")
        except PlacesUnavailableError:
            return places_unavailable_response(PLACES_UNREAD_NOTE, pointer="/role")
        answer = PlacesOptions(
            component_id=component_id,
            role=role,
            options=[PlaceOption(id=ref, label=label) for ref, label in listed.places],
            truncated=listed.truncated,
        )
        return JSONResponse(content=answer.model_dump(mode="json"))

    return places
