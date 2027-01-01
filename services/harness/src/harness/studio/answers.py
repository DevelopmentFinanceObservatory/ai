"""Studio answer and refusal helpers: reading interrupt answers and composing refusal responses."""

from __future__ import annotations

import json
from typing import Any

from common.mcp.refusal import RetryMode
from fastapi.responses import JSONResponse

from harness.agents.host.decision_pick import is_decision_choice
from harness.agents.orchestrator.run import loads_as_history
from harness.agents.planner.offer import OFFER_OPTION_PREFIX
from harness.cards.records.chips import (
    CHIP_STALE_NOTE,
    is_count_choice,
    stored_choice,
    stored_count,
)
from harness.cards.units.moves import (
    PLACES_NOT_SERVED,
    ChangeMove,
    UnitMove,
    change_move,
    unit_move,
)
from harness.cards.units.offer import (
    offered_unit_refusal,
    row_units,
    unit_option_id,
    unit_phrase,
    unit_words,
    whole_units,
)
from harness.cards.units.place_options import PlaceOptionsReader, RolePlaces
from harness.graph.nodes.expected_card import EARLIER_QUESTIONS
from harness.graph.seeds import seeds_slot
from harness.pipeline.stated_scope import LICENCE_SLOT
from harness.pipeline.translation.stated_drop import STATED_DROP_OPTION_PREFIX
from harness.turn.conversation.approval import ApprovalDecision
from harness.turn.conversation.pending import PendingInterrupt, PendingQuestion
from harness.turn.conversation.state import (
    TITLE_QUESTIONS_KEPT,
    ConversationState,
    cut_words,
    tool_error_response,
)
from harness.turn.conversation.store.convert import (
    HistoryOnlyError,
    canonical_choice,
    canonical_id,
    conversation_ids,
)
from harness.turn.slots.asks import CarriedRef, TurnInput
from harness.turn.slots.keys import (
    APPLY_CHOICE_SLOT,
    CONVERSATION_IDS_SLOT,
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
)
from harness.wire.base import ErrorCode, ToolError
from harness.wire.cards import ComponentRefIntent, CompositionManifest
from harness.wire.frames import ElicitationInput, PlanRevisionStaleError
from harness.wire.requests import (
    AddOp,
    CompositionMutation,
    ElicitationAnswer,
    InterruptDecision,
    InterruptResponse,
    OptionAnswer,
    OptionsAnswer,
    SkippedAnswer,
    TextAnswer,
    TurnRequest,
    UnitAnswer,
)
from harness.wire.units import ApplyChoice, PlacesChange, UnitChoice, UnitOffer

# The wire decision on a plan interrupt, as `/interrupt` records it.
APPROVAL_DECISION = {
    InterruptDecision.APPROVE: ApprovalDecision.APPROVED,
    InterruptDecision.AMEND: ApprovalDecision.AMENDED,
    InterruptDecision.REJECT: ApprovalDecision.REJECTED,
}


_ANSWER_KINDS: dict[ElicitationInput, frozenset[str]] = {
    ElicitationInput.SINGLE_SELECT: frozenset({"option", "text", "skipped"}),
    ElicitationInput.MULTI_SELECT: frozenset({"options", "text", "skipped"}),
    ElicitationInput.TEXT: frozenset({"text", "skipped"}),
    ElicitationInput.UNIT: frozenset({"unit", "skipped"}),
}


def _answer_kinds(question: PendingQuestion) -> frozenset[str]:
    """The answer kinds `question` takes in the form its frame sent. A unit question restored from
    the conversation row also takes a pick of one unit, since a page may have been sent it as a
    `single_select`.
    """
    kinds = _ANSWER_KINDS[question.input]
    if question.native_input is ElicitationInput.UNIT:
        return kinds - {"text"}
    if question.input is ElicitationInput.UNIT and question.options:
        return kinds | {"option"}
    return kinds


def _answers_refusal(
    questions: tuple[PendingQuestion, ...], answers: dict[str, ElicitationAnswer]
) -> str | None:
    """What is wrong with `answers`, or `None`. Every question is answered exactly once, in the form
    its frame sent.
    """
    asked = [question.id for question in questions]
    missing = [question_id for question_id in asked if question_id not in answers]
    extra = sorted(set(answers) - set(asked))
    if missing or extra:
        return f"answers must name exactly the questions {asked}: missing {missing}, extra {extra}"
    for question in questions:
        if problem := _answer_refusal(question, answers[question.id]):
            return problem
    return None


def _answer_refusal(question: PendingQuestion, answer: ElicitationAnswer) -> str | None:
    kinds = _answer_kinds(question)
    if answer.kind not in kinds:
        return f"question {question.id!r} is answered by {sorted(kinds)}, not {answer.kind!r}"
    match answer:
        case OptionAnswer(option_id=option_id) if option_id not in question.options:
            return f"option {option_id!r} is not offered by question {question.id!r}"
        case OptionsAnswer(option_ids=option_ids) if unknown := [
            option_id for option_id in option_ids if option_id not in question.options
        ]:
            return f"options {unknown} are not offered by question {question.id!r}"
        case UnitAnswer() if question.unit is not None and (
            problem := offered_unit_refusal(question.unit, _answered_unit(answer))
        ):
            return f"question {question.id!r}: {problem}"
        case SkippedAnswer() if not question.skippable:
            return f"question {question.id!r} cannot be skipped"
    return None


def _answered_unit(answer: UnitAnswer) -> UnitChoice:
    return UnitChoice(currency=answer.currency, prices=answer.prices, base_year=answer.base_year)


def _elicitation_refusal(pending: PendingInterrupt, body: InterruptResponse) -> str | None:
    """What is wrong with an `answer` or `skip` to an elicitation, or `None`."""
    if body.decision is InterruptDecision.SKIP:
        if body.payload is not None or body.answers is not None:
            return "decision 'skip' takes no payload or answers"
        return None if pending.skippable else "this elicitation cannot be skipped as a whole"
    if body.payload is not None:
        return "an elicitation answer carries answers, not a payload"
    if body.answers is None:
        return "decision 'answer' requires answers, one per question id"
    return _answers_refusal(pending.questions, body.answers)


def interrupt_refusal(
    pending_by_id: dict[str, PendingInterrupt], body: InterruptResponse
) -> JSONResponse | None:
    """Everything that can be wrong with an interrupt response, or `None`. An answer naming another
    plan revision than the one awaiting an answer gets that plan's card back, even when a later
    card replaced its interrupt.
    """
    pending = pending_by_id.get(body.interrupt_id)
    if pending is None:
        current = _current_plan(pending_by_id)
        if (
            body.plan_revision is not None
            and current is not None
            and body.plan_revision != current.plan_revision
        ):
            return _stale_plan_refusal(current)
        return tool_error_response(
            ToolError(
                error=ErrorCode.NOT_FOUND,
                retry=RetryMode.DO_NOT_RETRY,
                detail=f"no pending interrupt {body.interrupt_id!r} on this conversation",
            ),
            status_code=404,
        )
    allowed = (
        {InterruptDecision.ANSWER, InterruptDecision.SKIP}
        if pending.kind == "elicitation"
        else {
            InterruptDecision.APPROVE,
            InterruptDecision.AMEND,
            InterruptDecision.REJECT,
            InterruptDecision.SWITCH,
        }
    )
    detail: str | None = None
    fix: str | None = None
    if body.decision not in allowed:
        detail = f"decision {body.decision.value!r} does not apply to a {pending.kind} interrupt"
        fix = f"send one of: {', '.join(sorted(d.value for d in allowed))}"
    elif pending.kind == "elicitation":
        detail = _elicitation_refusal(pending, body)
    elif body.answers is not None:
        detail = "a plan interrupt takes no answers"
    elif body.decision is InterruptDecision.AMEND:
        if not body.payload:
            detail = "decision 'amend' requires a text payload"
    elif body.payload is not None:
        detail = f"decision {body.decision.value!r} does not take a payload"
    elif body.decision is InterruptDecision.SWITCH:
        return _switch_refusal(pending, body)
    elif body.plan_revision is not None and body.plan_revision != pending.plan_revision:
        return _stale_plan_refusal(pending)
    if detail is None:
        return None
    return tool_error_response(
        ToolError(
            error=ErrorCode.BINDING_INVALID,
            retry=RetryMode.CORRECT_AND_RETRY,
            detail=detail,
            fix=fix,
        ),
        status_code=422,
    )


def _row_unit_offer(pending: PendingInterrupt, choice_id: str) -> UnitOffer | None:
    decisions = (pending.card.decisions if pending.card is not None else None) or ()
    return next((d.unit for d in decisions if d.choice_id == choice_id), None)


def switch_answer(body: InterruptResponse) -> dict[str, Any]:
    """What a `switch` answer hands the paused `approve` node."""
    switch: dict[str, Any] = {"choice_id": body.choice_id, "option_id": body.option_id}
    if body.unit is not None:
        switch["unit"] = body.unit.model_dump(mode="json", exclude_none=True)
    return switch


def _switch_refusal(pending: PendingInterrupt, body: InterruptResponse) -> JSONResponse | None:
    """What is wrong with a `switch` on a plan card, or `None`. Another revision is refused 409
    `plan_revision_stale`, and an option or unit the card does not offer 422
    `switch_option_unavailable`. `detail` is copy the card shows.
    """
    if body.plan_revision != pending.plan_revision:
        return _stale_plan_refusal(pending)
    choice = pending.choices.get(body.choice_id or "")
    option = choice.options.get(body.option_id or "") if choice is not None else None
    offer = _row_unit_offer(pending, body.choice_id or "")
    if choice is None:
        detail = "That choice cannot be switched on this plan."
    elif body.unit is not None:
        if offer is None:
            detail = "That choice offers no unit."
        elif unit_option_id(body.unit) != body.option_id:
            detail = "That option is not the unit picked."
        elif (refusal := offered_unit_refusal(offer, body.unit)) is not None:
            detail = f"That unit is not offered for this choice: {refusal}."
        elif body.option_id == choice.active:
            detail = f"The plan already uses {unit_phrase(body.unit, offer)}."
        else:
            return None
    elif option is None:
        detail = "That option is not offered for this choice."
    elif body.option_id == choice.active:
        verb = "uses" if is_decision_choice(body.choice_id or "") else "counts"
        detail = f"The plan already {verb} {option.label}."
    elif option.status == "unavailable":
        detail = f"{option.label} cannot be counted for this plan."
    else:
        return None
    return tool_error_response(
        ToolError(
            error=ErrorCode.CONSTRAINT_VIOLATION,
            retry=RetryMode.CORRECT_AND_RETRY,
            constraint_id="switch_option_unavailable",
            detail=detail,
            fix="choose an option the plan card offers",
        ),
        status_code=422,
    )


def _chip_label(conversation: ConversationState, pick: ApplyChoice) -> str | JSONResponse:
    """The label of the option a chip moves to, or its 422 refusal, whose `detail` is copy the
    client shows.

    A chip applies only on the conversation's latest answered turn and while the newest reading with
    its choice is the one it switches, since a plan card's switch in a later turn compiles a new
    reading of the same choice.
    """
    answered = [
        number
        for number, turn in enumerate(conversation.turns, start=1)
        if turn.get("assistant") and not turn.get("error")
    ]
    readings = [reading for turn in conversation.turns for reading in turn.get("readings") or ()]
    if not conversation.turn.recorded:
        readings.extend(conversation.turn.readings)
    if is_count_choice(pick.choice_id):
        refused = _count_chip_refusal(readings, pick, latest=answered[-1:] == [pick.turn])
    else:
        refused = _scope_chip_refusal(readings, pick, latest=answered[-1:] == [pick.turn])
    if isinstance(refused, str):
        return refused
    constraint, detail = refused
    return tool_error_response(
        ToolError(
            error=ErrorCode.CONSTRAINT_VIOLATION,
            retry=RetryMode.DO_NOT_RETRY,
            constraint_id=constraint,
            detail=detail,
            pointer="/apply_choice",
        ),
        status_code=422,
    )


def _scope_chip_refusal(
    readings: list[dict[str, Any]], pick: ApplyChoice, *, latest: bool
) -> str | tuple[str, str]:
    found = stored_choice(readings, pick.choice_id)
    reading, choice = found if found is not None else (None, None)
    option = choice.alternatives.option(pick.option_id) if choice is not None else None
    if (
        not latest
        or reading is None
        or choice is None
        or reading.spec_id != pick.spec_id
        or (option is not None and pick.option_id == choice.active)
    ):
        return "scope_choice_stale", CHIP_STALE_NOTE
    if option is None:
        return "switch_option_unavailable", "That option is not offered here."
    if option.status == "unavailable":
        return (
            "switch_option_unavailable",
            f"{option.label} cannot be counted for this answer.",
        )
    return option.label


def _count_chip_refusal(
    readings: list[dict[str, Any]], pick: ApplyChoice, *, latest: bool
) -> str | tuple[str, str]:
    """The chip is stale when a later fetch read another of the part's counts."""
    counted = stored_count(readings, pick.choice_id)
    if (
        not latest
        or counted is None
        or counted.reading.spec_id != pick.spec_id
        or counted.current != pick.spec_id
        or pick.option_id == pick.spec_id
    ):
        return "scope_choice_stale", CHIP_STALE_NOTE
    other = next((o for o in counted.reading.alternatives if o.spec_id == pick.option_id), None)
    if other is None:
        return "switch_option_unavailable", "That option is not offered here."
    return other.label


async def card_move(
    conversation: ConversationState,
    body: TurnRequest,
    *,
    places: PlaceOptionsReader | None,
    listed: RolePlaces | None = None,
    places_gated: bool = False,
) -> UnitMove | ChangeMove | JSONResponse | None:
    """The card change `body` asks for, `None` when it asks none, or its HTTP refusal, whose
    `detail` is copy the client shows. A card off the canvas, or reading another spec than the
    one named, is `scope_choice_stale`. A failed read of the places is a 503 to retry.
    """
    if body.apply_unit is not None:
        move: UnitMove | ChangeMove | tuple[str, str] = unit_move(
            conversation.composition,
            conversation.components,
            conversation.turn.specs,
            conversation.turns,
            conversation.turn.readings,
            body.apply_unit,
            currencies=conversation.held_currencies(),
        )
    elif body.apply_change is not None:
        if places_gated and isinstance(body.apply_change.change, PlacesChange):
            return places_not_served_response()
        move = await change_move(
            conversation.composition,
            conversation.components,
            conversation.turn.specs,
            conversation.turns,
            conversation.conversation_id,
            body.apply_change,
            reader=places,
            listed=listed,
            definitions=conversation.held_definition,
        )
    else:
        return None
    if isinstance(move, UnitMove | ChangeMove):
        return move
    constraint, detail = move
    if constraint == PLACES_NOT_SERVED:
        return places_not_served_response()
    if constraint == "place_options_unavailable":
        return places_unavailable_response(detail, pointer="/apply_change")
    if body.apply_change is not None:
        pointer = "/apply_change"
    else:
        pointer = "/apply_unit/unit" if constraint == "unit_not_offered" else "/apply_unit"
    return tool_error_response(
        ToolError(
            error=ErrorCode.CONSTRAINT_VIOLATION,
            retry=RetryMode.DO_NOT_RETRY,
            constraint_id=constraint,
            detail=detail,
            pointer=pointer,
        ),
        status_code=422,
    )


def places_unavailable_response(detail: str, *, pointer: str) -> JSONResponse:
    """The 503 for a read of the places that failed or missed its deadline: retry shortly."""
    return tool_error_response(
        ToolError(
            error=ErrorCode.TRANSIENT_UNAVAILABLE,
            retry=RetryMode.RETRY_AFTER_DELAY,
            constraint_id="place_options_unavailable",
            detail=detail,
            pointer=pointer,
            retry_after_seconds=2,
        ),
        status_code=503,
    )


def places_refusal(constraint: str, detail: str, *, pointer: str) -> JSONResponse:
    return tool_error_response(
        ToolError(
            error=ErrorCode.CONSTRAINT_VIOLATION,
            retry=RetryMode.DO_NOT_RETRY,
            constraint_id=constraint,
            detail=detail,
            pointer=pointer,
        ),
        status_code=422,
    )


def change_request_line(move: UnitMove | ChangeMove) -> str:
    """The history record's text for a card change until it lands."""
    if isinstance(move, ChangeMove):
        return f"Change {move.title} to {move.words}."
    words = unit_words(move.unit, move.offer)
    return f"Change {move.title} to {words[:1].lower()}{words[1:]}."


def canonical_request(
    conversation: ConversationState, body: TurnRequest
) -> TurnRequest | JSONResponse:
    """`body` with each dataset id the conversation converted replaced by its `/v2` dataset. One it
    has as history only is refused 422 `dataset_history_only`, and the client searches again.
    """
    updates: dict[str, Any] = {}
    try:
        if (pick := body.apply_choice) is not None:
            spec_id = canonical_id(conversation, pick.spec_id)
            choice_id, option_id = canonical_choice(conversation, pick.choice_id, pick.option_id)
            updates["apply_choice"] = pick.model_copy(
                update={
                    "spec_id": spec_id,
                    "choice_id": choice_id,
                    "option_id": option_id,
                }
            )
        if (unit := body.apply_unit) is not None:
            updates["apply_unit"] = unit.model_copy(
                update={"spec_id": canonical_id(conversation, unit.spec_id)}
            )
        if (change := body.apply_change) is not None:
            updates["apply_change"] = change.model_copy(
                update={"spec_id": canonical_id(conversation, change.spec_id)}
            )
    except HistoryOnlyError as exc:
        member = next(
            name
            for name in ("apply_choice", "apply_unit", "apply_change")
            if getattr(body, name) is not None
        )
        return tool_error_response(
            ToolError(
                error=ErrorCode.CONSTRAINT_VIOLATION,
                retry=RetryMode.DO_NOT_RETRY,
                constraint_id=exc.code,
                detail="That data is no longer available here. Search for it again.",
                pointer=f"/{member}",
            ),
            status_code=422,
        )
    return body.model_copy(update=updates) if updates else body


def absent_card_response() -> JSONResponse:
    return tool_error_response(
        ToolError(
            error=ErrorCode.NOT_FOUND,
            retry=RetryMode.DO_NOT_RETRY,
            detail=(
                "This card is not part of this conversation, so the agent "
                "cannot answer about it. Ask again without the card."
            ),
            pointer="/component_ref/component_id",
        ),
        status_code=404,
    )


def turn_refusal_or_chip(
    conversation: ConversationState, body: TurnRequest
) -> JSONResponse | str | None:
    """The refusal of `body`, or the label its chip moves to. A follow-up about a card the
    conversation does not have is refused 404, since it would run as a plain turn with no card in
    view.
    """
    ref = body.component_ref
    if (
        ref is not None
        and ref.intent is ComponentRefIntent.FOLLOW_UP
        and ref.component_id not in conversation.components
    ):
        return absent_card_response()
    if body.apply_choice is None:
        return None
    return _chip_label(conversation, body.apply_choice)


def turn_opening(
    conversation: ConversationState,
    body: TurnRequest,
    chip_label: str | None,
    *,
    model_name: str,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """The inputs, state and text the turn opens with. `model_name` is the orchestrator's, since a
    conversation taken over whole must have been written by it.
    """
    focus = (
        body.component_ref.component_id
        if body.component_ref is not None
        and body.component_ref.intent is ComponentRefIntent.FOLLOW_UP
        else None
    )
    # The agent starts from counts and reads the canvas through `recall`.
    digest = conversation.canvas_summary_state(focus=focus)
    history = conversation.conversation_digest_state()
    seeds: list[Any] | dict[str, Any] | None = None
    if isinstance(body.seed_spec, list):
        seeds = seeds_slot(body.seed_spec)
    elif body.seed_spec is not None:
        # One reference, the reserved shape, which `graph.seed` reports unused.
        seeds = body.seed_spec.model_dump(mode="json")
    text = body.message if chip_label is None else f"Count {chip_label}."
    # On the `full` arm the orchestrator opens on the previous turn's conversation. The planner
    # reads the whole digest either way.
    arm = conversation.turn.usage.history or "digest"
    carried = (
        conversation.carried_opening(model_name=model_name, loads=loads_as_history)
        if arm == "full"
        else None
    )
    authored = body.authored
    inputs = TurnInput(
        message=text,
        history=arm,
        canvas_digest=json.dumps(digest) if digest else None,
        conversation_digest=json.dumps(history) if history else None,
        seeds=seeds,
        carried_from=(
            CarriedRef.of(turn=len(conversation.turns), history=carried[0])
            if carried is not None
            else None
        ),
        conversation_tail=json.dumps(carried[1]) if carried is not None else None,
        earlier_questions=conversation.earlier_user_words(EARLIER_QUESTIONS),
        authored_message=cut_words(authored.message) if authored is not None else None,
        authored_earlier=(
            [cut_words(words) for words in authored.earlier[-TITLE_QUESTIONS_KEPT:]]
            if authored is not None
            else []
        ),
    )
    state: dict[str, Any] = {"surface": body.surface.value}
    # The blocks of the earlier turns' readings stay in the conversation (`current_earlier_blocks`).
    ledger = conversation.prior_ledger_state()
    if ledger:
        ORCHESTRATOR_PRIOR_LEDGER_SLOT.write(state, ledger)
    # An earlier message or card may still name ids from before the conversation's conversion.
    if (ids := conversation_ids(conversation)) is not None:
        CONVERSATION_IDS_SLOT.write(state, ids)
    # The licence to read partly reported and projected years.
    if conversation.licence:
        LICENCE_SLOT.write(state, dict(conversation.licence))
    if body.apply_choice is not None:
        # `graph.seed` applies the chip, and the turn neither searches nor plans.
        APPLY_CHOICE_SLOT.write(state, body.apply_choice.model_dump(mode="json"))
    return inputs.model_dump(mode="json"), state, text


def _current_plan(pending_by_id: dict[str, PendingInterrupt]) -> PendingInterrupt | None:
    """The latest plan entry no segment is resuming, or `None`."""
    return next(
        (
            pending
            for pending in reversed(pending_by_id.values())
            if pending.kind == "plan" and pending.resuming_segment is None
        ),
        None,
    )


def _stale_plan_refusal(current: PendingInterrupt) -> JSONResponse:
    """With `current`'s card as the stream sent it, for the client to show in place of the one
    answered.
    """
    return tool_error_response(
        PlanRevisionStaleError(
            error=ErrorCode.EDIT_CONFLICT,
            retry=RetryMode.REFRESH_THEN_RETRY,
            constraint_id="plan_revision_stale",
            detail="This plan has changed since you chose. Choose again on the plan shown now.",
            fix="answer the plan in current_plan",
            current_plan=current.card,
        ),
        status_code=409,
    )


def _native_answer(question: PendingQuestion, answer: ElicitationAnswer) -> ElicitationAnswer:
    """A pick on a unit question is the whole unit the option names, and one sent for a
    `multi_select` is one tick.
    """
    if not isinstance(answer, OptionAnswer):
        return answer
    if ElicitationInput.UNIT in (question.input, question.native_input) and question.unit:
        unit = whole_units(question.unit)[answer.option_id]
        return UnitAnswer(kind="unit", **unit.model_dump())
    if question.native_input is ElicitationInput.MULTI_SELECT:
        return OptionsAnswer(kind="options", option_ids=[answer.option_id])
    return answer


def resume_answer(question: PendingQuestion, answer: ElicitationAnswer) -> dict[str, Any]:
    match _native_answer(question, answer):
        case OptionAnswer(option_id=option_id):
            return {"kind": "option", "spec_id": option_id}
        case OptionsAnswer(option_ids=option_ids):
            return {"kind": "options", "spec_ids": list(option_ids)}
        case UnitAnswer() as unit:
            return {
                "kind": "unit",
                **_answered_unit(unit).model_dump(mode="json", exclude_none=True),
            }
        case TextAnswer(text=text):
            return {"kind": "text", "text": text}
        case SkippedAnswer():
            return {"kind": "skipped"}


def _answered_lines(pending: PendingInterrupt, answers: dict[str, ElicitationAnswer]) -> list[str]:
    """With several questions, each answer follows its question. Skipped questions add nothing."""
    lines: list[str] = []
    for question in pending.questions:
        said: str | None
        match answers[question.id]:
            case OptionAnswer(option_id=option_id):
                said = question.options.get(option_id)
                if said and option_id.startswith("spec_"):
                    said = f"{said} ({option_id})"
            case OptionsAnswer(option_ids=option_ids):
                labels = [question.options.get(option_id) for option_id in option_ids]
                said = "; ".join(label for label in labels if label) or None
            case UnitAnswer() as answer:
                said = unit_words(_answered_unit(answer), question.unit)
            case TextAnswer(text=text):
                said = text
            case SkippedAnswer():
                said = None
        if said:
            lines.append(said if len(pending.questions) == 1 else f"{question.question} {said}")
    return lines


def answer_turn_lines(pending: PendingInterrupt, body: InterruptResponse) -> list[tuple[str, bool]]:
    """The lines an answer adds to the turn's record, each with whether the user wrote it. Search
    reads the user's words as scope the user stated, so a line code worded is marked as not
    theirs: a switch's option label, or a pick on a choice Search left out or on whether to go on
    with some asks.
    """
    if pending.kind == "elicitation":
        if body.decision is InterruptDecision.SKIP:
            return []
        answers = body.answers
        assert answers is not None  # `_elicitation_refusal` admits no answer without them
        user_words = not any(
            isinstance(answer, OptionAnswer)
            and answer.option_id.startswith((STATED_DROP_OPTION_PREFIX, OFFER_OPTION_PREFIX))
            for answer in answers.values()
        )
        return [(line, user_words) for line in _answered_lines(pending, answers)]
    match body.decision:
        case InterruptDecision.SWITCH:
            assert body.choice_id is not None and body.option_id is not None
            if (offer := _row_unit_offer(pending, body.choice_id)) is not None:
                # The unit in one form, whether or not it is one of the row's options.
                unit = body.unit or row_units(offer)[body.option_id]
                label = unit_phrase(unit, offer)
            else:
                label = pending.choices[body.choice_id].options[body.option_id].label
            verb = "use" if is_decision_choice(body.choice_id) else "count"
            return [(f"{verb} {label}", False)]
        case InterruptDecision.AMEND:
            return [(str(body.payload), True)]
    return []


def composition_refusal(
    manifest: CompositionManifest | None, body: CompositionMutation
) -> JSONResponse | None:
    """`None` means the mutation may proceed."""
    bootstrapping = (
        manifest is None
        and body.composition_id is None
        and all(isinstance(op, AddOp) for op in body.operations)
    )
    no_composition = manifest is None and not bootstrapping
    mismatched = (
        manifest is not None
        and body.composition_id is not None
        and manifest.composition_id != body.composition_id
    )
    if no_composition or mismatched:
        return tool_error_response(
            ToolError(
                error=ErrorCode.NOT_FOUND,
                retry=RetryMode.DO_NOT_RETRY,
                detail=f"no composition {body.composition_id!r} on this conversation",
            ),
            status_code=404,
        )
    current_revision = manifest.revision if manifest is not None else 0
    if body.expected_revision is not None and body.expected_revision != current_revision:
        return tool_error_response(
            ToolError(
                error=ErrorCode.EDIT_CONFLICT,
                retry=RetryMode.REFRESH_THEN_RETRY,
                detail=f"expected revision {body.expected_revision}, current is {current_revision}",
                fix="re-render from the current manifest and retry",
            ),
            status_code=409,
        )
    return None


def places_not_served_response() -> JSONResponse:
    return tool_error_response(
        ToolError(
            error=ErrorCode.CAPABILITY_UNAVAILABLE,
            retry=RetryMode.DO_NOT_RETRY,
            detail="Changing a card's places is not enabled on this deployment.",
        ),
        status_code=503,
    )
