"""Studio question readers: the planner and asked questions a pause carries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harness.cards.units.offer import unit_words, whole_unit_options, whole_units
from harness.plan.card import PLAN_CARD_KEYS
from harness.plan.model.plan import Plan as PlannerPlan
from harness.turn.conversation.pending import PendingQuestion
from harness.wire.frames import ElicitationInput, ElicitationOption, ElicitationQuestion
from harness.wire.requests import ClientFeature
from harness.wire.units import UnitOffer


def plan_from_payload(payload: dict[str, Any]) -> PlannerPlan:
    """The card `payload` as a plan, with the keys a card adds taken out. The node that offered the
    card validated its plan.
    """
    fields = {key: value for key, value in payload.items() if key not in PLAN_CARD_KEYS}
    return PlannerPlan.model_validate(fields)


def asked_question(
    question: Mapping[str, Any], *, skippable: bool, features: frozenset[ClientFeature]
) -> ElicitationQuestion:
    """One question of the `ask` node's pause as the frame asks it. A unit question has its offer
    and no free text.

    A client that declared no `unit_question` feature gets one as a `single_select` over the offer's
    whole units, and one that declared no `multi_select` gets that as a `single_select`.
    """
    if unit := question.get("unit"):
        offer = UnitOffer.model_validate(unit["offer"])
        if ClientFeature.UNIT_QUESTION in features:
            return ElicitationQuestion(
                id=str(question["id"]),
                question=str(question["question"]),
                input=ElicitationInput.UNIT,
                allow_free_text=False,
                skippable=skippable,
                unit=offer,
            )
        return ElicitationQuestion(
            id=str(question["id"]),
            question=str(question["question"]),
            input=ElicitationInput.SINGLE_SELECT,
            options=[
                ElicitationOption(id=option_id, label=unit_words(choice, offer))
                for option_id, choice in whole_units(offer).items()
            ],
            allow_free_text=False,
            skippable=skippable,
        )
    multi = bool(question.get("multi_select")) and ClientFeature.MULTI_SELECT in features
    return ElicitationQuestion(
        id=str(question["id"]),
        question=str(question["question"]),
        input=ElicitationInput.MULTI_SELECT if multi else ElicitationInput.SINGLE_SELECT,
        options=[
            ElicitationOption(id=str(candidate["spec_id"]), label=str(candidate["label"]))
            for candidate in question["candidates"]
        ],
        allow_free_text=True,
        skippable=skippable,
    )


def kept_question(asked: ElicitationQuestion, entry: Mapping[str, Any] | None) -> PendingQuestion:
    """`asked` as `/interrupt` checks its answer. One sent in another form than its native one keeps
    that form as `native_input`, which turns an `option` answer back.
    """
    offer = entry.get("unit") if entry is not None else None
    if offer:
        native: ElicitationInput | None = ElicitationInput.UNIT
    elif entry is not None and entry.get("multi_select"):
        native = ElicitationInput.MULTI_SELECT
    else:
        native = None
    unit = UnitOffer.model_validate(offer["offer"]) if offer else None
    return PendingQuestion(
        id=asked.id,
        question=asked.question,
        # A page that was sent the question as a pick answers with one of its whole units.
        options=whole_unit_options(unit)
        if unit is not None and asked.input is ElicitationInput.UNIT
        else {option.id: option.label for option in asked.options or ()},
        skippable=asked.skippable,
        input=asked.input,
        unit=unit,
        native_input=None if asked.input is native else native,
    )


def planner_question(args: dict[str, Any]) -> ElicitationQuestion:
    """The planner's ask as the frame's one question, `q1`. Its `options` are fixed choices that are
    no source, such as whether to add two datasets. The planner reads only a pick of one, so they
    take no free text.
    """
    candidates = args.get("candidates") or []
    fixed = args.get("options") or []
    recommended_spec_id = args.get("recommended_spec_id")
    options = [
        ElicitationOption(
            id=str(candidate.get("spec_id", "")),
            label=str(candidate.get("label", candidate.get("spec_id", ""))),
            recommended=bool(recommended_spec_id)
            and str(candidate.get("spec_id", "")) == recommended_spec_id,
        )
        for candidate in candidates
    ] + [ElicitationOption(id=str(option["id"]), label=str(option["label"])) for option in fixed]
    return ElicitationQuestion(
        id="q1",
        question=str(args.get("message", "Which reading did you mean?")),
        input=ElicitationInput.SINGLE_SELECT,
        options=options,
        allow_free_text=not fixed,
        rationale=(
            str(args["rationale"])
            if args.get("rationale") and any(option.recommended for option in options)
            else None
        ),
    )
