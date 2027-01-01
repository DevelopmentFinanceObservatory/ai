"""The frames a paused segment sends: the plan card or the questions."""

from __future__ import annotations

import functools
import logging
import time
from typing import Any, cast

from common.telemetry.tracing import record_span

from harness.agents.host.switch_outcome import offered_slots
from harness.agents.planner.offer import left_out_sentences
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card import steps as steps_
from harness.cards.plan_card import titles
from harness.cards.plan_card.sentence_tables import DROPPED_REASON
from harness.pipeline.surface.context import current_conversation_id
from harness.plan.state.plan_slots import DECLINE_REASONS_SLOT
from harness.studio.translate.details import (
    caveats,
    choice_members,
    decision_kind,
    search_default,
    switch_failed,
    switchable,
)
from harness.studio.translate.questions import (
    asked_question,
    kept_question,
    plan_from_payload,
    planner_question,
)
from harness.studio.translate.recording import RecordingSurface
from harness.turn.conversation.pending import PendingInterrupt
from harness.turn.conversation.state import ConversationState
from harness.turn.events import Paused
from harness.turn.segment import wire_id
from harness.turn.slots.keys import APPROVE_PAUSE, ORCHESTRATOR_LEFT_ASKS_SLOT
from harness.turn.slots.units import card_unit_offers
from harness.wire.frames import (
    ElicitationRequest,
    MessageComplete,
    MessageDelta,
    PlanAction,
    PlanAsk,
    PlanDecision,
    PlanMoved,
    PlanOperation,
    PlanProposed,
    PlanRequirement,
    PlanStep,
    PlanVersioned,
)

logger = logging.getLogger(__name__)


# From the graph planner's words to the wire's.
_RESOLVED_BY_TO_WIRE = {"planner_default": "default", "user": "user"}


def pause_frames(
    conversation: ConversationState, pause: Paused, *, surface_recorder: RecordingSurface | None
) -> list[Any]:
    """The frame of `pause`: the plan card for an `approve` pause, the questions for any other.

    `conversation.pending[wire_id]` must be written only after every model to return has been built:
    building one can raise, and an interrupt the client was never shown can never be answered.
    """
    payload = pause.payload
    frame_id = pause.interrupt_id
    shown = conversation.pending.get(frame_id)
    if shown is not None and shown.frames:
        # A stream whose client never read this pause already translated it, so the replay sends the
        # same frames under fresh `seq`s.
        return [frame.model_copy(update={"seq": conversation.next_seq()}) for frame in shown.frames]
    if pause.kind == APPROVE_PAUSE:
        frames: list[Any] = []
        note = payload.get("refusal_note")
        if isinstance(note, str) and note:
            # Why the user sees this card: a refused amendment whose plan is offered again
            # unmodified, a draft made over a plan that could not be read, or one after an approved
            # plan stopped.
            frames.append(
                MessageDelta(event="message.delta", seq=conversation.next_seq(), text=note)
            )
            frames.append(
                MessageComplete(event="message.complete", seq=conversation.next_seq(), text=note)
            )
        version = int(payload.get("version", 1))
        latest = conversation.latest_plan_version
        restarted_from: str | None = None
        # A first draft made after an earlier plan card in the turn. That card is settled, so this
        # one supersedes nothing and starts its version ids afresh.
        new_plan = bool(payload.get("new_plan")) and latest is not None
        if new_plan:
            conversation.start_plan_lineage()
            latest = None
        elif payload.get("restarted"):
            # This plan was drafted over one that could not be read, so its version counts from 1.
            # The ids given out so far name versions of the plan it replaces, so they are forgotten.
            if latest is not None:
                restarted_from = conversation.plan_version_ids[latest]
            conversation.plan_version_ids.clear()
            conversation.latest_plan_version = latest = None
        if latest is not None and version < latest:
            # An amendment or a replan raises the version, so a lower one is a bug elsewhere. The
            # plan gets a fresh wire id, since `setdefault` would give the stale id of that version
            # number, and `latest_plan_version` does not move backwards.
            logger.error(
                "studio plan version regressed: version=%s < latest_plan_version=%s",
                version,
                latest,
            )
            plan_version_id = wire_id("plan")
            conversation.plan_version_ids[version] = plan_version_id
        else:
            plan_version_id = conversation.plan_version_ids.setdefault(version, wire_id("plan"))
            supersedes = (
                conversation.plan_version_ids[latest]
                if latest is not None and version > latest
                else restarted_from
            )
            if supersedes is not None:
                frames.append(
                    PlanVersioned(
                        event="plan.versioned",
                        seq=conversation.next_seq(),
                        plan_version_id=plan_version_id,
                        version=version,
                        supersedes=supersedes,
                    )
                )
            conversation.latest_plan_version = version
        plan = plan_from_payload(payload)
        unit_offers = card_unit_offers(pause.state, payload.get("revision"))
        # Each switch is tried in a dry run, whose time the plan card's span states.
        started = time.perf_counter()
        switches = offered_slots(pause.state, plan)
        record_span(
            "plan.card",
            {
                "dfo.plan_version": plan.version,
                "dfo.switches_offered": len(switches),
                "dfo.switch_dry_run_ms": round((time.perf_counter() - started) * 1000, 3),
            },
        )
        questions = plan_display.card_questions(plan)
        by_slot = {decision.slot: decision for decision in plan.decisions}
        named = functools.partial(titles.card_decision_text, plan=plan)
        option_named = functools.partial(titles.card_choice_text, plan=plan)
        revision = payload.get("revision")
        steps = [
            PlanStep(
                id=str(row["id"]),
                label=str(row["label"]),
                description=str(row["description"]),
                args=cast("dict[str, Any] | None", row["args"]),
                gives_answer=bool(row["gives_answer"]),
            )
            for row in plan_display.card_rows(plan)
        ]
        # These ids must match what `current_step_id` and each step's progress report have. They are
        # kept on the pending interrupt for whichever instance resumes the turn.
        step_order = (
            [step.id for step in plan.workflow.steps]
            if plan.workflow is not None
            else [step.id for step in steps]
        )
        step_labels = {step.id: step.label for step in steps}
        card_steps = steps_.card_steps(plan)
        if surface_recorder is not None:
            surface_recorder.set_step_labels(current_conversation_id.get(), step_labels, card_steps)
        # A requirement cites only the card's rows: a caveat it cites reaches the card as a caveat
        # alone.
        requirements = [
            PlanRequirement.model_validate(row).model_copy(
                update={
                    "decision_ids": [
                        slot for slot in cast("list[str]", row["decision_ids"]) if slot in questions
                    ]
                }
            )
            for row in steps_.requirement_rows(plan)
        ]
        operations = [
            PlanOperation(**cast("dict[str, Any]", row)) for row in steps_.operation_rows(plan)
        ]
        asks = [
            PlanAsk(
                ask=ask,
                answered_by=cast("list[str]", row["answered_by"]),
                declined=DROPPED_REASON if row["dropped"] else cast("str | None", row["reason"]),
                not_computed=cast("str | None", row["not_computed"])
                if row["answered_by"]
                else None,
            )
            for ask, row in zip(
                plan_display.shown_asks(plan),
                steps_.ask_rows(plan, DECLINE_REASONS_SLOT.read(pause.state)),
                strict=True,
            )
        ]
        decision_steps = steps_.decision_steps(plan)
        decisions = [
            PlanDecision.model_validate(
                {
                    "id": decision.get("slot", f"d{index + 1}"),
                    "question": questions[decision.get("slot", "")],
                    "chosen": option_named(
                        decision.get("chosen", ""), decision=held, options=offered
                    ),
                    "alternatives": (
                        [
                            option_named(option, decision=held, options=offered)
                            for option in decision["options"]
                        ]
                        if decision.get("options") is not None
                        else None
                    ),
                    # A reason saying only that Search's default holds says nothing.
                    "reason": ""
                    if search_default(held)
                    else named(decision.get("rationale", ""), decision=held),
                    "resolved_by": _RESOLVED_BY_TO_WIRE.get(
                        decision.get("resolved_by", ""), "default"
                    ),
                    "step_ids": decision_steps.get(decision["slot"]),
                    "kind": decision_kind(held, plan, unit_offers),
                    **choice_members(
                        held,
                        plan,
                        functools.partial(option_named, decision=held, options=offered),
                        unit_offers,
                        switches,
                    ),
                }
            )
            for index, decision in enumerate(payload.get("decisions", []))
            if decision.get("slot") in questions
            for held in [by_slot.get(decision["slot"])]
            for offered in [decision.get("options") or ()]
        ]
        choices = switchable(decisions)
        card = PlanProposed(
            event="plan.proposed",
            seq=conversation.next_seq(),
            interrupt_id=frame_id,
            plan_version_id=plan_version_id,
            version=version,
            title=plan_display.card_title(plan),
            summary=titles.card_summary(plan),
            steps=steps,
            decisions=decisions,
            actions=[
                PlanAction.APPROVE,
                PlanAction.AMEND,
                PlanAction.REJECT,
                *([PlanAction.SWITCH] if choices else []),
            ],
            revision=revision,
            requirements=requirements,
            operations=operations,
            asks=asks or None,
            moved=[PlanMoved.model_validate(moved) for moved in payload["moved"]]
            if payload.get("moved")
            else None,
            switch_failed=switch_failed(payload),
            # The parts of the question the plan leaves out come first: approving the card agrees to
            # go on without them.
            caveats=[
                *left_out_sentences(ORCHESTRATOR_LEFT_ASKS_SLOT.read(pause.state)),
                *caveats(plan),
            ],
            new_plan=True if new_plan else None,
        )
        frames.append(card)
        conversation.pending[frame_id] = PendingInterrupt(
            adk_id=frame_id,
            kind="plan",
            plan_version=version,
            plan_revision=revision,
            step_order=tuple(step_order),
            step_labels=step_labels,
            card_steps=card_steps,
            choices=choices,
            card=card,
            frames=tuple(frames),
        )
        return frames
    # The `ask` node pauses with one to three `questions`. A lone question is dismissed with the
    # whole pause, and each of several may be left to the agent. The planner's ask has its call's
    # arguments as `payload`, one question.
    asked = payload.get("questions")
    if asked:
        several = len(asked) > 1
        questions = [
            asked_question(question, skippable=several, features=conversation.client_features)
            for question in asked
        ]
        skippable = not several
    else:
        questions = [planner_question(payload)]
        skippable = True
    frame = ElicitationRequest(
        event="elicitation.request",
        seq=conversation.next_seq(),
        interrupt_id=frame_id,
        questions=questions,
        skippable=skippable,
    )
    conversation.pending[frame_id] = PendingInterrupt(
        adk_id=frame_id,
        kind="elicitation",
        questions=tuple(
            kept_question(question, entry)
            for question, entry in zip(questions, asked or [None], strict=True)
        ),
        skippable=skippable,
        frames=(frame,),
    )
    return [frame]
