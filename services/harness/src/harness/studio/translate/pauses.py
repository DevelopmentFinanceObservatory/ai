"""The frames a paused segment sends: the plan card or the questions."""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Mapping
from typing import Any, cast

from common.telemetry.tracing import record_span

from harness.agents.host.switch_outcome import offered_slots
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
from harness.turn.slots.keys import APPROVE_PAUSE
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


# The graph's planner states `resolved_by` as planner_default/user
# (`harness.plan.model.decisions.ResolvedBy`); the wire vocabulary is default/user.
_RESOLVED_BY_TO_WIRE = {"planner_default": "default", "user": "user"}


def _ask_shown(row: Mapping[str, object], labels: Mapping[str, str]) -> str:
    """The ask of `row` (`ask_rows`) as the card shows it: an answered one with no prices of its
    own (`titles.without_prices`), or by the label of the step answering it, in `labels`, where
    its words cannot do without them. An ask not answered keeps its words, which can be why."""
    ask = str(row["ask"])
    steps = [step for step in cast("list[str]", row["answered_by"]) if step in labels]
    if not steps:
        return ask
    return titles.without_prices(ask) or labels[steps[-1]]


def pause_frames(
    conversation: ConversationState, pause: Paused, *, surface_recorder: RecordingSurface | None
) -> list[Any]:
    """The frame of `pause`, under the wire interrupt id the turn loop
    minted for it: the plan card for an `approve` pause, the questions
    for any other. A pause the conversation already holds, which a
    stream whose client never read it translated, is sent as that stream
    sent it (`PendingInterrupt.frames`).

    Every wire model either branch below returns is `extra="forbid"`,
    so building one is real work that can raise. Both branches write
    `conversation.pending[wire_id]` only after every model they are
    about to return has already been built successfully: written any
    earlier, a raise mid-construction would register an interrupt the
    client was never shown, an orphan nothing can ever answer (the
    mirrored rule on delete, at `harness.studio`'s `/interrupt` route,
    keeps a record from being lost the same way)."""
    payload = pause.payload
    frame_id = pause.interrupt_id
    shown = conversation.pending.get(frame_id)
    if shown is not None and shown.frames:
        # A stream whose client never read this pause translated it and
        # stored what it sent: the replay of the pause
        # (`harness.studio.routes.segment._replay_pause`) sends the same frames, the
        # lineage as that stream left it, under fresh `seq`s.
        return [frame.model_copy(update={"seq": conversation.next_seq()}) for frame in shown.frames]
    if pause.kind == APPROVE_PAUSE:
        frames: list[Any] = []
        note = payload.get("refusal_note")
        if isinstance(note, str) and note:
            # `harness.graph.nodes.planning`'s `planner` node sets this in three cases. Its
            # `"pending_refusal"` route (BUDGET_EXHAUSTED, or
            # QUESTION_FIXED on an entry with no amendment to hand back
            # as a new question), a refused amendment that still has a
            # `PENDING_APPROVAL` plan on record re-offered unmodified,
            # carries the refusal's sentence: the plan card below says
            # what is still approvable, and this says why the user is
            # seeing it again rather than the change they just asked
            # for. An `"ok"` draft made over a plan the node could not
            # read says so (`UNREADABLE_PLAN_NOTE`). The first draft
            # after an approved plan stopped and `plan_done` gave the
            # plan call back names the step it stopped at and why
            # (`ORCHESTRATOR_RETRY_NOTE_KEY`). Any other `"ok"` draft
            # carries no `refusal_note` and gets no message here.
            frames.append(
                MessageDelta(event="message.delta", seq=conversation.next_seq(), text=note)
            )
            frames.append(
                MessageComplete(event="message.complete", seq=conversation.next_seq(), text=note)
            )
        version = int(payload.get("version", 1))
        latest = conversation.latest_plan_version
        restarted_from: str | None = None
        # A first draft made after an earlier plan card in the turn. That
        # card is settled, so this one supersedes nothing, its version ids
        # are its own, and the card says it starts a plan. The turn's
        # first card has no earlier lineage to part from.
        new_plan = bool(payload.get("new_plan")) and latest is not None
        if new_plan:
            conversation.start_plan_lineage()
            latest = None
        elif payload.get("restarted"):
            # `harness.graph.nodes.planning`'s `planner` node drafted this plan from the
            # start, over a plan it could not read, so its version
            # counts from 1 on a line of its own. The ids given out so
            # far name versions of the plan it replaces: they are
            # forgotten, and the last card shown is superseded below.
            if latest is not None:
                restarted_from = conversation.plan_version_ids[latest]
            conversation.plan_version_ids.clear()
            conversation.latest_plan_version = latest = None
        if latest is not None and version < latest:
            # An amendment or a replan raises the version (see plan.py's
            # `Plan.amend`), and a plan drafted over an unreadable one
            # arrives `restarted` and is handled above. A lower version
            # arriving here is a bug elsewhere, not a real re-offer, so
            # this plan gets a fresh wire id rather than `setdefault`
            # handing back the stale one already given out for that
            # version number, and `latest_plan_version` does not move
            # backwards.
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
        # The planner decisions whose switch the server applies, read by a dry run
        # of each, whose time the plan card's span carries.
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
        # `plan.workflow.steps`' own ids are what
        # `harness.pipeline.execution.records.current_step_id` sets and each step's
        # `StepProgress` and `StepSettled` carry (`plan_display.card_rows` reads the same ids
        # off the same steps to build `steps` above); the fallback covers a plan
        # whose workflow this payload's `plan_from_payload` parse
        # somehow left unset. Recorded on the pending interrupt below,
        # beside the labels `/interrupt` restores on whichever instance
        # resumes the turn.
        step_order = (
            [step.id for step in plan.workflow.steps]
            if plan.workflow is not None
            else [step.id for step in steps]
        )
        step_labels = {step.id: step.label for step in steps}
        card_steps = steps_.card_steps(plan)
        if surface_recorder is not None:
            surface_recorder.set_step_labels(current_conversation_id.get(), step_labels, card_steps)
        # A requirement cites only the card's rows: a caveat it cites
        # reaches the card as a caveat alone.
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
                ask=_ask_shown(row, step_labels),
                answered_by=cast("list[str]", row["answered_by"]),
                declined=DROPPED_REASON if row["dropped"] else cast("str | None", row["reason"]),
                not_computed=cast("str | None", row["not_computed"])
                if row["answered_by"]
                else None,
            )
            for row in steps_.ask_rows(plan, DECLINE_REASONS_SLOT.read(pause.state))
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
                    # A unit row words its choice and alternatives as its options.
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
            title=titles.card_title(plan, step_labels),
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
            caveats=caveats(plan),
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
    # The graph's own `ask` node pauses with a `payload` that carries one
    # to three `questions`, each with its `candidates`. A lone question
    # is dismissed with the whole pause. Each of several may be left to
    # the agent. The planner node's pause on the planner's ask carries
    # the ask call's arguments as `payload`, one question
    # (`planner_question`).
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
