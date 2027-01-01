"""The `plan_start` and `planner` nodes: the agent's brief handed to the planner, and the plan it
drafts.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any, cast

from harness.agents.host import switch_outcome
from harness.agents.host.events import GraphEvent, PlannerStarted
from harness.agents.planner.session import ASKED_CALL_ID, PLANNER_ASK_PAUSE
from harness.agents.planner.translate.asked_prices import prices_not_as_asked
from harness.cards.plan_card.sentence_tables import StopCode
from harness.graph.interfaces import PlannerModel
from harness.graph.nodes import switch as switch_module
from harness.graph.nodes.switch import SwitchFailedError
from harness.pipeline.results import ProblemCode
from harness.plan.card import plan_card
from harness.plan.model.decisions import PlanStatus, UnreadablePickError
from harness.plan.model.plan import DecisionPick, pick_of
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.text import MAX_QUESTION_CHARS, cut_user_text
from harness.plan.state.held_plan import save_decision_pick
from harness.plan.state.plan_slots import (
    ASK_BREAKDOWNS_SLOT,
    ASKS_ACROSS_YEARS_SLOT,
    ASKS_SLOT,
    NewQuestionSource,
)
from harness.plan.state.slot import SessionState
from harness.turn.node import Next, Node, NodeCtx, Pause
from harness.turn.slots.asks import resume_answers
from harness.turn.slots.keys import (
    NEW_QUESTION_SLOT,
    ORCHESTRATOR_AMENDMENTS_SLOT,
    ORCHESTRATOR_BRIEF_KEY,
    ORCHESTRATOR_BRIEF_SLOT,
    ORCHESTRATOR_KEPT_ASKS_SLOT,
    ORCHESTRATOR_LEFT_ASKS_SLOT,
    ORCHESTRATOR_REPLANNED_STOP_SLOT,
    ORCHESTRATOR_RETRY_NOTE_SLOT,
    PICK_REPLAN_SLOT,
)
from harness.turn.slots.searches import (
    STALE_WHOLE_NOTE,
    STALE_WHOLE_UNPLANNED_NOTE,
    UNREADABLE_PLAN_NOTE,
    UNREADABLE_PLAN_UNPLANNED_NOTE,
    conversation_readings,
    readable_plan,
)

logger = logging.getLogger(__name__)


def planner_node(*, planner: PlannerModel) -> Node[GraphEvent]:
    async def run(ctx: NodeCtx[GraphEvent], node_input: Any) -> Next | Pause:
        return await _draft(ctx, node_input, planner=planner, answer=None)

    async def resume(
        ctx: NodeCtx[GraphEvent], node_input: Any, answer: dict[str, Any]
    ) -> Next | Pause:
        return await _draft(ctx, node_input, planner=planner, answer=answer)

    # A pick's replan the user stops offers the unchanged plan, whose pause records the Stop.
    return Node(run=run, resume=resume, stop_edges=frozenset({"pending_refusal"}))


async def _draft(
    ctx: NodeCtx[GraphEvent],
    node_input: Any,
    *,
    planner: PlannerModel,
    answer: dict[str, Any] | None,
) -> Next | Pause:
    """One planner entry, or its resume by the user's `answer`. A planner that raises fails the
    turn.

    A refusal never writes `ctx.state["plan"]`. Its edge is `"pending_refusal"` where that is still
    `PENDING_APPROVAL` and worth offering again, else `"refused"`. `"new_question"` ends the turn
    for an amendment read as a different question.

    A plan that cannot be read is drafted from the start, its version counting from 1 again. A
    pick's replan that is stopped, refused or raises puts back the state from before the pick. Every
    end but a planner-side ask clears the pick, so no later entry has it.
    """
    raw = ctx.state.get("plan")
    # The key itself, since the slot's read gives `None` when unset and cannot tell an unset brief
    # from a stored one.
    question = ctx.state.get(ORCHESTRATOR_BRIEF_KEY, "")
    payload = node_input if isinstance(node_input, dict) else {}
    refusal = payload.get("refusal")
    amendment_answer = payload.get("answer")
    amendment = amendment_answer.get("amendment") if isinstance(amendment_answer, dict) else None
    # Only `plan_start`'s payload has neither a `"plan"` nor a `"refusal"` key. The keys decide,
    # since an `"amend"` naming a stale revision has no amendment text either, and reading it as a
    # first draft would wipe out a plan still `PENDING_APPROVAL`. An earlier call's plan is withheld
    # here, so the planner clears its drafting state. Otherwise admission would hold the new call to
    # amending that stale plan.
    existing = readable_plan(ctx, raw)
    is_first_draft = "plan" not in payload and "refusal" not in payload
    # Nothing is left to amend or to replan from, so the question is drafted from the start, with
    # the amendment the user typed, and the card says why. A first draft never read the plan on
    # record, so it says nothing of one it cannot read.
    unreadable = bool(payload.get("unreadable_plan")) or bool(
        not is_first_draft and raw and existing is None
    )
    # `approve` cleared a plan resting on a whole an earlier release compiled.
    stale_whole = bool(payload.get("stale_whole"))
    if unreadable:
        refusal = None
        is_first_draft = True
    resuming = answer is not None
    try:
        pick = _pick(payload) if existing is not None else None
    except SwitchFailedError as exc:
        # No replan runs for a pick this release cannot read.
        assert existing is not None
        _end_pick_entry(ctx, before=_pick_snapshot(ctx, resuming=resuming))
        switch = payload.get("switch") or {}
        return Next(
            "pending_refusal",
            switch_module.switch_failed_offer(
                existing,
                choice_id=str(switch.get("choice_id")),
                option_id=str(switch.get("option_id")),
                error=exc,
            ),
        )
    ctx.emit(PlannerStarted(revising=not is_first_draft, pick=pick is not None))

    # What a pick's replan that is stopped, refused or raises puts back.
    before = _pick_snapshot(ctx, resuming=resuming) if pick is not None else None
    drafting = planner(
        ctx=ctx,
        question=question,
        readings=conversation_readings(ctx.state),
        prior_plan=(
            None if is_first_draft else (existing.model_dump(mode="json") if existing else None)
        ),
        refusal=refusal,
        amendment=amendment,
        canvas_digest=_digest(ctx, "canvas_digest"),
        conversation_digest=_digest(ctx, "conversation_digest"),
        pick=pick,
        answer=answer,
        restart=unreadable,
    )
    failed: SwitchFailedError | None = None
    try:
        drafted = await (drafting if pick is None else switch_module.unless_stopped(ctx, drafting))
    except SwitchFailedError as exc:
        # Only a pick's replan, stopped by the user.
        failed, drafted = exc, {}
    except BaseException:
        if before is not None:
            _end_pick_entry(ctx, before=before)
        raise
    asked = drafted.get("asked") if isinstance(drafted, dict) else None
    if asked is not None:
        # The planner's run ended on a question for the user. A pick's replan keeps its state for
        # the resume, and records what to put back should the resumed replan not land.
        if before is not None:
            PICK_REPLAN_SLOT.write(ctx.state, before)
        return planner_ask_pause(asked)
    refused = drafted.get("refused") if isinstance(drafted, dict) else None
    if pick is not None and (failed is not None or refused is not None):
        assert existing is not None and before is not None
        _end_pick_entry(ctx, before=before)
        switch = payload.get("switch") or {}
        return Next(
            "pending_refusal",
            switch_module.switch_failed_offer(
                existing,
                choice_id=str(switch.get("choice_id")),
                option_id=str(switch.get("option_id")),
                error=failed or _pick_refused(refused or {}, pick),
            ),
        )
    if refused is not None:
        return _refused_entry(
            ctx,
            refused,
            existing=existing,
            amendment=amendment,
            answer=answer,
            unreadable=unreadable,
            stale_whole=stale_whole,
        )
    planner_plan = PlannerPlan.model_validate(drafted["plan"])
    ctx.state["plan"] = planner_plan.model_dump_json()
    if amendment:
        ORCHESTRATOR_AMENDMENTS_SLOT.write(
            ctx.state,
            [
                *(ORCHESTRATOR_AMENDMENTS_SLOT.read(ctx.state) or ()),
                cut_user_text(str(amendment), MAX_QUESTION_CHARS),
            ],
        )
    if pick is not None:
        _end_pick_entry(ctx)
    notes = [STALE_WHOLE_NOTE if stale_whole else UNREADABLE_PLAN_NOTE] if unreadable else []
    if note := drafted.get("note"):
        notes.append(str(note))
    if is_first_draft and (retry := ORCHESTRATOR_RETRY_NOTE_SLOT.read(ctx.state)):
        # `plan_done` gave the plan call back after an approved plan stopped, and the card says why
        # it needs approving again.
        notes.append(str(retry))
        ORCHESTRATOR_RETRY_NOTE_SLOT.write(ctx.state, None)
    if pick is None:
        # The user reads what the plan could not put in the prices they asked for before approving
        # it.
        notes += prices_not_as_asked(cast(SessionState, ctx.state), planner_plan)
    return Next(
        "ok",
        plan_card(
            planner_plan,
            summary=drafted["summary"],
            refusal_note=" ".join(notes),
            # The draft's version counts from 1 again: no earlier card of the turn is a version of
            # this plan.
            restarted=unreadable,
            # A first draft starts a new plan card lineage. A re-offer of the plan on record keeps
            # the one it has.
            new_plan=is_first_draft and not unreadable,
        ),
    )


def _refused_entry(
    ctx: NodeCtx[GraphEvent],
    refused: Mapping[str, Any],
    *,
    existing: PlannerPlan | None,
    amendment: Any,
    answer: Mapping[str, Any] | None,
    unreadable: bool,
    stale_whole: bool,
) -> Next:
    """Where an entry the planner refused goes. A new question is the stored text of the user's
    message the hand-back names: what they typed in `answer`, or else the amendment.
    """
    if refused.get("code") == ProblemCode.QUESTION_FIXED and amendment:
        # The turn ends here, and the client sends the user's message as the next turn.
        typed = _typed_answer(answer)
        NEW_QUESTION_SLOT.write(
            ctx.state,
            typed
            if refused.get("new_question_in") == NewQuestionSource.ANSWER and typed
            else str(amendment),
        )
        return Next("new_question")
    text = str(refused.get("text", ""))
    if existing is not None and existing.status is PlanStatus.PENDING_APPROVAL:
        # The plan the user was looking at is untouched, so it is offered again with the refusal's
        # sentence, which says why their change did not land.
        note = (
            f"{text} Version {existing.version} is still there to "
            "approve; anything past that needs a new question."
        )
        return Next("pending_refusal", plan_card(existing, summary=note, refusal_note=note))
    if unreadable:
        lead = STALE_WHOLE_UNPLANNED_NOTE if stale_whole else UNREADABLE_PLAN_UNPLANNED_NOTE
        text = f"{lead} {text}".rstrip()
    asks, last = refused.get("asks_planned"), refused.get("last_refusal")
    return Next(
        "refused",
        {
            "text": text,
            "final": bool(refused.get("final")),
            "code": refused.get("code"),
            **({"last_refusal": last} if isinstance(last, str) else {}),
            **({"because": refused["because"]} if refused.get("because") else {}),
            **({"asks_planned": asks} if asks else {}),
        },
    )


def _typed_answer(answer: Mapping[str, Any] | None) -> str | None:
    """The text the user typed in `answer`, or `None` for no answer, a skip, or a pick of an option."""
    reply = (resume_answers(answer) or {}).get("q1")
    if not isinstance(reply, Mapping) or reply.get("kind") != "text":
        return None
    text = reply.get("text")
    return text if isinstance(text, str) and text.strip() else None


def _pick(payload: dict[str, Any]) -> DecisionPick | None:
    """The planner decision's option the user picked, if any. Raises `SwitchFailedError` for a pick
    this release cannot read, such as one written before a deploy, and the user picks it again.
    """
    try:
        return pick_of(payload.get("pick"))
    except UnreadablePickError as exc:
        raise SwitchFailedError(
            "That choice could not be applied. Make it again.",
            code=switch_module.SCOPE_CHOICE_NOT_APPLIED,
            retryable=True,
        ) from exc


def planner_ask_pause(asked: Mapping[str, Any]) -> Pause:
    """The pause on the planner's ask. Its `ASKED_CALL_ID` is how the planner's tools read the
    user's answer as the answer to that call.
    """
    return Pause(
        kind=PLANNER_ASK_PAUSE,
        payload={**asked["args"], ASKED_CALL_ID: asked["call_id"]},
        message=str(asked["args"]["message"]),
    )


def _digest(ctx: NodeCtx[GraphEvent], name: str) -> dict[str, Any] | None:
    raw = ctx.inputs.get(name)
    return json.loads(raw) if raw else None


def _pick_snapshot(ctx: NodeCtx[GraphEvent], *, resuming: bool) -> dict[str, Any]:
    """The state a pick's replan puts back when it does not land. The resume of a planner-side ask
    reads the copy the pause recorded, since the asking run has written drafting state and
    readings since.
    """
    held = PICK_REPLAN_SLOT.read(ctx.state)
    if resuming and isinstance(held, dict):
        return held
    return switch_outcome.restorable_state(ctx)


def _end_pick_entry(ctx: NodeCtx[GraphEvent], *, before: dict[str, Any] | None = None) -> None:
    """End a pick's planner entry other than by a planner-side ask: put back `before` for a replan
    that did not land, and clear the pick so no later entry or revision has it.
    """
    if before is not None:
        switch_outcome.restore(ctx, before)
    save_decision_pick(cast(SessionState, ctx.state), None)
    PICK_REPLAN_SLOT.write(ctx.state, None)


def _pick_refused(refused: dict[str, Any], pick: DecisionPick) -> SwitchFailedError:
    """Retryable under the codes a scope switch's revision is: a later pick of the same option
    escapes only a refusal for time or an unreachable service.
    """
    code = str(refused.get("code") or StopCode.PLAN_NOT_READY)
    return SwitchFailedError(
        str(refused.get("reason") or refused.get("text") or "")
        or f"The plan could not be redrafted to use {pick.chosen}.",
        code=code,
        retryable=code in switch_module.RETRYABLE_REVISION_CODES,
    )


async def _plan_start(ctx: NodeCtx[GraphEvent], node_input: dict[str, Any]) -> Next:
    """Hand the agent's brief to the planner. What this call does not list is cleared, so no plan is
    held to an earlier call's parties or years, and no earlier call's kept asks or amendments are
    listed.

    The parts left out that an earlier call stated stand where this call states none. An ask the
    user agreed to go on without stays one until a call lists it again.
    """
    stated = node_input.get("left_out")
    left = [
        each
        for each in ORCHESTRATOR_LEFT_ASKS_SLOT.read(ctx.state)
        if stated is None or not each.get("stated")
    ]
    agreed = {each["ask"] for each in left}
    unplanned = {"could_be_planned": False, "breakdown": None, "across_years": False}
    left += [
        {**part, **unplanned, "stated": True} for part in stated or () if part["ask"] not in agreed
    ]
    ORCHESTRATOR_LEFT_ASKS_SLOT.write(
        ctx.state, [each for each in left if each["ask"] not in node_input["asks"]]
    )
    ORCHESTRATOR_BRIEF_SLOT.write(ctx.state, node_input["brief"])
    ASKS_SLOT.write(ctx.state, node_input["asks"])
    ASK_BREAKDOWNS_SLOT.write(ctx.state, node_input.get("ask_breakdowns") or None)
    ASKS_ACROSS_YEARS_SLOT.write(ctx.state, node_input.get("asks_across_years") or None)
    ORCHESTRATOR_KEPT_ASKS_SLOT.write(ctx.state, None)
    ORCHESTRATOR_REPLANNED_STOP_SLOT.write(ctx.state, None)
    ORCHESTRATOR_AMENDMENTS_SLOT.write(ctx.state, None)
    return Next("next", {})


plan_start: Node[GraphEvent] = Node(run=_plan_start)
