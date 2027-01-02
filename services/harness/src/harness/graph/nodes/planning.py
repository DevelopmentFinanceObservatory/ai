"""The `plan_start` and `planner` nodes: the agent's brief handed to the
planner, and the plan it drafts.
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
    """The `planner` node, drafting with `planner`. `run` opens an entry;
    `resume` takes the user's answer to the ask the entry's planner ended
    on and runs the planner again with it."""

    async def run(ctx: NodeCtx[GraphEvent], node_input: Any) -> Next | Pause:
        return await _draft(ctx, node_input, planner=planner, answer=None)

    async def resume(
        ctx: NodeCtx[GraphEvent], node_input: Any, answer: dict[str, Any]
    ) -> Next | Pause:
        return await _draft(ctx, node_input, planner=planner, answer=answer)

    # A pick's replan the user stops offers the unchanged plan, whose pause
    # records the Stop.
    return Node(run=run, resume=resume, stop_edges=frozenset({"pending_refusal"}))


async def _draft(
    ctx: NodeCtx[GraphEvent],
    node_input: Any,
    *,
    planner: PlannerModel,
    answer: dict[str, Any] | None,
) -> Next | Pause:
    """One planner entry, or its resume by the user's `answer`.

    A `PlannerModel` drafts a compiled `harness.plan.model.plan.Plan` from
    the conversation's search readings and this node only validates it
    (`PlannerModel`'s contract): versioning, `previous_version` lineage and the
    DRAFT/PENDING_APPROVAL transitions are enforced by
    `harness.plan.model.plan.Plan` itself, inside the planner.

    Four edges leave the node. `"ok"` goes to the `approve` node with a
    drafted plan. `"new_question"` ends the turn when the planner read the
    user's amendment as a different question (a `plan` call with
    `new_question`, which `PlannerAdapter` answers as `QUESTION_FIXED` naming
    the message in `new_question_in`): the stored words of the user's
    message it names go under `NEW_QUESTION_KEY` for the client to
    send as the next turn (`_refused_entry`), and the plan card is set aside
    unanswered. `"pending_refusal"` also goes to
    `approve`, for a planner that refuses to draft a plan at all
    (`PlannerAdapter`'s own `MAX_PLAN_ROUNDS` cap, or `QUESTION_FIXED` with
    no amendment's words to hand on) while `ctx.state["plan"]` still holds a
    plan `PENDING_APPROVAL`. The refusal arrives as
    `{"refused": {"text": ...}}`, not a raised `PlannerAdapterError`, which
    would fail the turn and abandon the plan the user still needs to act on. `"refused"` goes to
    `plan_done` for the same two refusals when no such plan is on record. `ctx.state["plan"]` is
    never written on either refusal edge, so it is unchanged either way. The edges differ in
    whether that unchanged record is worth offering again. `"refused"`
    covers a refusal on a first draft (nothing was ever submitted this turn)
    and on a replan (the record on file is already `APPROVED`, so a fresh
    approval cannot act on it). A planner that raises fails the
    turn. A planner that answers `"asked"`, for a planner run that ended on a
    question for the user (`harness.agents.planner.tools.ask_user`), pauses the
    entry on that question (`planner_ask_pause`); the resume runs the planner
    again with the answer. On the `"refused"` edge `plan_done` lists the asks
    an earlier run of the plan call computed (`ORCHESTRATOR_KEPT_ASKS_KEY`).

    An amendment or a replan of a plan stored in a shape this release does
    not read (`readable_plan`) is drafted as a first draft, the amendment the
    user typed on its card kept, and the `"ok"` edge's plan carries
    `UNREADABLE_PLAN_NOTE` as `refusal_note`, which Studio shows before the
    plan card, and `"restarted": True`, since its version counts from 1
    again. The planner is told to `restart`, so it clears its own record of
    the plan before drafting. A plan `approve` cleared for resting on a whole
    an earlier release compiled (`"stale_whole"`) is drafted the same way,
    under `STALE_WHOLE_NOTE`. The `"refused"` edge's text opens with
    `UNREADABLE_PLAN_UNPLANNED_NOTE`, or `STALE_WHOLE_UNPLANNED_NOTE` for a
    stale whole.

    The first draft after `plan_done` gave the plan call back carries the
    note it left (`ORCHESTRATOR_RETRY_NOTE_KEY`) as `refusal_note`, naming the
    step the approved plan stopped at, after `UNREADABLE_PLAN_NOTE` where both
    apply. A `note` the planner gives with its plan goes before it.

    A first draft's plan also carries `"new_plan": True`, which starts a new
    plan card lineage in the turn. A re-offer of the plan on record does not
    carry it.

    An `"amend"` entry carrying `pick` (`approve` routes a switch of a
    planner decision's row so) replans with the user's pick held: the
    planner is passed it, and admission refuses a plan that does not state
    it. The run can be stopped as a switch is, so it runs under the switch
    node's `unless_stopped`. A stop or a refusal ends on
    `"pending_refusal"` with the unchanged plan and the `switch_failed` the
    switch node offers (`switch_failed_offer`). It puts back the state from
    before the pick (`_pick_snapshot`), as it does when the run raises.
    Every end of the entry but a planner-side ask clears the pick, so no
    later entry or revision of the plan holds it. An ask keeps the replan's
    state for its resume and records the snapshot under `PICK_REPLAN_KEY`,
    which the resume restores from, and the resumed replan runs under
    `unless_stopped` again. The entry's `PlannerStarted` says it is a
    pick's.

    The planner runs in this node's task, so a Stop that cancels the node
    cancels the run, and the turn's budget
    (`harness.turn.budget.current_turn_budget`) and the
    `harness.plan.state.plan_slots.current_discovery_time_left` the run sets
    stay within it. A pick's replan runs as a task of its own under
    `unless_stopped`, which
    copies the context it starts in.
    """
    raw = ctx.state.get("plan")
    # The key itself, since an unset brief reads "" here and a stored one as it
    # is, which `ORCHESTRATOR_BRIEF_SLOT`'s read (None when unset) cannot tell apart.
    question = ctx.state.get(ORCHESTRATOR_BRIEF_KEY, "")
    payload = node_input if isinstance(node_input, dict) else {}
    refusal = payload.get("refusal")
    amendment_answer = payload.get("answer")
    amendment = amendment_answer.get("amendment") if isinstance(amendment_answer, dict) else None
    # A first-draft entry passes no `prior_plan`, even when
    # `ctx.state["plan"]` already holds one. It is `plan_start`'s, the only
    # entry of the three that carries neither a `"plan"` key (`approve`'s
    # "amend" edge, whether the answer carries amendment text or merely
    # names a stale revision) nor a `"refusal"` key (`execute`'s "replan"
    # edge). The test is which keys the payload carries, because a
    # stale-revision "amend" carries no amendment text either, and reading
    # that shape as a first draft would wipe out a plan still
    # `PENDING_APPROVAL` right before the `approve` node offers it again.
    # A later `plan` call in the same turn finds the earlier call's plan on
    # record. Withholding it here lets
    # `harness.agents.host.adapter.PlannerAdapter.__call__` see a genuine first
    # draft and clear its own `planner:plan` drafting state. Otherwise it
    # would read a continuing call on a plan already drafted this turn,
    # which admission holds to amending that stale plan, the turn's question
    # being fixed.
    existing = readable_plan(ctx, raw)
    is_first_draft = "plan" not in payload and "refusal" not in payload
    # The plan this entry amends or replans could not be read: found so
    # by `approve` or `execute`, which cleared it, or here, on the resume
    # of a question asked while amending it. Nothing is left to amend or
    # to replan from, so the question is drafted from the start, with the
    # amendment the user typed on its card, and the card says why. A first
    # draft never read the plan on record, and says nothing of one it
    # cannot read.
    unreadable = bool(payload.get("unreadable_plan")) or bool(
        not is_first_draft and raw and existing is None
    )
    # `approve` cleared a plan resting on a whole an earlier release compiled
    # (`harness.plan.state.held_plan.rests_on_stale_whole`).
    stale_whole = bool(payload.get("stale_whole"))
    if unreadable:
        refusal = None
        is_first_draft = True
    resuming = answer is not None
    try:
        pick = _pick(payload) if existing is not None else None
    except SwitchFailedError as exc:
        # No replan runs for a pick this release cannot read: the state
        # goes back as it stood before the pick, and the card offers
        # the plan unchanged.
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

    # The state before the pick, which a pick's replan that is stopped,
    # refused or raises puts back.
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
        # The planner's run ended on an ask it put to the user, so the
        # entry pauses on it, after every call the run made has answered.
        # The resume calls the planner again with the answer. A pick's
        # replan keeps its state for the resume, and records what to put
        # back should the resumed replan not land.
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
        # `plan_done` gave the plan call back after an approved plan stopped.
        # The card says which step stopped and why it needs approving again.
        notes.append(str(retry))
        ORCHESTRATOR_RETRY_NOTE_SLOT.write(ctx.state, None)
    if pick is None:
        # The user reads what the plan could not put in the prices they asked for before
        # approving it. The row of a share on the card says its prices, and the answer why.
        notes += prices_not_as_asked(cast(SessionState, ctx.state), planner_plan)
    return Next(
        "ok",
        plan_card(
            planner_plan,
            summary=drafted["summary"],
            refusal_note=" ".join(notes),
            # The draft's version counts from 1 again, on a line of its
            # own: no earlier card of the turn is a version of this plan.
            restarted=unreadable,
            # A first draft starts a new plan card lineage, as a second
            # `plan` call in a turn does. A re-offer of the plan on
            # record (`"pending_refusal"`) keeps the lineage it has.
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
    """Where an entry the planner refused goes (`_draft`): `new_question`
    for an amendment read as a different question, `pending_refusal` to
    offer the plan still awaiting approval again, else `refused`. The new
    question is the stored text of the user's message the planner's
    hand-back names (`new_question_in`): `answer`, the text the user typed
    in `answer` to a question the planner asked about the amendment, or else
    the amendment itself."""
    if refused.get("code") == ProblemCode.QUESTION_FIXED and amendment:
        # The user asked a different question on the plan card. The turn
        # ends here, and the client sends the user's own message as the
        # next turn.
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
        # The plan the user was already looking at is untouched (this
        # refusal never writes `ctx.state["plan"]`) and still
        # `PENDING_APPROVAL`, so it can be offered again as it stands.
        # Go back to the `approve` node with that same plan, carrying
        # the refusal's own sentence so the user reads why their change
        # did not land before seeing the unchanged plan again.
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
    """The text the user typed in `answer`, the resume value of the question
    the planner asked (`resume_answers`), whose one question is `q1`, or
    `None` when the answer typed none: no answer, a skip, or a pick of an
    option."""
    reply = (resume_answers(answer) or {}).get("q1")
    if not isinstance(reply, Mapping) or reply.get("kind") != "text":
        return None
    text = reply.get("text")
    return text if isinstance(text, str) and text.strip() else None


def _pick(payload: dict[str, Any]) -> DecisionPick | None:
    """The planner decision's option the user picked on the plan card, which
    `approve`'s `"amend"` route carries under `pick`, or `None`.

    Raises:
        SwitchFailedError: If the payload carries a pick this release cannot
            read, as one an earlier release wrote before a deploy. The user
            picks it again.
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
    """The pause on the planner's accepted ask, `asked` as a `PlannerModel`
    answers it. Its payload is the call's arguments, which Studio renders the
    question from (`harness.studio.translate.questions.planner_question`), and the
    call's id under `ASKED_CALL_ID`, by which the planner's tools read the
    user's answer to the pause as the answer to that call
    (`harness.agents.planner.session.session_steps`)."""
    return Pause(
        kind=PLANNER_ASK_PAUSE,
        payload={**asked["args"], ASKED_CALL_ID: asked["call_id"]},
        message=str(asked["args"]["message"]),
    )


def _digest(ctx: NodeCtx[GraphEvent], name: str) -> dict[str, Any] | None:
    """The turn's digest input `name`, decoded, or `None` when the turn
    opened with none. The turn holds it as the JSON text it was written as."""
    raw = ctx.inputs.get(name)
    return json.loads(raw) if raw else None


def _pick_snapshot(ctx: NodeCtx[GraphEvent], *, resuming: bool) -> dict[str, Any]:
    """The state a pick's replan puts back when it does not land.

    A fresh entry takes it as the state stands. The resume of a planner-side
    ask reads back the copy the pause recorded under `PICK_REPLAN_KEY`,
    since the asking run has written drafting state and readings since.
    """
    held = PICK_REPLAN_SLOT.read(ctx.state)
    if resuming and isinstance(held, dict):
        return held
    return switch_outcome.restorable_state(ctx)


def _end_pick_entry(ctx: NodeCtx[GraphEvent], *, before: dict[str, Any] | None = None) -> None:
    """End a pick's planner entry other than by a planner-side ask: put the
    state back as `before` holds it, for a replan that did not land, clear
    the pick so no later entry or revision of the plan holds it, and clear
    the snapshot a pause recorded."""
    if before is not None:
        switch_outcome.restore(ctx, before)
    save_decision_pick(cast(SessionState, ctx.state), None)
    PICK_REPLAN_SLOT.write(ctx.state, None)


def _pick_refused(refused: dict[str, Any], pick: DecisionPick) -> SwitchFailedError:
    """The `SwitchFailedError` for a pick's replan that the planner adapter
    refused: it takes the refusal's code, or the adapter's `PLAN_NOT_READY` for
    one stating none, and its sentence for the user (`reason`). It is
    retryable under the codes a scope switch's revision is
    (`harness.graph.nodes.switch.RETRYABLE_REVISION_CODES`): a later pick of the
    same option escapes only a refusal for time or an unreachable service."""
    code = str(refused.get("code") or StopCode.PLAN_NOT_READY)
    return SwitchFailedError(
        str(refused.get("reason") or refused.get("text") or "")
        or f"The plan could not be redrafted to use {pick.chosen}.",
        code=code,
        retryable=code in switch_module.RETRYABLE_REVISION_CODES,
    )


async def _plan_start(ctx: NodeCtx[GraphEvent], node_input: dict[str, Any]) -> Next:
    """Hand the agent's brief to the planner under the orchestrator's own
    key. This call's asks go under `ASKS_STATE_KEY`, the parties they
    break down by under `ASK_BREAKDOWNS_STATE_KEY`, and the numbers of the
    asks across years under `ASKS_ACROSS_YEARS_STATE_KEY`. The last two are
    cleared when the call lists none, so no plan is held to an earlier
    call's, and no earlier call's kept asks or amendments are listed. The parts
    of the question the call says it leaves out take the place of those an
    earlier call stated, which stand where the call states none
    (`PendingPlan.left_out`). An ask the user agreed to go on without stays one
    until a call lists it again. The planner's first-draft entry is an empty
    payload."""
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
