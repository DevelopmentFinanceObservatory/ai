"""The `approve` node: the plan card, and the user's answer to it. It is the only gate before the
executor, and `execute` runs only the plan approved here.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import datetime
from typing import Any, cast

from common.telemetry.tracing import record_span

from harness.agents.host.decision_pick import decision_pick
from harness.agents.host.events import GraphEvent
from harness.agents.host.switch_outcome import offered_slots
from harness.agents.planner.submit.pins import statement
from harness.pipeline.early_mint import EarlyMints
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan, plan_revision, stored_plan
from harness.plan.state.held_plan import rests_on_stale_whole
from harness.plan.state.plan_slots import ALIGNMENTS_SLOT, windowed_origins
from harness.plan.state.slot import SessionState
from harness.turn.node import Next, Node, NodeCtx, Pause
from harness.turn.slots.keys import APPROVE_PAUSE, APPROVED_RUN_SLOT
from harness.turn.slots.searches import readable_plan
from harness.turn.slots.units import save_card_unit_offers, unit_row_offers
from harness.wire.units import UnitOffer

logger = logging.getLogger(__name__)

APPROVE_MESSAGE = "Approve this plan to run it? Its data may already be loading."


def approve_node(*, early_mints: EarlyMints | None) -> Node[GraphEvent]:
    async def run(ctx: NodeCtx[GraphEvent], node_input: dict[str, Any]) -> Pause:
        return offer(ctx, node_input, early_mints=early_mints)

    async def resume(
        ctx: NodeCtx[GraphEvent], node_input: dict[str, Any], answer: dict[str, Any]
    ) -> Next:
        del node_input
        return decide(ctx, answer, early_mints=early_mints)

    return Node(run=run, resume=resume)


def offer(
    ctx: NodeCtx[GraphEvent], node_input: dict[str, Any], *, early_mints: EarlyMints | None
) -> Pause:
    """Pause on the plan card `node_input`. The payload is the plan card alone, which every release
    reads back as a plan.

    Early mints start only after the pause commits, so a node that dies before the commit and runs
    again offers once. One that dies between the two offers nothing, and the run then asks for its
    frames itself.
    """
    if early_mints is not None:
        offered = stored_plan(ctx.state.get("plan"), state_key="plan")
        if offered is not None and offered.status is PlanStatus.PENDING_APPROVAL:

            async def start_retrievals() -> None:
                early_mints.offer(offered)

            ctx.after_commit(start_retrievals)
    state = cast(SessionState, ctx.state)
    revision = node_input.get("revision")
    try:
        offers = _card_unit_offers(state, node_input)
    except Exception:
        # The unit picker is an extra: a plan it cannot read still pauses for approval, with no unit
        # switch.
        logger.exception("plan card unit offers not built: revision=%s", revision)
        offers = {}
    save_card_unit_offers(state, revision, offers)
    return Pause(kind=APPROVE_PAUSE, payload=node_input, message=APPROVE_MESSAGE)


def _card_unit_offers(state: SessionState, node_input: Mapping[str, Any]) -> dict[str, UnitOffer]:
    """The units each unit row of the card offers, by its slot, read off the plan on record as the
    planner states it.
    """
    on_record = stored_plan(state.get("plan"), state_key="plan")
    if on_record is None:
        return {}
    slots = {decision.get("slot") for decision in node_input.get("decisions") or ()}
    stated = statement(
        on_record, to_origin=windowed_origins(state), alignments=ALIGNMENTS_SLOT.read(state)
    )
    return {slot: offer for slot, offer in unit_row_offers(state, stated).items() if slot in slots}


def decide(
    ctx: NodeCtx[GraphEvent], answer: dict[str, Any], *, early_mints: EarlyMints | None
) -> Next:
    """The user's `answer` to the plan card, as an edge.

    An answer approves only when it names the plan's revision, a content hash that changes with
    every amendment, and says under `at` when the user gave it. The approval's lifetime runs from
    that time, so a retry of the same answer approves as of the same moment. Any other answer
    routes `amend`, except a switch the `switch` node makes in code.

    `run_id` is the run the studio admitted with the approval, kept for `execute`. Approving a plan
    that no longer awaits approval raises `ValueError`. Recording the approval waits for the commit,
    since a crash before it decides the answer again.
    """
    plan = readable_plan(ctx, ctx.state["plan"])
    if plan is not None and rests_on_stale_whole(plan, cast(SessionState, ctx.state)):
        # An earlier release compiled the whole by editing the part's identity, so it is asked of
        # Search again and the question is planned again.
        logger.warning("plan rests on a whole an earlier release compiled; planning again")
        ctx.state["plan"] = None
        return Next("amend", {"unreadable_plan": True, "stale_whole": True, "answer": answer})
    if plan is None:
        # The answer approves nothing, and the question is planned again with the amendment it has.
        return Next("amend", {"unreadable_plan": True, "answer": answer})
    switch = answer.get("switch")
    if isinstance(switch, dict):
        pick = decision_pick(
            plan,
            choice_id=str(switch.get("choice_id")),
            option_id=str(switch.get("option_id")),
            to_origin=windowed_origins(cast(SessionState, ctx.state)),
            alignments=ALIGNMENTS_SLOT.read(cast(SessionState, ctx.state)),
            offered=offered_slots(ctx.state, plan),
        )
        if pick is not None:
            # A planner decision's pick changes what the plan states, so the planner replans with
            # the pick held.
            return Next(
                "amend",
                {
                    "plan": plan.model_dump(mode="json"),
                    "pick": pick.model_dump(mode="json"),
                    "switch": switch,
                },
            )
        # A switch approves nothing. The `switch` node revises the plan in code and offers it here
        # again, unchanged and with `switch_failed` when it cannot find the row.
        return Next("switch", {"switch": switch})
    approved_at = _approval_time(plan, answer)
    if approved_at is None:
        return Next("amend", {"plan": plan.model_dump(mode="json"), "answer": answer})
    approved = plan.approve(at=approved_at)
    ctx.state["plan"] = approved.model_dump_json()
    run_id = answer.get("run_id")
    APPROVED_RUN_SLOT.write(ctx.state, run_id if isinstance(run_id, str) else None)

    async def record_approval() -> None:
        amended = approved.version > 1
        record_span("plan.approved", {"dfo.plan_version": approved.version, "dfo.amended": amended})
        logger.info("plan approved: plan_version=%s amended=%s", approved.version, amended)
        if early_mints is not None:
            early_mints.withdraw()

    ctx.after_commit(record_approval)
    return Next("approved", approved.model_dump(mode="json"))


def _approval_time(plan: Plan, answer: Mapping[str, Any]) -> datetime | None:
    """When `answer` approves `plan`, or `None` when it approves nothing. Whether `plan` can still
    be approved is for `Plan.approve` to say.
    """
    approved_at = _answered_at(answer)
    if answer.get("approved") != plan_revision(plan) or approved_at is None:
        return None
    return approved_at


def _answered_at(answer: Mapping[str, Any]) -> datetime | None:
    """`None` when the answer states no timezone-aware ISO 8601 time under `at`."""
    raw = answer.get("at")
    if not isinstance(raw, str):
        return None
    try:
        at = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return at if at.tzinfo is not None else None
