"""The plan approval a pause carries: taken from the stored plan, and admitted for the turn to run."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncConnection

from harness.pipeline.execution.entry import UnrunnablePlan, approved_work, run_candidate
from harness.pipeline.execution.ledger import UNFINISHED_STATUSES, submission_content
from harness.pipeline.surface.context import ledger_conversation_id
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import plan_revision, stored_plan
from harness.studio.runner import StudioRunner
from harness.studio.translate.details import plan_approved
from harness.turn.conversation.pending import PendingInterrupt
from harness.turn.conversation.state import ConversationState
from harness.turn.ledger import ApprovedRun
from harness.turn.store import Cursor
from harness.wire.frames import PlanApproved, PlanProposed


def _taken_approval(
    conversation: ConversationState, cursor: Cursor, card: PlanProposed | None
) -> PlanApproved | None:
    """The `plan.approved` frame of `card`, the plan card an answer
    approved, when the turn at `cursor` already took that approval: an
    earlier segment's `approve` node approved the plan of the card's
    revision, so no `approve` node of a segment carrying the turn on states
    it. The frame the turn recorded for that revision
    (`ConversationState.turn_approved`) when it holds one, else one built
    from the card. `None` when the approval is not yet taken."""
    if card is None:
        return None
    raw = cursor.state.get("plan")
    plan = stored_plan(raw if isinstance(raw, str) else None, state_key="plan")
    if plan is None or plan.approved_at is None or plan_revision(plan) != card.revision:
        return None
    recorded = next(
        (kept for kept in conversation.turn_approved if kept.get("revision") == card.revision),
        None,
    )
    if recorded is not None:
        return PlanApproved.model_validate(recorded)
    return plan_approved(card, seq=0, baseline=conversation.turn_choice_baseline)


def _turn_approvals(
    conversation: ConversationState, taken: PlanApproved | None
) -> list[PlanApproved]:
    """Every `plan.approved` the turn recorded, then `taken` when the turn
    holds none of its revision: what a `/resume` stream sends first, for a
    page that never read them."""
    approvals = [PlanApproved.model_validate(kept) for kept in conversation.turn_approved]
    if taken is not None and all(kept.revision != taken.revision for kept in approvals):
        approvals.append(taken)
    return approvals


def _approval_admission(
    studio: StudioRunner,
    state: Mapping[str, Any],
    pending: PendingInterrupt,
    *,
    at: datetime,
    principal: str,
    conversation_id: str,
) -> Callable[[AsyncConnection, int], Awaitable[None]] | None:
    """The write that admits the run of the plan the turn's `state` holds,
    approved at `at` through plan interrupt `pending`, for `StudioStore.save`
    to make in the transaction that records the approval (`alongside`).

    The plan is the one `approve.decide` reads from the same cursor, approved
    when it awaits approval as the revision `pending` is keyed on, as
    `decide` approves it; its run is the candidate `execute_approved_plan`
    builds (`approved_work`, `run_candidate`), which `studio.run_ledger`
    stores with its plan and admits by `execute`'s rule
    (`StudioRunLedger.admit_with_approval`). So `execute` finds the run its
    key names and carries it on, and a turn that ends before `execute`
    leaves the run for the next turn's `seed`. When the admission leaves
    that run unfinished, the write names it on `pending` (`admitted_run`),
    which the same save stores, so the answer to `approve` names it on this
    attempt and on every retry resuming it.

    None when there is nothing to admit: no Studio ledger, no plan the state
    holds that this release reads, a plan keyed on another revision
    (`decide` amends), a plan that no longer awaits approval (`decide`
    raises in the turn), or one `approved_work` finds nothing to run for
    (`execute` raises in the turn). It raises nothing."""
    ledger = studio.run_ledger
    if ledger is None:
        return None
    raw = state.get("plan")
    plan = stored_plan(raw if isinstance(raw, str) else None, state_key="plan")
    if (
        plan is None
        or plan.status is not PlanStatus.PENDING_APPROVAL
        or plan_revision(plan) != pending.plan_revision
    ):
        return None
    approved = plan.approve(at=at)
    work = approved_work(
        approved,
        approver=principal,
        conversation_id=ledger_conversation_id(principal, conversation_id),
    )
    if isinstance(work, UnrunnablePlan):
        return None

    def build(now: datetime) -> ApprovedRun:
        return ApprovedRun(
            candidate=run_candidate(
                work.submission,
                authorisation=work.authorisation,
                idempotency_key=work.idempotency_key,
                now=now,
            ),
            submission=submission_content(work.submission),
            revision=plan_revision(approved),
            plan=approved.model_dump_json(),
        )

    async def admit(conn: AsyncConnection, pk: int) -> None:
        admitted = await ledger.admit_with_approval(conn, pk, build)
        if admitted is not None and admitted.run.status in UNFINISHED_STATUSES:
            pending.admitted_run = admitted.run.run_id

    return admit
