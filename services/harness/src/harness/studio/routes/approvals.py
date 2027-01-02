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


def taken_approval(
    conversation: ConversationState, cursor: Cursor, card: PlanProposed | None
) -> PlanApproved | None:
    """The `plan.approved` frame of `card` when an earlier segment already took its approval, since
    no `approve` node of a segment carrying the turn on then states it. `None` when the approval
    is not yet taken.
    """
    if card is None:
        return None
    raw = cursor.state.get("plan")
    plan = stored_plan(raw if isinstance(raw, str) else None, state_key="plan")
    if plan is None or plan.approved_at is None or plan_revision(plan) != card.revision:
        return None
    recorded = next(
        (kept for kept in conversation.turn.approved if kept.get("revision") == card.revision),
        None,
    )
    if recorded is not None:
        return PlanApproved.model_validate(recorded)
    return plan_approved(card, seq=0, baseline=conversation.turn.choice_baseline)


def turn_approvals(
    conversation: ConversationState, taken: PlanApproved | None
) -> list[PlanApproved]:
    """Every `plan.approved` the turn recorded, and `taken`: what a `/resume` stream sends first,
    for a page that never read them.
    """
    approvals = [PlanApproved.model_validate(kept) for kept in conversation.turn.approved]
    if taken is not None and all(kept.revision != taken.revision for kept in approvals):
        approvals.append(taken)
    return approvals


def approval_admission(
    studio: StudioRunner,
    state: Mapping[str, Any],
    pending: PendingInterrupt,
    *,
    at: datetime,
    principal: str,
    conversation_id: str,
) -> Callable[[AsyncConnection, int], Awaitable[None]] | None:
    """The write that admits the run of the approved plan, for `StudioStore.save` to make in the
    transaction that records the approval (`alongside`).

    The plan must be the one `approve.decide` reads from the same cursor, and the run the candidate
    `execute_approved_plan` builds, so that `execute` finds the run its key names. A turn that ends
    before `execute` leaves the run for the next turn's `seed`. An unfinished run is named on
    `pending`, so every retry resuming it names it too.

    `None` when there is nothing to admit, such as a plan keyed on another revision or no Studio
    ledger. It raises nothing: `decide` or `execute` raises in the turn.
    """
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
