"""The typed record of a user's answer to a plan revision: the act, whatever the graph then does
with it.

`approver` is the principal the conversation is stored under
(`harness.studio.auth.conversation_principal`), which names no person. With `STUDIO_API_TOKEN`
unset any non-empty token is accepted, so `auth_enforced` records whether the gate was closed when
the record was written.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from harness.plan.terms.records import StrictModel


class ApprovalDecision(StrEnum):
    APPROVED = "approved"
    AMENDED = "amended"
    REJECTED = "rejected"


class ApprovalRecord(StrictModel):
    """One answer a user gave to one plan revision.

    A record naming a revision the graph then refuses as superseded (a
    stale plan card answered after a newer one replaced it) is a correct
    record of what the user answered.
    """

    revision: str
    approver: str
    decision: ApprovalDecision
    at: datetime
    conversation_id: str
    interrupt_id: str
    plan_version: int | None = None
    auth_enforced: bool
