"""The typed record of a user's answer to a plan revision.

`ApprovalRecord` is written at the HTTP boundary in the `/interrupt` route
of `harness.studio.routes`, for every decision a user makes (approve, amend
or reject). It records the act, not its consequence: whether the graph
goes on to execute the named revision is decided by the `approve` node one step
later against the same revision.

The record persists with the rest of the conversation: `StudioStore` writes
every `ApprovalRecord` a conversation accumulates to its
`conversation_approvals` table, so it survives a restart and reaches
whichever instance next loads the conversation.

`approver` identifies a bearer token, not a person. It is the return value
of `harness.studio.auth.principal_for`, `"u_" + sha256(token)[:16]`. Two
requests bearing the same token produce the same `approver`. When
`STUDIO_API_TOKEN` is unconfigured any non-empty token is accepted, so
`approver` then identifies whichever token the caller chose to send.
`auth_enforced` records which case applied: it is
`settings.studio_api_token is not None` at the moment the record is written, so a
record made while the token gate was open is never mistaken for one made while it
was closed.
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
