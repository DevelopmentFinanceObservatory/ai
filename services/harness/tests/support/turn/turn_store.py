"""The conversation, principal and segment constants and conversation seeding of the turn-store tests."""

from __future__ import annotations

from datetime import UTC, datetime

from harness.pipeline.execution.ledger import PlanApproval, SourcePolicy, new_run
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

PRINCIPAL = "user-1"


CONVERSATION = "conv-1"


SEGMENT = "segment-a"


async def create_conversation(engine: AsyncEngine, *, segment_id: str | None = SEGMENT) -> int:
    """Insert the conversation row, its lease held by `segment_id`."""
    async with engine.begin() as conn:
        return (
            await conn.execute(
                text(
                    "INSERT INTO conversations (principal, conversation_id, lease_segment_id, "
                    "lease_owner, lease_expires_at) VALUES (:principal, :conversation_id, "
                    ":segment_id, 'owner', CASE WHEN CAST(:segment_id AS text) IS NULL "
                    "THEN NULL ELSE extract(epoch FROM now()) + 60 END) RETURNING id"
                ),
                {"principal": PRINCIPAL, "conversation_id": CONVERSATION, "segment_id": segment_id},
            )
        ).scalar_one()


# A run record as admitted.
ADMITTED_RUN = new_run(
    idempotency_key="key",
    submission_digest="d" * 64,
    authorisation=PlanApproval(
        source_policy=SourcePolicy(sources=("spec_" + "a" * 32,)),
        expires_at=datetime(2030, 1, 1, tzinfo=UTC),
        plan_version=1,
        approved_revision="r" * 64,
        approver=PRINCIPAL,
        at=datetime(2026, 1, 1, tzinfo=UTC),
    ),
    now=datetime(2026, 1, 1, tzinfo=UTC),
).model_dump(mode="json")
