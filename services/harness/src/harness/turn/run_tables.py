"""The run tables, written on a caller's connection and in its transaction.

Each run is one `runs` row, each idempotency key one `run_keys` row naming its
run, and the plan that compiled a run's work one `run_plans` row per revision.
`admit_on` admits a run, `store_plan_on` stores a plan once, and `end_unfinished`
records failed the runs of a conversation whose computation is unfinished, in
the transaction that closes its turn (`harness.turn.store`). A stored run this
release cannot read is recorded failed where it is found. The ledger over these
tables is `harness.turn.ledger.StudioRunLedger`.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from common.mcp.refusal import render_validation_errors_without_input
from pydantic import JsonValue, ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from harness.db.jsonb import to_json_param
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.execution.classify import ExecutorCode
from harness.pipeline.execution.ledger import (
    UNFINISHED_STATUSES,
    Admission,
    Fail,
    RunRecord,
    RunStatus,
    admit_against,
    advance,
    stored_run,
)

logger = logging.getLogger(__name__)


def unreadable(raw: Any, reason: str) -> dict[str, Any]:
    """Stored run record `raw`, which this release cannot read, recorded failed."""
    return {
        **raw,
        "status": RunStatus.FAILED.value,
        "failure": {"code": HarnessCode.RUN_RECORD_UNREADABLE.value, "reason": reason},
    }


def status_of(raw: Any) -> str | None:
    """The status a stored run record names, read without validating the rest."""
    status = raw.get("status") if isinstance(raw, dict) else None
    return status if isinstance(status, str) else None


async def put_record(conn: AsyncConnection, pk: int, run_id: str, record: Any) -> None:
    await conn.execute(
        text(
            "UPDATE runs SET record = CAST(:record AS jsonb) "
            "WHERE conversation = :pk AND run_id = :run_id"
        ),
        {"pk": pk, "run_id": run_id, "record": to_json_param(record)},
    )


async def end_unfinished(conn: AsyncConnection, conversation: int, *, now: datetime) -> None:
    """Record failed `cancelled`, on `conn` and in its transaction, every run
    of the conversation row `conversation` whose computation is unfinished
    (`admitted` or `running`), each run row locked. A run whose computation
    finished and whose publication is pending is left for the next turn. A
    stored run this release cannot read is recorded failed as unreadable.
    Raises what the database raises, which leaves the caller's transaction
    to roll back."""
    rows = (
        await conn.execute(
            text(
                "SELECT run_id, record FROM runs WHERE conversation = :pk "
                "AND record ->> 'status' = ANY(:statuses) ORDER BY run_id FOR UPDATE"
            ),
            {
                "pk": conversation,
                "statuses": sorted(status.value for status in UNFINISHED_STATUSES),
            },
        )
    ).all()
    for run_id, raw in rows:
        try:
            run = stored_run(raw)
        except ValidationError as exc:
            fields = render_validation_errors_without_input(exc, RunRecord)
            logger.error("run ledger: stored run %s is unreadable: %s", run_id, fields)
            reason = f"the stored run is unreadable: {fields}"
            await put_record(conn, conversation, run_id, unreadable(raw, reason))
            continue
        ended = advance(
            run, Fail(ExecutorCode.CANCELLED, "the turn running it was stopped"), now=now
        )
        await put_record(conn, conversation, run_id, ended.model_dump(mode="json"))


async def admit_on(
    conn: AsyncConnection,
    pk: int,
    candidate: RunRecord,
    *,
    submission: JsonValue,
    now: datetime,
) -> Admission:
    """Admit `candidate` to the conversation row `pk`, on `conn` and in its
    transaction, with `submission` stored beside a new run and `now` the
    time its authorisation is checked against: the run its key already
    names, or `candidate` (`admit_against`). `StudioRunLedger.admit` runs it
    fenced on the live segment, and `StudioRunLedger.admit_with_approval` in
    the save that records a plan's approval.

    Raises what `admit_against` raises, and what the database raises; either
    leaves the caller's transaction to roll back."""
    # Insert the key first. A concurrent admission of the same key
    # waits here for the first to commit, then finds its row taken.
    fresh = (
        await conn.execute(
            text(
                "INSERT INTO run_keys (conversation, idempotency_key, run_id) "
                "VALUES (:pk, :key, :run_id) ON CONFLICT DO NOTHING RETURNING run_id"
            ),
            {"pk": pk, "key": candidate.idempotency_key, "run_id": candidate.run_id},
        )
    ).first()
    existing = None
    if fresh is None:
        # The key row alone is locked, then its run read: a lock
        # taken through a join re-checks the join against the run
        # row it first read, so an admission that waited while
        # another moved the key to a new run would find no row.
        held_id = (
            await conn.execute(
                text(
                    "SELECT run_id FROM run_keys "
                    "WHERE conversation = :pk AND idempotency_key = :key FOR UPDATE"
                ),
                {"pk": pk, "key": candidate.idempotency_key},
            )
        ).scalar_one()
        raw = (
            await conn.execute(
                text(
                    "SELECT record FROM runs "
                    "WHERE conversation = :pk AND run_id = :run_id FOR UPDATE"
                ),
                {"pk": pk, "run_id": held_id},
            )
        ).scalar_one()
        # A failed run binds nothing (`admit_against`), readable or not,
        # and one this release cannot read is recorded failed here.
        if isinstance(raw, dict) and status_of(raw) != RunStatus.FAILED:
            try:
                existing = stored_run(raw)
            except ValidationError as exc:
                fields = render_validation_errors_without_input(exc, RunRecord)
                logger.error("run ledger: stored run %s is unreadable: %s", held_id, fields)
                reason = f"the stored run is unreadable: {fields}"
                await put_record(conn, pk, held_id, unreadable(raw, reason))
    admission = admit_against(existing, candidate, now=now)
    if admission.resumed:
        return admission
    await conn.execute(
        text(
            "INSERT INTO runs (conversation, run_id, record, submission) "
            "VALUES (:pk, :run_id, CAST(:record AS jsonb), CAST(:submission AS jsonb))"
        ),
        {
            "pk": pk,
            "run_id": candidate.run_id,
            "record": to_json_param(candidate.model_dump(mode="json")),
            "submission": to_json_param(submission),
        },
    )
    if fresh is None:
        await conn.execute(
            text(
                "UPDATE run_keys SET run_id = :run_id "
                "WHERE conversation = :pk AND idempotency_key = :key"
            ),
            {"pk": pk, "key": candidate.idempotency_key, "run_id": candidate.run_id},
        )
    return admission


async def store_plan_on(conn: AsyncConnection, pk: int, revision: str, plan: JsonValue) -> None:
    """Store `plan` under `revision` for the conversation row `pk`, on `conn`
    and in its transaction, once: a revision already stored keeps its plan."""
    await conn.execute(
        text(
            "INSERT INTO run_plans (conversation, revision, plan) "
            "VALUES (:pk, :revision, CAST(:plan AS jsonb)) ON CONFLICT DO NOTHING"
        ),
        {"pk": pk, "revision": revision, "plan": to_json_param(plan)},
    )
