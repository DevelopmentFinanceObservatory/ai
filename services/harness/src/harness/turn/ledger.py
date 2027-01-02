"""The run ledger in the harness's tables.

Every write is one transaction fenced on the conversation's live segment, so a writer whose segment
another instance took over gets `SegmentLost` and records nothing. Two admissions of one key settle
on the `run_keys` primary key. Nothing retries.

A plan's approval admits its run in the save that records it, so the run exists even if the client
leaves. When that is refused, `execute` admits it. A stored run this release cannot read is recorded
as failed once found unfinished or its key admits work again.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from common.mcp.refusal import render_validation_errors_without_input
from pydantic import JsonValue, ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from harness.db.jsonb import to_json_param
from harness.db.version_1 import scope_names
from harness.pipeline.execution.ledger import (
    TERMINAL_STATUSES,
    Admission,
    LedgerUnavailableError,
    RunChange,
    RunLedgerError,
    RunNotFoundError,
    RunRecord,
    RunStatus,
    Seal,
    advance,
    store_faults,
    stored_run,
)
from harness.pipeline.surface.context import current_conversation_key
from harness.turn.conversation.state import renew_lease_now
from harness.turn.conversation.store.store import StudioStore
from harness.turn.run_tables import (
    admit_on,
    put_record,
    status_of,
    store_plan_on,
    unreadable,
)
from harness.turn.segment import SegmentLost

logger = logging.getLogger(__name__)

_TERMINAL = frozenset(status.value for status in TERMINAL_STATUSES)

_SCOPED_RUNS = (
    "FROM runs r JOIN conversations c ON c.id = r.conversation "
    "WHERE c.principal = :principal AND c.conversation_id = :conversation_id"
)


@dataclass(frozen=True, kw_only=True)
class ApprovedRun:
    candidate: RunRecord
    submission: JsonValue
    revision: str
    plan: JsonValue


def _named_plan(stored: JsonValue) -> JsonValue:
    """A stored plan with its scope axes under their `/v2` names. Text that is no JSON passes as it
    is, for its reader to refuse.
    """
    if not isinstance(stored, str):
        return scope_names(stored)
    try:
        return json.dumps(scope_names(json.loads(stored)))
    except ValueError:
        return stored


class StudioRunLedger:
    def __init__(self, store: StudioStore) -> None:
        self._store = store

    def _now(self) -> datetime:
        return datetime.fromtimestamp(self._store.now(), UTC)

    def _segment(self) -> tuple[str, str, str]:
        key = current_conversation_key.get()
        state = self._store.current(*key) if key is not None else None
        if key is None or state is None or state.segment is None:
            raise SegmentLost("no conversation segment is streaming on this instance")
        return key[0], key[1], state.segment.id

    @asynccontextmanager
    async def _fenced(self) -> AsyncGenerator[tuple[AsyncConnection, int]]:
        """`StudioStore.fenced` on the current segment.

        A `SegmentLost` makes the stream renew its lease at once, which ends the stream.
        `store_faults` reports it as an unavailable ledger, which a tool returns as data, so the
        turn would otherwise run on without the lease.
        """
        key = current_conversation_key.get()
        try:
            async with self._store.fenced(*self._segment()) as held:
                yield held
        except SegmentLost:
            conversation = self._store.current(*key) if key is not None else None
            if conversation is not None:
                renew_lease_now(conversation)
            raise

    async def _column(self, column: str, run_id: str) -> Any:
        key = current_conversation_key.get()
        if key is None:
            return None
        async with self._store.engine.connect() as conn:
            value = (
                await conn.execute(
                    text(f"SELECT r.{column} {_SCOPED_RUNS} AND r.run_id = :run_id"),
                    {"principal": key[0], "conversation_id": key[1], "run_id": run_id},
                )
            ).scalar_one_or_none()
        return value

    async def admit(self, candidate: RunRecord, *, submission: JsonValue) -> Admission:
        async with self._fenced() as (conn, pk):
            return await admit_on(conn, pk, candidate, submission=submission, now=self._now())

    async def admit_with_approval(
        self, conn: AsyncConnection, pk: int, admission: Callable[[datetime], ApprovedRun]
    ) -> Admission | None:
        """Admit the run `admission` builds, and store its plan, in a savepoint of the save that
        records the approval. `None` when that was refused or failed: the savepoint is rolled
        back and logged, and the approval commits without a run. A fault the savepoint cannot
        roll back raises and fails the save.
        """
        now = self._now()
        try:
            async with conn.begin_nested(), store_faults(None):
                built = admission(now)
                await store_plan_on(conn, pk, built.revision, built.plan)
                return await admit_on(
                    conn, pk, built.candidate, submission=built.submission, now=now
                )
        except (RunLedgerError, LedgerUnavailableError):
            logger.warning(
                "run ledger: the approval admits no run; execute admits it", exc_info=True
            )
            return None

    async def get(self, run_id: str) -> RunRecord | None:
        raw = await self._column("record", run_id)
        return stored_run(raw) if raw is not None else None

    async def submission(self, run_id: str) -> JsonValue:
        return scope_names(await self._column("submission", run_id))

    async def retrievals(self, run_id: str) -> JsonValue:
        return await self._column("retrievals", run_id)

    async def store_plan(self, revision: str, plan: JsonValue) -> None:
        async with self._fenced() as (conn, pk):
            await store_plan_on(conn, pk, revision, plan)

    async def plan(self, revision: str) -> JsonValue:
        key = current_conversation_key.get()
        if key is None:
            return None
        async with self._store.engine.connect() as conn:
            value = (
                await conn.execute(
                    text(
                        "SELECT p.plan FROM run_plans p "
                        "JOIN conversations c ON c.id = p.conversation "
                        "WHERE c.principal = :principal AND c.conversation_id = :conversation_id "
                        "AND p.revision = :revision"
                    ),
                    {"principal": key[0], "conversation_id": key[1], "revision": revision},
                )
            ).scalar_one_or_none()
        return _named_plan(value)

    async def unfinished(self) -> tuple[RunRecord, ...]:
        key = current_conversation_key.get()
        if key is None:
            return ()
        async with self._store.engine.connect() as conn:
            rows = (
                await conn.execute(
                    text(f"SELECT r.run_id, r.record {_SCOPED_RUNS} ORDER BY r.run_id"),
                    {"principal": key[0], "conversation_id": key[1]},
                )
            ).all()
        runs: list[RunRecord] = []
        unreadable: dict[str, str] = {}
        for run_id, record in rows:
            raw = record
            status = status_of(raw)
            if status == RunStatus.FAILED:
                continue
            if status == RunStatus.COMPLETED and raw.get("delivered") is True:
                continue
            try:
                runs.append(stored_run(raw))
            except ValidationError as exc:
                fields = render_validation_errors_without_input(exc, RunRecord)
                logger.error("run ledger: stored run %s is unreadable: %s", run_id, fields)
                unreadable[run_id] = f"the stored run is unreadable: {fields}"
        if unreadable:
            await self._fail_unreadable(unreadable)
        return tuple(runs)

    async def _fail_unreadable(self, reasons: dict[str, str]) -> None:
        async with self._fenced() as (conn, pk):
            for run_id, reason in reasons.items():
                raw = (
                    await conn.execute(
                        text(
                            "SELECT record FROM runs WHERE conversation = :pk "
                            "AND run_id = :run_id FOR UPDATE"
                        ),
                        {"pk": pk, "run_id": run_id},
                    )
                ).scalar_one()
                if isinstance(raw, dict) and status_of(raw) not in _TERMINAL:
                    await put_record(conn, pk, run_id, unreadable(raw, reason))

    async def record(self, run_id: str, change: RunChange) -> RunRecord:
        async with self._fenced() as (conn, pk):
            raw = (
                await conn.execute(
                    text(
                        "SELECT record FROM runs WHERE conversation = :pk "
                        "AND run_id = :run_id FOR UPDATE"
                    ),
                    {"pk": pk, "run_id": run_id},
                )
            ).scalar_one_or_none()
            if raw is None:
                raise RunNotFoundError(run_id)
            run = stored_run(raw)
            advanced = advance(run, change, now=self._now())
            if advanced == run:
                return advanced
            await put_record(conn, pk, run_id, advanced.model_dump(mode="json"))
            if isinstance(change, Seal) and advanced.manifest != run.manifest:
                await conn.execute(
                    text(
                        "UPDATE runs SET retrievals = CAST(:retrievals AS jsonb) "
                        "WHERE conversation = :pk AND run_id = :run_id"
                    ),
                    {
                        "pk": pk,
                        "run_id": run_id,
                        "retrievals": to_json_param(list(change.retrievals)),
                    },
                )
            return advanced
