"""The run ledger kept in the harness's own tables.

`StudioRunLedger` is the `harness.pipeline.execution.ledger.RunLedger` the studio harness runs
under. Each run is one `runs` row: its record, the canonical submission it
executes (written with the admission and never again) and the `get_data`
results its inputs were sealed from (written with each seal that changes the
inputs). Each idempotency key is one `run_keys` row naming its run, and the
plan that compiled a run's work one `run_plans` row per revision, written
once.

Every write is one transaction fenced on the conversation's live segment
(`StudioStore.fenced`): a writer whose segment another instance took over
gets `SegmentLost` and records nothing, publication included, and ends the
conversation's stream, and a takeover waits for an in-flight write to
commit. Two admissions of one key settle on the `run_keys` primary key: the
second waits for the first to commit and then decides against its run. A
record change locks its run row. Nothing retries.

A plan's approval admits its run in the save that records the approval
(`admit_with_approval`, which `harness.studio`'s interrupt route runs in
the save): a savepoint of the transaction that holds the conversation's row
`FOR UPDATE` under the lease the route claimed, so an approval on record has
its run whenever the client leaves. An admission refused or faulted there
leaves the approval without a run, and `execute` admits it.

A Stop ends the runs of the turn it closes: `end_unfinished` records them
failed on the connection of the transaction that closes the turn
(`harness.turn.store.TurnStore.finish`).

A stored submission or plan names its scope axes as `/v2` does, whichever release wrote it
(`harness.db.version_1.scope_names`). A stored run is read with
`harness.pipeline.execution.ledger.stored_run`, so one another release wrote loads. A stored run this release cannot read is recorded
failed (`run_record_unreadable`) where it is found unfinished or its key
admits work again, its status and failure written over the stored record.

The ledger finds its conversation the way the recorder does:
`current_conversation_key`, set by `harness.studio` for each streamed
segment. Outside a conversation it reads nothing and refuses every write
with `SegmentLost`.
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
    """What `StudioRunLedger.admit_with_approval` writes for an approved
    plan: the run `candidate`, the `submission` stored beside it, and the
    `plan` stored under its `revision`."""

    candidate: RunRecord
    submission: JsonValue
    revision: str
    plan: JsonValue


def _named_plan(stored: JsonValue) -> JsonValue:
    """`stored`, a plan kept as JSON text or as an object, with its scope axes under their
    `/v2` names; text that is no JSON as it is, for its reader to refuse."""
    if not isinstance(stored, str):
        return scope_names(stored)
    try:
        return json.dumps(scope_names(json.loads(stored)))
    except ValueError:
        return stored


class StudioRunLedger:
    """A `RunLedger` over `store`'s conversations."""

    def __init__(self, store: StudioStore) -> None:
        self._store = store

    def _now(self) -> datetime:
        return datetime.fromtimestamp(self._store.now(), UTC)

    def _segment(self) -> tuple[str, str, str]:
        """The current conversation's `(principal, conversation_id, segment_id)`,
        the segment every write is fenced on."""
        key = current_conversation_key.get()
        state = self._store.current(*key) if key is not None else None
        if key is None or state is None or state.segment is None:
            raise SegmentLost("no conversation segment is streaming on this instance")
        return key[0], key[1], state.segment.id

    @asynccontextmanager
    async def _fenced(self) -> AsyncGenerator[tuple[AsyncConnection, int]]:
        """`StudioStore.fenced` on the current segment. A `SegmentLost` has
        the conversation's stream renew its lease at once (`renew_lease_now`),
        which ends the stream, before it propagates.
        `harness.pipeline.execution.ledger.store_faults` reports it to the graph as an unavailable
        ledger, which a tool hands back as data, so the turn would otherwise run on without the
        lease."""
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
        """Admit the run `admission` builds at this ledger's clock and store
        its plan (`store_plan_on`, `admit_on`), for the conversation row
        `pk`, on `conn`, the connection of the `StudioStore.save` that
        records the plan's approval, in a savepoint of its transaction.
        Returns the `Admission`. A refusal (`RunLedgerError`: a key naming
        other work, an approval already expired) or any other raise in the
        savepoint, building the run included (`store_faults`, a `run_keys`
        row with no `runs` row among them), rolls the savepoint back, is
        logged with its cause, and returns None, and the save commits the
        approval without a run for `execute` to admit. A fault the
        savepoint cannot roll back raises and fails the save."""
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
            # `carried_on`, read off the stored record before validating it.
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
        """Record each stored run in `reasons` failed, with its reason."""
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
