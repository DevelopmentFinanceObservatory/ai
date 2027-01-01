"""`StudioStore`: each conversation's durable state in the harness's tables, so that any instance
can load a conversation and continue it.

A renewal, a Stop and a `/composition` edit leave `version`, which `save` compares, alone. Every
canvas writer takes the row lock and applies its change to the canvas as stored. Lease expiry is
compared in SQL with the database's clock, since the instances' clocks can disagree.

A Stop names a turn, and is live until that turn closes or its `StopScope` answers it. Its readers
lock the row first and read the turn's cursor in a later statement, so they see every write
committed before the lock.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import logging
import math
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Iterable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from common.service.caller import set_supplied_caller, set_supplied_end_caller
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from harness.cards.frames.provenance import (
    CardLineage,
    CardLineageDecodeError,
    lineage_from_json,
    warnings_from_json,
)
from harness.db.commit import (
    committing,
    run_to_completion,
    transaction_committed,
    xact_status,
)
from harness.db.engine import DATABASE_NOW
from harness.db.plan_rewrite import DATABASE_ERRORS
from harness.db.price_key_rewrite import Outcome, convert_conversation
from harness.pipeline.execution.ledger import RunStatus
from harness.pipeline.surface.context import (
    current_conversation_caller,
    current_conversation_id,
    current_conversation_key,
    ledger_conversation_id,
)
from harness.pipeline.surface.tool_surface import transient
from harness.turn.conversation.draft import PROCESS_LOCAL, TurnDraft
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.convert import ConversionPendingError, converted
from harness.turn.conversation.store.erase import Erasure, erase_rows
from harness.turn.conversation.store.serialize import (
    COMPONENT_ITEM_PREFIX,
    KEY_CONVERTED,
    KEY_SEGMENT,
    KEY_TURN_INDEX,
    KEY_TURN_RECORDED,
    NO_BASELINE_VALUE,
    apply_delta,
    assign_changed,
    changed_since,
    deserialize_segment,
    keep_chain_reset,
    refold_turn_cards,
    serialize_durable,
    serialize_segment,
    shallow_copy,
    stored_fields,
)
from harness.turn.conversation.store.standing import (
    STAMP_STOP,
    STOP_TURN_ATTEMPTS,
    TURN_INDEX_SQL,
    TURN_PAUSE,
    ConversationExists,
    ConversationStale,
    Renewal,
    SegmentClose,
    StopPending,
    StoredConversation,
    TurnLease,
    TurnMoved,
    record_status,
    recorded_close_error,
    stop_state,
)
from harness.turn.conversation.store.turn_lines import (
    committed_lines,
    retry_delays,
    write_turn_lines,
)
from harness.turn.conversation.store.writes import (
    CONVERSATION_COLUMNS,
    ITEM_TABLES,
    SELECT_CARD_LINEAGE,
    SELECT_CITED_VERSIONS,
    CanvasWrite,
    Written,
    card_lineage_row,
    insert_card_lineage,
    jsonb,
    keep_turn_records,
    record_closed_turn,
    row_flat,
    row_segment,
    write_delta,
)
from harness.turn.conversation.withdrawals import CitedVersion
from harness.turn.run_tables import end_unfinished
from harness.turn.segment import (
    SEGMENT_TTL_S,
    DatabaseUnavailable,
    Segment,
    SegmentBusy,
    SegmentLost,
    wire_id,
)
from harness.turn.slots.keys import ORCHESTRATOR_FRAMES_KEY
from harness.turn.store import (
    CLOSED,
    Cursor,
    CursorStale,
    TurnStatus,
    close_unleased_on,
    cursor_at,
    finish_on,
)
from harness.wire.base import ErrorCode
from harness.wire.cards import CompositionManifest

logger = logging.getLogger(__name__)

# This process's id, for logs only. Fencing compares segment ids.
_OWNER_ID = uuid.uuid4().hex[:12]

# How long a load waits for the imports and describes that convert a conversation before it refuses
# the request as retryable. A large history can pass the bound. The currency reads cannot, since
# `convert.CURRENCY_OFFER_DEADLINE_S` bounds them.
CONVERSION_DEADLINE_S = 30.0

# What `serialize_durable` and `apply_delta` skip.
_PROCESS_LOCAL_FIELDS = frozenset({"conversation_id", "lock", "renew_now"})


def _undeclared_fields() -> list[str]:
    """The fields of `ConversationState` and `TurnDraft` declared neither stored nor process-local,
    which a reload would reset, those declared as both, and declared names that are no field.
    """
    fields = {f.name for f in dataclasses.fields(ConversationState) if f.name != "turn"} | {
        f"turn.{f.name}" for f in dataclasses.fields(TurnDraft)
    }
    stored = stored_fields()
    local = _PROCESS_LOCAL_FIELDS | {f"turn.{name}" for name in PROCESS_LOCAL}
    return sorted((fields ^ (stored | local)) | (stored & local))


# Checked at import, so that an undeclared field stops every start and every test.
if _undeclared := _undeclared_fields():
    raise RuntimeError(f"fields not declared once as stored or process-local: {_undeclared}")

# The frame numbers a segment's claim reserves, more than any segment sends. A stream then numbers
# its frames with no write, and a takeover starts past every number the earlier stream could have
# sent. A segment that died unsaved leaves a gap in `seq`, which no client reads.
SEQ_BLOCK = 2**20
# How long before its lease lapses an instance stops trusting that it still has the conversation.
LEASE_MARGIN_S = 10
# The longest a write reads the status of its transaction after its COMMIT raised.
COMMIT_READ_BACK_LIMIT_S = 5.0


async def _named[T](
    principal: str, conversation_id: str, end_caller: str | None, work: Awaitable[T]
) -> T:
    """`work`, awaited with the conversation and its callers named. Run it as a separate task, so
    that the names stay in the task's copy of the context.
    """
    current_conversation_id.set(ledger_conversation_id(principal, conversation_id))
    current_conversation_key.set((principal, conversation_id))
    set_supplied_caller(current_conversation_caller())
    set_supplied_end_caller(end_caller)
    return await work


@dataclass
class _RuntimeEntry:
    """This instance's anchor for one conversation. `load` refreshes `state` in place, so `lock` and
    `renew_now` keep their identity.

    `lease_stamp` is this instance's clock just before the read or renewal that set the lease's
    expiry. `baseline` is the last snapshot known to be stored, which a save diffs against.
    `composition_lock` is separate from `lock`, since a canvas edit must land while a turn streams.
    `write_lock` keeps two writes of this instance from interleaving their `state` and `baseline`
    updates. `canvas_pending` lists canvas writes whose commit is unknown.
    """

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    composition_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pk: int | None = None
    version: int = 0
    read_at: float = 0.0
    read_stamp: float = 0.0
    lease_stamp: float = 0.0
    held: str | None = None
    seq_reserved: int = 0
    claimed_reserved: int | None = None
    state: ConversationState | None = None
    baseline: dict[str, Any] = field(default_factory=dict)
    draft: tuple[ConversationState, ConversationState] | None = None
    claimed: asyncio.Event = field(default_factory=asyncio.Event)
    canvas_pending: list[CanvasWrite] = field(default_factory=list)


class StudioStore:
    """Conversation state by principal and conversation id, and the segment lease, which keeps at
    most one instance streaming a conversation.

    `time_sql` is the SQL expression every lease statement reads the time from. `clock` is for local
    measurements only.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        *,
        lineage_engine: AsyncEngine | None = None,
        clock: Callable[[], float] = time.time,
        time_sql: str = DATABASE_NOW,
    ) -> None:
        self._engine = engine
        # Lineage reads have a separate pool.
        self._lineage_engine = lineage_engine or engine
        self._runtime: dict[tuple[str, str], _RuntimeEntry] = {}
        self._clock = clock
        self._time_sql = time_sql
        self._select_conversation = text(
            f"SELECT {CONVERSATION_COLUMNS}, {time_sql} AS db_now FROM conversations "
            "WHERE principal = :principal AND conversation_id = :conversation_id"
        )
        self._lock_conversation = text(
            f"SELECT {CONVERSATION_COLUMNS}, {time_sql} AS db_now, "
            "pg_current_xact_id()::text AS xact FROM conversations "
            "WHERE id = :pk FOR UPDATE"
        )

    @property
    def engine(self) -> AsyncEngine:
        return self._engine

    def now(self) -> float:
        """The instance clock, for local measurements. Lease expiry is never compared against it."""
        return self._clock()

    def current(self, principal: str, conversation_id: str) -> ConversationState | None:
        """This instance's live state for the conversation, if it has loaded one, with no database
        access.
        """
        entry = self._runtime.get((principal, conversation_id))
        return entry.state if entry is not None else None

    def draft(self, principal: str, conversation_id: str) -> ConversationState:
        """A working copy of the live state for the changes a request makes before its claim save.
        They reach the live state once the save commits, and never if it does not.

        Each pending interrupt is copied too, since an answer is marked on its entry.
        """
        entry = self._runtime[(principal, conversation_id)]
        assert entry.state is not None
        work = shallow_copy(entry.state)
        work.pending = {key: copy.copy(pending) for key, pending in work.pending.items()}
        entry.draft = (work, shallow_copy(entry.state))
        return work

    def drop_draft(self, principal: str, conversation_id: str) -> None:
        entry = self._runtime.get((principal, conversation_id))
        if entry is None or entry.draft is None:
            return
        entry.draft = None
        entry.claimed_reserved = None

    def lease_deadline(self, principal: str, conversation_id: str) -> float:
        """When, on this instance's clock, it stops trusting that it still has its lease. The
        heartbeat ends the stream there when renewals keep failing, and a failing write stops
        retrying.
        """
        return self._lease_deadline(self._entry(principal, conversation_id))

    def _lease_deadline(self, entry: _RuntimeEntry) -> float:
        return entry.lease_stamp + SEGMENT_TTL_S - LEASE_MARGIN_S

    def lock_for(self, principal: str, conversation_id: str) -> asyncio.Lock:
        """The conversation's lock. Acquire it before `load` or `create`, so that ownership settles
        while the request handler still controls the response.
        """
        return self._entry(principal, conversation_id).lock

    def composition_lock_for(self, principal: str, conversation_id: str) -> asyncio.Lock:
        """The lock for `/composition` calls, separate from the turn lock so that a canvas edit can
        land while a turn streams.
        """
        return self._entry(principal, conversation_id).composition_lock

    def _entry(self, principal: str, conversation_id: str) -> _RuntimeEntry:
        return self._runtime.setdefault((principal, conversation_id), _RuntimeEntry())

    def _transaction(self) -> AbstractAsyncContextManager[AsyncConnection]:
        return self._engine.begin()

    async def _write(
        self,
        conn: AsyncConnection,
        pk: int,
        delta: dict[str, Any],
        *,
        seq_reserved: int | None = None,
        claim: bool = False,
    ) -> Written:
        """Write `delta`. With `claim`, the segment's expiry counts from the database clock at this
        write, and the canvas write ids of earlier leases are cleared.
        """
        written = await write_delta(conn, pk, delta, lease_clock=self._time_sql if claim else None)
        if claim:
            await conn.execute(
                text("UPDATE conversations SET canvas_writes = '[]'::jsonb WHERE id = :pk"),
                {"pk": pk},
            )
        if seq_reserved is not None:
            await conn.execute(
                text("UPDATE conversations SET seq_reserved = :reserved WHERE id = :pk"),
                {"pk": pk, "reserved": seq_reserved},
            )
        return written

    async def _write_composition(
        self, conn: AsyncConnection, pk: int, composition: dict[str, Any] | None
    ) -> None:
        """Write the canvas column alone, which does not move the turn state's version."""
        await conn.execute(
            text(
                "UPDATE conversations SET composition = CAST(:composition AS jsonb), "
                "updated_at = now() WHERE id = :pk"
            ),
            {"pk": pk, "composition": jsonb(composition)},
        )

    async def stored_principal(self, conversation_id: str) -> str | None:
        """The principal `conversation_id` is stored under, None when it is not stored.
        An image that looks for the current token's principal alone can have stored an
        id twice. The row with the latest turn is then the one the client went on with,
        and a row a refused claim left with no turn comes last."""
        async with self._engine.connect() as conn:
            return await conn.scalar(
                text(
                    "SELECT principal FROM conversations c WHERE conversation_id = :id ORDER BY "
                    "(SELECT max(id) FROM turn_cursors WHERE conversation = c.id) DESC NULLS LAST, "
                    "EXISTS (SELECT FROM conversation_turns WHERE conversation = c.id) DESC, "
                    "id DESC LIMIT 1"
                ),
                {"id": conversation_id},
            )

    async def create(self, principal: str, conversation_id: str) -> ConversationState:
        """Insert the conversation's row. Raises `ConversationExists` when another instance inserted
        it first.
        """
        entry = self._entry(principal, conversation_id)
        stamp = self._clock()
        async with self._transaction() as conn:
            row = (
                await conn.execute(
                    text(
                        "INSERT INTO conversations (principal, conversation_id, turn_state) "
                        "VALUES (:principal, :conversation_id, CAST(:turn_state AS jsonb)) "
                        "ON CONFLICT DO NOTHING "
                        f"RETURNING id, version, seq_reserved, {self._time_sql} AS db_now"
                    ),
                    {
                        "principal": principal,
                        "conversation_id": conversation_id,
                        "turn_state": json.dumps({KEY_CONVERTED: True}),
                    },
                )
            ).first()
        if row is None:
            raise ConversationExists(conversation_id)
        entry.pk, entry.version, entry.read_at = row.id, row.version, row.db_now
        entry.read_stamp = stamp
        entry.held = None
        entry.seq_reserved, entry.claimed_reserved = row.seq_reserved, None
        entry.baseline = {}
        entry.state = ConversationState(conversation_id=conversation_id)
        entry.state.lock = entry.lock
        return entry.state

    async def _read(
        self, principal: str, conversation_id: str
    ) -> tuple[Any, dict[str, Any], Cursor | None, tuple[TurnStatus, str | None] | None] | None:
        """The conversation's row, its flat durable keys, its turn's cursor when cursor and record
        disagree on whether the turn is closed, and the cursor's status with its pause id, in one
        snapshot.
        """
        async with self._engine.connect() as plain:
            conn = await plain.execution_options(isolation_level="REPEATABLE READ")
            async with conn.begin():
                row = (
                    await conn.execute(
                        self._select_conversation,
                        {"principal": principal, "conversation_id": conversation_id},
                    )
                ).first()
                if row is None:
                    return None
                flat = row_flat(row)
                for prefix, items in ITEM_TABLES.items():
                    for ident, value in await conn.execute(items.select(), {"pk": row.id}):
                        flat[f"{prefix}{ident}"] = value
                if not row.turn_index:
                    return row, flat, None, None
                at = (
                    await conn.execute(TURN_PAUSE, {"pk": row.id, "turn_index": row.turn_index})
                ).first()
                status = (TurnStatus(at.status), at.interrupt_id) if at is not None else None
                disagrees = status is not None and (status[0] in CLOSED) != bool(
                    flat.get(KEY_TURN_RECORDED)
                )
                cursor = await cursor_at(conn, row.id, row.turn_index) if disagrees else None
        return row, flat, cursor, status

    async def load(
        self,
        principal: str,
        conversation_id: str,
        *,
        convert: bool = True,
        end_caller: str | None = None,
    ) -> ConversationState | None:
        """Reload the conversation's durable fields. An open turn's spec blocks are left empty,
        since its cursor has them. A Stop passes `convert` false, since closing a turn reads and
        writes no dataset.

        A closed cursor under an open record with no live lease means the closing write failed or
        the instance died. The turn is then recorded as the client was told it ended, or the next
        turn would record it `abandoned`.

        Raises:
            ConversionPendingError: If the conversation could not be converted.
        """
        entry = self._entry(principal, conversation_id)
        async with entry.write_lock:
            return await self._load(
                entry, principal, conversation_id, convert=convert, end_caller=end_caller
            )

    async def peek(
        self, principal: str, conversation_id: str, *, end_caller: str | None = None
    ) -> StoredConversation | None:
        """The conversation as its row stands, with no lock and no lease, leaving this instance's
        live state alone. Only a conversion writes.

        With no live lease, a turn whose closing write failed is shown as `load` would record it,
        and an unrecorded turn with no cursor as `abandoned`, on the copy alone.

        Raises:
            ConversionPendingError: If the conversation could not be converted.
        """
        stored = await self._read(principal, conversation_id)
        if stored is not None and stored[1].get(KEY_CONVERTED) is not True:
            await self._convert(stored[0].id, principal, conversation_id, end_caller=end_caller)
            stored = await self._read(principal, conversation_id)
        if stored is None:
            return None
        row, flat, disagreeing, at = stored
        status, pause_id = at if at is not None else (None, None)
        state = ConversationState(conversation_id=conversation_id)
        apply_delta(state, flat)
        lease = row_segment(row)
        live = lease is not None and lease.expires_at > row.db_now
        if not live and state.turn_index and not state.turn.recorded:
            if disagreeing is not None:
                record_closed_turn(state, disagreeing)
            elif status is None:
                state.close_turn(final_text=state.turn.final_text, error="abandoned")
        return StoredConversation(
            state=state,
            turn_status=status,
            lease_seconds=lease.expires_at - row.db_now if lease is not None and live else None,
            pause_id=pause_id if status is TurnStatus.PAUSED else None,
        )

    async def _load(
        self,
        entry: _RuntimeEntry,
        principal: str,
        conversation_id: str,
        *,
        convert: bool,
        end_caller: str | None,
    ) -> ConversationState | None:
        """`load`'s read and copy. The caller has the write lock, so that no write of this instance
        commits between them and is then overwritten.
        """
        stamp = self._clock()
        stored = await self._read(principal, conversation_id)
        if stored is None:
            return None
        if convert and stored[1].get(KEY_CONVERTED) is not True:
            await self._convert(stored[0].id, principal, conversation_id, end_caller=end_caller)
            stored = await self._read(principal, conversation_id)
            if stored is None:
                return None
        row, flat, disagreeing, _ = stored
        durable = ConversationState(conversation_id=conversation_id)
        apply_delta(durable, flat)
        version = row.version
        lease = row_segment(row)
        if disagreeing is not None and (lease is None or lease.expires_at <= row.db_now):
            if durable.turn.recorded:
                await self._close_recorded_cursor(row.id, row.version, durable, disagreeing)
            else:
                recorded = await self._record_closed_turn(row.id, row.version, durable, disagreeing)
                if recorded is not None:
                    durable, version = recorded
        entry.pk, entry.version, entry.read_at = row.id, version, row.db_now
        entry.read_stamp = stamp
        entry.seq_reserved, entry.claimed_reserved = row.seq_reserved, None
        held = entry.state.turn.usage if entry.state is not None else None
        if entry.state is None:
            durable.lock = entry.lock
            entry.state = durable
        else:
            for f in dataclasses.fields(ConversationState):
                if f.name == "turn":
                    for g in dataclasses.fields(TurnDraft):
                        if g.name not in PROCESS_LOCAL:
                            setattr(entry.state.turn, g.name, getattr(durable.turn, g.name))
                elif f.name not in _PROCESS_LOCAL_FIELDS:
                    setattr(entry.state, f.name, getattr(durable, f.name))
        entry.baseline = serialize_durable(entry.state)
        if held is not None and held.trace_id == entry.state.trace_id:
            # Specs noted after the turn's last save, during a pause for example, are only in this
            # process.
            for spec_id in held.fetched_specs:
                entry.state.note_spec_use("fetched", spec_id)
            for spec_id in held.drawn_specs:
                entry.state.note_spec_use("drawn", spec_id)
            # So is a chain reset its orchestrator recorded as it opened.
            keep_chain_reset(entry.state.turn.usage, held)
        segment = entry.state.segment
        if segment is None or segment.id != entry.held:
            entry.held = None
        if entry.state.turn_index and not entry.state.turn.recorded:
            entry.state.turn.specs = {}
            entry.state.turn.planned_specs = ()
        return entry.state

    async def _convert(
        self, pk: int, principal: str, conversation_id: str, *, end_caller: str | None
    ) -> None:
        """Convert the conversation's records to `/v2` datasets. No connection or lock is taken
        during the imports and describes, and the write is made under the row lock once the rows
        are as read.

        It runs as a task with a separate context, so its calls name the conversation's caller
        whichever request loads it.

        Raises:
            ConversionPendingError: If the conversion failed, retryable when a later load can mend the
                reason, not retryable when the price decisions' keys collide.
        """
        try:
            rewritten = await asyncio.create_task(
                _named(
                    principal,
                    conversation_id,
                    end_caller,
                    convert_conversation(
                        self._engine,
                        pk,
                        convert=converted,
                        deadline_s=CONVERSION_DEADLINE_S,
                        time_sql=self._time_sql,
                    ),
                )
            )
        except TimeoutError as exc:
            logger.warning("studio store: converting conversation %s ran past its deadline", pk)
            raise ConversionPendingError(pk, "deadline", retryable=True) from exc
        except (*DATABASE_ERRORS, SQLAlchemyError) as exc:
            logger.warning("studio store: converting conversation %s failed", pk, exc_info=True)
            raise ConversionPendingError(pk, "error", retryable=True) from exc
        if rewritten.outcome in {Outcome.REWRITTEN, Outcome.UNCHANGED, Outcome.GONE}:
            return
        conversion = rewritten.conversion
        logger.warning(
            "studio store: conversation %s is left unconverted (%s)",
            pk,
            rewritten.outcome.value,
            extra={
                "outcome": rewritten.outcome.value,
                "transient": dict(conversion.transient) if conversion is not None else {},
            },
        )
        raise ConversionPendingError(
            pk, rewritten.outcome.value, retryable=rewritten.outcome is not Outcome.REFUSED
        )

    async def _record_closed_turn(
        self, pk: int, version: int, durable: ConversationState, cursor: Cursor
    ) -> tuple[ConversationState, int] | None:
        """Record the turn of the closed `cursor` as the client was told it ended. Returns the
        changed copy and the row's new version.

        `None`, with nothing recorded, when a writer moved the row since the read or a lease is
        live.
        """
        recorded = shallow_copy(durable)
        error = record_closed_turn(recorded, cursor)
        before = serialize_durable(durable)
        delta = changed_since(serialize_durable(recorded), before)
        lines = committed_lines(delta, stored=before)

        async def write(conn: AsyncConnection) -> tuple[str | None, Callable[[], int | None]]:
            row = (await conn.execute(self._lock_conversation, {"pk": pk})).first()
            lease = row_segment(row) if row is not None else None
            if (
                row is None
                or row.version != version
                or (lease is not None and lease.expires_at > row.db_now)
            ):
                return None, lambda: None
            written = (await self._write(conn, pk, delta)).version

            def committed() -> int:
                write_turn_lines(durable.conversation_id, lines)
                return written

            return row.xact, committed

        stored = await self._committing_lines(
            write, what=f"conversation {durable.conversation_id}'s record of a closed turn"
        )
        if stored is None:
            return None
        logger.info(
            "studio store: conversation %s's turn %s was closed %s with its record open; "
            "recorded it %s",
            durable.conversation_id,
            cursor.turn_index,
            cursor.status.value,
            error,
        )
        return recorded, stored

    async def _close_recorded_cursor(
        self, pk: int, version: int, durable: ConversationState, cursor: Cursor
    ) -> None:
        """Close a cursor found open under a committed record, with the status and code the record
        states. Does nothing when a writer moved the row or the cursor since the read, or a lease
        is live.
        """
        record = durable.turns[-1]
        status = record_status(record)

        async def write(conn: AsyncConnection) -> bool:
            row = (await conn.execute(self._lock_conversation, {"pk": pk})).first()
            lease = row_segment(row) if row is not None else None
            if (
                row is None
                or row.version != version
                or (lease is not None and lease.expires_at > row.db_now)
            ):
                return False
            try:
                await close_unleased_on(
                    conn,
                    cursor,
                    status=status,
                    now=datetime.fromtimestamp(self._clock(), UTC),
                    error=recorded_close_error(record),
                )
            except CursorStale:
                return False
            return True

        try:
            async with self._transaction() as conn:
                closed = await write(conn)
        except Exception:
            logger.warning(
                "studio store: conversation %s's turn %s is recorded with its cursor open; "
                "closing the cursor failed",
                durable.conversation_id,
                cursor.turn_index,
                exc_info=True,
            )
            return
        if closed:
            logger.info(
                "studio store: conversation %s's turn %s was recorded with its cursor open; "
                "closed the cursor %s",
                durable.conversation_id,
                cursor.turn_index,
                status.value,
            )

    def lease_live(self, principal: str, conversation_id: str) -> bool:
        """Whether the loaded lease was live at the database clock's reading taken with the load.
        `load` must have run first.
        """
        entry = self._runtime[(principal, conversation_id)]
        live = entry.state.segment if entry.state is not None else None
        return live is not None and live.expires_at > entry.read_at

    def claim_segment(
        self, principal: str, conversation_id: str, state: ConversationState | None = None
    ) -> str:
        """Claim a new segment on `state`, a working copy from `draft`, or on the live state, with
        no I/O. `create` or `load` must have run first, and the caller's save persists the claim.

        It reserves a block of `SEQ_BLOCK` frame numbers, after every number reserved before unless
        the turn just opened, so that each number a resuming stream sends is new to the client.

        Raises `SegmentBusy` when the loaded lease had not lapsed by the database clock's reading
        taken with the load.
        """
        entry = self._runtime[(principal, conversation_id)]
        target = state if state is not None else entry.state
        assert target is not None
        live = target.segment
        if live is not None and live.expires_at > entry.read_at:
            raise SegmentBusy(retry_after_seconds=math.ceil(live.expires_at - entry.read_at))
        segment = Segment(
            id=wire_id("seg"), owner=_OWNER_ID, expires_at=entry.read_at + SEGMENT_TTL_S
        )
        target.segment = segment
        entry.lease_stamp = entry.read_stamp
        resumes = target.turn_index == entry.baseline.get(KEY_TURN_INDEX)
        target.seq = entry.seq_reserved if resumes else 0
        entry.claimed_reserved = target.seq + SEQ_BLOCK
        return segment.id

    async def claim_turn_lease(
        self,
        principal: str,
        conversation_id: str,
        *,
        segment_id: str | None = None,
        after_turn: int | None = None,
    ) -> TurnLease:
        """Claim the lease for a new turn and write the lease alone. The turn state and its version
        stay as stored, so a lapsed segment that wrote them since this instance's `load` does not
        refuse the claim. The caller must load again before it begins the turn.

        A caller that gives `segment_id` can drop the lease of a claim whose COMMIT landed though
        the call raised.

        Raises `SegmentBusy` or `ConversationStale` for a live lease, as loaded or on the locked
        row, `StopPending` for a live Stop, and `TurnMoved` when the row's turn index is not
        `after_turn`.
        """
        entry = self._runtime[(principal, conversation_id)]
        assert entry.pk is not None and entry.state is not None
        live = entry.state.segment
        if live is not None and live.expires_at > entry.read_at:
            raise SegmentBusy(retry_after_seconds=math.ceil(live.expires_at - entry.read_at))
        lease_id = segment_id if segment_id is not None else wire_id("seg")
        stamp = self._clock()

        async def write(conn: AsyncConnection) -> Callable[[], TurnLease]:
            row = (await conn.execute(self._lock_conversation, {"pk": entry.pk})).first()
            if row is None:
                raise ConversationStale(conversation_id)
            stored_lease = row_segment(row)
            if stored_lease is not None and stored_lease.expires_at > row.db_now:
                raise ConversationStale(conversation_id)
            if after_turn is not None and row.turn_index != after_turn:
                raise TurnMoved(conversation_id, latest=row.turn_index)
            if (await stop_state(conn, row, lease_live=False)).live:
                raise StopPending(conversation_id)
            claimed = (
                await conn.execute(
                    text(
                        "UPDATE conversations SET lease_segment_id = :segment_id, "
                        "lease_owner = :owner, "
                        f"lease_expires_at = {self._time_sql} + :ttl, {STAMP_STOP}, "
                        "canvas_writes = '[]'::jsonb "
                        "WHERE id = :pk RETURNING lease_expires_at"
                    ),
                    {
                        "minted": wire_id("stop"),
                        "pk": entry.pk,
                        "segment_id": lease_id,
                        "owner": _OWNER_ID,
                        "ttl": SEGMENT_TTL_S,
                    },
                )
            ).one()

            def committed() -> TurnLease:
                segment = Segment(id=lease_id, owner=_OWNER_ID, expires_at=claimed.lease_expires_at)
                # The live state may have been evicted and loaded again while the claim waited for
                # the write lock.
                if entry.state is not None:
                    entry.state.segment = segment
                self._note_segment(entry, segment)
                entry.lease_stamp = stamp
                entry.held = lease_id
                entry.claimed.set()
                entry.claimed = asyncio.Event()
                assert entry.pk is not None
                return TurnLease(segment_id=lease_id, conversation=entry.pk)

            return committed

        async with entry.write_lock:
            return await committing(self._transaction(), write)

    async def save(
        self,
        principal: str,
        conversation_id: str,
        state: ConversationState | None = None,
        *,
        stopping: bool = False,
        alongside: Callable[[AsyncConnection, int], Awaitable[None]] | None = None,
        seq_reserved: int | None = None,
    ) -> bool:
        """Write the changed durable fields, compare-and-swapped on the turn state's version.
        Returns whether it wrote a turn line, which a route with no stream must flush
        (`flush_telemetry`).

        `alongside` runs in the save's transaction after its checks, also when no field changed.
        What it raises rolls the save back. It may change the saved state except its segment.
        The save that opens a turn on a lease from `claim_turn_lease`, which reserves no frame
        numbers, must pass `seq_reserved`.

        Raises `ConversationStale` when the version moved or another segment has a live lease, since
        a renewal does not move the version, and `StopPending` when a claim meets a live Stop,
        unless `stopping`.
        """
        entry = self._runtime[(principal, conversation_id)]
        assert entry.pk is not None and entry.state is not None
        target = state if state is not None else entry.state
        async with entry.write_lock:
            delta = changed_since(serialize_durable(target), entry.baseline)
            if not delta and alongside is None:
                self._take_draft(entry, target)
                return False
            claimed = deserialize_segment(delta.get(KEY_SEGMENT))
            reserved = entry.claimed_reserved if claimed is not None else seq_reserved
            # A segment `claim_segment` claimed. Its expiry is set at the write.
            claiming = claimed is not None and entry.claimed_reserved is not None
            stamp = self._clock()

            async def write(conn: AsyncConnection) -> tuple[str | None, Callable[[], bool]]:
                assert entry.pk is not None
                changed = delta
                row = (await conn.execute(self._lock_conversation, {"pk": entry.pk})).first()
                if row is None or row.version != entry.version:
                    raise ConversationStale(conversation_id)
                stored_lease = row_segment(row)
                if (
                    stored_lease is not None
                    and stored_lease.expires_at > row.db_now
                    and stored_lease.id not in {entry.held, claimed.id if claimed else None}
                ):
                    raise ConversationStale(conversation_id)
                if claimed is not None and not stopping:
                    lease_live = stored_lease is not None and stored_lease.expires_at > row.db_now
                    if (await stop_state(conn, row, lease_live=lease_live)).live:
                        raise StopPending(conversation_id)
                if alongside is not None:
                    await alongside(conn, entry.pk)
                    changed = changed_since(serialize_durable(target), entry.baseline)
                lines = committed_lines(changed, stored=entry.baseline)
                written = (
                    await self._write(
                        conn, entry.pk, changed, seq_reserved=reserved, claim=claiming
                    )
                    if changed
                    else Written(row.version, row.lease_expires_at)
                )

                def committed() -> bool:
                    nonlocal claimed
                    # The lines come first, since they are true of the committed write whatever the
                    # bookkeeping below does.
                    wrote_lines = write_turn_lines(conversation_id, lines)
                    entry.version = written.version
                    entry.baseline.update(changed)
                    if claimed is not None and claiming:
                        assert written.lease_expires_at is not None
                        claimed = dataclasses.replace(claimed, expires_at=written.lease_expires_at)
                        target.segment = claimed
                        entry.baseline[KEY_SEGMENT] = serialize_segment(claimed)
                        entry.lease_stamp = stamp
                    self._take_draft(entry, target)
                    if claimed is not None:
                        entry.held = claimed.id
                        entry.claimed.set()
                        entry.claimed = asyncio.Event()
                    if reserved is not None:
                        entry.seq_reserved = reserved
                        entry.claimed_reserved = None
                    return wrote_lines

                return (row.xact if lines else None), committed

            return await self._committing_lines(
                write, what=f"conversation {conversation_id}'s save"
            )

    @staticmethod
    def _take_draft(entry: _RuntimeEntry, state: ConversationState) -> None:
        """Assign each field the working copy changed to the live state, once its save committed."""
        if entry.draft is None or entry.draft[0] is not state:
            return
        work, base = entry.draft
        entry.draft = None
        assert entry.state is not None
        assign_changed(entry.state, work, base)

    async def mutate_composition(
        self,
        principal: str,
        conversation_id: str,
        mutate: Callable[
            [CompositionManifest | None, dict[str, dict[str, Any]]],
            CompositionManifest | JSONResponse,
        ],
        *,
        component_ids: Collection[str] = (),
    ) -> CompositionManifest | JSONResponse | None:
        """Write what `mutate` returns for the canvas as stored, under the row lock. It is unfenced,
        since a user's edit lands whoever streams the conversation, and it reads nothing of the
        live state, which a stream may be changing.

        `mutate` returning the manifest it was given or a `JSONResponse` writes nothing. Returns
        `None`, and calls nothing, when the store does not have the conversation.
        """
        entry = self._entry(principal, conversation_id)
        components_table = ITEM_TABLES[COMPONENT_ITEM_PREFIX]
        async with entry.write_lock:
            async with self._transaction() as conn:
                row = (
                    await conn.execute(
                        text(
                            "SELECT id, composition FROM conversations "
                            "WHERE principal = :principal AND conversation_id = :conversation_id "
                            "FOR UPDATE"
                        ),
                        {"principal": principal, "conversation_id": conversation_id},
                    )
                ).first()
                if row is None:
                    return None
                manifest = (
                    CompositionManifest.model_validate(row.composition) if row.composition else None
                )
                components: dict[str, dict[str, Any]] = {}
                if component_ids:
                    rows = await conn.execute(
                        components_table.select_idents(),
                        {"pk": row.id, "idents": list(component_ids)},
                    )
                    components = dict(rows.tuples().all())
                result = mutate(manifest, components)
                canvas = manifest
                if not isinstance(result, JSONResponse) and result is not manifest:
                    await self._write_composition(conn, row.id, result.model_dump(mode="json"))
                    canvas = result
            live = entry.state
            if (
                live is not None
                and canvas is not None
                and (live.composition is None or live.composition.revision <= canvas.revision)
            ):
                live.composition = canvas
            return result

    async def change_canvas[T](
        self,
        principal: str,
        conversation_id: str,
        change: Callable[[ConversationState], T],
        *,
        lineage: CardLineage | None = None,
        landed: Callable[[T], bool] = bool,
    ) -> T:
        """Write a card change, fenced on the live state's segment. The canvas and every durable
        field `change` changed commit in one transaction, and no other field does. `lineage`
        commits with them when `landed` says the card's block was written, and one that cannot be
        stored does not stop the card.

        `change` must replace what it changes and not mutate it in place, since it runs on a copy
        one level deep. A retry after a commit whose acknowledgement was lost does not run it again.

        Raises `SegmentLost`, and writes nothing, when the stored lease is another segment's.
        `DatabaseUnavailable` when a transient fault lasts until the lease's deadline.
        """
        entry = self._runtime[(principal, conversation_id)]
        state = entry.state
        assert entry.pk is not None and state is not None
        segment_id = state.segment.id if state.segment is not None else None
        if segment_id is None:
            raise SegmentLost(f"conversation {conversation_id!r} holds no segment")
        row = card_lineage_row(lineage) if lineage is not None else None
        write = CanvasWrite()
        return await self._retrying(
            entry,
            conversation_id,
            lambda: self._fenced_save(
                entry,
                conversation_id,
                segment_id,
                change,
                lineage_row=row,
                landed=landed,
                write=write,
            ),
        )

    async def _retrying[T](
        self,
        entry: _RuntimeEntry,
        conversation_id: str,
        attempt: Callable[[], Awaitable[T]],
    ) -> T:
        """Run `attempt`, retrying a transient database fault until the lease's deadline, then raise
        `DatabaseUnavailable`.

        Each retry sleeps with no lock taken, so the heartbeat's renewal does not queue behind it.
        An attempt whose acknowledgement was lost is retried too, so every attempt must leave the
        stored row as one attempt would.
        """
        delays = retry_delays()
        delay = next(delays)
        while True:
            try:
                return await attempt()
            except Exception as exc:
                if not transient(exc):
                    raise
                if self._clock() + delay >= self._lease_deadline(entry):
                    raise DatabaseUnavailable(
                        f"conversation {conversation_id!r} could not be written before its "
                        f"lease's deadline: {exc}"
                    ) from exc
                logger.warning(
                    "studio store: conversation %s write failed, retrying in %ss: %s",
                    conversation_id,
                    delay,
                    exc,
                )
            await asyncio.sleep(delay)
            delay = next(delays)

    async def _fenced_save[T](
        self,
        entry: _RuntimeEntry,
        conversation_id: str,
        segment_id: str,
        change: Callable[[ConversationState], T],
        *,
        lineage_row: Mapping[str, Any] | None = None,
        landed: Callable[[T], bool] = bool,
        write: CanvasWrite | None = None,
    ) -> T:
        """`change_canvas`'s one write. A field the stream's owner changed since the last write is
        not written, and waits for the owner's write.

        The pending writes are resolved from the locked row before the live state is copied, so that
        no write builds on a live state that lacks a commit whose acknowledgement was lost. A claim
        empties the row's `canvas_writes`, so an id found there is this lease's.
        """
        state = entry.state
        assert entry.pk is not None and state is not None
        async with entry.write_lock:

            async def attempt(conn: AsyncConnection) -> Callable[[], T]:
                assert entry.pk is not None and state is not None
                row = (await conn.execute(self._lock_conversation, {"pk": entry.pk})).first()
                if row is None:
                    raise SegmentLost(f"conversation {conversation_id!r} is no longer stored")
                stored = (
                    CompositionManifest.model_validate(row.composition) if row.composition else None
                )
                if entry.canvas_pending and await self._resolve_canvas_writes(
                    conn, entry, state, row, stored
                ):
                    refold_turn_cards(state, entry.baseline)
                if write is not None and write.landed:
                    landed_result = write.result
                    return lambda: landed_result
                fenced = row_segment(row)
                if fenced is None or fenced.id != segment_id:
                    raise SegmentLost(
                        f"conversation {conversation_id!r} segment {segment_id!r} is not the lease"
                    )
                base = shallow_copy(state)
                work = shallow_copy(state)
                work.composition = stored
                result = change(work)
                durable = changed_since(serialize_durable(work), serialize_durable(base))
                changed = changed_since(durable, entry.baseline)
                lines = committed_lines(changed, stored=entry.baseline)
                if work.composition is not stored:
                    await self._write_composition(
                        conn,
                        entry.pk,
                        work.composition.model_dump(mode="json")
                        if work.composition is not None
                        else None,
                    )
                version = (
                    (await self._write(conn, entry.pk, changed)).version if changed else row.version
                )
                if lineage_row is not None and landed(result):
                    await insert_card_lineage(conn, entry.pk, lineage_row)
                if write is not None:
                    await conn.execute(
                        text(
                            "UPDATE conversations SET canvas_writes = canvas_writes"
                            " || to_jsonb(CAST(:write_id AS text)) WHERE id = :pk"
                        ),
                        {"pk": entry.pk, "write_id": write.id},
                    )
                    write.work, write.base, write.changed = work, base, changed
                    write.result = result
                    entry.canvas_pending.append(write)

                def committed() -> T:
                    # The lines come first, since they are true of the committed write whatever the
                    # bookkeeping below does.
                    write_turn_lines(conversation_id, lines)
                    if write is not None and write in entry.canvas_pending:
                        entry.canvas_pending.remove(write)
                    entry.version = version
                    entry.baseline.update(changed)
                    assign_changed(state, work, base)
                    return result

                return committed

            return await committing(self._transaction(), attempt)

    async def _resolve_canvas_writes(
        self,
        conn: AsyncConnection,
        entry: _RuntimeEntry,
        state: ConversationState,
        row: Any,
        stored: CompositionManifest | None,
    ) -> bool:
        """Settle each pending canvas write against `row`, which the caller locked, and return
        whether any landed. A write committed if the row's `canvas_writes` has its id. Otherwise
        it is dropped, and its call's retry runs `change` again.

        A fault while reading the row's items raises before any write is settled or the live state
        is touched. A landed write's attempt raised before it wrote its turn lines, so they are
        written here.
        """
        landed = [write for write in entry.canvas_pending if write.id in row.canvas_writes]
        flat: dict[str, Any] = {}
        if landed:
            flat = row_flat(row)
            for prefix, items in ITEM_TABLES.items():
                for ident, value in await conn.execute(items.select(), {"pk": row.id}):
                    flat[f"{prefix}{ident}"] = value
        # No await from here on, so that a fault above leaves every write pending.
        for write in landed:
            assert write.work is not None and write.base is not None
            logger.info(
                "studio store: conversation %s canvas write %s was saved by an attempt "
                "whose acknowledgement was lost",
                state.conversation_id,
                write.id,
            )
            before = serialize_durable(write.base)
            # In the order the write produced them, so that new per-item keys land in that order.
            owned = [
                key
                for key, value in serialize_durable(write.work).items()
                if before.get(key, NO_BASELINE_VALUE) != value and key in flat
            ]
            apply_delta(state, {key: flat[key] for key in owned})
            write_turn_lines(
                state.conversation_id,
                committed_lines(write.changed, stored=entry.baseline),
            )
            entry.baseline.update({key: flat[key] for key in write.changed if key in flat})
            for name in _PROCESS_LOCAL_FIELDS:
                value = getattr(write.work, name)
                if value != getattr(write.base, name):
                    setattr(state, name, value)
            for name in PROCESS_LOCAL:
                value = getattr(write.work.turn, name)
                if value != getattr(write.base.turn, name):
                    setattr(state.turn, name, value)
            write.landed = True
            entry.canvas_pending.remove(write)
        for write in [w for w in entry.canvas_pending if w.id not in row.canvas_writes]:
            write.work = write.base = None
            write.changed = {}
            entry.canvas_pending.remove(write)
        if not landed:
            return False
        entry.version = row.version
        state.composition = stored
        return True

    async def renew(
        self,
        principal: str,
        conversation_id: str,
        segment_id: str,
        *,
        timeout: float = 5.0,
    ) -> Renewal:
        """Push the lease's expiry to `SEGMENT_TTL_S` past the database clock. It updates the lease
        columns alone, and runs to the end even when the caller is cancelled, since the heartbeat
        is cancelled whenever its stream ends.

        When `Renewal.held` is false the caller must end the stream. Later renewals report the same
        Stop until its turn closes or a pause records it taken. A database error or a `TimeoutError`
        propagates, and the caller decides how long to keep trying.
        """
        return await run_to_completion(
            self._renew(principal, conversation_id, segment_id, timeout=timeout)
        )

    async def _renew(
        self, principal: str, conversation_id: str, segment_id: str, *, timeout: float
    ) -> Renewal:
        stamp = self._clock()
        async with asyncio.timeout(timeout):
            entry = self._entry(principal, conversation_id)
            async with entry.write_lock:
                async with self._transaction() as conn:
                    row = (
                        await conn.execute(
                            text(
                                "UPDATE conversations"
                                f" SET lease_expires_at = {self._time_sql} + :ttl, {STAMP_STOP}"
                                " WHERE principal = :principal"
                                " AND conversation_id = :conversation_id"
                                " AND lease_segment_id = :segment_id"
                                " RETURNING id, lease_owner, lease_expires_at, lease_cancel,"
                                f" stop_id, stop_turn, {TURN_INDEX_SQL} AS turn_index"
                            ),
                            {
                                "principal": principal,
                                "conversation_id": conversation_id,
                                "segment_id": segment_id,
                                "ttl": SEGMENT_TTL_S,
                                "minted": wire_id("stop"),
                            },
                        )
                    ).first()
                    if row is None:
                        return Renewal(held=False, stop_id=None)
                    stop = await stop_state(conn, row, lease_live=True)
                entry.lease_stamp = max(entry.lease_stamp, stamp)
                self._note_segment(
                    entry,
                    Segment(id=segment_id, owner=row.lease_owner, expires_at=row.lease_expires_at),
                )
                return Renewal(held=True, stop_id=stop.stop_id if stop.live else None)

    def _note_segment(self, entry: _RuntimeEntry, segment: Segment) -> None:
        """Record a lease write in the baseline, and in the live state when that still has the same
        segment.
        """
        entry.baseline[KEY_SEGMENT] = serialize_segment(segment)
        live = entry.state
        if live is not None and live.segment is not None and live.segment.id == segment.id:
            live.segment = segment

    async def close_segment(
        self, principal: str, conversation_id: str, segment_id: str, *, timeout: float = 5.0
    ) -> SegmentClose:
        """The stream's closing write: store the changed durable fields and clear the lease in one
        transaction. When a Stop is live for the open turn, the same transaction closes the turn
        `cancelled`, also over a failure the stream's close recorded while its cursor stayed
        open.

        It makes one attempt and raises nothing. `timeout` bounds it up to its COMMIT, whose outcome
        is then awaited, so a late COMMIT returns as committed.

        After `LOST` or `FAILED` the live state may have what was not stored, so the caller must
        `evict` it.
        """
        entry = self._runtime.get((principal, conversation_id))
        if entry is None or entry.state is None or entry.pk is None:
            logger.error(
                "studio store: conversation %s is not loaded; segment %s closes unsaved",
                conversation_id,
                segment_id,
            )
            return SegmentClose.FAILED
        landed: list[SegmentClose] = []
        try:
            try:
                async with asyncio.timeout(timeout), entry.write_lock:
                    return await self._close_segment(
                        entry, entry.state, conversation_id, segment_id, landed=landed
                    )
            except TimeoutError:
                if not landed:
                    logger.warning(
                        "studio store: conversation %s segment %s's closing write did not "
                        "complete within %ss",
                        conversation_id,
                        segment_id,
                        timeout,
                    )
            except Exception:
                logger.exception(
                    "studio store: conversation %s segment %s's closing write failed",
                    conversation_id,
                    segment_id,
                )
            if landed:
                # The commit landed after the timeout, so the write and its lines stand.
                logger.warning(
                    "studio store: conversation %s segment %s's closing write committed "
                    "after its %ss timeout",
                    conversation_id,
                    segment_id,
                    timeout,
                )
                return landed[0]
            logger.warning(
                "studio store: conversation %s segment %s's closing write saved nothing; the "
                "lease lapses by its TTL",
                conversation_id,
                segment_id,
            )
            return SegmentClose.FAILED
        finally:
            if entry.held == segment_id:
                entry.held = None

    async def _close_segment(
        self,
        entry: _RuntimeEntry,
        state: ConversationState,
        conversation_id: str,
        segment_id: str,
        *,
        landed: list[SegmentClose],
    ) -> SegmentClose:
        """`close_segment`'s transaction, under the caller's write lock. Once it commits, the result
        goes on `landed` first, for a caller whose timeout cut in during the commit.

        Bookkeeping that raises after the commit drops the live state, so that the next request
        loads the row.
        """

        async def write(conn: AsyncConnection) -> tuple[str | None, Callable[[], SegmentClose]]:
            assert entry.pk is not None
            row = (await conn.execute(self._lock_conversation, {"pk": entry.pk})).first()
            lease = row_segment(row) if row is not None else None
            if row is None or lease is None or lease.id != segment_id:
                logger.warning(
                    "studio store: conversation %s segment %s is not the lease; its closing "
                    "write saved nothing",
                    conversation_id,
                    segment_id,
                )
                return None, lambda: SegmentClose.LOST
            if entry.canvas_pending:
                stored = (
                    CompositionManifest.model_validate(row.composition) if row.composition else None
                )
                if await self._resolve_canvas_writes(conn, entry, state, row, stored):
                    refold_turn_cards(state, entry.baseline)
            stop = await stop_state(conn, row, lease_live=True)
            # A Stop on this segment's lease is live for it whatever the cursor. A turn with no
            # cursor (an Edit Card's) is open until its record closes.
            stopped = stop.live and (stop.cursor_status is not None or not state.turn.recorded)
            base = shallow_copy(state)
            work = shallow_copy(state)
            work.composition = (
                CompositionManifest.model_validate(row.composition) if row.composition else None
            )
            work.segment = None
            if stopped:
                cursor = await cursor_at(conn, row.id, row.turn_index)
                now = datetime.fromtimestamp(self._clock(), UTC)
                if cursor is not None:
                    await finish_on(
                        conn, cursor, segment_id=segment_id, status=TurnStatus.CANCELLED, now=now
                    )
                else:
                    await end_unfinished(conn, row.id, now=now)
                work.pending = {}
                if work.turn.recorded:
                    # The close recorded a failure while the cursor stayed open. The record must say
                    # `cancelled`, as the cursor and the stream do.
                    work.turns = [
                        *work.turns[:-1],
                        {**work.turns[-1], "error": ErrorCode.CANCELLED.value},
                    ]
                else:
                    if cursor is not None:
                        keep_turn_records(work, cursor.state)
                    work.close_turn(
                        final_text=work.turn.final_text, error=ErrorCode.CANCELLED.value
                    )
            elif work.turn.recorded and work.turn_index:
                await self._close_cursor_with_record(conn, row.id, work, segment_id)
            changed = changed_since(serialize_durable(work), entry.baseline)
            lines = committed_lines(changed, stored=entry.baseline)
            version = (
                (await self._write(conn, entry.pk, changed)).version if changed else row.version
            )

            def committed() -> SegmentClose:
                # What landed comes first, then the lines: both are true of the committed write
                # whatever the bookkeeping below does.
                closed = SegmentClose.STOPPED if stopped else SegmentClose.SAVED
                landed.append(closed)
                write_turn_lines(conversation_id, lines)
                try:
                    assign_changed(state, work, base)
                    entry.version = version
                    entry.baseline.update(changed)
                except Exception:
                    logger.exception(
                        "studio store: conversation %s segment %s's closing write committed "
                        "and its bookkeeping failed; the live state is dropped",
                        conversation_id,
                        segment_id,
                    )
                    # The stream's ending frame shows the canvas the write committed.
                    state.composition = work.composition
                    entry.state = None
                    entry.draft = None
                    entry.baseline = {}
                return closed

            return row.xact, committed

        return await self._committing_lines(
            write, what=f"conversation {conversation_id} segment {segment_id}'s closing write"
        )

    async def _close_cursor_with_record(
        self, conn: AsyncConnection, pk: int, work: ConversationState, segment_id: str
    ) -> None:
        """Close the cursor of `work`'s recorded turn in the closing write's transaction when it is
        still open, so that a committed record always has a closed cursor. It can be open when
        the segment's close of it failed, for example on a value JSON could not encode.
        """
        at = (await conn.execute(TURN_PAUSE, {"pk": pk, "turn_index": work.turn_index})).first()
        if at is None or TurnStatus(at.status) in CLOSED:
            return
        cursor = await cursor_at(conn, pk, work.turn_index)
        assert cursor is not None
        record = work.turns[-1]
        await finish_on(
            conn,
            cursor,
            segment_id=segment_id,
            status=record_status(record),
            error=recorded_close_error(record),
            now=datetime.fromtimestamp(self._clock(), UTC),
        )

    async def _committing_lines[T](
        self,
        write: Callable[[AsyncConnection], Awaitable[tuple[str | None, Callable[[], T]]]],
        *,
        what: str,
    ) -> T:
        """Run `write` in a transaction and return what the function it returns gives once the
        transaction commits.

        `write` also returns its transaction's id when the commit must be confirmed. If that COMMIT
        raises, the transaction's status is read for up to `COMMIT_READ_BACK_LIMIT_S`, and one that
        committed counts as acknowledged, so its lines are written once. Otherwise the COMMIT's
        error is raised and nothing is logged.
        """
        xacts: list[str] = []

        async def run(conn: AsyncConnection) -> Callable[[], T]:
            xact, committed = await write(conn)
            if xact is not None:
                xacts.append(xact)
            return committed

        async def read_back() -> bool:
            return bool(xacts) and await self._transaction_committed(xacts[0], what)

        return await committing(self._transaction(), run, read_back=read_back)

    async def _transaction_committed(self, xact: str, what: str) -> bool:
        """Whether the transaction `xact`, whose COMMIT raised, committed. Also `False` when that is
        still unknown at the limit: a COMMIT that lands later leaves its record with no line
        written.
        """
        landed = await transaction_committed(
            lambda: self._xact_status(xact), what=what, limit_s=COMMIT_READ_BACK_LIMIT_S
        )
        if landed:
            logger.warning("studio store: %s landed with its acknowledgement lost", what)
        return landed

    async def _xact_status(self, xact: str) -> str | None:
        return await xact_status(self._transaction(), xact)

    def evict(self, principal: str, conversation_id: str) -> None:
        """Forget the live state, so that the next request loads the row. The owner of a stream
        whose closing write ended `LOST` or `FAILED` calls it before it releases the
        conversation's lock. No segment counts as held here afterwards.
        """
        entry = self._runtime.get((principal, conversation_id))
        if entry is None:
            return
        entry.state = None
        entry.draft = None
        entry.baseline = {}
        entry.held = None

    async def erase(self, principal: str, conversation_id: str, *, dry_run: bool) -> Erasure:
        """Erase every stored copy of the conversation and this instance's state of it, unless a
        turn is running or a request here has its lock. `principal` names the live state alone.
        """
        entry = self._runtime.get((principal, conversation_id))
        if entry is not None and entry.lock.locked():
            return Erasure.BUSY
        async with entry.lock if entry is not None else nullcontext():
            async with self._transaction() as conn:
                outcome = await erase_rows(
                    conn, conversation_id, time_sql=self._time_sql, dry_run=dry_run
                )
            # With no entry at the start, one found here belongs to a later request.
            if entry is not None and not dry_run and outcome is not Erasure.BUSY:
                self.evict(principal, conversation_id)
        return outcome

    async def drop_lease(
        self, principal: str, conversation_id: str, segment_id: str, *, timeout: float = 5.0
    ) -> None:
        """Clear the stored lease when it is `segment_id`, and write nothing else. It releases a
        claim whose stream never started, so that a retry of the request claims at once.

        It runs to the end even when the caller is cancelled, and raises nothing but that
        cancellation. A clear that cannot land is logged, and the lease then expires.
        """
        await run_to_completion(
            self._drop_lease(principal, conversation_id, segment_id, timeout=timeout)
        )

    async def _drop_lease(
        self, principal: str, conversation_id: str, segment_id: str, *, timeout: float
    ) -> None:
        entry = self._entry(principal, conversation_id)
        try:
            async with asyncio.timeout(timeout), entry.write_lock:
                async with self._transaction() as conn:
                    await conn.execute(
                        text(
                            "UPDATE conversations SET lease_segment_id = NULL, "
                            f"lease_owner = NULL, lease_expires_at = NULL, {STAMP_STOP} "
                            "WHERE principal = :principal "
                            "AND conversation_id = :conversation_id "
                            "AND lease_segment_id = :segment_id"
                        ),
                        {
                            "principal": principal,
                            "conversation_id": conversation_id,
                            "segment_id": segment_id,
                            "minted": wire_id("stop"),
                        },
                    )
                if entry.held == segment_id:
                    entry.held = None
                    entry.baseline[KEY_SEGMENT] = None
                live = entry.state
                if live is not None and live.segment is not None and live.segment.id == segment_id:
                    live.segment = None
        except Exception:
            logger.exception(
                "studio store: conversation %s failed to drop lease %s; it expires by its TTL",
                conversation_id,
                segment_id,
            )

    async def request_cancel(
        self, principal: str, conversation_id: str, *, turn_index: int | None = None
    ) -> bool:
        """Record a Stop on the conversation's live segment, whoever has it. With `turn_index` the
        Stop is live for that turn alone, so a turn begun after it under the same lease runs on.

        Returns `False` when the Stop is not recorded. With `turn_index` a lease on that turn may
        still be live then, so the caller must decide again under the conversation lock.

        Raises:
            TurnMoved: a live segment has a turn other than `turn_index`.
        """
        entry = self._entry(principal, conversation_id)
        live = (
            "WHERE principal = :principal AND conversation_id = :conversation_id "
            "AND lease_segment_id IS NOT NULL "
            f"AND lease_expires_at > {self._time_sql} "
        )
        keys = {"principal": principal, "conversation_id": conversation_id}
        if turn_index is None:
            assign, guard, values = "lease_cancel = true", "", keys
        else:
            assign = "stop_id = :minted, stop_turn = :turn_index"
            guard = f"AND {TURN_INDEX_SQL} = :turn_index "
            values = {**keys, "minted": wire_id("stop"), "turn_index": turn_index}
        update = text(
            f"UPDATE conversations SET {assign} {live}{guard}"
            "RETURNING lease_segment_id, lease_owner, lease_expires_at"
        )
        held_turn = text(f"SELECT {TURN_INDEX_SQL} AS turn_index FROM conversations {live}")
        async with entry.write_lock:
            async with self._transaction() as conn:
                for _ in range(STOP_TURN_ATTEMPTS):
                    row = (await conn.execute(update, values)).first()
                    if row is not None or turn_index is None:
                        break
                    # Each statement reads the newest committed row, so a claim that committed after
                    # the update shows here.
                    held = (await conn.execute(held_turn, keys)).first()
                    if held is None:
                        break
                    if held.turn_index != turn_index:
                        raise TurnMoved(conversation_id, latest=held.turn_index)
            if row is None:
                return False
            self._note_segment(
                entry,
                Segment(
                    id=row.lease_segment_id,
                    owner=row.lease_owner,
                    expires_at=row.lease_expires_at,
                ),
            )
            return True

    async def stop_live(self, principal: str, conversation_id: str) -> bool:
        """Whether a Stop is live for the conversation's turn. The row is locked `FOR SHARE` first,
        so that a lease write in flight commits before the read.
        """
        async with self._transaction() as conn:
            row = (
                await conn.execute(
                    text(
                        f"SELECT {CONVERSATION_COLUMNS}, {self._time_sql} AS db_now "
                        "FROM conversations WHERE principal = :principal "
                        "AND conversation_id = :conversation_id FOR SHARE"
                    ),
                    {"principal": principal, "conversation_id": conversation_id},
                )
            ).first()
            if row is None:
                return False
            lease = row_segment(row)
            live_lease = lease is not None and lease.expires_at > row.db_now
            return (await stop_state(conn, row, lease_live=live_lease)).live

    def claimed_event(self, principal: str, conversation_id: str) -> asyncio.Event:
        """An event set when the next claim save on this instance commits."""
        return self._entry(principal, conversation_id).claimed

    @asynccontextmanager
    async def fenced(
        self, principal: str, conversation_id: str, segment_id: str
    ) -> AsyncGenerator[tuple[AsyncConnection, int]]:
        """A transaction that has the lease row locked `FOR SHARE` for its whole length, so that a
        takeover's claim waits for it. Raises `SegmentLost` when `segment_id` is not the stored
        lease.
        """
        async with self._transaction() as conn:
            pk = (
                await conn.execute(
                    text(
                        "SELECT id FROM conversations WHERE principal = :principal "
                        "AND conversation_id = :conversation_id "
                        "AND lease_segment_id = :segment_id FOR SHARE"
                    ),
                    {
                        "principal": principal,
                        "conversation_id": conversation_id,
                        "segment_id": segment_id,
                    },
                )
            ).scalar_one_or_none()
            if pk is None:
                raise SegmentLost(
                    f"conversation {conversation_id!r} segment {segment_id!r} is not the lease"
                )
            yield conn, pk

    async def card_lineage(
        self,
        principal: str,
        conversation_id: str,
        *,
        component_id: str | None = None,
        frame: tuple[str | None, str | None] | None = None,
    ) -> CardLineage | None:
        """The stored lineage of card `component_id`, else of a card on `frame`. It is one attempt
        with no lock and no retry, so the caller bounds the read and goes on without it. A row
        that does not decode is logged and skipped.

        Raises:
            LookupError: This instance has not loaded the conversation.
        """
        spec_id, content_version = frame if frame is not None else (None, None)
        if component_id is None and (spec_id is None or content_version is None):
            return None
        entry = self._runtime.get((principal, conversation_id))
        if entry is None or entry.pk is None:
            raise LookupError(f"conversation {conversation_id!r} is not loaded here")
        skipped: list[str] = []
        async with self._lineage_engine.begin() as conn:
            while True:
                row = (
                    await conn.execute(
                        SELECT_CARD_LINEAGE,
                        {
                            "pk": entry.pk,
                            "component_id": component_id,
                            "spec_id": spec_id,
                            "content_version": content_version,
                            "skipped": skipped,
                        },
                    )
                ).first()
                if row is None:
                    return None
                try:
                    lineage = lineage_from_json(row.members)
                except CardLineageDecodeError:
                    logger.exception(
                        "studio store: skipping the lineage row of conversation %s "
                        "component_id=%r, which does not decode",
                        conversation_id,
                        row.component_id,
                    )
                    skipped.append(row.component_id)
                    continue
                break
        requested = (row.requested_spec_id, row.requested_content_version)
        return CardLineage(
            component_id=row.component_id,
            frame=(row.spec_id, row.content_version),
            lineage=lineage,
            stat_var_count=row.stat_var_count,
            requested=requested if requested != (None, None) else None,
            warnings=warnings_from_json(row.warnings),
        )

    async def cited_versions(self, principal: str, conversation_id: str) -> list[CitedVersion]:
        entry = self._runtime.get((principal, conversation_id))
        if entry is None or entry.pk is None:
            raise LookupError(f"conversation {conversation_id!r} is not loaded here")
        async with self._engine.connect() as conn:
            rows = await conn.execute(
                SELECT_CITED_VERSIONS, {"pk": entry.pk, "frames": ORCHESTRATOR_FRAMES_KEY}
            )
            return [CitedVersion(**row) for row in rows.mappings()]

    async def run_statuses(
        self, principal: str, conversation_id: str, *, conversation: ConversationState
    ) -> dict[str, RunStatus]:
        """The run ledger's status of each run `conversation`'s plan records await, by run id."""
        awaited = conversation.awaited_runs()
        if not awaited:
            return {}
        stored = await self._stored_statuses(principal, conversation_id, awaited)
        return {
            run_id: RunStatus(status) for run_id, status in stored.items() if status in RunStatus
        }

    async def _stored_statuses(
        self, principal: str, conversation_id: str, run_ids: Iterable[str]
    ) -> dict[str, Any]:
        async with self._engine.connect() as conn:
            rows = await conn.execute(
                text(
                    "SELECT r.run_id, r.record ->> 'status' AS status FROM runs r "
                    "JOIN conversations c ON c.id = r.conversation "
                    "WHERE c.principal = :principal AND c.conversation_id = :conversation_id "
                    "AND r.run_id = ANY(:run_ids)"
                ),
                {
                    "principal": principal,
                    "conversation_id": conversation_id,
                    "run_ids": list(run_ids),
                },
            )
            return {row.run_id: row.status for row in rows}
