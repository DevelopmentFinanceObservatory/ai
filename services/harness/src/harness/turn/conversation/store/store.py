"""`StudioStore`: each conversation's durable state in the harness's own tables.

A conversation is one `conversations` row (defined in
`harness/db/migrations/0001_conversations.sql`) and its per-item rows: closed turns, the digest
entry and write token of each component, and approvals. Every durable field of a
`ConversationState` lives there, which is everything but the identity field `conversation_id`
and the process-local fields `_PROCESS_LOCAL_FIELDS` and
`harness.turn.conversation.draft.PROCESS_LOCAL` name, so any instance can load a
conversation and continue it. The store keeps only runtime objects and each instance's own live
`ConversationState` in process, like `harness.cards.frames.provenance.ProvenanceStore`.

The row's column groups each have their own writer, so writers that touch
different groups never conflict:

- `save` writes the turn state compare-and-swapped on the row's `version`
  (`ConversationStale` when another instance moved it, or holds a live
  lease).
- `close_segment` is a stream's closing write: fenced on the segment, it
  stores the turn state and clears the lease, and closes the turn
  `cancelled`, record and cursor, when a Stop is live for it, in one
  transaction.
- `load` records a turn whose cursor closed while its record stayed open,
  with the error its stream told the client (`closed_turn_error`),
  compare-and-swapped on `version` and only while no lease is live.
- `change_canvas` is a write fenced on the segment (`SegmentLost` when
  another instance holds the lease) with a card change applied: each card
  the turn lands, holds, swaps, revises or removes commits with its canvas
  block, every other changed durable field and a drawn card's frame lineage
  (`conversation_card_lineage`, read back by `card_lineage`) in one
  transaction, fenced on the segment.
- `mutate_composition` writes the canvas column alone for each
  `/composition` edit, unfenced, and leaves `version` alone.
- `renew` and `request_cancel` each update the lease columns with a
  conditional statement and leave `version` alone. `request_cancel` sets
  the boolean `lease_cancel`, as does any writer that knows only that flag,
  or, given the turn the Stop is for, records the Stop itself, running its
  update again when a lease on that turn goes live between statements.

A Stop names a turn. The next write of the lease columns after a
`request_cancel` that set the flag (a renewal, a claim save, a closing
write, a dropped lease) clears `lease_cancel` and records the Stop as a
fresh `stop_id` naming the row's turn index as stored before that write
(`stop_turn`), in the same statement. A `request_cancel` given a turn index
writes `stop_id` and `stop_turn` at once, and only while the row's turn
index is that turn. Whether a Stop is live for the row's turn is one predicate
(`StopState.live`). Every reader locks the row first and reads the turn's
cursor in a later statement, so it sees every write committed before its
lock. Closing the turn ends its Stop, whatever the status, and no write marks
a Stop read. A claim save that starts or resumes work refuses while a Stop is
live (`StopPending`), so the turn index does not move past a live Stop. A
Stop naming a turn that lands on a lease claimed for the next turn is acted
on by the save that begins that turn, which closes the named turn
`cancelled` (`stop_names_turn`).

Every canvas writer holds the row lock, so each applies its change to the
canvas as stored. Lease expiry is compared against the database's clock in
SQL, so instances whose clocks disagree agree on when a lease lapses.

Each write is one transaction. The writes a live stream makes between its
renewals (`change_canvas`) retry a transient database fault
until the lease's deadline (`StudioStore.lease_deadline`), then raise
`DatabaseUnavailable`. The other writes do not retry. The run ledger
(`harness.turn.ledger`) writes inside `fenced`.

Each write that commits a turn's close writes the turn's `studio.turn` log
line (`harness.turn.conversation.usage.TURN_LOG_EVENT`) and its `turn` outcome
observation (`common.telemetry.tracing.record_turn_outcome`), in the task that
commits it, once the commit returns (`committed_lines`): `close_segment`'s
closing write, a `/turn` claim save that closes the turn left open as
`abandoned`, a `/cancel` save that closes a paused turn `cancelled`, and
`load`'s record of a turn whose cursor closed. A close is a turn record the
row did not hold before the write, read against this instance's baseline,
the row as its last read or write left it, so a turn writes one close line.
A write that carries a line and whose COMMIT raises is confirmed by its
own transaction's status (`StudioStore._committing_lines`): one that
committed writes its lines and returns as one that was acknowledged, and
any other writes none. A canvas write's retry that finds it landed writes
its lines (`_resolve_canvas_writes`). A pause is the turn's cursor write, so
its line comes from that commit (`harness.turn.store.TurnStore.pause`).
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
from collections import OrderedDict
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Iterable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import islice
from typing import Any
from weakref import WeakValueDictionary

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

# This process's id, carried on every segment it claims for logs only.
# Fencing compares segment ids.
_OWNER_ID = uuid.uuid4().hex[:12]

# The seconds a load waits for the imports and describes converting a conversation
# (`StudioStore._convert`) before it refuses the request as retryable. Each dataset takes
# an import, then a describe, and `convert.CONVERSATION_CONCURRENCY` of a conversation's
# calls run at once, so a large history can pass the bound. The currencies read beside
# them never do: they hold a conversion up to `convert.CURRENCY_OFFER_DEADLINE_S` at most.
CONVERSION_DEADLINE_S = 30.0

# Identity and the process-local runtime objects, which `serialize_durable`
# and `apply_delta` skip. The open turn's own are `PROCESS_LOCAL`.
_PROCESS_LOCAL_FIELDS = frozenset({"conversation_id", "lock", "renew_now"})


def _undeclared_fields() -> list[str]:
    """The fields of `ConversationState` and of its `TurnDraft` (`turn.<field>`)
    that are neither stored (`stored_fields`) nor process-local, which a reload
    would reset to their defaults; those declared as both; and the names
    declared that are no such field."""
    fields = {f.name for f in dataclasses.fields(ConversationState) if f.name != "turn"} | {
        f"turn.{f.name}" for f in dataclasses.fields(TurnDraft)
    }
    stored = stored_fields()
    local = _PROCESS_LOCAL_FIELDS | {f"turn.{name}" for name in PROCESS_LOCAL}
    return sorted((fields ^ (stored | local)) | (stored & local))


# Checked at import, so a field added to either class without a place in one
# of the lists stops every start and every test.
if _undeclared := _undeclared_fields():
    raise RuntimeError(f"fields not declared once as stored or process-local: {_undeclared}")

# Frame numbers a segment's claim reserves (`StudioStore.claim_segment`),
# more than any segment sends, so a stream numbers its frames with no write
# of its own and a takeover starts past every number the stream it takes
# over could have sent. A segment that died unsaved leaves a gap of up to
# this many in `seq`, which no client reads.
SEQ_BLOCK = 2**20
# How long before its lease lapses an instance stops trusting it holds the
# conversation. The heartbeat gives up renewing and writes stop retrying then
# (`StudioStore.lease_deadline`).
LEASE_MARGIN_S = 10
# The longest a write that carries a turn line reads the status of a
# transaction whose COMMIT raised (`_committing_lines`).
COMMIT_READ_BACK_LIMIT_S = 5.0


async def _named[T](
    principal: str, conversation_id: str, end_caller: str | None, work: Awaitable[T]
) -> T:
    """`work`, awaited with `principal`'s `conversation_id` named as the current
    conversation and its caller, and `end_caller` as the caller it serves. Run as its
    own task, the names stay in the task's copy of the context."""
    current_conversation_id.set(ledger_conversation_id(principal, conversation_id))
    current_conversation_key.set((principal, conversation_id))
    set_supplied_caller(current_conversation_caller())
    set_supplied_end_caller(end_caller)
    return await work


# How many conversations an instance keeps live once no request or stream uses them.
IDLE_CONVERSATIONS_KEPT = 64


class _EntryLock(asyncio.Lock):
    """A lock of `entry`, which it keeps alive: whoever holds or awaits it and whoever
    asks for the conversation's lock meanwhile find the same entry."""

    def __init__(self, entry: _RuntimeEntry) -> None:
        super().__init__()
        self._entry = entry


@dataclass(eq=False)
class _RuntimeEntry:
    """The process-local anchor for one (principal, conversation_id).

    `lock` serialises same-instance requests before any stored data exists,
    including the pair racing to create a new conversation. `pk` and
    `version` are the conversation's row id and the turn-state version this
    instance last read or wrote; `save` compares `version`. `read_at` is the
    database clock's reading (`time_sql`) when the row was last read, which
    `claim_segment` compares the loaded lease against, and `read_stamp` this
    instance's own clock just before that read. `lease_stamp` is this
    instance's clock just before the read or renewal that set the held
    lease's expiry: the start of the save that wrote the claim, then each
    renewal's start, the anchor of `StudioStore.lease_deadline`. `held` is the segment
    this instance claimed and has not yet released, the one lease its own
    saves may write under. `seq_reserved` is the stored end of the frame
    numbers reserved for the conversation's segments (`claim_segment`),
    and `claimed_reserved` the end a claim not yet saved reserves. `state`
    is the `ConversationState` this instance keeps live between requests;
    `load` refreshes its durable fields in place, so `lock` and `renew_now`
    keep their identity across a reload.
    `draft` is the working copy a request's claim is built on (`draft`) and
    the live state as it stood when the copy was taken. `baseline` is the
    last durable snapshot known stored, the reference a save diffs against.
    `composition_lock` serialises same-instance `/composition` calls on the
    shared `state` object, separate from `lock` since a canvas edit must
    land while a turn streams. `write_lock` serialises this instance's own
    writes on the conversation, so two of them never interleave their
    `state`/`baseline` updates. `canvas_pending` holds the canvas writes
    whose attempt raised once it had queued its write, so their commit is
    unknown; the next fenced write (`_fenced_save`) or closing write
    (`close_segment`) resolves them.
    """

    lock: asyncio.Lock = field(init=False)
    composition_lock: asyncio.Lock = field(init=False)
    write_lock: asyncio.Lock = field(init=False)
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

    def __post_init__(self) -> None:
        self.lock = _EntryLock(self)
        self.composition_lock = _EntryLock(self)
        self.write_lock = _EntryLock(self)

    def idle(self) -> bool:
        """Whether no request or stream of this instance is using the live state. Each holds
        a lock while it does, and a segment in `held` past them is one whose lease could not
        be dropped, which lapses by itself."""
        return not any(
            lock.locked() for lock in (self.lock, self.composition_lock, self.write_lock)
        )

    def forget(self) -> None:
        """Drop the live state, which the next `load` reads from the row again."""
        self.state = None
        self.draft = None
        self.baseline = {}
        self.held = None


class StudioStore:
    """Conversation state, keyed (principal, conversation_id), stored in the
    harness's tables over `engine` (module docstring).

    `claim_segment`/`renew`/`request_cancel` are the segment
    lease API: together they keep at most one instance streaming a
    conversation at a time.

    Lease expiry is decided on the database's clock: `time_sql` is the SQL
    expression every lease statement reads the time from, epoch seconds,
    `extract(epoch FROM now())` by default. A test passes an expression it
    can move. `clock` is the instance's own `time.time`-shaped clock, which
    stamps run records (`harness.turn.ledger`) and times the lease deadline
    (`lease_deadline`) the heartbeat and retried writes stop at, both local
    measurements.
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
        # Card lineage reads run over their own pool
        # (`harness.db.engine.DatabaseHandle.lineage_engine`); a test store
        # passes none and reads over `engine`.
        self._lineage_engine = lineage_engine or engine
        # Every entry in use, and the ones `_recent` keeps. A conversation's live state can
        # be hundreds of kilobytes, so past `IDLE_CONVERSATIONS_KEPT` the ones used longest
        # ago are forgotten as soon as they are idle (`_entry`).
        self._runtime: WeakValueDictionary[tuple[str, str], _RuntimeEntry] = WeakValueDictionary()
        self._recent: OrderedDict[tuple[str, str], _RuntimeEntry] = OrderedDict()
        self._clock = clock
        self._time_sql = time_sql
        # Each read of the row carries the database clock's reading with it.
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
        """The engine the conversations are stored over; the run ledger
        reads its rows through it."""
        return self._engine

    def now(self) -> float:
        """The instance clock's current reading, for local measurements
        (run record stamps, the lease deadline). Lease expiry is never
        compared against it."""
        return self._clock()

    def current(self, principal: str, conversation_id: str) -> ConversationState | None:
        """This instance's live `ConversationState` for `(principal, conversation_id)`,
        if `create` or `load` has already read one, with
        no database access. The held-in-process accessor `make_recall_part`
        and the recorder read a conversation's in-flight durable state
        through."""
        entry = self._runtime.get((principal, conversation_id))
        return entry.state if entry is not None else None

    def draft(self, principal: str, conversation_id: str) -> ConversationState:
        """A working copy of this instance's live state, for the changes a
        request makes before its claim save (a turn begun, an answer marked,
        a segment claimed). `save` given the copy swaps what it changed into
        the live state once the write commits; until then, and on any exit
        that saves nothing (`drop_draft`), the live state stays as loaded.
        The copy is one level deep (`shallow_copy`), with each pending
        interrupt copied too, since an answer is marked on its entry."""
        entry = self._runtime[(principal, conversation_id)]
        assert entry.state is not None
        work = shallow_copy(entry.state)
        work.pending = {key: copy.copy(pending) for key, pending in work.pending.items()}
        entry.draft = (work, shallow_copy(entry.state))
        return work

    def drop_draft(self, principal: str, conversation_id: str) -> None:
        """Give up the working copy `draft` handed out, its claim unsaved."""
        entry = self._runtime.get((principal, conversation_id))
        if entry is None or entry.draft is None:
            return
        entry.draft = None
        entry.claimed_reserved = None

    def lease_deadline(self, principal: str, conversation_id: str) -> float:
        """When, on this instance's clock (`now`), it stops trusting that it
        still holds the lease it claimed on `conversation_id`. That is
        `LEASE_MARGIN_S` before the lease would lapse, counted from just
        before the read or renewal that set its expiry. The heartbeat ends
        the stream there when renewals keep failing, and a write that keeps
        failing stops retrying there (`_retrying`)."""
        return self._lease_deadline(self._entry(principal, conversation_id))

    def _lease_deadline(self, entry: _RuntimeEntry) -> float:
        return entry.lease_stamp + SEGMENT_TTL_S - LEASE_MARGIN_S

    def lock_for(self, principal: str, conversation_id: str) -> asyncio.Lock:
        """This (principal, conversation_id) pair's lock, creating its
        runtime entry on first use. Callers acquire it before `load` or
        `create` touch any durable state, so ownership settles while the
        request handler still controls the response."""
        return self._entry(principal, conversation_id).lock

    def composition_lock_for(self, principal: str, conversation_id: str) -> asyncio.Lock:
        """This (principal, conversation_id) pair's composition lock,
        creating its runtime entry on first use. `/composition` serialises
        same-instance calls on this lock, separate from `lock_for`'s turn
        lock, so a canvas edit can land while a turn streams."""
        return self._entry(principal, conversation_id).composition_lock

    def _entry(self, principal: str, conversation_id: str) -> _RuntimeEntry:
        key = (principal, conversation_id)
        entry = self._runtime.get(key)
        if entry is None:
            entry = self._runtime[key] = _RuntimeEntry()
        self._recent[key] = entry
        self._recent.move_to_end(key)
        if (over := len(self._recent) - IDLE_CONVERSATIONS_KEPT) > 0:
            for old_key, old in list(islice(self._recent.items(), over)):
                if old.idle():
                    old.forget()
                    del self._recent[old_key]
        return entry

    def _transaction(self) -> AbstractAsyncContextManager[AsyncConnection]:
        """One read-committed transaction. Every write goes through here."""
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
        """Write `delta` to the turn state, the canvas, the lease and the item
        rows, and `seq_reserved` when given, and return the row's new version
        and lease expiry (`write_delta`). With `claim`, the segment `delta`
        carries expires `SEGMENT_TTL_S` past the database clock's reading at
        this write, and the canvas write ids recorded under earlier leases
        (`CanvasWrite`) are cleared."""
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
        """Write the canvas column alone. It does not move the turn state's
        version."""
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
        """Insert `conversation_id`'s row. This is the only path that creates
        one (`/turn` on a conversation absent from `load`). Raises
        `ConversationExists` when another instance inserted it first, a race
        the caller must answer for."""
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
        """The conversation's row, with the database clock's reading as
        `db_now`, its flat durable keys, the cursor of its turn when that
        cursor and the turn's record disagree on whether the turn is closed,
        and the status of the turn's cursor with the interrupt id of the
        pause it holds, `None` when the turn has no cursor, read in one
        snapshot. None when no row holds it."""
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
        """Reload `conversation_id`'s durable fields. `None` when the store
        does not hold the conversation. An open turn's spec blocks are left
        empty: its cursor holds them (`harness.turn.store.TurnStore.specs`),
        and whoever carries the turn on reads them there.

        The turn's cursor is the authority on whether the turn is closed. A
        load that finds the cursor closed and the conversation's record of
        the turn open, with no live lease on the row, records the turn
        (`_record_closed_turn`) before it returns. A stream sends its ending
        frame only once its closing write (`close_segment`) commits, so that
        state means the closing write failed, and the client was told what
        `harness.studio.stream.stream.ending` sends for a failed close, or the
        instance died and the client was told nothing. Without the repair
        the next turn would record the turn `abandoned`. While a lease is
        live its holder records the turn.

        The read and the copy into the live state run under this instance's
        write lock, so no write of this instance, a lease claim say, commits
        between them and is then overwritten by the row as read before it.

        A conversation stored before Studio read `/v2` datasets is converted first
        (`_convert`), and one that could not be is served to no request. A Stop
        loads with `convert` false: closing a turn reads and writes no dataset, so it
        runs on the conversation as stored, which stays unconverted for the next load.
        `end_caller` is the caller the request serves, when it carries one, which the
        conversion's dfo-apis calls name beside the conversation's own.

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
        """`conversation_id` as its row stands, for a read that changes
        nothing but a conversion: no lock, no lease, and this instance's live state left as
        it is, so a stream running here keeps its own. `None` when the store
        does not hold the conversation.

        A turn whose cursor closed with its record left open and no lease
        live is shown recorded as `load` would record it
        (`_record_closed_turn`), and an unrecorded turn with no cursor and no
        lease live, an Edit Card turn whose closing write failed or a turn
        claimed and never opened, is shown recorded `abandoned`, as the next
        turn records it (`ConversationState.begin_turn`). Both are on the
        copy alone: nothing is written.

        A conversation stored before Studio read `/v2` datasets is converted
        first, as `load` converts it (`_convert`), so no read serves its
        version 1 records. `end_caller` is as `load` takes it.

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
        """`load`'s read and copy. The caller holds the write lock."""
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
            # Specs the turn noted after its last save, during a pause, say,
            # are this process's alone. A turn this instance holds keeps them,
            # and its next save stores them.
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
        """Convert conversation `pk`'s records to `/v2` datasets, stamp them and move its
        price decisions' keys (`convert_conversation`): the rows read with no lock, the
        imports and describes asked with no connection or lock held, and the write made
        in one transaction under its row lock, once the rows are as read. A
        conversation another load converted meanwhile is found stamped, and one gone
        meanwhile is left to the reread. The imports and describes are bounded by
        `CONVERSION_DEADLINE_S`.

        Every import and describe names the conversation's caller, and `end_caller`
        when the request carries one (`common.service.caller.vouched_caller_headers`):
        the conversion runs in a task whose context names `principal`'s
        `conversation_id` and `end_caller`, so it names them whichever request loads
        the conversation and leaves the request's own context as it was.

        Raises:
            ConversionPendingError: If the conversion failed for a reason a later
                load can mend (an import or describe that failed or ran past the
                deadline, a live lease, a conversation that kept changing, the
                database), retryable, or its keys collide, not retryable. The load
                serves no unconverted conversation.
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
        """Record the turn `cursor`, closed, as the client was told it ended:
        on a copy of `durable`, the conversation as read at `version`, keep
        the records the cursor's state holds (`keep_turn_records`) and close
        the record with `closed_turn_error`'s error and no reply, then store
        the change. One transaction under the row lock, compare-and-swapped
        on `version` and refused while a lease is live, so a writer that
        moved the row since the read wins and this records nothing. The
        write that stores the record writes the turn's line and `turn`
        outcome once it commits (`committed_lines`), a COMMIT that raised
        and whose transaction committed included (`_committing_lines`).
        Returns the copy and the row's new version, `None` when it recorded
        nothing."""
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
        """Close the cursor of a turn whose record committed while the
        cursor stayed open, with the status the record states and the
        record's code as its error (`record_status`, `recorded_close_error`).
        Every write that commits a record closes the cursor in the same
        transaction; this closes any cursor still found open under a record.
        One transaction under the row lock, refused when the row moved past
        `version` or a lease on it is live, so a writer since the read wins. A cursor that moved
        since the read is left as it stands."""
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
        """Whether the lease on the conversation's loaded state was live at
        the database clock's reading taken with the load, as
        `claim_segment` judges it. `load` must have run first."""
        entry = self._runtime[(principal, conversation_id)]
        live = entry.state.segment if entry.state is not None else None
        return live is not None and live.expires_at > entry.read_at

    def claim_segment(
        self, principal: str, conversation_id: str, state: ConversationState | None = None
    ) -> str:
        """Claim a fresh segment on `state`, a working copy from `draft`, or
        else on the live state already loaded on this instance (`create` or
        `load` must have run first). Raises
        `SegmentBusy` when the loaded lease had not lapsed by the database
        clock's reading taken with the load. Otherwise writes a fresh segment
        into that state and returns its id. The expiry it holds,
        `SEGMENT_TTL_S` after that reading, stands until the claim save
        writes the stored one, `SEGMENT_TTL_S` after the database clock's
        reading at that write, so time spent between the load and the save
        does not come off the lease.

        The claim also reserves the segment's frame numbers, one block of
        `SEQ_BLOCK`, and starts the state's `seq` there. For a turn
        `begin_turn` just opened the block runs from `0` to `SEQ_BLOCK`.
        Otherwise it starts after every number reserved before, so each
        number a stream resuming the turn sends is new to the client.

        Does no I/O. The caller's own claim save (the `/turn` claim or the
        `/interrupt` save) persists it, and refuses it when the stored lease
        is live by then."""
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
        """Claim the conversation's lease for a new turn and write the lease
        alone, under the row lock, emptying the canvas write ids recorded
        under earlier leases (`CanvasWrite`). The turn state, its version and the frame
        numbers reserved are left as stored, so a lapsed segment that wrote
        them since this instance's `load` does not refuse the claim, and a
        request that fails after the claim leaves the open turn's
        reservation as it was. The save that opens the turn reserves its
        frame numbers (`save`'s `seq_reserved`). Once the claim commits, the
        lapsed segment's writes are fenced out: its cursor writes on the
        lease id (`harness.turn.store`), its saves on the live lease this
        claim holds. The caller loads the conversation afresh before it
        begins the turn.

        `segment_id` is the lease's id, minted here when not given, so a
        caller that names it can drop the lease of a claim whose COMMIT may
        have landed though the call raised. `after_turn`, when given, is the
        turn the new one must follow: the claim is refused when the row's
        turn index, read under the row lock that orders every claim, is
        another. The COMMIT and the bookkeeping
        after it run in one task to the end (`harness.db.commit.committing`),
        so a cancel of the caller during the COMMIT lands the claim with the
        live state holding its segment.

        Raises:
            SegmentBusy: the loaded lease had not lapsed by the database
                clock's reading taken with the load.
            ConversationStale: a lease another segment holds is live on the
                row as locked.
            StopPending: a Stop is live for the conversation's open turn
                (`StopState.live`).
            TurnMoved: the row's turn index is not `after_turn`.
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
                # Read now: the live state may have been evicted and loaded
                # afresh while the claim waited for the write lock.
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
        """Write this instance's changed durable fields, compare-and-swapped
        on the turn state's version. Given `state`, the working copy `draft`
        handed out, the fields are the copy's, and once the write commits
        each field the copy changed is assigned to the live state, which
        stays as it was when the write fails. Only the keys whose serialised
        value changed since the last load or save on this instance are
        written, and a save with nothing changed writes nothing.

        Raises `ConversationStale` when another instance's claim, save or
        card write moved the version since this instance last read or wrote
        it, or when the stored lease is live on the database clock and is
        neither the segment this save claims nor the one this instance
        holds: a claim over a live lease (a renewal does not move the
        version, so the lease is compared itself), and a lease-less save
        while another instance streams, whose turn state that stream alone
        writes. A renewal, a cancel, a canvas edit or a run-ledger write does
        not move the version. A save that persists `claim_segment`'s claim
        also stores the frame numbers it reserved. Only a claim save, or one
        given `seq_reserved`, moves them, so the end the claim read with its
        load is the stored one.

        Raises `StopPending` when the save persists a claim and a Stop is live
        for the conversation's turn as the locked row and its cursor stand
        (`StopState.live`), unless `stopping`: the claim then acts on the
        Stop, closing the turn `cancelled`.

        `alongside`, when given, runs on the save's connection and in its
        transaction, with the conversation's row id, once the row is locked
        and the checks above passed and before the fields are written: what
        it writes commits with the save or not at all, and anything it raises
        rolls the save back and propagates. It may change the durable fields
        of the state being saved, the segment excepted, and the save writes
        what it changed. It runs even when no field
        changed. The interrupt route admits an approved plan's run through it
        (`harness.turn.ledger.StudioRunLedger.admit_with_approval`) and names the run on
        the pending interrupt.

        `seq_reserved`, when given, is the end of the frame numbers the save
        reserves, written with the fields it changes: `/turn`'s save that opens a turn on a
        lease `claim_turn_lease` claimed reserves the new turn's `0` to
        `SEQ_BLOCK`.

        A save that persists `claim_segment`'s claim writes its expiry as
        `SEGMENT_TTL_S` past the database clock's reading at the write and
        sets the state's segment to the expiry stored, and the lease deadline
        (`lease_deadline`) counts from the save's start.

        The write writes the `TURN_LOG_EVENT` line and `turn` outcome of each
        turn close it commits (`committed_lines`), the abandoned turn a
        `/turn` claim save closes and a turn `/cancel` closes among them, in
        the task that commits it, and starts their export without waiting
        for it (`start_telemetry_flush`), so a claim save adds no export time
        before its stream's first frame. Returns whether it wrote a line; a
        route that ends with no stream awaits `flush_telemetry` itself when
        it did. The commit and everything after it run in one task to the
        end (`harness.db.commit.committing`), so a cancel of the caller cannot
        land the write without its bookkeeping and lines. A cancel before
        the commit rolls the write back. A save that closes a turn and whose
        COMMIT raises is confirmed by its transaction's status
        (`_committing_lines`), and one that committed returns as one that was
        acknowledged.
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
            # A segment `claim_segment` claimed, which reserved its frame
            # numbers; its expiry is set at the write.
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
                    # The lines first: they hold for the committed write
                    # whatever the bookkeeping below does.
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
        """Assign each field the working copy `state` changed since `draft`
        took it to the live state, once its save committed. Nothing when
        `state` is the live state itself."""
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
        """`/composition`'s canvas write, unfenced, since a user's edit lands
        whoever streams the conversation. One transaction locks the
        conversation's row, reads its stored canvas and the digest entries
        (`conversation_components`) of the components `component_ids`
        names, none when it names none, hands both to `mutate`, and writes
        what `mutate` returns. Every other canvas write, from this instance or
        another, waits on the row lock, so each change applies to the canvas
        as stored and none is lost. The canvas has its own column and this
        write does not move the turn state's version. It reads nothing of
        this instance's live state, which a stream may be changing, so it
        needs no `load`.

        `mutate` returning the manifest it was handed (a no-op) or a
        `JSONResponse` (a refusal) writes nothing and returns it. Any other
        manifest is written and returned. Returns None, and calls nothing,
        when the store does not hold the conversation. This instance's live
        state, when it holds one, takes the canvas read or written unless it
        already holds a later revision.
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
        """The write of a card change the turn makes: each card it lands,
        holds, swaps, revises or removes. A write of the whole
        conversation, fenced on the segment the live state holds, with
        `change` applied: the canvas `change` produces and every durable
        field `change` changed commit in one transaction (`_fenced_save`),
        so a stored card always has its digest entry, write token and turn
        line beside it. No other field is written, so a write the turn's
        drive makes (`harness.turn.conversation.store.live.make_remove_cards`) commits
        nothing the stream's owner has changed. `lineage`, the drawn card's
        frame lineage, is serialised before the row lock is taken and commits
        in the same transaction, once per card, when `landed` says from what
        `change` returned that it wrote the card's block: a held card, or a
        revise whose block is gone, stores none. A lineage that cannot be
        stored leaves the card to land without it (`card_lineage_row`,
        `insert_card_lineage`).

        Raises `SegmentLost` and writes nothing when the stored lease is not
        that segment, so a stream another instance took over lands no card.
        Otherwise `change` runs on a copy of the live state whose canvas is
        the canvas as stored. It must replace what it changes (a digest
        entry included) and must not mutate it in place, since the copy is
        one level deep. The fields `change` changed are assigned to the live
        state only once the write has committed, so a write that fails
        leaves the live state as it was. A transient database fault is
        retried until the lease's deadline (`_retrying`). The call's write id
        (`CanvasWrite`), kept across its retries, commits with the write, so
        a retry after a commit whose acknowledgement was lost applies
        `change` no second time and returns what the attempt that committed
        returned. Returns what `change` returns.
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
        """Run `attempt`, a write fenced on the live segment, retrying a
        transient database fault (`harness.pipeline.surface.tool_surface.transient`, the
        harness's one fault classifier) with backoff until the lease's
        deadline (`lease_deadline`), then raising `DatabaseUnavailable` from
        the last fault. By then another instance may claim the conversation,
        though none has. Each retry sleeps with no lock held, so the
        heartbeat's renewal does not queue behind it. An attempt whose commit
        landed but whose acknowledgement was lost is retried as well, so
        every attempt must leave the stored row as one attempt would."""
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
        """`change_canvas`'s one write. Under the row lock
        and fenced on `segment_id`, run `change` on a one-level copy of the live
        state holding the canvas as stored, then write the copy's canvas when
        `change` replaced it, and the durable keys below whose value differs
        from `entry.baseline`, and `lineage_row` when given and `landed` holds
        for what `change` returned, in one transaction.
        Once it commits, record the
        written keys in the baseline and the version, and assign the canvas
        read back and each field `change` changed to the live state.

        The durable keys are those `change` changed on the copy. A field the
        stream's owner changed since the last write waits for the owner's
        own write, whichever task makes this one. A field the live stream changes
        during the write keeps its new value, which differs from the
        baseline and goes out with a later write.

        Given `write`, a canvas change's (`change_canvas`), the write also
        records `write.id` in the row's `canvas_writes`. The attempt's copy,
        changed keys and result are kept on `write`, and `write` is queued on
        `entry.canvas_pending` before the commit and taken off once the
        commit is acknowledged. Every fenced write first resolves the
        pending ones from the locked row (`_resolve_canvas_writes`), before
        it copies the live state, so no write builds on a live state that
        lacks a commit whose acknowledgement was lost. A `write` resolved as
        landed returns its kept result, and `change` does not run again. A
        claim empties `canvas_writes`, so an id found there is this
        lease's.

        The write writes the `TURN_LOG_EVENT` line and `turn` outcome of each
        turn close it commits (`committed_lines`), and a write found landed
        by `_resolve_canvas_writes` writes those of its attempt, which never
        reached them. The commit and everything after it run in one task to
        the end (`harness.db.commit.committing`), so a cancel of the caller
        cannot land the write without its bookkeeping and lines. A cancel
        before the commit rolls the write back."""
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
                    # The lines first: they hold for the committed write
                    # whatever the bookkeeping below does.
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
        """Settle each write on `entry.canvas_pending` against `row`, the
        conversation's row as locked by the caller (`_fenced_save`,
        `_close_segment`), and take it off the list once settled. A fault
        while reading the row's items raises before any write is settled or
        the live state touched, and the fault fails the calling write: a
        fenced write raises, and the closing write ends `FAILED`, whose
        owner evicts the entry so the next claim reloads from the row.
        Returns whether any write landed.

        A write whose id the row's `canvas_writes` holds committed. The row
        holds that commit and every later one, so the live state reloads
        from it the durable keys the write's `change` changed, the baseline
        reloads the keys the write wrote, the version and the canvas are the
        row's, and the write is marked `landed`. A process-local field
        `change` set (`TurnDraft.removal_unreported`) is set on the
        live state. A write whose id the row lacks did not commit: it is
        dropped, and its call's retry runs `change` again on a fresh copy.
        Each landed write's attempt raised before it wrote the lines of the
        turn closes it committed (`committed_lines`), so they are written
        here, once it is known to have landed."""
        landed = [write for write in entry.canvas_pending if write.id in row.canvas_writes]
        flat: dict[str, Any] = {}
        if landed:
            flat = row_flat(row)
            for prefix, items in ITEM_TABLES.items():
                for ident, value in await conn.execute(items.select(), {"pk": row.id}):
                    flat[f"{prefix}{ident}"] = value
        # No await from here on: a write leaves the pending list only once
        # it is settled, so a fault above leaves every write pending.
        for write in landed:
            assert write.work is not None and write.base is not None
            logger.info(
                "studio store: conversation %s canvas write %s was saved by an attempt "
                "whose acknowledgement was lost",
                state.conversation_id,
                write.id,
            )
            before = serialize_durable(write.base)
            # In the order the write produced them, so new per-item keys
            # land in the live state in that order.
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
        """Push `segment_id`'s expiry to `SEGMENT_TTL_S` past the database
        clock's reading in one conditional update of the lease columns, which
        never disturbs whatever the live stream is doing to `entry.state` and
        never writes the rest of the conversation.

        `Renewal.held` is `False` when the stored segment is no longer
        `segment_id` (another instance took over after this one's TTL
        lapsed), and the caller ends the stream fatally. Otherwise
        `Renewal.stop_id` is the Stop live for the lease's turn
        (`StopState.live`), read after the update locked the row. A set
        `lease_cancel` is recorded as a fresh id naming the row's turn index
        in the same update (`STAMP_STOP`). The renewal marks nothing read,
        so later renewals report the same Stop until its turn closes or a
        pause write records it taken (`harness.turn.store.TurnStore.pause`).
        A database error propagates, as does a `TimeoutError` when the renewal
        takes longer than `timeout`. The caller's own heartbeat decides how
        long to keep trying.

        Runs to the end even when the caller is cancelled
        (`run_to_completion`), since the heartbeat that calls it is
        cancelled whenever its stream ends.
        """
        return await run_to_completion(
            self._renew(principal, conversation_id, segment_id, timeout=timeout)
        )

    async def _renew(
        self, principal: str, conversation_id: str, segment_id: str, *, timeout: float
    ) -> Renewal:
        """`renew`'s write, run as its own task."""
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
        """Record a lease write in this instance's baseline, and in its live
        state when that still holds the same segment."""
        entry.baseline[KEY_SEGMENT] = serialize_segment(segment)
        live = entry.state
        if live is not None and live.segment is not None and live.segment.id == segment.id:
            live.segment = segment

    async def close_segment(
        self, principal: str, conversation_id: str, segment_id: str, *, timeout: float = 5.0
    ) -> SegmentClose:
        """The closing write of the stream that holds `segment_id`: one
        transaction, under the row lock and fenced on `segment_id`, that
        stores this instance's changed durable fields (the turn's record,
        the pending interrupts and `seq_next` among them) and clears the
        lease. The canvas is read back from the row, as `change_canvas` reads
        it, since every card commits as it lands. Before it copies the live
        state, it settles the canvas writes whose acknowledgement was lost
        from the locked row (`_resolve_canvas_writes`), as every fenced write
        does, and folds a landed card's turn line into a record the stream
        built without it (`refold_turn_cards`).

        When a Stop is live for the open turn as the locked row and its
        cursor stand (`StopState.live`, with this segment's own lease
        counted live), the same transaction closes the turn `cancelled`. The
        cursor closes through `harness.turn.store.finish_on`, which ends the
        conversation's unfinished runs. The record keeps the cursor's
        records and clears the pending interrupts, so no answer reaches
        them. A turn with no cursor, an Edit Card's, is open while its
        record is, and a Stop on the lease closes its record the same way. A
        record the stream's own close already wrote on a failure, its cursor
        still open, is recorded `cancelled` in its place, so record, cursor
        and stream agree. A Stop that commits after this transaction finds
        no live lease, and `/cancel` takes it under the conversation lock.

        Returns how the write ended (`SegmentClose`). It makes one attempt
        and raises nothing. `timeout` bounds the attempt up to its COMMIT,
        the wait for this instance's write lock included. The COMMIT and the
        work owed to it run to their end (`harness.db.commit.committing`),
        bounded by the connection's `command_timeout`
        (`harness.db.engine.COMMAND_TIMEOUT_S`, 90 s), so a COMMIT that lands
        after the timeout returns as committed. A COMMIT that raises is read
        back in the same task, whatever the timeout, for up to
        `COMMIT_READ_BACK_LIMIT_S` (5 s, `_committing_lines`): when its
        transaction committed, the write landed with its acknowledgement
        lost, and its lines and bookkeeping run then, with no second write.
        The caller waits for that task, so its wait is `timeout` up to the
        COMMIT, then the COMMIT and any read back. Any other failure is logged and
        returned as `FAILED`, and the lease then lapses by its TTL. A COMMIT
        the server finishes after the read back gave up leaves its record in
        the row with no line written. The write settles the
        pending canvas writes under the row lock and rebuilds the record's
        cards from the row's items. A fault reading those items fails the
        closing write. After `LOST` or `FAILED` the live state may hold what
        was not stored, so the caller evicts it (`evict`) and the next claim
        reloads from the row. Either way this instance stops counting
        `segment_id` as held.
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
                # The commit landed after the timeout: the write stands, and
                # so do its lines.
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
        """`close_segment`'s transaction. The caller holds the write lock.
        The commit and what follows it run to the end
        (`harness.db.commit.committing`), and once it commits the result is
        put on `landed` first, for a caller whose timeout cut in during the
        commit. A COMMIT that raises is read back in the same task, by the
        write's own transaction id (`_committing_lines`), and one that
        landed runs the work owed to its commit as one that returned does.
        Bookkeeping that raises after the commit is logged and drops the
        live state, as `evict` does, so the next request loads the row the
        commit wrote; the dropped state keeps the canvas the write committed,
        for the stream's ending frame."""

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
            # A Stop on this segment's own lease is live for it whatever
            # the cursor. A turn with no cursor (an Edit Card's) is open
            # until its record closes.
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
                    # The work's own close recorded the turn on its failure
                    # while its cursor stayed open. The Stop closes it
                    # `cancelled`, as the cursor and the stream say.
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
                # What landed first, then the lines: both hold for the
                # committed write whatever the bookkeeping below does.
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
                    # The stream's ending frame shows the canvas the write
                    # committed (`harness.studio.stream.stream`).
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
        """Close the cursor of `work`'s recorded turn on `conn`, in the
        closing write's transaction, when it is still open: with the status
        the record states and the record's code as its error
        (`record_status`, `recorded_close_error`). A segment whose node
        failed and whose own close of the cursor failed, a value JSON could
        not encode say, records the turn failed and leaves the cursor
        running; this keeps the two together, so a committed record always
        comes with a closed cursor."""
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
        """Run `write` in a transaction of its own through
        `harness.db.commit.committing`, and return what the function it
        returns gives once the transaction commits. `write` also returns the
        id of its transaction (`_lock_conversation`'s `xact`) when it is to
        be confirmed, and `None` otherwise: a save or a record of a closed
        turn returns it when what it commits carries a turn line, and the
        closing write (`_close_segment`) always does, since its
        `SegmentClose` tells the stream whether its state was saved. A COMMIT that
        raises is then confirmed by that transaction's status, read for up
        to `COMMIT_READ_BACK_LIMIT_S` (`_transaction_committed`): one that
        committed runs the function and returns as a COMMIT that returned
        does, so its lines are written once; any other raises. A write that
        returned `None`, or a status still unknown at the limit, raises the
        COMMIT's error and writes nothing."""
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
        """Whether `what`'s transaction `xact`, whose COMMIT raised,
        committed (`harness.db.commit.transaction_committed`, reading
        `_xact_status` for up to `COMMIT_READ_BACK_LIMIT_S`). `False` when
        it aborted, is unknown, or is still unsettled or unreadable at the
        limit: that last case, a COMMIT that lands later, leaves what it
        stored in the row with no line written."""
        landed = await transaction_committed(
            lambda: self._xact_status(xact), what=what, limit_s=COMMIT_READ_BACK_LIMIT_S
        )
        if landed:
            logger.warning("studio store: %s landed with its acknowledgement lost", what)
        return landed

    async def _xact_status(self, xact: str) -> str | None:
        """`xact_status` of transaction `xact`, read in `_transaction`."""
        return await xact_status(self._transaction(), xact)

    def evict(self, principal: str, conversation_id: str) -> None:
        """Forget this instance's live state for the conversation, so the
        next request loads the row (`load`). The owner of a stream whose
        closing write ended `LOST` or `FAILED` calls it before it releases
        the conversation's lock, since the live state then holds what the
        row does not. It stops counting any segment as held here, since a
        stream evicted without a closing write left a lease it no longer
        writes under. The runtime entry, with its locks, stays."""
        entry = self._runtime.get((principal, conversation_id))
        if entry is not None:
            entry.forget()

    async def erase(self, principal: str, conversation_id: str, *, dry_run: bool) -> Erasure:
        """Erase every stored copy of the conversation (`erase_rows`) and what this
        instance holds of it, unless a turn is running or a request here holds its lock.
        `principal` names the live state alone."""
        entry = self._runtime.get((principal, conversation_id))
        if entry is not None and entry.lock.locked():
            return Erasure.BUSY
        async with entry.lock if entry is not None else nullcontext():
            async with self._transaction() as conn:
                outcome = await erase_rows(
                    conn, conversation_id, time_sql=self._time_sql, dry_run=dry_run
                )
            # With no entry at the start, one found here is a later request's own.
            if entry is not None and not dry_run and outcome is not Erasure.BUSY:
                self.evict(principal, conversation_id)
        return outcome

    async def drop_lease(
        self, principal: str, conversation_id: str, segment_id: str, *, timeout: float = 5.0
    ) -> None:
        """Clear the stored lease when it is `segment_id` and write nothing
        else. This is one conditional update of the lease columns, which
        leaves the turn state and its version as the claim save stored them
        and records a Stop set on the lease (`STAMP_STOP`). It releases a
        claim whose stream never started (a route failing between its claim
        save and its response), so a retry of the same request claims at
        once and finds what the claim save stored, a resuming pending entry
        included. Whatever the failed request changed in this instance's
        live state after its claim save stays unsaved, and the retry's
        `load` reads the row afresh.

        Runs to the end even when the caller is cancelled, and raises nothing
        but that cancellation. A clear that cannot land is logged, and the
        lease then expires by its own TTL.
        """
        await run_to_completion(
            self._drop_lease(principal, conversation_id, segment_id, timeout=timeout)
        )

    async def _drop_lease(
        self, principal: str, conversation_id: str, segment_id: str, *, timeout: float
    ) -> None:
        """`drop_lease`'s write, run as its own task."""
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
        """Record a Stop request on `conversation_id`'s live segment, whoever
        owns it, this instance included, with a conditional update of the
        lease columns.

        With no `turn_index`, it sets `lease_cancel`: the segment's next
        lease write records it under a fresh id naming the row's turn index
        as it then stands (`STAMP_STOP`) and reports it, and a segment that
        reads only the flag sees it as well. With `turn_index`, it records
        the Stop itself, a fresh `stop_id` naming that turn in `stop_turn`,
        and only while the row's turn index is `turn_index`. The Stop is then
        live for that turn alone (`StopState.live`), so a turn begun after it
        under the same lease runs on.

        A lease on `turn_index` that went live after the update read the row
        is found by the read that follows it, and the update runs again, up
        to `STOP_TURN_ATTEMPTS` times, so a Stop is refused only for a turn
        other than the one it names.

        Returns whether a live segment was found and signalled. `False`
        means the Stop is not recorded: no lease was live, the one on record
        had expired by the database clock, or, given `turn_index`, each of
        the `STOP_TURN_ATTEMPTS` updates missed a lease on that turn that
        went live or lapsed between statements, so one may be live now. The
        caller decides again under the conversation lock, as `/cancel` does
        (`harness.studio.routes.cancel._stop_under_lock`), whose claim loses to a live
        lease.

        Raises:
            TurnMoved: a live segment holds a turn other than `turn_index`.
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
                    # Each statement reads the newest committed row, so a
                    # claim that committed after the update read it shows
                    # here, and the update runs again on it.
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
        """Whether a Stop is live for `conversation_id`'s turn
        (`StopState.live`). The row is locked `FOR SHARE` first, so a lease
        write in flight commits before the read, and the turn's cursor is
        read in a later statement. `False` when the store does not hold the
        conversation."""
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
        """An event set when the next claim save on this instance commits
        for `conversation_id`."""
        return self._entry(principal, conversation_id).claimed

    @asynccontextmanager
    async def fenced(
        self, principal: str, conversation_id: str, segment_id: str
    ) -> AsyncGenerator[tuple[AsyncConnection, int]]:
        """A transaction that holds `segment_id`'s lease row `FOR SHARE` for
        its whole length, and the conversation's row id. A takeover's claim
        waits for it to commit. Raises `SegmentLost` when `segment_id` is not
        the stored lease, before anything is written."""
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
        """The stored lineage of card `component_id`, else of a card drawn from
        `frame`, else of a card whose write named `frame`
        (`harness.cards.frames.provenance.CardLineages`), read on the conversation this
        instance loaded over the lineage engine, in one attempt with no lock
        and no retry: the caller bounds the read and goes on without it. One
        row is read; only when it does not decode, logged with its key, is the
        next read, leaving it out. `None` when none is stored or none decodes.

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
        """Every dataset version the turns and cards of the conversation this instance loaded
        name (`SELECT_CITED_VERSIONS`)."""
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
        """The run ledger's status of each run `conversation`'s plan records
        await (`ConversationState.awaited_runs`), by run id, read off the
        stored records without validating the rest. Not read at all when no
        record awaits a run."""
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
        """The status each named run's stored record holds, by run id."""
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
