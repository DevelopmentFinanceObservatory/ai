"""`TurnStore`: each turn's cursor, spec blocks, answers and transcript in Postgres.

Every write first locks the conversation's row under the writer's lease segment, then
compare-and-swaps the cursor on its `version`. That lock must be the one the cursor write's trigger
takes for `last_write_xid`, so that two writes queue there and neither has a cursor row the other
waits for.

Spec blocks are rows apart from the state, since they make up most of a turn's bytes and a write
runs at every node boundary. Lineage rows are written only from entries produced or restored since
the segment's restore point, since an older one can be staler than the row.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal, NamedTuple

from sqlalchemy import ARRAY, Text, bindparam, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from harness.cards.frames.provenance import (
    CardLineageDecodeError,
    ProvenanceStore,
    lineage_from_json,
    lineage_json,
    warnings_from_json,
)
from harness.db.best_effort import bounded_read
from harness.db.commit import committing, transaction_committed, xact_status
from harness.db.jsonb import json_or_none, to_json_param
from harness.turn.run_tables import end_unfinished
from harness.turn.segment import SegmentLost

logger = logging.getLogger(__name__)

# The state key of the spec blocks, which are stored as rows outside the state.
SPECS_KEY = "orchestrator:specs"
# The agent's conversation while its run waits on a hand-back. A closed turn has no run to resume,
# so the closing write drops it.
WAITING_HISTORY_KEY = "orchestrator:history"
_OPEN_TURN_KEYS = (WAITING_HISTORY_KEY,)
# The bound of the best-effort read the segment waits for before its node runs.
_FRAME_LINEAGE_READ_BUDGET_S = 2.0

type FrameKey = tuple[str, str]


class FrameKeys(NamedTuple):
    """`container` and `skipped` describe what named no key because it is not a mapping."""

    keys: list[FrameKey]
    skipped: list[str]
    container: str | None = None


@dataclass(frozen=True)
class FrameLineage:
    """`frame_keys` must read the frames a state names as the graph that wrote it does."""

    source: ProvenanceStore
    frame_keys: Callable[[Mapping[str, Any]], FrameKeys]


# The range of the `stat_var_count` column.
_INTEGER_RANGE = range(-(2**31), 2**31)


@dataclass
class SegmentLineage:
    """`since` is the source's last generation at the segment's restore point, before which no entry
    is written unless a read confirmed it. `written` is the generation of each key the segment
    committed or read back.
    """

    scope: str
    since: int
    token: int
    written: dict[FrameKey, int] = field(default_factory=dict)
    reported: bool = False


@dataclass
class _LineageWrite:
    upserts: list[dict[str, Any]] = field(default_factory=list)
    deletes: list[dict[str, Any]] = field(default_factory=list)
    generations: dict[FrameKey, int] = field(default_factory=dict)


class TurnStatus(StrEnum):
    RUNNING = "running"
    PAUSED = "paused"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ABANDONED = "abandoned"


# `FAILED` and `ABANDONED` carry an error and the others none, which the table's check constraint
# enforces.
CLOSED = frozenset({TurnStatus.DONE, TurnStatus.FAILED, TurnStatus.CANCELLED, TurnStatus.ABANDONED})
_ERRORED = frozenset({TurnStatus.FAILED, TurnStatus.ABANDONED})


class CursorStale(Exception):  # noqa: N818 -- named for the wire 409
    """The cursor moved since the caller read it, or is not in the status the write needs."""


class TurnAlreadyOpen(Exception):  # noqa: N818 -- names the state that refuses
    """The conversation has an open turn, which must be closed first."""


class PauseNotOpen(Exception):  # noqa: N818 -- names the state that refuses
    """An answer named a pause the turn does not have open."""


class WriteNotEncoded(ValueError):  # noqa: N818 -- names the write's state, as the others do
    """JSON cannot encode a value of the write, such as a NaN. Values are encoded before the
    transaction commits, so the write stored nothing.
    """


def require_open_pause(cursor: Cursor, *, interrupt_id: str, round: int) -> None:
    """Raise `PauseNotOpen` unless `(interrupt_id, round)` is the pause `cursor` has open."""
    pause = cursor.pause
    if pause is None or (pause.interrupt_id, pause.round) != (interrupt_id, round):
        raise PauseNotOpen(f"turn {cursor.turn_index} has no open pause {interrupt_id!r}")


@dataclass(frozen=True)
class AgentRecord:
    """One transcript entry. `agent` is its writer, and defines `kind` and `body`."""

    agent: Literal["loop", "planner"]
    kind: str
    body: Any


@dataclass(frozen=True)
class OpenPause:
    """`round` is the turn's pauses so far, this one included."""

    kind: str
    interrupt_id: str
    round: int
    payload: dict[str, Any]


@dataclass(frozen=True)
class OwedAnswer:
    interrupt_id: str
    round: int


@dataclass(frozen=True)
class AcceptedAnswer:
    round: int
    request: dict[str, Any] | None


@dataclass(frozen=True)
class Cursor:
    """One turn as last read or written. `spec_blocks` is a separate mapping of the state's spec
    blocks, so that a change to the state leaves it as stored. `owed` is set when the node owes
    an accepted answer to its `resume`.
    """

    id: int
    conversation: int
    turn_index: int
    node: str
    node_input: Any
    status: TurnStatus
    round: int
    pause: OpenPause | None
    owed: OwedAnswer | None
    inputs: dict[str, Any]
    state: dict[str, Any]
    error: dict[str, Any] | None
    version: int
    record_count: int
    spec_digests: dict[str, str]
    spec_blocks: dict[str, dict[str, Any]] = field(default_factory=dict, compare=False, repr=False)
    written_by: str | None = None


def _encode(value: Any) -> str:
    try:
        return to_json_param(value)
    except (ValueError, TypeError) as exc:
        raise WriteNotEncoded(f"a turn write's value cannot be stored as JSON: {exc}") from exc


def _json(value: Any) -> str | None:
    return None if value is None else _encode(value)


_COLUMNS = (
    "id, conversation, turn_index, node, node_input, status, round, pause_kind, "
    "interrupt_id, pause_payload, owed_interrupt_id, inputs, state, error, version, "
    "written_by"
)


type Specs = Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class _StoredSpecs:
    blocks: dict[str, dict[str, Any]]
    digests: dict[str, str]


_NO_SPECS = _StoredSpecs(blocks={}, digests={})


def _split(state: Mapping[str, Any]) -> tuple[dict[str, Any], Specs]:
    rest = {key: value for key, value in state.items() if key != SPECS_KEY}
    return rest, state.get(SPECS_KEY) or {}


def _cursor(row: Any, record_count: int, specs: _StoredSpecs) -> Cursor:
    pause = (
        OpenPause(
            kind=row.pause_kind,
            interrupt_id=row.interrupt_id,
            round=row.round,
            payload=row.pause_payload,
        )
        if row.pause_kind is not None
        else None
    )
    return Cursor(
        id=row.id,
        conversation=row.conversation,
        turn_index=row.turn_index,
        node=row.node,
        node_input=row.node_input,
        status=TurnStatus(row.status),
        round=row.round,
        pause=pause,
        owed=(
            OwedAnswer(interrupt_id=row.owed_interrupt_id, round=row.round)
            if row.owed_interrupt_id is not None
            else None
        ),
        inputs=row.inputs,
        state={**row.state, SPECS_KEY: dict(specs.blocks)},
        error=row.error,
        version=row.version,
        record_count=record_count,
        spec_digests=specs.digests,
        written_by=row.written_by,
        spec_blocks=specs.blocks,
    )


_FENCE = text(
    "SELECT id, pg_current_xact_id()::text AS xact FROM conversations "
    "WHERE id = :conversation AND lease_segment_id = :segment_id FOR NO KEY UPDATE"
)
_FENCE_BY_KEY = text(
    "SELECT id FROM conversations WHERE principal = :principal "
    "AND conversation_id = :conversation_id AND lease_segment_id = :segment_id "
    "FOR NO KEY UPDATE"
)
_HAS_OPEN_TURN = text(
    "SELECT 1 FROM turn_cursors WHERE conversation = :conversation "
    "AND status IN ('running', 'paused')"
)
_APPEND = text(
    "INSERT INTO agent_records (turn, seq, agent, kind, body) "
    "VALUES (:turn, :seq, :agent, :kind, CAST(:body AS json))"
)


async def _append(conn: AsyncConnection, cursor: Cursor, records: Sequence[AgentRecord]) -> None:
    if not records:
        return
    await conn.execute(
        _APPEND,
        [
            {
                "turn": cursor.id,
                "seq": cursor.record_count + offset,
                "agent": record.agent,
                "kind": record.kind,
                "body": _json(record.body),
            }
            for offset, record in enumerate(records)
        ],
    )


_UPSERT_SPEC = text(
    "INSERT INTO turn_specs (turn, spec_id, seq, block, digest) "
    "VALUES (:turn, :spec_id, :seq, CAST(:block AS json), :digest) "
    "ON CONFLICT (turn, spec_id) DO UPDATE "
    "SET seq = EXCLUDED.seq, block = EXCLUDED.block, digest = EXCLUDED.digest"
)
_MOVE_SPEC = text("UPDATE turn_specs SET seq = :seq WHERE turn = :turn AND spec_id = :spec_id")


def _spec_digest(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()


async def _write_specs(conn: AsyncConnection, cursor: Cursor, specs: Specs) -> _StoredSpecs:
    """Make the stored spec blocks equal `specs`, in its order, writing only what changed. Returns
    them as a read of the rows gives them, so that the next node sees the same state live and on
    a rerun.
    """
    stored_at = {spec_id: position for position, spec_id in enumerate(cursor.spec_digests)}
    blocks: dict[str, dict[str, Any]] = {}
    digests: dict[str, str] = {}
    changed: list[dict[str, Any]] = []
    moved: list[dict[str, Any]] = []
    for position, (spec_id, block) in enumerate(specs.items()):
        body = _encode(block)
        digests[spec_id] = digest = _spec_digest(body)
        if cursor.spec_digests.get(spec_id) == digest:
            # `spec_blocks` has a block for every digest of the cursor.
            blocks[spec_id] = cursor.spec_blocks[spec_id]
            if stored_at[spec_id] != position:
                moved.append({"turn": cursor.id, "spec_id": spec_id, "seq": position})
        else:
            blocks[spec_id] = json.loads(body)
            changed.append(
                {
                    "turn": cursor.id,
                    "spec_id": spec_id,
                    "seq": position,
                    "block": body,
                    "digest": digest,
                }
            )
    if gone := [spec_id for spec_id in cursor.spec_digests if spec_id not in digests]:
        await conn.execute(
            text("DELETE FROM turn_specs WHERE turn = :turn AND spec_id = ANY(:gone)"),
            {"turn": cursor.id, "gone": gone},
        )
    if changed:
        await conn.execute(_UPSERT_SPEC, changed)
    if moved:
        await conn.execute(_MOVE_SPEC, moved)
    return _StoredSpecs(blocks=blocks, digests=digests)


_UPSERT_FRAME_LINEAGE = text(
    "INSERT INTO turn_frame_lineage "
    "(turn, spec_id, content_version, members, stat_var_count, warnings) "
    "VALUES (:turn, :spec_id, :content_version, CAST(:members AS json), :stat_var_count, "
    "CAST(:warnings AS json)) "
    "ON CONFLICT (turn, spec_id, content_version) DO UPDATE "
    "SET members = EXCLUDED.members, stat_var_count = EXCLUDED.stat_var_count, "
    "warnings = EXCLUDED.warnings"
)
_DELETE_FRAME_LINEAGE = text("DELETE FROM turn_frame_lineage WHERE turn = :turn")
_DELETE_FRAME_LINEAGE_KEY = text(
    "DELETE FROM turn_frame_lineage WHERE turn = :turn AND spec_id = :spec_id "
    "AND content_version = :content_version"
)


def _text_key(key: FrameKey) -> bool:
    """Whether Postgres can store both parts: UTF-8, with no NUL character."""
    try:
        for part in key:
            part.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return not any("\x00" in part for part in key)


async def _write_lineage(conn: AsyncConnection, write: _LineageWrite) -> None:
    if write.deletes:
        await conn.execute(_DELETE_FRAME_LINEAGE_KEY, write.deletes)
    if write.upserts:
        await conn.execute(_UPSERT_FRAME_LINEAGE, write.upserts)


_SELECT_FRAME_LINEAGE = text(
    "SELECT l.spec_id, l.content_version, l.members, l.stat_var_count, l.warnings "
    "FROM turn_frame_lineage l "
    "JOIN unnest(:spec_ids, :content_versions) AS k (spec_id, content_version) "
    "ON l.spec_id = k.spec_id AND l.content_version = k.content_version "
    "WHERE l.turn = :turn"
).bindparams(
    bindparam("spec_ids", type_=ARRAY(Text)), bindparam("content_versions", type_=ARRAY(Text))
)


async def _read_cursor(conn: AsyncConnection, where: str, params: dict[str, Any]) -> Cursor | None:
    row = (
        await conn.execute(
            text(
                f"SELECT {_COLUMNS}, "
                "(SELECT count(*) FROM agent_records r WHERE r.turn = t.id) "
                f"AS record_count FROM turn_cursors t WHERE {where}"
            ),
            params,
        )
    ).first()
    if row is None:
        return None
    return _cursor(row, row.record_count, await _stored_specs(conn, row.id))


async def _stored_specs(conn: AsyncConnection, turn: int) -> _StoredSpecs:
    rows = (
        await conn.execute(
            text("SELECT spec_id, block, digest FROM turn_specs WHERE turn = :turn ORDER BY seq"),
            {"turn": turn},
        )
    ).all()
    return _StoredSpecs(
        blocks={row.spec_id: row.block for row in rows},
        digests={row.spec_id: row.digest for row in rows},
    )


async def _records(conn: AsyncConnection, turn: int) -> list[AgentRecord]:
    rows = await conn.execute(
        text("SELECT agent, kind, body FROM agent_records WHERE turn = :turn ORDER BY seq"),
        {"turn": turn},
    )
    return [AgentRecord(agent=row.agent, kind=row.kind, body=row.body) for row in rows]


async def _fence(conn: AsyncConnection, conversation: int, segment_id: str) -> str:
    """Raise `SegmentLost` unless `segment_id` has the lease. Returns the transaction's id, for a
    read back of its COMMIT.
    """
    held = (
        await conn.execute(_FENCE, {"conversation": conversation, "segment_id": segment_id})
    ).first()
    if held is None:
        raise SegmentLost(f"segment {segment_id!r} does not hold the conversation's lease")
    return held.xact


async def _swap(
    conn: AsyncConnection,
    cursor: Cursor,
    *,
    segment_id: str | None,
    statuses: tuple[TurnStatus, ...],
    sets: str,
    params: dict[str, Any],
    state: Mapping[str, Any] | None,
    records: Sequence[AgentRecord],
) -> Cursor:
    """Apply `sets` where the row has the version `cursor` read and one of `statuses`. With no
    `state`, the stored state and blocks stay.
    """
    if state is not None:
        rest, specs = _split(state)
        sets += ", state = CAST(:state AS json)"
        params = {**params, "state": _json(rest)}
    row = (
        await conn.execute(
            text(
                "UPDATE turn_cursors SET version = version + 1, updated_at = now(), "
                f"written_by = :written_by, {sets} "
                "WHERE id = :id AND version = :version AND status = ANY(:statuses) "
                f"RETURNING {_COLUMNS}"
            ),
            {
                **params,
                "written_by": segment_id,
                "id": cursor.id,
                "version": cursor.version,
                "statuses": [status.value for status in statuses],
            },
        )
    ).first()
    if row is None:
        raise CursorStale(f"turn {cursor.turn_index} moved past version {cursor.version}")
    stored = (
        await _write_specs(conn, cursor, specs)
        if state is not None
        else _StoredSpecs(blocks=cursor.spec_blocks, digests=cursor.spec_digests)
    )
    await _append(conn, cursor, records)
    return _cursor(row, cursor.record_count + len(records), stored)


# Waits for a write in flight to the turn's cursor row.
_SETTLE = text("SELECT 1 FROM turn_cursors WHERE id = :id FOR SHARE")

# A write whose connection dropped before its COMMIT can keep the row lock until the server notices,
# so `settled_turn` waits no longer than this.
SETTLE_TIMEOUT_S = 2.0

# A cut waits for this read of a pause's transaction status, so it stays well inside
# `LEASE_MARGIN_S`.
PAUSE_READ_BACK_LIMIT_S = 2.0


class TurnStore:
    """The turn cursor API. Every write takes the writer's `segment_id` and the `Cursor` it last
    read or wrote, and returns the cursor as written. It raises `SegmentLost` when the segment is
    not the conversation's lease, `CursorStale` when the cursor moved or is in another status,
    and `WriteNotEncoded`.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        *,
        clock: Callable[[], float] = time.time,
        lineage: FrameLineage | None = None,
        lineage_engine: AsyncEngine | None = None,
    ) -> None:
        self._engine = engine
        self._lineage_engine = lineage_engine or engine
        self._clock = clock
        self._lineage = lineage
        self._abandoned_reads: set[asyncio.Task[Any]] = set()

    def _lineage_rows(
        self, cursor: Cursor, state: Mapping[str, Any], segment: SegmentLineage | None
    ) -> _LineageWrite:
        """The lineage rows a write of `state` commits. A lineage Postgres would refuse for its
        values deletes its frame's row, so that it cannot fail the cursor write.
        """
        write = _LineageWrite()
        if self._lineage is None or segment is None:
            return write
        source, scope = self._lineage.source, segment.scope
        turn_index = cursor.turn_index
        named = self._named(cursor, state, segment)
        source.keep(conversation=scope, keys=named, token=segment.token)
        for key in named:
            spec_id, content_version = key
            held = source.held(conversation=scope, spec_id=spec_id, content_version=content_version)
            if held is None:
                continue
            lineage, count, warnings, generation = held
            # An entry from before the restore point that no read confirmed can be older than the
            # turn's row, so it is never written.
            if generation <= segment.since or segment.written.get(key) == generation:
                continue
            write.generations[key] = generation
            if not _text_key(key):
                logger.error(
                    "turn store: frame %r of turn %s has a key Postgres text cannot hold; "
                    "it gets no lineage row",
                    key,
                    turn_index,
                )
                continue
            ref = {"turn": cursor.id, "spec_id": spec_id, "content_version": content_version}
            members = json_or_none(
                lineage_json(lineage),
                logger=logger,
                failure=lambda key=key: (
                    f"turn store: the lineage of frame spec_id={key[0]!r} "
                    f"content_version={key[1]!r} of turn {turn_index} cannot be stored as "
                    "JSON; its row is deleted"
                ),
            )
            if members is None:
                write.deletes.append(ref)
                continue
            if count is not None and count not in _INTEGER_RANGE:
                logger.error(
                    "turn store: the count %d of frame spec_id=%r content_version=%r of turn "
                    "%s is past the integer column; its row is deleted",
                    count,
                    spec_id,
                    content_version,
                    turn_index,
                )
                write.deletes.append(ref)
                continue
            write.upserts.append(
                {
                    **ref,
                    "members": members,
                    "stat_var_count": count,
                    "warnings": to_json_param([dict(warning) for warning in warnings]),
                }
            )
        return write

    async def open_turn(
        self,
        principal: str,
        conversation_id: str,
        *,
        segment_id: str,
        turn_index: int,
        node: str,
        inputs: dict[str, Any],
        state: dict[str, Any],
        records: Sequence[AgentRecord] = (),
    ) -> Cursor:
        """Raises `TurnAlreadyOpen` when the conversation has an open turn, which must be closed
        first.
        """
        async with self._engine.begin() as conn:
            conversation = (
                await conn.execute(
                    _FENCE_BY_KEY,
                    {
                        "principal": principal,
                        "conversation_id": conversation_id,
                        "segment_id": segment_id,
                    },
                )
            ).scalar_one_or_none()
            if conversation is None:
                raise SegmentLost(
                    f"segment {segment_id!r} does not hold {conversation_id!r}'s lease"
                )
            return await open_turn_on(
                conn,
                conversation,
                segment_id=segment_id,
                turn_index=turn_index,
                node=node,
                inputs=inputs,
                state=state,
                records=records,
            )

    async def open_cursor(self, principal: str, conversation_id: str) -> Cursor | None:
        async with self._engine.connect() as conn:
            return await _read_cursor(
                conn,
                "t.conversation = (SELECT id FROM conversations WHERE principal = :principal "
                "AND conversation_id = :conversation_id) AND t.status IN ('running', 'paused')",
                {"principal": principal, "conversation_id": conversation_id},
            )

    async def turn_at(self, conversation: int, turn_index: int) -> Cursor | None:
        async with self._engine.connect() as conn:
            return await cursor_at(conn, conversation, turn_index)

    async def turn(self, turn_id: int) -> Cursor:
        async with self._engine.connect() as conn:
            cursor = await _read_cursor(conn, "t.id = :id", {"id": turn_id})
        if cursor is None:
            raise LookupError(f"no turn {turn_id}")
        return cursor

    async def settled_turn(self, turn_id: int) -> Cursor:
        """The turn as stored once every write in flight to its cursor has settled: the read first
        takes the row lock, which waits for such a write.

        It raises `DBAPIError` past `SETTLE_TIMEOUT_S`, since the lock is then a stalled write's.
        The caller leaves the turn as stored.
        """
        bound = round(SETTLE_TIMEOUT_S * 1000)
        async with self._engine.begin() as conn:
            await conn.exec_driver_sql(f"SET LOCAL lock_timeout = {bound}")
            await conn.exec_driver_sql(f"SET LOCAL statement_timeout = {bound}")
            await conn.execute(_SETTLE, {"id": turn_id})
            cursor = await _read_cursor(conn, "t.id = :id", {"id": turn_id})
        if cursor is None:
            raise LookupError(f"no turn {turn_id}")
        return cursor

    async def load(self, cursor: Cursor) -> tuple[Cursor, list[AgentRecord]]:
        """The turn's cursor and transcript in one snapshot. Raises `CursorStale` when a write moved
        the cursor, so that a segment runs a node only on the turn as its cursor describes it.
        """
        async with self._engine.connect() as plain:
            conn = await plain.execution_options(isolation_level="REPEATABLE READ")
            async with conn.begin():
                current = await _read_cursor(conn, "t.id = :id", {"id": cursor.id})
                if current is None or current.version != cursor.version:
                    raise CursorStale(
                        f"turn {cursor.turn_index} moved past version {cursor.version}"
                    )
                return current, await _records(conn, cursor.id)

    def start_segment(self, *, lineage_scope: str | None) -> SegmentLineage | None:
        """Synchronous, so that the caller has the value before any await and passes it to
        `end_segment` however the segment ends.
        """
        if self._lineage is None or lineage_scope is None:
            return None
        source = self._lineage.source
        return SegmentLineage(
            scope=lineage_scope, since=source.last_generation(), token=source.segment_token()
        )

    async def restore_frame_lineage(self, cursor: Cursor, segment: SegmentLineage | None) -> None:
        """Put the turn's lineage rows over what the process has. A named frame with no row is
        dropped, since the turn vouches for no lineage of it.

        Best effort: a failed read is logged and restores nothing, and the segment's writes then
        leave those rows as they are.
        """
        if self._lineage is None or segment is None:
            return
        try:
            await self._restore(cursor, segment)
        except Exception:
            logger.exception(
                "turn %s goes on without its stored frame lineage: the restore failed",
                cursor.turn_index,
            )

    def end_segment(self, segment: SegmentLineage | None) -> None:
        """The frames the segment kept count against the source's bound again."""
        if self._lineage is not None and segment is not None:
            self._lineage.source.release(conversation=segment.scope, token=segment.token)

    def _named(
        self, cursor: Cursor, state: Mapping[str, Any], segment: SegmentLineage
    ) -> list[FrameKey]:
        assert self._lineage is not None
        frames = self._lineage.frame_keys(state)
        if not segment.reported and (frames.container is not None or frames.skipped):
            segment.reported = True
            if frames.container is not None:
                logger.warning(
                    "turn %s of conversation %s: its state's frames value is a %s, not a "
                    "mapping; it names no frame",
                    cursor.turn_index,
                    segment.scope,
                    frames.container,
                )
            else:
                logger.warning(
                    "turn %s of conversation %s: its state's frames hold %d entries that "
                    "are not mappings (%s); they name no frame",
                    cursor.turn_index,
                    segment.scope,
                    len(frames.skipped),
                    ", ".join(frames.skipped),
                )
        return frames.keys

    async def _restore(self, cursor: Cursor, segment: SegmentLineage) -> None:
        assert self._lineage is not None
        source, scope = self._lineage.source, segment.scope
        named = self._named(cursor, cursor.state, segment)
        source.keep(conversation=scope, keys=named, token=segment.token)
        readable = [key for key in named if _text_key(key)]
        if not readable:
            return
        turn_index = cursor.turn_index
        rows = await bounded_read(
            self._frame_lineage(cursor.id, readable),
            budget_s=_FRAME_LINEAGE_READ_BUDGET_S,
            held=self._abandoned_reads,
            logger=logger,
            what=lambda: f"turn {turn_index} goes on without its stored frame lineage: the read",
        )
        if rows is None:
            return
        by_key = {(row.spec_id, row.content_version): row for row in rows}
        for key in readable:
            spec_id, content_version = key
            row = by_key.get(key)
            lineage = None
            if row is not None:
                try:
                    lineage = lineage_from_json(row.members)
                except CardLineageDecodeError:
                    logger.exception(
                        "turn store: dropping turn %s's lineage of frame spec_id=%r "
                        "content_version=%r, whose row does not decode",
                        turn_index,
                        spec_id,
                        content_version,
                    )
            if row is None or lineage is None:
                source.drop(conversation=scope, spec_id=spec_id, content_version=content_version)
                continue
            generation = source.restore_frame(
                conversation=scope,
                frame=key,
                lineage=lineage,
                stat_var_count=row.stat_var_count,
                warnings=warnings_from_json(row.warnings),
                overwrite=True,
            )
            assert generation is not None  # an overwrite always stores
            segment.written[key] = generation

    async def _frame_lineage(self, turn: int, keys: Sequence[FrameKey]) -> list[Any]:
        async with self._lineage_engine.connect() as conn:
            rows = await conn.execute(
                _SELECT_FRAME_LINEAGE,
                {
                    "turn": turn,
                    "spec_ids": [spec_id for spec_id, _ in keys],
                    "content_versions": [content_version for _, content_version in keys],
                },
            )
            return list(rows.all())

    async def specs(self, cursor: Cursor) -> dict[str, dict[str, Any]]:
        async with self._engine.connect() as conn:
            return (await _stored_specs(conn, cursor.id)).blocks

    async def records(self, cursor: Cursor) -> list[AgentRecord]:
        async with self._engine.connect() as conn:
            return await _records(conn, cursor.id)

    async def answer(
        self, cursor: Cursor, *, interrupt_id: str, round: int
    ) -> dict[str, Any] | None:
        async with self._engine.connect() as conn:
            return (
                await conn.execute(
                    text(
                        "SELECT answer FROM turn_answers WHERE turn = :turn "
                        "AND interrupt_id = :interrupt_id AND round = :round"
                    ),
                    {"turn": cursor.id, "interrupt_id": interrupt_id, "round": round},
                )
            ).scalar_one_or_none()

    async def answered(self, cursor: Cursor, *, interrupt_id: str) -> AcceptedAnswer | None:
        async with self._engine.connect() as conn:
            row = (
                await conn.execute(
                    text(
                        "SELECT round, request FROM turn_answers WHERE turn = :turn "
                        "AND interrupt_id = :interrupt_id"
                    ),
                    {"turn": cursor.id, "interrupt_id": interrupt_id},
                )
            ).first()
        return None if row is None else AcceptedAnswer(round=row.round, request=row.request)

    async def advance(
        self,
        cursor: Cursor,
        *,
        segment_id: str,
        node: str,
        node_input: Any,
        state: dict[str, Any],
        records: Sequence[AgentRecord] = (),
        lineage: SegmentLineage | None,
    ) -> Cursor:
        write = self._lineage_rows(cursor, state, lineage)
        async with self._engine.begin() as conn:
            await _fence(conn, cursor.conversation, segment_id)
            advanced = await _swap(
                conn,
                cursor,
                segment_id=segment_id,
                statuses=(TurnStatus.RUNNING,),
                sets="node = :node, node_input = CAST(:node_input AS json), "
                "owed_interrupt_id = NULL",
                params={"node": node, "node_input": _json(node_input)},
                state=state,
                records=records,
            )
            await _write_lineage(conn, write)
        if lineage is not None:
            lineage.written.update(write.generations)
        return advanced

    async def pause(
        self,
        cursor: Cursor,
        *,
        segment_id: str,
        node: str,
        node_input: Any,
        kind: str,
        interrupt_id: str,
        payload: dict[str, Any],
        state: dict[str, Any],
        records: Sequence[AgentRecord] = (),
        stop_taken_id: str | None = None,
        lineage: SegmentLineage | None,
        committed: Callable[[Cursor], None] | None = None,
    ) -> Cursor:
        """Pause the running turn at `node`. `stop_taken_id` is the Stop the turn's `StopScope`
        answered.

        `committed` runs once the write commits, also when a COMMIT that raised is found committed,
        and must not await or raise. That COMMIT's error is raised all the same, so the caller
        judges the pause by the turn as stored.
        """
        write = self._lineage_rows(cursor, state, lineage)
        xacts: list[str] = []

        async def pausing(conn: AsyncConnection) -> Callable[[], Cursor]:
            xacts.append(await _fence(conn, cursor.conversation, segment_id))
            paused = await _swap(
                conn,
                cursor,
                segment_id=segment_id,
                statuses=(TurnStatus.RUNNING,),
                sets="status = 'paused', round = round + 1, node = :node, "
                "node_input = CAST(:node_input AS json), pause_kind = :kind, "
                "interrupt_id = :interrupt_id, pause_payload = CAST(:payload AS json), "
                "owed_interrupt_id = NULL, "
                "stop_taken_id = COALESCE(CAST(:stop_taken_id AS text), stop_taken_id)",
                params={
                    "stop_taken_id": stop_taken_id,
                    "node": node,
                    "node_input": _json(node_input),
                    "kind": kind,
                    "interrupt_id": interrupt_id,
                    "payload": _json(payload),
                },
                state=state,
                records=records,
            )
            await _write_lineage(conn, write)

            def landed() -> Cursor:
                if committed is not None:
                    committed(paused)
                return paused

            return landed

        paused = await committing(
            self._engine.begin(),
            pausing,
            read_back=self._read_back(xacts, cursor),
            forward_cut=True,
            raise_confirmed=True,
        )
        if lineage is not None:
            lineage.written.update(write.generations)
        return paused

    async def record_answer(
        self,
        cursor: Cursor,
        *,
        segment_id: str,
        interrupt_id: str,
        round: int,
        answer: dict[str, Any],
        request: dict[str, Any] | None = None,
        records: Sequence[AgentRecord] = (),
    ) -> Cursor:
        """Accept `answer` and set the turn running at the node it paused at. Raises `PauseNotOpen`
        when the turn does not have that pause open.
        """
        require_open_pause(cursor, interrupt_id=interrupt_id, round=round)
        async with self._engine.begin() as conn:
            await _fence(conn, cursor.conversation, segment_id)
            running = await _swap(
                conn,
                cursor,
                segment_id=segment_id,
                statuses=(TurnStatus.PAUSED,),
                sets="status = 'running', pause_kind = NULL, interrupt_id = NULL, "
                "pause_payload = NULL, owed_interrupt_id = :interrupt_id",
                params={"interrupt_id": interrupt_id},
                state=None,
                records=records,
            )
            await conn.execute(
                text(
                    "INSERT INTO turn_answers (turn, interrupt_id, round, answer, request) "
                    "VALUES (:turn, :interrupt_id, :round, CAST(:answer AS json), "
                    "CAST(:request AS json))"
                ),
                {
                    "turn": cursor.id,
                    "interrupt_id": interrupt_id,
                    "round": round,
                    "answer": _json(answer),
                    "request": _json(request),
                },
            )
        return running

    async def finish(
        self,
        cursor: Cursor,
        *,
        segment_id: str,
        status: TurnStatus,
        error: dict[str, Any] | None = None,
        state: dict[str, Any] | None = None,
        records: Sequence[AgentRecord] = (),
    ) -> Cursor:
        async with self._engine.begin() as conn:
            closed = await finish_on(
                conn,
                cursor,
                segment_id=segment_id,
                status=status,
                error=error,
                state=state,
                records=records,
                now=datetime.fromtimestamp(self._clock(), UTC),
            )
        return closed

    def _read_back(self, xacts: list[str], cursor: Cursor) -> Callable[[], Awaitable[bool]]:
        async def read_back() -> bool:
            if not xacts:
                return False
            landed = await transaction_committed(
                lambda: self._xact_status(xacts[0]),
                what=f"turn {cursor.id}'s pause",
                limit_s=PAUSE_READ_BACK_LIMIT_S,
            )
            if landed:
                logger.warning(
                    "turn %s: the pause committed; its acknowledgement was lost", cursor.id
                )
            return landed

        return read_back

    async def _xact_status(self, xact: str) -> str | None:
        return await xact_status(self._engine.begin(), xact)


async def finish_on(
    conn: AsyncConnection,
    cursor: Cursor,
    *,
    segment_id: str,
    status: TurnStatus,
    now: datetime,
    error: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    records: Sequence[AgentRecord] = (),
) -> Cursor:
    """Close the open turn in the caller's transaction. A close `CANCELLED` also records the
    conversation's unfinished runs failed, so when that fails the turn stays open.

    Raises `ValueError` when `status` closes no turn, or `error` is missing for `FAILED` or
    `ABANDONED` or given for another.
    """
    _check_close(status, error)
    await _fence(conn, cursor.conversation, segment_id)
    return await _close_on(
        conn,
        cursor,
        segment_id=segment_id,
        status=status,
        now=now,
        error=error,
        state=state,
        records=records,
    )


async def close_unleased_on(
    conn: AsyncConnection,
    cursor: Cursor,
    *,
    status: TurnStatus,
    now: datetime,
    error: dict[str, Any] | None = None,
) -> Cursor:
    """`finish_on` with no lease fence. The caller must have the conversation's row locked and have
    found no live lease on it.
    """
    _check_close(status, error)
    return await _close_on(conn, cursor, segment_id=None, status=status, now=now, error=error)


def _check_close(status: TurnStatus, error: dict[str, Any] | None) -> None:
    if status not in CLOSED:
        raise ValueError(f"{status!r} does not close a turn")
    if (status in _ERRORED) != (error is not None):
        raise ValueError(f"a turn closed {status.value} takes an error only when it failed")


async def _close_on(
    conn: AsyncConnection,
    cursor: Cursor,
    *,
    segment_id: str | None,
    status: TurnStatus,
    now: datetime,
    error: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    records: Sequence[AgentRecord] = (),
) -> Cursor:
    held = state if state is not None else cursor.state
    if any(key in held for key in _OPEN_TURN_KEYS):
        state = {key: value for key, value in held.items() if key not in _OPEN_TURN_KEYS}
    closed = await _swap(
        conn,
        cursor,
        segment_id=segment_id,
        statuses=(TurnStatus.RUNNING, TurnStatus.PAUSED),
        sets="status = :status, error = CAST(:error AS json), pause_kind = NULL, "
        "interrupt_id = NULL, pause_payload = NULL, owed_interrupt_id = NULL",
        params={"status": status.value, "error": _json(error)},
        state=state,
        records=records,
    )
    await conn.execute(_DELETE_FRAME_LINEAGE, {"turn": cursor.id})
    if status is TurnStatus.CANCELLED:
        await end_unfinished(conn, cursor.conversation, now=now)
    return closed


async def open_turn_on(
    conn: AsyncConnection,
    conversation: int,
    *,
    segment_id: str,
    turn_index: int,
    node: str,
    inputs: dict[str, Any],
    state: dict[str, Any],
    records: Sequence[AgentRecord] = (),
) -> Cursor:
    """Open turn `turn_index` in the caller's transaction. Raises `TurnAlreadyOpen` when the
    conversation has an open turn, which must be closed first.
    """
    await _fence(conn, conversation, segment_id)
    if (await conn.execute(_HAS_OPEN_TURN, {"conversation": conversation})).first():
        raise TurnAlreadyOpen(f"conversation row {conversation} has an open turn")
    row = (
        await conn.execute(
            text(
                "INSERT INTO turn_cursors "
                "(conversation, turn_index, node, status, inputs, state, written_by) "
                "VALUES (:conversation, :turn_index, :node, 'running', "
                "CAST(:inputs AS json), CAST(:state AS json), :written_by) "
                f"RETURNING {_COLUMNS}"
            ),
            {
                "conversation": conversation,
                "turn_index": turn_index,
                "node": node,
                "inputs": _json(inputs),
                "state": _json(_split(state)[0]),
                "written_by": segment_id,
            },
        )
    ).one()
    cursor = _cursor(row, 0, _NO_SPECS)
    await _append(conn, cursor, records)
    return _cursor(row, len(records), _NO_SPECS)


async def cursor_at(conn: AsyncConnection, conversation: int, turn_index: int) -> Cursor | None:
    return await _read_cursor(
        conn,
        "t.conversation = :conversation AND t.turn_index = :turn_index",
        {"conversation": conversation, "turn_index": turn_index},
    )
