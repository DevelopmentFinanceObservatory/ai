"""The lease, Stop and turn-standing types, and the errors a stored turn raises."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from harness.pipeline.contracts import HarnessCode
from harness.turn.conversation.pending import PendingInterrupt
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.serialize import KEY_TURN_INDEX
from harness.turn.fatal_codes import recorded_code
from harness.turn.store import Cursor, TurnStatus
from harness.wire.base import ErrorCode


class ConversationStale(Exception):  # noqa: N818 -- named for the wire 409
    """The stored turn state moved since this instance loaded it, or another instance has a live
    lease.
    """


class StopPending(ConversationStale):
    """A claim would start or resume work while a Stop is live for the open turn. The turn must
    first be closed `cancelled` under a claim that acts on the Stop (`save(stopping=True)`).
    """


class TurnMoved(Exception):  # noqa: N818 -- named for the wire 409
    """Another request began a turn since: the conversation's latest turn is not the one the request
    follows or stops. `latest` is the row's turn index.
    """

    def __init__(self, conversation_id: str, *, latest: int) -> None:
        super().__init__(f"conversation {conversation_id}'s latest turn is {latest}")
        self.latest = latest


class ConversationExists(Exception):  # noqa: N818 -- named for the race it reports
    """Another request created the conversation first."""


@dataclass(frozen=True)
class Renewal:
    held: bool
    stop_id: str | None


@dataclass(frozen=True)
class StoredConversation:
    """A conversation as its row stands, read with no lock and no lease.

    `turn_status` is the status of the cursor of the row's turn, `None` when that turn has none.
    `lease_seconds` is how long the lease stays live by the database clock.
    """

    state: ConversationState
    turn_status: TurnStatus | None
    lease_seconds: float | None
    pause_id: str | None = None


def record_status(record: Mapping[str, Any]) -> TurnStatus:
    """The status a closed turn's record states. The record is what the client was told, so it
    outranks the turn's cursor.
    """
    match record.get("error"):
        case None:
            return TurnStatus.DONE
        case TurnStatus.CANCELLED.value:
            return TurnStatus.CANCELLED
        case TurnStatus.ABANDONED.value:
            return TurnStatus.ABANDONED
        case _:
            return TurnStatus.FAILED


def recorded_close_error(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """The error a cursor closes on when its turn's record closed first. It has the code alone,
    since the failure's payload may be what JSON could not encode.
    """
    error = record.get("error")
    return {"code": error} if record_status(record) in _ERRORED_STATUSES else None


_ERRORED_STATUSES = frozenset({TurnStatus.FAILED, TurnStatus.ABANDONED})


class Standing(StrEnum):
    """Where a conversation's latest turn stands, as `turn_standing` derives
    it. The state read and `/resume` (`harness.studio`) each map a standing
    to what they answer, so they agree on every turn the store can hold.

    - `CLOSED`: the turn ended, on the status `TurnStanding.closed` names.
    - `HELD`: a live lease holds the turn, on some instance.
    - `RESUMABLE`: the turn is running and no segment holds it.
    - `AWAITING_ANSWER`: the turn is paused on a question whose stored entry
      holds the frames the pause was sent as and awaits the user's answer on
      `/interrupt`.
    - `CARRY`: the turn is paused on a question whose entry holds an answer
      a client left before the turn took it; `/resume` carries it on as a
      retry of that answer.
    - `REPLAY`: the turn is paused on a question no entry holds, since the
      write that stores the entry never landed, or whose entry holds no
      frames to show, since it was stored before entries kept them;
      `/resume` sends the pause again from the cursor.
    """

    CLOSED = "closed"
    HELD = "held"
    RESUMABLE = "resumable"
    AWAITING_ANSWER = "awaiting_answer"
    CARRY = "carry"
    REPLAY = "replay"


@dataclass(frozen=True)
class TurnStanding:
    standing: Standing
    closed: TurnStatus | None = None


def pause_entry(
    pending: Mapping[str, PendingInterrupt], pause_id: str | None
) -> tuple[str, PendingInterrupt] | None:
    if pause_id is None:
        return None
    for interrupt_id, entry in pending.items():
        if entry.adk_id == pause_id:
            return interrupt_id, entry
    return None


def turn_standing(
    *,
    cursor_status: TurnStatus | None,
    pause_id: str | None,
    lease_live: bool,
    state: ConversationState,
) -> TurnStanding:
    """Where `state`'s latest turn stands.

    A live lease decides first, so a reader waits for its holder. Then the record does, since it is
    what the client was told. An unrecorded turn with no cursor was left by a segment that never
    opened or recorded it, and reads `abandoned`.
    """
    if lease_live:
        return TurnStanding(Standing.HELD)
    if state.turn.recorded:
        return TurnStanding(Standing.CLOSED, record_status(state.turns[-1]))
    match cursor_status:
        case None:
            return TurnStanding(Standing.CLOSED, TurnStatus.ABANDONED)
        case TurnStatus.RUNNING:
            return TurnStanding(Standing.RESUMABLE)
        case TurnStatus.PAUSED:
            return TurnStanding(_paused_standing(state.pending, pause_id))
        case _:
            return TurnStanding(Standing.CLOSED, cursor_status)


def _paused_standing(pending: Mapping[str, PendingInterrupt], pause_id: str | None) -> Standing:
    found = pause_entry(pending, pause_id)
    if found is None:
        return Standing.REPLAY
    _, entry = found
    if entry.resuming_segment is not None and entry.answer is not None:
        return Standing.CARRY
    if not entry.frames:
        # An entry stored before entries kept their frames has no card to draw. The pause is sent
        # again from the cursor, whose translation stores the frames.
        return Standing.REPLAY
    return Standing.AWAITING_ANSWER


@dataclass(frozen=True)
class TurnLease:
    segment_id: str
    conversation: int


class SegmentClose(StrEnum):
    """How a segment's closing write (`StudioStore.close_segment`) ended.

    - `SAVED`: the live state is stored and the lease cleared. The turn
      stands as the live state holds it, unless the bookkeeping after the
      commit failed: the store then dropped its live state, and the turn
      stands as the row holds it, the canvas the write committed included.
    - `STOPPED`: as `SAVED`, and a Stop live for the open turn closed it
      `cancelled`, record and cursor, in the same transaction.
    - `LOST`: the stored lease is not the segment's, so nothing was
      written. The turn stands as the lease's holder leaves it.
    - `FAILED`: the write did not commit as far as this instance knows (a
      database error, or the timeout). It may have committed with its
      acknowledgement lost. The lease lapses by its TTL.
    """

    SAVED = "saved"
    STOPPED = "stopped"
    LOST = "lost"
    FAILED = "failed"


def closed_turn_error(cursor: Cursor) -> str:
    """The error a turn record closes on when its cursor closed and the stream's closing write
    failed. It must be what the stream told the client: a Stop is `cancelled`, a node's failure
    is its error frame's code, and any other is `state_not_saved`.
    """
    match cursor.status:
        case TurnStatus.CANCELLED:
            return ErrorCode.CANCELLED.value
        case TurnStatus.FAILED | TurnStatus.ABANDONED:
            return recorded_code(cursor.error or {}).value
        case _:
            return HarnessCode.STATE_NOT_SAVED.value


_OPEN_STATUSES = frozenset({"running", "paused"})


@dataclass(frozen=True)
class StopState:
    """A conversation row's Stop columns and its turn, read after the row lock.

    `flagged` is a Stop no lease write has stamped yet. `stop_id` and `stop_turn` are the latest
    Stop and the turn it names. `taken_id` is the Stop the turn's `StopScope` answered.
    """

    turn_index: int
    flagged: bool
    stop_id: str | None
    stop_turn: int | None
    cursor_status: str | None
    taken_id: str | None
    lease_live: bool

    @property
    def live(self) -> bool:
        """Whether a Stop is live for the row's turn. A claimed turn awaiting its cursor counts as
        open, and a Stop the turn's scope answered is not live.
        """
        if self.cursor_status is None:
            if not self.lease_live:
                return False
        elif self.cursor_status not in _OPEN_STATUSES:
            return False
        return self.flagged or (
            self.stop_turn == self.turn_index
            and self.stop_id is not None
            and self.stop_id != self.taken_id
        )


# How often `request_cancel` runs its update while it finds a lease gone live since. Each repeat
# needs another lease to land between two statements, so a few suffice.
STOP_TURN_ATTEMPTS = 3

TURN_INDEX_SQL = f"COALESCE((turn_state ->> '{KEY_TURN_INDEX}')::int, 0)"
# Turns a set `lease_cancel` into a new Stop id for the turn index stored before the write, in the
# statement that writes the lease columns.
STAMP_STOP = (
    "stop_id = CASE WHEN lease_cancel THEN :minted ELSE stop_id END, "
    f"stop_turn = CASE WHEN lease_cancel THEN {TURN_INDEX_SQL} ELSE stop_turn END, "
    "lease_cancel = false"
)
TURN_PAUSE = text(
    "SELECT status, interrupt_id FROM turn_cursors "
    "WHERE conversation = :pk AND turn_index = :turn_index"
)
_TURN_AT = text(
    "SELECT status, stop_taken_id FROM turn_cursors "
    "WHERE conversation = :pk AND turn_index = :turn_index"
)


async def stop_state(conn: AsyncConnection, row: Any, *, lease_live: bool) -> StopState:
    """The Stop state of `row`, which the caller locked. The cursor is read in this later statement
    so that it sees every cursor write committed before the lock.
    """
    cursor = (await conn.execute(_TURN_AT, {"pk": row.id, "turn_index": row.turn_index})).first()
    return StopState(
        turn_index=row.turn_index,
        flagged=row.lease_cancel,
        stop_id=row.stop_id,
        stop_turn=row.stop_turn,
        cursor_status=cursor.status if cursor is not None else None,
        taken_id=cursor.stop_taken_id if cursor is not None else None,
        lease_live=lease_live,
    )


async def stop_names_turn(conn: AsyncConnection, pk: int, turn_index: int) -> bool:
    row = (
        await conn.execute(
            text("SELECT stop_id, stop_turn FROM conversations WHERE id = :pk"), {"pk": pk}
        )
    ).one()
    if row.stop_id is None or row.stop_turn != turn_index:
        return False
    cursor = (await conn.execute(_TURN_AT, {"pk": pk, "turn_index": turn_index})).first()
    return cursor is None or cursor.stop_taken_id != row.stop_id
