"""Studio store standing: the lease, stop and turn-standing types and the errors a stored turn raises."""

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
    """`StudioStore.save` found the conversation's turn state moved since this
    instance loaded it: another instance claimed or saved a turn in between,
    or holds a live lease this save would claim over. The `/turn` claim and
    `/interrupt` answer 409."""


class StopPending(ConversationStale):
    """`StudioStore.save` refused a claim that starts or resumes work while a
    Stop is live for the conversation's open turn (`StopState.live`). The
    turn is closed `cancelled` under a claim that acts on the Stop first
    (`save(stopping=True)`)."""


class TurnMoved(Exception):  # noqa: N818 -- named for the wire 409
    """`StudioStore.claim_turn_lease` found the conversation's latest turn
    is not the one the request names as the turn it follows (`after_turn`),
    or `StudioStore.request_cancel` found a live segment holding a turn
    other than the one the Stop names: another request began a turn since.
    `latest` is the row's turn index."""

    def __init__(self, conversation_id: str, *, latest: int) -> None:
        super().__init__(f"conversation {conversation_id}'s latest turn is {latest}")
        self.latest = latest


class ConversationExists(Exception):  # noqa: N818 -- named for the race it reports
    """`StudioStore.create` lost the race to create the conversation."""


# ---------------------------------------------------------------------------
# Rows and columns
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Renewal:
    """What a lease renewal found: whether the segment still `held` the
    lease, and the id of the Stop live for the lease's turn
    (`StopState.live`), else `None`."""

    held: bool
    stop_id: str | None


@dataclass(frozen=True)
class StoredConversation:
    """A conversation as its row stands, read with no lock and no lease
    (`StudioStore.peek`). `state` holds the durable fields, built apart from
    this instance's live state. `turn_status` is the status of the cursor of
    the row's turn, `None` when that turn has none (an Edit Card turn, or a
    turn claimed and not yet opened). `pause_id` is the wire interrupt id of
    the pause a paused cursor holds, `None` otherwise. `lease_seconds` is how
    long the lease on the row stays live by the database clock, `None` when
    none is."""

    state: ConversationState
    turn_status: TurnStatus | None
    lease_seconds: float | None
    pause_id: str | None = None


def record_status(record: Mapping[str, Any]) -> TurnStatus:
    """The status a closed turn's record states: `done` with no error,
    `cancelled` or `abandoned` for those errors, and `failed` for any other
    error code. The record is what the client was told the turn ended on,
    so it outranks the turn's cursor wherever the two differ."""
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
    """The error a cursor closes on when its turn's record closed first
    (`record_status`): the record's code alone for `failed` or `abandoned`,
    and `None` for the statuses that take no error. The record holds what
    the client was told, so the cursor keeps none of the failure's own
    payload, which may be what JSON could not encode."""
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
    """A turn's `standing`, with the status it `closed` on when `CLOSED`."""

    standing: Standing
    closed: TurnStatus | None = None


def pause_entry(
    pending: Mapping[str, PendingInterrupt], pause_id: str | None
) -> tuple[str, PendingInterrupt] | None:
    """The conversation's entry for the pause `pause_id` (a paused cursor's
    wire interrupt id), with its key, or `None` when no entry holds it.
    Entries for other pauses, such as an earlier one whose answer the turn
    took, play no part."""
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
    """Where `state`'s latest turn stands, from its cursor's status
    (`None` when the turn has none: an Edit Card turn, or one claimed and
    not yet opened), the wire interrupt id of the pause a paused cursor
    holds, and whether a lease on the conversation is live.

    A live lease holds the turn whatever the cursor and the record say, so
    a reader waits for its holder. Otherwise a recorded turn is closed as
    its record states (`record_status`), since the record is what the
    client was told, whatever its cursor says: a write that commits a
    record closes the cursor with it, and `StudioStore.load` closes a
    cursor it finds open under a record. An unrecorded turn with no cursor
    was left by a segment that never opened or recorded it, and reads
    `abandoned`, as the next turn records it and as `StudioStore.peek`
    records it on its copy. A cursor closed under an open record is
    recorded as it closed (`record_closed_turn`) by `load` and on `peek`'s
    copy, so it reads as the cursor closed. A running cursor is resumable, and a paused one
    stands as the pause's entry does (`pause_entry`)."""
    if lease_live:
        return TurnStanding(Standing.HELD)
    if state.turn_recorded:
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
    """Where a turn paused on `pause_id` stands, by the pause's entry."""
    found = pause_entry(pending, pause_id)
    if found is None:
        return Standing.REPLAY
    _, entry = found
    if entry.resuming_segment is not None and entry.answer is not None:
        return Standing.CARRY
    if not entry.frames:
        # An entry stored before entries kept their frames gives the page
        # no card to draw, so the pause is sent again from the cursor, whose
        # translation stores the frames.
        return Standing.REPLAY
    return Standing.AWAITING_ANSWER


@dataclass(frozen=True)
class TurnLease:
    """A lease `StudioStore.claim_turn_lease` claimed: the segment's id and
    the `conversations` row's id."""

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
    """The error a turn record closes on when its cursor closed and the
    stream's closing write failed (`StudioStore.load`). It is what the stream
    told the client (`harness.studio.stream.stream.ending`'s `failed` column). A
    Stop's close is `cancelled`. A turn closed `failed` or `abandoned` on a node's
    failure ended on the error frame its error gives, and records that
    frame's code (`harness.studio.fatal_codes.recorded_code`). Any other was told
    its state could not be saved, `state_not_saved`."""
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
    """A conversation row's Stop columns and the turn its index names, read
    after the row lock. `turn_index` is the row's turn index; `flagged`
    whether `lease_cancel` is set, a Stop no lease write has stamped yet;
    `stop_id` and `stop_turn` the latest Stop and the turn index it names;
    `cursor_status` the status of the turn's cursor, `None` when the turn
    has none yet; `taken_id` the Stop that cursor's `StopScope` answered;
    and `lease_live` whether a lease on the row is live after the read."""

    turn_index: int
    flagged: bool
    stop_id: str | None
    stop_turn: int | None
    cursor_status: str | None
    taken_id: str | None
    lease_live: bool

    @property
    def live(self) -> bool:
        """Whether a Stop is live for turn `turn_index`: the turn is open, or
        claimed and awaiting its cursor (a live lease and no cursor yet), and
        either `lease_cancel` is set or the latest Stop names the turn and is
        not the one its scope answered."""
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


# How many times `StudioStore.request_cancel` runs its update for a named turn
# while each read after it finds a lease on that turn gone live since. Each
# repeat needs another lease to land between two statements, so a few suffice.
STOP_TURN_ATTEMPTS = 3

# The row's turn index, as stored in its turn state.
TURN_INDEX_SQL = f"COALESCE((turn_state ->> '{KEY_TURN_INDEX}')::int, 0)"
# Turns a set `lease_cancel` into a fresh Stop id naming the row's turn index
# as stored before the write, and clears the flag, in the statement that
# writes the lease columns.
STAMP_STOP = (
    "stop_id = CASE WHEN lease_cancel THEN :minted ELSE stop_id END, "
    f"stop_turn = CASE WHEN lease_cancel THEN {TURN_INDEX_SQL} ELSE stop_turn END, "
    "lease_cancel = false"
)
# The status of a conversation's turn's cursor, and its pause's interrupt id.
TURN_PAUSE = text(
    "SELECT status, interrupt_id FROM turn_cursors "
    "WHERE conversation = :pk AND turn_index = :turn_index"
)
_TURN_AT = text(
    "SELECT status, stop_taken_id FROM turn_cursors "
    "WHERE conversation = :pk AND turn_index = :turn_index"
)


async def stop_state(conn: AsyncConnection, row: Any, *, lease_live: bool) -> StopState:
    """The Stop state of `row`, a `conversations` row the caller locked,
    with the cursor of its turn read in this later statement so that it
    sees every cursor write committed before the lock."""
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
    """Whether the latest Stop on conversation row `pk`, which the caller
    locked, names turn `turn_index` (`stop_turn`) and is not the one that
    turn's `StopScope` answered. A `request_cancel` given the turn records
    such a Stop, on a lease claimed for the next turn included."""
    row = (
        await conn.execute(
            text("SELECT stop_id, stop_turn FROM conversations WHERE id = :pk"), {"pk": pk}
        )
    ).one()
    if row.stop_id is None or row.stop_turn != turn_index:
        return False
    cursor = (await conn.execute(_TURN_AT, {"pk": pk, "turn_index": turn_index})).first()
    return cursor is None or cursor.stop_taken_id != row.stop_id
