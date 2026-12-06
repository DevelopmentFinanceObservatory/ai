"""The turn segment lease: `Segment`, its timings and the errors a lost or busy segment raises."""

from __future__ import annotations

import uuid
from dataclasses import dataclass


def _wire_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


# A conversation's active stream may run on any instance; this is the
# lease that keeps at most one running at a time. TTL 45s means a crashed
# owner blocks the conversation for at most that long before another
# instance can take over.
SEGMENT_TTL_S = 45
# How often a stream's heartbeat renews the live segment's lease
# (`harness.turn.loop.run_segment`, `harness.studio.routes.StudioRunner._heartbeat`),
# well inside the TTL so a slow renewal still lands before it lapses.
HEARTBEAT_INTERVAL_S = 5


class SegmentBusy(Exception):  # noqa: N818 -- named for the wire 409, not an error condition
    """Raised by `StudioStore.claim_segment` when a live segment already
    owns this conversation. `retry_after_seconds` is the ceiling of its
    remaining TTL, the wait before a fresh claim can succeed."""

    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__(
            f"conversation already has a live segment; retry in {retry_after_seconds}s"
        )
        self.retry_after_seconds = retry_after_seconds


class SegmentLost(Exception):  # noqa: N818 -- named for the wire condition, not an error kind
    """Raised by `StudioStore`'s fenced writes (`change_canvas`) when the
    stored live segment is no longer the one the call writes on behalf of. Another
    instance took over after this one's TTL lapsed."""


class DatabaseUnavailable(Exception):  # noqa: N818 -- named for the condition the stream reports
    """Raised by `StudioStore`'s retried write
    (`change_canvas`) when the database stayed unreachable
    until the lease's deadline. The stream ends as a lost segment does,
    leaving the turn as stored, since no close could be saved either."""


@dataclass(frozen=True)
class Segment:
    """One durable claim on a conversation's active stream, the lease
    columns of its stored row. `id` is the fencing token
    `StudioStore.claim_segment` mints; every later write on behalf of this
    segment (`renew`, `change_canvas`) is fenced against it, never against
    `owner`. `owner` is the claiming instance's id, carried for logs only.
    `expires_at` is a wall-clock epoch second past which the claim is dead
    and takeable. The Stop requests made of the conversation live in columns
    of their own (`harness.studio_store.StopState`)."""

    id: str
    owner: str
    expires_at: float
