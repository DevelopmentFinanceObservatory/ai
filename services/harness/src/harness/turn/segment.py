"""The turn segment lease, which keeps at most one instance streaming a conversation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass


def wire_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


# A crashed owner blocks the conversation for at most this long.
SEGMENT_TTL_S = 45
# Well inside the TTL, so that a slow renewal still lands before the lease lapses.
HEARTBEAT_INTERVAL_S = 5


class SegmentBusy(Exception):  # noqa: N818 -- named for the wire 409, not an error condition
    """A live segment already has this conversation. `retry_after_seconds` is its remaining TTL,
    rounded up.
    """

    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__(
            f"conversation already has a live segment; retry in {retry_after_seconds}s"
        )
        self.retry_after_seconds = retry_after_seconds


class SegmentLost(Exception):  # noqa: N818 -- named for the wire condition, not an error kind
    """The stored live segment is another one: an instance took over after this one's TTL lapsed."""


class DatabaseUnavailable(Exception):  # noqa: N818 -- named for the condition the stream reports
    """The database stayed unreachable until the lease's deadline. The stream ends as a lost segment
    does, leaving the turn as stored.
    """


@dataclass(frozen=True)
class Segment:
    """One claim on a conversation's active stream. Writes are fenced against `id`, never against
    `owner`, which is for logs only.
    """

    id: str
    owner: str
    expires_at: float
