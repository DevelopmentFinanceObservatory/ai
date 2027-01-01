"""The turn's transcript: the agents' records, in the order they were written. The loop writes what
the nodes append at each boundary, so entries after the last boundary die with a crash.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from harness.turn.store import AgentRecord

USER = "user"
PAUSE = "pause"
ANSWER = "answer"


class Transcript:
    """The `stored` records a segment loaded, then everything appended since."""

    def __init__(self, stored: Sequence[AgentRecord] = ()) -> None:
        self._records = list(stored)
        self._written = len(self._records)

    @property
    def records(self) -> tuple[AgentRecord, ...]:
        return tuple(self._records)

    def append(self, record: AgentRecord) -> None:
        self._records.append(record)

    def take(self) -> list[AgentRecord]:
        """The records appended since the last `take`. The caller must write them, since they count
        as written from here on.
        """
        unwritten = self._records[self._written :]
        self._written = len(self._records)
        return unwritten


def user_message(text: str) -> AgentRecord:
    return AgentRecord(agent="loop", kind=USER, body={"text": text})


def pause(
    *, kind: str, interrupt_id: str, round: int, payload: dict[str, Any], message: str
) -> AgentRecord:
    return AgentRecord(
        agent="loop",
        kind=PAUSE,
        body={
            "kind": kind,
            "interrupt_id": interrupt_id,
            "round": round,
            "payload": payload,
            "message": message,
        },
    )


def answer(*, interrupt_id: str, round: int, value: dict[str, Any]) -> AgentRecord:
    return AgentRecord(
        agent="loop",
        kind=ANSWER,
        body={"interrupt_id": interrupt_id, "round": round, "answer": value},
    )
