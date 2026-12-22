"""What the harness stores or streams of a database error holds none of its text."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from asyncpg.exceptions import ConnectionDoesNotExistError
from harness.pipeline.execution import entry
from harness.studio.translate import recording
from harness.turn import loop
from harness.turn.conversation.store.store import StudioStore
from harness.turn.segment import DatabaseUnavailable
from harness.turn.store import TurnStatus
from sqlalchemy.exc import OperationalError

MARKER = "why did the clinic close"


def _database_error() -> Exception:
    driver = ConnectionDoesNotExistError(f"connection closed while sending {MARKER}")
    error = OperationalError(f"UPDATE turns SET question = '{MARKER}'", None, driver)
    error.__cause__ = driver
    return error


async def _write_past_the_lease() -> Exception:
    async def attempt() -> None:
        raise _database_error()

    store: Any = SimpleNamespace(_clock=lambda: 1.0, _lease_deadline=lambda _entry: 0.0)
    entry_: Any = None
    with pytest.raises(DatabaseUnavailable) as raised:
        await StudioStore._retrying(store, entry_, "c1", attempt)
    return raised.value


async def test_what_is_kept_of_a_database_error_names_its_class_alone() -> None:
    error = _database_error()
    unavailable = await _write_past_the_lease()

    for kept in (
        json.dumps(loop.failure("planner", error)),
        str(loop._Closes(TurnStatus.FAILED, error)),
        entry._defect(error),
        json.dumps(recording._raised_refusal(error)),
        str(unavailable),
        json.dumps(loop.failure("planner", unavailable)),
    ):
        assert "ConnectionDoesNotExistError" in kept
        assert MARKER not in kept
