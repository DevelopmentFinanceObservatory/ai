"""The planner's session-state writers that set one entry of a stored mapping."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

import pytest
from harness.plan.state.plan_slots import (
    FULL_HISTORIES_STATE_KEY,
    SPEC_SEARCHED_STATE_KEY,
    FullHistory,
    record_spec_searched,
    save_full_history,
)

_AT = dt.datetime(2026, 3, 4, 5, 6, 7, tzinfo=dt.UTC)


@pytest.mark.parametrize(
    ("key", "sibling", "write", "written"),
    [
        (
            FULL_HISTORIES_STATE_KEY,
            {"first_year": 1990, "rows": 12, "source": "earlier release"},
            lambda state: save_full_history(state, "spec_new", FullHistory(2001, 7)),
            {"first_year": 2001, "rows": 7},
        ),
        (
            FULL_HISTORIES_STATE_KEY,
            {"first_year": 1990},
            lambda state: save_full_history(state, "spec_new", None),
            None,
        ),
        (
            SPEC_SEARCHED_STATE_KEY,
            "2026-01-02T03:04:05Z",
            lambda state: record_spec_searched(state, "spec_new", _AT),
            _AT.isoformat(),
        ),
    ],
    ids=["history-extra-member", "history-without-rows", "searched-at-in-z"],
)
def test_a_write_of_one_entry_keeps_every_other_entry_as_stored(
    key: str, sibling: Any, write: Callable[[dict[str, Any]], None], written: Any
) -> None:
    state: dict[str, Any] = {key: {"spec_held": sibling}}

    write(state)

    assert state[key] == {"spec_held": sibling, "spec_new": written}
