"""The verdict table on readers used during rollback."""

import pytest

from .test_record_verdict_readers import _READERS, _TABLE, _check_reader
from .test_record_verdict_readers import _snapshots as _snapshots  # noqa: PLC0414 -- register fixture


@pytest.mark.usefixtures("_snapshots")
@pytest.mark.parametrize("reader", [reader for reader in _READERS if reader != "chart_rows"])
@pytest.mark.parametrize("outcome", list(_TABLE))
async def test_rollback_readers_answer_every_outcome_as_the_table_says(
    monkeypatch: pytest.MonkeyPatch, outcome: str, reader: str
) -> None:
    await _check_reader(monkeypatch, outcome, reader)
