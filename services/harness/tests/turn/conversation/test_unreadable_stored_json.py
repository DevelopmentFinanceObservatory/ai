"""Stored JSON this release cannot read is logged by its fields, without its text."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from harness.cards.records.plan import PlanRecord
from harness.db.version_1 import readable_source
from harness.studio.routes import reads
from harness.turn.conversation.digest import validated
from harness.turn.conversation.store import serialize

MARKER = "why did the clinic close"
_STORED = {"event": "plan.proposed", "title": [MARKER], MARKER: MARKER}


@pytest.mark.parametrize(
    "read",
    [
        lambda: validated(PlanRecord, [_STORED], reader="digest", what="plan record"),
        lambda: serialize._loaded_frame({}, 0, _STORED),
        lambda: reads._read_card_change(_STORED),
        lambda: reads._approved_plans([_STORED]),
        lambda: readable_source({"spec_id": "s", "resolved": {"sentence": [MARKER]}}),
    ],
    ids=["plan record", "frame", "card change", "approved plan", "spec block"],
)
def test_an_unreadable_record_is_logged_without_its_text(
    read: Callable[[], Any], caplog: pytest.LogCaptureFixture
) -> None:
    assert not read()

    assert len(caplog.records) == 1
    assert MARKER not in caplog.text
