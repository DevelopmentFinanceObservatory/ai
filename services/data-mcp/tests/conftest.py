"""The suite runs in one process, so a client, frame store or statistics table left set would reach
a later test.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest
from common.materialisation.stores.holder import set_store as set_frame_store
from common.service.logging import JSON_FIELDS
from data_mcp.upstream import holder as client_holder
from testkit.env import no_jev_key  # noqa: F401 -- a fixture, found by name

from .support.skill_bundle import serve_skills  # noqa: F401 -- a fixture, found by name


@pytest.fixture(autouse=True)
async def _reset_client() -> Any:
    yield
    client_holder.set_client(None)


@pytest.fixture(autouse=True)
async def _reset_frame_store() -> Any:
    yield
    set_frame_store(None)


@pytest.fixture
def read_lines(caplog: pytest.LogCaptureFixture) -> Callable[[], list[dict[str, Any]]]:
    caplog.set_level(logging.INFO, logger="data_mcp.skill_read_log")

    def lines() -> list[dict[str, Any]]:
        return [
            getattr(record, JSON_FIELDS)
            for record in caplog.records
            if record.name == "data_mcp.skill_read_log" and hasattr(record, JSON_FIELDS)
        ]

    return lines
