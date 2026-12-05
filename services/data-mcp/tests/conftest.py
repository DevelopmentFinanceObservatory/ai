"""Shared fixtures for the data-mcp test suite.

`_reset_client`, `_reset_store`, `_reset_frame_store`, `_empty_mint_ledger`, `_no_jev_key`
and `_no_held_statistics` are autouse: every test wires its own fake upstream client,
definition store, and (where relevant) frame materialisation store, starts with no mints,
no Jev key and no verified statistics tables held, and nothing should leak
into the next test, including a later test in another package entirely, since this
workspace's whole suite runs in one process (`pyproject.toml`'s root `testpaths`).
Living here once, rather than repeated per test module, keeps that reset behaviour singly
defined; a module that needs the same name importable for its own purposes
(`test_search_tool.py`, re-exported for `test_search_tool_definition_store.py`) imports it
from here rather than redefining it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from common.materialisation.stores.holder import set_store as set_frame_store
from common.moves.rules import jev_settings
from common.service.logging import JSON_FIELDS
from data_mcp import client_holder, get_data_tool
from data_mcp.definition_store import set_store
from data_mcp.mint_ledger import MintLedger
from data_mcp.series_statistics import clear_series_statistics_cache


@pytest.fixture(autouse=True)
async def _reset_client() -> Any:
    yield
    client_holder.set_client(None)


@pytest.fixture(autouse=True)
async def _reset_store() -> Any:
    yield
    set_store(None)


@pytest.fixture(autouse=True)
async def _reset_frame_store() -> Any:
    yield
    set_frame_store(None)


@pytest.fixture(autouse=True)
def _empty_mint_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_data_tool, "_mint_ledger", MintLedger())


@pytest.fixture(autouse=True)
def _no_jev_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No test reaches Jev. A blank `DFO_JEV_API_KEY` reads as unset
    (`common.next_moves.JevSettings`) and outranks a `.env` file's key."""
    monkeypatch.setenv("DFO_JEV_API_KEY", "")
    jev_settings.cache_clear()
    yield
    jev_settings.cache_clear()


@pytest.fixture(autouse=True)
def _no_held_statistics() -> Any:
    clear_series_statistics_cache()
    yield
    clear_series_statistics_cache()


@pytest.fixture
def read_lines(caplog: pytest.LogCaptureFixture) -> Callable[[], list[dict[str, Any]]]:
    """A function returning the JSON fields of each `skill.read` line logged so far."""
    caplog.set_level(logging.INFO, logger="data_mcp.skill_read_log")

    def lines() -> list[dict[str, Any]]:
        return [
            getattr(record, JSON_FIELDS)
            for record in caplog.records
            if record.name == "data_mcp.skill_read_log" and hasattr(record, JSON_FIELDS)
        ]

    return lines
