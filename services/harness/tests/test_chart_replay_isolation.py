"""The chart replay starts from no upstream client an earlier test left held."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from analysis_mcp.runner import derived
from analysis_mcp.runner.derived import runner_holder
from data_mcp.upstream import holder as client_holder

from .support.cards.chart_parity_platform import (
    _APIS_ORIGIN,
    _REAL_RUNNER_CLIENT,
    Platform,
    platform,
)

__all__ = ["platform"]


@pytest.fixture
def _clients_built_under_the_unreachable_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    """What any earlier test that reaches a data-mcp tool or an analysis verb with no
    client set leaves behind: each lazy client, built at the suite's unreachable origin."""
    client_holder.set_client(None)
    client_holder.get_client()
    monkeypatch.setattr(derived, "_default_client", _REAL_RUNNER_CLIENT)
    runner_holder.set(None)
    runner_holder.get()


@pytest.mark.parametrize(
    "client",
    [client_holder.get_client, runner_holder.get],
    ids=["data-mcp-upstream", "analysis-mcp-runner"],
)
def test_the_replay_builds_each_client_at_the_recorded_origin(
    _clients_built_under_the_unreachable_origin: None,
    platform: Platform,
    client: Callable[[], Any],
) -> None:
    assert str(client()._client.base_url).rstrip("/") == _APIS_ORIGIN
