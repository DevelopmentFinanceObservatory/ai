"""The chart replay starts from no upstream client an earlier test left held."""

from __future__ import annotations

import pytest
from data_mcp.upstream import holder as client_holder

from .support.cards.chart_parity_platform import _APIS_ORIGIN, Platform, platform

__all__ = ["platform"]


@pytest.fixture
def _client_built_under_the_unreachable_origin() -> None:
    """What any earlier test that reaches a data-mcp tool with no client set
    leaves behind: the lazy client, built at the suite's unreachable origin."""
    client_holder.set_client(None)
    client_holder.get_client()


def test_the_replay_builds_its_data_client_at_the_recorded_origin(
    _client_built_under_the_unreachable_origin: None, platform: Platform
) -> None:
    client = client_holder.get_client()

    assert str(client._client.base_url).rstrip("/") == _APIS_ORIGIN
