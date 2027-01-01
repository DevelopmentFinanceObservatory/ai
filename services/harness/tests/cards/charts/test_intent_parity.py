"""Studio's `make_charts` and `/mcp`'s `chart` decide the same card for the same request.

Both run in process and end to end, with only dfo-apis' HTTP replies replayed from
`fixtures/cards/chart_parity/`.

A row that diverges states the (Studio, `/mcp`) pair it expects for each field (`Divergence.pairs`)
and is marked xfail with the rule that closes it, so a change to either surface's rule fails it
until the row is moved to agreement.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import pytest

from ...support.cards.chart_intent_parity import (
    ROWS,
    Divergence,
    Row,
    held_frame,
    requests,
)
from ...support.cards.chart_parity import (
    Outcome,
    surfaces,
)
from ...support.cards.chart_parity_platform import Platform, platform

__all__ = ["platform"]


def _diverges(reason: str, **pairs: tuple[Any, Any]) -> Divergence:
    return Divergence(reason=reason, pairs=pairs)


@pytest.mark.parametrize("row", [pytest.param(row, id=name) for name, row in ROWS.items()])
async def test_studio_and_mcp_store_the_same_card(row: Row, platform: Platform) -> None:
    async with surfaces(platform) as s:
        held = await held_frame(s, row.frame)
        studio_request, mcp_request = requests(row, held)
        studio = await s.studio_chart(held, studio_request)
        mcp = await s.mcp_chart(held, mcp_request)
    if row.divergence is None:
        assert studio.code == row.expect
        # A reader is told that a card of every member draws some of them.
        assert (studio.cut is not None) == (row.show == "all" and row.expect is None)
        assert mcp == studio
        return
    pairs = dict(row.divergence.pairs)
    assert {name: (studio.get(name), mcp.get(name)) for name in pairs} == pairs
    agreed = [f.name for f in fields(Outcome) if f.name not in pairs]
    assert [studio.get(name) for name in agreed] == [mcp.get(name) for name in agreed]
    pytest.xfail(row.divergence.reason)
