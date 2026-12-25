"""Studio's `make_charts` and `/mcp`'s `chart` decide the same card for the same request.

Each row states one request on one frame, the same for both surfaces: a recipe, the
members of the frame's one plural dimension it shows (all of them, a listed few, or more
than a line draws), and a window (every period, or the latest four). Studio runs
`fetch` and `make_charts` through its `McpExecutor`, `/mcp` its `chart` tool through the
combined server, both in process and end to end (`chart_parity.Surfaces`), and only
dfo-apis' HTTP replies are replayed, from `fixtures/cards/chart_parity/`
(`chart_parity_platform`). A row compares what each surface had dfo-apis store
(`chart_parity.Outcome`): the one accepted `POST /v2/components`, on its source, kind,
select as the series it draws, window, order and change, with the cut its answer states,
or the code it refused with.
An agreeing row asserts the code it expects (`Row.expect`, `_WRITTEN` for a card
written) and then that both outcomes are equal.

The frames are the v2 environment's, minted through Studio's `fetch`, and `/mcp` charts the pair Studio's
frame is served under:

- `open`: DAC2a net ODA to Kenya from every provider over every year (143 providers,
  1960 to 2024), and `closed`, the same spec over the window its definition closes at
  2022 (133 providers, 2015 to 2022);
- `rolling`: the growth of each provider in `open` over the three periods to the
  latest, a rolling frame, and `fixed`, their growth from 2019 to 2022;
- `share`: each provider's aid in `closed` as a per cent of every provider's, in
  `Percent`, a year at a time, and `ratio`, each provider's over the United States';
- `commitments` and `export_credits`: commitments (57 providers) and export credits
  (30 providers) by donor, where two providers alone hold the newest period;
- `life_expectancy`: life expectancy at 1,917 places of mixed levels (countries and
  Eurostat NUTS regions).

A row that diverges today states, for each field that differs, the (Studio, `/mcp`) pair
it expects (`Divergence.pairs`), and asserts those pairs exactly and every other field
equal. It is then marked xfail with the rule that closes it, so a change to either
surface's rule fails it until the row is moved to agreement.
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
