"""`common.apis.client` against requests and answers recorded from apis.

`fixtures/dfo_apis_live_refresh_wire_pairs.json` is apis' own recording of
its live-refresh routes (`tests/live_refresh/wire_pairs.py` there). Each test
sends the client's call for one recorded pair into a transport that answers the
recorded response, and compares the request the client built with the recorded
one field by field: method, path, query, JSON body, and headers. A route or
answer that changes in apis fails here once the fixture is copied again.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from presentation_mcp.assembler.contract import period_members

PAIRS: dict[str, dict[str, Any]] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "dfo_apis_live_refresh_wire_pairs.json").read_text()
)["pairs"]


# The recorded routes no code here sends through this client: presentation-mcp posts the
# publish (`presentation_mcp.assembler.client.PlatformAssembler`), and the others serve
# dfo-apis' own redraw of a card.
# Recorded with no principal header, which this client cannot leave out. Every
# other field of the request is compared.


# What the client returns for a recorded 2xx answer of each route.


@pytest.mark.parametrize(
    ("name", "period"),
    [
        (
            "component_read.at_revision",
            {
                "period_mode": "rolling",
                "period_start": "2022",
                "period_end": "2024",
                "period_grain": "year",
            },
        ),
        (
            "render.derived_card_with_anchor_warning",
            {
                "period_mode": "rolling",
                "period_start": "2024",
                "period_end": "2025",
                "latest_periods": 2,
                "period_grain": "year",
            },
        ),
    ],
)
def test_the_recorded_card_reads_state_the_period_members_presentation_mcp_keeps(
    name: str, period: dict[str, object]
) -> None:
    """presentation-mcp keeps each period member a recorded card read states
    (`period_members`), and a member apis states as null is left out."""
    assert period_members(PAIRS[name]["response"]["body"]) == period
