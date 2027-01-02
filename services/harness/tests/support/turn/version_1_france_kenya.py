"""A version 1 reading stored before Studio read `/v2` answers: gross aid from France to Kenya in
current prices, offering net disbursements.
"""

from __future__ import annotations

import json
from pathlib import Path

# The price bases and the conversion into US dollars are added, since the recorded search predates
# them.
FRANCE_KENYA = json.loads(
    (
        Path(__file__).parents[4]
        / "data-mcp"
        / "tests"
        / "fixtures"
        / "definitions"
        / "resolve_aid_france_kenya.json"
    ).read_text()
)["parts"][0]["spec"]
FRANCE_KENYA["resolved"].update(
    {
        "price_bases": [
            {"prices": "current", "via": "served"},
            {"prices": "constant", "via": "unit_request"},
        ],
        "unit_conversion": {
            "currencies": [
                {
                    "code": "USD",
                    "noun": "US dollars",
                    "current_years": {"start_year": 2000, "end_year": 2023},
                    "constant_years": {"start_year": 2000, "end_year": 2023},
                    "base_year_min": 2000,
                    "base_year_max": 2023,
                }
            ],
            "default_base_year": 2023,
        },
    }
)


FK_GROSS = FRANCE_KENYA["spec_id"]
