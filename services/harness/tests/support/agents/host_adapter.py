"""The sector-switched scope builder of the host adapter tests."""

from __future__ import annotations

import copy
from typing import Any


def sector_switched(scope: dict[str, Any]) -> dict[str, Any]:
    """`scope` with its sector switched on the plan card to CRS 120 and 130."""
    switched = copy.deepcopy(scope)
    sector = switched["choices"][0]
    sector["active"] = "sector:120+130"
    switched["entries"] = [
        switched["entries"][1],
        {
            "axis": "sector",
            "option_id": "sector:120+130",
            "provenance": "explicit",
            "concept": "health",
            "origin": {"kind": "choice", "choice_id": sector["id"]},
        },
    ]
    return switched
