"""Spec blocks keeping a `/v2` part, with the unit options dfo-apis' answer projection
lists on its unit axis."""

from __future__ import annotations

from typing import Any

from harness.plan.search.answer import spec_block_view


def constant_usd(year: int, *, available: bool = True) -> dict[str, Any]:
    """A `/v2` part's unit option in constant `year` US dollars, as dfo-apis' answer
    projection lists one: stating its unit on `params.unit`, with the ready route 5 edit storing the dataset in it, or,
    not `available`, the code route 5 refuses it with."""
    option: dict[str, Any] = {
        "relation": "scope",
        "axis": "unit",
        "label": f"Constant {year} US dollars",
        "active": False,
        "available": available,
    }
    unit = {"currency": "USD", "prices": "constant", "base_year": year}
    option["params"] = {"unit": {**unit, "noun": "US dollars"}}
    return option | (
        {"edit": {"base": "spec_a", "set": {"unit": unit}}}
        if available
        else {"reason": "requested_option_unavailable"}
    )


def v2_block(*options: dict[str, Any]) -> dict[str, Any]:
    """The spec block of a `/v2` part served in current US dollars, listing `options`
    after that unit on its unit axis."""
    part = {
        "index": 0,
        "status": "definite",
        "dataset": {"id": "spec_a", "href": "/v2/datasets/spec_a"},
        "names": [
            {"kind": "unit", "label": "Current US dollars", "node": "CurrencyUSD", "role": "asked"}
        ],
        "coverage": {"from": 2010, "to": 2022, "rows": 13},
        "alternatives": [
            {
                "relation": "scope",
                "axis": "unit",
                "label": "Current US dollars",
                "active": True,
                "available": True,
                "params": {"unit": {"currency": "USD", "prices": "current", "noun": "US dollars"}},
            },
            *options,
        ],
    }
    return spec_block_view(part, part=part)
