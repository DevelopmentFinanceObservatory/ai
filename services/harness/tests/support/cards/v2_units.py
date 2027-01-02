from __future__ import annotations

from typing import Any

from harness.plan.search.answer import entry_block


def constant_usd(year: int, *, available: bool = True) -> dict[str, Any]:
    """A unit option in constant `year` US dollars, with its ready route 5 edit, or when not
    `available` the code route 5 refuses it with.
    """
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


CURRENT_USD = {
    "label": "Current US dollars",
    "params": {"unit": {"currency": "USD", "prices": "current", "noun": "US dollars"}},
}


def unit_option(currency: str, noun: str, *, base_year: int | None = None) -> dict[str, Any]:
    unit: dict[str, Any] = {"currency": currency, "prices": "current"}
    label = f"Current {noun}"
    if base_year is not None:
        unit = {"currency": currency, "prices": "constant", "base_year": base_year}
        label = f"Constant {base_year} {noun}"
    return {
        "relation": "scope",
        "axis": "unit",
        "label": label,
        "active": False,
        "available": True,
        "params": {"unit": {**unit, "noun": noun}},
        "edit": {"base": "spec_a", "set": {"unit": unit}},
    }


def v2_block(
    *options: dict[str, Any],
    served: dict[str, Any] = CURRENT_USD,
    node: str | None = "CurrencyUSD",
    spec_id: str = "spec_a",
) -> dict[str, Any]:
    """The spec block of the `/v2` part `spec_id`, served in the unit option `served` and listing
    `options` after it. A `unit_option` given as `served` is listed active, without its edit.
    """
    part = {
        "index": 0,
        "status": "definite",
        "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        "names": [
            {"kind": "unit", "label": served["label"], "origin": "asked"}
            | ({"node": node} if node is not None else {})
        ],
        "coverage": {"from": 2010, "to": 2022, "rows": 13},
        "alternatives": [
            {key: value for key, value in served.items() if key != "edit"}
            | {"relation": "scope", "axis": "unit", "active": True, "available": True},
            *options,
        ],
    }
    return entry_block(part)
