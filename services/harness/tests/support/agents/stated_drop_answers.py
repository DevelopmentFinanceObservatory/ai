from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .route5_wholes import described, described_answer

_NOUNS = {"USD": "US dollars"}


def unit_label(unit: Mapping[str, Any]) -> str:
    noun = _NOUNS.get(unit["currency"], unit["currency"])
    if unit["prices"] == "constant":
        return f"Constant {unit['base_year']} {noun}"
    return f"Current {noun}"


def stated_drop_part(block: Mapping[str, Any]) -> dict[str, Any]:
    """The `/v2` part describing the dataset of `block`, with each unavailable scope option's reason
    and each dropped stated entry as a `stated_choice_not_applied` departure.
    """
    part = described(block)
    identity = (block.get("definition") or {}).get("identity") or {}
    request = ((identity.get("facets") or {}).get("unit") or {}).get("request")
    if isinstance(request, Mapping) and request.get("currency") and request.get("prices"):
        unit = {key: request[key] for key in ("currency", "prices", "base_year") if key in request}
        part["alternatives"].append(
            {
                "relation": "scope",
                "axis": "unit",
                "label": unit_label(unit),
                "active": True,
                "available": True,
                "settled_by": "asked",
                "params": {
                    "unit": {**unit, "noun": _NOUNS.get(unit["currency"], unit["currency"])}
                },
            }
        )
    scope = block["resolved"].get("scope_choices") or {}
    availability = {
        option["option_id"]: option.get("availability") or {}
        for choice in scope.get("choices") or ()
        for option in choice.get("options") or ()
    }
    for alternative in part["alternatives"]:
        held = availability.get(alternative.get("id"), {})
        if held.get("status") == "unavailable":
            alternative["reason"] = held.get("code")
            if isinstance(why := (held.get("detail") or {}).get("why"), str):
                alternative["params"] = {"why": why}
    active = {choice["axis"]: choice["active"] for choice in scope.get("choices") or ()}
    part["departures"] = [
        {
            "code": "stated_choice_not_applied",
            "about": f"{dropped['entry']['axis']}:",
            "asked": {"id": dropped["entry"]["option_id"]},
            **(
                {"served": {"id": served}}
                if (served := active.get(dropped["entry"]["axis"]))
                else {}
            ),
        }
        for dropped in scope.get("dropped_entries") or ()
    ]
    return {**part, "index": 0, "warnings": []}


def stated_drop_answer(block: Mapping[str, Any]) -> dict[str, Any]:
    return described_answer(stated_drop_part(block))
