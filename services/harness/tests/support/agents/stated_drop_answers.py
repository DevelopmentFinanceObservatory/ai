"""Route 4 answers stating the scope choices a recorded spec block dropped, for the
tests of a stated choice Search left out
(`harness.pipeline.translation.stated_drop`)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .route5_wholes import RELEASE, described

# The noun a `/v2` unit option calls each currency these tests read by.
_NOUNS = {"USD": "US dollars"}


def unit_label(unit: Mapping[str, Any]) -> str:
    """The label a `/v2` unit option carries for `unit`, a route 5 `set.unit`."""
    noun = _NOUNS.get(unit["currency"], unit["currency"])
    if unit["prices"] == "constant":
        return f"Constant {unit['base_year']} {noun}"
    return f"Current {noun}"


def stated_drop_part(block: Mapping[str, Any]) -> dict[str, Any]:
    """The `/v2` part route 4 describes the dataset of `block`, a recorded spec block,
    with (`described`): each unavailable scope option with the reason and `why` its
    availability states, the unit its identity's request states as its active unit
    option, settled by the question's words, and each stated entry the block dropped
    as a `stated_choice_not_applied` departure from the option the axis holds."""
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
    """Route 4's one-part definite answer describing the dataset of `block`
    (`stated_drop_part`)."""
    return {"status": "definite", "release": RELEASE, "parts": [stated_drop_part(block)]}
