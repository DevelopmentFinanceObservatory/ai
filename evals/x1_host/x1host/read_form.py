"""What a stored search reading holds once the search that made it is gone.

A public caller hands the prototype `plan` a spec id and nothing of the search that
found it, so the fields that search's request set are unknown to the server.
`spec_only` clears them from a stored reading and names its measure from the spec
block; `evals/x1_host/read_form.py` checks whether the same draft gives the same
plan without them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harness.turn_records import SearchReading

# The fields of `harness.turn_records.SearchReading` that the search request sets
# rather than the dataset the spec id names.
SEARCH_FIELDS = frozenset(
    {
        "text",
        "sentence",
        "departures",
        "candidates",
        "ambiguous_sources",
        "requested_window_kind",
        "asked_roles",
        "open_roles",
        "share_over",
        "unbound_qualifiers",
        "flagged_match",
        "planner_axes",
        "separate",
    }
)


def reading_fields() -> list[str]:
    """Every field a stored search reading has."""
    return list(SearchReading.model_fields)


def spec_only(reading: Mapping[str, Any], blocks: Mapping[str, Any]) -> dict[str, Any]:
    """`reading` with every field its search request set removed. `text`, the
    reading's measure label, becomes the name its spec block gives what it measures
    (`resolved.shape.label`), which the server rebuilds from the spec id; `None`
    where `blocks` holds no name for it."""
    cleared = {key: value for key, value in reading.items() if key not in SEARCH_FIELDS}
    block = blocks.get(reading.get("spec_id") or "") or {}
    cleared["text"] = ((block.get("resolved") or {}).get("shape") or {}).get("label")
    return cleared
