"""One part, one key: a decision on prices is keyed by what the `/v2` definition measures, without
its window and price basis.
"""

from __future__ import annotations

from typing import Any

import pytest
from harness.cards.units.price_decisions import merged_decisions, part_key
from harness.plan.search.answer import entry_block
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import described_part

_V2_DEFINITION: dict[str, Any] = identity_v2.made(
    shape={"measure": "dcid:Amount", "population_type": "dcid:ODA"},
    roles={"provider": ["country/USA"]},
    window={"kind": "all"},
    unit={"currency": "USD", "prices": "current"},
)


def _v2_view(dataset: str) -> dict[str, Any]:
    part = described_part(dataset, "US total ODA")
    part["names"] = [
        {
            "about": "unit:",
            "kind": "unit",
            "label": "CurrencyUSD",
            "node": "CurrencyUSD",
            "origin": "asked",
        }
    ]
    return entry_block(part)


def test_window_copies_of_a_v2_measure_key_as_one_part() -> None:
    """With no definition the key is the dataset's id, which every window copy changes."""
    first, second = "spec_" + "1" * 32, "spec_" + "2" * 32
    copy_ = {**_V2_DEFINITION, "window": {"kind": "range", "start_year": 2010, "end_year": 2022}}

    keyed = part_key(first, block=_v2_view(first), definition_of={first: _V2_DEFINITION}.get)

    assert keyed.startswith("part_")
    assert part_key(second, block=_v2_view(second), definition_of={second: copy_}.get) == keyed
    assert part_key(first, block=_v2_view(first)) == first


@pytest.mark.parametrize(
    ("first", "second", "kept"),
    [
        ("default", "default", "first"),
        ("default", "default_refused", "first"),
        ("user", "default", "first"),
        ("default_refused", "default", "second"),
        ("default", "user", "second"),
    ],
)
def test_a_later_decision_replacing_one_on_its_part_is_the_latest_made(
    first: str, second: str, kept: str
) -> None:
    """A plan takes the unit of the latest decision, so order counts."""
    held = {"a": {"source": first, "of": "first"}, "b": {"source": "default"}}
    merged = merged_decisions(held, {"a": {"source": second, "of": "second"}})

    assert merged["a"]["of"] == kept
    assert list(merged) == (["a", "b"] if kept == "first" else ["b", "a"])
