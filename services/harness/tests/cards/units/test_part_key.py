"""One part, one key: every reading of a `/v2` part is decided under the measure of its definition.

`harness.cards.units.price_decisions.part_key` keys a decision on prices by what a part's
identity version 2 definition measures, its window and price basis left out. A version 1
part keys through the definition dfo-apis imports it to, which the conversion of stored
records reads (`tests/db/test_version_1_part_key.py`).
"""

from __future__ import annotations

from typing import Any

import pytest
from harness.cards.units.price_decisions import merged_decisions, part_key
from harness.plan.search.answer import spec_block_view
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import described_part

# A `/v2` definition of US total ODA in current US dollars, as route 6 serves it.
_V2_DEFINITION: dict[str, Any] = identity_v2.made(
    shape={"measure": "dcid:Amount", "population_type": "dcid:ODA"},
    roles={"provider": ["country/USA"]},
    window={"kind": "all"},
    unit={"currency": "USD", "prices": "current"},
)


def _v2_view(dataset: str) -> dict[str, Any]:
    """A route 4 part describing `dataset`, US total ODA served in current US dollars, as
    the readers that read blocks hold it."""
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
    return spec_block_view(part)


def test_window_copies_of_a_v2_measure_key_as_one_part() -> None:
    """Two `/v2` datasets of one measure over other windows, each read with the
    definition dfo-apis stores for it, key as one part; with no definition the
    view keys by its own id, which every window copy changes."""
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
    """A plan takes the unit of the latest decision (`price_plan_reads`), so order counts."""
    held = {"a": {"source": first, "of": "first"}, "b": {"source": "default"}}
    merged = merged_decisions(held, {"a": {"source": second, "of": "second"}})

    assert merged["a"]["of"] == kept
    assert list(merged) == (["a", "b"] if kept == "first" else ["b", "a"])
