"""What no `fetch` defaults the prices of: the entries of the closed set.

The set (`harness.graph.state.ORCHESTRATOR_PRICES_CLOSED_KEY`, and the
earlier turns' in the prior ledger) holds spec_ids and measures
(`submission.prices_choice.measure_key`), so a re-search, another count or a
sibling of a closed measure is closed too. These helpers sit apart from
`harness.graph.state` so `harness.studio_state` can read them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from submission.prices_choice import USER_PRICES_SLOT_PREFIXES, measure_key


def closing(
    spec_ids: Iterable[str], block_of: Callable[[str], Mapping[str, Any] | None]
) -> list[str]:
    """`spec_ids`, and the measure (`measure_key`) of each whose block
    `block_of` gives, as `harness.graph.state.ORCHESTRATOR_PRICES_CLOSED_KEY`
    holds them: a
    re-search, another count or a sibling of a closed measure is closed too."""
    entries = list(spec_ids)
    for spec_id in list(entries):
        block = block_of(spec_id)
        if block is not None and (key := measure_key(block)) is not None:
            entries.append(key)
    return list(dict.fromkeys(entries))


def user_priced_parts(slots: Iterable[str]) -> list[str]:
    """The part each of `slots`, a plan's decision slots, holds to the prices
    or the whole unit the user chose: the part a prices row names, the lead
    part a unit row names (`submission.prices_choice.USER_PRICES_SLOT_PREFIXES`)."""
    return [
        slot.removeprefix(prefix)
        for slot in slots
        for prefix in USER_PRICES_SLOT_PREFIXES
        if slot.startswith(prefix)
    ]


def merged_defaults(*held: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """The parts each series a `fetch` served by default stood for, over each
    of `held` in order (series -> parts, as
    `harness.graph.state.ORCHESTRATOR_UNIT_DEFAULTS_KEY` holds them): two parts
    one identity apart in facets the scope replaces can share a series."""
    merged: dict[str, list[str]] = {}
    for defaults in held:
        for series, parts in defaults.items():
            merged[series] = list(dict.fromkeys([*merged.get(series, ()), *parts]))
    return merged
