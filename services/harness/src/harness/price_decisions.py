"""Each part's prices decision: the one record of the unit a part is served in.

A decision (`decided`) is `{"unit", "route", "sibling", "source", "reason"}`
by part identity (`part_identity`), so a re-search of the part under another
window or spec_id finds it. Its `source` says who decided: `default`, the
part's first read served it through a series in constant prices, `unit` (on
the `route` `harness.turn_records.PriceDefault` names, `sibling` the constant
reading on the `sibling` route), or the user left a unit question to the
harness and the part goes on in its start unit; `default_refused`, that read
served it in `unit`, the unit it is searched in or its scope named (`None`
when the harness reads none), for `reason`, a sentence; or `user`, the user
picked `unit`. A `default` or `user` decision always names its unit, so a
writer that reads none writes no decision. A `default` lasts the
conversation and is written once; a `default_refused` lasts the turn; a
`user` decision replaces any other. These helpers sit apart from
`harness.graph.state` so `harness.studio_state` can read them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal, overload

from submission.prices_choice import USER_PRICES_SLOT_PREFIXES, measure_key

from harness.wire import UnitChoice

type PriceSource = Literal["default", "default_refused", "user"]

# The prior ledger's mark of a conversation holding a turn recorded before
# turn records kept `price_decisions`: no part of it is served in a default
# unit (`harness.studio_state.ConversationState.prices_before_decisions`).
PRICES_BEFORE_DECISIONS = "prices_before_decisions"


def part_identity(block: Mapping[str, Any] | None, spec_id: str) -> str:
    """The identity a decision on the part `spec_id`, whose block is `block`,
    is keyed by: what the block measures, its window and price basis left
    out, with the currency it is served in (`submission.prices_choice.
    measure_key`), as `part_<32 hex>`. Two blocks of one dataset searched over
    other windows, or read in another price basis, share it; datasets,
    measure-changing facets and currencies set it apart. `spec_id` itself
    when `block` states no identity."""
    key = measure_key(block) if block else None
    if key is None:
        return spec_id
    return "part_" + hashlib.sha256(key.encode()).hexdigest()[:32]


def decision_keys(
    spec_ids: Iterable[str],
    block_of: Callable[[str], Mapping[str, Any] | None],
    links: Mapping[str, Iterable[Mapping[str, Any]]],
) -> list[str]:
    """The identities `spec_ids` stand for (`part_identity`, each block read
    through `block_of`), each series a default served through also standing
    for the parts its `links` name, once each."""
    keys: dict[str, None] = {}
    for spec_id in spec_ids:
        keys[part_identity(block_of(spec_id), spec_id)] = None
        for link in links.get(spec_id) or ():
            part = link.get("part")
            if isinstance(part, str):
                keys[part_identity(block_of(part), part)] = None
    return list(keys)


def held_decision(
    turn: Mapping[str, Any], earlier: Mapping[str, Any], keys: Iterable[str]
) -> dict[str, Any] | None:
    """The decision on a part's prices held under `keys`, each read in
    `turn`, the open turn's decisions, else in `earlier`, the earlier
    turns': a `user` decision under any key wins over every other, else the
    first held. `None` when no key holds one."""
    held: list[Mapping[str, Any]] = []
    for key in dict.fromkeys(keys):
        one = turn.get(key)
        if one is None:
            one = earlier.get(key)
        if isinstance(one, Mapping):
            held.append(one)
    chosen = next((one for one in held if one.get("source") == "user"), None)
    if chosen is None and held:
        chosen = held[0]
    return dict(chosen) if chosen is not None else None


type HeldUnit = UnitChoice | Mapping[str, Any]


@overload
def decided(
    unit: HeldUnit,
    *,
    source: Literal["default", "user"],
    sibling: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]: ...


@overload
def decided(
    unit: HeldUnit | None,
    *,
    source: Literal["default_refused"],
    sibling: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]: ...


def decided(
    unit: HeldUnit | None,
    *,
    source: PriceSource,
    sibling: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """A decision as the record holds it. A `default` or `user` decision
    names the unit the part is served in; with `unit` `None` it raises
    `ValueError`, so a writer that cannot read a unit writes nothing."""
    if unit is None and source != "default_refused":
        raise ValueError(f"a {source} prices decision names its unit")
    stated = (
        unit.model_dump(mode="json", exclude_none=True)
        if isinstance(unit, UnitChoice)
        else dict(unit)
        if unit is not None
        else None
    )
    return {
        "unit": stated,
        "route": None if source != "default" else "sibling" if sibling else "unit_request",
        "sibling": sibling,
        "source": source,
        "reason": reason,
    }


def merged_decisions(*held: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The decisions over each of `held` in order: a `user` decision replaces
    any held, any other is kept only where none is held."""
    merged: dict[str, dict[str, Any]] = {}
    for decisions in held:
        for part, decision in decisions.items():
            if not isinstance(decision, Mapping):
                continue
            if part not in merged or decision.get("source") == "user":
                merged[part] = dict(decision)
    return merged


def lasting(decisions: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The decisions of `decisions` that outlast their turn: `default` and
    `user`."""
    return {
        part: dict(decision)
        for part, decision in decisions.items()
        if decision.get("source") in ("default", "user")
    }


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


def merged_links(*held: Mapping[str, Iterable[Any]]) -> dict[str, list[dict[str, Any]]]:
    """The links of each series a `fetch` or a card change served a part
    through by default, over each of `held` in order (series -> links, as
    `harness.graph.state.ORCHESTRATOR_UNIT_DEFAULTS_KEY` holds them), each
    `{"part", "unit", "sibling", "facets"}` (`harness.unit_series.Served.link`)
    once: two parts one identity apart in facets the scope replaces can share
    a series. An entry that is no mapping naming a part is dropped."""
    merged: dict[str, dict[str, dict[str, Any]]] = {}
    for defaults in held:
        for series, links in defaults.items():
            kept = merged.setdefault(series, {})
            for link in links:
                if isinstance(link, Mapping) and isinstance(link.get("part"), str):
                    kept.setdefault(json.dumps(link, sort_keys=True), dict(link))
    return {series: list(links.values()) for series, links in merged.items()}
