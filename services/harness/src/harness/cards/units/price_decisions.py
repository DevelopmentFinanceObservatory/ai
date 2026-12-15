"""Each part's prices decision: the one record of the unit a part is served in.

A decision (`decided`) is `{"unit", "route", "sibling", "source", "reason"}`
by part key (`part_key`), so a re-search of the part under another
window or spec_id finds it. Its `source` says who decided: `default`, the
part's first read served it through a series in constant prices, `unit` (on
the `route` `harness.cards.units.prices.PriceDefault` names, `sibling` the constant
reading on the `sibling` route), or the user left a unit question to the
harness and the part goes on in its start unit; `default_refused`, that read
served it in `unit`, the unit it is searched in or its scope named (`None`
when the harness reads none), for `reason`, a sentence; or `user`, the user
picked `unit`. A `default` or `user` decision always names its unit, so a
writer that reads none writes no decision. A `default` lasts the
conversation and is written once; a `default_refused` lasts the turn; a
`user` decision replaces any other. These helpers import no graph state, so the conversation state
(`harness.turn.conversation.state`) can read them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, overload

from harness.pipeline.prices import (
    USER_PRICES_SLOT_PREFIXES,
    answer_measure_key,
    measure_key,
    source_measure_key,
)
from harness.plan.search.alternatives import answered_part
from harness.plan.terms.workflow import SelectedSource
from harness.wire.units import UnitChoice

type PriceSource = Literal["default", "default_refused", "user"]

# The prior ledger's mark of a conversation holding a turn whose record has
# no `price_decisions`: no part of it is served in a default
# unit (`harness.turn.conversation.state.ConversationState.prices_before_decisions`).
PRICES_BEFORE_DECISIONS = "prices_before_decisions"


@dataclass(frozen=True)
class Part:
    """A part a decision on prices is keyed by: `key`, its identity
    (`part_key`), `spec_id`, the dataset read as it, and `block`, its block
    on record, `None` when none is held."""

    key: str
    spec_id: str
    block: Mapping[str, Any] | None


def part_key(
    spec_id: str,
    *,
    block: Mapping[str, Any] | None = None,
    source: SelectedSource | None = None,
    definition_of: Callable[[str], Mapping[str, Any] | None] | None = None,
) -> str:
    """The identity a decision on the part `spec_id` is keyed by: what it
    measures, its window and price basis left out, with the currency it is
    served in (`harness.pipeline.prices.measure_key`), as `part_<32 hex>`,
    read from `block` when held, else from `source`, the source a search or a
    resolve stated for it. A block keeping a `/v2` part
    (`harness.plan.search.alternatives.answered_part`) states no definition:
    it is read with the definition on record for its dataset, which
    `definition_of` looks up by spec_id only for such a block
    (`harness.pipeline.prices.answer_measure_key`), so every window copy of one
    `/v2` measure shares a key, and a `/v2` reading of a version 1 dataset keys
    as its resolve block does. Two reads of one dataset over other windows, or
    in another price basis, share it; datasets, measure-changing facets and
    currencies set it apart. `spec_id` itself for a part with no identity
    from either, which is never open to a price choice."""
    answer = answered_part(block)
    definition = (
        definition_of(spec_id) if answer is not None and definition_of is not None else None
    )
    if answer is not None and definition is not None:
        key = answer_measure_key(answer, definition)
    elif block:
        key = measure_key(block)
    elif source is not None:
        key = source_measure_key(source)
    else:
        key = None
    return _keyed(key, spec_id)


def part_identity(block: Mapping[str, Any] | None, spec_id: str) -> str:
    """`part_key` of the part `spec_id` whose block is `block`."""
    return part_key(spec_id, block=block)


# What every part key a part's identity gives starts with; a raw spec_id never does.
_PART_PREFIX = "part_"


def _keyed(key: str | None, spec_id: str) -> str:
    """`key`, a part's `measure_key`, as `part_<32 hex>`; `spec_id` for none."""
    if key is None:
        return spec_id
    return _PART_PREFIX + hashlib.sha256(key.encode()).hexdigest()[:32]


def decision_keys(
    spec_ids: Iterable[str],
    block_of: Callable[[str], Mapping[str, Any] | None],
    links: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    definition_of: Callable[[str], Mapping[str, Any] | None],
) -> list[str]:
    """The identities `spec_ids` stand for (`part_key`, each block read
    through `block_of` and each dataset's definition on record through
    `definition_of`), each series a default served through also standing
    for the parts its `links` name, once each."""
    keys: dict[str, None] = {}

    def key(spec_id: str) -> str:
        return part_key(spec_id, block=block_of(spec_id), definition_of=definition_of)

    for spec_id in spec_ids:
        keys[key(spec_id)] = None
        for link in links.get(spec_id) or ():
            part = link.get("part")
            if isinstance(part, str):
                keys[key(part)] = None
    return list(keys)


def held_decision(
    turn: Mapping[str, Any], earlier: Mapping[str, Any], keys: Iterable[str]
) -> dict[str, Any] | None:
    """The decision on a part's prices held under `keys` (`held_decision_at`),
    `None` when no key holds one."""
    held = held_decision_at(turn, earlier, keys)
    return held[0] if held is not None else None


def held_decision_at(
    turn: Mapping[str, Any], earlier: Mapping[str, Any], keys: Iterable[str]
) -> tuple[dict[str, Any], str] | None:
    """The decision on a part's prices held under `keys`, and the key it is
    held under: each key read in `turn`, the open turn's decisions, else in
    `earlier`, the earlier turns'; a `user` decision under any key wins over
    every other, else the first held. `None` when no key holds one."""
    held: dict[str, Mapping[str, Any]] = {}
    for key in dict.fromkeys(keys):
        one = turn.get(key)
        if one is None:
            one = earlier.get(key)
        if isinstance(one, Mapping):
            held[key] = one
    chosen = next((key for key, one in held.items() if one.get("source") == "user"), None)
    if chosen is None:
        chosen = next(iter(held), None)
    return (dict(held[chosen]), chosen) if chosen is not None else None


def read_decision(
    turn: Mapping[str, Any],
    earlier: Mapping[str, Any],
    *,
    keys: Iterable[str],
    key_of: Callable[[str], str],
) -> tuple[dict[str, Any], str] | None:
    """The decision on the prices of the part `keys` name, its key and its
    spec_ids, and the key it is held under: the one read rule every reader of
    a decision follows.

    A writer with no block in reach keys a decision by the raw spec_id
    (`decision_keys`), so the key set is read from the record as well: every
    key held in `turn` or `earlier` that is no part key (`part_key`) and that
    `key_of`, the reader's resolver, maps to a part key among `keys`, joins
    them. Each key is read as `held_decision_at` reads it. Writes nothing."""
    named = list(dict.fromkeys(keys))
    parts = {key for key in named if key.startswith(_PART_PREFIX)}
    if not parts:
        return held_decision_at(turn, earlier, named)
    resolved: dict[str, str] = {}
    raw = [
        key
        for key in dict.fromkeys((*turn, *earlier))
        if not key.startswith(_PART_PREFIX)
        and key not in named
        and (resolved.get(key) or resolved.setdefault(key, key_of(key))) in parts
    ]
    return held_decision_at(turn, earlier, [*named, *raw])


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
    part a unit row names (`harness.pipeline.prices.USER_PRICES_SLOT_PREFIXES`)."""
    return [
        slot.removeprefix(prefix)
        for slot in slots
        for prefix in USER_PRICES_SLOT_PREFIXES
        if slot.startswith(prefix)
    ]


def merged_links(*held: Mapping[str, Iterable[Any]]) -> dict[str, list[dict[str, Any]]]:
    """The links of each series a `fetch` or a card change served a part
    through by default, over each of `held` in order (series -> links, as
    `harness.turn.slots.keys.ORCHESTRATOR_UNIT_DEFAULTS_KEY` holds them), each
    `{"part", "unit", "sibling", "facets"}` (`harness.cards.units.series.Served.link`)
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
