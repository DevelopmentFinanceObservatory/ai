"""Each part's prices decision: the one record of the unit a part is served in.

A decision (`decided`) is `{"unit", "route", "source", "reason"}`
by part key (`part_key`), so a re-search of the part under another
window or spec_id finds it. Its `source` says who decided: `default`, the
part's first read served it through a series in constant prices, `unit`, re-read
in `unit` through a route 5 edit (`route` `unit_request`), or the user left a unit
question to the harness and the part goes on in its start unit; `default_refused`, that read
served it in `unit`, the unit it is searched in or its scope named (`None`
when the harness reads none), for `reason`, a sentence; or `user`, the user
picked `unit`. A `default` or `user` decision always names its unit, so a
writer that reads none writes no decision. A `default` lasts the
conversation and is written once; a `default_refused` lasts the turn, or until a
plan reads the part in another unit and records it as `default`; a `user` decision
replaces any other, and holds as `after` its place among the user's words, which later words
naming other prices replace (`harness.pipeline.evidence.named_prices`). A stored decision may also hold a `sibling`
member, a constant reading Search offered as a dataset of its own, which no reader
reads. These helpers import no graph state, so the conversation state
(`harness.turn.conversation.state`) can read them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, overload

from common.apis.identity_view import is_version_2

from harness.pipeline.evidence.named_prices import words_so_far
from harness.pipeline.prices import (
    USER_PRICES_SLOT_PREFIXES,
    answer_measure_key,
    identity_measure_key,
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
    """The identity a decision on the part `spec_id` is keyed by: what its identity
    version 2 definition measures, its window and price basis left out, with the
    currency it is served in (`harness.pipeline.prices.identity_measure_key`), as
    `part_<32 hex>`.

    The definition is the one on record for the dataset, which `definition_of` looks
    up by spec_id: the definition dfo-apis stores for a `/v2` dataset, the one a stored
    version 1 dataset was converted to among them
    (`harness.turn.conversation.store.convert`), so a version 1 dataset and its `/v2`
    copies share a key. With none on record it is the version 2 definition `source`
    states. The currency is read from the `/v2` part `block` keeps when held, read with
    the definition (`harness.pipeline.prices.answer_measure_key`), else from `source`.
    Two reads of one dataset over other windows, or in another price basis, share the
    key; datasets, measure-changing facets and currencies set it apart. `spec_id`
    itself for a part with no version 2 definition from any of them, such as a version
    1 dataset dfo-apis refuses to import, which is never open to a price choice."""
    definition = definition_of(spec_id) if definition_of is not None else None
    answer = answered_part(block)
    if answer is not None:
        key = answer_measure_key(answer, definition)
    elif definition is not None:
        key = identity_measure_key(definition, source)
    elif source is not None:
        key = source_measure_key(source)
    else:
        key = None
    return _keyed(key, spec_id)


class RecordOfPart(Protocol):
    """What a stored record holds of one part: its `spec_id`, the spec blocks on record
    for it (`blocks`, `/v2` views keeping their part, and the version 1 blocks a
    conversion reads), and the definitions on record for it (`definitions`, the one
    route 6 stores or the one dfo-apis imports a version 1 dataset to)."""

    @property
    def spec_id(self) -> str: ...

    @property
    def blocks(self) -> tuple[Mapping[str, Any], ...]: ...

    @property
    def definitions(self) -> tuple[Mapping[str, Any], ...]: ...


def part_key_of_record(spec_id: str, recorded: RecordOfPart) -> str | None:
    """`part_key` of the part `spec_id` from what a stored record holds of it: keyed by
    the first identity version 2 definition among `recorded.definitions`, read with the
    first of `recorded.blocks` for its currency when it keeps a `/v2` part, else that
    definition's unit. A version 1 block states no currency here; the key it gave read
    through its import is the conversion's (`harness.db.price_key_rewrite.imported_part_key`).
    `None` when no version 2 definition is on record, or none keys (`part_key` answering
    the spec_id itself)."""
    definition = next((one for one in recorded.definitions if is_version_2(one)), None)
    if definition is None:
        return None
    block = recorded.blocks[0] if recorded.blocks else None
    key = part_key(spec_id, block=block, definition_of={spec_id: definition}.get)
    return key if key.startswith(_PART_PREFIX) else None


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
    reason: str | None = None,
    after: tuple[int, int] | None = None,
) -> dict[str, Any]: ...


@overload
def decided(
    unit: HeldUnit | None,
    *,
    source: Literal["default_refused"],
    reason: str | None = None,
    after: tuple[int, int] | None = None,
) -> dict[str, Any]: ...


def decided(
    unit: HeldUnit | None,
    *,
    source: PriceSource,
    reason: str | None = None,
    after: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """A decision as the record holds it. A `default` or `user` decision
    names the unit the part is served in; with `unit` `None` it raises
    `ValueError`, so a writer that cannot read a unit writes nothing. A `user` one holds its
    place among the user's words: `after` those so far (`words_so_far`), or, taken from the
    user's words, `after` the place of those words, which stay the user's newest choice."""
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
        "route": "unit_request" if source == "default" else None,
        "source": source,
        "reason": reason,
        **({"after": list(after or words_so_far())} if source == "user" else {}),
    }


def placed(
    decisions: Mapping[str, Mapping[str, Any]], *, after: tuple[int, int]
) -> dict[str, dict[str, Any]]:
    """`decisions`, each `user` one with no place among the user's words put `after`."""
    return {
        key: {"after": list(after), **decision}
        if decision.get("source") == "user"
        else dict(decision)
        for key, decision in decisions.items()
        if isinstance(decision, Mapping)
    }


def replaces(decision: Mapping[str, Any], held: Mapping[str, Any]) -> bool:
    """Whether `decision` replaces `held` on one part: a `user` decision replaces any, and a
    `default` one a `default_refused`, which lasts the turn only."""
    source = decision.get("source")
    return source == "user" or (source == "default" and held.get("source") == "default_refused")


def merged_decisions(*held: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The decisions over each of `held` in the order they were made, one that `replaces`
    another held on its part taking its own place in it."""
    merged: dict[str, dict[str, Any]] = {}
    for decisions in held:
        for part, decision in decisions.items():
            if not isinstance(decision, Mapping):
                continue
            if part in merged and not replaces(decision, merged[part]):
                continue
            merged.pop(part, None)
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
    `{"part", "unit", "facets"}` (`harness.cards.units.series.Served.link`)
    once: two parts one identity apart in facets the scope replaces can share
    a series. An entry that is no mapping naming a part is dropped. A stored link
    may name a `sibling`, a constant reading Search offered as a dataset of its
    own: a link naming one is dropped, since its series is no re-read of the part
    in a unit, and an empty `sibling` member is left out."""
    merged: dict[str, dict[str, dict[str, Any]]] = {}
    for defaults in held:
        for series, links in defaults.items():
            kept = merged.setdefault(series, {})
            for link in links:
                if not isinstance(link, Mapping) or not isinstance(link.get("part"), str):
                    continue
                if link.get("sibling") is not None:
                    continue
                read = {key: value for key, value in link.items() if key != "sibling"}
                kept.setdefault(json.dumps(read, sort_keys=True), read)
    return {series: list(links.values()) for series, links in merged.items()}
