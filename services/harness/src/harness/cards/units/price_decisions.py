"""Each part's prices decision: the one record of the unit a part is served in, keyed by `part_key`
so that a new search of the part finds it.

A `default` lasts the conversation. A `default_refused` lasts the turn, or until a plan records the
part as `default`. A `user` decision replaces any other, and its `after` is its place among the
user's words, which later words naming other prices replace.

Import no graph state here: the conversation state imports this module.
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

# Marks a conversation with a turn whose record has no `price_decisions`: no part of it is served in
# a default unit.
PRICES_BEFORE_DECISIONS = "prices_before_decisions"


@dataclass(frozen=True)
class Part:
    """A part a decision on prices is keyed by. `spec_id` is the dataset read as it."""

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
    """The identity a decision on a part is keyed by: what its definition measures and its currency,
    without its window and price basis. So two reads over other windows or price bases share the
    key.

    `definition_of` gives the definition on record for a dataset, so a version 1 dataset and its
    `/v2` copies share a key too. It is `spec_id` itself where no version 2 definition is found, as
    for a dataset dfo-apis refuses to import.
    """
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
    """`blocks` include the version 1 blocks a conversion reads."""

    @property
    def spec_id(self) -> str: ...

    @property
    def blocks(self) -> tuple[Mapping[str, Any], ...]: ...

    @property
    def definitions(self) -> tuple[Mapping[str, Any], ...]: ...


def part_key_of_record(spec_id: str, recorded: RecordOfPart) -> str | None:
    """`part_key` from a stored record, `None` when no version 2 definition is on record or none
    gives a key. A version 1 block states no currency here: the conversion gives its key
    (`imported_part_key`).
    """
    definition = next((one for one in recorded.definitions if is_version_2(one)), None)
    if definition is None:
        return None
    block = recorded.blocks[0] if recorded.blocks else None
    key = part_key(spec_id, block=block, definition_of={spec_id: definition}.get)
    return key if key.startswith(_PART_PREFIX) else None


def part_identity(block: Mapping[str, Any] | None, spec_id: str) -> str:
    return part_key(spec_id, block=block)


# A raw spec_id never starts with it.
_PART_PREFIX = "part_"


def _keyed(key: str | None, spec_id: str) -> str:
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
    """A series a default served through also stands for the parts its `links` name."""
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


def held_decision_at(
    turn: Mapping[str, Any], earlier: Mapping[str, Any], keys: Iterable[str]
) -> tuple[dict[str, Any], str] | None:
    """`turn` is read before `earlier`, and a `user` decision under any key wins."""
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
    """The decision on the prices of the part `keys` name, its key and spec_ids, and the key it is
    under. Every reader of a decision follows this rule.

    A writer with no block in reach keys a decision by the raw spec_id, so each stored key that
    `key_of` maps to one of `keys` is read too.
    """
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
    """A decision as the record has it. A `default` or `user` one with no `unit` raises
    `ValueError`, so a writer that cannot read a unit writes nothing.
    """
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
    """A `default` decision replaces a `default_refused` one, and a `user` decision any."""
    source = decision.get("source")
    return source == "user" or (source == "default" and held.get("source") == "default_refused")


def merged_decisions(*held: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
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
    """The decisions that outlast their turn: `default` and `user`."""
    return {
        part: dict(decision)
        for part, decision in decisions.items()
        if decision.get("source") in ("default", "user")
    }


def user_priced_parts(slots: Iterable[str]) -> list[str]:
    """The part each of a plan's decision `slots` keeps to the prices or whole unit the user chose."""
    return [
        slot.removeprefix(prefix)
        for slot in slots
        for prefix in USER_PRICES_SLOT_PREFIXES
        if slot.startswith(prefix)
    ]


def merged_links(*held: Mapping[str, Iterable[Any]]) -> dict[str, list[dict[str, Any]]]:
    """The links of each series a part was served through by default, each once. Two parts whose
    identities differ only in facets the scope replaces can share a series.

    A stored link naming a `sibling`, a reading Search offered as another dataset, is dropped, since
    its series is no re-read of the part in a unit.
    """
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
