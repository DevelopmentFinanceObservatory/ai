"""The types `harness.db.price_key_rewrite` and the conversion it runs exchange.

They are defined apart from the job because it runs as `__main__`: a type defined there would exist
twice, and no outcome of one would be an outcome of the other.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, TypeIs

from common.apis.identity_view import is_version_2

from harness.db import version_1
from harness.plan.search.groups import ANSWER_ENTRY_KEY


@dataclass(frozen=True)
class Recorded:
    """Every spec block and definition a conversation has for `spec_id`, each once, in row order."""

    spec_id: str
    blocks: tuple[Mapping[str, Any], ...] = ()
    definitions: tuple[Mapping[str, Any], ...] = ()


# A dataset id. Other keys of a map keyed by one (`definition`, `base`, `compiled`) name members of
# a block.
_SPEC_ID: Final = re.compile(r"spec_[0-9a-f]{32}")


def is_v2_definition(value: object) -> TypeIs[Mapping[str, Any]]:
    return isinstance(value, Mapping) and is_version_2(value)


@dataclass
class _OnRecord:
    blocks: dict[str, dict[str, Mapping[str, Any]]] = field(
        default_factory=lambda: defaultdict(dict)
    )
    definitions: dict[str, dict[str, Mapping[str, Any]]] = field(
        default_factory=lambda: defaultdict(dict)
    )

    def add_block(self, spec_id: str, block: Mapping[str, Any]) -> None:
        self.blocks[spec_id].setdefault(_canonical(block), block)

    def add_definition(self, spec_id: str, definition: Mapping[str, Any]) -> None:
        self.definitions[spec_id].setdefault(_canonical(definition), definition)


def _canonical(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True)


def _walk(value: object, found: _OnRecord) -> None:
    """Add each spec block and definition `value` has, at any depth, to `found`."""
    if isinstance(value, list):
        for member in value:
            _walk(member, found)
        return
    if not isinstance(value, Mapping):
        return
    spec_id = value.get("spec_id")
    if isinstance(spec_id, str):
        definition = value.get("definition")
        if isinstance(value.get(ANSWER_ENTRY_KEY), Mapping) or isinstance(
            version_1.block_identity(value), Mapping
        ):
            found.add_block(spec_id, value)
        if isinstance(identity := value.get("identity"), Mapping):
            found.add_definition(spec_id, identity)
        if is_v2_definition(definition):
            found.add_definition(spec_id, definition)
    for key, member in value.items():
        if isinstance(key, str) and _SPEC_ID.fullmatch(key) and isinstance(member, Mapping):
            if is_v2_definition(member):
                found.add_definition(key, member)
            if isinstance(identity := member.get("identity"), Mapping):
                found.add_definition(key, identity)
            if is_v2_definition(held := member.get("definition")):
                found.add_definition(key, held)
        _walk(member, found)


def collect(values: Iterable[object]) -> dict[str, Recorded]:
    found = _OnRecord()
    for value in values:
        _walk(value, found)
    return {
        spec_id: Recorded(
            spec_id,
            tuple(found.blocks.get(spec_id, {}).values()),
            tuple(found.definitions.get(spec_id, {}).values()),
        )
        for spec_id in dict.fromkeys([*found.blocks, *found.definitions])
    }


@dataclass(frozen=True)
class StoredValues:
    """A conversion that leaves a card's lineage out of `lineages` deletes its row. `open_turn` is
    read only, and empty when the turn is recorded or its cursor is closed.
    """

    turn_state: Mapping[str, Any]
    turns: tuple[Mapping[str, Any], ...] = ()
    components: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    open_turn: tuple[object, ...] = ()
    lineages: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


class ConversionOutcome(StrEnum):
    """What a conversion did: `converted` the records and stamped them, found them
    `stamped` already, or failed `transient`ly and changed nothing."""

    CONVERTED = "converted"
    STAMPED = "stamped"
    TRANSIENT = "transient"


@dataclass(frozen=True)
class Conversion:
    """`transient` has each dataset and card whose import, describe or copy failed for a reason a
    later run can mend, and `refused` each dataset dfo-apis refused to import.
    """

    outcome: ConversionOutcome
    values: StoredValues
    aliases: Mapping[str, str] = field(default_factory=dict)
    refused: Mapping[str, str] = field(default_factory=dict)
    transient: Mapping[str, str] = field(default_factory=dict)
    abandoned: bool = False


type Convert = Callable[[StoredValues], Awaitable[Conversion]]
