"""What a conversation holds on record, and what converting it to `/v2` datasets gives.

`harness.db.price_key_rewrite` runs the conversion and
`harness.turn.conversation.store.convert` performs it, so the types the two exchange are
defined here, apart from both. The job runs as a program (`python -m`), which loads its
file as `__main__`: a type defined there would exist twice, once for the job and once for
the conversion that imports it, and no outcome of one would be an outcome of the other.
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
    """What a conversation holds on record for `spec_id`: every spec block stating
    it (`blocks`), and every definition of it (`definitions`): a recorded identity,
    a plan source's identity, or the `/v2` definition dfo-apis stores for it. Each
    is held once, in the order the conversation's rows hold them."""

    spec_id: str
    blocks: tuple[Mapping[str, Any], ...] = ()
    definitions: tuple[Mapping[str, Any], ...] = ()


# A dataset id, as a map keyed by spec_id holds it; other keys (`definition`, `base`,
# `compiled`) name members of a block.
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
    """Add each spec block and definition `value` holds, at any depth, to `found`.

    A spec block names its `spec_id` and states its definition's identity, or keeps
    a `/v2` part (`ANSWER_ENTRY_KEY`). A mapping naming a `spec_id` beside an
    `identity` (a plan source) or a `/v2` `definition` (a held or compiled pin)
    states that spec_id's definition, as does a mapping keyed by a spec_id holding a
    `/v2` definition, a recorded identity's `identity`, or a held source's `/v2`
    `definition`."""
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
    """What `values`, a conversation's stored JSON values, hold on record, by spec_id."""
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


# --- the conversion ------------------------------------------------------------------


@dataclass(frozen=True)
class StoredValues:
    """A conversation's stored values the conversion reads and writes: its
    `conversations.turn_state`, each `conversation_turns.record` by position, and each
    `conversation_components.entry` by component id. `lineages` holds each card's
    stored lineage (`conversation_card_lineage`) by component id, as
    `{"spec_id", "requested_spec_id", "members"}`; a conversion that leaves a card's
    lineage out deletes its row. `open_turn` holds, read only, the state of the open
    turn's cursor and the blocks of its `turn_specs` rows, empty when the turn is
    recorded or its cursor is closed."""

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
    """A conversion's outcome and the values it leaves (`values`, the values it read
    unless `converted`): `aliases`, each version 1 dataset converted, to the `/v2`
    dataset it became; `refused`, each one dfo-apis refused to import, to the code it
    refused with; `transient`, each one whose import or describe failed for a
    reason a later run can mend, and each card, by component key, whose route 5 or
    route 6 copy failed likewise, to its code; and whether the open turn was closed
    `abandoned`."""

    outcome: ConversionOutcome
    values: StoredValues
    aliases: Mapping[str, str] = field(default_factory=dict)
    refused: Mapping[str, str] = field(default_factory=dict)
    transient: Mapping[str, str] = field(default_factory=dict)
    abandoned: bool = False


type Convert = Callable[[StoredValues], Awaitable[Conversion]]
