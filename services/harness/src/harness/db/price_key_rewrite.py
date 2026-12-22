"""Rewrites the keys of the price decisions a conversation stores when part keys change.

`python -m harness.db.price_key_rewrite [--apply] [--conversation PK ...]`
walks the harness's conversations one transaction each.

A decision on a part's prices is stored by its part key, `part_<32 hex>`
(`harness.cards.units.price_decisions.part_key`), in four maps: the open turn's
draft (`turn_price_decisions` in `conversations.turn_state`), each closed turn's
record (`price_decisions` in `conversation_turns.record`), and each turn cursor's
state (`orchestrator:price_decisions`, and the `price_decisions` the prior ledger
carries from earlier turns, `orchestrator:prior_ledger`). The keys the stored
decisions hold were computed from the measure form `old_part_key` freezes: a
part's identity less its window, unit facet and measurement qualifier, with its
currency, as sorted JSON. This job moves each to the key `new_key` gives.

For each conversation:

1. Read its rows in a read-only snapshot that locks nothing; a live lease is `busy`.
   A paused turn holds no lease and counts as idle.
2. With no transaction open, convert the conversation's stored records to `/v2`
   datasets (`Convert`, the harness's
   `harness.turn.conversation.store.convert.converted`, read by name in
   `wired_convert`): each version 1 dataset becomes the dataset dfo-apis imports it
   to, a reading dfo-apis refuses to import becomes a history stub, each card's
   stored lineage (`conversation_card_lineage`) holds version results in place of
   version 1 manifests or is deleted where a member cannot be converted, and the
   conversation is stamped. A stamped conversation converts to itself. A conversion
   that failed for a reason a later run can mend (`ConversionOutcome.TRANSIENT`)
   leaves the conversation as it is, as `transient`.
3. Lock its row `FOR UPDATE NOWAIT` (`harness.db.plan_rewrite.locked`), a refused
   lock or a live lease being `busy`, and read its rows again. Rows that differ from
   the snapshot mean the conversation changed while it was converted: steps 1 to 3
   run once more, and a second change leaves it `busy`.
4. Collect what the conversation holds on record for every spec_id, before and
   after the conversion (`collect`): each spec block (a turn's `turn_specs` row, a
   turn record's `specs`, a held source's block) and each definition (a recorded
   identity, a plan source's identity, a `/v2` definition a fetch or a held source
   read).
5. Compute each spec_id's old keys (`old_keys`) from the conversation before the
   conversion, and its new key (`new_key`) from it after: a version 1 dataset's
   old keys, and the key its block gave with the imported definition
   (`imported_part_key`), move to the new key of the dataset it converted to. An old
   key held in a decision map that maps to two outcomes (two new keys, or a new key
   and none) is a `collision`: the conversation stays as it is.
6. Rewrite the keys of each decision map. A key with one new key moves to it.
   Two keys landing on one key keep the decision a reader of both would read
   (`harness.cards.units.price_decisions.held_decision_at`): a `user` decision
   over any other, else the first held (`merged`). A key no spec_id maps is kept
   and reported (`unmapped`), as is an old key whose spec_id has no new key
   (`no_new_key`). A key that already is a new key is left alone, so a re-run
   changes nothing.
7. Write the converted and rekeyed rows together. A `json` column is re-encoded only
   where its stored text is what its writer's encoder
   (`harness.db.jsonb.to_json_param`) gives for its value (`not_round_trip`
   otherwise). Record the conversation in `plan_rewrite_conversations` under targets
   `v2_conversion` (`CONVERSION_TARGETS`) when this run converted it,
   `v2_conversion_with_refusals` (`CONVERSION_WITH_REFUSALS_TARGETS`) when that
   conversion refused one or more datasets, else `price_key_rewrite`, and the
   before-image of every changed row, the conversation's
   own included, in `plan_rewrite_backup`, and the key of each turn record the
   conversion added under `ADDED_ROW`; bump the conversation's `version` and each
   changed cursor's, and clear a lapsed lease so a stalled holder's writes fail.

The job shares `harness.db.plan_rewrite`'s session lock, so the two never run
together, and takes the migrations' advisory lock in each transaction. The tables
it records in are the migrations' (`0007_rewrite_record_tables.sql`), created
again where `--drop-backup` dropped them.
`plan_rewrite --drop-backup` drops the tables it writes, keeping the before-images
of a conversion younger than `plan_rewrite.ROLLBACK_WINDOW_DAYS` and of one recorded
with refusals at any age.
`python -m harness.db.conversion_restore` puts a converted conversation back to its
before-images, for a rollback to a release that reads version 1 datasets.

This job is the primary conversion path at the `/v2` turn-on: run with `--apply`
until it exits 0, it leaves the load path's conversion (below) the conversations
written between the run and the release.

Modes: the default dry run does every write and rolls back. `--apply` commits.

Output: a start line naming the mode and the `rewrite_id`, one JSON line per
conversation with a change or a problem, naming its row id and public id, the
keys moved, the datasets converted and refused, and up to 20 keys of each
problem, and one summary line counting the conversations converted, those of them
whose conversion refused a dataset (`converted_with_refusals`), the readings
refused by code and the conversations left `transient`. A conversation's
`transient_datasets` holds dataset ids and the component keys of cards whose
conversion failed transiently. A run that converted any conversation with
refusals prints, before the summary, one line of its own
(`price_key_rewrite_refusals`) with their count and row ids. Exit status: 0 when
nothing is left over, conversions with refusals included, 1 when a conversation is
refused or errs, or the database refused, 3 when only `busy` or `transient` conversations remain, 2 on a usage
error or with no database configured.

The key `new_key` gives is the harness's own (`NEW_KEY_FUNCTION`), read by name
in `wired_new_key` alone, and so is the conversion (`CONVERT_FUNCTION`,
`wired_convert`). The command line installs the process's dfo-apis client
(`common.materialisation.records.record_lookup`) at `DFO_APIS_URL` for the
conversion's imports and describes; with no client installed, a conversation
holding a version 1 dataset is `transient`.

`StudioStore.load` runs the same steps on a conversation it finds unstamped
(`convert_conversation`), locking its row alone (`Locking.LOAD`: no advisory lock
and no DDL) and holding no pooled connection while dfo-apis is asked; the load's
call can go once a run reports no conversation left to convert.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import re
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, TextIO, TypeIs

import asyncpg
from common.apis.identity_view import is_version_2
from common.materialisation.records.record_lookup import (
    aclose_record_lookup,
    install_record_lookup,
)
from common.service.failure import describe_failure
from common.service.job import job
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db import plan_rewrite, version_1
from harness.db.engine import DATABASE_NOW, run_job
from harness.db.jsonb import to_json_param
from harness.db.migrate import MIGRATION_CALL_TIMEOUT_S, bound_and_lock
from harness.pipeline.evidence.units import (
    PriceBasis,
    UnitReading,
    read_unit_currency,
    read_unit_dcid,
)
from harness.pipeline.prices import identity_measure_key
from harness.plan.model.requirements import Unit
from harness.plan.search.alternatives import answered_part
from harness.plan.search.answer import source_of_answer
from harness.plan.search.groups import ANSWER_ENTRY_KEY
from harness.plan.terms.workflow import SelectedSource
from harness.settings import Settings

TARGETS_NAME: Final = "price_key_rewrite"
# The targets a rewrite that converted the conversation is recorded under, so a
# restore finds the conversion by its record (`harness.db.conversion_restore`), and
# those of a conversion that refused a dataset, whose before-image
# `plan_rewrite --drop-backup` keeps at any age.
CONVERSION_TARGETS: Final = plan_rewrite.CONVERSION_TARGETS
CONVERSION_WITH_REFUSALS_TARGETS: Final = plan_rewrite.CONVERSION_WITH_REFUSALS_TARGETS
# The prefix of the `plan_rewrite_backup.table_name` of a row the conversion added,
# whose `row` holds the added row's key alone.
ADDED_ROW: Final = "added:"
# The module and name of the harness's key of a part from what is on record.
NEW_KEY_FUNCTION: Final = ("harness.cards.units.price_decisions", "part_key_of_record")
# The module and name of the harness's conversion of a conversation's stored records.
CONVERT_FUNCTION: Final = ("harness.turn.conversation.store.convert", "converted")
_PART_PREFIX: Final = "part_"
_DETAILS: Final = 20

type Json = dict[str, Any]


@dataclass(frozen=True)
class Recorded:
    """What a conversation holds on record for `spec_id`: every spec block stating
    it (`blocks`), and every definition of it (`definitions`): a recorded identity,
    a plan source's identity, or the `/v2` definition dfo-apis stores for it. Each
    is held once, in the order the conversation's rows hold them."""

    spec_id: str
    blocks: tuple[Mapping[str, Any], ...] = ()
    definitions: tuple[Mapping[str, Any], ...] = ()


type NewKey = Callable[[str, Recorded], str | None]


def wired_new_key() -> NewKey:
    """The harness's key of a part from what is on record (`NEW_KEY_FUNCTION`)."""
    module, name = NEW_KEY_FUNCTION
    return getattr(importlib.import_module(module), name)


# --- the old key, frozen -----------------------------------------------------------
# The part key every stored decision was written under. Frozen here, so a change to
# the live key leaves it as the stored keys were computed; pinned by the keys the
# live function gave for the recorded fixtures (`tests/db/test_price_key_rewrite.py`).

_OLD_BASES: Final[dict[str, PriceBasis]] = {"Nominal": "current", "RealValue": "constant"}
# The engine role of each public role a version 2 unit names a currency by.
_OLD_ENGINE_ROLES: Final = {
    "provider": "origin",
    "recipient": "destination",
    "place": "observationAbout",
}


def _old_priceless(identity: object) -> dict[str, Any] | None:
    """`identity` less its window, its unit facet and its measurement qualifier;
    `None` when it is no identity. It names the members itself, so a change to
    `common.apis.identity_view` cannot move a stored key."""
    if not isinstance(identity, Mapping):
        return None
    windows_and_unit = {1: frozenset({"requested_window"}), 2: frozenset({"window", "unit"})}
    left_out = windows_and_unit[2 if identity.get("identity_version") == 2 else 1]
    kept = {k: v for k, v in identity.items() if k not in left_out}
    facets = kept.pop("facets", None)
    if isinstance(facets, Mapping) and (others := {k: v for k, v in facets.items() if k != "unit"}):
        kept["facets"] = others
    shape = kept.get("shape")
    if isinstance(shape, Mapping):
        kept["shape"] = {k: v for k, v in shape.items() if k != "measurement_qualifier"}
    return kept


def _old_requested_unit(identity: object) -> Unit | None:
    """The unit `identity` binds by request: a version 2 identity's top-level `unit`,
    each currency role named by its engine role, else a version 1 identity's
    `facets.unit.request`; `None` for none, or one that is no single `Unit`. It names
    the members itself, so a change to `common.apis.identity_view` cannot move a
    stored key."""
    if not isinstance(identity, Mapping):
        return None
    version = identity.get("identity_version")
    if type(version) is int and version == 2:
        unit = identity.get("unit")
        request = (
            {name: _old_engine_role(name, value) for name, value in unit.items()}
            if isinstance(unit, Mapping)
            else None
        )
    else:
        facets = identity.get("facets")
        unit = facets.get("unit") if isinstance(facets, Mapping) else None
        request = unit.get("request") if isinstance(unit, Mapping) else None
    if not isinstance(request, dict):
        return None
    try:
        return Unit.model_validate(request)
    except ValidationError:
        return None


def _old_engine_role(name: object, value: object) -> object:
    """`value`, a version 2 unit's member `name`, with a currency role named by its
    engine role."""
    role = value.get("role") if isinstance(value, Mapping) else None
    if name in ("currency", "national_currency") and isinstance(role, str):
        return {"role": _OLD_ENGINE_ROLES.get(role, role)}
    return value


def _old_source_unit(source: SelectedSource) -> UnitReading:
    """What `source`'s unit states: a unit it binds by request (`_old_requested_unit`),
    else its unit id's structure, else its measurement qualifier for the prices and its
    label for the currency."""
    requested = _old_requested_unit(source.identity)
    if requested is not None:
        return UnitReading(requested.currency, requested.prices, requested.base_year)
    reading = read_unit_dcid(source.unit_ref)
    if reading.prices is None:
        shape = (source.identity or {}).get("shape")
        qualifier = shape.get("measurement_qualifier") if isinstance(shape, dict) else None
        reading = reading._replace(
            prices=_OLD_BASES.get(qualifier) if isinstance(qualifier, str) else None
        )
    if reading.currency is None:
        reading = reading._replace(currency=read_unit_currency(source.unit_ref, source.unit_label))
    return reading


def _old_measure_key(identity: object, source: SelectedSource | None) -> str | None:
    priceless = _old_priceless(identity)
    if priceless is None:
        return None
    currency = _old_source_unit(source).currency if source is not None else None
    return json.dumps([priceless, currency], sort_keys=True)


def old_part_key(
    spec_id: str,
    *,
    block: Mapping[str, Any] | None,
    definition: Mapping[str, Any] | None = None,
) -> str:
    """The part key the stored decisions on the part `spec_id` were written under:
    a block keeping a `/v2` part read with `definition`, the definition on record
    for its dataset; else the block's own identity; `spec_id` itself with neither."""
    answer = answered_part(block)
    if answer is not None and definition is not None:
        try:
            source: SelectedSource | None = source_of_answer(answer, definition=definition)
        except ValueError:
            source = None
        key = _old_measure_key(definition, source)
    elif block:
        key = _old_measure_key(version_1.block_identity(block), version_1.readable_source(block))
    else:
        key = None
    if key is None:
        return spec_id
    return _PART_PREFIX + hashlib.sha256(key.encode()).hexdigest()[:32]


def imported_part_key(*, block: Mapping[str, Any], definition: Mapping[str, Any]) -> str | None:
    """The part key a decision on a version 1 dataset was written under while the
    harness read it through its import: what `definition`, the identity version 2
    definition dfo-apis imports it to, measures, with the currency the source `block`,
    the dataset's version 1 block, states (`identity_measure_key`). `None` when
    `definition` states no measure."""
    key = identity_measure_key(definition, version_1.readable_source(block))
    if key is None:
        return None
    return _PART_PREFIX + hashlib.sha256(key.encode()).hexdigest()[:32]


def imported_keys(recorded: Recorded, definition: Mapping[str, Any]) -> list[str]:
    """`imported_part_key` of each version 1 block of `recorded` read with
    `definition`, once each."""
    keys = (
        imported_part_key(block=block, definition=definition)
        for block in recorded.blocks
        if answered_part(block) is None
    )
    return [key for key in dict.fromkeys(keys) if key is not None]


def old_keys(recorded: Recorded) -> list[str]:
    """Every part key a stored decision on `recorded.spec_id` can be held under:
    one per block, a `/v2` block once per definition on record."""
    keys: dict[str, None] = {}
    for block in recorded.blocks:
        if answered_part(block) is None:
            keys[old_part_key(recorded.spec_id, block=block)] = None
            continue
        for definition in recorded.definitions:
            keys[old_part_key(recorded.spec_id, block=block, definition=definition)] = None
    return [key for key in keys if key.startswith(_PART_PREFIX)]


# --- what is on record ---------------------------------------------------------------


# A dataset id, as a map keyed by spec_id holds it; other keys (`definition`, `base`,
# `compiled`) name members of a block.
_SPEC_ID: Final = re.compile(r"spec_[0-9a-f]{32}")


def _is_v2_definition(value: object) -> TypeIs[Mapping[str, Any]]:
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
        if _is_v2_definition(definition):
            found.add_definition(spec_id, definition)
    for key, member in value.items():
        if isinstance(key, str) and _SPEC_ID.fullmatch(key) and isinstance(member, Mapping):
            if _is_v2_definition(member):
                found.add_definition(key, member)
            if isinstance(identity := member.get("identity"), Mapping):
                found.add_definition(key, identity)
            if _is_v2_definition(held := member.get("definition")):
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


def wired_convert() -> Convert:
    """The harness's conversion of a conversation's stored records (`CONVERT_FUNCTION`)."""
    module, name = CONVERT_FUNCTION
    return getattr(importlib.import_module(module), name)


# --- the key map and the rewrite ------------------------------------------------------


@dataclass(frozen=True)
class KeyMap:
    """Each old key's outcomes, the new keys of the spec_ids it is an old key of
    (`None` for a spec_id with no new key), and every new key."""

    outcomes: Mapping[str, frozenset[str | None]]
    new_keys: frozenset[str]


def key_map(
    on_record: Mapping[str, Recorded],
    new_key: NewKey,
    *,
    before: Mapping[str, Recorded] | None = None,
    conversion: Conversion | None = None,
) -> KeyMap:
    """The key map of `on_record`, what a conversation holds after `conversion`.

    Each version 1 dataset `conversion` converted keeps, as old keys, those its
    records `before` the conversion give (`old_keys`) and the key its blocks give
    with the definition of the dataset it became (`imported_keys`), the key a decision written while
    it was imported at read was stored under; each moves to that dataset's new key.
    Each one refused keeps its old keys, with no new key."""
    outcomes: dict[str, set[str | None]] = defaultdict(set)
    new_keys: set[str] = set()
    moved = conversion.aliases if conversion is not None else {}
    refused = conversion.refused if conversion is not None else {}
    for spec_id, recorded in on_record.items():
        if spec_id in moved or spec_id in refused:
            continue
        new = new_key(spec_id, recorded)
        if new is not None:
            new_keys.add(new)
        for old in old_keys(recorded):
            outcomes[old].add(new)
    held = before or {}
    for old_id, new_id in moved.items():
        recorded = held.get(old_id)
        converted = on_record.get(new_id)
        if recorded is None or converted is None:
            continue
        new = new_key(new_id, converted)
        definition = next((one for one in converted.definitions if _is_v2_definition(one)), None)
        imported = imported_keys(recorded, definition) if definition is not None else []
        for old in (*old_keys(recorded), *imported):
            if old != new:
                outcomes[old].add(new)
    for old_id in refused:
        if (recorded := held.get(old_id)) is not None:
            for old in old_keys(recorded):
                outcomes[old].add(None)
    return KeyMap({old: frozenset(news) for old, news in outcomes.items()}, frozenset(new_keys))


class Problem(StrEnum):
    COLLISION = "collision"
    NOT_ROUND_TRIP = "not_round_trip"
    UNMAPPED = "unmapped"
    NO_NEW_KEY = "no_new_key"


# The problems that refuse a conversation; the rest are reported only.
_REFUSING: Final = frozenset({Problem.COLLISION, Problem.NOT_ROUND_TRIP})


@dataclass
class KeyRewrite:
    """What a conversation's rewrite moves and finds."""

    moves: dict[str, str] = field(default_factory=dict)
    merged: set[str] = field(default_factory=set)
    problems: dict[Problem, set[str]] = field(default_factory=lambda: defaultdict(set))

    @property
    def refused(self) -> bool:
        return any(self.problems.get(problem) for problem in _REFUSING)


def rekeyed(held: Mapping[str, Any], keys: KeyMap, plan: KeyRewrite) -> dict[str, Any]:
    """The decision map `held` with each key moved by `keys`, noting moves and
    problems in `plan`. Two keys landing on one keep a `user` decision over any
    other, else the first held."""
    out: dict[str, Any] = {}
    for key, decision in held.items():
        target = key
        outcomes = keys.outcomes.get(key)
        if key.startswith(_PART_PREFIX) and key not in keys.new_keys:
            if not outcomes:
                plan.problems[Problem.UNMAPPED].add(key)
            elif len(outcomes) > 1:
                plan.problems[Problem.COLLISION].add(key)
            elif (only := next(iter(outcomes))) is None:
                plan.problems[Problem.NO_NEW_KEY].add(key)
            else:
                target = only
        if target != key:
            plan.moves[key] = target
        if target not in out:
            out[target] = decision
            continue
        if out[target] != decision:
            plan.merged.add(target)
        if _source(decision) == "user" and _source(out[target]) != "user":
            out[target] = decision
    return out


def _source(decision: object) -> object:
    return decision.get("source") if isinstance(decision, Mapping) else None


# Each decision map's place in a column's value, by table: the open turn's draft
# (`harness.turn.conversation.store.serialize.KEY_TURN_PRICE_DECISIONS`), a closed
# turn's record, and a cursor's state (`harness.turn.slots.keys`
# `ORCHESTRATOR_PRICE_DECISIONS_KEY` and `ORCHESTRATOR_PRIOR_LEDGER_KEY`), named as
# stored, since `harness.db` imports no `harness.turn`.
_MAPS: Final[dict[str, tuple[tuple[str, ...], ...]]] = {
    "conversations": (("turn_price_decisions",),),
    "conversation_turns": (("price_decisions",),),
    "conversation_components": (),
    "conversation_card_lineage": (),
    "turn_cursors": (
        ("orchestrator:price_decisions",),
        ("orchestrator:prior_ledger", "price_decisions"),
    ),
}


def _rekeyed_value(value: Any, path: tuple[str, ...], keys: KeyMap, plan: KeyRewrite) -> Any:
    """`value` with the decision map at `path` rekeyed (`rekeyed`), or `value` itself."""
    if not isinstance(value, Mapping):
        return value
    head, *rest = path
    member = value.get(head)
    if not isinstance(member, Mapping):
        return value
    changed = (
        _rekeyed_value(member, tuple(rest), keys, plan) if rest else rekeyed(member, keys, plan)
    )
    if changed == member and list(changed) == list(member):
        return value
    return {**value, head: changed}


# The table of the cards' stored lineages, whose rows the conversion reads with their
# frame's dataset columns (`StoredRow.plain`) and may delete.
_CARD_LINEAGE: Final = "conversation_card_lineage"


@dataclass(frozen=True)
class StoredRow:
    """A row the rewrite reads and may write: its table, key, JSON column text,
    whether the column is `jsonb`, and the whole row (the before-image). A row the
    conversion adds (`added`), a turn record `abandoned` closes, has no text or
    before-image. `plain` holds the text columns read beside the JSON one, a card
    lineage's frame datasets (`spec_id`, `requested_spec_id`)."""

    table: str
    key: tuple[Any, ...]
    column: str
    text: str
    jsonb: bool
    whole: str
    added: bool = False
    plain: Mapping[str, str | None] = field(default_factory=dict)

    def value(self) -> Any:
        """The value the conversion reads: the JSON column's, with the `plain` columns
        beside it as `{**plain, column: value}` where the row has any."""
        loaded = json.loads(self.text)
        return {**self.plain, self.column: loaded} if self.plain else loaded

    def round_trips(self) -> bool:
        """Whether the JSON column's text is what its writer's encoder gives for its
        value, which a `json` column must be for the rewrite to re-encode it."""
        return self.jsonb or to_json_param(json.loads(self.text)) == self.text


# The cursor statuses of a closed turn (`harness.turn.store.CLOSED`).
_CLOSED: Final = frozenset({"done", "failed", "cancelled", "abandoned"})


@dataclass
class Conversation:
    """A conversation's rows, every other JSON value it holds on record (`collect`),
    and the values of its open turn's cursor (`StoredValues.open_turn`)."""

    rows: list[StoredRow]
    on_record: list[object]
    open_turn: list[object] = field(default_factory=list)

    def values(self) -> StoredValues:
        """The values the conversion reads, as stored."""
        loaded = [(row, row.value()) for row in self.rows]
        return StoredValues(
            turn_state=next(value for row, value in loaded if row.table == "conversations"),
            turns=tuple(value for row, value in loaded if row.table == "conversation_turns"),
            components={
                row.key[1]: value for row, value in loaded if row.table == "conversation_components"
            },
            open_turn=tuple(self.open_turn),
            lineages={row.key[1]: value for row, value in loaded if row.table == _CARD_LINEAGE},
        )

    def converted(self, values: StoredValues) -> dict[int, Any]:
        """`values` as each row's value, by row index, a turn record past the
        stored ones added as a row of its own, and `None` for a card lineage
        `values` leaves out, whose row is deleted."""
        out: dict[int, Any] = {}
        positions = {
            row.key[1]: index
            for index, row in enumerate(self.rows)
            if row.table == "conversation_turns"
        }
        pk = self.rows[0].key[0]
        for index, row in enumerate(self.rows):
            if row.table == "conversations":
                out[index] = values.turn_state
            elif row.table == "conversation_components" and row.key[1] in values.components:
                out[index] = values.components[row.key[1]]
            elif row.table == _CARD_LINEAGE:
                out[index] = values.lineages.get(row.key[1])
        for position, record in enumerate(values.turns):
            if position in positions:
                out[positions[position]] = record
                continue
            self.rows.append(
                StoredRow("conversation_turns", (pk, position), "record", "", True, "", added=True)
            )
            out[len(self.rows) - 1] = record
        return out


def on_record_of(conversation: Conversation) -> dict[str, Recorded]:
    """What `conversation` holds on record, by spec_id (`collect`)."""
    return collect([*(row.value() for row in conversation.rows), *conversation.on_record])


def _on_record_after(conversation: Conversation, values: Mapping[int, Any]) -> dict[str, Recorded]:
    """What `conversation` holds on record with each row of `values` as converted."""
    return collect(
        [
            *(
                values[index] if index in values else row.value()
                for index, row in enumerate(conversation.rows)
            ),
            *conversation.on_record,
        ]
    )


def analyse(
    conversation: Conversation,
    new_key: NewKey,
    on_record: Mapping[str, Recorded] | None = None,
    *,
    conversion: Conversion | None = None,
) -> tuple[KeyRewrite, dict[int, str | None]]:
    """The rewrite of `conversation`, keyed over `on_record`, what it holds on record
    (`on_record_of` when `None`), after `conversion` when given: what it moves and
    finds, and each changed row's new value as JSON text, by its index in
    `conversation.rows`, `None` for a row the conversion deletes. A converted
    conversation's rows hold the converted values, rekeyed."""
    before = on_record if on_record is not None else on_record_of(conversation)
    values: dict[int, Any] = {}
    keys: KeyMap
    if conversion is not None and conversion.outcome is ConversionOutcome.CONVERTED:
        values = conversation.converted(conversion.values)
        after = _on_record_after(conversation, values)
        keys = key_map(after, new_key, before=before, conversion=conversion)
    else:
        keys = key_map(before, new_key)
    plan = KeyRewrite()
    texts: dict[int, str | None] = {}
    for index, row in enumerate(conversation.rows):
        stored = None if row.added else row.value()
        value = values.get(index, stored)
        changed = value
        for path in _MAPS[row.table]:
            changed = _rekeyed_value(changed, path, keys, plan)
        compared = row.jsonb or row.table == _CARD_LINEAGE
        if not row.added and (changed is stored or (compared and changed == stored)):
            continue
        if changed is None:
            texts[index] = None
            continue
        if not row.round_trips():
            plan.problems[Problem.NOT_ROUND_TRIP].add(f"{row.table}:{row.key}")
            continue
        texts[index] = to_json_param(changed)
    return plan, texts


# --- the database -------------------------------------------------------------------


async def read(conn: Any, pk: int) -> Conversation:
    rows: list[StoredRow] = []
    conversation = await conn.fetchrow(
        "SELECT turn_state::text AS text, turn_state ->> 'turn_index' AS turn_index, "
        "turn_state ->> 'turn_recorded' AS recorded, row_to_json(c)::text AS whole "
        "FROM conversations c WHERE id = $1",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    rows.append(
        StoredRow(
            "conversations", (pk,), "turn_state", conversation["text"], True, conversation["whole"]
        )
    )
    turns = await conn.fetch(
        "SELECT position, record::text AS text, row_to_json(t)::text AS whole "
        "FROM conversation_turns t WHERE conversation = $1 ORDER BY position",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    rows.extend(
        StoredRow(
            "conversation_turns",
            (pk, record["position"]),
            "record",
            record["text"],
            True,
            record["whole"],
        )
        for record in turns
    )
    components = await conn.fetch(
        "SELECT component_id, entry::text AS text, row_to_json(t)::text AS whole "
        "FROM conversation_components t WHERE conversation = $1 ORDER BY seq",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    rows.extend(
        StoredRow(
            "conversation_components",
            (pk, record["component_id"]),
            "entry",
            record["text"],
            True,
            record["whole"],
        )
        for record in components
    )
    lineages = await conn.fetch(
        "SELECT component_id, spec_id, requested_spec_id, members::text AS text, "
        f"row_to_json(t)::text AS whole FROM {_CARD_LINEAGE} t WHERE conversation = $1 "
        "ORDER BY component_id",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    rows.extend(
        StoredRow(
            _CARD_LINEAGE,
            (pk, record["component_id"]),
            "members",
            record["text"],
            False,
            record["whole"],
            plain={
                "spec_id": record["spec_id"],
                "requested_spec_id": record["requested_spec_id"],
            },
        )
        for record in lineages
    )
    cursors = await conn.fetch(
        "SELECT id, turn_index, status, state::text AS text, row_to_json(t)::text AS whole "
        "FROM turn_cursors t WHERE conversation = $1 ORDER BY id",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    rows.extend(
        StoredRow("turn_cursors", (record["id"],), "state", record["text"], False, record["whole"])
        for record in cursors
    )
    blocks = await conn.fetch(
        "SELECT s.turn, s.block::text AS block FROM turn_specs s "
        "JOIN turn_cursors c ON c.id = s.turn "
        "WHERE c.conversation = $1 ORDER BY c.turn_index, s.seq",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    held = [(record["turn"], json.loads(record["block"])) for record in blocks]
    open_turn: list[object] = []
    turn_index = conversation["turn_index"]
    if conversation["recorded"] != "true" and turn_index is not None:
        for cursor in cursors:
            if str(cursor["turn_index"]) == turn_index and cursor["status"] not in _CLOSED:
                open_turn.append(json.loads(cursor["text"]))
                open_turn.extend(block for turn, block in held if turn == cursor["id"])
    return Conversation(rows, [block for _, block in held], open_turn)


_WHERE: Final = {
    "conversations": "id = $2",
    "conversation_turns": "conversation = $2 AND position = $3",
    "conversation_components": "conversation = $2 AND component_id = $3",
    "turn_cursors": "id = $2",
}


async def _write(
    conn: Any,
    *,
    pk: int,
    lease_lapsed: bool,
    conversation: Conversation,
    texts: Mapping[int, str | None],
    rewrite_id: str,
    targets: str,
) -> None:
    """Write the changed rows `texts` names, deleting each it gives `None`, after
    their before-images and the conversation's own, recorded under `targets`, and
    bump the versions."""
    await plan_rewrite.record(conn, pk=pk, revisions={}, rewrite_id=rewrite_id, targets=targets)
    changed = [conversation.rows[index] for index in sorted(texts)]
    images = [
        (row.table, row.whole)
        for row in (
            conversation.rows[0],
            *(row for row in changed if row.table != "conversations" and not row.added),
        )
    ]
    # A row the conversion adds has no before-image: its key, under `ADDED_ROW`, is
    # what a restore deletes (`harness.db.conversion_restore`).
    images += [
        (
            ADDED_ROW + row.table,
            json.dumps({"conversation": row.key[0], "position": row.key[1]}),
        )
        for row in changed
        if row.added
    ]
    await conn.executemany(
        f"INSERT INTO {plan_rewrite.BACKUP_TABLE} (rewrite_id, conversation, table_name, row) "
        "VALUES ($1, $2, $3, $4::text::json)",
        [(rewrite_id, pk, table, whole) for table, whole in images],
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    for index in sorted(texts):
        row = conversation.rows[index]
        cast = "jsonb" if row.jsonb else "json"
        if row.table == _CARD_LINEAGE:
            await _write_lineage(conn, row, texts[index])
            continue
        if row.added:
            await conn.execute(
                f"INSERT INTO {row.table} (conversation, position, {row.column}) "
                f"VALUES ($2, $3, $1::text::{cast})",
                texts[index],
                *row.key,
                timeout=MIGRATION_CALL_TIMEOUT_S,
            )
            continue
        bump = ", version = version + 1, updated_at = now()" if row.table == "turn_cursors" else ""
        await conn.execute(
            f"UPDATE {row.table} SET {row.column} = $1::text::{cast}{bump} "
            f"WHERE {_WHERE[row.table]}",
            texts[index],
            *row.key,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
    lease = (
        ", lease_segment_id = NULL, lease_owner = NULL, lease_expires_at = NULL"
        if lease_lapsed
        else ""
    )
    await conn.execute(
        f"UPDATE conversations SET version = version + 1, updated_at = now(){lease} WHERE id = $1",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    await conn.execute("SET CONSTRAINTS ALL IMMEDIATE")


async def _write_lineage(conn: Any, row: StoredRow, text: str | None) -> None:
    """Write card lineage `row` as `text`, its value with its frame's datasets
    (`StoredRow.value`), or delete it for `None`."""
    if text is None:
        await conn.execute(
            f"DELETE FROM {_CARD_LINEAGE} WHERE conversation = $1 AND component_id = $2",
            *row.key,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
        return
    value = json.loads(text)
    await conn.execute(
        f"UPDATE {_CARD_LINEAGE} SET spec_id = $1, requested_spec_id = $2, "
        f"{row.column} = $3::text::json WHERE conversation = $4 AND component_id = $5",
        value["spec_id"],
        value["requested_spec_id"],
        to_json_param(value[row.column]),
        *row.key,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )


# --- one conversation -----------------------------------------------------------------


class Outcome(StrEnum):
    """What the rewrite of one conversation did."""

    REWRITTEN = "rewritten"
    UNCHANGED = "unchanged"
    REFUSED = "refused"
    TRANSIENT = "transient"
    BUSY = "busy"
    GONE = "gone"


@dataclass
class Rewritten:
    """The rewrite of one conversation: its `outcome`, what its keys did (`plan`),
    and its conversion (`conversion`, `None` where none ran)."""

    outcome: Outcome
    plan: KeyRewrite | None = None
    conversion: Conversion | None = None


class Locking(StrEnum):
    """How a rewrite takes conversation `pk`'s row.

    `JOB`, the sweep's: under the migrations' advisory lock, its row `FOR UPDATE
    NOWAIT`, so a row another transaction holds is `busy`, and the record's tables
    created where `--drop-backup` dropped them (`plan_rewrite.ensure_tables`).
    `LOAD`, `StudioStore.load`'s: its row `FOR UPDATE`, waiting out another
    transaction's write of it, with no advisory lock and no DDL; the tables are the
    migrations'."""

    JOB = "job"
    LOAD = "load"


async def _locked_row(conn: Any, pk: int, *, locking: Locking, time_sql: str) -> Any:
    """Conversation `pk`'s row, locked as `locking` says; `None` when it is gone.

    Raises:
        plan_rewrite._BusyError: If its lease is live, or, for `Locking.JOB`, another
            transaction holds the row.
    """
    if locking is Locking.JOB:
        await bound_and_lock(conn)
        return await plan_rewrite.locked(conn, pk, lock=True, time_sql=time_sql)
    row = await conn.fetchrow(
        plan_rewrite._CONVERSATION_ROW.format(now=time_sql) + " FOR UPDATE",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    live = row is not None and row["lease_segment_id"] is not None
    if live and row["lease_expires_at"] > row["db_now"]:
        raise plan_rewrite._BusyError
    return row


async def _unlocked(conn: Any, pk: int, *, locking: Locking, time_sql: str) -> Conversation | None:
    """Conversation `pk` as stored, read in one read-only snapshot that locks no row;
    `None` when it is gone. For `Locking.JOB` the snapshot takes the statement bounds
    and the migrations' advisory lock every other transaction of the job takes
    (`bound_and_lock`), so it waits out a migration.

    Raises:
        plan_rewrite._BusyError: If its lease is live.
    """
    async with conn.transaction(isolation="repeatable_read", readonly=True):
        if locking is Locking.JOB:
            await bound_and_lock(conn)
        if await plan_rewrite.locked(conn, pk, lock=False, time_sql=time_sql) is None:
            return None
        return await read(conn, pk)


async def rewrite_conversation(
    conn: Any,
    pk: int,
    *,
    held: Conversation,
    conversion: Conversion,
    new_key: NewKey,
    time_sql: str,
    rewrite_id: str,
    locking: Locking = Locking.JOB,
) -> Rewritten | None:
    """Rewrite conversation `pk` in the open transaction on `conn` as `conversion`
    converted `held`, its rows as read before the conversion ran, and rewrite its
    decision keys; its row taken as `locking` says, writing nothing for any outcome but
    `rewritten`. `None`, writing nothing, when the rows under the lock are not
    `held`: the conversation changed while it was converted. The caller commits or
    rolls back."""
    try:
        row = await _locked_row(conn, pk, locking=locking, time_sql=time_sql)
    except (plan_rewrite._BusyError, asyncpg.LockNotAvailableError):
        return Rewritten(Outcome.BUSY)
    if row is None:
        return Rewritten(Outcome.GONE)
    conversation = await read(conn, pk)
    if conversation != held:
        return None
    plan, texts = analyse(conversation, new_key, conversion=conversion)
    if plan.refused:
        return Rewritten(Outcome.REFUSED, plan, conversion)
    if not texts:
        return Rewritten(Outcome.UNCHANGED, plan, conversion)
    if locking is Locking.JOB:
        await plan_rewrite.ensure_tables(conn)
    await _write(
        conn,
        pk=pk,
        lease_lapsed=row["lease_segment_id"] is not None,
        conversation=conversation,
        texts=texts,
        rewrite_id=rewrite_id,
        targets=_targets(conversion),
    )
    return Rewritten(Outcome.REWRITTEN, plan, conversion)


def _targets(conversion: Conversion) -> str:
    """The targets a rewrite after `conversion` is recorded under."""
    if conversion.outcome is not ConversionOutcome.CONVERTED:
        return TARGETS_NAME
    return CONVERSION_WITH_REFUSALS_TARGETS if conversion.refused else CONVERSION_TARGETS


type Connection = Callable[[], AbstractAsyncContextManager[Any]]


async def converted_rewrite(
    connection: Connection,
    pk: int,
    *,
    new_key: NewKey,
    convert: Convert,
    time_sql: str,
    rewrite_id: str,
    locking: Locking,
    commit: bool,
    deadline_s: float | None = None,
) -> Rewritten:
    """Convert conversation `pk` and rewrite its decision keys, holding no lock and
    no open transaction while `convert` asks dfo-apis: read the rows in a snapshot
    (`_unlocked`), convert them, then, in one transaction on a connection
    `connection` opens, lock the row, check the rows are as read and write
    (`rewrite_conversation`), committed when `commit` and the outcome is
    `rewritten`. A conversation that changed while it was converted is read and
    converted once more, and is `busy` if it changed again.

    Raises:
        TimeoutError: If the conversions have not answered `deadline_s` seconds
            after the call began.
    """
    deadline = None if deadline_s is None else asyncio.get_running_loop().time() + deadline_s
    for _ in range(2):
        async with connection() as conn:
            try:
                held = await _unlocked(conn, pk, locking=locking, time_sql=time_sql)
            except plan_rewrite._BusyError:
                return Rewritten(Outcome.BUSY)
        if held is None:
            return Rewritten(Outcome.GONE)
        async with asyncio.timeout_at(deadline):
            conversion = await convert(held.values())
        if conversion.outcome is ConversionOutcome.TRANSIENT:
            return Rewritten(Outcome.TRANSIENT, conversion=conversion)
        async with connection() as conn:
            transaction = conn.transaction()
            await transaction.start()
            done = False
            try:
                rewritten = await rewrite_conversation(
                    conn,
                    pk,
                    held=held,
                    conversion=conversion,
                    new_key=new_key,
                    time_sql=time_sql,
                    rewrite_id=rewrite_id,
                    locking=locking,
                )
                if commit and rewritten is not None and rewritten.outcome is Outcome.REWRITTEN:
                    await transaction.commit()
                    done = True
            finally:
                if not done:
                    await transaction.rollback()
        if rewritten is not None:
            return rewritten
    return Rewritten(Outcome.BUSY)


async def convert_conversation(
    engine: AsyncEngine,
    pk: int,
    *,
    convert: Convert,
    deadline_s: float,
    time_sql: str = DATABASE_NOW,
) -> Rewritten:
    """Convert conversation `pk` on `engine` and rewrite its decision keys, as a run
    under `Mode.APPLY` does (`converted_rewrite`), keyed by the harness's own key
    (`wired_new_key`), and commit: the conversion `StudioStore.load` runs on a
    conversation it finds unstamped. Each read and the write take a pooled
    connection of their own, and none is held while dfo-apis is asked. Its row is
    locked as a load locks it (`Locking.LOAD`), so a second load that converted
    meanwhile finds the rows changed, converts again and finds the conversation
    stamped (`Outcome.UNCHANGED`).

    Raises:
        TimeoutError: If the conversions have not answered within `deadline_s`.
    """

    @asynccontextmanager
    async def connection() -> AsyncGenerator[Any]:
        async with engine.connect() as sa_conn:
            raw = await sa_conn.get_raw_connection()
            assert raw.driver_connection is not None
            yield raw.driver_connection

    return await converted_rewrite(
        connection,
        pk,
        new_key=wired_new_key(),
        convert=convert,
        time_sql=time_sql,
        rewrite_id=uuid.uuid4().hex,
        locking=Locking.LOAD,
        commit=True,
        deadline_s=deadline_s,
    )


# --- the run ------------------------------------------------------------------------


class Mode(StrEnum):
    DRY_RUN = "dry_run"
    APPLY = "apply"


@dataclass
class Summary:
    mode: Mode
    rewrite_id: str
    conversations: int = 0
    rewritten: int = 0
    keys_moved: int = 0
    converted: int = 0
    with_refusals: list[int] = field(default_factory=list)
    refused: Counter[str] = field(default_factory=Counter)
    reported: Counter[str] = field(default_factory=Counter)
    left: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))

    def line(self) -> Json:
        return {
            "event": "price_key_rewrite_summary",
            "mode": self.mode.value,
            "rewrite_id": self.rewrite_id,
            "conversations": self.conversations,
            "rewritten": self.rewritten,
            "keys_moved": self.keys_moved,
            "converted": self.converted,
            "converted_with_refusals": len(self.with_refusals),
            "refused_readings": dict(sorted(self.refused.items())),
            "transient": len(self.left.get("transient", ())),
            "reported": dict(sorted(self.reported.items())),
            "left": dict(sorted(self.left.items())),
        }

    def status(self) -> int:
        if any(reason not in {"busy", "transient"} for reason in self.left):
            return 1
        return 3 if self.left else 0


def _report(out: TextIO, line: Mapping[str, Any]) -> None:
    print(json.dumps(line, sort_keys=True), file=out, flush=True)


def _summarise(out: TextIO, summary: Summary) -> None:
    """Print the refusals' line when the run converted any conversation with
    refusals, which leaves the exit status alone, then the summary line."""
    if summary.with_refusals:
        _report(
            out,
            {
                "event": "price_key_rewrite_refusals",
                "mode": summary.mode.value,
                "converted_with_refusals": len(summary.with_refusals),
                "conversations": sorted(summary.with_refusals),
            },
        )
    _report(out, summary.line())


def _line(
    pk: int,
    public_id: str | None,
    outcome: str,
    plan: KeyRewrite | None = None,
    conversion: Conversion | None = None,
) -> Json:
    line: Json = {"conversation": pk, "conversation_id": public_id, "outcome": outcome}
    if conversion is not None and conversion.outcome is not ConversionOutcome.STAMPED:
        line["conversion"] = conversion.outcome.value
        for name, held in (
            ("aliases", conversion.aliases),
            ("refused_datasets", conversion.refused),
            ("transient_datasets", conversion.transient),
        ):
            if held:
                line[name] = dict(sorted(held.items())[:_DETAILS])
        if conversion.abandoned:
            line["abandoned"] = True
    if plan is not None:
        line["moved"] = dict(sorted(plan.moves.items()))
        if plan.merged:
            line["merged"] = sorted(plan.merged)
        for problem, keys in sorted(plan.problems.items()):
            if keys:
                line[problem.value] = sorted(keys)[:_DETAILS]
    return line


async def run(
    engine: AsyncEngine,
    *,
    mode: Mode,
    new_key: NewKey,
    convert: Convert,
    conversations: Sequence[int] = (),
    time_sql: str = DATABASE_NOW,
    out: TextIO = sys.stdout,
) -> int:
    """Run `mode` over `conversations` (every conversation when empty) on `engine`,
    converting each by `convert` and keying each part by `new_key`; print the report
    to `out` and return the exit status. `time_sql` is the store's clock
    (`harness.db.engine.DATABASE_NOW`)."""
    summary = Summary(mode=mode, rewrite_id=uuid.uuid4().hex)
    _report(
        out,
        {"event": "price_key_rewrite_start", "mode": mode.value, "rewrite_id": summary.rewrite_id},
    )
    try:
        async with engine.connect() as sa_conn:
            raw = await sa_conn.get_raw_connection()
            conn = raw.driver_connection
            assert conn is not None
            if not await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", plan_rewrite.RUN_LOCK_KEY
            ):
                print("price_key_rewrite: another run holds the lock", file=sys.stderr)
                return 1
            usable = True
            try:
                named = list(dict.fromkeys(conversations))
                records = await conn.fetch(
                    "SELECT id, conversation_id FROM conversations "
                    "WHERE cardinality($1::bigint[]) = 0 OR id = ANY($1::bigint[]) ORDER BY id",
                    named,
                )
                public = {record["id"]: record["conversation_id"] for record in records}
                pks = named or list(public)
                for index, pk in enumerate(pks):
                    try:
                        await _one(
                            conn, summary, pk, public.get(pk), new_key, convert, time_sql, out
                        )
                    except plan_rewrite.DATABASE_ERRORS as exc:
                        summary.left["error"].append(pk)
                        _report(
                            out, {**_line(pk, public.get(pk), "error"), "error": type(exc).__name__}
                        )
                        if plan_rewrite.lost(conn, exc):
                            usable = False
                            summary.left["not_reached"].extend(pks[index + 1 :])
                            break
            finally:
                if usable:
                    await conn.execute("SELECT pg_advisory_unlock($1)", plan_rewrite.RUN_LOCK_KEY)
                else:
                    await sa_conn.invalidate()
    except plan_rewrite.DATABASE_ERRORS as exc:
        print(f"price_key_rewrite: refused: {describe_failure(exc)}", file=sys.stderr)
        _summarise(out, summary)
        return 1
    _summarise(out, summary)
    return summary.status()


async def _one(
    conn: Any,
    summary: Summary,
    pk: int,
    public_id: str | None,
    new_key: NewKey,
    convert: Convert,
    time_sql: str,
    out: TextIO,
) -> None:
    """Convert and rewrite conversation `pk` (`converted_rewrite`), its write committed
    only under `Mode.APPLY`."""
    summary.conversations += 1
    commit = summary.mode is Mode.APPLY
    rewritten = await converted_rewrite(
        lambda: nullcontext(conn),
        pk,
        new_key=new_key,
        convert=convert,
        time_sql=time_sql,
        rewrite_id=summary.rewrite_id,
        locking=Locking.JOB,
        commit=commit,
    )
    plan, conversion = rewritten.plan, rewritten.conversion
    if plan is not None:
        for problem, keys in plan.problems.items():
            summary.reported[problem.value] += len(keys)
    outcome = rewritten.outcome
    if outcome in {Outcome.BUSY, Outcome.GONE, Outcome.TRANSIENT, Outcome.REFUSED}:
        summary.left[outcome.value].append(pk)
        _report(out, _line(pk, public_id, outcome.value, plan, conversion))
        return
    if conversion is not None and conversion.outcome is ConversionOutcome.CONVERTED:
        summary.converted += 1
        if conversion.refused:
            summary.with_refusals.append(pk)
        summary.refused.update(conversion.refused.values())
    if outcome is Outcome.UNCHANGED:
        if plan is not None and plan.problems:
            _report(out, _line(pk, public_id, "unchanged", plan, conversion))
        return
    summary.keys_moved += len(plan.moves) if plan is not None else 0
    summary.rewritten += 1
    _report(
        out,
        _line(pk, public_id, "rewritten" if commit else "would_rewrite", plan, conversion),
    )


# --- the command line ---------------------------------------------------------------


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m harness.db.price_key_rewrite",
        description="Rewrite the keys of stored price decisions to the part keys this "
        "release computes. A dry run, rolled back, unless --apply is given.",
    )
    parser.add_argument("--apply", action="store_true", help="commit each conversation's rewrite")
    parser.add_argument(
        "--conversation",
        type=int,
        action="append",
        default=[],
        metavar="PK",
        help="limit the run to this conversations.id; repeatable",
    )
    return parser.parse_args(argv)


@job(TARGETS_NAME)
def main(argv: Sequence[str] | None = None) -> int:
    """Run the chosen mode and print its report. Returns the exit status."""
    arguments = _arguments(argv)
    mode = Mode.APPLY if arguments.apply else Mode.DRY_RUN
    new_key = wired_new_key()
    convert = wired_convert()

    async def work(engine: AsyncEngine) -> int:
        install_record_lookup(base_url=Settings().dfo_apis_url)
        try:
            return await run(
                engine,
                mode=mode,
                new_key=new_key,
                convert=convert,
                conversations=arguments.conversation,
            )
        finally:
            await aclose_record_lookup()

    return run_job(TARGETS_NAME, work)


if __name__ == "__main__":
    sys.exit(main())
