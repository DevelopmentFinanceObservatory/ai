"""Converts stored conversations to `/v2` datasets and rewrites the part keys of their price
decisions.

No lock and no transaction is held while dfo-apis is asked: the rows are read in a snapshot,
converted, then locked and compared with the snapshot before the write. A key that already is a new
key is left alone, so a re-run changes nothing. `StudioStore.load` runs the same steps on a
conversation it finds unstamped.

The report has no public id (`conversations.conversation_id`), which opens a guest's conversation.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import importlib
import json
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, TextIO

import asyncpg
from common.apis.auth import mints_tokens
from common.materialisation.records.record_lookup import (
    aclose_record_lookup,
    install_record_lookup,
)
from common.service.failure import describe_failure
from common.service.job import job
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db import plan_rewrite, version_1
from harness.db.conversion import (
    Conversion,
    ConversionOutcome,
    Convert,
    Recorded,
    StoredValues,
    collect,
    is_v2_definition,
)
from harness.db.engine import DATABASE_NOW, run_job
from harness.db.errors import driver_connection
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
from harness.plan.terms.workflow import SelectedSource
from harness.settings import Settings

TARGETS_NAME: Final = "price_key_rewrite"
# A conversion that refused a dataset is recorded apart, since `--drop-backup` keeps its
# before-image at any age.
CONVERSION_TARGETS: Final = plan_rewrite.CONVERSION_TARGETS
CONVERSION_WITH_REFUSALS_TARGETS: Final = plan_rewrite.CONVERSION_WITH_REFUSALS_TARGETS
# Prefixes the `plan_rewrite_backup.table_name` of a row the conversion added, whose `row` has only
# the added row's key.
ADDED_ROW: Final = "added:"
NEW_KEY_FUNCTION: Final = ("harness.cards.units.price_decisions", "part_key_of_record")
CONVERT_FUNCTION: Final = ("harness.turn.conversation.store.convert", "converted")
# The default for `--at-once`, and so the most conversations whose rows are in memory. A describe is
# seconds of processor time on dfo-apis, so past the servers it runs on, more at once only makes
# each slower, until they pass its 90 s and are thrown away.
CONVERSATIONS_AT_ONCE: Final = 4
# No reader waits on the job, and a conversation converted without its currencies offers few units
# until a later turn reads the dataset. One read can take about five minutes where dfo-apis is slow.
CURRENCY_DEADLINE_S: Final = 600.0
_PART_PREFIX: Final = "part_"
_DETAILS: Final = 20

type Json = dict[str, Any]


type NewKey = Callable[[str, Recorded], str | None]


def wired_new_key() -> NewKey:
    module, name = NEW_KEY_FUNCTION
    return getattr(importlib.import_module(module), name)


# The part key every stored decision was written under, frozen here, so a change to the live key
# leaves it as the stored keys were computed.

_OLD_BASES: Final[dict[str, PriceBasis]] = {"Nominal": "current", "RealValue": "constant"}
_OLD_ENGINE_ROLES: Final = {
    "provider": "origin",
    "recipient": "destination",
    "place": "observationAbout",
}


def _old_priceless(identity: object) -> dict[str, Any] | None:
    """`identity` less its window, unit facet and measurement qualifier. It names the members
    itself, so a change to `common.apis.identity_view` cannot move a stored key.
    """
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
    """The unit `identity` binds by request, in either version. It names the members itself, so a
    change to `common.apis.identity_view` cannot move a stored key.
    """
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
    role = value.get("role") if isinstance(value, Mapping) else None
    if name in ("currency", "national_currency") and isinstance(role, str):
        return {"role": _OLD_ENGINE_ROLES.get(role, role)}
    return value


def _old_source_unit(source: SelectedSource) -> UnitReading:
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
    """The part key decisions on `spec_id` were written under: from `definition` for a block keeping
    a `/v2` part, else from the block's identity, else `spec_id` itself.
    """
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
    """The part key a decision on a version 1 dataset was written under while the harness read it
    through its import: the measure of the imported `definition` with the currency `block`
    states. `None` when `definition` states no measure.
    """
    key = identity_measure_key(definition, version_1.readable_source(block))
    if key is None:
        return None
    return _PART_PREFIX + hashlib.sha256(key.encode()).hexdigest()[:32]


def imported_keys(recorded: Recorded, definition: Mapping[str, Any]) -> list[str]:
    keys = (
        imported_part_key(block=block, definition=definition)
        for block in recorded.blocks
        if answered_part(block) is None
    )
    return [key for key in dict.fromkeys(keys) if key is not None]


def old_keys(recorded: Recorded) -> list[str]:
    keys: dict[str, None] = {}
    for block in recorded.blocks:
        if answered_part(block) is None:
            keys[old_part_key(recorded.spec_id, block=block)] = None
            continue
        for definition in recorded.definitions:
            keys[old_part_key(recorded.spec_id, block=block, definition=definition)] = None
    return [key for key in keys if key.startswith(_PART_PREFIX)]


def wired_convert(at_once: int = CONVERSATIONS_AT_ONCE) -> Convert:
    """Its calls take permits made here, which no serving process's conversion shares, enough for
    `at_once` conversations not to wait for each other's.
    """
    module, name = CONVERT_FUNCTION
    converted = importlib.import_module(module)
    calls = at_once * converted.CONVERSATION_CONCURRENCY
    return functools.partial(
        getattr(converted, name),
        currency_deadline_s=CURRENCY_DEADLINE_S,
        remote_permits=asyncio.Semaphore(calls),
        currency_permits=asyncio.Semaphore(calls),
    )


@dataclass(frozen=True)
class KeyMap:
    """Each old key's new keys, one per spec_id it is an old key of (`None` for one with no new
    key), and every new key.
    """

    outcomes: Mapping[str, frozenset[str | None]]
    new_keys: frozenset[str]


def key_map(
    on_record: Mapping[str, Recorded],
    new_key: NewKey,
    *,
    before: Mapping[str, Recorded] | None = None,
    conversion: Conversion | None = None,
) -> KeyMap:
    """The key map of `on_record`, what a conversation has after `conversion`.

    A converted version 1 dataset keeps as old keys those its records `before` the conversion give,
    and the key its blocks give with the imported definition, which decisions written while it was
    imported at read are under. A refused one keeps its old keys with no new key.
    """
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
        definition = next((one for one in converted.definitions if is_v2_definition(one)), None)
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
    NOT_ROUND_TRIP = "not_round_trip"
    UNMAPPED = "unmapped"
    NO_NEW_KEY = "no_new_key"


_REFUSING: Final = frozenset({Problem.NOT_ROUND_TRIP})


@dataclass
class KeyRewrite:
    moves: dict[str, list[str]] = field(default_factory=dict)
    merged: set[str] = field(default_factory=set)
    problems: dict[Problem, set[str]] = field(default_factory=lambda: defaultdict(set))

    @property
    def refused(self) -> bool:
        return any(self.problems.get(problem) for problem in _REFUSING)


def rekeyed(held: Mapping[str, Any], keys: KeyMap, plan: KeyRewrite) -> dict[str, Any]:
    """`held` with each decision under every new key of its old one: datasets that shared a key were
    all served by it, and `/v2` can tell them apart. Two keys landing on one keep a `user`
    decision over any other, else the first held.
    """
    out: dict[str, Any] = {}
    for key, decision in held.items():
        targets = [key]
        if key.startswith(_PART_PREFIX) and key not in keys.new_keys:
            outcomes = keys.outcomes.get(key)
            if not outcomes:
                plan.problems[Problem.UNMAPPED].add(key)
            elif new := sorted(one for one in outcomes if one is not None):
                targets = plan.moves[key] = new
            else:
                plan.problems[Problem.NO_NEW_KEY].add(key)
        for target in targets:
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


# Each decision map's place in a column's value, named as stored, since `harness.db` imports no
# `harness.turn`.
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


# The conversion may delete rows of this table.
_CARD_LINEAGE: Final = "conversation_card_lineage"


@dataclass(frozen=True)
class StoredRow:
    """A row the rewrite reads and may write. One the conversion adds (`added`) has no text or
    before-image. `plain` has the text columns read beside the JSON one.
    """

    table: str
    key: tuple[Any, ...]
    column: str
    text: str
    jsonb: bool
    whole: str
    added: bool = False
    plain: Mapping[str, str | None] = field(default_factory=dict)

    def value(self) -> Any:
        """The value the conversion reads: the JSON column's, as `{**plain, column: value}` where
        the row has `plain` columns.
        """
        loaded = json.loads(self.text)
        return {**self.plain, self.column: loaded} if self.plain else loaded

    def round_trips(self) -> bool:
        """Whether the column's text is what its writer's encoder gives for its value. A `json`
        column is re-encoded only then.
        """
        return self.jsonb or to_json_param(json.loads(self.text)) == self.text


# Must match `harness.turn.store.CLOSED`.
_CLOSED: Final = frozenset({"done", "failed", "cancelled", "abandoned"})


@dataclass
class Conversation:
    rows: list[StoredRow]
    on_record: list[object]
    open_turn: list[object] = field(default_factory=list)

    def values(self) -> StoredValues:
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
        """`values` by row index. A turn record past the stored ones is added as a row, and a card
        lineage `values` leaves out is `None`, for deletion.
        """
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
    return collect([*(row.value() for row in conversation.rows), *conversation.on_record])


def _on_record_after(conversation: Conversation, values: Mapping[int, Any]) -> dict[str, Recorded]:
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
    """What the rewrite moves and finds, and each changed row's new JSON text by its index in
    `conversation.rows`, `None` for a row to delete.
    """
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
    await plan_rewrite.record(conn, pk=pk, revisions={}, rewrite_id=rewrite_id, targets=targets)
    changed = [conversation.rows[index] for index in sorted(texts)]
    images = [
        (row.table, row.whole)
        for row in (
            conversation.rows[0],
            *(row for row in changed if row.table != "conversations" and not row.added),
        )
    ]
    # A row the conversion adds has no before-image. Its key, under `ADDED_ROW`, is what a restore
    # deletes.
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
    """Conversation `pk`'s row, or `None` when it is gone. Raises `_BusyError` when its lease is
    live or, for `Locking.JOB`, another transaction holds the row.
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
    """Conversation `pk` in one read-only snapshot that locks no row, `None` when it is gone. For
    `Locking.JOB` it also takes the migrations' advisory lock, so it waits out a migration.

    Raises `_BusyError` when its lease is live.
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
    """Write `conversion` and the rewritten keys in the open transaction, which the caller commits
    or rolls back. Returns `None`, writing nothing, when the rows under the lock are not `held`,
    those read before the conversion ran.
    """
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
    """Convert conversation `pk` and rewrite its decision keys. One that changed meanwhile is
    converted once more, and is `busy` if it changed again. Raises `TimeoutError` when the
    conversions have not answered in `deadline_s` seconds.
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
    """The conversion a load runs on a conversation it finds unstamped. A second load that converted
    meanwhile finds the rows changed, converts again and finds the conversation stamped. Raises
    `TimeoutError` after `deadline_s`.
    """

    @asynccontextmanager
    async def connection() -> AsyncGenerator[Any]:
        async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
            yield conn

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
    # Counted by the database after an apply over every conversation, `None` for any other run.
    unconverted: int | None = None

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
            "unconverted": self.unconverted,
        }

    def status(self) -> int:
        if any(reason not in {"busy", "transient"} for reason in self.left):
            return 1
        return 3 if self.left or self.unconverted else 0


def _report(out: TextIO, line: Mapping[str, Any]) -> None:
    print(json.dumps(line, sort_keys=True), file=out, flush=True)


def _summarise(out: TextIO, summary: Summary) -> None:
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
    outcome: str,
    plan: KeyRewrite | None = None,
    conversion: Conversion | None = None,
) -> Json:
    line: Json = {"conversation": pk, "outcome": outcome}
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
    at_once: int = CONVERSATIONS_AT_ONCE,
    time_sql: str = DATABASE_NOW,
    out: TextIO = sys.stdout,
) -> int:
    """Run `mode` over `conversations` (every conversation when empty), and return the exit status.
    A run stopped before its sweep ends closes the connection, which ends its transaction and
    frees the run's lock.
    """
    summary = Summary(mode=mode, rewrite_id=uuid.uuid4().hex)
    _report(
        out,
        {"event": "price_key_rewrite_start", "mode": mode.value, "rewrite_id": summary.rewrite_id},
    )
    try:
        async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
            if not await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", plan_rewrite.RUN_LOCK_KEY
            ):
                print("price_key_rewrite: another run holds the lock", file=sys.stderr)
                return 1
            usable = False
            try:
                named = list(dict.fromkeys(conversations))
                records = await conn.fetch(
                    "SELECT id FROM conversations "
                    "WHERE cardinality($1::bigint[]) = 0 OR id = ANY($1::bigint[]) ORDER BY id",
                    named,
                )
                pks = named or [record["id"] for record in records]
                usable = await _sweep(conn, summary, pks, new_key, convert, time_sql, out, at_once)
                if usable and mode is Mode.APPLY and not named:
                    summary.unconverted = await conn.fetchval(plan_rewrite.UNCONVERTED)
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


async def _sweep(
    conn: Any,
    summary: Summary,
    pks: Sequence[int],
    new_key: NewKey,
    convert: Convert,
    time_sql: str,
    out: TextIO,
    at_once: int,
) -> bool:
    """Convert and rewrite `pks`, and return whether `conn` is still usable. A database error is its
    conversation's, but one that lost the connection, or left a transaction open on it, ends the
    sweep.
    """
    turn = asyncio.Lock()
    usable = True
    waiting = iter(pks)
    ended: set[int] = set()

    @asynccontextmanager
    async def connection() -> AsyncGenerator[Any]:
        nonlocal usable
        async with turn:
            try:
                yield conn
            except Exception as exc:
                # Judged here, while no other conversation can have a transaction open.
                usable = not (plan_rewrite.lost(conn, exc) or conn.is_in_transaction())
                raise

    async def work() -> None:
        for pk in waiting:
            try:
                await _one(connection, summary, pk, new_key, convert, time_sql, out)
            except Exception as exc:
                # A rollback on a lost connection can raise an error of another class.
                if usable and not isinstance(exc, plan_rewrite.DATABASE_ERRORS):
                    raise
                summary.left["error"].append(pk)
                _report(out, {**_line(pk, "error"), "error": type(exc).__name__})
            ended.add(pk)
            if not usable:
                # No other task has run since the failure let go of `turn`, so none has taken the
                # connection.
                for worker in workers:
                    if worker is not asyncio.current_task():
                        worker.cancel()
                return

    async with asyncio.TaskGroup() as group:
        workers = [group.create_task(work()) for _ in range(min(at_once, len(pks)))]
    summary.conversations = len(ended)
    place = {pk: index for index, pk in enumerate(pks)}
    for left in summary.left.values():
        left.sort(key=place.__getitem__)
    if not usable:
        summary.left["not_reached"].extend(pk for pk in pks if pk not in ended)
    return usable


async def _one(
    connection: Connection,
    summary: Summary,
    pk: int,
    new_key: NewKey,
    convert: Convert,
    time_sql: str,
    out: TextIO,
) -> None:
    commit = summary.mode is Mode.APPLY
    rewritten = await converted_rewrite(
        connection,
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
        _report(out, _line(pk, outcome.value, plan, conversion))
        return
    if conversion is not None and conversion.outcome is ConversionOutcome.CONVERTED:
        summary.converted += 1
        if conversion.refused:
            summary.with_refusals.append(pk)
        summary.refused.update(conversion.refused.values())
    if outcome is Outcome.UNCHANGED:
        if plan is not None and plan.problems:
            _report(out, _line(pk, "unchanged", plan, conversion))
        return
    summary.keys_moved += len(plan.moves) if plan is not None else 0
    summary.rewritten += 1
    _report(
        out,
        _line(pk, "rewritten" if commit else "would_rewrite", plan, conversion),
    )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m harness.db.price_key_rewrite",
        description="Rewrite the keys of stored price decisions to the part keys this "
        "release computes. A dry run, rolled back, unless --apply is given.",
    )
    parser.add_argument("--apply", action="store_true", help="commit each conversation's rewrite")
    parser.add_argument(
        "--at-once",
        type=int,
        choices=range(1, 33),
        default=CONVERSATIONS_AT_ONCE,
        metavar="N",
        help="convert N conversations side by side, 1 to 32 (default: %(default)s)",
    )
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
    arguments = _arguments(argv)
    mode = Mode.APPLY if arguments.apply else Mode.DRY_RUN
    new_key = wired_new_key()
    convert = wired_convert(arguments.at_once)

    async def work(engine: AsyncEngine) -> int:
        settings = Settings()
        if settings.live_refresh_principal is None and not mints_tokens():
            # Without either, every version 1 dataset would stay unconverted.
            print(
                f"{TARGETS_NAME}: set LIVE_REFRESH_PRINCIPAL or APIS_SERVICE_ACCOUNT",
                file=sys.stderr,
            )
            return 2
        install_record_lookup(
            base_url=settings.dfo_apis_url,
            names_frames=True,
            live_refresh_principal=settings.live_refresh_principal,
            for_job=True,
        )
        try:
            return await run(
                engine,
                mode=mode,
                new_key=new_key,
                convert=convert,
                conversations=arguments.conversation,
                at_once=arguments.at_once,
            )
        finally:
            await aclose_record_lookup()

    return run_job(TARGETS_NAME, work)


if __name__ == "__main__":
    sys.exit(main())
