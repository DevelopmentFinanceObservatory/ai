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

1. Lock its row `FOR UPDATE NOWAIT` (`harness.db.plan_rewrite.locked`); a refused
   lock or a live lease is `busy`. A paused turn holds no lease and counts as idle.
2. Collect what the conversation holds on record for every spec_id
   (`collect`): each spec block (a turn's `turn_specs` row, a turn record's
   `specs`, a held source's block) and each definition (a recorded identity, a
   plan source's identity, a `/v2` definition a fetch or a held source read).
   A spec_id holding no identity version 2 definition but a version 1 identity
   gets the definition dfo-apis imports that identity to (`with_imports`), read
   through route 5's `{"import": ...}` as Studio reads it.
3. Compute each spec_id's old keys (`old_keys`) and its new key (`new_key`). An
   old key held in a decision map that maps to two outcomes (two new keys, or a
   new key and none) is a `collision`: the conversation stays as it is.
4. Rewrite the keys of each decision map. A key with one new key moves to it.
   Two keys landing on one key keep the decision a reader of both would read
   (`harness.cards.units.price_decisions.held_decision_at`): a `user` decision
   over any other, else the first held (`merged`). A key no spec_id maps is kept
   and reported (`unmapped`), as is an old key whose spec_id has no new key
   (`no_new_key`). A key that already is a new key is left alone, so a re-run
   changes nothing.
5. Write the changed rows. A `json` column is re-encoded only where its stored
   text is what its writer's encoder (`harness.db.jsonb.to_json_param`) gives
   for its value (`not_round_trip` otherwise). Record the conversation in
   `plan_rewrite_conversations` under targets `price_key_rewrite` and the
   before-image of every changed row, the conversation's own included, in
   `plan_rewrite_backup`; bump the conversation's `version` and each changed
   cursor's, and clear a lapsed lease so a stalled holder's writes fail.

The job shares `harness.db.plan_rewrite`'s session lock, so the two never run
together, and takes the migrations' advisory lock in each transaction.
`plan_rewrite --drop-backup` drops the tables it writes. It has no restore.

Modes: the default dry run does every write and rolls back. `--apply` commits.

Output: a start line naming the mode and the `rewrite_id`, one JSON line per
conversation with a change or a problem, naming its row id and public id, the
keys moved and up to 20 keys of each problem, and one summary line. Exit
status: 0 when nothing is left over, 1 when a conversation is refused or
errs, or the database refused, 3 when only `busy` conversations remain, 2 on a
usage error or with no database configured.

The key `new_key` gives is the harness's own (`NEW_KEY_FUNCTION`), read by name
in `wired_new_key` alone. The command line installs the process's dfo-apis client
(`common.materialisation.records.record_lookup`) at `DFO_APIS_URL` for the imports;
with no client installed, a version 1 dataset gets no imported definition.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import importlib
import json
import re
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, TextIO, TypeIs

import asyncpg
from common.materialisation.records.record_lookup import (
    aclose_record_lookup,
    install_record_lookup,
)
from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db import plan_rewrite
from harness.db.engine import DATABASE_NOW, run_job
from harness.db.jsonb import to_json_param
from harness.db.migrate import MIGRATION_CALL_TIMEOUT_S, bound_and_lock
from harness.pipeline.evidence.series import requested_unit as requested_unit_of
from harness.pipeline.evidence.units import (
    PriceBasis,
    UnitReading,
    read_unit_currency,
    read_unit_dcid,
)
from harness.plan.search.alternatives import answered_part
from harness.plan.search.answer import source_of_answer
from harness.plan.search.dataset_definition import import_definition
from harness.plan.search.envelope import ANSWER_ENTRY_KEY, readable_source
from harness.plan.terms.workflow import SelectedSource
from harness.settings import Settings

TARGETS_NAME: Final = "price_key_rewrite"
# The module and name of the harness's key of a part from what is on record.
NEW_KEY_FUNCTION: Final = ("harness.cards.units.price_decisions", "part_key_of_record")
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
_OLD_WINDOW_AND_UNIT: Final = {1: frozenset({"requested_window"}), 2: frozenset({"window", "unit"})}


def _old_priceless(identity: object) -> dict[str, Any] | None:
    """`identity` less its window, its unit facet and its measurement qualifier;
    `None` when it is no identity."""
    if not isinstance(identity, Mapping):
        return None
    left_out = _OLD_WINDOW_AND_UNIT[2 if identity.get("identity_version") == 2 else 1]
    kept = {k: v for k, v in identity.items() if k not in left_out}
    facets = kept.pop("facets", None)
    if isinstance(facets, Mapping) and (others := {k: v for k, v in facets.items() if k != "unit"}):
        kept["facets"] = others
    shape = kept.get("shape")
    if isinstance(shape, Mapping):
        kept["shape"] = {k: v for k, v in shape.items() if k != "measurement_qualifier"}
    return kept


def _old_source_unit(source: SelectedSource) -> UnitReading:
    """What `source`'s unit states: a unit it binds by request, else its unit id's
    structure, else its measurement qualifier for the prices and its label for the
    currency."""
    requested = requested_unit_of(source.identity)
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
            source: SelectedSource | None = source_of_answer(
                answer, part=answer, definition=definition
            )
        except ValueError:
            source = None
        key = _old_measure_key(definition, source)
    elif block:
        identity = (block.get("definition") or {}).get("identity")
        key = _old_measure_key(identity, readable_source(block))
    else:
        key = None
    if key is None:
        return spec_id
    return _PART_PREFIX + hashlib.sha256(key.encode()).hexdigest()[:32]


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
    return isinstance(value, Mapping) and value.get("identity_version") == 2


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
        if isinstance(value.get(ANSWER_ENTRY_KEY), Mapping) or (
            isinstance(definition, Mapping) and isinstance(definition.get("identity"), Mapping)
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


def _version_1_identity(recorded: Recorded) -> Mapping[str, Any] | None:
    """The version 1 identity `recorded` holds: its first definition that is none of
    version 2, else the first identity its blocks state; `None` when it holds a
    version 2 definition or no identity."""
    if any(_is_v2_definition(one) for one in recorded.definitions):
        return None
    stated = [
        *recorded.definitions,
        *((block.get("definition") or {}).get("identity") for block in recorded.blocks),
    ]
    return next(
        (
            one
            for one in stated
            if isinstance(one, Mapping) and isinstance(one.get("shape"), Mapping)
        ),
        None,
    )


type Imports = dict[str, Mapping[str, Any] | None]


async def with_imports(
    on_record: Mapping[str, Recorded], imported: Imports | None = None
) -> dict[str, Recorded]:
    """`on_record` with, for each spec_id holding a version 1 identity and no
    identity version 2 definition (`_version_1_identity`), the definition dfo-apis
    imports the identity to (route 5's `{"import": ...}` through the process's dfo-apis
    client, `harness.plan.search.dataset_definition.import_definition`) appended to its
    `definitions`. An import refused or failed appends nothing, so the spec_id has no
    new key. `imported` holds each spec_id's import across calls, so a run asks dfo-apis
    once for each; the imports not held are asked all at once."""
    held = imported if imported is not None else {}
    asked = {
        spec_id: identity
        for spec_id, recorded in on_record.items()
        if spec_id not in held and (identity := _version_1_identity(recorded)) is not None
    }
    links = await asyncio.gather(
        *(import_definition(spec_id, identity) for spec_id, identity in asked.items())
    )
    for spec_id, link in zip(asked, links, strict=True):
        definition = (link or {}).get("definition")
        held[spec_id] = definition if _is_v2_definition(definition) else None
    out = dict(on_record)
    for spec_id, recorded in on_record.items():
        if (definition := held.get(spec_id)) is not None:
            out[spec_id] = dataclasses.replace(
                recorded, definitions=(*recorded.definitions, definition)
            )
    return out


# --- the key map and the rewrite ------------------------------------------------------


@dataclass(frozen=True)
class KeyMap:
    """Each old key's outcomes, the new keys of the spec_ids it is an old key of
    (`None` for a spec_id with no new key), and every new key."""

    outcomes: Mapping[str, frozenset[str | None]]
    new_keys: frozenset[str]


def key_map(on_record: Mapping[str, Recorded], new_key: NewKey) -> KeyMap:
    outcomes: dict[str, set[str | None]] = defaultdict(set)
    new_keys: set[str] = set()
    for spec_id, recorded in on_record.items():
        new = new_key(spec_id, recorded)
        if new is not None:
            new_keys.add(new)
        for old in old_keys(recorded):
            outcomes[old].add(new)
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


@dataclass(frozen=True)
class StoredRow:
    """A row holding decision maps: its table, key, JSON column text, whether the
    column is `jsonb`, and the whole row (the before-image)."""

    table: str
    key: tuple[Any, ...]
    column: str
    text: str
    jsonb: bool
    whole: str


@dataclass
class Conversation:
    """A conversation's rows holding decision maps, and every other JSON value it
    holds on record (`collect`)."""

    rows: list[StoredRow]
    on_record: list[object]


def on_record_of(conversation: Conversation) -> dict[str, Recorded]:
    """What `conversation` holds on record, by spec_id (`collect`)."""
    return collect([*(json.loads(row.text) for row in conversation.rows), *conversation.on_record])


def analyse(
    conversation: Conversation, new_key: NewKey, on_record: Mapping[str, Recorded] | None = None
) -> tuple[KeyRewrite, dict[int, str]]:
    """The rewrite of `conversation`, keyed over `on_record`, what it holds on record
    (`on_record_of` when `None`): what it moves and finds, and each changed row's new
    column text, by its index in `conversation.rows`."""
    keys = key_map(on_record if on_record is not None else on_record_of(conversation), new_key)
    plan = KeyRewrite()
    texts: dict[int, str] = {}
    for index, row in enumerate(conversation.rows):
        value = json.loads(row.text)
        changed = value
        for path in _MAPS[row.table]:
            changed = _rekeyed_value(changed, path, keys, plan)
        if changed is value:
            continue
        if not row.jsonb and to_json_param(value) != row.text:
            plan.problems[Problem.NOT_ROUND_TRIP].add(f"{row.table}:{row.key}")
            continue
        texts[index] = to_json_param(changed)
    return plan, texts


# --- the database -------------------------------------------------------------------


async def read(conn: Any, pk: int) -> Conversation:
    rows: list[StoredRow] = []
    conversation = await conn.fetchrow(
        "SELECT turn_state::text AS text, row_to_json(c)::text AS whole "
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
    cursors = await conn.fetch(
        "SELECT id, state::text AS text, row_to_json(t)::text AS whole "
        "FROM turn_cursors t WHERE conversation = $1 ORDER BY id",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    rows.extend(
        StoredRow("turn_cursors", (record["id"],), "state", record["text"], False, record["whole"])
        for record in cursors
    )
    blocks = await conn.fetch(
        "SELECT s.block::text AS block FROM turn_specs s JOIN turn_cursors c ON c.id = s.turn "
        "WHERE c.conversation = $1 ORDER BY c.turn_index, s.seq",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    return Conversation(rows, [json.loads(record["block"]) for record in blocks])


_WHERE: Final = {
    "conversations": "id = $2",
    "conversation_turns": "conversation = $2 AND position = $3",
    "turn_cursors": "id = $2",
}


async def _write(
    conn: Any,
    *,
    pk: int,
    lease_lapsed: bool,
    conversation: Conversation,
    texts: Mapping[int, str],
    rewrite_id: str,
) -> None:
    """Write the changed rows `texts` names, after their before-images and the
    conversation's own, and bump the versions."""
    await plan_rewrite.record(
        conn, pk=pk, revisions={}, rewrite_id=rewrite_id, targets=TARGETS_NAME
    )
    changed = [conversation.rows[index] for index in sorted(texts)]
    images = [conversation.rows[0], *(row for row in changed if row.table != "conversations")]
    await conn.executemany(
        f"INSERT INTO {plan_rewrite.BACKUP_TABLE} (rewrite_id, conversation, table_name, row) "
        "VALUES ($1, $2, $3, $4::text::json)",
        [(rewrite_id, pk, row.table, row.whole) for row in images],
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    for index in sorted(texts):
        row = conversation.rows[index]
        cast = "jsonb" if row.jsonb else "json"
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
            "reported": dict(sorted(self.reported.items())),
            "left": dict(sorted(self.left.items())),
        }

    def status(self) -> int:
        if any(reason != "busy" for reason in self.left):
            return 1
        return 3 if self.left else 0


def _report(out: TextIO, line: Mapping[str, Any]) -> None:
    print(json.dumps(line, sort_keys=True), file=out, flush=True)


def _line(pk: int, public_id: str | None, outcome: str, plan: KeyRewrite | None = None) -> Json:
    line: Json = {"conversation": pk, "conversation_id": public_id, "outcome": outcome}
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
    conversations: Sequence[int] = (),
    time_sql: str = DATABASE_NOW,
    out: TextIO = sys.stdout,
) -> int:
    """Run `mode` over `conversations` (every conversation when empty) on `engine`,
    keying each part by `new_key`; print the report to `out` and return the exit
    status. `time_sql` is the store's clock (`harness.db.engine.DATABASE_NOW`)."""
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
                imported: Imports = {}
                for index, pk in enumerate(pks):
                    try:
                        await _one(
                            conn, summary, pk, public.get(pk), new_key, time_sql, out, imported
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
        print(f"price_key_rewrite: refused: {exc!r}", file=sys.stderr)
        _report(out, summary.line())
        return 1
    _report(out, summary.line())
    return summary.status()


async def _one(
    conn: Any,
    summary: Summary,
    pk: int,
    public_id: str | None,
    new_key: NewKey,
    time_sql: str,
    out: TextIO,
    imported: Imports,
) -> None:
    """Rewrite conversation `pk` in one transaction, committed only under `Mode.APPLY`;
    `imported` holds the run's imports (`with_imports`)."""
    summary.conversations += 1
    transaction = conn.transaction()
    await transaction.start()
    commit = False
    try:
        await bound_and_lock(conn)
        try:
            row = await plan_rewrite.locked(conn, pk, lock=True, time_sql=time_sql)
        except (plan_rewrite._BusyError, asyncpg.LockNotAvailableError):
            summary.left["busy"].append(pk)
            _report(out, _line(pk, public_id, "busy"))
            return
        if row is None:
            summary.left["gone"].append(pk)
            _report(out, _line(pk, public_id, "gone"))
            return
        conversation = await read(conn, pk)
        on_record = await with_imports(on_record_of(conversation), imported)
        plan, texts = analyse(conversation, new_key, on_record)
        for problem, keys in plan.problems.items():
            summary.reported[problem.value] += len(keys)
        if plan.refused:
            summary.left["refused"].append(pk)
            _report(out, _line(pk, public_id, "refused", plan))
            return
        if not texts:
            if plan.problems:
                _report(out, _line(pk, public_id, "unchanged", plan))
            return
        await _write(
            conn,
            pk=pk,
            lease_lapsed=row["lease_segment_id"] is not None,
            conversation=conversation,
            texts=texts,
            rewrite_id=summary.rewrite_id,
        )
        commit = summary.mode is Mode.APPLY
        summary.keys_moved += len(plan.moves)
        summary.rewritten += 1
        _report(out, _line(pk, public_id, "rewritten" if commit else "would_rewrite", plan))
    finally:
        if commit:
            await transaction.commit()
        else:
            await transaction.rollback()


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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the chosen mode and print its report. Returns the exit status."""
    arguments = _arguments(argv)
    mode = Mode.APPLY if arguments.apply else Mode.DRY_RUN
    new_key = wired_new_key()

    async def work(engine: AsyncEngine) -> int:
        install_record_lookup(base_url=Settings().dfo_apis_url)
        try:
            return await run(
                engine, mode=mode, new_key=new_key, conversations=arguments.conversation
            )
        finally:
            await aclose_record_lookup()

    return run_job(TARGETS_NAME, work)


if __name__ == "__main__":
    sys.exit(main())
