"""Studio store writes: the delta and canvas writes, card lineage rows and the turn-record keepers."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from sqlalchemy import ARRAY, Text, bindparam, text
from sqlalchemy.ext.asyncio import AsyncConnection

from harness.cards.frames.provenance import CardLineage
from harness.cards.records.plan import RecordedIdentity
from harness.cards.units.price_decisions import lasting, merged_decisions, merged_links
from harness.db.best_effort import execute_in_savepoint
from harness.db.jsonb import json_or_none, to_json_param
from harness.pipeline.stated_scope import (
    LICENCE_SLOT,
    LICENCE_STATE_KEY,
    STATED_SCOPE_SLOT,
    STATED_SCOPE_STATE_KEY,
    StatedScopeRecord,
)
from harness.plan.state.plan_slots import PLANNED_SPECS_SLOT, PLANNED_SPECS_STATE_KEY
from harness.turn.conversation.state import CHAIN_RESET_CLOSE_FAILED, ConversationState
from harness.turn.conversation.store.serialize import (
    APPROVAL_ITEM_PREFIX,
    COMPONENT_ITEM_PREFIX,
    ITEM_PREFIXES,
    KEY_COMPOSITION,
    KEY_SEGMENT,
    KEY_SEQ,
    TURN_ITEM_PREFIX,
    WRITE_TOKEN_ITEM_PREFIX,
    StoredIn,
    deserialize_segment,
    serialize_segment,
    stored_in,
)
from harness.turn.conversation.store.standing import STAMP_STOP, TURN_INDEX_SQL, closed_turn_error
from harness.turn.segment import SEGMENT_TTL_S, Segment, wire_id
from harness.turn.slots.keys import (
    NEW_QUESTION_SLOT,
    ORCHESTRATOR_APPLIED_KEY,
    ORCHESTRATOR_APPLIED_SLOT,
    ORCHESTRATOR_CARRIES_SLOT,
    ORCHESTRATOR_CHAIN_RESET_SLOT,
    ORCHESTRATOR_CHARTED_KEY,
    ORCHESTRATOR_CHARTED_SLOT,
    ORCHESTRATOR_COPY_BLOCKS_SLOT,
    ORCHESTRATOR_CURRENCIES_SLOT,
    ORCHESTRATOR_DEFINITIONS_SLOT,
    ORCHESTRATOR_MONEY_SHOWN_KEY,
    ORCHESTRATOR_MONEY_SHOWN_SLOT,
    ORCHESTRATOR_PLAN_RECORDS_KEY,
    ORCHESTRATOR_PLAN_RECORDS_SLOT,
    ORCHESTRATOR_PRICE_DECISIONS_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SEARCHES_SLOT,
    ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY,
    ORCHESTRATOR_SKILL_DESCRIPTIONS_SLOT,
    ORCHESTRATOR_SPECS_KEY,
    ORCHESTRATOR_UNIT_DEFAULTS_KEY,
    ORCHESTRATOR_UNSHOWN_PRICES_SLOT,
)
from harness.turn.store import Cursor, TurnStatus

logger = logging.getLogger(__name__)

# The keys `_delta_write` writes to columns of their own, by the place
# (`stored_in`) that holds each.
_OWN_COLUMNS: dict[str, StoredIn] = {KEY_SEQ: "seq_next", KEY_SEGMENT: "lease"}


def _misrouted_keys() -> list[str]:
    """The keys `stored_in` places in a column of their own where
    `_delta_write` writes no such key, and the keys `_delta_write` writes to
    such a column that `stored_in` places elsewhere or not at all."""
    own = {(key, place) for key, place in stored_in().items() if place != "turn_state"}
    return sorted({key for key, _ in own ^ set(_OWN_COLUMNS.items())})


# Checked at import, so a durable field placed where no write reaches stops
# every start and every test.
if _misrouted := _misrouted_keys():
    raise RuntimeError(f"durable keys the delta write does not route: {_misrouted}")

# The keys `_delta_write` merges into `turn_state`.
_SCALAR_KEYS = frozenset(key for key, place in stored_in().items() if place == "turn_state")


def jsonb(value: Any) -> str | None:
    """`value` as a jsonb parameter: JSON text, or SQL NULL for `None`."""
    return None if value is None else to_json_param(value)


CONVERSATION_COLUMNS = (
    "id, version, turn_state, composition, lease_segment_id, lease_owner, "
    "lease_expires_at, stop_id, stop_turn, lease_cancel, seq_next, seq_reserved, canvas_writes, "
    f"{TURN_INDEX_SQL} AS turn_index"
)


def row_segment(row: Any) -> Segment | None:
    if row.lease_segment_id is None:
        return None
    return Segment(
        id=row.lease_segment_id,
        owner=row.lease_owner,
        expires_at=row.lease_expires_at,
    )


def row_flat(row: Any) -> dict[str, Any]:
    """The flat keys `conversations` holds in its own columns."""
    segment = row_segment(row)
    return {
        **row.turn_state,
        KEY_SEQ: row.seq_next,
        KEY_COMPOSITION: row.composition,
        KEY_SEGMENT: serialize_segment(segment) if segment is not None else None,
    }


@dataclass(frozen=True)
class _ItemTable:
    """The table one per-item key prefix is stored in: `ident` is the column
    the key's suffix fills, `value` the column its value fills, `ordered_by`
    the order `load` reads its rows in."""

    table: str
    ident: str
    value: str
    ordered_by: str | None
    positional: bool
    json_value: bool = True

    def upsert(self) -> Any:
        value = "CAST(:value AS jsonb)" if self.json_value else ":value"
        return text(
            f"INSERT INTO {self.table} (conversation, {self.ident}, {self.value}) "
            f"VALUES (:pk, :ident, {value}) "
            f"ON CONFLICT (conversation, {self.ident}) "
            f"DO UPDATE SET {self.value} = EXCLUDED.{self.value}"
        )

    def select(self) -> Any:
        order = f" ORDER BY {self.ordered_by}" if self.ordered_by else ""
        return text(
            f"SELECT {self.ident}, {self.value} FROM {self.table} WHERE conversation = :pk{order}"
        )

    def select_idents(self) -> Any:
        """The rows of the idents bound to `:idents`."""
        return text(
            f"SELECT {self.ident}, {self.value} FROM {self.table} "
            f"WHERE conversation = :pk AND {self.ident} = ANY(:idents)"
        )


ITEM_TABLES = {
    TURN_ITEM_PREFIX: _ItemTable(
        "conversation_turns", "position", "record", "position", positional=True
    ),
    # `seq` keeps first-insertion order, which the canvas digest's
    # hidden-card list reads as "oldest first".
    COMPONENT_ITEM_PREFIX: _ItemTable(
        "conversation_components", "component_id", "entry", "seq", positional=False
    ),
    WRITE_TOKEN_ITEM_PREFIX: _ItemTable(
        "conversation_write_tokens",
        "component_id",
        "token",
        None,
        positional=False,
        json_value=False,
    ),
    APPROVAL_ITEM_PREFIX: _ItemTable(
        "conversation_approvals", "position", "record", "position", positional=True
    ),
}


def _unmatched_item_prefixes() -> list[str]:
    """The per-item prefixes (`ITEM_PREFIXES`) with no `ITEM_TABLES` row, and
    the `ITEM_TABLES` rows whose prefix is none of them."""
    return sorted(set(ITEM_PREFIXES) ^ set(ITEM_TABLES))


# Checked at import, so a per-item field with no table stops every start and
# every test.
if _unmatched := _unmatched_item_prefixes():
    raise RuntimeError(f"per-item prefixes without a table, or tables without one: {_unmatched}")


@dataclass(frozen=True)
class _DeltaWrite:
    """The statements `write_delta` runs for one delta, without the row id:
    the `SET` clauses of the `conversations` update and their parameters,
    and each item table's rows by key prefix."""

    sets: tuple[str, ...]
    params: dict[str, Any]
    rows: dict[str, list[dict[str, Any]]]


def _check_column(key: str, value: Any, kind: type | tuple[type, ...]) -> None:
    """Raise `TypeError` when `value` is not of `kind`, the Python type the
    driver binds to the column `key` is written to. None of these columns
    is boolean, so a bool, an `int` to Python, is refused too."""
    if isinstance(value, bool) or not isinstance(value, kind):
        raise TypeError(f"{key} is of type {type(value).__name__}")


def _delta_write(delta: dict[str, Any], *, lease_clock: str | None = None) -> _DeltaWrite:
    """The statements that write `delta`'s flat keys. A write of the lease
    columns stamps a pending Stop (`STAMP_STOP`). Raises on a value the
    columns cannot hold (a `seq` that is not an integer, a segment without
    an id or whose id, owner or expiry is of another type, a position that
    is not a number, a write token that is not a string, a value
    `json.dumps` refuses) and on a key no column or row holds, so a caller
    that builds the statements without running them learns what running
    them would refuse. Given `lease_clock`, an SQL expression for the
    database clock, a segment's expiry is written as `SEGMENT_TTL_S` past
    that clock's reading at the write, in place of the segment's own."""
    sets = ["version = version + 1", "updated_at = now()"]
    params: dict[str, Any] = {}
    scalars = {key: value for key, value in delta.items() if key in _SCALAR_KEYS}
    if scalars:
        sets.append("turn_state = turn_state || CAST(:scalars AS jsonb)")
        params["scalars"] = to_json_param(scalars)
    if KEY_SEQ in delta:
        _check_column(KEY_SEQ, delta[KEY_SEQ], int)
        sets.append("seq_next = :seq_next")
        params["seq_next"] = delta[KEY_SEQ]
    if KEY_SEGMENT in delta:
        segment = deserialize_segment(delta[KEY_SEGMENT])
        if segment is not None:
            _check_column("segment id", segment.id, str)
            _check_column("segment owner", segment.owner, str)
            _check_column("segment expiry", segment.expires_at, (int, float))
        clocked = segment is not None and lease_clock is not None
        expires = f"{lease_clock} + :ttl" if clocked else ":expires_at"
        sets.append(
            "lease_segment_id = :segment_id, lease_owner = :owner, "
            f"lease_expires_at = {expires}, {STAMP_STOP}"
        )
        params |= {
            "minted": wire_id("stop"),
            "segment_id": segment.id if segment else None,
            "owner": segment.owner if segment else None,
        }
        if clocked:
            params["ttl"] = SEGMENT_TTL_S
        else:
            params["expires_at"] = segment.expires_at if segment else None
    rows: dict[str, list[dict[str, Any]]] = {}
    for key, value in delta.items():
        if key in _SCALAR_KEYS or key in _OWN_COLUMNS:
            continue
        prefix = next((prefix for prefix in ITEM_TABLES if key.startswith(prefix)), None)
        if prefix is None:
            raise ValueError(f"studio store: no column or row holds key {key!r}")
        items = ITEM_TABLES[prefix]
        ident = key.removeprefix(prefix)
        if not items.json_value:
            _check_column(key, value, str)
        rows.setdefault(prefix, []).append(
            {
                "ident": int(ident) if items.positional else ident,
                "value": to_json_param(value) if items.json_value else value,
            }
        )
    return _DeltaWrite(sets=tuple(sets), params=params, rows=rows)


class Written(NamedTuple):
    """The row's turn-state version and lease expiry after a delta write."""

    version: int
    lease_expires_at: float | None


@dataclass(eq=False)
class CanvasWrite:
    """One `change_canvas` call's write id and what its latest attempt to
    reach the write computed (`_fenced_save`): the working copy and the live
    snapshot taken with it, the changed durable keys and `change`'s result.
    The id is minted once per call and kept across its retries. An attempt
    that raised after it queued its write leaves the write pending on the
    runtime entry until the next fenced write resolves it from the row's
    `canvas_writes`: `landed` once the row holds the id, so the call's retry
    returns `result` and runs `change` no second time."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    work: ConversationState | None = None
    base: ConversationState | None = None
    changed: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    landed: bool = False


async def write_delta(
    conn: AsyncConnection, pk: int, delta: dict[str, Any], *, lease_clock: str | None = None
) -> Written:
    """Write `delta`'s flat keys to their columns and rows (`_delta_write`),
    bump the turn state's version, and return the new version and the
    stored lease expiry. The caller holds the row lock and decided the
    write is allowed.

    Every write of a conversation's `turn_state`, turn records and component entries
    is made here, and bumps `conversations.version` with it; a card lineage is
    inserted (`insert_card_lineage`) only beside the delta write of the card that
    lands, and a cursor's state is written only with its own `version` bumped
    (`harness.turn.store`). `test_every_write_a_restore_puts_back_bumps_a_version`
    holds the code to this rule. `harness.db.conversion_restore` tells a
    conversation written since its conversion by `conversations.last_write_xid`,
    which triggers set on each of these writes and never on `version`
    (`0008_conversation_last_write_xid.sql`), so the version returned here is the
    one the next write's compare-and-swap expects."""
    return await _run_delta_write(conn, pk, _delta_write(delta, lease_clock=lease_clock))


async def _run_delta_write(conn: AsyncConnection, pk: int, write: _DeltaWrite) -> Written:
    """Run `write`'s statements on row `pk` and return the row's new
    version and lease expiry (`write_delta`)."""
    written = (
        await conn.execute(
            text(
                f"UPDATE conversations SET {', '.join(write.sets)} WHERE id = :pk "
                "RETURNING version, lease_expires_at"
            ),
            {**write.params, "pk": pk},
        )
    ).one()
    for prefix, rows in write.rows.items():
        await conn.execute(ITEM_TABLES[prefix].upsert(), [{**row, "pk": pk} for row in rows])
    return Written(written.version, written.lease_expires_at)


_INSERT_CARD_LINEAGE = text(
    "INSERT INTO conversation_card_lineage (conversation, component_id, spec_id, "
    "content_version, requested_spec_id, requested_content_version, members, stat_var_count, "
    "warnings) "
    "VALUES (:pk, :component_id, :spec_id, :content_version, :requested_spec_id, "
    ":requested_content_version, CAST(:members AS json), :stat_var_count, "
    "CAST(:warnings AS json)) "
    "ON CONFLICT (conversation, component_id) DO NOTHING"
)

# The `/v2` versions a conversation's turns and cards name: the frames each turn fetched or built
# (`harness.turn.slots.frames.frame_store_keys`), which a closed turn keeps, what the runs of its
# plans read, and each card's frame, the one its write named and its retrievals'. Newest first.
# A name with no `cv_` is from before stored versions.
SELECT_CITED_VERSIONS = text(
    "SELECT DISTINCT turn, component_id, dataset_id, content_version FROM ("
    "SELECT t.turn_index AS turn, NULL AS component_id, named.ref ->> 'spec_id' AS dataset_id, "
    "named.ref ->> 'content_version' AS content_version "
    "FROM turn_cursors t "
    "CROSS JOIN LATERAL json_each(CASE json_typeof(t.state -> CAST(:frames AS text)) "
    "WHEN 'object' THEN t.state -> CAST(:frames AS text) ELSE '{}' END) entry "
    "CROSS JOIN LATERAL (VALUES (entry.value -> 'ref'), (entry.value -> 'store_ref')) named(ref) "
    "WHERE t.conversation = :pk "
    "UNION ALL "
    "SELECT t.position + 1, NULL, entry ->> 'spec_id', entry ->> 'content_version' "
    "FROM conversation_turns t "
    "CROSS JOIN LATERAL jsonb_array_elements(COALESCE(t.record -> 'plans', '[]')) plan "
    "JOIN runs r ON r.conversation = t.conversation AND r.run_id = plan ->> 'run_id' "
    "CROSS JOIN LATERAL jsonb_array_elements("
    "COALESCE(r.record #> '{manifest,entries}', '[]')) entry "
    "WHERE t.conversation = :pk "
    "UNION ALL "
    "SELECT NULL, c.component_id, named.dataset_id, named.content_version "
    "FROM conversation_card_lineage c "
    "CROSS JOIN LATERAL (VALUES (c.spec_id, c.content_version), "
    "(c.requested_spec_id, c.requested_content_version) "
    "UNION ALL SELECT member ->> 'spec_id', member ->> 'content_version' "
    "FROM json_array_elements(c.members) member) named(dataset_id, content_version) "
    "WHERE c.conversation = :pk) cited "
    "WHERE dataset_id IS NOT NULL AND starts_with(content_version, 'cv_') "
    "ORDER BY turn DESC NULLS LAST, component_id, dataset_id, content_version"
)

# A card's stored lineage in conversation `:pk`: the row of card
# `:component_id`, else one drawn from the frame `:spec_id`/`:content_version`,
# else one whose write named that frame, the latest written first among equals,
# leaving out the cards in `:skipped`, whose rows did not decode.
# Cards on one frame share one lineage, so any of them serves.
SELECT_CARD_LINEAGE = text(
    "SELECT component_id, spec_id, content_version, requested_spec_id, "
    "requested_content_version, members, stat_var_count, warnings "
    "FROM conversation_card_lineage WHERE conversation = :pk AND ("
    "component_id = :component_id "
    "OR (spec_id = :spec_id AND content_version = :content_version) "
    "OR (requested_spec_id = :spec_id AND requested_content_version = :content_version)) "
    "AND component_id <> ALL(:skipped) "
    "ORDER BY COALESCE(component_id = :component_id, false) DESC, "
    "COALESCE(spec_id = :spec_id AND content_version = :content_version, false) DESC, "
    "created_at DESC, component_id "
    "LIMIT 1"
).bindparams(bindparam("skipped", type_=ARRAY(Text)))


def card_lineage_row(lineage: CardLineage) -> dict[str, Any] | None:
    """`lineage` as the parameters of its row, its members as JSON text, or
    `None`, logged at error, when JSON cannot hold them (a NaN or an
    infinity among a manifest's values, which `json` would write as a bare
    token Postgres refuses). The card then lands without its row."""
    component_id = lineage.component_id
    members = json_or_none(
        lineage.members_json(),
        logger=logger,
        failure=lambda: (
            f"studio store: the lineage of component_id={component_id!r} cannot be "
            "stored as JSON; the card lands without it"
        ),
    )
    if members is None:
        return None
    requested = lineage.requested or (None, None)
    return {
        "component_id": lineage.component_id,
        "spec_id": lineage.frame[0],
        "content_version": lineage.frame[1],
        "requested_spec_id": requested[0],
        "requested_content_version": requested[1],
        "members": members,
        "stat_var_count": lineage.stat_var_count,
        "warnings": to_json_param([dict(warning) for warning in lineage.warnings]),
    }


async def insert_card_lineage(conn: AsyncConnection, pk: int, row: Mapping[str, Any]) -> None:
    """Store a card's lineage `row` (`card_lineage_row`) on conversation `pk`,
    in a savepoint, so a failed insert leaves the card's write to commit. A
    card's lineage is written once: its frame never changes, and a write
    retried after a commit whose acknowledgement was lost finds the row there.
    A transient fault raises, for the whole write to be retried; any other
    is logged at error and the card lands without its row
    (`harness.db.best_effort.execute_in_savepoint`)."""
    component_id = row["component_id"]
    await execute_in_savepoint(
        conn,
        _INSERT_CARD_LINEAGE,
        {**row, "pk": pk},
        logger=logger,
        failure=lambda: (
            f"studio store: the lineage of component_id={component_id!r} was not "
            "stored; the card lands without it"
        ),
    )


def keep_turn_records(conversation: ConversationState, state: Mapping[str, Any]) -> None:
    """Keep the plan records, search readings, charts asked for, skill descriptions, spec blocks,
    those of the copies its fetches read among them (`ORCHESTRATOR_COPY_BLOCKS_KEY`),
    the spec ids the planner's programs read,
    the turn's lasting decisions on prices, the units of money it showed, the series its fetches
    defaulted, the `/v2` definitions they read (`ORCHESTRATOR_DEFINITIONS_KEY`,
    as `turn.identities`), the currencies route 7 lists for the datasets it read
    (`ORCHESTRATOR_CURRENCIES_KEY`, as `turn.currencies`), and applied chip `state`, a
    turn's state, holds, for
    `ConversationState.close_turn` to
    store with the turn, whether the read of the turn's own words asked about
    projections (`TurnDraft.projection_asked`), the
    conversation's licence that read left (`ConversationState.licence`), and
    on the `full` history arm a reset of the chain its orchestrator met as
    it opened (`ORCHESTRATOR_CHAIN_RESET_KEY`) as the turn's
    `history_chain`. Each key holds the whole value, so the latest write
    replaces, but the decisions on prices, which a user's pick replaces
    (`harness.cards.units.price_decisions.merged_decisions`), and the defaulted series,
    which only grow. The blocks stay in process (`turn.specs`) until the turn
    closes."""
    if LICENCE_STATE_KEY in state:
        conversation.licence = dict(LICENCE_SLOT.read(state) or {}) or None
    if ORCHESTRATOR_PLAN_RECORDS_KEY in state:
        conversation.turn.plans = list(ORCHESTRATOR_PLAN_RECORDS_SLOT.read(state))
    if STATED_SCOPE_STATE_KEY in state:
        raw = STATED_SCOPE_SLOT.read(state)
        record = StatedScopeRecord.model_validate(raw) if raw else None
        reading = record.readings.get(record.words) if record is not None else None
        conversation.turn.projection_asked = reading is not None and reading.projection
    if ORCHESTRATOR_SEARCHES_KEY in state:
        conversation.turn.readings = list(ORCHESTRATOR_SEARCHES_SLOT.read(state))
    if ORCHESTRATOR_CHARTED_KEY in state:
        conversation.turn.charted = list(ORCHESTRATOR_CHARTED_SLOT.read(state))
    if ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY in state:
        conversation.turn.skills = dict(ORCHESTRATOR_SKILL_DESCRIPTIONS_SLOT.read(state))
    # The spec blocks, price decisions and defaulted series are read as stored,
    # with `or {}`: their slots load with `view_of`, which raises on or wraps a
    # stored value of another type that `or {}` hands on.
    if ORCHESTRATOR_SPECS_KEY in state:
        conversation.turn.specs = dict(state[ORCHESTRATOR_SPECS_KEY] or {})
    if PLANNED_SPECS_STATE_KEY in state:
        conversation.turn.planned_specs = PLANNED_SPECS_SLOT.read(state)
    # The copies the turn's fetches read, which a card drawn on one offers its changes from.
    # A dataset a search found too keeps the search's block.
    if copies := ORCHESTRATOR_COPY_BLOCKS_SLOT.read(state):
        conversation.turn.specs = {**copies, **conversation.turn.specs}
    # A card's unit change may have added to them this turn. A default a plan decided is kept
    # once an answer shows its figures.
    unshown = set(ORCHESTRATOR_UNSHOWN_PRICES_SLOT.read(state))
    conversation.turn.price_decisions = merged_decisions(
        conversation.turn.price_decisions,
        {
            part: decision
            for part, decision in lasting(state.get(ORCHESTRATOR_PRICE_DECISIONS_KEY) or {}).items()
            if part not in unshown or decision["source"] == "user"
        },
    )
    conversation.turn.unit_defaults = merged_links(
        conversation.turn.unit_defaults, state.get(ORCHESTRATOR_UNIT_DEFAULTS_KEY) or {}
    )
    if ORCHESTRATOR_MONEY_SHOWN_KEY in state:
        conversation.turn.money_shown = list(ORCHESTRATOR_MONEY_SHOWN_SLOT.read(state))
    # The definitions this turn's fetches read are kept as identities the turn
    # holds with no block (`harness.turn.conversation.digest.turn_identities`).
    if definitions := ORCHESTRATOR_DEFINITIONS_SLOT.read(state):
        conversation.turn.identities = {
            **conversation.turn.identities,
            **{
                spec_id: RecordedIdentity(identity=dict(definition)).model_dump(mode="json")
                for spec_id, definition in definitions.items()
            },
        }
    # The currencies of the datasets the turn read route 7 for only grow: each
    # dataset's are read once a conversation.
    if currencies := ORCHESTRATOR_CURRENCIES_SLOT.read(state):
        conversation.turn.currencies = {
            **conversation.turn.currencies,
            **{key: list(items) for key, items in currencies.items()},
        }
    if ORCHESTRATOR_APPLIED_KEY in state:
        conversation.turn.applied_choice = dict(ORCHESTRATOR_APPLIED_SLOT.read(state))
    if reset := ORCHESTRATOR_CHAIN_RESET_SLOT.read(state):
        conversation.turn.usage.history_chain = f"reset:{reset}"
        conversation.turn.usage.carried_tokens = None


def set_aside_question(cursor: Cursor) -> str | None:
    """The user's words turn `cursor` ended on when it closed `done` with
    its plan card set aside for them, a different question
    (`harness.turn.slots.keys.NEW_QUESTION_KEY`), else `None`."""
    typed = NEW_QUESTION_SLOT.read(cursor.state)
    if cursor.status is TurnStatus.DONE and isinstance(typed, str) and typed:
        return typed
    return None


def record_closed_turn(conversation: ConversationState, cursor: Cursor) -> str:
    """Record turn `cursor`, closed, on `conversation` as the client was told
    it ended, for a turn whose closing write never stored its record: keep
    its records (`keep_turn_records`) and close it with no reply and
    `closed_turn_error`'s error. A turn that ended on a question set aside
    for the next turn (`set_aside_question`) keeps that question too, so the
    state read still hands it back to the page that never got `done`.
    A turn closed `done` whose orchestrator answered with a conversation to
    carry (`ORCHESTRATOR_CARRIES_KEY`) drops it with the error, and the
    conversation keeps why in its place
    (`ConversationState.mark_carry_lost`), so the next turn's chain reset
    reads `close_failed`. Returns the error recorded."""
    keep_turn_records(conversation, cursor.state)
    error = closed_turn_error(cursor)
    carry_lost = (
        cursor.status is TurnStatus.DONE and ORCHESTRATOR_CARRIES_SLOT.read(cursor.state) is True
    )
    conversation.close_turn(
        final_text="",
        error=error,
        new_question=set_aside_question(cursor),
    )
    if carry_lost:
        conversation.mark_carry_lost(CHAIN_RESET_CLOSE_FAILED)
    return error
