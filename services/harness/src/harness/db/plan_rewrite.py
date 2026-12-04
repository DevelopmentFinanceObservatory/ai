"""Rewrites the plan revisions a conversation stores when the stored plans' form changes.

`python -m harness.db.plan_rewrite [--count | --apply | --restore REWRITE_ID |
--drop-backup] [--conversation PK ...]` walks the harness's conversations one
transaction each.

A plan's revision is the hash of the plan as stored (`planner.plan.plan_revision`).
When a release changes the stored form of a plan, a run submission or a run record
(`Targets`), the plan's revision moves, and with it every value that names or
hashes it: the revision tokens in every json and jsonb column of the
conversation's rows, their 12-character prefixes in model-facing text
(`harness.turn_records.PlanRecord`), each run's `submission_digest` and
`idempotency_key`, its `run_keys` row, the `run_plans` row and the
`turn_specs.digest` of a changed block. `Targets` is the identity in this
release, so nothing moves and a run reports what a later one would find.

For each conversation:

1. Lock its row `FOR UPDATE NOWAIT`; a refused lock is `busy`. Every lease claim,
   save, renewal and fenced write takes the same row.
2. Check it is idle: its lease is unset or lapsed on the store's clock. A paused
   turn holds no lease and counts as idle.
3. Map every plan it stores, at any depth and inside JSON strings, from its
   stored revision (`legacy_revision`) to the revision of its target form, but
   only when `legacy_revision` and the live model's `plan_revision` agree on the
   target (`model_drift` otherwise).
4. Verify before writing: each `run_plans` row is stored under its plan's
   revision, and each run's digest and key recompute from its stored rows.
5. Substitute the tokens in one regex pass per column, checked against a
   structural count taken with nested JSON strings decoded, rewrite shapes
   where the column's text round-trips, recompute the derived values, write
   whole-row before-images to `plan_rewrite_backup`, bump the conversation's
   and each touched cursor's `version`, and clear a lapsed lease, so a stalled
   holder's renewal and fenced writes fail.

A conversation that fails a check stays byte-equal and is reported in the
remainder by reason. `transcripts` (`agent_records.body`) take token
substitution only.

Modes: `--count` reads every conversation in a read-only transaction and
locks nothing. The default dry run does every write, checks the deferred
constraints, and rolls back. `--apply` commits and prints its `rewrite_id`.
`--restore REWRITE_ID` writes the before-images of one apply back, to each
conversation whose `version` has not moved since. Restored rows hold the old
form, so a restore is valid only with the image rolled back. `--drop-backup`
drops `plan_rewrite_backup`.

Output: one JSON line per conversation with a change or a problem, then one
summary line. Neither holds a user's text.

Exit status: 0 when nothing is left over; 1 when the database refused, or when
a conversation lands in the remainder for a reason other than `busy`; 3 when
only `busy` conversations remain, so the runbook runs it again; 2 on a usage
error or with no or an invalid database configuration.

The module connects as the harness does (`harness.settings.Settings`,
`harness.db.engine.build_database`).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, TextIO

import asyncpg
import pydantic
from executor.ledger import stored_run, submission_digest
from executor.run import Submission
from planner.legacy_steps import (
    UnreadablePlanError,
    legacy_digest,
    legacy_key,
    legacy_revision,
)
from planner.plan import Plan, plan_revision
from pydantic import JsonValue
from sqlalchemy.ext.asyncio import AsyncEngine

from harness.conversation import ledger_conversation_id
from harness.db.engine import build_database
from harness.db.jsonb import to_json_param
from harness.db.migrate import MIGRATION_CALL_TIMEOUT_S, bound_and_lock
from harness.settings import Settings
from harness.studio_store import DATABASE_NOW

type Json = dict[str, JsonValue]
type Rewrite = Callable[[Json], Json]

BACKUP_TABLE: Final = "plan_rewrite_backup"
# A fixed 64-bit number that names this tool's session lock in `pg_locks`.
_RUN_LOCK_KEY: Final = 0x706C616E5F7277  # "plan_rw"
# A revision is a SHA-256 hex digest, named in model-facing text by its first 12.
_PREFIX: Final = 12
_TOKEN: Final = re.compile(r"(?<![0-9a-f])(?:[0-9a-f]{64}|[0-9a-f]{12})(?![0-9a-f])")
# The keys that mark a stored `planner.plan.Plan`; a `PlanRecord` holds no
# `evidence_requirements`, a submission no `question`.
_PLAN_KEYS: Final = frozenset({"question", "evidence_requirements", "decisions"})


def _same(value: Json) -> Json:
    return value


@dataclass(frozen=True, kw_only=True)
class Targets:
    """The form this release stores a plan, a run submission and a run record in,
    each as a rewrite of a stored one. The identity in this release."""

    plan: Rewrite = _same
    submission: Rewrite = _same
    record: Rewrite = _same


CURRENT_TARGETS: Final = Targets()


class Reason(StrEnum):
    """Why a conversation is left as it is."""

    BUSY = "busy"
    UNREADABLE = "unreadable"
    RUN_PLANS_MISMATCH = "run_plans_mismatch"
    VERIFY_FAILED = "verify_failed"
    MODEL_DRIFT = "model_drift"
    TOKEN_MISMATCH = "token_mismatch"
    NOT_ROUND_TRIP = "not_round_trip"
    MOVED_SINCE = "moved_since"


class Mode(StrEnum):
    COUNT = "count"
    DRY_RUN = "dry_run"
    APPLY = "apply"
    RESTORE = "restore"
    DROP_BACKUP = "drop_backup"


# --- the tables -------------------------------------------------------------------


@dataclass(frozen=True)
class _Table:
    name: str
    key: tuple[str, ...]
    # How a row reaches its conversation: its own id, its `conversation`, or its
    # `turn`'s cursor.
    scope: str
    columns: tuple[str, ...]
    jsonb: bool
    transcript: bool = False


_SCOPES: Final = {
    "self": "id = $1",
    "conversation": "conversation = $1",
    "turn": "turn IN (SELECT id FROM turn_cursors WHERE conversation = $1)",
}

TABLES: Final = (
    _Table("conversations", ("id",), "self", ("turn_state", "composition", "canvas_writes"), True),
    _Table("conversation_turns", ("conversation", "position"), "conversation", ("record",), True),
    _Table(
        "conversation_components",
        ("conversation", "component_id"),
        "conversation",
        ("entry",),
        True,
    ),
    _Table(
        "conversation_approvals", ("conversation", "position"), "conversation", ("record",), True
    ),
    _Table(
        "conversation_card_lineage",
        ("conversation", "component_id"),
        "conversation",
        ("members", "warnings"),
        False,
    ),
    _Table(
        "runs",
        ("conversation", "run_id"),
        "conversation",
        ("record", "submission", "retrievals"),
        True,
    ),
    _Table("run_plans", ("conversation", "revision"), "conversation", ("plan",), True),
    _Table("run_keys", ("conversation", "idempotency_key"), "conversation", (), True),
    _Table(
        "turn_cursors",
        ("id",),
        "conversation",
        ("node_input", "pause_payload", "inputs", "state", "error"),
        False,
    ),
    _Table("turn_specs", ("turn", "spec_id"), "turn", ("block",), False),
    _Table("turn_answers", ("turn", "round"), "turn", ("answer", "request"), False),
    _Table("agent_records", ("turn", "seq"), "turn", ("body",), False, transcript=True),
    _Table(
        "turn_frame_lineage",
        ("turn", "spec_id", "content_version"),
        "turn",
        ("members", "warnings"),
        False,
    ),
)
_BY_NAME: Final = {table.name: table for table in TABLES}
# The tables whose key a rewrite can move, so a rewrite replaces their rows.
_REKEYED: Final = frozenset({"run_plans", "run_keys"})


@dataclass(frozen=True)
class Row:
    """One stored row: its key, each json or jsonb column's text, and the whole
    row as `row_to_json` writes it (the before-image)."""

    table: str
    key: tuple[Any, ...]
    texts: Mapping[str, str | None]
    whole: str


# --- walking stored JSON ---------------------------------------------------------


def _nested(text: str) -> JsonValue | None:
    """The JSON object or array a string holds, or `None` when it holds neither."""
    stripped = text.lstrip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict | list) else None


def _strings(value: JsonValue) -> Iterator[str]:
    """Every string `value` holds, keys included, with each string that holds JSON
    walked in place of its text."""
    if isinstance(value, dict):
        for key, member in value.items():
            yield key
            yield from _strings(member)
    elif isinstance(value, list):
        for member in value:
            yield from _strings(member)
    elif isinstance(value, str):
        inner = _nested(value)
        if inner is None:
            yield value
        else:
            yield from _strings(inner)


def _is_plan(value: object) -> bool:
    return isinstance(value, dict) and value.keys() >= _PLAN_KEYS


def _plans(value: JsonValue) -> Iterator[Json]:
    """Every stored plan `value` holds, at any depth and inside JSON strings."""
    if _is_plan(value):
        assert isinstance(value, dict)
        yield value
    elif isinstance(value, dict):
        for member in value.values():
            yield from _plans(member)
    elif isinstance(value, list):
        for member in value:
            yield from _plans(member)
    elif isinstance(value, str) and (inner := _nested(value)) is not None:
        yield from _plans(inner)


def _legacy_shapes(value: JsonValue) -> int:
    """How many tool holders `value` names as `{"server", "name"}`, at any depth and
    inside JSON strings."""
    if isinstance(value, dict):
        tool = value.get("tool")
        own = int(isinstance(tool, dict) and set(tool) == {"server", "name"})
        return own + sum(_legacy_shapes(member) for member in value.values())
    if isinstance(value, list):
        return sum(_legacy_shapes(member) for member in value)
    if isinstance(value, str) and (inner := _nested(value)) is not None:
        return _legacy_shapes(inner)
    return 0


class _NotRoundTripError(Exception):
    """A stored text a rewrite would have to re-encode, which no writer's encoder
    reproduces."""


def _encoders() -> tuple[Callable[[JsonValue], str], ...]:
    # `to_json_param` (json.dumps) writes the columns, and `model_dump_json`
    # writes a plan into a JSON string compact and unescaped.
    return (
        to_json_param,
        lambda value: json.dumps(value, separators=(",", ":"), ensure_ascii=False),
    )


def _reshape(value: JsonValue, rewrite: Rewrite) -> JsonValue:
    """`value` with every plan it holds rewritten by `rewrite`, a JSON string
    re-encoded only where one of the writers' encoders gives back its text."""
    if _is_plan(value):
        assert isinstance(value, dict)
        return rewrite(value)
    if isinstance(value, dict):
        return {key: _reshape(member, rewrite) for key, member in value.items()}
    if isinstance(value, list):
        return [_reshape(member, rewrite) for member in value]
    if isinstance(value, str) and (inner := _nested(value)) is not None:
        changed = _reshape(inner, rewrite)
        if changed == inner:
            return value
        for encode in _encoders():
            if encode(inner) == value:
                return encode(changed)
        raise _NotRoundTripError
    return value


# --- the analysis of one conversation ------------------------------------------------


@dataclass
class Analysis:
    """What one conversation stores and what a rewrite would write.

    `reason` is set when the conversation is left as it is. `updates` maps a row's
    table and key to the new text of each column that changes. `run_plans` and
    `run_keys` are the rows that replace those tables' rows, or `None` when they
    stay."""

    reason: Reason | None = None
    problems: Counter[str] = field(default_factory=Counter)
    plans_read: int = 0
    revisions: dict[str, str] = field(default_factory=dict)
    runs: int = 0
    request_runs: int = 0
    unmapped_references: int = 0
    references: Counter[str] = field(default_factory=Counter)
    legacy_shapes: Counter[str] = field(default_factory=Counter)
    collisions: int = 0
    runs_rekeyed: int = 0
    digests_recomputed: int = 0
    updates: dict[tuple[str, tuple[Any, ...]], dict[str, str]] = field(default_factory=dict)
    run_plans: list[tuple[str, str]] | None = None
    run_keys: list[tuple[str, str]] | None = None

    @property
    def changes(self) -> bool:
        return bool(self.updates) or self.run_plans is not None or self.run_keys is not None


# The order a conversation's first reason is chosen in.
_REASON_ORDER: Final = (
    Reason.UNREADABLE,
    Reason.RUN_PLANS_MISMATCH,
    Reason.VERIFY_FAILED,
    Reason.MODEL_DRIFT,
    Reason.TOKEN_MISMATCH,
    Reason.NOT_ROUND_TRIP,
)


def _loaded(text: str | None) -> JsonValue:
    return None if text is None else json.loads(text)


def analyse(
    rows: Sequence[Row],
    *,
    principal: str,
    conversation_id: str,
    targets: Targets = CURRENT_TARGETS,
) -> Analysis:
    """What a rewrite of the conversation `rows` hold would write, and why it would
    leave the conversation as it is. Pure: it reads only `rows`.

    `principal` and `conversation_id` are the `conversations` row's columns, which
    a run's key hashes (`harness.conversation.ledger_conversation_id`).
    """
    found = Analysis()
    values = {
        (row.table, row.key, column): _loaded(text)
        for row in rows
        for column, text in row.texts.items()
    }
    for (table, _, column), value in values.items():
        if shapes := _legacy_shapes(value):
            found.legacy_shapes[f"{table}.{column}"] += shapes

    _map_plans(found, rows, values, targets)
    runs = _check_runs(found, rows, values, principal=principal, conversation_id=conversation_id)
    if found.problems:
        found.reason = next(reason for reason in _REASON_ORDER if found.problems[reason])
        return found
    _rewrite(
        found, rows, values, runs, targets, principal=principal, conversation_id=conversation_id
    )
    if found.problems:
        found.reason = next(reason for reason in _REASON_ORDER if found.problems[reason])
        found.updates, found.run_plans, found.run_keys = {}, None, None
    return found


def _map_plans(
    found: Analysis,
    rows: Sequence[Row],
    values: Mapping[tuple[str, tuple[Any, ...], str], JsonValue],
    targets: Targets,
) -> None:
    """Map each plan outside a transcript from its stored revision to its target's,
    and check each `run_plans` row is stored under its plan's revision."""
    seen: set[str] = set()
    for (table, _, _), value in values.items():
        if _BY_NAME[table].transcript:
            continue
        for plan in _plans(value):
            fingerprint = json.dumps(plan, sort_keys=True)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            found.plans_read += 1
            try:
                old = legacy_revision(plan)
                target = targets.plan(plan)
                new = legacy_revision(target)
                live = plan_revision(Plan.model_validate_json(json.dumps(target)))
            except (UnreadablePlanError, pydantic.ValidationError):
                found.problems[Reason.UNREADABLE] += 1
                continue
            if new != live:
                found.problems[Reason.MODEL_DRIFT] += 1
            elif new != old:
                found.revisions[old] = new
    for row in rows:
        if row.table != "run_plans":
            continue
        try:
            stored_under = legacy_revision(values[("run_plans", row.key, "plan")])
        except UnreadablePlanError:
            found.problems[Reason.UNREADABLE] += 1
            continue
        if stored_under != row.key[1]:
            found.problems[Reason.RUN_PLANS_MISMATCH] += 1


@dataclass(frozen=True)
class _Run:
    key: tuple[Any, ...]
    record: Json
    submission: Json
    admitted_at: str


def _check_runs(
    found: Analysis,
    rows: Sequence[Row],
    values: Mapping[tuple[str, tuple[Any, ...], str], JsonValue],
    *,
    principal: str,
    conversation_id: str,
) -> list[_Run]:
    """Verify each run's stored digest and key against its stored rows, and the
    live model's digest against the frozen one."""
    ledger_id = ledger_conversation_id(principal, conversation_id)
    keys = {row.key[1] for row in rows if row.table == "run_keys"}
    plan_revisions = {row.key[1] for row in rows if row.table == "run_plans"}
    runs: list[_Run] = []
    for row in rows:
        if row.table != "runs":
            continue
        found.runs += 1
        record = values[("runs", row.key, "record")]
        submission = values[("runs", row.key, "submission")]
        if not isinstance(record, dict) or not isinstance(submission, dict):
            found.problems[Reason.VERIFY_FAILED] += 1
            continue
        authorisation = record.get("authorisation")
        kind = authorisation.get("kind") if isinstance(authorisation, dict) else None
        if kind == "request":
            found.request_runs += 1
        elif (
            kind == "plan_approval"
            and isinstance(authorisation, dict)
            and authorisation.get("approved_revision") not in plan_revisions
        ):
            found.unmapped_references += 1
        try:
            digest = legacy_digest(record, submission)
            key = legacy_key(record, principal=principal, conversation_id=ledger_id)
            live = submission_digest(
                submission=Submission.model_validate(submission),
                source_policy=stored_run(record).authorisation.source_policy,
            )
        except (UnreadablePlanError, pydantic.ValidationError):
            found.problems[Reason.UNREADABLE] += 1
            continue
        if (
            digest != record.get("submission_digest")
            or key != record.get("idempotency_key")
            or key not in keys
        ):
            found.problems[Reason.VERIFY_FAILED] += 1
        elif live != digest:
            found.problems[Reason.MODEL_DRIFT] += 1
        else:
            runs.append(_Run(row.key, record, submission, str(record.get("admitted_at"))))
    return runs


def _substituter(revisions: Mapping[str, str]) -> tuple[dict[str, str], Callable[[str], str]]:
    """The token lookup, each mapped revision and its prefix, and a one-pass
    substitution over a text."""
    lookup = dict(revisions)
    lookup.update({old[:_PREFIX]: new[:_PREFIX] for old, new in revisions.items()})

    def substitute(text: str) -> str:
        return _TOKEN.sub(lambda match: lookup.get(match.group(), match.group()), text)

    return lookup, substitute


def _counted(text: str, lookup: Mapping[str, str]) -> int:
    return sum(1 for match in _TOKEN.finditer(text) if match.group() in lookup)


def _structural(value: JsonValue, lookup: Mapping[str, str]) -> int:
    return sum(_counted(text, lookup) for text in _strings(value))


def _rewrite(
    found: Analysis,
    rows: Sequence[Row],
    values: Mapping[tuple[str, tuple[Any, ...], str], JsonValue],
    runs: Sequence[_Run],
    targets: Targets,
    *,
    principal: str,
    conversation_id: str,
) -> None:
    """Fill `found.updates`, `found.run_plans` and `found.run_keys`, or count why not."""
    lookup, substitute = _substituter(found.revisions)
    texts: dict[tuple[str, tuple[Any, ...], str], str | None] = {}
    for row in rows:
        table = _BY_NAME[row.table]
        for column, text in row.texts.items():
            if text is None:
                texts[(row.table, row.key, column)] = None
                continue
            value = values[(row.table, row.key, column)]
            try:
                shaped = _shaped(table, column, value, text, targets)
            except _NotRoundTripError:
                found.problems[Reason.NOT_ROUND_TRIP] += 1
                continue
            before = _structural(json.loads(shaped), lookup) if lookup else 0
            if lookup and _counted(shaped, lookup) != before:
                found.problems[Reason.TOKEN_MISMATCH] += 1
                continue
            written = substitute(shaped) if before else shaped
            if before and _structural(json.loads(written), lookup):
                found.problems[Reason.TOKEN_MISMATCH] += 1
                continue
            found.references[f"{row.table}.{column}"] += before
            texts[(row.table, row.key, column)] = written
    if found.problems:
        return

    key_moves = _rekey_runs(
        found, runs, texts, principal=principal, conversation_id=conversation_id
    )
    if found.problems:
        return
    for row in rows:
        changed = {
            column: new
            for column, text in row.texts.items()
            if (new := texts[(row.table, row.key, column)]) is not None and new != text
        }
        if row.table == "turn_specs" and "block" in changed:
            changed["digest"] = hashlib.sha256(changed["block"].encode()).hexdigest()
        if changed and row.table not in _REKEYED:
            found.updates[(row.table, row.key)] = changed
    _replace_run_plans(found, rows, texts)
    _replace_run_keys(found, rows, runs, key_moves)


def _shaped(table: _Table, column: str, value: JsonValue, text: str, targets: Targets) -> str:
    """`text` with its column's value in the target form, or `text` itself when
    the target leaves it as it is."""
    if table.transcript or value is None:
        return text
    if table.name == "runs" and column in ("record", "submission"):
        assert isinstance(value, dict)
        rewrite = targets.record if column == "record" else targets.submission
        reshaped: JsonValue = rewrite(value)
    else:
        reshaped = _reshape(value, targets.plan)
    if reshaped == value:
        return text
    if not table.jsonb and to_json_param(value) != text:
        raise _NotRoundTripError
    return to_json_param(reshaped)


def _rekey_runs(
    found: Analysis,
    runs: Sequence[_Run],
    texts: dict[tuple[str, tuple[Any, ...], str], str | None],
    *,
    principal: str,
    conversation_id: str,
) -> dict[str, str]:
    """Recompute each run's digest and key from its rewritten rows, in `texts`,
    and return each moved key's new key."""
    ledger_id = ledger_conversation_id(principal, conversation_id)
    moves: dict[str, str] = {}
    for run in runs:
        record_text = texts[("runs", run.key, "record")]
        submission_text = texts[("runs", run.key, "submission")]
        assert record_text is not None
        assert submission_text is not None
        record = json.loads(record_text)
        submission = json.loads(submission_text)
        digest = legacy_digest(record, submission)
        live = submission_digest(
            submission=Submission.model_validate(submission),
            source_policy=stored_run(record).authorisation.source_policy,
        )
        if live != digest:
            found.problems[Reason.MODEL_DRIFT] += 1
            continue
        if digest != record["submission_digest"]:
            found.digests_recomputed += 1
            record["submission_digest"] = digest
        old_key = str(run.record["idempotency_key"])
        key = legacy_key(record, principal=principal, conversation_id=ledger_id)
        if key != old_key:
            if moves.setdefault(old_key, key) != key:
                found.problems[Reason.VERIFY_FAILED] += 1
                continue
            found.runs_rekeyed += 1
            record["idempotency_key"] = key
        if record != json.loads(record_text):
            texts[("runs", run.key, "record")] = to_json_param(record)
    return moves


def _replace_run_plans(
    found: Analysis,
    rows: Sequence[Row],
    texts: Mapping[tuple[str, tuple[Any, ...], str], str | None],
) -> None:
    stored = [row for row in rows if row.table == "run_plans"]
    replaced: dict[str, str] = {}
    moved = False
    for row in stored:
        revision = found.revisions.get(row.key[1], row.key[1])
        plan = texts[("run_plans", row.key, "plan")]
        assert plan is not None
        moved = moved or revision != row.key[1] or plan != row.texts["plan"]
        if revision in replaced:
            found.collisions += 1
            continue
        replaced[revision] = plan
    if moved:
        found.run_plans = sorted(replaced.items())


def _replace_run_keys(
    found: Analysis, rows: Sequence[Row], runs: Sequence[_Run], moves: Mapping[str, str]
) -> None:
    if not moves:
        return
    admitted = {run.key[1]: run.admitted_at for run in runs}
    replaced: dict[str, str] = {}
    for row in rows:
        if row.table != "run_keys":
            continue
        key = moves.get(row.key[1], row.key[1])
        run_id = json.loads(row.whole)["run_id"]
        held = replaced.get(key)
        if held is not None:
            found.collisions += 1
            if admitted.get(held, "") >= admitted.get(run_id, ""):
                continue
        replaced[key] = run_id
    found.run_keys = sorted(replaced.items())


# --- the database ----------------------------------------------------------------


_CONVERSATION_ROW: Final = (
    "SELECT id, principal, conversation_id, version, lease_segment_id, lease_expires_at, "
    "({now}) AS db_now FROM conversations WHERE id = $1"
)


async def _read_rows(conn: Any, pk: int) -> list[Row]:
    rows: list[Row] = []
    for table in TABLES:
        columns = ", ".join(f"t.{column}::text AS {column}" for column in table.columns)
        selected = ", ".join(
            ["row_to_json(t)::text AS whole", *(f"t.{part}" for part in table.key)]
            + ([columns] if columns else [])
        )
        order = ", ".join(f"t.{part}" for part in table.key)
        records = await conn.fetch(
            f"SELECT {selected} FROM {table.name} t WHERE t.{_SCOPES[table.scope]} "
            f"ORDER BY {order}",
            pk,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
        rows.extend(
            Row(
                table=table.name,
                key=tuple(record[part] for part in table.key),
                texts={column: record[column] for column in table.columns},
                whole=record["whole"],
            )
            for record in records
        )
    return rows


async def _ensure_backup_table(conn: Any) -> None:
    await conn.execute(
        f"CREATE TABLE IF NOT EXISTS {BACKUP_TABLE} ("
        "rewrite_id text NOT NULL, conversation bigint NOT NULL, table_name text NOT NULL, "
        "row json NOT NULL, version_after bigint NOT NULL, "
        "taken_at timestamptz NOT NULL DEFAULT now())",
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )


def _where(table: _Table, start: int) -> str:
    return " AND ".join(f"{part} = ${start + index}" for index, part in enumerate(table.key))


async def _write(
    conn: Any,
    *,
    pk: int,
    version: int,
    lease_lapsed: bool,
    rows: Sequence[Row],
    found: Analysis,
    rewrite_id: str,
) -> None:
    """Write `found`'s rewrite of conversation `pk`, its before-images first."""
    images = [
        row
        for row in rows
        if (row.table, row.key) in found.updates
        or (row.table == "run_plans" and found.run_plans is not None)
        or (row.table == "run_keys" and found.run_keys is not None)
    ]
    await conn.executemany(
        f"INSERT INTO {BACKUP_TABLE} (rewrite_id, conversation, table_name, row, version_after) "
        "VALUES ($1, $2, $3, $4::text::json, $5)",
        [(rewrite_id, pk, row.table, row.whole, version + 1) for row in images],
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    for (name, key), changed in found.updates.items():
        table = _BY_NAME[name]
        sets = ", ".join(
            f"{column} = ${index + 1}::text"
            + ("" if column == "digest" else ("::jsonb" if table.jsonb else "::json"))
            for index, column in enumerate(changed)
        )
        await conn.execute(
            f"UPDATE {name} SET {sets} WHERE {_where(table, len(changed) + 1)}",
            *changed.values(),
            *key,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
    if found.run_plans is not None:
        await conn.execute("DELETE FROM run_plans WHERE conversation = $1", pk)
        await conn.executemany(
            "INSERT INTO run_plans (conversation, revision, plan) VALUES ($1, $2, $3::text::jsonb)",
            [(pk, revision, plan) for revision, plan in found.run_plans],
        )
    if found.run_keys is not None:
        await conn.execute("DELETE FROM run_keys WHERE conversation = $1", pk)
        await conn.executemany(
            "INSERT INTO run_keys (conversation, idempotency_key, run_id) VALUES ($1, $2, $3)",
            [(pk, key, run_id) for key, run_id in found.run_keys],
        )
    cursors = {key[0] for name, key in found.updates if name == "turn_cursors"}
    if cursors:
        await conn.execute(
            "UPDATE turn_cursors SET version = version + 1, updated_at = now() "
            "WHERE id = ANY($1::bigint[])",
            sorted(cursors),
        )
    # Clearing a lapsed lease makes its holder's renewal and fenced writes fail.
    # A pending `lease_cancel` stays for the next lease write to stamp.
    lease = (
        ", lease_segment_id = NULL, lease_owner = NULL, lease_expires_at = NULL"
        if lease_lapsed
        else ""
    )
    await conn.execute(
        f"UPDATE conversations SET version = version + 1, updated_at = now(){lease} WHERE id = $1",
        pk,
    )
    await conn.execute("SET CONSTRAINTS ALL IMMEDIATE")


async def _restore(conn: Any, *, pk: int, images: Sequence[asyncpg.Record]) -> None:
    """Write conversation `pk`'s before-images back, replacing the rows of a
    rekeyed table whole."""
    tables = {image["table_name"] for image in images}
    for name in sorted(tables & _REKEYED):
        await conn.execute(f"DELETE FROM {name} WHERE conversation = $1", pk)
    for image in images:
        table = _BY_NAME[image["table_name"]]
        if table.name in _REKEYED:
            await conn.execute(
                f"INSERT INTO {table.name} SELECT * FROM "
                f"json_populate_record(NULL::{table.name}, $1::text::json)",
                image["row"],
            )
            continue
        columns = [*table.columns, *(("digest",) if table.name == "turn_specs" else ())]
        sets = ", ".join(f"{column} = r.{column}" for column in columns)
        joined = " AND ".join(f"t.{part} = r.{part}" for part in table.key)
        await conn.execute(
            f"UPDATE {table.name} t SET {sets} FROM "
            f"json_populate_record(NULL::{table.name}, $1::text::json) r WHERE {joined}",
            image["row"],
        )
    cursors = [
        json.loads(image["row"])["id"] for image in images if image["table_name"] == "turn_cursors"
    ]
    if cursors:
        await conn.execute(
            "UPDATE turn_cursors SET version = version + 1, updated_at = now() "
            "WHERE id = ANY($1::bigint[])",
            cursors,
        )
    await conn.execute(
        "UPDATE conversations SET version = version + 1, updated_at = now() WHERE id = $1", pk
    )
    await conn.execute("SET CONSTRAINTS ALL IMMEDIATE")


# --- the report ------------------------------------------------------------------


@dataclass
class Summary:
    mode: Mode
    rewrite_id: str | None
    conversations: int = 0
    idle: int = 0
    plans_read: int = 0
    revisions_moving: int = 0
    revisions_collapsing: int = 0
    runs: int = 0
    request_runs: int = 0
    runs_rekeyed: int = 0
    digests_recomputed: int = 0
    unmapped_references: int = 0
    collisions: int = 0
    rewritten: int = 0
    references: Counter[str] = field(default_factory=Counter)
    legacy_shapes: Counter[str] = field(default_factory=Counter)
    problems: Counter[str] = field(default_factory=Counter)
    remainder: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))

    def add(self, found: Analysis) -> None:
        self.plans_read += found.plans_read
        self.revisions_moving += len(found.revisions)
        self.revisions_collapsing += sum(
            count - 1 for count in Counter(found.revisions.values()).values() if count > 1
        )
        self.runs += found.runs
        self.request_runs += found.request_runs
        self.runs_rekeyed += found.runs_rekeyed
        self.digests_recomputed += found.digests_recomputed
        self.unmapped_references += found.unmapped_references
        self.collisions += found.collisions
        self.references.update(found.references)
        self.legacy_shapes.update(found.legacy_shapes)
        self.problems.update(found.problems)

    def line(self) -> dict[str, JsonValue]:
        remainder = {reason: sorted(pks) for reason, pks in sorted(self.remainder.items())}
        return {
            "event": "plan_rewrite_summary",
            "mode": self.mode.value,
            "rewrite_id": self.rewrite_id,
            "conversations": self.conversations,
            "idle": self.idle,
            "busy": len(self.remainder.get(Reason.BUSY, [])),
            "plans_read": self.plans_read,
            "revisions_moving": self.revisions_moving,
            "revisions_collapsing": self.revisions_collapsing,
            "runs": self.runs,
            "request_runs": self.request_runs,
            "runs_rekeyed": self.runs_rekeyed,
            "digests_recomputed": self.digests_recomputed,
            "unmapped_references": self.unmapped_references,
            "collisions": self.collisions,
            "rewritten": self.rewritten,
            **{reason.value: self.problems[reason] for reason in _REASON_ORDER},
            "references": dict(sorted(self.references.items())),
            "legacy_shapes": dict(sorted(self.legacy_shapes.items())),
            "remainder": dict(remainder.items()),
        }

    def status(self) -> int:
        if any(reason != Reason.BUSY for reason in self.remainder):
            return 1
        return 3 if self.remainder else 0


def _report(out: TextIO, line: Mapping[str, JsonValue]) -> None:
    print(json.dumps(line, sort_keys=False), file=out, flush=True)


# --- the run ---------------------------------------------------------------------


class _BusyError(Exception):
    pass


async def run(
    engine: AsyncEngine,
    *,
    mode: Mode,
    conversations: Sequence[int] = (),
    restore_id: str | None = None,
    targets: Targets = CURRENT_TARGETS,
    time_sql: str = DATABASE_NOW,
    out: TextIO = sys.stdout,
) -> int:
    """Run `mode` over `conversations` (every conversation when empty) on `engine`,
    print its report to `out`, and return the exit status.

    `restore_id` names the apply `Mode.RESTORE` writes back. `targets` is the form
    a rewrite moves stored plans to. `time_sql` is the SQL expression a lease's
    expiry is compared with, the store's clock (`harness.studio_store.DATABASE_NOW`).
    """
    async with engine.connect() as sa_conn:
        raw = await sa_conn.get_raw_connection()
        conn = raw.driver_connection
        assert conn is not None
        if not await conn.fetchval("SELECT pg_try_advisory_lock($1)", _RUN_LOCK_KEY):
            print("plan_rewrite: another run holds the lock", file=sys.stderr)
            return 1
        try:
            if mode is Mode.DROP_BACKUP:
                await conn.execute(f"DROP TABLE IF EXISTS {BACKUP_TABLE}")
                _report(out, {"event": "plan_rewrite_summary", "mode": mode.value})
                return 0
            if mode is Mode.RESTORE:
                assert restore_id is not None
                summary = Summary(mode=mode, rewrite_id=restore_id)
                await _restore_all(conn, summary, restore_id, conversations, time_sql, out)
            else:
                rewrite_id = uuid.uuid4().hex if mode is Mode.APPLY else None
                summary = Summary(mode=mode, rewrite_id=rewrite_id)
                pks = list(conversations) or [
                    record["id"]
                    for record in await conn.fetch("SELECT id FROM conversations ORDER BY id")
                ]
                for pk in pks:
                    await _one(conn, summary, pk, mode, rewrite_id, targets, time_sql, out)
        except asyncpg.PostgresError as exc:
            print(
                f"plan_rewrite: refused, SQLSTATE {getattr(exc, 'sqlstate', None)}: {exc}",
                file=sys.stderr,
            )
            return 1
        finally:
            await conn.execute("SELECT pg_advisory_unlock($1)", _RUN_LOCK_KEY)
    _report(out, summary.line())
    return summary.status()


async def _locked(conn: Any, pk: int, *, lock: bool, time_sql: str) -> asyncpg.Record | None:
    """Conversation `pk`'s row, locked `NOWAIT` when `lock`; raises `_BusyError` when
    its lease is live or the lock is refused."""
    query = _CONVERSATION_ROW.format(now=time_sql) + (" FOR UPDATE NOWAIT" if lock else "")
    try:
        row = await conn.fetchrow(query, pk, timeout=MIGRATION_CALL_TIMEOUT_S)
    except asyncpg.LockNotAvailableError as exc:
        raise _BusyError from exc
    if row is None:
        return None
    if row["lease_segment_id"] is not None and row["lease_expires_at"] > row["db_now"]:
        raise _BusyError
    return row


async def _one(
    conn: Any,
    summary: Summary,
    pk: int,
    mode: Mode,
    rewrite_id: str | None,
    targets: Targets,
    time_sql: str,
    out: TextIO,
) -> None:
    summary.conversations += 1
    transaction = (
        conn.transaction(isolation="repeatable_read", readonly=True)
        if mode is Mode.COUNT
        else conn.transaction()
    )
    await transaction.start()
    commit = False
    try:
        await bound_and_lock(conn)
        row = await _locked(conn, pk, lock=mode is not Mode.COUNT, time_sql=time_sql)
        if row is None:
            return
        summary.idle += 1
        rows = await _read_rows(conn, pk)
        found = analyse(
            rows,
            principal=row["principal"],
            conversation_id=row["conversation_id"],
            targets=targets,
        )
        summary.add(found)
        if found.reason is not None:
            summary.remainder[found.reason].append(pk)
            _report(out, _conversation_line(pk, "skipped", found))
            return
        if not found.changes:
            return
        if mode is not Mode.COUNT:
            await _ensure_backup_table(conn)
            await _write(
                conn,
                pk=pk,
                version=row["version"],
                lease_lapsed=row["lease_segment_id"] is not None,
                rows=rows,
                found=found,
                rewrite_id=rewrite_id or "dry_run",
            )
        commit = mode is Mode.APPLY
        if commit:
            summary.rewritten += 1
        _report(out, _conversation_line(pk, "rewritten" if commit else "would_rewrite", found))
    except (_BusyError, asyncpg.LockNotAvailableError):
        summary.remainder[Reason.BUSY].append(pk)
        _report(out, _bare_line(pk, "skipped", Reason.BUSY))
    finally:
        if commit:
            await transaction.commit()
        else:
            await transaction.rollback()


def _bare_line(pk: int, outcome: str, reason: Reason | None) -> dict[str, JsonValue]:
    return {
        "event": "plan_rewrite_conversation",
        "conversation": pk,
        "outcome": outcome,
        "reason": reason.value if reason is not None else None,
    }


def _conversation_line(pk: int, outcome: str, found: Analysis) -> dict[str, JsonValue]:
    return {
        "event": "plan_rewrite_conversation",
        "conversation": pk,
        "outcome": outcome,
        "reason": found.reason.value if found.reason is not None else None,
        "problems": dict(sorted(found.problems.items())),
        "revisions_moving": len(found.revisions),
        "runs_rekeyed": found.runs_rekeyed,
        "references": dict(sorted(found.references.items())),
        "collisions": found.collisions,
    }


async def _restore_all(
    conn: Any,
    summary: Summary,
    restore_id: str,
    conversations: Sequence[int],
    time_sql: str,
    out: TextIO,
) -> None:
    exists = await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", BACKUP_TABLE)
    if not exists:
        return
    images = await conn.fetch(
        f"SELECT conversation, table_name, row::text AS row, version_after FROM {BACKUP_TABLE} "
        "WHERE rewrite_id = $1 ORDER BY conversation, taken_at",
        restore_id,
    )
    by_conversation: dict[int, list[asyncpg.Record]] = defaultdict(list)
    for image in images:
        if not conversations or image["conversation"] in conversations:
            by_conversation[image["conversation"]].append(image)
    for pk, held in sorted(by_conversation.items()):
        summary.conversations += 1
        transaction = conn.transaction()
        await transaction.start()
        commit = False
        try:
            await bound_and_lock(conn)
            row = await _locked(conn, pk, lock=True, time_sql=time_sql)
            if row is None:
                continue
            summary.idle += 1
            if row["version"] != held[0]["version_after"]:
                summary.remainder[Reason.MOVED_SINCE].append(pk)
                _report(out, _bare_line(pk, "skipped", Reason.MOVED_SINCE))
                continue
            await _restore(conn, pk=pk, images=held)
            commit = True
            summary.rewritten += 1
            _report(out, _bare_line(pk, "restored", None))
        except (_BusyError, asyncpg.LockNotAvailableError):
            summary.remainder[Reason.BUSY].append(pk)
            _report(out, _bare_line(pk, "skipped", Reason.BUSY))
        finally:
            if commit:
                await transaction.commit()
            else:
                await transaction.rollback()


# --- the command line ------------------------------------------------------------


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m harness.db.plan_rewrite",
        description="Rewrite stored plan revisions to the form this release stores. "
        "A dry run, rolled back, unless a mode is given.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--count", action="store_true", help="read only; report what would move")
    modes.add_argument("--apply", action="store_true", help="commit each conversation's rewrite")
    modes.add_argument(
        "--restore", metavar="REWRITE_ID", help="write back the before-images of one apply"
    )
    modes.add_argument(
        "--drop-backup", action="store_true", help=f"drop {BACKUP_TABLE}, the before-images"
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


def _mode(arguments: argparse.Namespace) -> Mode:
    if arguments.count:
        return Mode.COUNT
    if arguments.apply:
        return Mode.APPLY
    if arguments.restore:
        return Mode.RESTORE
    if arguments.drop_backup:
        return Mode.DROP_BACKUP
    return Mode.DRY_RUN


def main(argv: Sequence[str] | None = None) -> int:
    """Run the chosen mode and print its report. Returns the exit status."""
    arguments = _arguments(argv)
    try:
        settings = Settings()
    except pydantic.ValidationError as exc:
        # Each error's location and message only: an error's input can hold a
        # secret, such as the password in `DATABASE_URL`.
        errors = "\n".join(
            f"  {'.'.join(map(str, error['loc'])) or 'settings'}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
        print(f"plan_rewrite: the database settings are invalid:\n{errors}", file=sys.stderr)
        return 2
    database = build_database(settings=settings)
    if database is None:
        print("plan_rewrite: set DATABASE_URL or the SESSION_STORE_* variables", file=sys.stderr)
        return 2

    async def go() -> int:
        try:
            return await run(
                database.engine,
                mode=_mode(arguments),
                conversations=arguments.conversation,
                restore_id=arguments.restore,
            )
        finally:
            await database.aclose()

    return asyncio.run(go())


if __name__ == "__main__":
    sys.exit(main())
