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
`turn_specs.digest` of a changed block. A request run the removed direct-recipe
route admitted is keyed by its workflow's digest
(`planner.legacy_request_runs.legacy_graph_digest`) instead, which moves the same
way. `Targets` is the identity in this release, so nothing moves and a run
reports what a later one would find.

For each conversation:

1. Lock its row `FOR UPDATE NOWAIT`; a refused lock is `busy`. Every lease claim,
   save, renewal and fenced write takes the same row, so a turn that starts
   meanwhile waits and then reads the rewritten rows.
2. Check it is idle: its lease is unset or lapsed on the store's clock. A paused
   turn holds no lease and counts as idle.
3. Map every plan it stores, at any depth and inside JSON strings, from its
   stored revision (`legacy_revision`) to the revision of its target form, but
   only when `legacy_revision` and the live model's `plan_revision` agree on the
   target (`model_drift` otherwise). A map that sends two revisions to one, one
   to two, or one onto a value the conversation already holds is a `collision`.
4. Verify before writing: each `run_plans` row is stored under its plan's
   revision (or its workflow's digest), each approved plan under its approval,
   each run's digest and key recompute from its stored rows, and each
   `turn_specs.digest` from its block.
5. Substitute the tokens inside the decoded string values, writing back only the
   token's own characters, so every other byte stays; a token that is itself
   written with escapes is refused (`token_mismatch`). Rewrite shapes where the
   column's text round-trips, recompute the derived values, write whole-row
   before-images to `plan_rewrite_backup` (for inspection only) and the map to
   `plan_rewrite_maps`, bump the conversation's `version` and that of each cursor
   whose row or child rows changed, and clear a lapsed lease, so a stalled
   holder's renewal and fenced writes fail.

A conversation that fails a check stays byte-equal and is reported in the
remainder by reason. Transcripts (`agent_records.body`) take token substitution
only.

Modes: `--count` reads every conversation in a read-only transaction and locks
nothing. The default dry run does every write, checks the deferred constraints,
and rolls back. `--apply` commits. `--restore REWRITE_ID` runs the same rewrite
with that apply's recorded map inverted, under the same lock, idle rule and
checks, so it changes only the tokens and derived values the apply changed and
keeps everything written since. It runs under the registered inverse
(`Targets.inverse`, `REGISTERED`) of the targets whose name the apply recorded,
and refuses a conversation as `no_inverse` when none is registered.
`--drop-backup` drops the tool's tables.

Output: a start line naming the mode and the `rewrite_id`, one JSON line per
conversation with a change or a problem, then one summary line. None holds a
user's text.

Exit status: 0 when nothing is left over; 1 when the database refused, when a
conversation lands in the remainder for a reason other than `busy`, or when a
restore found nothing to restore; 3 when only `busy` conversations remain, so the
runbook runs it again; 2 on a usage error or with no or an invalid database
configuration.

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
import rfc8785
from dfo_analysis_engine.hashed_fields import revision_content
from executor.ledger import stored_run, submission_digest
from executor.run import Submission
from planner.legacy_request_runs import legacy_graph_digest
from planner.legacy_steps import (
    UnreadablePlanError,
    legacy_digest,
    legacy_key,
    legacy_revision,
)
from planner.plan import Plan, plan_revision
from planner.workflow import Workflow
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
MAP_TABLE: Final = "plan_rewrite_maps"
# A fixed 64-bit number that names this tool's session lock in `pg_locks`.
_RUN_LOCK_KEY: Final = 0x706C616E5F7277  # "plan_rw"
# A revision is a SHA-256 hex digest, named in model-facing text by its first 12.
_PREFIX: Final = 12
_TOKEN: Final = re.compile(r"(?<![0-9a-f])(?:[0-9a-f]{64}|[0-9a-f]{12})(?![0-9a-f])")
# A JSON string literal in JSON text. Outside strings JSON holds no quote.
_STRING: Final = re.compile(r'"(?:[^"\\]|\\.)*"', re.DOTALL)
_ESCAPES: Final = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
# The keys that mark a stored `planner.plan.Plan`; a `PlanRecord` holds no
# `evidence_requirements`, a submission no `question`.
_PLAN_KEYS: Final = frozenset({"question", "evidence_requirements", "decisions"})


def _same(value: Json) -> Json:
    return value


@dataclass(frozen=True, kw_only=True)
class Targets:
    """The form a rewrite moves a stored plan, run submission and run record to,
    each as a rewrite of a stored one.

    `name` is what an apply records in `plan_rewrite_maps`, and `inverse` names
    the registered `Targets` (`REGISTERED`) that moves the form back, which
    `--restore` runs under; `None` when no form moves it back."""

    name: str
    inverse: str | None
    plan: Rewrite = _same
    submission: Rewrite = _same
    record: Rewrite = _same


IDENTITY: Final = Targets(name="identity", inverse="identity")
# The form this release moves stored plans to: the identity.
CURRENT_TARGETS: Final = IDENTITY
# Every form an apply can have run under, by name, so a restore finds the
# inverse of the one an apply recorded.
REGISTERED: Final[dict[str, Targets]] = {IDENTITY.name: IDENTITY}


class Reason(StrEnum):
    """Why a conversation is left as it is."""

    BUSY = "busy"
    GONE = "gone"
    NOT_IN_REWRITE = "not_in_rewrite"
    NO_INVERSE = "no_inverse"
    UNREADABLE = "unreadable"
    RUN_PLANS_MISMATCH = "run_plans_mismatch"
    VERIFY_FAILED = "verify_failed"
    MODEL_DRIFT = "model_drift"
    MAP_MISMATCH = "map_mismatch"
    COLLISION = "collision"
    TOKEN_MISMATCH = "token_mismatch"
    NOT_ROUND_TRIP = "not_round_trip"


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
    # Text columns read beside the JSON ones.
    plain: tuple[str, ...] = ()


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
    _Table(
        "run_keys",
        ("conversation", "idempotency_key"),
        "conversation",
        (),
        True,
        plain=("run_id",),
    ),
    _Table(
        "turn_cursors",
        ("id",),
        "conversation",
        ("node_input", "pause_payload", "inputs", "state", "error"),
        False,
    ),
    _Table("turn_specs", ("turn", "spec_id"), "turn", ("block",), False, plain=("digest",)),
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
    """One stored row: its key, each json or jsonb column's text, its plain text
    columns, and the whole row as `row_to_json` writes it (the before-image)."""

    table: str
    key: tuple[Any, ...]
    texts: Mapping[str, str | None]
    whole: str
    plain: Mapping[str, Any] = field(default_factory=dict)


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


class EscapedTokenError(Exception):
    """A token written with escapes in the stored text, which a substitution could
    not replace without re-encoding its neighbours."""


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


# --- substituting tokens in place ------------------------------------------------


def _decoded(body: str) -> list[tuple[str, int, int, bool]]:
    """Each character a JSON string literal's `body` decodes to, with the span of
    `body` it was written as and whether it was written as itself."""
    chars: list[tuple[str, int, int, bool]] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char != "\\":
            chars.append((char, index, index + 1, True))
            index += 1
            continue
        escape = body[index + 1]
        if escape != "u":
            chars.append((_ESCAPES[escape], index, index + 2, False))
            index += 2
            continue
        code = int(body[index + 2 : index + 6], 16)
        end = index + 6
        if 0xD800 <= code < 0xDC00 and body[end : end + 2] == "\\u":
            low = int(body[end + 2 : end + 6], 16)
            if 0xDC00 <= low < 0xE000:
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                end += 6
        chars.append((chr(code), index, end, False))
        index = end
    return chars


def _edits(text: str, lookup: Mapping[str, str]) -> list[tuple[int, int, str]]:
    """The spans of JSON text `text` to replace, each a token `lookup` maps, found
    in the decoded string values (nested JSON strings included) and named by the
    characters that wrote it.

    Raises:
        EscapedTokenError: A token is written with an escape.
    """
    edits: list[tuple[int, int, str]] = []
    for literal in _STRING.finditer(text):
        start = literal.start() + 1
        chars = _decoded(literal.group()[1:-1])
        decoded = "".join(char for char, _, _, _ in chars)
        if _nested(decoded) is not None:
            inner = _edits(decoded, lookup)
        else:
            inner = [
                (token.start(), token.end(), lookup[token.group()])
                for token in _TOKEN.finditer(decoded)
                if token.group() in lookup
            ]
        for begin, end, replacement in inner:
            span = chars[begin:end]
            as_itself = all(plain for _, _, _, plain in span) and all(
                span[k + 1][1] == span[k][2] for k in range(len(span) - 1)
            )
            if not as_itself:
                raise EscapedTokenError
            edits.append((start + span[0][1], start + span[-1][2], replacement))
    return edits


def substitute(text: str, lookup: Mapping[str, str]) -> tuple[str, int]:
    """JSON text `text` with each token `lookup` maps replaced where a decoded
    string value holds it, every other character kept, and the number replaced.
    A token is bounded by the decoded characters beside it, so one beside an
    escaped character (`\\u201c`) is found.

    Raises:
        EscapedTokenError: A token is itself written with an escape.
    """
    edits = _edits(text, lookup)
    if not edits:
        return text, 0
    parts: list[str] = []
    at = 0
    for begin, end, replacement in edits:
        parts += [text[at:begin], replacement]
        at = end
    parts.append(text[at:])
    return "".join(parts), len(edits)


def _counted(value: JsonValue, lookup: Mapping[str, str] | frozenset[str]) -> int:
    return sum(
        1 for text in _strings(value) for match in _TOKEN.finditer(text) if match.group() in lookup
    )


def _lookup(revisions: Mapping[str, str]) -> dict[str, str]:
    """Each mapped revision and its 12-character prefix, to what it becomes."""
    lookup = dict(revisions)
    lookup.update({old[:_PREFIX]: new[:_PREFIX] for old, new in revisions.items()})
    return lookup


def live_graph_digest(workflow: JsonValue) -> str:
    """`legacy_graph_digest` as the live `Workflow` model reads `workflow`."""
    return hashlib.sha256(
        rfc8785.dumps(revision_content(Workflow.model_validate(workflow)))
    ).hexdigest()


# --- the analysis of one conversation ------------------------------------------------


@dataclass
class Analysis:
    """What one conversation stores and what a rewrite would write.

    `reason` is set when the conversation is left as it is. `revisions` maps each
    revision that moves to its new value. `updates` maps a row's table and key to
    the new text of each column that changes. `run_plans` and `run_keys` are the
    rows that replace those tables' rows, or `None` when they stay."""

    reason: Reason | None = None
    problems: Counter[str] = field(default_factory=Counter)
    plans_read: int = 0
    revisions: dict[str, str] = field(default_factory=dict)
    runs: int = 0
    request_runs: int = 0
    unmapped_references: int = 0
    references: Counter[str] = field(default_factory=Counter)
    legacy_shapes: Counter[str] = field(default_factory=Counter)
    token_refused: Counter[str] = field(default_factory=Counter)
    runs_rekeyed: int = 0
    digests_recomputed: int = 0
    updates: dict[tuple[str, tuple[Any, ...]], dict[str, str]] = field(default_factory=dict)
    run_plans: list[tuple[str, str]] | None = None
    run_keys: list[tuple[str, str]] | None = None

    @property
    def changes(self) -> bool:
        return bool(self.updates) or self.run_plans is not None or self.run_keys is not None

    def refuse(self, reason: Reason) -> None:
        self.problems[reason] += 1


# The order a conversation's first reason is chosen in.
_REASON_ORDER: Final = (
    Reason.UNREADABLE,
    Reason.RUN_PLANS_MISMATCH,
    Reason.VERIFY_FAILED,
    Reason.MODEL_DRIFT,
    Reason.MAP_MISMATCH,
    Reason.COLLISION,
    Reason.TOKEN_MISMATCH,
    Reason.NOT_ROUND_TRIP,
)
_READ_ERRORS: Final = (UnreadablePlanError, pydantic.ValidationError)

type _Values = Mapping[tuple[str, tuple[Any, ...], str], JsonValue]


def _loaded(text: str | None) -> JsonValue:
    return None if text is None else json.loads(text)


def _object(value: JsonValue) -> Json | None:
    """`value` as an object, read from a JSON string when it holds one."""
    if isinstance(value, str):
        value = _nested(value)
    return value if isinstance(value, dict) else None


def analyse(
    rows: Sequence[Row],
    *,
    principal: str,
    conversation_id: str,
    targets: Targets = CURRENT_TARGETS,
    expected: Mapping[str, str] | None = None,
) -> Analysis:
    """What a rewrite of the conversation `rows` hold would write, and why it would
    leave the conversation as it is. Pure: it reads only `rows`.

    `principal` and `conversation_id` are the `conversations` row's columns, which
    a run's key hashes (`harness.conversation.ledger_conversation_id`). `expected`,
    for a restore, is the map the rewrite must find: every stored revision it names
    must move to the value it gives, and every revision it names moves, found in a
    plan or not.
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

    seen = _map_plans(found, rows, values, targets)
    if expected is not None:
        _match_expected(found, seen, expected)
    _check_injective(found)
    runs = _check_runs(found, rows, values, principal=principal, conversation_id=conversation_id)
    _check_specs(found, rows)
    if not found.problems:
        _rewrite(
            found, rows, values, runs, targets, principal=principal, conversation_id=conversation_id
        )
    if found.problems:
        found.reason = next(reason for reason in _REASON_ORDER if found.problems[reason])
        found.updates, found.run_plans, found.run_keys = {}, None, None
    return found


def _move(found: Analysis, old: str, new: str) -> None:
    if found.revisions.setdefault(old, new) != new:
        found.refuse(Reason.COLLISION)


def _map_plans(found: Analysis, rows: Sequence[Row], values: _Values, targets: Targets) -> set[str]:
    """Map each plan outside a transcript from its stored revision to its target's,
    and each request run's workflow digest likewise, and check each `run_plans`
    row is stored under one of the two. Returns every stored revision read."""
    seen: set[str] = set()
    fingerprints: set[str] = set()
    for (table, _, _), value in values.items():
        if _BY_NAME[table].transcript:
            continue
        for plan in _plans(value):
            fingerprint = json.dumps(plan, sort_keys=True)
            if fingerprint in fingerprints:
                continue
            fingerprints.add(fingerprint)
            found.plans_read += 1
            try:
                old = legacy_revision(plan)
                target = targets.plan(plan)
                new = legacy_revision(target)
                live = plan_revision(Plan.model_validate_json(json.dumps(target)))
            except _READ_ERRORS:
                found.refuse(Reason.UNREADABLE)
                continue
            seen.add(old)
            approved = plan.get("approved_revision")
            if approved is not None and approved != old:
                found.refuse(Reason.VERIFY_FAILED)
            if new != live:
                found.refuse(Reason.MODEL_DRIFT)
            elif new != old:
                _move(found, old, new)
    for row in rows:
        if row.table != "run_plans":
            continue
        revision = row.key[1]
        seen.add(revision)
        plan = _object(values[("run_plans", row.key, "plan")])
        try:
            if plan is not None and legacy_revision(plan) == revision:
                continue
            workflow = plan.get("workflow") if plan is not None else None
            if plan is None or workflow is None or legacy_graph_digest(workflow) != revision:
                found.refuse(Reason.RUN_PLANS_MISMATCH)
                continue
            moved = targets.plan(plan).get("workflow")
            new, live = legacy_graph_digest(moved), live_graph_digest(moved)
        except _READ_ERRORS:
            found.refuse(Reason.UNREADABLE)
            continue
        if new != live:
            found.refuse(Reason.MODEL_DRIFT)
        elif new != revision:
            _move(found, revision, new)
    return seen


def _match_expected(found: Analysis, seen: set[str], expected: Mapping[str, str]) -> None:
    """For a restore: refuse unless every stored revision `expected` names moves to
    the value it gives, then move every revision it names."""
    if any(found.revisions.get(old) != expected.get(old) for old in seen):
        found.refuse(Reason.MAP_MISMATCH)
    found.revisions = dict(expected)


def _check_injective(found: Analysis) -> None:
    """Refuse a map that sends two revisions, or two prefixes, to one value, or a
    revision onto one that itself moves."""
    news = list(found.revisions.values())
    prefixes = {new[:_PREFIX] for new in news}
    if len(set(news)) != len(news) or len(prefixes) != len(news):
        found.refuse(Reason.COLLISION)
    if set(news) & found.revisions.keys():
        found.refuse(Reason.COLLISION)


@dataclass(frozen=True)
class _Run:
    key: tuple[Any, ...]
    record: Json
    request: bool


def _check_runs(
    found: Analysis,
    rows: Sequence[Row],
    values: _Values,
    *,
    principal: str,
    conversation_id: str,
) -> list[_Run]:
    """Verify each run's stored digest and key against its stored rows, the live
    model's digest against the frozen one, and a request run's workflow digest."""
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
            found.refuse(Reason.VERIFY_FAILED)
            continue
        held = record.get("authorisation")
        authorisation = held if isinstance(held, dict) else {}
        request = authorisation.get("kind") == "request"
        if request:
            found.request_runs += 1
        elif authorisation.get("approved_revision") not in plan_revisions:
            found.unmapped_references += 1
        try:
            digest = legacy_digest(record, submission)
            key = legacy_key(record, principal=principal, conversation_id=ledger_id)
            live = submission_digest(
                submission=Submission.model_validate(submission),
                source_policy=stored_run(record).authorisation.source_policy,
            )
            graph = legacy_graph_digest(submission.get("workflow")) if request else None
        except _READ_ERRORS:
            found.refuse(Reason.UNREADABLE)
            continue
        keyed_by_its_workflow = not request or (
            graph == submission.get("revision") == authorisation.get("graph_digest")
        )
        if (
            digest != record.get("submission_digest")
            or key != record.get("idempotency_key")
            or key not in keys
            or not keyed_by_its_workflow
        ):
            found.refuse(Reason.VERIFY_FAILED)
        elif live != digest:
            found.refuse(Reason.MODEL_DRIFT)
        else:
            runs.append(_Run(row.key, record, request))
    return runs


def _check_specs(found: Analysis, rows: Sequence[Row]) -> None:
    """Verify each spec block's stored digest (`harness.turn.store._spec_digest`)."""
    for row in rows:
        if row.table != "turn_specs":
            continue
        block = row.texts["block"]
        if block is None or hashlib.sha256(block.encode()).hexdigest() != row.plain["digest"]:
            found.refuse(Reason.VERIFY_FAILED)


def _rewrite(
    found: Analysis,
    rows: Sequence[Row],
    values: _Values,
    runs: Sequence[_Run],
    targets: Targets,
    *,
    principal: str,
    conversation_id: str,
) -> None:
    """Fill `found.updates`, `found.run_plans` and `found.run_keys`, or count why not."""
    lookup = _lookup(found.revisions)
    arriving = frozenset(_lookup({new: new for new in found.revisions.values()}))
    texts: dict[tuple[str, tuple[Any, ...], str], str | None] = {}
    for row in rows:
        table = _BY_NAME[row.table]
        for column, text in row.texts.items():
            where = (row.table, row.key, column)
            texts[where] = text
            if text is None:
                continue
            try:
                shaped = _shaped(table, column, values[where], text, targets)
            except _NotRoundTripError:
                found.refuse(Reason.NOT_ROUND_TRIP)
                continue
            except _READ_ERRORS:
                found.refuse(Reason.UNREADABLE)
                continue
            texts[where] = shaped
            if not lookup:
                continue
            before = json.loads(shaped)
            if _counted(before, arriving):
                found.refuse(Reason.COLLISION)
                continue
            try:
                written, replaced = substitute(shaped, lookup)
            except EscapedTokenError:
                found.refuse(Reason.TOKEN_MISMATCH)
                found.token_refused[f"{row.table}.{column}"] += 1
                continue
            if replaced != _counted(before, lookup) or _counted(json.loads(written), lookup):
                found.refuse(Reason.TOKEN_MISMATCH)
                continue
            found.references[f"{row.table}.{column}"] += replaced
            texts[where] = written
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
    _replace_run_keys(found, rows, key_moves)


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
        try:
            digest = legacy_digest(record, submission)
            live = submission_digest(
                submission=Submission.model_validate(submission),
                source_policy=stored_run(record).authorisation.source_policy,
            )
            graph = legacy_graph_digest(submission["workflow"]) if run.request else None
        except _READ_ERRORS:
            found.refuse(Reason.UNREADABLE)
            continue
        if live != digest:
            found.refuse(Reason.MODEL_DRIFT)
            continue
        if run.request and not (
            graph == submission["revision"] == record["authorisation"]["graph_digest"]
        ):
            found.refuse(Reason.VERIFY_FAILED)
            continue
        if digest != record["submission_digest"]:
            found.digests_recomputed += 1
            record["submission_digest"] = digest
        old_key = str(run.record["idempotency_key"])
        try:
            key = legacy_key(record, principal=principal, conversation_id=ledger_id)
        except UnreadablePlanError:
            found.refuse(Reason.UNREADABLE)
            continue
        if key != old_key:
            if moves.setdefault(old_key, key) != key:
                found.refuse(Reason.COLLISION)
                continue
            found.runs_rekeyed += 1
            record["idempotency_key"] = key
        if record != json.loads(record_text):
            texts[("runs", run.key, "record")] = to_json_param(record)
    if len(set(moves.values())) != len(moves):
        found.refuse(Reason.COLLISION)
    return moves


def _replace_run_plans(
    found: Analysis,
    rows: Sequence[Row],
    texts: Mapping[tuple[str, tuple[Any, ...], str], str | None],
) -> None:
    replaced: dict[str, str] = {}
    moved = False
    for row in rows:
        if row.table != "run_plans":
            continue
        revision = found.revisions.get(row.key[1], row.key[1])
        plan = texts[("run_plans", row.key, "plan")]
        assert plan is not None
        moved = moved or revision != row.key[1] or plan != row.texts["plan"]
        if revision in replaced:
            found.refuse(Reason.COLLISION)
        replaced[revision] = plan
    if moved:
        found.run_plans = sorted(replaced.items())


def _replace_run_keys(found: Analysis, rows: Sequence[Row], moves: Mapping[str, str]) -> None:
    if not moves:
        return
    replaced: dict[str, str] = {}
    for row in rows:
        if row.table != "run_keys":
            continue
        key = moves.get(row.key[1], row.key[1])
        if key in replaced:
            found.refuse(Reason.COLLISION)
        replaced[key] = row.plain["run_id"]
    found.run_keys = sorted(replaced.items())


# --- the database ----------------------------------------------------------------


_CONVERSATION_ROW: Final = (
    "SELECT id, principal, conversation_id, version, lease_segment_id, lease_expires_at, "
    "({now}) AS db_now FROM conversations WHERE id = $1"
)


async def _read_rows(conn: Any, pk: int) -> list[Row]:
    rows: list[Row] = []
    for table in TABLES:
        selected = ", ".join(
            [
                "row_to_json(t)::text AS whole",
                *(f"t.{part}" for part in table.key),
                *(f"t.{column}::text AS {column}" for column in table.columns),
                *(f"t.{column}" for column in table.plain),
            ]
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
                plain={column: record[column] for column in table.plain},
            )
            for record in records
        )
    return rows


async def _ensure_tables(conn: Any) -> None:
    await conn.execute(
        f"CREATE TABLE IF NOT EXISTS {BACKUP_TABLE} ("
        "rewrite_id text NOT NULL, conversation bigint NOT NULL, table_name text NOT NULL, "
        "row json NOT NULL, taken_at timestamptz NOT NULL DEFAULT now()); "
        f"CREATE TABLE IF NOT EXISTS {MAP_TABLE} ("
        "rewrite_id text NOT NULL, conversation bigint NOT NULL, old_revision text NOT NULL, "
        "new_revision text NOT NULL, targets text NOT NULL, restored_at timestamptz, "
        "PRIMARY KEY (rewrite_id, conversation, old_revision))",
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )


def _where(table: _Table, start: int) -> str:
    return " AND ".join(f"{part} = ${start + index}" for index, part in enumerate(table.key))


async def _write(
    conn: Any,
    *,
    pk: int,
    lease_lapsed: bool,
    rows: Sequence[Row],
    found: Analysis,
    rewrite_id: str,
    targets: str,
    restoring: bool,
) -> None:
    """Write `found`'s rewrite of conversation `pk` under the targets named
    `targets`: its before-images and its map (or, `restoring`, the mark that the
    map is undone), then its rows."""
    images = [
        row
        for row in rows
        if (row.table, row.key) in found.updates
        or (row.table == "run_plans" and found.run_plans is not None)
        or (row.table == "run_keys" and found.run_keys is not None)
    ]
    image_id = f"restore:{rewrite_id}" if restoring else rewrite_id
    await conn.executemany(
        f"INSERT INTO {BACKUP_TABLE} (rewrite_id, conversation, table_name, row) "
        "VALUES ($1, $2, $3, $4::text::json)",
        [(image_id, pk, row.table, row.whole) for row in images],
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    if restoring:
        await conn.execute(
            f"UPDATE {MAP_TABLE} SET restored_at = now() "
            "WHERE rewrite_id = $1 AND conversation = $2",
            rewrite_id,
            pk,
        )
    else:
        await conn.executemany(
            f"INSERT INTO {MAP_TABLE} "
            "(rewrite_id, conversation, old_revision, new_revision, targets) "
            "VALUES ($1, $2, $3, $4, $5)",
            [(rewrite_id, pk, old, new, targets) for old, new in sorted(found.revisions.items())],
        )
    for (name, key), changed in found.updates.items():
        table = _BY_NAME[name]
        sets = ", ".join(
            f"{column} = ${index + 1}::text"
            + ("" if column in table.plain else ("::jsonb" if table.jsonb else "::json"))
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
    # A cursor whose own row or any of its child rows changed: the first key part
    # of `turn_cursors` is its id, and of a turn-scoped table the cursor's.
    cursors = sorted(
        {
            key[0]
            for name, key in found.updates
            if name == "turn_cursors" or _BY_NAME[name].scope == "turn"
        }
    )
    if cursors:
        await conn.execute(
            "UPDATE turn_cursors SET version = version + 1, updated_at = now() "
            "WHERE id = ANY($1::bigint[])",
            cursors,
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


# --- the report ------------------------------------------------------------------


@dataclass
class Summary:
    mode: Mode
    rewrite_id: str | None
    conversations: int = 0
    idle: int = 0
    plans_read: int = 0
    revisions_moving: int = 0
    runs: int = 0
    request_runs: int = 0
    runs_rekeyed: int = 0
    digests_recomputed: int = 0
    unmapped_references: int = 0
    rewritten: int = 0
    already_restored: int = 0
    nothing_to_restore: bool = False
    references: Counter[str] = field(default_factory=Counter)
    legacy_shapes: Counter[str] = field(default_factory=Counter)
    token_refused: Counter[str] = field(default_factory=Counter)
    problems: Counter[str] = field(default_factory=Counter)
    remainder: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))

    def add(self, found: Analysis) -> None:
        self.plans_read += found.plans_read
        self.revisions_moving += len(found.revisions)
        self.runs += found.runs
        self.request_runs += found.request_runs
        self.runs_rekeyed += found.runs_rekeyed
        self.digests_recomputed += found.digests_recomputed
        self.unmapped_references += found.unmapped_references
        self.references.update(found.references)
        self.legacy_shapes.update(found.legacy_shapes)
        self.token_refused.update(found.token_refused)
        self.problems.update(found.problems)

    def line(self) -> dict[str, JsonValue]:
        return {
            "event": "plan_rewrite_summary",
            "mode": self.mode.value,
            "rewrite_id": self.rewrite_id,
            "conversations": self.conversations,
            "idle": self.idle,
            "busy": len(self.remainder.get(Reason.BUSY, [])),
            "plans_read": self.plans_read,
            "revisions_moving": self.revisions_moving,
            "runs": self.runs,
            "request_runs": self.request_runs,
            "runs_rekeyed": self.runs_rekeyed,
            "digests_recomputed": self.digests_recomputed,
            "unmapped_references": self.unmapped_references,
            "rewritten": self.rewritten,
            "already_restored": self.already_restored,
            "nothing_to_restore": self.nothing_to_restore,
            **{reason.value: self.problems[reason] for reason in _REASON_ORDER},
            "references": dict(sorted(self.references.items())),
            "legacy_shapes": dict(sorted(self.legacy_shapes.items())),
            "token_refused": dict(sorted(self.token_refused.items())),
            "remainder": {reason: sorted(pks) for reason, pks in sorted(self.remainder.items())},
        }

    def status(self) -> int:
        if self.nothing_to_restore or any(reason != Reason.BUSY for reason in self.remainder):
            return 1
        return 3 if self.remainder else 0


def _report(out: TextIO, line: Mapping[str, JsonValue]) -> None:
    print(json.dumps(line), file=out, flush=True)


def _bare_line(pk: int, outcome: str, reason: Reason | None) -> dict[str, JsonValue]:
    return {
        "event": "plan_rewrite_conversation",
        "conversation": pk,
        "outcome": outcome,
        "reason": reason.value if reason is not None else None,
    }


def _conversation_line(pk: int, outcome: str, found: Analysis) -> dict[str, JsonValue]:
    return {
        **_bare_line(pk, outcome, found.reason),
        "problems": dict(sorted(found.problems.items())),
        "revisions_moving": len(found.revisions),
        "runs_rekeyed": found.runs_rekeyed,
        "references": dict(sorted(found.references.items())),
        "token_refused": dict(sorted(found.token_refused.items())),
    }


# --- the run ---------------------------------------------------------------------


class _BusyError(Exception):
    pass


@dataclass(frozen=True)
class _Pass:
    """What every conversation of one run shares."""

    mode: Mode
    rewrite_id: str | None
    time_sql: str
    out: TextIO
    summary: Summary


async def run(
    engine: AsyncEngine,
    *,
    mode: Mode,
    conversations: Sequence[int] = (),
    restore_id: str | None = None,
    targets: Targets | None = None,
    time_sql: str = DATABASE_NOW,
    out: TextIO = sys.stdout,
) -> int:
    """Run `mode` over `conversations` (every conversation when empty) on `engine`,
    print its report to `out`, and return the exit status.

    `restore_id` names the apply `Mode.RESTORE` undoes. `targets` is the form a
    rewrite moves stored plans to, `CURRENT_TARGETS` by default. A restore takes
    none: it runs under the registered inverse of the targets the apply recorded.
    `time_sql` is the SQL expression a lease's
    expiry is compared with, the store's clock
    (`harness.studio_store.DATABASE_NOW`).
    """
    if mode is Mode.RESTORE and not restore_id:
        print("plan_rewrite: --restore needs the REWRITE_ID of an apply", file=sys.stderr)
        return 2
    if mode is Mode.DROP_BACKUP and conversations:
        print("plan_rewrite: --drop-backup drops every conversation's rows", file=sys.stderr)
        return 2
    if mode is Mode.RESTORE and targets is not None:
        raise ValueError("a restore runs under the inverse the apply recorded")
    rewrite_id = restore_id if mode is Mode.RESTORE else uuid.uuid4().hex
    chosen = targets or CURRENT_TARGETS
    summary = Summary(mode=mode, rewrite_id=None if mode is Mode.COUNT else rewrite_id)
    shared = _Pass(mode, rewrite_id, time_sql, out, summary)
    _report(
        out, {"event": "plan_rewrite_start", "mode": mode.value, "rewrite_id": summary.rewrite_id}
    )
    async with engine.connect() as sa_conn:
        raw = await sa_conn.get_raw_connection()
        conn = raw.driver_connection
        assert conn is not None
        if not await conn.fetchval("SELECT pg_try_advisory_lock($1)", _RUN_LOCK_KEY):
            print("plan_rewrite: another run holds the lock", file=sys.stderr)
            return 1
        try:
            if mode is Mode.DROP_BACKUP:
                await conn.execute(f"DROP TABLE IF EXISTS {BACKUP_TABLE}, {MAP_TABLE}")
            elif mode is Mode.RESTORE:
                await _restore_all(conn, shared, conversations)
            else:
                pks = list(conversations) or [
                    record["id"]
                    for record in await conn.fetch("SELECT id FROM conversations ORDER BY id")
                ]
                for pk in pks:
                    await _one(conn, shared, pk, targets=chosen, expected=None)
        except asyncpg.PostgresError as exc:
            print(
                f"plan_rewrite: refused, SQLSTATE {getattr(exc, 'sqlstate', None)}: {exc}",
                file=sys.stderr,
            )
            _report(out, summary.line())
            return 1
        finally:
            await conn.execute("SELECT pg_advisory_unlock($1)", _RUN_LOCK_KEY)
    _report(out, summary.line())
    return summary.status()


async def _locked(conn: Any, pk: int, *, lock: bool, time_sql: str) -> asyncpg.Record | None:
    """Conversation `pk`'s row, locked `NOWAIT` when `lock`; raises `_BusyError`
    when its lease is live or the lock is refused."""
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
    conn: Any, shared: _Pass, pk: int, *, targets: Targets, expected: Mapping[str, str] | None
) -> None:
    """Rewrite conversation `pk` to `targets` in one transaction, committed only
    under `Mode.APPLY` and `Mode.RESTORE`. `expected` is a restore's inverted map."""
    summary, mode = shared.summary, shared.mode
    summary.conversations += 1
    transaction = (
        conn.transaction(isolation="repeatable_read", readonly=True)
        if mode is Mode.COUNT
        else conn.transaction()
    )
    await transaction.start()
    line: dict[str, JsonValue] | None = None
    committing = False
    try:
        await bound_and_lock(conn)
        row = await _locked(conn, pk, lock=mode is not Mode.COUNT, time_sql=shared.time_sql)
        if row is None:
            summary.remainder[Reason.GONE].append(pk)
            line = _bare_line(pk, "skipped", Reason.GONE)
            return
        summary.idle += 1
        rows = await _read_rows(conn, pk)
        found = analyse(
            rows,
            principal=row["principal"],
            conversation_id=row["conversation_id"],
            targets=targets,
            expected=expected,
        )
        summary.add(found)
        if found.reason is not None:
            summary.remainder[found.reason].append(pk)
            line = _conversation_line(pk, "skipped", found)
            return
        if not found.changes:
            return
        if mode is not Mode.COUNT:
            await _ensure_tables(conn)
            assert shared.rewrite_id is not None
            await _write(
                conn,
                pk=pk,
                lease_lapsed=row["lease_segment_id"] is not None,
                rows=rows,
                found=found,
                rewrite_id=shared.rewrite_id,
                targets=targets.name,
                restoring=mode is Mode.RESTORE,
            )
        committing = mode in (Mode.APPLY, Mode.RESTORE)
        outcome = "restored" if mode is Mode.RESTORE else "rewritten"
        line = _conversation_line(pk, outcome if committing else "would_rewrite", found)
    except (_BusyError, asyncpg.LockNotAvailableError):
        summary.remainder[Reason.BUSY].append(pk)
        line = _bare_line(pk, "skipped", Reason.BUSY)
    finally:
        if committing:
            await transaction.commit()
            summary.rewritten += 1
        else:
            await transaction.rollback()
        if line is not None:
            _report(shared.out, line)


async def _restore_all(conn: Any, shared: _Pass, conversations: Sequence[int]) -> None:
    """Undo apply `shared.rewrite_id` in each conversation it rewrote, or in those of
    them `conversations` names."""
    summary = shared.summary
    if not await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", MAP_TABLE):
        print(f"plan_rewrite: no {MAP_TABLE}; no apply is recorded here", file=sys.stderr)
        summary.nothing_to_restore = True
        return
    entries = await conn.fetch(
        f"SELECT conversation, old_revision, new_revision, targets, restored_at FROM {MAP_TABLE} "
        "WHERE rewrite_id = $1 ORDER BY conversation",
        shared.rewrite_id,
    )
    if not entries:
        print(f"plan_rewrite: no apply {shared.rewrite_id!r} is recorded", file=sys.stderr)
        summary.nothing_to_restore = True
        return
    maps: dict[int, dict[str, str]] = defaultdict(dict)
    restored: dict[int, bool] = {}
    recorded: dict[int, str] = {}
    for entry in entries:
        maps[entry["conversation"]][entry["new_revision"]] = entry["old_revision"]
        restored[entry["conversation"]] = entry["restored_at"] is not None
        recorded[entry["conversation"]] = entry["targets"]
    for pk in conversations:
        if pk not in maps:
            summary.remainder[Reason.NOT_IN_REWRITE].append(pk)
            _report(shared.out, _bare_line(pk, "skipped", Reason.NOT_IN_REWRITE))
    for pk, inverse in sorted(maps.items()):
        if conversations and pk not in conversations:
            continue
        if restored[pk]:
            summary.already_restored += 1
            continue
        targets = _inverse_of(recorded[pk])
        if targets is None:
            print(
                f"plan_rewrite: no inverse is registered for targets {recorded[pk]!r}",
                file=sys.stderr,
            )
            summary.conversations += 1
            summary.remainder[Reason.NO_INVERSE].append(pk)
            _report(shared.out, _bare_line(pk, "skipped", Reason.NO_INVERSE))
            continue
        await _one(conn, shared, pk, targets=targets, expected=inverse)


def _inverse_of(name: str) -> Targets | None:
    """The registered targets that undo those registered as `name`, if any."""
    applied = REGISTERED.get(name)
    if applied is None or applied.inverse is None:
        return None
    return REGISTERED.get(applied.inverse)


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
    modes.add_argument("--restore", metavar="REWRITE_ID", help="undo one apply's rewrite")
    modes.add_argument(
        "--drop-backup",
        action="store_true",
        help=f"drop {BACKUP_TABLE} and {MAP_TABLE}, which a restore reads",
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
    if arguments.restore is not None:
        return Mode.RESTORE
    if arguments.drop_backup:
        return Mode.DROP_BACKUP
    return Mode.DRY_RUN


def main(argv: Sequence[str] | None = None) -> int:
    """Run the chosen mode and print its report. Returns the exit status."""
    arguments = _arguments(argv)
    mode = _mode(arguments)
    if mode is Mode.RESTORE and not arguments.restore:
        print("plan_rewrite: --restore needs the REWRITE_ID of an apply", file=sys.stderr)
        return 2
    if mode is Mode.DROP_BACKUP and arguments.conversation:
        print("plan_rewrite: --drop-backup drops every conversation's rows", file=sys.stderr)
        return 2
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
                mode=mode,
                conversations=arguments.conversation,
                restore_id=arguments.restore,
            )
        finally:
            await database.aclose()

    return asyncio.run(go())


if __name__ == "__main__":
    sys.exit(main())
