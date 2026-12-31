"""Rewrites the plan revisions a conversation stores when the stored plans' form changes.

`python -m harness.db.plan_rewrite [--count | --apply | --drop-backup] [--conversation PK ...]`
walks the harness's conversations one transaction each. `--release-backup PK [--apply]`
deletes one conversation's before-images instead.

A plan's revision is the hash of the plan as stored (`harness.plan.model.plan.plan_revision`).
When a release changes the stored form of a plan, a run submission or a run record
(`Targets`), the plan's revision moves, and with it every value that names or
hashes it: the revision tokens in every json and jsonb column of the
conversation's rows, their 12-character prefixes in model-facing text
(`harness.cards.records.plan.PlanRecord`), each run's `submission_digest` and
`idempotency_key`, its `run_keys` row, the `run_plans` row and the
`turn_specs.digest` of a changed block, and the hash a turn's inputs keep of
the carried conversation they open on (`harness.turn.slots.asks.CarriedRef`). A
request run the removed direct-recipe
route admitted is keyed by its workflow's digest
(`harness.db.legacy_request_runs.legacy_graph_digest`) instead, which moves the same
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
   target (`model_drift` otherwise). A plan card the `approve` node pauses on
   (`harness.plan.card.plan_card`) is read as the plan it offers, and its
   `revision` must be that plan's (`verify_failed` otherwise); the rewrite
   reshapes the plan and keeps the card's other keys, and the revision moves
   with the plan's tokens. A map that sends two revisions to one, one
   to two, or one onto a value the conversation already holds is a `collision`.
4. Verify before writing: each `run_plans` row is stored under its plan's
   revision (or its workflow's digest), each approved plan under its approval,
   each run's digest and key recompute from its stored rows, and each
   `turn_specs.digest` from its block. A run the removed ADK importer stored
   with no submission has its key verified alone and keeps its digest.
5. Substitute the tokens inside the decoded string values, writing back only the
   token's own characters, so every other byte stays; a token that is itself
   written with escapes is refused (`token_mismatch`). Rewrite shapes where the
   column's text round-trips, recompute the derived values, record the
   conversation and the targets' name in `plan_rewrite_conversations`, its map in
   `plan_rewrite_maps` and whole-row before-images in `plan_rewrite_backup` (for
   inspection only), bump the conversation's `version` and that of each cursor
   whose row or child rows changed, and clear a lapsed lease, so a stalled
   holder's renewal and fenced writes fail. The before-images cover every row
   the write changes, the conversation's row and each bumped cursor's included.
6. When the rewrite changes the conversation, check the rows it will write,
   before writing them (`_check_after`). Read as they stand, they must pass
   steps 3 and 4 with no revision moving. The stored revisions must be exactly
   the map's image of those stored before, and no decoded string may name a
   moved revision or its prefix. Any disagreement, such as a plan whose hashed
   text named another plan's prefix, is a `revision_mismatch`.

A conversation that fails a check stays byte-equal and is reported in the
remainder by reason. Transcripts (`agent_records.body`) take token substitution
only.

Modes: `--count` reads every conversation in a read-only transaction and locks
no row; like every mode it takes this tool's session advisory lock and, per
conversation, the migrations' advisory lock (`bound_and_lock`), so it waits out
a migration. The default dry run does every write, checks the deferred constraints,
and rolls back. `--apply` commits. `--drop-backup` drops the tool's tables. It
refuses while any conversation is unconverted to `/v2` datasets, because loading
one converts it and records the conversion in those tables.

This tool's own rewrite has no restore: its before-images are for inspection,
`plan_rewrite_conversations` and `plan_rewrite_maps` record what each apply wrote,
and a faulty apply is fixed forward. The `/v2` conversion's before-images, which
`harness.db.price_key_rewrite` and a load write, are restored by
`harness.db.conversion_restore`, the way back from `/v2`. So `--drop-backup` keeps
every row of a conversation (`_HELD`) whose latest conversion is younger than
`ROLLBACK_WINDOW_DAYS` (`rollback_window`), by the time its before-image was taken
(`plan_rewrite_backup.taken_at`), or whose conversion refused a dataset
(`conversion_refusals`, recorded under `CONVERSION_WITH_REFUSALS_TARGETS`, or a turn
record holding a history stub), at any age, since its before-image is the one place
the refused dataset's blocks survive. It refuses with exit 1, changing nothing,
when `plan_rewrite_backup` holds rows and either other record table is missing. It
reads and writes under a SHARE ROW
EXCLUSIVE lock on the three tables, so no conversion writes them meanwhile, and
gives up as `busy` (exit 3, nothing changed) when the lock is not granted within
`DROP_LOCK_TIMEOUT_S` or the database ends it as a deadlock. With none kept it drops the tables. With any kept it deletes
the `plan_rewrite_backup` and `plan_rewrite_maps` rows of every other conversation,
keeps `plan_rewrite_conversations` whole, so a restore names a conversation whose
before-images it deleted `no_backup`, prints one line per kept conversation with
its reason and the time it can be dropped (`droppable_at`, null for
`conversion_refusals`), lists the kept ones in the summary's `remainder`, and exits
1. No flag overrides the hold.

`--release-backup PK` deletes the `plan_rewrite_backup` and `plan_rewrite_maps` rows of
conversation `PK`, for a `conversion_refusals` hold whose refused datasets an operator
has exported or given up. It runs in one transaction under the same locks, rolled back
unless `--apply` is given, and prints the rows it deleted by table. It refuses with
exit 1, changing nothing, when no before-image of a conversion is held for `PK`, or
when its latest conversion's is not yet older than `ROLLBACK_WINDOW_DAYS`. Before-images
other rewrites took do not count towards the age, and are deleted with the rest. It
keeps the `plan_rewrite_conversations` row, so a restore names it `no_backup`.

Output: a start line naming the mode and the `rewrite_id`, one JSON line per
conversation with a change or a problem, naming its row id (`conversation`),
then one summary line. `--count` prints no conversation's line, and its summary's
`remainder` counts the conversations left by reason. No mode prints a public id
(`conversations.conversation_id`), which opens a guest's conversation. `--count
--ids-to PATH` writes the conversations' lines, each with its `conversation_id`, to
a new local file or a new `gs://` object, with one line for every conversation
`--conversation` names; it exits 1 when that cannot be written. An error on stderr
is named by its class and SQLSTATE, since its message can quote a stored value.
A conversation's line lists up to 20 problems in `details`, each with its reason, its row, and,
for `unreadable` and `model_drift`, the code and path or the
hash and its prefixes. A path names only declared fields, with `[key]` for any
other part, so none holds a user's text. An `extra_forbidden` error adds the
forbidden key's name when it is a short lowercase identifier (`offending_key`,
else `<undeclared>`), and a `value_error` the exception's class
(`error_class`). A plan drift adds the `Plan` fields whose hashed form differs
(`fields`). A problem in a plan found inside another value adds the containers
it was found through (`found_at`, such as `object>text>plan`, or
`card>plan` for a plan card's plan).

Exit status: 0 when nothing is left over. 1 when the database refused or when a
conversation lands in the remainder for a reason other than `busy`. Among those
reasons, `error` is an exception a target or the analysis raised, or a database
error, after which the sweep goes on. A lost connection also records `error`,
or `commit_unknown` when the commit failed and may have landed, and it ends the
sweep, listing the conversations never reached as `not_reached`. A
`commit_unknown` line says how to settle it: a `plan_rewrite_conversations` row
for the run's `rewrite_id` and that conversation means the commit landed, since
the row is written in the same transaction. Then a dry run of that conversation
shows what is left. 3 when only `busy` conversations remain, so
the runbook runs it again. 2 on a usage error or with no or an invalid database
configuration.

The module connects as the harness does (`harness.settings.Settings`,
`harness.db.engine.build_database`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import types
import typing
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from typing import Any, Final, NamedTuple, TextIO

import asyncpg
import pydantic
import rfc8785
from common.canonical import canonical_digest
from common.service.failure import describe_failure, headline
from common.service.job import job
from dfo_analysis_engine.spec.hashed_fields import revision_content
from pydantic import JsonValue
from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db.conversation_lines import (
    IDS_TO_HELP,
    ConversationLines,
    report,
    with_ids,
)
from harness.db.engine import DATABASE_NOW, run_job
from harness.db.errors import driver_connection
from harness.db.jsonb import to_json_param
from harness.db.legacy_request_runs import legacy_graph_digest
from harness.db.legacy_steps import (
    UnreadablePlanError,
    legacy_digest,
    legacy_key,
    legacy_revision,
    legacy_revision_content,
)
from harness.db.migrate import MIGRATION_CALL_TIMEOUT_S, bound_and_lock
from harness.db.version_1 import scope_names
from harness.pipeline.execution.ledger import RunRecord, stored_run, submission_digest
from harness.pipeline.execution.records import Submission
from harness.pipeline.surface.context import ledger_conversation_id
from harness.plan.card import PLAN_CARD_KEYS, PLAN_CARD_REQUIRED_KEYS
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.terms.workflow import Workflow

type Json = dict[str, JsonValue]
type Rewrite = Callable[[Json], Json]

BACKUP_TABLE: Final = "plan_rewrite_backup"
MAP_TABLE: Final = "plan_rewrite_maps"
CONVERSATIONS_TABLE: Final = "plan_rewrite_conversations"
# A fixed 64-bit number that names this tool's session lock in `pg_locks`.
RUN_LOCK_KEY: Final = 0x706C616E5F7277  # "plan_rw"
# A revision is a SHA-256 hex digest, named in model-facing text by its first 12.
_log = logging.getLogger(__name__)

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
# The keys that mark a stored `harness.plan.model.plan.Plan`; a `PlanRecord` holds no
# `evidence_requirements`, a submission no `question`.
_PLAN_KEYS: Final = frozenset({"question", "evidence_requirements", "decisions"})
# The keys that mark a plan card (`harness.plan.card.plan_card`): a plan's, and
# those every card adds to it.
_CARD_KEYS: Final = _PLAN_KEYS | PLAN_CARD_REQUIRED_KEYS


def _same(value: Json) -> Json:
    return value


@dataclass(frozen=True, kw_only=True)
class Targets:
    """The form a rewrite moves a stored plan, run submission and run record to,
    each as a rewrite of a stored one.

    `name` is what an apply records for each conversation it writes
    (`plan_rewrite_conversations`)."""

    name: str
    plan: Rewrite = _same
    submission: Rewrite = _same
    record: Rewrite = _same


# The form this release moves stored plans to: the identity.
CURRENT_TARGETS: Final = Targets(name="identity")

# The rows a rewrite leaves are already in target form, so `_check_after`
# verifies them as they stand, whatever `CURRENT_TARGETS` is.
_AS_STORED: Final = Targets(name="as-stored")


class Reason(StrEnum):
    """Why a conversation is left as it is."""

    BUSY = "busy"
    GONE = "gone"
    UNREADABLE = "unreadable"
    RUN_PLANS_MISMATCH = "run_plans_mismatch"
    VERIFY_FAILED = "verify_failed"
    MODEL_DRIFT = "model_drift"
    COLLISION = "collision"
    TOKEN_MISMATCH = "token_mismatch"
    NOT_ROUND_TRIP = "not_round_trip"
    REVISION_MISMATCH = "revision_mismatch"
    ERROR = "error"
    COMMIT_UNKNOWN = "commit_unknown"
    NOT_REACHED = "not_reached"
    # The two reasons `--drop-backup` keeps a conversation's before-images (`_HELD`).
    ROLLBACK_WINDOW = "rollback_window"
    CONVERSION_REFUSALS = "conversion_refusals"


class Mode(StrEnum):
    COUNT = "count"
    DRY_RUN = "dry_run"
    APPLY = "apply"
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


def _card_plan(value: JsonValue) -> Json | None:
    """The plan a plan card `value` offers: the card less the keys a card adds
    (`PLAN_CARD_KEYS`). `None` when `value` holds no card's keys, so a dict
    holding a plan's keys beside any other is read whole as a plan, and
    refused."""
    if not isinstance(value, dict) or not value.keys() >= _CARD_KEYS:
        return None
    return {key: member for key, member in value.items() if key not in PLAN_CARD_KEYS}


class _Found(NamedTuple):
    """A stored plan, the route it was found through, and the card that offers
    it, `None` for a plan stored on its own."""

    route: str
    plan: Json
    card: Json | None


def plans(value: JsonValue, route: tuple[str, ...] = ()) -> Iterator[_Found]:
    """Every stored plan `value` holds, at any depth and inside JSON strings, each
    with its route: the kinds of container `_is_plan` matched it through
    (`object`, `list`, `text` for a JSON string, `card` for a plan card)
    ending in `plan`."""
    if (plan := _card_plan(value)) is not None:
        assert isinstance(value, dict)
        yield _Found(">".join((*route, "card", "plan")), plan, value)
    elif _is_plan(value):
        assert isinstance(value, dict)
        yield _Found(">".join((*route, "plan")), value, None)
    elif isinstance(value, dict):
        for member in value.values():
            yield from plans(member, (*route, "object"))
    elif isinstance(value, list):
        for member in value:
            yield from plans(member, (*route, "list"))
    elif isinstance(value, str) and (inner := _nested(value)) is not None:
        yield from plans(inner, (*route, "text"))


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


def _rewritten_plan(value: Json, rewrite: Rewrite) -> Json:
    """The plan `value` rewritten by `rewrite`; a plan card's plan rewritten,
    with the keys the card adds after it."""
    plan = _card_plan(value)
    if plan is None:
        return rewrite(value)
    card = {key: member for key, member in value.items() if key in PLAN_CARD_KEYS}
    return {**rewrite(plan), **card}


def _reshape(value: JsonValue, rewrite: Rewrite) -> JsonValue:
    """`value` with every plan it holds rewritten by `rewrite` (`_rewritten_plan`),
    a JSON string re-encoded only where one of the writers' encoders gives back
    its text."""
    if _is_plan(value):
        assert isinstance(value, dict)
        return _rewritten_plan(value, rewrite)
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
    return canonical_digest(revision_content(Workflow.model_validate(workflow)))


# --- the analysis of one conversation ------------------------------------------------


# Where a problem was read: table, row key, and column (`None` when the check
# reads more than one of the row's columns).
type _Where = tuple[str, tuple[Any, ...], str | None]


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
    runs_without_submission: int = 0
    carried_rehashed: int = 0
    unmapped_references: int = 0
    references: Counter[str] = field(default_factory=Counter)
    legacy_shapes: Counter[str] = field(default_factory=Counter)
    token_refused: Counter[str] = field(default_factory=Counter)
    runs_rekeyed: int = 0
    digests_recomputed: int = 0
    updates: dict[tuple[str, tuple[Any, ...]], dict[str, str]] = field(default_factory=dict)
    run_plans: list[tuple[str, str]] | None = None
    run_keys: list[tuple[str, str]] | None = None
    # One entry per refusal, in the order found: its reason, where it was read,
    # and, for `unreadable` and `model_drift`, what failed.
    details: list[dict[str, JsonValue]] = field(default_factory=list)

    @property
    def changes(self) -> bool:
        return bool(self.updates) or self.run_plans is not None or self.run_keys is not None

    def refuse(self, reason: Reason, at: _Where | None = None, **detail: JsonValue) -> None:
        """Count `reason`, and record it with the row it was read from (`at`:
        table, row key, and column, or `None` for a check over several rows)."""
        self.problems[reason] += 1
        entry: dict[str, JsonValue] = {"reason": reason.value}
        if at is not None:
            table, key, column = at
            entry["table"] = table
            entry["key"] = [part if isinstance(part, int | str) else str(part) for part in key]
            if column is not None:
                entry["column"] = column
        self.details.append({**entry, **detail})


# The models the analysis validates stored values with, by the title a
# validation error names.
_VALIDATED: Final[dict[str, type[pydantic.BaseModel]]] = {
    model.__name__: model for model in (Plan, Workflow, Submission, RunRecord)
}


def _unreadable(exc: Exception) -> dict[str, JsonValue]:
    """The code and path of a read error, holding no stored value. An
    `UnreadablePlanError` gives its own: its path is built from declared field
    names, `[key]` and list indexes. A validation error gives its first error's
    type and `_field_path`, plus, for an `extra_forbidden` error, the undeclared
    key's name when `_SAFE_KEY` allows it, and for a `value_error`, the class of the
    exception a validator raised. Pydantic does not say which validator raised it.
    Anything else, or an error of no readable shape, gives `validation.unknown` at
    `[?]`."""
    if isinstance(exc, UnreadablePlanError):
        return {"code": exc.code.value, "path": exc.path}
    try:
        assert isinstance(exc, pydantic.ValidationError)
        first = exc.errors()[0]
        detail: dict[str, JsonValue] = {
            "code": f"validation.{first['type']}",
            "path": _field_path(_VALIDATED.get(exc.title), first["loc"]),
        }
        if first["type"] == "extra_forbidden":
            detail["offending_key"] = _safe_key(first["loc"][-1])
        elif first["type"] == "value_error":
            detail["error_class"] = type(first["ctx"]["error"]).__name__
        return detail
    except Exception:  # The path is a diagnostic, so it must not fail the read.
        return {"code": "validation.unknown", "path": "[?]"}


# A key a model forbids is not a declared field, so its name can hold stored
# text (a country, a sentence). It is logged only when it looks like an
# identifier a writer could have emitted, which a name of user text cannot be
# relied on to; anything else is `<undeclared>`.
_SAFE_KEY: Final = re.compile(r"[a-z_][a-z0-9_]{0,63}")


def _safe_key(key: object) -> str:
    return key if isinstance(key, str) and _SAFE_KEY.fullmatch(key) else "<undeclared>"


def _field_path(model: type[pydantic.BaseModel] | None, loc: Sequence[int | str]) -> str:
    """`loc` with each part written only when it is a field `model` declares at
    that level, list indexes as `[i]`, and every other part as `[key]`.

    The walk follows each field's annotation through lists, dicts, optionals and
    unions of models. A union's tag selects its member and adds nothing to the
    path. Once the walk cannot tell the type, every later name is `[key]`."""
    path = ""
    at: Any = model
    for part in loc:
        at = _unwrapped(at)
        if isinstance(part, int):
            path += f"[{part}]"
            args = typing.get_args(at)
            at = args[0] if typing.get_origin(at) in (list, tuple, Sequence) and args else None
            continue
        if isinstance(at, type) and issubclass(at, pydantic.BaseModel):
            declared = next(
                (
                    name
                    for name, info in at.model_fields.items()
                    if part in (name, info.alias, info.validation_alias)
                ),
                None,
            )
            if declared is None:
                path, at = path + "[key]", None
            else:
                path = f"{path}.{part}" if path else part
                at = at.model_fields[declared].annotation
            continue
        if typing.get_origin(at) in (dict, Mapping):
            path, at = path + "[key]", typing.get_args(at)[1]
            continue
        member = _member(at, part)
        if member is None:
            path, at = path + "[key]", None
        else:
            at = member
    return path


def _unwrapped(annotation: Any) -> Any:
    """`annotation` without `Annotated` and without `None` in a union."""
    while True:
        origin = typing.get_origin(annotation)
        if origin is typing.Annotated:
            annotation = typing.get_args(annotation)[0]
        elif origin in (typing.Union, types.UnionType):
            members = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
            if len(members) != 1:
                return annotation
            annotation = members[0]
        else:
            return annotation


def _member(annotation: Any, tag: str) -> type[pydantic.BaseModel] | None:
    """The model in union `annotation` that `tag` selects: by class name, or by
    a literal value one of its fields declares."""
    if typing.get_origin(annotation) not in (typing.Union, types.UnionType):
        return None
    for arg in typing.get_args(annotation):
        model = _unwrapped(arg)
        if not (isinstance(model, type) and issubclass(model, pydantic.BaseModel)):
            continue
        if model.__name__ == tag:
            return model
        for info in model.model_fields.values():
            literal = _unwrapped(info.annotation)
            if typing.get_origin(literal) is typing.Literal and tag in typing.get_args(literal):
                return model
    return None


def _drift(
    name: str, stored: str, live: str, *, fields: list[str] | None = None
) -> dict[str, JsonValue]:
    """Which hash the frozen and live models disagree on, with each value's
    prefix and, when known, the declared fields whose canonical form differs."""
    detail: dict[str, JsonValue] = {
        "hash": name,
        "stored": stored[:_PREFIX],
        "live": live[:_PREFIX],
    }
    if fields is not None:
        detail["fields"] = list(fields)
    return detail


def _drifted_fields(target: Json, live: Plan) -> list[str]:
    """The top-level `Plan` fields whose canonical form differs between the hashed
    content of the stored `target` (`legacy_revision_content`) and the live plan's
    (`revision_content`). Only declared field names are returned. The stored form
    is the one the job already reads, so nothing old is stored to compute this."""
    stored = legacy_revision_content(target)
    now = revision_content(live, exclude={"status", "approved_revision", "approved_at"})
    assert isinstance(stored, dict)
    return sorted(
        name
        for name in Plan.model_fields
        if rfc8785.dumps(stored.get(name)) != rfc8785.dumps(now.get(name))
    )


# The order a conversation's first reason is chosen in.
_REASON_ORDER: Final = (
    Reason.UNREADABLE,
    Reason.RUN_PLANS_MISMATCH,
    Reason.VERIFY_FAILED,
    Reason.MODEL_DRIFT,
    Reason.COLLISION,
    Reason.TOKEN_MISMATCH,
    Reason.NOT_ROUND_TRIP,
    Reason.REVISION_MISMATCH,
    Reason.ERROR,
    Reason.COMMIT_UNKNOWN,
)
_READ_ERRORS: Final = (UnreadablePlanError, pydantic.ValidationError)

type _Values = Mapping[tuple[str, tuple[Any, ...], str], JsonValue]


def loaded(text: str | None) -> JsonValue:
    return None if text is None else json.loads(text)


def json_object(value: JsonValue) -> Json | None:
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
) -> Analysis:
    """What a rewrite of the conversation `rows` hold would write, and why it would
    leave the conversation as it is. Pure: it reads only `rows`.

    `principal` and `conversation_id` are the `conversations` row's columns, which
    a run's key hashes (`harness.pipeline.surface.context.ledger_conversation_id`).
    """
    found = Analysis()
    values = {
        (row.table, row.key, column): loaded(text)
        for row in rows
        for column, text in row.texts.items()
    }
    for (table, _, column), value in values.items():
        if shapes := _legacy_shapes(value):
            found.legacy_shapes[f"{table}.{column}"] += shapes

    seen = map_plans(found, rows, values, targets)
    _check_injective(found, seen)
    runs = _check_runs(found, rows, values, principal=principal, conversation_id=conversation_id)
    _check_specs(found, rows)
    if not found.problems:
        _rewrite(
            found, rows, values, runs, targets, principal=principal, conversation_id=conversation_id
        )
    if not found.problems and found.changes:
        _check_after(found, rows, seen, principal=principal, conversation_id=conversation_id)
    if found.problems:
        found.reason = next(reason for reason in _REASON_ORDER if found.problems[reason])
        found.updates, found.run_plans, found.run_keys = {}, None, None
        found.revisions, found.references = {}, Counter()
        found.runs_rekeyed = found.digests_recomputed = found.carried_rehashed = 0
    return found


def _move(found: Analysis, old: str, new: str, at: _Where) -> None:
    if found.revisions.setdefault(old, new) != new:
        found.refuse(Reason.COLLISION, at)


def map_plans(found: Analysis, rows: Sequence[Row], values: _Values, targets: Targets) -> set[str]:
    """Map each plan outside a transcript from its stored revision to its target's,
    and each request run's workflow digest likewise, and check each `run_plans`
    row is stored under one of the two. Returns every stored revision read."""
    seen: set[str] = set()
    # Each plan read, by its fingerprint, with its stored revision (`None` when
    # unreadable).
    read: dict[str, str | None] = {}
    for (table, key, column), value in values.items():
        if _BY_NAME[table].transcript:
            continue
        for route, plan, card in plans(value):
            fingerprint = json.dumps(plan, sort_keys=True)
            if fingerprint in read:
                _check_card(found, card, read[fingerprint], (table, key, column), route)
                continue
            read[fingerprint] = None
            found.plans_read += 1
            try:
                old = legacy_revision(plan)
                target = targets.plan(plan)
                new = legacy_revision(target)
                named = scope_names(target)
                read_back = legacy_revision(named)
                live_plan = Plan.model_validate_json(json.dumps(named))
                live = plan_revision(live_plan)
            except _READ_ERRORS as exc:
                found.refuse(
                    Reason.UNREADABLE,
                    (table, key, column),
                    found_at=route,
                    **_unreadable(exc),
                )
                continue
            seen.add(old)
            read[fingerprint] = old
            _check_card(found, card, old, (table, key, column), route)
            approved = plan.get("approved_revision")
            if approved is not None and approved != old:
                found.refuse(Reason.VERIFY_FAILED, (table, key, column), found_at=route)
            if read_back != live:
                found.refuse(
                    Reason.MODEL_DRIFT,
                    (table, key, column),
                    found_at=route,
                    **_drift(
                        "plan_revision",
                        read_back,
                        live,
                        fields=_drifted_fields(named, live_plan),
                    ),
                )
            elif new != old:
                _move(found, old, new, (table, key, column))
    for row in rows:
        if row.table != "run_plans":
            continue
        revision = row.key[1]
        seen.add(revision)
        plan = json_object(values[("run_plans", row.key, "plan")])
        try:
            if plan is not None and legacy_revision(plan) == revision:
                continue
            workflow = plan.get("workflow") if plan is not None else None
            if plan is None or workflow is None or legacy_graph_digest(workflow) != revision:
                found.refuse(Reason.RUN_PLANS_MISMATCH, ("run_plans", row.key, "plan"))
                continue
            moved = targets.plan(plan).get("workflow")
            new, live = legacy_graph_digest(moved), live_graph_digest(moved)
        except _READ_ERRORS as exc:
            found.refuse(Reason.UNREADABLE, ("run_plans", row.key, "plan"), **_unreadable(exc))
            continue
        if new != live:
            found.refuse(
                Reason.MODEL_DRIFT,
                ("run_plans", row.key, "plan"),
                **_drift("graph_digest", new, live),
            )
        elif new != revision:
            _move(found, revision, new, ("run_plans", row.key, "plan"))
    return seen


def _check_card(
    found: Analysis, card: Json | None, revision: str | None, at: _Where, route: str
) -> None:
    """Refuse a plan card whose `revision` is not that of the plan it offers,
    stored under `revision` (`None` when that plan is unreadable, already
    refused)."""
    if card is not None and revision is not None and card.get("revision") != revision:
        found.refuse(Reason.VERIFY_FAILED, at, found_at=route)


def _check_injective(found: Analysis, seen: set[str]) -> None:
    """Refuse a map that sends two revisions, or two prefixes, to one value, or a
    revision onto one that itself moves, or whose moving revisions share a prefix
    with each other or with a stored revision that stays."""
    news = list(found.revisions.values())
    prefixes = {new[:_PREFIX] for new in news}
    if len(set(news)) != len(news) or len(prefixes) != len(news):
        found.refuse(Reason.COLLISION)
    if set(news) & found.revisions.keys():
        found.refuse(Reason.COLLISION)
    old_prefixes = [old[:_PREFIX] for old in found.revisions]
    staying = {kept[:_PREFIX] for kept in seen - found.revisions.keys()}
    if len(set(old_prefixes)) != len(old_prefixes) or staying & (set(old_prefixes) | prefixes):
        found.refuse(Reason.COLLISION)


def _rewritten(found: Analysis, rows: Sequence[Row]) -> list[Row]:
    """`rows` as the rewrite leaves them: updated texts, and the `run_plans` and
    `run_keys` rows it replaces."""
    after: list[Row] = []
    for row in rows:
        if row.table == "run_plans" and found.run_plans is not None:
            continue
        if row.table == "run_keys" and found.run_keys is not None:
            continue
        changed = found.updates.get((row.table, row.key), {})
        after.append(
            Row(
                table=row.table,
                key=row.key,
                texts={column: changed.get(column, text) for column, text in row.texts.items()},
                whole=row.whole,
                plain={column: changed.get(column, value) for column, value in row.plain.items()},
            )
        )
    pk = rows[0].key[0] if rows else None
    for revision, plan in found.run_plans or ():
        after.append(Row("run_plans", (pk, revision), {"plan": plan}, ""))
    for key, run_id in found.run_keys or ():
        after.append(Row("run_keys", (pk, key), {}, "", {"run_id": run_id}))
    return after


def _check_after(
    found: Analysis,
    rows: Sequence[Row],
    seen: set[str],
    *,
    principal: str,
    conversation_id: str,
) -> None:
    """Refuse the rewrite (`revision_mismatch`) unless the rows it will write pass
    every check an unchanged conversation passes, read as they stand.

    The rows are `rows` with the rewrite's updates applied and its `run_plans`
    and `run_keys` rows in place, built before anything is written. Over them,
    each plan's frozen and live hashes agree and match its approval, each
    `run_plans` row sits under its plan's revision or workflow digest, each
    run's digest and key verify, and each spec digest verifies. The stored
    revisions must be exactly the map's image of those stored before. No decoded
    string may name a moved revision or its prefix. A token that names no stored
    revision passes. A substitution inside a plan's hashed text, or any
    other path that moves a revision without the map, fails here."""
    after = _rewritten(found, rows)
    values = {
        (row.table, row.key, column): loaded(text)
        for row in after
        for column, text in row.texts.items()
    }
    again = Analysis()
    try:
        stored = map_plans(again, after, values, _AS_STORED)
        _check_runs(again, after, values, principal=principal, conversation_id=conversation_id)
        _check_specs(again, after)
    except _READ_ERRORS as exc:
        found.refuse(
            Reason.REVISION_MISMATCH, found_after=[{"reason": "unreadable", **_unreadable(exc)}]
        )
        return
    if again.problems or again.revisions:
        # What the rewritten rows failed on, row by row.
        found.refuse(Reason.REVISION_MISMATCH, found_after=[*again.details[:_DETAILS_SHOWN]])
        return
    if stored != {found.revisions.get(revision, revision) for revision in seen}:
        found.refuse(Reason.REVISION_MISMATCH)
        return
    known = seen | stored
    # Read as the substitution reads: decoded strings, nested JSON walked.
    named = {
        token
        for value in values.values()
        for string in _strings(value)
        for token in _TOKEN.findall(string)
    }
    full = {token for token in named if len(token) > _PREFIX}
    prefixes = named - full
    stale = {revision[:_PREFIX] for revision in known - stored}
    if (full & known) - stored or (prefixes & stale) - {kept[:_PREFIX] for kept in stored}:
        found.refuse(Reason.REVISION_MISMATCH)


@dataclass(frozen=True)
class _Run:
    key: tuple[Any, ...]
    record: Json
    request: bool
    # False for a run the removed ADK importer stored with no submission, whose
    # digest covers a submission the conversation does not hold.
    submitted: bool = True


def _check_runs(
    found: Analysis,
    rows: Sequence[Row],
    values: _Values,
    *,
    principal: str,
    conversation_id: str,
) -> list[_Run]:
    """Verify each run's stored digest and key against its stored rows, the live
    model's digest against the frozen one, and a request run's workflow digest.
    A run stored with `runs.submission` NULL, as the removed ADK importer stored
    one, has its key verified alone."""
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
        if not isinstance(record, dict) or not isinstance(submission, dict | None):
            column = "record" if not isinstance(record, dict) else "submission"
            found.refuse(Reason.VERIFY_FAILED, ("runs", row.key, column))
            continue
        held = record.get("authorisation")
        authorisation = held if isinstance(held, dict) else {}
        request = authorisation.get("kind") == "request"
        if request:
            found.request_runs += 1
        elif authorisation.get("approved_revision") not in plan_revisions:
            found.unmapped_references += 1
        if submission is None:
            found.runs_without_submission += 1
            try:
                key = legacy_key(record, principal=principal, conversation_id=ledger_id)
                stored_run(record)
            except _READ_ERRORS as exc:
                found.refuse(Reason.UNREADABLE, ("runs", row.key, "record"), **_unreadable(exc))
                continue
            if key != record.get("idempotency_key") or key not in keys:
                found.refuse(Reason.VERIFY_FAILED, ("runs", row.key, "record"))
            else:
                runs.append(_Run(row.key, record, request, submitted=False))
            continue
        read = read_run(found, row.key, record, submission, request=request)
        if read is None:
            continue
        digest, (read_back, live), graph = read
        try:
            key = legacy_key(record, principal=principal, conversation_id=ledger_id)
        except _READ_ERRORS as exc:
            found.refuse(Reason.UNREADABLE, ("runs", row.key, "record"), **_unreadable(exc))
            continue
        keyed_by_its_workflow = not request or (
            graph == submission.get("revision") == authorisation.get("graph_digest")
        )
        if (
            digest != record.get("submission_digest")
            or key != record.get("idempotency_key")
            or key not in keys
        ):
            found.refuse(Reason.VERIFY_FAILED, ("runs", row.key, "record"))
        elif not keyed_by_its_workflow:
            found.refuse(Reason.VERIFY_FAILED, ("runs", row.key, "submission"))
        elif live != read_back:
            found.refuse(
                Reason.MODEL_DRIFT,
                ("runs", row.key, "submission"),
                **_drift("submission_digest", read_back, live),
            )
        else:
            runs.append(_Run(row.key, record, request))
    return runs


def read_run(
    found: Analysis,
    key: tuple[Any, ...],
    record: Json,
    submission: Json,
    *,
    request: bool,
) -> tuple[str, tuple[str, str], str | None] | None:
    """A run's frozen digest, the frozen and the live digest of its submission with its
    scope axes under their `/v2` names and, for a request run, its workflow digest, or
    `None`, counted as `unreadable` against the column that failed: the record, the
    submission, or both when the frozen digest reads them together."""
    try:
        source_policy = stored_run(record).authorisation.source_policy
    except _READ_ERRORS as exc:
        found.refuse(Reason.UNREADABLE, ("runs", key, "record"), **_unreadable(exc))
        return None
    try:
        named = scope_names(submission)
        held = Submission.model_validate(named)
        graph = legacy_graph_digest(submission.get("workflow")) if request else None
    except _READ_ERRORS as exc:
        found.refuse(Reason.UNREADABLE, ("runs", key, "submission"), **_unreadable(exc))
        return None
    try:
        digest, read_back = legacy_digest(record, submission), legacy_digest(record, named)
    except _READ_ERRORS as exc:
        found.refuse(Reason.UNREADABLE, ("runs", key, None), **_unreadable(exc))
        return None
    live = submission_digest(submission=held, source_policy=source_policy)
    return digest, (read_back, live), graph


def _check_specs(found: Analysis, rows: Sequence[Row]) -> None:
    """Verify each spec block's stored digest (`harness.turn.store._spec_digest`)."""
    for row in rows:
        if row.table != "turn_specs":
            continue
        block = row.texts["block"]
        if block is None or hashlib.sha256(block.encode()).hexdigest() != row.plain["digest"]:
            found.refuse(Reason.VERIFY_FAILED, ("turn_specs", row.key, "block"))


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
                found.refuse(Reason.NOT_ROUND_TRIP, where)
                continue
            except _READ_ERRORS as exc:
                found.refuse(Reason.UNREADABLE, where, **_unreadable(exc))
                continue
            texts[where] = shaped
            if not lookup:
                continue
            before = json.loads(shaped)
            if _counted(before, arriving):
                found.refuse(Reason.COLLISION, where)
                continue
            try:
                written, replaced = substitute(shaped, lookup)
            except EscapedTokenError:
                found.refuse(Reason.TOKEN_MISMATCH, where)
                found.token_refused[f"{row.table}.{column}"] += 1
                continue
            if replaced != _counted(before, lookup) or _counted(json.loads(written), lookup):
                found.refuse(Reason.TOKEN_MISMATCH, where)
                continue
            found.references[f"{row.table}.{column}"] += replaced
            texts[where] = written
    if found.problems:
        return
    _rehash_carried(found, rows, values, texts)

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


def _rehash_carried(
    found: Analysis,
    rows: Sequence[Row],
    values: _Values,
    texts: dict[tuple[str, tuple[Any, ...], str], str | None],
) -> None:
    """Move the hash each turn's inputs keep of the carried conversation
    (`TurnInput.carried_from`, `harness.turn.slots.asks.CarriedRef`) when the
    rewrite changed that conversation's text in `turn_state.carried_history`,
    so a turn that opens on it again reads it."""
    for row in rows:
        if row.table != "conversations":
            continue
        where = ("conversations", row.key, "turn_state")
        carried = json_object(values[where])
        carried = json_object(carried.get("carried_history")) if carried is not None else None
        rewritten = texts[where]
        if carried is None or not isinstance(carried.get("history"), str) or rewritten is None:
            return
        after = json_object(json.loads(rewritten).get("carried_history"))
        assert after is not None
        old, new = (
            hashlib.sha256(str(held["history"]).encode()).hexdigest() for held in (carried, after)
        )
        if old == new:
            return
        named = {"turn": carried.get("turn"), "sha256": old}
        for cursor in rows:
            inputs = ("turn_cursors", cursor.key, "inputs")
            if cursor.table != "turn_cursors" or texts[inputs] is None:
                continue
            held = json_object(json.loads(str(texts[inputs])))
            if held is not None and held.get("carried_from") == named:
                texts[inputs], _ = substitute(str(texts[inputs]), {old: new})
                found.carried_rehashed += 1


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
    and return each moved key's new key. A run with no submission keeps its
    digest."""
    ledger_id = ledger_conversation_id(principal, conversation_id)
    moves: dict[str, str] = {}
    for run in runs:
        record_text = texts[("runs", run.key, "record")]
        assert record_text is not None
        record = json.loads(record_text)
        if run.submitted and not _redigested(found, run, record, texts):
            continue
        old_key = str(run.record["idempotency_key"])
        try:
            key = legacy_key(record, principal=principal, conversation_id=ledger_id)
        except UnreadablePlanError as exc:
            found.refuse(Reason.UNREADABLE, ("runs", run.key, "record"), **_unreadable(exc))
            continue
        if key != old_key:
            if moves.setdefault(old_key, key) != key:
                found.refuse(Reason.COLLISION, ("runs", run.key, "record"))
                continue
            found.runs_rekeyed += 1
            record["idempotency_key"] = key
        if record != json.loads(record_text):
            texts[("runs", run.key, "record")] = to_json_param(record)
    if len(set(moves.values())) != len(moves):
        found.refuse(Reason.COLLISION)
    return moves


def _redigested(
    found: Analysis,
    run: _Run,
    record: dict[str, Any],
    texts: Mapping[tuple[str, tuple[Any, ...], str], str | None],
) -> bool:
    """Set `record`'s digest to its rewritten submission's, after checking the
    live model and a request run's workflow digest agree; `False`, counted,
    when they do not."""
    submission_text = texts[("runs", run.key, "submission")]
    assert submission_text is not None
    submission = json.loads(submission_text)
    read = read_run(found, run.key, record, submission, request=run.request)
    if read is None:
        return False
    digest, (read_back, live), graph = read
    if live != read_back:
        found.refuse(
            Reason.MODEL_DRIFT,
            ("runs", run.key, "submission"),
            **_drift("submission_digest", read_back, live),
        )
        return False
    if run.request and not (
        graph == submission["revision"] == record["authorisation"]["graph_digest"]
    ):
        found.refuse(Reason.VERIFY_FAILED, ("runs", run.key, "submission"))
        return False
    if digest != record["submission_digest"]:
        found.digests_recomputed += 1
        record["submission_digest"] = digest
    return True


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


async def read_rows(conn: Any, pk: int) -> list[Row]:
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


async def ensure_tables(conn: Any) -> None:
    """Create the tables `record` writes where `--drop-backup` dropped them, with
    the record's `written_xid`, which a table an earlier release created lacks. The
    schema migrations create them (`0007_rewrite_record_tables.sql`,
    `0008_conversation_last_write_xid.sql`); the jobs call this under the
    migrations' advisory lock, the request path never."""
    await conn.execute(
        f"CREATE TABLE IF NOT EXISTS {BACKUP_TABLE} ("
        "rewrite_id text NOT NULL, conversation bigint NOT NULL, table_name text NOT NULL, "
        "row json NOT NULL, taken_at timestamptz NOT NULL DEFAULT now()); "
        f"CREATE TABLE IF NOT EXISTS {CONVERSATIONS_TABLE} ("
        "rewrite_id text NOT NULL, conversation bigint NOT NULL, targets text NOT NULL, "
        "PRIMARY KEY (rewrite_id, conversation)); "
        # Altered only where the column is missing, so a held table takes no lock.
        "DO $$ BEGIN IF NOT EXISTS (SELECT FROM pg_attribute "
        f"WHERE attrelid = '{CONVERSATIONS_TABLE}'::regclass AND attname = 'written_xid' "
        f"AND NOT attisdropped) THEN ALTER TABLE {CONVERSATIONS_TABLE} "
        "ADD COLUMN written_xid xid8; "
        f"ALTER TABLE {CONVERSATIONS_TABLE} "
        "ALTER COLUMN written_xid SET DEFAULT pg_current_xact_id(); END IF; END $$; "
        f"CREATE TABLE IF NOT EXISTS {MAP_TABLE} ("
        "rewrite_id text NOT NULL, conversation bigint NOT NULL, old_revision text NOT NULL, "
        "new_revision text NOT NULL, PRIMARY KEY (rewrite_id, conversation, old_revision))",
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )


async def record(
    conn: Any,
    *,
    pk: int,
    revisions: Mapping[str, str],
    rewrite_id: str,
    targets: str,
) -> None:
    """Record that run `rewrite_id` wrote conversation `pk` under the targets
    named `targets`, moving `revisions` (none when only shapes moved). The record's
    `written_xid` is this transaction's id, named in the INSERT so that a table with
    no such column, as an image older than 0008 recreates it, fails the write where
    a default would leave it NULL. `harness.db.conversion_restore` compares it with
    `conversations.last_write_xid`. The tables are the migrations' (`ensure_tables`)."""
    await conn.execute(
        f"INSERT INTO {CONVERSATIONS_TABLE} (rewrite_id, conversation, targets, written_xid) "
        "VALUES ($1, $2, $3, pg_current_xact_id())",
        rewrite_id,
        pk,
        targets,
    )
    await conn.executemany(
        f"INSERT INTO {MAP_TABLE} (rewrite_id, conversation, old_revision, new_revision) "
        "VALUES ($1, $2, $3, $4)",
        [(rewrite_id, pk, old, new) for old, new in sorted(revisions.items())],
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
) -> None:
    """Write `found`'s rewrite of conversation `pk` under the targets named
    `targets`: its record (`record`) and its before-images, then its rows."""
    await ensure_tables(conn)
    await record(conn, pk=pk, revisions=found.revisions, rewrite_id=rewrite_id, targets=targets)
    # A cursor whose own row or any of its child rows changed: the first key part
    # of `turn_cursors` is its id, and of a turn-scoped table the cursor's.
    cursors = sorted(
        {
            key[0]
            for name, key in found.updates
            if name == "turn_cursors" or _BY_NAME[name].scope == "turn"
        }
    )
    # Every row the write changes, the conversation's own and each bumped
    # cursor's included.
    images = [
        row
        for row in rows
        if (row.table, row.key) in found.updates
        or row.table == "conversations"
        or (row.table == "turn_cursors" and row.key[0] in cursors)
        or (row.table == "run_plans" and found.run_plans is not None)
        or (row.table == "run_keys" and found.run_keys is not None)
    ]
    await conn.executemany(
        f"INSERT INTO {BACKUP_TABLE} (rewrite_id, conversation, table_name, row) "
        "VALUES ($1, $2, $3, $4::text::json)",
        [(rewrite_id, pk, row.table, row.whole) for row in images],
        timeout=MIGRATION_CALL_TIMEOUT_S,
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
    runs_without_submission: int = 0
    carried_rehashed: int = 0
    runs_rekeyed: int = 0
    digests_recomputed: int = 0
    unmapped_references: int = 0
    rewritten: int = 0
    references: Counter[str] = field(default_factory=Counter)
    legacy_shapes: Counter[str] = field(default_factory=Counter)
    token_refused: Counter[str] = field(default_factory=Counter)
    problems: Counter[str] = field(default_factory=Counter)
    remainder: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))

    def add(self, found: Analysis) -> None:
        """Count what `found` read, and what it writes unless it was refused, in
        which case only its reason counts, once."""
        self.plans_read += found.plans_read
        self.runs += found.runs
        self.request_runs += found.request_runs
        self.runs_without_submission += found.runs_without_submission
        self.unmapped_references += found.unmapped_references
        self.legacy_shapes.update(found.legacy_shapes)
        self.token_refused.update(found.token_refused)
        if found.reason is not None:
            self.problems[found.reason] += 1
            return
        self.revisions_moving += len(found.revisions)
        self.carried_rehashed += found.carried_rehashed
        self.runs_rekeyed += found.runs_rekeyed
        self.digests_recomputed += found.digests_recomputed
        self.references.update(found.references)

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
            "runs_without_submission": self.runs_without_submission,
            "carried_rehashed": self.carried_rehashed,
            "runs_rekeyed": self.runs_rekeyed,
            "digests_recomputed": self.digests_recomputed,
            "unmapped_references": self.unmapped_references,
            "rewritten": self.rewritten,
            **{reason.value: self.problems[reason] for reason in _REASON_ORDER},
            "references": dict(sorted(self.references.items())),
            "legacy_shapes": dict(sorted(self.legacy_shapes.items())),
            "token_refused": dict(sorted(self.token_refused.items())),
            # A count names no conversation.
            "remainder": {
                reason: len(pks) if self.mode is Mode.COUNT else [*sorted(pks)]
                for reason, pks in sorted(self.remainder.items())
            },
        }

    def status(self) -> int:
        if any(reason != Reason.BUSY for reason in self.remainder):
            return 1
        return 3 if self.remainder else 0


_CONVERSATION_EVENT: Final = "plan_rewrite_conversation"


def _bare_line(pk: int, outcome: str, reason: Reason | None) -> dict[str, JsonValue]:
    """A conversation's line: its row id and its outcome."""
    return {
        "event": _CONVERSATION_EVENT,
        "conversation": pk,
        "outcome": outcome,
        "reason": reason.value if reason is not None else None,
    }


# How many of a conversation's problems its line lists.
_DETAILS_SHOWN: Final = 20


def _conversation_line(pk: int, outcome: str, found: Analysis) -> dict[str, JsonValue]:
    line: dict[str, JsonValue] = {
        **_bare_line(pk, outcome, found.reason),
        "problems": dict(sorted(found.problems.items())),
        "token_refused": dict(sorted(found.token_refused.items())),
    }
    if found.details:
        line["details"] = [*found.details[:_DETAILS_SHOWN]]
        line["details_omitted"] = max(len(found.details) - _DETAILS_SHOWN, 0)
    if found.reason is None:
        line["revisions_moving"] = len(found.revisions)
        line["runs_rekeyed"] = found.runs_rekeyed
        line["references"] = dict(sorted(found.references.items()))
    return line


# --- the run ---------------------------------------------------------------------


# The order every writer takes the record tables in (`record`, then the
# before-images), so a lock on them and a conversion in flight cannot wait on each other.
_RECORD_TABLES: Final = (CONVERSATIONS_TABLE, MAP_TABLE, BACKUP_TABLE)


class _BusyError(Exception):
    pass


@dataclass(frozen=True)
class _Pass:
    """What every conversation of one run shares."""

    mode: Mode
    rewrite_id: str | None
    time_sql: str
    lines: ConversationLines
    summary: Summary


async def run(
    engine: AsyncEngine,
    *,
    mode: Mode,
    conversations: Sequence[int] = (),
    release: int | None = None,
    targets: Targets = CURRENT_TARGETS,
    time_sql: str = DATABASE_NOW,
    out: TextIO = sys.stdout,
    ids: TextIO | None = None,
) -> int:
    """Run `mode` over `conversations` (every conversation when empty) on `engine`,
    print its report to `out`, and return the exit status. With `release`, delete that
    conversation's before-images instead, committed under `Mode.APPLY` alone.

    `targets` is the form a rewrite moves stored plans to. `time_sql` is the SQL
    expression a lease's expiry is compared with, the store's clock
    (`harness.db.engine.DATABASE_NOW`). The summary line prints however the
    run ends. `ids` gets the lines `Mode.COUNT` leaves out of `out`, with public ids.
    """
    if mode is Mode.DROP_BACKUP and conversations:
        print("plan_rewrite: --drop-backup drops every conversation's rows", file=sys.stderr)
        return 2
    rewrite_id = uuid.uuid4().hex
    summary = Summary(mode=mode, rewrite_id=None if mode is Mode.COUNT else rewrite_id)
    lines = ConversationLines(out, counting=mode is Mode.COUNT, ids=ids)
    shared = _Pass(mode, rewrite_id, time_sql, lines, summary)
    report(
        out, {"event": "plan_rewrite_start", "mode": mode.value, "rewrite_id": summary.rewrite_id}
    )
    status: int | None = None
    try:
        async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
            usable = True
            if not await conn.fetchval("SELECT pg_try_advisory_lock($1)", RUN_LOCK_KEY):
                print("plan_rewrite: another run holds the lock", file=sys.stderr)
                return 1
            try:
                if release is not None:
                    status = await _release_backup(conn, shared, release)
                elif mode is Mode.DROP_BACKUP:
                    status = await _drop_backup(conn, shared)
                else:
                    named = list(dict.fromkeys(conversations))
                    records = await conn.fetch(
                        "SELECT id, conversation_id FROM conversations "
                        "WHERE cardinality($1::bigint[]) = 0 OR id = ANY($1::bigint[]) ORDER BY id",
                        named,
                    )
                    if ids is not None:
                        lines.public_ids.update(
                            (record["id"], record["conversation_id"]) for record in records
                        )
                    pks = named or [record["id"] for record in records]
                    usable = await _sweep(conn, shared, pks, targets=targets)
                    lines.write_unchanged(_CONVERSATION_EVENT, named)
            finally:
                if usable:
                    try:
                        await conn.execute("SELECT pg_advisory_unlock($1)", RUN_LOCK_KEY)
                    except Exception as exc:
                        # Every conversation is settled by now, so the sweep's
                        # status stands. On a dead connection asyncpg raises
                        # `InternalClientError` as readily as `InterfaceError`.
                        _log.warning("plan_rewrite: the unlock failed: %s", headline(exc))
                        usable = False
                if not usable:
                    # Closing the connection releases the session lock and
                    # keeps the pool from handing it on.
                    await sa_conn.invalidate()
    except DATABASE_ERRORS as exc:
        print(f"plan_rewrite: refused: {describe_failure(exc)}", file=sys.stderr)
        status = 1
    finally:
        report(out, summary.line())
    return summary.status() if status is None else status


DATABASE_ERRORS: Final = (asyncpg.PostgresError, asyncpg.InterfaceError, OSError)

# The turn state key a conversation converted to `/v2` datasets is stamped with
# (`harness.turn.conversation.store.serialize.KEY_CONVERTED`).
CONVERSION_STAMP: Final = "v2_converted"
# How many conversations are not stamped converted, each of which a load converts.
UNCONVERTED: Final = (
    f"SELECT count(*) FROM conversations WHERE turn_state -> '{CONVERSION_STAMP}' "
    "IS DISTINCT FROM 'true'::jsonb"
)
# The targets a `/v2` conversion is recorded under in `plan_rewrite_conversations`
# (`harness.db.price_key_rewrite.rewrite_conversation`): `CONVERSION_TARGETS`, or
# `CONVERSION_WITH_REFUSALS_TARGETS` when dfo-apis refused one or more of its
# datasets, whose blocks then survive only in the before-image.
CONVERSION_TARGETS: Final = "v2_conversion"
CONVERSION_WITH_REFUSALS_TARGETS: Final = "v2_conversion_with_refusals"
# How long `--drop-backup` keeps a `/v2` conversion's before-images, counted from the
# conversation's latest conversion. For this long after the `/v2` turn-on, the way
# back is the previous image plus `harness.db.conversion_restore`, which puts a
# converted conversation back from these before-images, so dropping them inside the
# window would leave a rolled-back release unable to read the conversation.
ROLLBACK_WINDOW_DAYS: Final = 7
# The key a converted turn record keeps its history stubs under, one per reading of
# a dataset dfo-apis refused (`harness.turn.conversation.store.convert.HISTORY_STUBS_KEY`).
HISTORY_STUBS: Final = "history_stubs"
# How long `--drop-backup` waits for each record table's lock before it gives up as
# `busy`, so a writer stuck mid-transaction cannot hold it for ever. PostgreSQL bounds
# each of the three locks apart, so the wait can reach three times this.
DROP_LOCK_TIMEOUT_S: Final = 10.0
# The conversations whose before-images `--drop-backup` keeps: each whose latest
# conversion's before-image was taken within `ROLLBACK_WINDOW_DAYS` ($3) of the
# database's clock, or, at any age, whose conversion was recorded with refusals ($2)
# or whose turn records hold a history stub, as a conversion recorded before the
# refusals' own targets existed leaves; with its latest conversion's
# time, whether it holds a refusal, and whether that time is inside the window.
_HELD: Final = (
    "SELECT * FROM ("
    "SELECT c.conversation, max(b.taken_at) AS converted_at, "
    "bool_or(c.targets = $2) OR EXISTS (SELECT FROM conversation_turns t "
    f"WHERE t.conversation = c.conversation AND t.record ? '{HISTORY_STUBS}') "
    "AS with_refusals "
    f"FROM {BACKUP_TABLE} b JOIN {CONVERSATIONS_TABLE} c "
    "ON c.rewrite_id = b.rewrite_id AND c.conversation = b.conversation "
    "WHERE b.table_name = 'conversations' AND c.targets IN ($1, $2) "
    "GROUP BY c.conversation) held, "
    "LATERAL (SELECT converted_at > now() - make_interval(days => $3) AS in_window) w "
    "WHERE with_refusals OR in_window "
    "ORDER BY conversation"
)

# When conversation $1's latest conversion (under either of $2) took its before-image,
# and whether that is more than $3 days ago.
_CONVERTED_AT: Final = (
    "SELECT max(b.taken_at) AS converted_at, "
    "max(b.taken_at) < now() - make_interval(days => $3) AS window_passed "
    f"FROM {BACKUP_TABLE} b JOIN {CONVERSATIONS_TABLE} c USING (rewrite_id, conversation) "
    "WHERE b.conversation = $1 AND b.table_name = 'conversations' "
    "AND c.targets = ANY($2::text[])"
)


async def _lock_record_tables(conn: Any) -> None:
    """Lock the record tables in SHARE ROW EXCLUSIVE mode, which blocks every writer
    and lets readers through."""
    await conn.execute(
        f"LOCK TABLE {', '.join(_RECORD_TABLES)} IN SHARE ROW EXCLUSIVE MODE",
        timeout=len(_RECORD_TABLES) * DROP_LOCK_TIMEOUT_S + MIGRATION_CALL_TIMEOUT_S,
    )


async def _bound_record_locks(conn: Any) -> None:
    await conn.execute(
        f"SET LOCAL lock_timeout = {round(DROP_LOCK_TIMEOUT_S * 1000)}",
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )


def _record_tables_busy(flag: str) -> int:
    print(
        f"plan_rewrite: {flag} busy: another transaction holds the record tables "
        f"(no lock within {DROP_LOCK_TIMEOUT_S:g} s per table, or a deadlock); nothing "
        "changed, run it again",
        file=sys.stderr,
    )
    return 3


async def _release_backup(conn: Any, shared: _Pass, pk: int) -> int:
    """`--release-backup`, as the module states it. Prints the conversation's line and
    returns the exit status."""

    def refused(outcome: str, why: str, **extra: JsonValue) -> int:
        print(
            f"plan_rewrite: --release-backup refused: {why}; nothing changed",
            file=sys.stderr,
        )
        shared.lines.write(pk, {**_bare_line(pk, outcome, None), **extra})
        return 1

    transaction = conn.transaction()
    await transaction.start()
    released = False
    try:
        await _bound_record_locks(conn)
        if missing := await conn.fetchval(
            "SELECT array_agg(name) FROM unnest($1::text[]) name WHERE to_regclass(name) IS NULL",
            list(_RECORD_TABLES),
        ):
            return refused("not_held", f"{', '.join(missing)} is missing")
        await _lock_record_tables(conn)
        latest = await conn.fetchrow(
            _CONVERTED_AT,
            pk,
            [CONVERSION_TARGETS, CONVERSION_WITH_REFUSALS_TARGETS],
            ROLLBACK_WINDOW_DAYS,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
        if latest["converted_at"] is None:
            return refused("not_held", f"no conversion's before-image is held for {pk}")
        dates: dict[str, JsonValue] = {
            "converted_at": latest["converted_at"].isoformat(),
            "window_ends_at": (
                latest["converted_at"] + timedelta(days=ROLLBACK_WINDOW_DAYS)
            ).isoformat(),
        }
        if not latest["window_passed"]:
            return refused(
                "backup_kept",
                f"conversation {pk} was converted within {ROLLBACK_WINDOW_DAYS} days, until "
                f"{dates['window_ends_at']}",
                **dates,
            )
        deleted: dict[str, JsonValue] = {}
        for table in (MAP_TABLE, BACKUP_TABLE):
            # The command tag, `DELETE <rows>`.
            tag = await conn.execute(
                f"DELETE FROM {table} WHERE conversation = $1",
                pk,
                timeout=MIGRATION_CALL_TIMEOUT_S,
            )
            deleted[table] = int(tag.split()[-1])
        released = shared.mode is Mode.APPLY
    except (asyncpg.LockNotAvailableError, asyncpg.DeadlockDetectedError):
        return _record_tables_busy("--release-backup")
    finally:
        if released:
            await transaction.commit()
        else:
            await transaction.rollback()
    shared.lines.write(
        pk,
        {
            **_bare_line(pk, "backup_released" if released else "would_release", None),
            **dates,
            "deleted": deleted,
        },
    )
    return 0


async def _drop_backup(conn: Any, shared: _Pass) -> int | None:
    """Drop the record tables, or, when `_HELD` keeps any conversation, delete the
    `plan_rewrite_backup` and `plan_rewrite_maps` rows of every other one and list
    the kept ones in the summary's `remainder`, each with a line naming its reason
    and when it can be dropped. Returns 1 when a conversation is unconverted and 3
    when the tables' lock is not granted within `DROP_LOCK_TIMEOUT_S` or the
    database ends it as a deadlock, each having
    changed nothing; else `None`, and the summary decides.

    One transaction takes the record tables in SHARE ROW EXCLUSIVE mode, which
    blocks every writer and lets readers through, before it counts the unconverted
    conversations, reads the kept ones and deletes or drops. A conversion writing
    the tables meanwhile commits first and is read, or waits and then finds them
    as this run left them."""
    try:
        async with conn.transaction():
            await _bound_record_locks(conn)
            # With no before-image table there is nothing to keep. Before-images
            # beside a missing record table cannot be told held or not, since the
            # holds are read through `plan_rewrite_conversations`: refuse.
            present = await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", BACKUP_TABLE)
            missing = await conn.fetchval(
                "SELECT array_agg(name ORDER BY name) FROM unnest($1::text[]) name "
                "WHERE to_regclass(name) IS NULL",
                [CONVERSATIONS_TABLE, MAP_TABLE],
            )
            if (
                present
                and missing
                and await conn.fetchval(f"SELECT EXISTS (SELECT FROM {BACKUP_TABLE})")
            ):
                print(
                    f"plan_rewrite: --drop-backup refused: {BACKUP_TABLE} holds before-images "
                    f"and {', '.join(missing)} is missing, so which are held cannot be read; "
                    "nothing changed",
                    file=sys.stderr,
                )
                return 1
            present = present and not missing
            if present:
                await _lock_record_tables(conn)
            if unconverted := await conn.fetchval(UNCONVERTED):
                # A load converting one of them records its rows in these tables
                # (`harness.db.price_key_rewrite.convert_conversation`).
                print(
                    f"plan_rewrite: --drop-backup refused: {unconverted} conversations "
                    "are not converted to /v2 datasets; run "
                    "`python -m harness.db.price_key_rewrite --apply` first",
                    file=sys.stderr,
                )
                return 1
            drop = f"DROP TABLE IF EXISTS {', '.join(_RECORD_TABLES)}"
            if not present:
                await conn.execute(drop)
                return None
            held = await conn.fetch(
                _HELD,
                CONVERSION_TARGETS,
                CONVERSION_WITH_REFUSALS_TARGETS,
                ROLLBACK_WINDOW_DAYS,
                timeout=MIGRATION_CALL_TIMEOUT_S,
            )
            if not held:
                await conn.execute(drop)
                return None
            kept = [record["conversation"] for record in held]
            dropped = await conn.fetchval(
                f"SELECT count(DISTINCT conversation) FROM {BACKUP_TABLE} "
                "WHERE NOT (conversation = ANY($1::bigint[]))",
                kept,
            )
            for table in (BACKUP_TABLE, MAP_TABLE):
                await conn.execute(
                    f"DELETE FROM {table} WHERE NOT (conversation = ANY($1::bigint[]))",
                    kept,
                    timeout=MIGRATION_CALL_TIMEOUT_S,
                )
    except (asyncpg.LockNotAvailableError, asyncpg.DeadlockDetectedError):
        return _record_tables_busy("--drop-backup")
    window = timedelta(days=ROLLBACK_WINDOW_DAYS)
    for record in held:
        reason = Reason.CONVERSION_REFUSALS if record["with_refusals"] else Reason.ROLLBACK_WINDOW
        shared.summary.remainder[reason].append(record["conversation"])
        window_ends = record["converted_at"] + window
        droppable = None if record["with_refusals"] else window_ends
        shared.lines.write(
            record["conversation"],
            {
                **_bare_line(record["conversation"], "backup_kept", reason),
                "converted_at": record["converted_at"].isoformat(),
                "window_ends_at": window_ends.isoformat(),
                "in_window": record["in_window"],
                "droppable_at": None if droppable is None else droppable.isoformat(),
            },
        )
    in_window = [record for record in held if record["in_window"]]
    refused = sum(1 for record in held if record["with_refusals"])
    earliest = min((record["converted_at"] for record in in_window), default=None)
    windowed = (
        f"{len(in_window)} converted within {ROLLBACK_WINDOW_DAYS} days, the first "
        f"window ending at {(earliest + window).isoformat()}"
        if earliest is not None
        else f"none converted within {ROLLBACK_WINDOW_DAYS} days"
    )
    print(
        f"plan_rewrite: --drop-backup kept the before-images of {len(held)} conversations "
        f"and dropped those of {dropped}: {windowed}; {refused} hold a dataset their "
        "conversion refused, kept with no end date until an operator has exported each "
        "refused dataset or accepted its loss and, once its window has ended, released "
        "the conversation with --release-backup",
        file=sys.stderr,
    )
    return None


def lost(conn: Any, exc: BaseException) -> bool:
    """Whether `exc` left `conn` unusable: a connection error, or any error after
    which the connection is closed. A client-side timeout cancels its query and
    leaves the connection usable."""
    if isinstance(exc, TimeoutError):
        return conn.is_closed()
    lost = (asyncpg.PostgresConnectionError, asyncpg.InterfaceError, ConnectionError)
    return isinstance(exc, lost) or conn.is_closed()


class _RollbackFailedError(Exception):
    """A conversation's rollback failed, so the connection is not trusted again.
    Nothing it wrote committed. On a dead connection asyncpg raises
    `InternalClientError` here as readily as `InterfaceError`."""


class _CommitUnknownError(Exception):
    """A conversation's commit failed with no answer from the server, so whether
    it landed is unknown and the connection is not trusted again."""


async def _sweep(conn: Any, shared: _Pass, pks: Sequence[int], *, targets: Targets) -> bool:
    """Rewrite each of `pks` in turn, and return whether `conn` is still usable.

    A database error records its conversation as `error` and the sweep goes on.
    A lost connection or a failed rollback records it as `error`, or as
    `commit_unknown` when the commit failed, ends the sweep, and lists the conversations never reached as
    `not_reached`."""
    summary = shared.summary
    for index, pk in enumerate(pks):
        try:
            await _one(conn, shared, pk, targets=targets)
        except (*DATABASE_ERRORS, _CommitUnknownError, _RollbackFailedError) as exc:
            unknown = isinstance(exc, _CommitUnknownError)
            ended = unknown or isinstance(exc, _RollbackFailedError) or lost(conn, exc)
            cause = exc.__cause__ or exc
            reason = Reason.COMMIT_UNKNOWN if unknown else Reason.ERROR
            summary.problems[reason] += 1
            summary.remainder[reason].append(pk)
            line: dict[str, JsonValue] = {
                **_bare_line(pk, "skipped", reason),
                "error": type(cause).__name__,
            }
            if unknown:
                line["next"] = (
                    f"a {CONVERSATIONS_TABLE} row for this rewrite_id and conversation "
                    f"means the commit landed. Then rerun the dry run with --conversation {pk}"
                )
            shared.lines.write(pk, line)
            if not ended:
                continue
            named = "a conversation" if shared.mode is Mode.COUNT else f"conversation {pk}"
            print(
                f"plan_rewrite: {named} ended the sweep: {describe_failure(cause)}", file=sys.stderr
            )
            rest = list(pks[index + 1 :])
            summary.remainder[Reason.NOT_REACHED].extend(rest)
            for unreached in rest:
                shared.lines.write(unreached, _bare_line(unreached, "skipped", Reason.NOT_REACHED))
            return False
    return True


async def locked(conn: Any, pk: int, *, lock: bool, time_sql: str) -> asyncpg.Record | None:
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


async def _one(conn: Any, shared: _Pass, pk: int, *, targets: Targets) -> None:
    """Rewrite conversation `pk` to `targets` in one transaction, committed only
    under `Mode.APPLY`. An exception the analysis or a target raises leaves the
    conversation as it is, as `error`."""
    summary, mode = shared.summary, shared.mode
    summary.conversations += 1
    transaction = (
        conn.transaction(isolation="repeatable_read", readonly=True)
        if mode is Mode.COUNT
        else conn.transaction()
    )
    await transaction.start()
    # What the summary records once the transaction ends cleanly: the line, the
    # remainder reason, and the analysis whose counts it adds. A transaction that
    # fails to end records nothing here, and `_sweep` records it as `error`.
    line: dict[str, JsonValue] | None = None
    left: Reason | None = None
    counted: Analysis | None = None
    committing = False
    try:
        await bound_and_lock(conn)
        row = await locked(conn, pk, lock=mode is not Mode.COUNT, time_sql=shared.time_sql)
        if row is None:
            left = Reason.GONE
            line = _bare_line(pk, "skipped", left)
            return
        summary.idle += 1
        rows = await read_rows(conn, pk)
        try:
            found = analyse(
                rows,
                principal=row["principal"],
                conversation_id=row["conversation_id"],
                targets=targets,
            )
        except Exception as exc:
            left = Reason.ERROR
            line = {
                **_bare_line(pk, "skipped", left),
                "error": type(exc).__name__,
            }
            return
        if found.reason is not None or not found.changes:
            counted, left = found, found.reason
            if left is not None:
                line = _conversation_line(pk, "skipped", found)
            return
        if mode is not Mode.COUNT:
            assert shared.rewrite_id is not None
            await _write(
                conn,
                pk=pk,
                lease_lapsed=row["lease_segment_id"] is not None,
                rows=rows,
                found=found,
                rewrite_id=shared.rewrite_id,
                targets=targets.name,
            )
        counted = found
        committing = mode is Mode.APPLY
        line = _conversation_line(pk, "rewritten" if committing else "would_rewrite", found)
    except (_BusyError, asyncpg.LockNotAvailableError):
        left = Reason.BUSY
        line = _bare_line(pk, "skipped", left)
    finally:
        if committing:
            try:
                await transaction.commit()
            except Exception as exc:
                # Only the server's own refusal, on a live connection, says the
                # commit did not land.
                if isinstance(exc, asyncpg.PostgresError) and not lost(conn, exc):
                    raise
                raise _CommitUnknownError from exc
            summary.rewritten += 1
        else:
            try:
                await transaction.rollback()
            except Exception as exc:
                raise _RollbackFailedError from exc
        if left is not None:
            summary.remainder[left].append(pk)
        if left is Reason.ERROR:
            summary.problems[left] += 1
        if counted is not None:
            summary.add(counted)
        if line is not None:
            shared.lines.write(pk, line)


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
        "--drop-backup",
        action="store_true",
        help=f"drop {BACKUP_TABLE}, {MAP_TABLE} and {CONVERSATIONS_TABLE}",
    )
    parser.add_argument(
        "--conversation",
        type=int,
        action="append",
        default=[],
        metavar="PK",
        help="limit the run to this conversations.id; repeatable",
    )
    parser.add_argument(
        "--release-backup",
        type=int,
        metavar="PK",
        help="delete this conversations.id's before-images, seven days after its "
        "conversion; with --apply alone",
    )
    parser.add_argument("--ids-to", metavar="PATH", help=IDS_TO_HELP)
    arguments = parser.parse_args(argv)
    if arguments.ids_to is not None and not arguments.count:
        parser.error("--ids-to goes with --count")
    if arguments.release_backup is not None and (
        arguments.count or arguments.drop_backup or arguments.conversation
    ):
        parser.error("--release-backup takes --apply alone")
    return arguments


def _mode(arguments: argparse.Namespace) -> Mode:
    if arguments.count:
        return Mode.COUNT
    if arguments.apply:
        return Mode.APPLY
    if arguments.drop_backup:
        return Mode.DROP_BACKUP
    return Mode.DRY_RUN


@job("plan_rewrite")
def main(argv: Sequence[str] | None = None) -> int:
    """Run the chosen mode and print its report. Returns the exit status."""
    arguments = _arguments(argv)
    mode = _mode(arguments)
    if mode is Mode.DROP_BACKUP and arguments.conversation:
        print("plan_rewrite: --drop-backup drops every conversation's rows", file=sys.stderr)
        return 2
    return run_job(
        "plan_rewrite",
        lambda engine: with_ids(
            "plan_rewrite",
            arguments.ids_to,
            lambda ids: run(
                engine,
                mode=mode,
                conversations=arguments.conversation,
                release=arguments.release_backup,
                ids=ids,
            ),
        ),
    )


if __name__ == "__main__":
    sys.exit(main())
