"""Retires stored plans and run submissions this release refuses, writing each as the null form the
app reads as no plan.

A value is retired only when every refusal `plan_rewrite.analyse` gives its conversation is a
declared `Cause` and the value has that cause's shape. The live models refuse each of these forms,
so the set can only shrink.

If any selected conversation cannot be retired, nothing is written. The transaction blocks turns and
starting migrations, so run the job outside a deploy. It has no restore. The report has no public
id, which opens a guest's conversation. The job is deleted once prod is retired.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Final, TextIO

import asyncpg
from common.service.failure import describe_failure, headline
from common.service.job import job
from pydantic import JsonValue
from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db import plan_rewrite
from harness.db.conversation_lines import (
    IDS_TO_HELP,
    ConversationLines,
    report,
    with_ids,
)
from harness.db.engine import DATABASE_NOW, run_job
from harness.db.errors import driver_connection
from harness.db.jsonb import to_json_param
from harness.db.migrate import MIGRATION_CALL_TIMEOUT_S, bound_and_lock
from harness.db.plan_rewrite import (
    CURRENT_TARGETS,
    Analysis,
    Json,
    Mode,
    Reason,
    Row,
    Targets,
    analyse,
)
from harness.plan.state.plan_slots import PLAN_STATE_KEY

TARGETS_NAME: Final = "retire_legacy_plans"
_log = logging.getLogger(__name__)

# Bounds on the one transaction that retires every selected conversation. Until it ends, a lease
# claim on one of them, or a starting instance's migration, waits for its locks.
_LOCK_TIMEOUT_S: Final = 2.0
_STATEMENT_TIMEOUT_S: Final = 10.0
_TIME_LIMIT_S: Final = 60.0


class Cause(StrEnum):
    """A legacy form this job retires."""

    BOUND_REFS_MAP = "bound_refs_map"
    SECTOR_WHOLE = "sector_whole"
    ROLLING_PAST_DATA = "rolling_past_data"
    DRIFT = "drift"


class Left(StrEnum):
    """Why a conversation is left as it is."""

    BUSY = "busy"
    GONE = "gone"
    OFF_LIST = "off_list"
    UNSHAPED = "unshaped"
    IN_CARD = "in_card"
    NOT_ROUND_TRIP = "not_round_trip"
    LEFT_OVER = "left_over"
    CHANGED = "changed"
    ERROR = "error"
    TIMED_OUT = "timed_out"
    COMMIT_UNKNOWN = "commit_unknown"


def _members(value: Json, key: str) -> list[Json]:
    held = value.get(key)
    return [member for member in held if isinstance(member, dict)] if isinstance(held, list) else []


def _requirements(value: Json) -> list[Json]:
    return _members(value, "evidence_requirements") + _members(value, "requirements")


def _bound_refs_map(value: Json) -> bool:
    workflow = value.get("workflow")
    sources = _members(workflow, "sources") if isinstance(workflow, dict) else []
    return any(isinstance(source.get("bound_refs"), dict) for source in sources)


def _sector_whole(value: Json) -> bool:
    return any(
        isinstance(whole := requirement.get("whole_of"), dict) and whole.get("axis") == "sector"
        for requirement in _requirements(value)
    )


def _rolls(value: Json) -> bool:
    return any(
        isinstance(requirement.get("rolling"), dict)
        or any(isinstance(p.get("rolling"), dict) for p in _members(requirement, "predicates"))
        for requirement in _requirements(value)
    )


def _is_plan(value: Json) -> bool:
    return value.keys() >= {"question", "evidence_requirements", "decisions"}


@dataclass(frozen=True, kw_only=True)
class _Declared:
    cause: Cause
    reason: Reason
    code: str | None = None
    path: re.Pattern[str] | None = None
    error_class: str | None = None
    hash: str | None = None
    shaped: Callable[[Json], bool]

    def matches(self, detail: Mapping[str, JsonValue]) -> bool:
        if detail.get("reason") != self.reason.value:
            return False
        if self.hash is not None:
            return detail.get("hash") == self.hash
        path = detail.get("path")
        return (
            detail.get("code") == self.code
            and isinstance(path, str)
            and (self.path is None or self.path.fullmatch(path) is not None)
            and (self.error_class is None or detail.get("error_class") == self.error_class)
        )


DECLARED: Final = (
    _Declared(
        cause=Cause.BOUND_REFS_MAP,
        reason=Reason.UNREADABLE,
        code="validation.tuple_type",
        path=re.compile(r"workflow\.sources\[\d+\]\.bound_refs"),
        shaped=_bound_refs_map,
    ),
    _Declared(
        cause=Cause.SECTOR_WHOLE,
        reason=Reason.UNREADABLE,
        code="validation.literal_error",
        path=re.compile(r"(?:evidence_requirements|requirements)\[\d+\]\.whole_of\.axis"),
        shaped=_sector_whole,
    ),
    _Declared(
        cause=Cause.ROLLING_PAST_DATA,
        reason=Reason.UNREADABLE,
        code="validation.value_error",
        error_class="RollingPlanError",
        shaped=_rolls,
    ),
    _Declared(cause=Cause.DRIFT, reason=Reason.MODEL_DRIFT, hash="plan_revision", shaped=_is_plan),
)

# Where a retired value may sit. A card in `node_input` is retired only on a closed turn.
_PLACES: Final = frozenset(
    {
        ("run_plans", "plan"),
        ("runs", "submission"),
        ("turn_cursors", "state"),
        ("turn_cursors", "node_input"),
    }
)
_STATE_KEYS: Final = ("plan", PLAN_STATE_KEY)
_CARD_COLUMNS: Final = ("node_input", "pause_payload")
# Must match the closed statuses of `harness.turn.store`. Closing a turn keeps its `node_input`,
# which nothing reads again, since only a running or paused turn is resumed.
_CLOSED: Final = frozenset({"done", "failed", "cancelled", "abandoned"})


_DECLARED_BY: Final = {declared.cause: declared for declared in DECLARED}


def _matched(detail: Mapping[str, JsonValue]) -> Cause | None:
    return next((declared.cause for declared in DECLARED if declared.matches(detail)), None)


def _cause(detail: Mapping[str, JsonValue]) -> Cause | None:
    if (detail.get("table"), detail.get("column")) not in _PLACES:
        return None
    return _matched(detail)


def _probe_plan(plan: Json) -> Json:
    """`plan` with its question changed, so its revision moves."""
    question = plan.get("question")
    if not isinstance(question, str):
        return plan
    moved = question[:-1] if len(question) > 1 and question.endswith("?") else f"{question}?"
    return {**plan, "question": moved}


# The rows a retire leaves must also pass a rewrite that moves every plan's revision.
_PROBE: Final = Targets(name="retire-probe", plan=_probe_plan)


type _Key = tuple[Any, ...]


@dataclass
class Selection:
    """What a retire of one conversation writes, and why it would leave it."""

    left: Left | None = None
    paused: bool = False
    causes: Counter[str] = field(default_factory=Counter)
    columns: Counter[str] = field(default_factory=Counter)
    run_plans: list[_Key] = field(default_factory=list)
    submissions: list[_Key] = field(default_factory=list)
    cursors: dict[_Key, dict[str, str | None]] = field(default_factory=dict)
    details: list[dict[str, JsonValue]] = field(default_factory=list)

    @property
    def retiring(self) -> bool:
        return self.left is None and bool(self.columns)

    def refuse(self, left: Left, details: Sequence[Mapping[str, JsonValue]] = ()) -> Selection:
        self.left = left
        self.details = [dict(detail) for detail in details]
        return self

    def after(self, rows: Sequence[Row]) -> list[Row]:
        after: list[Row] = []
        for row in rows:
            if row.table == "run_plans" and row.key in self.run_plans:
                continue
            texts: dict[str, str | None] = dict(row.texts)
            if row.table == "runs" and row.key in self.submissions:
                texts["submission"] = None
            elif row.table == "turn_cursors":
                texts.update(self.cursors.get(row.key, {}))
            after.append(replace(row, texts=texts))
        return after


type _Values = Mapping[tuple[str, _Key, str], JsonValue]


def _refusals(value: JsonValue, at: tuple[str, _Key, str]) -> list[dict[str, JsonValue]]:
    found = Analysis()
    plan_rewrite.map_plans(found, [], {at: value}, CURRENT_TARGETS)
    return found.details


def _fingerprint(value: JsonValue) -> str:
    return json.dumps(plan_rewrite.json_object(value), sort_keys=True)


def _retired(
    value: JsonValue, details: Sequence[Mapping[str, JsonValue]], selection: Selection, column: str
) -> bool:
    """Whether every refusal of `value` is on the list and `value` has each cause's shape. Otherwise
    `selection` is refused.
    """
    if not details:
        return False
    causes = [_cause(detail) for detail in details]
    if None in causes:
        off = [detail for detail, cause in zip(details, causes, strict=True) if cause is None]
        selection.refuse(Left.OFF_LIST, off)
        return False
    stored = plan_rewrite.json_object(value)
    if stored is None or not all(_DECLARED_BY[cause].shaped(stored) for cause in causes if cause):
        selection.refuse(Left.UNSHAPED, details)
        return False
    selection.causes.update({cause for cause in causes if cause})
    selection.columns[column] += 1
    return True


def select(rows: Sequence[Row], *, principal: str, conversation_id: str) -> Selection:
    statuses: dict[_Key, str] = {
        row.key: json.loads(row.whole).get("status") for row in rows if row.table == "turn_cursors"
    }
    selection = Selection(paused="paused" in statuses.values())
    found = analyse(rows, principal=principal, conversation_id=conversation_id)
    if found.reason is None:
        return selection
    values: _Values = {
        (row.table, row.key, column): plan_rewrite.loaded(text)
        for row in rows
        for column, text in row.texts.items()
    }
    if carded := _in_open_cards(values, statuses):
        return selection.refuse(Left.IN_CARD, carded)
    if off := [detail for detail in found.details if _cause(detail) is None]:
        return selection.refuse(Left.OFF_LIST, off)

    closed = {key for key, status in statuses.items() if status in _CLOSED}
    retired_plans: set[str] = set()
    for row in rows:
        if row.table == "run_plans":
            at = ("run_plans", row.key, "plan")
            if _retired(values[at], _refusals(values[at], at), selection, "run_plans.plan"):
                selection.run_plans.append(row.key)
                retired_plans.add(_fingerprint(values[at]))
        elif row.table == "runs":
            _retire_submission(row, values, selection)
        elif row.table == "turn_cursors":
            _retire_state(row, values, selection, retired_plans)
            if row.key in closed:
                _retire_closed_card(row, values, selection, retired_plans)
        if selection.left is not None:
            return selection

    return _check_after(
        selection,
        rows,
        retired_plans,
        statuses,
        principal=principal,
        conversation_id=conversation_id,
    )


def _held_cards(
    values: _Values, statuses: Mapping[_Key, str]
) -> list[tuple[_Key, str, plan_rewrite._Found]]:
    return [
        (key, column, held)
        for (table, key, column), value in values.items()
        if table == "turn_cursors"
        and column in _CARD_COLUMNS
        and (column == "pause_payload" or statuses[key] not in _CLOSED)
        for held in plan_rewrite.plans(value)
    ]


def _card_detail(key: _Key, column: str, route: str, status: str) -> dict[str, JsonValue]:
    return {
        "reason": Left.IN_CARD.value,
        "table": "turn_cursors",
        "key": list(key),
        "column": column,
        "found_at": route,
        "status": status,
    }


def _in_open_cards(values: _Values, statuses: Mapping[_Key, str]) -> list[dict[str, JsonValue]]:
    """A detail for each refused plan in a card a turn still has. Each copy is read separately, so a
    card with a plan already read elsewhere is named too.
    """
    return [
        _card_detail(key, column, held.route, statuses[key])
        for key, column, held in _held_cards(values, statuses)
        if any(_matched(detail) for detail in _refusals(held.plan, ("turn_cursors", key, column)))
    ]


def _check_after(
    selection: Selection,
    rows: Sequence[Row],
    retired_plans: set[str],
    statuses: Mapping[_Key, str],
    *,
    principal: str,
    conversation_id: str,
) -> Selection:
    """Refuse `selection` when a plan it retires is also in a card a turn still has, or when
    `plan_rewrite` refuses the rows it leaves.
    """
    after = selection.after(rows)
    values: _Values = {
        (row.table, row.key, column): plan_rewrite.loaded(text)
        for row in after
        for column, text in row.texts.items()
    }
    if carded := [
        _card_detail(key, column, held.route, statuses[key])
        for key, column, held in _held_cards(values, statuses)
        if _fingerprint(held.plan) in retired_plans
    ]:
        return selection.refuse(Left.IN_CARD, carded)
    for targets in (CURRENT_TARGETS, _PROBE):
        again = analyse(
            after, principal=principal, conversation_id=conversation_id, targets=targets
        )
        if again.reason is not None:
            return selection.refuse(
                Left.LEFT_OVER, [{"targets": targets.name, **detail} for detail in again.details]
            )
    return selection


def _retire_submission(row: Row, values: _Values, selection: Selection) -> None:
    record = values[("runs", row.key, "record")]
    submission = values[("runs", row.key, "submission")]
    if not isinstance(record, dict) or not isinstance(submission, dict):
        return
    read = Analysis()
    authorisation = record.get("authorisation")
    request = isinstance(authorisation, dict) and authorisation.get("kind") == "request"
    plan_rewrite.read_run(read, row.key, record, submission, request=request)
    refused = [detail for detail in read.details if detail.get("column") == "submission"]
    if _retired(submission, refused, selection, "runs.submission"):
        selection.submissions.append(row.key)


def _retire_state(row: Row, values: _Values, selection: Selection, retired_plans: set[str]) -> None:
    """The state is re-encoded as its writer encodes it."""
    at = ("turn_cursors", row.key, "state")
    state = values[at]
    if not isinstance(state, dict):
        return
    nulled = dict(state)
    for key in _STATE_KEYS:
        plan = state.get(key)
        if plan is None or not _retired(plan, _refusals(plan, at), selection, "turn_cursors.state"):
            continue
        retired_plans.add(_fingerprint(plan))
        nulled[key] = None
    if nulled == state or selection.left is not None:
        return
    if to_json_param(state) != row.texts["state"]:
        selection.refuse(
            Left.NOT_ROUND_TRIP,
            [{"reason": Left.NOT_ROUND_TRIP.value, "table": "turn_cursors", "key": list(row.key)}],
        )
        return
    selection.cursors.setdefault(row.key, {})["state"] = to_json_param(nulled)


def _retire_closed_card(
    row: Row, values: _Values, selection: Selection, retired_plans: set[str]
) -> None:
    """Set closed turn cursor `row`'s `node_input` to NULL when every plan in it is retired. Beside
    a readable plan it stays, and the check after the retire refuses the conversation.
    """
    at = ("turn_cursors", row.key, "node_input")
    plans = [found.plan for found in plan_rewrite.plans(values[at])]
    refusals = [_refusals(plan, at) for plan in plans]
    if not plans or not all(refusals):
        return
    for plan, details in zip(plans, refusals, strict=True):
        if not _retired(plan, details, selection, "turn_cursors.node_input"):
            return
        retired_plans.add(_fingerprint(plan))
    selection.cursors.setdefault(row.key, {})["node_input"] = None


_DETAILS_SHOWN: Final = 20


@dataclass
class Summary:
    mode: Mode
    rewrite_id: str | None
    expected: dict[str, int] | None
    conversations: int = 0
    idle: int = 0
    committed: bool = False
    causes: Counter[str] = field(default_factory=Counter)
    columns: Counter[str] = field(default_factory=Counter)
    retiring: list[int] = field(default_factory=list)
    remainder: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    # `None` for a conversation that was not read.
    paused: dict[int, bool | None] = field(default_factory=dict)

    def count(self, pk: int, selection: Selection) -> None:
        self.causes.update(selection.causes.keys())
        self.columns.update(selection.columns)
        self.retiring.append(pk)

    def counted(self) -> dict[str, int]:
        return {cause.value: self.causes[cause.value] for cause in Cause}

    def expect_met(self) -> bool | None:
        if self.expected is None:
            return None
        return self.counted() == {cause.value: self.expected.get(cause.value, 0) for cause in Cause}

    def mismatch(self) -> dict[str, JsonValue]:
        if self.expected is None:
            return {}
        return {
            cause: {"expected": self.expected.get(cause, 0), "counted": counted}
            for cause, counted in self.counted().items()
            if counted != self.expected.get(cause, 0)
        }

    def line(self) -> dict[str, JsonValue]:
        counting = self.mode is Mode.COUNT
        remainder: dict[str, JsonValue] = {
            left: len(pks) if counting else [*sorted(pks)]
            for left, pks in sorted(self.remainder.items())
        }
        left_by_pk = sorted(
            ((pk, left) for left, pks in self.remainder.items() for pk in pks),
            key=lambda pair: pair[0],
        )
        blocking: list[JsonValue] = [
            {"conversation": pk, "reason": left, "paused": self.paused.get(pk)}
            for pk, left in left_by_pk
        ]
        if counting:
            groups = Counter((left, self.paused.get(pk)) for pk, left in left_by_pk)
            blocking = [
                {"reason": left, "paused": paused, "conversations": number}
                for (left, paused), number in sorted(groups.items(), key=repr)
            ]
        candidates: dict[str, JsonValue] = (
            {} if counting else {"candidates": [*sorted(self.retiring)]}
        )
        return {
            "event": "retire_legacy_plans_summary",
            "mode": self.mode.value,
            "rewrite_id": self.rewrite_id,
            "conversations": self.conversations,
            "idle": self.idle,
            "retiring": len(self.retiring),
            **candidates,
            "committed": self.committed,
            "causes": dict(self.counted()),
            "retired": dict(sorted(self.columns.items())),
            "expected": dict(self.expected) if self.expected is not None else None,
            "expect_met": self.expect_met(),
            "mismatch": self.mismatch(),
            "remainder": remainder,
            "blocking": blocking,
        }

    def status(self) -> int:
        """3 while a conversation is busy comes before a count mismatch, since the counts then miss
        that conversation.
        """
        if any(left != Left.BUSY for left in self.remainder):
            return 1
        if self.remainder:
            return 3
        return 1 if self.expect_met() is False else 0


_CONVERSATION_EVENT: Final = "retire_legacy_plans_conversation"


def _line(
    pk: int,
    outcome: str,
    selection: Selection | None,
    *,
    left: Left | None = None,
) -> dict[str, JsonValue]:
    line: dict[str, JsonValue] = {
        "event": _CONVERSATION_EVENT,
        "conversation": pk,
        "outcome": outcome,
        "reason": left.value if left is not None else None,
    }
    if selection is not None:
        # A selection that raised did not read the turns.
        line["paused"] = None if left is Left.ERROR else selection.paused
        line["causes"] = dict(sorted(selection.causes.items()))
        line["retired"] = dict(sorted(selection.columns.items()))
        if selection.details:
            line["details"] = [*selection.details[:_DETAILS_SHOWN]]
            line["details_omitted"] = max(len(selection.details) - _DETAILS_SHOWN, 0)
    return line


@dataclass(frozen=True)
class _Pass:
    mode: Mode
    rewrite_id: str
    time_sql: str
    lines: ConversationLines
    summary: Summary


async def run(
    engine: AsyncEngine,
    *,
    mode: Mode,
    expect: Mapping[str, int] | None = None,
    conversations: Sequence[int] = (),
    time_sql: str = DATABASE_NOW,
    time_limit: float = _TIME_LIMIT_S,
    out: TextIO = sys.stdout,
    ids: TextIO | None = None,
) -> int:
    """Run `mode` over `conversations` (every conversation when empty), and return the exit status.
    `expect` maps each cause to the number of conversations that must have it. `ids` gets the
    lines `Mode.COUNT` leaves out of `out`, with public ids.
    """
    if mode is Mode.DROP_BACKUP:
        print("retire_legacy_plans: use plan_rewrite --drop-backup", file=sys.stderr)
        return 2
    if mode is Mode.APPLY and expect is None:
        print("retire_legacy_plans: --apply requires --expect", file=sys.stderr)
        return 2
    rewrite_id = uuid.uuid4().hex
    summary = Summary(
        mode=mode,
        rewrite_id=None if mode is Mode.COUNT else rewrite_id,
        expected=dict(expect) if expect is not None else None,
    )
    report(
        out,
        {
            "event": "retire_legacy_plans_start",
            "mode": mode.value,
            "rewrite_id": summary.rewrite_id,
        },
    )
    status: int | None = None
    try:
        async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
            if not await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", plan_rewrite.RUN_LOCK_KEY
            ):
                print("retire_legacy_plans: another run holds the lock", file=sys.stderr)
                return 1
            usable = False
            try:
                named = list(dict.fromkeys(conversations))
                records = await conn.fetch(
                    "SELECT id, conversation_id FROM conversations "
                    "WHERE cardinality($1::bigint[]) = 0 OR id = ANY($1::bigint[]) ORDER BY id",
                    named,
                )
                lines = ConversationLines(out, counting=mode is Mode.COUNT, ids=ids)
                if ids is not None:
                    lines.public_ids.update(
                        (record["id"], record["conversation_id"]) for record in records
                    )
                shared = _Pass(mode, rewrite_id, time_sql, lines, summary)
                candidates = await _survey(conn, shared, named or [r["id"] for r in records])
                # A busy conversation was not read, and a refused one has a form the job does not
                # declare, so either stops the retire.
                if (
                    mode is Mode.COUNT
                    or not candidates
                    or summary.remainder
                    or summary.expect_met() is False
                ):
                    for pk, selection in candidates:
                        lines.write(pk, _line(pk, "would_retire", selection))
                    lines.write_unchanged(_CONVERSATION_EVENT, named)
                    usable = True
                else:
                    usable = await _retire_all(
                        conn, shared, [pk for pk, _ in candidates], time_limit=time_limit
                    )
                if usable:
                    usable = await _unlock(conn)
            finally:
                if not usable:
                    # Closing the connection releases the session lock and keeps the pool from
                    # handing it on.
                    await sa_conn.invalidate()
    except plan_rewrite.DATABASE_ERRORS as exc:
        print(f"retire_legacy_plans: refused: {describe_failure(exc)}", file=sys.stderr)
        status = 1
    finally:
        report(out, summary.line())
    return summary.status() if status is None else status


async def _unlock(conn: Any) -> bool:
    """Release the session lock. A failure is logged and returns `False`, and the run's status
    stands, since what it wrote is settled.
    """
    try:
        await conn.execute("SELECT pg_advisory_unlock($1)", plan_rewrite.RUN_LOCK_KEY)
    except Exception as exc:
        _log.warning("retire_legacy_plans: the unlock failed: %s", headline(exc))
        return False
    return True


@dataclass(frozen=True)
class _Read:
    """A conversation as read: its `conversations` row, its rows and its selection."""

    row: Any
    rows: list[Row]
    selection: Selection


async def _read(conn: Any, shared: _Pass, pk: int, *, lock: bool) -> _Read | None:
    """Conversation `pk` read and selected, `None` when it is gone. Raises `_BusyError` when its
    lease is live or, with `lock`, its row is locked.
    """
    row = await plan_rewrite.locked(conn, pk, lock=lock, time_sql=shared.time_sql)
    if row is None:
        return None
    rows = await plan_rewrite.read_rows(conn, pk)
    try:
        selection = select(rows, principal=row["principal"], conversation_id=row["conversation_id"])
    except Exception as exc:
        selection = Selection().refuse(Left.ERROR, [{"error": type(exc).__name__}])
    return _Read(row, rows, selection)


def _left(shared: _Pass, pk: int, left: Left, selection: Selection | None = None) -> None:
    shared.summary.remainder[left].append(pk)
    shared.summary.paused[pk] = (
        selection.paused if selection is not None and left is not Left.ERROR else None
    )
    shared.lines.write(pk, _line(pk, "skipped", selection, left=left))


async def _survey(conn: Any, shared: _Pass, pks: Sequence[int]) -> list[tuple[int, Selection]]:
    """Read each of `pks` in a read-only transaction and return those with a value to retire. A
    database error is its conversation's, but one that leaves `conn` unusable is raised.
    """
    summary = shared.summary
    candidates: list[tuple[int, Selection]] = []
    for index, pk in enumerate(pks):
        summary.conversations += 1
        try:
            async with conn.transaction(isolation="repeatable_read", readonly=True):
                await bound_and_lock(conn)
                read = await _read(conn, shared, pk, lock=False)
        except plan_rewrite._BusyError:
            _left(shared, pk, Left.BUSY)
            continue
        except plan_rewrite.DATABASE_ERRORS as exc:
            _left_after(shared, pk, Left.ERROR, exc)
            if not plan_rewrite.lost(conn, exc):
                continue
            for unread in pks[index + 1 :]:
                _left_after(shared, unread, Left.ERROR, exc)
            raise
        if read is None:
            _left(shared, pk, Left.GONE)
            continue
        summary.idle += 1
        selection = read.selection
        if selection.left is not None:
            _left(shared, pk, selection.left, selection)
        elif selection.retiring:
            summary.count(pk, selection)
            candidates.append((pk, selection))
    return candidates


async def _retire_all(conn: Any, shared: _Pass, pks: Sequence[int], *, time_limit: float) -> bool:
    """Retire each of `pks` in one transaction, selected again under its lock, and return whether
    `conn` is still usable. A commit the server refuses on a live connection did not land
    (`error`), while any other failed commit may have (`commit_unknown`).
    """
    summary = shared.summary
    summary.causes, summary.columns, summary.retiring = Counter(), Counter(), []
    written: list[tuple[int, Selection]] = []
    whole = True
    current: int | None = None
    transaction = conn.transaction()
    await transaction.start()
    try:
        async with asyncio.timeout(time_limit):
            await bound_and_lock(
                conn, timeout_s=_STATEMENT_TIMEOUT_S, lock_timeout_s=_LOCK_TIMEOUT_S
            )
            for pk in pks:
                current = pk
                try:
                    # A savepoint, so a refused lock leaves the transaction usable.
                    async with conn.transaction():
                        read = await _read(conn, shared, pk, lock=True)
                        if read is not None and read.selection.retiring:
                            await _write(conn, shared, pk, read)
                except plan_rewrite._BusyError:
                    whole = False
                    _left(shared, pk, Left.BUSY)
                    continue
                if read is None:
                    whole = False
                    _left(shared, pk, Left.GONE)
                elif read.selection.left is not None:
                    whole = False
                    _left(shared, pk, read.selection.left, read.selection)
                elif not read.selection.retiring:
                    whole = False
                    _left(shared, pk, Left.CHANGED)
                else:
                    summary.count(pk, read.selection)
                    written.append((pk, read.selection))
            current = None
    except Exception as exc:
        left = Left.TIMED_OUT if isinstance(exc, TimeoutError) else Left.ERROR
        _left_after(shared, current if current is not None else pks[0], left, exc)
        return await _rolled_back(transaction, written, shared)
    if not (shared.mode is Mode.APPLY and whole and summary.expect_met()):
        return await _rolled_back(transaction, written, shared)
    try:
        await transaction.commit()
    except Exception as exc:
        if isinstance(exc, asyncpg.PostgresError) and not plan_rewrite.lost(conn, exc):
            # asyncpg refuses a rollback after a failed commit, so closing the connection is what
            # releases the session lock.
            _left_after(shared, written[0][0], Left.ERROR, exc)
            _report_written(shared, written)
            return False
        summary.remainder[Left.COMMIT_UNKNOWN].extend(summary.retiring)
        report(
            shared.lines.out,
            {
                "event": "retire_legacy_plans_commit",
                "error": type(exc).__name__,
                "next": f"a {plan_rewrite.CONVERSATIONS_TABLE} row for this rewrite_id "
                "means the commit landed; then rerun the dry run",
            },
        )
        return False
    summary.committed = True
    _report_written(shared, written)
    return True


def _left_after(shared: _Pass, pk: int, left: Left, exc: BaseException) -> None:
    shared.summary.remainder[left].append(pk)
    shared.summary.paused[pk] = None
    line = _line(pk, "skipped", None, left=left)
    shared.lines.write(pk, {**line, "error": type(exc).__name__})


async def _rolled_back(
    transaction: Any, written: Sequence[tuple[int, Selection]], shared: _Pass
) -> bool:
    try:
        await transaction.rollback()
    except Exception as exc:
        _log.warning("retire_legacy_plans: the rollback failed: %s", headline(exc))
        return False
    finally:
        _report_written(shared, written)
    return True


def _report_written(shared: _Pass, written: Sequence[tuple[int, Selection]]) -> None:
    outcome = "retired" if shared.summary.committed else "would_retire"
    for pk, selection in written:
        shared.lines.write(pk, _line(pk, outcome, selection))


async def _write(conn: Any, shared: _Pass, pk: int, read: _Read) -> None:
    """Write the record and before-images, then the rows. Bumping the versions and clearing a lapsed
    lease makes a stalled holder's renewal and fenced writes fail.
    """
    selection = read.selection
    await plan_rewrite.ensure_tables(conn)
    await plan_rewrite.record(
        conn, pk=pk, revisions={}, rewrite_id=shared.rewrite_id, targets=TARGETS_NAME
    )
    changed = {
        *(("run_plans", key) for key in selection.run_plans),
        *(("runs", key) for key in selection.submissions),
        *(("turn_cursors", key) for key in selection.cursors),
    }
    images = [
        row for row in read.rows if row.table == "conversations" or (row.table, row.key) in changed
    ]
    await conn.executemany(
        f"INSERT INTO {plan_rewrite.BACKUP_TABLE} (rewrite_id, conversation, table_name, row) "
        "VALUES ($1, $2, $3, $4::text::json)",
        [(shared.rewrite_id, pk, row.table, row.whole) for row in images],
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    for _, revision in selection.run_plans:
        await conn.execute(
            "DELETE FROM run_plans WHERE conversation = $1 AND revision = $2",
            pk,
            revision,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
    for _, run_id in selection.submissions:
        await conn.execute(
            "UPDATE runs SET submission = NULL WHERE conversation = $1 AND run_id = $2",
            pk,
            run_id,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
    for (cursor,), columns in selection.cursors.items():
        texts = [text for text in columns.values() if text is not None]
        sets = [f"{column} = NULL" for column, text in columns.items() if text is None]
        sets += [
            f"{column} = ${texts.index(text) + 2}::text::json"
            for column, text in columns.items()
            if text is not None
        ]
        await conn.execute(
            f"UPDATE turn_cursors SET {', '.join(sets)}, version = version + 1, "
            "updated_at = now() WHERE id = $1",
            cursor,
            *texts,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
    lease = (
        ", lease_segment_id = NULL, lease_owner = NULL, lease_expires_at = NULL"
        if read.row["lease_segment_id"] is not None
        else ""
    )
    await conn.execute(
        f"UPDATE conversations SET version = version + 1, updated_at = now(){lease} WHERE id = $1",
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    await conn.execute("SET CONSTRAINTS ALL IMMEDIATE")


def _expected(text: str) -> tuple[str, int]:
    cause, _, count = text.partition("=")
    if cause not in {c.value for c in Cause} or not count.isdigit():
        names = ", ".join(c.value for c in Cause)
        raise argparse.ArgumentTypeError(f"expected CAUSE=N with CAUSE one of {names}")
    return cause, int(count)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m harness.db.retire_legacy_plans",
        description="Retire stored plans and run submissions in legacy forms this release "
        "refuses. A dry run, rolled back, unless a mode is given.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--count", action="store_true", help="read only; report what would retire")
    modes.add_argument("--apply", action="store_true", help="commit the retire")
    parser.add_argument(
        "--expect",
        type=_expected,
        action="append",
        metavar="CAUSE=N",
        help="the conversations expected to hold CAUSE; repeatable, a cause left out is 0",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=_TIME_LIMIT_S,
        metavar="SECONDS",
        help="roll the retire back when it runs longer than this",
    )
    parser.add_argument(
        "--conversation",
        type=int,
        action="append",
        default=[],
        metavar="PK",
        help="limit the run to this conversations.id; repeatable",
    )
    parser.add_argument("--ids-to", metavar="PATH", help=IDS_TO_HELP)
    arguments = parser.parse_args(argv)
    if arguments.ids_to is not None and not arguments.count:
        parser.error("--ids-to goes with --count")
    return arguments


@job("retire_legacy_plans")
def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    mode = Mode.COUNT if arguments.count else Mode.APPLY if arguments.apply else Mode.DRY_RUN
    expect = dict(arguments.expect) if arguments.expect is not None else None
    if mode is Mode.APPLY and expect is None:
        print("retire_legacy_plans: --apply requires --expect", file=sys.stderr)
        return 2
    return run_job(
        "retire_legacy_plans",
        lambda engine: with_ids(
            "retire_legacy_plans",
            arguments.ids_to,
            lambda ids: run(
                engine,
                mode=mode,
                expect=expect,
                conversations=arguments.conversation,
                time_limit=arguments.time_limit,
                ids=ids,
            ),
        ),
    )


if __name__ == "__main__":
    sys.exit(main())
