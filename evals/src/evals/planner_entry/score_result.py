"""Score a planner on what its compiled plan computes, against stored reference results.

A task's references (`reference_results/<id>.json`, written by `reference.py`) hold
what each of the task's correct plans computes on dev: its reference payload's and
each alternative's. `score_plan` takes the plan a run compiled and answers a
`ResultMatch`:

- The plan runs on dev (`execute_plan`, through `live_surface`), whether or not its
  workflow hashes to a reference's, so a drift of the data moves every arm alike, and its
  result matches a reference when the datasets it reads carry the same labels and
  every table the reference computed has a table in the run's result with the same
  columns, columns ending `_type` aside (`ENRICHMENT_SUFFIX`), the same rows (period included) and values within the reference file's
  `tolerance`. A run may compute more tables than the reference.

A plan matches the task when it matches any one reference. `match_result` is the
comparison alone, with no network.

A run that is not a verdict runs again on the same plan. A verdict is a match, a
mismatch, or a stop the executor calls data, seen with no fault of dev
(`attribution.observed_fault`). A fault buys another run, up to `EXECUTE_RUNS_MAX` in
all. `REPRODUCED_STOPS` fault-free stops that share a code and a cause,
or `STAGE_ATTEMPTS` of any kind, are the arm's loss, whatever faults came between; a plan
that reaches neither is `UNSCORED`. Every result but `UNSCORED` is kept by task,
workflow hash and the digest of the task's references (`VerdictStore`), so two arms that
compile one workflow run it once. `result_scorer` scores an eval run's plan
(`entry.EntryRun.plan`), and is the `entry.ResultScorer` `run.py --live` plugs in.

An executed result keeps, per terminal frame, its columns (`value` and `status` left
out), each row's other cells as text with its value, and the frame's periods; and,
for the workflow, the label of each dataset it reads (`dataset_label`). A computed
frame's `stat_var` is kept as `computed`, since it names the hash of the steps that
made it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from analysis_mcp.runner.derived import DerivedUnread
from common.canonical import canonical_digest
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    VALUE_COLUMN,
)
from harness.graph.answer import answer_frames
from harness.pipeline.execution.entry import RunAbandonedError, execute_approved_plan
from harness.pipeline.execution.outcomes import Accepted, StopCause, stop_cause
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.terms.workflow import SelectedSource, Workflow
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evals.planner_entry.attribution import (
    ANSWER_NOT_HELD,
    DERIVED_UNREAD,
    ENDING_DIFFERS,
    NO_PLAN,
    NO_WORKFLOW,
    PINNED_SOURCE_NOT_FOUND,
    PLAN_INVALID,
    PLAN_NOT_COMPILED,
    PLAN_NOT_PENDING,
    PLAN_TRANSLATION_OUTCOMES,
    RUN_ABANDONED,
    STAGE_ATTEMPTS,
    TRANSIENT_ANSWER,
    TRANSLATION_FAILED,
    TRANSLATION_UNFINISHED,
    frame_lost,
    observed_fault,
    stop_key,
)
from evals.planner_entry.live_surface import FaultWatch

if TYPE_CHECKING:
    from evals.planner_entry.live_surface import LiveSurface
    from evals.planner_entry.recordings import Task
    from evals.planner_entry.run_types import EntryRun, ResultScorer

REFERENCE_DIR = Path(__file__).resolve().parent / "reference_results"
# Where a dated recording set (`refresh.py`) keeps the references it recorded.
REFERENCE_SET_DIR = "reference_results"
REFERENCE_SCHEMA = 1

# Columns a row is not told apart by.
_UNKEYED = frozenset({VALUE_COLUMN, STATUS_COLUMN})
# The ending of a column an analysis step adds beside a key to describe it, such as
# `financingRecipient_type`, a place's type, which a place-level filter writes. Two
# plans holding the same rows differ in it by the steps they took, so tables compare
# without it.
ENRICHMENT_SUFFIX = "_type"

# A computed frame's `stat_var` names the hash of the operation or definition that made
# it, which two plans computing the same figure by other steps do not share. Such a
# cell is kept as this word, so rows compare by what they hold.
COMPUTED_STAT_VAR = "computed"
_COMPUTED_PREFIXES = ("dcid:ops_", "dcid:spec_", "ops_", "spec_")

# The reference a refusal task is scored against: its ending, with no result.
EXPECTED_ENDING = "expected_ending"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Tolerance(_Strict):
    """How far a value may stray from the reference's (`math.isclose`)."""

    relative: float = Field(default=1e-6, ge=0)
    absolute: float = Field(default=1e-9, ge=0)

    def close(self, value: float | None, reference: float | None) -> bool:
        if value is None or reference is None:
            return value is reference
        return math.isclose(value, reference, rel_tol=self.relative, abs_tol=self.absolute)


class ResultRow(_Strict):
    """One row: its cells other than the value, as text in the table's column order,
    and the value."""

    key: tuple[str | None, ...]
    value: float | None


class ResultTable(_Strict):
    """One terminal frame of a run, by the step that made it."""

    step: str
    columns: tuple[str, ...]
    rows: tuple[ResultRow, ...]

    @property
    def periods(self) -> tuple[str, ...]:
        """Every period the table's rows hold, sorted."""
        if TIME_PERIOD_COLUMN not in self.columns:
            return ()
        at = self.columns.index(TIME_PERIOD_COLUMN)
        return tuple(sorted({str(row.key[at]) for row in self.rows}))

    def without_enrichment(self) -> ResultTable:
        """This table without the columns describing a key (`ENRICHMENT_SUFFIX`)."""
        kept = [
            i for i, column in enumerate(self.columns) if not column.endswith(ENRICHMENT_SUFFIX)
        ]
        if len(kept) == len(self.columns):
            return self
        rows = (
            ResultRow(key=tuple(row.key[i] for i in kept), value=row.value) for row in self.rows
        )
        return ResultTable(
            step=self.step,
            columns=tuple(self.columns[i] for i in kept),
            rows=tuple(sorted(rows, key=_row_order)),
        )

    def in_columns(self, columns: Sequence[str]) -> ResultTable:
        """This table with its cells reordered to `columns`, the same set."""
        order = [self.columns.index(column) for column in columns]
        rows = (
            ResultRow(key=tuple(row.key[i] for i in order), value=row.value) for row in self.rows
        )
        return ResultTable(
            step=self.step, columns=tuple(columns), rows=tuple(sorted(rows, key=_row_order))
        )


class ExecutedResult(_Strict):
    """What a plan's run computed: the labels of the datasets it read, and its
    terminal tables."""

    datasets: tuple[str, ...]
    tables: tuple[ResultTable, ...]


class Reference(_Strict):
    """One correct plan of a task, as it ran on dev: `label` names the payload
    (`reference`, `alternative 0`, ...). `result` is `None` when the plan did not
    compile or run, and `failure` says why."""

    label: str
    plan_revision: str | None = None
    workflow_revision: str | None = None
    result: ExecutedResult | None = None
    failure: str | None = None


class ReferenceFile(_Strict):
    """A task's references, and the tolerance its values are compared under."""

    schema_version: int = REFERENCE_SCHEMA
    task_id: str
    recorded_at: str
    tolerance: Tolerance = Tolerance()
    references: tuple[Reference, ...]

    @classmethod
    def load(cls, task_id: str, directory: Path = REFERENCE_DIR) -> Self | None:
        """`task_id`'s references, or `None` when none are stored."""
        path = reference_path(task_id, directory)
        if not path.exists():
            return None
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, directory: Path = REFERENCE_DIR) -> Path:
        path = reference_path(self.task_id, directory)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path


def reference_path(task_id: str, directory: Path = REFERENCE_DIR) -> Path:
    return directory / f"{task_id}.json"


def now_text() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --- Outcome -------------------------------------------------------------------------


class Verdict(StrEnum):
    """`MATCH`: the plan matched a reference. `MISMATCH`: it ran and matched none.
    `NOT_EXECUTED`: it carried no workflow or its run stopped. `NO_REFERENCE`: the
    task has no reference that ran. `UNSCORED`: a stage saw dev fail on each attempt
    and none reached a verdict, so the cell says nothing of the arm."""

    MATCH = "match"
    MISMATCH = "mismatch"
    NOT_EXECUTED = "not_executed"
    NO_REFERENCE = "no_reference"
    UNSCORED = "unscored"


class MismatchCode(StrEnum):
    DATASETS_DIFFER = "datasets_differ"
    TABLE_MISSING = "table_missing"
    PERIODS_DIFFER = "periods_differ"
    ROWS_DIFFER = "rows_differ"
    VALUES_DIFFER = "values_differ"
    ENDING_DIFFERS = ENDING_DIFFERS


@dataclass(frozen=True)
class Mismatch:
    """One way a result differs from the reference `reference` names."""

    code: MismatchCode
    reference: str
    detail: str


@dataclass(frozen=True)
class ResultMatch:
    """How a plan's result compares with its task's references.

    `matched` names the reference it matched, `executed` that it ran on dev. `mismatches`
    lists, for a `MISMATCH`, each way it differs from each reference, and
    `failure` says why a `NOT_EXECUTED` plan did not run, and `failure_code` and
    `failure_spec_ids` hold the tool refusal's code and the spec ids it named when
    one stopped the run, and `failure_cause` the executor's reading of whose stop it
    is. `attempts` counts the runs it took to reach the verdict, and `faults` holds each
    fault of dev those runs saw (`live_surface.FaultWatch`), for diagnosis. An
    `UNSCORED` match names in `faulted_stage` the stage dev failed on each attempt of
    (`TRANSLATE_STAGE` or `EXECUTE_STAGE`), which says what a later pass runs again."""

    verdict: Verdict
    matched: str | None = None
    executed: bool = False
    mismatches: tuple[Mismatch, ...] = ()
    failure: str | None = None
    failure_code: str | None = None
    failure_cause: str | None = None
    failure_spec_ids: tuple[str, ...] = ()
    workflow_revision: str | None = None
    result: ExecutedResult | None = field(default=None, compare=False)
    attempts: int = 1
    faults: tuple[dict[str, str], ...] = ()
    faulted_stage: str | None = None

    @property
    def passed(self) -> bool:
        return self.verdict is Verdict.MATCH

    def record(self) -> dict[str, Any]:
        """The match as a run's record keeps it: JSON, without the executed rows."""
        return {
            "verdict": self.verdict.value,
            "matched": self.matched,
            "executed": self.executed,
            "workflow_revision": self.workflow_revision,
            "mismatches": [
                {"code": m.code.value, "reference": m.reference, "detail": m.detail}
                for m in self.mismatches
            ],
            "failure": self.failure,
            "failure_code": self.failure_code,
            "failure_cause": self.failure_cause,
            "failure_spec_ids": list(self.failure_spec_ids),
            "attempts": self.attempts,
            "faults": list(self.faults),
            "faulted_stage": self.faulted_stage,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> Self:
        """The match `record` (`record()`) states, without its executed rows."""
        return cls(
            Verdict(record["verdict"]),
            matched=record["matched"],
            executed=record["executed"],
            mismatches=tuple(
                Mismatch(MismatchCode(m["code"]), m["reference"], m["detail"])
                for m in record["mismatches"]
            ),
            failure=record["failure"],
            failure_code=record["failure_code"],
            failure_cause=record["failure_cause"],
            failure_spec_ids=tuple(record["failure_spec_ids"]),
            workflow_revision=record["workflow_revision"],
            attempts=record["attempts"],
            faults=tuple(record["faults"]),
            faulted_stage=record.get("faulted_stage"),
        )


# --- Turning a run into a result -----------------------------------------------------


def workflow_revision(workflow: Workflow) -> str:
    """The SHA-256 of `workflow`'s canonical JSON (RFC 8785): equal for two plans
    that compile to the same steps over the same sources, whatever their question
    or decisions say."""
    return canonical_digest(workflow.model_dump(mode="json"))


def dataset_label(source: SelectedSource) -> str:
    """The name of the dataset `source` reads: its provenance label, else the tables
    it is published in, else its spec id."""
    return source.provenance_label or source.published_tables or source.spec_id


def _cell_text(column: str, cell: object) -> str | None:
    if column == STAT_VAR_COLUMN and isinstance(cell, str) and cell.startswith(_COMPUTED_PREFIXES):
        return COMPUTED_STAT_VAR
    if cell is None or isinstance(cell, str):
        return cell
    return json.dumps(cell, sort_keys=True, separators=(",", ":"), default=str)


def _row_order(row: ResultRow) -> tuple[tuple[bool, str], ...]:
    return tuple((cell is None, cell or "") for cell in row.key)


def result_table(step: str, frame: Frame) -> ResultTable:
    """`frame` as a `ResultTable`: every column but `value` and `status` keys a row,
    a computed `stat_var` as `COMPUTED_STAT_VAR`."""
    keyed = [index for index, column in enumerate(frame.columns) if column not in _UNKEYED]
    at = frame.columns.index(VALUE_COLUMN) if VALUE_COLUMN in frame.columns else None
    rows = []
    for row in frame.rows:
        value = None if at is None else row[at]
        rows.append(
            ResultRow(
                key=tuple(_cell_text(frame.columns[index], row[index]) for index in keyed),
                value=float(value)
                if isinstance(value, int | float) and math.isfinite(value)
                else None,
            )
        )
    return ResultTable(
        step=step,
        columns=tuple(frame.columns[index] for index in keyed),
        rows=tuple(sorted(rows, key=_row_order)),
    )


@dataclass(frozen=True)
class RunFailure:
    """Why a plan did not run to a result: `reason` in words, and `code` and
    `spec_id`, the refusal a tool answered and the spec id it named, when a tool
    refusal stopped the run, and `cause`, the executor's own reading of whose stop it
    is (`executor.outcomes.stop_cause`), when the executor stopped the run."""

    reason: str
    code: str | None = None
    spec_id: str | None = None
    spec_ids: tuple[str, ...] = ()
    cause: str | None = None

    @property
    def frames(self) -> tuple[str, ...]:
        """Every spec id the refusal named: `spec_id`, then `spec_ids`."""
        return (*((self.spec_id,) if self.spec_id else ()), *self.spec_ids)

    @property
    def dataset_frame_lost(self) -> bool:
        """Whether the run stopped because a verb's store held no frame `get_data`
        minted, or held it past its retention: the refusal a mint whose fetch
        degraded leads to."""
        return frame_lost(self.code, self.frames)


async def execute_plan(plan: Plan, *, live: LiveSurface) -> ExecutedResult | RunFailure:
    """Approve `plan`, run it on dev through `live`, and read its terminal frames.

    `plan` is a translated plan awaiting approval, carrying its workflow, as
    `propose_plan` leaves it in session state (`planner.plan.load_plan`).

    Raises:
        live_surface.DevApisUnavailableError: Dev stopped answering during the run.
    """
    executed, _ = await _execute(plan, live=live)
    return executed


async def _execute(
    plan: Plan, *, live: LiveSurface
) -> tuple[ExecutedResult | RunFailure, list[dict[str, str]]]:
    """`execute_plan`'s answer, and each fault of dev the run's calls saw."""
    if plan.workflow is None:
        return RunFailure("the plan carries no workflow", code=NO_WORKFLOW), []
    if plan.status is not PlanStatus.PENDING_APPROVAL:
        return RunFailure(
            f"the plan is {plan.status.value}, not awaiting approval", code=PLAN_NOT_PENDING
        ), []
    approved = plan.approve(at=datetime.now(UTC))
    surface = FaultWatch(live)
    try:
        _, outcome = await execute_approved_plan(approved, surface=surface)
    except RunAbandonedError as exc:
        # A dev that stopped answering voids the run; the faults say whether one did.
        await live.watchdog.check_now()
        return RunFailure(
            f"the run was abandoned: {exc.__cause__!r}", code=RUN_ABANDONED
        ), surface.faults
    if not isinstance(outcome, Accepted):
        await live.watchdog.check_now()
        return run_failure(outcome), surface.faults
    tables = []
    for step, frame in answer_frames(outcome).items():
        try:
            held = await live.read_frame(frame.store)
        except (LookupError, DerivedUnread) as exc:
            await live.watchdog.check_now()
            code = DERIVED_UNREAD if isinstance(exc, DerivedUnread) else ANSWER_NOT_HELD
            return RunFailure(f"the run's answer is not held: {exc}", code=code), surface.faults
        tables.append(result_table(step, held))
    executed = ExecutedResult(
        datasets=tuple(sorted({dataset_label(source) for source in plan.workflow.sources})),
        tables=tuple(tables),
    )
    return executed, surface.faults


def run_failure(outcome: Any) -> RunFailure:
    """`outcome`, a run that stopped, as a `RunFailure`. Its `code` is the tool
    refusal's when one stopped the run, else the kind of the stop
    (`executor.outcomes.RefusalKind`), else none."""
    dumped = outcome.model_dump(mode="json")
    cause = stop_cause(outcome).value
    payload = dumped.get("payload") or dumped.get("refusal")
    if isinstance(payload, str):
        return RunFailure(_outcome_reason(outcome), code=payload, cause=cause)
    if not isinstance(payload, Mapping):
        return RunFailure(_outcome_reason(outcome), cause=cause)
    fix = payload.get("fix") or {}
    spec_id = fix.get("spec_id")
    spec_ids = fix.get("spec_ids")
    return RunFailure(
        _outcome_reason(outcome),
        code=payload.get("code"),
        spec_id=spec_id if isinstance(spec_id, str) else None,
        spec_ids=tuple(i for i in spec_ids if isinstance(i, str))
        if isinstance(spec_ids, list)
        else (),
        cause=cause,
    )


def _outcome_reason(outcome: Any) -> str:
    dumped = outcome.model_dump(mode="json")
    code = dumped.get("refusal")
    if isinstance(code, Mapping):
        code = code.get("code")
    detail = dumped.get("detail") or (dumped.get("refusal") or {}).get("message") or ""
    return f"{dumped.get('kind')} at {dumped.get('step_id')}: {code}: {str(detail)[:300]}"


# --- Comparing -----------------------------------------------------------------------


def compare(
    result: ExecutedResult, reference: ExecutedResult, *, label: str, tolerance: Tolerance
) -> list[Mismatch]:
    """Every way `result` differs from `reference`, the reference named `label`."""
    mismatches = []
    if set(result.datasets) != set(reference.datasets):
        mismatches.append(
            Mismatch(
                MismatchCode.DATASETS_DIFFER,
                label,
                f"reads {sorted(result.datasets)}, the reference {sorted(reference.datasets)}",
            )
        )
    for table in reference.tables:
        if (found := _table_mismatch(table, result.tables, tolerance)) is not None:
            code, detail = found
            mismatches.append(Mismatch(code, label, f"table {table.step}: {detail}"))
    return mismatches


def _table_mismatch(
    reference: ResultTable, tables: Sequence[ResultTable], tolerance: Tolerance
) -> tuple[MismatchCode, str] | None:
    """`None` when some table of `tables` matches `reference`, else how the closest
    one differs: the first with the same columns, by periods, rows, then values.
    Columns describing a key (`ENRICHMENT_SUFFIX`) are left out on both sides."""
    reference = reference.without_enrichment()
    tables = [table.without_enrichment() for table in tables]
    same_columns = [t for t in tables if set(t.columns) == set(reference.columns)]
    if not same_columns:
        held = [list(t.columns) for t in tables]
        return MismatchCode.TABLE_MISSING, f"no table has columns {list(reference.columns)}: {held}"
    closest: tuple[MismatchCode, str] | None = None
    for candidate in same_columns:
        found = _rows_mismatch(reference, candidate.in_columns(reference.columns), tolerance)
        if found is None:
            return None
        if closest is None or _rank(found[0]) > _rank(closest[0]):
            closest = found
    return closest


def _rank(code: MismatchCode) -> int:
    """How near a table differing by `code` comes: values beat rows beat periods."""
    return [
        MismatchCode.PERIODS_DIFFER,
        MismatchCode.ROWS_DIFFER,
        MismatchCode.VALUES_DIFFER,
    ].index(code)


def _rows_mismatch(
    reference: ResultTable, candidate: ResultTable, tolerance: Tolerance
) -> tuple[MismatchCode, str] | None:
    if candidate.periods != reference.periods:
        return (
            MismatchCode.PERIODS_DIFFER,
            f"periods {list(candidate.periods)}, the reference {list(reference.periods)}",
        )
    keys = [row.key for row in candidate.rows]
    wanted = [row.key for row in reference.rows]
    if keys != wanted:
        extra, missing = set(keys) - set(wanted), set(wanted) - set(keys)
        return (
            MismatchCode.ROWS_DIFFER,
            f"{len(candidate.rows)} rows, the reference {len(reference.rows)}; "
            f"{len(missing)} missing, {len(extra)} not in it",
        )
    off = [
        (row.key, row.value, want.value)
        for row, want in zip(candidate.rows, reference.rows, strict=True)
        if not tolerance.close(row.value, want.value)
    ]
    if off:
        key, value, want = off[0]
        return (
            MismatchCode.VALUES_DIFFER,
            f"{len(off)} values differ, first {list(key)}: {value} against {want}",
        )
    return None


def match_result(
    result: ExecutedResult, references: ReferenceFile, *, workflow_revision: str | None = None
) -> ResultMatch:
    """How `result` compares with each of `references` that ran: a match with the
    first it matches, else every way it differs from each."""
    ran = [reference for reference in references.references if reference.result is not None]
    if not ran:
        return ResultMatch(
            Verdict.NO_REFERENCE, executed=True, workflow_revision=workflow_revision, result=result
        )
    mismatches: list[Mismatch] = []
    for reference in ran:
        assert reference.result is not None
        found = compare(
            result, reference.result, label=reference.label, tolerance=references.tolerance
        )
        if not found:
            return ResultMatch(
                Verdict.MATCH,
                matched=reference.label,
                executed=True,
                workflow_revision=workflow_revision,
                result=result,
            )
        mismatches += found
    return ResultMatch(
        Verdict.MISMATCH,
        executed=True,
        mismatches=tuple(mismatches),
        workflow_revision=workflow_revision,
        result=result,
    )


# The stages an unscored cell can be faulted at.
TRANSLATE_STAGE = "translate"
EXECUTE_STAGE = "execute"
# How many runs of a plan that stop the same way with no fault of dev charge the arm,
# and how many runs of one plan a fault can buy in all.
REPRODUCED_STOPS = 2
EXECUTE_RUNS_MAX = 2 * STAGE_ATTEMPTS

type VerdictKey = tuple[str, str, str]


def references_digest(task_ids: Iterable[str], directory: Path = REFERENCE_DIR) -> str:
    """A digest of the stored reference files of `task_ids` in `directory`, so a run
    states which references it scored on."""
    digest = hashlib.sha256()
    for task_id in sorted(task_ids):
        path = reference_path(task_id, directory)
        digest.update(task_id.encode())
        digest.update(path.read_bytes() if path.exists() else b"")
    return digest.hexdigest()[:16]


class VerdictStore:
    """The verdicts reached on dev, by task, workflow hash and the digest of the task's
    references, so a workflow two arms or two repetitions compile runs once and a
    verdict kept against other references is never read. Only a verdict is kept. With
    a `directory`, each is written there as JSON and read back on a resumed run."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = directory
        self._held: dict[VerdictKey, ResultMatch] = {}
        self._locks: dict[VerdictKey, asyncio.Lock] = {}

    def lock(self, key: VerdictKey) -> asyncio.Lock:
        """The lock a scorer holds from its read of `key` to its write."""
        return self._locks.setdefault(key, asyncio.Lock())

    def get(self, key: VerdictKey) -> ResultMatch | None:
        if key not in self._held and self._directory is not None:
            path = self._path(key)
            if path.exists():
                self._held[key] = ResultMatch.from_record(json.loads(path.read_text("utf-8")))
        return self._held.get(key)

    def put(self, key: VerdictKey, match: ResultMatch) -> None:
        self._held[key] = match
        if self._directory is not None:
            self._directory.mkdir(parents=True, exist_ok=True)
            self._path(key).write_text(json.dumps(match.record()), encoding="utf-8")

    def _path(self, key: VerdictKey) -> Path:
        assert self._directory is not None
        task_id, revision, references = key
        return self._directory / f"{task_id}-{revision[:16]}-{references[:8]}.json"


def _faulted(failure: RunFailure | None, faults: Sequence[Any]) -> bool:
    """Whether one run saw dev fail (`attribution.observed_fault`). A result stands past
    a refusal that said to retry after a delay, which the executor got past."""
    if failure is None:
        return any(fault["kind"] != TRANSIENT_ANSWER for fault in faults)
    return observed_fault(
        faults=faults, cause=failure.cause, code=failure.code, spec_ids=failure.frames
    )


def _is_verdict(failure: RunFailure | None, faulted: bool) -> bool:
    """Whether one run reached a verdict: it computed a result, or stopped on a cause
    the executor calls data, and saw no fault of dev."""
    return not faulted and (failure is None or failure.cause == StopCause.DATA.value)


async def score_plan(
    plan: Plan,
    *,
    task_id: str,
    live: LiveSurface,
    directory: Path = REFERENCE_DIR,
    verdicts: VerdictStore | None = None,
) -> ResultMatch:
    """How the result of `plan`, a run's translated plan awaiting approval, compares
    with task `task_id`'s stored references: by workflow hash when one equals a
    reference's, else by running it on dev through `live` while no run reaches a
    verdict (`_is_verdict`, `_score_runs`). The first verdict is the answer. A plan
    whose fault-free runs reproduce a stop is the arm's loss (`NOT_EXECUTED`, the last
    stop), and one that never gets two such runs within `EXECUTE_RUNS_MAX` is
    `UNSCORED`. A verdict of the same workflow is read from `verdicts` and written to
    it, so the workflow runs once.

    Raises:
        live_surface.DevApisUnavailableError: Dev stopped answering, so no verdict
            can be given.
    """
    references = ReferenceFile.load(task_id, directory)
    if references is None:
        return ResultMatch(Verdict.NO_REFERENCE, failure=f"no references stored for {task_id}")
    if plan.workflow is None:
        return ResultMatch(
            Verdict.NOT_EXECUTED, failure="the plan carries no workflow", failure_code=NO_WORKFLOW
        )
    revision = workflow_revision(plan.workflow)
    if verdicts is None:
        return await _score_runs(plan, references, live=live, revision=revision)
    key = (task_id, revision, references_digest([task_id], directory))
    async with verdicts.lock(key):
        if (held := verdicts.get(key)) is not None:
            return held
        scored = await _score_runs(plan, references, live=live, revision=revision)
        if scored.verdict is not Verdict.UNSCORED:
            verdicts.put(key, scored)
        return scored


async def _score_runs(
    plan: Plan, references: ReferenceFile, *, live: LiveSurface, revision: str
) -> ResultMatch:
    """`score_plan`'s runs of `plan` on dev.

    A run that saw dev fail is no verdict and buys another, up to `EXECUTE_RUNS_MAX`
    runs in all. A run that saw no fault and stopped on a cause the executor does not
    call data is a stop the plan itself may reproduce: `REPRODUCED_STOPS` of them that
    share a code and a cause (`attribution.stop_key`), or
    `STAGE_ATTEMPTS` of any kind, charge the arm, whatever faults came between. A stop
    with no code never reproduces."""
    seen: list[dict[str, str]] = []
    clean: list[ResultMatch] = []
    last: ResultMatch | None = None
    for attempt in range(1, EXECUTE_RUNS_MAX + 1):
        last, failure, faults = await _run_and_match(plan, references, live=live, revision=revision)
        faulted = _faulted(failure, faults)
        seen += faults
        if _is_verdict(failure, faulted):
            return dataclasses.replace(last, attempts=attempt, faults=tuple(seen))
        if not faulted:
            clean.append(last)
            keys = [stop_key(m.failure_code, m.failure_cause) for m in clean]
            key = keys[-1]
            if (key is not None and keys.count(key) >= REPRODUCED_STOPS) or len(
                clean
            ) >= STAGE_ATTEMPTS:
                return dataclasses.replace(last, attempts=attempt, faults=tuple(seen))
    assert last is not None
    return ResultMatch(
        Verdict.UNSCORED,
        failure=f"dev failed during the runs of the plan, and none was a verdict ({len(seen)} faults)",
        failure_code=last.failure_code,
        failure_cause=last.failure_cause,
        workflow_revision=revision,
        attempts=EXECUTE_RUNS_MAX,
        faults=tuple(seen),
        faulted_stage=EXECUTE_STAGE,
    )


async def _run_and_match(
    plan: Plan, references: ReferenceFile, *, live: LiveSurface, revision: str
) -> tuple[ResultMatch, RunFailure | None, list[dict[str, str]]]:
    """One run of `plan` on dev matched against `references`, its failure when it
    stopped, and the faults of dev it saw."""
    executed, faults = await _execute(plan, live=live)
    if isinstance(executed, RunFailure):
        found = ResultMatch(
            Verdict.NOT_EXECUTED,
            failure=executed.reason,
            failure_code=executed.code,
            failure_cause=executed.cause,
            failure_spec_ids=executed.frames,
            workflow_revision=revision,
            faults=tuple(faults),
        )
        return found, executed, faults
    found = match_result(executed, references, workflow_revision=revision)
    return dataclasses.replace(found, faults=tuple(faults)), None, faults


def translation_failure_code(run: EntryRun) -> str | None:
    """Why `run`'s plan never became a workflow, as a `failure_code`, or `None` when
    it compiled. A translation that answered that the plan is wrong
    (`PLAN_TRANSLATION_OUTCOMES`) is `PLAN_NOT_COMPILED`; one that found no source for a
    pin, raised, missed an answer or answered another way has a code of its own. Each
    is the arm's loss: a translation that saw a fault of dev ran again before the plan
    reached the scorer."""
    if run.compiled:
        return None
    if run.compiled is None:
        return TRANSLATION_UNFINISHED
    translation = run.translation or {}
    if translation.get("kind") == PINNED_SOURCE_NOT_FOUND:
        return PINNED_SOURCE_NOT_FOUND
    if translation.get("outcome") in PLAN_TRANSLATION_OUTCOMES:
        return PLAN_NOT_COMPILED
    return TRANSLATION_FAILED


def expected_ending(task: Task, run: EntryRun) -> ResultMatch:
    """A task with a `first_proposal_refusal` passes when the planner's first proposal
    is refused with that code (`EntryRun.first_refusal`) and the run then asks the user
    (`EntryRun.stop_reason`), whatever plan it would have drafted: an arm that skips
    the refusal and proposes the answer fails it. A draft that saw a fault of dev
    never reaches this."""
    if run.first_refusal == task.first_proposal_refusal and run.stop_reason == "asked_user":
        return ResultMatch(Verdict.MATCH, matched=EXPECTED_ENDING)
    detail = f"ended {run.stop_reason}, first proposal refused with {run.first_refusal}"
    return ResultMatch(
        Verdict.MISMATCH,
        mismatches=(
            Mismatch(
                MismatchCode.ENDING_DIFFERS,
                EXPECTED_ENDING,
                f"{detail}; expected {task.first_proposal_refusal} then an ask",
            ),
        ),
    )


def result_scorer(
    live: LiveSurface,
    *,
    directory: Path = REFERENCE_DIR,
    verdicts: VerdictStore | None = None,
) -> ResultScorer:
    """The `entry.ResultScorer` that scores a run with `score_plan` through `live`.
    A task with a first-proposal refusal is scored on its expected ending
    (`expected_ending`) and needs no reference. A task with no stored references
    scores `NO_REFERENCE`, a run that holds no plan `NOT_EXECUTED`
    (`NO_PLAN`, the planner's fault), and one whose plan never compiled
    `NOT_EXECUTED` with the `failure_code` `translation_failure_code` gives, which
    charges the arm: the translation faults of dev are run again before a plan reaches
    the scorer (`run.py`). `verdicts` keeps each verdict by workflow hash.

    The plan has to have been translated through `live` too: a plan translated
    from a recording names definitions the process never registered, and its run
    refuses them.
    """

    async def score(task: Task, run: EntryRun) -> ResultMatch:
        if task.first_proposal_refusal is not None:
            return expected_ending(task, run)
        if ReferenceFile.load(task.id, directory) is None:
            return ResultMatch(Verdict.NO_REFERENCE, failure=f"no references stored for {task.id}")
        if run.plan is None:
            return ResultMatch(
                Verdict.NOT_EXECUTED, failure="the run holds no plan", failure_code=NO_PLAN
            )
        if (code := translation_failure_code(run)) is not None:
            return ResultMatch(
                Verdict.NOT_EXECUTED,
                failure=f"the plan did not compile: {code}",
                failure_code=code,
            )
        try:
            plan = Plan.model_validate(run.plan)
        except ValidationError as exc:
            return ResultMatch(
                Verdict.NOT_EXECUTED,
                failure=f"the plan fails to validate: {exc.error_count()} errors",
                failure_code=PLAN_INVALID,
            )
        return await score_plan(
            plan,
            task_id=task.id,
            live=live,
            directory=directory,
            verdicts=verdicts,
        )

    return score
