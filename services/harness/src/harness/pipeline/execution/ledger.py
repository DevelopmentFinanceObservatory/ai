"""The run ledger: one durable record per executed calculation.

`advance` is pure and has every rule for a change to a stored run. The idempotency key names the
work and the digest its content: the same key with another digest is a conflict, and a failed run
binds nothing, so its key admits a new run.

A run carried on after its seal seals again what its sources then have. Results are recorded only
after the seal, so nothing was published under the earlier one. Every field a release adds to a
stored record needs a default, so records other releases wrote still load.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Any, Literal, Protocol

from common.canonical import canonical_digest
from dfo_analysis_engine.spec.hashed_fields import revision_content
from pydantic import AfterValidator, BaseModel, Field, JsonValue

from harness.pipeline.execution.classify import ExecutorCode
from harness.pipeline.execution.outcomes import AnalysisWarning, ListLines, SummedRead
from harness.pipeline.surface.retrieved import RetrievedError, parse_retrieved
from harness.plan.terms.records import SpecId, StrictModel


class RunStatus(StrEnum):
    ADMITTED = "admitted"
    RUNNING = "running"
    PUBLISHING = "publishing"
    COMPLETED = "completed"
    PENDING = "pending"
    FAILED = "failed"


TERMINAL_STATUSES = frozenset({RunStatus.COMPLETED, RunStatus.FAILED})
UNFINISHED_STATUSES = frozenset({RunStatus.ADMITTED, RunStatus.RUNNING})

# How many times, and how long after its admission, an unfinished run is resumed before it fails.
MAX_PUBLICATION_RESUMES = 5
MAX_PENDING_AGE = timedelta(hours=24)

# How many turns carry a completed run on without delivering its result before no later turn does.
MAX_DELIVERY_ATTEMPTS = MAX_PUBLICATION_RESUMES


def _sorted_unique(sources: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(set(sources)))


class SourcePolicy(StrictModel):
    """Which source definitions a run may read, and which of their versions.

    `sources` are root `spec_` ids, held sorted and unique so two policies
    naming the same sources digest the same. `latest` lets retrieval resolve
    whatever version each source holds when it runs; the sealed manifest
    records the versions it found."""

    sources: Annotated[tuple[SpecId, ...], AfterValidator(_sorted_unique), Field(min_length=1)]
    version_policy: Literal["latest"] = "latest"


class PlanApproval(StrictModel):
    """A user's approval of one Plan revision, the authorisation every new run is
    admitted under."""

    kind: Literal["plan_approval"] = "plan_approval"
    source_policy: SourcePolicy
    expires_at: datetime
    plan_version: int
    approved_revision: str
    approver: str
    at: datetime


class ParameterOrigin(StrEnum):
    """Where a `RequestAuthorisation`'s recipe parameter came from: `recorded`
    when the harness checked it against what the conversation recorded,
    `model_stated` when it was the model's reading of the user's words."""

    RECORDED = "recorded"
    MODEL_STATED = "model_stated"


class RequestAuthorisation(StrictModel):
    """The harness's authorisation of a request to run one reviewed recipe
    without a plan. Stored runs carry it, so `RunRecord` reads it and a run
    admitted under it is carried on like any other (`harness.pipeline.execution.entry.resume_run`);
    `new_run` takes a `PlanApproval`, so no new run is admitted under it.
    `parameter_origins` names where each recipe parameter came from."""

    kind: Literal["request"] = "request"
    source_policy: SourcePolicy
    expires_at: datetime
    task: str
    recipe_id: str
    recipe_revision: str
    graph_digest: str
    limits: dict[str, int]
    parameter_origins: dict[str, ParameterOrigin]
    at: datetime


Authorisation = Annotated[PlanApproval | RequestAuthorisation, Field(discriminator="kind")]


class StepAttempt(StrictModel):
    """One dispatch of one step's tool, recorded before the call goes out.
    `attempt` counts from 1 per step."""

    step_id: str
    tool: str
    attempt: int
    at: datetime


class ManifestEntry(StrictModel):
    """One retrieved root input at the exact version the run read. One source
    may be read at several versions, by retrievals of different arguments."""

    spec_id: SpecId
    content_version: str = Field(pattern=r"^cv_[0-9a-f]{32}$")


class InputManifest(StrictModel):
    """The run's retrieved inputs, sealed before any derived step runs."""

    entries: tuple[ManifestEntry, ...]
    sealed_at: datetime


class ResultFrame(StrictModel):
    """One terminal frame a run produced: a version of a dataset (`spec_`), retrieved or
    computed, or a frame computed as version 1 does (`ops_`)."""

    spec_id: str = Field(pattern=r"^(?:spec|ops)_[0-9a-f]{32}$")
    content_version: str = Field(pattern=r"^(?:cv|ocv)_[0-9a-f]{32}$")


class Publication(StrEnum):
    """Where a terminal result stands on durable publication. A dataset's version
    (`spec_`), computed or not, needs none, since dfo-apis keeps it; an `ops_` frame is
    `required` until published with its replay recipe."""

    NOT_REQUIRED = "not_required"
    REQUIRED = "required"
    PUBLISHED = "published"


class TerminalResult(StrictModel):
    frame: ResultFrame
    publication: Publication
    replay_key: str | None = None


class PendingHold(StrictModel):
    """Why a run's publication is unfinished, and when a retry may succeed.
    `code` is the fault's code; `reason` its text, which stays in the ledger."""

    code: str = ExecutorCode.PUBLICATION_UNFINISHED.value
    reason: str
    retry_after_s: float | None = None


class RunFailure(StrictModel):
    code: str
    reason: str


class RunRecord(StrictModel):
    """Everything durable about one run. `submission_digest` is
    `submission_digest()` of the submission and source policy the run
    executes. `outcome` is what its computation came to, as the executor
    states it, recorded once with `Publishing` or `Fail`. `resumes` counts
    the times a started run was carried on (`Resume`): by a later turn
    (`harness.pipeline.execution.entry.resume_run`, which counts an `admitted` run as started),
    or by a caller taking over a `running` run. `delivered` says
    no later turn carries a completed run on: the conversation recorded the
    hand-back of its result, or `undelivered` reached the delivery bound
    (`Undelivered`). `undelivered` counts the turns that carried a completed
    run on without delivering its result. `stat_vars_summed` holds, by step
    id, the roots each step of `outcome` read summed, which a stored outcome
    leaves out (`harness.pipeline.execution.outcomes.summed_reads`), recorded with it, and
    `warnings`, by step id, the warnings each analysis step's answer raised
    (`harness.pipeline.execution.outcomes.step_warnings`), which it leaves out too.
    `list_lines` holds, by step id, the runs of list lines each step's digest declared
    (`harness.pipeline.execution.outcomes.step_list_lines`), which the outcome leaves
    out as well, and is stored only when a step declared them."""

    run_id: str
    idempotency_key: str
    submission_digest: str
    authorisation: Authorisation
    status: RunStatus
    admitted_at: datetime
    attempts: tuple[StepAttempt, ...] = ()
    manifest: InputManifest | None = None
    results: tuple[TerminalResult, ...] = ()
    pending: PendingHold | None = None
    failure: RunFailure | None = None
    outcome: JsonValue = None
    stat_vars_summed: dict[str, tuple[SummedRead, ...]] = Field(default_factory=dict)
    warnings: dict[str, tuple[AnalysisWarning, ...]] = Field(default_factory=dict)
    list_lines: dict[str, tuple[ListLines, ...]] = Field(
        default_factory=dict, exclude_if=lambda runs: not runs
    )
    resumes: int = 0
    delivered: bool = False
    undelivered: int = 0


def stored_run(raw: JsonValue) -> RunRecord:
    """The run record a store has as `raw`, ignoring keys this release does not know, at every
    level. Raises `pydantic.ValidationError` when it is still not a record this release reads.
    """
    return RunRecord.model_validate(raw, extra="ignore")


@dataclass(frozen=True)
class Start:
    """`admitted` to `running`, while the authorisation is still in force."""


@dataclass(frozen=True)
class Attempt:
    """Record one dispatch of `step_id`'s tool, before it goes out, while the authorisation is still
    in force.
    """

    step_id: str
    tool: str


@dataclass(frozen=True)
class Seal:
    """Seal the retrieved inputs, each a source the authorisation names or the sum or breakdown of
    one. Sealing other inputs, as a run carried on after its seal does, replaces them.
    `retrievals` are the `get_data` results they were read from, stored apart from the record.
    """

    entries: tuple[ManifestEntry, ...]
    retrievals: tuple[JsonValue, ...] = ()


@dataclass(frozen=True)
class Publishing:
    """`running` to `publishing`, once the run's inputs are sealed."""

    results: tuple[ResultFrame, ...]
    outcome: JsonValue = None
    stat_vars_summed: dict[str, tuple[SummedRead, ...]] = field(default_factory=dict)
    warnings: dict[str, tuple[AnalysisWarning, ...]] = field(default_factory=dict)
    list_lines: dict[str, tuple[ListLines, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class Published:
    """One derived terminal frame is published with its replay recipe."""

    frame: ResultFrame
    replay_key: str


@dataclass(frozen=True)
class Hold:
    """`publishing` to `pending`: a recoverable fault, `code`, left publication unfinished."""

    code: str
    reason: str
    retry_after_s: float | None = None


@dataclass(frozen=True)
class Resume:
    """A later turn carries an unfinished run on, counted in `resumes`. One resumed too often or
    admitted too long ago fails instead: `publication_abandoned` once its computation came to an
    outcome, `computation_abandoned` before.
    """


@dataclass(frozen=True)
class Complete:
    """`publishing` to `completed`, once no terminal result awaits publication."""


@dataclass(frozen=True)
class Fail:
    """Any unfinished run to `failed`. A run that already has an outcome keeps it, its reads, its
    warnings and its list lines.
    """

    code: str
    reason: str
    outcome: JsonValue = None
    stat_vars_summed: dict[str, tuple[SummedRead, ...]] = field(default_factory=dict)
    warnings: dict[str, tuple[AnalysisWarning, ...]] = field(default_factory=dict)
    list_lines: dict[str, tuple[ListLines, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class Delivered:
    """The conversation recorded the hand-back of a completed run's result. Until then the run is
    carried on, so a hand-back lost before it was recorded is made again.
    """


@dataclass(frozen=True)
class Undelivered:
    """A turn could not deliver a completed run's result. Past `MAX_DELIVERY_ATTEMPTS` or
    `MAX_PENDING_AGE` the run is recorded `delivered`, so no later turn carries it on.
    """


type RunChange = (
    Start
    | Attempt
    | Seal
    | Publishing
    | Published
    | Hold
    | Resume
    | Complete
    | Fail
    | Delivered
    | Undelivered
)


class RunLedgerError(Exception):
    """Base of every refusal the ledger raises. Nothing is written when one is raised."""


class IllegalTransitionError(RunLedgerError):
    def __init__(self, run: RunRecord, change: RunChange, why: str) -> None:
        super().__init__(
            f"run {run.run_id} is {run.status.value}; {type(change).__name__} refused: {why}"
        )
        self.run_id = run.run_id
        self.status = run.status


class IdempotencyConflictError(RunLedgerError):
    """The key already names a run of different work."""

    def __init__(self, existing: RunRecord, submitted_digest: str) -> None:
        super().__init__(
            f"idempotency key {existing.idempotency_key} already names run {existing.run_id} "
            f"of submission {existing.submission_digest}, not {submitted_digest}"
        )
        self.run_id = existing.run_id
        self.recorded_digest = existing.submission_digest
        self.submitted_digest = submitted_digest


class AuthorisationExpiredError(RunLedgerError):
    def __init__(self, expires_at: datetime) -> None:
        super().__init__(f"the authorisation expired at {expires_at.isoformat()}")
        self.expires_at = expires_at


class ManifestOutsideAuthorisationError(RunLedgerError):
    """The run read inputs its authorisation does not cover."""

    def __init__(self, run_id: str, reason: str) -> None:
        super().__init__(f"run {run_id}: {reason}")
        self.run_id = run_id


class RunNotFoundError(RunLedgerError):
    def __init__(self, run_id: str) -> None:
        super().__init__(f"no run {run_id} is recorded")
        self.run_id = run_id


class LedgerUnavailableError(Exception):
    """The ledger's store could not take a change to run `run_id`, which stands as last recorded for
    a later turn to carry on. `run_id` is `None` when the fault came at admission, so nothing was
    run. Not a `RunLedgerError`: the ledger refused nothing.
    """

    def __init__(self, run_id: str | None) -> None:
        if run_id is None:
            message = "the run could not be admitted; nothing was run"
        else:
            message = f"run {run_id}'s change could not be recorded; the run is unfinished"
        super().__init__(message)
        self.run_id = run_id


class NonFiniteJsonError(ValueError):
    """A NaN or infinity reached a JSON column write: a defect in whatever built the value, which
    retrying cannot help.
    """


@asynccontextmanager
async def store_faults(run_id: str | None) -> AsyncGenerator[None]:
    """Raise any exception but a `RunLedgerError` or a `NonFiniteJsonError` as
    `LedgerUnavailableError`, since it says nothing about the run.
    """
    try:
        yield
    except (RunLedgerError, NonFiniteJsonError):
        raise
    except Exception as exc:
        raise LedgerUnavailableError(run_id) from exc


async def record_change(ledger: RunLedger, run_id: str, change: RunChange) -> RunRecord:
    async with store_faults(run_id):
        return await ledger.record(run_id, change)


def idempotency_key(*, caller: str, conversation_id: str, task: str, generation: int = 0) -> str:
    """The key naming one piece of work for one caller in one conversation. An intentional refresh
    passes the next `generation`.
    """
    content = {
        "caller": caller,
        "conversation_id": conversation_id,
        "task": task,
        "generation": generation,
    }
    return f"rk_{canonical_digest(content)[:32]}"


def submission_content(submission: BaseModel) -> dict[str, Any]:
    """The canonical content of a run's submission, as stored and as digested.

    A release that adds a `HASHED_WHEN_SET` field does not write it while it has its default, so an
    earlier release still reads the stored form, and a key bound to the digest keeps naming the same
    run.
    """
    return revision_content(submission)


def submission_digest(*, submission: BaseModel, source_policy: SourcePolicy) -> str:
    content = {
        "submission": submission_content(submission),
        "source_policy": source_policy.model_dump(mode="json"),
    }
    return canonical_digest(content)


def new_run(
    *, idempotency_key: str, submission_digest: str, authorisation: PlanApproval, now: datetime
) -> RunRecord:
    return RunRecord(
        run_id=f"run_{uuid.uuid4().hex}",
        idempotency_key=idempotency_key,
        submission_digest=submission_digest,
        authorisation=authorisation,
        status=RunStatus.ADMITTED,
        admitted_at=now,
    )


@dataclass(frozen=True)
class Admission:
    """The run a submission executes under. `resumed` is true when its key already named this run,
    whatever its status.
    """

    run: RunRecord
    resumed: bool


def admit_against(existing: RunRecord | None, candidate: RunRecord, *, now: datetime) -> Admission:
    """Admit `candidate`, or `existing`, the run its key already names, unless that one failed.

    Raises `IdempotencyConflictError` when an unfailed `existing` ran a different submission, and
    `AuthorisationExpiredError` when a new run's authorisation is no longer in force.
    """
    if existing is not None and existing.status is not RunStatus.FAILED:
        if existing.submission_digest != candidate.submission_digest:
            raise IdempotencyConflictError(existing, candidate.submission_digest)
        return Admission(run=existing, resumed=True)
    _require_in_force(candidate.authorisation, now)
    return Admission(run=candidate, resumed=False)


def _require_in_force(authorisation: Authorisation, now: datetime) -> None:
    if now >= authorisation.expires_at:
        raise AuthorisationExpiredError(authorisation.expires_at)


def _require_status(run: RunRecord, change: RunChange, *allowed: RunStatus) -> None:
    if run.status not in allowed:
        wanted = " or ".join(status.value for status in allowed)
        raise IllegalTransitionError(run, change, f"it needs a run that is {wanted}")


def _authorised(policy: SourcePolicy, retrievals: tuple[JsonValue, ...]) -> set[str]:
    """The datasets `policy` lets a run read: its sources, and the sum or breakdown of one that
    `retrievals` has, since dfo-apis stores each as a dataset of its own. The evidence check,
    before the seal, says whether the plan asked for that sum.
    """
    named = set(policy.sources)
    sums: set[str] = set()
    for result in retrievals:
        try:
            read = parse_retrieved(result) if isinstance(result, Mapping) else None
        except RetrievedError:
            continue
        if read is None or read.derived is None:
            continue
        summed = read.derived.summed
        if summed is not None and summed.spec_id in named:
            sums.add(read.version.dataset.id)
    return named | sums


def _sealed(run: RunRecord, change: Seal, now: datetime) -> RunRecord:
    entries = tuple(sorted(set(change.entries), key=lambda e: (e.spec_id, e.content_version)))
    if run.manifest is not None and run.manifest.entries == entries:
        return run
    _require_in_force(run.authorisation, now)
    if not entries:
        raise ManifestOutsideAuthorisationError(run.run_id, "a manifest names at least one input")
    authorised = _authorised(run.authorisation.source_policy, change.retrievals)
    outside = sorted({entry.spec_id for entry in entries} - authorised)
    if outside:
        raise ManifestOutsideAuthorisationError(
            run.run_id, f"inputs the authorisation does not name: {', '.join(outside)}"
        )
    return run.model_copy(update={"manifest": InputManifest(entries=entries, sealed_at=now)})


def _with_results(run: RunRecord, change: Publishing) -> RunRecord:
    if run.manifest is None:
        raise IllegalTransitionError(run, change, "its inputs are not sealed")
    frames = list(dict.fromkeys(change.results))
    if not frames:
        raise IllegalTransitionError(run, change, "a run publishes at least one terminal result")
    results = tuple(
        TerminalResult(
            frame=frame,
            publication=(
                Publication.REQUIRED
                if frame.spec_id.startswith("ops_")
                else Publication.NOT_REQUIRED
            ),
        )
        for frame in frames
    )
    return run.model_copy(
        update={
            "status": RunStatus.PUBLISHING,
            "results": results,
            "outcome": change.outcome,
            "stat_vars_summed": change.stat_vars_summed,
            "warnings": change.warnings,
            "list_lines": change.list_lines,
        }
    )


def _published(run: RunRecord, change: Published) -> RunRecord:
    for index, result in enumerate(run.results):
        if result.frame != change.frame:
            continue
        if result.publication is Publication.NOT_REQUIRED:
            raise IllegalTransitionError(run, change, "a root frame needs no publication")
        if result.publication is Publication.PUBLISHED:
            if result.replay_key != change.replay_key:
                raise IllegalTransitionError(
                    run, change, "it is already published under another key"
                )
            return run
        published = result.model_copy(
            update={"publication": Publication.PUBLISHED, "replay_key": change.replay_key}
        )
        results = (*run.results[:index], published, *run.results[index + 1 :])
        return run.model_copy(update={"results": results})
    raise IllegalTransitionError(run, change, f"{change.frame.spec_id} is not one of its results")


def _awaiting_publication(run: RunRecord) -> int:
    return sum(result.publication is Publication.REQUIRED for result in run.results)


_UNFINISHED_PUBLICATION = frozenset({RunStatus.PUBLISHING, RunStatus.PENDING})


def _resumed(run: RunRecord, now: datetime) -> RunRecord:
    if run.resumes >= MAX_PUBLICATION_RESUMES:
        why = f"after {run.resumes} resumptions"
    elif now - run.admitted_at >= MAX_PENDING_AGE:
        why = f"{MAX_PENDING_AGE} after it was admitted"
    else:
        status = RunStatus.PUBLISHING if run.status is RunStatus.PENDING else run.status
        return run.model_copy(
            update={"status": status, "pending": None, "resumes": run.resumes + 1}
        )
    code = (
        ExecutorCode.PUBLICATION_ABANDONED
        if run.status in _UNFINISHED_PUBLICATION
        else ExecutorCode.COMPUTATION_ABANDONED
    )
    failure = RunFailure(code=code.value, reason=f"the run was still unfinished {why}")
    return run.model_copy(update={"status": RunStatus.FAILED, "failure": failure, "pending": None})


def _undelivered(run: RunRecord, now: datetime) -> RunRecord:
    if run.delivered:
        return run
    undelivered = run.undelivered + 1
    given_up = undelivered >= MAX_DELIVERY_ATTEMPTS or now - run.admitted_at >= MAX_PENDING_AGE
    return run.model_copy(update={"undelivered": undelivered, "delivered": given_up})


def advance(run: RunRecord, change: RunChange, *, now: datetime) -> RunRecord:  # noqa: PLR0911 -- one return per change kind
    """`run` with `change` applied, or `run` itself when the change is already recorded. Raises a
    `RunLedgerError` when the change is not legal for the run as it stands.
    """
    if run.status in TERMINAL_STATUSES and not isinstance(change, Delivered | Undelivered):
        raise IllegalTransitionError(run, change, "the run has finished")
    match change:
        case Start():
            _require_status(run, change, RunStatus.ADMITTED)
            _require_in_force(run.authorisation, now)
            return run.model_copy(update={"status": RunStatus.RUNNING})
        case Attempt(step_id=step_id, tool=tool):
            _require_status(run, change, RunStatus.RUNNING)
            _require_in_force(run.authorisation, now)
            number = 1 + sum(attempt.step_id == step_id for attempt in run.attempts)
            attempt = StepAttempt(step_id=step_id, tool=tool, attempt=number, at=now)
            return run.model_copy(update={"attempts": (*run.attempts, attempt)})
        case Seal():
            _require_status(run, change, RunStatus.RUNNING)
            return _sealed(run, change, now)
        case Publishing():
            _require_status(run, change, RunStatus.RUNNING)
            return _with_results(run, change)
        case Published():
            _require_status(run, change, RunStatus.PUBLISHING)
            return _published(run, change)
        case Hold(code=code, reason=reason, retry_after_s=retry_after_s):
            _require_status(run, change, RunStatus.PUBLISHING)
            if not _awaiting_publication(run):
                raise IllegalTransitionError(run, change, "every result is already published")
            hold = PendingHold(code=code, reason=reason, retry_after_s=retry_after_s)
            return run.model_copy(update={"status": RunStatus.PENDING, "pending": hold})
        case Resume():
            return _resumed(run, now)
        case Complete():
            _require_status(run, change, RunStatus.PUBLISHING)
            if waiting := _awaiting_publication(run):
                raise IllegalTransitionError(run, change, f"{waiting} result(s) await publication")
            return run.model_copy(update={"status": RunStatus.COMPLETED})
        case Fail(
            code=code,
            reason=reason,
            outcome=outcome,
            stat_vars_summed=reads,
            warnings=warnings,
            list_lines=list_lines,
        ):
            failure = RunFailure(code=code, reason=reason)
            kept = run.outcome is not None
            return run.model_copy(
                update={
                    "status": RunStatus.FAILED,
                    "failure": failure,
                    "outcome": run.outcome if kept else outcome,
                    "stat_vars_summed": run.stat_vars_summed if kept else reads,
                    "warnings": run.warnings if kept else warnings,
                    "list_lines": run.list_lines if kept else list_lines,
                    "pending": None,
                }
            )
        case Delivered():
            _require_status(run, change, RunStatus.COMPLETED)
            return run if run.delivered else run.model_copy(update={"delivered": True})
        case Undelivered():
            _require_status(run, change, RunStatus.COMPLETED)
            return _undelivered(run, now)


class RunLedger(Protocol):
    """Where runs are kept. Every method that writes raises before writing anything when its change
    is refused.
    """

    async def admit(self, candidate: RunRecord, *, submission: JsonValue) -> Admission:
        """Store `candidate`, and `submission` beside it, unless its key already names a run."""
        ...

    async def get(self, run_id: str) -> RunRecord | None: ...

    async def submission(self, run_id: str) -> JsonValue: ...

    async def retrievals(self, run_id: str) -> JsonValue:
        """The `get_data` results the run sealed its inputs from, or `None` when its inputs are not
        sealed.
        """
        ...

    async def store_plan(self, revision: str, plan: JsonValue) -> None:
        """Store the plan that compiled the work `revision` names, unless one is stored already. The
        caller writes it before the run is admitted.
        """
        ...

    async def plan(self, revision: str) -> JsonValue: ...

    async def unfinished(self) -> tuple[RunRecord, ...]:
        """Every run a later turn carries on. A stored run this release cannot read is recorded
        failed and left out.
        """
        ...

    async def record(self, run_id: str, change: RunChange) -> RunRecord:
        """Apply `change` to the stored run and return the result. Raises `RunNotFoundError` when
        there is none.
        """
        ...


def carried_on(run: RunRecord) -> bool:
    if run.status is RunStatus.COMPLETED:
        return not run.delivered
    return run.status is not RunStatus.FAILED


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass
class _Book:
    runs: dict[str, RunRecord] = field(default_factory=dict)
    by_key: dict[str, str] = field(default_factory=dict)
    submissions: dict[str, JsonValue] = field(default_factory=dict)
    retrievals: dict[str, JsonValue] = field(default_factory=dict)
    plans: dict[str, JsonValue] = field(default_factory=dict)


class InMemoryRunLedger:
    """A `RunLedger` in this process. `scope` names the conversation each call belongs to, so one
    never sees or carries on another's runs. With no `scope`, every call shares one.
    """

    def __init__(
        self, *, clock: Callable[[], datetime] = _utc_now, scope: Callable[[], str] = lambda: ""
    ) -> None:
        self._clock = clock
        self._scope = scope
        self._books: defaultdict[str, _Book] = defaultdict(_Book)

    def _book(self) -> _Book:
        return self._books[self._scope()]

    async def admit(self, candidate: RunRecord, *, submission: JsonValue) -> Admission:
        book = self._book()
        existing_id = book.by_key.get(candidate.idempotency_key)
        existing = book.runs[existing_id] if existing_id is not None else None
        admission = admit_against(existing, candidate, now=self._clock())
        if not admission.resumed:
            book.runs[candidate.run_id] = candidate
            book.by_key[candidate.idempotency_key] = candidate.run_id
            book.submissions[candidate.run_id] = submission
        return admission

    async def get(self, run_id: str) -> RunRecord | None:
        return self._book().runs.get(run_id)

    async def submission(self, run_id: str) -> JsonValue:
        return self._book().submissions.get(run_id)

    async def retrievals(self, run_id: str) -> JsonValue:
        return self._book().retrievals.get(run_id)

    async def store_plan(self, revision: str, plan: JsonValue) -> None:
        self._book().plans.setdefault(revision, plan)

    async def plan(self, revision: str) -> JsonValue:
        return self._book().plans.get(revision)

    async def unfinished(self) -> tuple[RunRecord, ...]:
        return tuple(run for run in self._book().runs.values() if carried_on(run))

    async def record(self, run_id: str, change: RunChange) -> RunRecord:
        book = self._book()
        run = book.runs.get(run_id)
        if run is None:
            raise RunNotFoundError(run_id)
        advanced = advance(run, change, now=self._clock())
        if isinstance(change, Seal) and advanced.manifest != run.manifest:
            book.retrievals[run_id] = list(change.retrievals)
        book.runs[run_id] = advanced
        return advanced
