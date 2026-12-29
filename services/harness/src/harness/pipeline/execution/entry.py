"""The run entry points: `execute_authorised`, `execute_approved_plan`, `resume_run` and `read_anchors`."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from common.materialisation.frame_ref import FrameRef
from common.mcp.refusal import render_validation_errors_without_input
from pydantic import ValidationError

from harness.pipeline.execution.classify import ExecutorCode, Jitter
from harness.pipeline.execution.completion import (
    ResultPublisher,
    publish_results,
    published_answers,
)
from harness.pipeline.execution.ledger import (
    TERMINAL_STATUSES,
    UNFINISHED_STATUSES,
    AuthorisationExpiredError,
    Fail,
    InMemoryRunLedger,
    LedgerUnavailableError,
    PlanApproval,
    Publishing,
    ResultFrame,
    Resume,
    RunLedger,
    RunNotFoundError,
    RunRecord,
    RunStatus,
    Start,
    idempotency_key,
    new_run,
    record_change,
    store_faults,
    submission_content,
    submission_digest,
)
from harness.pipeline.execution.outcomes import (
    Accepted,
    MethodChoiceNeeded,
    RediscoveryNeeded,
    RefusalKind,
    Refused,
    RunOutcome,
    outcome_from_json,
    step_list_lines,
    step_warnings,
    summed_reads,
    with_step_list_lines,
    with_step_warnings,
    with_summed_reads,
)
from harness.pipeline.execution.records import (
    AnchorRead,
    CancelEndsRun,
    FetchSeriesStats,
    HeldAnchor,
    LabelRefs,
    Runtime,
    Sleep,
    StepEndedCallback,
    StepProgressCallback,
    Stop,
    Stopped,
    Submission,
)
from harness.pipeline.execution.run import Run
from harness.pipeline.execution.statistics import (
    default_fetch_series_stats,
    default_label_refs,
    every_cancel_ends_run,
    no_label_refs,
)
from harness.pipeline.surface.capabilities import CAPABILITIES, ToolCapability
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan, plan_revision, requirements_as_read
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.terms.workflow import Workflow

logger = logging.getLogger(__name__)

# How long a user's approval of a plan revision authorises the run it starts
# to dispatch work. A run admitted under it may finish publication later.
PLAN_APPROVAL_TTL = timedelta(hours=24)


async def execute_authorised(
    submission: Submission,
    *,
    authorisation: PlanApproval,
    idempotency_key: str,
    ledger: RunLedger,
    surface: ToolSurface,
    publisher: ResultPublisher | None,
    capabilities: Sequence[ToolCapability] = CAPABILITIES,
    sleep: Sleep = asyncio.sleep,
    jitter: Jitter = random.uniform,
    max_concurrent_steps: int = 4,
    fetch_series_stats: FetchSeriesStats = default_fetch_series_stats,
    label_refs: LabelRefs = default_label_refs,
    on_progress: StepProgressCallback | None = None,
    on_step_ended: StepEndedCallback | None = None,
    cancel_ends_run: CancelEndsRun = every_cancel_ends_run,
) -> RunOutcome:
    """Run `submission` under `authorisation`, a plan's approval, as one run of `ledger`.

    The run is admitted before anything is dispatched, under `idempotency_key`
    and the digest of `submission` and the approval's source policy
    (`harness.pipeline.execution.ledger`). A key that already names a run of the same submission
    carries that run on: one whose computation finished returns the outcome it
    recorded and only resumes publication, and one that was still computing
    runs its workflow again, the tools answering what the store already
    holds. A run the key names that is still `admitted`, as the studio
    admits one with the plan's approval, starts here and counts no resume
    (`RunRecord.resumes`). A key whose run failed admits a new run of the work. Every tool call
    is recorded as an attempt before it goes out, and the retrieved inputs are
    sealed, and checked against the authorisation's sources, before the first
    derived step. An accepted run then publishes each derived terminal frame
    with its replay recipe through `publisher`
    (`harness.pipeline.execution.completion.publish_results`). A stopped one
    publishes the derived answers that stand and is recorded failed, so its key
    admits a new run.

    `sleep`, `jitter`, `max_concurrent_steps`, `fetch_series_stats`,
    `label_refs`, `on_progress`, `on_step_ended` and `cancel_ends_run` are
    `execute_approved_plan`'s own. With no `publisher`, a run with a derived
    result stays `publishing`.

    `authorisation` must approve the work `submission` is: its approved
    revision is the `revision` of `submission`. One that names other work admits no run.

    Returns:
        The run's outcome, carrying its `run_id`, or a `Refused` with none:
        `AUTHORISATION_MISMATCH` when `authorisation` names other work, and
        `AUTHORISATION_EXPIRED` when a new run's authorisation has expired.
        The run's standing (`completed`, `pending`, `failed`) is the ledger's:
        `ledger.get(outcome.run_id)`.

    Raises:
        IdempotencyConflictError: `idempotency_key` names a run of other work.
        LedgerUnavailableError: the ledger's store could not admit the run, and
            nothing was run (`run_id` `None`), or could not record its progress,
            and the run is left unfinished for a later turn to carry on
            (`harness.graph.nodes.resume`).
        RunAbandonedError: a defect stopped the run's computation; the run is
            recorded failed.
    """
    runtime = Runtime(
        surface=surface,
        capabilities=capabilities,
        sleep=sleep,
        jitter=jitter,
        max_concurrent_steps=max_concurrent_steps,
        fetch_series_stats=fetch_series_stats,
        label_refs=label_refs,
        on_progress=on_progress,
        on_step_ended=on_step_ended,
        publisher=publisher,
        cancel_ends_run=cancel_ends_run,
    )
    if (authorised := authorisation.approved_revision) != submission.revision:
        return Refused(
            revision=submission.revision,
            refusal=RefusalKind.AUTHORISATION_MISMATCH,
            detail=f"the authorisation names work {authorised}, not {submission.revision}",
        )
    candidate = run_candidate(
        submission,
        authorisation=authorisation,
        idempotency_key=idempotency_key,
        now=datetime.now(UTC),
    )
    try:
        async with store_faults(None):
            admission = await ledger.admit(candidate, submission=submission_content(submission))
    except AuthorisationExpiredError as exc:
        return Refused(
            revision=submission.revision, refusal=RefusalKind.AUTHORISATION_EXPIRED, detail=str(exc)
        )
    # A run its key names that is still `admitted` was never computed, so
    # computing it here starts it and counts no resume.
    resumed = admission.resumed and admission.run.status is not RunStatus.ADMITTED
    return await _carry_out(
        admission.run, submission, ledger=ledger, runtime=runtime, resumed=resumed
    )


def run_candidate(
    submission: Submission, *, authorisation: PlanApproval, idempotency_key: str, now: datetime
) -> RunRecord:
    """The `admitted` run `execute_authorised` asks its ledger to admit for
    `submission` under `authorisation` and `idempotency_key`, minted at
    `now`: its digest covers the submission and the approval's source
    policy (`submission_digest`), so any caller admitting the same work
    under the same key binds the same run."""
    return new_run(
        idempotency_key=idempotency_key,
        submission_digest=submission_digest(
            submission=submission, source_policy=authorisation.source_policy
        ),
        authorisation=authorisation,
        now=now,
    )


class UnreadableRunError(Exception):
    """A run's stored submission is missing or is not one this release reads."""


class RunAbandonedError(Exception):
    """A defect stopped the computation of admitted run `run_id`, which is
    recorded failed (`internal_error`). The defect is the `__cause__`."""

    def __init__(self, run_id: str) -> None:
        super().__init__(f"run {run_id} was recorded failed when a defect stopped it")
        self.run_id = run_id


async def load_submission(ledger: RunLedger, run_id: str) -> Submission:
    """The submission stored with run `run_id` of `ledger`.

    Raises:
        UnreadableRunError: `ledger` holds none for the run, or one this
            release cannot read.
        LedgerUnavailableError: the ledger's store could not be read.
    """
    async with store_faults(run_id):
        raw = await ledger.submission(run_id)
    if raw is None:
        raise UnreadableRunError(f"run {run_id} has no stored submission to carry on from")
    try:
        return Submission.model_validate(raw)
    except ValidationError as exc:
        fields = render_validation_errors_without_input(exc, Submission)
        raise UnreadableRunError(
            f"run {run_id}'s stored submission is unreadable: {fields}"
        ) from None


async def resume_run(
    run: RunRecord,
    submission: Submission,
    *,
    ledger: RunLedger,
    surface: ToolSurface,
    publisher: ResultPublisher | None,
    capabilities: Sequence[ToolCapability] = CAPABILITIES,
    sleep: Sleep = asyncio.sleep,
    jitter: Jitter = random.uniform,
    max_concurrent_steps: int = 4,
    fetch_series_stats: FetchSeriesStats = default_fetch_series_stats,
    label_refs: LabelRefs = default_label_refs,
    on_step_ended: StepEndedCallback | None = None,
    cancel_ends_run: CancelEndsRun = every_cancel_ends_run,
) -> RunOutcome:
    """Carry an unfinished `run` of `ledger` on from `submission`, the one
    stored with it (`load_submission`), as `execute_authorised` carries on a
    run its key already names. A later turn's carry-on: it counts a resume
    for any unfinished run, an `admitted` one included, so a run whose start
    keeps failing meets `MAX_PUBLICATION_RESUMES`. `on_step_ended` is
    `execute_approved_plan`'s; no progress is reported. Raises as
    `execute_authorised` does."""
    runtime = Runtime(
        surface=surface,
        capabilities=capabilities,
        sleep=sleep,
        jitter=jitter,
        max_concurrent_steps=max_concurrent_steps,
        fetch_series_stats=fetch_series_stats,
        label_refs=label_refs,
        on_progress=None,
        on_step_ended=on_step_ended,
        publisher=publisher,
        cancel_ends_run=cancel_ends_run,
    )
    return await _carry_out(run, submission, ledger=ledger, runtime=runtime, resumed=True)


# The runs this process is carrying out, by run id, each to the outcome it
# will come to. A second submission of a run's work in flight here, as two
# identical tool calls of one model response are, awaits that outcome.
_IN_FLIGHT: dict[str, asyncio.Future[RunOutcome]] = {}


async def _carry_out(
    run: RunRecord,
    submission: Submission,
    *,
    ledger: RunLedger,
    runtime: Runtime,
    resumed: bool,
) -> RunOutcome:
    """Take `run` to its outcome, or, when this process is already carrying
    it out, wait for that outcome without driving the run a second time. The
    driver starts from the ledger's current record, since `run` may be a
    snapshot taken before an earlier driver finished. `resumed` says driving
    `run` carries on a started run and counts a resume (`_compute`): a later
    turn's `resume_run`, which counts an `admitted` run as started, or a
    submission whose key names a run past `admitted`. A run still
    `admitted` that its own submission finds is started, not resumed.

    A waiter cancelled leaves the run going on for the caller driving it. A
    driver cancelled before its computation finished fails the run
    (`_abandoned`) when its `cancel_ends_run` says the cancellation ends the
    run, whether or not another caller waits on it, and each waiter then
    takes the run from the ledger as a driver would: a run failed with no
    outcome answers `RUN_ABANDONED`, and one the driver left unfinished, by a
    cancellation that does not end the run or one after its computation
    finished, is carried on by the waiter."""
    while (in_flight := _IN_FLIGHT.get(run.run_id)) is not None:
        await asyncio.wait((in_flight,))
        if not in_flight.cancelled():
            return in_flight.result()
    outcome: asyncio.Future[RunOutcome] = asyncio.get_running_loop().create_future()
    _IN_FLIGHT[run.run_id] = outcome
    try:
        result = await _drive(
            run.run_id, submission, ledger=ledger, runtime=runtime, resumed=resumed
        )
    except asyncio.CancelledError:
        outcome.cancel()
        raise
    except BaseException as exc:
        outcome.set_exception(exc)
        outcome.exception()  # the driving caller raises it; a waiter need not exist
        raise
    else:
        outcome.set_result(result)
        return result
    finally:
        del _IN_FLIGHT[run.run_id]


async def _drive(
    run_id: str,
    submission: Submission,
    *,
    ledger: RunLedger,
    runtime: Runtime,
    resumed: bool,
) -> RunOutcome:
    """Take run `run_id` from where the ledger holds it to its outcome:
    compute it (`_compute`), then publish its results.

    Raises:
        LedgerUnavailableError: the ledger's store could not record the run's
            progress; the run is left unfinished.
        RunAbandonedError: a defect stopped the computation, among them a
            `CancelledError` that reached this task while nobody cancelled
            it, as a tool client's cancel scope can leak one from a step;
            the run is recorded failed (`internal_error`).

    A cancellation of this task before the run's computation finished, at
    any point from the ledger read to the record of its outcome, records the
    run failed (`cancelled`) when `runtime.cancel_ends_run` says it ends the
    run, and otherwise leaves it unfinished for a later turn to carry on
    (`harness.graph.nodes.resume`).
    """
    try:
        to_publish, outcome = await _compute(
            run_id, submission, ledger=ledger, runtime=runtime, resumed=resumed
        )
    except asyncio.CancelledError as exc:
        task = asyncio.current_task()
        if task is not None and task.cancelling() > 0:
            if runtime.cancel_ends_run():
                await _abandoned(
                    run_id,
                    ExecutorCode.CANCELLED,
                    "the turn running it was cancelled",
                    ledger=ledger,
                )
            raise
        await _abandoned(run_id, ExecutorCode.INTERNAL_ERROR, _defect(exc), ledger=ledger)
        raise RunAbandonedError(run_id) from exc
    if to_publish is not None:
        await publish_results(
            to_publish,
            ledger=ledger,
            publisher=runtime.publisher,
            sleep=runtime.sleep,
            jitter=runtime.jitter,
        )
    return outcome


async def _compute(
    run_id: str,
    submission: Submission,
    *,
    ledger: RunLedger,
    runtime: Runtime,
    resumed: bool,
) -> tuple[RunRecord | None, RunOutcome]:
    """Run `run_id`'s computation from where the ledger holds it, returning
    the run when it still has results to publish, and its outcome.

    An unfinished run is first recorded carried on (`Resume`), which fails
    one resumed too often or too old, when it was admitted before
    (`resumed`) or is already `running`: a caller that finds it running
    took it over from a driver whose cancellation left it unfinished. A run
    that already came to an outcome returns it, and one failed before it
    came to any answers `RUN_ABANDONED`.

    Raises:
        RunNotFoundError: the ledger holds no run `run_id`.
        LedgerUnavailableError: as `_drive`.
        RunAbandonedError: a defect raised by the computation, recorded
            failed (`internal_error`).
    """
    async with store_faults(run_id):
        run = await ledger.get(run_id)
    if run is None:
        raise RunNotFoundError(run_id)
    if run.status not in TERMINAL_STATUSES and (resumed or run.status is RunStatus.RUNNING):
        run = await record_change(ledger, run_id, Resume())
    if run.outcome is not None:
        publishing = run.status in (RunStatus.PUBLISHING, RunStatus.PENDING)
        return (run if publishing else None), _recorded_outcome(run, workflow=submission.workflow)
    if run.status is RunStatus.FAILED:
        assert run.failure is not None, "a failed run records its failure"
        return None, Refused(
            revision=submission.revision,
            run_id=run_id,
            refusal=RefusalKind.RUN_ABANDONED,
            detail=f"the run failed before it came to an outcome: {run.failure.reason}",
        )
    if run.status is RunStatus.ADMITTED:
        try:
            run = await record_change(ledger, run_id, Start())
        except AuthorisationExpiredError as exc:
            return None, await _failed(
                Refused(
                    revision=submission.revision,
                    run_id=run_id,
                    refusal=RefusalKind.AUTHORISATION_EXPIRED,
                    detail=str(exc),
                ),
                ledger=ledger,
            )
    try:
        outcome = await _run_workflow(submission, run_id=run_id, ledger=ledger, runtime=runtime)
    except (LedgerUnavailableError, asyncio.CancelledError):
        raise
    except BaseException as exc:
        await _abandoned(run_id, ExecutorCode.INTERNAL_ERROR, _defect(exc), ledger=ledger)
        if isinstance(exc, Exception):
            raise RunAbandonedError(run_id) from exc
        raise
    if not isinstance(outcome, Accepted):
        return None, await _failed(await _with_shown_answers(outcome, runtime), ledger=ledger)
    results = tuple(
        ResultFrame(spec_id=frame.spec_id, content_version=frame.content_version)
        for frame in outcome.results.values()
    )
    run = await record_change(
        ledger,
        run_id,
        Publishing(
            results,
            outcome=outcome.model_dump(mode="json"),
            stat_vars_summed=summed_reads(outcome),
            warnings=step_warnings(outcome),
            list_lines=step_list_lines(outcome),
        ),
    )
    return run, outcome


def _recorded_outcome(run: RunRecord, *, workflow: Workflow) -> RunOutcome:
    """The outcome `run` holds, with the roots its steps read summed
    (`RunRecord.stat_vars_summed`), the warnings they raised
    (`RunRecord.warnings`) and the list lines their digests declared
    (`RunRecord.list_lines`), its frames by terminal step in
    `workflow`'s terminal order, the order the run produced them in. A store
    may hand a JSON object back in another key order (Postgres `jsonb` does)."""

    def ordered(frames: Mapping[str, FrameRef]) -> dict[str, FrameRef]:
        return {step: frames[step] for step in workflow.terminal_steps if step in frames}

    outcome = with_step_list_lines(
        with_step_warnings(
            with_summed_reads(outcome_from_json(run.outcome), run.stat_vars_summed),
            run.warnings,
        ),
        run.list_lines,
    )
    if isinstance(outcome, Accepted):
        return outcome.model_copy(update={"results": ordered(outcome.results)})
    also_stopped = tuple(
        stop.model_copy(update={"answers": ordered(stop.answers)}) for stop in outcome.also_stopped
    )
    return outcome.model_copy(
        update={"answers": ordered(outcome.answers), "also_stopped": also_stopped}
    )


async def _abandoned(run_id: str, code: str, reason: str, *, ledger: RunLedger) -> None:
    """Record run `run_id` failed under `code` for `reason` when its
    computation is unfinished (`admitted` or `running`): a cancellation that
    ends the run (`CancelEndsRun`), or a defect raised. A run whose
    computation already finished keeps its outcome for the next turn to
    publish. A process that died mid-run, a cancellation that does not end
    the run, or a ledger that could not record the run's progress
    (`LedgerUnavailableError`, which `_drive` never passes here) leaves a run
    unfinished for the next turn to carry on; a failed run is never carried
    on, and submitting its work again admits a new run. A read or write that
    fails here is logged, so the caller's exception still propagates."""
    try:
        run = await ledger.get(run_id)
        if run is not None and run.status in UNFINISHED_STATUSES:
            await ledger.record(run_id, Fail(code, reason))
    except Exception:
        logger.exception("executor: could not record run %s as %s", run_id, code)


def _defect(exc: BaseException) -> str:
    """The failure reason a run records for defect `exc`."""
    return f"{type(exc).__name__}: {exc}"


async def _with_shown_answers(outcome: Stop, runtime: Runtime) -> Stop:
    """`outcome` and each of its `also_stopped`, their `answers` the ones that
    may be shown (`harness.pipeline.execution.completion.published_answers`)."""
    shown = await published_answers(
        outcome.answers, publisher=runtime.publisher, sleep=runtime.sleep, jitter=runtime.jitter
    )
    return outcome.model_copy(
        update={
            "answers": shown,
            "also_stopped": tuple(
                stop.model_copy(update={"answers": shown}) for stop in outcome.also_stopped
            ),
        }
    )


async def _failed(outcome: Stop, *, ledger: RunLedger) -> RunOutcome:
    """Record `outcome`'s run failed under the outcome's own code, and return it."""
    assert outcome.run_id is not None
    if isinstance(outcome, Refused):
        code, reason = outcome.refusal.value, outcome.detail
    else:
        code, reason = outcome.kind, outcome.refusal.message or outcome.refusal.code
    await record_change(
        ledger,
        outcome.run_id,
        Fail(
            code,
            reason,
            outcome=outcome.model_dump(mode="json"),
            stat_vars_summed=summed_reads(outcome),
            warnings=step_warnings(outcome),
            list_lines=step_list_lines(outcome),
        ),
    )
    return outcome


@dataclass(frozen=True, kw_only=True)
class ApprovedWork:
    """What an approved plan runs as: the plan `running`, its `submission`,
    the `authorisation` its approval grants and the run's `idempotency_key`."""

    running: Plan
    submission: Submission
    authorisation: PlanApproval
    idempotency_key: str


@dataclass(frozen=True, kw_only=True)
class UnrunnablePlan:
    """An approved plan `approved_work` finds nothing to run for: the `plan`
    as its rules leave it and the `refused` outcome it answers with."""

    plan: Plan
    refused: Refused


def approved_work(
    plan: Plan, *, approver: str, conversation_id: str
) -> ApprovedWork | UnrunnablePlan:
    """The work approved `plan` runs as under `execute_approved_plan`'s rules,
    or the `UnrunnablePlan` it cannot run as: `NOT_APPROVED` for a plan that
    is not `APPROVED`, carries no workflow, or whose approval cannot be
    stated (a workflow that retrieves no source), `STALE_REVISION` for one whose
    content no longer hashes to its approved revision, and
    `AUTHORISATION_EXPIRED`, the plan failed, for one with no approval time.
    Its authorisation is a `PlanApproval` of the approved revision by
    `approver` over every source the workflow retrieves, in force for
    `PLAN_APPROVAL_TTL` from `approved_at`; its key names the approved
    revision for `approver` in `conversation_id`. Pure: it reads and writes
    no ledger, so the studio's interrupt route admits the same run in the
    save that records the approval, and `execute_approved_plan` then
    carries that run on. It raises nothing."""
    if plan.status is not PlanStatus.APPROVED:
        return UnrunnablePlan(
            plan=plan,
            refused=Refused(
                revision=plan_revision(plan),
                refusal=RefusalKind.NOT_APPROVED,
                detail=f"this plan is {plan.status.value}, not approved; nothing runs",
            ),
        )
    if plan.workflow is None:
        return UnrunnablePlan(
            plan=plan,
            refused=Refused(
                revision=plan_revision(plan),
                refusal=RefusalKind.NOT_APPROVED,
                detail="this plan carries no workflow; nothing runs",
            ),
        )
    try:
        running = plan.start_execution()
    except ValueError as exc:
        # Approved as different content: nothing runs.
        return UnrunnablePlan(
            plan=plan,
            refused=Refused(
                revision=plan_revision(plan), refusal=RefusalKind.STALE_REVISION, detail=str(exc)
            ),
        )
    assert running.workflow is not None  # checked on `plan` above
    # `start_execution` refuses a plan whose content does not hash to it.
    assert running.approved_revision is not None
    if running.approved_at is None:
        return UnrunnablePlan(
            plan=running.fail(),
            refused=Refused(
                revision=plan_revision(running),
                refusal=RefusalKind.AUTHORISATION_EXPIRED,
                detail="this plan carries no approval time, so it needs approving again",
            ),
        )
    # The plan validated its own workflow and requirements.
    submission = Submission.model_construct(
        revision=plan_revision(running),
        workflow=running.workflow,
        requirements=tuple(
            r for r in requirements_as_read(running).values() if isinstance(r, DatasetRequirement)
        ),
    )
    try:
        authorisation = PlanApproval(
            source_policy=submission.source_policy(),
            expires_at=running.approved_at + PLAN_APPROVAL_TTL,
            plan_version=running.version,
            approved_revision=running.approved_revision,
            approver=approver,
            at=running.approved_at,
        )
    except ValidationError as exc:
        # A workflow that retrieves no source has no source policy to
        # authorise, and an approval that cannot be stated runs nothing.
        return UnrunnablePlan(
            plan=plan,
            refused=Refused(
                revision=plan_revision(plan),
                refusal=RefusalKind.NOT_APPROVED,
                detail="this plan's approval cannot be authorised: "
                + render_validation_errors_without_input(exc, PlanApproval),
            ),
        )
    return ApprovedWork(
        running=running,
        submission=submission,
        authorisation=authorisation,
        idempotency_key=idempotency_key(
            caller=approver,
            conversation_id=conversation_id,
            task=f"plan:{running.approved_revision}",
        ),
    )


async def execute_approved_plan(
    plan: Plan,
    *,
    surface: ToolSurface,
    ledger: RunLedger | None = None,
    publisher: ResultPublisher | None = None,
    approver: str = "unattributed",
    conversation_id: str = "",
    capabilities: Sequence[ToolCapability] = CAPABILITIES,
    sleep: Sleep = asyncio.sleep,
    jitter: Jitter = random.uniform,
    max_concurrent_steps: int = 4,
    fetch_series_stats: FetchSeriesStats = default_fetch_series_stats,
    label_refs: LabelRefs = default_label_refs,
    on_progress: StepProgressCallback | None = None,
    on_step_ended: StepEndedCallback | None = None,
    cancel_ends_run: CancelEndsRun = every_cancel_ends_run,
) -> tuple[Plan, RunOutcome]:
    """Run an approved plan through `execute_authorised` and record the run in its status.

    The only public way to run a plan: a plan that is not `APPROVED` is
    refused (`NOT_APPROVED`) without being touched, and one whose content no
    longer hashes to `approved_revision` is refused (`STALE_REVISION`) by
    `Plan.start_execution`. Its authorisation is
    a `PlanApproval` of the approved revision by `approver`, over every source
    the workflow retrieves, in force for `PLAN_APPROVAL_TTL` from the plan's
    `approved_at`, so admitting a new run of it, a retry included, needs an
    approval still in force. A plan with no `approved_at` has no approval time
    to measure from and is refused (`AUTHORISATION_EXPIRED`) with nothing
    run, as is one whose approval has expired when a new run is admitted. The run's
    idempotency key names the approved revision (which covers the plan's
    version) for `approver` in `conversation_id`, so executing one revision
    again, in any turn of the conversation, carries on its run, the one the
    studio admitted with the approval among them. The submission,
    authorisation and key are `approved_work`'s. `ledger` keeps the run, a
    fresh `InMemoryRunLedger` by default.

    The plan's status follows its run's: `COMPLETED` once the run completed,
    `EXECUTING` while an accepted run's publication is unfinished (publishing
    or pending), and `FAILED` when the run stopped or failed.

    `sleep` waits between retries and `jitter` draws each wait
    (`harness.pipeline.execution.classify.jittered_retry_delay`); both injectable so tests
    neither wait nor draw at random. `max_concurrent_steps` bounds how many
    of a wave's steps may have their tool call in flight at once (`Run`'s
    semaphore). `fetch_series_stats`
    resolves a dataset step's manifest into the rows `evidence_from_manifest`
    checks coverage against; the real fetch by default, injectable for a
    caller whose `surface` is itself fully virtualised, which raises
    `StatisticsUnreachableError` or `StatisticsUnusableError` the way the real
    one does. `label_refs` names the entities of the series a retrieval holds
    short of its period that the approved source names none for, so an
    answer can name the largest (`default_label_refs` by default).
    `on_progress` hears a report with no message as each step starts, every
    progress report a step's tool call sends, and a report naming the next
    attempt each time a step is retried, tagged with the step's id.
    `on_step_ended` hears how each step ended, as it ends
    (`StepEndedCallback`); a terminal step finishes only once its frame
    stands as an answer.
    `cancel_ends_run` is read when the run's computation is cancelled: a
    cancellation it says ends the run records the run failed (`cancelled`),
    and any other leaves the run unfinished, for executing the revision again
    or `resume_run` to carry on. Every cancellation ends the run by default.

    Returns:
        The plan as the run left it, or unchanged when it could not start,
        and the outcome.

    Raises:
        LedgerUnavailableError: the ledger's store could not record or read
            the run (`execute_authorised`).
    """
    work = approved_work(plan, approver=approver, conversation_id=conversation_id)
    if isinstance(work, UnrunnablePlan):
        return work.plan, work.refused
    running = work.running
    ledger = ledger if ledger is not None else InMemoryRunLedger()
    outcome = await execute_authorised(
        work.submission,
        authorisation=work.authorisation,
        idempotency_key=work.idempotency_key,
        ledger=ledger,
        surface=surface,
        publisher=publisher,
        capabilities=capabilities,
        sleep=sleep,
        jitter=jitter,
        max_concurrent_steps=max_concurrent_steps,
        fetch_series_stats=fetch_series_stats,
        label_refs=label_refs,
        on_progress=on_progress,
        on_step_ended=on_step_ended,
        cancel_ends_run=cancel_ends_run,
    )
    run = None
    if outcome.run_id is not None:
        async with store_faults(outcome.run_id):
            run = await ledger.get(outcome.run_id)
    if run is None or run.status is RunStatus.FAILED or not isinstance(outcome, Accepted):
        return running.fail(), outcome
    if run.status is RunStatus.COMPLETED:
        return running.complete(), outcome
    return running, outcome


async def _run_workflow(
    submission: Submission, *, run_id: str, ledger: RunLedger, runtime: Runtime
) -> RunOutcome:
    """Run `submission`'s workflow as run `run_id` and return what came of it.

    Private: reachable only through `_carry_out`, once the run is admitted
    and `running`.

    Returns:
        `Accepted` when every step ran and every requirement is met,
        `MethodChoiceNeeded` when a tool refused with a choice for the user,
        `RediscoveryNeeded` when a tool said only a refresh could fix its
        refusal, `Refused` otherwise. A stop's own `also_stopped` names the
        run's other stops, in the order met. Each carries `run_id`.
    """
    run = Run(submission, run_id=run_id, ledger=ledger, runtime=runtime)
    try:
        return await run.execute()
    except Stopped as stopped:
        run.end_stopped(stopped)
        return _stop_outcome(stopped)


def _stop_outcome(stopped: Stopped) -> Stop:
    """The outcome `stopped` carries, its own `also_stopped` naming its siblings."""
    if not stopped.siblings:
        return stopped.outcome
    return stopped.outcome.model_copy(update={"also_stopped": stopped.siblings})


async def read_anchors(
    workflow: Workflow,
    *,
    revision: str,
    requirements: Sequence[DatasetRequirement],
    surface: ToolSurface,
    capabilities: Sequence[ToolCapability] = CAPABILITIES,
    sleep: Sleep = asyncio.sleep,
    jitter: Jitter = random.uniform,
    max_concurrent_steps: int = 4,
    fetch_series_stats: FetchSeriesStats = default_fetch_series_stats,
    held: Iterable[HeldAnchor] = (),
) -> tuple[AnchorRead, ...] | MethodChoiceNeeded | Refused | RediscoveryNeeded:
    """Resolve the newest period of each group of `workflow`'s rolling steps, as its run would.

    Takes a run's own path (`Run.read_anchors`): the surface check, the
    retrievals the groups rest on, checked against `requirements` as
    evidence, and the calls that count each group's year
    (`harness.pipeline.compilation.rolling.calculations`), whose answers state it.
    dfo-apis keeps what they compute, so the run is answered from it. Nothing is
    admitted to a ledger and nothing is recorded. `revision` names the work in a stop's
    outcome. The other arguments but the last are
    `execute_approved_plan`'s. No answer is written from the read, so it asks
    no names for its series (`no_label_refs`).

    A group whose key (`HeldAnchor.key`) one of `held` carries reads as that
    one, and its retrievals run only when another group rests on them too.

    Returns:
        Each group's `AnchorRead`, in the order its run resolves them, empty
        for a workflow with no rolling step and without a group whose calls found
        no rows, each holding the stop a run would meet on a step the group's year
        rests on, with no `run_id`; or the outcome a run of `workflow` stops on before any
        retrieval, on a retrieval whose stop names no step, or on a step
        reading only entities the retrievals left out.
    """
    runtime = Runtime(
        surface=surface,
        capabilities=capabilities,
        sleep=sleep,
        jitter=jitter,
        max_concurrent_steps=max_concurrent_steps,
        fetch_series_stats=fetch_series_stats,
        label_refs=no_label_refs,
        on_progress=None,
        on_step_ended=None,
        publisher=None,
        cancel_ends_run=every_cancel_ends_run,
    )
    submission = Submission.model_construct(
        revision=revision, workflow=workflow, requirements=tuple(requirements)
    )
    run = Run(submission, run_id=None, ledger=None, runtime=runtime)
    try:
        return await run.read_anchors(held={anchor.key: anchor for anchor in held})
    except Stopped as stopped:
        return _stop_outcome(stopped)
