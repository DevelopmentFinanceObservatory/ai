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

# How long an approval authorises the run it starts to dispatch work. Publication may finish later.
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
    """Run `submission` under `authorisation` as one run of `ledger`, admitted before anything is
    dispatched.

    A key that already names a run of the same work carries that run on, and one whose run failed
    admits a new run. A stopped run still publishes the derived answers that stand.

    Raises:
        IdempotencyConflictError: `idempotency_key` names a run of other work.
        LedgerUnavailableError: nothing was run (`run_id` is `None`), or it is unfinished.
        RunAbandonedError: a defect stopped the run, which is recorded failed.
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
    # A run that is still `admitted` was never computed, so computing it counts no resume.
    resumed = admission.resumed and admission.run.status is not RunStatus.ADMITTED
    return await _carry_out(
        admission.run, submission, ledger=ledger, runtime=runtime, resumed=resumed
    )


def run_candidate(
    submission: Submission, *, authorisation: PlanApproval, idempotency_key: str, now: datetime
) -> RunRecord:
    """The run a ledger is asked to admit. Any caller admitting the same work under the same key
    binds the same run.
    """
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
    """A defect, the `__cause__`, stopped the computation of run `run_id`, which is recorded failed."""

    def __init__(self, run_id: str) -> None:
        super().__init__(f"run {run_id} was recorded failed when a defect stopped it")
        self.run_id = run_id


async def load_submission(ledger: RunLedger, run_id: str) -> Submission:
    """Raises:
    UnreadableRunError: `ledger` has none for the run, or one this release cannot read.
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
    """Carry an unfinished `run` on from its stored `submission`. It counts a resume even for an
    `admitted` run, so a run whose start keeps failing meets `MAX_PUBLICATION_RESUMES`. Raises as
    `execute_authorised` does.
    """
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


# The runs in flight in this process, by run id. A second submission of the same work, as two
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
    """Take `run` to its outcome, or wait for it when this process is already carrying the run out.

    The driver starts from the ledger's current record, since `run` may be a snapshot taken before
    an earlier driver finished. A cancelled waiter leaves the run going on. When the driver is
    cancelled, each waiter takes the run from the ledger as a driver would.
    """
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
    """Compute run `run_id` from where the ledger has it, then publish its results.

    A cancellation before the computation finished fails the run when `runtime.cancel_ends_run` says
    so, and otherwise leaves it unfinished for a later turn. A `CancelledError` that reaches this
    task while nobody cancelled it, as a tool client's cancel scope can leak one, is a defect.

    Raises:
        LedgerUnavailableError: the run is left unfinished.
        RunAbandonedError: a defect stopped the computation; the run is recorded failed.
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
    """Run `run_id`'s computation, returning the run when it still has results to publish, and its
    outcome.

    A run found `running` counts as resumed too: its driver's cancellation left it unfinished.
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
    """The outcome `run` has, its frames in `workflow`'s terminal order, since Postgres `jsonb` may
    hand an object back in another key order.
    """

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
    """Record run `run_id` failed when its computation is unfinished. One whose computation finished
    keeps its outcome for the next turn to publish. A read or write that fails here is logged, so
    the caller's exception still propagates.
    """
    try:
        run = await ledger.get(run_id)
        if run is not None and run.status in UNFINISHED_STATUSES:
            await ledger.record(run_id, Fail(code, reason))
    except Exception:
        logger.exception("executor: could not record run %s as %s", run_id, code)


def _defect(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


async def _with_shown_answers(outcome: Stop, runtime: Runtime) -> Stop:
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
    running: Plan
    submission: Submission
    authorisation: PlanApproval
    idempotency_key: str


@dataclass(frozen=True, kw_only=True)
class UnrunnablePlan:
    """An approved plan that finds nothing to run, and the `refused` outcome it answers with."""

    plan: Plan
    refused: Refused


def approved_work(
    plan: Plan, *, approver: str, conversation_id: str
) -> ApprovedWork | UnrunnablePlan:
    """The work an approved `plan` runs as, or why it cannot run.

    Pure: the studio's interrupt route admits the same run in the save that records the approval,
    and `execute_approved_plan` then carries that run on. The authorisation runs for
    `PLAN_APPROVAL_TTL` from `approved_at`, so a plan without one is refused.
    """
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
        return UnrunnablePlan(
            plan=plan,
            refused=Refused(
                revision=plan_revision(plan), refusal=RefusalKind.STALE_REVISION, detail=str(exc)
            ),
        )
    assert running.workflow is not None  # checked on `plan` above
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
        # A workflow that retrieves no source has no source policy to authorise.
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

    Executing one revision again in the same conversation carries its run on. A new run, a retry
    included, needs an approval still in force. When the computation is cancelled, a
    `cancel_ends_run` answering `False` leaves the run unfinished, to be carried on.

    Raises:
        LedgerUnavailableError: the ledger's store could not record or read the run.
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
    """Run `submission`'s workflow as run `run_id`, which must be admitted and `running`. A stop's
    `also_stopped` names the run's other stops, in the order met.
    """
    run = Run(submission, run_id=run_id, ledger=ledger, runtime=runtime)
    try:
        return await run.execute()
    except Stopped as stopped:
        run.end_stopped(stopped)
        return _stop_outcome(stopped)


def _stop_outcome(stopped: Stopped) -> Stop:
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

    dfo-apis keeps what the calls compute, so the run is answered from it. Nothing is admitted to a
    ledger. A group that `held` names reads as that one, and its retrievals run only when another
    group rests on them too. A group whose calls found no rows is left out.

    Returns the outcome a run would stop on instead, when it stops before any retrieval, on a
    retrieval whose stop names no step, or on a step reading only entities the retrievals left out.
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
