"""The `execute` node: runs the approved plan's compiled workflow and maps its
outcome onto the node's `ok` and `replan` edges.
"""

from __future__ import annotations

import logging
from collections.abc import (
    Collection,
    Mapping,
)
from dataclasses import dataclass
from typing import Any, cast

from analysis_mcp.op_spec import Verb
from compiler.arguments import step_verb
from compiler.evidence import EvidenceIssue, EvidenceIssueCode, errors
from compiler.surface import ProgressReport, ToolSurface
from executor.classify import (
    Disposition,
    candidates_of,
    classify_refusal,
)
from executor.completion import ResultPublisher, run_hand_back, unrecorded_hand_back
from executor.ledger import (
    LedgerUnavailableError,
    RunLedger,
    RunRecord,
    RunStatus,
    store_faults,
)
from executor.outcomes import (
    Accepted,
    MethodChoiceNeeded,
    RediscoveryNeeded,
    RefusalKind,
    Refused,
    Remedy,
    failed_step,
    permanent_transport_stop,
    remedy,
    stop_step,
)
from executor.outcomes import RunOutcome as ExecutionOutcome
from executor.run import (
    FetchSeriesStats,
    LabelRefs,
    execute_approved_plan,
)
from planner.plan import Plan as PlannerPlan
from planner.plan import (
    PlanStatus,
    SessionState,
    aligned_pins,
    plan_revision,
    windowed_origins,
)
from planner.workflow import Workflow

from harness import plan_display
from harness.conversation import ledger_conversation_id
from harness.graph.answer import (
    answer_frames,
    answer_notes,
    link_accepted_run,
    link_evidence_to_terminal_frames,
    presentable_steps,
    store_run_plan,
)
from harness.graph.events import GraphEvent, StepProgress
from harness.graph.plan_done import StepSummary, authored_report, shown_stop
from harness.graph.state import (
    APPROVED_RUN_KEY,
    ORCHESTRATOR_ALIGNED_SERVED_KEY,
    ORCHESTRATOR_KEPT_ASKS_KEY,
    ORCHESTRATOR_REPLANNED_STOP_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    readable_plan,
    stored_sequence,
)
from harness.scope_choices import served_facts
from harness.sentences import worded_fix
from harness.turn.node import Next, Node, NodeCtx
from harness.turn_records import SearchReading

logger = logging.getLogger(__name__)

# What the plan card says when an approved plan is offered for approval again.
REAPPROVE_NOTE = "This plan needs approving again before it runs. Nothing in it has changed."

# Execution-triggered replans per turn. Each one is a new plan card and a new
# approval; past this the turn closes and names the step that could not run.
MAX_REPLANS = 1


def record_served_scopes(
    state: SessionState, tool_surface: ToolSurface, outcome: ExecutionOutcome
) -> None:
    """Keep on the turn's search readings how each retrieval of a run was counted.

    Each evidence record's `get_data` manifest
    (`_RecordingSurface.retrieval_manifest`, looked up via `getattr` like
    `link_evidence`) gives its `served_facts`, which every reading of the
    record's spec_id with scope choices keeps on its fetch
    (`SearchReading.with_served`), as a `fetch` of it would. A record of a
    windowed copy (`planner.plan.windowed_pins`) serves the readings of the
    spec_id it was copied from too, the ones the turn's search read. The
    readings are written back only when one changed. A record of a compile
    alignment moved inputs onto (`planner.plan.aligned_pins`), which no
    reading holds, is kept by the compile's spec_id under
    `ORCHESTRATOR_ALIGNED_SERVED_KEY`, for the plan record's basis of it.
    """
    manifest_of = getattr(tool_surface, "retrieval_manifest", None)
    if manifest_of is None:
        return
    origin_of = windowed_origins(state)
    served: dict[str, dict[str, Any]] = {}
    for record in outcome.evidence:
        manifest = manifest_of(frame_ref=record.frame_ref.model_dump())
        facts = served_facts(manifest) if manifest is not None else None
        if facts is not None:
            served[record.spec_id] = facts
            if record.spec_id in origin_of:
                served[origin_of[record.spec_id]] = facts
    if not served:
        return
    compiles = {pin.spec_id for pin in aligned_pins(state)} & served.keys()
    if compiles:
        state[ORCHESTRATOR_ALIGNED_SERVED_KEY] = {
            **(state.get(ORCHESTRATOR_ALIGNED_SERVED_KEY) or {}),
            **{spec_id: served[spec_id] for spec_id in compiles},
        }
    readings = [
        SearchReading.model_validate(stored)
        for stored in stored_sequence(state, ORCHESTRATOR_SEARCHES_KEY)
    ]
    updated = [
        reading.with_served(served[reading.spec_id]) if reading.spec_id in served else reading
        for reading in readings
    ]
    if updated != readings:
        state[ORCHESTRATOR_SEARCHES_KEY] = [reading.model_dump(mode="json") for reading in updated]


def _replan_refusal(
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused,
    *,
    origins: Mapping[str, str],
    verbs: Mapping[str, str],
) -> dict[str, Any]:
    """The refusal payload the planner node reads on a "replan" route:
    each outcome kind's own identity plus its diagnosis, never a numeric step
    index -- the compiled workflow steps are named, not ordinal. `also_stopped`
    names the same wave's other stops (`outcome.also_stopped`), each in this
    same per-kind shape, empty when the wave surfaced only this one. A spec_id
    a `Refused` payload names is its origin's when the stop read a windowed copy
    (`origins`, from `planner.plan.windowed_origins`), since the planner was shown
    the origin. `verbs` holds the verb each step computes, by step id
    (`_step_verbs`)."""
    return {
        **_refusal_shape(outcome, origins=origins, verbs=verbs),
        "also_stopped": [
            _refusal_shape(sibling, origins=origins, verbs=verbs)
            for sibling in outcome.also_stopped
        ],
    }


def _planner_refusal(
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused,
    *,
    plan: PlannerPlan,
    origins: Mapping[str, str],
    verbs: Mapping[str, str],
) -> dict[str, Any]:
    """`_replan_refusal` as the planner reads it, naming the step and
    requirement the model wrote in place of each copy `plan`'s split added
    (`plan_done.authored_report`)."""
    return authored_report(_replan_refusal(outcome, origins=origins, verbs=verbs), plan)


def _is_dead_end(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> bool:
    """Whether no replan in this turn can get past `outcome` or any stop in its wave.

    The wave's other stops are `outcome.also_stopped`. A stop is a dead end when a tool
    refused it in a way `classify_refusal` calls `Disposition.STOP`, when its errors
    are a moved family (`_family_moved`), or when the tool surface failed it for a fault no
    later attempt gets past (`permanent_transport_stop`). A wave with any other stop replans.

    It answers another question than the wave's remedy
    (`executor.outcomes.remedy`). A dead end is a wave the planner cannot
    get past by drafting the same brief again with the refusal in hand. The
    remedy says whether a plan from another brief can. A tool's stop another
    source avoids (`facet_not_available`) is a dead end whose remedy is
    `REPLAN`, so `plan_done` gives the orchestrator its plan call back.
    `execute` replans only a wave that is no dead end and whose remedy is
    `REPLAN`.
    """
    return all(_stop_is_dead_end(stop) for stop in (outcome, *outcome.also_stopped))


def _stop_is_dead_end(stop: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> bool:
    """Whether one stop of a wave is a dead end (`_is_dead_end`)."""
    if not isinstance(stop, Refused):
        return False
    if permanent_transport_stop(stop):
        return True
    if stop.payload is not None:
        return classify_refusal(stop.payload) is Disposition.STOP
    return _family_moved(errors(list(stop.issues)))


def _family_moved(failing: list[EvidenceIssue]) -> bool:
    """Whether `failing`, a stop's errors, hold a `stat_var_family_moved` that explains them all.

    Every other error has to be `stat_var_membership_drift` on a requirement
    whose family moved: a family grown from one member to several also
    fails the single-series check. The turn holds each definition it
    resolved with the time Search answered it, so a replan in the same turn
    approves the digest that moved again, and the next turn resolves afresh.
    """
    moved = {
        issue.requirement_id
        for issue in failing
        if issue.code is EvidenceIssueCode.STAT_VAR_FAMILY_MOVED
    }
    return bool(moved) and all(
        issue.code is EvidenceIssueCode.STAT_VAR_FAMILY_MOVED
        or (
            issue.code is EvidenceIssueCode.STAT_VAR_MEMBERSHIP_DRIFT
            and issue.requirement_id in moved
        )
        for issue in failing
    )


def _step_verbs(workflow: Workflow | None) -> dict[str, str]:
    """The verb each step of `workflow` computes, by step id (`compiler.arguments.step_verb`):
    a `compare` adding its sides computes `sum_of`. A step whose op is no verb maps to
    its op."""
    if workflow is None:
        return {}
    return {
        step.id: step_verb(step.tool.name, step.args, bound=step.bindings)
        for step in workflow.steps
    }


def _named_verb(step_id: str, op: str, verbs: Mapping[str, str]) -> dict[str, str]:
    """The `verb` a stop on step `step_id`, which calls `op`, names: the verb in `verbs`,
    or `op` for a step `verbs` lacks, and nothing when `op` is no verb. A reader of a
    payload without one reads `tool` (`planner_adapter._share_units_refused`)."""
    return {"verb": verbs.get(step_id, op)} if op in Verb else {}


def _refusal_shape(
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused,
    *,
    origins: Mapping[str, str],
    verbs: Mapping[str, str],
) -> dict[str, Any]:
    """One outcome's own identity and diagnosis, with no `also_stopped` of its own.

    A stop on a step whose op is a verb names the verb the step computes beside its op
    (`_named_verb`)."""
    if isinstance(outcome, MethodChoiceNeeded):
        return {
            "kind": outcome.kind,
            "step_id": outcome.step_id,
            "tool": outcome.tool.name,
            **_named_verb(outcome.step_id, outcome.tool.name, verbs),
            "code": outcome.code,
            "candidates": outcome.candidates,
            "refusal": outcome.refusal.model_dump(mode="json"),
        }
    if isinstance(outcome, RediscoveryNeeded):
        return {
            "kind": outcome.kind,
            "step_id": outcome.step_id,
            "tool": outcome.tool.name,
            **_named_verb(outcome.step_id, outcome.tool.name, verbs),
            "requirement_id": outcome.requirement_id,
            "spec_id": outcome.spec_id,
            # Whatever the refusal itself offered, verbatim -- same helper
            # `MethodChoiceNeeded.candidates` is minted from at
            # `executor/run.py`. A rediscovery with nothing attached sends
            # the planner back to search with nothing to choose from.
            "candidates": candidates_of(outcome.refusal),
            "refusal": outcome.refusal.model_dump(mode="json"),
        }
    return {
        "kind": outcome.kind,
        "refusal": outcome.refusal.value,
        "detail": outcome.detail,
        "step_id": outcome.step_id,
        "requirement_id": outcome.requirement_id,
        "issues": [issue.model_dump(mode="json") for issue in outcome.issues],
        **(
            {"spec_id": origins.get(outcome.spec_id, outcome.spec_id)}
            if outcome.spec_id is not None
            else {}
        ),
    }


@dataclass(frozen=True)
class _CardPlace:
    """Where a step sits on the plan card: its row's 1-based `position` among
    `count` rows, the row's `description`, and whether its result answers
    the question (`gives_answer`)."""

    position: int
    count: int
    description: str
    gives_answer: bool


def _card_places(plan: PlannerPlan) -> dict[str, _CardPlace]:
    """Each plan card row's place, by step id (`plan_display.card_rows`).

    The card's rows, not the workflow's steps, give the count, so a step
    the card folds away (a rolling copy) has no place and the count matches
    the card the user approved.
    """
    if plan.translation is None or plan.workflow is None:
        return {}
    rows = plan_display.card_rows(plan)
    return {
        str(row["id"]): _CardPlace(
            position=position,
            count=len(rows),
            description=str(row["description"]),
            gives_answer=bool(row["gives_answer"]),
        )
        for position, row in enumerate(rows, start=1)
    }


def _step_progress(
    step_id: str,
    report: ProgressReport,
    *,
    tool: str,
    verbs: Mapping[str, str],
    place: _CardPlace | None,
) -> StepProgress:
    """Step `step_id`'s progress report, naming the verb it computes (`_step_verbs`),
    with its `place` on the plan card, each row field `None` when the card shows no
    row for the step."""
    return StepProgress(
        step_id=step_id,
        tool=tool,
        verb=verbs.get(step_id, tool),
        message=report.message,
        position=place.position if place else None,
        count=place.count if place else None,
        description=place.description if place else None,
        gives_answer=place.gives_answer if place else None,
    )


def _mark_masked_step_failed(
    tool_surface: ToolSurface | None,
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused,
    *,
    tools: Mapping[str, str],
) -> None:
    """Correct the activity record of every step a wave's stop touches --
    the primary outcome and each sibling in `outcome.also_stopped` -- when
    its raw call succeeded but the executor's own post-call validation
    (shape, evidence, frame) refused it afterward, and record one for a
    step whose budget ran out before its call returned. `tools` names each
    plan step's tool, by step id, for that record.

    `harness.studio_translate._RecordingSurface.call_tool` records a step's
    call the moment it returns, before `executor.run._Run` can run those
    checks on it, so a masked failure would otherwise read "complete" on the
    Activity feed forever, and a call cut off mid-flight would leave its
    running line open. A wave can surface more than one post-call
    refusal at once (`executor.run._Run.execute`), and each sibling in
    `also_stopped` carries its own `step_id` and gets its own record
    corrected. `mark_step_failed` is looked up via `getattr` (`tool_surface`
    is a bare `ToolSurface` in tests with no recorder around it, and a step
    whose own call already failed is a no-op there). Each stop's own
    `executor.outcomes.stop_step` supplies the `code`/`message` the step's
    record keeps for the trace, whatever stop decides the wave,
    naming the actual check that fired (e.g. `source_pin_mismatch`).
    """
    mark = getattr(tool_surface, "mark_step_failed", None)
    if mark is None:
        return
    for stopped in (outcome, *outcome.also_stopped):
        if stopped.step_id is None:
            continue
        failed = stop_step(stopped)
        # The step's record is the run's record of the stop, so a stop the
        # orchestrator is told of by its kind alone keeps its own detail there.
        by_kind = isinstance(stopped, Refused) and stopped.payload is None and not stopped.issues
        mark(
            step_id=stopped.step_id,
            tool=tools.get(stopped.step_id, ""),
            code=failed["code"],
            detail=stopped.detail if by_kind else failed["message"],
        )


def _computed_asks(plan: PlannerPlan, answers: Collection[str]) -> list[int]:
    """The number of each ask `plan` answers whose answering steps all
    finished as terminal steps (`answers`, `answer_frames`'s keys)."""
    return [
        number
        for number, row in enumerate(plan_display.ask_rows(plan))
        if row["answered_by"]
        and all(step in answers for step in cast("list[str]", row["answered_by"]))
    ]


def _kept_asks(
    kept: Mapping[str, Any] | None,
    tool_surface: ToolSurface | None,
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused,
    *,
    plan: PlannerPlan,
    revision: str,
) -> dict[str, Any]:
    """`kept` with each ask `outcome`'s run computed (`_computed_asks`) set to
    that run's answer frames for it: the revision of `plan`, the plan the run
    executed (`plan_revision`), whose steps the step ids name, per answering
    step its id, tool, frame ref, store ref and digest, the notes on how
    those frames were computed (`answer_notes`: family totals and keys left
    out), and for an ask `plan` answers in part, the part not computed with
    its reason, as `_ask_status` reports it. A plan call's asks are fixed
    (`plan_start`), so an ask's number names the same ask in every plan the
    call runs."""
    answers = answer_frames(outcome)
    records = {record.step_id: record for record in presentable_steps(outcome)}
    rows = plan_display.ask_rows(plan)
    kept = dict(kept or {})
    for number in _computed_asks(plan, answers):
        row = rows[number]
        steps = cast("list[str]", row["answered_by"])
        kept[str(number)] = {
            "plan_revision": revision,
            "steps": [
                {
                    "step_id": step,
                    "tool": records[step].tool.name,
                    "frame_ref": answers[step].presented.model_dump(),
                    "store_ref": answers[step].store.model_dump(),
                    "digest": records[step].digest,
                    "rows": records[step].row_count,
                    "ranked_before_limit": records[step].ranked_before_limit,
                }
                for step in steps
            ],
            "totals": answer_notes(tool_surface, outcome, plan=plan, terminals=steps),
        }
        if row["declined"] is not None:
            kept[str(number)]["not_computed"] = {
                "part": row["not_computed"],
                "reason": row["reason"],
            }
    return kept


def _failed_step(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> dict[str, Any]:
    """`execute`'s `failed_step`, once the replan budget is spent (`executor.outcomes.failed_step`).

    A stop no tool refused and no evidence check explains is told by its kind
    alone, so its `detail`, which can quote an exception, the ledger's failure
    reason or literal spec ids, is logged.
    """
    if isinstance(outcome, Refused) and outcome.payload is None and not outcome.issues:
        logger.warning(
            "execute: run %s stopped at step %s as %s: %s",
            outcome.run_id,
            outcome.step_id,
            outcome.refusal.value,
            outcome.detail,
        )
    return _worded_step(outcome)


def _worded_step(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> dict[str, Any]:
    """`outcome`'s `failed_step` as `execute` keeps it: its refusal's `fix`
    holds only what the user's sentence for it reads (`worded_fix`)."""
    failed = failed_step(outcome)
    if isinstance(fix := failed.get("fix"), Mapping):
        failed["fix"] = worded_fix(failed["code"], fix)
    return failed


def _without_figures(plan_version: int, *, run: dict[str, Any]) -> dict[str, Any]:
    """`execute`'s output for a run whose progress the ledger could not
    record or read, standing as `run`: no frame, summary or note for the
    agent to quote or chart."""
    return {
        "frame_refs": [],
        "frame_ref_steps": [],
        "plan_version": plan_version,
        "step_summaries": [],
        "stat_var_totals": [],
        "run": run,
    }


def _not_run(ctx: NodeCtx[GraphEvent], plan: PlannerPlan | None) -> Next:
    """Where `execute` goes for a plan it does not run. An unreadable plan
    (`readable_plan`) routes `replan` with `{"unreadable_plan": True}`, and no
    replan is spent on it. An approval stored over a field the plan does not
    have reads as awaiting approval (`planner.plan.Plan`), so its card is
    offered again (`reapprove`), saying why."""
    if plan is None:
        return Next("replan", {"unreadable_plan": True})
    ctx.state["plan"] = plan.model_dump_json()
    return Next(
        "reapprove",
        {
            **plan.model_dump(mode="json"),
            "summary": REAPPROVE_NOTE,
            "revision": plan_revision(plan),
            "refusal_note": REAPPROVE_NOTE,
        },
    )


def execute_node(
    *,
    tool_surface: ToolSurface | None,
    run_ledger: RunLedger,
    publisher: ResultPublisher | None,
    max_concurrent_steps: int,
    fetch_series_stats: FetchSeriesStats,
    label_refs: LabelRefs,
) -> Node[GraphEvent]:
    """The `execute` node, running the approved plan against `tool_surface`
    as a run of `run_ledger`, its derived results published through
    `publisher`."""

    async def execute(ctx: NodeCtx[GraphEvent], node_input: Any) -> Next:
        """Run the approved plan's compiled workflow through the tool surface.

        `execute_approved_plan` owns the run: its admission to `run_ledger`
        under the user's approval of the revision (the turn's user approved it
        at `approve`), keyed on the conversation (`ledger_conversation_id`) so a
        later turn executing the same revision, or this node run again after
        a crash, carries the run on; per-step retry, the
        per-capability transport policy, the checks that turn a step's own
        declared shape into a refusal, and the completion gate. This node only
        reads what came back and maps it onto the graph's two outgoing edges.
        Before the run, the plan is stored in `run_ledger` under its revision
        (`store_run_plan`), so a later turn that completes the run lists its
        notes. After it, the turn's search readings keep how each retrieval
        was served (`record_served_scopes`), for the answer's basis line.
        An `Accepted` run routes "ok" with its presentable terminal steps'
        frame refs (`answer_frames`) and summaries (`presentable_steps`) and,
        when the ledger holds it, the run's standing under `run`
        (`executor.completion.run_hand_back`). A completed run presents every
        terminal step: it first aliases each terminal frame's provenance to
        the retrieval(s) that actually feed it, per frame, after restoring
        from the ledger the lineage of a run an earlier turn or another
        process computed (`link_accepted_run`); `plan_done` decides its
        delivery once it has described its frames. A run
        whose derived results are not all published with their replay
        recipes, standing `pending` with its run ID or `failed` with the
        publication's code, presents only its retrieved terminal frames,
        restored and linked the same way, so the agent states no derived
        figure the run has not completed. A run whose progress the
        ledger's store could not record or read (`LedgerUnavailableError`)
        routes "ok" with no frames, standing `unfinished`
        (`executor.completion.unrecorded_hand_back`): it is left for the
        conversation's next turn to carry on, no replan is spent, and the
        plan is left `EXECUTING`. A run the store could not admit, and that
        the approval admitted none of, stands `not_started`
        (`run_not_started`): nothing was run, nothing carries on, and the
        plan is left as approved.
        `MethodChoiceNeeded` and `RediscoveryNeeded` route "replan" while the budget allows and "ok"
        with `failed_step` once it is spent, the same as any other
        `Refused`. The "replan" refusal names the model's own steps and
        requirements in place of the copies the plan's split added
        (`_planner_refusal`); `failed_step` keeps the copies' ids, and
        `plan_done` maps them where it hands them on. A stopped run hands back only its presentable steps'
        frames and summaries (`presentable_steps`: its retrieved ones, since
        its derived ones are never published, so a finished derived terminal
        is withheld and `plan_done` reports it `not_run`); its answer frames
        have their provenance linked as an accepted run's are, and the asks
        they compute are kept for the plan call (`_kept_asks`), so
        `plan_done` can list them whichever later run, unfinished run or
        planner refusal ends the call.
        The "ok" route carries those frames as final; the "replan" refusal
        names the asks they compute (`computed_asks`), since the new plan
        runs from the start.
        The exceptions are a wave whose every stop is a dead end no replan
        reaches (`_is_dead_end`): a plain `Refused` whose own `payload` is a
        `ToolFailure` `executor.classify.classify_refusal` calls
        `Disposition.STOP`, or an evidence stop failing on
        `stat_var_family_moved` and nothing that move does not explain
        (`_family_moved`), whose family a replan in this turn would approve
        again as it was; and a wave whose remedy (`executor.outcomes.remedy`
        of its `failed_step`, decided by its most severe stop) is anything but
        `REPLAN`: a service that did not answer, a fact the user decides on,
        or a fault of the system, which a second approval would not get past.
        The turn closes right there on the failed step with the refusal's own
        remedy and no replan spent, so the budget does not go on reproducing
        the identical failing call.
        `Refused(NOT_APPROVED)` and `Refused(STALE_REVISION)` mean the workflow's own `approve` node let
        through a plan it should not have -- a replan here would loop on the
        same defect, so those raise instead. Any other outcome also corrects
        that step's own activity record, and every sibling's in
        `outcome.also_stopped`, in case a raw call had already succeeded
        before a post-call check refused it (`_mark_masked_step_failed`).

        Each step's progress report is emitted as it arrives
        (`StepProgress`). A Stop that cancels the node ends the run with
        it, recorded failed (`StopScope.turn_stopped`). A client that left,
        or a lost lease, cancels the node and leaves the run unfinished:
        the conversation's next turn carries it on (`harness.graph.resume`),
        as does this node run again from the cursor.

        The run is usually admitted already: the studio's interrupt route admits
        it in the save that records the approval, with the same candidate and
        key, and stores its plan, which this node's store of it leaves as it is;
        its admission then finds the run and computes it, counting no resume. A
        store that cannot record that admission leaves the run the approval
        admitted (`APPROVED_RUN_KEY`) held, standing `unfinished` under its id,
        for the next turn to carry on; with none admitted it stands
        `not_started`. A run whose `Start` the store keeps refusing stays
        `admitted` and is carried on by each later turn
        (`harness.graph.resume`), each counting a resume, until it fails
        `computation_abandoned` at `MAX_PUBLICATION_RESUMES`. A turn that closes
        `abandoned` or `failed` between the approval and this node leaves that
        run unfinished for the next turn to carry on, as a crash after this
        node's admission does; only a Stop, which closes the turn `cancelled`,
        ends it.

        A plan stored in a shape this release does not read
        (`readable_plan`) runs nothing and spends no replan: it routes
        `"replan"` with `{"unreadable_plan": True}`, and `planner` drafts the
        question from the start.
        An approval stored over a field the plan does not have reads as awaiting
        approval (`planner.plan.Plan`), so nothing runs and the node routes
        `"reapprove"`, offering its card again (`_not_run`).
        """
        del node_input
        if tool_surface is None:
            raise RuntimeError(
                "the execute node has no tool surface: execute_node(tool_surface=...) "
                "was not given one, so the approved plan cannot be run"
            )
        plan = readable_plan(ctx, ctx.state["plan"])
        if plan is None or plan.status is PlanStatus.PENDING_APPROVAL:
            return _not_run(ctx, plan)
        tools = {step.id: step.tool.name for step in plan.workflow.steps} if plan.workflow else {}
        verbs = _step_verbs(plan.workflow)
        try:
            places = _card_places(plan)
        except Exception:
            # The places only label the step lines, so the plan runs without them.
            logger.exception("execute: no plan card places for plan version %s", plan.version)
            places = {}
        approved_run = ctx.state.get(APPROVED_RUN_KEY)
        revision = plan_revision(plan)
        await store_run_plan(run_ledger, revision=revision, plan=plan)

        def on_progress(step_id: str, report: ProgressReport) -> None:
            ctx.emit(
                _step_progress(
                    step_id,
                    report,
                    tool=tools.get(step_id, ""),
                    verbs=verbs,
                    place=places.get(step_id),
                )
            )

        try:
            finished, outcome = await execute_approved_plan(
                plan,
                surface=tool_surface,
                ledger=run_ledger,
                publisher=publisher,
                approver=ctx.key.principal,
                conversation_id=ledger_conversation_id(ctx.key.principal, ctx.key.conversation_id),
                max_concurrent_steps=max_concurrent_steps,
                fetch_series_stats=fetch_series_stats,
                label_refs=label_refs,
                on_progress=on_progress,
                cancel_ends_run=lambda: ctx.stop.turn_stopped,
            )
        except LedgerUnavailableError as exc:
            # A run the approval admitted is held whatever this admission
            # met, for the next turn to carry on.
            held = exc.run_id or (approved_run if isinstance(approved_run, str) else None)
            if held is not None:
                # The run is admitted and unfinished: the plan is executing.
                ctx.state["plan"] = plan.start_execution().model_dump_json()
            return Next("ok", _without_figures(plan.version, run=unrecorded_hand_back(held)))
        ctx.state["plan"] = finished.model_dump_json()
        record_served_scopes(ctx.state, tool_surface, outcome)
        workflow = plan.workflow
        assert workflow is not None, "an approved plan always carries a workflow"
        run: RunRecord | None = None
        try:
            if outcome.run_id is not None:
                async with store_faults(outcome.run_id):
                    run = await run_ledger.get(outcome.run_id)
            published = run is None or run.status is RunStatus.COMPLETED
            if isinstance(outcome, Accepted):
                await link_accepted_run(
                    tool_surface,
                    outcome,
                    workflow=workflow,
                    ledger=run_ledger,
                    published=published,
                )
        except LedgerUnavailableError as exc:
            return Next(
                "ok", _without_figures(finished.version, run=unrecorded_hand_back(exc.run_id))
            )
        if isinstance(outcome, Accepted):
            step_order = {record.step_id: index for index, record in enumerate(outcome.steps)}
            answers = answer_frames(outcome, published=published)
            return Next(
                "ok",
                {
                    "frame_refs": [frame.presented.model_dump() for frame in answers.values()],
                    # Parallel to frame_refs above: which plan step (id and
                    # tool) produced each ref, the pair the store holds its
                    # frame under (`store_ref`), and that it is final.
                    # `outcome.results` is keyed over `workflow.terminal_steps`
                    # (`executor.run._Run.execute`), so every entry here is a
                    # terminal step's; a DAG can have more than one.
                    "frame_ref_steps": [
                        {
                            "step_id": step_id,
                            "tool": outcome.steps[step_order[step_id]].tool.name,
                            "store_ref": frame.store.model_dump(),
                            "is_final_step": True,
                        }
                        for step_id, frame in answers.items()
                    ],
                    "plan_version": finished.version,
                    # The approved plan's revision, since the step ids above
                    # name steps of that plan (`plan_done`, `register_frames`).
                    "plan_revision": revision,
                    "step_summaries": [
                        StepSummary.of_record(step)._asdict()
                        for step in presentable_steps(outcome, published=published)
                        if step.digest
                    ],
                    "stat_var_totals": answer_notes(
                        tool_surface, outcome, plan=finished, terminals=answers
                    ),
                    **({"run": run_hand_back(run)} if run is not None else {}),
                },
            )
        _mark_masked_step_failed(tool_surface, outcome, tools=tools)
        if isinstance(outcome, Refused) and outcome.refusal in (
            RefusalKind.NOT_APPROVED,
            RefusalKind.STALE_REVISION,
        ):
            raise RuntimeError(
                "the approve node let a plan reach execute that execute_approved_plan refused "
                f"as {outcome.refusal.value}: {outcome.detail}"
            )
        # A dead end: a tool's STOP refusal or a family that moved since
        # approval, for every stop in the wave. No replan in this turn can fix
        # it, so none is spent, and the planner's re-proposal (which would
        # reproduce the same failure) never runs. A wave a new plan does not
        # get past (its deciding stop's remedy, `failed_step`) waits, is the
        # user's or is the system's, so it never reaches the planner either,
        # whose draft would ask the user to approve again.
        replannable = not _is_dead_end(outcome) and remedy(failed_step(outcome)) is Remedy.REPLAN
        answers = answer_frames(outcome)
        link_evidence_to_terminal_frames(tool_surface, outcome, workflow=workflow)
        if finished.asks:
            ctx.state[ORCHESTRATOR_KEPT_ASKS_KEY] = _kept_asks(
                ctx.state.get(ORCHESTRATOR_KEPT_ASKS_KEY),
                tool_surface,
                outcome,
                plan=finished,
                revision=revision,
            )
        replans = int(ctx.state.get("replans", 0))
        if replannable and replans < MAX_REPLANS:
            ctx.state["replans"] = replans + 1
            ctx.state[ORCHESTRATOR_REPLANNED_STOP_KEY] = shown_stop(_worded_step(outcome), finished)
            refusal = _planner_refusal(
                outcome, plan=finished, origins=windowed_origins(ctx.state), verbs=verbs
            )
            if finished.asks:
                refusal["computed_asks"] = _computed_asks(finished, answers)
            output: dict[str, Any] = {"refusal": refusal, "plan_version": finished.version}
            return Next("replan", output)
        presentable = presentable_steps(outcome)
        return Next(
            "ok",
            {
                "frame_refs": [step.presented_ref.model_dump() for step in presentable],
                # Parallel to frame_refs above: which plan step (id and tool)
                # produced each ref, the pair the store holds its frame under
                # (`store_ref`), and whether it is final. A terminal step
                # that finished before the stop is final (`answer_frames`):
                # its frame answers the asks it serves, so `plan_done` takes it
                # as it would on an accepted run. Any other step's frame is an
                # intermediate, which `plan_done` does not list.
                "frame_ref_steps": [
                    {
                        "step_id": step.step_id,
                        "tool": step.tool.name,
                        "store_ref": step.frame_ref.model_dump(),
                        "is_final_step": step.step_id in answers,
                    }
                    for step in presentable
                ],
                "plan_version": finished.version,
                "plan_revision": revision,
                "step_summaries": [
                    StepSummary.of_record(step)._asdict() for step in presentable if step.digest
                ],
                "stat_var_totals": answer_notes(tool_surface, outcome, plan=finished),
                "failed_step": _failed_step(outcome),
            },
        )

    return Node(run=execute)
