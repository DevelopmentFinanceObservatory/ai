"""The `execute` node: runs the approved plan's compiled workflow and maps its
outcome onto the node's `ok` and `replan` edges.
"""

from __future__ import annotations

import logging
from collections.abc import (
    Collection,
    Iterable,
    Mapping,
)
from dataclasses import dataclass
from typing import Any, cast

from harness.agents.host.events import GraphEvent, StepProgress
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card import populations
from harness.cards.plan_card import steps as steps_
from harness.cards.plan_card.sentences import worded_fix
from harness.cards.records.text import SearchReading
from harness.graph.answer import (
    answer_frames,
    answer_notes,
    link_accepted_run,
    link_evidence_to_terminal_frames,
    presentable_steps,
    settled_steps,
    store_run_plan,
)
from harness.graph.nodes.plan_done import StepSummary, authored_report, shown_stop
from harness.pipeline.evidence.check import errors
from harness.pipeline.execution.classify import (
    Disposition,
    candidates_of,
    classify_refusal,
)
from harness.pipeline.execution.completion import (
    ResultPublisher,
    run_hand_back,
    unrecorded_hand_back,
)
from harness.pipeline.execution.entry import execute_approved_plan
from harness.pipeline.execution.ledger import (
    LedgerUnavailableError,
    RunLedger,
    RunRecord,
    RunStatus,
    store_faults,
)
from harness.pipeline.execution.outcomes import (
    Accepted,
    MethodChoiceNeeded,
    RediscoveryNeeded,
    RefusalKind,
    Refused,
    Remedy,
    StepEnding,
    answer_checks,
    failed_step,
    permanent_transport_stop,
    remedy,
    step_endings,
)
from harness.pipeline.execution.outcomes import RunOutcome as ExecutionOutcome
from harness.pipeline.execution.records import FetchSeriesStats, LabelRefs
from harness.pipeline.surface.arguments import step_verbs
from harness.pipeline.surface.capabilities import CAPABILITIES
from harness.pipeline.surface.context import ledger_conversation_id
from harness.pipeline.surface.tool_surface import ProgressReport, ToolSurface
from harness.plan.card import plan_card
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.plan import plan_revision
from harness.plan.search.scope_choices import served_facts
from harness.plan.state.plan_slots import aligned_pins, windowed_origins
from harness.plan.state.slot import SessionState
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode
from harness.turn.node import Next, Node, NodeCtx
from harness.turn.slots.keys import (
    APPROVED_RUN_SLOT,
    ORCHESTRATOR_ALIGNED_SERVED_SLOT,
    ORCHESTRATOR_KEPT_ASKS_SLOT,
    ORCHESTRATOR_REPLANNED_STOP_SLOT,
    ORCHESTRATOR_SEARCHES_SLOT,
)
from harness.turn.slots.searches import readable_plan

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
    (`RecordingSurface.retrieval_manifest`, looked up via `getattr` like
    `link_evidence`) gives its `served_facts`, which every reading of the
    record's spec_id with scope choices keeps on its fetch
    (`SearchReading.with_served`), as a `fetch` of it would. A record of a
    windowed copy (`harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`) serves the readings of the
    spec_id it was copied from too, the ones the turn's search read. The
    readings are written back only when one changed. A record of a compile
    alignment moved inputs onto (`harness.plan.state.plan_slots.aligned_pins`), which no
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
        ORCHESTRATOR_ALIGNED_SERVED_SLOT.write(
            state,
            {
                **ORCHESTRATOR_ALIGNED_SERVED_SLOT.read(state),
                **{spec_id: served[spec_id] for spec_id in compiles},
            },
        )
    readings = [
        SearchReading.model_validate(stored) for stored in ORCHESTRATOR_SEARCHES_SLOT.read(state)
    ]
    updated = [
        reading.with_served(served[reading.spec_id]) if reading.spec_id in served else reading
        for reading in readings
    ]
    if updated != readings:
        ORCHESTRATOR_SEARCHES_SLOT.write(
            state, [reading.model_dump(mode="json") for reading in updated]
        )


def _replan_refusal(
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused,
    *,
    origins: Mapping[str, str],
) -> dict[str, Any]:
    """The refusal payload the planner node reads on a "replan" route:
    each outcome kind's own identity plus its diagnosis. A step is named, never
    given as a numeric index, since the compiled workflow's steps are not ordinal. `also_stopped`
    names the run's other stops (`outcome.also_stopped`), each in this
    same per-kind shape, empty when the run met only this one. A spec_id
    a `Refused` payload names is its origin's when the stop read a windowed copy
    (`origins`, from `harness.plan.state.plan_slots.windowed_origins`), since the planner was shown
    the origin."""
    return {
        **_refusal_shape(outcome, origins=origins),
        "also_stopped": [
            _refusal_shape(sibling, origins=origins) for sibling in outcome.also_stopped
        ],
    }


def _planner_refusal(
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused,
    *,
    plan: PlannerPlan,
    origins: Mapping[str, str],
) -> dict[str, Any]:
    """`_replan_refusal` as the planner reads it, naming the step and
    requirement the model wrote in place of each copy `plan`'s split added
    (`plan_done.authored_report`)."""
    return authored_report(_replan_refusal(outcome, origins=origins), plan)


def _is_dead_end(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> bool:
    """Whether no replan in this turn can get past `outcome` or any other stop of its run.

    The run's other stops are `outcome.also_stopped`. A stop is a dead end when a tool
    refused it in a way `classify_refusal` calls `Disposition.STOP`, when its errors
    are a moved family (`_family_moved`), or when the tool surface failed it for a fault no
    later attempt gets past (`permanent_transport_stop`). A run with any other stop is no dead end.

    It answers another question than the run's remedy
    (`harness.pipeline.execution.outcomes.remedy`). A dead end is a run the planner cannot
    get past by drafting the same brief again with the refusal in hand. The
    remedy says whether a plan from another brief can. A tool's stop another
    source avoids (`facet_not_available`) is a dead end whose remedy is
    `REPLAN`, so `plan_done` gives the orchestrator its plan call back.
    `execute` replans only a run that is no dead end and whose remedy is
    `REPLAN`.
    """
    return all(_stop_is_dead_end(stop) for stop in (outcome, *outcome.also_stopped))


def _stop_is_dead_end(stop: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> bool:
    """Whether one stop of a run is a dead end (`_is_dead_end`)."""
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


def _refusal_shape(
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused, *, origins: Mapping[str, str]
) -> dict[str, Any]:
    """One outcome's own identity and diagnosis, with no `also_stopped` of its own."""
    if isinstance(outcome, MethodChoiceNeeded):
        return {
            "kind": outcome.kind,
            "step_id": outcome.step_id,
            "tool": outcome.tool.name,
            "code": outcome.code,
            "candidates": outcome.candidates,
            "refusal": outcome.refusal.model_dump(mode="json"),
        }
    if isinstance(outcome, RediscoveryNeeded):
        return {
            "kind": outcome.kind,
            "step_id": outcome.step_id,
            "tool": outcome.tool.name,
            "requirement_id": outcome.requirement_id,
            "spec_id": outcome.spec_id,
            # Whatever the refusal itself offered, verbatim, from the same helper
            # `MethodChoiceNeeded.candidates` is minted from at
            # `harness/pipeline/execution/run.py`. A rediscovery with nothing attached sends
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
    """Each plan card row's place, by step id (`harness.cards.plan_card.display.card_rows`).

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
    """Step `step_id`'s progress report, naming the verb it computes
    (`harness.pipeline.surface.arguments.step_verbs`), with its `place` on the plan card, each row
    field `None` when the card shows no row for the step."""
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


def _emit_settled(
    ctx: NodeCtx[GraphEvent],
    plan: PlannerPlan,
    endings: Iterable[StepEnding],
    *,
    run_id: str | None,
) -> None:
    """Emit a `StepSettled` for each of `endings` on `plan`'s steps of run
    `run_id` (`settled_steps`)."""
    if plan.workflow is None:
        return
    for settled in settled_steps(plan.workflow, endings, run_id=run_id):
        ctx.emit(settled)


def _computed_asks(plan: PlannerPlan, answers: Collection[str]) -> list[int]:
    """The number of each ask `plan` answers whose answering steps all
    finished as terminal steps (`answers`, `answer_frames`'s keys)."""
    return [
        number
        for number, row in enumerate(steps_.ask_rows(plan))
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
    step its id, tool, frame ref, store ref, digest and list lines, the notes on how
    those frames were computed (`answer_notes`: family totals and keys left
    out), what a card of each frame states of it: the whole its shares divide
    by (`share_wholes`), who its values leave out (`left_out_clauses`) and the
    step it holds the change of (`change_inputs`), and for an ask `plan` answers
    in part, the part not computed with its reason, as `_ask_status` reports it.
    A plan call's asks are fixed (`plan_start`), so an ask's number names the
    same ask in every plan the call runs."""
    answers = answer_frames(outcome)
    records = {record.step_id: record for record in presentable_steps(outcome)}
    rows = steps_.ask_rows(plan)
    kept = dict(kept or {})
    wholes, left_out = populations.share_wholes(plan), populations.left_out_clauses(plan)
    changes = plan_display.change_inputs(plan)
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
                    "list_lines": records[step].list_lines,
                    "whole": wholes.get(step),
                    "left_out": left_out.get(step),
                    "change_of": changes.get(step),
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
    """`execute`'s `failed_step`, once the replan budget is spent
    (`harness.pipeline.execution.outcomes.failed_step`).

    A stop no tool refused and no evidence check explains is told by its kind
    alone, so its `detail`, which can quote an exception, the ledger's failure
    reason or literal spec ids, is logged.
    """
    for stop in (outcome, *outcome.also_stopped):
        if isinstance(stop, Refused) and stop.payload is None and not stop.issues:
            logger.warning(
                "execute: run %s stopped at step %s as %s: %s",
                stop.run_id,
                stop.step_id,
                stop.refusal.value,
                stop.detail,
            )
    return _worded_step(outcome)


def _each_stop(
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused,
) -> list[dict[str, Any]]:
    """Each stop of `outcome`'s run told alone, as `failed_step` tells the one
    that decides the run's remedy (`_worded_step`), so `plan_done` gives each
    ask the reason of its own stop."""
    alone = outcome.model_copy(update={"also_stopped": ()})
    return [_worded_step(stop) for stop in (alone, *outcome.also_stopped)]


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
    have reads as awaiting approval (`harness.plan.model.plan.Plan`), so its card is
    offered again (`reapprove`), saying why."""
    if plan is None:
        return Next("replan", {"unreadable_plan": True})
    ctx.state["plan"] = plan.model_dump_json()
    return Next("reapprove", plan_card(plan, summary=REAPPROVE_NOTE, refusal_note=REAPPROVE_NOTE))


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
        under the user's approval of the revision, keyed on the conversation
        (`ledger_conversation_id`) so a later turn executing the same revision,
        or this node run again after a crash, carries the run on; per-step
        retry, the per-capability transport policy, the checks that turn a
        step's own declared shape into a refusal, and the completion gate. This
        node reads what comes back and maps it onto the graph's two outgoing
        edges. Before the run, the plan is stored in `run_ledger` under its
        revision (`store_run_plan`), so a later turn that completes the run
        lists its notes. After it, the turn's search readings keep how each
        retrieval was served (`record_served_scopes`), for the answer's basis
        line.

        An `Accepted` run routes "ok" with its presentable terminal steps'
        frame refs (`answer_frames`) and summaries (`presentable_steps`) and,
        when the ledger holds it, the run's standing under `run`
        (`harness.pipeline.execution.completion.run_hand_back`). A completed
        run presents every terminal step: it aliases each terminal frame's
        provenance to the retrieval(s) that feed it, after restoring from the
        ledger the lineage of a run an earlier turn or another process
        computed (`link_accepted_run`); `plan_done` decides its delivery once it
        has described its frames. A run whose derived results are not all
        published with their replay recipes, standing `pending` with its run ID
        or `failed` with the publication's code, presents only its retrieved
        terminal frames, restored and linked the same way, so the agent states
        no derived figure the run has not completed. A run whose progress the
        ledger's store could not record or read (`LedgerUnavailableError`)
        routes "ok" with no frames, standing `unfinished`
        (`harness.pipeline.execution.completion.unrecorded_hand_back`): the
        conversation's next turn carries it on, no replan is spent, and the
        plan stays `EXECUTING`. A run the store could not admit, and that the
        approval admitted none of, stands `not_started` (`run_not_started`):
        nothing runs, nothing carries on, and the plan stays as approved.

        `MethodChoiceNeeded` and `RediscoveryNeeded` route "replan" while the
        budget allows and "ok" with `failed_step` once it is spent, as any
        other `Refused` does. The "replan" refusal names the model's own steps
        and requirements in place of the copies the plan's split added
        (`_planner_refusal`); `failed_step` keeps the copies' ids, and
        `plan_done` maps them where it hands them on, and `stops` tells each
        stop of the run alone (`_each_stop`). A step's stop ends only the steps
        that rest on it, so a stopped run finishes every other step and
        publishes the derived answers that stand. It is recorded failed all the
        same. It hands back its presentable steps' frames and summaries
        (`presentable_steps`: its retrieved ones and its published answers); a
        derived step that answers no ask, or whose publication failed, is
        withheld. Its answer frames have their provenance linked as an
        accepted run's are, and the asks they compute are kept for the plan
        call (`_kept_asks`), so `plan_done` can list them whichever later run,
        unfinished run or planner refusal ends the call. The "ok" route carries
        those frames as final; the "replan" refusal names the asks they compute
        (`computed_asks`), since the new plan runs from the start.

        Two cases close the turn on the failed step at once, with the refusal's
        own remedy and no replan spent, so the budget does not go on
        reproducing the identical failing call. One is a run whose every stop
        is a dead end no replan reaches (`_is_dead_end`): a plain `Refused`
        whose own `payload` is a `ToolFailure`
        `harness.pipeline.execution.classify.classify_refusal` calls
        `Disposition.STOP`, or an evidence stop failing on
        `stat_var_family_moved` and nothing that move does not explain
        (`_family_moved`), whose family a replan in this turn would approve
        again as it was. The other is a run whose remedy
        (`harness.pipeline.execution.outcomes.remedy` of its `failed_step`,
        decided by its most severe stop) is anything but `REPLAN`: a service
        that did not answer, a fact the user decides on, or a fault of the
        system, which a second approval would not get past.
        `Refused(NOT_APPROVED)` and `Refused(STALE_REVISION)` mean the
        workflow's own `approve` node let through a plan it should not have; a
        replan would loop on the same defect, so those raise.

        Each step's progress report is emitted as it arrives (`StepProgress`).
        Once the run returns, each step's ending is emitted (`StepSettled`)
        before anything else is read: the one the executor recorded as the step
        ended, else the one its outcome states
        (`harness.pipeline.execution.outcomes.step_endings`). A run that
        raises, from the ledger's fault or a defect, has no outcome: each
        ending the executor recorded is emitted, and Studio closes every other
        step's open line failed, with the ledger fault's hand-back or the
        turn's error. A Stop that cancels the node ends the run with it,
        recorded failed (`StopScope.turn_stopped`). A client that left, or a
        lost lease, cancels the node and leaves the run unfinished: the
        conversation's next turn carries it on (`harness.graph.nodes.resume`),
        as does this node run again from the cursor.

        The studio's interrupt route usually admits the run in the save that
        records the approval, with the same candidate and key, and stores its
        plan, which this node's store of it leaves as it is; the node's
        admission then finds the run and computes it, counting no resume. A
        store that cannot record that admission leaves the run the approval
        admitted (`APPROVED_RUN_KEY`) held, standing `unfinished` under its id,
        for the next turn to carry on; with none admitted it stands
        `not_started`. A run whose `Start` the store keeps refusing stays
        `admitted` and is carried on by each later turn
        (`harness.graph.nodes.resume`), each counting a resume, until it fails
        `computation_abandoned` at `MAX_PUBLICATION_RESUMES`. A turn that
        closes `abandoned` or `failed` between the approval and this node
        leaves that run unfinished for the next turn to carry on, as a crash
        after this node's admission does; only a Stop, which closes the turn
        `cancelled`, ends it.

        A plan stored in a shape this release does not read (`readable_plan`)
        runs nothing and spends no replan: it routes `"replan"` with
        `{"unreadable_plan": True}`, and `planner` drafts the question from the
        start. An approval stored over a field the plan does not have reads as
        awaiting approval (`harness.plan.model.plan.Plan`), so nothing runs and
        the node routes `"reapprove"`, offering its card again (`_not_run`).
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
        verbs = step_verbs(plan.workflow)
        try:
            places = _card_places(plan)
        except Exception:
            # The places only label the step lines, so the plan runs without them.
            logger.exception("execute: no plan card places for plan version %s", plan.version)
            places = {}
        approved_run = APPROVED_RUN_SLOT.read(ctx.state)
        revision = plan_revision(plan)
        # Each step's ending, by step id, as the executor recorded it.
        endings: dict[str, StepEnding] = {}
        await store_run_plan(run_ledger, revision=revision, plan=plan)

        def on_step_ended(ending: StepEnding) -> None:
            endings[ending.step_id] = ending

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
                on_step_ended=on_step_ended,
                cancel_ends_run=lambda: ctx.stop.turn_stopped,
            )
        except Exception as exc:
            # Each line still open closes failed with the turn's error
            # (`harness.studio.translate.translator.Translator`), or with the ledger
            # fault's hand-back below. A fault emitting the endings is logged,
            # so the run's own exception is the one raised.
            try:
                _emit_settled(
                    ctx,
                    plan,
                    step_endings(endings, None),
                    run_id=getattr(exc, "run_id", None)
                    or (approved_run if isinstance(approved_run, str) else None),
                )
            except Exception:
                logger.exception("execute: no step endings for the run that raised")
            if not isinstance(exc, LedgerUnavailableError):
                raise
            # A run the approval admitted is held whatever this admission
            # met, for the next turn to carry on.
            held = exc.run_id or (approved_run if isinstance(approved_run, str) else None)
            if held is not None:
                # The run is admitted and unfinished: the plan is executing.
                ctx.state["plan"] = plan.start_execution().model_dump_json()
            return Next("ok", _without_figures(plan.version, run=unrecorded_hand_back(held)))
        workflow = plan.workflow
        assert workflow is not None, "an approved plan always carries a workflow"
        # The endings only close the step lines, so a fault emitting them is
        # logged and the run's result stands.
        try:
            _emit_settled(
                ctx,
                plan,
                step_endings(endings, outcome, checks=answer_checks(workflow, CAPABILITIES)),
                run_id=outcome.run_id,
            )
        except Exception:
            logger.exception("execute: no step endings for run %s", outcome.run_id)
        ctx.state["plan"] = finished.model_dump_json()
        record_served_scopes(ctx.state, tool_surface, outcome)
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
                    plan=finished,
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
                    # (`harness.pipeline.execution.run.Run.execute`), so every entry here is a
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
        if isinstance(outcome, Refused) and outcome.refusal in (
            RefusalKind.NOT_APPROVED,
            RefusalKind.STALE_REVISION,
        ):
            raise RuntimeError(
                "the approve node let a plan reach execute that execute_approved_plan refused "
                f"as {outcome.refusal.value}: {outcome.detail}"
            )
        # A dead end: a tool's STOP refusal or a family that moved since
        # approval, for every stop of the run. No replan in this turn can fix
        # it, so none is spent, and the planner's re-proposal (which would
        # reproduce the same failure) never runs. A run a new plan does not
        # get past (its deciding stop's remedy, `failed_step`) waits, is the
        # user's or is the system's, so it never reaches the planner either,
        # whose draft would ask the user to approve again.
        replannable = not _is_dead_end(outcome) and remedy(failed_step(outcome)) is Remedy.REPLAN
        answers = answer_frames(outcome)
        link_evidence_to_terminal_frames(tool_surface, outcome, workflow=workflow, plan=finished)
        if finished.asks:
            ORCHESTRATOR_KEPT_ASKS_SLOT.write(
                ctx.state,
                _kept_asks(
                    ORCHESTRATOR_KEPT_ASKS_SLOT.read(ctx.state),
                    tool_surface,
                    outcome,
                    plan=finished,
                    revision=revision,
                ),
            )
        replans = int(ctx.state.get("replans", 0))
        if replannable and replans < MAX_REPLANS:
            ctx.state["replans"] = replans + 1
            ORCHESTRATOR_REPLANNED_STOP_SLOT.write(
                ctx.state, shown_stop(_worded_step(outcome), finished)
            )
            refusal = _planner_refusal(outcome, plan=finished, origins=windowed_origins(ctx.state))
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
                # that finished is final (`answer_frames`):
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
                "stops": _each_stop(outcome),
            },
        )

    return Node(run=execute)
