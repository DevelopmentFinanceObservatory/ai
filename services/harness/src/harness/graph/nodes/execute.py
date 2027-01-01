"""The `execute` node: runs the approved plan's compiled workflow and maps its outcome onto the
node's edges.
"""

from __future__ import annotations

import logging
from collections.abc import (
    Collection,
    Container,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import Any, cast

from harness.agents.host.events import GraphEvent, StepProgress
from harness.agents.planner.translate.asked_prices import share_prices
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card import populations
from harness.cards.plan_card import steps as steps_
from harness.cards.plan_card.sentences import worded_fix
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
    EvidenceRecord,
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
    stop_step,
)
from harness.pipeline.execution.records import FetchSeriesStats, LabelRefs
from harness.pipeline.surface.arguments import step_verbs
from harness.pipeline.surface.capabilities import CAPABILITIES
from harness.pipeline.surface.context import ledger_conversation_id
from harness.pipeline.surface.tool_surface import ProgressReport, ToolSurface
from harness.plan.card import plan_card
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.plan import plan_revision
from harness.plan.state.plan_slots import (
    DECLINE_REASONS_SLOT,
    PRICES_MOVED_SLOT,
    windowed_origins,
)
from harness.plan.state.slot import SessionState
from harness.plan.terms.records import Severity
from harness.turn.node import Next, Node, NodeCtx
from harness.turn.price_gate import moved_prices, plan_money
from harness.turn.slots.keys import (
    APPROVED_RUN_SLOT,
    ORCHESTRATOR_KEPT_ASKS_SLOT,
    ORCHESTRATOR_REPLANNED_STOP_SLOT,
)
from harness.turn.slots.searches import readable_plan
from harness.turn.slots.units import money_items

logger = logging.getLogger(__name__)

REAPPROVE_NOTE = "This plan needs approving again before it runs. Nothing in it has changed."

# Execution-triggered replans per turn. Each one is a new plan card and a new approval.
MAX_REPLANS = 1


def _replan_refusal(
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused,
    *,
    origins: Mapping[str, str],
) -> dict[str, Any]:
    """The refusal payload the planner reads on a "replan" route, with the run's other stops under
    `also_stopped`.

    A spec_id is its origin's when the stop read a windowed copy, since the planner was shown the
    origin.
    """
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
    """`_replan_refusal` naming the step and requirement the model wrote in place of each copy the
    plan's split added.
    """
    return authored_report(_replan_refusal(outcome, origins=origins), plan)


def _is_dead_end(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> bool:
    """Whether no replan of the same brief can get past any stop of the run.

    The run's `remedy` answers another question: whether a plan from another brief can. A tool's
    stop another source avoids (`facet_not_available`) is a dead end whose remedy is `REPLAN`, so
    the orchestrator gets its plan call back. `execute` replans only a run that is no dead end and
    whose remedy is `REPLAN`.
    """
    return all(_stop_is_dead_end(stop) for stop in (outcome, *outcome.also_stopped))


def _stop_is_dead_end(stop: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> bool:
    if not isinstance(stop, Refused):
        return False
    if permanent_transport_stop(stop):
        return True
    return stop.payload is not None and classify_refusal(stop.payload) is Disposition.STOP


def _refusal_shape(
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused, *, origins: Mapping[str, str]
) -> dict[str, Any]:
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
            # Verbatim. A rediscovery with nothing attached would send the planner back to search
            # with nothing to choose from.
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
    """Where a step sits on the plan card. `position` is 1-based."""

    position: int
    count: int
    description: str
    gives_answer: bool


def _card_places(plan: PlannerPlan) -> dict[str, _CardPlace]:
    """Each plan card row's place, by step id. The card's rows give the count, so a step the card
    folds away has no place and the count matches the card the user approved.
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
    evidence: Iterable[EvidenceRecord] = (),
) -> None:
    if plan.workflow is None:
        return
    for settled in settled_steps(plan.workflow, endings, run_id=run_id, evidence=evidence):
        ctx.emit(settled)


def _computed_asks(plan: PlannerPlan, answers: Collection[str]) -> list[int]:
    """The number of each ask whose answering steps all finished as terminal steps."""
    return [
        number
        for number, row in enumerate(steps_.ask_rows(plan))
        if row["answered_by"]
        and all(step in answers for step in cast("list[str]", row["answered_by"]))
    ]


def _moved_prices(state: SessionState, plan: PlannerPlan, answers: Container[str]) -> list[str]:
    """What the reader is told of prices that changed: what pricing said of an edited plan, else
    that the money shown is in another unit than the money shown last, then the prices its shares
    are calculated in.
    """
    terminal = plan.translation.terminal if plan.translation is not None else ()
    stopped = [step for step in terminal if step not in answers]
    said = PRICES_MOVED_SLOT.read(state) or moved_prices(state, plan_money(state, plan, stopped))
    return [*said, *share_prices(state, plan, stopped)]


def _kept_asks(
    kept: Mapping[str, Any] | None,
    tool_surface: ToolSurface | None,
    outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused,
    *,
    plan: PlannerPlan,
    revision: str,
    reasons: Mapping[int, str],
    state: SessionState,
    moved: Sequence[str] = (),
) -> dict[str, Any]:
    """`kept` with each ask this run computed set to its answer frames.

    They are stored under the revision of the plan the run executed, whose steps the step ids name.
    A plan call's asks are fixed, so an ask's number names the same ask in every plan the call runs.
    """
    answers = answer_frames(outcome)
    records = {record.step_id: record for record in presentable_steps(outcome)}
    rows = steps_.ask_rows(plan, reasons)
    asks = plan_display.shown_asks(plan)
    kept = dict(kept or {})
    terminal = plan.translation.terminal if plan.translation is not None else ()
    wholes, left_out = populations.share_wholes(plan), populations.left_out_clauses(plan)
    changes = plan_display.change_inputs(plan)
    for number in _computed_asks(plan, answers):
        row = rows[number]
        steps = cast("list[str]", row["answered_by"])
        kept[str(number)] = {
            "plan_revision": revision,
            "ask": asks[number],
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
            "totals": [
                *moved,
                *answer_notes(tool_surface, outcome, plan=plan, terminals=steps),
            ],
            "money": money_items(
                plan_money(state, plan, [step for step in terminal if step not in steps])
            ),
        }
        if row["declined"] is not None:
            kept[str(number)]["not_computed"] = {
                "part": row["not_computed"],
                "reason": row["reason"],
            }
    return kept


def _log_stop(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> None:
    """Log each step the run stopped at and its codes. The words of a stop can quote the user, so
    the lines leave them out.
    """
    for stop in (outcome, *outcome.also_stopped):
        codes: list[str]
        if isinstance(stop, Refused):
            payload = stop.payload
            codes = [
                stop.refusal.value,
                *([payload.code] if payload is not None else []),
                *(issue.code.value for issue in stop.issues if issue.severity is Severity.ERROR),
            ]
        else:
            codes = [stop.kind, str(stop_step(stop)["code"])]
        logger.warning(
            "execute: run %s stopped at step %s with %s",
            stop.run_id,
            stop.step_id,
            ", ".join(dict.fromkeys(codes)),
        )


def _failed_step(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> dict[str, Any]:
    """`execute`'s `failed_step`. A stop no tool refused and no evidence check explains is told by
    its kind alone, and its `detail`, which can quote an exception or literal spec ids, is only
    logged.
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
    """Each stop of the run told alone, so `plan_done` gives each ask the reason of its stop."""
    alone = outcome.model_copy(update={"also_stopped": ()})
    return [_worded_step(stop) for stop in (alone, *outcome.also_stopped)]


def _worded_step(outcome: MethodChoiceNeeded | RediscoveryNeeded | Refused) -> dict[str, Any]:
    failed = failed_step(outcome)
    if isinstance(fix := failed.get("fix"), Mapping):
        failed["fix"] = worded_fix(failed["code"], fix)
    return failed


def _without_figures(plan_version: int, *, run: dict[str, Any]) -> dict[str, Any]:
    """The output for a run whose progress the ledger could not record or read: nothing for the
    agent to quote or chart.
    """
    return {
        "frame_refs": [],
        "frame_ref_steps": [],
        "plan_version": plan_version,
        "step_summaries": [],
        "stat_var_totals": [],
        "run": run,
    }


def _not_run(ctx: NodeCtx[GraphEvent], plan: PlannerPlan | None) -> Next:
    """Where `execute` goes for a plan it does not run. No replan is spent on an unreadable plan. An
    approval stored over a field the plan does not have reads as awaiting approval, so its card
    is offered again.
    """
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
    async def execute(ctx: NodeCtx[GraphEvent], node_input: Any) -> Next:
        """Run the approved plan's workflow and hand back its presentable frames, or the refusal to
        replan on.

        The run is keyed on the conversation and the revision, so a later turn, or this node run
        again after a crash, carries it on. The plan is stored first, so that turn can list its
        notes. Only a Stop ends the run with the turn: a client that left or a lost lease leaves it
        unfinished.

        `NOT_APPROVED` and `STALE_REVISION` mean `approve` let through a plan it should not have,
        and a replan would loop on that, so they raise.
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
            # A fault emitting the endings is logged, so the run's exception is the one raised.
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
            # A run the approval admitted is held whatever this admission met, for the next turn to
            # carry on.
            held = exc.run_id or (approved_run if isinstance(approved_run, str) else None)
            if held is not None:
                ctx.state["plan"] = plan.start_execution().model_dump_json()
            return Next("ok", _without_figures(plan.version, run=unrecorded_hand_back(held)))
        workflow = plan.workflow
        assert workflow is not None, "an approved plan always carries a workflow"
        # The endings only close the step lines, so a fault emitting them is logged and the run's
        # result stands.
        try:
            _emit_settled(
                ctx,
                plan,
                step_endings(endings, outcome, checks=answer_checks(workflow, CAPABILITIES)),
                run_id=outcome.run_id,
                evidence=outcome.evidence,
            )
        except Exception:
            logger.exception("execute: no step endings for run %s", outcome.run_id)
        ctx.state["plan"] = finished.model_dump_json()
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
                    # Parallel to `frame_refs`. Every entry is a terminal step's, and a DAG can have
                    # more than one.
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
                    # The step ids above name steps of this revision's plan.
                    "plan_revision": revision,
                    "step_summaries": [
                        StepSummary.of_record(step)._asdict()
                        for step in presentable_steps(outcome, published=published)
                        if step.digest
                    ],
                    "stat_var_totals": [
                        *_moved_prices(ctx.state, finished, answers),
                        *answer_notes(tool_surface, outcome, plan=finished, terminals=answers),
                    ],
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
        _log_stop(outcome)
        # No replan is spent where the planner's proposal would reproduce the failure, or where the
        # remedy is to wait, the user's or the system's, since its draft would only ask the user to
        # approve again.
        replannable = not _is_dead_end(outcome) and remedy(failed_step(outcome)) is Remedy.REPLAN
        answers = answer_frames(outcome)
        link_evidence_to_terminal_frames(tool_surface, outcome, workflow=workflow, plan=finished)
        moved = _moved_prices(ctx.state, finished, answers)
        if finished.asks:
            ORCHESTRATOR_KEPT_ASKS_SLOT.write(
                ctx.state,
                _kept_asks(
                    ORCHESTRATOR_KEPT_ASKS_SLOT.read(ctx.state),
                    tool_surface,
                    outcome,
                    plan=finished,
                    revision=revision,
                    reasons=DECLINE_REASONS_SLOT.read(ctx.state),
                    state=ctx.state,
                    moved=moved,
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
                # Parallel to `frame_refs`. A finished terminal step is final, and its frame answers
                # the asks it serves. `plan_done` does not list any other step's frame.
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
                "stat_var_totals": [
                    *moved,
                    *answer_notes(tool_surface, outcome, plan=finished),
                ],
                "failed_step": _failed_step(outcome),
                "stops": _each_stop(outcome),
            },
        )

    return Node(run=execute)
