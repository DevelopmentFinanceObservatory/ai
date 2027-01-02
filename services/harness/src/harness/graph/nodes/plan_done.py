"""The `plan_done` node: hands the agent what its plan computed, what failed, and each ask's status,
or the planner's refusal.
"""

from __future__ import annotations

import json
import logging
from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from analysis_mcp.digest.shared import RESULT_WARNING_BULLET, RESULT_WARNINGS_HEADING
from common.mcp.allowance import ALLOWANCE_EXHAUSTED
from common.mcp.warning_audience import for_model
from data_mcp.refusals.codes import ToolErrorCode

from harness.agents.host.events import GraphEvent
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card import populations
from harness.cards.plan_card import steps as steps_
from harness.cards.plan_card.sentence_tables import StopCode, decline_reason
from harness.cards.plan_card.sentences import failure_cause, failure_sentence
from harness.cards.records.plan import PlanAsk, PlanRecord, PlanSeries
from harness.cards.records.text import AlignedBasis, aligned_basis
from harness.graph.delivery import Delivery, deliver, frame_read
from harness.graph.nodes.orchestrate import AgentHandBack
from harness.pipeline.execution.classify import ExecutorCode
from harness.pipeline.execution.ledger import RunLedger
from harness.pipeline.execution.outcomes import (
    WHOLE_RUN_REFUSALS,
    ListLines,
    Remedy,
    StepRecord,
    remedy,
)
from harness.pipeline.results import ProblemCode
from harness.plan.model.plan import Plan, split_of
from harness.plan.model.text import authored_text
from harness.plan.search.alternatives import settled_alternatives
from harness.plan.state.plan_slots import (
    ASK_BREAKDOWNS_SLOT,
    ASKS_ACROSS_YEARS_SLOT,
    ASKS_SLOT,
    DECLINE_REASONS_SLOT,
    WINDOWED_PINS_SLOT,
    aligned_pins,
    aligned_stated_pins,
)
from harness.plan.state.slot import SessionState
from harness.turn.executor import Executor
from harness.turn.node import Next, Node, NodeCtx
from harness.turn.price_gate import plan_money
from harness.turn.slots.frames import (
    PlanStepRef,
    frame_id_for,
    plan_step_ref,
    register_frames,
    variables_numbered,
)
from harness.turn.slots.keys import (
    ORCHESTRATOR_AMENDMENTS_SLOT,
    ORCHESTRATOR_CALLS_SLOT,
    ORCHESTRATOR_GIVEN_BACK_ASKS_SLOT,
    ORCHESTRATOR_KEPT_ASKS_SLOT,
    ORCHESTRATOR_LEFT_ASKS_SLOT,
    ORCHESTRATOR_PLAN_FAILED_STATUS,
    ORCHESTRATOR_PLAN_RAN_STATUS,
    ORCHESTRATOR_PLAN_RECORDS_SLOT,
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
    ORCHESTRATOR_REPLANNED_STOP_SLOT,
    ORCHESTRATOR_RETRY_NOTE_SLOT,
    ORCHESTRATOR_SPECS_SLOT,
    ORCHESTRATOR_UNAVAILABLE_SLOT,
)
from harness.turn.slots.searches import conversation_readings, readable_plan
from harness.turn.slots.units import (
    items_money,
    own_block,
    record_user_priced,
    show_money,
    unit_defaults,
)

logger = logging.getLogger(__name__)

# Characters of planner text a hand-back may have per field and per step summary, and of the plan
# record. A step summary that declares its list lines may pass it up to `_LISTED_HAND_BACK_CEILING`.
# A larger plan record folds steps first and loses decisions last.
_HAND_BACK_CAP = 800
_LISTED_HAND_BACK_CEILING = 2 * _HAND_BACK_CAP
# Characters of a step summary that hands back a limited ranking.
_WHOLE_RANKING_CHARS = 3_000
_PLAN_RECORD_CHARS = 2_000


def _named_plan_step(revision: object, step_id: object, *, frame_ref: object) -> PlanStepRef | None:
    """The plan step `step_id` names. A hand-back or kept ask stored without a plan revision logs a
    warning, since its frame then names no plan step.
    """
    ref = plan_step_ref(revision, step_id)
    if ref is None and isinstance(step_id, str) and step_id:
        logger.warning(
            "plan_done: step %s of frame %s carries no plan revision", step_id, frame_ref
        )
    return ref


class StepSummary(NamedTuple):
    """A step's digest and what its hand-back is cut by.

    `ranked_before_limit` is how many entries a `rank` with a `limit` ranked. `list_lines` is `()`
    when the digest declares no list lines, and `None` when the producer declared nothing or the
    summary was stored without it. `cautions` are the step's warnings a model reads.
    """

    digest: str
    tool: str | None = None
    rows: int | None = None
    ranked_before_limit: int | None = None
    list_lines: tuple[ListLines, ...] | None = None
    cautions: tuple[str, ...] = ()

    @classmethod
    def of_record(cls, record: StepRecord) -> StepSummary:
        return cls(
            record.digest,
            record.tool.name,
            record.row_count,
            record.ranked_before_limit,
            record.list_lines,
            tuple(warning.message for warning in for_model(record.warnings)),
        )

    @classmethod
    def of(cls, stored: str | Mapping[str, Any]) -> StepSummary:
        """The summary `execute` hands over, or a plain digest string."""
        if isinstance(stored, str):
            return cls(stored)
        return cls(
            str(stored["digest"]),
            stored.get("tool"),
            stored.get("rows"),
            stored.get("ranked_before_limit"),
            None
            if (runs := stored.get("list_lines")) is None
            else tuple((start, end) for start, end in runs),
            tuple(stored.get("cautions") or ()),
        )


def _hand_back_text(summary: StepSummary) -> str:
    """`summary` as the orchestrator reads it, cut to its bound so that no list reads as whole when
    it is not.

    A digest that declares its list lines drops whole runs of them, the last first, and counts what
    it dropped. Every other line stays, up to `_LISTED_HAND_BACK_CEILING`. Any other digest keeps
    the leading lines that fit and counts the rest.

    A limited ranking is known by `ranked_before_limit`, which no `/v2` answer sets. Every caution
    reaches the orchestrator: unless the digest is within its bound and states each, they come
    first, beside the bound.
    """
    if not summary.cautions:
        return _digest_within_bound(summary)
    digest = summary.digest
    cut = _digest_within_bound(summary)
    if cut == digest and all(caution in digest for caution in summary.cautions):
        return digest
    cautions = "\n".join(
        [RESULT_WARNINGS_HEADING, *(f"{RESULT_WARNING_BULLET}{each}" for each in summary.cautions)]
    )
    rest = _digest_within_bound(summary._replace(digest=_without_cautions(digest)))
    return f"{cautions}\n\n{rest}" if rest else cautions


def _without_cautions(digest: str) -> str:
    return "\n\n".join(
        section
        for section in digest.split("\n\n")
        if section.split("\n", 1)[0] != RESULT_WARNINGS_HEADING
    )


def _digest_within_bound(summary: StepSummary) -> str:
    ranking = summary.tool == "rank" and summary.ranked_before_limit is not None
    bound = _WHOLE_RANKING_CHARS if ranking else _HAND_BACK_CAP
    digest = summary.digest
    if len(digest) <= bound:
        return digest
    lines = [(line, 1 if line.strip() else 0) for line in digest.splitlines()]
    runs = summary.list_lines
    if runs is None or (runs and runs[-1][1] > len(lines)):
        return _leading_lines(lines, bound)
    ceiling = max(bound, _LISTED_HAND_BACK_CEILING)
    shown = _without_list_lines(lines, runs, bound)
    if _length(shown) > bound:
        # The other lines alone pass the bound, so dropping a run makes room for nothing: drop runs
        # only as the ceiling needs.
        shown = _without_list_lines(lines, runs, ceiling)
    if _length(shown) <= ceiling:
        return "\n".join(line for line, _ in shown)
    return _leading_lines(shown, ceiling)


# A hand-back line and how many of the digest's lines with words it stands for.
type _Shown = tuple[str, int]


def _without_list_lines(
    lines: Sequence[_Shown], runs: Sequence[ListLines], bound: int
) -> list[_Shown]:
    """`lines` with whole runs dropped, the last first, until the text fits `bound`, and one count
    line for each stretch of dropped runs.
    """
    shown = list(lines)
    if _length(shown) <= bound:
        return shown
    for kept in range(len(runs) - 1, -1, -1):
        shown = list(lines[: runs[kept][0]])
        at = runs[kept][0]
        # Lines with words dropped since the last kept line.
        left = 0
        for start, end in runs[kept:]:
            if start > at:
                shown.extend(_counted(left))
                shown.extend(lines[at:start])
                left = 0
            left += sum(words for _, words in lines[start:end])
            at = end
        shown.extend(_counted(left))
        shown.extend(lines[at:])
        if _length(shown) <= bound:
            break
    return shown


def _counted(left: int) -> list[_Shown]:
    return [(_left_out(left), left)] if left else []


def _length(lines: Sequence[_Shown]) -> int:
    return sum(len(line) + 1 for line, _ in lines) - 1 if lines else 0


def _leading_lines(lines: Sequence[_Shown], bound: int) -> str:
    """The leading `lines` that fit `bound` with a line counting the rest, or the first line cut at
    a word when even it does not fit.
    """
    for kept in range(len(lines) - 1, 0, -1):
        text = "\n".join([*(line for line, _ in lines[:kept]), *_count_line(lines[kept:])])
        if len(text) <= bound:
            return text
    marker = _count_line(lines[1:])
    room = bound - sum(len(line) + 1 for line in marker) - len("…")
    first = lines[0][0][:room].rsplit(" ", 1)[0].rstrip(":.,; ")
    return "\n".join([f"{first}…", *marker])


def _count_line(lines: Sequence[_Shown]) -> list[str]:
    return [line for line, _ in _counted(sum(words for _, words in lines))]


def _left_out(count: int) -> str:
    return f"{count} more {'line is' if count == 1 else 'lines are'} left out."


def _give_plan_back(ctx: NodeCtx[GraphEvent]) -> bool:
    """Give the orchestrator its plan call back, once a turn, and say whether it was given. After a
    stopped run, call it only when a new plan is the remedy. The workflow's replan cap is
    untouched.
    """
    calls = dict(ORCHESTRATOR_CALLS_SLOT.read(ctx.state))
    if calls.get("plan_given_back"):
        return False
    calls["plan"] = 0
    calls["plan_given_back"] = True
    ORCHESTRATOR_CALLS_SLOT.write(ctx.state, calls)
    return True


def _worded_as(
    failed: Mapping[str, Any],
) -> tuple[object, object, Mapping[str, object] | None]:
    """The code, retry mode and `fix` the user's words for `failed` are read from. A fault of the
    system reads as `internal_error`, whatever its code's class, so the user reads it as the
    system's fault.
    """
    past = remedy(failed)
    if past is Remedy.SYSTEM:
        return ExecutorCode.INTERNAL_ERROR.value, None, None
    retry_mode = failed.get("retry_mode")
    if past is Remedy.WAIT and retry_mode is None:
        # A stop no tool refused, such as a transport stop, states no mode.
        retry_mode = "retry_after_delay"
    fix = failed.get("fix")
    return failed.get("code"), retry_mode, fix if isinstance(fix, Mapping) else None


def _user_sentence(failed: Mapping[str, Any]) -> str:
    return failure_sentence(*_worded_as(failed))


def _user_cause(failed: Mapping[str, Any]) -> str:
    """What happened at `failed`, without the sentence's advice."""
    code, _, fix = _worded_as(failed)
    return failure_cause(code, fix)


def _user_remedy(failed: Mapping[str, Any]) -> str | None:
    """The remedy in the tool's or the evidence check's words, `None` for a fault of the system or a
    service that did not answer, which leave the user nothing to do but what their sentence says.
    """
    text = failed.get("remedy")
    if not text or remedy(failed) in (Remedy.SYSTEM, Remedy.WAIT):
        return None
    return str(text)[:_HAND_BACK_CAP]


def _after_stop(
    ctx: NodeCtx[GraphEvent], failed: Mapping[str, Any], plan: Plan | None
) -> tuple[str, bool]:
    """The end of the lead the agent reads after a stopped run, and whether the plan call was given
    back.

    `REPLAN` gives it back once a turn, held to the stopped plan's asks, with a note for the next
    card. Any other remedy, and a `REPLAN` once the turn's new plan is spent, ends on the user's
    sentence for the failure.
    """
    past = remedy(failed)
    if past is Remedy.REPLAN and _give_plan_back(ctx):
        ORCHESTRATOR_RETRY_NOTE_SLOT.write(ctx.state, _retry_note(plan, failed))
        ORCHESTRATOR_GIVEN_BACK_ASKS_SLOT.write(ctx.state, _stopped_asks(ctx.state, plan))
        return " A brief that avoids the failure may be planned once more.", True
    advice = _user_remedy(failed)
    sentence = _user_cause(failed) if advice else _user_sentence(failed)
    match past:
        case Remedy.REPLAN:
            tail = f" The turn's one new plan is spent. Tell the user: {sentence}"
        case Remedy.WAIT:
            tail = (
                " A data service did not answer, and no new plan gets past that this turn. "
                f"Tell the user: {sentence}"
            )
        case Remedy.USER:
            spent = failed.get("code") == ALLOWANCE_EXHAUSTED
            ways = "plan, fetch or calculation" if spent else "plan"
            tail = f" No other {ways} this turn gets past it. Tell the user: {sentence}"
        case Remedy.SYSTEM:
            tail = (
                f" No other plan this turn gets past it. Tell the user: {sentence} The fault is "
                "the system's: do not ask the user to change the question."
            )
    if advice:
        tail += f" Tell the user what they can do about it: {advice}"
    return tail, False


def _stopped_asks(state: SessionState, plan: Plan | None) -> dict[str, Any]:
    """The asks a plan call given back is held to: those of `plan` less the ones the user's
    amendment removed, numbered afresh, or the asks the plan call stated when there is no plan to
    read.
    """
    if plan is None or not plan.asks:
        return {
            "asks": list(ASKS_SLOT.read(state)),
            "ask_breakdowns": [
                breakdown.model_dump(mode="json") for breakdown in ASK_BREAKDOWNS_SLOT.read(state)
            ],
            "asks_across_years": list(ASKS_ACROSS_YEARS_SLOT.read(state)),
        }
    kept = [number for number in range(len(plan.asks)) if number not in plan.dropped_asks]
    renumbered = {number: index for index, number in enumerate(kept)}
    return {
        "asks": [plan.asks[number] for number in kept],
        "ask_breakdowns": [
            breakdown.model_copy(update={"ask": renumbered[breakdown.ask]}).model_dump(mode="json")
            for breakdown in plan.ask_breakdowns
            if breakdown.ask in renumbered
        ],
        "asks_across_years": [
            renumbered[number] for number in plan.asks_across_years if number in renumbered
        ],
    }


def shown_stop(failed: Mapping[str, Any], plan: Plan) -> dict[str, Any]:
    """`failed` on the step of `plan` the stop landed on, named as the user reads it."""
    shown = shown_failure(failed, plan, _stop_causes(plan, failed.get("step_id")))
    assert shown is not None
    return shown


def _retry_note(plan: Plan | None, failed: Mapping[str, Any]) -> str:
    """What the next plan card says before it. The new plan is the way past the failure, so the note
    gives no advice. A step whose label cannot be read is "a step", since the note never fails
    the turn.
    """
    step_id = failed.get("step_id")
    if not step_id:
        opening = "The approved plan could not run."
    else:
        label = _card_label_of(plan, step_id)
        opening = f"The approved plan stopped at {f'the step “{label}”' if label else 'a step'}."
    return (
        f"{opening} {_user_cause(failed)} This new plan is drafted to get past it, so it needs "
        "your approval."
    )


def _card_label_of(plan: Plan | None, step_id: object) -> str | None:
    """`None` also when the card cannot be drawn."""
    if plan is None or plan.translation is None or plan.workflow is None:
        return None
    try:
        rows = plan_display.card_rows(plan)
    except Exception:
        logger.warning("plan_done: the card of the stopped plan could not be drawn", exc_info=True)
        return None
    return next((str(row["label"]) for row in rows if row["id"] == step_id), None)


class StoppedStep(NamedTuple):
    """The step the stop landed on, and the stop as `execute` tells it alone."""

    landed_at: str
    stop: Mapping[str, Any]


def _stops_of(node_input: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Each stop of the run, the one that decides its remedy (`failed_step`) first."""
    failed = node_input.get("failed_step")
    if not failed:
        return []
    others = [
        stop
        for stop in node_input.get("stops", ())
        if (stop["step_id"], stop.get("code")) != (failed.get("step_id"), failed.get("code"))
    ]
    return [failed, *others]


def _ending_stop(stops: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The first of `stops` that ended the whole run, or `None` when each ended only the steps that
    rest on it.
    """
    return next(
        (
            stop
            for stop in stops
            if stop.get("step_id") is None or stop.get("code") in WHOLE_RUN_REFUSALS
        ),
        None,
    )


def _stopped_steps(plan: Plan, stops: Sequence[Mapping[str, Any]]) -> dict[str, StoppedStep]:
    """Each step `stops` stopped, told by its stop when it has one, else by the first of those it
    rests on.
    """
    own: dict[str, StoppedStep] = {}
    rests: dict[str, StoppedStep] = {}
    for stop in stops:
        for step, landed_at in _stop_causes(plan, stop.get("step_id")).items():
            told = own if step == landed_at else rests
            told.setdefault(step, StoppedStep(landed_at, stop))
    return rests | own


def _ask_status(
    ask: PlanAsk,
    ran: Mapping[str, dict[str, Any]],
    stopped: Mapping[str, StoppedStep],
    reason: str | None = None,
) -> dict[str, Any]:
    """One ask as `plan_done` reports it: dropped, declined, or each step answering it with its
    status.

    `ran` has each final step that produced a frame. Any other step is `failed` when it is in
    `stopped`, and `not_run` otherwise, which covers a derived step whose frame is withheld because
    it is not published.
    """
    if ask.dropped:
        return _dropped_status(ask.ask)
    if ask.declined is not None and not ask.outputs:
        return {"ask": ask.ask, "declined": decline_reason(ask.declined, reason)}

    def failure(step: str) -> dict[str, str]:
        landed_at, stop = stopped[step]
        entry = {"status": "failed", "failed_at": landed_at}
        if stop.get("code"):
            entry["code"] = str(stop["code"])
        return entry

    status: dict[str, Any] = {
        "ask": ask.ask,
        "answered_by": [
            {
                "step": step,
                **ran.get(step, failure(step) if step in stopped else {"status": "not_run"}),
            }
            for step in ask.outputs
        ],
    }
    if ask.declined is not None:
        status["not_computed"] = {
            "part": ask.not_computed or ask.ask,
            "reason": decline_reason(ask.declined, reason),
        }
    return status


_DROPPED = "The user's amendment removed this ask from the plan; nothing computes it."


_LEFT_OUT_OPENING = (
    "No plan answers the parts of the question in asks_left_out. Open the reply with what "
    "was not answered and why, as each entry's reason says."
)


def _dropped_status(ask: str) -> dict[str, Any]:
    return {"ask": ask, "dropped": _DROPPED}


_NOT_COMPUTED = frozenset({"failed", "not_run"})


def _computed(ask: Mapping[str, Any]) -> bool:
    entries = ask.get("answered_by") or ()
    return bool(entries) and not any(entry["status"] in _NOT_COMPUTED for entry in entries)


def _quoted(asks: Sequence[str]) -> str:
    return "; ".join(json.dumps(ask) for ask in asks)


def _what_stopped(
    missing: Sequence[Mapping[str, Any]],
    stopped: Mapping[str, StoppedStep],
    ended: Mapping[str, Any] | None,
) -> list[str]:
    """What stopped each ask of `missing`, one sentence for the asks that share a cause. The stop
    that `ended` the whole run explains each ask with no stop of its own.
    """
    asks_by_cause: dict[str, list[str]] = {}
    unexplained: list[str] = []
    in_part: list[str] = []
    for ask in missing:
        causes = [
            _user_cause(stopped[entry["step"]].stop)
            for entry in ask["answered_by"]
            if entry["status"] == "failed" and entry["step"] in stopped
        ]
        for cause in dict.fromkeys(causes):
            asks_by_cause.setdefault(cause, []).append(ask["ask"])
        if not causes:
            unexplained.append(ask["ask"])
        if any(entry["status"] == "data" for entry in ask["answered_by"]):
            in_part.append(ask["ask"])
    if unexplained and stopped and ended is not None:
        asks_by_cause.setdefault(_user_cause(ended), []).extend(unexplained)
        unexplained = []
    sentences = [f"What stopped {_quoted(asks)}: {cause}" for cause, asks in asks_by_cause.items()]
    if unexplained and stopped:
        sentences.append(
            f"No reason is recorded for {_quoted(unexplained)}: say that its result is not "
            "available, and give no reason."
        )
    if in_part:
        sentences.append(
            f"Part of {_quoted(in_part)} was computed: the frames its steps name can be charted "
            "and quoted as that part."
        )
    return sentences


def _earlier_result(asks: Sequence[Mapping[str, Any]] | None) -> str:
    """What the agent is told of the asks a run that did not stop leaves to an earlier plan of the
    call.
    """
    earlier = [ask["ask"] for ask in asks or () if ask.get("earlier_plan")]
    if not earlier:
        return ""
    return (
        f" An earlier plan that stopped computed {_quoted(earlier)}: the frames those asks name "
        "are its results, which may be charted and quoted, and their steps are not in the plan "
        "record."
    )


_REST_UNANSWERED = (
    "Answer the asks computed from the frames listed. Fetch and chart nothing in place of an ask "
    "that was not computed: say plainly which asks remain unanswered and why, each for its own "
    "reason, in the user's terms."
)


def _partial_result(
    asks: list[dict[str, Any]] | None,
    *,
    frames: bool,
    stopped: Mapping[str, StoppedStep] | None = None,
    ended: Mapping[str, Any] | None = None,
) -> str:
    """What a stopped plan computed and left, in words. An ask counts as charted only when every
    answering frame has series and can be drawn.
    """
    computed = [ask for ask in asks or () if _computed(ask)]

    def computed_part(ask: Mapping[str, Any]) -> str:
        declined = ask.get("not_computed")
        if declined is None:
            return json.dumps(ask["ask"])
        return (
            f"{json.dumps(ask['ask'])} except {json.dumps(declined['part'])}, "
            f"not computed because {declined['reason']}"
        )

    charted = [
        ask for ask in computed if all(entry["status"] == "data" for entry in ask["answered_by"])
    ]
    uncharted = [ask for ask in computed if ask not in charted]
    earlier = [ask["ask"] for ask in computed if ask.get("earlier_plan")]
    missing = [ask for ask in asks or () if ask.get("answered_by") and not _computed(ask)]
    sentences = []
    if charted:
        sentences.append(
            "The frames listed compute these asks and can be charted: "
            + "; ".join(computed_part(ask) for ask in charted)
            + "."
        )
    if uncharted:
        sentences.append(
            "Computed, with a frame that holds no series or cannot be drawn, as each "
            "step's status says: " + "; ".join(computed_part(ask) for ask in uncharted) + "."
        )
    if earlier:
        sentences.append(
            "Of these, an earlier plan that stopped computed "
            + _quoted(earlier)
            + "; their steps are not in the plan record."
        )
    if not computed and frames:
        sentences.append("The frames listed are the results computed before the stop.")
    if missing:
        sentences.append(f"Not computed: {_quoted([ask['ask'] for ask in missing])}.")
        sentences.extend(_what_stopped(missing, stopped or {}, ended))
    return " ".join(sentences) or "Its result is not available."


def _removed_asks(removed: Sequence[str]) -> str:
    """The sentence every lead has when the user's amendment removed asks.

    The agent never reads the amendment as a message, and the question it has still asks a removed
    ask, so without the sentence it fetches the ask as unanswered.
    """
    if not removed:
        return ""
    it, was = ("it", "it was") if len(removed) == 1 else ("them", "they were")
    return (
        "The user removed from the plan "
        + "; ".join(json.dumps(ask) for ask in removed)
        + f": leave {it} out of the answer, fetch and state no figure for {it}, and do not "
        f"report {it} as not computed or failed. Say only that {was} removed at the "
        "user's request."
    )


# The fields of a run's report that name a step or a requirement, or are prose about them, at any
# depth. Every other field has refs the split never renames.
_AUTHORED_FIELDS = frozenset({"step_id", "requirement_id", "detail", "message", "remedy"})


def authored_report(report: Any, plan: Plan) -> Any:
    """`report` with each step the model did not write named by the requirement it copies or sums.

    The stored plan has steps the card does not: the split's copies and the sums over a whole's open
    side. The run's outcome, and the `failed_step` `execute` hands over, keep the copy's ids, which
    the lineage and `_stop_causes` look steps up by.
    """
    if not (plan.rolling_copies or plan.party_copies or plan.share_copies or plan.whole_sums):
        return report
    split = split_of(plan)
    return _authored(report, split.names(), split.summing())


def _authored(
    value: Any, origins: Mapping[str, str], sums: frozenset[str], *, names: bool = False
) -> Any:
    if isinstance(value, str):
        return authored_text(value, origins, sums=sums) if names else value
    if isinstance(value, list):
        return [_authored(item, origins, sums, names=names) for item in value]
    if isinstance(value, dict):
        return {
            key: _authored(item, origins, sums, names=key in _AUTHORED_FIELDS)
            for key, item in value.items()
        }
    return value


def _stop_causes(plan: Plan, step_id: str | None) -> dict[str, str]:
    """Each step a stop at `step_id` stopped, mapped to the step the model wrote that the stop
    landed on, in run order.

    A copy is not shown, so a stop on one lands on each shown step that reads it through copies
    only. The copy's origin ran on its own pin and is not among them. A stopped copy is left out.
    """
    if step_id is None:
        return {}
    steps = plan.workflow.steps if plan.workflow is not None else ()
    hidden: set[str] = set()
    if plan.rolling_copies or plan.party_copies or plan.share_copies:
        shown = steps_.shown_plan(plan).workflow
        kept = {step.id for step in shown.steps} if shown is not None else set()
        hidden = {step.id for step in steps} - kept
    landed: dict[str, str | None] = {step_id: None if step_id in hidden else step_id}
    for step in steps:
        inputs = [b.from_step for b in step.bindings.values() if b.from_step in landed]
        if step.id in landed or not inputs:
            continue
        cause = next((landed[i] for i in inputs if landed[i] is not None), None)
        landed[step.id] = cause if cause is not None or step.id in hidden else step.id
    return {step: cause for step, cause in landed.items() if cause is not None}


def shown_failure(
    failed: Mapping[str, Any] | None, plan: Plan, stopped: Mapping[str, str]
) -> dict[str, Any] | None:
    """`failed` as the orchestrator and the user read it, on the first step the stop landed on, or
    its `step_id` where it landed on none.
    """
    if failed is None:
        return None
    landed = next((step for step, cause in stopped.items() if step == cause), None)
    return {**authored_report(failed, plan), "step_id": landed or failed.get("step_id")}


# Bucketed by retry mode, so no platform string reaches the orchestrator: those have internal
# tokens, such as spec_ids and upstream refusal codes.
_FRAME_UNAVAILABLE_REASONS: dict[str, str] = {
    "retry_after_delay": "this step's data view is temporarily unavailable",
    "do_not_retry": "this step's data view could not be prepared",
}


def frame_unavailable_reason(refusal: dict[str, Any]) -> str:
    retry_mode = str(refusal.get("retry_mode"))
    return _FRAME_UNAVAILABLE_REASONS.get(retry_mode, _FRAME_UNAVAILABLE_REASONS["do_not_retry"])


def _unfinished_run_lead(run: Mapping[str, Any]) -> str:
    """What the agent is told of a run that is not completed: its derived results not all published,
    its progress not recorded, or not admitted at all.
    """
    if run["status"] == "not_started":
        return (
            "The approved plan's run could not be started: its record could not be saved, so "
            "nothing was run and nothing carries on. State no figure and chart nothing from "
            "it: tell the user the calculation could not be started and can be asked for again."
        )
    run_id = run["run_id"]
    if run["status"] == "unfinished":
        return (
            f"The approved plan's run {run_id} could not be saved as it ran, so the "
            "calculation is unfinished. State none of its figures and chart nothing from it "
            "this turn: tell the user the work could not be saved and carries on when they "
            "next write."
        )
    if run["status"] == "failed":
        return (
            f"The approved plan computed its result, but run {run_id} could not store it "
            f"with the record that lets it be reproduced ({run.get('code')}), so the "
            "calculation is not complete. State none of the figures it derives and chart "
            "none of them: say plainly that the calculation could not be completed, and "
            "why, in the user's terms."
        )
    return (
        f"The approved plan computed its result, but storing it with the record that "
        f"lets it be reproduced is unfinished: run {run_id} is pending. State none of the "
        "figures it derives and chart none of them this turn: tell the user the "
        f"calculation is pending under run {run_id} and is finished when they next write."
    )


@dataclass
class HandBack:
    """The final frames a run hands the orchestrator, described one by one and listed under ids it
    charts by.
    """

    executor: Executor
    summaries: list[StepSummary] = field(default_factory=list)
    totals: list[str] = field(default_factory=list)
    described: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]] = field(
        default_factory=list
    )
    not_chartable: list[dict[str, Any]] = field(default_factory=list)
    reads: list[bool] = field(default_factory=list)
    wholes: dict[str, str] = field(default_factory=dict)
    left_out: dict[str, str] = field(default_factory=dict)
    # Frame id to its variables by the names its view gives them.
    held_values: dict[str, dict[str, str]] = field(default_factory=dict)
    # Frame id to the plan step that gave it, `None` for a frame two steps gave or one described
    # with no step.
    plan_steps: dict[str, PlanStepRef | None] = field(default_factory=dict)
    # Step id to the frame described for it, and frame id to the step whose change it is.
    step_frames: dict[str, str] = field(default_factory=dict)
    change_steps: dict[str, str] = field(default_factory=dict)

    @property
    def read(self) -> bool:
        return all(self.reads)

    @property
    def nothing_chartable(self) -> bool:
        """Whether the run's result can only be told in words."""
        return bool(self.not_chartable) and not self.described

    async def describe(
        self,
        ref: dict[str, Any],
        *,
        tool: str,
        store_ref: dict[str, Any] | None,
        whole: str | None = None,
        left_out: str | None = None,
        plan_step: PlanStepRef | None = None,
        step_id: str | None = None,
        change_of: str | None = None,
    ) -> dict[str, Any]:
        """Describe one final frame for listing, and return its status: `data`, `empty` for a frame
        with no series, or `not_chartable`.

        `ref` is the pair the frame is drawn by and `store_ref` the pair the store has it under.
        `whole` is what the frame's shares divide by, and `change_of` the step whose change its
        values are.
        """
        view = await self.executor(tool="describe_frame", args={"frame_ref": ref})
        self.reads.append(frame_read(view))
        if view.get("outcome") == "ok":
            numbered, variables = variables_numbered(view.get("view") or {})
            self.described.append((ref, numbered, store_ref))
            frame_id = frame_id_for(ref)
            self.held_values[frame_id] = variables
            if whole is not None:
                self.wholes[frame_id] = whole
            if left_out is not None:
                self.left_out[frame_id] = left_out
            if step_id is not None:
                self.step_frames[step_id] = frame_id
            if change_of is not None:
                self.change_steps[frame_id] = change_of
            self.plan_steps[frame_id] = (
                plan_step if self.plan_steps.get(frame_id, plan_step) == plan_step else None
            )
            empty = (view.get("view") or {}).get("series_count") == 0
            return {"status": "empty" if empty else "data", "frame": frame_id_for(ref)}
        reason = frame_unavailable_reason(view.get("refusal") or {})
        self.not_chartable.append({"step": tool, "reason": reason})
        return {"status": "not_chartable", "reason": reason}

    def listing(self, state: SessionState, asks: list[dict[str, Any]] | None) -> dict[str, Any]:
        """What the agent reads. Registers the described frames in `state` under their ids."""
        result: dict[str, Any] = {
            "frames": register_frames(
                state,
                self.described,
                wholes=self.wholes,
                left_out=self.left_out,
                held_values=self.held_values,
                changes={
                    frame_id: self.step_frames[step]
                    for frame_id, step in self.change_steps.items()
                    if step in self.step_frames
                },
                plan_steps={
                    frame_id: step for frame_id, step in self.plan_steps.items() if step is not None
                },
            ),
            "step_summaries": [_hand_back_text(summary) for summary in self.summaries],
            "totals": self.totals,
        }
        if self.not_chartable:
            result["frames_not_chartable"] = self.not_chartable
        if asks is not None:
            result["asks"] = asks
        return result


def _missing_capability(failed: Mapping[str, Any] | None) -> bool:
    return bool(failed and failed.get("code") == ToolErrorCode.CAPABILITY_UNAVAILABLE.value)


def record_plan(
    state: SessionState,
    plan: Plan,
    *,
    stops: Sequence[Mapping[str, Any]] = (),
    run_id: str | None = None,
) -> PlanRecord:
    """Record `plan` as run this turn, so the next turn can recall it and keep the spec blocks of
    its sources.

    A stop refused with `capability_unavailable` marks that step's spec_id unavailable to `fetch`
    for the rest of the turn. The record names every source by spec_id, so the agent can fetch a
    part a failure did not touch without searching again.
    """
    unavailable = dict(ORCHESTRATOR_UNAVAILABLE_SLOT.read(state))
    steps = {step.id: step for step in plan.workflow.steps} if plan.workflow is not None else {}
    for stop in filter(_missing_capability, stops):
        step = steps.get(stop.get("step_id") or "")
        if step is not None and step.args.get("spec_id"):
            unavailable[str(step.args["spec_id"])] = str(
                authored_report(stop, plan).get("message") or ""
            )
    ORCHESTRATOR_UNAVAILABLE_SLOT.write(state, unavailable)
    plan_record = PlanRecord.from_plan(
        plan,
        # A source an earlier turn's search returned is a searched one too, and keeps its block in
        # that turn's record.
        searched={
            *ORCHESTRATOR_SPECS_SLOT.read(state),
            *ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("spec_ids", []),
        },
        failed_steps=frozenset(
            landed for stop in stops for landed in _stop_causes(plan, stop.get("step_id")).values()
        ),
        run_id=run_id,
        windowed_from={
            copy.spec_id: copy.windowed_from for copy in WINDOWED_PINS_SLOT.read(state).values()
        },
        aligned_from=aligned_stated_pins(state),
        aligned_bases=_aligned_bases(state),
        series=_plan_series(state, plan),
    )
    ORCHESTRATOR_PLAN_RECORDS_SLOT.write(
        state,
        [
            *ORCHESTRATOR_PLAN_RECORDS_SLOT.read(state),
            plan_record.model_dump(mode="json"),
        ],
    )
    record_user_priced(state, plan)
    return plan_record


def _plan_series(state: SessionState, plan: Plan) -> dict[str, PlanSeries]:
    """The part each source serves in the unit the conversation reads it in, by spec_id, for the
    sources that are such a series.
    """
    assert plan.workflow is not None
    links = unit_defaults(state)
    series: dict[str, PlanSeries] = {}
    for binding in plan.workflow.evidence_bindings:
        source = plan.workflow.source_of(binding.step_id)
        if source is None or source.spec_id in series:
            continue
        spec_id = source.spec_id
        part = next(
            (str(link["part"]) for link in links.get(spec_id, ()) if link["part"] != spec_id), None
        )
        if part is not None:
            series[spec_id] = PlanSeries(part, settled_alternatives(own_block(state, spec_id)))
    return series


def _aligned_bases(state: SessionState) -> dict[str, AlignedBasis]:
    """How each compile counts the inputs alignment moved onto it, by spec_id. A declared whole is
    no reading of its part's words and is read under none. A compile whose block is missing or
    has no scope choices has no basis.
    """
    words = {
        reading.get("spec_id"): reading.get("text") for reading in conversation_readings(state)
    }
    bases: dict[str, AlignedBasis] = {}
    for pin in aligned_pins(state):
        block = pin.block
        if block is None or pin.spec_id in bases:
            continue
        stated = None if pin.whole_axis is not None else words.get(pin.origin)
        basis = aligned_basis(block, words=stated)
        if basis is not None:
            bases[pin.spec_id] = basis
    return bases


_TIME_SPENT = frozenset(
    {
        StopCode.TURN_MODEL_TIME_SPENT,
        StopCode.TURN_MODEL_CALLS_SPENT,
        StopCode.TURN_WALL_TIME_SPENT,
    }
)

# What was wrong with a draft's form. A refusal under another code may judge the data, as one over
# units or bases does.
_DRAFT_FAULTS: Mapping[str, str] = {
    ProblemCode.ASK_ROLE_DROPPED: "its steps kept no figure per member of a party an ask lists",
    ProblemCode.ASKS_UNACCOUNTED: "its steps left an ask without an answer or gave it two",
    ProblemCode.RESULT_SCOPE_UNSTATED: "a step kept one figure per member of a party no ask names",
    ProblemCode.PERIOD_REDUCTION_UNSTATED: "a step put several years into one for an ask by year",
}


def _no_plan(code: object, last: object, because: object = None) -> str:
    """Why a planner that ended on `code` made no plan. Where the draft's form or the turn's budget
    failed, no figure was judged, and the text says so. Empty for a refusal whose sentence gives
    its cause.
    """
    if because and code == StopCode.PLAN_NOT_READY:
        return "Give the user that reason. "
    if code not in _TIME_SPENT and (code != StopCode.PLAN_NOT_READY or not isinstance(last, str)):
        return ""
    fault = _DRAFT_FAULTS.get(last) if isinstance(last, str) else None
    if isinstance(last, str) and fault is None:
        return f"No plan was made: the last draft was refused on `{last}`. "
    why = f"the last draft was refused because {fault}" if fault else "the turn's budget ran out"
    return (
        f"No plan was made: {why}. Nothing was calculated, and this says nothing about "
        "whether the figures can be compared or combined, so do not say they cannot. "
    )


def _refusal_step() -> str:
    return (
        "Fetch the series the question rests on, by the spec_ids search returned, and "
        "chart them labelled as what they are; then say which calculation was not made."
    )


def plan_done_node(*, executor: Executor, run_ledger: RunLedger) -> Node[GraphEvent]:
    async def plan_done(ctx: NodeCtx[GraphEvent], node_input: dict[str, Any]) -> Next:
        """What the agent reads once its plan has run or could not be made, as the result of its
        `plan` call.

        Only final-step frames are listed, and no derived one that is not published. Once some ask
        was computed, the agent answers from those frames and fetches nothing in place of the rest.
        An ask the last run did not compute is listed from an earlier run of the same call that did,
        unless the user's amendment removed it.

        Only the run's final frames decide its delivery. It is recorded delivered after the
        hand-back commits, and undelivered before the hand-back is written.
        """
        # `plan_start` clears the kept asks, so a mapping here, even an empty one, says a run of
        # this call stopped.
        stopped_kept: dict[str, Any] | None = ORCHESTRATOR_KEPT_ASKS_SLOT.read(ctx.state)
        kept = stopped_kept or {}
        ORCHESTRATOR_KEPT_ASKS_SLOT.write(ctx.state, None)
        replanned_stop: Mapping[str, Any] | None = ORCHESTRATOR_REPLANNED_STOP_SLOT.read(ctx.state)
        ORCHESTRATOR_REPLANNED_STOP_SLOT.write(ctx.state, None)
        # The agent reads the user's amendments nowhere else.
        amendments = (
            {"amendments": list(words)}
            if (words := ORCHESTRATOR_AMENDMENTS_SLOT.read(ctx.state))
            else {}
        )
        left = [
            {key: each[key] for key in ("ask", "reason", "could_be_planned")}
            for each in ORCHESTRATOR_LEFT_ASKS_SLOT.read(ctx.state)
        ]
        left_asks = {"asks_left_out": left} if left else {}
        opening = f" {_LEFT_OUT_OPENING}" if left else ""
        hand_back = HandBack(
            executor,
            summaries=[StepSummary.of(stored) for stored in node_input.get("step_summaries", [])],
            totals=list(node_input.get("stat_var_totals", [])),
        )

        async def earlier(number: int, ask: str) -> dict[str, Any]:
            """Ask `number` as an earlier run of this plan call computed it, in the words that run's
            plan showed it in, or `ask` where the entry keeps none.
            """
            entry = kept[str(number)]
            show_money(ctx.state, items_money(entry.get("money") or ()))

            def of_its_plan(step_id: str | None) -> str | None:
                """`step_id` told apart from the same id in another plan."""
                return None if step_id is None else f"{entry.get('plan_revision')}/{step_id}"

            hand_back.summaries.extend(
                StepSummary.of(step) for step in entry["steps"] if step["digest"]
            )
            hand_back.totals.extend(
                total for total in entry["totals"] if total not in hand_back.totals
            )
            status: dict[str, Any] = {
                "ask": entry.get("ask", ask),
                "answered_by": [
                    {
                        "step": step["step_id"],
                        **await hand_back.describe(
                            step["frame_ref"],
                            tool=step["tool"],
                            store_ref=step.get("store_ref"),
                            whole=step.get("whole"),
                            left_out=step.get("left_out"),
                            step_id=of_its_plan(step.get("step_id")),
                            change_of=of_its_plan(step.get("change_of")),
                            plan_step=_named_plan_step(
                                entry.get("plan_revision"),
                                step.get("step_id"),
                                frame_ref=step["frame_ref"],
                            ),
                        ),
                    }
                    for step in entry["steps"]
                ],
            }
            if "not_computed" in entry:
                status["not_computed"] = entry["not_computed"]
            status["earlier_plan"] = True
            return status

        if "text" in node_input:
            # A final refusal fails the same way for any brief, and so does a refusal to replan past
            # a stop no new plan remedies.
            if node_input.get("final"):
                after = ""
            elif replanned_stop is not None:
                after, _ = _after_stop(
                    ctx, replanned_stop, readable_plan(ctx, ctx.state.get("plan"))
                )
            else:
                # A question declined whole is not final only where a search ran out of time, which
                # no other brief avoids.
                brief = (
                    "The same brief"
                    if node_input.get("code") == ProblemCode.NOTHING_TO_PLAN
                    else "A brief that avoids the problem"
                )
                after = f" {brief} may be planned once more." if _give_plan_back(ctx) else ""
            computed = ""
            next_step = _refusal_step()
            listing: dict[str, Any] = {}
            # The stored plan is the one the stopped run executed: a proposal written since is
            # pending approval, and a refusal while one is pending goes back to `approve`. A plan
            # this release cannot read is cleared, so it names no removed ask.
            stopped_plan = (
                readable_plan(ctx, ctx.state.get("plan")) if stopped_kept is not None else None
            )
            removed = set(stopped_plan.dropped_asks) if stopped_plan is not None else set()
            numbers = sorted({*map(int, kept), *removed})
            if numbers:
                brief_asks = ASKS_SLOT.read(ctx.state)
                entries: list[dict[str, Any]] = []
                for number in numbers:
                    if number in removed:
                        entries.append(_dropped_status(brief_asks[number]))
                    else:
                        entries.append(await earlier(number, brief_asks[number]))
                listing = hand_back.listing(ctx.state, entries)
                if any(int(number) not in removed for number in kept):
                    # "Every other ask" would cover a removed ask too.
                    others = "the plan kept " if removed else ""
                    computed = (
                        f"{_partial_result(listing['asks'], frames=bool(listing['frames']))} "
                        f"Every other ask {others}was not computed. "
                    )
                    next_step = _REST_UNANSWERED
                if removed:
                    computed += f"{_removed_asks([brief_asks[n] for n in sorted(removed)])} "
            because = node_input.get("because")
            listed_asks = ASKS_SLOT.read(ctx.state)
            refused = AgentHandBack(
                answers="plan",
                status=ORCHESTRATOR_PLAN_FAILED_STATUS,
                failure={
                    "code": node_input.get("code"),
                    **({"fix": {"because": because}} if because else {}),
                },
                text="The planner could not make a plan: "
                f"{str(node_input['text'])[:_HAND_BACK_CAP]}\n{computed}"
                f"{_no_plan(node_input.get('code'), node_input.get('last_refusal'), because)}"
                f"{next_step}{after}{opening}",
                body={
                    **listing,
                    **amendments,
                    **left_asks,
                    **(
                        {"last_refusal": last}
                        if isinstance(last := node_input.get("last_refusal"), str)
                        else {}
                    ),
                    **(
                        {
                            "asks_planned": [
                                {"ask": listed_asks[said["number"]]}
                                | {k: v for k, v in said.items() if k != "number"}
                                for said in node_input["asks_planned"]
                            ]
                        }
                        if node_input.get("asks_planned")
                        else {}
                    ),
                },
            )
            return Next("next", refused.model_dump(mode="json"))
        plan = readable_plan(ctx, ctx.state.get("plan"))
        wholes = populations.share_wholes(plan) if plan is not None else {}
        left_out = populations.left_out_clauses(plan) if plan is not None else {}
        changes = plan_display.change_inputs(plan) if plan is not None else {}
        ran: dict[str, dict[str, Any]] = {}
        steps = node_input.get("frame_ref_steps", [])
        for ref, step in zip(node_input.get("frame_refs", []), steps, strict=True):
            if step.get("is_final_step"):
                step_id = step.get("step_id", "")
                ran[step_id] = await hand_back.describe(
                    ref,
                    tool=step.get("tool", ""),
                    store_ref=step.get("store_ref"),
                    whole=wholes.get(step_id),
                    left_out=left_out.get(step_id),
                    plan_step=_named_plan_step(
                        node_input.get("plan_revision"), step_id, frame_ref=ref
                    ),
                    step_id=step_id,
                    change_of=changes.get(step_id),
                )
        # An earlier run's kept frames, described below, do not decide this run's delivery.
        read = hand_back.read
        asks: list[dict[str, Any]] | None = None
        stops = _stops_of(node_input)
        failed = node_input.get("failed_step")
        stopped: dict[str, StoppedStep] = {}
        missing_capability = _missing_capability(failed)
        run = node_input.get("run")
        unfinished = run is not None and run.get("status") != "completed"
        delivery: Delivery | None = None
        if run is not None and not unfinished:
            delivery = await deliver(run_ledger, run["run_id"], read=read)
        unrecorded = unfinished and run.get("status") in ("unfinished", "not_started")
        record: dict[str, str] = {}
        removed: list[str] = []
        if plan is not None:
            stopped = _stopped_steps(plan, stops)
            plan_record = record_plan(
                ctx.state, plan, stops=stops, run_id=run.get("run_id") if run else None
            )
            if not unfinished:
                terminal = plan.translation.terminal if plan.translation is not None else ()
                not_shown = {step for step in terminal if step not in ran}
                show_money(ctx.state, plan_money(ctx.state, plan, not_shown))
            failed = shown_stop(failed, plan) if failed else None
            record["plan_record"] = plan_record.render(budget=_PLAN_RECORD_CHARS)
            removed = [ask.ask for ask in plan_record.asks if ask.dropped]
            if plan_record.asks and not unrecorded:
                reasons = DECLINE_REASONS_SLOT.read(ctx.state)
                asks = [
                    _ask_status(ask, ran, stopped, reasons.get(number))
                    for number, ask in enumerate(plan_record.asks)
                ]
        if asks:
            asks = [
                await earlier(number, status["ask"])
                if str(number) in kept and not _computed(status) and "dropped" not in status
                else status
                for number, status in enumerate(asks)
            ]
        result = hand_back.listing(ctx.state, asks)
        if run is not None:
            result["run"] = {**run, **(delivery.standing if delivery is not None else {})}
        if unfinished:
            lead = _unfinished_run_lead(run)
            if any("frame" in status for status in ran.values()):
                lead += (
                    " The frames listed hold retrieved data, which may be charted and quoted "
                    "as what it is, never as the derived result."
                )
            lead += _earlier_result(asks)
        elif failed:
            result["failed_step"] = {
                key: str(failed[key])[:_HAND_BACK_CAP]
                for key in ("step_id", "tool", "code")
                if failed.get(key)
            }
            # A tool's message is written for a caller that can retry the call, which the agent
            # cannot, so its vocabulary would only be copied into a brief.
            result["failed_step"]["message"] = _user_cause(failed)
            after, given_back = _after_stop(ctx, failed, plan)
            # The failure's remedy, only where the user is told to act on it.
            if not given_back and (advice := _user_remedy(failed)) is not None:
                result["failed_step"]["remedy"] = advice
            partial = _partial_result(
                asks, frames=bool(result["frames"]), stopped=stopped, ended=_ending_stop(stops)
            )
            if missing_capability:
                lead = (
                    "The approved plan stopped at the step marked failed: this deployment "
                    "cannot do what that step needs, so the part of the question it serves "
                    "is unavailable. Its data fetched without the refused option, or a chart "
                    "of other data, does not answer it. Say that this part is unavailable "
                    f"and why, in the user's terms. {partial}"
                )
            elif any(_computed(ask) for ask in asks or ()):
                lead = (
                    "The approved plan stopped at each step marked failed and ran every step "
                    f"that does not rest on one. {partial} {_REST_UNANSWERED}"
                )
            else:
                lead = (
                    f"The approved plan stopped at the step marked failed. {partial} Some "
                    "other parts of the asks the plan kept may still be retrievable on their "
                    "own with fetch, by the spec_id a step names: show what can be shown, "
                    "labelled as what it is, never as the derived result; do not repeat the "
                    "failed request unchanged; and say plainly what remains unanswered and "
                    "why, in the user's terms."
                )
            lead += after
        elif hand_back.nothing_chartable:
            lead = (
                "The approved plan ran, but its result cannot be drawn: tell the user what "
                "the plan computed, in words, from the step summaries. Only a frame listed "
                "under frames can be charted."
            )
        else:
            lead = f"The approved plan ran. Chart its frames and answer.{_earlier_result(asks)}"
        if removed:
            lead += f" {_removed_asks(removed)}"
        ran_back = AgentHandBack(
            answers="plan",
            status=ORCHESTRATOR_PLAN_RAN_STATUS,
            text=lead + opening,
            body={**result, **record, **amendments, **left_asks},
        )
        if delivery is not None:
            ctx.after_commit(delivery.acknowledge)
        return Next("next", ran_back.model_dump(mode="json"))

    return Node(run=plan_done)
