"""What an arm's entry reads and returns, and the record of one run."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from data_mcp.upstream import resolution
from data_mcp.upstream.nodes import NodeOutcome
from google.genai import Client
from harness.pipeline.stated_scope import StatedScopeReader
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.plan.model.plan import Plan, unstated_period_reductions
from pydantic import ValidationError

from evals.planner_entry.house_policy import plan_sources, workflow_spec_ids
from evals.planner_entry.recordings import PeriodReduction, Task
from evals.planner_entry.request_edits import RequestEdit
from evals.planner_entry.score_result import TRANSLATE_STAGE, ResultMatch, Verdict


class PlannerTools(ToolSurface, Protocol):
    """The tools a planner calls (`RecordedSurface`, or a live surface), listing in
    `misses` each call it could not answer."""

    misses: list[str]


class TranslationSurface(PlannerTools, Protocol):
    """What production's translation reads (`TranslationCalls`, or a live surface):
    tools, the graph's resolve door and its node door. `misses` lists each call it
    could not answer."""

    async def resolve_entities(
        self, scope: Mapping[str, Sequence[str]]
    ) -> dict[str, dict[str, resolution.ResolutionOutcome]]: ...

    async def describe_nodes(self, dcids: Sequence[str]) -> Mapping[str, NodeOutcome]: ...


def run_from_record(record: Mapping[str, Any]) -> EntryRun:
    """The `EntryRun` a record (`entry_record`) states, with no result match: the run a
    later pass scores again. Its `sources` are empty, which no record holds."""
    return EntryRun(
        inputs=record["inputs"],
        stop_reason=record["stop_reason"],
        error=record["error"],
        accepted=record["accepted"],
        output=record["output"],
        calls=record["calls"],
        wall_s=record["wall_s"],
        plan_calls=record["plan_calls"],
        first_refusal=record["first_refusal"],
        first_outcome=record["first_outcome"],
        compiled=record["compiled"],
        plan=record["plan"],
        budget_closed=record["budget_closed"],
        surface_misses=record["surface_misses"],
        translation=record["translation"],
        translation_s=record["translation_s"],
        translation_misses=record["translation_misses"],
        translation_error=record["translation_error"],
        fields={k: v for k, v in record.items() if k not in _SHARED_FIELDS},
        departures=record["departures"],
        faults=record["faults"],
        draft_s=record["draft_s"],
        snapshot=record["translation_snapshot"],
        definitions=record["definitions"],
    )


# --- An arm's entry -----------------------------------------------------------------


@dataclass(frozen=True)
class EntrySurface:
    """What an entry reads data through: `tools`, the planner's tool calls, and
    `translation`, the calls production's translation makes on the planner's output.
    `recorded_surface` answers both from a task's recording."""

    tools: PlannerTools
    translation: TranslationSurface


@dataclass(frozen=True)
class EntrySettings:
    """What a run hands each entry besides its task: the model client (a live one
    when `None`), the arm's request edits (`RequestEdit`), the eval's time limit per
    entry, and the reader of the provider scope the user's words state."""

    client: Client | None = None
    edits: tuple[RequestEdit, ...] = ()
    timeout_s: float = 300.0
    stated_scope: StatedScopeReader | None = None


@dataclass(frozen=True)
class EntryRun:
    """One finished entry of any arm, in the terms every arm shares.

    `output` is what the arm's planner produced, as JSON, read by no code here.
    `plan` is the production plan the output became, as JSON, whole: after
    translation when it ran, its workflow and dataset requirements included, which
    is what a `ResultScorer` runs. `compiled` says whether translation compiled it
    into a workflow; it is `None` when nothing was translated, or when the
    translation missed an answer (`translation_misses`) or raised
    (`translation_error`), so a refusal cannot be told from a gap in the surface.
    `plan_calls` is how many times the arm's planner called its plan tool, however
    that tool is named: the figure `decide.py` holds against its limit. `first_outcome`
    and `first_refusal` are the outcome of the first plan the planner offered
    (`ok`, or what refused it) and, when it was refused, the refusal's code; both are
    `None` when it offered none. `stop_reason` is the ending the refusal tasks are
    scored on (`score_result.expected_ending`). `faults` are what dev did to the entry's
    calls, by stage (`draft`, `translate`, `execute`), filled by a run against dev
    (`live_surface.FaultWatch`) for the record. `draft_s` is the seconds from the
    entry's start to its plan's recording, `wall_s` to its end; `snapshot` is the
    session state its plan was translated from, which translates it again
    (`translate_snapshot`), for an arm whose plan is translated. `definitions` are the
    arguments of each definition the entry registered on dev (`live_surface.FaultWatch`),
    which a later process registers again before it runs the plan.
    `calls` holds one dict per generation, with its prompt, cached, output and
    thinking tokens and latency (`Probe.calls`). `result_match` is filled by a
    `ResultScorer` once the run ends. `fields` are the record fields of the arm's own
    planner (`minimal_entry.minimal_fields` for the served one); they may not reuse a field every
    record holds. `sources` are the spec blocks on record for the sources the plan's
    workflow reads (`house_policy.plan_sources`), which no record holds;
    `departures` are the choices among them that depart from Search's default with
    no licence in the task's words (`house_policy.departures`), filled once the run
    ends where Search's reader can be reached, else `None`.
    """

    inputs: str
    stop_reason: str
    error: str | None
    accepted: bool
    output: object
    calls: list[dict[str, Any]]
    wall_s: float
    plan_calls: int
    first_refusal: str | None
    first_outcome: str | None
    compiled: bool | None = None
    plan: dict[str, Any] | None = None
    budget_closed: str | None = None
    surface_misses: list[str] = field(default_factory=list)
    translation: Mapping[str, object] | None = None
    translation_s: float | None = None
    translation_misses: list[str] = field(default_factory=list)
    translation_error: str | None = None
    result_match: ResultMatch | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)
    sources: Mapping[str, Mapping[str, Any] | None] = field(default_factory=dict)
    departures: list[dict[str, str | None]] | None = None
    faults: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    draft_s: float | None = None
    snapshot: dict[str, Any] | None = None
    exception: BaseException | None = field(default=None, compare=False)
    definitions: list[dict[str, Any]] = field(default_factory=list)


class Entry(Protocol):
    """An arm's planner entry: one run of `task` over `recording`, reading data through
    `surface`, under the run's `settings`."""

    async def __call__(
        self,
        task: Task,
        recording: Mapping[str, Any],
        surface: EntrySurface,
        *,
        settings: EntrySettings,
    ) -> EntryRun: ...


# Scores a finished run's result against its task's reference results
# (`score_result.result_scorer`).
type ResultScorer = Callable[[Task, EntryRun], Awaitable[ResultMatch]]


@dataclass(frozen=True)
class Attempt:
    """One entry of any arm, in the terms its record is read from (`attempt_run`), so
    every arm's record fields come of one reading.

    `recorded` is the plan on record as the entry's final translation read it, `None`
    when the entry ended with no plan standing, and `translated` the plan as that
    translation left it, `None` when it raised or did not run. `translates` says
    whether the arm translates its plan at all. `translation`, `translation_s`,
    `translation_error`, `translation_misses` and `snapshot` are the final
    translation's answer, seconds, fault, unanswered calls and the session state it
    read. `draft_s` is the seconds to the plan's recording, `None` where none was
    recorded. `proposals` holds one entry per call of the arm's plan tool: what
    admission was sent and answered (`proposals`); for a call refused before
    admission, the outcome and code admission gives arguments it refuses; `None` for
    a call cut off before it answered. `ending` is how an entry that recorded no plan, raised nothing
    and did not time out ended. `fields` are the arm's own record fields
    (`EntryRun.fields`), beside those `attempt_run` reads.
    """

    inputs: str
    state: Mapping[str, Any]
    calls: list[dict[str, Any]]
    wall_s: float
    error: str | None
    exception: BaseException | None
    timed_out: bool
    ending: str
    budget_closed: str | None
    surface_misses: list[str]
    output: object
    proposals: Sequence[Mapping[str, Any] | None]
    recorded: Plan | None
    translates: bool
    translated: Plan | None = None
    translation: Mapping[str, object] | None = None
    translation_s: float | None = None
    translation_error: str | None = None
    translation_misses: list[str] = field(default_factory=list)
    snapshot: dict[str, Any] | None = None
    draft_s: float | None = None
    faults: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    fields: Mapping[str, Any] = field(default_factory=dict)


def attempt_run(attempt: Attempt) -> EntryRun:
    """`attempt` in the terms every arm shares (`EntryRun`). `plan` is the plan as
    the final translation left it, else as it was recorded; `accepted` says a plan
    was recorded. `compiled` is `None` where no plan was recorded, the arm translates
    none, or the translation missed an answer or raised. `plan_calls` counts the plan
    tool's calls, and `first_outcome` and `first_refusal` read the first one's
    proposal, `None` where it was cut off before it answered. `plan_kinds` and the period
    reductions read the recorded plan.

    Raises:
        ValueError: If `attempt.fields` holds a field this reads.
    """
    recorded, translated = attempt.recorded, attempt.translated
    plan = translated or recorded
    first = attempt.proposals[0] if attempt.proposals else None
    first_proposal = None if first is None else {key: first[key] for key in ("outcome", "code")}
    reductions = period_reductions(recorded) if recorded else None
    read: dict[str, Any] = {
        "plan_kinds": sorted({r.kind for r in recorded.evidence_requirements})
        if recorded
        else None,
        "period_reductions": reductions,
        "period_reduction": (
            None if reductions is None else plan_period_reduction(reductions).value
        ),
        "proposals": list(attempt.proposals),
        "first_proposal": first_proposal,
    }
    if clash := sorted(set(read) & set(attempt.fields)):
        raise ValueError(f"the arm's own fields reuse {clash}")
    fields = {**read, **attempt.fields}
    compiled: bool | None = None
    if (
        recorded is not None
        and attempt.translates
        and not attempt.translation_misses
        and attempt.translation_error is None
    ):
        compiled = (
            (attempt.translation or {}).get("outcome") == "ok"
            and translated is not None
            and translated.workflow is not None
        )
    dumped = None if plan is None else plan.model_dump(mode="json")
    return EntryRun(
        inputs=attempt.inputs,
        stop_reason=_stop_reason(
            error=attempt.error,
            recorded=recorded is not None,
            timed_out=attempt.timed_out,
            ending=attempt.ending,
        ),
        error=attempt.error,
        exception=attempt.exception,
        accepted=recorded is not None,
        output=attempt.output,
        calls=attempt.calls,
        wall_s=attempt.wall_s,
        plan_calls=len(attempt.proposals),
        first_outcome=None if first_proposal is None else first_proposal["outcome"],
        first_refusal=(
            first_proposal["code"] if first_proposal and first_proposal["outcome"] != "ok" else None
        ),
        draft_s=attempt.draft_s if attempt.draft_s is not None else attempt.wall_s,
        snapshot=attempt.snapshot,
        compiled=compiled,
        plan=dumped,
        budget_closed=attempt.budget_closed,
        surface_misses=attempt.surface_misses,
        translation=attempt.translation,
        translation_s=attempt.translation_s,
        translation_misses=attempt.translation_misses,
        translation_error=attempt.translation_error,
        faults=attempt.faults,
        fields=fields,
        sources=plan_sources(dict(attempt.state), workflow_spec_ids(dumped))
        if dumped is not None
        else {},
    )


# --- The record of one run -----------------------------------------------------------

# The value of the record field and fingerprint key `planner_runner`, which stored
# baselines carry.
PLANNER_RUNNER = "pydantic_ai"
# A summary reads records of this schema alone, so a stored baseline of another
# does not pair. Schema 8 names the planner's own fields plainly, where schema 7 put
# `minimal_` before each (`replay_drafts._field`).
RECORD_SCHEMA = 8


def period_reductions(plan: Plan) -> list[dict[str, Any]]:
    """Each step of `plan` that turns several years into one figure, with those years
    and whether `propose_plan` refuses it.

    Both readings are `planner.plan.unstated_period_reductions`, the rule `propose_plan`
    enforces at a first entry: once on the plan with no ask marked across years and no
    licence, which reports every reduction, and once on the plan as it stands, which
    reports those it refuses.
    """
    refused = {gap.step_id for gap in unstated_period_reductions(plan)}
    unmarked = plan.model_copy(update={"asks_across_years": (), "period_licences": ()})
    return [
        {
            "step": gap.step_id,
            "start": gap.held.years.start,
            "end": gap.held.years.end,
            "refused": gap.step_id in refused,
        }
        for gap in unstated_period_reductions(unmarked)
    ]


def plan_period_reduction(reductions: Sequence[Mapping[str, Any]]) -> PeriodReduction:
    """What a plan holding `reductions` (`period_reductions`) does with its years:
    unstated when the rule refuses any, else across years when it holds one."""
    if any(reduction["refused"] for reduction in reductions):
        return PeriodReduction.UNSTATED
    return PeriodReduction.ACROSS_YEARS if reductions else PeriodReduction.NONE


def record_period_reduction(record: Mapping[str, Any], task: Task) -> PeriodReduction | None:
    """What the accepted plan of `record`, a run of `task`, does with its years, or
    `None` when it accepted none or its plan fails to validate.

    A record without `period_reduction` holds a plan with no ask
    marked across years, since the revision that wrote it had no mark. Its plan is read with the
    asks `task` marks, the marks the orchestrator hands a run of the current revision,
    so a baseline stored from that revision is scored on the same asks as the arm.
    A stored plan that `Plan` refuses to validate is not read; `summarise` counts it
    as an accepted plan that misses its task's years.
    """
    if (kept := record.get("period_reduction")) is not None:
        return PeriodReduction(kept)
    if record.get("plan") is None:
        return None
    try:
        plan = Plan.model_validate(
            {**record["plan"], "asks_across_years": task.across_years_numbers}
        )
    except ValidationError:
        return None
    return plan_period_reduction(period_reductions(plan))


def _stop_reason(*, error: str | None, recorded: bool, timed_out: bool, ending: str) -> str:
    """How the entry ended: `error`, `accepted`, `timeout` (the eval's own limit), or
    `ending`, how an entry that recorded no plan ended (`Attempt.ending`), in that
    order. An error wins over a recorded plan: a step that raised, or a state the turn
    store refused, fails the served turn, so the plan never reaches the user."""
    if error is not None:
        return "error"
    if recorded:
        return "accepted"
    if timed_out:
        return "timeout"
    return ending


# The fields every record holds, whatever its arm.
_SHARED_FIELDS = frozenset(
    {
        "schema",
        "arm",
        "task",
        "rep",
        "model",
        "planner_runner",
        "revision",
        "experiment",
        "inputs",
        "status",
        "error",
        "stop_reason",
        "accepted",
        "plan_calls",
        "first_refusal",
        "first_outcome",
        "faults",
        "draft_s",
        "translation_snapshot",
        "definitions",
        "treatment",
        "calls",
        "budget_closed",
        "surface_misses",
        "wall_s",
        "output",
        "compiled",
        "plan",
        "translation",
        "translation_s",
        "translation_misses",
        "translation_error",
        "result_match",
        "departures",
    }
)


def entry_record(
    *,
    task: Task,
    run: EntryRun,
    arm: str,
    rep: int,
    model: str,
    revision: str,
    experiment: str,
    treatment: Mapping[str, Any],
) -> dict[str, Any]:
    """One run's JSON record: what the planner did, what it cost, and how it ended.

    `treatment` is what every arm of a comparison has to share besides the arm
    itself (`run.treatment`): the surface it read, the recording set, whether stale
    recordings were let through, and the UTC day it ran. `decide.py` refuses arms
    whose records differ on it.

    `experiment` identifies the treatment the run had (`run.experiment`), so a resumed
    run directory never mixes two, and `planner_runner` holds `PLANNER_RUNNER`. The
    fields of the arm's own planner (`EntryRun.fields`, `minimal_entry.minimal_fields` for the served
    one) sit beside those every arm writes. `result_match` is `None` until a scorer
    (`ResultScorer`) has read the run.

    Raises:
        ValueError: If `run.fields` reuses a field every record holds.
    """
    if clash := sorted(set(run.fields) & _SHARED_FIELDS):
        raise ValueError(f"the arm's own fields reuse {clash}")
    return {
        "schema": RECORD_SCHEMA,
        "arm": arm,
        "task": task.id,
        "rep": rep,
        "model": model,
        "planner_runner": PLANNER_RUNNER,
        "revision": revision,
        "experiment": experiment,
        "inputs": run.inputs,
        "status": "error" if run.error else "ok",
        "error": run.error,
        "stop_reason": run.stop_reason,
        "accepted": run.accepted,
        "plan_calls": run.plan_calls,
        "first_refusal": run.first_refusal,
        "first_outcome": run.first_outcome,
        "faults": run.faults,
        "definitions": run.definitions,
        "draft_s": round(run.draft_s if run.draft_s is not None else run.wall_s, 3),
        # Kept only for a cell left unscored on its translation, which a later pass
        # runs again from it.
        "translation_snapshot": (
            run.snapshot
            if run.result_match is not None
            and run.result_match.verdict is Verdict.UNSCORED
            and run.result_match.faulted_stage == TRANSLATE_STAGE
            else None
        ),
        "treatment": dict(treatment),
        **run.fields,
        "calls": run.calls,
        "budget_closed": run.budget_closed,
        "surface_misses": run.surface_misses,
        "wall_s": round(run.wall_s, 3),
        "output": run.output,
        "compiled": run.compiled,
        "plan": run.plan,
        "translation": run.translation,
        "translation_s": run.translation_s,
        "translation_misses": run.translation_misses,
        "translation_error": run.translation_error,
        "result_match": None if run.result_match is None else run.result_match.record(),
        "departures": run.departures,
    }
