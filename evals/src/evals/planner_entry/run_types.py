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
    """`misses` lists each call it could not answer."""

    misses: list[str]


class TranslationSurface(PlannerTools, Protocol):
    """`misses` lists each call it could not answer."""

    async def resolve_entities(
        self, scope: Mapping[str, Sequence[str]]
    ) -> dict[str, dict[str, resolution.ResolutionOutcome]]: ...

    async def describe_nodes(self, dcids: Sequence[str]) -> Mapping[str, NodeOutcome]: ...


def run_from_record(record: Mapping[str, Any]) -> EntryRun:
    """Its `sources` are empty, which no record has, and it has no result match."""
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


@dataclass(frozen=True)
class EntrySurface:
    tools: PlannerTools
    translation: TranslationSurface


@dataclass(frozen=True)
class EntrySettings:
    """`client` is a live one when `None`, and `timeout_s` bounds each entry."""

    client: Client | None = None
    edits: tuple[RequestEdit, ...] = ()
    timeout_s: float = 300.0
    stated_scope: StatedScopeReader | None = None


@dataclass(frozen=True)
class EntryRun:
    """One finished entry of any arm, in the terms every arm shares.

    `plan` is the production plan as it left translation, or as recorded when none ran. `compiled`
    is `None` when nothing was translated or translation missed an answer or raised, since a refusal
    cannot then be told from a gap in the surface. `first_outcome` is `None` when the planner
    offered no plan. `snapshot` is the session state that translates the plan again. `definitions`
    are registered again by a later process before it runs the plan. `fields` may not reuse a field
    every record has. `departures` is `None` where Search's reader cannot be reached.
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
    async def __call__(
        self,
        task: Task,
        recording: Mapping[str, Any],
        surface: EntrySurface,
        *,
        settings: EntrySettings,
    ) -> EntryRun: ...


type ResultScorer = Callable[[Task, EntryRun], Awaitable[ResultMatch]]


@dataclass(frozen=True)
class Attempt:
    """One entry of any arm, in the terms its record is read from.

    `recorded` is the plan as the final translation read it, `None` when none stands, and
    `translated` as that translation left it, `None` when it raised or did not run. `proposals` has
    one entry per call of the plan tool: `None` for a call cut off before it answered, and the
    outcome and code admission gives arguments it refuses for one refused before admission. `ending`
    is how an entry that recorded no plan, raised nothing and did not time out ended.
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
    """Raises `ValueError` if `attempt.fields` has a field this reads."""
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


# Stored baselines have this value in `planner_runner`, so a change stops them from pairing.
PLANNER_RUNNER = "pydantic_ai"
# A summary reads records of this schema alone, so a stored baseline of another does not pair.
# Schema 8 names the planner's fields plainly, where schema 7 put `minimal_` before each.
RECORD_SCHEMA = 8


def period_reductions(plan: Plan) -> list[dict[str, Any]]:
    """Each step of `plan` that turns several years into one figure, and whether it is refused.

    The rule `propose_plan` enforces is read twice: on the plan with no ask marked across years and
    no licence, which reports every reduction, and on the plan as it stands.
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
    """Unstated when the rule refuses any reduction, else across years when there is one."""
    if any(reduction["refused"] for reduction in reductions):
        return PeriodReduction.UNSTATED
    return PeriodReduction.ACROSS_YEARS if reductions else PeriodReduction.NONE


def record_period_reduction(record: Mapping[str, Any], task: Task) -> PeriodReduction | None:
    """`None` when `record` accepted no plan or its plan fails to validate.

    A record without `period_reduction` predates the across-years mark. Its plan is read with the
    asks `task` marks, so a stored baseline is scored on the same asks as the arm.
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
    """An error wins over a recorded plan: a step that raised, or a state the turn store refused,
    fails the served turn, so the plan never reaches the user.
    """
    if error is not None:
        return "error"
    if recorded:
        return "accepted"
    if timed_out:
        return "timeout"
    return ending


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
    """One run's JSON record.

    `treatment` is what every arm of a comparison has to share, and `decide.py` refuses arms whose
    records differ on it. `experiment` keeps a resumed run directory from mixing two treatments.
    Raises `ValueError` if `run.fields` reuses a field every record has.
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
        # Kept only for a cell left unscored on its translation, which a later pass runs again from
        # it.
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
