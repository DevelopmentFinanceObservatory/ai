"""Run Studio as served on deployed dev over the X1 gate's 75 scored tasks.

    uv run --package harness python evals/x1_host/studio.py \\
        --out evals/x1_host/.results/studio-dev
    uv run --package harness python evals/x1_host/studio.py --out DIR --check-figures

Each task is one turn of a fresh conversation on dev Studio (`POST /api/studio/turn`),
run one at a time. Every plan card is approved and every elicitation answered as
`scripts/ask.py --yes` answers it (`ask._auto_answer`: the recommended option, else
the first), and each pause and its answer is recorded. Only the plain dev service
(`target.DEV_BASE_URL`, no traffic tag) is called; any other host is refused. The
bearer is `STUDIO_API_TOKEN` from the environment or dfo-ai's `.env`, never printed.

Each task's reply is scored by the judge (`x1host.judge`) against `--key-figures`
(the committed `cases/key_figures.json` unless named), with `scoring.key_pass`'s
verdict kept beside it; one Jev call before the first turn
checks the judge can answer, and a Jev failure later records a null verdict, which
`score.py` fills before the summary is written. The turn
is also scored at the plan boundary: the same key figures against the points its
cards draw (`card_pass`), since the stream carries each card and no executed frame,
so `planner_entry`'s `score_result.score_plan`, which needs the compiled plan, cannot
run on it. A turn that times out (`TURN_TIMEOUT_S`), refuses or never answers fails.
A transport error, a 5xx, a 408, 409 or 429, or a stream that closes with no `done`,
error or pause is void (`void_reason`), and runs again after `RETRY_BACKOFF_S`, up
to `ATTEMPTS` in all. One record per attempt goes to `<out>/records.jsonl`; a second
invocation skips each task it holds a final attempt for, and refuses before any
turn where a held record names another scorer, whose identity names its key
figures file (`x1host.records.resumable`). A run
whose summary is refused (a null verdict, or mixed scorers) exits 1. `summary.json` compares the run
with the seven-tool Gemini arm's stage 1, rep 1 (`--versus`), which must hold every
task the run covers and, like the A/A set (`--aa`), be scored by the same judge
(`x1host.records`; `score.py` rescores a stored set). It also counts where the judge
and the rule agree (`scorer_agreement`); each disagreement goes to
`disagreements.jsonl` and `disagreements.md`.

`--check-figures` rebuilds the key figures as stage 0 did (`refresh.py --all`, then
`conventions.py`, then `build_key_figures.py` under the original set's waivers) into
`<out>/recordings`, and lists each task whose figures moved. It needs dev's dfo-apis
behind `just apis-proxy` at `DFO_APIS_URL` and refuses to start without it.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx2
from harness.reply_figures import drawn_series
from harness.wire import (
    STUDIO_FRAME_ADAPTER,
    ActivityStep,
    ComponentCreated,
    Done,
    ElicitationAnswer,
    ElicitationRequest,
    ErrorFrame,
    InterruptDecision,
    InterruptResponse,
    MessageComplete,
    OptionAnswer,
    PlanApproved,
    PlanProposed,
    PlanVersioned,
    StepStatus,
    StudioFrame,
    TurnRequest,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

from x1host import cases, decision, judge, key_figures, scoring  # noqa: E402
from x1host import records as stored  # noqa: E402
from x1host.build import deployed_build  # noqa: E402
from x1host.target import DEV_BASE_URL, ENV_FILE  # noqa: E402

ATTEMPTS = 3
# The wait before the second and the third attempt of a task whose attempt was void.
RETRY_BACKOFF_S = (10.0, 30.0)
# Statuses that say nothing of the turn: a timeout, a conversation held by another
# request, a rate limit; with every 5xx.
VOID_STATUSES = frozenset({408, 409, 429})
TURN_TIMEOUT_S = 300.0
# A turn that pauses more often than this is ended as a failure.
MAX_SEGMENTS = 8
TOKEN_VAR = "STUDIO_API_TOKEN"
RESULTS = HERE / ".results"
VERSUS_DIR = RESULTS / "stage1-gemini"
AA_DIR = RESULTS / "stage0-gemini"
# A gap between the arms below this many tasks is no finding (one run against one).
NOISE_TASKS = 10
_MAGNITUDES = {"thousands": 1e3, "millions": 1e6, "billions": 1e9, "trillions": 1e12}
_clock = time.monotonic
_sleep = asyncio.sleep


def _load_ask() -> ModuleType:
    """`scripts/ask.py`, which is no package, loaded by its path."""
    spec = importlib.util.spec_from_file_location("x1_studio_ask", REPO / "scripts" / "ask.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses resolve their annotations through the module's entry.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ask = _load_ask()


# --- the target ----------------------------------------------------------------------


class HostRefusedError(SystemExit):
    """A Studio URL the run must not call: anything but the plain dev service URL."""


def check_dev(base_url: str) -> str:
    """`base_url` without a trailing slash, when it is `DEV_BASE_URL`, which pins the
    service, its project number and its region.

    Raises:
        HostRefusedError: `base_url` is any other URL.
    """
    if base_url.rstrip("/") != DEV_BASE_URL:
        raise HostRefusedError(f"refusing {base_url}: only {DEV_BASE_URL}")
    return DEV_BASE_URL


def studio_token(env_file: Path = ENV_FILE) -> str:
    """`STUDIO_API_TOKEN` from the environment, else from `env_file`."""
    if token := os.environ.get(TOKEN_VAR):
        return token
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == TOKEN_VAR and (value := value.strip().strip("'\"")):
                return value
    raise SystemExit(
        f"{TOKEN_VAR} is unset; export it or run under `uv run --env-file <dfo-ai>/.env`"
    )


# --- one turn ------------------------------------------------------------------------


class StreamClosedError(Exception):
    """A segment that ended with no `done`, no error frame and no pause."""


class StatusError(Exception):
    """A non-200 answer from a Studio route."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


type Segment = Callable[[str, dict[str, Any]], AsyncIterator[StudioFrame]]


def http_segment(client: httpx2.AsyncClient) -> Segment:
    """The frames of each SSE segment `client` streams from a Studio route."""

    async def segment(path: str, body: dict[str, Any]) -> AsyncIterator[StudioFrame]:
        async with client.stream("POST", path, json=body) as response:
            if response.status_code != 200:
                await response.aread()
                raise StatusError(response.status_code, response.text[:300])
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    yield STUDIO_FRAME_ADAPTER.validate_json(line[len("data: ") :])

    return segment


@dataclass
class Turn:
    """What one turn showed: the reply it closed on, how it ended, every plan card
    (`plans`), each re-draft (`repairs`), each approved plan (`approved`), each
    pause answered and how (`approvals`, `elicitations`), and the cards drawn."""

    reply: str = ""
    ending: str = "closed"
    error: str | None = None
    trace_id: str | None = None
    plans: list[dict[str, Any]] = field(default_factory=list)
    repairs: list[dict[str, Any]] = field(default_factory=list)
    approved: list[dict[str, Any]] = field(default_factory=list)
    approvals: list[dict[str, Any]] = field(default_factory=list)
    elicitations: list[dict[str, Any]] = field(default_factory=list)
    cards: list[dict[str, Any]] = field(default_factory=list)
    # The steps whose last frame failed.
    failed_steps: list[str] = field(default_factory=list)

    @property
    def route(self) -> str:
        """`planner` when a plan card was shown or approved, else `direct`."""
        return "planner" if self.plans or self.approved else "direct"


def _plan_entry(frame: PlanProposed) -> dict[str, Any]:
    return {
        "version": frame.version,
        "revision": frame.revision,
        "title": frame.title,
        "summary": frame.summary,
        "steps": [step.label for step in frame.steps],
        "decisions": [{"question": d.question, "chosen": d.chosen} for d in frame.decisions or []],
        "new_plan": bool(frame.new_plan),
    }


def answer_elicitation(
    frame: ElicitationRequest,
) -> tuple[InterruptDecision, dict[str, ElicitationAnswer] | None, dict[str, Any]]:
    """The decision and answers `ask.py --yes` gives `frame`, and the record of each
    question with the option it chose (`skipped` for one left to the agent, `None`
    for one that dismissed the whole pause)."""
    answers: dict[str, ElicitationAnswer] = {}
    questions = []
    for question in frame.questions:
        answer = ask._auto_answer(question)
        labels = {option.id: option.label for option in question.options or []}
        if isinstance(answer, OptionAnswer):
            chosen: str | None = labels[answer.option_id]
        else:
            chosen = None if answer is None else "skipped"
        questions.append(
            {
                "id": question.id,
                "question": question.question,
                "input": question.input.value,
                "options": list(labels.values()),
                "recommended": next(
                    (o.label for o in question.options or [] if o.recommended), None
                ),
                "chosen": chosen,
            }
        )
        if answer is not None:
            answers[question.id] = answer
    dismissed = len(answers) < len(frame.questions)
    choice = InterruptDecision.SKIP if dismissed else InterruptDecision.ANSWER
    record = {"interrupt_id": frame.interrupt_id, "decision": choice.value, "questions": questions}
    return choice, None if dismissed else answers, record


async def drive_turn(segment: Segment, question: str, *, conversation_id: str) -> Turn:
    """One turn of `question` in a new conversation, every pause answered as
    `ask.py --yes` answers it. As in `ask.stream_segment`, a segment ends on the last
    of its pause, `done` and error frames: an earlier pause is left unanswered, and an
    error after a pause ends the turn. Transport errors, `StatusError` and
    `StreamClosedError` propagate."""
    turn = Turn()
    path = "/api/studio/turn"
    body = TurnRequest(
        kind="turn.request", schema_version=1, conversation_id=conversation_id, message=question
    ).model_dump(mode="json", exclude_none=True)
    for _ in range(MAX_SEGMENTS):
        ending: PlanProposed | ElicitationRequest | Done | ErrorFrame | None = None
        async for frame in segment(path, body):
            if isinstance(frame, PlanProposed | ElicitationRequest | Done | ErrorFrame):
                ending = frame
            match frame:
                case MessageComplete():
                    turn.reply = frame.text
                case PlanProposed():
                    turn.plans.append(_plan_entry(frame))
                case PlanVersioned():
                    turn.repairs.append(
                        {"version": frame.version, "changed": list(frame.changed or [])}
                    )
                case PlanApproved():
                    turn.approved.append(
                        {"version": frame.version, "revision": frame.revision, "title": frame.title}
                    )
                case ComponentCreated():
                    turn.cards.append(frame.model_dump(mode="json", exclude_none=True))
                case ActivityStep(status=StepStatus.FAILED):
                    turn.failed_steps.append(frame.step_id)
                case ActivityStep(status=StepStatus.COMPLETE) if frame.step_id in turn.failed_steps:
                    # A later try of the step settled it.
                    turn.failed_steps.remove(frame.step_id)
        match ending:
            case None:
                raise StreamClosedError(f"{path} closed with no done, error or pause")
            case ErrorFrame():
                turn.ending, turn.error = "error", ending.error.error.value
                return turn
            case Done():
                turn.ending, turn.trace_id = "done", ending.trace_id
                return turn
        pause = ending
        payload: dict[str, ElicitationAnswer] | None = None
        if isinstance(pause, PlanProposed):
            choice = InterruptDecision.APPROVE
            turn.approvals.append({"version": pause.version, "decision": choice.value})
        else:
            choice, payload, record = answer_elicitation(pause)
            turn.elicitations.append(record)
        body = InterruptResponse(
            kind="interrupt.response",
            schema_version=1,
            conversation_id=conversation_id,
            interrupt_id=pause.interrupt_id,
            decision=choice,
            answers=payload,
        ).model_dump(mode="json", exclude_none=True)
        path = "/api/studio/interrupt"
    turn.ending = "pauses"
    return turn


# --- scoring -------------------------------------------------------------------------


def _change_point(component: Mapping[str, Any]) -> list[tuple[float, str]]:
    """A stat card's change as a point at its basis span ("2023/2024"): a percent
    change in percent, a difference in the card's unit."""
    change = component.get("change") if component.get("type") == "stat_card" else None
    if not isinstance(change, Mapping) or change.get("value") is None:
        return []
    basis = change.get("basis")
    if not isinstance(basis, Sequence) or isinstance(basis, str) or len(basis) != 2:
        return []
    unit = component.get("unit")
    factor = (
        _MAGNITUDES.get(str(unit.get("magnitude")), 1.0)
        if isinstance(unit, Mapping) and change.get("derivation") != "percent_change"
        else 1.0
    )
    return [(float(change["value"]) * factor, f"{basis[0]}/{basis[1]}")]


def card_pass(
    key: key_figures.Key, cards: Sequence[Mapping[str, Any]]
) -> tuple[bool, list[float | None], list[bool]]:
    """`key` against the points `cards` draw, passing on any one group: each figure
    holds when a drawn point, scaled by its unit's magnitude (and times 100 for a
    percentage, a share drawn as a fraction), lies within `scoring.TOLERANCE` of one
    of its values at that value's period (`scoring.period_agrees` on the point's
    period; a stat card's change stands at its basis span, "2023/2024"), and its
    member, where a rank names one, is a series coordinate or named
    in a series label or card title. The result is the first group passed, else the
    first group's."""
    points: list[tuple[float, str | None]] = []
    text: list[str] = []
    coordinates: set[str] = set()
    for card in cards:
        component = (card.get("payload") or {}).get("component") or {}
        title = component.get("title")
        text.append(str(title.get("text") if isinstance(title, Mapping) else title or ""))
        for series in drawn_series(component, card.get("fact_summary") or {}):
            text.append(series.label)
            coordinates |= set((series.coordinates or {}).values())
            unit = series.unit
            scale = (
                _MAGNITUDES.get(str(unit.get("magnitude")), 1.0)
                if isinstance(unit, Mapping)
                else 1.0
            )
            points += [(float(value) * scale, period) for period, value in series.points]
        points += _change_point(component)
    joined = "\n".join(text)
    scores = []
    for figures in key:
        matched = []
        named = []
        for figure in figures:
            factors = (1.0, 100.0) if figure.percent else (1.0,)
            hit = next(
                (
                    v * f
                    for v, period in points
                    for f in factors
                    for i, target in enumerate(figure.values)
                    if target
                    and abs(abs(v * f) - abs(target)) <= scoring.TOLERANCE * abs(target)
                    and scoring.period_agrees(period, figure.period(i))
                ),
                None,
            )
            matched.append(hit)
            named.append(
                not figure.members
                or any(m in coordinates or scoring.member_named(m, joined) for m in figure.members)
            )
        passed = (
            bool(figures) and bool(cards) and all(m is not None for m in matched) and all(named)
        )
        scores.append((passed, matched, named))
    if not scores:
        return False, [], []
    return next((score for score in scores if score[0]), scores[0])


def void_reason(error: BaseException) -> str | None:
    """Why an attempt that raised `error` is void, or `None` when the error is the
    turn's outcome."""
    if isinstance(error, StatusError):
        void = error.status >= 500 or error.status in VOID_STATUSES
        return f"status {error.status}" if void else None
    if isinstance(error, StreamClosedError):
        return "stream closed"
    if isinstance(error, httpx2.TransportError):
        return f"transport: {type(error).__name__}"
    return None


# --- records and resume --------------------------------------------------------------


def read_records(out: Path, *, repair: bool = False) -> list[dict[str, Any]]:
    """The records in `out`. A torn last line, from a run killed mid-write, is left
    out with a warning, so its task runs again; with `repair` the file is rewritten
    without it, so the next record starts on a line of its own (`x1host.records.read`)."""
    return stored.read(out, repair=repair)


def attempts_made(records: Sequence[Mapping[str, Any]], task: str) -> int:
    return max((r["attempt"] for r in records if r["task"] == task), default=0)


def schedule(
    run_cases: Sequence[cases.Case], records: Sequence[Mapping[str, Any]]
) -> list[cases.Case]:
    """The cases still to run: those with no attempt that is not void, and fewer
    than `ATTEMPTS` attempts."""
    done = {r["task"] for r in records if r["void"] is None or r["attempt"] >= ATTEMPTS}
    return [case for case in run_cases if case.id not in done]


def outcomes(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Each task's last attempt that is not void."""
    found: dict[str, Mapping[str, Any]] = {}
    for record in sorted(records, key=lambda r: r["attempt"]):
        if record["void"] is None:
            found[record["task"]] = record
    return found


def record_of(
    case: cases.Case,
    key: key_figures.Key,
    *,
    attempt: int,
    turn: Turn | None,
    void: str | None,
    failure: str | None,
    wall_s: float,
    conversation_id: str,
    base_url: str,
    expressible: bool,
) -> dict[str, Any]:
    turn = turn or Turn(ending="failed", error=failure)
    score = scoring.key_pass(key, turn.reply)
    cards_passed, cards_matched, cards_named = card_pass(key, turn.cards)
    return {
        "task": case.id,
        "arm": "studio",
        "attempt": attempt,
        "void": void,
        "set": "main",
        "derived_steps": case.derived_steps,
        "expressible": expressible,
        "passed": score.passed,
        "matched": list(score.matched),
        "named": list(score.named),
        "card_passed": cards_passed,
        "card_matched": cards_matched,
        "card_named": cards_named,
        "reply": turn.reply,
        "ending": turn.ending,
        "error": turn.error or failure,
        "route": turn.route,
        "plan_drafts": turn.plans,
        "plan_repairs": turn.repairs,
        "plans_approved": turn.approved,
        "approvals": turn.approvals,
        "elicitations": turn.elicitations,
        "elicited": bool(turn.elicitations),
        "cards": len(turn.cards),
        "failed_steps": turn.failed_steps,
        # The stream names no model; the turn's trace on Langfuse dev does.
        "model_ids": [],
        "trace_id": turn.trace_id,
        "conversation_id": conversation_id,
        "wall_s": round(wall_s, 1),
        "day": datetime.now(UTC).date().isoformat(),
        "endpoint_base": base_url,
    }


async def run_task(
    segment: Segment, case: cases.Case, *, timeout: float = TURN_TIMEOUT_S
) -> tuple[Turn | None, str | None, str | None, str, float]:
    """One attempt: the turn, its void reason, its failure, its conversation and its
    wall time."""
    conversation_id = f"x1studio_{uuid.uuid4().hex[:12]}"
    started = _clock()
    turn = failure = void = None
    try:
        async with asyncio.timeout(timeout):
            turn = await drive_turn(segment, case.question, conversation_id=conversation_id)
    except TimeoutError:
        failure = f"timeout after {timeout:.0f}s"
    except (StatusError, StreamClosedError, httpx2.TransportError) as error:
        if isinstance(error, StatusError) and error.status in (401, 403):
            raise SystemExit(f"Studio refused the bearer: {error}") from None
        void = void_reason(error)
        failure = str(error)[:300] or type(error).__name__
    return turn, void, failure, conversation_id, _clock() - started


# --- the summary ---------------------------------------------------------------------


def _verdict(passed: bool | None) -> str:
    return "unscored" if passed is None else "pass" if passed else "fail"


def _versus(versus: Path) -> list[dict[str, Any]]:
    """The seven arm's main records of stage 1, rep 1, `x1host.records.checked`."""
    return stored.checked(
        [
            r
            for r in read_records(versus)
            if r["arm"] == "seven" and r["stage"] == "1" and r["rep"] == 1 and r["set"] == "main"
        ]
    )


def _seven(versus: Path) -> dict[str, bool]:
    """Each main task's pass on the seven arm, stage 1, rep 1, its last non-void attempt."""
    return {task: bool(r["passed"]) for task, r in outcomes(_versus(versus)).items()}


def _comparable(versus: Path, aa_dir: Path, scorer: Mapping[str, Any]) -> int | None:
    """The A/A set's discordant count, once `--versus` and `--aa` are found scored
    by this run's scorer (`scorer`).

    Raises:
        SystemExit: A set holds a record with no verdict, or another scorer.
    """
    mine = [{"set": "main", "scorer": dict(scorer)}]
    try:
        stored.same_scorer(mine, _versus(versus), theirs_name=f"--versus {versus}")
        aa = stored.load(aa_dir)
        stored.same_scorer(mine, aa, theirs_name=f"--aa {aa_dir}")
    except stored.RecordsRefusedError as error:
        raise SystemExit(str(error)) from None
    return decision.stage_zero(aa).discordant if aa else None


def _tally(
    tasks: Sequence[str], mine: Mapping[str, bool], seven: Mapping[str, bool]
) -> dict[str, int]:
    """Both arms over the tasks of `tasks` each holds an outcome for."""
    both = [t for t in tasks if t in seven]
    return {
        "n": len(both),
        "passed": sum(mine[t] for t in both),
        "seven_passed": sum(seven[t] for t in both),
        "wins": sum(mine[t] and not seven[t] for t in both),
        "losses": sum(seven[t] and not mine[t] for t in both),
    }


def summarise(
    records: Sequence[Mapping[str, Any]],
    *,
    total: int,
    seven: Mapping[str, bool],
    aa_discordant: int | None,
) -> dict[str, Any]:
    """The run's figure over `total` tasks, which `records` covers, against the seven
    arm per task, by stratum, by route, and plan-right against reply-right."""
    runs = outcomes(records)
    tasks = sorted(runs)
    mine = {t: bool(runs[t]["passed"]) for t in tasks}
    # `score.py` drops a card verdict it cannot score again under another key.
    carded = all(runs[t].get("card_passed") is not None for t in tasks)
    cards = {t: bool(runs[t]["card_passed"]) for t in tasks}
    per_task = {
        t: ("W" if mine[t] and not seven[t] else "L" if seven[t] and not mine[t] else "=")
        for t in tasks
        if t in seven
    }
    overall = _tally(tasks, mine, seven)
    gap = overall["wins"] - overall["losses"]
    strata = {
        "fewer than two derived steps": [t for t in tasks if runs[t]["derived_steps"] < 2],
        "two or more derived steps": [t for t in tasks if runs[t]["derived_steps"] >= 2],
        "expressible in the public read form": [t for t in tasks if runs[t]["expressible"]],
    }
    routes = Counter(runs[t]["route"] for t in tasks)
    return {
        "passed": f"{sum(mine.values())}/{total}",
        "scored": len(tasks),
        "unscored": total - len(tasks),
        "voids": sum(1 for r in records if r["void"] is not None),
        "no_elicitation": _tally([t for t in tasks if not runs[t]["elicited"]], mine, seven),
        "versus_seven": {**overall, "gap": gap, "per_task": per_task},
        "noise": {
            "aa_discordant": aa_discordant,
            "no_finding_below": NOISE_TASKS,
            "finding": abs(gap) >= NOISE_TASKS,
        },
        "strata": {name: _tally(ts, mine, seven) for name, ts in strata.items()},
        "plan_vs_reply": {
            "plan_right": sum(cards.values()),
            "reply_right": sum(mine.values()),
            "both": sum(cards[t] and mine[t] for t in tasks),
            "plan_right_reply_wrong": sorted(t for t in tasks if cards[t] and not mine[t]),
            "reply_right_plan_wrong": sorted(t for t in tasks if mine[t] and not cards[t]),
        }
        if carded
        else {"refused": "card verdicts were dropped on a rescore under other key figures"},
        "route": {
            route: {"n": n, "passed": sum(mine[t] for t in tasks if runs[t]["route"] == route)}
            for route, n in sorted(routes.items())
        },
        "endings": dict(Counter(runs[t]["ending"] for t in tasks)),
        "note": (
            "The tasks shaped the planner's prompts, so the figure is an upper bound. "
            "Plan-right reads the key figures off the cards the turn drew."
        ),
    }


# --- the key-figure freshness check --------------------------------------------------


def figures_moved(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    """Each task whose key figures differ between two `key_figures.json` bodies,
    after "question_asks_sha256" when the two were built from different ask groups."""

    def close(a: Any, b: Any) -> bool:
        if isinstance(a, float | int) and isinstance(b, float | int):
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b, strict=True))
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
        return a == b

    tasks = old["tasks"].keys() | new["tasks"].keys()
    asks = old.get("question_asks_sha256") != new.get("question_asks_sha256")
    return [
        *(["question_asks_sha256"] if asks else []),
        *sorted(t for t in tasks if not close(old["tasks"].get(t), new["tasks"].get(t))),
    ]


def _apis_listening() -> bool:
    url = os.environ.get("DFO_APIS_URL", "http://localhost:8083")
    try:
        httpx2.get(url, timeout=5.0)
    except httpx2.TransportError:
        return False
    return True


def check_figures(key_figures_path: Path, out: Path) -> int:
    """Rebuild the key figures as stage 0 did into `out` and list the tasks that moved."""
    if not _apis_listening():
        raise SystemExit(
            "--check-figures needs dev's dfo-apis behind `just apis-proxy` at DFO_APIS_URL "
            "(http://localhost:8083); nothing answers there"
        )
    held = json.loads(key_figures_path.read_text())
    recordings = out / "recordings"
    python = [sys.executable]
    steps = [
        [
            *python,
            str(HERE.parent / "planner_entry" / "refresh.py"),
            "--all",
            "--out",
            str(recordings),
        ],
        [*python, str(HERE / "conventions.py"), "--recordings", str(recordings)],
    ]
    # Each step exits 1 on any fault it lists; build_key_figures.py's list is the read.
    for step in steps:
        print("$", " ".join(step[1:]), flush=True)
        code = subprocess.run(step, check=False).returncode
        print(f"exit {code}", flush=True)
    waivers = Path(held["recordings"]) / "conventions" / "waivers.json"
    if waivers.exists():
        (recordings / "conventions").mkdir(parents=True, exist_ok=True)
        shutil.copy(waivers, recordings / "conventions" / "waivers.json")
    rebuilt = recordings / "key_figures.json"
    build = [*python, str(HERE / "build_key_figures.py"), "--recordings", str(recordings)]
    subprocess.run([*build, "--out", str(rebuilt)], check=False)
    if not rebuilt.exists():
        raise SystemExit(f"build_key_figures.py wrote no {rebuilt}")
    moved = figures_moved(held, json.loads(rebuilt.read_text()))
    for task in moved:
        print(f"moved: {task}")
    tasks = [task for task in moved if task != "question_asks_sha256"]
    print(f"{len(tasks)} of {len(held['tasks'])} tasks moved -> {rebuilt}")
    return 1 if moved else 0


# --- the run -------------------------------------------------------------------------


def _expressible() -> set[str]:
    form = json.loads((HERE / "read_form.json").read_text())
    return {t for t, v in form["tasks"].items() if v["verdict"] != "inexpressible"}


async def main(argv: Sequence[str] | None = None, *, segment: Segment | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--key-figures", type=Path, default=cases.KEY_FIGURES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default=DEV_BASE_URL)
    parser.add_argument("--only", help="comma-separated task ids")
    parser.add_argument(
        "--max-wall", type=float, help="stop once the run has run this many seconds"
    )
    parser.add_argument("--versus", type=Path, default=VERSUS_DIR)
    parser.add_argument("--aa", type=Path, default=AA_DIR, help="stage 0 run, for the A/A noise")
    parser.add_argument("--check-figures", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    base_url = check_dev(args.base_url)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.check_figures:
        return check_figures(args.key_figures, args.out)
    figures = {
        t: key_figures.key_from_json(f)
        for t, f in json.loads(args.key_figures.read_text())["tasks"].items()
    }
    run_cases = [c for c in cases.run_list(cases.load_sets(), []) if c.set == "main"]
    if args.only:
        wanted = set(args.only.split(","))
        run_cases = [c for c in run_cases if c.id in wanted]
    if missing := [c.id for c in run_cases if c.id not in figures]:
        raise SystemExit(f"--key-figures lacks {len(missing)} tasks: {missing[:5]}")
    if unitless := judge.unitless(figures):
        raise SystemExit(f"--key-figures holds figures with no unit: {unitless[:5]}")
    try:
        seven = _seven(args.versus)
    except stored.RecordsRefusedError as error:
        raise SystemExit(f"--versus {args.versus}: {error}") from None
    if missing := [c.id for c in run_cases if c.id not in seven]:
        raise SystemExit(
            f"--versus {args.versus} holds no stage 1, rep 1 outcome of the seven arm for "
            f"{len(missing)} tasks: {missing[:5]}"
        )
    figures_sha256 = key_figures.file_sha256(args.key_figures)
    scorer = judge.identity(figures_sha256)
    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"runs": []}
    records = read_records(args.out, repair=not args.dry_run)
    try:
        stored.resumable(records, main=scorer)
    except stored.RecordsRefusedError as error:
        raise SystemExit(f"{args.out}: {error}") from None
    todo = schedule(run_cases, records)
    print(f"studio on {base_url}: {len(todo)} tasks to run -> {args.out}")
    if args.dry_run:
        for case in todo:
            print(f"  {case.id}")
        return 0

    aa_discordant = _comparable(args.versus, args.aa, scorer)
    jev_client = httpx2.AsyncClient()
    try:
        jev = judge.connect(jev_client)
        await jev.preflight()
    except (judge.JudgeUnavailableError, judge.JudgeAnswerError) as error:
        await jev_client.aclose()
        raise SystemExit(f"the judge cannot score this run: {error}") from None
    expressible = _expressible()
    entry = {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_url": base_url,
        "key_figures_sha256": figures_sha256,
        "scorer": scorer,
        "build": asdict(deployed_build(base_url)),
        "build_end": None,
    }
    manifest["runs"].append(entry)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    headers = {"Authorization": f"Bearer {studio_token()}"}
    timeout = httpx2.Timeout(TURN_TIMEOUT_S + 10, connect=30.0)
    started = _clock()
    refused = False
    try:
        async with httpx2.AsyncClient(
            base_url=base_url, headers=headers, timeout=timeout
        ) as client:
            stream = segment or http_segment(client)
            with (args.out / "records.jsonl").open("a") as sink:
                for case in todo:
                    attempt = attempts_made(records, case.id)
                    retry = False
                    while attempt < ATTEMPTS:
                        if args.max_wall is not None and _clock() - started >= args.max_wall:
                            print(
                                f"stopped: {_clock() - started:.0f}s run, --max-wall {args.max_wall}"
                            )
                            return 3
                        if retry:
                            await _sleep(RETRY_BACKOFF_S[min(attempt, 2) - 1])
                        attempt += 1
                        turn, void, failure, conversation, wall = await run_task(stream, case)
                        record = record_of(
                            case,
                            figures[case.id],
                            attempt=attempt,
                            turn=turn,
                            void=void,
                            failure=failure,
                            wall_s=wall,
                            conversation_id=conversation,
                            base_url=base_url,
                            expressible=case.id in expressible,
                        )
                        record = await judge.overlay(
                            record,
                            figures[case.id],
                            case.question,
                            record["reply"],
                            jev=jev,
                            key_figures_sha256=figures_sha256,
                        )
                        sink.write(json.dumps(record) + "\n")
                        sink.flush()
                        records.append(record)
                        print(
                            f"  {case.id} a{attempt}: {record['ending']}, {record['route']}, "
                            f"{_verdict(record['passed'])}, {wall:.0f}s"
                            f"{', void ' + void if void else ''}",
                            flush=True,
                        )
                        if void is None:
                            break
                        retry = True
    finally:
        await jev_client.aclose()
        try:
            entry["build_end"] = asdict(deployed_build(base_url))
        except (SystemExit, Exception) as error:  # the summary is written regardless
            entry["build_end_error"] = str(error)[:300] or type(error).__name__
        manifest_path.write_text(json.dumps(manifest, indent=1))
        covered = {c.id for c in run_cases}
        mine = [r for r in records if r["task"] in covered]
        summary: dict[str, Any]
        try:
            summary = summarise(
                stored.checked(mine),
                total=len(run_cases),
                seven=seven,
                aa_discordant=aa_discordant,
            )
            summary["scorer_agreement"] = stored.write_disagreements(mine, args.out)
        except stored.RecordsRefusedError as error:
            summary = {"refused": str(error)}
            refused = True
        summary["scorer"] = scorer
        summary["build"] = entry["build"]
        summary["build_end"] = entry["build_end"]
        summary["build_end_error"] = entry.get("build_end_error")
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"passed {summary.get('passed', 'refused')}; summary -> {args.out / 'summary.json'}")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
