"""The X1 gate's decision on one host, and stage 0's stop checks, as `x1-prereg.md`
freezes them.

A record is one attempt of one run: `task`, `arm` (`plan` or `seven`), `rep` (1 to
3), `attempt`, `passed`, `void` (the void reason or `None`), `set` (`main` or
`no_harm`), `derived_steps`, `model_ids`, `thinking_level` (the run's) and
`thinking_levels` (each request's, on Gemini), `day` (UTC) and `endpoint_base`. A void
attempt is run again; a run's outcome is its last attempt that is not void.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

DELTA = 0.08
ALPHA = 0.05
ARMS = ("plan", "seven")
VOID_RATE_GAP = 0.05
UNSCORED_SHARE = 0.10
NO_HARM_NET_LOSSES = 2
CEILING = 0.92
_STRATA = ("fewer than two derived steps", "two or more derived steps")
_EXPRESSIBLE = "expressible in the public read form"

type Record = Mapping[str, Any]


def sign_test(wins: int, losses: int) -> float:
    """One-sided exact sign test: P(X >= wins) for X ~ Bin(wins + losses, 1/2)."""
    trials = wins + losses
    if not trials:
        return 1.0
    return sum(math.comb(trials, k) for k in range(wins, trials + 1)) / 2**trials


@dataclass
class HostVerdict:
    """A host's decision. `refusals` name why the records cannot be decided; a host
    with any refusal does not pass."""

    n: int = 0
    wins: int = 0
    losses: int = 0
    required: int = 0
    p_value: float = 1.0
    passed: bool = False
    refusals: list[str] = field(default_factory=list)
    void_rates: dict[str, float] = field(default_factory=dict)
    unscored: list[str] = field(default_factory=list)
    no_harm: dict[str, Any] = field(default_factory=dict)
    strata: dict[str, dict[str, int]] = field(default_factory=dict)


def _outcomes(records: Iterable[Record]) -> dict[tuple[str, str, str, int], Record]:
    """The last attempt that is not void of each (set, task, arm, rep)."""
    runs: dict[tuple[str, str, str, int], Record] = {}
    for record in sorted(records, key=lambda r: r["attempt"]):
        if record["void"] is None:
            runs[(record["set"], record["task"], record["arm"], record["rep"])] = record
    return runs


def _cells(
    runs: Mapping[tuple[str, str, str, int], Record], set_name: str, tasks: Iterable[str]
) -> tuple[dict[str, dict[str, bool]], list[str], list[str]]:
    """Each scored task's pass per arm, the unscored tasks, and the refusals of
    disagreeing tasks missing their reruns."""
    cells: dict[str, dict[str, bool]] = {}
    unscored: list[str] = []
    refusals: list[str] = []
    for task in sorted(set(tasks)):
        first = {arm: run for arm in ARMS if (run := runs.get((set_name, task, arm, 1)))}
        if len(first) < len(ARMS):
            unscored.append(task)
            continue
        if first["plan"]["passed"] == first["seven"]["passed"]:
            cells[task] = {arm: bool(first[arm]["passed"]) for arm in ARMS}
            continue
        reps = {
            arm: [run for rep in (1, 2, 3) if (run := runs.get((set_name, task, arm, rep)))]
            for arm in ARMS
        }
        if any(len(arm_runs) < 3 for arm_runs in reps.values()):
            refusals.append(f"{task}: the arms disagree on rep 1 and reps 2 and 3 are missing")
            continue
        cells[task] = {arm: sum(bool(r["passed"]) for r in reps[arm]) >= 2 for arm in ARMS}
    return cells, unscored, refusals


def _tally(cells: Mapping[str, Mapping[str, bool]], tasks: Iterable[str]) -> tuple[int, int]:
    wins = losses = 0
    for task in tasks:
        plan, seven = cells[task]["plan"], cells[task]["seven"]
        wins += plan and not seven
        losses += seven and not plan
    return wins, losses


def _shared_refusals(records: Sequence[Record], *, one_day: bool = True) -> list[str]:
    refusals = []
    ids = {model for r in records for model in r.get("model_ids") or [] if model}
    if len(ids) > 1:
        refusals.append(f"the runs resolved to more than one model: model ids {sorted(ids)}")
    if missing := sum(1 for r in records if not any(r.get("model_ids") or [])):
        refusals.append(f"{missing} runs recorded no model id")
    levels = {r.get("thinking_level") for r in records} | {
        level for r in records for level in r.get("thinking_levels") or ()
    }
    if len(levels) > 1:
        refusals.append(f"the runs span more than one thinking level: {sorted(map(str, levels))}")
    if one_day and len(days := {r["day"] for r in records}) > 1:
        refusals.append(f"the runs span more than one UTC day: days {sorted(days)}")
    if len(bases := {r["endpoint_base"] for r in records}) > 1:
        refusals.append(f"the runs span more than one harness: {sorted(bases)}")
    return refusals


def decide_host(
    records: Sequence[Record], *, delta: float = DELTA, expressible: set[str] | None = None
) -> HostVerdict:
    """The decision on one host over its stage 1 and 2 records. With `expressible`, the
    tasks a draft in the public read form can state, their gain is reported beside the
    gain on every task; it does not gate."""
    verdict = HostVerdict(refusals=_shared_refusals(records))
    # A run scored both as a main task and as a no-harm case is one attempt.
    attempts: dict[str, dict[tuple[str, int, int], bool]] = defaultdict(dict)
    for record in records:
        key = (record["task"], record["rep"], record["attempt"])
        attempts[record["arm"]][key] = record["void"] is not None
    verdict.void_rates = {arm: sum(v.values()) / len(v) for arm, v in attempts.items() if v}
    rates = [verdict.void_rates.get(arm, 0.0) for arm in ARMS]
    if abs(rates[0] - rates[1]) > VOID_RATE_GAP:
        verdict.refusals.append(
            f"void rates differ between arms by more than 5 points: {verdict.void_rates}"
        )

    runs = _outcomes(records)
    main_tasks = {r["task"] for r in records if r["set"] == "main"}
    cells, verdict.unscored, missing = _cells(runs, "main", main_tasks)
    verdict.refusals += missing
    if main_tasks and len(verdict.unscored) / len(main_tasks) > UNSCORED_SHARE:
        verdict.refusals.append(
            f"{len(verdict.unscored)} of {len(main_tasks)} tasks unscored, more than 10%"
        )

    verdict.n = len(cells)
    verdict.wins, verdict.losses = _tally(cells, cells)
    verdict.required = math.ceil(round(delta * verdict.n, 9))
    verdict.p_value = sign_test(verdict.wins, verdict.losses)

    steps = {r["task"]: r["derived_steps"] for r in records if r["set"] == "main"}
    for name in _STRATA:
        tasks = [t for t in cells if (steps[t] >= 2) == (name == _STRATA[1])]
        wins, losses = _tally(cells, tasks)
        verdict.strata[name] = {"n": len(tasks), "wins": wins, "losses": losses}
    if expressible is not None:
        tasks = [t for t in cells if t in expressible]
        wins, losses = _tally(cells, tasks)
        verdict.strata[_EXPRESSIBLE] = {"n": len(tasks), "wins": wins, "losses": losses}

    harm_tasks = {r["task"] for r in records if r["set"] == "no_harm"}
    harm_cells, _, harm_missing = _cells(runs, "no_harm", harm_tasks)
    verdict.refusals += harm_missing
    wins, losses = _tally(harm_cells, harm_cells)
    verdict.no_harm = {
        "wins": wins,
        "losses": losses,
        "tripped": losses - wins > NO_HARM_NET_LOSSES,
    }

    verdict.passed = (
        not verdict.refusals
        and verdict.wins - verdict.losses >= verdict.required
        and verdict.p_value < ALPHA
        and not verdict.no_harm["tripped"]
    )
    return verdict


@dataclass
class StageZero:
    """Stage 0 on one host: the control's pass rate over both runs, the tasks whose
    two runs disagree, the two-sided sign test on them, and the two stop checks."""

    tasks: int
    pass_rate: float
    discordant: int
    p_value: float
    ceiling_stop: bool
    halt: bool
    # Why the runs cannot be pooled (one model, one thinking level, one harness);
    # stage 0 is not held to one UTC day.
    refusals: list[str] = field(default_factory=list)


def stage_zero(records: Sequence[Record]) -> StageZero:
    """Stage 0's A/A read of the control arm, main set, reps 1 and 2."""
    runs = _outcomes(r for r in records if r["arm"] == "seven" and r["set"] == "main")
    tasks = sorted(
        {task for (_, task, _, rep) in runs if rep == 1}
        & {task for (_, task, _, rep) in runs if rep == 2}
    )
    first = [bool(runs[("main", t, "seven", 1)]["passed"]) for t in tasks]
    second = [bool(runs[("main", t, "seven", 2)]["passed"]) for t in tasks]
    only_first = sum(a and not b for a, b in zip(first, second, strict=True))
    only_second = sum(b and not a for a, b in zip(first, second, strict=True))
    p_value = min(1.0, 2 * sign_test(max(only_first, only_second), min(only_first, only_second)))
    rate = (sum(first) + sum(second)) / (2 * len(tasks)) if tasks else 0.0
    return StageZero(
        tasks=len(tasks),
        pass_rate=rate,
        discordant=only_first + only_second,
        p_value=p_value,
        ceiling_stop=rate >= CEILING,
        halt=p_value < ALPHA,
        refusals=_shared_refusals(records, one_day=False),
    )


def manifest_refusals(
    manifest: Mapping[str, Any], records: Sequence[Record], notes: Mapping[str, str]
) -> list[str]:
    """Why `records` cannot be decided against `notes`, the sha256 of each frozen
    note by file name: a stage the records hold that the manifest never started,
    or a manifest stage that names other notes."""
    refusals = []
    started = defaultdict(list)
    for entry in manifest.get("stages", ()):
        started[str(entry["stage"])].append(entry)
    for stage in sorted({str(r["stage"]) for r in records}):
        if not started[stage]:
            refusals.append(f"stage {stage} has records but no manifest entry")
        named = [entry.get("notes") or {} for entry in started[stage]]
        refusals += [
            f"stage {stage} ran under other notes: {other} where the notes are {dict(notes)}"
            for other in named
            if other != dict(notes)
        ]
    return refusals


def build_refusals(manifest: Mapping[str, Any], records: Sequence[Record]) -> list[str]:
    """Why `records` cannot be decided as one build's: a manifest stage they hold that
    names no build at its start or end, a stage whose build changed while it ran,
    or stages on more than one build (`x1host.build`, compared by image digest)."""
    stages = {str(r["stage"]) for r in records}
    entries = [e for e in manifest.get("stages", ()) if str(e["stage"]) in stages]
    refusals = []
    digests = set()
    for entry in entries:
        start, end = entry.get("build"), entry.get("build_end")
        if not start or not end:
            refusals.append(f"stage {entry['stage']} names no build at its start or end")
            continue
        if start["image_digest"] != end["image_digest"]:
            refusals.append(
                f"stage {entry['stage']} began on {start['revision']} and ended on {end['revision']}"
            )
        digests |= {start["image_digest"], end["image_digest"]}
    if len(digests) > 1:
        refusals.append(f"the stages ran on more than one build: image digests {sorted(digests)}")
    return refusals
