"""The rule that decides whether an arm replaces the baseline planner, frozen.

`RULE` states it in words; the README carries the same text, and a test holds the
two equal and pins the text's hash, so the rule changes only by an edit a reviewer
sees in both places. `decide` applies it to an eval run's records: the arm, the
baseline and the same-day `baseline-replica` (the A/A arm), whose gaps from the
baseline set the noise allowances on p90 wall time and on long reasoning.

    uv run --package harness python evals/planner_entry/decide.py --run RUN --arm ARM

`RUN` is the directory one `run.py ARM` invocation wrote, which holds all three arms.

Exit status: 0 when the arm is adopted, 1 when it is not, 2 when the records cannot
be decided, whatever the cause, an unreadable file or a schema error included: a directory that is not one experiment's three arms, a cell that is
unscored or has only error records and is not named by `--leave-out-task`, or any
other refusal in `RULE`. A task passes
when its result matches the reference on more than half of its repetitions; tasks
with no reference are left out. Only repetitions 1 to `ENTRY_REPS` are read, and the
three arms have to hold the same ones. `cells.scored_cells` says which cells count.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import traceback
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evals.planner_entry.arms import BASELINE, REPLICA
from evals.planner_entry.attribution import STAGE_ATTEMPTS
from evals.planner_entry.cells import ERRORED, MISSED, UNSCORED, scored_cells, unscored_record
from evals.planner_entry.recordings import load_every_task
from evals.planner_entry.score_result import EXECUTE_RUNS_MAX, REPRODUCED_STOPS
from evals.planner_entry.summarise import percentile, read_records

NET_LOST_MAX = 2
MIN_SCORED_TASKS = 30
SIGN_TEST_P = 0.1
KIND_NET_LOSS = 2
PLAN_CALLS_MAX = 1.4
LONG_REASONING_TOKENS = 2_000
LONG_REASONING_POINTS = 0.02
MAX_LEFT_OUT_SHARE = 0.1
ENTRY_REPS = 3

RULE = f"""\
An arm is adopted over the baseline when every item holds. The baseline-replica arm,
run the same day, gives the A/A gap: the replica's figure minus the baseline's, taken
as an absolute value. The arm named is neither the baseline nor the replica. Only
repetitions 1 to {ENTRY_REPS} are read.

1. Net lost cases: the arm loses no more than {NET_LOST_MAX} tasks net against the baseline.
2. Sign test: over the tasks the two arms disagree on, a one-sided exact sign test
   does not favour the baseline at p < {SIGN_TEST_P}.
3. Kinds: no task kind loses {KIND_NET_LOSS} or more tasks net.
4. Plan calls: the arm's mean plan calls per entry is {PLAN_CALLS_MAX} or lower.
5. p90 wall time: the arm's is no higher than the baseline's plus the A/A gap. An
   entry's wall time is its draft, from start to the plan's recording, plus its
   translation, so a stall after the plan is recorded costs no arm.
6. Long reasoning: the share of entries thinking {LONG_REASONING_TOKENS:,} tokens or more is no
   higher than the baseline's plus {LONG_REASONING_POINTS * 100:.0f} points plus the A/A gap. An entry
   with a model call whose answer never arrived counts as long, in every arm.

A task passes on more than half of its repetitions; a task with a first-proposal
refusal passes when its run ends in that refusal and an ask of the user.

An entry has three stages, each with its own fault rule. A fault is a call that
raised, a degraded fetch, an answer saying a later try may differ (transient or
internal), a dataset frame lost, or an answer frame not held.

- Draft: the model, the planner's tool calls and admission. A fault here voids the
  attempt, which is run again from the model. A draft with no fault belongs to its arm
  however it ended: no plan, a timeout, a refusal, a plan.
- Translation: a function of the recorded plan. A fault runs the same plan through
  translation again, with no model call, up to {STAGE_ATTEMPTS} times.
- Run: a function of the compiled workflow. A verdict is a match, a mismatch, or a
  stop the executor calls data, seen with no fault. Anything else runs the same plan
  again. {REPRODUCED_STOPS} runs that stop the same way with no fault seen, or {STAGE_ATTEMPTS} that stop with no
  fault seen, are lost by the arm, whatever faults came between; a fault buys a run, up
  to {EXECUTE_RUNS_MAX} in all, and a plan that reaches neither is unscored. Two arms that compile one
  workflow share one verdict, kept against the digest of the task's references. A
  plan whose translation stopped with no fault seen is lost by its arm.
- A provider transient from the model (429, a 5xx, a connection or read error) is a
  fault of the draft and voids the attempt. Any other exception of the draft (a 4xx, a
  first-chunk timeout, an empty response) and a plan that fails to validate are lost by
  the arm, as a timeout is. An exception in scoring that is neither aborts the run and
  charges no arm.

A refusal is dev's, not the arm's, when the executor calls its cause transient or the
harness's, or its code is internal, in the draft and in the run alike. Every workflow
runs, one named in a reference file included, so a drift of the data moves every arm.

A cell still faulted after its attempts is unscored and counts for no arm. The records
are not decided while one is left, or while a cell has only error records, unless
`--leave-out-task` names its task, which drops the task from all three arms, is
printed in the decision, and is refused above {MAX_LEFT_OUT_SHARE:.0%} of the tasks scored in
all three arms. The records are also not decided when fewer than {MIN_SCORED_TASKS} tasks have a
scored result in all three arms, while a cell missed its recording, while a lost or
won task has no kind, while a record lacks its plan calls, its draft time or its
treatment, or when the arms differ in treatment (surface, recording set, references,
day, model, revision, thinking level, run timeout). They are one run: the
records of an arm hold one experiment, each cell one scored record, every task
repetitions 1 to {ENTRY_REPS} in each arm, and each task the same inputs in every arm. They are
refused when the treatment states stale recordings, and when the arm voids a larger share
of its attempts than the baseline by more than the replica's gap from the baseline.
"""

# The text `RULE` hashes to; a test fails when either moves without the other.
RULE_SHA256 = "88305747b0d63e819623eec8eab8ea5e67f97792823e5e74d8c7007b92d1b738"


def plan_calls(record: Mapping[str, Any]) -> int:
    """The plan calls an entry made, as its record states them."""
    return int(record["plan_calls"])


def wall_s(record: Mapping[str, Any]) -> float:
    """An entry's wall time as the rule reads it: its draft and its translation."""
    return float(record["draft_s"]) + float(record.get("translation_s") or 0)


def long_reasoning(record: Mapping[str, Any]) -> bool:
    """Whether an entry thought `LONG_REASONING_TOKENS` or more, or has a model call
    whose answer never arrived, whose thinking is unknown."""
    calls = record.get("calls") or ()
    if any(call.get("thinking_tokens") is None for call in calls):
        return True
    return sum(int(call["thinking_tokens"]) for call in calls) >= LONG_REASONING_TOKENS


def one_sided_sign_test(lost: int, won: int) -> float:
    """The chance of `lost` or more of `lost + won` disagreements going the baseline's
    way when neither arm is better."""
    n = lost + won
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(lost, n + 1)) / 2**n


@dataclass(frozen=True)
class Item:
    """One item of the rule: its number, whether it holds, and the figures."""

    number: int
    holds: bool
    figures: str


@dataclass(frozen=True)
class Decision:
    """The rule applied: each item, and whether the arm is adopted."""

    items: tuple[Item, ...]
    scored: Mapping[str, int] = field(default_factory=dict)
    shared: int = 0
    left_out: tuple[str, ...] = ()
    voids: Mapping[str, int] = field(default_factory=dict)

    @property
    def adopted(self) -> bool:
        return all(item.holds for item in self.items)


class UndecidableError(RuntimeError):
    """Records the rule cannot be applied to, with the reason."""


def _passes(records: Sequence[Mapping[str, Any]]) -> dict[str, bool]:
    """Each task's pass over its records that have a reference: more than half match."""
    by_task: dict[str, list[bool]] = {}
    for record in records:
        verdict = (record.get("result_match") or {}).get("verdict")
        if verdict is None or verdict == "no_reference":
            continue
        by_task.setdefault(record["task"], []).append(verdict == "match")
    return {task: sum(found) * 2 > len(found) for task, found in by_task.items()}


@dataclass(frozen=True)
class _Arm:
    passes: dict[str, bool]
    plan_calls: float
    p90_wall: float
    long_share: float


def _arm(records: Sequence[Mapping[str, Any]], tasks: set[str]) -> _Arm:
    entries = [r for r in records if r["task"] in tasks]
    if not entries:
        raise UndecidableError("an arm has no entry on the shared tasks")
    return _Arm(
        passes=_passes([r for r in records if r["task"] in tasks]),
        plan_calls=statistics.fmean(plan_calls(r) for r in entries),
        p90_wall=percentile([wall_s(r) for r in entries], 0.9),
        long_share=sum(long_reasoning(r) for r in entries) / len(entries),
    )


def _refuse_a_joined_run(records: Sequence[Mapping[str, Any]]) -> None:
    """Refuse records that are not one run: an arm with more than one experiment, a
    cell with more than one scored record, or a task whose inputs differ between
    cells. A second invocation's records, joined to the first's, show as these."""
    experiments: dict[str, set[Any]] = {}
    scored: Counter[tuple[str, str, int]] = Counter()
    inputs: dict[str, set[Any]] = {}
    for record in records:
        experiments.setdefault(record["arm"], set()).add(record.get("experiment"))
        inputs.setdefault(record["task"], set()).add(record.get("inputs"))
        if record["status"] != "error" and not unscored_record(record):
            scored[(record["arm"], record["task"], record["rep"])] += 1
    if more := sorted(arm for arm, seen in experiments.items() if len(seen) > 1):
        raise UndecidableError(
            f"{', '.join(more)} hold records of more than one experiment: the arms are one "
            "run.py invocation's, so run them again into one directory"
        )
    if twice := sorted(cell for cell, count in scored.items() if count > 1):
        raise UndecidableError(
            f"{len(twice)} cells hold more than one scored record, such as {twice[0]}: the "
            "arms are one run.py invocation's"
        )
    if differ := sorted(task for task, seen in inputs.items() if len(seen) > 1):
        raise UndecidableError(
            f"{len(differ)} tasks show different inputs in different cells, such as "
            f"{differ[0]}: the arms ran on other recordings"
        )


def _voids(records: Sequence[Mapping[str, Any]], arms: Sequence[str]) -> dict[str, tuple[int, int]]:
    """Each arm's voided attempts (error records) and its records, over repetitions 1
    to `ENTRY_REPS`, and refuse an arm that voids more than the baseline by more than
    the replica does: a dev that fails an arm's drafts more often than the baseline's
    has not tried the arm alike."""
    counts = {
        name: (
            sum(r["status"] == "error" for r in found),
            len(found),
        )
        for name in arms
        for found in [[r for r in records if r["arm"] == name and r["rep"] <= ENTRY_REPS]]
    }
    return counts


def _refuse_unequal_voids(counts: Mapping[str, tuple[int, int]], arms: Sequence[str]) -> None:
    """Refuse an arm that voids a larger share of its attempts than the baseline by more
    than the replica's gap from the baseline: a dev that fails an arm's drafts more often
    has not tried the arms alike."""
    arm, baseline, replica = arms

    def rate(name: str) -> float:
        voided, total = counts[name]
        return voided / total if total else 0.0

    gap = abs(rate(replica) - rate(baseline))
    if rate(arm) - rate(baseline) > gap:
        raise UndecidableError(
            f"{arm} voided {rate(arm):.1%} of its attempts ({counts[arm][0]} of {counts[arm][1]}), "
            f"{baseline} {rate(baseline):.1%}, more than the replica's gap of {gap:.1%}: dev "
            "did not treat the arms alike"
        )


def decide(
    records: Iterable[Mapping[str, Any]],
    *,
    arm: str,
    kinds: Mapping[str, str],
    leave_out: Collection[str] = (),
) -> Decision:
    """`RULE` applied to `arm` against `BASELINE`, with `REPLICA` for the A/A gaps.
    `kinds` gives each task's kind. `leave_out` names tasks to drop from all three
    arms, each holding a cell that is unscored or has only error records. Raises
    `UndecidableError` with no replica records, or while such a cell is left that
    `leave_out` does not name."""
    if arm in (BASELINE, REPLICA):
        raise UndecidableError(
            f"{arm} is a control arm; name the arm to decide against {BASELINE} and {REPLICA}"
        )
    arms = (arm, BASELINE, REPLICA)
    left = set(leave_out)
    records = [r for r in records if r["arm"] in arms]
    _refuse_a_joined_run(records)
    voids = _voids(records, arms)
    cells = scored_cells(records, arms, reps=ENTRY_REPS)
    by_arm = {
        name: [record for key, record in sorted(cells.chosen.items()) if key[0] == name]
        for name in arms
    }
    if missing := [name for name, found in by_arm.items() if not found]:
        raise UndecidableError(f"no records of {', '.join(missing)}")
    for name, found in by_arm.items():
        for needed in ("plan_calls", "draft_s"):
            if lacking := [r for r in found if needed not in r]:
                raise UndecidableError(
                    f"{len(lacking)} records of {name} state no {needed}; run them again"
                )
    treatments = {
        name: {json.dumps(r.get("treatment"), sort_keys=True) for r in found}
        for name, found in by_arm.items()
    }
    if any("null" in seen for seen in treatments.values()):
        raise UndecidableError("a record states no treatment; run it again")
    if len(set().union(*treatments.values())) > 1:
        raise UndecidableError(
            "the arms ran under different treatments: "
            + "; ".join(f"{name} {sorted(seen)}" for name, seen in treatments.items())
        )
    held = {name: {(r["task"], r["rep"]) for r in found} for name, found in by_arm.items()}
    if any(
        (r.get("treatment") or {}).get("stale_recordings")
        for found in by_arm.values()
        for r in found
    ):
        raise UndecidableError(
            "the treatment states stale_recordings: the arms ran on recordings older than "
            "their day, which no decision rests on"
        )
    if len({frozenset(cells_of) for cells_of in held.values()}) > 1:
        raise UndecidableError(
            f"the arms do not hold the same tasks and repetitions 1 to {ENTRY_REPS}: "
            + ", ".join(f"{name} {len(cells_of)}" for name, cells_of in held.items())
        )
    if short := sorted(
        {
            f"{task} ({name})"
            for name, cells_of in held.items()
            for task in {t for t, _ in cells_of}
            if {rep for t, rep in cells_of if t == task} != set(range(1, ENTRY_REPS + 1))
        }
    ):
        raise UndecidableError(
            f"{len(short)} tasks lack repetitions 1 to {ENTRY_REPS}, such as {short[0]}"
        )
    if missed := cells.with_reason(MISSED):
        raise UndecidableError(
            f"{len(missed)} cells missed their recording, such as {missed[0]}: a run that "
            "reads a recording cannot be decided past a call it lacks"
        )
    faulted = {
        key[1]: why for key, why in sorted(cells.left_out.items()) if why in (ERRORED, UNSCORED)
    }
    if unknown := sorted(left - set(faulted)):
        raise UndecidableError(
            f"--leave-out-task names {', '.join(unknown)}, which hold no unscored cell or cell "
            "with only error records"
        )
    if remaining := sorted(set(faulted) - left):
        by_reason = Counter(
            why
            for key, why in cells.left_out.items()
            if key[1] in remaining and why in faulted.values()
        )
        raise UndecidableError(
            f"{len(remaining)} tasks hold cells that are unscored or have only error records "
            f"({', '.join(f'{count} {why}' for why, count in sorted(by_reason.items()))}), such as "
            f"{remaining[0]}: resume the run so they are tried again, or name each task in "
            "--leave-out-task to drop it from all three arms"
        )
    by_arm = {name: [r for r in found if r["task"] not in left] for name, found in by_arm.items()}
    tasks = set.intersection(*({r["task"] for r in found} for found in by_arm.values()))
    ours, base, replica = (_arm(by_arm[name], tasks) for name in arms)
    scored = {
        name: len(arm_.passes) for name, arm_ in zip(arms, (ours, base, replica), strict=True)
    }
    shared_scored = set(ours.passes) & set(base.passes) & set(replica.passes)
    if len(left) > MAX_LEFT_OUT_SHARE * len(shared_scored):
        raise UndecidableError(
            f"--leave-out-task names {len(left)} tasks, more than {MAX_LEFT_OUT_SHARE:.0%} of "
            f"the {len(shared_scored)} scored in all three arms"
        )
    _refuse_unequal_voids(voids, arms)
    if len(shared_scored) < MIN_SCORED_TASKS:
        raise UndecidableError(
            f"{len(shared_scored)} tasks have a scored result in all three arms, fewer than "
            f"{MIN_SCORED_TASKS}; scored per arm: "
            + ", ".join(f"{name} {count}" for name, count in scored.items())
        )

    shared = sorted(set(ours.passes) & set(base.passes))
    lost = [t for t in shared if base.passes[t] and not ours.passes[t]]
    won = [t for t in shared if ours.passes[t] and not base.passes[t]]
    p = one_sided_sign_test(len(lost), len(won))
    if unkinded := sorted(t for t in (*lost, *won) if t not in kinds):
        raise UndecidableError(
            f"{len(unkinded)} lost or won tasks have no kind, such as {unkinded[0]}"
        )
    net_by_kind = Counter(kinds[t] for t in lost)
    net_by_kind.subtract(Counter(kinds[t] for t in won))
    losing = {kind: net for kind, net in net_by_kind.items() if net >= KIND_NET_LOSS}
    wall_gap = abs(replica.p90_wall - base.p90_wall)
    long_gap = abs(replica.long_share - base.long_share)
    return Decision(
        items=(
            Item(
                1,
                len(lost) - len(won) <= NET_LOST_MAX,
                f"{len(lost)} lost, {len(won)} won, net {len(lost) - len(won)}",
            ),
            Item(2, p >= SIGN_TEST_P, f"{len(lost)} against {len(won)}, one-sided p {p:.3f}"),
            Item(
                3,
                not losing,
                ", ".join(f"{kind} net -{net}" for kind, net in sorted(losing.items()))
                or f"no kind loses {KIND_NET_LOSS} net",
            ),
            Item(
                4,
                ours.plan_calls <= PLAN_CALLS_MAX,
                f"{ours.plan_calls:.2f} against {base.plan_calls:.2f}",
            ),
            Item(
                5,
                ours.p90_wall <= base.p90_wall + wall_gap,
                f"{ours.p90_wall:.1f} s against {base.p90_wall:.1f} s plus A/A {wall_gap:.1f} s",
            ),
            Item(
                6,
                ours.long_share <= base.long_share + LONG_REASONING_POINTS + long_gap,
                f"{ours.long_share:.1%} against {base.long_share:.1%} plus 2 points "
                f"plus A/A {long_gap:.1%}",
            ),
        ),
        scored=scored,
        shared=len(shared_scored),
        left_out=tuple(sorted(left)),
        voids={name: voided for name, (voided, _) in voids.items()},
    )


def render(decision: Decision, arm: str) -> str:
    lines = [f"Decision rule, {arm} against {BASELINE}", ""]
    lines += [
        f"{item.number}. {'holds' if item.holds else 'fails'}: {item.figures}"
        for item in decision.items
    ]
    lines += [
        "",
        "Voided attempts: "
        + ", ".join(f"{name} {count}" for name, count in decision.voids.items())
        + ".",
        "Scored tasks: "
        + ", ".join(f"{name} {count}" for name, count in decision.scored.items())
        + f"; in all three {decision.shared}.",
        "Tasks left out of all three arms: "
        + (", ".join(decision.left_out) if decision.left_out else "none")
        + ".",
        "",
        f"{arm} is {'adopted' if decision.adopted else 'not adopted'}.",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run", type=Path, required=True, help="the directory one run.py invocation wrote"
    )
    parser.add_argument("--arm", required=True)
    parser.add_argument(
        "--leave-out-task",
        action="append",
        default=[],
        metavar="TASK",
        help="drop a task holding an unscored cell from all three arms; repeat for more",
    )
    options = parser.parse_args(argv)
    try:
        kinds = {task.id: task.kind for task in load_every_task()}
        decision = decide(
            read_records([options.run / "records.jsonl"]),
            arm=options.arm,
            kinds=kinds,
            leave_out=options.leave_out_task,
        )
    except UndecidableError as exc:
        print(f"Not decided: {exc}", file=sys.stderr)
        return 2
    except Exception:
        # Records that cannot be read or fit no schema are undecidable, not a decision.
        print(f"Not decided:\n{traceback.format_exc()}", file=sys.stderr)
        return 2
    print(render(decision, options.arm))
    return 0 if decision.adopted else 1


if __name__ == "__main__":
    sys.exit(main())
