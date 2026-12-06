"""Run the X1 gate's cases on one host against deployed dev, one run at a time.

    uv run --package harness python evals/x1_host/run.py --host gemini --stage pilot \\
        --arm seven --out evals/x1_host/.results/pilot-hydrogen \\
        --notes NOTES_DIR
    uv run --package harness python evals/x1_host/run.py --host gemini --stage 0 \\
        --arm seven --reps 1,2 --out DIR \\
        --notes NOTES_DIR
    uv run --package harness python evals/x1_host/run.py --host gemini --stage 1 \\
        --arm seven --arm plan --base-url X1_URL --out DIR \\
        --notes NOTES_DIR
    uv run --package harness python evals/x1_host/run.py --host gemini --stage 2 \\
        --arm seven --arm plan --base-url X1_URL --out DIR \\
        --notes NOTES_DIR

A stage starts only under frozen notes (`x1host.notes`) and writes `manifest.json`,
with the notes' sha256, the host's thinking level and the harness build at the
stage's start and end (`x1host.build`), one trace per attempt under `traces/` and one record
per attempt to `records.jsonl` in `--out`, which `decide.py` reads. A void attempt
(`x1host.voids`) runs again, twice at most. Each main reply is scored by the
judge (`x1host.judge`), with the rule's verdict kept beside it; one Jev call before
the stage's first host call checks the judge can answer, and a Jev failure later
records a null verdict, which `score.py` fills. Disagreements between the two
scorers go to `disagreements.jsonl` and `disagreements.md`. Stage 2 runs reps 2 and 3, in both
arms, of each task whose arms disagreed on rep 1 in the same directory. A second
invocation on a directory skips the runs it holds, in every set, and refuses before
any host call when a held record names another scorer than this code's under this
key figures file (`x1host.records.resumable`). A stage that ends with a record holding no verdict
exits 1. `--max-cost` stops the
stage once its runs have cost that many dollars, and `--max-wall` once it has run that many
seconds, each between runs and with the build at the stage's end recorded. A stage killed
from outside records no end build, and `decide.py` refuses it, so a run cut into chunks
sets `--max-wall` below the chunk's limit.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from x1host import cases, cost, judge, key_figures, notes, scoring, voids
from x1host import records as stored
from x1host.adapters import claude, gemini
from x1host.build import deployed_build
from x1host.session import fetch_surface
from x1host.target import DEV_BASE_URL, arm_endpoint
from x1host.trace import CaseTrace

HOSTS = {"gemini": gemini, "claude-deferred": claude}
ATTEMPTS = 3
_clock = time.monotonic


def _model_ids(host: str, usage: dict[str, Any]) -> list[str]:
    if host == "gemini":
        return sorted({m for m in usage.get("model_versions") or [] if m})
    return [m] if (m := usage.get("model_resolved")) else []


def _schedule(
    args: argparse.Namespace, run_cases: Sequence[cases.Case], records: Sequence[dict[str, Any]]
) -> list[tuple[cases.Case, str, int]]:
    """Each (case, arm, rep) the stage runs, in a seeded order, less those done."""
    done = {
        (r["task"], r["arm"], r["rep"])
        for r in records
        if r["void"] is None or r["attempt"] >= ATTEMPTS
    }
    if args.stage == "2":
        try:
            rep_one = stored.checked([r for r in records if r["rep"] == 1 and r["void"] is None])
        except stored.RecordsRefusedError as error:
            raise SystemExit(f"stage 2 cannot pick its tasks: {error}") from None
        first = {(r["task"], r["arm"]): r["passed"] for r in rep_one if r["set"] != "no_harm"}
        disagree = {
            task
            for (task, arm), passed in first.items()
            if arm == "plan" and (task, "seven") in first and first[(task, "seven")] != passed
        }
        # A main task that is also a no-harm case is rerun when either scoring disagrees.
        harm_first = {(r["task"], r["arm"]): r["passed"] for r in rep_one if r["set"] == "no_harm"}
        disagree |= {
            task
            for (task, arm), passed in harm_first.items()
            if arm == "plan"
            and (task, "seven") in harm_first
            and harm_first[(task, "seven")] != passed
        }
        wanted = [
            (case, arm, rep)
            for case in run_cases
            if case.id in disagree
            for arm in args.arm
            for rep in (2, 3)
        ]
    else:
        reps = [int(r) for r in args.reps.split(",")]
        wanted = [(case, arm, rep) for case in run_cases for rep in reps for arm in args.arm]
    random.Random(args.seed).shuffle(wanted)
    return [w for w in wanted if (w[0].id, w[1], w[2]) not in done]


def _attempts_made(records: Sequence[dict[str, Any]], case: cases.Case, arm: str, rep: int) -> int:
    return max(
        (r["attempt"] for r in records if (r["task"], r["arm"], r["rep"]) == (case.id, arm, rep)),
        default=0,
    )


def _score(
    case: cases.Case,
    trace: CaseTrace,
    figures: dict[str, key_figures.Key],
    harm: dict[str, dict[str, Any]],
) -> list[tuple[str, bool, dict[str, Any]]]:
    """(set, passed, detail) for each way the rule scores the run; `judge.overlay`
    then scores a main reply."""
    scored = []
    if case.set == "main":
        score = scoring.key_pass(figures[case.id], trace.answer)
        scored.append(
            ("main", score.passed, {"matched": list(score.matched), "named": list(score.named)})
        )
    if case.no_harm:
        scored.append(("no_harm", scoring.case_pass(harm[case.id], trace.answer), {}))
    if case.set == "pilot":
        scored.append(("pilot", False, {}))
    return scored


async def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", choices=sorted(HOSTS), required=True)
    parser.add_argument("--stage", choices=("pilot", "0", "1", "2"), required=True)
    parser.add_argument("--arm", action="append", choices=("seven", "plan"), required=True)
    parser.add_argument("--base-url", default=DEV_BASE_URL)
    parser.add_argument("--reps", default="1", help="comma-separated reps (stages pilot, 0 and 1)")
    parser.add_argument(
        "--key-figures",
        type=Path,
        default=cases.KEY_FIGURES,
        help="the key stages 0 to 2 score against (default: the committed cases/key_figures.json)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--notes", type=Path, required=True, help="directory holding the frozen notes"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-cost", type=float, help="stop once the runs have cost this many USD")
    parser.add_argument(
        "--max-wall", type=float, help="stop once the stage has run this many seconds"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    host = HOSTS[args.host]
    sets = cases.load_sets()
    harm = {c["id"]: c for c in cases.load_no_harm()}
    key_sha256: str | None = None
    if args.stage == "pilot":
        run_cases = cases.pilot_list(sets)
        figures: dict[str, key_figures.Key] = {}
    else:
        key_sha256 = key_figures.file_sha256(args.key_figures)
        run_cases = cases.run_list(sets, list(harm.values()))
        figures = {
            t: key_figures.key_from_json(f)
            for t, f in json.loads(args.key_figures.read_text())["tasks"].items()
        }
        if missing := [c.id for c in run_cases if c.set == "main" and c.id not in figures]:
            raise SystemExit(f"--key-figures lacks {len(missing)} tasks: {missing[:5]}")
        if unitless := judge.unitless(figures):
            raise SystemExit(f"--key-figures holds figures with no unit: {unitless[:5]}")
    frozen_notes = notes.digests(args.notes, notes.names_for(args.stage))
    endpoints = {arm: arm_endpoint(args.base_url, arm) for arm in args.arm}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "traces").mkdir(exist_ok=True)
    records = stored.read(args.out)
    try:
        stored.resumable(
            records, main=judge.identity(key_sha256), other=judge.rule_identity(key_sha256)
        )
    except stored.RecordsRefusedError as error:
        raise SystemExit(f"{args.out}: {error}") from None
    schedule = _schedule(args, run_cases, records)
    print(f"{args.host} stage {args.stage}: {len(schedule)} runs to make -> {args.out}")
    if args.dry_run:
        for case, arm, rep in schedule:
            print(f"  {case.id} {arm} r{rep}")
        return 0

    jev_client = httpx2.AsyncClient()
    jev = None
    if any(case.set == "main" for case, _, _ in schedule):
        try:
            jev = judge.connect(jev_client)
            await jev.preflight()
        except (judge.JudgeUnavailableError, judge.JudgeAnswerError) as error:
            await jev_client.aclose()
            raise SystemExit(f"the judge cannot score this stage: {error}") from None

    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"stages": []}
    surfaces = {}
    for arm, endpoint in endpoints.items():
        surface = await fetch_surface(endpoint)
        surfaces[arm] = {
            "endpoint": endpoint,
            **surface.summary(),
            "tools": surface.tools,
            "instructions": surface.instructions,
        }
    stage_entry = {
        "stage": args.stage,
        "host": args.host,
        "model": host.DEFAULT_MODEL,
        "thinking_level": getattr(host, "THINKING_LEVEL", None),
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_url": args.base_url,
        "seed": args.seed,
        "notes": frozen_notes,
        "scorer": judge.identity(key_sha256),
        "key_figures_sha256": key_sha256,
        "arms": surfaces,
        "build": asdict(deployed_build(args.base_url)),
        "build_end": None,
    }
    manifest["stages"].append(stage_entry)
    manifest_path.write_text(json.dumps(manifest, indent=1))

    started = _clock()
    try:
        spent = sum(r.get("cost_usd") or 0.0 for r in records)
        with (args.out / "records.jsonl").open("a") as sink:
            for case, arm, rep in schedule:
                attempt = _attempts_made(records, case, arm, rep)
                while attempt < ATTEMPTS:
                    if args.max_cost is not None and spent >= args.max_cost:
                        print(f"stopped: ${spent:.2f} spent, --max-cost {args.max_cost}")
                        return 3
                    if args.max_wall is not None and _clock() - started >= args.max_wall:
                        print(f"stopped: {_clock() - started:.0f}s run, --max-wall {args.max_wall}")
                        return 3
                    attempt += 1
                    trace = await host.run_case(
                        case_id=case.id, question=case.question, endpoint=endpoints[arm], arm=arm
                    )
                    name = f"{case.id}.{arm}.r{rep}.a{attempt}.json"
                    (args.out / "traces" / name).write_text(json.dumps(trace.to_json(), indent=1))
                    void = voids.void_reason(trace)
                    run_cost = cost.run_cost(
                        args.host if args.host == "gemini" else "claude", trace.usage, trace.model
                    )
                    spent += run_cost or 0.0
                    usage = {
                        k: v
                        for k, v in trace.usage.items()
                        if k not in {"init_tools", "model_versions", "thinking_levels"}
                    }
                    base = {
                        "task": case.id,
                        "arm": arm,
                        "rep": rep,
                        "attempt": attempt,
                        "void": void,
                        "derived_steps": case.derived_steps,
                        "model_ids": _model_ids(args.host, trace.usage),
                        "thinking_level": trace.usage.get("thinking_level"),
                        "thinking_levels": trace.usage.get("thinking_levels") or [],
                        "day": datetime.now(UTC).date().isoformat(),
                        "endpoint_base": args.base_url,
                        "stage": args.stage,
                        "stop_reason": trace.stop_reason,
                        "calls": [
                            c.tool + ("" if c.ok else f"!{c.refusal_code}") for c in trace.calls
                        ],
                        "plan_calls": sum(c.tool == "plan" for c in trace.calls),
                        "wall_s": round(trace.wall_s, 1),
                        "usage": usage,
                        "grounding": scoring.figure_grounding(trace),
                        "trace": name,
                    }
                    for index, (set_name, passed, detail) in enumerate(
                        _score(case, trace, figures, harm)
                    ):
                        record = {
                            **base,
                            "set": set_name,
                            "passed": passed,
                            **detail,
                            "cost_usd": run_cost if index == 0 else 0.0,
                            "scorer": judge.rule_identity(key_sha256),
                        }
                        if set_name == "main" and jev is not None:
                            record = await judge.overlay(
                                record,
                                figures[case.id],
                                case.question,
                                trace.answer,
                                jev=jev,
                                key_figures_sha256=key_sha256,
                            )
                        sink.write(json.dumps(record) + "\n")
                        sink.flush()
                        records.append(record)
                    print(
                        f"  {case.id} {arm} r{rep} a{attempt}: {trace.stop_reason}, {len(trace.calls)} calls, "
                        f"{trace.wall_s:.0f}s, ${run_cost or 0:.3f}{', void ' + void if void else ''}"
                    )
                    if void is None:
                        break
        print(f"done: ${spent:.2f} spent in {args.out}")
        if unscored := stored.refusals(records):
            print("; ".join(unscored))
            return 1
        return 0
    finally:
        await jev_client.aclose()
        # A deploy while the stage ran shows as a build at its end other than its start.
        stage_entry["build_end"] = asdict(deployed_build(args.base_url))
        manifest_path.write_text(json.dumps(manifest, indent=1))
        if jev is not None:
            stored.write_disagreements(records, args.out)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
