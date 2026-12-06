"""Write each open main task's convention alternatives and their results on dev.

    uv run --package harness python evals/x1_host/conventions.py \\
        --recordings evals/planner_entry/.results/recordings/<day>

For each main task `cases/sets.json` marks open, over the dated set `refresh.py`
wrote: the reference payload runs again through `reference.reference_of`, and its
workflow revision and result must equal the set's stored reference
(`<set>/reference_results/`). Each label `x1host.conventions.expected_labels` names
is derived from that run's reads (`x1host.conventions.derive`); a flow switch is
compiled as `house_policy.resolve_pin` compiles a stated option, its `AlignedPin`
handed to the entry and the option licensed by a `house_policy.Pick`. Where no
block states the newest period a year flip ends at, one run of the task's dataset
reads asking for one year past A (`x1host.conventions.probe_payload`) gives it;
where the plan grammar refuses that probe, the flip tries A + 1 and the
alternative's own run must reach it. Each
alternative is checked against the reference payload, run through `reference_of`,
and checked against the reference run (`x1host.conventions.run_faults`).

Writes `<out>/conventions/<task>.json` (`{label: payload}`) and
`<out>/convention_results/<task>.json` (a `score_result.ReferenceFile`) for the
labels that pass, and merges each task's faults and the flow readings left out
into `<out>/conventions/faults.json` for the human read. `<out>` is the set unless
`--out` names another. `--labels` runs only the labels named. Exits 1 on any fault.

Needs dev's dfo-apis behind `just apis-proxy` at `DFO_APIS_URL`. No model runs.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "planner_entry"))
sys.path.insert(0, str(HERE))

import reference  # noqa: E402  # ty: ignore[import-not-found]  # on sys.path above
from entry import (  # noqa: E402  # ty: ignore[import-not-found]
    Task,
    load_recording,
    load_tasks,
    quiet_logs,
)
from harness.plan.model.plan import load_plan  # noqa: E402
from house_policy import (  # noqa: E402  # ty: ignore[import-not-found]
    Pick,
    Texts,
    plan_sources,
    read_texts,
    resolve_pin,
    words_of,
)
from live_surface import (  # noqa: E402  # ty: ignore[import-not-found]
    LiveSurface,
    apis_url,
    open_live_surface,
)
from score_result import (  # noqa: E402  # ty: ignore[import-not-found]
    REFERENCE_SET_DIR,
    Reference,
    ReferenceFile,
    Tolerance,
    match_result,
    now_text,
)
from validate import Payload  # noqa: E402  # ty: ignore[import-not-found]
from x1host import cases  # noqa: E402
from x1host import conventions as rule  # noqa: E402

CONVENTIONS_DIR = "conventions"
RESULTS_DIR = "convention_results"
FAULTS_FILE = "faults.json"
# The words a pick licensing a switched option carries.
PICK_WORDS = "convention alternative"


@dataclass
class Outcome:
    """One task's labels that passed, with their payloads and results, its faults,
    the flow readings left out, and notes for the human read."""

    payloads: dict[str, Any] = field(default_factory=dict)
    results: list[Reference] = field(default_factory=list)
    faults: list[str] = field(default_factory=list)
    left_out: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@contextlib.contextmanager
def captured_runs() -> Generator[list[tuple[Any, Any]]]:
    """Inside the block, each `validate.accepted_run` `reference_of` makes is kept,
    with the search watch it ran on, so the reads it made can be read."""
    runs: list[tuple[Any, Any]] = []
    original = reference.accepted_run

    async def keep(
        task: Any, recording: Any, payload: Any, translation: Any = None, **kw: Any
    ) -> Any:
        run = await original(task, recording, payload, translation, **kw)
        runs.append((run, translation))
        return run

    reference.accepted_run = keep
    try:
        yield runs
    finally:
        reference.accepted_run = original


def reads_of(run: Any, watch: Any) -> dict[str, rule.Read]:
    """Each dataset requirement's read on an accepted run, by requirement id."""
    plan = load_plan(run.state)
    assert plan is not None and plan.workflow is not None
    workflow = plan.workflow
    reads = {}
    for binding in workflow.evidence_bindings:
        source = workflow.source_of(binding.step_id)
        block = plan_sources(run.state, [binding.spec_id], watch.blocks)[binding.spec_id]
        if source is None or block is None:
            continue
        reads[binding.requirement_id] = rule.read_of(binding.requirement_id, source, block)
    return reads


async def _run(
    task: Task,
    label: str,
    body: Mapping[str, Any],
    *,
    live: LiveSurface,
    recording: Mapping[str, Any],
    texts: Texts,
    aligned: Sequence[Mapping[str, Any]],
) -> tuple[Reference, dict[str, rule.Read]]:
    payload = Payload(label, body, None, task.period_reduction)
    with captured_runs() as runs:
        ran = await reference.reference_of(
            task, payload, live=live, recording=recording, texts=texts, aligned=aligned
        )
    if ran.result is None or not runs:
        return ran, {}
    return ran, reads_of(*runs[-1])


def base_faults(task_id: str, ran: Reference, stored: ReferenceFile | None) -> list[str]:
    """Why the rerun reference does not stand for the stored one, if it does not."""
    held = next((r for r in stored.references if r.label == "reference"), None) if stored else None
    if held is None or held.result is None:
        return [f"{task_id}: the set holds no reference result"]
    if ran.result is None:
        return [f"{task_id}: the reference reran with no result: {ran.failure}"]
    if ran.workflow_revision != held.workflow_revision:
        return [f"{task_id}: the reference's workflow moved since the set was recorded"]
    assert stored is not None
    only = stored.model_copy(update={"references": (held,)})
    if not match_result(ran.result, only).passed:
        return [f"{task_id}: the reference's result moved since the set was recorded"]
    return []


async def probe_newest(
    task: Task,
    a: int,
    *,
    live: LiveSurface,
    recording: Mapping[str, Any],
    texts: Texts,
    aligned: Sequence[Mapping[str, Any]],
) -> tuple[int | None, str | None]:
    """N from one run of the task's dataset reads asking for the years to A + 1
    (`rule.probe_payload`), and why there is none when the run fails or answers no
    period."""
    probe = rule.probe_payload(task.reference_payload, end=a + 1)
    ran, _ = await _run(
        task, rule.PROBE_LABEL, probe, live=live, recording=recording, texts=texts, aligned=aligned
    )
    if ran.result is None:
        return None, ran.failure
    n = rule.probe_newest(probe, ran.result.model_dump(mode="json"))
    return n, None if n is not None else "the run answered no period"


async def compile_switches(
    switches: Sequence[rule.Switch], reads: Mapping[str, rule.Read], live: LiveSurface
) -> tuple[dict[str, rule.Compiled], list[str]]:
    """Each switch compiled over its read's block as a stated option, by spec id."""
    blocks = {read.spec_id: read.block for read in reads.values()}
    compiled: dict[str, rule.Compiled] = {}
    faults: list[str] = []
    for switch in switches:
        stated = Texts(words=(), stated=frozenset({(switch.axis, switch.option)}))
        pin = await resolve_pin(live, blocks[switch.spec_id], stated)
        if pin.how != "stated" or pin.spec_id is None or pin.block is None:
            faults.append(f"flow: {switch.requirement} {switch.option}: {pin.failure or pin.how}")
            continue
        compiled[switch.spec_id] = rule.Compiled(pin.spec_id, pin.block, pin.aligned)
    return compiled, faults


async def generate(
    task: Task,
    axes: Sequence[str],
    *,
    live: LiveSurface,
    recordings: Path,
    labels: Sequence[str] | None = None,
) -> Outcome:
    """`task`'s convention alternatives over the dated set `recordings` (module docstring)."""
    out = Outcome()
    task = reference.set_payloads(task, recordings)
    recording = load_recording(task.recording_id, recordings)
    texts = await read_texts(words_of(task), base_url=apis_url())
    aligned = reference.set_aligned(task, recordings)
    stored = ReferenceFile.load(task.id, recordings / REFERENCE_SET_DIR)
    base, reads = await _run(
        task,
        "reference",
        task.reference_payload,
        live=live,
        recording=recording,
        texts=texts,
        aligned=aligned,
    )
    out.faults = base_faults(task.id, base, stored)
    if out.faults:
        return out
    assert base.result is not None
    base_json = base.result.model_dump(mode="json")
    shape = rule.figure_shape(task.reference_payload, base_json)
    wanted = [
        label for label in rule.expected_labels(task.id, axes) if labels is None or label in labels
    ]
    switches: list[rule.Switch] = []
    compiled: dict[str, rule.Compiled] = {}
    flow_error: str | None = None
    if any(rule.FLOW in rule.flips_in(label) for label in wanted):
        try:
            switches = rule.flow_switches(list(reads.values()))
        except rule.NoAlternativeError as error:
            flow_error = str(error)
        compiled, failed = await compile_switches(switches, reads, live)
        out.faults += [f"{task.id}: {line}" for line in failed]
        out.left_out += [f"{task.id}: {s.requirement} {s.left_out}" for s in switches if s.left_out]
    kind = rule.YEAR_READINGS.get(task.id)
    a = rule.last_period(task.reference_payload, base_json)
    n = rule.newest_period(read.block for read in reads.values())
    ends = any(set(rule.flips_in(label)) & {rule.YEARS, rule.END} for label in wanted)
    if n is None and a is not None and ends:
        n, failure = await probe_newest(
            task, a, live=live, recording=recording, texts=texts, aligned=aligned
        )
        if failure:
            # A probe the plan grammar refuses, as a rank's read across donors is,
            # leaves the end flip to A + 1, which the alternative's own run then
            # holds to (`rule.run_faults`).
            out.notes.append(f"{task.id}: {rule.PROBE_LABEL}: {failure}; tried {a + 1}")
            n = a + 1
    for label in wanted:
        if flow_error is not None and rule.FLOW in rule.flips_in(label):
            out.faults.append(f"{task.id}: {label}: {flow_error}")
            continue
        try:
            alt = rule.derive(
                label,
                task.reference_payload,
                list(reads.values()),
                kind=kind,
                a=a,
                n=n,
                switches=switches,
                compiled=compiled,
            )
        except rule.NoAlternativeError as error:
            out.faults.append(f"{task.id}: {label}: {error}")
            continue
        if faults := rule.owned_faults(task.reference_payload, alt):
            out.faults += [f"{task.id}: {line}" for line in faults]
            continue
        picks = [Pick(axis=s.axis, option_id=s.option, words=PICK_WORDS) for s in alt.switches]
        pins = [dict(c.aligned) for c in compiled.values() if c.aligned] if alt.switches else []
        ran, alt_reads = await _run(
            task.model_copy(update={"picks": [*task.picks, *picks]}),
            label,
            alt.payload,
            live=live,
            recording=recording,
            texts=texts,
            aligned=[*aligned, *pins],
        )
        if ran.result is None:
            out.faults.append(f"{task.id}: {label}: {ran.failure}")
            continue
        alt_json = ran.result.model_dump(mode="json")
        faults = rule.run_faults(
            alt,
            reads,
            alt_reads,
            reference_shape=shape,
            shape=rule.figure_shape(alt.payload, alt_json),
            last=rule.last_period(alt.payload, alt_json),
        )
        if faults:
            out.faults += [f"{task.id}: {line}" for line in faults]
            continue
        out.payloads[label] = alt.payload
        out.results.append(ran)
    return out


def write(task_id: str, outcome: Outcome, out: Path, tolerance: Any) -> None:
    """Store `task_id`'s passing labels and merge its faults (module docstring)."""
    conventions = out / CONVENTIONS_DIR
    conventions.mkdir(parents=True, exist_ok=True)
    path = conventions / f"{task_id}.json"
    if outcome.payloads:
        path.write_text(json.dumps(outcome.payloads, indent=2, sort_keys=True) + "\n")
        ReferenceFile(
            task_id=task_id,
            recorded_at=now_text(),
            tolerance=tolerance or Tolerance(),
            references=tuple(outcome.results),
        ).save(out / RESULTS_DIR)
    else:
        path.unlink(missing_ok=True)
        (out / RESULTS_DIR / f"{task_id}.json").unlink(missing_ok=True)
    faults_path = conventions / FAULTS_FILE
    held = json.loads(faults_path.read_text()) if faults_path.exists() else {}
    held.pop(task_id, None)
    if outcome.faults or outcome.left_out or outcome.notes:
        held[task_id] = {
            "faults": outcome.faults,
            "left_out": outcome.left_out,
            "notes": outcome.notes,
        }
    faults_path.write_text(json.dumps(held, indent=2, sort_keys=True) + "\n")


async def main_async(args: argparse.Namespace) -> int:
    sets = cases.load_sets()
    by_id = {task.id: task for task in load_tasks()}
    wanted = args.only.split(",") if args.only else [t for t, axes in sets.main.items() if axes]
    if missing := [t for t in wanted if not sets.main.get(t)]:
        raise SystemExit(f"not open main tasks: {missing}")
    labels = args.labels.split(",") if args.labels else None
    out: Path = args.out or args.recordings
    faulted = 0
    async with open_live_surface(trust_listener=args.trust_listener) as live:
        for task_id in wanted:
            outcome = await generate(
                by_id[task_id],
                sets.main[task_id],
                live=live,
                recordings=args.recordings,
                labels=labels,
            )
            stored = ReferenceFile.load(task_id, args.recordings / REFERENCE_SET_DIR)
            write(task_id, outcome, out, stored.tolerance if stored else None)
            faulted += bool(outcome.faults)
            print(f"{task_id}: {sorted(outcome.payloads)}", flush=True)
            for line in [*outcome.faults, *outcome.left_out, *outcome.notes]:
                print(f"  {line}", flush=True)
    print(f"{len(wanted)} tasks, {faulted} with faults -> {out / CONVENTIONS_DIR}")
    return 1 if faulted else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--only", help="comma-separated task ids")
    parser.add_argument("--labels", help="comma-separated labels to run")
    parser.add_argument("--trust-listener", action="store_true")
    args = parser.parse_args(argv)
    quiet_logs()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
