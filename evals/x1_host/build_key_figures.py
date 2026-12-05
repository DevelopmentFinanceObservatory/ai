"""Write `key_figures.json`: each main task's key figures, from a day's reference
results on dev.

    uv run --package harness python evals/x1_host/build_key_figures.py \\
        --recordings evals/planner_entry/.results/recordings/<day> --out KEY_FIGURES

Each task's payloads are the re-pinned ones in `<recordings>/payloads/` where the
set holds them, else the task file's; its results are
`<recordings>/reference_results/<task>.json`. A convention alternative is a payload
under a label of its own in `<recordings>/conventions/<task>.json`
(`{label: payload}`), whose result `conventions.py` stored under the same label in
`<recordings>/convention_results/<task>.json`. Each open task must hold every label
`x1host.conventions.expected_labels` names, unless `<recordings>/conventions/waivers.json`
(`{task: {label: reason}}`, written at the human read) waives it with a reason, and
no figure may hold more than four values. Prints every task it could not read
figures for, every missing label, every figure over the cap and every ranked member
with no alias, and exits 1 when there is any; the person reading the list before
stage 0 settles each.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from x1host import cases, conventions, key_figures, scoring

RESULT_DIRS = ("reference_results", "convention_results")
WAIVERS = Path("conventions") / "waivers.json"


def _payloads(task_id: str, recordings: Path) -> dict[str, Any]:
    repinned = recordings / "payloads" / f"{task_id}.json"
    source = json.loads(repinned.read_text()) if repinned.exists() else cases.load_task(task_id)
    payloads = {"reference": source["reference_payload"]}
    for index, alt in enumerate(source.get("alternative_payloads") or []):
        payloads[f"alternative {index}"] = alt["payload"]
    labelled = recordings / "conventions" / f"{task_id}.json"
    if labelled.exists():
        payloads.update(json.loads(labelled.read_text()))
    return payloads


def _results(task_id: str, recordings: Path) -> dict[str, Any] | None:
    """The task's reference file with its convention results merged in, `None` when
    the set holds no reference result."""
    path = recordings / RESULT_DIRS[0] / f"{task_id}.json"
    if not path.exists():
        return None
    body = json.loads(path.read_text())
    extra = recordings / RESULT_DIRS[1] / f"{task_id}.json"
    if extra.exists():
        body["references"] = [*body["references"], *json.loads(extra.read_text())["references"]]
    return body


def task_figures(
    task_id: str, axes: list[str], recordings: Path, waivers: dict[str, Any]
) -> tuple[list[key_figures.KeyFigure] | None, list[str]]:
    """One task's key figures and its faults."""
    results = _results(task_id, recordings)
    if results is None:
        return None, [f"{task_id}: no reference result"]
    payloads = _payloads(task_id, recordings)
    try:
        figures = key_figures.extract(payloads, results)
    except key_figures.NoReferenceError as error:
        return None, [str(error)]
    faults = [
        f"{task_id}: member {member} has no alias"
        for figure in figures
        for member in figure.members
        if not _aliased(member)
    ]
    held = {
        r["label"]
        for r in results["references"]
        if r.get("result") is not None and r["label"] in payloads
    }
    faults += conventions.label_faults(task_id, axes, held, waivers.get(task_id) or {})
    faults += conventions.cap_faults(task_id, figures)
    return figures, faults


def _aliased(member: str) -> bool:
    try:
        scoring.member_aliases(member)
    except KeyError:
        return False
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    sets = cases.load_sets()
    waivers_path = args.recordings / WAIVERS
    waivers = json.loads(waivers_path.read_text()) if waivers_path.exists() else {}
    tasks: dict[str, Any] = {}
    faults: list[str] = []
    for task_id, axes in sets.main.items():
        figures, found = task_figures(task_id, axes, args.recordings, waivers)
        faults += found
        if figures is not None:
            tasks[task_id] = key_figures.to_json(figures)
    body = {
        "recordings": str(args.recordings),
        "results_sha256": hashlib.sha256(
            b"".join(
                p.read_bytes()
                for directory in RESULT_DIRS
                for p in sorted((args.recordings / directory).glob("*.json"))
            )
        ).hexdigest(),
        "tasks": tasks,
    }
    args.out.write_text(json.dumps(body, indent=1) + "\n")
    for fault in faults:
        print(fault)
    print(f"{len(tasks)} of {len(sets.main)} tasks have key figures -> {args.out}")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
