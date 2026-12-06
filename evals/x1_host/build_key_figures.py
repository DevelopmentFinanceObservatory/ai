"""Write `key_figures.json`: each main task's key figures, from a day's reference
results on dev.

    uv run --package harness python evals/x1_host/build_key_figures.py \\
        --recordings evals/planner_entry/.results/recordings/<day> \\
        --out evals/x1_host/cases/key_figures.json

`evals/x1_host/cases/key_figures.json` is the committed key `run.py`, `studio.py`
and `score.py` read by default; it is rebuilt by this command over a dated set
`refresh.py` and `conventions.py` wrote, run from the repository root so the key
names its set by a relative path.

Each task's payloads are the re-pinned ones in `<recordings>/payloads/` where the
set holds them, else the task file's; its results are
`<recordings>/reference_results/<task>.json`. A convention alternative is a payload
under a label of its own in `<recordings>/conventions/<task>.json`
(`{label: payload}`), whose result `conventions.py` stored under the same label in
`<recordings>/convention_results/<task>.json`. Each open task must hold every label
`x1host.conventions.expected_labels` names, unless its waivers waive it with a
reason, and no figure may hold more than four values unless they give a reason
under `"cap"`. A task's waivers (`{task: {label: reason}}`) are the committed
`cases/key_waivers.json` with the set's `<recordings>/conventions/waivers.json`,
written at the human read, over them (`waivers`).

Each task's key holds one group of figures per entry in `--asks`
(`cases/question_asks.json`, `{"tasks": {task: [[ask index, ...], ...]}}`): the asks
of the task file's `asks` that its question states, in groups any one of which a
reply may answer. A task with no entry, an empty group, or an index that names no
ask is refused, and so is a labelled payload that answers other asks than the
reference does, since an alternative's figures pair with the reference's by
position. Where every `searches[].parts[].time` of the task file is null, the
question names no period, and a one-member series gives one figure that either its
first or its last period's value meets.

Prints every task it could not read figures for, every missing label, every figure
over the cap, every ranked member with no alias and every fault in `--asks`, and
exits 1 when there is any; the person reading the list before stage 0 settles each.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from x1host import cases, conventions, key_figures, scoring

RESULT_DIRS = ("reference_results", "convention_results")
WAIVERS = Path("conventions") / "waivers.json"
QUESTION_ASKS = Path(__file__).resolve().parent / "cases" / "question_asks.json"


def waivers(recordings: Path, committed: Path = cases.KEY_WAIVERS) -> dict[str, dict[str, str]]:
    """Each task's waivers: `committed`'s, with the set's own over them label by label."""
    held = json.loads(committed.read_text()) if committed.exists() else {}
    path = recordings / WAIVERS
    written = json.loads(path.read_text()) if path.exists() else {}
    return {task: {**held.get(task, {}), **written.get(task, {})} for task in {*held, *written}}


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


def ask_faults(task_id: str, task: dict[str, Any], groups: Any) -> list[str]:
    """Each way `groups`, the task's entry in `--asks`, fails to name its asks."""
    if groups is None:
        return [f"{task_id}: no entry in the question's asks"]
    asks = len(task["asks"])
    if not isinstance(groups, list) or not groups:
        return [f"{task_id}: the question's asks hold no group"]
    faults = []
    for group in groups:
        if not isinstance(group, list) or not group:
            faults.append(f"{task_id}: an empty group of asks")
        elif bad := [i for i in group if not isinstance(i, int) or not 0 <= i < asks]:
            faults.append(f"{task_id}: asks {bad} name no ask of {asks}")
    return faults


def _answered(payload: dict[str, Any]) -> list[int]:
    return sorted({answer["ask"] for answer in payload.get("answered", [])})


def _names_no_period(task: dict[str, Any]) -> bool:
    return all(part.get("time") is None for search in task["searches"] for part in search["parts"])


def task_figures(
    task_id: str,
    axes: list[str],
    recordings: Path,
    waivers: dict[str, Any],
    *,
    asks: Collection[int] | None = None,
    either_end: bool = False,
) -> tuple[list[key_figures.KeyFigure] | None, list[str]]:
    """One group of a task's key figures, for `asks` (every ask where `None`), and
    its faults."""
    results = _results(task_id, recordings)
    if results is None:
        return None, [f"{task_id}: no reference result"]
    payloads = _payloads(task_id, recordings)
    try:
        figures = key_figures.extract(payloads, results, asks=asks, either_end=either_end)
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
    faults += conventions.cap_faults(task_id, figures, waivers.get(task_id) or {})
    return figures, faults


def task_key(
    task_id: str, axes: list[str], recordings: Path, waivers: dict[str, Any], groups: Any
) -> tuple[key_figures.Key | None, list[str]]:
    """A task's key, one group of figures (`task_figures`) for each group of asks in
    `groups`, its entry in `--asks`, and its faults."""
    task = cases.load_task(task_id)
    if faults := ask_faults(task_id, task, groups):
        return None, faults
    payloads = _payloads(task_id, recordings)
    asked = _answered(payloads["reference"])
    faults = [
        f"{task_id}: {label!r} answers asks {_answered(payload)}, not {asked}"
        for label, payload in payloads.items()
        if _answered(payload) != asked
    ]
    key: list[tuple[key_figures.KeyFigure, ...]] = []
    for group in groups:
        figures, found = task_figures(
            task_id, axes, recordings, waivers, asks=group, either_end=_names_no_period(task)
        )
        faults += [fault for fault in found if fault not in faults]
        if figures is None:
            return None, faults
        key.append(tuple(figures))
    return tuple(key), faults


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
    parser.add_argument("--asks", type=Path, default=QUESTION_ASKS)
    args = parser.parse_args(argv)
    sets = cases.load_sets()
    waived = waivers(args.recordings)
    question_asks = json.loads(args.asks.read_text())["tasks"]
    tasks: dict[str, Any] = {}
    faults = [
        f"{task_id}: in the question's asks but no main task"
        for task_id in question_asks
        if task_id not in sets.main
    ]
    for task_id, axes in sets.main.items():
        key, found = task_key(task_id, axes, args.recordings, waived, question_asks.get(task_id))
        faults += found
        if key is not None:
            tasks[task_id] = key_figures.key_to_json(key)
    body = {
        "recordings": str(args.recordings),
        "question_asks_sha256": hashlib.sha256(args.asks.read_bytes()).hexdigest(),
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
