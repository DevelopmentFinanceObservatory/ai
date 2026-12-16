"""Record each task's searches and references again on dev, into one dated set.

A live run (`run.py --live`) replays the orchestrator's searches from a recording and
runs everything else on dev. A recording made weeks earlier holds pins and StatVar
families dev has since moved, so a correct plan bound to them is refused at run time
(`stat_var_family_moved`). This script makes a set whose searches and references
come from dev on one day:

1. For each task, the orchestrator's searches run on dev through the orchestrator's
   own `search` tool (`entry.orchestrator_state`, `record.RecordingResolver`), the
   calls a replay makes. A task whose searches differ from the ones its held
   recording made is named, since the task, which the replay checks against, wins.
2. Each recording is written to its case folder under `<set>/cases/`, as
   `recording.json` beside the `answers/` it names (`recordings.save_recording`),
   stamped with the time and with the
   graph release each search answer names (`releases`). It holds no tool answers
   and no translation: a live run makes those calls on dev.
3. Each first-turn task's reference payload and alternatives, and each plan-change
   amendment's re-draft (`entry.plan_change_task`), are re-pinned under the house
   policy (`house_policy`). A pin names a part of the task's own searches: the part
   of the held recording whose own definition it is. The fresh call made with the
   same arguments answers that part again, and the pin becomes the part's dataset,
   or the dataset route 5 stores for the part edited onto the option the task's words
   state where they state one the part's default does not hold (`pinned`). Nothing
   the held dataset id encodes, such as a netting basis or a source, carries over. The re-pinned
   payloads go to `<set>/payloads/` (the committed tasks are left alone), and
   `<set>/moved.json` lists every pin: where it went, a row per scope axis with the
   option the held and fresh parts hold and what settled it, or why it failed.
   A payload holding a pin that failed is stored as failed.
4. Each such task's references are recorded on dev from the re-pinned payloads over
   the fresh searches (`reference.record_on`) into each case folder under
   `<set>/cases/`, as `reference.json`. A
   reference whose plan reads a choice that departs from Search's default with no
   licence in the task's words (`house_policy.departures`) is stored as failed.

The set lives in `.results/recordings/<YYYY-MM-DD>/` (UTC) by default. A second
refresh on the same day adds to it or replaces the tasks it names.

Needs dev's dfo-apis behind `just apis-proxy` at `DFO_APIS_URL`
(`http://localhost:8083` by default).

    uv run --package evals python -m evals.planner_entry.refresh --only share-health-oda-kenya
    uv run --package evals python -m evals.planner_entry.run baseline --live \\
        --recordings evals/src/evals/planner_entry/.results/recordings/<day>
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import sys
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.plan.search.answer import dataset_id
from harness.settings import Settings

from evals.planner_entry.entry import LiveApisCall, orchestrator_state, quiet_logs
from evals.planner_entry.house_policy import (
    Texts,
    claimed_options,
    read_texts,
    resolve_pin,
    words_of,
)
from evals.planner_entry.live_surface import LiveSurface, apis_url, open_live_surface
from evals.planner_entry.record import RecordingResolver, at_apis
from evals.planner_entry.recordings import (
    CASES_DIR,
    EVAL_DIR,
    RECORDING_SCHEMA,
    RecordingMismatchError,
    Task,
    cases_of,
    load_every_task,
    load_recording,
    load_tasks,
    plan_change_task,
    recording_path,
    save_recording,
)
from evals.planner_entry.reference import ALIGNED_KEY, PAYLOADS_DIR, record_on
from evals.planner_entry.score_result import ReferenceFile, reference_path

SETS_DIR = EVAL_DIR / ".results" / "recordings"
# Where a set lists every pin that moved or found no fresh reading.
MOVED_FILE = "moved.json"
SPEC_PREFIX = "spec_"


def today() -> datetime.date:
    return datetime.datetime.now(datetime.UTC).date()


def asked(recording: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The searches `recording` made, as a replay compares them
    (`entry.RecordedResolver`): parts and context."""
    return [
        {
            "parts": call.get("parts"),
            "context": call.get("context"),
        }
        for call in recording["searches"]
    ]


def releases(searches: Sequence[Mapping[str, Any]]) -> list[str]:
    """Each graph release the answers of `searches` name, sorted."""
    return sorted(
        {
            release
            for call in searches
            if isinstance(release := (call.get("answer") or {}).get("release"), str)
        }
    )


async def fresh_recording(
    client: Any, task: Task, *, live_apis: LiveApisCall | None = None
) -> dict[str, Any]:
    """`task`'s searches made now on dev through `client`, as a recording with no
    tool answers, each search's route 6 and route 7 reads made through `live_apis`, by
    default dfo-apis at `apis_url`, and kept with it (`record.RecordingResolver`).

    Raises:
        entry.TaskStateError: A search answered an error.
        harness.pipeline.contracts.ResolverError: Search refused a call.
    """
    if live_apis is None:
        async with at_apis(Settings().turn_wall_s, base_url=apis_url()) as apis:
            return await fresh_recording(client, task, live_apis=apis)
    resolver = RecordingResolver(client, live_apis=live_apis)
    await orchestrator_state(task, resolver)
    return {
        "schema": RECORDING_SCHEMA,
        "task": task.id,
        "recorded_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "dfo_apis_url": apis_url(),
        "releases": releases(resolver.calls),
        "searches": resolver.calls,
        "tools": {},
    }


def held_differs(task_id: str, fresh: Mapping[str, Any], held: Path) -> bool:
    """Whether the recording held under the case folders `held` made other searches
    than `fresh`."""
    try:
        recording = load_recording(task_id, held)
    except (FileNotFoundError, RecordingMismatchError):
        return False
    return asked(recording) != asked(fresh)


# --- Re-pinning ----------------------------------------------------------------------


@dataclass(frozen=True)
class Reading:
    """One dataset a search answer offered: its id, the search call and part it came
    in, and where in the part (`path`); `.dataset` is the part's own."""

    spec_id: str
    call: int
    part: int
    path: str


# Where a part states its own dataset, the one a pin names.
PART_DATASET = ".dataset"


def _walk(value: Any, path: str) -> Iterator[tuple[str, str]]:
    """Every dataset id under `value`, a `/v2` part or a member of one, with its path:
    each `dataset` reference (`{"id": ...}`) it holds."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key == "dataset" and isinstance(child, Mapping) and isinstance(child.get("id"), str):
                yield f"{path}.{key}", child["id"]
            else:
                yield from _walk(child, f"{path}.{key}")
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child, f"{path}[]")


def readings(recording: Mapping[str, Any]) -> list[Reading]:
    """Every dataset `recording`'s searches offered, in answer order: a part's own
    before its alternatives and candidates."""
    return [
        Reading(spec_id=spec_id, call=call, part=part, path=path)
        for call, search in enumerate(recording["searches"])
        for part, answer in enumerate(_parts(search))
        for path, spec_id in sorted(_walk(answer, ""), key=lambda found: found[0] != PART_DATASET)
    ]


def _parts(search: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The `/v2` parts a recorded search call answered."""
    return [
        part
        for part in (search.get("answer") or {}).get("parts") or ()
        if isinstance(part, Mapping)
    ]


def _calls_by_held(held: Mapping[str, Any], fresh: Mapping[str, Any]) -> dict[int, int]:
    """For each held search call, the fresh call made with the same arguments."""
    fresh_asked = asked(fresh)
    taken: set[int] = set()
    matched = {}
    for index, call in enumerate(asked(held)):
        for other, made in enumerate(fresh_asked):
            if other not in taken and made == call:
                matched[index] = other
                taken.add(other)
                break
    return matched


def _part(recording: Mapping[str, Any], call: int, part: int) -> Mapping[str, Any] | None:
    """The `/v2` part `part` of search `call` in `recording`; `None` where it answered
    none there or no dataset."""
    parts = _parts(recording["searches"][call])
    found = parts[part] if part < len(parts) else None
    return found if found is not None and dataset_id(found) is not None else None


async def pinned(
    pin: str,
    held: Mapping[str, Any],
    fresh: Mapping[str, Any],
    *,
    texts: Texts,
    surface: Any,
) -> dict[str, Any]:
    """Where the house policy pins the part `pin` names (`house_policy.resolve_pin`).

    A task's pin names a part of its own searches: the part of the held recording
    whose own dataset is `pin`. The fresh call made with the same arguments
    answers that part again, and the pin is what the policy reads from it, whatever
    measure, basis or dataset the held `pin` encodes. Answers `status` `kept`,
    `moved` (with the fresh `spec_id`) or `failed` (with the `reason`), the
    `search` and `part` of the fresh recording, `how` the pin was resolved, a row
    per scope axis (`axes`) and the open policy questions it meets (`tags`).
    """
    old = next((r for r in readings(held) if r.spec_id == pin and r.path == PART_DATASET), None)
    if old is None:
        return {"status": "failed", "reason": "no part of the held recording states it"}
    calls = _calls_by_held(held, fresh)
    if old.call not in calls:
        return {"status": "failed", "reason": f"the task no longer makes search {old.call}"}
    part = _part(fresh, calls[old.call], old.part)
    if part is None:
        return {"status": "failed", "reason": f"search {old.call} answers no part {old.part}"}
    read = await resolve_pin(
        surface,
        part,
        texts,
        held=_part(held, old.call, old.part),
        claimed=claimed_options(fresh),
    )
    status = "failed" if read.spec_id is None else "kept" if read.spec_id == pin else "moved"
    return {
        "status": status,
        "search": calls[old.call],
        "part": old.part,
        "spec_id": read.spec_id,
        "how": read.how,
        "axes": read.axes,
        "tags": list(read.tags),
        **({"reason": read.failure} if read.failure else {}),
        **({"aligned": read.aligned} if read.aligned else {}),
    }


def pinned_specs(payload: Mapping[str, Any]) -> list[str]:
    """The spec ids `payload`'s evidence requirements pin, in order."""
    return list(
        dict.fromkeys(
            pin
            for requirement in payload.get("evidence_requirements") or []
            if isinstance(pin := requirement.get("source_spec_id"), str)
        )
    )


def _swapped(payload: Mapping[str, Any], moved: Mapping[str, str]) -> dict[str, Any]:
    """`payload` with every mention of each spec id in `moved` swapped for its new
    one: its pins, and the decisions, slots and text that name them."""
    text = json.dumps(payload)
    for old, new in moved.items():
        text = text.replace(old.removeprefix(SPEC_PREFIX), new.removeprefix(SPEC_PREFIX))
    return json.loads(text)


async def repin(
    task: Task,
    held: Mapping[str, Any],
    fresh: Mapping[str, Any],
    *,
    texts: Texts,
    surface: Any,
) -> tuple[Task, list[dict[str, Any]]]:
    """`task` with its reference payload and alternatives re-pinned where the house
    policy pins each part they pin in `fresh` (`pinned`), and an entry for every
    pin. A pin that failed is left as it was; its entry names the payloads holding it,
    which `refresh` stores as failed."""
    payloads = [task.reference_payload, *(alt.payload for alt in task.alternative_payloads)]
    labels = ["reference", *(f"alternative {i}" for i in range(len(task.alternative_payloads)))]
    entries: dict[str, dict[str, Any]] = {}
    for label, payload in zip(labels, payloads, strict=True):
        for pin in pinned_specs(payload):
            if pin not in entries:
                entries[pin] = {
                    "pin": pin,
                    "payloads": [],
                    **await pinned(pin, held, fresh, texts=texts, surface=surface),
                }
            entries[pin]["payloads"].append(label)
    moved = {pin: entry["spec_id"] for pin, entry in entries.items() if entry["status"] == "moved"}
    repinned = task.model_copy(
        update={
            "reference_payload": _swapped(task.reference_payload, moved),
            "alternative_payloads": [
                alt.model_copy(update={"payload": _swapped(alt.payload, moved)})
                for alt in task.alternative_payloads
            ],
        }
    )
    return repinned, list(entries.values())


def failed_payloads(entries: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """For each payload holding a pin that failed (`pinned`), why, by its label."""
    failed: dict[str, str] = {}
    for entry in entries:
        if entry["status"] == "failed":
            for label in entry["payloads"]:
                failed.setdefault(label, f"pin {entry['pin']}: {entry['reason']}")
    return failed


def save_repinned(task: Task, out: Path, entries: Sequence[Mapping[str, Any]] = ()) -> None:
    """Write `task`'s re-pinned payloads to `<out>/payloads/<task>.json`, with the
    compiled pins its `entries` hold (`reference.ALIGNED_KEY`)."""
    directory = out / PAYLOADS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    body = task.model_dump(mode="json", include={"id", "reference_payload", "alternative_payloads"})
    body[ALIGNED_KEY] = [entry["aligned"] for entry in entries if "aligned" in entry]
    (directory / f"{task.id}.json").write_text(
        json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_moved(found: Mapping[str, Sequence[Mapping[str, Any]]], out: Path) -> Path:
    """Merge each task's pin entries in `found` into `<out>/moved.json`, a task with
    none leaving the file."""
    path = out / MOVED_FILE
    held = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for task_id, entries in found.items():
        held.pop(task_id, None)
        if entries:
            held[task_id] = list(entries)
    path.write_text(json.dumps(held, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def recorded_day(text: str) -> datetime.date:
    return datetime.datetime.fromisoformat(text).astimezone(datetime.UTC).date()


def oldest_day(tasks: Collection[Task], *, cases: Path) -> datetime.date | None:
    """The UTC day of the oldest recording or reference file `tasks` read from the case
    folders `cases`, or `None` when they read none."""
    days = []
    for task in tasks:
        path = recording_path(task.recording_id, cases)
        if path.exists():
            days.append(recorded_day(json.loads(path.read_text(encoding="utf-8"))["recorded_at"]))
        if reference_path(task.id, cases).exists():
            stored = ReferenceFile.load(task.id, cases)
            assert stored is not None
            days.append(recorded_day(stored.recorded_at))
    return min(days, default=None)


async def refresh(
    tasks: Sequence[Task],
    *,
    out: Path,
    live: LiveSurface,
    concurrency: int,
    held: Path = CASES_DIR,
) -> tuple[int, int]:
    """Record `tasks`' searches and then their references on dev into the set `out`,
    comparing each recording with the one held under the case folders `held`. Answers
    how many recordings failed, and how many tasks hold a reference that failed to
    translate or run, such as one pinning a definition the fresh search does not offer."""
    failed = 0
    gate = asyncio.Semaphore(concurrency)
    recording_tasks = {task.recording_id: task for task in tasks}
    by_id = {task.id: task for task in load_every_task()}
    written: set[str] = set()
    cases = cases_of(out)

    async def one(client: Any, task_id: str) -> None:
        nonlocal failed
        task = by_id[task_id]
        async with gate:
            try:
                recording = await fresh_recording(client, task)
            except Exception as exc:
                live.watchdog.raise_if_down()
                failed += 1
                print(f"FAIL {task_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
                return
        live.watchdog.raise_if_down()
        save_recording(task_id, recording, cases)
        written.add(task_id)
        moved = (
            " (its searches differ from the held recording's)"
            if held_differs(task_id, recording, held)
            else ""
        )
        print(
            f"ok   {task_id}: {len(recording['searches'])} searches, release "
            f"{','.join(recording['releases']) or '-'}{moved}",
            file=sys.stderr,
        )

    # Searches go through the live surface's own data-mcp session, which carries the
    # search context `_meta` `ParentSurface` does not send.
    client = live.data_client
    await asyncio.gather(*(one(client, task_id) for task_id in recording_tasks))
    first_turn = {task.id for task in load_tasks()}
    referenced = []
    found: dict[str, list[dict[str, Any]]] = {}
    refused: dict[str, dict[str, str]] = {}
    texts: dict[str, Texts] = {}
    for listed in tasks:
        task = _with_reference(listed, first_turn)
        if task is None or task.recording_id not in written:
            continue
        fresh = load_recording(task.recording_id, cases)
        try:
            held_recording = load_recording(task.recording_id, held)
        except (FileNotFoundError, RecordingMismatchError):
            held_recording = {"searches": []}
        texts[task.id] = await read_texts(words_of(listed), base_url=apis_url())
        repinned, found[task.id] = await repin(
            task, held_recording, fresh, texts=texts[task.id], surface=live
        )
        live.watchdog.raise_if_down()
        refused[task.id] = failed_payloads(found[task.id])
        save_repinned(repinned, out, found[task.id])
        referenced.append(repinned)
        for entry in found[task.id]:
            if entry["status"] != "kept":
                print(f"{entry['status']:<10} {task.id} {_moved_line(entry)}", file=sys.stderr)
    write_moved(found, out)
    await record_on(
        referenced,
        live=live,
        root=out,
        concurrency=concurrency,
        words={task.id: words_of(task) for task in tasks},
        refused=refused,
    )
    unmatched = 0
    for task in referenced:
        stored = ReferenceFile.load(task.id, cases)
        unmatched += stored is not None and any(r.result is None for r in stored.references)
    return failed, unmatched


def _with_reference(task: Task, first_turn: Collection[str]) -> Task | None:
    """The task whose payloads `task`'s references are recorded from: a first-turn task
    itself, a plan-change amendment's re-draft as a first draft of its base task, and
    `None` for an amendment asking a new question and for a task with a
    first-proposal refusal, which have no result to record: the first has none, the
    second is scored on its ending (`score_result.expected_ending`)."""
    if task.first_proposal_refusal is not None:
        return None
    if task.id in first_turn:
        return task
    if task.amendment is not None and not task.amendment.asks_new:
        return plan_change_task(task)
    return None


def _moved_line(entry: Mapping[str, Any]) -> str:
    """One `moved.json` entry in a line: the pin, where it went and each axis that
    moved, or why it failed."""
    if entry["status"] == "failed":
        return f"{entry['pin']}: {entry['reason']}"
    axes = ", ".join(
        f"{row['axis']} {row['old_active']}->{row['new_active']} ({row['provenance']})"
        for row in entry["axes"]
        if row["old_active"] != row["new_active"]
    )
    return f"{entry['pin']} -> {entry['spec_id']} ({entry['how']}): {axes or '-'}"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--only", help="comma-separated task ids")
    chosen.add_argument("--all", action="store_true", help="every task")
    parser.add_argument("--out", type=Path, help="the set's directory; default today's")
    parser.add_argument("--concurrency", type=int, default=4, help="tasks searched at once")
    parser.add_argument(
        "--trust-listener",
        action="store_true",
        help="read a dfo-apis at DFO_APIS_URL that is not a gcloud proxy to dev",
    )
    return parser.parse_args(argv)


async def main_async(args: argparse.Namespace) -> int:
    tasks = load_every_task()
    if args.only:
        wanted = args.only.split(",")
        by_id = {task.id: task for task in tasks}
        if missing := [name for name in wanted if name not in by_id]:
            raise SystemExit(f"unknown task ids {missing}")
        tasks = [by_id[name] for name in wanted]
    out: Path = args.out or SETS_DIR / today().isoformat()
    out.mkdir(parents=True, exist_ok=True)
    async with open_live_surface(trust_listener=args.trust_listener) as live:
        failed, unmatched = await refresh(tasks, out=out, live=live, concurrency=args.concurrency)
    print(
        f"{len(tasks)} tasks into {out}: {failed} recordings failed, {unmatched} tasks "
        "hold a reference that failed",
        file=sys.stderr,
    )
    return 1 if failed or unmatched else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    quiet_logs()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
