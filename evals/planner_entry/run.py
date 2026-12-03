"""Run a named arm against the baseline on every task, and write the records and a summary.

Each (arm, task, repetition) is one planner entry on a fresh session (`entry.run_entry`)
against the live planner model. One invocation runs the arm, the baseline and the
baseline-replica together, repetition by repetition, then task, with the arms side
by side, so an interrupted run leaves a balanced sample and all arms meet the same
model latency. `decide.py` reads that run directory and nothing else. A rerun with the
same `--out` skips every run already recorded and retries the errors, so a run cut short
resumes. An entry has three stages (`attribution`): a fault of dev in the draft voids
the attempt, which is written as an error and drafted again; a fault in the translation
or the run of the plan runs that stage again on the same plan with no model call; and a
cell still faulted after its attempts is `unscored`, which each later pass tries again
at the stage that faulted. A provider transient from the model (429, a 5xx, a connection
or read error) also voids the attempt; any other exception of the draft is the arm's
loss, as a timeout is. An exception in scoring or the departures check aborts the run
(`ScoringError`) unless it is the arm's plan failing to validate, which is the arm's
loss; the records written so far stand and a resume runs the entry again. A directory
holding runs of the same arm under another experiment (`experiment`) is refused.

    just eval-planner-entry baseline-replica
    just eval-planner-entry baseline-replica --reps 1 --only share-health-oda-kenya

`--baseline-records` and `--baseline-langfuse` set the arm against stored baseline
records in the summary only; `decide.py` refuses a run directory that does not hold all
three arms of one experiment. `--push` pushes this run once it ends
(`langfuse_store`).

Each arm runs its own entry (`arms.Arm.entry`), and every arm's output is translated
by production's translation before the entry ends, so the costs include it. By default
the entries read the task's recording (`entry.recorded_surface`), which answers only
the calls the recorded baseline made. `--live` serves the planner's tool calls and
the translation from deployed dev instead (`live_surface`, behind `just apis-proxy`),
in this process, and scores each run's plan by running it on dev against the task's
stored references (`score_result.result_scorer`). The orchestrator's searches replay
from the recording in both modes. `--recordings DIR` reads the recordings and
references from a dated set `refresh.py` made on dev, so every arm replays the same
fresh searches. A live run refuses recordings or references older than the day it
runs (UTC), since dev's pins and StatVar families move between graph releases and a
correct plan bound to an old one is refused; `--stale-recordings` runs on them
anyway, and the experiment digest says so. `--break` is the control that shows a failing arm
reads as one: it throws away the arm's output before it is translated into a workflow
(`broken`), so the summary has to show the arm compiling nothing.

    uv run --package harness python evals/planner_entry/refresh.py --only share-health-oda-kenya
    just eval-planner-entry baseline --live --reps 1 --only share-health-oda-kenya \
        --recordings evals/planner_entry/.results/recordings/<day>
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime
import hashlib
import json
import subprocess
import sys
import traceback
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import langfuse_store
from arms import ARMS, REPLICA
from attribution import ENTRY_RAISED, STAGE_ATTEMPTS, observed_fault, stage_faults
from cells import UNSCORED, latest, scored_cells, unscored_record
from compiler.surface import ToolId
from entry import (
    EVAL_DIR,
    PLANNER_RUNNER,
    RECORDINGS_DIR,
    TRANSLATION_CANCELLED,
    Entry,
    EntryRun,
    EntrySettings,
    EntrySurface,
    ResultScorer,
    Task,
    entry_record,
    load_every_task,
    load_recording,
    quiet_logs,
    recorded_surface,
    run_from_record,
    translate_snapshot,
    with_translation,
)
from harness.prefix_cache import PrefixCache
from harness.settings import Settings
from harness.surface import (
    resolve_surface,
    set_studio_surface,
    studio_surface,
    surface_prefix_cache,
)
from harness.wiring import build_stated_scope_reader
from house_policy import SearchWatch, departures, read_texts, words_of
from langfuse import Langfuse
from live_surface import (
    DATA_SERVER,
    RESOLVE_DEFINITION,
    DevApisUnavailableError,
    FaultWatch,
    LiveSurface,
    apis_url,
    open_live_surface,
)
from planner.settings import AGENT_THINKING_CONFIG, AgentSettings
from refresh import oldest_day, today
from score_result import (
    REFERENCE_DIR,
    REFERENCE_SET_DIR,
    TRANSLATE_STAGE,
    ResultMatch,
    Verdict,
    VerdictStore,
    references_digest,
    result_scorer,
)
from summarise import read_records, write_records, write_summary
from validate import tool_schemas

RESULTS_DIR = EVAL_DIR / ".results"

Triple = tuple[str, str, int]


class ScoringError(RuntimeError):
    """Scoring an entry, or checking its departures, raised: a bug of the eval, which
    aborts the run and charges no arm. The message names the arm, the task and the
    traceback."""


def revision() -> str:
    """The checkout's commit, marked `+dirty.<digest>` when the code a run executes
    differs from it: the harness and the planner, the shared packages, and this eval.
    The digest covers the differences, so two uncommitted states read apart."""
    root = EVAL_DIR.parents[1]

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=False
        ).stdout

    commit = git("rev-parse", "--short", "HEAD").strip() or "unknown"
    paths = ("services/harness/src", "packages", str(EVAL_DIR.relative_to(root)))
    diff = git("diff", "HEAD", "--", *paths)
    untracked = sorted(git("ls-files", "--others", "--exclude-standard", "--", *paths).split())
    if not diff and not untracked:
        return commit
    digest = hashlib.sha256(diff.encode())
    for name in untracked:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return f"{commit}+dirty.{digest.hexdigest()[:8]}"


def experiment(
    arm: str,
    *,
    model: str,
    revision: str,
    run_timeout: float,
    broken: bool = False,
    live: bool = False,
    recordings: str | None = None,
    stale_recordings: bool = False,
    references: str | None = None,
) -> str:
    """A digest of everything a run of `arm` is treated with besides its task: the arm,
    the model, the code at `revision`, the turn budget each request runs under
    (`harness.turn_budget.TurnBudget`), the prefix cache, the planner's thinking level,
    `PLANNER_RUNNER`, the eval's own time limit, the translation every entry runs,
    whether the arm runs `broken`, whether it reads dev (`live`) or the recording,
    the recording set it reads (`recordings`, by name, when not the committed one),
    and whether a live run was let read recordings older than its day
    (`stale_recordings`), and the digest of the reference files it scores on
    (`references`). Records of one arm in one run share it."""
    settings = Settings()
    treatment = {
        **({"broken": True} if broken else {}),
        **({"surface": "live"} if live else {}),
        **({"recordings": recordings} if recordings is not None else {}),
        **({"stale_recordings": True} if stale_recordings else {}),
        **({"references": references} if references is not None else {}),
        "translated": True,
        "arm": arm,
        "model": model,
        "revision": revision,
        "run_timeout_s": run_timeout,
        "turn_model_time_s": settings.turn_model_time_s,
        "turn_model_calls_max": settings.turn_model_calls_max,
        "turn_wall_s": settings.turn_wall_s,
        "model_first_chunk_s": settings.model_first_chunk_s,
        "prefix_cache": settings.studio_prefix_cache and studio_surface().explicit_cache,
        "planner_runner": PLANNER_RUNNER,
        "planner_thinking_level": AGENT_THINKING_CONFIG.thinking_level,
    }
    return hashlib.sha256(json.dumps(treatment, sort_keys=True).encode()).hexdigest()[:16]


def plan_triples(
    tasks: Sequence[Task], arms: Sequence[str], reps: int, *, done: set[Triple]
) -> list[Triple]:
    """Repetition, then task, then arm, so a partial run stays balanced and paired."""
    return [
        (arm, task.id, rep)
        for rep in range(1, reps + 1)
        for task in tasks
        for arm in arms
        if (arm, task.id, rep) not in done
    ]


def broken(entry: Entry) -> Entry:
    """`entry` with its output thrown away before it is translated: the run keeps its
    cost and its own fields, and holds no output and no workflow, and an accepted run
    compiled nothing. A summary of an arm run so has to show it failing."""

    async def run(
        task: Task,
        recording: Mapping[str, Any],
        surface: EntrySurface,
        *,
        settings: EntrySettings,
    ) -> EntryRun:
        found = await entry(task, recording, surface, settings=settings)
        return dataclasses.replace(
            found,
            output=None,
            plan=None,
            compiled=False if found.accepted else found.compiled,
        )

    return run


@dataclasses.dataclass(frozen=True)
class RecordingSet:
    """Where a run reads its recordings and its references, and whether a live run
    was let read ones older than its day (`stale`). `name` is the set's directory
    name, `None` for the committed recordings."""

    recordings: Path = RECORDINGS_DIR
    references: Path = REFERENCE_DIR
    name: str | None = None
    stale: bool = False

    @classmethod
    def of(cls, directory: Path | None, *, stale: bool = False) -> RecordingSet:
        """The set in `directory`, as `refresh.py` writes one, else the committed one."""
        if directory is None:
            return cls(stale=stale)
        return cls(
            recordings=directory,
            references=directory / REFERENCE_SET_DIR,
            name=directory.resolve().name,
            stale=stale,
        )


def check_fresh(tasks: Sequence[Task], recorded: RecordingSet, *, on: datetime.date) -> None:
    """Refuse a live run on `on` whose tasks read a recording or reference recorded
    on an earlier day, unless `recorded.stale` lets it, which it prints.

    Raises:
        SystemExit: A file is older and `recorded.stale` is false.
    """
    oldest = oldest_day(tasks, recordings=recorded.recordings, references=recorded.references)
    if oldest is None or oldest >= on:
        return
    where = f"{recorded.recordings} and {recorded.references}"
    if not recorded.stale:
        raise SystemExit(
            f"the recordings or references in {where} go back to {oldest}, before today "
            f"({on}); dev has moved since, and a correct plan pinned to them can be refused. "
            "Make a fresh set with refresh.py and pass it as --recordings, or pass "
            "--stale-recordings to run on these anyway"
        )
    print(
        f"WARNING: --stale-recordings: running live on recordings or references from "
        f"{oldest} in {where}; refusals of moved pins count against the arm",
        file=sys.stderr,
    )


@asynccontextmanager
async def live_or_none(live: bool) -> AsyncIterator[LiveSurface | None]:
    """A surface over dev for the block when `live`, else `None`."""
    if not live:
        yield None
        return
    async with open_live_surface() as surface:
        yield surface


async def run_all(
    args: argparse.Namespace,
    tasks: list[Task],
    arms: list[str],
    *,
    broken_arm: str | None = None,
    scorer: ResultScorer | None = None,
    live: bool = False,
    recorded: RecordingSet | None = None,
) -> int:
    """Run every arm, task and repetition not yet recorded, for up to `--passes` passes,
    each retrying the runs that errored. The arm `broken_arm` runs `broken`. Each
    task's searches replay from its recording in `recorded`, the committed set by
    default. With `live`, every entry reads dev through one `LiveSurface` and its
    runs are scored by `score_result.result_scorer` on it against `recorded`'s
    references; otherwise each reads its task's recording, and `scorer`, when
    given, scores them. A run that raised nothing is scored for whether its result
    matches its task's references. Returns how many still end in an error.

    Raises:
        live_surface.DevApisUnavailableError: Dev stopped answering during a live
            run; the runs recorded before it stand.
    """
    recorded = recorded or RecordingSet()
    async with live_or_none(live) as surface:
        return await _run_all(
            args,
            tasks,
            arms,
            broken_arm=broken_arm,
            scorer=(
                result_scorer(
                    surface,
                    directory=recorded.references,
                    verdicts=VerdictStore(args.out / "verdicts"),
                )
                if surface is not None
                else scorer
            ),
            live=surface,
            recorded=recorded,
        )


async def _run_all(
    args: argparse.Namespace,
    tasks: list[Task],
    arms: list[str],
    *,
    broken_arm: str | None,
    scorer: ResultScorer | None,
    live: LiveSurface | None,
    recorded: RecordingSet,
) -> int:
    records_path: Path = args.out / "records.jsonl"
    recordings = {task.id: load_recording(task.recording_id, recorded.recordings) for task in tasks}
    by_id = {task.id: task for task in tasks}
    model = AgentSettings().planner_model_name
    # The surface the served harness would run these models on. Every text the
    # planner reads follows it (`harness.surface`).
    surface = resolve_surface(model_name=Settings().model_name, planner_model_name=model)
    set_studio_surface(surface)
    at = revision()
    level = AGENT_THINKING_CONFIG.thinking_level
    references = references_digest(by_id, recorded.references)
    treatment = {
        "surface": "live" if live is not None else "recorded",
        "recordings": recorded.name,
        "stale_recordings": recorded.stale,
        "day": today().isoformat(),
        "model": model,
        "revision": at,
        "planner_thinking_level": (None if level is None else level.value),
        "run_timeout_s": args.run_timeout,
        "references": references,
    }
    experiments = {
        arm: experiment(
            arm,
            model=model,
            revision=at,
            run_timeout=args.run_timeout,
            broken=arm == broken_arm,
            live=live is not None,
            recordings=recorded.name,
            stale_recordings=recorded.stale,
            references=references,
        )
        for arm in arms
    }
    entries = {
        arm: broken(ARMS[arm].entry) if arm == broken_arm else ARMS[arm].entry for arm in arms
    }
    schemas = await tool_schemas() if tasks and live is None else []
    existing = read_records([records_path]) if records_path.exists() else []
    if foreign := sorted(
        {
            r["arm"]
            for r in existing
            if r["arm"] in experiments and r["experiment"] != experiments[r["arm"]]
        }
    ):
        raise SystemExit(
            f"{args.out} holds runs of {', '.join(foreign)} under another model, code, "
            "setting or arm; start a new --out"
        )
    # An arm's edits reach the prefix cache's creates (`entry.RequestEdit`) under the key
    # of the prefix before them, so each arm with edits keeps a cache of its own. No arm
    # has one on a model that takes no explicit cache (`harness.surface.Surface`).
    shared = surface_prefix_cache(surface, enabled=Settings().studio_prefix_cache)
    prefix_caches = {
        arm: PrefixCache() if shared is not None and ARMS[arm].edits else shared for arm in arms
    }
    gate = asyncio.Semaphore(args.concurrency)
    # The reader production's planner reads the user's stated provider scope through
    # (`harness.wiring.build_planner`); a task reads it only where its words reach
    # the planner (`user_message_searched`).
    stated_scope = build_stated_scope_reader(Settings())

    def translation_faulted(run: EntryRun, faults: Sequence[Mapping[str, str]]) -> bool:
        """Whether the translation of `run`'s plan saw dev fail (`observed_fault`), or the
        entry's time limit cancelled it, which a run on dev takes as dev's slowness: the
        limit bounds the draft, and the plan is already recorded."""
        if live is None:
            return False
        if run.translation_error == TRANSLATION_CANCELLED:
            return True
        if run.translation_error is not None:
            # Any exception of a translation on dev is a fault the plan can be translated
            # again on. A plan with no snapshot cannot, so it is the arm's own state.
            return run.snapshot is not None
        if run.translation is None:
            return False
        outcome = (run.translation or {}).get("outcome")
        return observed_fault(faults=faults, outcomes=[str(outcome)])

    async def settle(
        task: Task,
        run: EntryRun,
        *,
        watch: SearchWatch | None,
        faulted: bool,
        stage: list[dict[str, str]],
    ) -> EntryRun:
        """`run`'s plan carried through the stages after the draft. A translation that
        saw dev fail translates the same plan again, off the clock and with no model
        call, up to `STAGE_ATTEMPTS` times in all; one still faulted leaves the cell
        `UNSCORED`. Then the plan is scored (`score_result.score_plan` runs it again
        on its own faults) and checked for the choices it makes that Search's default
        does not."""
        attempts = 1
        while faulted and live is not None and run.snapshot is not None:
            if attempts == STAGE_ATTEMPTS:
                break
            attempts += 1
            again = FaultWatch(live)
            watch = SearchWatch(again)
            before = len(again.misses)
            translated = await translate_snapshot(run.snapshot, task=task, surface=watch)
            run = with_translation(run, translated, misses=again.misses[before:])
            stage += again.faults
            run = dataclasses.replace(run, definitions=merged(run.definitions, again.definitions))
            faulted = translation_faulted(run, again.faults)
        if live is not None:
            # A dev that stopped answering voids the translation, which is read now.
            await live.watchdog.check_now()
        run = dataclasses.replace(run, faults={**run.faults, "translate": stage})
        if faulted:
            if run.translation_error not in (None, TRANSLATION_CANCELLED) and not stage:
                # An exception no call to dev raised is in the eval's or production's code.
                raise RuntimeError(
                    f"the translation raised with no fault of dev: {run.translation_error}"
                )
            unscored = ResultMatch(
                Verdict.UNSCORED,
                failure=f"translation saw dev fail on each of {attempts} attempts",
                attempts=attempts,
                faults=tuple(stage),
                faulted_stage=TRANSLATE_STAGE,
            )
            return dataclasses.replace(run, result_match=unscored)
        if scorer is not None and run.error is None:
            run = dataclasses.replace(run, result_match=await scorer(task, run))
        if watch is not None and run.accepted:
            # Search's reader is on dev, so a recorded run names no departures.
            texts = await read_texts(words_of(task), base_url=apis_url())
            sources = {
                spec_id: block if block is not None else watch.blocks.get(spec_id)
                for spec_id, block in run.sources.items()
            }
            found = departures(sources, texts, task.picks)
            run = dataclasses.replace(run, departures=[d.record() for d in found])
        return run

    def merged(
        held: Sequence[Mapping[str, Any]], more: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """`held` and `more`, each definition once."""
        found: dict[str, dict[str, Any]] = {}
        for arguments in (*held, *more):
            found.setdefault(json.dumps(arguments, sort_keys=True), dict(arguments))
        return list(found.values())

    async def register(definitions: Sequence[Mapping[str, Any]]) -> bool:
        """Register each of `definitions` on dev through `live`; whether each held."""
        assert live is not None
        tool = ToolId(server=DATA_SERVER, name=RESOLVE_DEFINITION)
        for arguments in definitions:
            if (await live.call_tool(tool=tool, arguments=arguments)).is_error:
                return False
        return True

    def arms_loss(run: EntryRun, message: str) -> EntryRun:
        """`run` ended on an exception of the draft that is no fault of dev: the arm's loss, written
        as a run that did not execute, with the error."""
        lost = ResultMatch(Verdict.NOT_EXECUTED, failure=message[:600], failure_code=ENTRY_RAISED)
        return dataclasses.replace(run, error=None, stop_reason="raised", result_match=lost)

    async def aborted(task: Task, arm: str, exc: Exception) -> ScoringError:
        """The error that ends the run when scoring or the departures check of `arm`'s
        entry on `task` raised `exc`: a bug of the eval, which no arm is charged for.
        A dev that has stopped answering ends the run as that instead."""
        if live is not None:
            await live.watchdog.check_now()
        return ScoringError(
            f"scoring {arm} on {task.id} raised {type(exc).__name__}: {exc}\n"
            + "".join(traceback.format_exception(exc))
        )

    def write(record: dict[str, Any], count: int, total: int) -> None:
        with records_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        match = record["result_match"]
        print(
            f"[{count}/{total}] {record['arm']} {record['task']} rep{record['rep']} "
            f"{record['stop_reason']} calls={len(record['calls'])} {record['wall_s']:.1f}s"
            + (
                f" compiled={record['compiled']} result={match['verdict']}"
                if match is not None
                else ""
            )
            + (f" ERROR {record['error'].splitlines()[0][:160]}" if record["error"] else ""),
            file=sys.stderr,
        )

    async def one(triple: Triple, count: int, total: int) -> None:
        arm, task_id, rep = triple
        task, recording = by_id[task_id], recordings[task_id]
        # Each stage reads dev through a watch of its own, so the record says which
        # stage a fault hit (`live_surface.FaultWatch`). Translation's discovery holds
        # no block for a source it found, so the blocks its searches answered are kept
        # for the policy check.
        draft = FaultWatch(live) if live is not None else None
        translation = FaultWatch(live) if live is not None else None
        watch = SearchWatch(translation) if translation is not None else None
        settings = EntrySettings(
            prefix_cache=prefix_caches[arm],
            edits=ARMS[arm].edits,
            timeout_s=args.run_timeout,
            stated_scope=(
                draft.reader(stated_scope)
                if draft is not None and stated_scope is not None
                else stated_scope
            ),
        )
        surface = (
            recorded_surface(recording, schemas=schemas)
            if draft is None or watch is None
            else EntrySurface(tools=draft, translation=watch)
        )
        async with gate:
            run = await entries[arm](task, recording, surface, settings=settings)
            if live is not None and draft is not None and translation is not None:
                # A dev that stopped answering voids the run and every later one, and
                # is read now, not from the watch's last read, before the run is
                # recorded as the planner's.
                await live.watchdog.check_now()
                run = dataclasses.replace(
                    run,
                    faults=stage_faults(
                        run.faults, draft=draft.faults, translate=translation.faults
                    ),
                    definitions=merged(draft.definitions, translation.definitions),
                )
            proposals = run.fields.get("proposals") or ()
            if observed_fault(
                faults=run.faults.get("draft", []) if draft is not None else (),
                outcomes=[p.get("outcome") for p in proposals if p is not None],
                error=run.exception,
            ):
                # A fault in the draft changed what the model saw: the attempt is void,
                # written as an error so a resume drafts it again.
                run = dataclasses.replace(
                    run,
                    error=run.error or "draft fault: dev failed a call the draft made",
                    stop_reason="error",
                )
            elif run.error is not None:
                # Any other exception of the draft is the arm's: its loss, as a timeout
                # is.
                run = arms_loss(run, run.error)
            try:
                if run.error is None and run.result_match is None:
                    own = run.faults.get("translate", [])
                    run = await settle(
                        task,
                        run,
                        watch=watch,
                        faulted=translation_faulted(run, own),
                        stage=list(own),
                    )
            except DevApisUnavailableError:
                raise
            except Exception as exc:
                raise await aborted(task, arm, exc) from exc
        write(
            entry_record(
                task=task,
                run=run,
                arm=arm,
                rep=rep,
                model=model,
                revision=at,
                experiment=experiments[arm],
                treatment=treatment,
            ),
            count,
            total,
        )

    async def rescore(record: Mapping[str, Any], count: int, total: int) -> None:
        """An `unscored` cell's record again at the stage that faulted: its plan
        translated again from the snapshot when translation did, and scored again, with
        no model call."""
        task = by_id[record["task"]]
        run = run_from_record(record)
        faulted_stage = (record["result_match"] or {}).get("faulted_stage")
        async with gate:
            try:
                # The definitions the plan reads were registered in the process that ran
                # the entry; this one registers them again, so the plan runs as it did and
                # is not translated again.
                if (
                    live is not None
                    and faulted_stage != TRANSLATE_STAGE
                    and not await register(run.definitions)
                ):
                    print(f"{record['task']}: a definition was not registered", file=sys.stderr)
                    return
                run = await settle(
                    task,
                    run,
                    watch=None,
                    faulted=faulted_stage == TRANSLATE_STAGE,
                    stage=list(run.faults.get("translate", [])),
                )
            except DevApisUnavailableError:
                raise
            except Exception as exc:
                raise await aborted(task, record["arm"], exc) from exc
            if live is not None:
                # A dev that stopped answering voids the score, and is read before it is
                # written.
                await live.watchdog.check_now()
        write(
            entry_record(
                task=task,
                run=run,
                arm=record["arm"],
                rep=record["rep"],
                model=record["model"],
                revision=record["revision"],
                experiment=record["experiment"],
                treatment=record["treatment"],
            ),
            count,
            total,
        )

    try:
        for attempt in range(1, args.passes + 1):
            existing = read_records([records_path]) if records_path.exists() else []
            done = {(r["arm"], r["task"], r["rep"]) for r in existing if r["status"] == "ok"}
            pending = plan_triples(tasks, arms, args.reps, done=done)
            unscored = [
                record
                for key, record in sorted(latest(existing).items())
                if key[0] in arms and unscored_record(record)
            ]
            print(
                f"pass {attempt} on {model} at {at}: {len(pending)} runs to do, "
                f"{len(unscored)} unscored cells to score again",
                file=sys.stderr,
            )
            if not pending and not unscored:
                break
            # Every entry finishes before the pass ends, whichever one raised, so no
            # sibling is left running when `stated_scope` closes; the first raise
            # then ends the run.
            outcomes = await asyncio.gather(
                *(one(triple, i, len(pending)) for i, triple in enumerate(pending, start=1)),
                *(rescore(record, i, len(unscored)) for i, record in enumerate(unscored, start=1)),
                return_exceptions=True,
            )
            if raised := [o for o in outcomes if isinstance(o, BaseException)]:
                raise raised[0]
    finally:
        if stated_scope is not None:
            await stated_scope.aclose()
    wanted = set(plan_triples(tasks, arms, args.reps, done=set()))
    chosen = latest(read_records([records_path])) if records_path.exists() else {}
    return sum(record["status"] == "error" for key, record in chosen.items() if key in wanted)


def stored_baseline(args: argparse.Namespace, client: Langfuse | None) -> list[dict[str, Any]]:
    """The stored baseline runs to pair the arm against, none when the baseline runs now:
    those in `--baseline-records`, or in the Langfuse experiment `--baseline-langfuse`
    names, which are kept beside the run as `baseline-records.jsonl`."""
    if args.baseline_records is not None:
        source = str(args.baseline_records)
        records = read_records([args.baseline_records])
    elif args.baseline_langfuse is not None:
        assert client is not None
        source = f"Langfuse's {args.baseline_langfuse}"
        records = langfuse_store.pull(client, args.baseline_langfuse)
        write_records(args.out / "baseline-records.jsonl", records)
    else:
        return []
    if not (kept := [r for r in records if r["arm"] == args.baseline]):
        raise SystemExit(f"{source} holds no {args.baseline} runs")
    return kept


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=sorted(ARMS), help="the arm to set against the baseline")
    parser.add_argument("--baseline", default="baseline", choices=sorted(ARMS))
    stored = parser.add_mutually_exclusive_group()
    stored.add_argument(
        "--baseline-records",
        type=Path,
        help="pair against this stored run's baseline records instead of running it",
    )
    stored.add_argument(
        "--baseline-langfuse",
        metavar="NAME",
        help="pair against the baseline runs pushed to Langfuse as this experiment",
    )
    parser.add_argument("--push", action="store_true", help="push the run to Langfuse at the end")
    parser.add_argument("--reps", type=int, default=3, help="repetitions per task and arm")
    parser.add_argument("--concurrency", type=int, default=4, help="entries in flight at once")
    parser.add_argument("--only", help="comma-separated task ids; default every task")
    parser.add_argument("--out", type=Path, help="run directory; reuse one to resume it")
    parser.add_argument("--run-timeout", type=float, default=300.0, help="seconds per entry")
    parser.add_argument("--passes", type=int, default=3, help="passes; each retries errors")
    parser.add_argument(
        "--live",
        action="store_true",
        help="read and run on deployed dev through `just apis-proxy`, and score results",
    )
    parser.add_argument(
        "--recordings",
        type=Path,
        help="a dated set refresh.py made: replay its searches and score on its references",
    )
    parser.add_argument(
        "--stale-recordings",
        action="store_true",
        help="let --live run on recordings or references older than today, named in the digest",
    )
    parser.add_argument(
        "--break",
        dest="break_arm",
        action="store_true",
        help="control: throw away the arm's output, so the summary must show it failing",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    quiet_logs()
    every_task = load_every_task()
    tasks = every_task
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [task for task in tasks if task.id in wanted]
        if missing := wanted - {task.id for task in tasks}:
            raise SystemExit(f"unknown task ids {sorted(missing)}")
    stored = args.baseline_records is not None or args.baseline_langfuse is not None
    if stored and args.arm == args.baseline:
        raise SystemExit(
            f"--baseline-records and --baseline-langfuse pair the arm against stored "
            f"{args.baseline} runs, so the arm needs another name: run baseline-replica"
        )
    # One invocation runs every arm a decision reads, so `decide.py` takes one directory.
    arms = [args.arm] if stored else list(dict.fromkeys([args.arm, args.baseline, REPLICA]))
    if args.break_arm and args.arm == args.baseline:
        raise SystemExit("--break breaks the arm set against the baseline, so name another arm")
    if (args.recordings is not None or args.stale_recordings) and not args.live:
        raise SystemExit(
            "--recordings and --stale-recordings serve --live: a refreshed set holds the "
            "searches alone, and a recorded run needs every answer the committed set holds"
        )
    recorded = RecordingSet.of(args.recordings, stale=args.stale_recordings)
    if args.live:
        check_fresh(tasks, recorded, on=today())
    if args.out is None:
        stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
        args.out = RESULTS_DIR / f"{stamp}-{args.arm}"
    args.out.mkdir(parents=True, exist_ok=True)
    client = langfuse_store.connect() if args.push or args.baseline_langfuse else None
    baseline = stored_baseline(args, client)
    try:
        errors = asyncio.run(
            run_all(
                args,
                tasks,
                arms,
                broken_arm=args.arm if args.break_arm else None,
                live=args.live,
                recorded=recorded,
            )
        )
    except ScoringError as exc:
        print(
            f"{exc}\nthe records written so far stand; rerun with --out {args.out}", file=sys.stderr
        )
        return 1
    ran = read_records([args.out / "records.jsonl"])
    records = ran + baseline
    summary = write_summary(args.out, records, tasks, arm=args.arm, baseline=args.baseline)
    print(summary)
    if client is not None and args.push:
        for name in langfuse_store.push(client, args.out, tasks=every_task):
            print(f"pushed {name}", file=sys.stderr)
    if errors:
        print(f"{errors} runs ended in an error; rerun with --out {args.out}", file=sys.stderr)
    unscored = scored_cells(ran, arms).with_reason(UNSCORED)
    if unscored:
        print(
            f"{len(unscored)} cells are unscored, such as {unscored[0]}: dev failed a stage on "
            f"each attempt (`decide.py` refuses them); rerun with --out {args.out}",
            file=sys.stderr,
        )
    return 1 if errors or unscored else 0


if __name__ == "__main__":
    sys.exit(main())
