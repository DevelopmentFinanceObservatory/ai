"""Record what data-mcp answers for each task: its searches and the skills they name.

Runs data-mcp in process (`data_mcp.server.mcp`) against the apis service at `DFO_APIS_URL`,
so that platform has to be reachable. Each task's searches go through the
orchestrator's own `search` tool, as `entry.orchestrator_state` replays them, so the
recording holds exactly the calls a replay makes. Then every skill a search names, and
`dfo-faq`, is read with each file it lists, page by page, and each first-year read
`propose_plan` can make for a dataset the planner is shown
(`harness.agents.planner.submit.chain.first_year_reads`). Then every call `propose_plan` makes while
it admits each of the task's payloads, the re-draft of each plan-change amendment of it
(`entry.plan_changes_on`), and the lowering of each one's draft (`drafted`), such as dfo-apis'
route 5 edit that mints a `whole_of` total and the route 4 describe of it. Last, every call production's translation makes for each of those payloads: the
search `discover_source` sends for each dataset requirement, with its warnings, each
definition it resolves or describes, each entity name it resolves, and each code node
it reads to climb a breakdown's named codes up their hierarchy.

    just eval-planner-entry-record                   # tasks with no recording, a stale one,
                                                     # or one lacking a first-year read, a
                                                     # call a proposal makes, or a call its
                                                     # translation makes
    just eval-planner-entry-record --all             # every task again
    just eval-planner-entry-record --only share-health-oda-kenya

A task whose search answers an error, or whose `plan` call is refused, is not recorded.
A recording is data the eval replays as it stands, so record again only to take in a
change to search or the skills, and run the baseline again after.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import datetime
import sys
from collections.abc import AsyncGenerator, Mapping, Sequence
from typing import Any, cast

import httpx2
from common.mcp.meta_keys import (
    SEARCH_ANSWER_META_KEY,
    SEARCH_CONTEXT_META_KEY,
    SEARCH_SKILL_DESCRIPTIONS_META_KEY,
)
from data_mcp.search.tool import SearchContext
from data_mcp.server import mcp
from data_mcp.settings import Settings as DataSettings
from fastmcp import Client
from harness.agents.planner.carried import proposal_arguments
from harness.agents.planner.draft.lower import lower
from harness.agents.planner.draft.model import DraftError, InexpressibleError, Readings
from harness.agents.planner.draft.project import project
from harness.agents.planner.reads.source_reads import read_full_history
from harness.agents.planner.submit.chain import Proposal, first_year_reads
from harness.agents.planner.submit.pins import COMBINE_OPTION
from harness.pipeline.contracts import ResolverError
from harness.pipeline.surface.skills import DFO_FAQ_SKILL_ID
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSchema
from harness.plan.search.dataset_definition import PartRecords
from harness.plan.state.slot import SessionState
from harness.settings import Settings
from mcp.types import TextContent

from evals.planner_entry.entry import (
    LiveApisCall,
    RecordedResolver,
    RecordedSurface,
    TaskStateError,
    TranslationCalls,
    orchestrator_state,
    quiet_logs,
    search_context_meta,
    search_digest,
    surface_key,
)
from evals.planner_entry.recordings import (
    RECORDING_SCHEMA,
    RecordingMismatchError,
    Task,
    load_recording,
    load_tasks,
    plan_changes_on,
    save_recording,
    stray_recordings,
)
from evals.planner_entry.validate import (
    Payload,
    accepted_run,
    served_state,
    task_payloads,
    tool_schemas,
)


class RecordingResolver:
    """The orchestrator's `Resolver` over in-process data-mcp, keeping every call and
    answer. Its arguments are the ones `harness.studio.clients.resolver.McpResolver` sends,
    and its digest is the one that resolver returns (`entry.search_digest`): the route 6
    and route 7 reads it makes are made through `live_apis` and kept with the call under
    `apis`, by `entry.apis_key`, where `entry.RecordedResolver` answers them."""

    def __init__(self, client: Any, *, live_apis: LiveApisCall) -> None:
        self._client = client
        self._live_apis = live_apis
        self.calls: list[dict[str, Any]] = []
        self.skills: list[str] = []

    async def __call__(
        self,
        *,
        parts: list[dict[str, Any]],
        context: SearchContext | None = None,
        held: PartRecords | None = None,
    ) -> dict[str, Any]:
        meta = search_context_meta(context)
        result = await self._client.call_tool(
            "search",
            {"parts": parts},
            raise_on_error=False,
            meta={SEARCH_CONTEXT_META_KEY: meta} if meta is not None else None,
        )
        if result.is_error:
            # The search tool answers this as an error, and the task is not recorded.
            refusal = dict(result.structured_content or {})
            raise ResolverError(f"search refused: {refusal}", refusal=refusal)
        answer = (result.meta or {}).get(SEARCH_ANSWER_META_KEY)
        if not isinstance(answer, dict):
            raise RuntimeError(f"search answered no answer for parts {parts!r}")
        sent = (result.meta or {}).get(SEARCH_SKILL_DESCRIPTIONS_META_KEY)
        descriptions = dict(sent) if isinstance(sent, dict) else {}
        call: dict[str, Any] = {
            "parts": parts,
            **({"context": meta} if meta is not None else {}),
            "answer": answer,
            **({"skill_descriptions": descriptions} if descriptions else {}),
        }
        self.calls.append(call)
        reads = RecordedSurface({}, live_apis=self._live_apis)
        digest = await search_digest(
            answer, skill_descriptions=descriptions, request_parts=parts, held=held, reads=reads
        )
        if reads.failures:
            raise RuntimeError(f"search {parts!r}: dataset read {reads.failures[0]}")
        if reads.added:
            call["apis"] = reads.added
        self.skills += [skill["id"] for skill in digest.get("skills") or []]
        return digest


def _result(result: Any) -> dict[str, Any]:
    """A tool result as `harness.pipeline.surface.parent.ParentSurface` hands it on,
    without `_meta`."""
    structured = result.structured_content
    return {
        "is_error": result.is_error,
        "structured_content": dict(structured) if isinstance(structured, Mapping) else None,
        "text": "\n".join(block.text for block in result.content if isinstance(block, TextContent)),
    }


def _call_result(result: Any) -> dict[str, Any]:
    """A tool result as `harness.pipeline.surface.parent.ParentSurface` hands it on,
    `_meta` included, where `search` puts the answer `discover_source` reads."""
    return {**_result(result), "meta": dict(result.meta) if result.meta else None}


async def _skill_results(client: Any, skill_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Each skill, and every page of `SKILL.md` and of each file it lists, by the key
    `entry.RecordedSurface` looks it up under: `get_skill` for a skill's first page,
    `get_skill_file` for a file, which it maps the planner's `get_skill` calls with a
    `path` onto. Both are read with data-mcp's `get_skill`."""
    results: dict[str, dict[str, Any]] = {}
    for skill_id in dict.fromkeys(skill_ids):
        arguments: dict[str, Any] = {"skill_id": skill_id}
        skill = _result(await client.call_tool("get_skill", arguments, raise_on_error=False))
        results[surface_key("get_skill", arguments)] = skill
        listed = (skill["structured_content"] or {}).get("resources") or []
        prefix = f"skill://{skill_id}/"
        paths = [
            "SKILL.md",
            *(
                item["uri"].removeprefix(prefix)
                for item in listed
                if isinstance(item, Mapping) and str(item.get("uri", "")).startswith(prefix)
            ),
        ]
        for path in dict.fromkeys(paths):
            page: dict[str, Any] | None = {"skill_id": skill_id, "path": path, "offset": 0}
            while page is not None:
                answer = _result(await client.call_tool("get_skill", page, raise_on_error=False))
                results[surface_key("get_skill_file", page)] = answer
                content = answer["structured_content"] or {}
                following = content.get("next_offset")
                page = (
                    {**page, "offset": following, "digest": content.get("digest")}
                    if isinstance(following, int) and not answer["is_error"]
                    else None
                )
    return results


# How long a first-year read may take while recording. Production allows
# `harness.agents.planner.reads.source_reads.FIRST_YEAR_READ_DEADLINE_SECONDS`. A replay answers at
# once, so a recording keeps whatever Search answers, however long it takes.
RECORDING_READ_SECONDS = 180.0


class _RecordingSurface:
    """The planner's `ToolSurface` over in-process data-mcp: a call `held` answers is
    answered from it, and any other is made live and kept in `results`, by the key
    `entry.RecordedSurface` looks it up under."""

    def __init__(self, client: Any, held: Mapping[str, Mapping[str, Any]]) -> None:
        self._client = client
        self._held = held
        self.results: dict[str, dict[str, Any]] = {}

    async def list_tools(self) -> list[ToolSchema]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        key = surface_key(op, arguments)
        if key not in self._held:
            answer = await self._client.call_tool(op, dict(arguments), raise_on_error=False)
            self.results[key] = _result(answer)
        return ToolCallResult.model_validate(self._held.get(key) or self.results[key])


async def _first_year_results(
    client: Any, task: Task, recording: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """The answers to each first-year read an entry over `recording` can make that the
    recording does not hold, read now. The served planner's entry, scripted to draft
    nothing, leaves the datasets its brief showed the planner in its state
    (`validate.served_state`), and those are read."""
    shown = await served_state(task, recording)
    surface = _RecordingSurface(client, recording["tools"])
    for spec_id in first_year_reads(cast(SessionState, shown.state)):
        await read_full_history(surface, spec_id, deadline_s=RECORDING_READ_SECONDS)
    return surface.results


def proposed(task: Task) -> list[tuple[Task, Payload]]:
    """Each plan an entry over `task`'s recording proposes, with the task it is proposed
    in: `task`'s own payloads, then each plan-change re-draft on it."""
    return [
        (proposer, payload)
        for proposer in (task, *plan_changes_on(task))
        for payload in task_payloads(proposer)
    ]


async def drafted(
    task: Task, recording: Mapping[str, Any], *, surface: RecordedSurface | None = None
) -> list[tuple[Task, Payload]]:
    """Each plan `proposed(task)` names as the served planner sends it: the lowering
    of the draft it projects to (`harness.agents.planner.draft.project.project`), over
    the readings its entry over `recording` admits it on, where that lowering states
    another payload. A lowering states each pinned read's parties by its reading's
    labels, "Africa (DAC)" where the task says "Africa", so its translation resolves
    other names. A plan the draft cannot state, or one its entry does not admit,
    names none. With `surface`, the entries' calls go to it."""
    found: list[tuple[Task, Payload]] = []
    for proposer, payload in proposed(task):
        run = await accepted_run(proposer, recording, payload, surface=surface)
        if run.plan is None:
            continue
        picks = {"combine": COMBINE_OPTION} if payload.refusal else {}
        readings = Readings.from_state(run.state, picks=picks)
        try:
            body = proposal_arguments(lower(project(Proposal(**payload.body), readings), readings))
        except (DraftError, InexpressibleError):
            continue
        if body != dict(payload.body):
            found.append(
                (
                    proposer,
                    dataclasses.replace(payload, label=f"{payload.label} drafted", body=body),
                )
            )
    return found


class ProposalRecordError(RuntimeError):
    """A live proposal that would leave its recording short. The task is not saved."""


async def _proposal_calls(
    client: Any,
    task: Task,
    recording: Mapping[str, Any],
    *,
    wall_s: float,
    live_apis: LiveApisCall | None = None,
) -> dict[str, dict[str, Any]]:
    """The answers to each call `propose_plan` makes while it admits each of `task`'s
    payloads that the recording's `tools` do not hold, made live, by the key
    `entry.RecordedSurface` looks each up under, such as dfo-apis' route 5 edit
    `compile_whole` posts for a `whole_of` and the route 4 describe of the dataset it
    stores (`entry.apis_key`). A dfo-apis exchange is made through `live_apis`, by default
    at `DFO_APIS_URL`. Each entry may take `wall_s`.

    Raises:
        ProposalRecordError: If an entry errored, ran out of time or accepted no
            proposal, a live call raised or was refused for now, or a replay over the
            recording with these answers still misses a call. The message names the
            payload and the call.
    """

    async def live(op: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        # `_meta` included: `resolve_definition` answers its envelope there.
        return _call_result(await client.call_tool(op, dict(arguments), raise_on_error=False))

    if live_apis is not None:
        surface = RecordedSurface(recording["tools"], live=live, live_apis=live_apis)
        return await _proposals_recorded(task, recording, surface, wall_s=wall_s)
    async with at_apis(wall_s) as apis:
        surface = RecordedSurface(recording["tools"], live=live, live_apis=apis)
        return await _proposals_recorded(task, recording, surface, wall_s=wall_s)


@contextlib.asynccontextmanager
async def at_apis(wall_s: float, *, base_url: str | None = None) -> AsyncGenerator[LiveApisCall]:
    """A `LiveApisCall` to dfo-apis at `base_url`, by default `DFO_APIS_URL`, each
    exchange bounded by `wall_s`."""
    async with httpx2.AsyncClient(
        base_url=base_url or DataSettings().dfo_apis_url, timeout=wall_s
    ) as apis:

        async def exchange(method: str, path: str, body: Any) -> dict[str, Any]:
            answer = await apis.request(method, path, json=body)
            return {
                "status": answer.status_code,
                "body": answer.json() if answer.content else None,
                "location": answer.headers.get("location"),
            }

        yield exchange


async def _proposals_recorded(
    task: Task, recording: Mapping[str, Any], surface: RecordedSurface, *, wall_s: float
) -> dict[str, dict[str, Any]]:
    """`_proposal_calls` over `surface`, which makes live each call the recording lacks."""
    payloads = proposed(task)
    payloads += await drafted(task, recording, surface=surface)
    for proposer, payload in payloads:
        run = await accepted_run(proposer, recording, payload, timeout_s=wall_s, surface=surface)
        if run.timed_out:
            raise ProposalRecordError(f"{payload.label}: ran past {wall_s:g} s")
        if surface.failures:
            raise ProposalRecordError(f"{payload.label}: {surface.failures[0]}")
        if run.error is not None:
            raise ProposalRecordError(f"{payload.label}: {run.error.splitlines()[0]}")
        if run.plan is None:
            raise ProposalRecordError(f"{payload.label}: no proposal was accepted")
    replayed = {**recording, "tools": {**recording["tools"], **surface.added}}
    for proposer, payload in payloads:
        run = await accepted_run(proposer, replayed, payload)
        if run.surface_misses:
            raise ProposalRecordError(
                f"{payload.label}: a replay misses {run.surface_misses[0]}, which the live "
                "proposal never asked"
            )
    return surface.added


class TranslationRecordError(RuntimeError):
    """A live translation that would leave its recording short: the task is not saved."""


async def _translation_calls(
    client: Any, task: Task, recording: Mapping[str, Any], *, wall_s: float
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Every call the translation of each of `task`'s payloads makes, as the recording's
    `translation` holds them, and each dfo-apis exchange it makes that the recording's
    `tools` lack, such as the route 6 read of a dataset discovery found, by the key
    `entry.RecordedSurface` looks it up under: answered from `recording` where it holds
    the call under the same arguments, and made now otherwise. Calls no payload makes
    are left out. Each entry may take `wall_s`, a served request's wall-clock bound.

    Raises:
        TranslationRecordError: If an entry errored or ran out of time, a live call
            raised or was refused for now (`TranslationCalls.failures`), or a replay
            of what was kept still misses a call, such as one the entry's time left
            unissued. The message names the payload and the call.
    """

    async def live(op: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        return _call_result(await client.call_tool(op, dict(arguments), raise_on_error=False))

    schemas = await tool_schemas()
    calls = TranslationCalls(recording.get("translation") or {}, schemas=schemas, live=live)
    payloads = [*proposed(task), *await drafted(task, recording)]
    async with at_apis(wall_s) as apis:
        surface = RecordedSurface(recording["tools"], live_apis=apis)
        for proposer, payload in payloads:
            run = await accepted_run(
                proposer, recording, payload, calls, timeout_s=wall_s, surface=surface
            )
            if run.timed_out:
                raise TranslationRecordError(f"{payload.label}: ran past {wall_s:g} s")
            if failures := [*calls.failures, *surface.failures]:
                raise TranslationRecordError(f"{payload.label}: {failures[0]}")
            if run.error is not None:
                raise TranslationRecordError(f"{payload.label}: {run.error.splitlines()[0]}")
        kept = calls.kept()
        # A live search's digest reads its datasets' definitions in data-mcp, which a
        # replay reads through the process's dfo-apis client: those exchanges are made now.
        filling = RecordedSurface({**recording["tools"], **surface.added}, live_apis=apis)
        for proposer, payload in payloads:
            await accepted_run(
                proposer,
                recording,
                payload,
                TranslationCalls(kept, schemas=schemas),
                timeout_s=wall_s,
                surface=filling,
            )
            if filling.failures:
                raise TranslationRecordError(f"{payload.label}: {filling.failures[0]}")
    read = {**surface.added, **filling.added}
    replay = TranslationCalls(kept, schemas=schemas)
    replayed = {**recording, "tools": {**recording["tools"], **read}}
    for proposer, payload in payloads:
        run = await accepted_run(proposer, replayed, payload, replay)
        if replay.misses or run.surface_misses:
            missed = [*replay.misses, *run.surface_misses][0]
            raise TranslationRecordError(
                f"{payload.label}: a replay misses {missed}, which the live translation never asked"
            )
    return kept, read


async def record_task(client: Any, task: Task) -> dict[str, Any]:
    """`task`'s recording: its searches' route 4 answers, every skill they name, each
    first-year read the planner can make, every call its payloads' proposals make, and
    every call their translations make."""
    wall_s = Settings().turn_wall_s
    async with at_apis(wall_s) as apis:
        resolver = RecordingResolver(client, live_apis=apis)
        await orchestrator_state(task, resolver)
    recording = {
        "schema": RECORDING_SCHEMA,
        "task": task.id,
        "recorded_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "dfo_apis_url": DataSettings().dfo_apis_url,
        "searches": resolver.calls,
        # The planner's `get_skill` declaration names `dfo-faq` whatever the readings say.
        "tools": await _skill_results(client, [*resolver.skills, DFO_FAQ_SKILL_ID]),
    }
    recording["tools"] |= await _first_year_results(client, task, recording)
    recording["tools"] |= await _proposal_calls(client, task, recording, wall_s=wall_s)
    recording["translation"], read = await _translation_calls(
        client, task, recording, wall_s=wall_s
    )
    recording["tools"] |= read
    return recording


async def _replaying(task: Task) -> dict[str, Any] | None:
    """`task`'s recording when its searches still replay against it, else `None`."""
    try:
        recording = load_recording(task.id)
        resolver = RecordedResolver(recording["searches"])
        await orchestrator_state(task, resolver)
    except (FileNotFoundError, RecordingMismatchError, TaskStateError):
        return None
    return recording if resolver.left() == 0 else None


async def main_async(args: argparse.Namespace) -> int:
    tasks = load_tasks()
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [task for task in tasks if task.id in wanted]
        if missing := wanted - {task.id for task in tasks}:
            raise SystemExit(f"unknown task ids {sorted(missing)}")
    quiet_logs()
    failed = 0
    gate = asyncio.Semaphore(args.concurrency)

    async def one(client: Any, task: Task) -> None:
        nonlocal failed
        async with gate:
            held = None if args.all else await _replaying(task)
            try:
                if held is not None:
                    wall_s = Settings().turn_wall_s
                    added = await _first_year_results(client, task, held)
                    held = {**held, "tools": held["tools"] | added}
                    proposed = await _proposal_calls(client, task, held, wall_s=wall_s)
                    held = {**held, "tools": held["tools"] | proposed}
                    translation, read = await _translation_calls(client, task, held, wall_s=wall_s)
                    held = {**held, "tools": held["tools"] | read}
                    if added or proposed or read or translation != held.get("translation"):
                        save_recording(task.id, {**held, "translation": translation})
                        print(
                            f"ok   {task.id}: first-year reads {len(added)}, proposal calls "
                            f"{len(proposed)}, translation calls {len(translation['calls'])}",
                            file=sys.stderr,
                        )
                    return
                recording = await record_task(client, task)
            except Exception as exc:
                failed += 1
                print(f"FAIL {task.id}: {type(exc).__name__}: {exc}", file=sys.stderr)
                return
        save_recording(task.id, recording)
        statuses = [
            part.get("status")
            for call in recording["searches"]
            for part in (call.get("answer") or {}).get("parts") or []
        ]
        print(
            f"ok   {task.id}: searches {len(recording['searches'])} {statuses}, "
            f"tool answers {len(recording['tools'])}",
            file=sys.stderr,
        )

    async with Client(mcp) as client:
        await asyncio.gather(*(one(client, task) for task in tasks))
    for path in stray_recordings({task.id for task in load_tasks()}):
        path.unlink()
        print(f"removed {path.parent.name}/{path.name}, which no task records", file=sys.stderr)
    print(f"{len(tasks)} tasks: {failed} failed", file=sys.stderr)
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="comma-separated task ids")
    parser.add_argument("--all", action="store_true", help="record every task again")
    parser.add_argument("--concurrency", type=int, default=4, help="tasks recorded at once")
    args = parser.parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
