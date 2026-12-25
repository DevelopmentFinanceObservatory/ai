"""What a planner entry reads, from a task and its recording, and the record of a run.

A task (`task.json` in its case folder, `recordings.CASES_DIR`) states a user's
question, the searches the orchestrator ran for it, and the brief and asks its `plan`
tool handed over. Its recording (`recording.json` beside it) holds what data-mcp
answered: each search's route 4 answer, and the answers to each skill a planner may load,
stored in the case's `answers/`, and under `translation` every call the translation of
each of the task's payloads makes. An entry replays them through production code:

- the orchestrator's own `search` tool (`harness.tools`) reads each
  recorded answer through `recorded_answer_digest`, Studio's digest, its route 6 and
  route 7 reads answered from the search's recorded `apis` exchanges (`search_digest`),
  and stores the readings, spec blocks and
  warnings as a served turn does (`harness.turn.slots.searches.store_search`), and its `plan`
  tool checks the asks and records the hand-off (`orchestrator_state`);
- the planner's tool calls read the recording through `RecordedSurface`, and
  production's translation (`harness.agents.planner.translate.tool.build_translate`) reads it
  through `TranslationCalls`, its calls to data-mcp and the graph's resolve door answered from
  the recording;
- the planner's model calls go through a google-genai client the eval wraps
  (`Probe.client`), where it notes each request and answer and applies an arm's
  edits (`RequestEdit`).

An arm runs its planner through an `Entry`, which takes the task, its recording and an
`EntrySurface` and returns an `EntryRun`: the planner's output, whether translation
compiled it, the workflow, and its cost. The served planner's entry is
`minimal_entry.minimal_entry`, which every arm runs unless it names another, and
`entry_record` writes any arm's run.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, cast

import httpx2
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import record_lookup_swapped
from data_mcp.search.tool import SearchContext
from data_mcp.skills.client import name_get_skill_in_call_lines
from data_mcp.upstream import resolution
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_wire import NodesResponse
from data_mcp.upstream.nodes import NodeOutcome
from harness.agents.models.gemini_agent import RecordingState
from harness.agents.planner.call import PlannerCall
from harness.agents.planner.reads.source_reads import read_full_history
from harness.agents.planner.submit.chain import first_year_reads
from harness.agents.planner.translate.tool import build_translate
from harness.cards.units.offer import served_unit
from harness.cards.units.price_decisions import decided
from harness.pipeline.answer_digest import recorded_answer_digest
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.context import current_user_message
from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
)
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.definitions import graph_describe, graph_resolve
from harness.plan.model.plan import Plan
from harness.plan.search.dataset_definition import PartRecords
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import current_recorded_identity
from harness.plan.state.slot import SessionState
from harness.settings import Settings
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import HANDED_OFF, OrchestratorCall
from harness.tools.search import Resolver
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.conversation.state import ConversationState
from harness.turn.slots.keys import ORCHESTRATOR_SPECS_KEY
from harness.turn.slots.units import decide_price, price_keys
from testkit.stub_transport import StubTransport

from evals.planner_entry.house_policy import plan_sources, workflow_spec_ids
from evals.planner_entry.recordings import RecordingMismatchError, Task
from evals.planner_entry.run_types import EntryRun, EntrySurface, TranslationSurface


def eval_module(name: str) -> ModuleType:
    """The eval's module `name` (`evals.planner_entry.<name>`). A module that imports
    another only when it runs, such as an arm's entry, reads it here."""
    return importlib.import_module(f"evals.planner_entry.{name}")


# The refusal `propose_plan` answers a plan reducing across years for an ask not marked
# `across_years`.
PERIOD_REFUSAL = ProblemCode.PERIOD_REDUCTION_UNSTATED.value


# --- Translation replay --------------------------------------------------------------

type LiveCall = Callable[[str, Mapping[str, object]], Awaitable[dict[str, Any]]]
# One dfo-apis exchange made live (`record.py`): the method, the path with its query,
# and the JSON body sent, `None` for none; answered with what a recording keeps of the
# response (`RecordedSurface.apis_exchange`).
type LiveApisCall = Callable[[str, str, Any], Awaitable[dict[str, Any]]]

# The tool name a recording files a dfo-apis exchange under (`apis_key`).
APIS_EXCHANGE = "dfo-apis"


def apis_key(method: str, path: str, body: Any) -> str:
    """The key a recording files one dfo-apis exchange under: `method` and `path`, its
    query included, then the JSON body sent (`surface_key`)."""
    return surface_key(f"{APIS_EXCHANGE} {method} {path}", {"body": body})


def _apis_keepable(answer: Mapping[str, Any]) -> bool:
    """Whether a recording keeps `answer`, a dfo-apis response: anything but a refusal
    to retry later, a `5xx` or a `/v2` problem whose `action` is `retry`."""
    body = answer.get("body")
    return answer["status"] < 500 and not (isinstance(body, dict) and body.get("action") == "retry")


# The `/v2` problem a dfo-apis exchange the recording lacks is answered with: retry
# later, as an apis that did not answer is.
_APIS_UNRECORDED = {
    "type": "about:blank",
    "title": "Not recorded",
    "status": 503,
    "code": "upstream_unavailable",
    "action": "retry",
    "detail": "the recording holds no answer for this dfo-apis exchange",
}


async def _live_answer(
    live: LiveCall,
    op: str,
    arguments: Mapping[str, object],
    *,
    key: str,
    failures: list[str],
) -> dict[str, Any]:
    """`live`'s answer to one call filed under `key`. A call that raised (the raise
    propagates) and an answer `_keepable` rejects are listed in `failures`."""
    try:
        answer = await live(op, arguments)
    except BaseException as exc:
        failures.append(f"{key}: {type(exc).__name__}: {exc}")
        raise
    if not _keepable(answer):
        failures.append(f"{key}: refused for now: {answer['structured_content']}")
    return answer


def _keepable(answer: Mapping[str, Any]) -> bool:
    """Whether a recording keeps `answer`: anything but a refusal to retry later."""
    return not (
        answer["is_error"]
        and (answer["structured_content"] or {}).get("retry_mode") == "retry_after_delay"
    )


class TranslationCalls:
    """The `ToolSurface`, resolve door and node door production's translation reads,
    answered from `held`, a recording's `translation`: tool answers under `calls`, by
    `surface_key`, each name the resolve door was asked under `resolved`, the graph
    entity it resolved to or `None`, and each dcid the node door was asked under
    `nodes`, the envelope it answered.

    A call `held` lacks is answered as an unreachable server is and listed in `misses`,
    so a payload whose translation asks anything its recording does not hold
    fails. With `live` (`record.py`), it is made instead: a tool call through `live`, a
    name through the graph's own door
    (`harness.pipeline.translation.discovery.definitions.graph_resolve`), a dcid through its node
    door (`harness.pipeline.translation.discovery.definitions.graph_describe`), and kept. A live
    call that raised, or answered a refusal to retry later (`retry_mode: retry_after_delay`), is
    kept out and listed in `failures`. `kept` is what a recording of the calls made so far holds.
    The tools listed are `schemas`, the real servers' own.
    """

    def __init__(
        self,
        held: Mapping[str, Any],
        *,
        schemas: Sequence[ToolSchema],
        live: LiveCall | None = None,
    ) -> None:
        self._calls: dict[str, Any] = dict(held.get("calls") or {})
        self._resolved: dict[str, Any] = dict(held.get("resolved") or {})
        self._nodes: dict[str, Any] = dict(held.get("nodes") or {})
        self._dcids: set[str] = set()
        self._schemas = list(schemas)
        self._live = live
        self._used: set[str] = set()
        self._names: set[str] = set()
        self.misses: list[str] = []
        self.failures: list[str] = []

    async def list_tools(self) -> list[ToolSchema]:
        return self._schemas

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        key = surface_key(op, arguments)
        if key in self._calls:
            self._used.add(key)
            return ToolCallResult.model_validate(self._calls[key])
        if self._live is None:
            self.misses.append(key)
            raise ToolSurfaceUnavailableError(
                f"the recording holds no answer for {key}", retryable=False
            )
        answer = await _live_answer(self._live, op, arguments, key=key, failures=self.failures)
        if _keepable(answer):
            self._calls[key] = answer
            self._used.add(key)
        return ToolCallResult.model_validate(answer)

    async def resolve_entities(
        self, scope: Mapping[str, Sequence[str]]
    ) -> dict[str, dict[str, resolution.ResolutionOutcome]]:
        """The graph's resolve door over the recorded names. The translation reads only
        whether a name resolved to one entity, and to which."""
        names = list(dict.fromkeys(name.strip() for names in scope.values() for name in names))
        missing = [name for name in names if name not in self._resolved]
        if missing and self._live is None:
            self.misses += [f"resolve {name}" for name in missing]
            raise UpstreamError(status=None, code=None, detail="the recording holds no resolve")
        if missing:
            try:
                found = (await graph_resolve({"names": missing}))["names"]
            except BaseException as exc:
                self.failures.append(f"resolve {missing}: {type(exc).__name__}: {exc}")
                raise
            self._resolved |= {
                name: dataclasses.asdict(outcome)
                if isinstance(outcome, resolution.ResolvedEntity)
                else None
                for name, outcome in found.items()
            }
        self._names |= set(names)
        return {
            role: {name: _outcome(self._resolved[name.strip()]) for name in role_names}
            for role, role_names in scope.items()
        }

    async def describe_nodes(self, dcids: Sequence[str]) -> dict[str, NodeOutcome]:
        """The graph's node door over the recorded envelopes, as
        `data_mcp.upstream.nodes.describe_nodes` answers them."""
        asked = list(dict.fromkeys(dcids))
        missing = [dcid for dcid in asked if dcid not in self._nodes]
        if missing and self._live is None:
            self.misses += [f"node {dcid}" for dcid in missing]
            raise UpstreamError(status=None, code=None, detail="the recording holds no node")
        if missing:
            try:
                found = await graph_describe(missing)
            except BaseException as exc:
                self.failures.append(f"node {missing}: {type(exc).__name__}: {exc}")
                raise
            self._nodes |= {
                dcid: found[dcid].model_dump(mode="json", by_alias=True) for dcid in missing
            }
        self._dcids |= set(asked)
        entries = NodesResponse.model_validate({"nodes": [self._nodes[dcid] for dcid in asked]})
        return dict(zip(asked, entries.nodes, strict=True))

    def kept(self) -> dict[str, Any]:
        """The calls, names and dcids asked so far, as a recording's `translation` holds
        them."""
        return {
            "calls": {key: self._calls[key] for key in sorted(self._used)},
            "resolved": {name: self._resolved[name] for name in sorted(self._names)},
            "nodes": {dcid: self._nodes[dcid] for dcid in sorted(self._dcids)},
        }

    def unasked(self) -> list[str]:
        """What `held` records that no call asked for so far."""
        return (
            sorted(set(self._calls) - self._used)
            + [f"resolve {name}" for name in sorted(set(self._resolved) - self._names)]
            + [f"node {dcid}" for dcid in sorted(set(self._nodes) - self._dcids)]
        )


def _outcome(recorded: Mapping[str, Any] | None) -> resolution.ResolutionOutcome:
    return (
        resolution.NotFound(near_matches=[])
        if recorded is None
        else resolution.ResolvedEntity(**recorded)
    )


async def no_anchor_read(workflow: Any, plan: Plan, *, surface: Any, held: Any) -> None:
    """The newest-year read a replayed translation makes: none. That read reads the
    data, which no recording holds, so it is skipped, as production skips it when the
    entry has no time left for it."""
    del workflow, plan, surface, held


class TaskStateError(RuntimeError):
    """The orchestrator's own tools refused a task's search or hand-off."""


def search_context_meta(context: SearchContext | None) -> dict[str, Any] | None:
    """The `_meta` a search carries for `context`, as `harness.studio.clients.resolver.McpResolver`
    sends it, or `None` when `context` states nothing Search reads
    (`data_mcp.search.tool.to_wire_request`): no user message and no carried
    entries send the same request as no context."""
    if context is None or (context.user_message is None and not context.carried_entries):
        return None
    return context.model_dump(mode="json", exclude_none=True)


async def search_digest(
    answer: Mapping[str, Any],
    *,
    skill_descriptions: Mapping[str, str],
    request_parts: Sequence[Mapping[str, Any]],
    held: PartRecords | None,
    reads: RecordedSurface,
) -> dict[str, Any]:
    """The digest `harness.studio.clients.resolver.McpResolver` returns for `answer`
    (`recorded_answer_digest`): the route 6 definition and route 7 currencies of each
    definite part's dataset that `held` lacks, read through the dfo-apis client `reads`
    answers (`RecordedSurface.apis`), so a recorder keeps those exchanges and a replay
    answers them from what it kept.

    Raises:
        harness.pipeline.contracts.ResolverError: The answer is `declined`.
    """
    async with reads.apis():
        return await recorded_answer_digest(
            answer,
            skill_descriptions=skill_descriptions,
            request_parts=request_parts,
            held=held,
        )


class RecordedResolver:
    """The orchestrator's `Resolver`, answering each search from a recording, in order.

    A call whose arguments differ from the recorded call's is refused
    (`RecordingMismatchError`), so a task edited after recording cannot replay stale
    answers, as is a call recorded as a version 1 search envelope, which no reader
    digests, and one whose digest reads a dataset's route 6 or route 7 record the call's
    `apis` exchanges do not hold (`search_digest`). A search is compared by its parts and
    context.
    """

    def __init__(self, calls: Sequence[Mapping[str, Any]]) -> None:
        self._calls = list(calls)

    async def __call__(
        self,
        *,
        parts: list[dict[str, Any]],
        context: SearchContext | None = None,
        held: PartRecords | None = None,
    ) -> dict[str, Any]:
        if not self._calls:
            raise RecordingMismatchError(f"no recorded search left for {parts!r}")
        call = self._calls.pop(0)
        asked = {
            "parts": parts,
            "context": search_context_meta(context),
        }
        recorded = {key: call.get(key) for key in asked}
        if asked != recorded:
            raise RecordingMismatchError(f"search {asked} was recorded as {recorded}")
        if "answer" not in call:
            raise RecordingMismatchError(
                f"search {asked} was recorded as a version 1 envelope; record it again"
            )
        reads = RecordedSurface(call.get("apis") or {})
        digest = await search_digest(
            call["answer"],
            skill_descriptions=call.get("skill_descriptions") or {},
            request_parts=parts,
            held=held,
            reads=reads,
        )
        if reads.misses:
            raise RecordingMismatchError(
                f"search {asked} was recorded without its dataset read {reads.misses[0]}; "
                "record it again"
            )
        return digest

    def left(self) -> int:
        return len(self._calls)


def surface_key(tool: str, arguments: Mapping[str, object]) -> str:
    """The key a recording files one tool call's answer under."""
    return f"{tool} {json.dumps(arguments, sort_keys=True, separators=(',', ':'))}"


class RecordedSurface:
    """The planner's `ToolSurface`, answering calls from a recording.

    The planner reaches data-mcp for `get_skill` and for a pinned dataset's first year.
    A recording files a skill's first page under the key `get_skill` and each file's
    pages under the key `get_skill_file`, with the call's arguments after it
    (`surface_key`). A `get_skill` call is looked up under whichever of the two its
    `path` selects, a first page's under its key with no `offset`, and the call lines
    a recorded page prints, which name `get_skill_file`, are rewritten to name
    `get_skill`. A call the recording lacks is answered as an unreachable server is
    (`ToolSurfaceUnavailableError`), which the planner's tool turns into a sentence
    saying the call did not complete, and is listed in `misses`.

    With `live` (`record.py`), a call the recording lacks is made through `live` instead,
    as the op it names with the arguments its key holds, such as the `resolve_definition`
    call `propose_plan` makes to admit a `whole_of`, and kept in `added` under its key. A
    live call that raised, or answered a refusal to retry later, is kept out and listed in
    `failures`.

    The planner reaches dfo-apis too, through the process's dfo-apis client
    (`common.materialisation.records.record_lookup.record_lookup_client`): route 5 for a
    dataset's edit, whole or window, route 4 to describe the dataset it stored, and route 6
    for its definition. `apis` installs a client whose every exchange this surface answers
    (`apis_exchange`), filed under `apis_key` beside the tool calls, and made through
    `live_apis` where the recording lacks it.
    """

    def __init__(
        self,
        results: Mapping[str, Mapping[str, Any]],
        *,
        live: LiveCall | None = None,
        live_apis: LiveApisCall | None = None,
    ) -> None:
        self._results = dict(results)
        self._live = live
        self._live_apis = live_apis
        self.misses: list[str] = []
        self.added: dict[str, dict[str, Any]] = {}
        self.failures: list[str] = []

    async def apis_exchange(self, request: httpx2.Request) -> httpx2.Response:
        """dfo-apis' response to `request` as the recording holds it, made through
        `live_apis` where it holds none. One the recording lacks with no `live_apis` is
        answered as an apis that did not answer is, and listed in `misses`; a live one
        that raised, or answered a refusal to retry later, is kept out and listed in
        `failures`."""
        path = request.url.path + (f"?{request.url.query.decode()}" if request.url.query else "")
        body = json.loads(request.content) if request.content else None
        key = apis_key(request.method, path, body)
        if key not in self._results and self._live_apis is not None:
            try:
                answer = await self._live_apis(request.method, path, body)
            except BaseException as exc:
                self.failures.append(f"{key}: {type(exc).__name__}: {exc}")
                raise
            if not _apis_keepable(answer):
                self.failures.append(f"{key}: refused for now: {answer.get('body')}")
                return _apis_response(answer)
            self._results[key] = self.added[key] = answer
        if key not in self._results:
            self.misses.append(key)
            return httpx2.Response(
                503,
                json=_APIS_UNRECORDED,
                headers={"content-type": "application/problem+json", "retry-after": "1"},
            )
        return _apis_response(self._results[key])

    def apis(self) -> contextlib.AbstractAsyncContextManager[LiveApisClient]:
        """A dfo-apis client answered by `apis_exchange`, which the block's context and the
        tasks it starts read in place of the installed client (`record_lookup_swapped`),
        and which closes on exit."""
        return record_lookup_swapped(
            LiveApisClient(
                base_url="http://apis.recorded",
                transport=StubTransport(self.apis_exchange, apis="http://apis.recorded"),
                max_attempts=1,
            )
        )

    async def list_tools(self) -> list[ToolSchema]:
        return []

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: Any = None,
    ) -> ToolCallResult:
        del on_progress
        name, arguments = op, dict(arguments)
        if name == "get_skill" and "path" in arguments:
            name = "get_skill_file"
            arguments.setdefault("offset", 0)
        elif name == "get_skill" and arguments.get("offset") == 0:
            # A skill's first page, which the recording files without the offset.
            del arguments["offset"]
        key = surface_key(name, arguments)
        if key not in self._results and self._live is not None:
            # Made as data-mcp serves it, `get_skill` for a file's page too, and
            # filed under the key `get_skill_file` (`record._skill_results`).
            answer = await _live_answer(self._live, op, arguments, key=key, failures=self.failures)
            if not _keepable(answer):
                return ToolCallResult.model_validate(answer)
            self._results[key] = self.added[key] = answer
        if key not in self._results:
            self.misses.append(key)
            raise ToolSurfaceUnavailableError(
                f"the recording holds no answer for {key}", retryable=False
            )
        result = ToolCallResult.model_validate(self._results[key])
        if op == "get_skill":
            result = result.model_copy(update={"text": name_get_skill_in_call_lines(result.text)})
        return result


def _apis_response(answer: Mapping[str, Any]) -> httpx2.Response:
    """The response `answer`, a dfo-apis exchange as a recording keeps it, states."""
    headers = {"location": answer["location"]} if answer.get("location") else {}
    if answer["status"] in (429, 503):
        # The contract requires the header, which a recording leaves out.
        headers["retry-after"] = "1"
    if answer.get("body") is None:
        return httpx2.Response(answer["status"], headers=headers)
    if answer["status"] >= 400:
        headers["content-type"] = "application/problem+json"
    return httpx2.Response(answer["status"], json=answer["body"], headers=headers)


# --- The orchestrator's hand-off -----------------------------------------------------


class _NoExecutor:
    """The executor `build_orchestrator_tools` requires; `search` and `plan` never call it."""

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError(f"the eval runs no plan step: {kwargs.get('tool')}")


def _hold_served_prices(state: dict[str, Any]) -> None:
    """Hold each part `state` found in the unit it is served in, as a turn that fetched one
    year of it does. A recording answers no edit reading a part in other prices, which a
    plan over several years asks for where nothing holds its prices
    (`harness.turn.price_gate.price_plan_reads`)."""
    for spec_id, block in (state.get(ORCHESTRATOR_SPECS_KEY) or {}).items():
        if (unit := served_unit(block)) is None:
            continue
        for key in price_keys(state, [spec_id]):
            decide_price(
                state, key, decided(unit, source="default_refused", reason="Recorded as served.")
            )


async def orchestrator_state(task: Task, resolver: Resolver) -> dict[str, Any]:
    """The session state the orchestrator's `search` and `plan` calls leave for `task`,
    each part it found held in its served prices (`_hold_served_prices`).

    Raises:
        TaskStateError: If a search answers an error or `plan` hands nothing off.
    """
    tools = {
        tool.__name__: tool
        for tool in build_orchestrator_tools(resolver=resolver, executor=_NoExecutor())
    }
    state: dict[str, Any] = {}
    call = OrchestratorCall(state=RecordingState(state), turn_id=task.id)
    token = current_user_message.set(task.question if task.user_message_searched else None)
    try:
        for search in task.searches:
            found = await tools["search"](call=call, parts=search.parts)
            if "error" in found:
                raise TaskStateError(f"{task.id}: search {search.parts!r}: {found['error']}")
    finally:
        current_user_message.reset(token)
    handed = tools["plan"](brief=task.brief, asks=list(task.asks), call=call)
    if handed.get(HANDED_OFF) != "plan":
        raise TaskStateError(f"{task.id}: plan answered {handed}")
    _hold_served_prices(state)
    return state


# --- The planner entry ---------------------------------------------------------------


class EntryEnded(Exception):  # noqa: N818 -- an event, not a fault
    """Raised by an entry's own step inside a planner tool to end the run, its record
    holding why (`minimal_entry.TranslationRaised`). The planner logs a tool that
    raised; `quiet_logs` drops that line for this event."""


class _DropEntryEnded(logging.Filter):
    """Drops the planner's log of a tool that raised `EntryEnded`."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.exc_info and isinstance(record.exc_info[1], EntryEnded))


_ENTRY_ENDED = _DropEntryEnded()


def quiet_logs() -> None:
    """Silence what a run's record already holds: the served planner's line for a tool
    that raised `EntryEnded`."""
    logging.getLogger("harness.agents.planner.run").addFilter(_ENTRY_ENDED)


# The `translation_error` of a translation the entry's time limit cancelled.
TRANSLATION_CANCELLED = "cancelled by the entry's time limit"


def _stored(value: Any) -> Any:
    """`value` as the turn store hands it back: through JSON that holds no NaN or
    infinity (`harness.turn.store`), raising `ValueError` or `TypeError` where the
    store's write would."""
    return json.loads(json.dumps(value, allow_nan=False))


@dataclass(frozen=True)
class Translated:
    """One translation of a recorded plan: what `translator` answered, the plan as it
    left translation (`None` when translation raised), the fault it raised, the
    seconds it took and the session state it ended in."""

    answer: dict[str, object] | None
    plan: Plan | None
    error: str | None
    seconds: float
    state: dict[str, Any]

    @property
    def compiled(self) -> bool | None:
        """Whether the plan compiled into a workflow; `None` when translation raised."""
        if self.error is not None:
            return None
        outcome = (self.answer or {}).get("outcome")
        return outcome == "ok" and self.plan is not None and self.plan.workflow is not None


class _SnapshotCall:
    """The planner call a translation reads: the session state and nothing else."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.call_id = None

    def steps(self) -> Sequence[Any]:
        return ()


async def translate_snapshot(
    snapshot: Mapping[str, Any], *, task: Task, surface: TranslationSurface
) -> Translated:
    """The plan in `snapshot`, the session state an entry recorded it in
    (`EntryRun.snapshot`), translated over `surface` as the entry translates it: the
    same translation on the same plan, with no model call. The turn's spec blocks,
    recorded identity and user words are those the entry held."""
    state = _stored(dict(snapshot))
    recorded = load_plan(_stored(dict(snapshot)))
    translate = build_translate(
        surface=surface,
        resolve_entities=surface.resolve_entities,
        anchor_read=no_anchor_read,
        describe_nodes=surface.describe_nodes,
    )
    conversation = ConversationState(conversation_id=f"eval-{task.id}")
    conversation.turn.specs = dict(state.get(ORCHESTRATOR_SPECS_KEY) or {})
    budget = current_turn_budget.set(TurnBudget.from_settings(Settings(), fallback_model=None))
    identities = current_recorded_identity.set(conversation.recorded_identity)
    words = current_user_message.set(task.question if task.user_message_searched else None)
    started = time.perf_counter()
    answer: dict[str, object] | None = None
    plan: Plan | None = None
    error: str | None = None
    try:
        answer = await translate(cast(PlannerCall, _SnapshotCall(state)))
        plan = load_plan(state)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:600]
        plan = recorded
    finally:
        current_user_message.reset(words)
        current_recorded_identity.reset(identities)
        current_turn_budget.reset(budget)
    return Translated(answer, plan, error, round(time.perf_counter() - started, 3), state)


def with_translation(run: EntryRun, translated: Translated, *, misses: Sequence[str]) -> EntryRun:
    """`run` with `translated` in place of the translation it holds, `misses` the calls
    the translation asked that its surface could not answer."""
    plan = None if translated.plan is None else translated.plan.model_dump(mode="json")
    return dataclasses.replace(
        run,
        plan=plan,
        translation=translated.answer,
        translation_s=translated.seconds,
        translation_error=translated.error,
        translation_misses=list(misses),
        compiled=None if misses else translated.compiled,
        sources=plan_sources(translated.state, workflow_spec_ids(plan)) if plan else {},
    )


def inputs_digest(task: Task, recording: Mapping[str, Any]) -> str:
    """A digest of what a run of `task` shows the planner: the question, the searches,
    the brief and asks, and the recorded search answers and tool answers. Runs pair
    only where their digests agree. An ask not marked `across_years` digests without
    that field, and the searches digest as `Search` models, so a baseline stored with an
    older shape of either pairs only where the digests agree."""
    asks = [
        ask
        if isinstance(ask, str)
        else ask.model_dump(mode="json", exclude=None if ask.across_years else {"across_years"})
        for ask in task.asks
    ]
    shown = {
        "question": task.question,
        "searches": [search.model_dump(mode="json") for search in task.searches],
        "brief": task.brief,
        "asks": asks,
        **(
            {"amendment": task.amendment.model_dump(mode="json")}
            if task.amendment is not None
            else {}
        ),
        "recorded_searches": recording["searches"],
        "recorded_answers": recording["tools"],
    }
    canonical = json.dumps(shown, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


async def first_year_gaps(state: Mapping[str, Any], recording: Mapping[str, Any]) -> list[str]:
    """The first-year reads an entry that left `state` can make
    (`harness.agents.planner.submit.chain.first_year_reads`) that `recording` holds no answer for,
    by the key `RecordedSurface` looks each up under."""
    surface = RecordedSurface(recording["tools"])
    for spec_id in first_year_reads(cast(SessionState, state)):
        with contextlib.suppress(DefinitionNotResolvedError):
            await read_full_history(surface, spec_id)
    return surface.misses


def apis_installed(tools: object) -> contextlib.AbstractAsyncContextManager[Any]:
    """The block an entry runs in over `tools`: the dfo-apis client `tools` answers
    (`RecordedSurface.apis`) where it is a recorded surface, and nothing where it is a
    surface of another kind, whose reads are made some other way."""
    if isinstance(tools, RecordedSurface):
        return tools.apis()
    return contextlib.nullcontext()


def recorded_surface(
    recording: Mapping[str, Any], *, schemas: Sequence[ToolSchema]
) -> EntrySurface:
    """The surface a replayed entry reads: the recording's tool answers, and its
    translation's calls over the real servers' tool `schemas` (`TranslationCalls`).
    Build one per entry, since each lists its own misses."""
    return EntrySurface(
        tools=RecordedSurface(recording.get("tools") or {}),
        translation=TranslationCalls(recording.get("translation") or {}, schemas=schemas),
    )


__all__ = [
    "PERIOD_REFUSAL",
    "TRANSLATION_CANCELLED",
    "EntryEnded",
    "RecordedResolver",
    "RecordedSurface",
    "TaskStateError",
    "Translated",
    "apis_installed",
    "eval_module",
    "first_year_gaps",
    "inputs_digest",
    "no_anchor_read",
    "orchestrator_state",
    "quiet_logs",
    "recorded_surface",
    "search_context_meta",
    "search_digest",
    "surface_key",
    "translate_snapshot",
    "with_translation",
]
