"""The early load a search starts (`harness.tools.early`), over the orchestrator's real
tools, `McpExecutor` and a child server in process. They cover what starts one, and that
the turn reads, keeps and calls as it does with none."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from typing import Any

import harness.pipeline.surface.tool_surface as surface_module
import pytest
from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from harness.agents.models.gemini_agent import RecordingState
from harness.agents.models.gemini_model import gemini_model
from harness.agents.orchestrator.agent import orchestrator_agent
from harness.agents.orchestrator.run import Opening, run_orchestrator
from harness.cards.frames.provenance import ProvenanceStore
from harness.pipeline.contracts import resolver_digest
from harness.pipeline.stated_scope import TextReading
from harness.pipeline.surface.context import current_conversation_id, current_user_message
from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    current_spec_uses,
    early_call,
    record_tool_result,
)
from harness.settings import Settings
from harness.studio.clients import executor as executor_
from harness.studio.clients import resolver as resolver_
from harness.studio.clients.early_load import (
    EarlyLoads,
    EarlyLoadSurface,
    claim_early,
    current_early_loads,
    start_early_load,
)
from harness.studio.clients.executor import McpExecutor
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import OrchestratorCall
from harness.tools.early import EarlyFetch
from testkit.clock import until
from testkit.harness.scripted_genai import (
    Reply,
    Request,
    ScriptedGenai,
    call_part,
    reply,
    text_part,
)

from ..support.agents.pai_runs import DIGESTS, TODAY
from ..support.tools.orchestrator_tools import _US_TOTAL, VIEW, _resolver, _UnitSearch

_CONVERSATION = "principal/conversation"
_FRANCE = {"entities": {"provider": ["France"]}}
_SEARCH = {"variable": "US total ODA"}

# A total over several years with its prices open, which `fetch` reads through a series
# in constant prices, and the same total in one year, which it reads as searched.
_SERIES_PART = _US_TOTAL
_PLAIN_PART = copy.deepcopy(_US_TOTAL)
_PLAIN_PART["definition"]["identity"]["requested_window"] = {
    "kind": "range",
    "start_year": 2020,
    "end_year": 2020,
}
_SPEC = _US_TOTAL["spec_id"]


def _envelope(*blocks: Mapping[str, Any]) -> dict[str, Any]:
    """A search's answer with one definite part for each of `blocks`."""
    parts = [
        {"status": "definite", "variable_text": "US total ODA", "spec": block} for block in blocks
    ]
    return resolver_digest({"status": "resolved", "parts": parts})


def _unsettled(status: str) -> dict[str, Any]:
    """A search's answer with one part of `status` that names a spec_id all the same."""
    digest = _envelope(_US_TOTAL)
    digest["part_digests"][0]["status"] = status
    return digest


def _two_parts() -> dict[str, Any]:
    other = copy.deepcopy(_US_TOTAL)
    other["spec_id"] = other["definition"]["spec_id"] = "spec_" + "2" * 32
    return _envelope(_US_TOTAL, other)


class _Data:
    """A child server answering `get_data` and `describe_frame`, holding each `get_data`
    until `answer` is set. `fault` says how a `get_data` ends: an early one `declined` or
    `raises`, and any one `refused`. `calls` holds each call, and whether it was early."""

    def __init__(self, fault: str | None) -> None:
        self.fault = fault
        self.answer = asyncio.Event()
        self.calls: list[tuple[str, bool]] = []
        self.server = FastMCP(name="data-mcp")
        self.server.tool(self.get_data, name="get_data")
        self.server.tool(self.describe_frame, name="describe_frame")

    def count(self, tool: str, *, early: bool) -> int:
        return self.calls.count((tool, early))

    async def get_data(
        self, spec_id: str, scope: dict[str, Any] | None = None, stat_vars: str | None = None
    ) -> ToolResult:
        early = early_call.get()
        self.calls.append(("get_data", early))
        await self.answer.wait()
        if early and self.fault == "raises":
            raise RuntimeError("the child failed")
        if early and self.fault == "declined":
            return _refusal("service_unavailable", {"constraint_id": "mint_background_declined"})
        if self.fault == "refused":
            return _refusal("over_ceiling", {"detail": "too many rows"})
        version = json.dumps([scope, stat_vars], sort_keys=True)
        return ToolResult(
            content="fetched",
            structured_content={
                "definition": {"spec_id": spec_id},
                "content_version": version,
                "frame_ref": {"spec_id": spec_id, "content_version": version},
                "coverage": {"rows": 3},
            },
        )

    async def describe_frame(self, frame_ref: dict[str, Any]) -> ToolResult:
        self.calls.append(("describe_frame", early_call.get()))
        return ToolResult(content="described", structured_content=copy.deepcopy(VIEW))


def _refusal(code: str, fix: dict[str, Any]) -> ToolResult:
    return ToolResult(
        content="refused",
        structured_content={
            "code": code,
            "retry_mode": "do_not_retry",
            "message": "refused",
            "fix": fix,
        },
        is_error=True,
    )


class _Definitions(_UnitSearch):
    """`_UnitSearch`, recording each answer as data-mcp's surface does, and refusing an
    early resolve when `fault` is `unresolved`."""

    def __init__(self, fault: str | None) -> None:
        super().__init__()
        self.fault = fault

    async def call_tool(self, *, op: str, arguments: Any, on_progress: Any = None) -> Any:
        if self.fault == "unresolved" and early_call.get():
            answer = ToolCallResult(
                is_error=True,
                structured_content={"code": "not_found", "retry_mode": "do_not_retry"},
                text="refused",
            )
        else:
            answer = await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        record_tool_result(
            op, is_error=answer.is_error, structured_content=answer.structured_content
        )
        return answer


class _Turn:
    """One segment's tools after a search answered `digest`, with early loads on when
    `early`, over a child server of its own."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        digest: dict[str, Any],
        *,
        early: bool,
        fault: str | None = None,
        start: Callable[..., None] = start_early_load,
    ) -> None:
        self.data = _Data(fault)
        monkeypatch.setattr(resolver_, "_child_server", lambda _name: self.data.server)
        self.marks: list[tuple[str, str, str | None]] = []
        monkeypatch.setattr(
            surface_module,
            "record_event",
            lambda _name, *, level, metadata: self.marks.append(
                (metadata["tool"], metadata["outcome"], metadata.get("mint"))
            ),
        )
        current_early_loads.set(EarlyLoads())
        self.uses: list[tuple[str, str]] = []
        current_spec_uses.set(lambda use, spec_id: self.uses.append((use, spec_id)))
        self.provenance = ProvenanceStore()
        executor = McpExecutor(settings=Settings(), provenance=self.provenance)
        definitions = _Definitions(fault)
        # Whether each read of the turn's words was an early fetch's.
        self.word_reads: list[bool] = []
        # The model's own `get_data` calls made while every answer was held back.
        self.asked_at_once = 0
        # Whether the model's `get_data` is waiting on the early load's.
        self.waits_on_early = False

        async def claim(tool: str, arguments: Mapping[str, object]) -> Any | None:
            self.waits_on_early = tool == "get_data"
            try:
                return await claim_early(tool, arguments)
            finally:
                self.waits_on_early = False

        monkeypatch.setattr(executor_, "claim_early", claim)

        async def read_words(texts: Sequence[str]) -> list[TextReading]:
            self.word_reads.append(early_call.get())
            return [TextReading() for _ in texts]

        self.tools = build_orchestrator_tools(
            resolver=_resolver(digest),
            executor=executor,
            definition_surface=EarlyLoadSurface(bare=definitions, early=False),
            stated_scope=read_words,
            early=EarlyFetch(
                start=start,
                executor=executor.early,
                definition_surface=EarlyLoadSurface(bare=definitions, early=True),
            )
            if early
            else None,
        )
        self.by_name = {tool.__name__: tool for tool in self.tools}
        self.state: dict[str, Any] = {"surface": "studio"}
        self.view = RecordingState(self.state)
        self.call = OrchestratorCall(state=self.view, turn_id="turn-1")

    async def search(self, parts: int = 1) -> dict[str, Any]:
        return await self.by_name["search"](self.call, [_SEARCH] * parts)

    def kept(self) -> dict[str, Any]:
        """What the turn holds: its state, the keys written in order, the lineage of each
        frame and the specs it heard used."""
        refs = [frame["ref"] for frame in self.state.get("orchestrator:frames", {}).values()]
        return {
            "state": _without_times(self.state),
            "written": self.view.written,
            "lineage": [self.provenance.get(conversation=_CONVERSATION, **ref) for ref in refs],
            "stored": len(self.provenance._by_conversation.get(_CONVERSATION, ())),
            "uses": self.uses,
        }


def _without_times(value: Any) -> Any:
    """`value` without the times its readings were made at."""
    if isinstance(value, dict):
        return {k: _without_times(v) for k, v in value.items() if not k.endswith("_at")}
    return [_without_times(item) for item in value] if isinstance(value, list) else value


@pytest.fixture(autouse=True)
def _segment() -> Iterator[None]:
    tokens = [
        (current_conversation_id, current_conversation_id.set(_CONVERSATION)),
        (current_user_message, current_user_message.set("US aid since 2010")),
        (current_early_loads, current_early_loads.set(None)),
        (current_spec_uses, current_spec_uses.set(None)),
    ]
    yield
    if (loads := current_early_loads.get()) is not None:
        loads.close()
    for variable, token in tokens:
        variable.reset(token)  # ty: ignore[invalid-argument-type] -- each token is its variable's


async def _searched_and_fetched(
    turn: _Turn,
    *,
    loaded: Callable[[], bool] | None = None,
    answered: bool = False,
    scope: dict[str, Any] | None = None,
    parts: int = 1,
) -> dict[str, Any]:
    """The turn's search and the model's `fetch` after it: the text the model reads, and
    what the turn keeps. The `fetch` starts once `loaded` holds, which tells how far the
    early load is by then. Each `get_data` is answered from before the `fetch` when
    `answered`, and else once the model's own is made or waits on the early one."""
    found = await turn.search(parts)
    searched = copy.deepcopy(turn.kept())
    if answered:
        turn.data.answer.set()
    if loaded is not None:
        await until(loaded, timeout=2.0)
    assert turn.kept() == searched
    assert all(mint == "background" for _, _, mint in turn.marks)
    fetching = asyncio.create_task(turn.by_name["fetch"](_SPEC, turn.call, scope=scope))
    await until(
        lambda: (
            fetching.done() or turn.waits_on_early or turn.data.count("get_data", early=False) > 0
        ),
        timeout=2.0,
    )
    turn.asked_at_once = turn.data.count("get_data", early=False)
    turn.data.answer.set()
    fetched = await asyncio.wait_for(fetching, timeout=2.0)
    return {"shown": json.dumps([found, fetched]), **turn.kept()}


@pytest.mark.parametrize("finished", [True, False], ids=["finished", "running"])
@pytest.mark.parametrize("block", [_PLAIN_PART, _SERIES_PART], ids=["plain", "price-series"])
@pytest.mark.parametrize(
    ("fault", "scope"),
    [
        (None, None),
        (None, _FRANCE),
        ("declined", None),
        ("raises", None),
        ("refused", None),
        ("unresolved", None),
    ],
    ids=["matched", "unmatched", "declined", "raised", "refused", "unresolved"],
)
async def test_a_turn_reads_keeps_and_calls_the_same_with_an_early_load(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    block: dict[str, Any],
    fault: str | None,
    scope: dict[str, Any] | None,
    finished: bool,
) -> None:
    """The model reads the same bytes and the turn keeps the same state, lineage and used
    specs. A `fetch` that makes the early one's calls makes none of its own, and any other
    makes those it makes with no load. The load's first failed call is its last."""
    caplog.set_level(logging.INFO, logger="harness.studio.clients.early_load")

    def ended() -> bool:
        return any(line.startswith("early load: spec_id=") for line in caplog.messages)

    before = _Turn(monkeypatch, _envelope(block), early=False, fault=fault)
    today = await _searched_and_fetched(before, scope=scope)
    after = _Turn(monkeypatch, _envelope(block), early=True, fault=fault)

    def running() -> bool:
        # An early fetch whose definition is refused ends with no `get_data`.
        return after.data.count("get_data", early=True) > 0 or ended()

    loaded = await _searched_and_fetched(
        after, loaded=ended if finished else running, answered=finished, scope=scope
    )

    assert loaded == today
    resolves = block is _SERIES_PART
    used = (scope is None and fault is None) or (fault == "unresolved" and not resolves)
    assert after.data.count("get_data", early=True) == (fault != "unresolved" or not resolves)
    for tool in ("get_data", "describe_frame"):
        own = before.data.count(tool, early=False)
        assert after.data.count(tool, early=False) == (0 if used else own)
    assert not any(after.word_reads)
    if scope is not None:
        # It waits on nothing the early fetch is still deciding.
        assert after.asked_at_once == 1
    # Usage counts the model's own calls, an answer it took among them.
    assert [mark for mark in after.marks if mark[2] is None] == before.marks


@pytest.mark.parametrize("block", [_PLAIN_PART, _SERIES_PART], ids=["plain", "price-series"])
async def test_an_early_fetch_changes_nothing_in_the_turns_state(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, block: dict[str, Any]
) -> None:
    """The turn already holds another fetch, so each nested value an early fetch could
    write into in place is there. The early fetch runs to its end and registers a frame
    of its own in the copy."""
    caplog.set_level(logging.INFO, logger="harness.studio.clients.early_load")
    earlier = _Turn(monkeypatch, _envelope(block), early=False)
    await _searched_and_fetched(earlier, scope=_FRANCE)
    held = json.loads(json.dumps(earlier.state))
    runs: list[Callable[[], Awaitable[Any]]] = []
    other = copy.deepcopy(block)
    other["spec_id"] = other["definition"]["spec_id"] = "spec_" + "2" * 32
    turn = _Turn(
        monkeypatch, _envelope(other), early=True, start=lambda _spec_id, run: runs.append(run)
    )
    turn.state.update(held)
    turn.data.answer.set()
    await turn.search()
    before, written = copy.deepcopy(turn.state), list(turn.view.written)
    ended: list[Mapping[str, Any]] = []

    async def run() -> Any:
        ended.append(await runs[0]())
        return ended[0]

    start_early_load(other["spec_id"], run)
    await until(lambda: bool(ended), timeout=2.0)

    assert ended[0]["frames"]
    assert turn.state == before
    assert list(turn.view.written) == written


async def test_a_turn_with_two_settled_parts_is_the_same_and_loads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _Turn(monkeypatch, _two_parts(), early=False)
    today = await _searched_and_fetched(before, parts=2)
    after = _Turn(monkeypatch, _two_parts(), early=True)

    assert await _searched_and_fetched(after, parts=2) == today
    assert after.data.calls == before.data.calls


async def test_a_fetch_that_passes_the_early_one_makes_its_own_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The early fetch has yet to reach `get_data` when the model's does. Both calls go
    out, and data-mcp joins them into one mint."""
    before = _Turn(monkeypatch, _envelope(_PLAIN_PART), early=False)
    today = await _searched_and_fetched(before)
    reached = asyncio.Event()

    def start_late(spec_id: str, run: Callable[[], Awaitable[Any]]) -> None:
        async def late() -> Any:
            await reached.wait()
            return await run()

        start_early_load(spec_id, late)

    after = _Turn(monkeypatch, _envelope(_PLAIN_PART), early=True, start=start_late)
    fetching = asyncio.create_task(_searched_and_fetched(after))
    await until(lambda: after.data.count("get_data", early=False) == 1, timeout=2.0)
    reached.set()

    assert await asyncio.wait_for(fetching, timeout=2.0) == today
    await until(lambda: after.data.count("get_data", early=True) == 1, timeout=2.0)
    assert after.data.count("get_data", early=False) == 1


async def test_the_orchestrators_run_takes_the_early_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In the agent's own run, whose tool calls are tasks over a recording view of the
    state, the model is sent the same requests and the load serves its `fetch`."""

    async def requests(turn: _Turn, *, early: bool) -> list[str]:
        turn.data.answer.set()

        async def fetch_once_loaded(_request: Request) -> Reply:
            if early:
                await until(lambda: turn.data.count("describe_frame", early=True) == 1, timeout=2.0)
            return reply(call_part("fetch", {"spec_id": _SPEC}))

        scripted = ScriptedGenai(
            [
                reply(call_part("search", {"parts": [_SEARCH]})),
                fetch_once_loaded,
                reply(text_part("Done.")),
            ]
        )
        async for _ in run_orchestrator(
            orchestrator_agent(turn.tools),
            state={"surface": "studio", **DIGESTS},
            turn_id="turn-1",
            model=gemini_model(
                "gemini-test",
                client=scripted.client,
                budget=None,
                role="orchestrator",
                passes_text=True,
            ),
            opening=Opening(question="US aid", today=TODAY, **DIGESTS),
        ):
            pass
        return [str(request.content_list) for request in scripted.requests]

    today = await requests(_Turn(monkeypatch, _envelope(_SERIES_PART), early=False), early=False)
    loaded = _Turn(monkeypatch, _envelope(_SERIES_PART), early=True)

    assert await requests(loaded, early=True) == today
    assert len(today) == 3
    assert loaded.data.calls == [("get_data", True), ("describe_frame", True)]


@pytest.mark.parametrize(
    ("digest", "starts"),
    [
        (_envelope(_US_TOTAL), [_SPEC]),
        (_unsettled("candidates"), []),
        (_unsettled("no_data"), []),
        (_two_parts(), []),
    ],
    ids=["definite", "candidates", "no_data", "two-parts"],
)
async def test_one_definite_part_alone_starts_a_load(
    monkeypatch: pytest.MonkeyPatch, digest: dict[str, Any], starts: list[str]
) -> None:
    started: list[str] = []
    turn = _Turn(
        monkeypatch, digest, early=True, start=lambda spec_id, _run: started.append(spec_id)
    )
    await turn.search(len(digest["part_digests"]))

    assert started == starts


@pytest.mark.parametrize("settles", ["part", "series", "another"])
async def test_a_search_settling_data_the_turn_fetched_starts_no_load(
    monkeypatch: pytest.MonkeyPatch, settles: str
) -> None:
    """The fetch was made in an earlier segment of the turn, whose state is stored as
    JSON and whose holder is gone, and served the part through a price series. Neither
    the part nor that series is loaded again, and another dataset is."""
    earlier = _Turn(monkeypatch, _envelope(_SERIES_PART), early=False)
    await _searched_and_fetched(earlier)
    (frame,) = earlier.state["orchestrator:frames"].values()
    series = frame["fetch_args"]["spec_id"]
    assert series != _SPEC
    spec_id = {"part": _SPEC, "series": series, "another": "spec_" + "2" * 32}[settles]
    block = copy.deepcopy(_US_TOTAL)
    block["spec_id"] = block["definition"]["spec_id"] = spec_id
    started: list[str] = []
    later = _Turn(
        monkeypatch,
        _envelope(block),
        early=True,
        start=lambda spec_id, _run: started.append(spec_id),
    )
    later.call.state = RecordingState(json.loads(json.dumps(earlier.state)))

    found = await later.search()

    assert found["parts"][0]["spec_id"] == spec_id
    assert started == ([spec_id] if settles == "another" else [])


async def test_a_fault_while_starting_leaves_the_search_as_it_is(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def failing(_spec_id: str, _run: Any) -> None:
        raise RuntimeError("the user's question")

    today = await _Turn(monkeypatch, _envelope(_US_TOTAL), early=False).search()
    turn = _Turn(monkeypatch, _envelope(_US_TOTAL), early=True, start=failing)

    assert await turn.search() == today
    (line,) = [r for r in caplog.records if r.name == "harness.tools.early"]
    assert "RuntimeError" in line.getMessage()
    assert "question" not in caplog.text
