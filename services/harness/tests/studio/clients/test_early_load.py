"""Early loads (`harness.studio.clients.early_load`): the calls of a fetch run before the
model's own, through `McpExecutor` to a child server in process, and what the model's
call takes of them."""

from __future__ import annotations

import asyncio
import logging
import random
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, override

import harness.pipeline.surface.tool_surface as surface_module
import pytest
from data_mcp.get_data.admission import requested_admission
from fastmcp import FastMCP
from fastmcp.server.middleware import Middleware
from fastmcp.tools import ToolResult
from harness.cards.frames.provenance import ProvenanceStore
from harness.pipeline.surface.context import current_conversation_id, current_turn_id
from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    current_spec_uses,
    early_call,
    record_tool_result,
)
from harness.settings import Settings
from harness.studio.clients import early_load as early_load_
from harness.studio.clients import resolver as resolver_
from harness.studio.clients.early_load import EarlyLoads, EarlyLoadSurface, current_early_loads
from harness.studio.clients.executor import McpExecutor
from testkit.clock import FakeClock, until

from ...support.pipeline.version_results import version_facts, version_result
from .test_executor import _timing_for_writes

_SPEC = "spec_" + "1" * 32
_OTHER = "spec_" + "2" * 32
_VERSION = "cv_" + "1" * 32
_OTHER_VERSION = "cv_" + "2" * 32
_ARGS = {"spec_id": _SPEC}
_FRAME = {"frame_ref": {"spec_id": _SPEC, "content_version": _VERSION}}


class _Child:
    """A child server whose `get_data` waits for `answer` and answers. An early one ends
    as `early` says: `ok`, `unavailable`, `malformed` (no version result) or `raises`. With `undescribed`, an early
    `describe_frame` fails: its `tool` raises, or the `server` does. The model's own
    calls are refused `busy` times first, each asking for a delay."""

    def __init__(self, early: str = "ok", *, busy: int = 0, undescribed: str | None = None) -> None:
        self.early = early
        self.busy = busy
        self.undescribed = undescribed
        # The facts an answer's version states in place of its spec_id's own, such as
        # another dataset.
        self.stated: dict[str, Any] = {}
        self.answer = asyncio.Event()
        self.calls: list[tuple[str, str | None]] = []
        self.cancelled = 0
        self.server = FastMCP(name="data-mcp")
        self.server.add_middleware(_Faults(self))
        self.server.tool(self.get_data, name="get_data")
        self.server.tool(self.describe_frame, name="describe_frame")

    async def get_data(self, spec_id: str) -> ToolResult:
        admission = requested_admission()
        self.calls.append((spec_id, admission))
        try:
            await self.answer.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if admission is not None and self.early == "raises":
            raise RuntimeError("the child failed")
        if admission is not None and self.early == "unavailable":
            return ToolResult(
                content="unavailable",
                structured_content={"code": "service_unavailable", "retry_mode": "do_not_retry"},
                is_error=True,
            )
        if admission is not None and self.early == "malformed":
            return ToolResult(content="fetched", structured_content={"version": {}})
        if admission is None and self.busy:
            self.busy -= 1
            return ToolResult(
                content="busy",
                structured_content={
                    "code": "service_unavailable",
                    "retry_mode": "retry_after_delay",
                    "message": "busy",
                    "retry_after_s": 2.0,
                },
                is_error=True,
            )
        return ToolResult(
            content="fetched",
            structured_content=version_result(
                version_facts(dataset=spec_id, version=_VERSION, rows=3) | self.stated,
                frame_ref={"spec_id": spec_id, "content_version": _VERSION},
            ),
        )

    async def describe_frame(self, frame_ref: dict[str, Any]) -> ToolResult:
        self.calls.append(("describe_frame", None))
        if self.undescribed == "tool" and early_call.get():
            raise RuntimeError("the child failed")
        return ToolResult(content="described", structured_content={"dimensions": []})


class _Faults(Middleware):
    """Raises for an early `describe_frame` of a child whose `server` fails it, outside
    the tool, which reaches the caller as a server's internal error."""

    def __init__(self, child: _Child) -> None:
        self.child = child

    @override
    async def on_call_tool(self, context: Any, call_next: Any) -> Any:
        if (
            context.message.name == "describe_frame"
            and self.child.undescribed == "server"
            and early_call.get()
        ):
            self.child.calls.append(("describe_frame", None))
            raise RuntimeError("the child failed")
        return await call_next(context)


class _Turn:
    """One segment's executor over `child`, its holder, and what it records."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, child: _Child, **executor: Any) -> None:
        monkeypatch.setattr(resolver_, "_child_server", lambda _name: child.server)
        self.child = child
        self.provenance = ProvenanceStore()
        self.executor = McpExecutor(settings=Settings(), provenance=self.provenance, **executor)
        self.loads = EarlyLoads()
        current_early_loads.set(self.loads)
        self.marks: list[tuple[str, str, str | None]] = []
        monkeypatch.setattr(
            surface_module,
            "record_event",
            lambda _name, *, level, metadata: self.marks.append(
                (metadata["tool"], metadata["outcome"], metadata.get("mint"))
            ),
        )

    def load(self, args: dict[str, Any] = _ARGS) -> None:
        self.loads.start(args["spec_id"], lambda: self.executor.early(tool="get_data", args=args))

    def lineage(self) -> Any:
        return self.provenance.get(
            conversation="principal/conversation", spec_id=_SPEC, content_version=_VERSION
        )


@pytest.fixture(autouse=True)
async def _segment(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    # FastMCP draws a failed tool's traceback on the event loop, which can hold it for longer
    # than a wait here allows. `caplog` still records the failure.
    monkeypatch.setattr(logging.getLogger("fastmcp"), "handlers", [])
    tokens = [
        (current_conversation_id, current_conversation_id.set("principal/conversation")),
        (current_early_loads, current_early_loads.set(None)),
    ]
    try:
        async with _timing_for_writes(monkeypatch):
            yield
    finally:
        for variable, token in tokens:
            variable.reset(token)  # ty: ignore[invalid-argument-type] -- each token is its variable's


async def _today(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], Any]:
    """The outcome and lineage of a `get_data` with no load behind it."""
    child = _Child()
    child.answer.set()
    turn = _Turn(monkeypatch, child)
    return await turn.executor(tool="get_data", args=_ARGS), turn.lineage()


@pytest.mark.parametrize("finished", [True, False], ids=["finished", "running"])
async def test_a_matching_get_data_takes_the_early_answer_as_its_own(
    monkeypatch: pytest.MonkeyPatch, finished: bool
) -> None:
    """One child call serves both. The turn hears its spec and the store its lineage
    once the model's call takes the answer, and it is counted once unmarked."""
    today, lineage = await _today(monkeypatch)
    child = _Child()
    turn = _Turn(monkeypatch, child)
    uses: list[tuple[str, str]] = []
    current_spec_uses.set(lambda use, spec_id: uses.append((use, spec_id)))
    turn.load()
    await until(lambda: bool(child.calls), timeout=1.0)
    if finished:
        child.answer.set()
        await until(lambda: bool(turn.marks), timeout=1.0)
    assert (uses, turn.lineage()) == ([], None)

    fetching = asyncio.create_task(turn.executor(tool="get_data", args=_ARGS))
    await asyncio.sleep(0.01)
    child.answer.set()

    assert await asyncio.wait_for(fetching, timeout=1.0) == today
    assert turn.lineage() == lineage
    assert child.calls == [(_SPEC, "background_load")]
    assert uses == [("fetched", _SPEC)]
    assert turn.marks == [("get_data", "ok", "background"), ("get_data", "ok", None)]


@pytest.mark.parametrize("claimed_while", ["running", "finished"])
@pytest.mark.parametrize("early", ["unavailable", "malformed", "raises"])
async def test_a_load_that_fails_stops_and_the_model_makes_one_call(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    early: str,
    claimed_while: str,
) -> None:
    """A fetch that answers a failed call by asking for another dataset, as the price
    gate does, asks for nothing more. The model's call goes out once, in the
    foreground, and the log says whether it had waited."""
    caplog.set_level(logging.INFO, logger="harness.studio.clients.early_load")
    today, lineage = await _today(monkeypatch)
    child = _Child(early)
    turn = _Turn(monkeypatch, child)

    async def fetch() -> dict[str, Any]:
        try:
            first = await turn.executor.early(tool="get_data", args=_ARGS)
        except Exception:
            first = {"outcome": "refusal"}
        if first["outcome"] != "ok":
            return await turn.executor.early(tool="get_data", args={"spec_id": _OTHER})
        return first

    turn.loads.start(_SPEC, fetch)
    await until(lambda: bool(child.calls), timeout=1.0)
    if claimed_while == "finished":
        child.answer.set()
        await until(lambda: bool(turn.marks), timeout=1.0)
        await asyncio.sleep(0.01)
    fetching = asyncio.create_task(turn.executor(tool="get_data", args=_ARGS))
    await asyncio.sleep(0.01)
    child.answer.set()

    assert await asyncio.wait_for(fetching, timeout=1.0) == today
    assert turn.lineage() == lineage
    assert child.calls == [(_SPEC, "background_load"), (_SPEC, None)]
    (claim,) = [line for line in caplog.messages if line.startswith("early load claim")]
    assert f"state={claimed_while}" in claim
    assert f"refetch_after_wait={claimed_while == 'running'}" in claim
    # The load says which call ended it and why, and nothing of what was said.
    outcome = "service_unavailable" if early == "unavailable" else "unspecified"
    (ended,) = [line for line in caplog.messages if line.startswith("early load: ")]
    assert f"spec_id={_SPEC} outcome={outcome} ended_by=get_data " in ended


async def test_a_failed_wait_takes_nothing_from_the_models_own_deadline_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The load fails 179 s into the claim's wait. The model's call is then refused for
    a delay, and is retried as it is with no load."""
    clock = FakeClock()
    delays: list[float] = []

    async def sleep(seconds: float) -> None:
        delays.append(seconds)

    child = _Child("unavailable", busy=1)
    turn = _Turn(monkeypatch, child, clock=clock, sleep=sleep, jitter=random.Random(7).uniform)
    turn.load()
    await until(lambda: bool(child.calls), timeout=1.0)
    fetching = asyncio.create_task(turn.executor(tool="get_data", args=_ARGS))
    await asyncio.sleep(0.01)
    clock.now = 179.0
    child.answer.set()

    assert (await asyncio.wait_for(fetching, timeout=1.0))["outcome"] == "ok"
    assert child.calls == [(_SPEC, "background_load"), (_SPEC, None), (_SPEC, None)]
    assert len(delays) == 1


@pytest.mark.parametrize(
    ("undescribed", "outcome"), [("tool", "unspecified"), ("server", "MCPError")]
)
async def test_a_description_that_raises_ends_the_load_and_leaves_its_data(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    undescribed: str,
    outcome: str,
) -> None:
    """The load's line names the failed call. Its `get_data` had succeeded, so the
    model's takes that answer, and describes the frame itself."""
    caplog.set_level(logging.INFO, logger="harness.studio.clients.early_load")
    child = _Child(undescribed=undescribed)
    child.answer.set()
    turn = _Turn(monkeypatch, child)

    async def fetch() -> dict[str, Any]:
        await turn.executor.early(tool="get_data", args=_ARGS)
        return await turn.executor.early(tool="describe_frame", args=_FRAME)

    def ended() -> list[str]:
        return [line for line in caplog.messages if line.startswith("early load: ")]

    turn.loads.start(_OTHER, fetch)
    await until(lambda: bool(ended()), timeout=1.0)
    assert (await turn.executor(tool="get_data", args=_ARGS))["outcome"] == "ok"
    assert (await turn.executor(tool="describe_frame", args=_FRAME))["outcome"] == "ok"

    (line,) = ended()
    assert f"spec_id={_OTHER} outcome={outcome} ended_by=describe_frame " in line
    assert child.calls == [
        (_SPEC, "background_load"),
        ("describe_frame", None),
        ("describe_frame", None),
    ]


async def test_a_fault_in_the_early_fetch_is_logged_without_its_message(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A message can quote the question, as a validation error's does."""
    caplog.set_level(logging.INFO, logger="harness.studio.clients.early_load")
    turn = _Turn(monkeypatch, _Child())

    async def fetch() -> dict[str, Any]:
        raise ValueError("US aid to Kenya")

    turn.loads.start(_SPEC, fetch)
    await until(lambda: len(caplog.records) == 2, timeout=1.0)

    raised, ended = caplog.messages
    # Its own prefix, so a count of the `early load:` lines is a count of the loads.
    assert not raised.startswith("early load: ")
    assert re.search(r"raised ValueError at harness\.\S+:\d+$", raised)
    assert "outcome=ValueError ended_by=none" in ended
    assert "Kenya" not in caplog.text


@pytest.mark.parametrize(
    ("tool", "stated", "served"),
    [
        (
            "get_data",
            {"id": _OTHER_VERSION, "dataset": {"id": _OTHER, "href": f"/v2/datasets/{_OTHER}"}},
            {"served_spec_id": _OTHER, "served_content_version": _OTHER_VERSION},
        ),
        ("describe_frame", {}, {}),
    ],
    ids=["get_data", "describe_frame"],
)
async def test_the_records_name_the_dataset_the_load_and_the_trace(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tool: str,
    stated: dict[str, Any],
    served: dict[str, str],
) -> None:
    """A claim names the dataset its call asks for, which can differ from the one the
    load fetches (a part is served through a price series), the turn, and for a
    `get_data` the dataset its answer states, which need not be its `frame_ref`'s."""
    caplog.set_level(logging.INFO, logger="harness.studio.clients.early_load")
    spans: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(early_load_, "record_span", lambda *span: spans.append(span))
    monkeypatch.setattr(early_load_, "current_trace_id", lambda: "t" * 32)
    current_turn_id.set("tr_" + "a" * 16)
    child = _Child()
    child.stated = stated
    child.answer.set()
    turn = _Turn(monkeypatch, child)
    args = {"get_data": _ARGS, "describe_frame": _FRAME}[tool]
    turn.loads.start(_OTHER, lambda: turn.executor.early(tool=tool, args=args))

    def load_messages() -> list[str]:
        return [r.getMessage() for r in caplog.records if r.name == early_load_.__name__]

    await until(lambda: bool(load_messages()), timeout=1.0)
    await turn.executor(tool=tool, args=args)

    load, claim = load_messages()
    assert re.fullmatch(
        rf"early load: spec_id={_OTHER} outcome=ok ended_by=none elapsed_s=\S+ "
        rf"trace_id={'t' * 32}",
        load,
    )
    fields = {
        "tool": tool,
        "spec_id": _SPEC,
        "load_spec_id": _OTHER,
        "state": "finished",
        "waited_s": 0.0,
        "used": True,
        "refetch_after_wait": False,
        "turn_id": "tr_" + "a" * 16,
        **served,
    }
    line = " ".join(f"{name}={value}" for name, value in fields.items())
    assert claim == f"early load claim: {line} trace_id={'t' * 32}"
    assert spans == [("early_load.claim", fields)]


@pytest.mark.parametrize("cut", [True, False], ids=["segment-closed", "load-ended"])
async def test_only_a_load_its_segment_cut_off_starts_a_flush(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cut: bool
) -> None:
    """The segment's own flush may have passed by the time the load has unwound."""
    caplog.set_level(logging.INFO, logger="harness.studio.clients.early_load")
    flushes: list[int] = []
    monkeypatch.setattr(
        early_load_, "start_telemetry_flush", lambda: flushes.append(len(caplog.messages))
    )
    child = _Child()
    turn = _Turn(monkeypatch, child)
    turn.load()
    await until(lambda: bool(child.calls), timeout=1.0)
    if cut:
        turn.loads.close()
    else:
        child.answer.set()
    await until(lambda: bool(caplog.messages), timeout=1.0)
    await asyncio.sleep(0.01)

    assert (f"outcome={'cancelled' if cut else 'ok'} ended_by=none") in caplog.text
    # After the load's own record, which its span carries too.
    assert flushes == ([1] if cut else [])


async def test_a_get_data_with_other_arguments_makes_its_own_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = _Child()
    turn = _Turn(monkeypatch, child)
    turn.load({"spec_id": _OTHER})
    await until(lambda: bool(child.calls), timeout=1.0)
    child.answer.set()
    await turn.executor(tool="get_data", args=_ARGS)

    assert child.calls == [(_OTHER, "background_load"), (_SPEC, None)]


async def test_a_second_load_neither_restarts_a_spec_nor_replaces_a_held_call(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A second load of the spec_id starts nothing, and a load of another part that is
    served through the same dataset takes the answer held."""
    child = _Child()
    child.answer.set()
    turn = _Turn(monkeypatch, child)
    turn.load()
    await until(lambda: bool(turn.marks), timeout=1.0)
    ended = asyncio.Event()

    async def restarted() -> dict[str, Any]:
        raise AssertionError("the spec_id has a load already")

    async def another_part() -> dict[str, Any]:
        outcome = await turn.executor.early(tool="get_data", args=_ARGS)
        ended.set()
        return outcome

    turn.loads.start(_SPEC, restarted)
    turn.loads.start(_OTHER, another_part)
    await asyncio.wait_for(ended.wait(), timeout=1.0)

    assert "AssertionError" not in caplog.text
    assert child.calls == [(_SPEC, "background_load")]


@pytest.mark.parametrize("by", ["claimer", "close"])
async def test_a_cancelled_claimer_and_a_closed_segment_cancel_the_child_call(
    monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    child = _Child()
    turn = _Turn(monkeypatch, child)
    turn.load()
    await until(lambda: bool(child.calls), timeout=1.0)
    if by == "claimer":
        fetching = asyncio.create_task(turn.executor(tool="get_data", args=_ARGS))
        await asyncio.sleep(0.01)
        fetching.cancel()
        await asyncio.wait({fetching})
    else:
        turn.loads.close()
        turn.load({"spec_id": _OTHER})
    await until(lambda: child.cancelled == 1, timeout=1.0)
    await asyncio.sleep(0.01)

    assert child.calls == [(_SPEC, "background_load")]
    assert ("get_data", "cancelled", "background") in turn.marks
    # The model's own cancelled call is recorded as one it made itself would be.
    assert (("get_data", "cancelled", None) in turn.marks) == (by == "claimer")


class _Definitions:
    """A surface that answers and records `resolve_definition`, as data-mcp's does."""

    def __init__(self) -> None:
        self.calls = 0

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, *, op: str, arguments: Any, on_progress: Any = None) -> Any:
        self.calls += 1
        record_tool_result(op, is_error=False, structured_content={"spec_id": _SPEC})
        return ToolCallResult(is_error=False, structured_content={"spec_id": _SPEC})


@pytest.mark.parametrize("tool", ["describe_frame", "resolve_definition"])
async def test_a_description_and_a_definition_are_claimed_once_each(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """The early call's answer serves the model's first call alone, and an early
    `resolve_definition` is marked as no call of the model's."""
    child = _Child()
    turn = _Turn(monkeypatch, child)
    definitions = _Definitions()

    def call(*, early: bool) -> Callable[[], Awaitable[Any]]:
        if tool == "describe_frame":
            executor = turn.executor.early if early else turn.executor
            return lambda: executor(tool=tool, args=_FRAME)
        surface = EarlyLoadSurface(bare=definitions, early=early)
        return lambda: surface.call_tool(op=tool, arguments=_ARGS)

    answers: list[Any] = []

    async def fetch() -> dict[str, Any]:
        answers.append(await call(early=True)())
        return {}

    def made() -> int:
        return len(child.calls) + definitions.calls

    turn.loads.start(_SPEC, fetch)
    await until(lambda: bool(answers), timeout=1.0)
    assert await call(early=False)() == answers[0]
    assert made() == 1
    assert await call(early=False)() == answers[0]
    assert made() == 2
    if tool == "resolve_definition":
        assert [mint for _, _, mint in turn.marks] == ["background", None, None]
