"""Early loads, each a fetch run before the model asks, with its answers kept for the model's calls.

Only a call with the same tool and arguments takes a kept answer. The first call that does not
succeed cancels the load, and the model then makes that call itself. The early `get_data` waits for
no build: where dfo-apis has yet to build the version, the call queues a job and is refused, and the
model's call joins that job.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import traceback
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from common.mcp.refusal import refusal_code
from common.service.lifecycle import LIFECYCLE
from common.telemetry.tracing import (
    current_trace_id,
    record_span,
    start_telemetry_flush,
    work_span,
)

from harness.cards.frames.provenance import served_frame_ref
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.surface.context import current_caller_turn
from harness.pipeline.surface.tool_surface import (
    ProgressCallback,
    ToolCallResult,
    ToolSchema,
    ToolSurface,
    early_call,
    record_tool_result,
)

logger = logging.getLogger(__name__)

EARLY_LOAD_SPAN = "turn.early_load"
CLAIM_SPAN = "early_load.claim"


def _key(tool: str, arguments: Mapping[str, object]) -> str:
    return json.dumps([tool, arguments], sort_keys=True, default=str)


def _spec_id(arguments: Mapping[str, object]) -> str:
    named = arguments.get("frame_ref")
    named = named if isinstance(named, Mapping) else arguments
    return str(named.get("spec_id") or "none")


def _raised_at(exc: BaseException) -> str:
    """The innermost harness line `exc` passed through."""
    lines = [
        f"{module}:{line}"
        for frame, line in traceback.walk_tb(exc.__traceback__)
        if (module := frame.f_globals.get("__name__", "")).startswith("harness.")
    ]
    return lines[-1] if lines else "unknown"


def _fields(record: Mapping[str, object]) -> str:
    stated = {**record, "trace_id": current_trace_id()}
    return " ".join(f"{name}={value}" for name, value in stated.items())


def _read_exception(task: asyncio.Task[Any]) -> None:
    """So the exception of a task nobody claims is not logged as never retrieved."""
    if not task.cancelled():
        task.exception()


_CANCELLED = "cancelled"


@dataclass(eq=False)
class _Load:
    """One early load. `failure` is the tool and reason of the call that ended it."""

    spec_id: str
    task: asyncio.Task[None] | None = None
    calls: list[_Call] = field(default_factory=list)
    cancelled: bool = False
    ended_by: tuple[str, str] | None = None

    def cancel(self) -> None:
        if self.cancelled:
            return
        self.cancelled = True
        for call in self.calls:
            if call.task is not None:
                call.task.cancel()
        if self.task is not None:
            self.task.cancel()


@dataclass(eq=False)
class _Call:
    load: _Load
    refused: Callable[[Any], str | None]
    task: asyncio.Task[Any] | None = None

    def failure(self) -> str | None:
        """`cancelled`, the type of what the call raised, or its refusal's code."""
        assert self.task is not None
        if self.task.cancelled():
            return _CANCELLED
        if (raised := self.task.exception()) is not None:
            return type(raised).__name__
        return self.refused(self.task.result())

    def answer(self) -> Any | None:
        assert self.task is not None
        return self.task.result() if self.failure() is None else None


_current_load: ContextVar[_Load | None] = ContextVar("current_early_load", default=None)


class EarlyLoads:
    """The early loads of one segment of a turn, and the calls they made."""

    def __init__(self) -> None:
        self._loads: list[_Load] = []
        self._calls: dict[str, _Call] = {}
        self._spec_ids: set[str] = set()
        self._closed = False

    def start(self, spec_id: str, run: Callable[[], Awaitable[Mapping[str, Any]]]) -> None:
        """Start `run` and return at once. Starts nothing for a `spec_id` this segment has already
        started, whatever came of it, nor once the segment closed or the process is shutting
        down.
        """
        if self._closed or spec_id in self._spec_ids or not LIFECYCLE.admitting:
            return
        self._spec_ids.add(spec_id)
        load = _Load(spec_id)
        load.task = LIFECYCLE.keep(asyncio.create_task(self._run(load, run), name="early load"))
        self._loads.append(load)

    async def _run(self, load: _Load, run: Callable[[], Awaitable[Mapping[str, Any]]]) -> None:
        _current_load.set(load)
        early_call.set(True)
        started = time.monotonic()
        outcome = _CANCELLED
        try:
            with work_span(EARLY_LOAD_SPAN, {"spec_id": load.spec_id}) as note:
                try:
                    result = await run()
                    outcome = (
                        str(result.get("code") or HarnessCode.UNSPECIFIED.value)
                        if "refusal" in result
                        else "ok"
                    )
                except Exception as exc:
                    outcome = type(exc).__name__
                    # The type and place alone, since a message can quote the question or the data.
                    logger.warning(
                        "early load fault: spec_id=%s raised %s at %s",
                        load.spec_id,
                        outcome,
                        _raised_at(exc),
                    )
                finally:
                    ended_by = "none"
                    if load.ended_by is not None:
                        ended_by, outcome = load.ended_by
                    record = {
                        "outcome": outcome,
                        "ended_by": ended_by,
                        "elapsed_s": round(time.monotonic() - started, 3),
                    }
                    note(record)
                    logger.info("early load: %s", _fields({"spec_id": load.spec_id, **record}))
        finally:
            if self._closed:
                # The segment's last flush may have passed, and none is left after it.
                start_telemetry_flush()

    async def keep(
        self,
        tool: str,
        arguments: Mapping[str, object],
        call: Callable[[], Awaitable[Any]],
        *,
        refused: Callable[[Any], str | None],
    ) -> Any:
        """The answer held for this call, else that of `call`, which is made and held. Raises
        `asyncio.CancelledError` when the call raised or was refused, which cancels the load.
        """
        load = _current_load.get()
        assert load is not None, "only an early load's own fetch keeps a call"
        if load.cancelled:
            raise asyncio.CancelledError
        held = self._calls.get(_key(tool, arguments))
        if held is None:
            held = _Call(load, refused)
            held.task = LIFECYCLE.keep(asyncio.create_task(_made(call), name=f"early {tool}"))
            held.task.add_done_callback(_read_exception)
            load.calls.append(held)
            self._calls[_key(tool, arguments)] = held
        assert held.task is not None
        try:
            await asyncio.wait({held.task})
        except asyncio.CancelledError:
            load.cancel()
            raise
        failure = held.failure()
        if failure is not None:
            if failure != _CANCELLED:
                load.ended_by = (tool, failure)
            load.cancel()
            raise asyncio.CancelledError
        return held.task.result()

    async def claim(self, tool: str, arguments: Mapping[str, object]) -> Any | None:
        """The answer held for this very call, handed out once, waiting for a call still running. On
        `None` the caller makes the call. A claimer cancelled while it waits cancels the load.
        """
        held = self._calls.pop(_key(tool, arguments), None) if self._calls else None
        if held is None:
            return None
        assert held.task is not None
        running = not held.task.done()
        started = time.monotonic()
        if running:
            try:
                await asyncio.wait({held.task})
            except asyncio.CancelledError:
                held.load.cancel()
                raise
        answer = held.answer()
        claim = {
            "tool": tool,
            "spec_id": _spec_id(arguments),
            "load_spec_id": held.load.spec_id,
            "state": "running" if running else "finished",
            "waited_s": round(time.monotonic() - started, 3) if running else 0.0,
            "used": answer is not None,
            "refetch_after_wait": running and answer is None,
            "turn_id": current_caller_turn().turn,
        }
        if tool == "get_data" and answer is not None:
            served = served_frame_ref(answer.structured_content or {})
            claim["served_spec_id"] = served["spec_id"]
            claim["served_content_version"] = served["content_version"]
        logger.info("early load claim: %s", _fields(claim))
        record_span(CLAIM_SPAN, claim)
        return answer

    def close(self) -> None:
        self._closed = True
        for load in self._loads:
            load.cancel()
        self._loads.clear()
        self._calls.clear()


async def _made(call: Callable[[], Awaitable[Any]]) -> Any:
    return await call()


# `None` outside a segment.
current_early_loads: ContextVar[EarlyLoads | None] = ContextVar("current_early_loads", default=None)


def start_early_load(spec_id: str, run: Callable[[], Awaitable[Mapping[str, Any]]]) -> None:
    """Does nothing outside a segment."""
    if (loads := current_early_loads.get()) is not None:
        loads.start(spec_id, run)


async def claim_early(tool: str, arguments: Mapping[str, object]) -> Any | None:
    """`None` outside a segment."""
    loads = current_early_loads.get()
    return None if loads is None else await loads.claim(tool, arguments)


async def keep_early(
    tool: str,
    arguments: Mapping[str, object],
    call: Callable[[], Awaitable[Any]],
    *,
    refused: Callable[[Any], str | None],
) -> Any:
    loads = current_early_loads.get()
    assert loads is not None, "an early load runs in the context of the segment that started it"
    return await loads.keep(tool, arguments, call, refused=refused)


@dataclass(frozen=True, kw_only=True)
class EarlyLoadSurface:
    """An `early` surface has its answers kept. The model's takes a kept answer and records it as
    its result.
    """

    bare: ToolSurface
    early: bool

    async def list_tools(self) -> list[ToolSchema]:
        return await self.bare.list_tools()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if self.early:
            return await keep_early(
                op,
                arguments,
                lambda: self.bare.call_tool(op=op, arguments=arguments, on_progress=on_progress),
                refused=lambda answer: (
                    (refusal_code(answer.structured_content) or HarnessCode.UNSPECIFIED.value)
                    if answer.is_error
                    else None
                ),
            )
        held = await claim_early(op, arguments)
        if held is None:
            return await self.bare.call_tool(op=op, arguments=arguments, on_progress=on_progress)
        record_tool_result(op, is_error=False, structured_content=held.structured_content)
        return held


__all__ = [
    "EarlyLoadSurface",
    "EarlyLoads",
    "claim_early",
    "current_early_loads",
    "keep_early",
    "start_early_load",
]
