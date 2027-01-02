from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any

import rfc8785
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from common.mcp.search_gap import GAPS, Gap
from common.service.flight import wait_within

from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    ToolSurface,
    ToolSurfaceUnavailableError,
)
from harness.plan.state.plan_slots import discovery_time_left

SEARCH = "search"


class DefinitionNotResolvedError(RuntimeError):
    """data-mcp's `resolve_definition` gave no part for an identity. The message is the refusal's,
    or says so in words a user reads.

    `retryable` is whether the same call can succeed later, and `not_issued` whether the planner
    entry had no time left to make it. `cause` and `alternatives`, each `(ref, label)`, are the
    refusal's.
    """

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        refused: bool = False,
        code: str | None = None,
        not_issued: bool = False,
        no_part: bool = False,
        cause: str | None = None,
        alternatives: tuple[tuple[str, str], ...] = (),
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.refused = refused
        self.code = code
        self.not_issued = not_issued
        self.no_part = no_part
        self.cause = cause
        self.alternatives = alternatives
        self.detail = detail


class CutCalls:
    """The calls a planner entry cut off for lack of time and left running, by op and arguments.

    Search often answers a cut `resolve_definition` moments later, and the definition it stores is
    the same whichever call stores it, so the next same call of the entry takes the kept task. A
    call is kept from the moment it is issued, so a caller cancelled mid-await leaves it here too,
    and `close` cancels what is left, so no call outlives the entry.
    """

    def __init__(self) -> None:
        self._tasks: dict[bytes, asyncio.Task[ToolCallResult]] = {}

    def keep(self, key: bytes, task: asyncio.Task[ToolCallResult]) -> None:
        held = self._tasks.get(key)
        if held is not None and held is not task:
            held.cancel()
        self._tasks[key] = task

    def release(self, key: bytes, task: asyncio.Task[ToolCallResult]) -> None:
        if self._tasks.get(key) is task:
            del self._tasks[key]

    def take(self, key: bytes) -> asyncio.Task[ToolCallResult] | None:
        return self._tasks.pop(key, None)

    async def close(self) -> None:
        tasks = list(self._tasks.values())
        self._tasks.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


# Unset outside a planner entry.
current_cut_calls: ContextVar[CutCalls | None] = ContextVar("cut_calls", default=None)


async def call_within_entry(
    surface: ToolSurface,
    *,
    op: str,
    arguments: Mapping[str, object],
    keep_when_cut: bool = False,
) -> ToolCallResult:
    """Call `op` on `surface`, cut off when the planner entry it serves needs the time. With no time
    left the call is not issued.

    With `keep_when_cut` a cut call keeps running, and a later call with the same `op` and
    `arguments` waits on it. One that has answered by then is served even with no time left.

    Raises:
        ToolSurfaceUnavailableError: If the call did not complete, was cut off or was never issued.
    """
    time_left = discovery_time_left()
    if time_left is None:
        return await surface.call_tool(op=op, arguments=arguments)
    cut_calls = current_cut_calls.get() if keep_when_cut else None
    if cut_calls is None:
        if time_left <= 0:
            raise _no_time_left(op)
        try:
            async with asyncio.timeout(time_left):
                return await surface.call_tool(op=op, arguments=arguments)
        except TimeoutError as exc:
            raise _cut_off(op, time_left) from exc

    key = canonical({"tool": op, "arguments": dict(arguments)})
    task = cut_calls.take(key)
    if task is not None and task.done():
        return task.result()
    if time_left <= 0:
        if task is not None:
            cut_calls.keep(key, task)
        raise _no_time_left(op)
    if task is None:
        task = asyncio.ensure_future(surface.call_tool(op=op, arguments=arguments))
    # Kept while awaited, so a cut or a cancelled caller leaves it for the entry's `CutCalls.close`.
    cut_calls.keep(key, task)
    try:
        return await wait_within(task, time_left)
    except TimeoutError as exc:
        raise _cut_off(op, time_left) from exc
    finally:
        if task.done():
            cut_calls.release(key, task)


async def search_within_entry(
    surface: ToolSurface, arguments: Mapping[str, object]
) -> ToolCallResult:
    """Search, once more where Search ran out of time for a part and the planner entry has time
    left. The first answer stands where the second is refused or gives none.

    Raises:
        ToolSurfaceUnavailableError: If the first search did not complete.
    """
    answer = await call_within_entry(surface, op=SEARCH, arguments=arguments)
    if not _ran_out_of_time(answer):
        return answer
    try:
        again = await call_within_entry(surface, op=SEARCH, arguments=arguments)
    except ToolSurfaceUnavailableError:
        return answer
    return answer if again.is_error else again


def _ran_out_of_time(answer: ToolCallResult) -> bool:
    held = None if answer.is_error else (answer.meta or {}).get(SEARCH_ANSWER_META_KEY)
    parts = held.get("parts") if isinstance(held, Mapping) else None
    refusals = [
        part.get("refusal")
        for part in (parts if isinstance(parts, list) else [])
        if isinstance(part, Mapping)
    ]
    return any(
        isinstance(refusal, Mapping) and GAPS.get(str(refusal.get("code"))) is Gap.TIMED_OUT
        for refusal in refusals
    )


class NoTimeLeftError(ToolSurfaceUnavailableError):
    """A call never issued, the planner entry having no time left for it. Always retryable, since a
    later entry has its time.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


def _no_time_left(op: str) -> NoTimeLeftError:
    return NoTimeLeftError(f"{op!r} was not called: the planner entry has no time left for it")


def _cut_off(op: str, time_left: float) -> ToolSurfaceUnavailableError:
    return ToolSurfaceUnavailableError(
        f"{op!r} did not answer in the {time_left:.0f} s the planner entry had left",
        retryable=True,
    )


# Each part Search answered a `resolve_definition` call of the turn with, keyed by this prefix and the
# sha256 of the call's arguments. A plan card switch that fails keeps the parts.
RESOLVED_STATE_PREFIX = "translator:resolved:"
# When the call answering a part was made, under the same sha256. A part stored with no time reads
# as answered at no known time.
RESOLVED_AT_STATE_PREFIX = "translator:resolved_at:"


def canonical(value: Mapping[str, Any]) -> bytes:
    """`value` as RFC 8785 canonical JSON. It refuses a value that is not JSON only when it runs,
    since tool arguments are typed `object`.
    """
    return rfc8785.dumps(dict(value))
