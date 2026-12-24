"""Surface calls within the entry budget: `CutCalls`, `call_within_entry`, `search_within_entry`
and their errors."""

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
    """data-mcp's `resolve_definition` gave no part for an identity, for the reason the message states.

    `retryable` is whether the same call can succeed later: data-mcp or the
    Search API could not be reached, or the definition store could not take
    the write; the message is the refusal's. Otherwise Search refused the
    identity (`refused`) or answered it with no part, and the message says
    so in words a user reads, naming the refusal's code when it states one.
    `code` is that code, `None` when the refusal states none or nothing was
    refused. `not_issued` is whether the call was never made, the planner
    entry having no time left for it (`NoTimeLeftError`). `no_part` is whether
    Search answered with no part. `cause` and `alternatives` are the refusal's
    own cause code and the options it offers in place of the one asked for, each
    `(ref, label)`, as a whole request's refusal states them. `detail` is the
    refusal's own words (data-mcp's `fix.detail`), `None` where it states none.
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

    A `resolve_definition` the request's wall-clock bound cuts is shielded rather than
    cancelled, since Search often answers it moments later (a cold member
    walk) and the definition it stores is the same whichever call stores it.
    The next call with the same op and arguments in the same entry takes
    the kept task (`call_within_entry`) and is served its answer once it
    has one. A call is kept from the moment it is issued until it finishes,
    so a caller cancelled mid-await leaves it here too. `close` cancels
    whatever is still kept, so no call outlives the entry.
    `harness.agents.host.adapter.PlannerAdapter.__call__` opens one per entry through
    `current_cut_calls`.
    """

    def __init__(self) -> None:
        self._tasks: dict[bytes, asyncio.Task[ToolCallResult]] = {}

    def keep(self, key: bytes, task: asyncio.Task[ToolCallResult]) -> None:
        """Hold `task` for the next call `key` names, cancelling another task held there."""
        held = self._tasks.get(key)
        if held is not None and held is not task:
            held.cancel()
        self._tasks[key] = task

    def release(self, key: bytes, task: asyncio.Task[ToolCallResult]) -> None:
        """Stop holding `task` under `key`; a different task held there stays."""
        if self._tasks.get(key) is task:
            del self._tasks[key]

    def take(self, key: bytes) -> asyncio.Task[ToolCallResult] | None:
        """The task kept for `key`, no longer kept; `None` when none is."""
        return self._tasks.pop(key, None)

    async def close(self) -> None:
        """Cancel every kept task and wait for each to finish."""
        tasks = list(self._tasks.values())
        self._tasks.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


# The `CutCalls` of the planner entry the current call runs in; unset outside one.
current_cut_calls: ContextVar[CutCalls | None] = ContextVar("cut_calls", default=None)


async def call_within_entry(
    surface: ToolSurface,
    *,
    op: str,
    arguments: Mapping[str, object],
    keep_when_cut: bool = False,
) -> ToolCallResult:
    """Call `op` on `surface`, cut off when the planner entry it serves needs the time.

    Inside a planner entry the call may take `harness.plan.state.plan_slots.discovery_time_left`
    seconds, and the surface's own timeout, the capability row's
    `call_timeout_s`, caps it as everywhere else. With no time left the call is
    not issued. Outside an entry it takes the row's timeout alone.

    With `keep_when_cut` and an entry holding `current_cut_calls`, a cut call
    keeps running there, and a later call with the same `op` and
    `arguments` waits on it within the time then left. A kept call that has
    answered by then serves that answer even with no time left.

    Raises:
        ToolSurfaceUnavailableError: If the call did not complete, including
            one cut off for, or never issued for lack of, the entry's time.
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
    # Held while awaited, so a cut or a cancelled caller leaves it for the
    # entry's `CutCalls.close`; a finished call is served or raised here.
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
    """Search with `arguments` (`call_within_entry`), once more where Search ran out of time
    for a part and the planner entry has time left.

    The second search takes the time the entry has left then, as any call does. The first
    answer stands where the second is refused or gives none.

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
    """Whether Search's `answer` refuses a part because its own read ran out of time."""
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
    """A call `call_within_entry` never issued, the planner entry having no time left for it.

    A later entry has its own time, so it is always retryable.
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


# The prefix of the key each part Search answered a `resolve_definition` call
# of the turn with is stored under, followed by the sha256 of the call's
# arguments (`resolving_once`). A Studio turn runs on one conversation's
# state (`harness.studio.routes.segment.run_segment`), so the parts last the turn: every invocation of it
# (the first message, each plan card switch, the approval) is served what an
# earlier one was answered, on any instance, and the next turn starts empty.
# A part is written once, when it is resolved. A switch that fails or is
# stopped keeps them: `harness.agents.host.switch_outcome.restore` puts back the drafting
# state without them, so the parts Search answered meanwhile stay.
RESOLVED_STATE_PREFIX = "translator:resolved:"
# Where the time the call answering a part under `RESOLVED_STATE_PREFIX` was
# made is kept, under the same sha256, and kept by a failed switch the same
# way. A part stored with no time reads as answered at no known time.
RESOLVED_AT_STATE_PREFIX = "translator:resolved_at:"


def canonical(value: Mapping[str, Any]) -> bytes:
    """`value` as RFC 8785 canonical JSON. Tool arguments are typed `object`, which
    `rfc8785.dumps`'s JSON type cannot admit statically; it refuses a value that is
    not JSON when it runs."""
    return rfc8785.dumps(dict(value))
