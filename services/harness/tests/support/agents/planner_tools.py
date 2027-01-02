"""Calls a planner tool's function in `harness.agents.planner.tools` by its name, as the served
planner does.

A bare `propose` refused for windowed copies of its pins asks route 5 for them and proposes again,
as the served planner's source reads do.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Any

from harness.agents.planner import tools as planner_functions
from harness.agents.planner.reads.source_reads import mint_window
from harness.agents.planner.session import SessionCall
from harness.agents.planner.submit.alignment.pins import (
    WindowsUnminted,
    WindowWanted,
    windows_wanted,
)
from harness.agents.planner.submit.chain import PROPOSE_PLAN as PROPOSE_PLAN_PROPOSER
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.tools import EndRun
from harness.agents.planner.translate.tool import Translate
from harness.pipeline.stated_scope import StatedScopeReader
from harness.pipeline.surface.skills import read_skill_page
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.plan.state.plan_slots import MINTED_WINDOWS_SLOT, MintedWindow
from harness.plan.state.slot import SessionState
from harness.plan.texts import PLANNER_ASK

from .route5_wholes import route5_wholes, through_route5

PROPOSE_PLAN = PROPOSE_PLAN_PROPOSER.call
GET_SKILL = "get_skill"


@dataclass(frozen=True)
class PlannerTool:
    """A planner tool, over the `translate`, `surface` and `stated_scope` the served planner gives
    its function. With `apis` off a call installs no dfo-apis client, so the process has only the
    one the test installed.
    """

    name: str
    translate: Translate | None = None
    surface: ToolSurface | None = None
    stated_scope: StatedScopeReader | None = None
    mints_windows: bool = True
    apis: bool = True


def planner_tools(
    *,
    translate: Translate | None = None,
    surface: ToolSurface | None = None,
    stated_scope: StatedScopeReader | None = None,
    mints_windows: bool = True,
    apis: bool = True,
) -> dict[str, PlannerTool]:
    """Each planner tool by its name.

    `propose_plan` only records the plan unless given `translate`. With `mints_windows` off it
    returns the refusal asking for windowed copies. `get_skill` needs a `surface`.
    """
    return {
        name: PlannerTool(
            name,
            translate=translate,
            surface=surface,
            stated_scope=stated_scope,
            mints_windows=mints_windows,
            apis=apis,
        )
        for name in (PLANNER_ASK, PROPOSE_PLAN, GET_SKILL)
    }


def session_call(tool_context: Any) -> SessionCall:
    return SessionCall(tool_context.records, tool_context.state, tool_context.function_call_id)


def end_run_on(tool_context: Any) -> EndRun:
    def end_run() -> None:
        tool_context.run_ended = True

    return end_run


_ASK_DEFAULTS: Mapping[str, Any] = {
    "candidates": [],
    "options": [],
    "recommended_spec_id": None,
    "rationale": None,
}
_ARGUMENTS: Mapping[str, frozenset[str]] = {
    PLANNER_ASK: frozenset({"message", *_ASK_DEFAULTS}),
    PROPOSE_PLAN: frozenset(field.name for field in fields(Proposal)),
    GET_SKILL: frozenset({"skill_id", "path", "offset", "digest"}),
}


def call_planner_tool(tool: PlannerTool, /, *, tool_context: Any, **arguments: Any) -> Any:
    """The tool's answer to `arguments`, a coroutine when its function is async. Every keyword must
    name one of the tool's arguments, so a misspelt one fails here.
    """
    unknown = set(arguments) - _ARGUMENTS[tool.name]
    assert not unknown, f"{tool.name} has no argument {sorted(unknown)}"
    return _call(tool, arguments, tool_context=tool_context)


async def serve_planner_tool(tool: PlannerTool, *, args: dict[str, Any], tool_context: Any) -> Any:
    taken = {name: value for name, value in args.items() if name in _ARGUMENTS[tool.name]}
    answer = _call(tool, taken, tool_context=tool_context)
    return await answer if inspect.isawaitable(answer) else answer


def _call(tool: PlannerTool, arguments: Mapping[str, Any], *, tool_context: Any) -> Any:
    call = session_call(tool_context)
    end_run = end_run_on(tool_context)
    if tool.name == PLANNER_ASK:
        return planner_functions.ask_user(call, end_run, **{**_ASK_DEFAULTS, **arguments})
    if tool.name == PROPOSE_PLAN:
        served = (
            (lambda answer: through_route5(tool.surface, tool_context.state, answer))
            if tool.apis
            else _unserved
        )
        if tool.translate is not None:
            return served(
                planner_functions.propose_and_translate(
                    call,
                    end_run,
                    arguments=arguments,
                    translate=tool.translate,
                    surface=tool.surface,
                    stated_scope=tool.stated_scope,
                )
            )
        if tool.surface is not None or tool.stated_scope is not None:
            return served(
                planner_functions.propose_reading_sources(
                    call, arguments, surface=tool.surface, stated_scope=tool.stated_scope
                )
            )
        result = planner_functions.propose(call, arguments)
        if not tool.apis or not tool.mints_windows or not windows_wanted(result):
            return result
        return _run(_proposed_with_windows(call, arguments, state=tool_context.state))
    if tool.name == GET_SKILL:
        assert tool.surface is not None, "get_skill reads through a tool surface"
        read = {
            name: value
            for name, value in arguments.items()
            if value is not None and (name != "offset" or value)
        }
        return read_skill_page(tool.surface, read)
    raise AssertionError(f"no planner tool is named {tool.name!r}")


async def _unserved[T](answer: Awaitable[T]) -> T:
    return await answer


def _run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    """`coroutine`'s result from synchronous code, in the caller's context. It runs in a separate
    thread when the caller's loop is running.
    """
    context = contextvars.copy_context()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return context.run(asyncio.run, coroutine)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(context.run, asyncio.run, coroutine).result()


def with_minted_windows[T](
    state: SessionState, attempt: Callable[[Mapping[str, MintedWindow]], T]
) -> T:
    while True:
        held = MINTED_WINDOWS_SLOT.read(state)
        try:
            return attempt(held)
        except WindowsUnminted as exc:
            if any(item.key in held for item in exc.wanted):
                raise
            _run(_minted(exc.wanted, state))


async def _minted(wanted: Iterable[WindowWanted], state: SessionState) -> None:
    async with route5_wholes(None, state):
        for item in wanted:
            if (refused := (await mint_window(item))(state)) is not None:
                raise AssertionError(f"route 5 did not copy {item.spec_id}: {refused}")


def with_window_copies(
    state: SessionState, attempt: Callable[[], dict[str, object]]
) -> dict[str, object]:
    """`attempt`'s answer, an admission on `state`, once route 5 answered every windowed copy it was
    refused for, each asked once.
    """
    return _run(_attempted_with_windows(attempt, state=state))


async def _proposed_with_windows(
    call: SessionCall, arguments: Mapping[str, Any], *, state: SessionState
) -> dict[str, object]:
    return await _attempted_with_windows(
        lambda: planner_functions.propose(call, arguments), state=state
    )


async def _attempted_with_windows(
    attempt: Callable[[], dict[str, object]], *, state: SessionState
) -> dict[str, object]:
    async with route5_wholes(None, state):
        while True:
            result = attempt()
            windows = windows_wanted(result)
            held = MINTED_WINDOWS_SLOT.read(state)
            if not windows or any(item.key in held for item in windows):
                return result
            for item in windows:
                if (refused := (await mint_window(item))(state)) is not None:
                    return refused
