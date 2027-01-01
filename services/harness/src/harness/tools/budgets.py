"""The turn's tool budgets and spend, and the fetch licence, window and kind reads the orchestrator's tools count against them."""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Awaitable, Coroutine, Mapping
from typing import Any

import httpx2
from analysis_mcp.opspec.identity import OP_SPEC_HASH_PREFIX
from common.mcp.refusal import RetryMode
from mcp import MCPError

from harness.cards.charts.rows import KindAsk, KindsUnread, member_kinds
from harness.pipeline.contracts import HarnessCode, harness_retry_mode
from harness.pipeline.stated_scope import (
    StatedScopeReader,
    read_stated_scope,
    settle_stated_scope_read,
    turn_licence,
)
from harness.pipeline.surface.tool_surface import ToolSurfaceUnavailableError
from harness.pipeline.window_copy import read_as_stored
from harness.plan.search.answer import pin_block_held_back
from harness.plan.terms.licence import Licence, closed_range, include_for
from harness.tools.call import OrchestratorCall
from harness.tools.texts import ANSWER_NOW, ASK_AGAIN, LEFT_OUT
from harness.turn.executor import Executor
from harness.turn.price_gate import turn_time_left
from harness.turn.slots.budgets import count_call, turn_budgets
from harness.turn.slots.frames import frame_store_ref, stated_store_ref
from harness.turn.slots.keys import ORCHESTRATOR_CALLS_SLOT

logger = logging.getLogger(__name__)


async def within[T](call: Awaitable[T], seconds: float | None) -> T:
    """Raises `TimeoutError` past `seconds`, and at once with none left, `call` not run."""
    if seconds is None:
        return await call
    if seconds <= 0:
        if isinstance(call, Coroutine):
            call.close()
        raise TimeoutError
    async with asyncio.timeout(seconds):
        return await call


def stated_frames(data: Mapping[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Each frame as (frame ref, store ref), the store ref `None` where the executor states none."""
    refs = data.get("frame_refs") or []
    return list(zip(refs, data.get("store_refs") or [None] * len(refs), strict=True))


async def _turn_licence(call: OrchestratorCall, reader: StatedScopeReader | None) -> Licence:
    """The licence the turn has, once the words read Studio started as the turn opened is taken. A
    read that raises is logged and licenses nothing, and the fetch goes on without `include`.
    """
    try:
        await settle_stated_scope_read(call.state)
        if reader is not None:
            await read_stated_scope(call.state, reader)
    except Exception:
        logger.exception("fetch: the turn's words were not read; nothing is licensed")
        return Licence()
    return turn_licence(call.state)


async def licensed_window(
    call: OrchestratorCall,
    window: Mapping[str, Any],
    block: Mapping[str, Any] | None,
    reader: StatedScopeReader | None,
) -> tuple[dict[str, Any], str | None]:
    """`window` with the `include` the turn's licence grants, and the note the fetch result states,
    `None` for none.

    `include` serves partly reported or projected years. Whatever the model or Search wrote, it is
    replaced by the one a plan's retrieval of the same years would have. Only a range with both ends
    has one. The note names the classes asked for that the licence does not grant and the read may
    reach.
    """
    asked = include if isinstance(include := window.get("include"), list) else []
    narrowed = {key: value for key, value in window.items() if key != "include"}
    years = closed_range(window)
    if years is None:
        note = (
            "Fetched without `include`: only a range with a start and an end year "
            "serves partly reported or projected years."
        )
        return narrowed, note if asked else None
    start, end = years
    licence = await _turn_licence(call, reader)
    runs = None if block is None else pin_block_held_back(block)
    if granted := include_for(start, end, licence=licence, runs=runs):
        narrowed["include"] = list(granted)
    held = {run.kind for run in runs or () if run.start_year <= end and start <= run.end_year}
    left_out = [kind for kind in asked if kind not in granted and (runs is None or kind in held)]
    if not left_out:
        return narrowed, None
    words = " or ".join(LEFT_OUT.get(kind, str(kind)) for kind in left_out)
    return narrowed, (
        f"Fetched without the {words} years, which the user's words have not licensed, so "
        "the figures end at the newest complete year."
    )


async def served_pairs(executor: Executor, ask: KindAsk) -> list[dict[str, Any]] | None:
    """The store pairs of the frames a kinds read served, `None` when the call failed, ran past its
    deadline or was refused for good. Raises `KindsUnread` when it was refused for now.
    """
    arguments = ask.arguments

    async def stored(read: dict[str, Any]) -> dict[str, Any]:
        return await executor(tool=ask.tool, args=read)

    try:
        if ask.tool == "get_data":
            data, _ = await read_as_stored(arguments, stored)
        else:
            data = await stored(arguments)
    except (MCPError, httpx2.TransportError, ToolSurfaceUnavailableError):
        logger.warning("make_charts: the kind read of %s failed", arguments, exc_info=True)
        return None
    if data.get("outcome") != "ok":
        refusal = data.get("refusal") or {}
        if refusal.get("retry_mode") == RetryMode.RETRY_AFTER_DELAY.value:
            raise KindsUnread(f"{ask.tool} refused the kinds read {arguments} for now")
        logger.warning("make_charts: the kind read of %s was refused", arguments)
        return None
    return [
        frame_store_ref({"ref": ref, "store_ref": store_ref})
        for ref, store_ref in stated_frames(data)
    ]


class _TurnTimeSpent(Exception):  # noqa: N818 -- named for the state, as `KindsUnread` is
    """A read a chart's cut needed ran out of the turn's time."""


async def read_kinds(
    frame: Mapping[str, Any], executor: Executor
) -> dict[str, dict[str, str]] | None:
    """Each typed role's members' kinds in the registered `frame`, `None` when the read gives none.
    A dataset frame with no complete store pair names no mint record, so its fetch is asked again
    with `place_types`.

    Raises `KindsUnread` when the read failed for now, and `_TurnTimeSpent` when it ran out of the
    turn's time.
    """
    read = functools.partial(served_pairs, executor)
    arguments = _fetched_again(frame) if names_no_record(frame) else None
    try:
        return await within(
            member_kinds(frame_store_ref(frame), read, arguments=arguments), turn_time_left()
        )
    except TimeoutError:
        raise _TurnTimeSpent from None


def _fetched_again(frame: Mapping[str, Any]) -> KindAsk:
    """The fetch of `frame` again with `place_types`, its edit included. A frame a plan step
    registered has no fetch arguments, so its spec alone is read.
    """
    args = frame.get("fetch_args") or {"spec_id": str(frame["ref"]["spec_id"])}
    return KindAsk("get_data", {**args, "place_types": True})


def names_no_record(frame: Mapping[str, Any]) -> bool:
    """Whether `frame` is a dataset frame with no complete store pair, so it is read by its frame
    ref, which names no mint record.
    """
    spec_id = str(frame["ref"]["spec_id"])
    return stated_store_ref(frame) is None and not spec_id.startswith(OP_SPEC_HASH_PREFIX)


def budgets(call: OrchestratorCall) -> dict[str, int]:
    return turn_budgets(call.state)


def used(call: OrchestratorCall, key: str) -> int:
    return int(ORCHESTRATOR_CALLS_SLOT.read(call.state).get(key, 0))


def failed(code: HarnessCode, error: str, *, retry_mode: RetryMode | None = None) -> dict[str, Any]:
    """`error` is the model's reason, and the user's line is worded from `code` and its retry mode."""
    mode = retry_mode or harness_retry_mode(code)
    return {"error": error, "code": code.value, "retry_mode": mode.value}


def service_failed(body: Mapping[str, Any], error: str) -> dict[str, Any]:
    """A tool's failed answer under the service's code and retry mode, or `unspecified` when it
    states no code.
    """
    stated = {key: str(body[key]) for key in ("code", "retry_mode") if body.get(key)}
    if "code" not in stated:
        return failed(HarnessCode.UNSPECIFIED, error)
    return {"error": error, **stated}


def figures_unread() -> dict[str, Any]:
    """Stands in for a drawn card's figures when they could not be read, so the reply states none."""
    code = HarnessCode.FIGURES_UNREAD
    return {
        "reply_figures": [],
        "code": code.value,
        "retry_mode": harness_retry_mode(code).value,
        "figures_unread": (
            "This card is on the canvas, but what it holds could not be read back. State "
            "no value of it in the reply, and do not draw it again."
        ),
    }


def spend(call: OrchestratorCall, tool: str, *, named: str | None = None) -> dict[str, Any] | None:
    """Count one call under the budget `tool`, or return the failed answer when it is spent."""
    spent = used(call, tool)
    limit = budgets(call)[tool]
    if spent >= limit:
        again = f" {ASK_AGAIN}" if tool == "plan" and limit else ""
        return failed(
            HarnessCode.TOOL_BUDGET_SPENT,
            f"{named or tool} has been called {spent} time(s) this turn, its limit. "
            f"{ANSWER_NOW}{again}",
        )
    count_call(call.state, tool)
    return None


def charts_spent(call: OrchestratorCall) -> dict[str, Any] | None:
    limits = budgets(call)
    drew = used(call, "make_charts")
    if drew >= limits["make_charts"]:
        return failed(
            HarnessCode.TOOL_BUDGET_SPENT,
            f"make_charts has drawn charts in {drew} call(s) this turn, its limit. {ANSWER_NOW}",
        )
    failures = used(call, "make_charts_failed")
    if failures >= limits["make_charts_failed"]:
        return failed(
            HarnessCode.TOOL_BUDGET_SPENT,
            f"make_charts has drawn nothing in {failures} call(s) since a frame last arrived, "
            f"the limit for calls that draw nothing. {ANSWER_NOW}",
        )
    return None
