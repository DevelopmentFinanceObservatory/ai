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
from common.reading.held_note import held_lines
from mcp import MCPError

from harness.cards.charts.rows import KindsUnread, member_kinds
from harness.pipeline.contracts import HarnessCode, harness_retry_mode
from harness.pipeline.stated_scope import (
    StatedScopeReader,
    read_stated_scope,
    settle_stated_scope_read,
    turn_licence,
)
from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError
from harness.plan.search.answer import pin_block_held_back
from harness.plan.terms.licence import Licence, closed_range, include_for
from harness.tools.call import OrchestratorCall
from harness.tools.texts import ANSWER_NOW, LEFT_OUT
from harness.turn.executor import Executor
from harness.turn.price_gate import turn_time_left
from harness.turn.slots.budgets import count_call, turn_budgets
from harness.turn.slots.frames import frame_store_ref, stated_store_ref
from harness.turn.slots.keys import ORCHESTRATOR_CALLS_SLOT

logger = logging.getLogger(__name__)


async def within[T](call: Awaitable[T], seconds: float | None) -> T:
    """`call` awaited within `seconds`, unbounded for `None`. Raises
    `TimeoutError` past them, and at once with none left, `call` not run."""
    if seconds is None:
        return await call
    if seconds <= 0:
        if isinstance(call, Coroutine):
            call.close()
        raise TimeoutError
    async with asyncio.timeout(seconds):
        return await call


def stated_frames(data: Mapping[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Each frame of a `get_data` outcome as its (frame ref, store ref), the
    store ref `None` where the executor states no `store_refs`."""
    refs = data.get("frame_refs") or []
    return list(zip(refs, data.get("store_refs") or [None] * len(refs), strict=True))


def period_note_entry(held: Mapping[str, Any]) -> dict[str, str]:
    """The `period_note` of a `get_data` outcome or an earlier `fetch` as the
    entry a `fetch` result carries; empty when `held` states none."""
    note = held.get("period_note")
    return {"period_note": note} if note else {}


def held_entry(surface: ToolSurface | None, data: Mapping[str, Any]) -> dict[str, list[str]]:
    """The `held` lines of a `get_data` outcome as the entry a `fetch` result
    carries: one data line per partial or projected run the manifests of its
    frames state that their windows reach (`common.reading.held_note.held_lines`), the
    lines data-mcp's get_data digest shows, read from the manifests `surface`
    recorded (`retrieval_manifest`). The line naming the `include` that serves
    a run left out is not among them, since `fetch` sets `include` from the
    user's words (`licensed_window`). Empty when no run is reached or
    `surface` records no manifests."""
    manifest_of = getattr(surface, "retrieval_manifest", None)
    if manifest_of is None:
        return {}
    manifests = [
        manifest
        for ref in data.get("frame_refs") or ()
        if (manifest := manifest_of(frame_ref=ref)) is not None
    ]
    lines = held_lines(manifests)
    return {"held": lines} if lines else {}


async def _turn_licence(call: OrchestratorCall, reader: StatedScopeReader | None) -> Licence:
    """The licence the turn holds (`harness.pipeline.stated_scope.turn_licence`), once the
    read Studio started as the turn opened is taken (`settle_stated_scope_read`) and the words read
    with `reader` where one
    is configured. `read_stated_scope` answers a held reading or failure without
    calling Search, except that it reads a first failure that can pass once more.
    A read that raises, such as a reading outside the reader's contract, is logged
    and licenses nothing for the fetch, which goes on without `include`."""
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
    """`window` with the `include` the turn's licence grants, and the note the
    fetch result carries, `None` for none.

    `include` serves a source's partly reported or projected years
    (`common.apis.held_back`). Whatever the model or Search wrote, it is replaced by
    the one a plan's retrieval of the same years would carry
    (`harness.plan.terms.licence.include_for`, over the runs `block`, the spec block, states
    and the licence `_turn_licence` reads). Only a range with both ends carries
    one (`harness.plan.terms.licence.closed_range`). A chip's turn reads the licence
    unchanged, and a typed turn whose words could not be read licenses none.
    The note names the classes `window`'s own `include` asked for that the
    licence does not grant and the read reaches a run of, or, where no block
    states the runs, every such class.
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


async def served_pairs(
    executor: Executor, arguments: dict[str, Any]
) -> list[dict[str, Any]] | None:
    """The store pairs of the frames a kinds read's `get_data` call `arguments` served
    through `executor` (`harness.cards.charts.rows.KindRead`), None when the call failed, ran
    past its deadline or was refused for good.

    Raises:
        KindsUnread: `get_data` refused the read for now (`retry_after_delay`), such as
            a mint still running or no mint slot free.
    """
    try:
        data = await executor(tool="get_data", args=arguments)
    except (MCPError, httpx2.TransportError, ToolSurfaceUnavailableError):
        logger.warning("make_charts: the kind read of %s failed", arguments, exc_info=True)
        return None
    if data.get("outcome") != "ok":
        refusal = data.get("refusal") or {}
        if refusal.get("retry_mode") == RetryMode.RETRY_AFTER_DELAY.value:
            raise KindsUnread(f"get_data refused the kinds read {arguments} for now")
        logger.warning("make_charts: the kind read of %s was refused", arguments)
        return None
    return [
        frame_store_ref({"ref": ref, "store_ref": store_ref})
        for ref, store_ref in stated_frames(data)
    ]


class _TurnTimeSpent(Exception):  # noqa: N818 -- named for the state, as `KindsUnread` is
    """A read a chart's cut needed ran out of the turn's time (`turn_time_left`)."""


async def read_kinds(
    frame: Mapping[str, Any], executor: Executor
) -> dict[str, dict[str, str]] | None:
    """Each typed role's members' kind or type cells of the registered `frame`, its
    own retrieval minted again with `place_types` (`harness.cards.charts.rows.member_kinds`),
    as `/mcp` reads them, within the time left of the turn, as a fetch's `get_data`
    call is (`turn_time_left`). A dataset frame registered with no complete store pair
    names no mint record, so its fetch is asked again with `place_types`
    (`_fetched_again`). None when the read gives none.

    Raises:
        KindsUnread: The read failed for now.
        _TurnTimeSpent: The read ran out of the turn's time.
    """
    read = functools.partial(served_pairs, executor)
    arguments = _fetched_again(frame) if names_no_record(frame) else None
    try:
        return await within(
            member_kinds(frame_store_ref(frame), read, arguments=arguments), turn_time_left()
        )
    except TimeoutError:
        raise _TurnTimeSpent from None


def _fetched_again(frame: Mapping[str, Any]) -> dict[str, Any]:
    """The `get_data` arguments of a kinds read of the registered `frame` that names no
    mint record, with `place_types`: the arguments of the fetch that retrieved it,
    scope included, or for a frame a plan step registered, which carries none, its
    spec alone."""
    args = frame.get("fetch_args") or {"spec_id": str(frame["ref"]["spec_id"])}
    return {**args, "place_types": True}


def names_no_record(frame: Mapping[str, Any]) -> bool:
    """Whether the registered `frame` is a dataset frame whose entry states no
    complete store pair (`stated_store_ref`), so it is read by its frame ref, which
    names no mint record."""
    spec_id = str(frame["ref"]["spec_id"])
    return stated_store_ref(frame) is None and not spec_id.startswith(OP_SPEC_HASH_PREFIX)


def budgets(call: OrchestratorCall) -> dict[str, int]:
    return turn_budgets(call.state)


def used(call: OrchestratorCall, key: str) -> int:
    return int(ORCHESTRATOR_CALLS_SLOT.read(call.state).get(key, 0))


def failed(code: HarnessCode, error: str, *, retry_mode: RetryMode | None = None) -> dict[str, Any]:
    """A tool's failed answer: `error` is the model's reason, and `code` with
    its retry mode is what the user's line for the failure is worded from.
    `retry_mode` states another mode than the code's own."""
    mode = retry_mode or harness_retry_mode(code)
    return {"error": error, "code": code.value, "retry_mode": mode.value}


def service_failed(body: Mapping[str, Any], error: str) -> dict[str, Any]:
    """A tool's failed answer for a service's refusal `body`: `error` beside
    the service's own code and retry mode, or `unspecified` when it states no
    code."""
    stated = {key: str(body[key]) for key in ("code", "retry_mode") if body.get(key)}
    if "code" not in stated:
        return failed(HarnessCode.UNSPECIFIED, error)
    return {"error": error, **stated}


def figures_unread() -> dict[str, Any]:
    """What the `make_charts` entry of a drawn card states in place of what it
    holds and its figures when they could not be read, with no figure a reply
    may state, under the code `figures_unread`."""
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
    """Count one call under the budget `tool`; the failed answer when it is
    spent. The answer names the call as `named`, which defaults to `tool`."""
    spent = used(call, tool)
    if spent >= budgets(call)[tool]:
        return failed(
            HarnessCode.TOOL_BUDGET_SPENT,
            f"{named or tool} has been called {spent} time(s) this turn, its limit. {ANSWER_NOW}",
        )
    count_call(call.state, tool)
    return None


def charts_spent(call: OrchestratorCall) -> dict[str, Any] | None:
    """The failed answer when either of make_charts' budgets is spent."""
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
