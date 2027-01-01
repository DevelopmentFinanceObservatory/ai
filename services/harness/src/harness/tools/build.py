"""The orchestrator's tools, over the resolver, executor and tool surface the workflow uses.

The model sees digests only, never rows. Frames are named to it by short ids kept in the turn's
state, so `make_charts` can only draw a frame this turn produced and described.

Calls per turn are capped, except `make_charts` calls that draw nothing, which are capped per frame
arrival: a fetch or plan hand-back that adds a frame clears their count.
"""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from harness.cards.charts.cuts import CutTitle
from harness.pipeline.stated_scope import StatedScopeReader
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.tools.arguments import (
    SEARCH_ARGUMENT_HINTS,
    validated_arguments,
)
from harness.tools.asks import build_ask_user
from harness.tools.call import OrchestratorCall
from harness.tools.charts import build_charts
from harness.tools.early import EarlyFetch, early_load
from harness.tools.fetch import build_fetch
from harness.tools.plan import build_plan
from harness.tools.recall import build_recall
from harness.tools.reference import build_explain_dfo, build_get_skill, build_sources
from harness.tools.search import Resolver, build_search
from harness.turn.conversation.state import CardRemoval
from harness.turn.executor import Executor

TOOL_NAMES = (
    "search",
    "fetch",
    "make_charts",
    "ask_user",
    "plan",
    "get_skill",
    "explain_dfo",
    "sources",
    "recall",
    "remove_cards",
)


@dataclass(frozen=True)
class ToolContext:
    """What every tool of one `build_orchestrator_tools` call reads. `chart_locks` is taken through
    `_canvas_lock`.
    """

    resolver: Resolver
    executor: Executor
    surface: ToolSurface | None
    sources_surface: ToolSurface | None
    definition_surface: ToolSurface | None
    recall_part: Callable[..., Awaitable[dict[str, Any]]] | None
    canvas_series: Callable[[], list[str]] | None
    canvas_cards: Callable[[], list[dict[str, Any]]] | None
    cut_titles: Callable[[], list[CutTitle]] | None
    remove_cards: Callable[..., Awaitable[CardRemoval]] | None
    stated_scope: StatedScopeReader | None
    chart_locks: weakref.WeakValueDictionary[str, asyncio.Lock]
    deciding: dict[tuple[str, str], asyncio.Future[None]]
    _canvas_lock: Callable[[OrchestratorCall], asyncio.Lock]


def build_orchestrator_tools(
    *,
    resolver: Resolver,
    executor: Executor,
    surface: ToolSurface | None = None,
    sources_surface: ToolSurface | None = None,
    definition_surface: ToolSurface | None = None,
    recall_part: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    canvas_series: Callable[[], list[str]] | None = None,
    canvas_cards: Callable[[], list[dict[str, Any]]] | None = None,
    cut_titles: Callable[[], list[CutTitle]] | None = None,
    remove_cards: Callable[..., Awaitable[CardRemoval]] | None = None,
    stated_scope: StatedScopeReader | None = None,
    early: EarlyFetch | None = None,
) -> list[Any]:
    """The orchestrator's tools, bound to this server's resolver, executor and tool surface.

    `sources_surface` and `definition_surface` must be bare surfaces, off the Activity feed, since
    the tool's call is the step the user sees. Without `definition_surface`, a `fetch` of a
    definition on record is refused. Without `canvas_cards` or `cut_titles`, only the cards drawn
    this turn are known. Without `stated_scope`, a typed turn the planner read no words of licenses
    no partly reported or projected years.
    """
    # One lock per turn, from a `make_charts` call's budget check to its count, so concurrent calls
    # are admitted on exact counts. `remove_cards` takes it too. An entry lasts while a call has its
    # lock.
    chart_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    # The future of each part's first fetch while it decides the part's prices. A fetch of the part
    # issued meanwhile waits on it.
    deciding: dict[tuple[str, str], asyncio.Future[None]] = {}

    def _canvas_lock(call: OrchestratorCall) -> asyncio.Lock:
        lock = chart_locks.get(call.turn_id)
        if lock is None:
            lock = chart_locks[call.turn_id] = asyncio.Lock()
        return lock

    ctx = ToolContext(
        resolver=resolver,
        executor=executor,
        surface=surface,
        sources_surface=sources_surface,
        definition_surface=definition_surface,
        recall_part=recall_part,
        canvas_series=canvas_series,
        canvas_cards=canvas_cards,
        cut_titles=cut_titles,
        remove_cards=remove_cards,
        stated_scope=stated_scope,
        chart_locks=chart_locks,
        deciding=deciding,
        _canvas_lock=_canvas_lock,
    )
    search = build_search(
        ctx, start_early_load=early_load(ctx, early) if early is not None else None
    )
    fetch = build_fetch(ctx)
    make_charts, remove_cards_tool = build_charts(ctx)
    ask_user = build_ask_user(ctx)
    plan = build_plan(ctx)
    get_skill = build_get_skill(ctx)
    explain_dfo = build_explain_dfo()
    sources = build_sources(ctx)
    recall = build_recall(ctx)

    return [
        validated_arguments(search, hints=SEARCH_ARGUMENT_HINTS),
        *(
            validated_arguments(tool)
            for tool in (
                fetch,
                make_charts,
                ask_user,
                plan,
                get_skill,
                explain_dfo,
                sources,
                recall,
                remove_cards_tool,
            )
        ),
    ]


__all__ = [
    "TOOL_NAMES",
    "build_orchestrator_tools",
]
