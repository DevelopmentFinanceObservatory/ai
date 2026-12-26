"""The orchestrator's tools, over the resolver, executor and tool surface the workflow uses.

`search` asks data-mcp's `search` once for every part of a question;
`fetch` retrieves one dataset and describes its frames; `make_charts`
draws on the canvas through the graph's own presentation checks;
`get_skill` loads a skill a search result named, and a file it links
with `path`; `recall` returns an earlier turn's plan record,
readings or a canvas component in full; `explain_dfo` reads dfo-faq, DFO's
own description of itself, beside the live counts of what DFO holds
(`harness.tools.reference`); `sources` reads data-mcp's catalogue of the datasets DFO
holds, or one dataset's documentation. `ask_user` and `plan` record one pending
action and hand off (`harness.tools.call.HANDED_OFF`): the orchestrator's run ends on the
call, and the turn pauses for the user's answer or runs the plan path.

The model sees digests only: part readings, frame views, one-line
summaries, and of a drawn card what it holds and the figures a reply may
state (`harness.cards.charts.reply_figures`). It sees no rows. Frames are named to it by short
ids (`harness.turn.slots.frames.frame_id_for`) kept in the turn's state, so `make_charts`
can only draw a frame `fetch` or an executed plan produced this turn, after
`describe_frame` answered for it. `search` also stores every part it
read, failed ones included, as a `harness.cards.records.text.SearchReading`
holding more than the model sees, and `fetch` adds its outcome to the
readings of its spec_id. A `fetch` of a spec_id with no stored block but a
definition on record, such as another count a search result offers, first
reads its own block from Search's answer for that definition
(`_recorded_block`), the way a plan's pin is read. A `fetch` that would retrieve what an earlier
`fetch` this turn retrieved returns that fetch's frames without a call
(`_fetch_key`). A `fetch` of a spec_id that a fetch or a plan step was
refused as `capability_unavailable` this turn is refused without a call. A
`get_data` call that does not complete, through a transport failure or an MCP
error, is a refusal the model may retry, as an unreachable skill read is.
Each tool's calls per turn are capped (`harness.turn.slots.budgets.BUDGETS`), except
`make_charts`' calls that draw nothing, which are capped per frame arrival: a
fetch or plan hand-back that adds a frame clears their count. The download
surface fetches one dataset and never plans.

A search that settles one dataset can start its `fetch` before the model asks
(`harness.tools.early`). What the model reads and the turn keeps is the same.

Every tool validates the model's arguments against its annotations before its
body runs (`harness.tools.arguments.validated_arguments`), so a malformed argument comes back to the
model as an error naming the field, and the body receives model instances.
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
    """What every orchestrator tool of one `build_orchestrator_tools` call reads: that
    call's arguments, its chart locks (`chart_locks`, taken through `_canvas_lock`)
    and the futures of the fetches deciding a part's prices (`deciding`)."""

    resolver: Resolver
    executor: Executor
    surface: ToolSurface | None
    dfo_faq_surface: ToolSurface | None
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
    dfo_faq_surface: ToolSurface | None = None,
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

    `dfo_faq_surface` is the surface `explain_dfo` reads dfo-faq and the
    counts of what DFO holds through, and `sources` the catalogue and a
    dataset's documentation: the bare one, off the Activity feed, since each
    tool's own call is the step the user sees. Left unset, `explain_dfo` says
    it cannot describe DFO and `sources` that it is not available.
    `definition_surface` is the surface `fetch` resolves a definition on
    record through (`_recorded_block`), the bare one, off the Activity feed,
    as the graph's `seed` node stores definitions. Left unset, such a fetch
    is refused.
    `recall_part` is the callable `harness.turn.conversation.store.live.make_recall_part` returns. Left
    unset, `recall` says there is nothing to recall from. `canvas_series` is the callable
    `harness.turn.conversation.store.live.make_canvas_series` returns; left unset, no series
    counts as on the canvas. `canvas_cards` is the callable
    `harness.turn.conversation.store.live.make_canvas_cards` returns; left unset, only the
    cards drawn this turn are known to be on the canvas. `cut_titles` is the callable
    `harness.turn.conversation.store.live.make_cut_titles` returns; left unset, a title
    copied from a cut card is known by the cards drawn this turn alone. `remove_cards` is the callable
    `harness.turn.conversation.store.live.make_remove_cards` returns; left unset, the tool
    says it is not available. `stated_scope` reads the turn's words for the
    licence a `fetch` window's `include` is computed from (`harness.tools.budgets.licensed_window`);
    left unset, a typed turn the planner read no words of licenses none. `early` is
    where the dataset a search settles is fetched before the model asks
    (`harness.tools.early`); left unset, nothing is fetched before the model asks.
    """
    # One lock per turn, held by a make_charts call from its budget
    # check to its count, so concurrent calls draw one after another and each
    # is admitted on exact counts, and by remove_cards while it takes cards
    # off and drops them from the turn's drawn cards. An entry lasts while a
    # call holds its lock.
    chart_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    # The future of each part's first fetch while it decides the part's
    # prices, by turn and part identity (`harness.turn.price_gate.serve_part`): a
    # fetch of the part
    # issued meanwhile waits on it. An entry lasts while its fetch decides.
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
        dfo_faq_surface=dfo_faq_surface,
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
    explain_dfo = build_explain_dfo(ctx)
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
