"""The orchestrator's tools, over the resolver, executor and tool surface the workflow uses.

`search` asks data-mcp's `search` once for every part of a question;
`fetch` retrieves one dataset and describes its frames; `make_charts`
draws on the canvas through the graph's own presentation checks;
`get_skill` loads a skill a search result named, and a file it links
with `path`; `recall` returns an earlier turn's plan record,
readings or a canvas component in full; `explain_dfo` reads dfo-faq, DFO's
own description of itself, beside the live counts of what DFO holds
(`harness.dfo_faq`). `ask_user` and `plan` record one pending action and
hand off (`orchestrator.call.HANDED_OFF`): the orchestrator's run ends on the
call, and the turn pauses for the user's answer or runs the plan path.

The model sees digests only: part readings, frame views, one-line
summaries, and of a drawn card what it holds and the figures a reply may
state (`harness.reply_figures`). It sees no rows. Frames are named to it by short
ids (`harness.graph.state.frame_id_for`) kept in the turn's state, so `make_charts`
can only draw a frame `fetch` or an executed plan produced this turn, after
`describe_frame` answered for it. `search` also stores every part it
read, failed ones included, as a `harness.turn_records.SearchReading`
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
Each tool's calls per turn are capped (`harness.graph.state.BUDGETS`), except
`make_charts`' calls that draw nothing, which are capped per frame arrival: a
fetch or plan hand-back that adds a frame clears their count. The download
surface fetches one dataset and never plans.

Every tool validates the model's arguments against its annotations before its
body runs (`_validated_arguments`), so a malformed argument comes back to the
model as an error naming the field, and the body receives model instances.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import re
import weakref
from collections.abc import Awaitable, Callable, Collection, Coroutine, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from types import FunctionType
from typing import Annotated, Any, Literal, Protocol, get_args, get_type_hints

import httpx2
import pyarrow as pa
from analysis_mcp.frame_ref_resolution import read_derived_marker
from analysis_mcp.identity import OP_SPEC_HASH_PREFIX
from analysis_mcp.runner_client import DerivedUnread, read_graph_nodes
from common.breakdown_labels import CellLabels, entity_role_columns, label_cells
from common.held_note import held_lines
from common.materialisation import PERMANENT_STORE_ERRORS, FrameExpired, FrameRef
from common.materialisation import get_store as get_frame_store
from common.row_budget import RowBudgetExhausted, row_budget
from compiler.sources import (
    default_reading,
    is_family,
    source_from_spec_block,
)
from compiler.surface import ToolSurface, ToolSurfaceUnavailableError
from data_mcp.get_data_tool import Breakdown, GetDataScope
from data_mcp.search_tool import MAX_RAW_QUERY_CHARS, SearchContext, SearchPart
from data_mcp.tool_errors import ToolErrorCode
from dfo_analysis_engine.place_type import TYPED_ROLES, enrichment_role
from dfo_frame_grammar import FrameError
from dfo_frame_grammar.grammar import TimeGrain
from dfo_frame_grammar.rolling import RollingError
from mcp import MCPError
from mcp.types import REQUEST_TIMEOUT
from orchestrator.call import HANDED_OFF, OrchestratorCall
from planner.licence import Licence, closed_range, include_for, pin_block_held_back
from planner.parties import (
    PartyRole,
    column_party_roles,
    open_party,
    party_among,
    party_role,
    words_for_one_party,
)
from planner.plan import (
    MAX_ASK_CHARS,
    MAX_PLAN_ASKS,
    AskBreakdown,
    SessionState,
    earlier_block,
    recorded_identity,
    scope_unread,
    with_blocks,
)
from planner.skills import GET_SKILL
from planner.stated_scope import (
    StatedScopeReader,
    read_stated_scope,
    settle_stated_scope_read,
    turn_licence,
)
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator
from submission.prices_choice import measure_key
from translator.discovery import (
    DefinitionNotResolvedError,
    PartNotResolvedError,
    resolve_definition,
    resolved_spec,
)

from harness.chart_binding import (
    LINE_CHART_MAX_VALUES,
    MAX_CHARTS_PER_CALL,
    MAX_SERIES_PER_COMPONENT,
    MAX_TABLE_ROWS,
    FrameColumns,
    TopMembers,
    chart_draws,
    distinct_count,
    empty_select_refusal,
    every_series_selects,
    frame_covers_every_row,
    frame_latest_shared_period,
    frame_ranking_rows,
    member_cells,
    over_cap_dimension,
    over_series_limit,
    pick_is_unfollowed,
    select_binding_ok,
    top_members,
    unsplit_facets,
)
from harness.conversation import current_user_message
from harness.derived_frames import DerivedFile, derived_file
from harness.dfo_faq import (
    CANNOT_DESCRIBE_DFO,
    DfoFaqUnavailable,
    read_counts,
    read_dfo_faq,
)
from harness.graph.interfaces import Executor
from harness.graph.state import (
    ORCHESTRATOR_CALLS_KEY,
    ORCHESTRATOR_FRAMES_KEY,
    ORCHESTRATOR_GIVEN_BACK_ASKS_KEY,
    ORCHESTRATOR_PENDING_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_READINGS_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPEC_WARNINGS_KEY,
    ORCHESTRATOR_SPECS_KEY,
    ORCHESTRATOR_UNAVAILABLE_KEY,
    DescribedFrame,
    PendingAsk,
    PendingPlan,
    UnitAsk,
    conversation_readings,
    count_call,
    forget_plan_steps,
    frame_plan_ref,
    frame_store_ref,
    open_parts,
    pending_action,
    prices_closed,
    prices_forms,
    prices_question,
    record_unit_default,
    register_frames,
    store_search,
    stored_mapping,
    stored_sequence,
    turn_budgets,
    unit_asks,
)
from harness.reply_figures import (
    DrawnSeries,
    card_result,
    drawn_series,
    frame_with_coordinates,
    labelled,
    series_cells,
    unplaced_names,
)
from harness.rolling_cards import named_year
from harness.scope_choices import PartScope, carried_entries
from harness.shared_tools import AskQuestion
from harness.studio_state import CardRemoval, RecallPart, RecallRefusedError
from harness.surface import studio_surface
from harness.tool_contracts import (
    HarnessCode,
    ResolverError,
    chosen_part,
    harness_refusal,
    harness_retry_mode,
    measure_choice,
    settled_window,
)
from harness.turn_budget import current_turn_budget
from harness.turn_records import (
    SETTLED_STATUSES,
    NoPriceDefault,
    SearchReading,
    SiblingReading,
    price_default,
)
from harness.unit_series import (
    Refused,
    Served,
    default_entry,
    refused_entry,
    series_scope,
    serve_in_unit,
)
from harness.wire import RetryMode, UnitChoice

logger = logging.getLogger(__name__)

# The chart a `make_charts` call is drawing while it calls the executor: the
# call's id (`OrchestratorCall.call_id`) and the chart's index in its
# `charts`. The Studio's recording executor keeps it with each write, so the
# card names the entry the call's running line announced
# (`harness.studio_translate`), however many entries share a title and type.
current_chart_entry: ContextVar[tuple[str, int] | None] = ContextVar(
    "make_charts_current_chart_entry", default=None
)

# The turn's completed fetches: `_fetch_key` -> the spec_id fetched, its
# summary and the ids of its frames, every one described, or the refusal of a
# fetch that served no observations.
_FETCHES_KEY = "orchestrator:fetches"
# The series a price default resolved this turn (`_price_default`), keyed by
# the JSON of the part's spec_id, the unit, the sibling and the scope's
# facets -> `{"spec_id", "block"}` of the series.
_PRICE_DEFAULTS_KEY = "orchestrator:price_defaults"
# The parts whose default failed this turn, resolve or fetch, each served as
# searched for the rest of the turn: part spec_id -> why
# (`_default_failed`). A later turn tries again.
_DEFAULTS_REFUSED_KEY = "orchestrator:defaults_refused"
# The parts whose series a fetch refused as stale or not held this turn, each
# resolved again once (`_default_failed`).
_RESOLVED_AGAIN_KEY = "orchestrator:defaults_resolved_again"
# The ids of the series the canvas drew as a turn began, with the turn's
# id (`OrchestratorCall.turn_id`): {"turn", "ids"}.
_CANVAS_SERIES_KEY = "orchestrator:canvas_series"
# The cards `make_charts` drew this turn that are still on the canvas:
# {"turn", "drawn"}, `drawn` mapping `_card_identity` to the card's
# {"component_id", "revision"}, the revision it was drawn as; a card cut to
# its largest members at one period also holds "cut": True, and a card the harness
# could not read back holds "unreadable": True and is not on the canvas.
# `remove_cards` drops the cards it takes off.
_DRAWN_CARDS_KEY = "orchestrator:drawn_cards"


def drawn_cards(state: Mapping[str, Any], turn_id: str) -> frozenset[tuple[str, int]]:
    """The cards `make_charts` drew in turn `turn_id` that are on the canvas
    (`_DRAWN_CARDS_KEY`), less any it could not read back, each as its component id
    and revision. A chart whose card is drawn already keeps its entry, so a set taken
    later gains only the cards drawn in between."""
    held = state.get(_DRAWN_CARDS_KEY) or {}
    if held.get("turn") != turn_id:
        return frozenset()
    return frozenset(
        (card["component_id"], card["revision"])
        for card in held["drawn"].values()
        if not card.get("unreadable") and card.get("component_id")
    )


def cut_cards(state: Mapping[str, Any]) -> frozenset[str]:
    """The component ids of the cards `make_charts` drew cut to their largest
    members at one period (`_DRAWN_CARDS_KEY`), whose years cannot change."""
    held = state.get(_DRAWN_CARDS_KEY) or {}
    return frozenset(
        str(card["component_id"])
        for card in (held.get("drawn") or {}).values()
        if isinstance(card, Mapping) and card.get("cut") and card.get("component_id")
    )


# The identity member each `get_data` scope member replaces.
_SCOPE_REPLACES = {"entities": "entities", "window": "requested_window", "facets": "facets"}
# Skills a search result names, as shown to the model, as data-mcp's search
# digest shows them; the rest are counted.
_SKILLS_SHOWN = 5

TOOL_NAMES = (
    "search",
    "fetch",
    "make_charts",
    "ask_user",
    "plan",
    "get_skill",
    "explain_dfo",
    "recall",
    "remove_cards",
)


# The most periods a chart counts back from the latest data.
MAX_LATEST_PERIODS = 200


def _latest_window(periods: int) -> dict[str, dict[str, Any]]:
    """The intent window of the `periods` most recent periods: relative periods,
    which the platform resolves against the latest data each time the card is drawn."""
    return {
        "start": {"anchor": "latest", "offset": 1 - periods},
        "end": {"anchor": "latest", "offset": 0},
    }


# `Chart.select_json`'s description on the `hydrogen` surface (`harness.surface`,
# `HYDROGEN_PARAM_DESCRIPTIONS`).
HYDROGEN_SELECT_JSON_DESCRIPTION = (
    "a JSON object binding the frame's view to the series to draw. Each key is a "
    "dimension the view lists, and its value one value the view lists for it, or "
    'on one dimension a list of them: {"observationAbout": ["country/GHA", '
    '"country/TGO"]}, {"financingRecipient": "country/MWI"}. Bind every dimension '
    "the view lists with more than one value to one value, except the one dimension "
    "the chart compares, which you leave unbound (one series per value) or list. "
    "{} is accepted only when the view lists a single dimension with more than one "
    "value. A refusal names the dimensions still to bind: send the select again "
    "with each bound to a value the view lists. A line_chart "
    f"draws at most {LINE_CHART_MAX_VALUES} series, and a bar_chart or a table at "
    f"most {MAX_SERIES_PER_COMPONENT}, a table fewer when its rows over the periods "
    f"it covers would pass {MAX_TABLE_ROWS:,}. When the compared dimension holds "
    "more than that, leave it unbound: the chart is cut for display to the largest "
    "at one period, and its title says how many and when. A cut chart shows; it "
    "does not answer which are largest, which needs a ranking calculated. Do not "
    "list a subset you chose to stand in for the largest. A chart with "
    "latest_periods, or over a frame whose view says rolling, is not cut: list its "
    "members from a ranking you asked for, at most as many as the chart draws."
)

# On the `hydrogen` surface (`orchestrator.declarations`): each tool's
# parameter descriptions by dotted path.
HYDROGEN_PARAM_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "make_charts": {"charts.select_json": HYDROGEN_SELECT_JSON_DESCRIPTION},
}


class Chart(BaseModel):
    """One chart to draw from a frame `fetch` or a plan returned."""

    frame: str = Field(description="the id of a frame a fetch or a plan returned this turn")
    type: Literal["line_chart", "bar_chart", "stat_card", "table"] = Field(
        description=(
            "line_chart: a series over time, or up to "
            f"{LINE_CHART_MAX_VALUES} places over time as one chart with the place "
            "dimension listing them; bar_chart: places or categories "
            "compared at one period; stat_card: one headline value; table: the detail. "
            "A chart shows every period its frame covers. A frame whose rows all cover "
            "one period (a collapsed window such as 2020/2024) has no run of periods to "
            "draw as a line: show it as a bar_chart, a table or a stat_card. A facet "
            "dimension (provenance, unit, measurementMethod) holding several values in "
            "the frame's view is bound to one of them in select_json, whatever the type."
        )
    )
    title: str = Field(
        description=(
            "what the chart shows, with no period or year: 'Aid to Kenya by donor'. "
            "make_charts adds the period the card shows, and refuses a title naming a "
            "year the frame covers"
        )
    )
    latest_periods: int | None = Field(
        default=None,
        ge=1,
        le=MAX_LATEST_PERIODS,
        description=(
            "set to N to show the N most recent periods counted back from the latest "
            "data, so the chart moves forward when newer data arrives: 5 for 'the last "
            "five years'. Use it when the user counts a period back from now, on a frame "
            "fetched with no window of fixed years. Leave it unset to show every period "
            "the frame covers, and on a frame whose rows all cover one period"
        ),
    )
    select_json: str = Field(
        description=(
            "a JSON object. {} draws every series of the frame when its rows confirm that one "
            "dimension covers them all, and is otherwise refused with the dimensions to "
            "name. Each key is a dimension name the "
            "frame's view lists, and its value one value the view lists for that "
            "dimension, or on one dimension a list of them: where the view lists "
            'observationAbout, {"observationAbout": ["country/KEN", "country/UGA"]}; '
            'where it lists financingRecipient, {"financingRecipient": "country/MWI"}. A '
            "dimension the select leaves unbound becomes one series per value. A line_chart "
            f"draws at most {LINE_CHART_MAX_VALUES} series, and a bar_chart or a table at "
            f"most {MAX_SERIES_PER_COMPONENT}, a table fewer when its rows over the periods "
            f"it covers would pass {MAX_TABLE_ROWS:,}. When a chart the user asked "
            "to see compares more places, donors or categories than that, leave their "
            "dimension unbound: the chart is cut for display to the largest of them at one "
            "period, and its title says how many and when. The cut is for showing them: "
            "a user asking which are largest wants a ranking calculated, and a cut chart "
            "does not replace it. Never list a subset you chose to stand in for the "
            "largest. A chart with latest_periods, or over a frame whose view says rolling, "
            "is not cut: list its members from a ranking you asked for, at most as many "
            "as the chart draws."
        )
    )
    order_by_value: bool = Field(
        default=False,
        description=(
            "set true to draw a line_chart, bar_chart or table largest first: its lines, "
            "bars or rows ranked by value at the period most of them report. A table is "
            "ordered only when its rows share one unit. A cut chart is drawn largest "
            "first whether this flag is true or false"
        ),
    )
    state_values_for: list[str] = Field(
        default_factory=list,
        max_length=MAX_SERIES_PER_COMPONENT,
        description=(
            "the series the user asked to be told a value of in words, each named by a "
            "value the frame's view lists for the compared dimension (country/KEN where "
            "the view lists it) or by its label. Leave it empty when the user asked to "
            "see a chart, a ranking, a table or a trend: the card holds those values. "
            "Left empty, a chart of one series returns its latest value in reply_figures. "
            "A chart of several series that share one period and one unit returns its "
            "largest and its smallest, each marked, and every series tying for either "
            "carries the mark; any other chart of several returns none"
        ),
    )
    state_span: bool = Field(
        default=False,
        description=(
            "true when the user asked how those series changed over a period: "
            "reply_figures gets each one's first value and its last, each with its period. "
            "false gives the latest value alone"
        ),
    )
    state_period: str | None = Field(
        default=None,
        description=(
            "a period, when the user asked for those series' value at that one earlier "
            "period: reply_figures gets the value there in place of the latest, and on a "
            "chart of one series the value there and the latest, each with its period. "
            "With state_span it gets the first value, the value there and the last. A "
            "series holding no value at that period is listed under no_value. Written "
            "as the frame's coverage writes periods (for example 2015)"
        ),
    )


class AskedOutput(BaseModel):
    """One output the user asked for, the parties it lists one by one, and
    those it totals across."""

    text: str = Field(description="the output in the user's terms, one short line")
    by: list[PartyRole] = Field(
        default=[],
        description=(
            "each party the output lists one by one, in the words search takes as "
            'open_roles: ["creditor"] for "debt service by creditor"; empty for a total '
            "or a figure about named parties. Parties listed together are shown together "
            "in one output; an output per party is an ask per party"
        ),
    )
    over: list[PartyRole] = Field(
        default=[],
        description=(
            "each party the output totals across into one figure: "
            '["donor"] for "total aid from all donors". Such a party stays out of open_roles, '
            "and the search call names the population as an entity"
        ),
    )
    across_years: bool = Field(
        default=False,
        description=(
            "true when the user asked for this output as one figure, or one ranking, taken "
            'across several years: a total, an average, a peak or a low over them ("the '
            'total between 2015 and 2022", "in total, over all years", "the year aid '
            'peaked"). It permits the plan to combine the years and requires nothing. Leave '
            "it false for a figure for each year and for one year, and for a total or a "
            "ranking when the user named no years: the years a source holds are not a span "
            "the user asked for"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _bare_text(cls, value: Any) -> Any:
        """Read an ask sent as its text alone as one with no parties."""
        return {"text": value} if isinstance(value, str) else value

    @model_validator(mode="after")
    def _one_party_a_side(self) -> AskedOutput:
        """Refuse a `by` holding two words for one side of a flow.

        One ask is one output, whose flow has one party on each side, so
        "donor" beside "creditor" lists the parties of two flows, each an
        ask of its own. `over` may hold both: it totals, and the plan
        checks each word on its own (`planner.plan.AskBreakdown`).
        """
        if shared := words_for_one_party(self.by):
            raise ValueError(
                f"`by` lists {', '.join(shared)}, the same side of a flow: one ask is one "
                "output and a flow has one party on each side, so give each of them an ask "
                "of its own"
            )
        return self

    @model_validator(mode="after")
    def _listed_or_totalled(self) -> AskedOutput:
        """Refuse a party the ask both lists one by one and totals across.

        One ask is one output, whose flow has one party on each side, so two
        words on one side name one party (`planner.parties.same_party`):
        `by: ["donor"]` beside `over: ["creditor"]` lists and totals the
        giving party.
        """
        listed = [role for role in dict.fromkeys(self.by) if party_among(role, self.over)]
        totalled = [role for role in dict.fromkeys(self.over) if party_among(role, self.by)]
        if listed:
            raise ValueError(
                f"`by` lists {', '.join(listed)} and `over` totals across "
                f"{', '.join(totalled)}, one party of the flow: an output lists a party one by "
                "one or totals across it, not both"
            )
        return self


class FetchScope(GetDataScope):
    """How a fetch narrows or widens the searched data. Each member given,
    `entities`, `window` or `facets`, replaces that whole member of the
    searched definition; a member left out stays as searched."""


_ANSWER_NOW = "Answer with what you have, and say plainly what you could not do."


@dataclass(frozen=True, kw_only=True)
class _FrameRows:
    """A frame's rows, read column by column, and whether its values are rank positions."""

    frame: FrameColumns
    rank_positions: bool


@dataclass(frozen=True, kw_only=True)
class _Readable:
    """A frame found and not yet decoded: its row count, which a claim covers
    before `load` decodes it, and `load`, which gives its columns and whether
    its values are rank positions."""

    num_rows: int
    load: Callable[[], Awaitable[tuple[FrameColumns, bool]]]


# The frame pairs one make_charts call cannot read: a stored frame that would fail
# again (`_fails_again`), a derived frame dfo-apis did not serve, or a frame whose
# columns do not decode, or no set outside a call. Every other pass claims its
# frame's rows, reads and decodes the frame, runs and gives the rows back, as a
# read outside a call does.
_unread: ContextVar[set[tuple[str, str]] | None] = ContextVar("unread", default=None)

# The derived files one make_charts call has read from dfo-apis, by frame pair, or
# no mapping outside a call, so each pass decodes a derived frame's file without
# asking dfo-apis again. The compressed Parquet bytes sit outside the row budget,
# which counts decoded rows: a 250,000-row file is about 3 MB.
_derived_files: ContextVar[dict[tuple[str, str], DerivedFile] | None] = ContextVar(
    "derived_files", default=None
)

# The failures of decoding a frame's columns: the same file fails the same way
# again. Running out of memory does not, so `pa.ArrowMemoryError` is left out.
_UNDECODABLE = (FrameError, pa.ArrowException, KeyError)


class _Undecoded(Exception):  # noqa: N818 -- named for the outcome, as `DerivedUnread` is
    """A frame read whole whose columns do not decode (`_UNDECODABLE`)."""


# The derived frame pairs whose read failed once for a cause that may pass (a
# timeout, a transport error, a retryable refusal): the next pass asks dfo-apis
# once more, and a second failure leaves the pair unread for the call.
_derived_retried: ContextVar[set[tuple[str, str]] | None] = ContextVar(
    "derived_retried", default=None
)


@contextmanager
def _frame_reads_once() -> Iterator[None]:
    """Inside the block, read each derived file from dfo-apis once, and each
    frame pair that fails for good once, or for a cause that may pass twice."""
    unread_token = _unread.set(set())
    files_token = _derived_files.set({})
    retried_token = _derived_retried.set(set())
    try:
        yield
    finally:
        _derived_retried.reset(retried_token)
        _derived_files.reset(files_token)
        _unread.reset(unread_token)


def _pair(ref: Mapping[str, Any]) -> tuple[str, str]:
    return str(ref["spec_id"]), str(ref["content_version"])


def _fails_again(error: Exception) -> bool:
    """Whether reading the same stored frame pair again meets `error` again: one
    of the store's permanent errors (`PERMANENT_STORE_ERRORS`), an expired
    object (`FrameExpired`), a frame the store's own decode refuses (`FrameError`
    or an Arrow error), or columns that do not decode. Running out of memory
    (`pa.ArrowMemoryError`) may pass."""
    if isinstance(error, pa.ArrowMemoryError):
        return False
    return isinstance(
        error, (*PERMANENT_STORE_ERRORS, FrameExpired, FrameError, pa.ArrowException, _Undecoded)
    )


async def _decoded(decode: Callable[[], FrameColumns]) -> FrameColumns:
    """`decode` in a worker thread, its decode failures raised as `_Undecoded`."""
    try:
        return await asyncio.to_thread(decode)
    except pa.ArrowMemoryError:
        raise
    except _UNDECODABLE as error:
        raise _Undecoded(str(error)) from error


def _keep_failed(ref: Mapping[str, Any], error: Exception) -> None:
    """Keep the pair `ref` names as unread for this call when `error` fails again."""
    unread = _unread.get()
    if unread is not None and _fails_again(error):
        unread.add(_pair(ref))


async def _frame_work[T](ref: Mapping[str, Any], work: Callable[[_FrameRows], T]) -> T | None:
    """What `work` makes of the rows of the frame `ref` names, or None when they
    cannot be read. The store holds a frame `get_data` fetched. A derived (`ops_`)
    frame is read from dfo-apis' analysis runner, which stored it
    (`harness.derived_frames`), once a make_charts call (`_derived_files`). dfo-apis
    is the authority for a derived frame, so the store is not read for one: a bucket
    copy that dfo-apis revoked or never published charts no rows, and a card on such
    a pair shows its select as written. A copy that has expired is served again once
    a refresh restores it from the recipe dfo-apis holds. Each
    pass claims the frame's rows on the process's row budget, decodes them and
    runs `work` in a worker thread, off the event loop, and the rows stay claimed
    until that thread returns, also when the task awaiting it is cancelled first.
    Anything `work` raises propagates."""
    find = _open_derived if _pair(ref)[0].startswith(OP_SPEC_HASH_PREFIX) else _open_stored
    return await _columns_work(ref, work, find)


async def _columns_work[T](
    ref: Mapping[str, Any],
    work: Callable[[_FrameRows], T],
    find: Callable[[Mapping[str, Any]], Awaitable[_Readable | None]],
) -> T | None:
    """`work` over the columns of the frame `find` finds for `ref`, decoded under
    a claim on their rows that ends with this pass. A read or a decode that
    fails is logged and answers None."""
    unread = _unread.get()
    if unread is not None and _pair(ref) in unread:
        return None
    readable = await find(ref)
    if readable is None:
        return None
    try:
        claim = row_budget().claim(readable.num_rows)
    except RowBudgetExhausted:
        logger.warning("make_charts: no row budget left for %s", ref, exc_info=True)
        return None
    with claim:
        try:
            frame, rank_positions = await claim.hold_through(readable.load())
        except Exception as error:
            # A ranking leaves the select as the model wrote it when its frame is
            # unread, and an empty select is refused.
            if isinstance(error, _Undecoded):
                _undecoded(ref)
            else:
                logger.warning("make_charts: could not read %s", ref, exc_info=True)
            _keep_failed(ref, error)
            return None
        rows = _FrameRows(frame=frame, rank_positions=rank_positions)
        return await claim.hold_through(asyncio.to_thread(work, rows))


async def _open_stored(ref: Mapping[str, Any]) -> _Readable | None:
    """The stored frame `ref` names as the store opens it, before any byte of
    it is read, or None when the store holds none or it cannot be opened."""
    pair = _pair(ref)
    try:
        held = await get_frame_store().open(FrameRef(spec_id=pair[0], content_version=pair[1]))
    except Exception as error:
        logger.warning("make_charts: could not read %s", ref, exc_info=True)
        _keep_failed(ref, error)
        return None
    if held is None:
        logger.warning("make_charts: the store holds no frame under %s", ref)
        return None
    num_rows = held.num_rows
    if num_rows is None:
        logger.warning("make_charts: the frame under %s states no row count", ref)
        # An insert-only object never gains a row count.
        if (unread := _unread.get()) is not None:
            unread.add(pair)
        return None

    async def load() -> tuple[FrameColumns, bool]:
        frame, trace = await held.read(max_rows=num_rows)
        marker = read_derived_marker(trace)
        columns = await _decoded(functools.partial(FrameColumns, frame))
        return columns, marker is not None and marker.ordinal

    return _Readable(num_rows=num_rows, load=load)


async def _open_derived(ref: Mapping[str, Any]) -> _Readable | None:
    """The derived frame `ref` names as dfo-apis serves its file, read once a
    make_charts call (`_derived_files`), or None when it could not be read.

    dfo-apis alone decides whether the frame exists, as `_frame_work` says. A read
    that recurs (`DerivedUnread` not retryable, or a file that does not decode)
    leaves the pair unread for the call; a timeout, a transport error or a retryable
    refusal is asked once more on the next pass, and a second failure leaves the
    pair unread for the call."""
    pair, files = _pair(ref), _derived_files.get()
    derived = None if files is None else files.get(pair)
    if derived is None:
        try:
            derived = await derived_file(FrameRef(spec_id=pair[0], content_version=pair[1]))
        except Exception as error:
            # As an unread stored frame: the select stays as written. A refusal
            # that recurs is kept for the call. A timeout, a transport error or a
            # retryable refusal is asked again once, on the next pass.
            unread, retried = _unread.get(), _derived_retried.get()
            if isinstance(error, pa.ArrowException) and not isinstance(error, pa.ArrowMemoryError):
                # `derived_file` reads the file's footer: a file that does not
                # parse fails the same way again.
                _undecoded(ref)
                recurs = True
            else:
                logger.warning("make_charts: could not read %s from dfo-apis", ref, exc_info=True)
                if isinstance(error, DerivedUnread) and not error.retryable:
                    recurs = True
                else:
                    recurs = retried is not None and pair in retried
                    if retried is not None:
                        retried.add(pair)
            if unread is not None and recurs:
                unread.add(pair)
            return None
        if files is not None:
            files[pair] = derived

    async def load() -> tuple[FrameColumns, bool]:
        return await _decoded(lambda: FrameColumns(derived.frame())), derived.rank_positions

    return _Readable(num_rows=derived.num_rows, load=load)


def _undecoded(ref: Mapping[str, Any]) -> None:
    """Log a frame file this harness cannot decode, a defect on the side that
    wrote it or on this one. The select stays as written, as for an unread frame."""
    logger.error(
        "make_charts: could not decode the frame %s/%s",
        ref["spec_id"],
        ref["content_version"],
        exc_info=True,
    )


def _stated_frames(data: Mapping[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Each frame of a `get_data` outcome as its (frame ref, store ref), the
    store ref `None` where the executor states no `store_refs`."""
    refs = data.get("frame_refs") or []
    return list(zip(refs, data.get("store_refs") or [None] * len(refs), strict=True))


def _period_note_entry(held: Mapping[str, Any]) -> dict[str, str]:
    """The `period_note` of a `get_data` outcome or an earlier `fetch` as the
    entry a `fetch` result carries; empty when `held` states none."""
    note = held.get("period_note")
    return {"period_note": note} if note else {}


def _held_entry(surface: ToolSurface | None, data: Mapping[str, Any]) -> dict[str, list[str]]:
    """The `held` lines of a `get_data` outcome as the entry a `fetch` result
    carries: one data line per partial or projected run the manifests of its
    frames state that their windows reach (`common.held_note.held_lines`), the
    lines data-mcp's get_data digest shows, read from the manifests `surface`
    recorded (`retrieval_manifest`). The line naming the `include` that serves
    a run left out is not among them, since `fetch` sets `include` from the
    user's words (`_licensed_window`). Empty when no run is reached or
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


# What a fetch result says of the held-back classes it left out of the window.
_LEFT_OUT = {"partial": "partly reported", "projected": "projected"}


async def _turn_licence(call: OrchestratorCall, reader: StatedScopeReader | None) -> Licence:
    """The licence the turn holds (`planner.stated_scope.turn_licence`), once the
    read Studio started as the turn opened (`harness.graph.seed.seed_node`) is
    taken (`settle_stated_scope_read`) and the words read with `reader` where one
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


async def _licensed_window(
    call: OrchestratorCall,
    window: Mapping[str, Any],
    block: Mapping[str, Any] | None,
    reader: StatedScopeReader | None,
) -> tuple[dict[str, Any], str | None]:
    """`window` with the `include` the turn's licence grants, and the note the
    fetch result carries, `None` for none.

    `include` serves a source's partly reported or projected years
    (`common.held_back`). Whatever the model or Search wrote, it is replaced by
    the one a plan's retrieval of the same years would carry
    (`planner.licence.include_for`, over the runs `block`, the spec block, states
    and the licence `_turn_licence` reads). Only a range with both ends carries
    one (`planner.licence.closed_range`). A chip's turn reads the licence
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
    words = " or ".join(_LEFT_OUT.get(kind, str(kind)) for kind in left_out)
    return narrowed, (
        f"Fetched without the {words} years, which the user's words have not licensed, so "
        "the figures end at the newest complete year."
    )


def _covering_selects(
    held: _FrameRows, *, selects: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Those of `selects` that bind only dimensions every row of a stored
    frame holds a value on (`frame_covers_every_row`), in their order."""
    return [select for select in selects if frame_covers_every_row(select, held.frame)]


def _role_cells(held: _FrameRows) -> dict[str, dict[str, str]]:
    """Each typed role's members' kind or type cells among a stored frame's
    rows, the roles it carries no enrichment column for left out."""
    by_role = {role: member_cells(held.frame, role) for role in TYPED_ROLES}
    return {role: cells for role, cells in by_role.items() if cells}


async def _read_member_cells(
    frame: Mapping[str, Any], executor: Executor
) -> dict[str, dict[str, str]] | None:
    """Each typed role's members' served kind or type cells, read from the
    same retrieval as `frame` asked again with `place_types`: the fetch's own
    arguments, or for a plan step's frame its spec alone, since a member's
    kind does not change with the period or scope asked. None when the
    retrieval fails, runs past its deadline, is refused, or serves a frame
    the store cannot read."""
    args = frame.get("fetch_args") or {"spec_id": str(frame["ref"]["spec_id"])}
    try:
        data = await executor(tool="get_data", args={**args, "place_types": True})
    except (MCPError, httpx2.TransportError, ToolSurfaceUnavailableError):
        logger.warning("make_charts: the kind read of %s failed", frame["ref"], exc_info=True)
        return None
    if data.get("outcome") != "ok":
        logger.warning("make_charts: the kind read of %s was refused", frame["ref"])
        return None
    cells: dict[str, dict[str, str]] = {}
    for ref, store_ref in _stated_frames(data):
        read = await _frame_work(frame_store_ref({"ref": ref, "store_ref": store_ref}), _role_cells)
        if read is None:
            return None
        for role, members in read.items():
            cells.setdefault(role, {}).update(members)
    return cells


# The key of a registered frame's entry holding its kind read, each typed
# role's member cells.
_MEMBER_CELLS = "member_cells"


async def _member_cells(
    state: Any, frame_id: str, executor: Executor
) -> dict[str, dict[str, str]] | None:
    """The kind read of the frame registered as `frame_id`
    (`_read_member_cells`). A read that succeeded is kept for the turn in the
    frame's entry of `ORCHESTRATOR_FRAMES_KEY`; one that failed answers None
    and is made again on the next call."""
    frames = stored_mapping(state, ORCHESTRATOR_FRAMES_KEY)
    frame = frames[frame_id]
    if _MEMBER_CELLS in frame:
        return frame[_MEMBER_CELLS]
    cells = await _read_member_cells(frame, executor)
    if cells is None:
        return None
    frames = stored_mapping(state, ORCHESTRATOR_FRAMES_KEY)
    state[ORCHESTRATOR_FRAMES_KEY] = {
        **frames,
        frame_id: {**frames[frame_id], _MEMBER_CELLS: cells},
    }
    return cells


@dataclass(frozen=True)
class _Unranked:
    """Why a select's largest members were not picked: a cut of a typed role
    whose rows carry no kind or type cell, which the frame's kind read
    settles (`kinds_needed`), or anything else (`not_ranked`)."""

    reason: Literal["kinds_needed", "not_ranked"]


# The platform limits, by chart type, whose refusal of a write `make_charts`
# meets by cutting the chart to its largest members (`_cut_refused`).
# The series estimate (`MAX_SERIES_PER_COMPONENT`) bounds every component type,
# `stat_card` included, but a `stat_card` draws one series, so a cut cannot
# meet it and it has no entry.
_CUT_LIMITS = {
    "line_chart": frozenset({"MAX_LINE_CHART_SERIES", "MAX_SERIES_PER_COMPONENT"}),
    "table": frozenset({"MAX_TABLE_ROWS", "MAX_SERIES_PER_COMPONENT"}),
}


def _cut_refused(chart: Chart, refusal: Mapping[str, Any]) -> bool:
    """Whether the platform's `refusal` of a write is the `resource_exhausted`
    limit on the series or rows `chart.type` draws, which a cut to the largest
    members meets. apis raises `MAX_SERIES_PER_COMPONENT` from the estimate of
    the select's shape alone, so a write the harness did not cut first meets it
    when the harness's estimate (`over_series_limit`) and apis' disagree, or
    when the cut before the write found no ranking."""
    return refusal.get("code") == "resource_exhausted" and refusal.get(
        "limit_name"
    ) in _CUT_LIMITS.get(chart.type, ())


@dataclass(frozen=True)
class _Narrowed:
    """A select with its one multiplying dimension listing members in rank
    order, and for a select cut to what its chart draws, the cut, which
    `_card_order` draws largest first."""

    select: dict[str, Any]
    cut: TopMembers | None


# The suffix a cut card's title ends with, as `_card_title` writes it, the
# periods a cut line chart or table draws included.
_CUT_SUFFIX = re.compile(r"(?:, [\d/-]+ to [\d/-]+)? \(\d+ largest of \d+ in [^()]+\)$")


def _card_title(
    subject: str, *, whole: str | None, period: str | None, cut: TopMembers | None
) -> tuple[str, str | None]:
    """A card's title, and the whole it leaves out.

    The title is the model's `subject`, then on a card of shares the whole
    they divide by (`harness.plan_display.share_wholes`), then the period the
    card shows, then on a card cut to its largest members what the cut leaves
    out and the period it ranked at, in 120 characters. A whole that fits
    only beside a shortened subject is left out of the title and returned,
    for the card's note (`_whole_note`); the subject is then shortened so
    the rest fits."""
    suffix = ""
    if period is not None:
        suffix = f", {period}"
    if cut is not None:
        suffix += f" ({len(cut.members)} largest of {cut.holding} in {cut.period})"
    if whole is not None and len(subject + _whole_clause(whole) + suffix) <= 120:
        return f"{subject}{_whole_clause(whole)}{suffix}", None
    return f"{subject[: max(0, 120 - len(suffix))]}{suffix}", whole


def _whole_clause(whole: str) -> str:
    """The clause `_card_title` states a card's whole in."""
    return f", of the total {whole}"


def _covered_years(view: Mapping[str, Any]) -> list[str]:
    """Every year from the first to the last the frame's coverage names, a
    span's included; none for a view that states no coverage."""
    coverage = view.get("coverage") or []
    years = [int(year) for label in coverage for year in re.findall(r"\d{4}", str(label))]
    return [str(year) for year in range(min(years), max(years) + 1)] if years else []


def _title_refusal(subject: str, view: Mapping[str, Any]) -> dict[str, Any] | None:
    """The `title_names_period` refusal of a model's title naming a year the
    frame covers, `None` for any other title. `make_charts` writes the card's
    period, so a title naming one would state it twice or contradict it."""
    year = named_year(subject, _covered_years(view))
    if year is None:
        return None
    return harness_refusal(
        code=HarnessCode.TITLE_NAMES_PERIOD,
        message=(
            f"The title names {year}. Write what the chart shows with no period or year: "
            "make_charts adds the period the card shows."
        ),
        fix={"period": year},
    )


def _period_text(label: str) -> str:
    """A period label as a title states it, a span `2020/2024` as `2020 to 2024`."""
    return " to ".join(label.split("/"))


def _latest_text(periods: int, view: Mapping[str, Any]) -> str:
    """The period of a card counting `periods` back from the latest data, in
    the frame's grain (`TimeGrain`): `latest year`, `last 5 years`."""
    grain = view.get("period_grain")
    grain = grain if grain in get_args(TimeGrain) else "period"
    return f"latest {grain}" if periods == 1 else f"last {periods} {grain}s"


def _covered_range(view: Mapping[str, Any]) -> tuple[str, bool] | None:
    """The periods a frame's coverage names, as a title states them, and
    whether they are several: its one period, or its first and last. None for
    a rolling frame, whose years were worked out from the latest data and move
    on (`harness.rolling_cards`), and for a view that states no coverage."""
    coverage = [str(label) for label in view.get("coverage") or []]
    if view.get("rolling") or len(coverage) != 2:
        return None
    first, last = coverage
    if first == last or "/" in first:
        return _period_text(first), False
    return f"{first} to {last}", True


async def _card_period(
    chart: Chart,
    *,
    frame: Mapping[str, Any],
    select: dict[str, Any],
    cut: TopMembers | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """The period a card's title states, None when nothing can or a cut bar
    chart's suffix states it, and the window its intent names, None for none.

    A card counting `latest_periods` back states them as relative periods. A
    card drawing every period its frame covers states them
    (`_covered_range`): a line chart, a table, and a bar chart whose select
    lists no dimension, which apis draws as one bar a period. A bar chart
    whose select lists one is drawn at one period, the latest every selected
    series holds inside its window, and a stat card states the period of its
    value; on a frame of several periods both are read from the frame's
    rows (`frame_latest_shared_period`) and the bar chart is pinned there,
    since without a window it moves when the frame gains a newer period. A cut bar chart is
    pinned at the cut's period, which its suffix states (`_card_title`), and
    a cut line chart or table states its frame's periods beside it."""
    view = frame["view"]
    if chart.latest_periods is not None:
        return _latest_text(chart.latest_periods, view), _latest_window(chart.latest_periods)
    at_one = chart.type == "stat_card" or (
        chart.type == "bar_chart" and any(isinstance(value, list) for value in select.values())
    )
    if cut is not None and at_one:
        return None, {"start": cut.period, "end": cut.period}
    covered = _covered_range(view)
    if covered is None:
        return None, None
    text, several = covered
    if cut is not None:
        # The suffix states a frame of one period, the period the cut ranked at.
        return text if several else None, None
    if not (at_one and several):
        return text, None
    at = await _frame_work(frame_store_ref(frame), functools.partial(_drawn_period, select=select))
    pinned = at is not None and chart.type == "bar_chart"
    return at, {"start": at, "end": at} if pinned else None


def _card_order(chart: Chart, cut: TopMembers | None) -> dict[str, str] | None:
    """The `order` a card's intent names: largest first on a chart cut to its
    largest members and on one the model asked to order by value, and None on
    any other chart and on a stat card, which draws one value. A cut line chart
    or table ranks at the period the cut ranked at, the one its title names,
    since the platform's own choice among the drawn members can fall on
    another. A bar chart takes no period: a cut one is pinned to the cut's
    period by its window. An uncut chart names none, as neither its select nor
    its window fixes one period, and the platform ranks at the period where
    the most drawn series hold a value, the later on a tie."""
    if chart.type == "stat_card" or (cut is None and not chart.order_by_value):
        return None
    order = {"by": "value", "direction": "descending"}
    if cut is not None and chart.type in {"line_chart", "table"}:
        order["period"] = cut.period
    return order


def _drawn_period(held: _FrameRows, *, select: dict[str, Any]) -> str | None:
    """`frame_latest_shared_period` over a stored frame, read without its enrichment
    columns, which describe a member and split no series."""
    columns = [
        name
        for name in held.frame.columns
        if name in select or enrichment_role(name, roles=TYPED_ROLES) is None
    ]
    return frame_latest_shared_period(held.frame, select=select, columns=columns)


def _card_identity(intent: Mapping[str, Any]) -> str:
    """What a drawn card is: the intent the platform renders and checks it
    from (kind, frame, select, window, order, title). The figures a chart asks to be
    stated are no part of it, so asking a drawn card for other figures reads
    them from it. The title stays in, so a title the platform would refuse is
    checked afresh rather than answered from a card drawn under another."""
    return json.dumps(intent, sort_keys=True)


def _cut_dimension(
    chart: Chart, select: dict[str, Any], view: dict[str, Any]
) -> tuple[str, int] | None:
    """The one dimension whose members a cut of `select` lists, with how many
    distinct members it lists, or leaves unbound where the view counts them.
    None when the chart's period moves with the data, since a list picked
    today would not follow it, or when no one dimension multiplies."""
    if pick_is_unfollowed(
        rolling=bool(view.get("rolling")), latest_periods=chart.latest_periods is not None
    ):
        return None
    return over_cap_dimension(select=select, view=view)


def _plan_cut(
    held: _FrameRows,
    *,
    type_: str,
    select: dict[str, Any],
    dimension: str,
    view: dict[str, Any],
    kinds: Mapping[str, str] | None,
) -> _Narrowed | _Unranked:
    """`select` cut to the largest members of `dimension` a `type_` chart
    draws (`chart_draws`) among a stored frame's rows, or why its rows give no
    cut: `not_ranked` for a plan's rank positions, rows that give no ranking
    and members with no anchor period, and `kinds_needed` for a place or flow
    party dimension whose rows carry no kind or type cell and for which
    `kinds` gives none. Such a dimension compares only the members one ranking
    compares, by the cells its rows carry or by `kinds`. Any other dimension
    compares every member. Rows are ranked without enrichment columns and without the
    facets `view` finds split none (`unsplit_facets`)."""
    if held.rank_positions:
        return _Unranked("not_ranked")
    cells = None
    if dimension in TYPED_ROLES:
        cells = member_cells(held.frame, dimension) or kinds
        if cells is None:
            return _Unranked("kinds_needed")
    unsplit = unsplit_facets(view)
    columns = [
        name
        for name in held.frame.columns
        if name in select
        or (name not in unsplit and enrichment_role(name, roles=TYPED_ROLES) is None)
    ]
    try:
        top = top_members(
            rows=frame_ranking_rows(
                held.frame, select=select, dimension=dimension, columns=columns
            ),
            select=select,
            dimension=dimension,
            limit=chart_draws(type_=type_, view=view),
            cells=cells,
        )
    except RollingError:
        return _Unranked("not_ranked")
    if top is None or not top.members:
        return _Unranked("not_ranked")
    return _narrowed(select, dimension=dimension, top=top)


async def _cut_plan(
    chart: Chart,
    select: dict[str, Any],
    frame: Mapping[str, Any],
    state: Any,
    executor: Executor,
    *,
    dimension: str,
) -> _Narrowed | None:
    """The cut of `select` to the members of `dimension` `chart.type` draws
    (`_plan_cut`), from one read of its frame; None when there is no cut. A plan
    that needs the members' kinds, on a frame whose rows carry no kind or
    type cell, reads them (`_member_cells`) and plans from the frame once
    more. The cut keeps the largest members, and `_card_order` draws them
    largest first."""
    view = frame["view"]
    plan_with = functools.partial(
        _plan_cut, type_=chart.type, select=select, dimension=dimension, view=view
    )
    plan = await _frame_work(frame_store_ref(frame), functools.partial(plan_with, kinds=None))
    analysis = str(frame["ref"]["spec_id"]).startswith(OP_SPEC_HASH_PREFIX)
    if plan == _Unranked("kinds_needed") and not analysis:
        kinds = await _member_cells(state, chart.frame, executor)
        if kinds is None:
            return None
        plan = await _frame_work(
            frame_store_ref(frame), functools.partial(plan_with, kinds=kinds.get(dimension, {}))
        )
    return plan if isinstance(plan, _Narrowed) else None


def _one_values(select: dict[str, Any]) -> dict[str, Any]:
    """`select` with each one-value list written as its value: apis reads a
    one-value list as its one value, and refuses a second dimension listed
    beside the one a chart lists."""
    return {
        name: value[0] if isinstance(value, list) and distinct_count(value) == 1 else value
        for name, value in select.items()
    }


def _narrowed(select: dict[str, Any], *, dimension: str, top: TopMembers) -> _Narrowed:
    """`select` with `dimension` listing `top`'s members in rank order, only
    those with a value at its period. Every other one-value list is written as
    its value (`_one_values`). A cut that leaves out no member the rows hold is
    drawn as a list, with no cut to state."""
    members = top.members
    whole = len(top.members) == top.holding and not top.unvalued and not top.other_kinds
    return _Narrowed(
        select={**_one_values(select), dimension: members},
        cut=None if whole else top,
    )


def _whole_note(whole: str) -> str:
    """The whole a card of shares divides by, for the model, when its title
    leaves it out (`_card_title`)."""
    return (
        f"This card's values are shares of the total {whole}, which its title leaves out "
        "for length. Say in the reply what they are shares of."
    )


def _cut_note(cut: TopMembers) -> str:
    """What a cut card leaves out, for the model, with the members of another
    kind and the members with no value at the cut's period counted apart."""
    return (
        f"This card draws the {len(cut.members)} largest of the {cut.holding} members with a "
        f"value in {cut.period}. Left out as group totals, unallocated amounts "
        f"or members of another level: {cut.other_kinds}. Left out with no value in {cut.period}: "
        f"{len(cut.unvalued)}. Say in the reply that it shows the largest of them in "
        f"{cut.period}."
    )


def _drawn_store_ref(payload: Mapping[str, Any], frame: Mapping[str, Any]) -> dict[str, Any]:
    """The pair to read the rows of the frame a written card draws: the
    registered `frame`'s store pair, unless the revision's input frame
    (`provenance.inputs[0]` of `payload`) is another. The rolling-card rules
    move a write to a frame replayed for the card's own series
    (`harness.rolling_cards`), a derived frame read from dfo-apis under its
    own pair, and the card then draws that frame's values."""
    inputs = (payload.get("provenance") or {}).get("inputs") or []
    drawn = inputs[0] if inputs and isinstance(inputs[0], Mapping) else None
    if drawn is None or dict(drawn) == dict(frame["ref"]):
        return frame_store_ref(frame)
    return dict(drawn)


def _coordinate_rows(held: _FrameRows, *, series: Sequence[DrawnSeries]) -> list[DrawnSeries]:
    """`series` with the coordinates a stored frame's rows give those that
    state none (`frame_with_coordinates`). The rows are read without their
    enrichment columns, which describe a member and split no series."""
    columns = [
        name for name in held.frame.columns if enrichment_role(name, roles=TYPED_ROLES) is None
    ]
    return frame_with_coordinates(series, held.frame, columns=columns)


def _budgets(call: OrchestratorCall) -> dict[str, int]:
    return turn_budgets(call.state)


def _used(call: OrchestratorCall, key: str) -> int:
    return int((call.state.get(ORCHESTRATOR_CALLS_KEY) or {}).get(key, 0))


def _failed(
    code: HarnessCode, error: str, *, retry_mode: RetryMode | None = None
) -> dict[str, Any]:
    """A tool's failed answer: `error` is the model's reason, and `code` with
    its retry mode is what the user's line for the failure is worded from.
    `retry_mode` states another mode than the code's own."""
    mode = retry_mode or harness_retry_mode(code)
    return {"error": error, "code": code.value, "retry_mode": mode.value}


def _service_failed(body: Mapping[str, Any], error: str) -> dict[str, Any]:
    """A tool's failed answer for a service's refusal `body`: `error` beside
    the service's own code and retry mode, or `unspecified` when it states no
    code."""
    stated = {key: str(body[key]) for key in ("code", "retry_mode") if body.get(key)}
    if "code" not in stated:
        return _failed(HarnessCode.UNSPECIFIED, error)
    return {"error": error, **stated}


def _not_drawn(
    chart: Chart,
    error: str,
    *,
    refusal: Mapping[str, Any] | None = None,
    code: HarnessCode = HarnessCode.CHART_NOT_DRAWN,
) -> dict[str, Any]:
    """The `make_charts` entry of a chart that was not drawn: `error` is the
    model's reason. The entry states the `code` and `retry_mode` of `refusal`,
    the refusal that stopped it, with its `fix` when that is a mapping, as a
    refusal of the harness's own is, and the `limit_name` of a platform limit
    it crossed. It states those of `code` when no refusal stopped the chart
    or the refusal names no code."""
    if refusal is None or not refusal.get("code"):
        return {"title": chart.title, **_failed(code, error)}
    entry = {"title": chart.title, "error": error, "code": str(refusal["code"])}
    if refusal.get("retry_mode"):
        entry["retry_mode"] = str(refusal["retry_mode"])
    if isinstance(refusal.get("fix"), Mapping):
        entry["fix"] = dict(refusal["fix"])
    if isinstance(limit_name := refusal.get("limit_name"), str):
        entry["limit_name"] = limit_name
    return entry


def _figures_unread() -> dict[str, Any]:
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


def _spend(call: OrchestratorCall, tool: str, *, named: str | None = None) -> dict[str, Any] | None:
    """Count one call under the budget `tool`; the failed answer when it is
    spent. The answer names the call as `named`, which defaults to `tool`."""
    used = _used(call, tool)
    if used >= _budgets(call)[tool]:
        return _failed(
            HarnessCode.TOOL_BUDGET_SPENT,
            f"{named or tool} has been called {used} time(s) this turn, its limit. {_ANSWER_NOW}",
        )
    count_call(call.state, tool)
    return None


def _charts_spent(call: OrchestratorCall) -> dict[str, Any] | None:
    """The failed answer when either of make_charts' budgets is spent."""
    budgets = _budgets(call)
    drew = _used(call, "make_charts")
    if drew >= budgets["make_charts"]:
        return _failed(
            HarnessCode.TOOL_BUDGET_SPENT,
            f"make_charts has drawn charts in {drew} call(s) this turn, its limit. {_ANSWER_NOW}",
        )
    failed = _used(call, "make_charts_failed")
    if failed >= budgets["make_charts_failed"]:
        return _failed(
            HarnessCode.TOOL_BUDGET_SPENT,
            f"make_charts has drawn nothing in {failed} call(s) since a frame last arrived, "
            f"the limit for calls that draw nothing. {_ANSWER_NOW}",
        )
    return None


@functools.cache
def _adapter(annotation: Any) -> TypeAdapter[Any]:
    return TypeAdapter(annotation)


# A correction for a known mistake, appended to the problem it names. Keyed by
# the pydantic error type and the location with list indices as `*`.
type ArgumentHints = Mapping[tuple[str, str], str]

_SEARCH_ARGUMENT_HINTS: ArgumentHints = {
    ("extra_forbidden", "parts.*.role"): (
        'role goes on each entity in entities, e.g. {"text": "Kenya", "role": "to"}'
    ),
}


def _argument_problems(
    name: str, exc: ValidationError, hints: ArgumentHints
) -> list[tuple[dict[str, str], str]]:
    """Each of `exc`'s errors as its `{"loc", "type"}` entry and its line of
    prose (`<loc>: <msg>`, then any hint), without the input."""
    problems = []
    for error in exc.errors(include_url=False):
        steps = (name, *error["loc"])
        loc = ".".join(str(step) for step in steps)
        shape = ".".join("*" if isinstance(step, int) else str(step) for step in steps)
        line = f"{loc}: {error['msg']}"
        if hint := hints.get((error["type"], shape)):
            line += f" ({hint})"
        problems.append(({"loc": loc, "type": error["type"]}, line))
    return problems


def raised_answer(tool: str, error: Exception) -> dict[str, Any]:
    """The answer to `tool` raising `error`: the tool's name and the exception's
    class, under the code `raised`, so a tool that breaks costs the model one
    tool result and the turn goes on. The exception's message stays out of the
    answer, since it can carry internal URLs or data."""
    failure = type(error).__name__
    return _failed(
        HarnessCode.RAISED,
        f"{tool} failed inside DFO ({failure}). Do not repeat this call. {_ANSWER_NOW}",
    )


def _invalid_arguments(
    call: OrchestratorCall, name: str, problems: Sequence[tuple[dict[str, str], str]]
) -> dict[str, Any]:
    """Return argument problems, bounded by the turn's invalid-call budget."""
    used = _used(call, "invalid_arguments")
    if used >= _budgets(call)["invalid_arguments"]:
        return _failed(
            HarnessCode.TOOL_BUDGET_SPENT,
            f"{name}: {used} call(s) this turn had invalid arguments, the limit. {_ANSWER_NOW}",
        )
    count_call(call.state, "invalid_arguments")
    return {
        **_failed(
            HarnessCode.TOOL_ARGUMENTS_INVALID,
            f"{name}: {'; '.join(line for _, line in problems)}. "
            "Correct these arguments and call again.",
        ),
        "invalid": [entry for entry, _ in problems],
    }


# `search`'s refusals of a call that sends nothing to search, `text` beside
# more than one part, or `text` over the search service's limit on words it reads.
_NOTHING_TO_SEARCH = "parts: Field required; send parts, or text"
_TEXT_WITH_PARTS = (
    "parts: with text, send at most one part; send the parts alone, or text with the one part "
    "whose result carries retry_with_text"
)
_TEXT_TOO_LONG = f"text: String should have at most {MAX_RAW_QUERY_CHARS} characters"

# The parts a `text` search ran for this turn, each as `_part_key` reads it,
# and `_TEXT_SEARCH_RAN` once any `text` search has run.
_TEXT_SEARCHED_KEY = "orchestrator:text_searched"
_TEXT_SEARCH_RAN = "*"
# A parsed search's part reading that a search with the user's words may
# answer carries this sentence as `retry_with_text`: every part Search found
# no data for or could not support (`_RETRY_STATUSES`), except, on the
# `hydrogen` surface, one whose cause the user's words cannot repair
# (`_next_step`), with the one delay `_repaired_first` states. A part Search
# answered, definite or with candidates, offers no such search, whatever it
# left out.
RETRY_WITH_TEXT = (
    "Search once more for this part alone: `text` set to the user's own words for it, and "
    "this part alone in `parts`."
)
_RETRY_STATUSES = frozenset({"no_data", "unsupported"})
# The reasons the instruction repairs with another parsed search first: a place
# sent as the model reads it, or `role` set on every name. A part refused for
# one of them is offered the `text` search from its second such refusal in a
# turn, under the measure it was sent with. Under `hydrogen`, whose
# `next_step` repairs a place, only `role` is (`_repaired_first`).
_FLASH_REPAIRED_FIRST = frozenset({"entity_not_resolved", "role_not_resolved"})
_HYDROGEN_REPAIRED_FIRST = frozenset({"role_not_resolved"})


def _repaired_first() -> frozenset[str]:
    """The reasons repaired with a parsed search first, by the process's surface."""
    return (
        _FLASH_REPAIRED_FIRST if studio_surface().variant == "flash" else _HYDROGEN_REPAIRED_FIRST
    )


# On the `hydrogen` surface, the next search for a part Search found no data
# for or could not support is sent as `next_step`, by the cause the user's own
# words cannot repair. The causes are a place or group the data does not hold
# (`entity_not_resolved`), a phrase the data does not record
# (`qualifier_not_bound`), and a window outside the years it covers (the
# `year_unavailable` departure). Such a part is offered no `text` search.
NEXT_STEP_UNRESOLVED_ENTITY = (
    "Search this measure again without the place or group it could not use, or with the "
    "nearest place or group the data holds."
)
NEXT_STEP_UNBOUND_QUALIFIER = (
    "Search this measure again without the phrases in `unbound_qualifiers`."
)
NEXT_STEP_YEAR_UNAVAILABLE = (
    "Search this part again for the years its year_unavailable departure says the data covers."
)
_NEXT_STEPS = {
    "entity_not_resolved": NEXT_STEP_UNRESOLVED_ENTITY,
    "qualifier_not_bound": NEXT_STEP_UNBOUND_QUALIFIER,
}


def _next_step(reading: Mapping[str, Any]) -> str | None:
    """The `next_step` of a part `reading` Search found no data for or could
    not support, for a cause the user's own words cannot repair. None for any
    other reading, and for every reading outside the `hydrogen` surface.
    A window outside the data's years is the step a part with a
    `year_unavailable` departure takes, whatever its reason."""
    if reading.get("status") not in _RETRY_STATUSES or studio_surface().variant == "flash":
        return None
    departures = reading.get("departures") or ()
    if any(
        isinstance(departure, Mapping) and departure.get("code") == "year_unavailable"
        for departure in departures
    ):
        return NEXT_STEP_YEAR_UNAVAILABLE
    return _NEXT_STEPS.get(str(reading.get("reason")))


def _add_next_steps(readings: Sequence[dict[str, Any]]) -> None:
    """Add `next_step` to each of `readings` `_next_step` names one for."""
    for reading in readings:
        if step := _next_step(reading):
            reading["next_step"] = step


# The refusals for a `_repaired_first` reason seen this turn, each as the JSON
# of the part's measure, as `_words` reads it, and the reason.
_REFUSED_ONCE_KEY = "orchestrator:search_refused_once"


def _words(text: str) -> str:
    """`text` in lower case with each run of whitespace one space."""
    return " ".join(text.lower().split())


def _normalised(value: Any) -> Any:
    """`value`, a JSON value, with every string in it as `_words` reads it."""
    if isinstance(value, str):
        return _words(value)
    if isinstance(value, list):
        return [_normalised(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalised(item) for key, item in value.items()}
    return value


def _part_key(part: SearchPart) -> str:
    """`part` as `_TEXT_SEARCHED_KEY` holds it. That is the whole part as sent,
    every string as `_words` reads it, as canonical JSON, with its entities in
    the order of their own canonical JSON. Two parts that differ in any field
    other than wording, case and the order of their entities are two keys."""
    dumped = _normalised(part.model_dump(mode="json", exclude_none=True))
    if "entities" in dumped:
        dumped["entities"] = sorted(
            dumped["entities"], key=lambda entity: json.dumps(entity, sort_keys=True)
        )
    return json.dumps(dumped, sort_keys=True)


def _record_text_searched(state: SessionState, parts: Sequence[SearchPart]) -> None:
    """Record in the turn's `_TEXT_SEARCHED_KEY` that a `text` search ran, and
    for `parts`, the one part it was sent with or none."""
    searched = list(state.get(_TEXT_SEARCHED_KEY) or [])
    added = [_part_key(part) for part in parts]
    if _TEXT_SEARCH_RAN not in searched:
        added.append(_TEXT_SEARCH_RAN)
    state[_TEXT_SEARCHED_KEY] = [*searched, *added]


def _offer_text_retries(
    state: SessionState,
    parts: Sequence[SearchPart],
    readings: Sequence[dict[str, Any]],
    *,
    tied: bool,
) -> None:
    """Add `retry_with_text` to each of a parsed search's `readings` a search
    with the user's words may answer.

    When the readings are `tied` to the `parts` sent, by position, a reading
    whose part a `text` search already ran for this turn is offered none.
    When they are not, no reading is offered one once any `text` search has
    run this turn. A reading refused for a reason in `_repaired_first` is
    offered one only when a part with its measure was already refused for
    that reason this turn, so the parsed repair comes first."""
    searched = set(state.get(_TEXT_SEARCHED_KEY) or ())
    untied_and_searched = not tied and _TEXT_SEARCH_RAN in searched
    keys = [_part_key(part) for part in parts] if tied else None
    due = list(state.get(_REFUSED_ONCE_KEY) or [])
    repaired_first = _repaired_first()
    refused: list[str] = []
    for index, reading in enumerate(readings):
        if reading.get("status") not in _RETRY_STATUSES or _next_step(reading):
            continue
        reason = reading.get("reason")
        if reason in repaired_first:
            repair = json.dumps([_words(str(reading.get("variable") or "")), reason])
            refused.append(repair)
            if repair not in due:
                continue
        if untied_and_searched or (keys is not None and keys[index] in searched):
            continue
        reading["retry_with_text"] = RETRY_WITH_TEXT
    if refused:
        state[_REFUSED_ONCE_KEY] = [*due, *(repair for repair in refused if repair not in due)]


def _validated_arguments(
    tool: FunctionType, *, hints: ArgumentHints | None = None
) -> Callable[..., Any]:
    """`tool` wrapped to validate every argument but `call` before it runs.

    The orchestrator hands a tool the model's arguments as parsed JSON, whatever
    the annotations say (`orchestrator.agent`). A call that lacks a required
    argument is answered first, one `{"loc": <name>, "type": "missing"}` entry
    per missing argument. The wrapper validates the rest with pydantic and calls
    `tool` with the validated values. If any fail, it returns the problems as
    `{"error": <prose>, "invalid": [{"loc", "type"}, ...]}` under the code
    `tool_arguments_invalid`, with `hints` appended to the prose of the
    problems they match, and does not call `tool`. Rejected calls count
    against `BUDGETS["invalid_arguments"]`; past it the reply is the error
    alone, under `tool_budget_spent`. A tool with no model arguments is
    returned as is.
    """
    signature = inspect.signature(tool)
    annotations = get_type_hints(tool)
    adapters = {
        name: _adapter(annotations[name]) for name in signature.parameters if name != "call"
    }
    if not adapters:
        return tool
    required = tuple(
        name
        for name, parameter in signature.parameters.items()
        if name in adapters and parameter.default is inspect.Parameter.empty
    )

    def bind(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> inspect.BoundArguments | dict[str, Any]:
        """The call's arguments, validated, or the error the model is given."""
        bound = signature.bind_partial(*args, **kwargs)
        if missing := [name for name in required if name not in bound.arguments]:
            logger.warning("orchestrator %s: missing %s", tool.__name__, ", ".join(missing))
            return _invalid_arguments(
                bound.arguments["call"],
                tool.__name__,
                [({"loc": name, "type": "missing"}, f"{name}: Field required") for name in missing],
            )
        problems: list[tuple[dict[str, str], str]] = []
        for name, value in bound.arguments.items():
            if name not in adapters:
                continue
            try:
                bound.arguments[name] = adapters[name].validate_python(value)
            except ValidationError as exc:
                logger.warning("orchestrator %s: invalid %s: %s", tool.__name__, name, exc)
                problems += _argument_problems(name, exc, hints or {})
        if not problems:
            return bound
        return _invalid_arguments(bound.arguments["call"], tool.__name__, problems)

    if inspect.iscoroutinefunction(tool):

        @functools.wraps(tool)
        async def checked_async(*args: Any, **kwargs: Any) -> Any:
            bound = bind(args, kwargs)
            if isinstance(bound, dict):
                return bound
            return await tool(*bound.args, **bound.kwargs)

        return checked_async

    @functools.wraps(tool)
    def checked(*args: Any, **kwargs: Any) -> Any:
        bound = bind(args, kwargs)
        if isinstance(bound, dict):
            return bound
        return tool(*bound.args, **bound.kwargs)

    return checked


def _asks_refusal(asks: Sequence[str]) -> dict[str, Any] | None:
    """The refusal of a `plan` call whose `asks` list none or break the
    planner's limits (`planner.plan.MAX_PLAN_ASKS`, `MAX_ASK_CHARS`), or None.

    A plan held to no asks has no ask to license combining a step's years
    (`planner.plan.Plan.period_licences`), so a brief lists at least one."""
    problems = []
    if not asks:
        problems.append("asks lists no outputs: list each output the user asked for")
    if len(asks) > MAX_PLAN_ASKS:
        problems.append(
            f"asks lists {len(asks)} outputs, more than {MAX_PLAN_ASKS}: merge outputs the "
            "same figure or chart answers"
        )
    problems += [
        f"ask {number} is empty: name the output or leave it out"
        for number, ask in enumerate(asks)
        if not ask.strip()
    ]
    problems += [
        f"ask {number} runs {len(ask.strip())} characters, more than {MAX_ASK_CHARS}: "
        "name the output in fewer words"
        for number, ask in enumerate(asks)
        if len(ask.strip()) > MAX_ASK_CHARS
    ]
    if not problems:
        return None
    return {
        "refusal": f"plan recorded nothing: {'; '.join(problems)}.",
        "code": ToolErrorCode.REQUEST_INVALID.value,
        "legal": {"asks": [1, MAX_PLAN_ASKS], "ask_chars": [1, MAX_ASK_CHARS]},
    }


def _breakdowns_missing(
    call: OrchestratorCall, asks: Sequence[AskedOutput]
) -> dict[str, Any] | None:
    """The refusal of a `plan` call whose asks leave out a party this turn's search held open, or None.

    A party a settled reading asked to hold open (`SearchReading.open_roles`)
    is one the user asked to see one by one or to total across, so some ask
    names it in `by` or in `over`. The side a reading's `share_of` runs over
    (`SearchReading.share_over`) is one the share's whole totals across, so
    some ask names it in `over`, which holds the plan's whole to every
    member of it (`planner.plan.WholeIsItsMemberError`); a reading that also
    held that side open, as each donor's share of every donor's total does,
    is answered by `by` too. The turn's readings are of different
    sources, so a `PARTY_ROLES` word keeps its kind of flow: only that word
    names it, and a turn that held "donor" open for aid and "creditor" open
    for debt needs an ask naming each. A role column, held open by a word
    naming a side alone (`planner.parties.open_party`), is named by any word
    on its side (`planner.parties.same_party`): a reading that held `origin`
    open is answered by `by: ["creditor"]`. The refusal names the party as
    its reading does (`_held_party_repair`), under `party` in its `invalid`
    entry. The refusal counts against the turn's
    invalid-call budget (`_invalid_arguments`), so a model that disputes it
    cannot call again without end.
    """
    named = [role for ask in asks for role in (*ask.by, *ask.over)]
    totalled = [role for ask in asks for role in ask.over]
    held: dict[str, str] = {}
    shared: dict[str, str] = {}
    for stored in stored_sequence(call.state, ORCHESTRATOR_SEARCHES_KEY):
        reading = SearchReading.model_validate(stored)
        if reading.status in SETTLED_STATUSES and reading.spec_id:
            text = reading.text or reading.spec_id
            for role in reading.open_roles:
                held.setdefault(role, text)
            for column in reading.share_over:
                if not party_among(column, reading.open_roles):
                    shared.setdefault(column, text)
    problems = [
        (
            {"loc": "asks", "type": "breakdown_missing", "party": column_party_roles(role)},
            f"asks: this turn's search held {column_party_roles(role)} open for {text!r}, and "
            f"no ask names it; {_held_party_repair(role)}",
        )
        for role, text in held.items()
        if not (role in named if party_role(role) == role else party_among(role, named))
    ]
    problems += [
        (
            {"loc": "asks", "type": "share_whole_unstated", "party": column_party_roles(column)},
            f"asks: the whole of this turn's share for {text!r} spans every "
            f"{column_party_roles(column)}, and no ask totals across it; {_share_repair(column)}",
        )
        for column, text in shared.items()
        if not party_among(column, totalled)
    ]
    return _invalid_arguments(call, "plan", problems) if problems else None


def _share_repair(column: str) -> str:
    """What a `plan` call adds to its asks for a share whose whole spans the side `column` names."""
    parties = ", ".join(f'"{party}"' for party in column_party_roles(column).split("/"))
    return (
        f"add the one of {parties} this flow has to the `over` of the ask the share answers, "
        "since its whole totals across them; a share of named members lists them as "
        "entities, not in `by`"
    )


def _held_party_repair(role: str) -> str:
    """What a `plan` call adds to its asks to name `role`, a party a search reading held open.

    A `PARTY_ROLES` word is the party to add. A role column
    (`planner.parties.open_party`) holds a different party in each kind of
    flow, so the repair lists the column's parties
    (`planner.parties.column_party_roles`) for the one this flow has.
    """
    parties = column_party_roles(role).split("/")
    if len(parties) == 1:
        return (
            f'add "{role}" to the `by` of the ask whose answer lists each {role}, or to the '
            f"`over` of the ask whose answer totals across every {role}"
        )
    return (
        f"add the one of {', '.join(f'"{party}"' for party in parties)} this flow has to the "
        "`by` of the ask whose answer lists each of them, or to the `over` of the ask whose "
        "answer totals across them"
    )


def _ask_breakdowns(asks: Sequence[AskedOutput]) -> list[AskBreakdown]:
    """The parties each ask lists in `by` and totals across in `over`, by number, for the asks that name any."""
    return [
        AskBreakdown(
            ask=number, by=tuple(dict.fromkeys(ask.by)), over=tuple(dict.fromkeys(ask.over))
        )
        for number, ask in enumerate(asks)
        if ask.by or ask.over
    ]


def _asks_across_years(asks: Sequence[AskedOutput]) -> list[int]:
    """The numbers of the asks that set `across_years`."""
    return [number for number, ask in enumerate(asks) if ask.across_years]


def _named_spec_ids(call: OrchestratorCall) -> set[str]:
    """Every spec_id this turn's search results named: each part's own and each
    candidate's (`ORCHESTRATOR_SPECS_KEY`), and each other count and other
    prices a part's result offers (`measure_choice`)."""
    specs = stored_mapping(call.state, ORCHESTRATOR_SPECS_KEY)
    named = set(specs)
    for block in specs.values():
        choice = measure_choice(block or {})
        named.update(
            alternative["spec_id"]
            for key in ("alternatives", "other_prices")
            for alternative in choice.get(key) or ()
        )
    return named


# The questions one `ask_user` call may put to the user in one pause.
MAX_ASK_QUESTIONS = 3


def _questions_refusal(
    questions: list[AskQuestion],
    named: set[str],
    parts: Collection[str] = (),
    measures: Mapping[str, str | None] | None = None,
    units: Sequence[UnitAsk | None] = (),
) -> dict[str, Any] | None:
    """The refusal of an `ask_user` call that asks no question or more than
    `MAX_ASK_QUESTIONS`, asks a question with no option, asks the unit of a
    part that is none of `parts`, the spec_ids of the readings whose prices
    are open (`harness.graph.state.open_parts`), asks one part's unit, or
    the units of two parts measuring the same thing over other windows
    (equal `measures`, `submission.prices_choice.measure_key`), in two
    questions, asks a unit no currency serves in both prices for the parts
    it covers (`units`, `harness.graph.state.unit_asks`), offers a spec_id
    no search result this turn named (`_named_spec_ids`), or offers one
    spec_id on two options of the call, or lets the user tick several
    (`AskQuestion.multi_select`) of options that carry a spec_id or of a unit
    question; None when it asks well. `questions`
    hold the options a unit question is given
    (`harness.graph.state.prices_question`)."""
    options = [option for question in questions for option in question.options]
    spec_ids = [option.spec_id for option in options if option.spec_id is not None]
    problems = []
    if not 1 <= len(questions) <= MAX_ASK_QUESTIONS:
        problems.append(
            f"it asks {len(questions)} questions, and ask_user takes 1 to {MAX_ASK_QUESTIONS}"
        )
    problems += [
        f"question {question.question!r} asks the unit of {question.unit_of}, which lists no "
        "`open_prices` this turn"
        for question in questions
        if question.unit_of is not None and question.unit_of not in parts
    ]
    problems += [
        f"question {question.question!r} lets the user tick several, so it offers labels only: "
        "no spec_id on an option and no `unit_of`"
        for question in questions
        if question.multi_select
        and (question.unit_of is not None or any(o.spec_id for o in question.options))
    ]
    priced = [question.unit_of for question in questions if question.unit_of is not None]
    problems += [
        f"{part} is priced by more than one question"
        for part in sorted(set(priced))
        if priced.count(part) > 1
    ]
    by_measure: dict[str, set[str]] = {}
    for part in priced:
        if (key := (measures or {}).get(part)) is not None:
            by_measure.setdefault(key, set()).add(part)
    problems += [
        f"{' and '.join(sorted(same))} measure one thing over other years, so one unit "
        "question covers them"
        for same in by_measure.values()
        if len(same) > 1
    ]
    problems += [
        f"question {question.question!r} offers no option"
        for question in questions
        if not question.options and question.unit_of is None
    ]
    problems += [
        f"question {question.question!r} asks the unit of {question.unit_of}, and no currency "
        "serves both current and constant prices for every part it covers"
        for index, question in enumerate(questions)
        if question.unit_of in parts
        and not question.options
        and (units[index] if index < len(units) else None) is None
    ]
    problems += [
        f"option {option.label!r} carries {option.spec_id}, which no search result named this turn"
        for option in options
        if option.spec_id is not None and option.spec_id not in named
    ]
    problems += [
        f"{spec_id} is on more than one option"
        for spec_id in sorted(set(spec_ids))
        if spec_ids.count(spec_id) > 1
    ]
    if not problems:
        return None
    return {
        "refusal": f"ask_user asked nothing: {'; '.join(problems)}.",
        "code": ToolErrorCode.REQUEST_INVALID.value,
        "legal": {"spec_ids": sorted(named)},
    }


def _pend(call: OrchestratorCall, action: PendingAsk | PendingPlan) -> dict[str, Any]:
    """Record `action` as the turn's pending action, unless one is pending.

    A recorded action ends the agent's run on the call, which waits deferred
    for its hand-back (`orchestrator.agent`): the planner's result or the
    user's answer becomes the call's result. The refusal of a second hand-off
    goes back to the model.
    """
    pending = pending_action(call.state)
    if pending is not None:
        return _failed(
            HarnessCode.HAND_OFF_PENDING,
            f"This turn is already waiting on {pending.kind}; one hand-off per turn. "
            "End your turn now.",
        )
    call.state[ORCHESTRATOR_PENDING_KEY] = action.model_dump(mode="json")
    return {
        "status": "Recorded. End your turn now; the result replaces this record.",
        HANDED_OFF: action.kind,
    }


def _spec_block(call: OrchestratorCall, spec_id: str) -> Mapping[str, Any] | None:
    """The spec block this turn's search returned for `spec_id`, else the one
    an earlier turn of the conversation stored (`earlier_block`); `None`
    when neither did."""
    block = stored_mapping(call.state, ORCHESTRATOR_SPECS_KEY).get(spec_id)
    return block if block is not None else earlier_block(spec_id)


async def _recorded_block(surface: ToolSurface | None, spec_id: str) -> Mapping[str, Any] | None:
    """The spec block Search answers now for the definition on record for
    `spec_id` (`planner.plan.recorded_identity`); `None` when none is on record.

    The definition is resolved through data-mcp (`resolve_definition`),
    which stores it for `get_data`, and the block is Search's own part's
    (`resolved_spec`), as `translator.discovery._recorded_source` reads a pin.
    The resolve posts no scope entries, so the block is marked unread where
    it states no scope choices (`planner.plan.scope_unread`).

    Raises:
        DefinitionNotResolvedError: If data-mcp or Search could not be
            reached, Search refused the definition, or there is no surface
            to ask it through.
        PartNotResolvedError: If Search answers it with anything but that
            one dataset.
    """
    recorded = recorded_identity(spec_id)
    if recorded is None:
        return None
    if surface is None:
        raise DefinitionNotResolvedError(
            "this server has no data-mcp surface to resolve it through", retryable=False
        )
    part = await resolve_definition(
        surface, spec_id=spec_id, identity=recorded.identity, groups=recorded.groups
    )
    block = scope_unread(resolved_spec(part, spec_id=spec_id))
    mentions = getattr(recorded, "resolved_sources", ())
    return (
        {**block, "_resolved_sources": [mention.model_dump(mode="json") for mention in mentions]}
        if mentions
        else block
    )


@dataclass(frozen=True)
class _Priced:
    """How a `fetch` of a part is served (`_price_default`): `series`, the
    series that serves it in `unit`, `None` for the part as searched; and
    `entry`, the `unit_served` entry the result carries, `None` when the
    harness chose no unit."""

    series: Served | None = None
    unit: UnitChoice | None = None
    entry: dict[str, Any] | None = None


def _ref_facets(facets: Mapping[str, Any]) -> bool:
    """Whether every one of a scope's `facets` is `{"ref": "<string>"}`."""
    return all(
        isinstance(facet, Mapping) and isinstance(facet.get("ref"), str)
        for facet in facets.values()
    )


async def _price_default(
    call: OrchestratorCall,
    *,
    spec_id: str,
    block: Mapping[str, Any] | None,
    scope: Mapping[str, Any] | None,
    surface: ToolSurface | None,
) -> _Priced:
    """How a `fetch` of the part `spec_id`, whose block is `block`, over
    `scope`, the `get_data` scope the part's fetch sends, is served.

    The part is fetched as searched when there is no `surface` to read
    Search on, no block, or its prices are closed in this conversation
    (`harness.graph.state.prices_closed`); and as asked when the scope's
    facets name the unit or bind a facet other than by ref. Otherwise
    figures read over several years, the window settled with the scope's
    in place (`settled_window`), default to constant prices
    (`harness.turn_records.price_default`), served by the series
    `harness.unit_series.serve_in_unit` resolves, on the `sibling` route the
    constant reading Search offered.

    A resolve is kept for the turn by the part, the unit, the sibling and
    the scope's facets (`_PRICE_DEFAULTS_KEY`), the series' block stored
    (`ORCHESTRATOR_SPECS_KEY`) and the series linked to the part
    (`harness.graph.state.record_unit_default`). The default is best effort,
    one unit per part per turn: a refusal, one Search could answer again
    included, serves the part as searched, its entry saying why
    (`harness.unit_series.refused_entry`), and every later fetch of the part this turn the same
    (`_default_failed`).
    """
    facets = scope.get("facets") if scope is not None else None
    as_asked = facets is not None and ("unit" in facets or not _ref_facets(facets))
    if surface is None or not block or as_asked or prices_closed(call.state, spec_id, block):
        return _Priced()
    definition = dict(block.get("definition") or {})
    if scope is not None and scope.get("window") is not None:
        identity = {**(definition.get("identity") or {}), "requested_window": scope["window"]}
        definition["identity"] = identity
    default = price_default(
        [block],
        window=settled_window({**block, "definition": definition}),
        other_prices=measure_choice(dict(block)).get("other_prices") or (),
    )
    if isinstance(default, NoPriceDefault):
        return _Priced()
    sibling = default.spec_id if default.route == "sibling" else None
    unit_json = default.unit.model_dump(mode="json", exclude_none=True)
    key = json.dumps([spec_id, unit_json, sibling, facets], sort_keys=True)
    refused = stored_mapping(call.state, _DEFAULTS_REFUSED_KEY).get(spec_id)
    if refused is not None:
        return _Priced(unit=default.unit, entry=refused_entry(block, default.unit, refused))
    held = stored_mapping(call.state, _PRICE_DEFAULTS_KEY).get(key)
    if held is None:
        result = await serve_in_unit(
            surface, part_block=block, unit=default.unit, scope=scope, sibling=sibling
        )
        if isinstance(result, Refused):
            _default_failed(call.state, spec_id, result.reason)
            return _Priced(
                unit=default.unit, entry=refused_entry(block, default.unit, result.reason)
            )
        call.state[ORCHESTRATOR_SPECS_KEY] = with_blocks(
            stored_mapping(call.state, ORCHESTRATOR_SPECS_KEY), {result.spec_id: result.block}
        )
        record_unit_default(call.state, series=result.spec_id, part=spec_id)
        held = _kept(result)
        call.state[_PRICE_DEFAULTS_KEY] = {
            **stored_mapping(call.state, _PRICE_DEFAULTS_KEY),
            key: held,
        }
    series = Served(held["spec_id"], held["block"], series_scope(scope))
    return _Priced(series, default.unit, default_entry(block, default.unit))


def _kept(result: Served) -> dict[str, Any]:
    """`result` as `_PRICE_DEFAULTS_KEY` keeps it for the turn."""
    return {"spec_id": result.spec_id, "block": dict(result.block)}


def _default_failed(
    state: SessionState, part: str, reason: str, *, code: str | None = None
) -> None:
    """Serve the part `part` as searched for the rest of the turn, its default
    failed for `reason` (`_DEFAULTS_REFUSED_KEY`). A fetch refusal under a
    code naming a stale or unheld series (`_RESOLVE_AGAIN`) instead drops the
    part's resolves, so its next fetch resolves the series again, once a
    turn (`_RESOLVED_AGAIN_KEY`)."""
    again = stored_sequence(state, _RESOLVED_AGAIN_KEY)
    if code in _RESOLVE_AGAIN and part not in again:
        state[_RESOLVED_AGAIN_KEY] = [*again, part]
        state[_PRICE_DEFAULTS_KEY] = {
            key: held
            for key, held in stored_mapping(state, _PRICE_DEFAULTS_KEY).items()
            if json.loads(key)[0] != part
        }
        return
    state[_DEFAULTS_REFUSED_KEY] = {**stored_mapping(state, _DEFAULTS_REFUSED_KEY), part: reason}


def _named_as(value: Any, series: str, part: str) -> Any:
    """`value`, part of a `fetch` result, with every mention of `series`, the
    spec_id `get_data` was called with, naming `part`, the spec_id the model
    fetched: no surface the model reads names a default's series."""
    if series == part:
        return value
    if isinstance(value, str):
        return value.replace(series, part)
    if isinstance(value, Mapping):
        return {key: _named_as(item, series, part) for key, item in value.items()}
    if isinstance(value, list):
        return [_named_as(item, series, part) for item in value]
    return value


def _unresolved_refusal(
    spec_id: str, exc: DefinitionNotResolvedError | PartNotResolvedError
) -> dict[str, Any]:
    """The refusal of a `fetch` whose definition on record `_recorded_block`
    could not read a block for."""
    if isinstance(exc, DefinitionNotResolvedError) and exc.retryable:
        return {
            "spec_id": spec_id,
            "refusal": f"Search could not be reached to read {spec_id} just now ({exc}). Fetch "
            "it again, or answer without this data.",
            "code": HarnessCode.TRANSIENT_UNAVAILABLE.value,
        }
    reason = str(exc) if isinstance(exc, DefinitionNotResolvedError) else exc.fault.value
    return {
        "spec_id": spec_id,
        "refusal": f"Search no longer reads {spec_id} as one dataset ({reason}), so it cannot "
        "be fetched. Fetch a spec_id this turn's search returned, or search again.",
        "code": ToolErrorCode.DEFINITION_NOT_HELD.value,
    }


# The `get_data` refusal codes naming a series whose definition is not held
# or has gone stale, which a fresh resolve can mend: the part is resolved
# again once a turn (`_default_failed`).
_RESOLVE_AGAIN = frozenset(
    {
        ToolErrorCode.DEFINITION_NOT_HELD.value,
        ToolErrorCode.UPSTREAM_VERSION_CHANGED.value,
        ToolErrorCode.FRAME_UNAVAILABLE.value,
    }
)


@dataclass(frozen=True)
class _SeriesFailed:
    """A fetch of the series a price default chose that served no data:
    why, and `get_data`'s refusal code, `None` for a call that raised or
    served no observations."""

    reason: str
    code: str | None = None


async def _series_outcome(
    executor: Executor, args: dict[str, Any]
) -> dict[str, Any] | _SeriesFailed:
    """`get_data`'s answer to `args`, a fetch of a default's series, or
    `_SeriesFailed` for any failure: a refusal of any code, no
    observations, a call that raised or ran past its deadline."""
    try:
        data = await executor(tool="get_data", args=args)
    except (MCPError, httpx2.TransportError, ToolSurfaceUnavailableError, TimeoutError) as exc:
        return _SeriesFailed(f"get_data did not answer ({type(exc).__name__}).")
    if data.get("outcome") == "ok":
        if data.get("rows") == 0:
            return _SeriesFailed(_empty_outcome(dict(data))["refusal"]["message"])
        return data
    refusal = data.get("refusal") or {}
    code = refusal.get("code")
    return _SeriesFailed(
        refusal.get("message") or "get_data gave no reason",
        str(code) if code is not None else None,
    )


def _turn_time_left() -> float | None:
    """The seconds left before the request's wall-clock bound
    (`harness.turn_budget.TurnBudget.wall_left`), `None` with no budget."""
    budget = current_turn_budget.get()
    return budget.wall_left() if budget is not None else None


async def _within[T](call: Awaitable[T], seconds: float | None) -> T:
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


def _empty_outcome(data: dict[str, Any]) -> dict[str, Any]:
    """`data`, a `get_data` outcome that served no observations, as the refusal `fetch`
    gives for it, with apis' own `empty_result` warning when it sent one."""
    warning = next(
        (w for w in data.get("warnings") or [] if w.get("code") == HarnessCode.EMPTY_RESULT), {}
    )
    said = f" ({warning['message']})" if warning.get("message") else ""
    message = (
        f"This data holds no observations for the places and period asked{said}. Fetching it "
        "again unchanged returns nothing: change the places or period, or answer without it."
    )
    return {
        "outcome": "refusal",
        "refusal": {"code": HarnessCode.EMPTY_RESULT.value, "message": message},
    }


def _attach_fetch(
    call: OrchestratorCall,
    result: dict[str, Any],
    *,
    served: Mapping[str, Any] | None = None,
    args: Mapping[str, Any] | None = None,
) -> None:
    """Add a `fetch` result to every stored search reading of its spec_id,
    with `served`, how `get_data` says the frame was counted
    (`harness.scope_choices.served_facts`), when it said, and `args`, the
    call's arguments that shape its frame (`FetchReading.args`).

    A spec_id that no reading of this turn holds as its own, but one offered
    as a candidate, as another count (`SearchReading.alternatives`) or as
    the same count in other prices (`SearchReading.other_prices`), first
    gains a reading of its own, read from its block (`chosen_part`) with the
    offering reading's text, skills and departures and asked parties and
    its own warnings, else the offering reading's. The offering reading is
    the newest reading offering the spec_id in any of those ways, this
    turn's before the earlier turns' (`ORCHESTRATOR_PRIOR_LEDGER_KEY`), so a
    fetch of what an earlier answer offered, a count chip's included
    (`harness.graph.switch`), reads as that offer, and this turn's offer
    wins over an older one (`_offering`). A spec_id offered as another
    count or in other prices is a sibling, and its reading names the
    reading it is a sibling of (`SearchReading.sibling_of`) and the count
    it reads. Another count names the count Search elected for the part
    (`_elected_count`), and a fetch
    of a count Search elected, or of one any reading holds as its own
    count, is no sibling: its reading states its block's own count.
    """
    spec_id = result["spec_id"]
    state = call.state
    searches = [
        SearchReading.model_validate(stored)
        for stored in stored_sequence(state, ORCHESTRATOR_SEARCHES_KEY)
    ]
    earlier = [
        SearchReading.model_validate(stored)
        for stored in stored_mapping(state, ORCHESTRATOR_PRIOR_LEDGER_KEY).get("readings") or ()
    ]
    newest_first = [*reversed(searches), *reversed(earlier)]
    block = stored_mapping(state, ORCHESTRATOR_SPECS_KEY).get(spec_id)
    found = _offering(newest_first, spec_id)
    if block and found is not None and all(r.spec_id != spec_id for r in searches):
        offered, link = found
        if link is not None and link.axis == "what":
            root = _elected_count(newest_first, offered)
            elected = root == spec_id or any(
                r.spec_id == spec_id and r.other_count_of is None for r in newest_first
            )
            link = None if elected else link.model_copy(update={"spec_id": root})
        warnings = (state.get(ORCHESTRATOR_SPEC_WARNINGS_KEY) or {}).get(spec_id)
        if warnings is None:
            warnings = [w.model_dump() for w in offered.warnings]
        chosen = SearchReading.from_part(
            {**chosen_part(block, variable=offered.text), "warnings": warnings},
            skills=offered.skills,
            observed_at=datetime.now(UTC),
        )
        update: dict[str, Any] = {
            "separate": offered.separate,
            "departures": offered.departures,
            "asked_roles": offered.asked_roles,
            "open_roles": offered.open_roles,
            "share_over": offered.share_over,
        }
        if link is not None:
            counted_as = link.label if link.axis == "what" else offered.counted_as
            update |= {"sibling_of": link, "counted_as": counted_as}
        searches.append(chosen.model_copy(update=update))
    state[ORCHESTRATOR_SEARCHES_KEY] = [
        (
            reading.with_fetch(result, served=served, args=args)
            if reading.spec_id == spec_id
            else reading
        ).model_dump(mode="json")
        for reading in searches
    ]


def _open_roles(part: SearchPart) -> list[str]:
    """The flow parties `part` asks to hold open, each as `planner.parties.open_party` reads its word.

    A word for one kind of flow gives its `PARTY_ROLES` word, and a word
    naming a side alone its role column: "lenders" gives "creditor" and
    "from" gives "origin".
    """
    return list(dict.fromkeys(role for word in part.open_roles or () if (role := open_party(word))))


def _share_sides(part: SearchPart) -> list[str]:
    """The role column of each side of the flow a `share_of` operation of `part` runs over.

    A share over `origin` divides by a whole spanning every giving party:
    "the United States' share of ODA to Kenya" is one.
    """
    return list(
        dict.fromkeys(
            operation.over
            for operation in part.operations or ()
            if operation.verb == "share_of" and operation.over in ("origin", "destination")
        )
    )


def _offering(
    readings: Sequence[SearchReading], spec_id: str
) -> tuple[SearchReading, SiblingReading | None] | None:
    """The first of `readings` offering `spec_id`, with the link a reading of
    `spec_id` keeps to it: `None` for a candidate, a `SiblingReading` for
    another count (axis `what`) or the same count in other prices (axis
    `unit`). Each reading's candidates, other counts and other prices are
    read together, so the newest reading offering `spec_id` wins.
    `None` when no reading offers `spec_id`."""
    for reading in readings:
        if any(candidate.spec_id == spec_id for candidate in reading.candidates):
            return reading, None
        if reading.spec_id is None:
            continue
        for axis, offers in (("what", reading.alternatives), ("unit", reading.other_prices)):
            label = next((offer.label for offer in offers if offer.spec_id == spec_id), None)
            if label is not None:
                return reading, SiblingReading(spec_id=reading.spec_id, axis=axis, label=label)
    return None


def _elected_count(readings: Sequence[SearchReading], offering: SearchReading) -> str:
    """The spec_id of the count Search elected for the part `offering` reads.

    `offering`'s own, unless it is another count of a part
    (`SearchReading.other_count_of`): then the count that names, followed
    back through `readings`, newest first, to a reading that is no other
    count. A stored reading can name another count in place of the elected
    one, which this follows past. A link that loops or leaves `readings`
    ends at the last spec_id it named.
    """
    assert offering.spec_id is not None
    current, seen = offering, {offering.spec_id}
    while (previous := current.other_count_of) is not None and previous not in seen:
        seen.add(previous)
        found = next((r for r in readings if r.spec_id == previous), None)
        if found is None:
            return previous
        current = found
    # Each reading followed holds the spec_id it was found by.
    assert current.spec_id is not None
    return current.spec_id


def _asked_roles(part: SearchPart) -> list[str]:
    """The flow parties `part` asks for, as `planner.parties.PARTY_ROLES` words.

    Each entity's `role` and each of `open_roles` that names one party
    (`planner.parties.party_role`): "to" and "recipients" give "recipient".
    """
    words = [entity.role for entity in part.entities or () if entity.role]
    words += part.open_roles or []
    return list(dict.fromkeys(role for word in words if (role := party_role(word))))


def _fetch_key(args: Mapping[str, Any], block: Mapping[str, Any] | None) -> str:
    """What a `get_data` call with `args` retrieves, as a canonical JSON key.

    Two calls with one key retrieve the same data. A spec_id stands for its
    definition's identity, so the key holds the identity in its place, less
    what the call's own arguments settle: each scope member replaces its
    identity member. Two spec_ids whose remaining identity members agree
    share a key.
    A spec with no identity on record keys on its spec_id.

    The identity's `open_roles` stay in the key whatever the scope binds, so
    an open-origin spec and a plain one scoped to the same debtor key apart.
    A scope that binds an open axis yields a key of its own, so the fetch
    misses the cache and retrieves the matching data.
    """
    identity = ((block or {}).get("definition") or {}).get("identity")
    if not isinstance(identity, Mapping):
        return json.dumps(args, sort_keys=True)
    standing = dict(identity)
    scope = args.get("scope") or {}
    for member, field in _SCOPE_REPLACES.items():
        if member in scope:
            standing.pop(field, None)
    retrieved = {key: value for key, value in args.items() if key != "spec_id"}
    return json.dumps({**retrieved, "identity": standing}, sort_keys=True)


class Resolver(Protocol):
    """Stands in for data-mcp `search`: the question and its search parts ->
    the search digest (`harness.tool_contracts.resolver_digest`).

    A parsed search sends its parts and `question=None`. A raw-text search
    (`raw_text=True`) sends the words Search reads as `question` and no
    parts. `context` is the conversation a parsed search is made in
    (`_search_context`); a raw-text search is sent none.
    """

    async def __call__(
        self,
        *,
        question: str | None,
        parts: list[dict[str, Any]],
        raw_text: bool = False,
        context: SearchContext | None = None,
    ) -> dict[str, Any]: ...


def _search_context(state: SessionState) -> SearchContext:
    """The conversation a parsed search is made in: the user's message for the
    turn (`current_user_message`) and the entries carried from the scope
    choices of every earlier search, the earlier turns' readings
    (`ORCHESTRATOR_PRIOR_LEDGER_KEY`) and then this turn's
    (`ORCHESTRATOR_SEARCHES_KEY`), oldest first (`carried_entries`), less
    the axes the planner's own words settled on a reading (`planner_axes`).
    """
    scoped = [reading for reading in conversation_readings(state) if reading.get("scope")]
    scopes = [PartScope.model_validate(reading["scope"]) for reading in scoped]
    planner = {
        scope.compiled.spec_id: reading["planner_axes"]
        for scope, reading in zip(scopes, scoped, strict=True)
        if reading.get("planner_axes")
    }
    return SearchContext(
        user_message=current_user_message.get() or None,
        carried_entries=[
            entry.model_dump(mode="json", exclude_none=True)
            for entry in carried_entries(scopes, planner=planner)
        ],
    )


def _nothing_removed_note(
    component_ids: Sequence[str],
    *,
    kept_pinned: Collection[str],
    already_off: Collection[str],
    missing: Collection[str],
    all_cards: bool,
) -> str:
    """What a `remove_cards` call that took nothing off met, a sentence per
    outcome: cards the user pinned, named cards already off the canvas, ids
    this conversation never held, and, for `all_cards`, a canvas with no
    card left to take off."""
    sentences: list[str] = []
    if kept_pinned:
        sentences.append(
            "The user pinned the cards in kept_pinned, so they stay on the canvas. The user "
            "can unpin one from the card's menu (Unpin from Canvas) and then ask again."
        )
    if already_off:
        sentences.append(
            "Those cards were already off the canvas."
            if len(already_off) == len(set(component_ids))
            else "The cards in already_off were already off the canvas."
        )
    if missing:
        sentences.append("No card of this conversation has the ids in not_in_conversation.")
    if all_cards and not kept_pinned:
        sentences.append("The canvas was already empty.")
    return " ".join(sentences)


_REMOVAL_KEYS = frozenset({"removed", "kept_pinned", "titles", "note"})


def removal_reply(answer: Mapping[str, Any]) -> str | None:
    """The reply to a turn whose only call was `remove_cards`, written from
    the call's `answer`: each card taken off and each pinned card kept, by
    title, and how the user unpins a kept one. None for an answer that holds
    anything else (a refusal, `already_off`, `not_in_conversation`) or names
    no card, which the model answers instead."""
    if not answer.keys() <= _REMOVAL_KEYS:
        return None
    removed = answer.get("removed") or []
    kept = answer.get("kept_pinned") or []
    titles = answer.get("titles") or {}
    if not (removed or kept) or any(cid not in titles for cid in [*removed, *kept]):
        return None
    sentences: list[str] = []
    if removed:
        sentences.append(f"I took {_quoted_list([titles[cid] for cid in removed])} off the canvas.")
    if len(kept) == 1:
        sentences.append(
            f'"{titles[kept[0]]}" is pinned, so it stays. To remove it, choose Unpin from '
            "Canvas in its menu, then ask again."
        )
    elif kept:
        sentences.append(
            f"{_quoted_list([titles[cid] for cid in kept])} are pinned, so they stay. To remove "
            "one, choose Unpin from Canvas in its menu, then ask again."
        )
    return " ".join(sentences)


def _quoted_list(titles: Sequence[str]) -> str:
    """`titles` quoted and joined: "A", "A" and "B", or "A", "B", and "C"."""
    quoted = [f'"{title}"' for title in titles]
    if len(quoted) < 3:
        return " and ".join(quoted)
    return f"{', '.join(quoted[:-1])}, and {quoted[-1]}"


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
    remove_cards: Callable[..., Awaitable[CardRemoval]] | None = None,
    stated_scope: StatedScopeReader | None = None,
) -> list[Any]:
    """The orchestrator's tools, bound to this server's resolver, executor and tool surface.

    `dfo_faq_surface` is the surface `explain_dfo` reads dfo-faq and the
    counts of what DFO holds through: the bare one, off the Activity feed,
    since `explain_dfo`'s own call is the step the user sees. Left unset,
    `explain_dfo` says it cannot describe DFO.
    `definition_surface` is the surface `fetch` resolves a definition on
    record through (`_recorded_block`), the bare one, off the Activity feed,
    as the graph's `seed` node stores definitions. Left unset, such a fetch
    is refused.
    `recall_part` is the callable `harness.studio_state.make_recall_part` returns. Left
    unset, `recall` says there is nothing to recall from. `canvas_series` is the callable
    `harness.studio_state.make_canvas_series` returns; left unset, no series
    counts as on the canvas. `canvas_cards` is the callable
    `harness.studio_state.make_canvas_cards` returns; left unset, only the
    cards drawn this turn are known to be on the canvas. `remove_cards` is the callable
    `harness.studio_state.make_remove_cards` returns; left unset, the tool
    says it is not available. `stated_scope` reads the turn's words for the
    licence a `fetch` window's `include` is computed from (`_licensed_window`);
    left unset, a typed turn the planner read no words of licenses none.
    """
    # One lock per turn, held by a make_charts call from its budget
    # check to its count, so concurrent calls draw one after another and each
    # is admitted on exact counts, and by remove_cards while it takes cards
    # off and drops them from the turn's drawn cards. An entry lasts while a
    # call holds its lock.
    chart_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    def _canvas_lock(call: OrchestratorCall) -> asyncio.Lock:
        lock = chart_locks.get(call.turn_id)
        if lock is None:
            lock = chart_locks[call.turn_id] = asyncio.Lock()
        return lock

    async def search(
        call: OrchestratorCall,
        parts: list[SearchPart] | None = None,
        text: str | None = None,
    ) -> dict[str, Any]:
        """Search DFO's data for every measured thing a question asks for.

        `parts` is one entry per measured variable in the question, each with
        the entities, time, unit or sources the question gives for that
        variable, as spoken. A follow-up that leans on earlier turns ("the
        same for Ghana", "show those over time") fills its parts from them:
        what the follow-up changes comes from it, and the rest (measure,
        places, period, roles and operations) from the turn it leans on. If Search reports an ambiguous source, ask the
        user which candidate they mean, then set that source entry's `ref`
        to the chosen candidate's reference, keeping its text and exclusion.
        A publisher's indicator code that the user or a skill gives
        ("DT.TDS.DEGG.CD") goes in the part's `source_code`, and `variable`
        holds the user's words for the measure, or the code itself when the
        user gives none. When search reports the code ambiguous
        (`source_code_ambiguous`), retry with a `sources` entry naming one of
        the sources it lists. An entity that names a set of places keeps
        the set's name as its text, with `members: true` when the question
        asks for each member on its own: "African countries" is
        `{"text": "Africa", "members": true}`, and "Africa" alone is the
        region as one place. All parts go in one call. A flow measure such
        as aid, donors or recipients needs `role` on each entity in
        `entities`, as spoken. Use `to` for a recipient and `from` for a
        donor. Aid to Kenya is `{"text": "Kenya", "role": "to"}`. Names an
        earlier turn gave as donors or recipients keep that side when the
        user points back at them ("those donors"): each goes with `from` or
        `to`, since search refuses names it cannot place on a side
        (`role_not_resolved`). A "by
        creditor" or "which donors" question leaves that flow side open in
        `open_roles`. A total across a side leaves it out of `open_roles` and
        names the population the user asked for: "aid to Ethiopia from all
        donors" names "all donors" as a `from` entity, which covers official
        and private donors, and a donor side left unnamed on DAC2a covers
        official donors only. For a named population, search binds the
        source's published total. Where the source publishes none, search
        departs `whole_total_unpublished` and returns the members, whose sum
        is the total. Where the source holds no series of that total, such as
        "official donors" on the CRS, search finds no data. A published total
        stands in only where no operation runs over its side: any operation
        over `origin` or `destination`, `aggregate` included, opens that side and keeps its members. Search
        lists "official donors" member by member only where the dataset holds
        no private donors, and otherwise refuses `entity_role_not_admitted`:
        open the donor side and keep the parties whose
        `financingProvider_party_kind` is `party` and
        `financingProvider_party_class` is `official`. Keep `open_roles` when the
        user explicitly asks to break down that side: "Who are Kenya's top 5 creditors?" is `{"variable": "external debt",
        "entities": [{"text": "Kenya", "role": "debtor"}], "open_roles":
        ["creditor"], "operations": [{"verb": "rank",
        "phrase": "top 5 creditors", "over": "origin"}]}`. With `share_of`,
        `variable` names the share's numerator measure alone, without the share
        wording (e.g. 'bilateral ODA'). A rank over place,
        category or year has no flow side. A worldwide country
        ranking is a rank `over` "place" with no entity. A donor or creditor
        ranking uses `origin`; a recipient or debtor ranking uses
        `destination`. A flow role may contain countries and organisations, so
        opening it does not restrict the entity type. A scoped country ranking
        keeps its scope: "top 5 African countries" keeps `{"text": "Africa",
        "members": true}`, and an explicitly named country stays an entity,
        independently of the ranking axis. Do not add "World" as a stand-in for
        an open population; retain it when the user asks for the World total.
        Two entities written alike stay two rows when each carries its `name`
        or `dcid`, never both: "aid from Congo to Congo" sends `{"text":
        "Congo", "role": "from", "name": "Democratic Republic of the Congo"}`
        and `{"text": "Congo", "role": "to", "name": "Republic of the Congo"}`,
        and an `entity_ambiguous` row is resent with the chosen candidate's
        `dcid`, keeping its `text` and `role`.

        A comparison of two categories of one measure ("health versus
        education aid") is one part per category, each with `separate:
        true`, and so is any other comparison sent as several parts;
        search may otherwise merge parts that differ in one category or
        place into one answer. A total over several categories ("health
        and education aid") stays one part.

        `text` has Search read words itself, as written. Send it alone for a
        question with no measure to parse, such as "what can you tell me about
        Kenya?". Send it with one part in `parts` to search that part once
        more, when the part's result carries `retry_with_text`. Search reads
        `text` and nothing in the part, so the part stays as it was sent. Send
        one part's question at a time this way: Search gives every part of the
        text the places and years it reads, and the sources it names or
        excludes, so `text` keeps the user's words for the part's sources.

        Returns the result's `kind`: a `resolution` reads each part
        separately; a `catalogue` means the question asked what data DFO
        holds, answered with a scope and no parts; a `declined` means
        Search would not answer, with a reason, such as a question outside
        DFO's scope or one that needs analysis. Then
        `parts`, one per part: its `status` (definite: a spec_id to fetch;
        candidates: readings to choose between, each with a spec_id and
        label; no_data or unsupported: with warnings and, for no_data, a
        `reason` code saying why; a part refused because search could not
        apply a phrase of it adds those phrases as `unbound_qualifiers` and,
        as `flagged_match`, the sentence of the match it found without
        them, which answers a broader question), a part worth one more search with the user's words says so in `retry_with_text`, what
        it resolved to in words, its
        warnings, its `departures` from what was asked when search states
        any, its `held` lines on partly reported or projected years the
        window reaches, its `group_readings` when it reads a named group as the
        group's published total, and the window it covers. A definite part
        whose count search chose among others states it as `counted_as`,
        with other counts under `alternatives` and the same count in other
        prices under `other_prices`, each with its spec_id and label. A
        definite part whose prices the user left open over several years
        lists `open_prices`, the prices the unit question can ask about, the
        prices search read first. A definite part lists the `source_codes` of the
        indicators it found, each with the publisher that issues it when
        search names one. And
        `skills`: background a result calls for, each by id and
        description, loaded with get_skill, and `more_skills`, how many
        more the result names.
        """
        if text is not None and not text.strip():
            text = None
        if text is None and not parts:
            logger.warning("orchestrator search: neither parts nor text")
            return _invalid_arguments(
                call, "search", [({"loc": "parts", "type": "missing"}, _NOTHING_TO_SEARCH)]
            )
        if text is not None and parts and len(parts) > 1:
            logger.warning("orchestrator search: text with %d parts", len(parts))
            return _invalid_arguments(
                call, "search", [({"loc": "parts", "type": "too_long"}, _TEXT_WITH_PARTS)]
            )
        if text is not None and len(text) > MAX_RAW_QUERY_CHARS:
            logger.warning("orchestrator search: text of %d characters", len(text))
            return _invalid_arguments(
                call,
                "search",
                [({"loc": "text", "type": "string_too_long"}, _TEXT_TOO_LONG)],
            )
        spent = _spend(call, "search")
        if spent:
            return spent
        parts = parts or []
        try:
            if text is not None:
                digest = await resolver(question=text, parts=[], raw_text=True)
            else:
                digest = await resolver(
                    question=None,
                    parts=[part.model_dump(exclude_none=True) for part in parts],
                    context=_search_context(call.state),
                )
        except ResolverError as exc:
            # The service's own code and retry mode word the user's line for
            # the failed search.
            return _service_failed(exc.refusal, exc.refusal.get("message") or str(exc))
        # Search answers parts in the order asked, so a digest names the part
        # at its own position when the counts agree. When they do not, no
        # digest is tied to a part, and none records parties asked.
        digests = digest.get("part_digests") or []
        tied = len(parts) == len(digests)
        readings = store_search(
            call.state,
            digest,
            asked=[_asked_roles(part) for part in parts] if tied else [],
            held_open=[_open_roles(part) for part in parts] if tied else [],
            share_sides=[_share_sides(part) for part in parts] if tied else [],
        )
        if text is not None:
            _record_text_searched(call.state, parts)
        else:
            _offer_text_retries(call.state, parts, readings, tied=tied)
        _add_next_steps(readings)
        found: dict[str, Any] = {"kind": digest.get("kind") or "resolution", "parts": readings}
        if not readings:
            found["status"] = digest.get("status")
            found["warnings"] = [w.get("message") for w in digest.get("warnings") or []]
        # `graph_envelope`'s `skills`: every skill the result names, as
        # `{"id", "description"}`, most specific first.
        skills = digest.get("skills") or []
        if skills:
            found["skills"] = skills[:_SKILLS_SHOWN]
            if len(skills) > _SKILLS_SHOWN:
                found["more_skills"] = len(skills) - _SKILLS_SHOWN
        return found

    async def fetch(  # noqa: PLR0911 -- one distinct refusal per way a fetch fails
        spec_id: str,
        call: OrchestratorCall,
        scope: FetchScope | None = None,
        stat_vars: Literal["sum", "separate"] | None = None,
        breakdown: Breakdown | None = None,
    ) -> dict[str, Any]:
        """Retrieve the data behind a spec_id a search returned.

        `scope` narrows it to the places or period the user meant, or
        widens it. A family of
        indicators that adds up is retrieved as its total unless
        `stat_vars` says otherwise: "sum" for one total, "separate" for one
        series per indicator. `breakdown` totals the family within each
        code of one code system at one level, e.g. `{"code_system":
        "crsPurpose", "level": 0}` for aid by sector group.

        Returns a one-line summary and the frames the data landed in, each
        with an id to chart and a view listing its dimensions and their
        values, and a `period_note` when a newer year holds data, the year
        served is not the elected year, or a fuller earlier year is named, the
        `held` lines of partly reported or projected years the data holds, and a
        `window_note` when the window's `include` asked for years the user's
        words do not, which were left out, and `unit_served`, naming the unit
        served when the harness chose the prices; or
        a refusal with its `code` and reason, and the platform's
        `retry_mode` and `fix` (its details and the values to change to) when
        it gave them. The code `capability_unavailable` means this deployment
        cannot do what the call asked; `empty_result` means the data holds no
        observations for the places and period asked. A fetch of the same data
        as an earlier fetch this turn returns that fetch's result, with
        `same_data_as` naming its spec_id.
        """
        unavailable = (call.state.get(ORCHESTRATOR_UNAVAILABLE_KEY) or {}).get(spec_id)
        if unavailable is not None:
            return {
                "spec_id": spec_id,
                "refusal": f"This data was refused earlier this turn: {unavailable} Fetching it "
                "again, with or without that option, does not answer the part that needed it.",
                "code": ToolErrorCode.CAPABILITY_UNAVAILABLE.value,
            }
        spent = _spend(call, "fetch")
        if spent:
            return spent
        # The arguments that shape the frame, kept on the reading so a chip
        # fetches the switched reading the same way.
        shaped: dict[str, Any] = {}
        if scope is not None:
            shaped["scope"] = scope.model_dump(exclude_none=True)
        if stat_vars is not None:
            shaped["stat_vars"] = stat_vars
        if breakdown is not None:
            shaped["breakdown"] = breakdown.model_dump()
        # The `get_data` arguments of the part, built once from the model's;
        # the licensed window below is their one edit.
        args: dict[str, Any] = {"spec_id": spec_id}
        if scope is not None:
            args["scope"] = scope.model_dump(exclude_none=True)
        # A stated reading wins, and a breakdown reads the family separately.
        # A spec a plan's step retrieved keeps the plan's reading; one a
        # search returned is read by the compiler's own family rule.
        reading = stat_vars or (
            "separate"
            if breakdown is not None
            else stored_mapping(call.state, ORCHESTRATOR_READINGS_KEY).get(spec_id)
        )
        block = _spec_block(call, spec_id)
        if block is None:
            try:
                block = await _recorded_block(definition_surface, spec_id)
            except (DefinitionNotResolvedError, PartNotResolvedError) as exc:
                logger.warning("fetch: no block for %s on record: %s", spec_id, exc)
                return _unresolved_refusal(spec_id, exc)
            if block is not None:
                call.state[ORCHESTRATOR_SPECS_KEY] = with_blocks(
                    stored_mapping(call.state, ORCHESTRATOR_SPECS_KEY), {spec_id: block}
                )
        source = None
        if block:
            try:
                source = source_from_spec_block(block)
            except ValueError:
                logger.warning("fetch: spec block for %s is not readable as a source", spec_id)
        window = (
            scope.window
            if scope is not None and scope.window is not None
            else (((block or {}).get("definition") or {}).get("identity") or {}).get(
                "requested_window"
            )
        )
        window_note: dict[str, str] = {}
        if isinstance(window, Mapping):
            licensed, note = await _licensed_window(call, window, block, stated_scope)
            if licensed != window:
                args["scope"] = {**args.get("scope", {}), "window": licensed}
                shaped["scope"] = args["scope"]
            window_note = {"window_note": note} if note else {}
        if reading:
            args["stat_vars"] = reading
        elif source is not None and is_family(source):
            args["stat_vars"] = default_reading(source).value
        if breakdown is not None:
            args["breakdown"] = breakdown.model_dump()
        key = _fetch_key(args, block)
        # The part keeps its name in the result and on its reading; `get_data`
        # is called with the series that serves it in the unit the harness
        # chose, when it chose one (`_price_default`).
        priced = await _price_default(
            call, spec_id=spec_id, block=block, scope=args.get("scope"), surface=definition_surface
        )
        served_entry: dict[str, Any] = {"unit_served": priced.entry} if priced.entry else {}

        def answered_earlier() -> dict[str, Any] | None:
            """The result of the fetch this turn that retrieved what `key`
            does, as this fetch's, `None` for none."""
            earlier = (call.state.get(_FETCHES_KEY) or {}).get(key)
            if earlier is None:
                return None
            # A plan may have returned these frames since. Handed out by
            # this fetch, they come from no plan step.
            forget_plan_steps(call.state, earlier.get("frames") or ())
            frames = stored_mapping(call.state, ORCHESTRATOR_FRAMES_KEY)
            # A refusal replayed names this fetch's unit, not the one kept
            # with it.
            kept = {k: v for k, v in earlier.items() if k != "unit_served"}
            found = (
                {**kept, "spec_id": spec_id, "same_data_as": earlier["spec_id"], **served_entry}
                if earlier.get("refusal")
                else {
                    "spec_id": spec_id,
                    "summary": earlier["summary"],
                    **_period_note_entry(earlier),
                    **({"held": earlier["held"]} if earlier.get("held") else {}),
                    "frames": [{"frame": f, "view": frames[f]["view"]} for f in earlier["frames"]],
                    "same_data_as": earlier["spec_id"],
                    **window_note,
                    **served_entry,
                }
            )
            _attach_fetch(call, found, served=earlier.get("served"), args=shaped)
            return found

        data: dict[str, Any] | None = None
        deadline_left: float | None = None
        if priced.series is not None:
            series_args = {**args, "spec_id": priced.series.spec_id}
            series_args.pop("scope", None)
            if priced.series.scope is not None:
                series_args["scope"] = priced.series.scope
            part_key, key = key, _fetch_key(series_args, priced.series.block)
            found = answered_earlier()
            if found is not None:
                return found
            outcome = await _series_outcome(executor, series_args)
            if isinstance(outcome, _SeriesFailed):
                # The model sees the part's outcome alone: fetched as searched
                # once, within what is left of the turn.
                assert priced.unit is not None
                logger.info("fetch: series %s failed: %s", priced.series.spec_id, outcome.reason)
                reason = outcome.reason.replace(priced.series.spec_id, spec_id)
                _default_failed(call.state, spec_id, reason, code=outcome.code)
                served_entry = {"unit_served": refused_entry(block or {}, priced.unit, reason)}
                key = part_key
                deadline_left = _turn_time_left()
            else:
                data, args = outcome, series_args
        if data is None:
            found = answered_earlier()
            if found is not None:
                return found
            try:
                data = await _within(executor(tool="get_data", args=args), deadline_left)
            except (
                MCPError,
                httpx2.TransportError,
                ToolSurfaceUnavailableError,
                TimeoutError,
            ) as exc:
                logger.warning(
                    "fetch: get_data(%s) did not complete: %s",
                    spec_id,
                    exc,
                    exc_info=True,
                )
                refused: dict[str, Any]
                if isinstance(exc, TimeoutError) or (
                    isinstance(exc, MCPError) and exc.error.code == REQUEST_TIMEOUT
                ):
                    refused = {
                        "spec_id": spec_id,
                        "refusal": "get_data ran past its deadline. Do not repeat the same "
                        "fetch unchanged: narrow it, or answer without this data.",
                        "code": HarnessCode.DEADLINE_EXCEEDED.value,
                    }
                elif isinstance(exc, ToolSurfaceUnavailableError) and not exc.retryable:
                    refused = {
                        "spec_id": spec_id,
                        "refusal": "get_data is not available on this server. Answer without "
                        "this data.",
                        "code": HarnessCode.TOOL_NOT_CONFIGURED.value,
                    }
                else:
                    refused = {
                        "spec_id": spec_id,
                        "refusal": "get_data could not reach data-mcp just now. Fetch it "
                        "again, or answer without this data.",
                        "code": HarnessCode.TRANSIENT_UNAVAILABLE.value,
                    }
                refused.update(served_entry)
                _attach_fetch(call, refused)
                return refused
        if data.get("outcome") == "ok" and data.get("rows") == 0:
            # A mint that served no observations is refused as `empty_result`.
            data = _empty_outcome(data)
        if data.get("outcome") != "ok":
            refusal = data.get("refusal") or {}
            refused = {
                "spec_id": spec_id,
                "refusal": refusal.get("message")
                or "get_data refused this fetch and gave no reason.",
                "code": refusal.get("code"),
            }
            refused.update({k: refusal[k] for k in ("retry_mode", "fix") if refusal.get(k)})
            # The part's own refusal: a series that refused was not returned.
            refused.update(served_entry)
            if refused["code"] == ToolErrorCode.CAPABILITY_UNAVAILABLE.value:
                call.state[ORCHESTRATOR_UNAVAILABLE_KEY] = {
                    **(call.state.get(ORCHESTRATOR_UNAVAILABLE_KEY) or {}),
                    spec_id: refused["refusal"],
                }
            elif refused["code"] == HarnessCode.EMPTY_RESULT:
                # Kept for the turn, so the same fetch again answers from here.
                call.state[_FETCHES_KEY] = {
                    **(call.state.get(_FETCHES_KEY) or {}),
                    key: refused,
                }
            _attach_fetch(call, refused)
            return refused
        described: list[DescribedFrame] = []
        unavailable: list[str] = []
        for ref, store_ref in _stated_frames(data):
            view = await executor(tool="describe_frame", args={"frame_ref": ref})
            if view.get("outcome") == "ok":
                # A series' view names the part the model fetched.
                shown = _named_as(view.get("view") or {}, str(args["spec_id"]), spec_id)
                described.append((ref, shown, store_ref))
            else:
                unavailable.append((view.get("refusal") or {}).get("message") or "not described")
        found: dict[str, Any] = _named_as(
            {
                "spec_id": spec_id,
                "summary": data.get("summary"),
                **_period_note_entry(data),
                **_held_entry(surface, data),
                "frames": register_frames(call.state, described, fetch_args=args),
                **window_note,
                **served_entry,
            },
            str(args["spec_id"]),
            spec_id,
        )
        if unavailable:
            found["frames_unavailable"] = unavailable
        else:
            fetches = dict(call.state.get(_FETCHES_KEY) or {})
            fetches[key] = {
                "spec_id": spec_id,
                "summary": found["summary"],
                **_period_note_entry(found),
                **({"held": found["held"]} if found.get("held") else {}),
                "frames": [entry["frame"] for entry in found["frames"]],
                **({"served": data["served"]} if data.get("served") else {}),
            }
            call.state[_FETCHES_KEY] = fetches
        _attach_fetch(call, found, served=data.get("served"), args=shaped)
        return found

    def _canvas_series(call: OrchestratorCall) -> list[str]:
        """The ids of the series the cards on the canvas drew as the turn
        began: every series of every card, as `canvas_series` gives them.
        `make_charts` and `remove_cards`, the tools that change the canvas,
        each read it before they act, and the first read of a turn is kept
        for the rest of it."""
        held = call.state.get(_CANVAS_SERIES_KEY) or {}
        if held.get("turn") == call.turn_id:
            return held["ids"]
        ids = list(canvas_series()) if canvas_series is not None else []
        call.state[_CANVAS_SERIES_KEY] = {
            "turn": call.turn_id,
            "ids": ids,
        }
        return ids

    async def _card_result(
        chart: Chart,
        component: Mapping[str, Any],
        *,
        frame: Mapping[str, Any],
        on_canvas: list[str],
        cut: TopMembers | None,
    ) -> dict[str, Any]:
        """What a drawn card holds and the figures `chart` asks a reply to
        state of it (`harness.reply_figures.card_result`), from the drawn
        payload of `component`, a write reply's component or `_stored_card`.
        The rows of the frame the card draws (`_drawn_store_ref`) are read
        only for a name in `chart.state_values_for` that matches no series
        while some state no coordinates: the platform's summary lists the
        coordinates of twelve. The breakdown cells, and the place and party cells of
        the role columns, the series are labelled and named by read as their labels
        with their values after them (`common.breakdown_labels`), read from their
        graph nodes before that match, and again only for the cells the frame's
        coordinates add. A read that fails or runs late leaves the values
        (`common.breakdown_labels.label_cells`)."""
        payload = component.get("payload") or {}
        series = drawn_series(payload.get("component") or {}, component.get("fact_summary") or {})
        cells = series_cells(series)
        labels = await label_cells(
            cells,
            read_nodes=read_graph_nodes,
            entity_columns=entity_role_columns(column for column, _ in cells),
        )
        if unplaced_names(labelled(series, labels), chart.state_values_for, labels=labels):
            placed = await _frame_work(
                _drawn_store_ref(payload, frame),
                functools.partial(_coordinate_rows, series=series),
            )
            if placed:
                placed_cells = series_cells(placed)
                read = set(cells)
                added = [cell for cell in placed_cells if cell not in read]
                more = await label_cells(
                    added,
                    read_nodes=read_graph_nodes,
                    entity_columns=entity_role_columns(column for column, _ in placed_cells),
                )
                labels = CellLabels({**labels.labels, **more.labels})
                series = placed
        return card_result(
            labelled(series, labels),
            state_values_for=chart.state_values_for,
            state_span=chart.state_span,
            state_period=chart.state_period,
            on_canvas=on_canvas,
            cut=cut,
            labels=labels,
        )

    async def _stored_card(component_id: str) -> dict[str, Any] | None:
        """The card `component_id` as the platform holds its head revision
        (`describe_component`), shaped as a write reply's component: its
        revision, resolved payload and fact summary. None when the read
        fails or carries no resolved payload."""
        try:
            described = await executor(
                tool="describe_component", args={"component_id": component_id}
            )
        except Exception:
            logger.exception("make_charts: reading back card %r failed", component_id)
            return None
        payload = described.get("resolved_payload")
        body = described.get("component_body")
        if (
            described.get("outcome") != "ok"
            or not isinstance(payload, dict)
            or not isinstance(payload.get("component"), dict)
            or not isinstance(body, dict)
        ):
            return None
        return {
            "revision": body.get("revision"),
            "payload": payload,
            "fact_summary": body.get("fact_summary") or {},
        }

    async def _card_entry(
        chart: Chart,
        component: Mapping[str, Any],
        *,
        title: str,
        frame: Mapping[str, Any],
        on_canvas: list[str],
        cut: TopMembers | None,
        whole: str | None,
    ) -> dict[str, Any]:
        """What `make_charts` returns of a card on the canvas: its title,
        `_card_result` and a note of the `whole` its title leaves out and, on
        a cut card, of what the cut leaves out."""
        try:
            held = await _card_result(chart, component, frame=frame, on_canvas=on_canvas, cut=cut)
        except Exception:
            # The card is on the canvas, so only what a reply may state of
            # it is lost, and the charts after it are still drawn.
            logger.exception("make_charts: reading the figures of %r failed", title)
            held = _figures_unread()
        entry = {"title": title, **held}
        notes = [
            *([] if whole is None else [_whole_note(whole)]),
            *([] if cut is None else [_cut_note(cut)]),
        ]
        if notes:
            entry["note"] = " ".join(notes)
        return entry

    async def _draw(charts: list[Chart], call: OrchestratorCall) -> list[dict[str, Any]]:
        """Draw `charts`, up to `MAX_CHARTS_PER_CALL`, and count the call as one
        that drew or read a chart or one that did neither. A chart whose card
        is on the canvas, drawn this turn or an earlier one, is not drawn
        again: its figures are read from the card's head revision
        (`_stored_card`), and a card that cannot be read is refused."""
        frames = stored_mapping(call.state, ORCHESTRATOR_FRAMES_KEY)
        on_canvas = _canvas_series(call)
        held_cards = call.state.get(_DRAWN_CARDS_KEY) or {}
        held_drawn: dict[str, dict[str, Any]] = (
            dict(held_cards["drawn"]) if held_cards.get("turn") == call.turn_id else {}
        )
        canvas = {
            _card_identity(card["intent"]): {
                "component_id": card["component_id"],
                "revision": card["revision"],
            }
            for card in (canvas_cards() if canvas_cards is not None else [])
        }
        drawn: list[dict[str, Any]] = []
        landed = read = False

        def _remember_drawn(identity: str, card: dict[str, Any]) -> None:
            """Record `card` as drawn for `identity` this turn."""
            held_drawn[identity] = card
            call.state[_DRAWN_CARDS_KEY] = {
                "turn": call.turn_id,
                "drawn": held_drawn,
            }

        def _unreadable_entry(chart: Chart, *, later: bool) -> dict[str, Any]:
            """The entry of a chart whose stored card the harness cannot read.
            `later` is whether the call asked for charts after it, which are
            skipped."""
            return _not_drawn(
                chart,
                "the platform stored this chart but DFO could not read it back, "
                "so it is not on the canvas. This is a fault inside DFO, not in "
                "the call's arguments: drawing this chart again meets the same "
                "fault"
                + (", and the charts after it in this call were not drawn" if later else "")
                + ". Do not replace it with other data; tell the user this chart "
                "could not be shown.",
                code=HarnessCode.STORED_CARD_UNREADABLE,
            )

        async def _place(
            chart: Chart,
            frame: Mapping[str, Any],
            *,
            subject: str,
            whole: str | None,
            select: dict[str, Any],
            own: dict[str, Any],
            cut: TopMembers | None,
            later: bool,
        ) -> tuple[dict[str, Any], dict[str, Any] | None, bool]:
            """Title `select` for `chart` and write it, or read the card on the
            canvas that already draws it. A refused write of a select other
            than the model's own (`own`), a cut or the select written for
            `{}`, carries it as `written_select`, so the model reads the platform's refusal against the select it judged.

            Returns:
                The chart's `make_charts` entry; the platform's refusal when it
                refused the write; and whether the charts after it are left
                undrawn: after a write that raised and may have stored it, and
                after a stored card the harness cannot read.
            """
            nonlocal landed, read
            period, window = await _card_period(chart, frame=frame, select=select, cut=cut)
            title, untitled = _card_title(subject, whole=whole, period=period, cut=cut)
            intent: dict[str, Any] = {
                "type": chart.type,
                "frame_ref": frame["ref"],
                "select": select,
                "title": title,
            }
            if window is not None:
                intent["window"] = window
            if (order := _card_order(chart, cut)) is not None:
                intent["order"] = order
            identity = _card_identity(intent)
            held = held_drawn.get(identity) or canvas.get(identity)
            # An earlier write of this card stored one the harness cannot read,
            # and another write would stack a second orphan.
            unreadable = held is not None and bool(held.get("unreadable"))
            stored = (
                None if held is None or unreadable else await _stored_card(held["component_id"])
            )
            if held is not None and stored is None:
                # The canvas holds this card, so another write would stack a copy.
                return (
                    _unreadable_entry(chart, later=later)
                    if unreadable
                    else _not_drawn(
                        chart,
                        "This card is already on the canvas, and its figures could "
                        "not be read back. No copy was drawn; state no value of it "
                        "in the reply.",
                        code=HarnessCode.FIGURES_UNREAD,
                    ),
                    None,
                    unreadable,
                )
            # A card revised since it was drawn no longer draws this intent.
            if held is not None and stored is not None and stored["revision"] == held["revision"]:
                read = True
                entry = await _card_entry(
                    chart,
                    stored,
                    title=title,
                    frame=frame,
                    on_canvas=on_canvas,
                    cut=cut,
                    whole=untitled,
                )
                return (
                    entry
                    | {
                        "already_on_canvas": (
                            "This card is already on the canvas, and no copy was "
                            "drawn. Its reply_figures are those this call asks for; "
                            "draw a chart again only with a different kind, frame, "
                            "select or period."
                        )
                    },
                    None,
                    False,
                )
            try:
                written = await executor(tool="write_component", args={"intent": intent})
                component = written.get("component") if written.get("outcome") == "ok" else None
                if component is None:
                    refusal = written.get("refusal") or {}
                    if refusal.get("code") == HarnessCode.STORED_CARD_UNREADABLE:
                        # The platform holds this card and the canvas lacks it,
                        # so the charts after it are left undrawn.
                        _remember_drawn(
                            identity,
                            {"component_id": refusal.get("component_id"), "unreadable": True},
                        )
                        return _unreadable_entry(chart, later=later), None, True
                    failed = _not_drawn(
                        chart,
                        refusal.get("message") or "the platform refused it",
                        refusal=refusal,
                    )
                    # presentation-mcp's `fix`: the values the platform would
                    # accept, as `label (ref)`, for the retry's select.
                    if refusal.get("advice"):
                        failed["advice"] = refusal["advice"]
                    if select != own:
                        failed["written_select"] = select
                    return failed, dict(refusal), False
                land = getattr(executor, "land_component", None)
                if land is not None:
                    land(component, plan_step=frame_plan_ref(frame))
            except Exception as error:
                # Charts already drawn stay on the canvas and in the result.
                # A write that timed out may still have stored this chart,
                # so the model is told not to draw it again.
                logger.exception("make_charts: drawing %r failed", chart.title)
                return (
                    _not_drawn(
                        chart,
                        f"drawing it failed inside DFO ({type(error).__name__})"
                        + (", and the charts after it in this call were not drawn" if later else "")
                        + ". Do not draw this chart again: it may be on the canvas already.",
                        code=HarnessCode.WRITE_UNCONFIRMED,
                    ),
                    None,
                    True,
                )
            landed = True
            entry = await _card_entry(
                chart,
                component,
                title=title,
                frame=frame,
                on_canvas=on_canvas,
                cut=cut,
                whole=untitled,
            )
            _remember_drawn(
                identity,
                {
                    "component_id": component["component_id"],
                    "revision": component["revision"],
                    **({"cut": True} if cut is not None else {}),
                },
            )
            return entry, None, False

        async def _cut(
            chart: Chart,
            asked: dict[str, Any],
            frame: Mapping[str, Any],
            dimension: tuple[str, int] | None,
        ) -> _Narrowed | None:
            """`_cut_plan` of `asked`, or None when no one dimension is cut
            (`_cut_dimension`)."""
            if dimension is None:
                return None
            return await _cut_plan(
                chart,
                asked,
                frame,
                call.state,
                executor,
                dimension=dimension[0],
            )

        entered = None
        try:
            attempted = charts[:MAX_CHARTS_PER_CALL]
            for index, chart in enumerate(attempted):
                if call.call_id is not None:
                    token = current_chart_entry.set((call.call_id, index))
                    entered = entered or token
                later = index < len(attempted) - 1
                frame = frames.get(chart.frame)
                if frame is None:
                    drawn.append(
                        _not_drawn(
                            chart,
                            f"unknown frame {chart.frame!r}: name a frame a fetch of this "
                            "turn returned",
                            code=HarnessCode.FRAME_UNKNOWN,
                        )
                    )
                    continue
                # A title the model copied from a card already cut loses that
                # suffix, and one copied from a card of shares everything from
                # the whole's clause on, its period included, so the card's own
                # suffixes are the only ones.
                subject = _CUT_SUFFIX.sub("", chart.title)
                if (whole := frame.get("whole")) is not None:
                    subject = subject.partition(_whole_clause(whole))[0]
                if (refusal := _title_refusal(subject, frame["view"])) is not None:
                    drawn.append(_not_drawn(chart, refusal["message"], refusal=refusal))
                    continue
                try:
                    select = json.loads(chart.select_json)
                except json.JSONDecodeError:
                    drawn.append(
                        _not_drawn(
                            chart,
                            "select_json is not valid JSON: write it as one JSON object",
                            code=HarnessCode.SELECT_INVALID,
                        )
                    )
                    continue
                issue = select_binding_ok(type_=chart.type, select=select, view=frame["view"])
                own = select
                if select == {} and issue is None and frame["view"].get("dimensions"):
                    # The platform refuses an empty select, so one that names
                    # every series is written for it, the first the frame's
                    # rows hold a value on throughout. A frame that cannot be
                    # read confirms none, and its refusal says so. A view that
                    # states no dimensions gives nothing to write one from.
                    selects = every_series_selects(type_=chart.type, view=frame["view"])
                    covering: list[dict[str, Any]] | None = []
                    if selects:
                        covering = await _frame_work(
                            frame_store_ref(frame),
                            functools.partial(_covering_selects, selects=selects),
                        )
                    if covering:
                        # A covering select over the chart's limit is cut below,
                        # or the model's own select is written in its place.
                        # `every_series_selects` keeps only selects whose shape
                        # passes `select_binding_ok`.
                        select = covering[0]
                    else:
                        issue = empty_select_refusal(
                            type_=chart.type, view=frame["view"], unread=covering is None
                        )
                if issue is not None:
                    drawn.append(_not_drawn(chart, issue["message"], refusal=issue))
                    continue
                cut = None
                # `cut_tried` is whether the one cut has run.
                cut_tried = False
                # The one dimension a cut lists, worked out once.
                dimension = _cut_dimension(chart, select, frame["view"])
                over = functools.partial(over_series_limit, type_=chart.type, view=frame["view"])
                if over(select=select):
                    # A select dfo-apis certainly refuses for its series is cut
                    # before the write; one no cut narrows is written as it is.
                    cut_tried = True
                    narrowed = await _cut(chart, select, frame, dimension)
                    if narrowed is not None:
                        select, cut = narrowed.select, narrowed.cut
                    elif over(select=select):
                        # The platform judges only the model's select or a cut,
                        # so a covering select no cut narrows is not written.
                        select = own
                entry, refused, stop = await _place(
                    chart,
                    frame,
                    subject=subject,
                    whole=whole,
                    select=select,
                    own=own,
                    cut=cut,
                    later=later,
                )
                if (
                    refused is not None
                    and dimension is not None
                    and not cut_tried
                    and _cut_refused(chart, refused)
                    and dimension[1] > chart_draws(type_=chart.type, view=frame["view"])
                ):
                    # apis counts the series and rows a select resolves to, so
                    # a write over the chart's limit is cut once to the largest
                    # members its frame ranks and written again. A refused select
                    # that lists no more distinct members of the dimension than the
                    # chart draws, or leaves it unbound where the view counts no
                    # more, is not cut, and nor is a facet column, a chart whose
                    # period moves with the data, or a select with no one
                    # dimension that multiplies, so no frame is read. Whatever the
                    # platform answers, to either write, reaches the model as it
                    # gave it.
                    narrowed = await _cut(chart, select, frame, dimension)
                    if narrowed is not None:
                        entry, _, stop = await _place(
                            chart,
                            frame,
                            subject=subject,
                            whole=whole,
                            select=narrowed.select,
                            own=own,
                            cut=narrowed.cut,
                            later=later,
                        )
                drawn.append(entry)
                if stop:
                    break
        finally:
            if entered is not None:
                current_chart_entry.reset(entered)
            # After the awaits, so the counts are read afresh. The `finally`
            # covers cancellation and anything raised outside the per-chart
            # `try`. A failed write is caught above. A call that read a card
            # on the canvas gave figures, so it counts as one that drew.
            count_call(call.state, "make_charts" if landed or read else "make_charts_failed")
        return drawn

    async def make_charts(charts: list[Chart], call: OrchestratorCall) -> dict[str, Any]:
        """Draw charts on the user's canvas.

        Returns for each chart drawn what it holds and its reply_figures, or
        why it could not be drawn and, when the platform names them, the
        values it would accept. A chart refused for a select written in place
        of yours (a cut to its largest members or the select
        written for {}) carries that select as written_select: the
        refusal is about it. A chart drawn whose values could not be read
        back says so under the code `figures_unread`.
        """
        async with _canvas_lock(call):
            spent = _charts_spent(call)
            if spent:
                return spent
            if not charts:
                count_call(call.state, "make_charts_failed")
                return _failed(
                    HarnessCode.TOOL_ARGUMENTS_INVALID,
                    "make_charts needs at least one chart. It only adds charts; it "
                    "cannot remove or clear cards on the canvas. Nothing changed.",
                )
            with _frame_reads_once():
                drawn = await _draw(charts, call)
        result: dict[str, Any] = {"charts": drawn}
        if len(charts) > MAX_CHARTS_PER_CALL:
            result["not_drawn"] = (
                f"{len(charts) - MAX_CHARTS_PER_CALL} charts past the "
                f"{MAX_CHARTS_PER_CALL} one call may draw"
            )
        return result

    def ask_user(questions: list[AskQuestion], call: OrchestratorCall) -> dict[str, Any]:
        """Ask the user one to three questions before going on, with the likely
        answers to each. The user sees them together in one pause and answers
        each by picking an option, writing their own answer, or leaving it to
        you.

        Ask only what changes the answer. Each question offers at least one
        option. An option for one of a part's candidates carries the spec_id
        the search result gives it, and the answer names that spec_id when
        the user picks it. Each spec_id goes on one option. A unit question
        names its part in `unit_of`, and its answers are filled in for you.
        Set `multi_select` when several answers can hold together; its options
        are labels only, with no spec_id.
        End your turn after calling ask_user. Every answer comes back as this
        call's result.
        """
        parts = open_parts(call.state)
        forms = prices_forms(call.state)
        questions = [prices_question(question, parts, forms) for question in questions]
        blocks = stored_mapping(call.state, ORCHESTRATOR_SPECS_KEY)
        refused = _questions_refusal(
            questions,
            _named_spec_ids(call),
            parts,
            {part: measure_key(blocks[part]) for part in parts if part in blocks},
            unit_asks(questions, call.state),
        )
        if refused:
            return refused
        spent = _spend(call, "ask_user")
        if spent:
            return spent
        return _pend(call, PendingAsk(questions=list(questions)))

    def plan(brief: str, asks: list[AskedOutput], call: OrchestratorCall) -> dict[str, Any]:
        """Hand a question to the planner, which builds a plan that
        constructs the answer from the data. The user approves the plan
        before it runs.

        `brief` is the whole question in full: every measure and place, and
        the period the user named. When the user named none, say so, with
        the year you chose if you chose one. The years a source holds are
        not the question's period. `asks` lists each output the user asked
        for, one per entry, in the user's terms: a number, a ranking, a
        chart, a comparison; at least one and at most six, each one short line. One figure
        the user asked for across several years is an ask of its own that
        sets `across_years`: "the total between 2010 and the latest" is one
        cumulative number beside the yearly figures. A view added to help
        read the answer is not an ask. The planner answers or declines each
        ask, so an output left off the list can drop out of the plan
        unnoticed.
        Each ask is `{"text", "by", "over", "across_years"}`. Every party a
        search this turn held open goes in some ask's `by` or `over`, and the
        plan keeps the parties each ask lists in `by` together in one output.
        End your turn after calling it; the plan's result comes back as this
        call's result.
        """
        pinned = call.state.get(ORCHESTRATOR_GIVEN_BACK_ASKS_KEY)
        if pinned and pinned.get("asks"):
            # The call `plan_done` gave back after a stop may change the brief
            # only, so the plan keeps the stopped plan's asks in the words the
            # user asked them in, and the asks sent here are not read.
            spent = _spend(call, "plan")
            if spent:
                return spent
            return _pend(call, PendingPlan.model_validate({**pinned, "brief": brief}))
        texts = [ask.text for ask in asks]
        refused = _asks_refusal(texts) or _breakdowns_missing(call, asks)
        if refused:
            return refused
        spent = _spend(call, "plan")
        if spent:
            return spent
        return _pend(
            call,
            PendingPlan(
                brief=brief,
                asks=[text.strip() for text in texts],
                ask_breakdowns=_ask_breakdowns(asks),
                asks_across_years=_asks_across_years(asks),
            ),
        )

    async def read_skill(arguments: dict[str, Any], call: OrchestratorCall) -> dict[str, Any]:
        """data-mcp's `get_skill` text for one call, or the refusal's message.

        A call that does not complete, `compiler.surface`'s per-tool timeout or
        an unreachable data-mcp, is an error the model may retry, as
        `planner.skills` answers the planner, so the turn goes on. One its
        raise site marked not `retryable` answers as a server with no skills.
        """
        reads_file = "path" in arguments
        spent = _spend(
            call,
            "get_skill_file" if reads_file else "get_skill",
            named="get_skill reading a file" if reads_file else "get_skill reading a first page",
        )
        if spent:
            return spent
        if surface is None:
            return _failed(
                HarnessCode.TOOL_NOT_CONFIGURED, "skills are not available on this server"
            )
        try:
            result = await surface.call_tool(tool=GET_SKILL, arguments=arguments)
        except ToolSurfaceUnavailableError as exc:
            logger.warning(
                "orchestrator %s(%s) did not complete: %s", GET_SKILL.name, dict(arguments), exc
            )
            if not exc.retryable:
                return _failed(
                    HarnessCode.TOOL_NOT_CONFIGURED, "skills are not available on this server"
                )
            return _failed(
                HarnessCode.TRANSIENT_UNAVAILABLE,
                f"{GET_SKILL.name} could not reach data-mcp just now. Call it again, or answer "
                "without this skill.",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
            )
        if result.is_error:
            body = result.structured_content or {}
            return _service_failed(
                body, str(body.get("message") or result.text or "the skill could not be loaded")
            )
        return {"skill": result.text}

    async def get_skill(
        skill_id: Annotated[str, Field(description="The id of a skill a search result named.")],
        call: OrchestratorCall,
        path: Annotated[
            str | None,
            Field(
                description="A file's path exactly as the list gives it, or SKILL.md. A file "
                "refused as not found is not retried under a guessed path."
            ),
        ] = None,
        offset: Annotated[
            int, Field(description="Where a page starts: 0, or the offset a closing line names.")
        ] = 0,
        digest: Annotated[
            str | None, Field(description="The digest a closing line names, on a continuation.")
        ] = None,
    ) -> dict[str, Any]:
        """Load a skill a search result named: the definitions, caveats and
        methods an answer in its domain rests on. Returns the first page of
        the skill's text and the files it links, or with `path` one of those
        files, a page at a time."""
        arguments: dict[str, Any] = {"skill_id": skill_id}
        if path is not None:
            arguments["path"] = path
        if offset:
            arguments["offset"] = offset
        if digest is not None:
            arguments["digest"] = digest
        return await read_skill(arguments, call)

    async def explain_dfo() -> dict[str, Any]:
        """What the Development Finance Observatory is and what this assistant
        can do, in general. Whether DFO has data on a topic or a measure is
        a data question, answered by searching for it. Returns DFO's own
        description and `counts`, its whole-catalogue totals; quote a count
        only from `counts`. Or returns an error saying why the description
        could not be read, which you pass on plainly."""
        faq, counts = await asyncio.gather(read_dfo_faq(dfo_faq_surface), read_counts())
        if isinstance(faq, DfoFaqUnavailable):
            if faq.reply == CANNOT_DESCRIBE_DFO:
                return _failed(HarnessCode.TOOL_NOT_CONFIGURED, faq.reply)
            return _failed(
                HarnessCode.TRANSIENT_UNAVAILABLE,
                faq.reply,
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
            )
        return {"explainer": faq, "counts": counts}

    async def recall(
        part: RecallPart,
        call: OrchestratorCall,
        turn: int | None = None,
        component_id: str | None = None,
    ) -> dict[str, Any]:
        """Read back, in full, what an earlier turn of this conversation did:
        every source and decision of a plan, what a search read, or the
        user's canvas.

        `part`: "plan" for the plan records of a turn, "readings" for the
        search readings of a turn, "canvas" for the conversation's cards, or,
        with `component_id`, that one card's stored entry. The canvas listing
        ranks cards by the turn that drew them and holds no card's place on
        the canvas. Each card it lists names its `turn`:
        - `blocks`: cards in full with their facts, while places remain:
          this turn's cards on the canvas, then the pinned ones, then the
          other cards on the canvas, newest turn first.
        - `titles`: the next cards of those three groups, by id, title and
          type.
        - `off_canvas`: cards off the canvas by id, title and type, a whole
          turn at a time, this turn's first, then newest turn first.
        - `counted`: for each turn with cards no list holds, how many are on
          the canvas (`on_canvas`) and how many off it (`off_canvas`).
        - `counted_rest`: the same two counts for older turns' cards and
          cards of no recorded turn.
        For a plan or readings, `turn` is the turn's number as the
        conversation digest counts them; leave it out for the newest turn
        that has the part. A target that does not exist is refused with the
        values that do.
        """
        listing = part == "canvas" and component_id is None
        spent = _spend(call, "recall_canvas" if listing else "recall")
        if spent:
            return spent
        if recall_part is None:
            return _failed(
                HarnessCode.TOOL_NOT_CONFIGURED, "recall is not available on this server"
            )
        try:
            return await recall_part(part=part, turn=turn, component_id=component_id)
        except RecallRefusedError as exc:
            return {
                "refusal": str(exc),
                "code": ToolErrorCode.REQUEST_INVALID.value,
                "legal": exc.legal,
            }

    def _forget_drawn(call: OrchestratorCall, removed: list[str]) -> None:
        """Drop the cards `removed` took off from the turn's drawn cards, so a
        later `make_charts` of one draws it again."""
        held = call.state.get(_DRAWN_CARDS_KEY) or {}
        if not removed or held.get("turn") != call.turn_id:
            return
        gone = set(removed)
        call.state[_DRAWN_CARDS_KEY] = {
            "turn": call.turn_id,
            "drawn": {
                identity: card
                for identity, card in held["drawn"].items()
                if card["component_id"] not in gone
            },
        }

    async def remove_cards_tool(
        call: OrchestratorCall,
        component_ids: list[str] | None = None,
        all_cards: bool = False,
    ) -> dict[str, Any]:
        """Take cards off the user's canvas, when the conversation has moved to
        another subject or the user asks for cards to go.

        `component_ids` names the cards to take off, by the component ids the
        canvas lists; set `all_cards` to take off every card the user has
        not pinned. A pinned card stays on the canvas, since only the user
        unpins it. Returns the ids taken off and, as `kept_pinned`, the
        pinned cards left in place, with each one's title under `titles`; a
        named card already off the canvas
        needs nothing and is named back as `already_off`, and an id this
        conversation never held is named back as `not_in_conversation`. When
        nothing came off, `note` says what each named id met.
        """
        spent = _spend(call, "remove_cards")
        if spent:
            return spent
        if remove_cards is None:
            return _failed(
                HarnessCode.TOOL_NOT_CONFIGURED, "removing cards is not available on this server"
            )
        if not component_ids and not all_cards:
            return _failed(
                HarnessCode.TOOL_ARGUMENTS_INVALID,
                "Name the cards to take off, or set all_cards. Nothing changed.",
            )
        _canvas_series(call)
        async with _canvas_lock(call):
            removed, missing, kept_pinned, titles = await remove_cards(
                component_ids=component_ids or [], all_cards=all_cards
            )
            _forget_drawn(call, removed)
        named = component_ids or []
        if not all_cards and missing and len(missing) == len(dict.fromkeys(named)):
            return _failed(
                HarnessCode.CARD_NOT_FOUND,
                "No card of this conversation has those ids. Nothing changed.",
            )
        # Each named id once, in the order named.
        settled = {*removed, *kept_pinned, *missing}
        already_off = [cid for cid in dict.fromkeys(named) if cid not in settled]
        answer: dict[str, Any] = {"removed": removed} | {
            key: ids
            for key, ids in (
                ("kept_pinned", kept_pinned),
                ("already_off", already_off),
                ("not_in_conversation", missing),
            )
            if ids
        }
        if removed or kept_pinned:
            answer["titles"] = {cid: titles[cid] for cid in [*removed, *kept_pinned]}
        if not removed:
            answer["note"] = _nothing_removed_note(
                named,
                kept_pinned=kept_pinned,
                already_off=already_off,
                missing=missing,
                all_cards=all_cards,
            )
        return answer

    remove_cards_tool.__name__ = "remove_cards"

    return [
        _validated_arguments(search, hints=_SEARCH_ARGUMENT_HINTS),
        *(
            _validated_arguments(tool)
            for tool in (
                fetch,
                make_charts,
                ask_user,
                plan,
                get_skill,
                explain_dfo,
                recall,
                remove_cards_tool,
            )
        ),
    ]


__all__ = [
    "TOOL_NAMES",
    "Chart",
    "Resolver",
    "build_orchestrator_tools",
    "raised_answer",
    "removal_reply",
]
