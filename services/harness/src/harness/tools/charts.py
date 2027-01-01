"""The orchestrator's `make_charts` and `remove_cards` tools and their helpers: the `Chart` argument, card identity and titles, chart decisions and the drawn-card record."""

from __future__ import annotations

import functools
import json
import logging
import re
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from types import FunctionType
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal

from analysis_mcp.runner.derived import DerivedUnread, read_graph_nodes
from common.materialisation.records.record_verdict import lookups_for_call
from common.mcp.refusal import RetryMode
from common.mcp.warning_audience import for_model, stated_warnings, warning_code
from common.mcp.warning_text import model_detail
from common.reading.breakdown_labels import CellLabels, entity_role_columns, label_cells
from pydantic import BaseModel, BeforeValidator, Field
from pydantic_core import PydanticKnownError

from harness.cards.charts import limits as model_facing_limits
from harness.cards.charts.binding import (
    MAX_CHARTS_PER_CALL,
    TopMembers,
    enriched_member,
    frame_span,
    period_days,
)
from harness.cards.charts.cuts import (
    TITLE_CHARS,
    CardRecord,
    Cut,
    CutTitle,
    RankedMembers,
    before_left_out,
    fitted_title,
    left_out_clause,
    subject_of,
)
from harness.cards.charts.facts import (
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    Order,
    Placement,
    latest_window,
)
from harness.cards.charts.limits import LINE_CHART_SERIES, SERIES_PER_COMPONENT, TABLE_ROWS
from harness.cards.charts.read_protocol import PLACEMENT_FAULT, decide_with_reads
from harness.cards.charts.reply_figures import (
    DrawnSeries,
    card_result,
    drawn_series,
    frame_with_coordinates,
    labelled,
    series_cells,
    unplaced_names,
)
from harness.cards.charts.revise import (
    change_refused,
    new_headline_change,
    same_select,
)
from harness.cards.charts.rows import (
    FrameRows,
    FrameUnread,
    KindsUnread,
    PlacementFacts,
    PlacementQuery,
    drawn_at_one,
    frame_ranking,
    frame_reads_once,
    frame_work,
    kinds_known,
    placement_facts,
    reads_kinds,
)
from harness.cards.frames.ranking import Direction
from harness.cards.plan_card.sentence_tables import STOP_REASONS, StopCode
from harness.cards.records.text import TURN_CARD_READS
from harness.cards.rolling.cards import named_year
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.plan.state.slot import SessionState, Slot, view_of_dict
from harness.tools.budgets import (
    _TurnTimeSpent,
    charts_spent,
    failed,
    figures_unread,
    names_no_record,
    read_kinds,
    spend,
    within,
)
from harness.tools.call import OrchestratorCall
from harness.tools.recall import nothing_removed_note
from harness.tools.texts import ANSWER_NOW
from harness.turn.executor import Executor
from harness.turn.price_gate import turn_time_left
from harness.turn.slots.budgets import count_call
from harness.turn.slots.frames import (
    as_named_to_model,
    frame_as_held,
    frame_plan_ref,
    frame_store_ref,
    select_as_held,
    value_as_held,
)
from harness.turn.slots.keys import ORCHESTRATOR_CHARTED_SLOT, ORCHESTRATOR_FRAMES_SLOT

if TYPE_CHECKING:
    from harness.tools.build import ToolContext

logger = logging.getLogger(__name__)

# The call's id and the chart's index in its `charts`. The recording executor keeps it with each
# write, so the card names the entry the call's running line announced, however many entries share a
# title and type.
current_chart_entry: ContextVar[tuple[str, int] | None] = ContextVar(
    "make_charts_current_chart_entry", default=None
)
# The series the canvas drew as a turn began: {"turn", "ids"}.
_CANVAS_SERIES_KEY = "orchestrator:canvas_series"
_CANVAS_SERIES_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(_CANVAS_SERIES_KEY, load=view_of_dict)
# The cards drawn this turn that are still on the canvas: {"turn", "drawn"}, `drawn` mapping
# `_card_identity` to {"component_id", "revision", "record"}. A card the harness could not read back
# has "unreadable": True and is not on the canvas.
_DRAWN_CARDS_KEY = "orchestrator:drawn_cards"
_DRAWN_CARDS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(_DRAWN_CARDS_KEY, load=view_of_dict)


def drawn_cards(state: Mapping[str, Any], turn_id: str) -> frozenset[tuple[str, int]]:
    """The cards drawn in turn `turn_id` that are on the canvas and readable, as component id and
    revision. A chart whose card is drawn already keeps its entry, so a set taken later gains
    only the cards drawn in between.
    """
    held = _DRAWN_CARDS_SLOT.read(state)
    if held.get("turn") != turn_id:
        return frozenset()
    return frozenset(
        (card["component_id"], card["revision"])
        for card in held["drawn"].values()
        if not card.get("unreadable") and card.get("component_id")
    )


def left_out_cards(state: Mapping[str, Any]) -> dict[str, str]:
    """Who each card's values leave out, as its title says it, by component id."""
    return {
        component_id: record.left_out
        for component_id, record in card_records(state).items()
        if record.left_out is not None
    }


def card_records(state: Mapping[str, Any] | SessionState) -> dict[str, CardRecord]:
    """By component id. The years of a card whose record states a cut cannot change."""
    held = _DRAWN_CARDS_SLOT.read(state)
    return {
        str(card["component_id"]): CardRecord.from_json(card["record"])
        for card in (held.get("drawn") or {}).values()
        if isinstance(card, Mapping) and card.get("record") and card.get("component_id")
    }


def _note_charted(
    state: SessionState, frame: Mapping[str, Any], *, component_id: str | None = None
) -> None:
    """Add a chart to the turn's charts. One on a plan's frame adds nothing, since the plan's record
    names its sources.
    """
    part = frame.get("part")
    if part is None and component_id is None:
        return
    entry = {"component_id": component_id, TURN_CARD_READS: [part] if part is not None else []}
    charted = ORCHESTRATOR_CHARTED_SLOT.read(state)
    if entry not in charted:
        ORCHESTRATOR_CHARTED_SLOT.write(state, [*charted, entry])


# The most periods a chart counts back from the latest data.
MAX_LATEST_PERIODS = 200


def _within_series_per_component(names: object) -> object:
    """Refuse more names than one component draws under the admitted release. It runs before the
    items are validated, as `max_length` does, so a long list is refused on its length.
    """
    cap = model_facing_limits.limits().series_per_component
    if isinstance(names, list | tuple) and len(names) > cap:
        raise PydanticKnownError(
            "too_long", {"field_type": "List", "max_length": cap, "actual_length": len(names)}
        )
    return names


def _series_per_component_max_items(schema: dict[str, Any]) -> None:
    """`maxItems` has the token `model_facing_limits.state` replaces, in the place pydantic's
    `max_length` puts it.
    """
    entries = list(schema.items())
    at = next(i for i, (key, _) in enumerate(entries) if key == "items") + 1
    entries.insert(at, ("maxItems", SERIES_PER_COMPONENT))
    schema.clear()
    schema.update(entries)


class Chart(BaseModel):
    """One chart to draw from a frame `fetch` or a plan returned."""

    frame: str = Field(description="the id of a frame a fetch or a plan returned this turn")
    type: Literal["line_chart", "bar_chart", "stat_card", "table"] = Field(
        description=(
            "line_chart: a series over time, or up to "
            f"{LINE_CHART_SERIES} places over time as one chart with the place "
            "dimension listing them; bar_chart: places or categories "
            "compared at one period, the latest they share unless period names another; "
            "stat_card: one headline value; table: the detail. "
            "A line_chart and a table show every period their frame covers. To compare "
            "places in several years, draw a table, a line_chart, or one bar_chart for "
            "each year, with its period set. A frame whose rows all cover "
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
            "year the frame covers. Where the frame has `title_adds`, make_charts adds those "
            "words after yours: do not say what they say, in any wording"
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
    period: str | None = Field(
        default=None,
        description=(
            "the one period to draw, written as the frame's coverage writes periods (for "
            "example 2019). Leave it unset for a chart of every period, for the latest "
            "period, and with latest_periods"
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
            f"draws at most {LINE_CHART_SERIES} series, and a bar_chart or a table at "
            f"most {SERIES_PER_COMPONENT}, a table fewer when its rows over the periods "
            f"it covers would pass {TABLE_ROWS}. When a chart the user asked "
            "to see compares more places, donors or categories than that, leave their "
            "dimension unbound: the chart is cut for display to the largest of them at one "
            "period, or on a frame computed from one ranking to the first members of that "
            "ranking, and its title says how many and when. The cut is for showing them: "
            "a user asking which are largest wants a ranking calculated, and a cut chart "
            "does not replace it. Never list a subset you chose to stand in for the "
            "largest. A chart with latest_periods, or over a frame whose view says rolling, "
            "is not cut: list its members from a ranking you asked for, at most as many "
            "as the chart draws."
        )
    )
    order: Literal["largest_first", "smallest_first"] | None = Field(
        default=None,
        description=(
            "the order the user asked a line_chart, bar_chart or table to be drawn in: its "
            "lines, bars or rows ranked by value at the period most of them report. A table "
            "is ordered only when its rows share one unit. Set it only when the user asks for "
            "an order the plan does not already give: a chart of a frame computed from one "
            "ranking keeps and draws its members in the direction of that ranking, lowest "
            "first for one that ranks the lowest first, and an order set here replaces it. "
            "Left unset, any other cut chart is drawn largest first"
        ),
    )
    state_values_for: Annotated[list[str], BeforeValidator(_within_series_per_component)] = Field(
        default_factory=list,
        json_schema_extra=_series_per_component_max_items,
        description=(
            "the series the user asked to be told a value of in words, each named by a "
            "value the frame's view lists for the compared dimension (country/KEN where "
            "the view lists it) or by its label. Leave it empty when the user asked to "
            "see a chart, a ranking, a table or a trend: the card holds those values. "
            "Left empty, a chart of one series returns its latest value in reply_figures. "
            "A chart of several series that share one period and one unit returns its "
            "largest and its smallest, each marked, and every series tying for either "
            "carries the mark; with five series or fewer it returns them all; any other "
            "chart of several returns none"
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


async def _reads_kinds(frame: Mapping[str, Any]) -> bool:
    """Whether a cut of `frame` can read its members' kinds. A dataset frame with no complete store
    pair always can, through its fetch asked again. Raises `_TurnTimeSpent` when the read ran out
    of the turn's time.
    """
    if names_no_record(frame):
        return True
    try:
        return await within(reads_kinds(frame_store_ref(frame), frame["view"]), turn_time_left())
    except TimeoutError:
        raise _TurnTimeSpent from None


# The key of a registered frame's kind read.
_MEMBER_CELLS = "member_cells"


async def _member_cells(
    state: Any, frame_id: str, executor: Executor
) -> dict[str, dict[str, str]] | None:
    """The kind read of the frame `frame_id`. One that succeeded is kept for the turn, and one that
    failed answers `None` and is made again on the next call.
    """
    frames = ORCHESTRATOR_FRAMES_SLOT.read(state)
    frame = frames[frame_id]
    if _MEMBER_CELLS in frame:
        return frame[_MEMBER_CELLS]
    cells = await read_kinds(frame, executor)
    if cells is None:
        return None
    frames = ORCHESTRATOR_FRAMES_SLOT.read(state)
    ORCHESTRATOR_FRAMES_SLOT.write(
        state, {**frames, frame_id: {**frames[frame_id], _MEMBER_CELLS: cells}}
    )
    return cells


def _card_title(
    subject: str,
    *,
    left_out: str | None,
    whole: str | None,
    period: str | None,
    cut: Cut | None,
) -> tuple[str, str | None, CutTitle | None]:
    """A card's title, the whole it leaves out, and the title as data on a cut card.

    In `TITLE_CHARS`: the model's `subject`, who the values leave out, the whole that shares divide
    by, the period, then the cut. A whole that fits only beside a shortened subject is returned for
    the card's note instead. The subject is then shortened so the rest fits.
    """
    dated = "" if period is None else f", {period}"
    words = "" if cut is None else cut.words
    stated = left_out_clause(subject, left_out, ending=dated + words)
    if whole is not None:
        divided = stated + _whole_clause(whole)
        if len(subject + divided + dated + words) <= TITLE_CHARS:
            stated, whole = divided, None
    clause = stated + dated
    if cut is None:
        return fitted_title(subject, clause), whole, None
    title = CutTitle(subject=subject, clause=clause, cut=cut)
    return title.text, whole, title


def _whole_clause(whole: str) -> str:
    return f", of the total {whole}"


_FIRST_YEAR = 1900


def _covered_years(view: Mapping[str, Any]) -> list[str]:
    """Empty for a view that states no coverage."""
    coverage = view.get("coverage") or []
    years = [int(year) for label in coverage for year in re.findall(r"\d{4}", str(label))]
    return [str(year) for year in range(min(years), max(years) + 1)] if years else []


def _title_refusal(subject: str, view: Mapping[str, Any]) -> dict[str, Any] | None:
    """The refusal of a title naming a year the frame covers, since `make_charts` writes the card's
    period and the title would repeat or contradict it. On a frame that follows the latest data
    no earlier year may be named either: it can be the latest year the plan was approved with,
    which the run has moved past.
    """
    covered = _covered_years(view)
    if covered and view.get("rolling"):
        covered = [str(year) for year in range(_FIRST_YEAR, int(covered[-1]) + 1)]
    year = named_year(subject, covered)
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


def _period_refusal(chart: Chart, view: Mapping[str, Any]) -> str | None:
    """Why `chart` cannot draw the one period it names: it counts latest periods too, or the period
    is outside the frame's coverage.
    """
    if chart.period is None:
        return None
    if chart.latest_periods is not None:
        return "period names one period and latest_periods counts several: set one of them"
    coverage = [str(label) for label in view.get("coverage") or []]
    if len(coverage) != 2:
        return None
    first, last = coverage
    asked, start, end = (period_days(label) for label in (chart.period, first, last))
    if asked is None or start is None or end is None:
        # A label with no days to read, such as a fiscal year, is ordered as text.
        held = first <= chart.period <= last
    else:
        held = asked[1] >= start[0] and asked[0] <= end[1]
    if held:
        return None
    span = first if first == last else f"{first} to {last}"
    return f"the frame holds {span}, and period is {chart.period}: name one it holds"


def _card_identity(intent: Mapping[str, Any]) -> str:
    """What a drawn card is: the intent the platform renders it from. The figures a chart asks for
    are no part of it, so asking a drawn card for others reads them from it. The title is, so one
    the platform would refuse is checked afresh.
    """
    return json.dumps(intent, sort_keys=True)


def _unchanged_intent(intent: Mapping[str, Any], decided: ChartIntent) -> dict[str, Any]:
    """A stat card with no change is drawn over the window it has without one."""
    unchanged = {key: value for key, value in intent.items() if key not in ("change", "window")}
    if decided.unchanged_window is not None:
        unchanged["window"] = decided.unchanged_window
    return unchanged


def _latest_periods(chart: Chart, select: Mapping[str, Any], held: int | None) -> int | None:
    """How many latest periods `chart` draws: the number it states, within those its plan counts,
    else the plan's. A chart that draws one period, and a bar chart whose select is yet to be
    written, take none from the plan.
    """
    if held is None or not isinstance(select, Mapping):
        return chart.latest_periods
    unwritten = chart.type == "bar_chart" and not select
    if unwritten or drawn_at_one(chart.type, select):
        return chart.latest_periods
    if chart.latest_periods is None or chart.latest_periods > held:
        logger.info(
            "make_charts: drew the plan's %d latest years on a %s that asked for %s",
            held,
            chart.type,
            chart.latest_periods,
        )
        return held
    return chart.latest_periods


_DIRECTIONS: Mapping[str, Direction] = {
    "largest_first": "descending",
    "smallest_first": "ascending",
}


def _chart_request(
    chart: Chart, select: dict[str, Any], *, latest_years: int | None = None
) -> ChartRequest:
    """`chart` as `decide` takes it. `latest_years` are those the frame's plan counts. A stat card
    asks for DFO's default change, as `/mcp`'s headline does.
    """
    headline = chart.type == "stat_card"
    if chart.period is not None:
        window = {"start": chart.period, "end": chart.period}
    else:
        periods = _latest_periods(chart, select, latest_years)
        window = None if periods is None else latest_window(periods)
    return ChartRequest(
        type=chart.type,
        select=select,
        window=window,
        order=None if chart.order is None else Order(_DIRECTIONS[chart.order]),
        change=new_headline_change(None) if headline else None,
    )


def _chart_facts(frame: Mapping[str, Any]) -> ChartFacts:
    """What `frame` states of itself. Kinds are marked readable only where that is known here, and
    otherwise `decide` asks when a rule needs it.
    """
    reads = True if names_no_record(frame) else kinds_known(frame["ref"], frame["view"])
    return ChartFacts(
        rolls=bool(frame["view"].get("rolling")),
        reads_kinds=reads,
        follows_plan=True,
        titles_periods=True,
    )


async def _decided(
    chart: Chart,
    request: ChartRequest,
    frame: Mapping[str, Any],
    state: Any,
    executor: Executor,
) -> ChartIntent | ChartRefusal | None:
    """`decide` of `request` on `frame`. A kinds read that failed for now refuses the chart as one
    to call again, and a read that ran out of the turn's time as one the turn has no time left
    for.
    """
    try:
        with lookups_for_call():
            decided, _ = await decide_with_reads(
                request,
                frame["view"],
                _chart_facts(frame),
                Placement(),
                reader=_FrameReader(chart=chart, frame=frame, state=state, executor=executor),
                frame_ref=frame["ref"],
                limits=model_facing_limits.limits(),
            )
    except KindsUnread as unread:
        logger.warning("make_charts: the kinds of %s were not read: %s", frame["ref"], unread)
        return _kinds_unread()
    except _TurnTimeSpent:
        logger.warning("make_charts: a read of %s ran out of the turn's time", frame["ref"])
        return _turn_time_spent()
    return decided


def _kinds_unread() -> ChartRefusal:
    """`transient_unavailable`, to call again after a wait."""
    refusal = harness_refusal(
        code=HarnessCode.TRANSIENT_UNAVAILABLE,
        message="make_charts could not read this frame's members just now to rank them. "
        "Call it again, or name the members to draw.",
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
    )
    return ChartRefusal(refusal=refusal, rule="placement_transient")


def _turn_time_spent() -> ChartRefusal:
    """A repeat in this turn meets the same bound, so the refusal says the turn's time is spent."""
    reason = STOP_REASONS[StopCode.TURN_WALL_TIME_SPENT]
    refusal = harness_refusal(
        code=HarnessCode.DEADLINE_EXCEEDED,
        message=f"make_charts could not read this frame's members to rank them, "
        f"because {reason}. {ANSWER_NOW}",
    )
    return ChartRefusal(refusal=refusal, rule="turn_time_spent")


# The longest a chart waits for rows that only word its title. Without them it is titled by the
# periods its view covers.
_TITLE_READ_S = 5.0


@dataclass(frozen=True, kw_only=True)
class _FrameReader:
    """Studio's reads of a chart's frame for `decide_with_reads`. Whether it rolls is read from the
    view, which `_chart_facts` states up front, so `decide` never asks.
    """

    chart: Chart
    frame: Mapping[str, Any]
    state: Any
    executor: Executor

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None:
        read = placement_facts(frame_store_ref(self.frame), query)
        if not query.title_only:
            facts = await read
        else:
            left = turn_time_left()
            try:
                facts = await within(
                    read, _TITLE_READ_S if left is None else min(_TITLE_READ_S, left)
                )
            except Exception:
                logger.warning(
                    "make_charts: %s went unread for its title", self.frame["ref"], exc_info=True
                )
                return None
        return None if isinstance(facts, FrameUnread) else facts

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None:
        return await _member_cells(self.state, self.chart.frame, self.executor)

    async def rolls(self) -> bool:
        return bool(self.frame["view"].get("rolling"))

    async def ranking(self) -> RankedMembers | FrameUnread | None:
        try:
            return await within(frame_ranking(frame_store_ref(self.frame)), turn_time_left())
        except TimeoutError:
            raise _TurnTimeSpent from None

    async def reads_kinds(self) -> bool:
        return await _reads_kinds(self.frame)

    @property
    def refusals(self) -> tuple[type[Exception], ...]:
        # Studio reads the view, which refuses nothing.
        return ()


def _whole_note(whole: str) -> str:
    """The note for the model when the title leaves the whole out."""
    return (
        f"This card's values are shares of the total {whole}, which its title leaves out "
        "for length. Say in the reply what they are shares of."
    )


def _window_note(frame: Mapping[str, Any]) -> str:
    """For the model: every row of the frame covers one span, so `latest_periods` was left out."""
    return (
        f"Every row of this frame covers the one period {frame_span(frame['view'])}, so "
        "latest_periods was left out and the card shows that period. Say so in the reply "
        "if the user asked for recent years."
    )


def _one_period_of_several(
    chart: Chart, frame: Mapping[str, Any], decided: ChartIntent
) -> dict[str, Any] | None:
    """The one period a bar chart comparing members draws and the span its `frame` was read for, or
    `None` for a chart that leaves out nothing it was asked for. `drawn` is `None` where the rows
    that state it were not read.
    """
    if chart.type != "bar_chart" or not drawn_at_one(chart.type, decided.select):
        return None
    coverage = [str(label) for label in frame["view"].get("coverage") or []]
    if not frame.get("years_asked") or len(coverage) != 2 or coverage[0] == coverage[1]:
        return None
    drawn = decided.cut.period if decided.cut is not None else decided.period or chart.period
    return {"drawn": drawn, "read_for": coverage}


def _one_period_note(one_period: Mapping[str, Any]) -> str:
    first, last = one_period["read_for"]
    return (
        f"This bar chart shows {one_period['drawn'] or 'the latest period'} alone, and its "
        f"frame was read for {first} to {last}. If the user asked about a period no card "
        "shows, draw it now: a table or a line_chart of this frame shows every period, and "
        "a bar_chart with period set shows that one. No bar chart shows two periods side "
        "by side."
    )


def _cut_note(cut: TopMembers) -> str:
    """For the model. Members of another kind and members with no value at the cut's period are
    counted apart.
    """
    among = f"{cut.holding} members with a value in {cut.period}"
    if cut.by_own_value:
        drawn = f"This card draws the {len(cut.members)} {cut.ranking.words} of the {among}."
        say = f"it shows the {cut.ranking.words} of them in {cut.period}"
    else:
        first = "lowest" if cut.ranking.direction == "ascending" else "highest"
        drawn = (
            f"This card draws {len(cut.members)} of the {among}: the first of the plan's "
            f"ranking, which ranks another value than this card shows, {first} first. They are "
            "drawn in order of the value this card shows."
        )
        say = "it shows the members that ranking puts first, and name what the ranking measures"
    return (
        f"{drawn} Left out as group totals, unallocated amounts "
        f"or members of another level: {cut.other_kinds}. Left out with no value in {cut.period}: "
        f"{len(cut.unvalued)}. Say in the reply that {say}."
    )


def _drawn_store_ref(payload: Mapping[str, Any], frame: Mapping[str, Any]) -> dict[str, Any]:
    """The pair to read the rows of a written card by: the registered frame's store pair, unless the
    revision's input frame is another. The rolling-card rules move a write to a frame replayed
    for the card's series, and the card then draws that frame's values.
    """
    inputs = (payload.get("provenance") or {}).get("inputs") or []
    drawn = inputs[0] if inputs and isinstance(inputs[0], Mapping) else None
    if drawn is None or dict(drawn) == dict(frame["ref"]):
        return frame_store_ref(frame)
    return dict(drawn)


def _coordinate_rows(
    held: FrameRows,
    *,
    series: Sequence[DrawnSeries],
    select: Mapping[str, Any],
    view: Mapping[str, Any],
) -> list[DrawnSeries]:
    """`series` with coordinates from the frame's rows for those that state none. Enrichment columns
    describe a member and are left out.
    """
    columns = [name for name in held.frame.columns if enriched_member(name) is None]
    return frame_with_coordinates(series, held.frame, select=select, view=view, columns=columns)


def _not_drawn(
    chart: Chart,
    error: str,
    *,
    refusal: Mapping[str, Any] | None = None,
    code: HarnessCode = HarnessCode.CHART_NOT_DRAWN,
) -> dict[str, Any]:
    """The entry of a chart that was not drawn. `error` is the model's reason. The entry states the
    `code`, `retry_mode` and `fix` of `refusal`, else those of `code`.
    """
    if refusal is None or not refusal.get("code"):
        return {"title": chart.title, **failed(code, error)}
    entry = {"title": chart.title, "error": error, "code": str(refusal["code"])}
    if refusal.get("retry_mode"):
        entry["retry_mode"] = str(refusal["retry_mode"])
    if isinstance(refusal.get("fix"), Mapping):
        entry["fix"] = dict(refusal["fix"])
    return entry


def build_charts(ctx: ToolContext) -> tuple[FunctionType, FunctionType]:
    executor, canvas_series, canvas_cards, cut_titles, remove_cards, _canvas_lock = (
        ctx.executor,
        ctx.canvas_series,
        ctx.canvas_cards,
        ctx.cut_titles,
        ctx.remove_cards,
        ctx._canvas_lock,
    )

    def _canvas_series(call: OrchestratorCall) -> list[str]:
        """The series on the canvas as the turn began. Every tool that changes the canvas must read
        it before it acts, and the first read is kept for the turn.
        """
        held = _CANVAS_SERIES_SLOT.read(call.state)
        if held.get("turn") == call.turn_id:
            return held["ids"]
        ids = list(canvas_series()) if canvas_series is not None else []
        _CANVAS_SERIES_SLOT.write(
            call.state,
            {
                "turn": call.turn_id,
                "ids": ids,
            },
        )
        return ids

    async def _card_result(
        chart: Chart,
        component: Mapping[str, Any],
        *,
        frame: Mapping[str, Any],
        select: Mapping[str, Any],
        on_canvas: list[str],
        cut: TopMembers | None,
    ) -> dict[str, Any]:
        """What a drawn card has and the figures a reply may state of it.

        The frame's rows are read only for a name in `chart.state_values_for` that matches no series
        while some state no coordinates, since the platform's summary lists the coordinates of
        twelve. Labels are read from the graph before that match, and a read that fails or is late
        leaves the values.
        """
        payload = component.get("payload") or {}
        series = drawn_series(payload.get("component") or {}, component.get("fact_summary") or {})
        cells = series_cells(series)
        labels = await label_cells(
            cells,
            read_nodes=read_graph_nodes,
            entity_columns=entity_role_columns(column for column, _ in cells),
            expected=(DerivedUnread,),
        )
        if unplaced_names(labelled(series, labels), chart.state_values_for, labels=labels):
            placed = await frame_work(
                _drawn_store_ref(payload, frame),
                functools.partial(
                    _coordinate_rows, series=series, select=select, view=frame["view"]
                ),
            )
            if placed:
                placed_cells = series_cells(placed)
                read = set(cells)
                added = [cell for cell in placed_cells if cell not in read]
                more = await label_cells(
                    added,
                    read_nodes=read_graph_nodes,
                    entity_columns=entity_role_columns(column for column, _ in placed_cells),
                    expected=(DerivedUnread,),
                )
                labels = CellLabels(
                    {**labels.labels, **more.labels},
                    unread_batches=labels.unread_batches + more.unread_batches,
                )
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
        """The card's head revision, shaped as a write reply's component. `None` when the read fails
        or has no resolved payload.
        """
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
            "warnings": body.get("warnings"),
        }

    async def _card_entry(
        chart: Chart,
        component: Mapping[str, Any],
        *,
        title: str,
        frame: Mapping[str, Any],
        select: Mapping[str, Any],
        on_canvas: list[str],
        decided: ChartIntent,
        whole: str | None,
    ) -> dict[str, Any]:
        """What `make_charts` returns of a card on the canvas: its title, contents and warnings, and
        a note of each thing the card leaves out.
        """
        cut = decided.cut
        try:
            held = await _card_result(
                chart, component, frame=frame, select=select, on_canvas=on_canvas, cut=cut
            )
        except Exception:
            # The card is on the canvas, so only what a reply may state of it is lost, and the
            # charts after it are still drawn.
            logger.exception("make_charts: reading the figures of %r failed", title)
            held = figures_unread()
        entry = {"title": title, **held}
        if warnings := [
            {"code": code} | ({"detail": detail} if (detail := model_detail(w)) else {})
            for w in for_model(stated_warnings(component.get("warnings")))
            if (code := warning_code(w))
        ]:
            entry["warnings"] = warnings
        one_period = _one_period_of_several(chart, frame, decided)
        if one_period is not None:
            entry["one_period"] = one_period
        notes = [
            *([] if whole is None else [_whole_note(whole)]),
            *([] if cut is None else [_cut_note(cut)]),
            *([] if one_period is None else [_one_period_note(one_period)]),
            *([_window_note(frame)] if decided.window_dropped is not None else []),
        ]
        if notes:
            entry["note"] = " ".join(notes)
        return entry

    async def _draw(charts: list[Chart], call: OrchestratorCall) -> list[dict[str, Any]]:
        """Draw `charts` and count the call as one that gave figures or one that did not. A chart
        whose card is on the canvas is read from its head revision instead of drawn again. A
        frame is drawn by the values its rows have, and each entry names them as the model's view
        does.
        """
        frames = ORCHESTRATOR_FRAMES_SLOT.read(call.state)
        # The frames whose change a plan computed as a separate frame, which a card on that frame
        # states.
        changed = {entry["change_of"] for entry in frames.values() if entry.get("change_of")}
        on_canvas = _canvas_series(call)
        held_cards = _DRAWN_CARDS_SLOT.read(call.state)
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
        # The titles a chart's title can be copied from, those drawn this turn and not yet landed
        # included.
        known_titles = [
            *(cut_titles() if cut_titles is not None else []),
            *(record.title for record in card_records(call.state).values() if record.title),
        ]
        drawn: list[dict[str, Any]] = []
        landed = read = False

        def _remember_drawn(identity: str, card: dict[str, Any]) -> None:
            held_drawn[identity] = card
            _DRAWN_CARDS_SLOT.write(
                call.state,
                {
                    "turn": call.turn_id,
                    "drawn": held_drawn,
                },
            )

        def _unreadable_entry(chart: Chart, *, later: bool) -> dict[str, Any]:
            """`later` is whether the call asked for charts after it, which are skipped."""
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
            left_out: str | None,
            whole: str | None,
            decided: ChartIntent,
            chosen: Direction | None,
            own: dict[str, Any],
            later: bool,
            change_drawn: bool = False,
        ) -> tuple[dict[str, Any], bool]:
            """Title and write the card, or read the card on the canvas that already draws it, a
            stat card's with or without its change. Returns the entry, and whether the charts
            after it are left undrawn, as after a write that raised and may have stored it.

            `change_drawn` is for a frame whose change a plan computed as a separate frame, so the
            card is written without it. A stat card whose change the platform refuses is written
            once more without one. A refused select other than the model's (`own`) is returned as
            `written_select`, so the model reads the refusal against the select it judged.
            """
            nonlocal landed, read
            select, cut = decided.select, decided.cut
            # A chart of the one period it names is of that period, read from the rows or not.
            period = decided.period or (chart.period if cut is None else None)
            title, untitled, stated = _card_title(
                subject,
                left_out=left_out,
                whole=whole,
                period=period,
                cut=None if cut is None else cut.cut,
            )
            intent: dict[str, Any] = {
                "type": chart.type,
                "frame_ref": frame["ref"],
                "select": select,
                "title": title,
            }
            if decided.window is not None:
                intent["window"] = decided.window
            if decided.order is not None:
                intent["order"] = decided.order
            if decided.change is not None:
                intent["change"] = decided.change
            # What a card written again after the platform refused its change draws.
            unchanged = None if decided.change is None else _unchanged_intent(intent, decided)
            # The canvas may have the card under the other choice of change.
            other = unchanged
            if change_drawn and unchanged is not None:
                # A card of the frame's change states it, so this one is written with none. A card
                # drawn with the change before the plan computed it is this card.
                intent, other, unchanged = unchanged, intent, None
            identity = _card_identity(intent)
            held = held_drawn.get(identity) or canvas.get(identity)
            if held is None and other is not None:
                alias = _card_identity(other)
                held = held_drawn.get(alias) or canvas.get(alias)
            # The harness cannot read the card an earlier write stored, and another write would
            # stack a second orphan.
            unreadable = held is not None and bool(held.get("unreadable"))
            stored = (
                None if held is None or unreadable else await _stored_card(held["component_id"])
            )
            if held is not None and stored is None:
                # The canvas has this card, so another write would stack a copy.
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
                    unreadable,
                )
            # A card revised since it was drawn no longer draws this intent.
            if held is not None and stored is not None and stored["revision"] == held["revision"]:
                read = True
                _note_charted(call.state, frame, component_id=held["component_id"])
                entry = await _card_entry(
                    chart,
                    stored,
                    title=title,
                    frame=frame,
                    select=select,
                    on_canvas=on_canvas,
                    decided=decided,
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
                    False,
                )
            try:
                written = await executor(tool="write_component", args={"intent": intent})
                component = written.get("component") if written.get("outcome") == "ok" else None
                refusal = written.get("refusal") or {}
                if (
                    component is None
                    and unchanged is not None
                    and change_refused(
                        code=refusal.get("code"),
                        pointer=refusal.get("pointer"),
                        window=intent.get("window"),
                    )
                ):
                    # Remembered as the card it then is, one without the change.
                    logger.warning(
                        "make_charts: the platform refused the change of %r (%s at %s); "
                        "writing it with none",
                        title,
                        refusal.get("code"),
                        refusal.get("pointer"),
                    )
                    # The retry's write alone stands for the card, so Activity shows no failure for
                    # this one.
                    supersede = getattr(executor, "supersede_write", None)
                    if supersede is not None:
                        supersede(written)
                    intent, identity = unchanged, _card_identity(unchanged)
                    written = await executor(tool="write_component", args={"intent": intent})
                    component = written.get("component") if written.get("outcome") == "ok" else None
                    refusal = written.get("refusal") or {}
                if component is None:
                    if refusal.get("code") == HarnessCode.STORED_CARD_UNREADABLE:
                        # The platform has this card and the canvas lacks it, so the charts after it
                        # are left undrawn.
                        _remember_drawn(
                            identity,
                            {"component_id": refusal.get("component_id"), "unreadable": True},
                        )
                        return _unreadable_entry(chart, later=later), True
                    failed = _not_drawn(
                        chart,
                        refusal.get("message") or "the platform refused it",
                        refusal=refusal,
                    )
                    # The values the platform would accept, as `label (ref)`, for the retry's
                    # select.
                    if refusal.get("advice"):
                        failed["advice"] = refusal["advice"]
                    # The platform stores a select sorted, without repeats and each value as text,
                    # so one equal in that form is the model's.
                    if not same_select(own, select):
                        failed["written_select"] = select
                    return failed, False
                land = getattr(executor, "land_component", None)
                if land is not None:
                    land(component, plan_step=frame_plan_ref(frame), part=frame.get("part"))
            except Exception as error:
                # A write that timed out may still have stored this chart, so the model is told not
                # to draw it again.
                logger.exception("make_charts: drawing %r failed", chart.title)
                return (
                    _not_drawn(
                        chart,
                        f"drawing it failed inside DFO ({type(error).__name__})"
                        + (", and the charts after it in this call were not drawn" if later else "")
                        + ". Do not draw this chart again: it may be on the canvas already.",
                        code=HarnessCode.WRITE_UNCONFIRMED,
                    ),
                    True,
                )
            landed = True
            record = CardRecord(
                title=stated,
                period=period or "",
                chosen_order=chosen if intent.get("order") else None,
                left_out=left_out,
            )
            if stated is not None:
                known_titles.append(stated)
            entry = await _card_entry(
                chart,
                component,
                title=title,
                frame=frame,
                select=select,
                on_canvas=on_canvas,
                decided=decided,
                whole=untitled,
            )
            _remember_drawn(
                identity,
                {
                    "component_id": component["component_id"],
                    "revision": component["revision"],
                    "record": record.as_json(),
                },
            )
            return entry, False

        entered = None
        try:
            attempted = charts[:MAX_CHARTS_PER_CALL]
            for index, asked in enumerate(attempted):
                chart = asked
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
                _note_charted(call.state, frame)
                chart = chart.model_copy(
                    update={"state_values_for": value_as_held(chart.state_values_for, frame)}
                )
                named, frame = frame, frame_as_held(frame)
                # A title copied from another card loses that card's suffixes, so this card's are
                # the only ones.
                subject = subject_of(chart.title, known_titles)
                if (whole := frame.get("whole")) is not None:
                    subject = subject.partition(_whole_clause(whole))[0]
                if (left_out := frame.get("left_out")) is not None:
                    subject = before_left_out(subject, left_out)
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
                if (unfit := _period_refusal(chart, frame["view"])) is not None:
                    drawn.append(_not_drawn(chart, unfit, code=HarnessCode.TOOL_ARGUMENTS_INVALID))
                    continue
                own = select = select_as_held(select, frame["view"], named)
                request = _chart_request(chart, own, latest_years=frame.get("latest_years"))
                try:
                    decided = await _decided(chart, request, frame, call.state, executor)
                except Exception:
                    # A fault placing this chart leaves the charts before it on the canvas and the
                    # ones after it still to try.
                    logger.exception("placing a %s on %s failed", chart.type, frame["ref"])
                    drawn.append(_not_drawn(chart, PLACEMENT_FAULT))
                    continue
                if isinstance(decided, ChartRefusal):
                    refusal = decided.refusal
                    drawn.append(_not_drawn(chart, refusal["message"], refusal=refusal))
                    continue
                assert isinstance(decided, ChartIntent)  # only a refusal stage keeps a refusal
                entry, stop = await _place(
                    chart,
                    frame,
                    subject=subject,
                    left_out=left_out,
                    whole=whole,
                    decided=decided,
                    chosen=request.stated_direction,
                    own=own,
                    later=later,
                    change_drawn=chart.frame in changed,
                )
                drawn.append(entry)
                if stop:
                    break
        finally:
            if entered is not None:
                current_chart_entry.reset(entered)
            # After the awaits, so the counts are read afresh. In the `finally`, so cancellation and
            # anything raised outside the per-chart `try` are counted. A card read on the canvas
            # gave figures, so it counts as drawn.
            count_call(call.state, "make_charts" if landed or read else "make_charts_failed")
        # A stop leaves the charts after it without an entry.
        return [
            as_named_to_model(entry, frames.get(chart.frame) or {})
            for chart, entry in zip(attempted, drawn, strict=False)
        ]

    async def make_charts(charts: list[Chart], call: OrchestratorCall) -> dict[str, Any]:
        """Draw charts on the user's canvas.

        Returns for each chart drawn what it holds, its reply_figures and `extremes` (the
        highest, lowest, largest rise and largest fall of its one series, or of each named
        in state_values_for), or
        why it could not be drawn and, when the platform names them, the
        values it would accept. A chart refused for a select written in place
        of yours (a cut to the members that rank first or the select
        written for {}) carries that select as written_select: the
        refusal is about it. A chart drawn whose values could not be read
        back says so under the code `figures_unread`.
        """
        async with _canvas_lock(call):
            spent = charts_spent(call)
            if spent:
                return spent
            if not charts:
                count_call(call.state, "make_charts_failed")
                return failed(
                    HarnessCode.TOOL_ARGUMENTS_INVALID,
                    "make_charts needs at least one chart. It only adds charts; it "
                    "cannot remove or clear cards on the canvas. Nothing changed.",
                )
            with frame_reads_once():
                drawn = await _draw(charts, call)
        result: dict[str, Any] = {"charts": drawn}
        if len(charts) > MAX_CHARTS_PER_CALL:
            result["not_drawn"] = (
                f"{len(charts) - MAX_CHARTS_PER_CALL} charts past the "
                f"{MAX_CHARTS_PER_CALL} one call may draw"
            )
        return result

    def _forget_drawn(call: OrchestratorCall, removed: list[str]) -> None:
        """So that a later `make_charts` of one draws it again."""
        held = _DRAWN_CARDS_SLOT.read(call.state)
        if not removed or held.get("turn") != call.turn_id:
            return
        gone = set(removed)
        _DRAWN_CARDS_SLOT.write(
            call.state,
            {
                "turn": call.turn_id,
                "drawn": {
                    identity: card
                    for identity, card in held["drawn"].items()
                    if card["component_id"] not in gone
                },
            },
        )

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
        spent = spend(call, "remove_cards")
        if spent:
            return spent
        if remove_cards is None:
            return failed(
                HarnessCode.TOOL_NOT_CONFIGURED, "removing cards is not available on this server"
            )
        if not component_ids and not all_cards:
            return failed(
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
            return failed(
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
            answer["note"] = nothing_removed_note(
                named,
                kept_pinned=kept_pinned,
                already_off=already_off,
                missing=missing,
                all_cards=all_cards,
            )
        return answer

    remove_cards_tool.__name__ = "remove_cards"

    return make_charts, remove_cards_tool
