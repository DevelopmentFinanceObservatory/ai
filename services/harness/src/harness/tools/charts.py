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
    pointer_root,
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
from harness.cards.records.text import TURN_CARD_READS, TURN_CARD_STEP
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

# The chart a `make_charts` call is drawing while it calls the executor: the
# call's id (`OrchestratorCall.call_id`) and the chart's index in its
# `charts`. The Studio's recording executor keeps it with each write, so the
# card names the entry the call's running line announced
# (`harness.studio.translate.translator`), however many entries share a title and type.
current_chart_entry: ContextVar[tuple[str, int] | None] = ContextVar(
    "make_charts_current_chart_entry", default=None
)
# The ids of the series the canvas drew as a turn began, with the turn's
# id (`OrchestratorCall.turn_id`): {"turn", "ids"}.
_CANVAS_SERIES_KEY = "orchestrator:canvas_series"
_CANVAS_SERIES_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(_CANVAS_SERIES_KEY, load=view_of_dict)
# The cards `make_charts` drew this turn that are still on the canvas:
# {"turn", "drawn"}, `drawn` mapping `_card_identity` to the card's
# {"component_id", "revision", "record"}, the revision it was drawn as and
# its `CardRecord`; a card the harness could not read back
# holds "unreadable": True and is not on the canvas.
# `remove_cards` drops the cards it takes off.
_DRAWN_CARDS_KEY = "orchestrator:drawn_cards"
_DRAWN_CARDS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(_DRAWN_CARDS_KEY, load=view_of_dict)


def drawn_cards(state: Mapping[str, Any], turn_id: str) -> frozenset[tuple[str, int]]:
    """The cards `make_charts` drew in turn `turn_id` that are on the canvas
    (`_DRAWN_CARDS_KEY`), less any it could not read back, each as its component id
    and revision. A chart whose card is drawn already keeps its entry, so a set taken
    later gains only the cards drawn in between."""
    held = _DRAWN_CARDS_SLOT.read(state)
    if held.get("turn") != turn_id:
        return frozenset()
    return frozenset(
        (card["component_id"], card["revision"])
        for card in held["drawn"].values()
        if not card.get("unreadable") and card.get("component_id")
    )


def left_out_cards(state: Mapping[str, Any]) -> dict[str, str]:
    """Who the values of each card `make_charts` drew leave out, as its title says it, by
    component id (`_DRAWN_CARDS_KEY`); no entry for a card leaving nobody out."""
    return {
        component_id: record.left_out
        for component_id, record in card_records(state).items()
        if record.left_out is not None
    }


def card_records(state: Mapping[str, Any] | SessionState) -> dict[str, CardRecord]:
    """The record of each card `make_charts` drew (`_DRAWN_CARDS_KEY`), by component id. The years of a card
    whose record states a cut (`CardRecord.title`) cannot change."""
    held = _DRAWN_CARDS_SLOT.read(state)
    return {
        str(card["component_id"]): CardRecord.from_json(card["record"])
        for card in (held.get("drawn") or {}).values()
        if isinstance(card, Mapping) and card.get("record") and card.get("component_id")
    }


def _note_charted(
    state: SessionState, frame: Mapping[str, Any], *, component_id: str | None = None
) -> None:
    """Add to the turn's charts (`ORCHESTRATOR_CHARTED_KEY`) one asked for on `frame`, or
    the card `component_id` read back for it. A chart asked for on a plan's frame adds
    nothing: the plan's record names its sources."""
    part = frame.get("part")
    if part is None and component_id is None:
        return
    step = frame_plan_ref(frame) if component_id is not None else None
    entry = {
        "component_id": component_id,
        TURN_CARD_READS: [part] if part is not None else [],
        **({TURN_CARD_STEP: list(step)} if step is not None else {}),
    }
    charted = ORCHESTRATOR_CHARTED_SLOT.read(state)
    if entry not in charted:
        ORCHESTRATOR_CHARTED_SLOT.write(state, [*charted, entry])


# The most periods a chart counts back from the latest data.
MAX_LATEST_PERIODS = 200


def _within_series_per_component(names: object) -> object:
    """`names`, refused as pydantic's `max_length` refuses a longer list when
    they pass the series one component draws under the admitted release.

    It runs before the items are validated, as `max_length` does, so a list
    past the cap refuses on its length whatever its items hold."""
    cap = model_facing_limits.limits().series_per_component
    if isinstance(names, list | tuple) and len(names) > cap:
        raise PydanticKnownError(
            "too_long", {"field_type": "List", "max_length": cap, "actual_length": len(names)}
        )
    return names


def _series_per_component_max_items(schema: dict[str, Any]) -> None:
    """Give `schema` a `maxItems` after `items`, where pydantic's
    `max_length` puts it, holding the token `model_facing_limits.state`
    replaces with the admitted release's series per component."""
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


async def _reads_kinds(frame: Mapping[str, Any]) -> bool:
    """Whether a cut of the registered `frame` can read its members' kinds
    (`harness.cards.charts.rows.reads_kinds`), within the time left of the turn: a dataset
    frame with no complete store pair always can, through its fetch asked again
    (`_fetched_again`).

    Raises:
        _TurnTimeSpent: The frame's mint record read ran out of the turn's time.
    """
    if names_no_record(frame):
        return True
    try:
        return await within(reads_kinds(frame_store_ref(frame), frame["view"]), turn_time_left())
    except TimeoutError:
        raise _TurnTimeSpent from None


# The key of a registered frame's entry holding its kind read, each typed
# role's member cells.
_MEMBER_CELLS = "member_cells"


async def _member_cells(
    state: Any, frame_id: str, executor: Executor
) -> dict[str, dict[str, str]] | None:
    """The kind read of the frame registered as `frame_id`
    (`read_kinds`). A read that succeeded is kept for the turn in the
    frame's entry of `ORCHESTRATOR_FRAMES_KEY`; one that failed answers None
    and is made again on the next call."""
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

    The title is the model's `subject`, then who the values leave out
    (`harness.cards.plan_card.populations.left_out_clauses`, set by
    `harness.cards.charts.cuts.left_out_clause`), then on a card of shares the whole
    they divide by (`harness.cards.plan_card.populations.share_wholes`), then the period the
    card shows, then on a cut card which members the cut keeps of how many
    and the period it ranked at, in `TITLE_CHARS`. A whole that fits
    only beside a shortened subject is left out of the title and returned,
    for the card's note (`_whole_note`); the subject is then shortened so
    the rest fits."""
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
    """The clause `_card_title` states a card's whole in."""
    return f", of the total {whole}"


# The earliest year a title is read for.
_FIRST_YEAR = 1900


def _covered_years(view: Mapping[str, Any]) -> list[str]:
    """Every year from the first to the last the frame's coverage names, a
    span's included; none for a view that states no coverage."""
    coverage = view.get("coverage") or []
    years = [int(year) for label in coverage for year in re.findall(r"\d{4}", str(label))]
    return [str(year) for year in range(min(years), max(years) + 1)] if years else []


def _title_refusal(subject: str, view: Mapping[str, Any]) -> dict[str, Any] | None:
    """The `title_names_period` refusal of a model's title naming a year the
    frame covers, `None` for any other title. `make_charts` writes the card's
    period, so a title naming one would state it twice or contradict it. On a frame
    that follows the latest data, a title may name no earlier year either: it can be
    the latest year the plan was approved with, which the run has moved past."""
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
    """Why `chart` cannot draw the one period it names on a frame with `view`: it counts
    latest periods too, or the period lies outside the frame's coverage. None for a chart
    that can, or names none."""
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
    """What a drawn card is: the intent the platform renders and checks it
    from (kind, frame, select, window, order, change, title). The figures a chart
    asks to be stated are no part of it, so asking a drawn card for other figures
    reads them from it. The title stays in, so a title the platform would refuse is
    checked afresh rather than answered from a card drawn under another."""
    return json.dumps(intent, sort_keys=True)


def _unchanged_intent(intent: Mapping[str, Any], decided: ChartIntent) -> dict[str, Any]:
    """`intent`, a stat card written with the change `decided` states, as the
    same card with no change: drawn over the window it has without one
    (`ChartIntent.unchanged_window`)."""
    unchanged = {key: value for key, value in intent.items() if key not in ("change", "window")}
    if decided.unchanged_window is not None:
        unchanged["window"] = decided.unchanged_window
    return unchanged


def _latest_periods(chart: Chart, select: Mapping[str, Any], held: int | None) -> int | None:
    """How many latest periods `chart` draws: the number it states where that is within the
    `held` latest years its plan counts, as a reader who asks for the last three of five
    gets three, and the plan's where it states none or a larger one. A chart that draws one period (`drawn_at_one`), and a bar chart whose select is
    yet to be written, take none from the plan, since the period they state is one year."""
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


# The direction of each order a chart names.
_DIRECTIONS: Mapping[str, Direction] = {
    "largest_first": "descending",
    "smallest_first": "ascending",
}


def _chart_request(
    chart: Chart, select: dict[str, Any], *, latest_years: int | None = None
) -> ChartRequest:
    """`chart`, whose select is `select`, as `decide` takes it. Its window is the one
    period it names, or else the periods it draws counted from the latest
    (`_latest_periods`, `latest_window`), `latest_years` being those the frame's plan
    counts. A stat card asks for
    DFO's default change (`new_headline_change`), as `/mcp`'s headline does. One on
    a frame whose change a plan computed as a frame of its own is written without
    it (`make_charts`' `change_drawn`)."""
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
    """What the registered `frame` states of itself: whether its view says it
    rolls, that its charts follow its plan's ranking and state their periods, and whether its members' kinds can
    be read where no mint record says
    (`harness.cards.charts.rows.kinds_known`); else `decide` asks for that when a rule needs
    it (`_FrameReader.reads_kinds`)."""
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
    """`decide` of `request` on `frame`, its reads run by the shared driver
    (`harness.cards.charts.read_protocol.decide_with_reads`) through `_FrameReader`, the frame's
    mint record read once (`common.materialisation.records.record_verdict.lookups_for_call`). A kinds read
    that failed for now refuses the chart as one to call again (`_kinds_unread`), and
    one that ran out of the turn's time, or a read of the plan's ranking that did, as one
    the turn has no time left for
    (`_turn_time_spent`)."""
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
    """The refusal of a chart whose cut needed its members' kinds, which could not be
    read just now: `transient_unavailable`, to call again after a wait, as a tool
    that could not reach a service just now is refused."""
    refusal = harness_refusal(
        code=HarnessCode.TRANSIENT_UNAVAILABLE,
        message="make_charts could not read this frame's members just now to rank them. "
        "Call it again, or name the members to draw.",
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
    )
    return ChartRefusal(refusal=refusal, rule="placement_transient")


def _turn_time_spent() -> ChartRefusal:
    """The refusal of a chart whose cut needed a read the turn had no time left for,
    in the words a turn's spent time is stated in
    (`harness.cards.plan_card.sentence_tables.STOP_REASONS`):
    a repeat in this turn meets the same bound."""
    reason = STOP_REASONS[StopCode.TURN_WALL_TIME_SPENT]
    refusal = harness_refusal(
        code=HarnessCode.DEADLINE_EXCEEDED,
        message=f"make_charts could not read this frame's members to rank them, "
        f"because {reason}. {ANSWER_NOW}",
    )
    return ChartRefusal(refusal=refusal, rule="turn_time_spent")


# The longest a chart waits for rows that only word its title: a frame just fetched is held
# locally, and one that is not is titled by the periods its view covers.
_TITLE_READ_S = 5.0


@dataclass(frozen=True, kw_only=True)
class _FrameReader:
    """Studio's reads of a chart's frame for `decide_with_reads`: its stored rows
    (`harness.cards.charts.rows.placement_facts`), its members' kinds (`_member_cells`) and
    whether they can be read (`_reads_kinds`), how the plan behind it ranks its members
    (`harness.cards.charts.rows.frame_ranking`), and whether it rolls, which Studio reads
    from the view alone, as `_chart_facts` states it up front, so `decide` never asks."""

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
    """The whole a card of shares divides by, for the model, when its title
    leaves it out (`_card_title`)."""
    return (
        f"This card's values are shares of the total {whole}, which its title leaves out "
        "for length. Say in the reply what they are shares of."
    )


def _window_note(frame: Mapping[str, Any]) -> str:
    """Why a card asked for `latest_periods` was drawn without them, for the model:
    every row of its `frame` covers one span (`ChartIntent.window_dropped`)."""
    return (
        f"Every row of this frame covers the one period {frame_span(frame['view'])}, so "
        "latest_periods was left out and the card shows that period. Say so in the reply "
        "if the user asked for recent years."
    )


def _one_period_of_several(
    chart: Chart, frame: Mapping[str, Any], decided: ChartIntent
) -> dict[str, Any] | None:
    """The one period a bar chart comparing members draws, and the first and last period
    its `frame` was read for, for the model; None for a chart that draws every period it
    was asked for. A frame read for no years in particular (`years_asked`) leaves
    nothing asked for out. `drawn` is None where the rows that state it were not read."""
    if chart.type != "bar_chart" or not drawn_at_one(chart.type, decided.select):
        return None
    coverage = [str(label) for label in frame["view"].get("coverage") or []]
    if not frame.get("years_asked") or len(coverage) != 2 or coverage[0] == coverage[1]:
        return None
    drawn = decided.cut.period if decided.cut is not None else decided.period or chart.period
    return {"drawn": drawn, "read_for": coverage}


def _one_period_note(one_period: Mapping[str, Any]) -> str:
    """What a bar chart of one period leaves out of the periods its frame was read for
    (`_one_period_of_several`), and the charts that show them, for the model."""
    first, last = one_period["read_for"]
    return (
        f"This bar chart shows {one_period['drawn'] or 'the latest period'} alone, and its "
        f"frame was read for {first} to {last}. If the user asked about a period no card "
        "shows, draw it now: a table or a line_chart of this frame shows every period, and "
        "a bar_chart with period set shows that one. No bar chart shows two periods side "
        "by side."
    )


def _cut_note(cut: TopMembers) -> str:
    """What a cut card leaves out, for the model, with the members of another
    kind and the members with no value at the cut's period counted apart."""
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
    """The pair to read the rows of the frame a written card draws: the
    registered `frame`'s store pair, unless the revision's input frame
    (`provenance.inputs[0]` of `payload`) is another. The rolling-card rules
    move a write to a frame replayed for the card's own series
    (`harness.cards.rolling.cards`), a derived frame read from dfo-apis under its
    own pair, and the card then draws that frame's values."""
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
    """`series` with the coordinates the rows of a stored frame with `view`
    that the card's `select` matches give those that state none
    (`frame_with_coordinates`). The coordinates leave out the enrichment
    columns, which describe a member."""
    columns = [name for name in held.frame.columns if enriched_member(name) is None]
    return frame_with_coordinates(series, held.frame, select=select, view=view, columns=columns)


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
        return {"title": chart.title, **failed(code, error)}
    entry = {"title": chart.title, "error": error, "code": str(refusal["code"])}
    if refusal.get("retry_mode"):
        entry["retry_mode"] = str(refusal["retry_mode"])
    if isinstance(refusal.get("fix"), Mapping):
        entry["fix"] = dict(refusal["fix"])
    if isinstance(limit_name := refusal.get("limit_name"), str):
        entry["limit_name"] = limit_name
    return entry


def build_charts(ctx: ToolContext) -> tuple[FunctionType, FunctionType]:
    """The orchestrator's `make_charts` and `remove_cards` tools over `ctx`, which share the turn's canvas series and chart lock."""
    executor, canvas_series, canvas_cards, cut_titles, remove_cards, _canvas_lock = (
        ctx.executor,
        ctx.canvas_series,
        ctx.canvas_cards,
        ctx.cut_titles,
        ctx.remove_cards,
        ctx._canvas_lock,
    )

    def _canvas_series(call: OrchestratorCall) -> list[str]:
        """The ids of the series the cards on the canvas drew as the turn
        began: every series of every card, as `canvas_series` gives them.
        `make_charts` and `remove_cards`, the tools that change the canvas,
        each read it before they act, and the first read of a turn is kept
        for the rest of it."""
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
        """What a drawn card holds and the figures `chart` asks a reply to
        state of it (`harness.cards.charts.reply_figures.card_result`), from the drawn
        payload of `component`, a write reply's component or `_stored_card`.
        The rows of the frame the card draws (`_drawn_store_ref`) are read
        only for a name in `chart.state_values_for` that matches no series
        while some state no coordinates: the platform's summary lists the
        coordinates of twelve. The breakdown cells, and the place and party cells of
        the role columns, the series are labelled and named by read as their labels
        with their values after them (`common.reading.breakdown_labels`), read from their
        graph nodes before that match, and again only for the cells the frame's
        coordinates add. A read that fails or runs late leaves the values
        (`common.reading.breakdown_labels.label_cells`)."""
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
        """What `make_charts` returns of a card on the canvas: its title,
        `_card_result`, the component's own warnings a model reads and a note of the `whole` its title leaves out, on
        a cut card of what the cut leaves out, on a bar chart of one period of the
        several its frame was read for of those it leaves out, stated as `one_period`
        too, and on a card whose `latest_periods` were left out why."""
        cut = decided.cut
        try:
            held = await _card_result(
                chart, component, frame=frame, select=select, on_canvas=on_canvas, cut=cut
            )
        except Exception:
            # The card is on the canvas, so only what a reply may state of
            # it is lost, and the charts after it are still drawn.
            logger.exception("make_charts: reading the figures of %r failed", title)
            held = figures_unread()
        entry = {"title": title, **held}
        if warnings := [
            {"code": code} | ({"detail": w["detail"]} if w.get("detail") else {})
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
        """Draw `charts`, up to `MAX_CHARTS_PER_CALL`, and count the call as one
        that drew or read a chart or one that did neither. A chart whose card
        is on the canvas, drawn this turn or an earlier one, is not drawn
        again: its figures are read from the card's head revision
        (`_stored_card`), and a card that cannot be read is refused. A frame is read and
        drawn by the values its rows hold (`frame_as_held`), and each entry names them as
        the view the model read does."""
        frames = ORCHESTRATOR_FRAMES_SLOT.read(call.state)
        # The frames whose change a plan computed as a frame of its own, which a
        # card on that frame states (`register_frames`' `change_of`).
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
        # The titles a chart's own can be copied from: every cut card's the conversation
        # holds, and those drawn this turn that have not landed yet.
        known_titles = [
            *(cut_titles() if cut_titles is not None else []),
            *(record.title for record in card_records(call.state).values() if record.title),
        ]
        drawn: list[dict[str, Any]] = []
        landed = read = False

        def _remember_drawn(identity: str, card: dict[str, Any]) -> None:
            """Record `card` as drawn for `identity` this turn."""
            held_drawn[identity] = card
            _DRAWN_CARDS_SLOT.write(
                call.state,
                {
                    "turn": call.turn_id,
                    "drawn": held_drawn,
                },
            )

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
            left_out: str | None,
            whole: str | None,
            decided: ChartIntent,
            chosen: Direction | None,
            own: dict[str, Any],
            later: bool,
            change_drawn: bool = False,
        ) -> tuple[dict[str, Any], bool]:
            """Title the card `decide` gave for `chart` and write it, or read the
            card on the canvas that already draws it, a stat card's with or without
            its change (`_unchanged_intent`). A stat card on a frame whose change a
            plan computed as a frame of its own (`change_drawn`) is written without
            its change. `chosen` is the direction of the order the call stated, which the
            card's record keeps. A stat card whose change the platform refuses
            (`harness.cards.charts.revise.change_refused`) is written once more without
            it. A refused write of a
            select other than the model's own (`own`), a cut or the select
            written for `{}`, carries it as `written_select`, so the model reads
            the platform's refusal against the select it judged.

            Returns:
                The chart's `make_charts` entry, and whether the charts after it
                are left undrawn: after a write that raised and may have stored it, and
                after a stored card the harness cannot read.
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
            # The same card with no change: what a card drawn without one, or
            # written again after the platform refused its change, draws.
            unchanged = None if decided.change is None else _unchanged_intent(intent, decided)
            # The same card under the other choice of change, which the canvas
            # may hold for it.
            other = unchanged
            if change_drawn and unchanged is not None:
                # A card of the frame's change states it, so this card is written
                # with none, and the card drawn with the change before the plan
                # computed it is this card.
                intent, other, unchanged = unchanged, intent, None
            identity = _card_identity(intent)
            held = held_drawn.get(identity) or canvas.get(identity)
            if held is None and other is not None:
                alias = _card_identity(other)
                held = held_drawn.get(alias) or canvas.get(alias)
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
                        pointer_root=pointer_root(refusal.get("pointer")),
                        window=intent.get("window"),
                    )
                ):
                    # The platform judged the change DFO asked for, and the card
                    # is drawn without it, remembered as the card it then is.
                    logger.warning(
                        "make_charts: the platform refused the change of %r (%s at %s); "
                        "writing it with none",
                        title,
                        refusal.get("code"),
                        refusal.get("pointer"),
                    )
                    # The retry's write alone stands for the card, so Activity
                    # shows no failure for this one.
                    supersede = getattr(executor, "supersede_write", None)
                    if supersede is not None:
                        supersede(written)
                    intent, identity = unchanged, _card_identity(unchanged)
                    written = await executor(tool="write_component", args={"intent": intent})
                    component = written.get("component") if written.get("outcome") == "ok" else None
                    refusal = written.get("refusal") or {}
                if component is None:
                    if refusal.get("code") == HarnessCode.STORED_CARD_UNREADABLE:
                        # The platform holds this card and the canvas lacks it,
                        # so the charts after it are left undrawn.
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
                    # presentation-mcp's `fix`: the values the platform would
                    # accept, as `label (ref)`, for the retry's select.
                    if refusal.get("advice"):
                        failed["advice"] = refusal["advice"]
                    # A select equal to the model's own in the form the platform stores,
                    # sorted, without repeats and each value as text (`same_select`),
                    # selects what it judged.
                    if not same_select(own, select):
                        failed["written_select"] = select
                    return failed, False
                land = getattr(executor, "land_component", None)
                if land is not None:
                    land(component, plan_step=frame_plan_ref(frame), part=frame.get("part"))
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
                # A title the model copied from a card already cut loses its
                # period and cut, and one copied from a card of shares, or of a total
                # leaving someone out, everything from that clause on, its period
                # included, so the card's own suffixes are the only ones.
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
                    # A fault placing this chart leaves the charts drawn before
                    # it on the canvas and the ones after it still to try.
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
            # After the awaits, so the counts are read afresh. The `finally`
            # covers cancellation and anything raised outside the per-chart
            # `try`. A failed write is caught above. A call that read a card
            # on the canvas gave figures, so it counts as one that drew.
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
        """Drop the cards `removed` took off from the turn's drawn cards, so a
        later `make_charts` of one draws it again."""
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
