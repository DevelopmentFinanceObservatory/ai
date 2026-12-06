"""The orchestrator's `make_charts` helpers: the `Chart` argument, card identity and titles, chart decisions and the drawn-card record."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from common.materialisation.records.record_verdict import lookups_for_call
from pydantic import BaseModel, BeforeValidator, Field
from pydantic_core import PydanticKnownError

from harness import model_facing_limits
from harness.chart_binding import TopMembers, enriched_member, frame_span
from harness.chart_intent import (
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    Order,
    Placement,
    decide_with_reads,
    latest_window,
    new_headline_change,
)
from harness.frame_rows import (
    FrameRows,
    FrameUnread,
    KindsUnread,
    PlacementFacts,
    PlacementQuery,
    kinds_known,
    placement_facts,
    reads_kinds,
)
from harness.graph.interfaces import Executor
from harness.graph.state import ORCHESTRATOR_FRAMES_KEY, frame_store_ref, stored_mapping
from harness.model_facing_limits import LINE_CHART_SERIES, SERIES_PER_COMPONENT, TABLE_ROWS
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.price_gate import turn_time_left
from harness.reply_figures import DrawnSeries, frame_with_coordinates
from harness.rolling_cards import named_year
from harness.sentences import STOP_REASONS, StopCode
from harness.tools.budgets import _failed, _names_no_record, _read_kinds, _TurnTimeSpent
from harness.tools.fetch import _within
from harness.tools.texts import _ANSWER_NOW
from harness.wire import RetryMode

logger = logging.getLogger(__name__)

# The chart a `make_charts` call is drawing while it calls the executor: the
# call's id (`OrchestratorCall.call_id`) and the chart's index in its
# `charts`. The Studio's recording executor keeps it with each write, so the
# card names the entry the call's running line announced
# (`harness.studio_translate`), however many entries share a title and type.
current_chart_entry: ContextVar[tuple[str, int] | None] = ContextVar(
    "make_charts_current_chart_entry", default=None
)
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
            f"draws at most {LINE_CHART_SERIES} series, and a bar_chart or a table at "
            f"most {SERIES_PER_COMPONENT}, a table fewer when its rows over the periods "
            f"it covers would pass {TABLE_ROWS}. When a chart the user asked "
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
    (`harness.frame_rows.reads_kinds`), within the time left of the turn: a dataset
    frame with no complete store pair always can, through its fetch asked again
    (`_fetched_again`).

    Raises:
        _TurnTimeSpent: The frame's mint record read ran out of the turn's time.
    """
    if _names_no_record(frame):
        return True
    try:
        return await _within(reads_kinds(frame_store_ref(frame), frame["view"]), turn_time_left())
    except TimeoutError:
        raise _TurnTimeSpent from None


# The key of a registered frame's entry holding its kind read, each typed
# role's member cells.
_MEMBER_CELLS = "member_cells"


async def _member_cells(
    state: Any, frame_id: str, executor: Executor
) -> dict[str, dict[str, str]] | None:
    """The kind read of the frame registered as `frame_id`
    (`_read_kinds`). A read that succeeded is kept for the turn in the
    frame's entry of `ORCHESTRATOR_FRAMES_KEY`; one that failed answers None
    and is made again on the next call."""
    frames = stored_mapping(state, ORCHESTRATOR_FRAMES_KEY)
    frame = frames[frame_id]
    if _MEMBER_CELLS in frame:
        return frame[_MEMBER_CELLS]
    cells = await _read_kinds(frame, executor)
    if cells is None:
        return None
    frames = stored_mapping(state, ORCHESTRATOR_FRAMES_KEY)
    state[ORCHESTRATOR_FRAMES_KEY] = {
        **frames,
        frame_id: {**frames[frame_id], _MEMBER_CELLS: cells},
    }
    return cells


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


def _chart_request(chart: Chart, select: dict[str, Any]) -> ChartRequest:
    """`chart`, whose select is `select`, as `decide` takes it. A Studio chart
    states no window of fixed periods: its `latest_periods` is the window of that
    many periods counted from the latest (`latest_window`). A stat card asks for
    DFO's default change (`new_headline_change`), as `/mcp`'s headline does. One on
    a frame whose change a plan computed as a frame of its own is written without
    it (`make_charts`' `change_drawn`)."""
    headline = chart.type == "stat_card"
    return ChartRequest(
        type=chart.type,
        select=select,
        window=None if chart.latest_periods is None else latest_window(chart.latest_periods),
        order=Order("descending") if chart.order_by_value else None,
        change=new_headline_change(None) if headline else None,
    )


def _chart_facts(frame: Mapping[str, Any]) -> ChartFacts:
    """What the registered `frame` states of itself: whether its view says it
    rolls, and whether its members' kinds can be read where no mint record says
    (`harness.frame_rows.kinds_known`); else `decide` asks for that when a rule needs
    it (`_FrameReader.reads_kinds`)."""
    reads = True if _names_no_record(frame) else kinds_known(frame["ref"], frame["view"])
    return ChartFacts(rolls=bool(frame["view"].get("rolling")), reads_kinds=reads)


async def _decided(
    chart: Chart,
    request: ChartRequest,
    frame: Mapping[str, Any],
    state: Any,
    executor: Executor,
) -> ChartIntent | ChartRefusal | None:
    """`decide` of `request` on `frame`, its reads run by the shared driver
    (`harness.chart_intent.decide_with_reads`) through `_FrameReader`, the frame's
    mint record read once (`common.materialisation.records.record_verdict.lookups_for_call`). A kinds read
    that failed for now refuses the chart as one to call again (`_kinds_unread`), and
    one that ran out of the turn's time as one the turn has no time left for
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
        logger.warning("make_charts: the kinds of %s ran out of the turn's time", frame["ref"])
        return _turn_time_spent()
    return decided


def _kinds_unread() -> ChartRefusal:
    """The refusal of a chart whose cut needed its members' kinds, which could not be
    read just now: `transient_unavailable`, to call again after a wait, as a tool
    that could not reach a service just now is refused."""
    refusal = harness_refusal(
        code=HarnessCode.TRANSIENT_UNAVAILABLE,
        message="make_charts could not read this frame's members just now to draw the "
        "largest of them. Call it again, or name the members to draw.",
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
    )
    return ChartRefusal(refusal=refusal, rule="placement_transient")


def _turn_time_spent() -> ChartRefusal:
    """The refusal of a chart whose cut needed a read the turn had no time left for,
    in the words a turn's spent time is stated in (`harness.sentences.STOP_REASONS`):
    a repeat in this turn meets the same bound."""
    reason = STOP_REASONS[StopCode.TURN_WALL_TIME_SPENT]
    refusal = harness_refusal(
        code=HarnessCode.DEADLINE_EXCEEDED,
        message=f"make_charts could not read this frame's members to draw the largest of "
        f"them, because {reason}. {_ANSWER_NOW}",
    )
    return ChartRefusal(refusal=refusal, rule="turn_time_spent")


@dataclass(frozen=True, kw_only=True)
class _FrameReader:
    """Studio's reads of a chart's frame for `decide_with_reads`: its stored rows
    (`harness.frame_rows.placement_facts`), its members' kinds (`_member_cells`) and
    whether they can be read (`_reads_kinds`), and whether it rolls, which Studio reads
    from the view alone, as `_chart_facts` states it up front, so `decide` never asks."""

    chart: Chart
    frame: Mapping[str, Any]
    state: Any
    executor: Executor

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None:
        facts = await placement_facts(frame_store_ref(self.frame), query)
        return None if isinstance(facts, FrameUnread) else facts

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None:
        return await _member_cells(self.state, self.chart.frame, self.executor)

    async def rolls(self) -> bool:
        return bool(self.frame["view"].get("rolling"))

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
        return {"title": chart.title, **_failed(code, error)}
    entry = {"title": chart.title, "error": error, "code": str(refusal["code"])}
    if refusal.get("retry_mode"):
        entry["retry_mode"] = str(refusal["retry_mode"])
    if isinstance(refusal.get("fix"), Mapping):
        entry["fix"] = dict(refusal["fix"])
    if isinstance(limit_name := refusal.get("limit_name"), str):
        entry["limit_name"] = limit_name
    return entry
