"""`chart`: draw a frame from a recipe, or revise a chart drawn before.

A recipe names one presentation-mcp member type, one to one (`MEMBER`): `trend` is a
`line_chart`, `ranked_bar` a `bar_chart`, `headline` a `stat_card` and `table` a
`table`. A create reads the frame's dimensions through `describe_frame`, binds the
dimension drawn as series (`bind`), and passes it and the call's `show` to Studio's
compiler (`harness.chart_intent.decide`, `_drawn`), which binds them into the select
(`harness.chart_intent.bound_select`: a compare the chart draws whole is listed whole) and
decides the rest from the frame's rows: the cut to the largest values, the window, the
order and a headline's change. Its reads run through the driver Studio shares
(`harness.chart_intent.decide_with_reads`, at most two). With no compare the chart draws
the frame's one StatVar (`_one_series`). The chart writes one `write_component` intent.

Each recipe draws at most the series or bars the admitted release's limits allow it
(`harness.public_mcp.catalogue.recipe_caps` over `harness.model_facing_limits.limits`),
and a table no more series than fit the release's table rows over the periods its
window draws (`chart_binding.chart_draws`). A `show` naming more values than that refuses
`show_over_cap`, except on a headline, which draws one value and refuses a `show` of
several, or of none, `headline_needs_one_series`. Before the write, when the view's bound
could pass a limit, the series a select resolves to, and a table's rows, are counted
from the frame's rows as dfo-apis counts them (`harness.chart_binding.count_series`,
`harness.chart_binding.kept_points` on a frame keeping a selection in each period), and
a chart over a limit is cut or refused `chart_over_limit`. A chart whose rows could not
be read, and one whose window counts back from the latest on a frame that rolls, is
written as asked, and the platform's refusal of it reaches the caller. With no `show`, a
compare holding more values is cut to the largest at the period most of them hold
(`harness.chart_binding.top_members`), inside a stated window, and its answer says so;
with no column of one value to bind beside it, the chart refuses `show_over_cap`, since
its select would ask for every series. A chart whose period moves with the data is not
cut: one whose window counts back from the latest, or on a frame that rolls (its
`describe_frame` view says so, or its recipe does), and whose count passes a limit,
refuses `show_over_cap` before any write, and draws once `show` names the values. A cut
of a typed role ranks by the kind or type cells of the frame's rows. A dataset frame
whose rows carry none has its own retrieval minted again with them, as Studio does
(`harness.frame_rows.member_kinds`); a read that runs out, or that `get_data` refuses
for now, refuses `service_unavailable`, to repeat. A derived frame whose rows carry
none is not cut by that role. A create and a revise each write once, except a headline
built new, by a create or by a revise to the headline recipe, whose change the
platform refuses, which writes twice. A cut bar chart
is drawn at the period it was cut at, inside a stated window too. A window is read at each end's own
grain, so a year holds each month or day of it (`harness.chart_binding.period_inside`). A
headline built new, by a create or by a revise to the headline recipe, states the percent
change (`harness.chart_intent.new_headline_change`), or on a series in a percent unit
the difference in percentage points (`harness.chart_intent.stated_change`), from the
period before the one it draws, between a stated window's ends read at the frame's grain, or, on a frame that
rolls, from the period before the latest to the latest, counted from the latest. A revise
of a headline keeps the change stored, its basis worked out again over a new window, on
another frame drawn under any window but the stored one, or over a frame whose coverage
may not hold a period the stored chart states
(`harness.chart_intent.frame_moves_periods`), and
adds none to a headline stored without one (`harness.chart_intent.revised_change`), as
Studio's Edit Card does. A revise of a headline on a series in a percent unit states
the difference in place of a stored percent change: `decide` judges the unit by the rows it
reads, else by the frame's view (`harness.chart_intent.series_unit`), and a stored
change kept over rows that went unread keeps that derivation
(`harness.chart_intent.revise_patch`). A revise naming nothing the chart draws, such as
a title alone, reads no frame, so it judges the unit by the unit the stored select
names, else by the one series the stored chart's `fact_summary` lists, and leaves the
change as stored when neither names one
(`harness.chart_intent.stored_stated_change`), as Studio's Edit Card does. A fixed basis of a
percent change needs a positive value at its first end; otherwise the headline states its
value alone, and says why only when that value is not positive. A chart with no compare that asks for every
series refuses `service_unavailable`, to repeat after a wait, when the frame's rows
cannot be read, and `chart_dimension_unbound` when no dimension names every series.
Each of `decide`'s refusals is worded by the rule that refused it (`_REFUSAL_WORDS`), and
a bar's answer says it draws every value only when it does
(`harness.chart_intent.ChartIntent.members`).

The `/mcp` parent keeps no chart state, so any instance can serve a revise. A revise reads
the stored component through `describe_component` and works from its stored intent: the
call is an edit of it (`harness.chart_intent.Edit`), and
`harness.chart_intent.revised_request` states what the chart draws. In place, a revise
keeps every member, window and order the call does not send. A recipe or frame_ref equal
to the stored one names nothing, and neither does a new title, so a revise sending only
those reads no frame and keeps the stored select and window. A window revise keeps the
stored members, a cut trend's the largest in the old window; a `show` names the members
of the stored compare, beside every other key of the stored select; a `compare` with no
`show` works its members out again, as a create does: every value, or past the cap the
largest. A compare naming no dimension, such as the years, draws the frame's one series.
`/mcp` names no order, so every order it writes is derived. A revise naming members, a
`show` or a `compare` alone, is ordered as a create of them is, unless its `show`
selects the stored members; one naming neither keeps the stored order, its period only
beside the select and window it was ranked over. An order `/mcp` cannot state, such as
one by label, stays as stored only on a revise naming neither, and a `compare` alone
replaces it with the derived one. A revise whose drawn select and order equal the
stored ones writes nothing and answers that nothing changed. A window of `{}` clears the
stored one, and the chart's window is worked out as on a chart created with none. A
stored list over what the admitted release draws refuses `show_over_cap`, naming the
stored list and the fixes a revise takes: `show` with fewer values, or `compare` alone
to draw the largest.

- On the same frame and type, `write_component` gets a merge patch holding only the
  members that came out different (`harness.chart_intent.revise_patch`), each whole,
  since the platform puts each top-level member a patch names in place of the stored
  one. A stored member the chart does not write, such as a `scale`, is left as it is,
  and so is a headline's change when only an unread row kept it from being checked.
- A new `frame_ref`, or a recipe whose type differs from the stored one, cannot be
  patched: `write_component` takes neither in a revise. The chart creates a new
  component from the call, keeping only the stored compare and title: a window or show
  the call does not send is worked out as on a create. The answer names the new
  component_id and write_token and says the old one is unchanged.

An answer's first line names what was drawn and, after a write, the component_id and
the write_token, so a `run_steps` step line carries both. The `write_component` reply
follows it. `OpResult.expansion` names the writes a chart sent, in order:
`("write_component",)`, or `("write_component", "write_component")` for a headline
written once more without its refused change. The
`describe_frame`, `describe_component` and `get_data` reads that bind and place it are
left out, and a `run_steps` step lists the analysis verbs alone
(`harness.public_mcp.steps.account`).

`chart_handler` runs it as a `run_steps` op, and `ChartTool` as the `chart` tool;
both run their child calls through an `harness.public_mcp.ops.OpExecutor`. The tool
declares the MCP App view `write_component` declares (`app_meta`), and its answer
carries the write's `structuredContent` and `_meta`, so a host that draws views draws
the chart. `run_steps` declares no view, so a chart step's write asks for the
projection in full (`include_projection` `full`) and its answer carries the Markdown
table a host drawing views would otherwise leave out.

A frame whose recipe states a period against the latest data (a rolling `ops_` frame) is
drawn as Studio draws it. With a `harness.rolling_cards.RollingCards` given, every write, a
create's and a revise's patch, passes `RollingCards.admit` (`_Run.write`), which writes the
card on the frame of the series it draws and refuses a title naming a period the card will
move past. A revise's stored intent is read through the `describe_component` the revise has
already sent (`_ReadOnce`, `_stored_body`). The window a card's frame was fetched with is
read as Studio reads it (`RollingCards.window`), only where the closed-window rule judges the
write, and a card stating a relative period on data defined to end at a stated year refuses.
When no stored object states the window, the call fails closed, to correct by stating the
window's years or by fetching the data again (`_window_unread`): `frame_unavailable` when
nothing was found, `frame_integrity_failed` when an object failed its check,
`recipe_not_found` for a derived frame dfo-apis holds no recipe of, and dfo-apis' own code
for one it did not serve (`artifact_expired`, `snapshot_not_found`, `snapshot_revoked`,
`spec_not_found`, `recipe_frozen`), with `internal_error` for any other code. An unreachable
store or a slow read refuses `service_unavailable` to repeat, and the read goes on so the
retry finds its answer. The differences from Studio are three. The first is a revise that
names the frame the stored card was replayed from: the component records no link back to it,
so the revise names another frame than the card's and creates a new component, saying so
(`test_a_revise_naming_the_frame_a_card_was_replayed_from_creates_a_new_component`).
The second and third are in placement: a headline a create draws asks for its change,
which a stat card Studio's `make_charts` draws does not, and `/mcp` reads a frame's recipe
to judge whether it rolls, where Studio reads the view alone (`_McpReader.rolls`).
`run_chart` starts the call's deadline before any read. Every read before the write, the frame's view and record, a stored
chart, the frame's recipe and its rows, ends no later than it less `_WRITE_RESERVE_S`,
and the rules wait on a replay no later than that. A read before the write still running
then refuses `service_unavailable`, to repeat after `_READS_RETRY_S` (`_in_time`), except
the recipe read, whose lateness leaves whether the frame rolls unknown and refuses
`rolling_replay_pending` (`harness.rolling_cards.recipe_pending`); a read of the rows
that runs out leaves them unread (`_within_reserve`). A frame the platform no
longer holds is rebuilt by the first `describe_frame` read of it, which the public profile
asks to rebuild, and the chart reads it once (`_ReadOnce`), so the rebuild is not asked for
again; a rebuild that loses the frame again refuses as the read does. A rolling frame whose
latest period is not yet worked out refuses `rolling_replay_pending`, which
`harness.public_mcp.refusals.PUBLIC_REFUSALS` words for `/mcp`.

Before any child call, the chart refuses with its own code what presentation-mcp would
refuse in its own words (`_check_ids`): a `frame_ref` `catalogue.frame_pair` does not
admit, and a `component_id` or `write_token` outside presentation-mcp's patterns. A
`show` naming no value refuses `show_empty`, and an empty `title` `title_empty`. A
`show` that names a value no select can name (empty, or over 200 characters), or a list
that names a value missing from the frame's full list of that dimension, refuses
`show_not_in_frame`. A value `show` repeats is drawn once
(`harness.chart_intent.ChartRequest`), and a list of more values than the recipe draws
refuses `show_over_cap`, each before the write.

A refusal of a child call is the chart's own (`harness.public_mcp.ops.public_refusal`):
it names `chart`, the tool or the `run_steps` op, and its arguments, with `fix.argument`
the chart argument whose value the child refused, where one did. A write the platform
refuses `schema_invalid` is read against the intent it sent (`_Run.sent`): a pointer
at a value the call's arguments set names that argument (`_sent`) and keeps the
platform's retry mode, and any other pointer, at a value DFO derived or into the card
the platform built, refuses `do_not_retry` as DFO's fault. presentation-mcp's
notice in place of a data table, which names its own read, is put in `/mcp`'s words,
where `describe` on the component returns the table (`_PUBLIC_NOTICES`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, override

import pyarrow as pa
from common.materialisation.records.record_verdict import (
    RecordVerdict,
    Verdict,
    frame_verdict,
    lookups_for_call,
)
from common.mcp.echoed_text import truncate_value
from common.mcp.refusal import RetryMode
from common.reading.lists import joined
from common.service.call_limit import CallDeadline, current_call_deadline, use_call_deadline
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY
from fastmcp.tools.base import Tool, ToolResult
from mcp.types import ContentBlock, TextContent, ToolAnnotations
from presentation_mcp.assembler.contract import RESOLVED_PAYLOAD_META_KEY
from presentation_mcp.assembler.refusals import COMPONENT_ID_PATTERN, WRITE_TOKEN_PATTERN
from presentation_mcp.projection.card_facts import card_facts
from presentation_mcp.projection.projection import ROWLESS_NOTICE, UNKNOWN_HOST_ROWLESS_NOTICE
from presentation_mcp.server import app_meta
from pydantic import PrivateAttr

from harness import model_facing_limits
from harness.chart_binding import frame_span
from harness.chart_intent import (
    CLEARED,
    DERIVED_SUFFIXES,
    NON_SERIES,
    PLACEMENT_FAULT,
    ChangeDropped,
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    ChartType,
    Edit,
    Named,
    Order,
    Placement,
    change_refused,
    decide_with_reads,
    frame_moves_periods,
    members_order,
    new_headline_change,
    revise_patch,
    revised_change,
    revised_request,
    same_select,
    shown_select,
    stored_compare,
    stored_stated_change,
    window_of,
)
from harness.frame_rows import (
    FrameUnread,
    KindsUnread,
    PlacementFacts,
    PlacementQuery,
    frame_reads_once,
    kinds_known,
    member_kinds,
    placement_facts,
    reads_kinds,
)
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.public_mcp.catalogue import (
    CHART,
    CHART_DESCRIPTION,
    Catalogue,
    chart_schema,
    frame_pair,
)
from harness.public_mcp.ops.ops import (
    REFUSING_VERDICTS,
    OpExecutor,
    OpHandler,
    OpResult,
    OpWarning,
    as_tool_result,
    public_refusal,
    record_refusal,
    refused_op,
)
from harness.public_mcp.ops.refusals import (
    CHART_WINDOW,
    WINDOW_UNREAD_CODES,
    ChildRefusal,
    narrowed,
    pointer_root,
)
from harness.public_mcp.ops.stated import PickRefusal, resolve
from harness.public_mcp.tools.steps.run import (
    DEFAULT_DEADLINE_S,
    CatalogueSource,
    argument_problems,
)
from harness.rolling_cards import (
    WINDOW_RETRY_S,
    AdmittedWrite,
    CardWithheld,
    ClosedWindow,
    DrawnPeriods,
    RollingCards,
    WindowUnread,
    drawn_period_window,
    recipe_pending,
    resolved_basis,
)

logger = logging.getLogger(__name__)

# Each recipe's presentation-mcp member type, one to one.
MEMBER: dict[str, ChartType] = {
    "trend": "line_chart",
    "ranked_bar": "bar_chart",
    "headline": "stat_card",
    "table": "table",
}
RECIPE_OF = {member: recipe for recipe, member in MEMBER.items()}
DEFAULT_RECIPE = "trend"

# Words for the period axis, which no column names.
_TIME_WORDS = frozenset({"time_period", "time", "period", "periods", "year", "years", "date"})
# The most values of a dimension a refusal lists.
_LISTED_VALUES = 10
# The longest value a chart's select names, the write grammar's bound on a select value
# (`intent.v0.json`, 1 to 200 characters). A value outside it fails the platform's schema
# check, which the chart reads as DFO's fault, so `_shown` refuses it as the caller's.
_SELECT_VALUE_CHARS = 200
# The chart argument that can set each top-level key of a `write_component` intent, and
# whether the value a write sends is the one that argument, as the call gave it, set
# (`_sent`). `order` and `change` are DFO's alone.
_SET_BY: dict[str, tuple[str, Callable[[Any, Any], bool]]] = {
    "type": ("recipe", lambda sent, given: MEMBER.get(given) == sent),
    # A card on a rolling frame may be written on its replay, a frame DFO picked.
    "frame_ref": ("frame_ref", lambda sent, given: frame_pair(given) == _stored_pair(sent)),
    "select": ("show", lambda sent, given: True),
    "window": ("window", lambda sent, given: True),
    "title": ("title", lambda sent, given: sent == given),
}


def _sent(intent: Mapping[str, Any], arguments: Mapping[str, Any]) -> dict[str, str]:
    """The keys of `intent`, as a write sends it, whose value the call's `arguments` set,
    each with the argument that set it (`_SET_BY`). A key DFO set, such as a select it
    picked with no `show`, a derived `order`, or a stored title a recreate sends again,
    is left out."""
    sent = {}
    for key, value in intent.items():
        argument, set_by = _SET_BY.get(key, (None, None))
        if argument is None or set_by is None:
            continue
        given = arguments.get(argument)
        if given is not None and set_by(value, given):
            sent[key] = argument
    return sent


_WRITE = "write_component"
_DESCRIBE_COMPONENT = "describe_component"
# Seconds of the call's deadline kept for the write that follows the card's rules.
_WRITE_RESERVE_S = 10.0
# The child calls that bind a chart, which its expansion leaves out.
_READS = frozenset({"describe_frame", "describe_component"})
_RECREATED = {
    "frame": "a revise cannot change a chart's frame_ref",
    "type": "a revise cannot change a chart's type",
}
# presentation-mcp's notices in place of a data table a view host draws, each with the
# words for `/mcp`, where `describe` on the component returns the table.
_PUBLIC_NOTICES = {
    ROWLESS_NOTICE: (
        "The data table is left out, since this client draws the component. `describe` "
        "on its component_id returns it."
    ),
    UNKNOWN_HOST_ROWLESS_NOTICE: (
        "The data table is left out. This server cannot tell whether this client draws "
        "the component as a view. `describe` on its component_id returns the table."
    ),
}


class ChartRefusalError(Exception):
    """A refusal the chart issues itself, before or between its child calls."""

    def __init__(
        self,
        code: str,
        message: str,
        fix: dict[str, Any] | None = None,
        *,
        retry_mode: RetryMode = RetryMode.CORRECT_AND_RETRY,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix or {}
        self.retry_mode = retry_mode
        self.retry_after_s = retry_after_s


class _ChildRefusedError(Exception):
    """A child call the chart sent refused: `result` is its answer, and `argument` the
    chart's argument the call read, `None` for none."""

    def __init__(self, result: OpResult, *, argument: str | None = None) -> None:
        super().__init__(result.code)
        self.result = result
        self.argument = argument


# ----------------------------------------------------------------------------
# Frame views


@dataclass(frozen=True)
class Dimension:
    """One column of a frame as `describe_frame` lists it."""

    name: str
    values: list[str]
    total_count: int
    truncated: bool


@dataclass(frozen=True)
class FrameView:
    """A frame's dimensions, period coverage and series count, from `describe_frame`."""

    frame: Mapping[str, str]
    dimensions: dict[str, Dimension]
    coverage: tuple[str, str] | None
    series_count: int | None
    # Whether the view says the frame's periods move with the latest data, as Studio reads it.
    rolling: bool = False
    # The `describe_frame` view as it was read, which `harness.chart_intent.decide` takes.
    raw: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def parse(cls, frame: Mapping[str, str], text: str) -> FrameView:
        data = json.loads(text)
        dimensions = {
            d["name"]: Dimension(
                name=d["name"],
                values=[str(v) for v in d.get("values", [])],
                total_count=int(d.get("total_count", len(d.get("values", [])))),
                truncated=bool(d.get("truncated")),
            )
            for d in data.get("dimensions", [])
        }
        coverage = data.get("coverage")
        return cls(
            frame=dict(frame),
            dimensions=dimensions,
            coverage=(str(coverage[0]), str(coverage[1])) if coverage else None,
            series_count=data.get("series_count"),
            rolling=bool(data.get("rolling")),
            raw=data,
        )

    def plural_dims(self) -> list[Dimension]:
        """The dimensions that name a series and hold more than one value."""
        return [
            d
            for name, d in self.dimensions.items()
            if d.total_count > 1 and not name.endswith(DERIVED_SUFFIXES) and name not in NON_SERIES
        ]

    def determining(self) -> list[str]:
        """The plural dimensions holding one value per series, so each value names one
        series and binds every other dimension."""
        if not self.series_count:
            return []
        return [d.name for d in self.plural_dims() if d.total_count == self.series_count]


async def frame_view(
    frame: Mapping[str, str], executor: OpExecutor, *, argument: str | None = None
) -> FrameView:
    """The view `describe_frame` gives of `frame`, which the chart's `argument` names,
    `None` for a frame no argument names, such as a ranked one.

    Raises:
        _ChildRefusedError: `describe_frame` refused.
        ChartRefusalError: `describe_frame` answered in a shape it cannot read.
    """
    read = await executor.call("describe_frame", {"frame_ref": dict(frame)})
    if not read.ok:
        raise _ChildRefusedError(read, argument=argument)
    try:
        return FrameView.parse(frame, read.text)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
        pass
    raise ChartRefusalError(
        "frame_unreadable",
        f"The frame {frame.get('spec_id')} could not be read. Pass a frame a get_data or "
        "analysis result returned.",
        {"frame_ref": dict(frame)},
    )


def resolve_role(word: str, view: FrameView) -> str:
    """`word`, a column of the frame or a role word naming one, as that column."""
    column = resolve(word, list(view.dimensions))
    if not isinstance(column, PickRefusal):
        return column
    columns = [d for d in view.dimensions if not d.endswith(DERIVED_SUFFIXES)]
    raise ChartRefusalError(
        "role_unresolved",
        f"{word!r} names no column of this frame. Its columns: {', '.join(columns)}.",
        {"columns": columns},
    )


# ----------------------------------------------------------------------------
# Binding and compiling


def _unbound_fix(dimensions: Iterable[Dimension]) -> dict[str, Any]:
    """The `fix` of `chart_dimension_unbound`: each dimension's name mapped to the first
    values the frame lists of it."""
    return {"dimensions": {d.name: d.values[:10] for d in dimensions}}


def bind(view: FrameView, *, recipe: str, compare: str | None) -> str | None:
    """The dimension drawn as series: the one named, else the only plural one, else the
    one that names each series by itself (`stat_var` first).

    A time word names the period axis, which is no column, so it binds nothing.

    Raises:
        ChartRefusalError: Several dimensions could be the series, or one is left unbound.
    """
    plural = view.plural_dims()
    determining = view.determining()
    if compare is not None and compare not in view.dimensions and compare.lower() in _TIME_WORDS:
        compare = None
    if compare is not None:
        compare = resolve_role(compare, view)
    elif recipe != "headline" and len(plural) > 1:
        if "stat_var" in determining:
            compare = "stat_var"
        elif len(determining) == 1:
            compare = determining[0]
        else:
            raise ChartRefusalError(
                "chart_compare_ambiguous",
                "Several dimensions hold more than one value: "
                + ", ".join(f"{d.name} ({d.total_count})" for d in plural)
                + ". Name one as compare and narrow the others with filter first.",
                {"compare": [d.name for d in plural]},
            )
    elif recipe != "headline":
        compare = plural[0].name if plural else None
    unbound = [] if compare in determining else [d for d in plural if d.name != compare]
    if unbound:
        raise ChartRefusalError(
            "chart_dimension_unbound",
            "A chart draws one dimension as its series; "
            + ", ".join(f"{d.name} holds {d.total_count} values" for d in unbound)
            + ". Narrow it with filter, or chart it as compare.",
            _unbound_fix(unbound),
        )
    return compare


def _one_series(view: FrameView) -> dict[str, Any]:
    """The select of a chart naming no compare: the frame's one StatVar, else `{}`,
    which asks `harness.chart_intent.decide` for every series."""
    stat_var = view.dimensions.get("stat_var")
    return {"stat_var": stat_var.values[0]} if stat_var and stat_var.values else {}


def _check_window(window: Mapping[str, Any] | None) -> None:
    """Refuse a window end counted from the latest whose offset is no whole number.

    Raises:
        ChartRefusalError: `window_invalid`.
    """
    for end in (window or {}).values():
        if not (isinstance(end, Mapping) and end.get("anchor") == "latest"):
            continue
        offset = end.get("offset", 0)
        if not isinstance(offset, int) or isinstance(offset, bool):
            raise ChartRefusalError(
                "window_invalid",
                f"A window's offset counts whole years back from the latest; {offset!r} is "
                'not one. Send an integer such as -1, or a year such as "2020".',
                {"argument": "window", "offset": offset},
            )


# ----------------------------------------------------------------------------
# Running


@dataclass
class _Run:
    """The child calls one chart sends."""

    executor: OpExecutor
    # The `include_projection` each write sends, `None` for the child's default.
    projection: str | None = None
    expansion: list[str] = dataclasses.field(default_factory=list)
    # The verdict of each `spec_` frame's record read, by its pair (`_frame_refused`).
    verdicts: dict[tuple[str, str], RecordVerdict] = dataclasses.field(default_factory=dict)

    # The rules for a card whose period follows the latest data, `None` to write as sent.
    rolling: RollingCards | None = None
    # The call's own arguments, which `_sent` reads each write's intent against.
    arguments: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    # The keys of the intent the last write sent whose value the call's arguments set,
    # each with that argument (`_sent`), `None` before any write.
    sent: dict[str, str] | None = None

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool not in _READS:
            self.expansion.append(tool)
        if tool == _WRITE:
            self.sent = _sent(arguments.get("intent") or {}, self.arguments)
            if self.projection is not None:
                arguments = {**arguments, "include_projection": self.projection}
        return await self.executor.call(tool, arguments)

    async def write(self, arguments: Mapping[str, Any]) -> OpResult:
        """Send the `write_component` call `arguments` after the rules for a card whose
        period follows the latest data (`RollingCards.admit`), when `rolling` is set. The
        card is written on the frame of the series it draws, which may be a replay of the
        frame the intent named.

        The rules wait on a replay no later than the call's deadline less
        `_WRITE_RESERVE_S`, so what the call already spent reading counts against it.

        Raises:
            _ChildRefusedError: A rule withheld the card (`_withheld`), `describe_frame`
                refused the frame a rule reads the view of, or the window a rule reads
                could not be read (`_window_unread`).
            _RecordRefusedError: The record of the frame whose window a rule reads
                refuses, as the chart refuses a record it reads before the write.
        """
        written = await self._written(arguments)
        _require_resolved(written, arguments)
        return written

    async def _written(self, arguments: Mapping[str, Any]) -> OpResult:
        """The reply to the `write_component` call `arguments`, sent through the rules for a
        card whose period follows the latest data when `rolling` is set."""
        rolling = self.rolling
        if rolling is None:
            return await self.call(_WRITE, arguments)
        current = current_call_deadline()
        deadline = None if current is None else current.reserving(_WRITE_RESERVE_S)
        sent: list[OpResult] = []

        async def send(admitted: AdmittedWrite) -> OpResult:
            sent.append(await self.call(_WRITE, admitted.args))
            return sent[-1]

        try:
            return await rolling.written(
                arguments,
                read_view=self._view_of,
                read_stored=self._stored_of,
                send=send,
                drawn=_drawn_periods,
                deadline=deadline,
            )
        except WindowUnread as unread:
            raise _window_unread(unread) from unread
        except CardWithheld as withheld:
            # A card refused after its write is stored. Its handle is handed back, so the
            # caller can patch the title of the card it now holds. Each key is the reply's,
            # else the call's own.
            stored: dict[str, str] = {}
            if sent:
                stored = dict(_component_of(sent[-1]) or {})
                for key in ("component_id", "write_token"):
                    if key not in stored and arguments.get(key):
                        stored[key] = str(arguments[key])
            refused = _withheld(withheld, stored=stored)
            assert refused.child is not None
            raise _ChildRefusedError(refused, argument=refused.child.argument) from withheld

    async def _stored_of(self, component_id: str) -> dict[str, Any] | None:
        """The head revision of `component_id` as `RollingCards.admit` reads it: the
        `describe_component` body, with the revision's resolved payload under
        `resolved_payload`. `None` for a read the platform refuses."""
        read = await self.executor.call(
            _DESCRIBE_COMPONENT, {"component_id": component_id, "include_projection": "none"}
        )
        body = _stored_body(read) if read.ok else None
        if body is None:
            return None
        envelope = (read.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
        return {**body, "resolved_payload": envelope if isinstance(envelope, dict) else None}

    async def _view_of(self, frame: Mapping[str, Any]) -> dict[str, Any] | None:
        """The `describe_frame` view of `frame`, `None` for one that is not JSON.

        Raises:
            _ChildRefusedError: `describe_frame` refused.
        """
        read = await self.executor.call("describe_frame", {"frame_ref": dict(frame)})
        if not read.ok:
            raise _ChildRefusedError(read, argument="frame_ref")
        try:
            view = json.loads(read.text)
        except json.JSONDecodeError:
            return None
        return view if isinstance(view, dict) else None

    def answer(
        self, lead: str, result: OpResult, *, component: Mapping[str, str] | None = None
    ) -> OpResult:
        """The chart's answer: `lead`, then `result`'s content in `/mcp`'s words, or
        `result`'s refusal as the chart's own. A write's `structuredContent` (the view's
        layout) and `_meta` (the values the view binds) pass through, since `chart`
        declares the view `write_component` does (`app_meta`). The caveats of the card
        it wrote are its warnings (`card_warnings`), and `component` is the handle of the
        component it wrote or left as it was."""
        if not result.ok:
            return self.child_refused(result)
        return OpResult(
            op=CHART,
            content=[
                TextContent(type="text", text=lead),
                *(in_public_words(block) for block in result.content),
            ],
            meta=result.meta,
            structured_content=result.structured_content,
            expansion=tuple(self.expansion),
            warnings=card_warnings(result.meta),
            component=component,
        )

    def child_refused(self, result: OpResult, *, argument: str | None = None) -> OpResult:
        """`result`, a child call's refusal, as the chart's own, concerning its
        `argument` when one is named. A write's refusal is read against the intent it
        sent (`sent`), so one pointing into that intent names the argument that set it."""
        child = result.child
        sent = self.sent if child is not None and child.tool == _WRITE else None
        refused = public_refusal(result, name=CHART, argument=argument, sent=sent)
        return dataclasses.replace(refused, expansion=tuple(self.expansion))

    def refused(self, refusal: ChartRefusalError) -> OpResult:
        result = refused_op(
            CHART,
            code=refusal.code,
            retry_mode=refusal.retry_mode,
            message=refusal.message,
            fix=refusal.fix,
        )
        if refusal.retry_after_s is not None and result.refusal is not None:
            waited = {**result.refusal, "retry_after_s": refusal.retry_after_s}
            result = dataclasses.replace(result, refusal=waited)
        return dataclasses.replace(result, expansion=tuple(self.expansion))


class _RecordRefusedError(Exception):
    """A frame's record read refuses, as `record_refusal` words it for the chart."""

    def __init__(self, result: OpResult) -> None:
        super().__init__(result.code)
        self.result = result


# The record verdict each refusal of a window read stands for, which the chart words as it
# words a record it reads before the write (`record_refusal`).
_RECORD_REFUSALS = {"frame_expired": Verdict.GONE, "snapshot_revoked": Verdict.REVOKED}


def _window_unread(unread: WindowUnread) -> Exception:
    """The refusal of a write whose frame's window is unknown or unread
    (`RollingCards.window`). `service_unavailable` repeats after `WINDOW_RETRY_S`. A
    file that aged out or a version taken down refuses as `record_refusal` words it.
    Every other code is corrected the way that always works, by stating the window's
    years (`fix.argument` is `window`), which needs no stored object, under
    `chart_window`'s rows; a code dfo-apis gave outside `WINDOW_UNREAD_CODES` refuses
    `internal_error`, since the same call fails the same way."""
    code, frame = unread.code, frame_pair(unread.frame)
    if code == "service_unavailable":
        envelope = {
            "code": code,
            "retry_mode": RetryMode.RETRY_AFTER_DELAY.value,
            "retry_after_s": WINDOW_RETRY_S,
            "fix": {},
        }
        child = narrowed(_WRITE, envelope, upstream_code=None)
        return _ChildRefusedError(OpResult(op=_WRITE, content=[], child=child))
    if (verdict := _RECORD_REFUSALS.get(code)) is not None and frame is not None:
        return _RecordRefusedError(record_refusal(CHART, frame, RecordVerdict(verdict=verdict)))
    if code not in WINDOW_UNREAD_CODES | {
        "frame_unavailable",
        "frame_integrity_failed",
        "recipe_not_found",
    }:
        logger.error("dfo-apis did not serve %s: unknown code %r", frame, code)
        child = narrowed(
            _WRITE,
            {"code": "internal_error", "retry_mode": RetryMode.DO_NOT_RETRY.value, "fix": {}},
            upstream_code=None,
        )
        return _ChildRefusedError(OpResult(op=_WRITE, content=[], child=child))
    envelope = {"code": code, "retry_mode": RetryMode.CORRECT_AND_RETRY.value, "fix": {}}
    child = narrowed(CHART_WINDOW, envelope, upstream_code=None)
    return _ChildRefusedError(OpResult(op=_WRITE, content=[], child=child), argument="window")


class _ReadOnce:
    """An executor that answers a second `describe_frame` of a frame, or a second
    `describe_component` of a component, from the first read. A frame the public profile
    rebuilt as it was read is not rebuilt again by the read a rolling card's rules make,
    and a revise's stored read is the one the card's rules use. A refused read is not
    kept."""

    def __init__(self, inner: OpExecutor) -> None:
        self._inner = inner
        self._read: dict[str, OpResult] = {}

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool not in {"describe_frame", _DESCRIBE_COMPONENT}:
            return await self._inner.call(tool, arguments)
        key = tool + json.dumps(arguments, sort_keys=True)
        if key not in self._read:
            result = await self._inner.call(tool, arguments)
            if not result.ok:
                return result
            self._read[key] = result
        return self._read[key]


# The retry mode `/mcp` states for each refusal of `RollingCards.admit`: a pending latest
# period is repeated after a delay, a title or a frame the caller can change is corrected,
# and the rest repeat as they are.
_WITHHELD_RETRY = {
    HarnessCode.ROLLING_REPLAY_PENDING: RetryMode.RETRY_AFTER_DELAY,
    HarnessCode.ROLLING_REPLAY_REFUSED: RetryMode.DO_NOT_RETRY,
    HarnessCode.ROLLING_REPLAY_NOT_CONFIGURED: RetryMode.DO_NOT_RETRY,
    HarnessCode.TITLE_QUOTES_ROLLING_PERIOD: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW: RetryMode.CORRECT_AND_RETRY,
}


# The chart argument each refusal of `RollingCards.admit` concerns, where one does.
_WITHHELD_ARGUMENT = {
    HarnessCode.TITLE_QUOTES_ROLLING_PERIOD: "title",
    HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME: "component_id",
    HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW: "frame_ref",
}


def _withheld(withheld: CardWithheld, *, stored: Mapping[str, str] | None = None) -> OpResult:
    """`withheld`, a refusal of `RollingCards.admit`, as `write_component`'s refusal,
    which `public_refusal` words for `/mcp`: with the retry mode `/mcp` states
    (`_WITHHELD_RETRY`), the wait a pending latest period is held for as `retry_after_s`,
    the period a title names, the year a window ends at (`ClosedWindow.end_year`), the
    handle of the card already `stored` when its title is refused after its write, and
    the chart argument it concerns."""
    code = HarnessCode(withheld.refusal["code"])
    fix: dict[str, Any] = dict(withheld.refusal.get("fix") or {})
    if isinstance(withheld, ClosedWindow):
        fix["end_year"] = withheld.end_year
    if code == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD and stored:
        fix.update(stored)
    if (argument := _WITHHELD_ARGUMENT.get(code)) is not None:
        fix["argument"] = argument
    envelope: dict[str, Any] = {
        "code": code.value,
        "retry_mode": _WITHHELD_RETRY[code].value,
        "fix": fix,
    }
    if code == HarnessCode.ROLLING_REPLAY_PENDING:
        envelope["retry_after_s"] = withheld.held_for_s
    child = narrowed(_WRITE, envelope, upstream_code=None)
    return OpResult(op=_WRITE, content=[], child=child)


def _drawn_periods(written: OpResult) -> DrawnPeriods | None:
    """The periods the platform drew of the card `written` stored, which its title is held
    to (`RollingCards.written`): the resolved window of its fact summary, and the title and
    the `change.basis` labels of its resolved payload. `None` for a refused write."""
    if not written.ok:
        return None
    body: Mapping[str, Any] = {}
    for block in written.content:
        if isinstance(block, TextContent):
            try:
                parsed = json.loads(block.text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and "component_id" in parsed:
                body = parsed
                break
    envelope = (written.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
    component = envelope.get("component") if isinstance(envelope, Mapping) else None
    title = (component.get("title") or {}).get("text") if isinstance(component, Mapping) else None
    summary = body.get("fact_summary")
    stated = summary.get("window") if isinstance(summary, Mapping) else None
    return DrawnPeriods(
        component_id=body.get("component_id"),
        title=title,
        window=drawn_period_window(
            component if isinstance(component, Mapping) else None,
            stated if isinstance(stated, Mapping) else None,
        ),
        basis=resolved_basis(envelope),
    )


async def run_chart(
    arguments: Mapping[str, Any],
    executor: OpExecutor,
    *,
    projection: str | None = None,
    rolling: RollingCards | None = None,
    deadline_s: float = DEFAULT_DEADLINE_S,
) -> OpResult:
    """Create the chart `arguments` describe, or revise `component_id` with them.

    `projection`, when set, is the `include_projection` every `write_component` sends.
    `rolling`, when set, holds every write, a create's and a revise's, to the rules for a card
    whose period follows the latest data. A call with no deadline runs under `deadline_s`.
    """
    run = _Run(
        executor=executor if rolling is None else _ReadOnce(executor),
        projection=projection,
        rolling=rolling,
        arguments=arguments,
    )
    # The call's deadline starts here, before the reads, so every await a card makes
    # before its write counts against it. A frame's rows, and each frame's mint record,
    # are read once in the call.
    with (
        use_call_deadline(current_call_deadline() or CallDeadline.after(deadline_s)),
        frame_reads_once(),
        lookups_for_call(),
    ):
        try:
            _check_ids(arguments)
            _check_title(arguments)
            if arguments.get("component_id"):
                result = await _revise(arguments, run)
            else:
                result = await _create(arguments, _checked_pair(arguments.get("frame_ref")), run)
        except ChartRefusalError as refusal:
            result = run.refused(refusal)
        except _ChildRefusedError as refused:
            result = run.child_refused(refused.result, argument=refused.argument)
        except _RecordRefusedError as refused:
            result = dataclasses.replace(refused.result, expansion=tuple(run.expansion))
    return result


def _check_ids(arguments: Mapping[str, Any]) -> None:
    """Refuse, before any child call, an id the children would refuse: a frame that is
    no `{spec_id, content_version}` pair a result returned (`catalogue.frame_pair`), as
    `frame_ref` or as `show`, or a `component_id` or `write_token` presentation-mcp's
    patterns do not admit. A new chart needs `frame_ref`, and a revise its
    `write_token`.

    Raises:
        ChartRefusalError: The first such argument.
    """
    component_id = arguments.get("component_id")
    if arguments.get("frame_ref") is not None or not component_id:
        _checked_pair(arguments.get("frame_ref"))
    if isinstance(arguments.get("show"), Mapping):
        _checked_pair(arguments["show"], argument="show")
    if not component_id:
        return
    if not COMPONENT_ID_PATTERN.fullmatch(component_id):
        raise ChartRefusalError(
            "component_invalid",
            "component_id is the cmp_ id a chart's reply returned.",
            {"argument": "component_id"},
        )
    write_token = arguments.get("write_token")
    if not write_token:
        raise ChartRefusalError(
            "write_token_missing",
            f"Revising {component_id} needs the write_token its create returned. Without "
            "it, create a new chart with frame_ref and recipe.",
            {"argument": "write_token"},
        )
    if not WRITE_TOKEN_PATTERN.fullmatch(write_token):
        raise ChartRefusalError(
            "write_token_invalid",
            "write_token is the cmw_ token the chart's create returned.",
            {"argument": "write_token"},
        )


def _check_title(arguments: Mapping[str, Any]) -> None:
    """Refuse, before any child call, an empty `title`, which no card stores.

    Raises:
        ChartRefusalError: `title_empty`.
    """
    if arguments.get("title") == "":
        raise ChartRefusalError(
            "title_empty",
            "title names what the chart shows in 1 to 120 characters. Send words, or "
            "leave title out.",
            {"argument": "title"},
        )


def card_warnings(meta: Mapping[str, Any] | None) -> tuple[OpWarning, ...]:
    """The caveats of the card a `write_component` or `describe_component` reply's
    `_meta` carries the resolved revision of (`RESOLVED_PAYLOAD_META_KEY`), each its
    kind as the code and its sentence, capped, as the detail: the caveats the reply's
    projection lists in its footer. None for a reply that carries no revision, or one
    in a shape presentation-mcp's projection cannot read, which presentation-mcp
    logs as it answers."""
    envelope = (meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
    if not isinstance(envelope, Mapping):
        return ()
    try:
        caveats = card_facts(envelope).caveats
    except (KeyError, TypeError, ValueError, AttributeError):
        return ()
    return tuple(
        OpWarning(code=caveat.kind, detail=truncate_value(caveat.detail)) for caveat in caveats
    )


def in_public_words(block: ContentBlock) -> ContentBlock:
    """`block` with presentation-mcp's notice in place of a data table, which names
    `describe_component`, put in `/mcp`'s words."""
    if not isinstance(block, TextContent):
        return block
    text = block.text
    for notice, public in _PUBLIC_NOTICES.items():
        text = text.replace(notice, public)
    return block if text == block.text else block.model_copy(update={"text": text})


async def _create(arguments: Mapping[str, Any], frame: Mapping[str, str], run: _Run) -> OpResult:
    """Bind, pick the values to draw, compile and write. A frame whose record read
    refuses refuses before any child call (`_frame_refused`)."""
    if (refused := await _frame_refused(frame, run)) is not None:
        return refused
    view = await _held_view(frame, run)
    recipe = arguments.get("recipe") or DEFAULT_RECIPE
    drawn = await _drawn(
        view,
        recipe=recipe,
        compare=arguments.get("compare"),
        window=window_of(arguments.get("window")),
        show=arguments.get("show"),
        title=arguments.get("title"),
        run=run,
    )
    return await _write_new(drawn, recipe=recipe, run=run)


async def _held_view(frame: Mapping[str, str], run: _Run) -> FrameView:
    """The view of `frame`, refused `frame_empty` when it holds no rows.

    Raises:
        ChartRefusalError: `frame_empty`.
    """
    view = await _in_time(frame_view(frame, run.executor, argument="frame_ref"))
    if view.series_count == 0:
        raise ChartRefusalError(
            "frame_empty",
            "This frame holds no rows, so there is nothing to draw. An operation that "
            "matched nothing returns an empty frame. Chart a frame that holds rows.",
            {"frame_ref": dict(frame), "series_count": 0},
        )
    return view


async def _write_new(drawn: _Drawn, *, recipe: str, run: _Run) -> OpResult:
    """Write `drawn` as a new component and answer with its handles and note. A
    headline whose change the platform refuses (`harness.chart_intent.change_refused`)
    is written once more without it (`_Drawn.unchanged_intent`), as Studio's
    `make_charts` writes it."""
    try:
        written = await run.write({"intent": drawn.intent})
        refusal = written.child
    except _ChildRefusedError as refused:
        written, refusal = None, refused.result.child
        if not _refuses_change(drawn, refusal):
            raise
    if written is None or (not written.ok and _refuses_change(drawn, refusal)):
        assert refusal is not None and drawn.unchanged_intent is not None
        logger.warning(
            "chart: the platform refused the change of a headline (%s at %s); writing it with none",
            refusal.code,
            refusal.diagnostics.get("pointer"),
        )
        written = await run.write({"intent": drawn.unchanged_intent})
    bound = f"compare={drawn.compare}" if drawn.compare else "one series"
    lead = f"chart: {recipe} as {MEMBER[recipe]}, {bound}; {_handles(written)}."
    return run.answer(f"{lead} {drawn.note}".strip(), written, component=_component_of(written))


async def _drawn(
    view: FrameView,
    *,
    recipe: str,
    compare: str | None,
    window: Mapping[str, Any] | None,
    show: Any,
    title: str | None,
    run: _Run,
) -> _Drawn:
    """The intent a create of `recipe` draws of the frame `view` describes (`_Drawn`).

    `window` and `show` are the call's. The select bound from the compare and `show`,
    the cut to the largest values, the window, the order and a headline's change are
    decided as Studio decides them (`harness.chart_intent.decide`), from the frame's
    rows (`_decided`)."""
    bound = bind(view, recipe=recipe, compare=compare)
    listed = None if bound is None else await _shown(view, bound, show=show, run=run)
    request = ChartRequest(
        type=MEMBER[recipe],
        select=_one_series(view) if bound is None else {},
        compare=bound,
        show=None if listed is None else tuple(listed),
        window=None if window is None else dict(window),
        order=Order("descending") if recipe == "ranked_bar" and bound is not None else None,
    )
    return await _drawn_of(
        request, view, recipe=recipe, title=title, run=run, change=new_headline_change(None)
    )


async def _drawn_of(
    request: ChartRequest,
    view: FrameView,
    *,
    recipe: str,
    title: str | None,
    run: _Run,
    change: Mapping[str, Any] | None,
    kept: bool | None = None,
    window_named: bool = True,
) -> _Drawn:
    """The intent `request` draws of the frame `view` describes, decided from the
    frame's rows (`_decided`), a headline asking for `change`: on a create or a revise
    to the headline recipe the default (`harness.chart_intent.new_headline_change`), and
    on any other revise, to another frame included, the stored one
    (`harness.chart_intent.revised_change`), as Studio's Edit Card asks, so a headline
    stored with no change gains none; on another frame drawn under any window but the
    stored one, or on a frame whose coverage may not hold its basis or window
    (`harness.chart_intent.frame_moves_periods`), its basis is worked out again.
    `kept` marks an in-place revise, True when its list is the stored one, which its
    refusal of a list over the cap words as a revise (`_decide_refused`); None for a
    create. `window_named` says the call named a window, which a revise's request
    carries from the stored chart otherwise (`_note`)."""
    _check_window(request.window)
    if recipe == "headline":
        request = dataclasses.replace(request, change=None if change is None else dict(change))
    facts = ChartFacts(
        rolls=True if view.rolling else (False if run.rolling is None else None),
        # Else asked for only when a rule needs it (`_McpReader.reads_kinds`).
        reads_kinds=kinds_known(view.frame, view.raw),
    )
    decided = await _placed_or_fault(_decided(request, view, facts, run), view=view)
    if isinstance(decided, ChartRefusal):
        raise _decide_refused(decided, recipe=recipe, view=view, kept=kept)
    assert decided is not None  # decide gives every request a card or a refusal
    # A chart whose select leaves its series unbound is cut by the dimension its
    # written select lists.
    named = request.compare or stored_compare(
        {"type": request.type, "select": decided.select}, view.raw
    )
    unchanged = dataclasses.replace(decided, change=None, window=decided.unchanged_window)
    return _Drawn(
        intent=_intent_of(request, view, decided, title=title),
        unchanged_intent=(
            None if decided.change is None else _intent_of(request, view, unchanged, title=title)
        ),
        compare=request.compare,
        note=_note(
            request,
            decided,
            compare=named,
            span=frame_span(view.raw),
            window_named=window_named,
        ),
        asked_change=decided.asked_change,
        change_dropped=decided.change_dropped,
        span=frame_span(view.raw),
    )


@dataclass(frozen=True, kw_only=True)
class _Drawn:
    """What a chart draws: the `write_component` `intent`, the `compare` it binds, the
    `note` on how its values were chosen, and the change it asked for, in the
    derivation the series' unit states it in (`asked_change`,
    `harness.chart_intent.ChartIntent.asked_change`), with why `decide` dropped it
    (`change_dropped`). A headline written with a change carries the intent of the
    same card without it (`unchanged_intent`), which a write the platform refuses
    that change on sends."""

    intent: dict[str, Any]
    unchanged_intent: dict[str, Any] | None = None
    compare: str | None
    note: str
    asked_change: dict[str, Any] | None = None
    change_dropped: ChangeDropped | None = None
    span: str | None = None


def _refuses_change(drawn: _Drawn, refusal: ChildRefusal | None) -> bool:
    """Whether `refusal`, of the write of `drawn`, refuses the change `drawn` asked
    for, so it is written once more without it (`harness.chart_intent.change_refused`)."""
    return (
        refusal is not None
        and refusal.tool == _WRITE
        and drawn.unchanged_intent is not None
        and change_refused(
            code=refusal.code,
            pointer_root=pointer_root(refusal.diagnostics.get("pointer")),
            window=drawn.intent.get("window"),
        )
    )


def _intent_of(
    request: ChartRequest, view: FrameView, decided: ChartIntent, *, title: str | None
) -> dict[str, Any]:
    """The `write_component` intent of the card `decide` gave."""
    intent: dict[str, Any] = {
        "type": request.type,
        "frame_ref": dict(view.frame),
        "select": decided.select,
    }
    for key in ("window", "order", "change"):
        if (value := getattr(decided, key)) is not None:
            intent[key] = value
    if title:
        intent["title"] = title
    return intent


# The faults placing a chart meets that a later attempt may not: memory running short
# for a frame's rows, and a connection or a read that failed or ran out.
_TRANSIENT = (pa.ArrowMemoryError, MemoryError, ConnectionError, TimeoutError)


async def _placed_or_fault(
    deciding: Awaitable[ChartIntent | ChartRefusal | None], *, view: FrameView
) -> ChartIntent | ChartRefusal | None:
    """What `deciding` gives, or for a fault raised placing the chart, logged with its
    trace, the refusal `placement_fault`, which the table words `chart_not_drawn`, not
    to repeat, as Studio's `make_charts` refuses that chart alone. A fault a later
    attempt may not meet (`_TRANSIENT`), memory running short included, is
    `placement_transient`, worded `service_unavailable`, to repeat after a wait."""
    try:
        return await deciding
    except (ChartRefusalError, _ChildRefusedError):
        # A read's own refusal, such as a recipe not yet worked out or a read past
        # the reserve, reaches the caller as it is.
        raise
    except _TRANSIENT as fault:
        logger.warning("chart: placing a chart on %s met %r", view.frame, fault)
        refusal = harness_refusal(code=HarnessCode.CHART_NOT_DRAWN, message=PLACEMENT_FAULT)
        return ChartRefusal(refusal=refusal, rule="placement_transient")
    except Exception:
        logger.exception("chart: placing a chart on %s failed", view.frame)
        refusal = harness_refusal(code=HarnessCode.CHART_NOT_DRAWN, message=PLACEMENT_FAULT)
        return ChartRefusal(refusal=refusal, rule="placement_fault")


def _note(
    request: ChartRequest,
    decided: ChartIntent,
    *,
    compare: str | None,
    span: str | None,
    window_named: bool,
) -> str:
    """How a chart's values were chosen, when that is not every value it was asked for:
    a cut names how many of how many it drew and the period it ranked them at, a bar
    the period it is drawn at, and a headline whose change was dropped for a value that is
    not positive says so; any other dropped change is DFO's own default left out, as
    the caller asked for none. A window left out on a frame of the one `span`
    (`ChartIntent.window_dropped`) is said after it, only when the call named that window
    (`window_named`; a revise's stored one is no call's), and the bar's period is stated
    whenever the card is written with none."""
    dropped = decided.window_dropped is not None and window_named
    lead = ""
    if decided.cut is not None:
        cut = decided.cut
        lead = (
            f"Drew the {len(cut.members)} largest of the {cut.holding} {compare} with a "
            f"value in {cut.period}."
        )
    elif decided.change_dropped == "not_positive":
        lead = (
            "Drew the value with no change: the frame holds no positive value at the "
            "period it would be compared against."
        )
    elif (
        decided.members == "every"
        and request.type == "bar_chart"
        and compare
        and decided.period
        and (request.window is None or decided.window is None)
    ):
        lead = f"Drew every {compare} at {decided.period}."
    if not dropped:
        return lead
    left_out = f"This frame holds the one period {span}, so the window was left out."
    return f"{lead} {left_out}".strip()


async def _shown(view: FrameView, compare: str, *, show: Any, run: _Run) -> list[str] | None:
    """The values of `compare` the call's `show` names: a list, checked against the
    frame's values, or a ranked frame's values of it; `None` for no `show`. Each must be
    one a select can name (`_named_by_select`).

    Raises:
        ChartRefusalError: `show` names a value no select can name, or one the frame's
            full listing does not hold; a frame with no `compare` column; or neither a
            list nor a frame.
    """
    dim = view.dimensions[compare]
    if isinstance(show, list):
        if not show:
            raise ChartRefusalError(
                "show_empty",
                f"show names no value of {compare}. Name at least one, or leave show out.",
                {"argument": "show"},
            )
        values = _named_by_select([str(v) for v in show], compare)
        missing = [value for value in values if value not in dim.values]
        if missing and not dim.truncated:
            named = ", ".join(truncate_value(value) for value in missing[:3])
            raise ChartRefusalError(
                "show_not_in_frame",
                f"The frame holds no {compare} {named}. show names values of {compare} the "
                "frame holds; fix lists the first of them.",
                {"argument": "show", "values": dim.values[:_LISTED_VALUES]},
            )
        return values
    if isinstance(show, dict):
        ranked = await _in_time(
            frame_view(_checked_pair(show, argument="show"), run.executor, argument="show")
        )
        if compare not in ranked.dimensions:
            raise ChartRefusalError(
                "show_frame_lacks_compare",
                f"The show frame has no {compare} column.",
                {"columns": list(ranked.dimensions)},
            )
        if not (members := list(ranked.dimensions[compare].values)):
            raise ChartRefusalError(
                "show_empty",
                f"The show frame holds no value of {compare}. Pass a frame that lists some, "
                "or leave show out.",
                {"argument": "show"},
            )
        return _named_by_select(members, compare)
    if show is not None:
        raise ChartRefusalError(
            "show_invalid",
            "show lists the values of compare to draw, such as the members a ranked result lists.",
            {"argument": "show"},
        )
    return None


def _named_by_select(values: list[str], compare: str) -> list[str]:
    """`values`, each of 1 to `_SELECT_VALUE_CHARS` characters, as a select names a value.

    Raises:
        ChartRefusalError: `show_not_in_frame` for a value outside that length, which no
            chart can draw whether or not the frame holds it.
    """
    unnamable = [value for value in values if not 0 < len(value) <= _SELECT_VALUE_CHARS]
    if unnamable:
        raise ChartRefusalError(
            "show_not_in_frame",
            f"A chart names a value of {compare} in 1 to {_SELECT_VALUE_CHARS} characters, "
            f"and show names {len(unnamable)} outside that length, the first "
            f"{len(unnamable[0])} characters long. Leave those values out of show.",
            {"argument": "show"},
        )
    return values


def _shown_over_cap(
    *, recipe: str, compare: str, count: int, cap: int, cuts: bool, kept: bool | None = None
) -> ChartRefusalError:
    """The refusal of a list naming `count` values of `compare`, more than `recipe`
    draws, offering a cut to the largest only where `decide` found the chart would then
    be cut (`cuts`, `harness.chart_intent.ChartRefusal.cuts_without_show`). On a create
    the list is the call's `show`, and leaving it out cuts. On an in-place revise
    (`kept` not None) leaving `show` out keeps the stored list, so the cut is asked
    for by `compare` alone; a list the call did not send (`kept`) is the stored
    chart's."""
    if kept is None:
        leave = ", or leave show out to draw the largest" if cuts else ""
        message = f"A {recipe} draws at most {cap} values of {compare}, and show names {count}. "
        message += f"Name fewer{leave}."
    else:
        alone = ", or send compare alone to draw the largest" if cuts else ""
        if kept:
            message = (
                f"The stored chart lists {count} values of {compare}, more than the {cap} a "
                f"{recipe} draws. Send show with at most {cap} of them{alone}."
            )
        else:
            message = (
                f"A {recipe} draws at most {cap} values of {compare}, and show names "
                f"{count}. Name fewer{alone}."
            )
    return ChartRefusalError("show_over_cap", message, {"argument": "show", "cap": cap})


def _decide_refused(
    decided: ChartRefusal, *, recipe: str, view: FrameView, kept: bool | None = None
) -> ChartRefusalError:
    """`decide`'s refusal in the chart's words, by the rule that refused it
    (`_REFUSAL_WORDS`); a rule the table holds no words for refuses with decide's own
    code, message, fix and retry mode. A list over the cap on an in-place revise
    (`kept` not None) is worded as a revise (`_shown_over_cap`)."""
    if decided.rule == "listed_over_cap" and kept is not None and recipe != "headline":
        return _listed_words(decided, recipe, view, kept=kept)
    words = _REFUSAL_WORDS.get(decided.rule)
    if words is not None:
        return words(decided, recipe, view)
    refusal = decided.refusal
    return ChartRefusalError(
        str(refusal.get("code")),
        str(refusal.get("message")),
        dict(refusal.get("fix") or {}),
        retry_mode=RetryMode(refusal.get("retry_mode", RetryMode.CORRECT_AND_RETRY)),
    )


# The recipe drawing each type a frame of one span draws, in `decide`'s order.
_SPAN_RECIPES = {
    "bar_chart": "ranked_bar with a compare",
    "table": "table",
    "stat_card": "headline",
}


def _one_span_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    """A chart a frame of one span cannot draw, in the chart's arguments: a type
    refusal names `recipe` and the recipes that draw the frame; a window refusal
    keeps decide's own words, which name `window`."""
    refusal = decided.refusal
    fix = dict(refusal.get("fix") or {})
    if fix.get("argument") != "type":
        return ChartRefusalError(str(refusal.get("code")), str(refusal.get("message")), fix)
    span = fix.get("span")
    recipes = [RECIPE_OF[one] for one in fix.get("types") or []]
    named = [_SPAN_RECIPES[one] for one in fix.get("types") or []]
    shown = joined(named, conjunction="or")
    drawn = (
        "has no run of periods to draw"
        if MEMBER[recipe] == "line_chart"
        else "of one series draws one bar"
    )
    return ChartRefusalError(
        str(refusal.get("code")),
        f"Every row of this frame covers the one period {span}, so a {recipe} chart "
        f"{drawn}. Chart it as {shown}.",
        {"argument": "recipe", "span": span, "recipes": recipes},
    )


def _listed_words(
    decided: ChartRefusal, recipe: str, view: FrameView, *, kept: bool | None = None
) -> ChartRefusalError:
    if recipe == "headline":
        # A headline's list over its one series is a headline naming no one value.
        return _unshown_words(decided, recipe, view)
    fix = decided.refusal.get("fix") or {}
    return _shown_over_cap(
        recipe=recipe,
        compare=str(fix.get("dimension")),
        count=int(fix.get("listed") or 0),
        cap=int(fix.get("cap") or 0),
        cuts=decided.cuts_without_show,
        kept=kept,
    )


def _unshown_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    compare = str((decided.refusal.get("fix") or {}).get("dimension"))
    return ChartRefusalError(
        "headline_needs_one_series",
        f"A headline draws one series; show one value of {compare}.",
        {"compare": compare},
    )


def _unbindable_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    fix = decided.refusal.get("fix") or {}
    compare, cap = str(fix.get("dimension")), int(fix.get("cap") or 0)
    count = view.dimensions[compare].total_count if compare in view.dimensions else 0
    return ChartRefusalError(
        "show_over_cap",
        f"{compare} holds {count} values, more than a {recipe} draws, and no other column "
        f"of this frame holds one value to draw them beside. Pass show with at most {cap} "
        f"values of {compare}.",
        {"argument": "show", "cap": cap},
    )


def _moving_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    cap = int((decided.refusal.get("fix") or {}).get("cap") or 0)
    return ChartRefusalError(
        "show_over_cap",
        f"This chart's period moves with the latest data, so a list of its largest values "
        f"chosen today would not follow it. Pass show with at most {cap} values.",
        {"argument": "show", "cap": cap},
    )


def _uncovered_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    plural = view.plural_dims()
    return ChartRefusalError(
        "chart_dimension_unbound",
        "No one dimension of this frame names each of its series, so a chart of it draws "
        "none by itself. Name one as compare: "
        + ", ".join(f"{d.name} holds {d.total_count} values" for d in plural)
        + ".",
        _unbound_fix(plural),
    )


def _unread_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    return ChartRefusalError(
        "service_unavailable",
        "The frame's rows could not be read just now to find the series to draw. Repeat "
        "the call after retry_after_s, or name compare.",
        {},
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        retry_after_s=_READS_RETRY_S,
    )


def _transient_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    return ChartRefusalError(
        "service_unavailable",
        "The chart could not read its frame just now. Repeat the call after retry_after_s.",
        {},
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        retry_after_s=_READS_RETRY_S,
    )


def _exhausted_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    return ChartRefusalError(
        HarnessCode.CHART_NOT_DRAWN,
        "DFO could not place this chart on its frame. This is a fault inside DFO, not in "
        "the call's arguments: the same call meets the same fault.",
        retry_mode=RetryMode.DO_NOT_RETRY,
    )


# `decide`'s refusals in the chart's words, by the rule that refused
# (`harness.chart_intent.RefusalRule`), from the facts the refusal carries: a list over
# the cap as `show_over_cap`, offering to leave `show` out only where `decide` found a cut
# would follow (`ChartRefusal.cuts_without_show`); a moving chart over the cap, and a
# compare past it with nothing to bind beside it, as `show_over_cap`, naming `show`; a
# headline naming no one value as `headline_needs_one_series`; an empty select no select
# names every series of as `chart_dimension_unbound`, with `fix.dimensions` mapping each
# plural dimension to its first values as `bind` gives it; an empty select whose rows
# could not be read as `service_unavailable`, to repeat after `_READS_RETRY_S`; a decision
# past its reads as `chart_not_drawn`, not to repeat; a type a frame of one span cannot
# draw as `frame_holds_one_span`, naming `recipe` and the recipes that draw it. A shape
# the platform refuses (`select_shape`) keeps decide's own words, as does a window a
# frame of one span holds nothing of, which names `window`.
_REFUSAL_WORDS: dict[str, Callable[[ChartRefusal, str, FrameView], ChartRefusalError]] = {
    "headline_unshown": _unshown_words,
    "compare_unbindable": _unbindable_words,
    "reads_exhausted": _exhausted_words,
    "placement_fault": _exhausted_words,
    "placement_transient": _transient_words,
    "listed_over_cap": _listed_words,
    "moving_over_cap": _moving_words,
    "no_covering_select": _uncovered_words,
    "rows_unread": _unread_words,
    "one_span": _one_span_words,
}


async def _decided(
    request: ChartRequest,
    view: FrameView,
    facts: ChartFacts,
    run: _Run,
) -> ChartIntent | ChartRefusal | None:
    """`decide` of `request` on the frame `view` describes, its reads run by the
    driver Studio's `make_charts` shares (`harness.chart_intent.decide_with_reads`)
    through `_McpReader`."""
    decided, _ = await decide_with_reads(
        request,
        dict(view.raw),
        facts,
        Placement(),
        reader=_McpReader(view=view, run=run),
        frame_ref=view.frame,
        limits=model_facing_limits.limits(),
    )
    return decided


@dataclass(frozen=True, kw_only=True)
class _McpReader:
    """The chart's reads of its frame for `decide_with_reads`: its stored rows
    (`harness.frame_rows.placement_facts`), run no later than the call's deadline less
    `_WRITE_RESERVE_S`, so the write keeps its time, a read that runs out, fails or is
    cut short giving None; its members' kinds (`kinds`); and whether they can be read
    (`reads_kinds`) and whether it rolls (`rolls`), which `decide` asks for when a rule
    needs it."""

    view: FrameView
    run: _Run

    @property
    def frame(self) -> Mapping[str, str]:
        return self.view.frame

    async def reads_kinds(self) -> bool:
        """Whether a cut of the frame's typed roles can read its members' kinds
        (`harness.frame_rows.reads_kinds`), read no later than the call's deadline less
        `_WRITE_RESERVE_S` (`_in_time`).

        Raises:
            ChartRefusalError: `service_unavailable`, to repeat, for a read still
                running then.
        """
        return await _in_time(reads_kinds(self.view.frame, self.view.raw))

    async def rolls(self) -> bool:
        """Whether the frame rolls: its view says so, or `RollingCards.frame` finds
        that its recipe does, read no later than the call's deadline less
        `_WRITE_RESERVE_S` (`_in_time`). A recipe read still running then leaves
        whether the frame rolls unknown, as a retryable read does, and refuses
        `rolling_replay_pending` (`harness.rolling_cards.recipe_pending`).

        Raises:
            _ChildRefusedError: Whether the frame rolls is not known yet.
        """
        rolling = self.run.rolling
        if self.view.rolling or rolling is None:
            return self.view.rolling
        frame = dict(self.view.frame)
        try:
            late = functools.partial(recipe_pending, frame)
            return (await _in_time(rolling.frame(frame), late=late)) is not None
        except CardWithheld as withheld:
            refused = _withheld(withheld)
            assert refused.child is not None
            raise _ChildRefusedError(refused, argument=refused.child.argument) from withheld

    @property
    def refusals(self) -> tuple[type[Exception], ...]:
        return (ChartRefusalError, _ChildRefusedError)

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None:
        return await _within_reserve(placement_facts(self.frame, query))

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None:
        """The members' kinds of a dataset frame whose rows carry none, its own
        retrieval minted again with them through `get_data`
        (`harness.frame_rows.member_kinds`), read no later than the call's deadline less
        `_WRITE_RESERVE_S` (`_in_time`). A `get_data` call already sent when the time
        runs out goes on to its end, since the read is shielded; a read still waiting
        on the frame's mint record then sends none, since the call's record reads end
        with it (`common.materialisation.records.record_verdict.lookups_for_call`).

        Raises:
            ChartRefusalError: `service_unavailable`, to repeat, when the read runs out
                of time or fails for now (`harness.frame_rows.KindsUnread`), after the
                wait a `get_data` refusal states, else `_READS_RETRY_S`.
        """
        read = functools.partial(_served_pairs, self.run)
        try:
            return await _in_time(member_kinds(self.frame, read))
        except KindsUnread as unread:
            logger.warning("chart: the kinds of %s were not read: %s", self.frame, unread)
            raise _reads_out_of_time(unread.retry_after_s or _READS_RETRY_S) from None


# How long a caller waits before repeating a call whose reads ran out of time.
_READS_RETRY_S = 5.0


# The reads `_in_time` started, held until they end, whether the chart waited on
# them to the end, ran out of time, or was cancelled.
_READS_LEFT_RUNNING: set[asyncio.Task[Any]] = set()


def _read_ended(task: asyncio.Task[Any]) -> None:
    _READS_LEFT_RUNNING.discard(task)
    if not task.cancelled():
        task.exception()


async def _in_time[T](read: Awaitable[T], *, late: Callable[[], Exception] | None = None) -> T:
    """`read`'s answer, waited on no later than the call's deadline less
    `_WRITE_RESERVE_S`, so every read before the write leaves the write its time.

    The read is shielded, as `harness.rolling_cards` shields the work it shares: a read
    still running then goes on to its end, so a retry that joins work in flight, such as
    the recipe read `RollingCards.frame` shares, finds it going or done.

    Raises:
        ChartRefusalError: `service_unavailable`, to repeat after `_READS_RETRY_S`, for
            a read still running then, unless `late` gives the read's own refusal.
    """
    current = current_call_deadline()
    left = None if current is None else current.reserving(_WRITE_RESERVE_S).remaining()
    task = asyncio.ensure_future(read)
    _READS_LEFT_RUNNING.add(task)
    task.add_done_callback(_read_ended)
    try:
        async with asyncio.timeout(left):
            return await asyncio.shield(task)
    except TimeoutError:
        logger.warning("chart: a read before the write ran past the call's deadline")
        if late is not None:
            raise late() from None
        raise _reads_out_of_time() from None


def _reads_out_of_time(retry_after_s: float = _READS_RETRY_S) -> ChartRefusalError:
    """The refusal of a chart whose reads did not end before the write, to repeat
    after `retry_after_s`."""
    return ChartRefusalError(
        "service_unavailable",
        "The chart's reads of its frame did not end before the write. Repeat the call "
        "after retry_after_s.",
        {},
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        retry_after_s=retry_after_s,
    )


def _retry_after(read: OpResult) -> float | None:
    """The seconds after which a child call refused for now may be repeated: its
    `retry_after_s`, else `_READS_RETRY_S`. None for a call that answered or was
    refused for good."""
    if read.child is not None:
        mode, after = read.child.retry_mode, read.child.retry_after_s
    elif read.refusal is not None:
        mode, after = read.refusal.get("retry_mode"), read.refusal.get("retry_after_s")
    else:
        return None
    if mode != RetryMode.RETRY_AFTER_DELAY.value:
        return None
    return float(after) if isinstance(after, int | float) else _READS_RETRY_S


async def _within_reserve[T](read: Awaitable[T | FrameUnread | None]) -> T | None:
    """`read`'s answer, None for a frame left unread or a read still running at the
    call's deadline less `_WRITE_RESERVE_S`."""
    current = current_call_deadline()
    left = None if current is None else current.reserving(_WRITE_RESERVE_S).remaining()
    try:
        async with asyncio.timeout(left):
            done = await read
    except TimeoutError:
        logger.warning("chart: the frame read ran past the call's deadline less its write")
        return None
    return None if isinstance(done, FrameUnread) else done


async def _served_pairs(run: _Run, arguments: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The store pair of the frame a kinds read's `get_data` call `arguments` served
    (`harness.frame_rows.KindRead`), None when the call was refused for good.

    Raises:
        KindsUnread: `get_data` refused for now, such as a mint still running or no
            mint slot free, with the wait it states (`_retry_after`).
    """
    read = await run.executor.call("get_data", arguments)
    if (retry_after_s := _retry_after(read)) is not None:
        raise KindsUnread(
            f"get_data refused the kinds read {arguments} for now", retry_after_s=retry_after_s
        )
    served = frame_pair((read.structured_content or {}).get("frame_ref")) if read.ok else None
    if served is None:
        logger.warning("chart: the kind read of %s was refused", arguments)
        return None
    return [served]


async def _frame_refused(frame: Mapping[str, str], run: _Run) -> OpResult | None:
    """The chart's refusal of the `spec_` frame `frame` whose mint record read refuses
    (`common.materialisation.records.record_verdict.frame_verdict`, read once per frame), as the macros refuse
    it (`harness.public_mcp.ops.record_refusal`); `None` for any other frame or verdict.
    The verdict is read once per call, no later than the call's deadline less
    `_WRITE_RESERVE_S` (`_in_time`)."""
    if not frame["spec_id"].startswith("spec_"):
        return None
    pair = (frame["spec_id"], frame["content_version"])
    if pair not in run.verdicts:
        run.verdicts[pair] = await _in_time(frame_verdict(*pair, logger=logger))
    read = run.verdicts[pair]
    if read.verdict not in REFUSING_VERDICTS:
        return None
    return dataclasses.replace(record_refusal(CHART, frame, read), expansion=tuple(run.expansion))


async def _revise(arguments: Mapping[str, Any], run: _Run) -> OpResult:
    """Read the stored component and patch it, or create a new one when the frame or the
    type changes. The call's arguments are an `harness.chart_intent.Edit` of the stored
    intent (`_edit_of`), and `harness.chart_intent.revised_request` states what the
    chart draws. A revise naming nothing the chart draws, such as a new title alone,
    reads no frame and checks none; any other checks the frame first
    (`_frame_refused`)."""
    component_id = str(arguments["component_id"])
    write_token = arguments["write_token"]
    handle = {"component_id": component_id, "write_token": str(write_token)}
    read = await _in_time(
        run.call("describe_component", {"component_id": component_id, "include_projection": "none"})
    )
    if not read.ok:
        return run.answer("", read)
    stored = _stored_intent(read)
    stored_recipe = RECIPE_OF.get(str(stored.get("type"))) if stored else None
    stored_frame = _stored_pair(stored.get("frame_ref")) if stored else None
    if stored is None or stored_recipe is None or stored_frame is None:
        raise ChartRefusalError(
            "component_not_a_chart",
            f"{component_id} holds no chart a recipe drew; create one with frame_ref and recipe.",
            {"component_id": component_id},
        )
    frame = frame_pair(arguments.get("frame_ref")) or stored_frame
    recipe = arguments.get("recipe") or stored_recipe
    title = arguments.get("title", stored.get("title"))
    edit = _edit_of(arguments, stored, recipe=recipe, new_frame=frame != stored_frame)
    creates = edit.type is not None or edit.new_frame
    drawn = None
    if edit.draws:
        if (refused := await _frame_refused(frame, run)) is not None:
            return refused
        if creates:
            view = await _held_view(frame, run)
        else:
            view = await _in_time(frame_view(frame, run.executor, argument="frame_ref"))
        edit = await _bound_edit(edit, arguments, stored, view=view, recipe=recipe, run=run)
        request = revised_request(stored, edit, dict(view.raw))
        if request is not None:
            kept = None if creates else edit.show is None and edit.compare is None
            drawn = await _drawn_of(
                request,
                view,
                recipe=recipe,
                title=title,
                run=run,
                kept=kept,
                window_named=edit.window is not None and edit.window is not CLEARED,
                change=new_headline_change(None)
                if edit.type is not None
                else revised_change(
                    stored.get("change"),
                    stored=stored,
                    window=request.window,
                    periods_moved=frame_moves_periods(
                        stored,
                        dict(view.raw),
                        window=request.window,
                        new_frame=edit.new_frame,
                    ),
                ),
            )
    if creates and drawn is not None:
        why = "frame" if edit.new_frame else "type"
        created = await _write_new(drawn, recipe=recipe, run=run)
        if not created.ok:
            return created
        lead = (
            f"Created a new component, since {_RECREATED[why]}; {component_id} is unchanged. "
            "Use the new component_id and write_token from here on."
        )
        return dataclasses.replace(
            created, content=[TextContent(type="text", text=lead), *created.content]
        )
    if drawn is None:
        # Nothing the chart draws is named, so its select and window stay as stored.
        patch = {"title": title} if title != stored.get("title") else {}
        summary = (_stored_body(read) or {}).get("fact_summary")
        if patch and (change := stored_stated_change(stored, summary)) is not None:
            patch["change"] = change
    else:
        patch = revise_patch(
            drawn.intent,
            stored,
            order_named=edit.order is not None,
            asked_change=drawn.asked_change,
            change_dropped=drawn.change_dropped,
            span=drawn.span,
        )
    if not patch:
        # The stored chart read as a write answers: its table under the projection a write
        # asks for, and its payload, view layout and bound values, so a view draws it and
        # can read it again by its component_id and revision.
        projection = {} if run.projection is None else {"include_projection": run.projection}
        revision = _stored_revision(read)
        pinned = {} if revision is None else {"revision": revision}
        stored_chart = await run.call(
            "describe_component", {"component_id": component_id, **pinned, **projection}
        )
        _require_resolved(stored_chart, {**handle})
        lead = f"chart: no change to {component_id}; the revision matches the stored chart."
        return run.answer(lead, stored_chart, component=handle)
    note = "" if drawn is None else drawn.note
    written = await run.write({"intent": patch, **handle})
    lead = f"chart: patched {', '.join(sorted(patch))} of {component_id}."
    return run.answer(f"{lead} {note}".strip(), written, component=handle)


def _edit_of(
    arguments: Mapping[str, Any], stored: Mapping[str, Any], *, recipe: str, new_frame: bool
) -> Edit:
    """The `harness.chart_intent.Edit` a revise's `arguments` name of the `stored` intent,
    read before any frame: a type only when `recipe`'s differs from the stored one, the
    call's compare and raw `show`, and its window (`_window_edit`). `/mcp` names no
    order: a ranked bar drawn anew is ordered largest first (`_bound_edit`)."""
    show = arguments.get("show")
    type_ = MEMBER[recipe]
    return Edit(
        type=type_ if type_ != stored.get("type") else None,
        compare=arguments.get("compare"),
        show=tuple(map(str, show)) if isinstance(show, list) else show,
        window=_window_edit(arguments.get("window")),
        new_frame=new_frame,
    )


def _window_edit(window: Any) -> Named[dict[str, Any]]:
    """A revise's `window` as an `Edit` names it: absent or null, not named; one naming
    neither end (`{}`), cleared, so the chart is drawn as one created with no window;
    any other, set, its null ends dropped (`harness.chart_intent.window_of`)."""
    if window is None:
        return None
    return window_of(window) or CLEARED


async def _bound_edit(
    edit: Edit,
    arguments: Mapping[str, Any],
    stored: Mapping[str, Any],
    *,
    view: FrameView,
    recipe: str,
    run: _Run,
) -> Edit:
    """`edit` with the compare, members and order it draws bound on the frame `view`
    describes. On a create, and in place when the call names a compare or a show, the
    compare is the one the call names, else the stored one
    (`harness.chart_intent.stored_compare`), bound as a create binds it (`bind`), and
    `show` is resolved to the values it names (`_shown`). A compare that binds no
    dimension, such as the years, draws the frame's one series (`_one_series`), named
    as the edit's select. In place with neither named, the stored select stands and
    nothing is bound.

    `/mcp` names no order, so every order it writes is derived. A create names the
    order a create of its members takes, largest first on a ranked bar and none on any
    other chart. In place, an edit naming other members names the order
    `harness.chart_intent.members_order` gives, as Studio's Edit Card does; one whose
    `show` selects what is stored (`harness.chart_intent.shown_select`), or naming no
    members, leaves the stored order to `harness.chart_intent.revised_request`'s
    period rule."""
    creates = edit.type is not None or edit.new_frame
    if not (creates or edit.compare is not None or edit.show is not None):
        return edit
    named = arguments.get("compare")
    compare = bind(
        view,
        recipe=recipe,
        compare=named if named is not None else stored_compare(stored, dict(view.raw)),
    )
    if compare is None:
        if named is None and not creates:
            # A show of a chart drawing one series binds nothing, as on a create.
            return dataclasses.replace(edit, compare=None, show=None)
        return dataclasses.replace(
            edit, select=_one_series(view), compare=None, show=None, order=CLEARED
        )
    listed = await _shown(view, compare, show=arguments.get("show"), run=run)
    show = None if listed is None else tuple(listed)
    type_ = MEMBER[recipe]
    order: Named[Order] = Order("descending") if recipe == "ranked_bar" else CLEARED
    if not creates:
        order = members_order(stored, type_=type_)
        if show is not None:
            shown = shown_select(
                stored, compare=compare, show=show, view=dict(view.raw), type_=type_
            )
            if shown is not None and same_select(stored.get("select") or {}, shown):
                order = None
    return dataclasses.replace(edit, compare=compare, show=show, order=order)


def _stored_revision(read: OpResult) -> int | None:
    """The revision a `describe_component` reply's JSON block names."""
    for block in read.content:
        if not isinstance(block, TextContent):
            continue
        try:
            body = json.loads(block.text)
        except json.JSONDecodeError:
            continue
        if isinstance(body, dict) and isinstance(revision := body.get("revision"), int):
            return revision
    return None


def _stored_body(read: OpResult) -> dict[str, Any] | None:
    """The JSON body a `describe_component` reply carries, the block holding the stored
    intent."""
    for block in read.content:
        if not isinstance(block, TextContent):
            continue
        try:
            body = json.loads(block.text)
        except json.JSONDecodeError:
            continue
        if isinstance(body, dict) and isinstance(body.get("stored_intent"), dict):
            return body
    return None


def _stored_intent(read: OpResult) -> dict[str, Any] | None:
    """The stored intent a `describe_component` reply carries in its JSON block."""
    body = _stored_body(read)
    return body["stored_intent"] if body is not None else None


def _stored_pair(value: Any) -> dict[str, str] | None:
    """The `{spec_id, content_version}` pair a stored intent's `frame_ref` names, `None`
    when it names none."""
    if not isinstance(value, Mapping):
        return None
    return frame_pair({key: value.get(key) for key in ("spec_id", "content_version")})


def _checked_pair(value: Any, *, argument: str = "frame_ref") -> dict[str, str]:
    if (pair := frame_pair(value)) is None:
        raise ChartRefusalError(
            "frame_invalid",
            f"{argument} is the {{spec_id, content_version}} pair a get_data or analysis "
            "result returned.",
            {"argument": argument},
        )
    return pair


def _require_resolved(written: OpResult, arguments: Mapping[str, Any]) -> None:
    """Withhold a reply that stored a card but carries no resolved revision to draw it from,
    as Studio does (`McpExecutor._write`).

    The stored card's handle goes back in `fix`, from the reply and else from the call's own
    `component_id` and `write_token`, so the caller revises it. A reply and a call that name
    no component leave nothing to revise, and the refusal says nothing about creating again.
    The log names the component and the intent's frame, never the token.

    Raises:
        ChartRefusalError: `resolved_revision_unavailable`.
    """
    envelope = (written.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
    if not written.ok or (
        isinstance(envelope, dict) and isinstance(envelope.get("component"), dict)
    ):
        return
    handle = dict(_component_of(written) or {})
    for key in ("component_id", "write_token"):
        if key not in handle and arguments.get(key):
            handle[key] = str(arguments[key])
    intent = arguments.get("intent")
    logger.warning(
        "write_component returned no resolved revision for component_id=%r, frame_ref=%r",
        handle.get("component_id"),
        intent.get("frame_ref") if isinstance(intent, Mapping) else None,
    )
    message = "The platform returned no resolved revision, so the chart was withheld."
    if handle:
        message = (
            "The platform stored the card but returned no resolved revision, so the chart "
            "was withheld. Revise the stored component with its component_id and "
            "write_token to draw it; do not create it again."
        )
    raise ChartRefusalError(HarnessCode.RESOLVED_REVISION_UNAVAILABLE, message, handle)


def _component_of(written: OpResult) -> dict[str, str] | None:
    """The `{component_id, write_token}` a `write_component` reply names, with the keys it
    names, `None` for a refusal or a reply naming neither. Each is read from the place
    presentation-mcp writes it (`presentation_mcp.tools._write_result`): the top level
    of `structuredContent` when that carries the payload; else the payload's JSON block
    for the id and the last line of the reply's last text block, the token block, for
    the token. No other text is read, since a series label can look like either."""
    if not written.ok:
        return None
    structured = written.structured_content or {}
    component_id = structured.get("component_id")
    token = structured.get(WRITE_TOKEN_KEY)
    texts = [block.text for block in written.content if isinstance(block, TextContent)]
    if component_id is None:
        for text in texts:
            try:
                body = json.loads(text)
            except ValueError:
                continue
            if isinstance(body, dict) and "component_id" in body:
                component_id = body["component_id"]
                break
    if token is None and texts:
        key, _, value = texts[-1].rsplit("\n", 1)[-1].partition(": ")
        token = value.strip() if key == WRITE_TOKEN_KEY else None
    handle = {}
    if isinstance(component_id, str) and COMPONENT_ID_PATTERN.fullmatch(component_id):
        handle["component_id"] = component_id
    if isinstance(token, str) and WRITE_TOKEN_PATTERN.fullmatch(token):
        handle["write_token"] = token
    return handle or None


def _handles(written: OpResult) -> str:
    """The component_id and write_token a `write_component` reply names."""
    if not written.ok:
        return "the write refused"
    handle = _component_of(written) or {}
    return ", ".join(f"{key}={value}" for key, value in handle.items()) or "written"


# ----------------------------------------------------------------------------
# The op and the tool


def chart_handler(
    *,
    rolling: RollingCards | None = None,
    deadline_s: float = DEFAULT_DEADLINE_S,
) -> OpHandler:
    """The handler of a `chart` step, holding its writes to `rolling`'s rules when given,
    under a deadline of `deadline_s` when the call has none. A step's write
    asks for the full projection, since `run_steps` declares no view and its answer is
    all the model reads."""

    async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        return await run_chart(
            arguments,
            executor,
            projection="full",
            rolling=rolling,
            deadline_s=deadline_s,
        )

    return handler


class ChartTool(Tool):
    """The `chart` tool: `run_chart` on the arguments a caller sends, checked first
    against the catalogue's `chart` op schema. It lists `schema`, a `chart_schema`."""

    _executor: OpExecutor = PrivateAttr()
    _catalogue: CatalogueSource = PrivateAttr()
    _rolling: RollingCards | None = PrivateAttr(default=None)
    _deadline_s: float = PrivateAttr(default=DEFAULT_DEADLINE_S)

    @classmethod
    def build(
        cls,
        *,
        executor: OpExecutor,
        catalogue: CatalogueSource,
        rolling: RollingCards | None = None,
        deadline_s: float = DEFAULT_DEADLINE_S,
        schema: dict[str, Any] | None = None,
    ) -> ChartTool:
        """The tool listing `schema`, or without one `chart_schema` over the admitted
        release's limits (`harness.model_facing_limits.limits`), which raises
        `RuntimeError` when no release is admitted."""
        tool = cls(
            name=CHART,
            title="Chart a frame",
            description=CHART_DESCRIPTION,
            parameters=(
                schema if schema is not None else chart_schema(model_facing_limits.limits())
            ),
            annotations=ToolAnnotations(
                title="Chart a frame",
                read_only_hint=True,
                destructive_hint=False,
                open_world_hint=False,
            ),
            meta=app_meta(),
        )
        tool._executor = executor
        tool._catalogue = catalogue
        tool._rolling = rolling
        tool._deadline_s = deadline_s
        return tool

    @override
    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        catalogue: Catalogue = await self._catalogue()
        if problems := argument_problems(catalogue.op_schema(CHART), arguments):
            lines = "; ".join(f"{p['field']}: {p['say']}" for p in problems)
            result = refused_op(
                CHART,
                code="request_invalid",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=f"The arguments to chart do not match its input schema: {lines}",
                fix={"problems": problems},
            )
        else:
            result = await run_chart(
                arguments,
                self._executor,
                rolling=self._rolling,
                deadline_s=self._deadline_s,
            )
        return as_tool_result(result, tool=CHART, accepted=list(self.parameters["properties"]))
