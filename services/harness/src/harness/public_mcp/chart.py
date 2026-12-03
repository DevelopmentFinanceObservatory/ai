"""`chart`: draw a frame from a recipe, or revise a chart drawn before.

A recipe names one presentation-mcp member type, one to one (`MEMBER`): `trend` is a
`line_chart`, `ranked_bar` a `bar_chart`, `headline` a `stat_card` and `table` a
`table`. A create reads the frame's dimensions through `describe_frame`, binds the
dimension drawn as series (`bind`), picks the values of it to draw (`_members`),
compiles one `write_component` intent (`compile_intent`) and writes it.

Each recipe draws at most `CAPS[recipe]` series or bars, and a table no more series
than fit `chart_binding.MAX_TABLE_ROWS` rows over the periods the frame covers
(`chart_binding.chart_draws`). When the compare dimension holds more values than that
and the call names none to draw, the chart draws the largest at the window's end, read
through one `rank` call limited to the cap, and its answer says so. Under the cap it
draws every value and calls no `rank`. The window's end is the one named, else the
latest period, which a stated `rank` over the same column places at its own window's
end, the last complete period. A stated rank with no window over a frame of several
periods is placed at the period the facts say is complete through, else the latest, so
the rank, the bars and the note name one period. When the frame's facts state a rank
over that column for exactly that year that runs (`harness.public_mcp.stated.choose`),
the call is that rank, `aggregation` included (`largest_rank`); otherwise it ranks at
that end with no `aggregation`, so a chart sums no values the facts do not say add up.

The `/mcp` parent keeps no chart state, so any instance can serve a revise. A revise reads
the stored component through `describe_component` and works from its stored intent. It
keeps the stored compare and title unless the call names others. A revise that names a
compare, window, show, recipe or frame works out again every window and member list it
does not restate, as a create does: a window the recipe derives, and every value of the
compare, or past the cap the largest at the comparison period. A caller who wants to
keep a window or a `show` then sends it again. A revise that names none of them, such
as a new title alone, reads no frame and keeps the stored select and window.

- On the same frame and type, `write_component` gets a merge patch holding only the
  members that came out different (`select` and `_REVISED`), each whole, since the
  platform puts each top-level member a patch names in place of the stored one. A
  stored member the chart does not write, such as a `scale`, is left as it is.
- A new `frame_ref`, or a recipe whose type differs from the stored one, cannot be
  patched: `write_component` takes neither in a revise. The chart creates a new
  component from the stored recipe, compare and title with the changes applied, and
  the answer names the new component_id and write_token and says the old one is
  unchanged.

An answer's first line names what was drawn and, after a write, the component_id and
the write_token, so a `run_steps` step line carries both. The `write_component` reply
follows it. `OpResult.expansion` names the analysis verbs and writes a chart sent,
in order: `("write_component",)`, or `("rank", "write_component")` after an over-cap
rank. The `describe_frame` and `describe_component` reads that bind it are left out, and
a `run_steps` step lists the analysis verbs alone (`harness.public_mcp.steps.account`).

`chart_handler` runs it as a `run_steps` op, and `ChartTool` as the `chart` tool;
both run their child calls through an `harness.public_mcp.ops.OpExecutor`. The tool
declares the MCP App view `write_component` declares (`APP_META`), and its answer
carries the write's `structuredContent` and `_meta`, so a host that draws views draws
the chart. `run_steps` declares no view, so a chart step's write asks for the
projection in full (`include_projection` `full`) and its answer carries the Markdown
table a host drawing views would otherwise leave out.

Before any child call, the chart refuses with its own code what presentation-mcp would
refuse in its own words (`_check_ids`): a `frame_ref` `catalogue.frame_pair` does not
admit, and a `component_id` or `write_token` outside presentation-mcp's patterns. A
`show` list that names a value missing from the frame's full list of that dimension
refuses `show_not_in_frame`, and
one longer than the recipe draws refuses `show_over_cap`, each before the write.

A refusal of a child call is the chart's own (`harness.public_mcp.ops.public_refusal`):
it names `chart`, the tool or the `run_steps` op, and its arguments, with `fix.argument`
the chart argument whose value the child refused, where one did. presentation-mcp's
notice in place of a data table, which names its own read, is put in `/mcp`'s words,
where `describe` on the component returns the table (`_PUBLIC_NOTICES`).
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

from common.echoed_text import truncate_value
from common.materialisation import RecordVerdict, frame_verdict
from common.mcp_telemetry import WRITE_TOKEN_KEY
from common.move_facts import MoveFacts
from common.refusal import RetryMode
from fastmcp.tools.base import Tool, ToolResult
from mcp.types import ContentBlock, TextContent, ToolAnnotations
from presentation_mcp.client import COMPONENT_ID_PATTERN, WRITE_TOKEN_PATTERN
from presentation_mcp.platform_contract import RESOLVED_PAYLOAD_META_KEY
from presentation_mcp.projection import ROWLESS_NOTICE, UNKNOWN_HOST_ROWLESS_NOTICE, card_facts
from presentation_mcp.server import APP_META
from pydantic import PrivateAttr

from harness.chart_binding import chart_draws
from harness.public_mcp.catalogue import (
    CHART,
    CHART_DESCRIPTION,
    RECIPE_CAPS,
    Catalogue,
    ChartArgs,
    frame_pair,
    plain_schema,
)
from harness.public_mcp.ops import (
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
from harness.public_mcp.stated import PickedCall, PickRefusal, choose, columns_of, menu, resolve
from harness.public_mcp.steps import CatalogueSource, FactsOf, schema_problems

logger = logging.getLogger(__name__)

# Each recipe's presentation-mcp member type, one to one.
MEMBER = {
    "trend": "line_chart",
    "ranked_bar": "bar_chart",
    "headline": "stat_card",
    "table": "table",
}
RECIPE_OF = {member: recipe for recipe, member in MEMBER.items()}
# The most series or bars each recipe draws.
CAPS = RECIPE_CAPS
DEFAULT_RECIPE = "trend"
LATEST = {"anchor": "latest", "offset": 0}
# The members of a stored intent a revise works out again, beside `select`. Any other
# member, such as a `scale` another writer set, is left as stored.
_REVISED = ("title", "window", "order", "change")
# The arguments a chart's window and members depend on: a revise naming any of them
# works them out again, and one naming none keeps the stored ones.
_DRAWN_FROM = frozenset({"compare", "window", "show", "recipe", "frame_ref"})
# The input schema of the `chart` tool and of a `chart` step.
CHART_SCHEMA = plain_schema(ChartArgs)

# Words for the period axis, which no column names.
_TIME_WORDS = frozenset({"time_period", "time", "period", "periods", "year", "years", "date"})
# Columns the frame derives from a role, and columns that name no series.
_DERIVED_SUFFIXES = ("_type", "_party_class", "_party_kind", "_party_whole", "_party_total")
_NON_SERIES = frozenset({"provenance", "measurementMethod"})
# The most values of a dimension a refusal lists.
_LISTED_VALUES = 10
_WRITE = "write_component"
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

    def __init__(self, code: str, message: str, fix: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix or {}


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
        )

    def plural_dims(self) -> list[Dimension]:
        """The dimensions that name a series and hold more than one value."""
        return [
            d
            for name, d in self.dimensions.items()
            if d.total_count > 1
            and not name.endswith(_DERIVED_SUFFIXES)
            and name not in _NON_SERIES
        ]

    def determining(self) -> list[str]:
        """The plural dimensions holding one value per series, so each value names one
        series and binds every other dimension."""
        if not self.series_count:
            return []
        return [d.name for d in self.plural_dims() if d.total_count == self.series_count]

    @property
    def multi_period(self) -> bool:
        return self.coverage is not None and self.coverage[0] != self.coverage[1]

    @property
    def single_span(self) -> bool:
        """Every row covers one span period, such as 2015/2022."""
        return self.coverage is not None and not self.multi_period and "/" in self.coverage[0]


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
    columns = [d for d in view.dimensions if not d.endswith(_DERIVED_SUFFIXES)]
    raise ChartRefusalError(
        "role_unresolved",
        f"{word!r} names no column of this frame. Its columns: {', '.join(columns)}.",
        {"columns": columns},
    )


# ----------------------------------------------------------------------------
# Binding and compiling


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
            {"dimensions": {d.name: d.values[:10] for d in unbound}},
        )
    return compare


def select_of(
    view: FrameView, *, recipe: str, compare: str | None, show: Sequence[str] | None
) -> dict[str, Any]:
    """The intent's `select`: the values of `compare` to draw, or, with no compare, the
    frame's one StatVar."""
    if compare:
        values = list(show or [])
        if recipe != "headline":
            return {compare: values}
        if len(values) != 1:
            raise ChartRefusalError(
                "headline_needs_one_series",
                f"A headline draws one series; show one value of {compare}.",
                {"compare": compare},
            )
        return {compare: values[0]}
    stat_var = view.dimensions.get("stat_var")
    return {"stat_var": stat_var.values[0]} if stat_var and stat_var.values else {}


def compile_intent(
    view: FrameView,
    *,
    recipe: str,
    compare: str | None,
    show: Sequence[str] | None,
    window: Mapping[str, Any] | None = None,
    period: Any = None,
    title: str | None = None,
) -> dict[str, Any]:
    """One `write_component` intent for `recipe` over a bound frame. A ranked bar with
    a compare over several periods and no `window` draws at `period`, the period its
    values were compared at (`_comparison`), else at the latest period."""
    intent: dict[str, Any] = {
        "type": MEMBER[recipe],
        "frame_ref": dict(view.frame),
        "select": select_of(view, recipe=recipe, compare=compare, show=show),
    }
    if recipe == "ranked_bar" and compare:
        # Bars per entity at one period. With no compare the bars are the periods
        # themselves, kept in time order over the whole window.
        intent["order"] = {"by": "value", "direction": "descending"}
        if window is None and view.multi_period:
            at = LATEST if period is None else period
            window = {"start": at, "end": at}
    if recipe == "headline":
        basis = [
            (window or {}).get("start") or {"anchor": "latest", "offset": -1},
            (window or {}).get("end") or LATEST,
        ]
        if _basis_held(view, basis):
            intent["change"] = {"basis": basis, "derivation": "percent_change"}
    if window:
        intent["window"] = dict(window)
    if title:
        intent["title"] = title
    return intent


def _basis_year(period: Any, latest: int) -> int | None:
    """The year `period`, one end of a headline's window, names in a frame whose latest
    year is `latest`.

    Raises:
        ChartRefusalError: A latest-anchored period whose offset is no whole number.
    """
    if isinstance(period, dict) and period.get("anchor") == "latest":
        offset = period.get("offset", 0)
        if not isinstance(offset, int) or isinstance(offset, bool):
            raise ChartRefusalError(
                "window_invalid",
                f"A window's offset counts whole years back from the latest; {offset!r} is "
                'not one. Send an integer such as -1, or a year such as "2020".',
                {"argument": "window", "offset": offset},
            )
        return latest + offset
    if isinstance(period, str) and period[:4].isdigit():
        return int(period[:4])
    return None


def _basis_held(view: FrameView, basis: Sequence[Any]) -> bool:
    """Whether both ends of a headline's change fall in the frame's coverage at two
    different years. A one-period frame has no change to show."""
    if not view.multi_period or view.coverage is None:
        return False
    first, last = view.coverage
    if not (first[:4].isdigit() and last[:4].isdigit()):
        return False
    low, high = int(first[:4]), int(last[:4])
    years = [_basis_year(p, high) for p in basis]
    return all(y is not None and low <= y <= high for y in years) and years[0] != years[1]


def _same_select(stored: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    """Whether `new`, a `select`, selects what `stored` does. The platform stores a
    dimension's list of values sorted with its repeats dropped (dfo-apis
    `canonical_select`), so lists compare in that form."""

    def canonical(select: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: sorted(set(map(str, value))) if isinstance(value, list) else value
            for key, value in select.items()
        }

    return canonical(stored) == canonical(new)


def largest_rank(
    facts: MoveFacts | None, column: str, *, end: Any, single_span: bool
) -> dict[str, Any]:
    """The arguments, frame and `limit` aside, of the `rank` that reads the largest
    values of `column` at the window's `end`, `None` for the latest period.

    The stated `rank` over `column` the facts select (`harness.public_mcp.stated.choose`)
    for the year `end` names, or for its own window when `end` is `None`, is sent as
    stated. Otherwise the rank states no `aggregation`, at `end`, or at the latest
    period, or, over a frame of one span, with no window.

    That fallback is a rank no fact states, kept on purpose: `chart` is a recipe that
    picks which series to draw, and its rank only orders them. With no `aggregation` it
    cannot pool values the facts do not say add up, and the engine refuses it when an
    entity holds several rows.
    """
    picked = None
    if facts is not None:
        picked = choose(menu(facts), verb="rank", by=[column], window_start=end, window_end=end)
    # `column` is already a column of the frame. A rank `choose` reaches by reading it as
    # a role word ranks another column, and draws none of `column`'s values.
    if (
        isinstance(picked, PickedCall)
        and picked.left_to_engine is None
        and columns_of("rank", picked.arguments) == (column,)
    ):
        return dict(picked.arguments)
    if end is None and single_span:
        return {"rank_by": [column]}
    return {"rank_by": [column], "window_start": end or LATEST, "window_end": end or LATEST}


# ----------------------------------------------------------------------------
# Running


@dataclass
class _Run:
    """The child calls one chart sends, and the facts source its over-cap rank reads."""

    executor: OpExecutor
    facts_of: FactsOf | None
    # The `include_projection` each write sends, `None` for the child's default.
    projection: str | None = None
    expansion: list[str] = dataclasses.field(default_factory=list)
    # The verdict of each `spec_` frame's record read, by its pair (`_frame_refused`).
    verdicts: dict[tuple[str, str], RecordVerdict] = dataclasses.field(default_factory=dict)
    # What `facts_of` read over each frame, by its pair.
    read: dict[tuple[str, str], MoveFacts | RecordVerdict | None] = dataclasses.field(
        default_factory=dict
    )

    async def facts(self, frame: Mapping[str, str]) -> MoveFacts | RecordVerdict | None:
        """What `facts_of` reads over `frame`, once per frame; `None` with no `facts_of`."""
        if self.facts_of is None:
            return None
        pair = (frame["spec_id"], frame["content_version"])
        if pair not in self.read:
            self.read[pair] = await self.facts_of(frame)
        return self.read[pair]

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool not in _READS:
            self.expansion.append(tool)
        if tool == _WRITE and self.projection is not None:
            arguments = {**arguments, "include_projection": self.projection}
        return await self.executor.call(tool, arguments)

    def answer(
        self, lead: str, result: OpResult, *, component: Mapping[str, str] | None = None
    ) -> OpResult:
        """The chart's answer: `lead`, then `result`'s content in `/mcp`'s words, or
        `result`'s refusal as the chart's own. A write's `structuredContent` (the view's
        layout) and `_meta` (the values the view binds) pass through, since `chart`
        declares the view `write_component` does (`APP_META`). The caveats of the card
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
        `argument` when one is named."""
        refused = public_refusal(result, name=CHART, argument=argument)
        return dataclasses.replace(refused, expansion=tuple(self.expansion))

    def refused(self, refusal: ChartRefusalError) -> OpResult:
        result = refused_op(
            CHART,
            code=refusal.code,
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message=refusal.message,
            fix=refusal.fix,
        )
        return dataclasses.replace(result, expansion=tuple(self.expansion))


async def run_chart(
    arguments: Mapping[str, Any],
    executor: OpExecutor,
    *,
    facts_of: FactsOf | None = None,
    projection: str | None = None,
) -> OpResult:
    """Create the chart `arguments` describe, or revise `component_id` with them.

    `facts_of` reads the move facts of a frame, for an over-cap rank's aggregation.
    `projection`, when set, is the `include_projection` every `write_component` sends.
    """
    run = _Run(executor=executor, facts_of=facts_of, projection=projection)
    try:
        _check_ids(arguments)
        if arguments.get("component_id"):
            result = await _revise(arguments, run)
        else:
            result = await _create(arguments, _checked_pair(arguments.get("frame_ref")), run)
    except ChartRefusalError as refusal:
        result = run.refused(refusal)
    except _ChildRefusedError as refused:
        result = run.child_refused(refused.result, argument=refused.argument)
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
    view = await frame_view(frame, run.executor, argument="frame_ref")
    if view.series_count == 0:
        raise ChartRefusalError(
            "frame_empty",
            "This frame holds no rows, so there is nothing to draw. An operation that "
            "matched nothing returns an empty frame. Chart a frame that holds rows.",
            {"frame_ref": dict(frame), "series_count": 0},
        )
    recipe = arguments.get("recipe") or DEFAULT_RECIPE
    intent, compare, note = await _drawn(
        view,
        recipe=recipe,
        compare=arguments.get("compare"),
        window=arguments.get("window"),
        show=arguments.get("show"),
        title=arguments.get("title"),
        run=run,
    )
    written = await run.call(_WRITE, {"intent": intent})
    bound = f"compare={compare}" if compare else "one series"
    lead = f"chart: {recipe} as {MEMBER[recipe]}, {bound}; {_handles(written)}."
    return run.answer(f"{lead} {note}".strip(), written, component=_component_of(written))


async def _drawn(
    view: FrameView,
    *,
    recipe: str,
    compare: str | None,
    window: Mapping[str, Any] | None,
    show: Any,
    title: str | None,
    run: _Run,
) -> tuple[dict[str, Any], str | None, str]:
    """The intent `recipe` draws of the frame `view` describes, the compare it binds,
    and the note on how its values were chosen. `window` and `show` are the call's;
    with none, the window is derived for `recipe` and the values are every value of
    the compare, or past the cap the largest at the comparison period."""
    bound = bind(view, recipe=recipe, compare=compare)
    values: list[str] | None = None
    note = ""
    rank: dict[str, Any] | None = None
    if bound:
        rank = await _comparison(view, bound, recipe=recipe, show=show, window=window, run=run)
        values, note = await _members(view, bound, recipe=recipe, show=show, rank=rank, run=run)
    intent = compile_intent(
        view,
        recipe=recipe,
        compare=bound,
        show=values,
        window=window,
        period=(rank or {}).get("window_end"),
        title=title,
    )
    return intent, bound, note


async def _members(
    view: FrameView,
    compare: str,
    *,
    recipe: str,
    show: Any,
    rank: Mapping[str, Any] | None,
    run: _Run,
) -> tuple[list[str], str]:
    """The values of `compare` to draw, and a note on how they were chosen: with no
    `show`, every value, or past the cap the largest by `rank` (`_comparison`), which
    the note names. Under the cap no `rank` is called, and the note names only a ranked
    bar's period other than the latest."""
    dim = view.dimensions[compare]
    cap = _cap(view, recipe=recipe)
    if isinstance(show, list):
        values = [str(v) for v in show]
        missing = [value for value in values if value not in dim.values]
        if missing and not dim.truncated:
            raise ChartRefusalError(
                "show_not_in_frame",
                f"The frame holds no {compare} {', '.join(missing[:3])}. show names values "
                f"of {compare} the frame holds; fix lists the first of them.",
                {"argument": "show", "values": dim.values[:_LISTED_VALUES]},
            )
        return _within_cap(values, compare=compare, recipe=recipe, cap=cap), ""
    if isinstance(show, dict):
        ranked = await frame_view(
            _checked_pair(show, argument="show"), run.executor, argument="show"
        )
        if compare not in ranked.dimensions:
            raise ChartRefusalError(
                "show_frame_lacks_compare",
                f"The show frame has no {compare} column.",
                {"columns": list(ranked.dimensions)},
            )
        values = ranked.dimensions[compare].values
        return _within_cap(values, compare=compare, recipe=recipe, cap=cap), ""
    if show is not None:
        raise ChartRefusalError(
            "show_invalid",
            "show lists the values of compare to draw, such as the members a ranked result lists.",
            {"argument": "show"},
        )
    if rank is None or not _over_cap(view, compare, recipe=recipe):
        # A ranked bar is drawn at the period it was compared at; one other than the
        # latest is named.
        end = None if rank is None else rank.get("window_end")
        placed = end is not None and not _is_latest(end)
        note = f"Drew every {compare} at {_period_text(rank or {})}." if placed else ""
        return dim.values, note
    values = await _largest(view, compare, cap=cap, rank=rank, run=run)
    return values, (
        f"Drew the {cap} largest of {dim.total_count} {compare} at {_period_text(rank)}."
    )


async def _comparison(
    view: FrameView,
    compare: str,
    *,
    recipe: str,
    show: Any,
    window: Mapping[str, Any] | None,
    run: _Run,
) -> dict[str, Any] | None:
    """The arguments, frame and `limit` aside, of the `rank` that compares the values of
    `compare` at one period, resolved once so the rank, the bars drawn and the chart's
    note name the same period. `None` when the chart needs none: it draws every value
    of `compare`, and is no ranked bar left to place at a period.

    A window's `end`, an explicit latest included, is that period. With none, the period
    is the end of the rank the facts state (`largest_rank`), the last complete year, or
    else the latest period. A stated rank with no window over a frame of several periods
    is placed at the period the facts say is complete through, else the latest
    (`_complete_end`).
    """
    over_cap = show is None and _over_cap(view, compare, recipe=recipe)
    placed = recipe == "ranked_bar" and window is None and view.multi_period
    if not (over_cap or placed):
        return None
    read = await run.facts(view.frame)
    # A frame whose record read refuses states no rank to place the bars by.
    facts = read if isinstance(read, MoveFacts) else None
    end = (window or {}).get("end")
    rank = largest_rank(facts, compare, end=end, single_span=view.single_span)
    at = rank.get("window_end")
    if end is None and at is None and view.multi_period:
        # A stated rank with no window; the rank and the bars are placed at one period.
        rank = largest_rank(facts, compare, end=_complete_end(facts), single_span=False)
    elif end is None and at is not None and rank.get("window_start") != at:
        # A stated rank over several years; the bars are drawn at one of them.
        rank = largest_rank(facts, compare, end=at, single_span=view.single_span)
    return rank


def _complete_end(facts: MoveFacts | None) -> Any:
    """The period a comparison with no stated window is placed at: the last one the
    facts say is complete (`MovePeriods.complete_through`), else the latest."""
    complete = facts.periods.complete_through if facts is not None else None
    return complete if complete is not None else LATEST


def _over_cap(view: FrameView, compare: str, *, recipe: str) -> bool:
    """Whether `compare` holds more values than `recipe` draws, or more than the frame's
    view lists."""
    dim = view.dimensions[compare]
    return dim.total_count > _cap(view, recipe=recipe) or dim.truncated


def _period_text(rank: Mapping[str, Any]) -> str:
    """The period `rank` compares at, in a note's words."""
    end = rank.get("window_end")
    if end is None:
        return "the frame's span"
    if not isinstance(end, Mapping):
        return str(end)
    back = -_offset(end)
    if back == 0:
        return "the latest period"
    if back == 1:
        return "the period before the latest"
    return f"{back} periods before the latest"


def _offset(period: Mapping[str, Any]) -> int:
    """The offset of a latest-anchored `period`, a missing one read as 0, the anchor."""
    offset = period.get("offset", 0)
    return offset if isinstance(offset, int) and not isinstance(offset, bool) else 0


def _is_latest(period: Any) -> bool:
    """Whether `period` is the latest period, `{"anchor": "latest"}` with an offset of 0
    or none."""
    return isinstance(period, Mapping) and period.get("anchor") == "latest" and not _offset(period)


def _within_cap(values: list[str], *, compare: str, recipe: str, cap: int) -> list[str]:
    """`values`, the values of `compare` the call names, when `recipe` draws them all.

    Raises:
        ChartRefusalError: They hold more distinct values than `cap`.
    """
    count = len(set(values))
    if count > cap:
        raise ChartRefusalError(
            "show_over_cap",
            f"A {recipe} draws at most {cap} values of {compare}, and show names {count}. "
            "Name fewer, or leave show out to draw the largest.",
            {"argument": "show", "cap": cap},
        )
    return values


def _cap(view: FrameView, *, recipe: str) -> int:
    """The most series `recipe` draws of the frame `view` describes: a table's from
    the periods it covers (`chart_binding.chart_draws`), every other recipe's its
    `CAPS` entry."""
    if recipe != "table":
        return CAPS[recipe]
    coverage = list(view.coverage) if view.coverage is not None else []
    return chart_draws(type_=MEMBER[recipe], view={"coverage": coverage})


async def _largest(
    view: FrameView, compare: str, *, cap: int, rank: Mapping[str, Any], run: _Run
) -> list[str]:
    """The `cap` largest values of `compare` by `rank` (`_comparison`)."""
    ranked = await run.call("rank", {"frame_ref": dict(view.frame), **rank, "limit": cap})
    if ranked.child is not None and ranked.child.retry_mode != RetryMode.CORRECT_AND_RETRY:
        raise _ChildRefusedError(ranked)
    if not ranked.ok or ranked.frame_ref is None:
        # The rank's own refusal, its code as `cause` and its row's data beside it; a
        # rank that ran and named no frame has none.
        cause = public_refusal(ranked, name=CHART).refusal or {}
        fix = {**cause.get("fix", {}), "argument": "show"}
        if "code" in cause:
            fix["cause"] = cause["code"]
        raise ChartRefusalError(
            "chart_rank_refused",
            f"Ranking {compare} to draw the {cap} largest refused; pass show with the "
            "values to draw.",
            fix,
        )
    ranked_view = await frame_view(ranked.frame_ref, run.executor)
    return ranked_view.dimensions[compare].values


async def _frame_refused(frame: Mapping[str, str], run: _Run) -> OpResult | None:
    """The chart's refusal of the `spec_` frame `frame` whose mint record read refuses
    (`common.materialisation.frame_verdict`, read once per frame), as the macros refuse
    it (`harness.public_mcp.ops.record_refusal`); `None` for any other frame or verdict.
    It reads the verdict alone, whatever facts an earlier step holds, so a chart reads no
    move facts unless its comparison needs them."""
    if not frame["spec_id"].startswith("spec_"):
        return None
    pair = (frame["spec_id"], frame["content_version"])
    if pair not in run.verdicts:
        run.verdicts[pair] = await frame_verdict(*pair, logger=logger)
    read = run.verdicts[pair]
    if read.verdict not in REFUSING_VERDICTS:
        return None
    return dataclasses.replace(record_refusal(CHART, frame, read), expansion=tuple(run.expansion))


async def _revise(arguments: Mapping[str, Any], run: _Run) -> OpResult:
    """Read the stored component and patch it, or create a new one when the frame or the
    type changes. A revise that reads the frame, a new frame or type or any argument the
    drawn values depend on (`_DRAWN_FROM`), checks it first (`_frame_refused`); one
    that changes the title alone reads no frame and checks none."""
    component_id = str(arguments["component_id"])
    write_token = arguments["write_token"]
    handle = {"component_id": component_id, "write_token": str(write_token)}
    read = await run.call(
        "describe_component", {"component_id": component_id, "include_projection": "none"}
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
    stored_compare = _stored_compare(stored)
    frame = frame_pair(arguments.get("frame_ref")) or stored_frame
    recipe = arguments.get("recipe") or stored_recipe
    compare = arguments.get("compare", stored_compare)
    title = arguments.get("title", stored.get("title"))
    if frame != stored_frame or MEMBER[recipe] != stored["type"]:
        why = "frame" if frame != stored_frame else "type"
        merged = {
            "recipe": recipe,
            "compare": compare,
            "show": arguments.get("show"),
            "window": arguments.get("window"),
            "title": title,
        }
        created = await _create(merged, frame, run)
        if not created.ok:
            return created
        lead = (
            f"Created a new component, since {_RECREATED[why]}; {component_id} is unchanged. "
            "Use the new component_id and write_token from here on."
        )
        return dataclasses.replace(
            created, content=[TextContent(type="text", text=lead), *created.content]
        )
    note = ""
    if _DRAWN_FROM.isdisjoint(arguments):
        # Nothing the window and members depend on is named, so they stay as stored.
        patch = {"title": title} if title != stored.get("title") else {}
    else:
        if (refused := await _frame_refused(frame, run)) is not None:
            return refused
        view = await frame_view(frame, run.executor, argument="frame_ref")
        intent, _, note = await _drawn(
            view,
            recipe=recipe,
            compare=compare,
            window=arguments.get("window"),
            show=arguments.get("show"),
            title=title,
            run=run,
        )
        patch = {key: intent.get(key) for key in _REVISED if intent.get(key) != stored.get(key)}
        if not _same_select(stored.get("select") or {}, intent["select"]):
            # The platform puts the select a patch names in place of the stored one.
            patch["select"] = intent["select"]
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
        lead = f"chart: no change to {component_id}; the revision matches the stored chart."
        return run.answer(lead, stored_chart, component=handle)
    written = await run.call(
        _WRITE, {"intent": patch, "component_id": component_id, "write_token": write_token}
    )
    lead = f"chart: patched {', '.join(sorted(patch))} of {component_id}."
    return run.answer(f"{lead} {note}".strip(), written, component=handle)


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


def _stored_intent(read: OpResult) -> dict[str, Any] | None:
    """The stored intent a `describe_component` reply carries in its JSON block."""
    for block in read.content:
        if not isinstance(block, TextContent):
            continue
        try:
            body = json.loads(block.text)
        except json.JSONDecodeError:
            continue
        if isinstance(body, dict) and isinstance(body.get("stored_intent"), dict):
            return body["stored_intent"]
    return None


def _stored_compare(stored: Mapping[str, Any]) -> str | None:
    """The compare dimension of a stored chart: the `select` key whose value is a list,
    or the key of a headline's one value of its compare (`select_of`). A one-series
    chart selects its StatVar and has none."""
    headline = stored.get("type") == MEMBER["headline"]
    for key, value in (stored.get("select") or {}).items():
        if isinstance(value, list) or (headline and key != "stat_var" and isinstance(value, str)):
            return key
    return None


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


def _component_of(written: OpResult) -> dict[str, str] | None:
    """The `{component_id, write_token}` a `write_component` reply names, with the keys it
    names, `None` for a refusal or a reply naming neither. Each is read from the place
    presentation-mcp writes it (`presentation_mcp.server._write_result`): the top level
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


def chart_handler(*, facts_of: FactsOf) -> OpHandler:
    """The handler of a `chart` step, reading each frame's move facts through
    `facts_of`. A step's write asks for the full projection, since `run_steps` declares
    no view and its answer is all the model reads."""

    async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        return await run_chart(arguments, executor, facts_of=facts_of, projection="full")

    return handler


class ChartTool(Tool):
    """The `chart` tool: `run_chart` on the arguments a caller sends, checked first
    against `CHART_SCHEMA`."""

    _executor: OpExecutor = PrivateAttr()
    _facts_of: FactsOf = PrivateAttr()
    _catalogue: CatalogueSource = PrivateAttr()

    @classmethod
    def build(
        cls, *, executor: OpExecutor, facts_of: FactsOf, catalogue: CatalogueSource
    ) -> ChartTool:
        tool = cls(
            name=CHART,
            title="Chart a frame",
            description=CHART_DESCRIPTION,
            parameters=CHART_SCHEMA,
            annotations=ToolAnnotations(
                title="Chart a frame",
                readOnlyHint=False,
                destructiveHint=False,
                openWorldHint=False,
            ),
            meta=APP_META,
        )
        tool._executor = executor
        tool._facts_of = facts_of
        tool._catalogue = catalogue
        return tool

    @override
    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        catalogue: Catalogue = await self._catalogue()
        if problems := schema_problems(catalogue.op_schema(CHART), arguments, prefix="chart"):
            lines = "; ".join(f"{p['path']}: {p['problem']}" for p in problems)
            result = refused_op(
                CHART,
                code="request_invalid",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=f"The arguments to chart do not match its input schema: {lines}",
                fix={"problems": problems},
            )
        else:
            result = await run_chart(arguments, self._executor, facts_of=self._facts_of)
        return as_tool_result(result, tool=CHART, accepted=list(CHART_SCHEMA["properties"]))
