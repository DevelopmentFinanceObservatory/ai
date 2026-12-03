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

Each recipe draws at most `CAPS[recipe]` series or bars, and a table no more series
than fit `chart_binding.MAX_TABLE_ROWS` rows over the periods the frame covers
(`chart_binding.chart_draws`). A `show` naming more values than that refuses
`show_over_cap`, except on a headline, which draws one value and refuses a `show` of
several, or of none, `headline_needs_one_series`. With no `show`, a compare holding more values is cut to the largest at
the period most of them hold (`harness.chart_binding.top_members`), inside a stated
window, and its answer says so; with no column of one value to bind beside it, the chart
refuses `show_over_cap`, since its select would ask for every series. A chart whose
period moves with the data is not cut: one
whose window counts back from the latest, or on a frame that rolls (its `describe_frame`
view says so, or its recipe does), refuses `show_over_cap` before any write, and draws
once `show` names the values. A cut of a typed role whose rows carry no kinds reads them
through `get_data`, as Studio does (`_member_cells`). A create's write and a revise's
patch go through one path (`_write_drawn`): one the platform refuses for its series or
rows is cut again once (`_cut_after`) and written again. A cut bar chart is drawn at the
period it was cut at, inside a stated window too. A window is read at each end's own
grain, so a year holds each month or day of it (`harness.chart_binding.period_inside`). A
headline states the percent change from the period before the one it draws, between a
stated window's ends read at the frame's grain, or, on a frame that rolls, from the
period before the latest to the latest, counted from the latest. A fixed basis needs a
positive value at its first end; otherwise the headline states its value alone, and says
why only when that value is not positive. A chart with no compare that asks for every
series refuses `service_unavailable`, to repeat after a wait, when the frame's rows
cannot be read, and `chart_dimension_unbound` when no dimension names every series.
Each of `decide`'s refusals is worded by the rule that refused it (`_REFUSAL_WORDS`), and
a bar's answer says it draws every value only when it does
(`harness.chart_intent.ChartIntent.members`).

The `/mcp` parent keeps no chart state, so any instance can serve a revise. A revise reads
the stored component through `describe_component` and works from its stored intent. It
keeps the stored compare and title unless the call names others. A revise that names a
compare, window, show, recipe or frame works out again every window and member list it
does not restate, as a create does: a window the compiler derives, and every value of
the compare, or past the cap the largest. A caller who wants to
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
follows it. `OpResult.expansion` names the writes a chart sent, in order:
`("write_component",)`, or the write twice after a cut the platform refused. The
`describe_frame`, `describe_component` and `get_data` reads that bind and place it are
left out, and a `run_steps` step lists the analysis verbs alone
(`harness.public_mcp.steps.account`).

`chart_handler` runs it as a `run_steps` op, and `ChartTool` as the `chart` tool;
both run their child calls through an `harness.public_mcp.ops.OpExecutor`. The tool
declares the MCP App view `write_component` declares (`APP_META`), and its answer
carries the write's `structuredContent` and `_meta`, so a host that draws views draws
the chart. `run_steps` declares no view, so a chart step's write asks for the
projection in full (`include_projection` `full`) and its answer carries the Markdown
table a host drawing views would otherwise leave out.

A frame whose recipe states a period against the latest data (a rolling `ops_` frame) is
drawn as Studio draws it. With a `harness.rolling_cards.RollingCards` given, every write, a
create's and a revise's patch, passes `RollingCards.admit` (`_Run.write`), which writes the
card on the frame of the series it draws and refuses a title naming a period the card will
move past. A revise's stored intent is read through the `describe_component` the revise has
already sent (`_ReadOnce`, `_stored_body`). The window a dataset frame was fetched with is
the `requested_window` of the definition its mint record names when the definition store
holds it, else the record's `scope.window`; a frame with no record has the window of the
definition under its own `spec_id` (`_window_of`). Studio reads it from the retrieval's
manifest (`harness.rolling_cards.identity_window`). It is read only where the closed-window
rule judges the write, as in Studio (`_window_read`), and a card stating a relative period
on data defined to end at a stated year refuses. When no stored object states the window,
the call fails closed, to correct by stating the window's years or by fetching the data
again: `frame_unavailable` when nothing was found, `frame_integrity_failed` when an object
failed its check, and `recipe_not_found` for a derived frame dfo-apis holds no recipe of. An
unreachable store or a slow read refuses `service_unavailable` to repeat, and the read goes
on so the retry finds its answer. The differences from Studio are seven. The first four are
held by `test_studio_and_mcp_admit_a_card_the_same_way`; each refuses a card stating a relative
period where Studio judges from the retrieval's manifest: a frame with no record, in the
store or named by dfo-apis (`common.materialisation.frame_verdict`), and no definition
(`frame_unavailable`); a derived frame dfo-apis holds no recipe of
(`recipe_not_found`) or did not serve, refused by the reason it gave (`artifact_expired`,
`snapshot_not_found`, `snapshot_revoked`, `spec_not_found`, `recipe_frozen`), with
`service_unavailable` for `upstream_error` and `internal_error` for any other code; a frame
whose record failed its check with no definition (`frame_integrity_failed`); and a valid
record whose scope states no window with its definition not held (`frame_unavailable`). The fifth
is a revise that names the frame the stored card was replayed from: the component records no
link back to it, so the revise names another frame than the card's and creates a new
component, saying so
(`test_a_revise_naming_the_frame_a_card_was_replayed_from_creates_a_new_component`).
The sixth and seventh are in placement: a headline asks for its change, which a Studio
stat card does not, and `/mcp` reads a frame's recipe to judge whether it rolls, where
Studio reads the view alone (`_McpReader.rolls`). `run_chart` starts the call's deadline
before any read. Every read before the write, the frame's view and record, a stored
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

import asyncio
import dataclasses
import functools
import json
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, override

import pyarrow as pa
from analysis_mcp.identity import OP_SPEC_HASH_PREFIX
from common.call_limit import CallDeadline, current_call_deadline, use_call_deadline
from common.echoed_text import truncate_value
from common.materialisation import (
    MintRecord,
    RecordVerdict,
    Verdict,
    frame_verdict,
    read_mint_record,
)
from common.mcp_telemetry import WRITE_TOKEN_KEY
from common.refusal import RetryMode
from data_mcp.definition_store import (
    SCHEMA_VERSION,
    DefinitionStoreUnavailable,
    IdentityMismatch,
    get_store,
)
from dfo_analysis_engine.place_type import TYPED_ROLES
from fastmcp.tools.base import Tool, ToolResult
from mcp.types import ContentBlock, TextContent, ToolAnnotations
from presentation_mcp.client import COMPONENT_ID_PATTERN, WRITE_TOKEN_PATTERN
from presentation_mcp.platform_contract import RESOLVED_PAYLOAD_META_KEY
from presentation_mcp.projection import ROWLESS_NOTICE, UNKNOWN_HOST_ROWLESS_NOTICE, card_facts
from presentation_mcp.server import APP_META
from pydantic import PrivateAttr

from harness.chart_binding import member_cells
from harness.chart_intent import (
    PLACEMENT_FAULT,
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    ChartType,
    Placement,
    decide_with_reads,
)
from harness.frame_rows import (
    FrameRows,
    FrameUnread,
    PlacementFacts,
    PlacementQuery,
    frame_reads_once,
    frame_work,
    placement_facts,
)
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
from harness.public_mcp.refusals import CHART_WINDOW, WINDOW_UNREAD_CODES, narrowed
from harness.public_mcp.stated import PickRefusal, resolve
from harness.public_mcp.steps import DEFAULT_DEADLINE_S, CatalogueSource, argument_problems
from harness.rolling_cards import (
    AdmittedWrite,
    CardWithheld,
    DrawnPeriods,
    RollingCards,
    drawn_period_window,
    identity_window,
    recipe_pending,
    resolved_basis,
)
from harness.tool_contracts import HarnessCode, harness_refusal

logger = logging.getLogger(__name__)

# Each recipe's presentation-mcp member type, one to one.
MEMBER: dict[str, ChartType] = {
    "trend": "line_chart",
    "ranked_bar": "bar_chart",
    "headline": "stat_card",
    "table": "table",
}
RECIPE_OF = {member: recipe for recipe, member in MEMBER.items()}
# The most series or bars each recipe draws.
CAPS = RECIPE_CAPS
DEFAULT_RECIPE = "trend"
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
_DESCRIBE_COMPONENT = "describe_component"
# Seconds a call waits on a card's window read (the mint record and the definition store);
# a read that takes longer refuses `service_unavailable` to repeat, and goes on.
_WINDOW_READ_S = 2.0
# Seconds a caller is told to wait when the window of its frame could not be read.
_WINDOW_RETRY_S = 5.0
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

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool not in _READS:
            self.expansion.append(tool)
        if tool == _WRITE and self.projection is not None:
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
                could not be read (`_window_unavailable`).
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
        windows: list[Mapping[str, Any] | None] = []

        async def send(admitted: AdmittedWrite) -> OpResult:
            sent.append(await self.call(_WRITE, admitted.args))
            return sent[-1]

        async def read_window(frame: Mapping[str, Any]) -> Mapping[str, Any] | None:
            windows.append(await _window_read(rolling, frame))
            return windows[-1]

        try:
            return await rolling.written(
                arguments,
                read_view=self._view_of,
                read_stored=self._stored_of,
                read_window=read_window,
                send=send,
                drawn=_drawn_periods,
                deadline=deadline,
            )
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
            refused = _withheld(withheld, window=windows[-1] if windows else None, stored=stored)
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


class _WindowUnreadError(Exception):
    """The window a frame was fetched with could not be read, so a card stating a relative
    period cannot be checked against it."""


class _WindowUnknownError(Exception):
    """No stored object states the window a frame was fetched with: nothing was found, an
    object that would state it failed its check (`integrity`), dfo-apis holds no recipe
    of a derived frame (`recipe`), or it did not serve the frame for another reason that
    trying again does not mend (`code`, one of `WINDOW_UNREAD_CODES`). Only a card stating
    a relative period needs the window."""

    def __init__(
        self,
        spec_id: str,
        *,
        integrity: bool = False,
        recipe: bool = False,
        code: str | None = None,
    ) -> None:
        super().__init__(spec_id)
        self.integrity = integrity
        self.recipe = recipe
        self.code = code


def _window_unknown(frame: Mapping[str, Any], error: _WindowUnknownError) -> _ChildRefusedError:
    """The refusal of a write whose frame's window is unknown (`_WindowUnknownError`):
    `frame_unavailable` when nothing was found, `frame_integrity_failed` when a stored object
    failed its check, and `recipe_not_found` for a derived frame dfo-apis holds no recipe of.
    Each is corrected the way that always works, by stating the window's years
    (`fix.argument` is `window`), which needs no stored object."""
    logger.warning(
        "a card stating a relative period was not checked: no window of %s is stated%s",
        frame,
        " by an object that passes its integrity check" if error.integrity else "",
    )
    if error.code is not None and error.code not in WINDOW_UNREAD_CODES:
        # A code outside the contract that retrying does not mend: the same call fails the
        # same way, so it is not repeated.
        logger.error("dfo-apis did not serve %s: unknown code %r", frame, error.code)
        child = narrowed(
            _WRITE,
            {"code": "internal_error", "retry_mode": RetryMode.DO_NOT_RETRY.value, "fix": {}},
            upstream_code=None,
        )
        return _ChildRefusedError(OpResult(op=_WRITE, content=[], child=child))
    code = (
        error.code
        if error.code is not None
        else "recipe_not_found"
        if error.recipe
        else "frame_integrity_failed"
        if error.integrity
        else "frame_unavailable"
    )
    envelope = {
        "code": code,
        "retry_mode": RetryMode.CORRECT_AND_RETRY.value,
        "fix": {},
    }
    child = narrowed(CHART_WINDOW, envelope, upstream_code=None)
    return _ChildRefusedError(OpResult(op=_WRITE, content=[], child=child), argument="window")


def _window_unavailable(reason: str) -> _ChildRefusedError:
    """The retryable refusal of a write whose frame's window could not be read
    (`_WindowUnreadError`): `service_unavailable`, to repeat after `_WINDOW_RETRY_S`."""
    logger.warning("a card stating a relative period was not checked: %s", reason)
    envelope = {
        "code": "service_unavailable",
        "retry_mode": RetryMode.RETRY_AFTER_DELAY.value,
        "retry_after_s": _WINDOW_RETRY_S,
        "fix": {},
    }
    child = narrowed(_WRITE, envelope, upstream_code=None)
    return _ChildRefusedError(OpResult(op=_WRITE, content=[], child=child))


async def _window_read(rolling: RollingCards, frame: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The window the frame `frame` of a card was fetched with, for the closed-window rule
    (`RollingCards.admit`), which asks only for a write it judges. Studio reads the same
    from the retrieval's lineage.

    Reads of one frame in flight are joined and the answer is kept for `WINDOW_KEPT_S`
    (`RollingCards.kept_window`). The call stops waiting after `_WINDOW_READ_S`, but the
    read goes on, so a retry gets its answer. A definition that states no window gives `None`.

    Raises:
        _ChildRefusedError: The store could not be read, or the read timed out, retryable
            as `service_unavailable`; or no stored object states the window,
            `frame_unavailable` when none was found, `frame_integrity_failed` when one failed
            its check, and `recipe_not_found` for a derived frame dfo-apis holds no recipe
            of, each corrected by stating the window's years (`_WindowUnknownError`).
    """
    try:
        async with asyncio.timeout(_WINDOW_READ_S):
            return await rolling.kept_window(frame, lambda: _window_of(rolling, frame))
    except TimeoutError as exc:
        raise _window_unavailable(
            f"the window of {frame} was not read within {_WINDOW_READ_S:g}s"
        ) from exc
    except _WindowUnreadError as exc:
        raise _window_unavailable(str(exc)) from exc
    except _WindowUnknownError as exc:
        raise _window_unknown(frame, exc) from exc


async def _mint_record(pair: Mapping[str, str]) -> MintRecord | None | Literal[False]:
    """The mint record of the frame `pair`, read as every reader of a record reads it
    (`common.materialisation.frame_verdict`): the store's, else the one dfo-apis names.
    `None` when neither names the frame, `False` for a record that fails its integrity
    check, which is logged at ERROR since reading it again gives the same fault and the
    store keeps the first record, so a new mint does not replace it.

    Raises:
        _RecordRefusedError: The record read refuses (`record_refusal`): it could not be read
            just now, or the file the frame was read from aged out or its dataset version is
            taken down.
    """
    read = await frame_verdict(pair["spec_id"], pair["content_version"], logger=logger)
    if read.record is not None:
        return read.record
    if read.verdict in REFUSING_VERDICTS:
        # The same refusal the chart gives a frame it reads the verdict of before writing.
        raise _RecordRefusedError(record_refusal(CHART, pair, read))
    if read.verdict is Verdict.UNDECODABLE:
        logger.error(
            "the mint record of %s fails its integrity check: %s", pair["spec_id"], read.reason
        )
        return False
    logger.warning(
        "no mint record of %s was read: the store holds none and dfo-apis named none "
        "it could be read with",
        pair["spec_id"],
    )
    return None


async def _window_of(rolling: RollingCards, frame: Any) -> Mapping[str, Any] | None:
    """The window the frame `frame` was fetched with, as Studio reads it from a frame's
    lineage. A dataset frame's is read from its mint record and definition
    (`_dataset_window`). A derived frame that does not roll and rests on one retrieval, a
    recipe with one root, has that root's, read from the recipe `RollingCards.frame` read.
    `None` for a derived frame resting on several retrievals, and for a definition that
    states no window. A derived frame dfo-apis holds no recipe of has no retrieval to read
    it from, so its window is unknown.

    Raises:
        _WindowUnreadError: The materialisation or definition store could not be read, or
            `RollingCards` read no recipe of a derived frame.
        _WindowUnknownError: No stored object states the window.
    """
    pair = frame_pair(frame)
    if pair is None:
        return None
    if not pair["spec_id"].startswith("ops_"):
        return await _dataset_window(pair)
    recipe = rolling.fixed_recipe(pair)
    if recipe is None:
        raise _WindowUnreadError(f"no recipe of {pair['spec_id']} is held for its window")
    if not recipe:
        # dfo-apis holds none, so the frame rests on no retrieval the window can be read from.
        raise _WindowUnknownError(pair["spec_id"], recipe=True)
    if unread := recipe.get("unread"):
        if unread == "upstream_error":
            # A fault of the deployment, which a repeat may mend.
            raise _WindowUnreadError(f"dfo-apis did not serve {pair['spec_id']}: {unread}")
        raise _WindowUnknownError(pair["spec_id"], code=unread)
    roots = recipe.get("roots") or []
    if len(roots) != 1:
        return None
    try:
        record = read_mint_record(roots[0])
    except ValueError as exc:
        logger.error("the root of %s is no mint record: %r", pair["spec_id"], exc)
        raise _WindowUnknownError(pair["spec_id"], integrity=True) from exc
    return await _states_window(pair["spec_id"], record, failed=False)


async def _dataset_window(pair: Mapping[str, str]) -> Mapping[str, Any] | None:
    """The window of a dataset frame, by one rule (`_states_window`): its mint record
    states it, else the definition under the frame's own `spec_id`, which a frame whose
    record write failed still has. A record that fails its integrity check names no
    definition, so the frame's own is tried.

    Raises:
        _WindowUnreadError: The materialisation or definition store could not be read.
        _WindowUnknownError: No stored object states the window.
    """
    record = await _mint_record(pair)
    return await _states_window(pair["spec_id"], record or None, failed=record is False)


async def _states_window(
    spec_id: str, record: MintRecord | None, *, failed: bool
) -> Mapping[str, Any] | None:
    """The window a valid mint `record` states: the `requested_window` of the definition
    it names if that is held and passes its check, else its own `scope.window`. With no
    `record`, the window of the definition under `spec_id`. `failed` says an object already
    failed its check. A definition held that states no window gives `None`.

    Raises:
        _WindowUnreadError: The definition store is unreachable.
        _WindowUnknownError: Neither states it, with `integrity` when any object failed.
    """
    definition = await _definition(record.dataset.spec_id if record else spec_id)
    if definition is False:
        failed = True
    elif definition is not None:
        return identity_window(definition)
    if record is not None and isinstance(scoped := record.scope.get("window"), Mapping):
        return scoped
    raise _WindowUnknownError(spec_id, integrity=failed)


async def _definition(spec_id: str) -> Mapping[str, Any] | None | Literal[False]:
    """The identity of the definition `spec_id` in the definition store: `None` when it is
    not held, `False` when it fails its identity check or is not JSON, which is logged at
    ERROR since the same read gives the same fault.

    Raises:
        _WindowUnreadError: The store is unreachable.
    """
    try:
        stored = await get_store().get(spec_id, schema_version=SCHEMA_VERSION)
    except DefinitionStoreUnavailable as exc:
        raise _WindowUnreadError(f"the definition {spec_id} could not be read: {exc!r}") from exc
    except IdentityMismatch as exc:
        logger.error("the definition %s fails its identity check: %r", spec_id, exc)
        return False
    if stored is None:
        logger.warning("the definition %s is not held", spec_id)
        return None
    try:
        identity = json.loads(stored.canonical_bytes)
    except ValueError as exc:
        logger.error("the definition %s is not JSON: %r", spec_id, exc)
        return False
    if not isinstance(identity, Mapping):
        logger.error("the definition %s is JSON but no object", spec_id)
        return False
    return identity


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


def _withheld(
    withheld: CardWithheld,
    *,
    window: Mapping[str, Any] | None = None,
    stored: Mapping[str, str] | None = None,
) -> OpResult:
    """`withheld`, a refusal of `RollingCards.admit`, as `write_component`'s refusal,
    which `public_refusal` words for `/mcp`: with the retry mode `/mcp` states
    (`_WITHHELD_RETRY`), the wait a pending latest period is held for as `retry_after_s`,
    the period a title names, the year a window ends at (`window`'s `end_year`), the
    handle of the card already `stored` when its title is refused after its write, and
    the chart argument it concerns."""
    code = HarnessCode(withheld.refusal["code"])
    fix: dict[str, Any] = dict(withheld.refusal.get("fix") or {})
    if code == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW and window is not None:
        fix["end_year"] = window.get("end_year")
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
    )
    # The call's deadline starts here, before the reads, so every await a card makes
    # before its write counts against it. A frame's rows are read once in the call.
    with (
        use_call_deadline(current_call_deadline() or CallDeadline.after(deadline_s)),
        frame_reads_once(),
    ):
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


async def _create(
    arguments: Mapping[str, Any],
    frame: Mapping[str, str],
    run: _Run,
    *,
    stored: Mapping[str, Any] | None = None,
) -> OpResult:
    """Bind, pick the values to draw, compile and write. A frame whose record read
    refuses refuses before any child call (`_frame_refused`). A revise that creates
    anew passes the `stored` intent, whose compare a call naming none keeps."""
    if (refused := await _frame_refused(frame, run)) is not None:
        return refused
    view = await _in_time(frame_view(frame, run.executor, argument="frame_ref"))
    if view.series_count == 0:
        raise ChartRefusalError(
            "frame_empty",
            "This frame holds no rows, so there is nothing to draw. An operation that "
            "matched nothing returns an empty frame. Chart a frame that holds rows.",
            {"frame_ref": dict(frame), "series_count": 0},
        )
    recipe = arguments.get("recipe") or DEFAULT_RECIPE
    compare = arguments.get("compare")
    if "compare" not in arguments and stored is not None:
        compare = _stored_compare(stored, view)
    drawn = await _drawn(
        view,
        recipe=recipe,
        compare=compare,
        window=arguments.get("window"),
        show=arguments.get("show"),
        title=arguments.get("title"),
        run=run,
    )
    drawn, written = await _write_drawn(drawn, run, lambda chart: {"intent": chart.intent})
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
    """The intent `recipe` draws of the frame `view` describes (`_Drawn`).

    `window` and `show` are the call's. The select bound from the compare and `show`,
    the cut to the largest values, the window, the order and a headline's change are
    decided as Studio decides them (`harness.chart_intent.decide`), from the frame's
    rows (`_decided`)."""
    bound = bind(view, recipe=recipe, compare=compare)
    listed = None if bound is None else await _shown(view, bound, show=show, run=run)
    _check_window(window)
    request = ChartRequest(
        type=MEMBER[recipe],
        select=_one_series(view) if bound is None else {},
        compare=bound,
        show=None if listed is None else tuple(listed),
        window=None if window is None else dict(window),
        order_by_value=recipe == "ranked_bar" and bound is not None,
        change=_HEADLINE_CHANGE if recipe == "headline" else None,
    )
    facts = ChartFacts(
        rolls=True if view.rolling else (False if run.rolling is None else None),
        derived=view.frame["spec_id"].startswith(OP_SPEC_HASH_PREFIX),
    )
    decided, placement = await _placed_or_fault(
        _decided(request, view, facts, run, placement=Placement()), view=view
    )
    if isinstance(decided, ChartRefusal):
        raise _decide_refused(decided, recipe=recipe, view=view)
    assert decided is not None  # only a decision after a refusal keeps the refusal
    return _Drawn(
        intent=_intent_of(request, view, decided, title=title),
        compare=bound,
        note=_note(request, decided, compare=bound),
        request=request,
        view=view,
        facts=facts,
        placement=placement,
        title=title,
    )


@dataclass(frozen=True, kw_only=True)
class _Drawn:
    """What a chart draws: the `write_component` `intent`, the `compare` it binds and
    the `note` on how its values were chosen, with what `decide` decided it from, for
    a decision after the platform refuses the write (`_cut_after`)."""

    intent: dict[str, Any]
    compare: str | None
    note: str
    request: ChartRequest
    view: FrameView
    facts: ChartFacts
    placement: Placement
    title: str | None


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


async def _write_drawn(
    drawn: _Drawn, run: _Run, arguments: Callable[[_Drawn], Mapping[str, Any]]
) -> tuple[_Drawn, OpResult]:
    """Write `drawn` with the `write_component` `arguments` it gives, a create's
    intent or a revise's patch, and once more cut to its largest values when the
    platform refuses it for a limit a cut meets (`_cut_after`): the chart drawn last
    and the reply to its write."""
    written = await run.write(arguments(drawn))
    if (again := await _cut_after(drawn, written, run)) is not None:
        drawn, written = again, await run.write(arguments(again))
    return drawn, written


# The faults placing a chart meets that a later attempt may not: memory running short
# for a frame's rows, and a connection or a read that failed or ran out.
_TRANSIENT = (pa.ArrowMemoryError, MemoryError, ConnectionError, TimeoutError)


async def _placed_or_fault(
    deciding: Awaitable[tuple[ChartIntent | ChartRefusal | None, Placement]], *, view: FrameView
) -> tuple[ChartIntent | ChartRefusal | None, Placement]:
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
        return ChartRefusal(refusal=refusal, rule="placement_transient"), Placement()
    except Exception:
        logger.exception("chart: placing a chart on %s failed", view.frame)
        refusal = harness_refusal(code=HarnessCode.CHART_NOT_DRAWN, message=PLACEMENT_FAULT)
        return ChartRefusal(refusal=refusal, rule="placement_fault"), Placement()


async def _cut_after(drawn: _Drawn, written: OpResult, run: _Run) -> _Drawn | None:
    """The chart to write in place of `drawn` after the platform refused its write for a
    limit a cut to the largest values meets, as Studio cuts it
    (`harness.chart_intent.decide` given the refusal); `None` to keep the refusal."""
    child = written.child
    if child is None or child.tool != _WRITE or child.code != "resource_exhausted":
        return None
    refused = {"code": child.code, "limit_name": child.limit_name}
    decided, _ = await _placed_or_fault(
        _decided(
            drawn.request, drawn.view, drawn.facts, run, placement=drawn.placement, refused=refused
        ),
        view=drawn.view,
    )
    if not isinstance(decided, ChartIntent):
        return None
    return dataclasses.replace(
        drawn,
        intent=_intent_of(drawn.request, drawn.view, decided, title=drawn.title),
        note=_note(drawn.request, decided, compare=drawn.compare),
    )


# The change a headline asks for beside its value: the percent change between the
# window's ends, or with no window from the period before the one it draws
# (`harness.chart_intent.ChartRequest.change`).
_HEADLINE_CHANGE = {"derivation": "percent_change"}


def _note(request: ChartRequest, decided: ChartIntent, *, compare: str | None) -> str:
    """How a chart's values were chosen, when that is not every value it was asked for:
    a cut names how many of how many it drew and the period it ranked them at, a bar
    the period it is drawn at, and a headline whose change was dropped for a value that is
    not positive says so."""
    if decided.cut is not None:
        cut = decided.cut
        return (
            f"Drew the {len(cut.members)} largest of the {cut.holding} {compare} with a "
            f"value in {cut.period}."
        )
    if decided.change_dropped == "not_positive":
        return (
            "Drew the value with no change: the frame holds no positive value at the "
            "period it would be compared against."
        )
    if (
        decided.members == "every"
        and request.type == "bar_chart"
        and compare
        and decided.period
        and request.window is None
    ):
        return f"Drew every {compare} at {decided.period}."
    return ""


async def _shown(view: FrameView, compare: str, *, show: Any, run: _Run) -> list[str] | None:
    """The values of `compare` the call's `show` names: a list, checked against the
    frame's values, or a ranked frame's values of it; `None` for no `show`.

    Raises:
        ChartRefusalError: `show` names a value the frame does not hold, a frame with
            no `compare` column, or neither a list nor a frame.
    """
    dim = view.dimensions[compare]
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
        return list(ranked.dimensions[compare].values)
    if show is not None:
        raise ChartRefusalError(
            "show_invalid",
            "show lists the values of compare to draw, such as the members a ranked result lists.",
            {"argument": "show"},
        )
    return None


def _shown_over_cap(
    *, recipe: str, compare: str, count: int, cap: int, cuts: bool
) -> ChartRefusalError:
    """The refusal of a `show` naming `count` values of `compare`, more than `recipe`
    draws, offering to leave `show` out only where `decide` found the chart would then
    be cut to the largest (`cuts`, `harness.chart_intent.ChartRefusal.cuts_without_show`)."""
    leave = ", or leave show out to draw the largest" if cuts else ""
    return ChartRefusalError(
        "show_over_cap",
        f"A {recipe} draws at most {cap} values of {compare}, and show names {count}. "
        f"Name fewer{leave}.",
        {"argument": "show", "cap": cap},
    )


def _decide_refused(decided: ChartRefusal, *, recipe: str, view: FrameView) -> ChartRefusalError:
    """`decide`'s refusal in the chart's words, by the rule that refused it
    (`_REFUSAL_WORDS`); a rule the table holds no words for refuses with decide's own
    code, message, fix and retry mode."""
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


def _listed_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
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
# past its reads as `chart_not_drawn`, not to repeat. A shape the platform refuses
# (`select_shape`) keeps decide's own words.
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
}


async def _decided(
    request: ChartRequest,
    view: FrameView,
    facts: ChartFacts,
    run: _Run,
    *,
    placement: Placement,
    refused: Mapping[str, Any] | None = None,
) -> tuple[ChartIntent | ChartRefusal | None, Placement]:
    """`decide` of `request` on the frame `view` describes, its reads run by the
    driver Studio's `make_charts` shares (`harness.chart_intent.decide_with_reads`)
    through `_McpReader`."""
    return await decide_with_reads(
        request,
        dict(view.raw),
        facts,
        placement,
        reader=_McpReader(view=view, run=run),
        frame_ref=view.frame,
        refused=refused,
    )


@dataclass(frozen=True, kw_only=True)
class _McpReader:
    """The chart's reads of its frame for `decide_with_reads`: its stored rows
    (`harness.frame_rows.placement_facts`) and its members' kinds (`_member_cells`),
    each run no later than the call's deadline less `_WRITE_RESERVE_S`, so the write
    keeps its time, a read that runs out, fails or is cut short giving None; and
    whether it rolls (`rolls`), which `decide` asks for when a rule needs it."""

    view: FrameView
    run: _Run

    @property
    def frame(self) -> Mapping[str, str]:
        return self.view.frame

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
        return await _within_reserve(_member_cells(self.frame, self.run))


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
        raise ChartRefusalError(
            "service_unavailable",
            "The chart's reads of its frame ran out of time before the write. Repeat the "
            "call after retry_after_s.",
            {},
            retry_mode=RetryMode.RETRY_AFTER_DELAY,
            retry_after_s=_READS_RETRY_S,
        ) from None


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


async def _member_cells(frame: Mapping[str, str], run: _Run) -> dict[str, dict[str, str]] | None:
    """Each typed role's members' kind or type cells, for a cut of a frame whose rows
    carry none: the frame's dataset read again through `get_data`, whose public form
    adds the party cells (`data_mcp.server.PUBLIC_SHAPES`), with the scope its mint
    record states, since a member's kind does not change with the period asked, as
    Studio reads them (`harness.orchestrator_tools`). None when the frame has no mint
    record, the read is refused, or its frame cannot be read."""
    held = run.verdicts.get((frame["spec_id"], frame["content_version"]))
    record = None if held is None else held.record
    if record is None:
        return None
    arguments: dict[str, Any] = {"spec_id": record.dataset.spec_id}
    if record.scope:
        arguments["scope"] = dict(record.scope)
    read = await run.executor.call("get_data", arguments)
    served = frame_pair((read.structured_content or {}).get("frame_ref")) if read.ok else None
    if served is None:
        logger.warning("chart: the kind read of %s was refused", frame)
        return None
    return await frame_work(served, _role_cells)


def _role_cells(held: FrameRows) -> dict[str, dict[str, str]]:
    """Each typed role's members' kind or type cells among a frame's rows, the roles it
    carries no enrichment column for left out."""
    by_role = {role: member_cells(held.frame, role) for role in TYPED_ROLES}
    return {role: cells for role, cells in by_role.items() if cells}


async def _frame_refused(frame: Mapping[str, str], run: _Run) -> OpResult | None:
    """The chart's refusal of the `spec_` frame `frame` whose mint record read refuses
    (`common.materialisation.frame_verdict`, read once per frame), as the macros refuse
    it (`harness.public_mcp.ops.record_refusal`); `None` for any other frame or verdict.
    The verdict is read once per call, no later than the call's deadline less
    `_WRITE_RESERVE_S` (`_in_time`), and its record names the dataset a kind read asks
    `get_data` for (`_member_cells`)."""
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
    type changes. A revise that reads the frame, a new frame or type or any argument the
    drawn values depend on (`_DRAWN_FROM`), checks it first (`_frame_refused`); one
    that changes the title alone reads no frame and checks none."""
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
    if frame != stored_frame or MEMBER[recipe] != stored["type"]:
        why = "frame" if frame != stored_frame else "type"
        merged = {
            "recipe": recipe,
            "show": arguments.get("show"),
            "window": arguments.get("window"),
            "title": title,
        }
        if "compare" in arguments:
            merged["compare"] = arguments["compare"]
        created = await _create(merged, frame, run, stored=stored)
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
    drawn = None
    if _DRAWN_FROM.isdisjoint(arguments):
        # Nothing the window and members depend on is named, so they stay as stored.
        patch = {"title": title} if title != stored.get("title") else {}
    else:
        if (refused := await _frame_refused(frame, run)) is not None:
            return refused
        view = await _in_time(frame_view(frame, run.executor, argument="frame_ref"))
        drawn = await _drawn(
            view,
            recipe=recipe,
            compare=arguments.get("compare", _stored_compare(stored, view)),
            window=arguments.get("window"),
            show=arguments.get("show"),
            title=title,
            run=run,
        )
        patch = _patch(drawn, stored)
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
    if drawn is None:
        written = await run.write({"intent": patch, **handle})
    else:
        drawn, written = await _write_drawn(
            drawn, run, lambda chart: {"intent": _patch(chart, stored), **handle}
        )
        patch, note = _patch(drawn, stored), drawn.note
    lead = f"chart: patched {', '.join(sorted(patch))} of {component_id}."
    return run.answer(f"{lead} {note}".strip(), written, component=handle)


def _patch(drawn: _Drawn, stored: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of `drawn`'s intent a revise patches: each of `_REVISED` that differs
    from the `stored` intent, and the select when it draws other series."""
    intent = drawn.intent
    patch = {key: intent.get(key) for key in _REVISED if intent.get(key) != stored.get(key)}
    if not _same_select(stored.get("select") or {}, intent["select"]):
        # The platform puts the select a patch names in place of the stored one.
        patch["select"] = intent["select"]
    return patch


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


def _stored_compare(stored: Mapping[str, Any], view: FrameView) -> str | None:
    """The compare dimension of a stored chart: the `select` key whose value is a list,
    or, for a headline, which `decide` binds to one value of its compare
    (`harness.chart_intent.bound_select`), the key binding a dimension the frame holds
    several values of (`FrameView.plural_dims`), the StatVar included. A one-series chart
    binds no plural dimension and has none."""
    select = stored.get("select") or {}
    for key, value in select.items():
        if isinstance(value, list):
            return key
    if stored.get("type") != MEMBER["headline"]:
        return None
    plural = {d.name for d in view.plural_dims()}
    return next((key for key, value in select.items() if key in plural and value), None)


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
    against `CHART_SCHEMA`."""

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
        return as_tool_result(result, tool=CHART, accepted=list(CHART_SCHEMA["properties"]))
