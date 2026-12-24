"""`chart`: draw a frame from a recipe, as a component keyed on its content.

A recipe names one presentation-mcp member type, one to one (`MEMBER`): `trend` is a
`line_chart`, `ranked_bar` a `bar_chart`, `headline` a `stat_card` and `table` a
`table`. A create with no recipe draws a frame of one period and several series as a
`ranked_bar` and any other as a `trend` (`_default_recipe`). A create reads the frame's
dimensions through `describe_frame`, binds the
dimension drawn as series (`bind`), and passes it and the call's `show` to Studio's
compiler (`harness.cards.charts.intent.decide`, `_drawn`), which binds them into the select
(`harness.cards.charts.intent.bound_select`: a compare the chart draws whole is listed whole) and
decides the rest from the frame's rows: the cut to the largest values, the window, the
order and a headline's change. Its reads run through the driver Studio shares
(`harness.cards.charts.read_protocol.decide_with_reads`, at most two). With no compare the chart
draws
the frame's one StatVar (`one_series`). The chart writes one `write_component` intent
with no `component_id`, which presentation-mcp creates under a write token derived from
the posted body (`content_keyed`, forced on every public write by
`presentation_mcp.server.PUBLIC_SHAPES`). dfo-apis replays a create whose token and body
it already holds, so the same call returns the same component at revision 1 and spends
no second card unit. With `V2_COMPONENTS_ENABLED` a frame the native route can hold is
created there under no token, with an `Idempotency-Key` derived from the body: dfo-apis
replays it to the same caller for 24 hours, and stores another component after that or for
another caller, so the tool then lists `idempotentHint` false. No answer carries the token
or the key, in its text, `_meta` or `structuredContent` (`without_write_token`), and the
chart's schema takes no `component_id` or `write_token`: a chart is changed by drawing
another.

Each recipe draws at most the series or bars the admitted release's limits allow it
(`harness.public_mcp.catalogue.recipe_caps` over `harness.cards.charts.limits.limits`),
and a table no more series than fit the release's table rows over the periods its
window draws (`harness.cards.charts.binding.chart_draws`). A `show` naming more values than that
refuses
`show_over_cap`, except on a headline, which draws one value and refuses a `show` of
several, or of none, `headline_needs_one_series`. Before the write, when the view's bound
could pass a limit, the series a select resolves to, and a table's rows, are counted
from the frame's rows as dfo-apis counts them (`harness.cards.charts.binding.count_series`,
`harness.cards.charts.binding.kept_points` on a frame keeping a selection in each period), and
a chart over a limit is cut or refused `chart_over_limit`. A chart whose rows could not
be read, and one whose window counts back from the latest on a frame that rolls, is
written as asked, and the platform's refusal of it reaches the caller. With no `show`, a
compare holding more values is cut to the largest at the period most of them hold
(`harness.cards.charts.binding.top_members`), inside a stated window, and its answer says so;
with no column of one value to bind beside it, the chart refuses `show_over_cap`, since
its select would ask for every series. A chart whose period moves with the data is not
cut: one whose window counts back from the latest, or on a frame that rolls (its
`describe_frame` view says so, or its recipe does), and whose count passes a limit,
refuses `show_over_cap` before any write, and draws once `show` names the values. A cut
of a typed role ranks by the kind or type cells of the frame's rows. A dataset frame
whose rows carry none has its own stored version read again with them, as Studio does
(`harness.cards.charts.rows.member_kinds`); a read that runs out, or that is refused
for now, refuses `service_unavailable`, to repeat. A derived frame whose rows carry
none is not cut by that role. A chart writes once, except a headline, whose change
the platform refuses, which writes twice. A cut bar chart
is drawn at the period it was cut at, inside a stated window too. A window is read at each end's own
grain, so a year holds each month or day of it (`harness.cards.charts.binding.period_inside`). A
headline states the percent change (`harness.cards.charts.revise.new_headline_change`), or on a
series in a percent unit the difference in percentage points
(`harness.cards.charts.facts.stated_change`), from the period before the one it draws, between a
stated window's ends read at the frame's grain, or, on a frame that rolls, from the period before
the latest to the latest, counted from the latest. A fixed basis of a percent change needs a
positive value at its first end; otherwise the headline states its value alone, and says why only
when that value is not positive. A chart with no compare that asks for every
series refuses `service_unavailable`, to repeat after a wait, when the frame's rows
cannot be read, and `chart_dimension_unbound` when no dimension names every series.
Each of `decide`'s refusals is worded by the rule that refused it (`_REFUSAL_WORDS`).

An answer is one text block (`harness.public_mcp.tools.chart.reply.reply_text`): its
first line names the chart's kind, its component_id and revision, and what it shows,
so a `run_steps` step line carries the handle; notes
on how the values were chosen, and a summary of the values, follow. `OpResult.expansion` names the writes a chart sent, in order:
`("write_component",)`, or `("write_component", "write_component")` for a headline
written once more without its refused change. The
`describe_frame` and `get_data` reads that bind and place it are
left out, and a `run_steps` step lists the analysis verbs alone
(`harness.public_mcp.tools.steps.run.StepResult.account`).

`chart_handler` runs it as a `run_steps` op, and `ChartTool` as the `chart` tool;
both run their child calls through an `harness.public_mcp.ops.executor.OpExecutor`. The tool
declares the MCP App view `write_component` declares (`app_meta`), and its answer
carries the write's `_meta`, where the view finds its shell, its values and its pin, so a
host that draws views draws the chart. A client that draws no view gets the chart as a
PNG after the text, from the `chart` tool; a `run_steps` step answers with text alone.

A frame whose recipe states a period against the latest data (a rolling `ops_` frame) is
drawn as Studio draws it. With a `harness.cards.rolling.cards.RollingCards` given, every write
passes `RollingCards.admit` (`_Run.write`), which writes the card on the frame of the series it
draws and refuses a title naming a period the card will move past. The window a card's frame was fetched with is
read as Studio reads it (`RollingCards.window`), only where the closed-window rule judges the
write, and a card stating a relative period on data defined to end at a stated year refuses.
When no stored object states the window, the call fails closed, to correct by stating the
window's years or by fetching the data again (`_window_unread`): `frame_unavailable` when
nothing was found, `frame_integrity_failed` when an object failed its check,
`recipe_not_found` for a derived frame dfo-apis holds no recipe of, and dfo-apis' own code
for one it did not serve (`artifact_expired`, `snapshot_not_found`, `snapshot_revoked`,
`spec_not_found`, `recipe_frozen`), which its row can replace (`Row.sends`), with
`internal_error` for any other code. An unreachable store or a slow read refuses
`service_unavailable` to repeat, and the read goes on so the retry finds its answer. The
differences from Studio are two, both in placement: a headline a chart draws asks for its
change, which a stat card Studio's `make_charts` draws does not, and `/mcp` reads a frame's recipe
to judge whether it rolls, where Studio reads the view alone (`_McpReader.rolls`).
`run_chart` starts the call's deadline before any read. Every read before the write, the
frame's view and record, the frame's recipe and its rows, ends no later than it
less `WRITE_RESERVE_S`. A read before the write still running
then refuses `service_unavailable`, to repeat after `READS_RETRY_S` (`in_time`), except
the recipe read, whose lateness leaves whether the frame rolls unknown and refuses
`rolling_replay_pending` (`harness.cards.rolling.cards.recipe_pending`); a read of the rows
that runs out leaves them unread (`within_reserve`). A frame the platform no
longer holds is rebuilt by the first `describe_frame` read of it, which the public profile
asks to rebuild, and the chart reads it once (`ReadOnce`), so the rebuild is not asked for
again; a rebuild that loses the frame again refuses as the read does. A rolling frame whose
latest period is not yet worked out refuses `rolling_replay_pending`, which
`harness.public_mcp.ops.refusals.PUBLIC_REFUSALS` words for `/mcp`.

Before any child call, the chart refuses with its own code what presentation-mcp would
refuse in its own words (`_check_ids`): a `frame_ref` naming a spec_id with no
content_version, `frame_ref_incomplete`, since it would draw whichever version is newest; and any other
`frame_ref` `catalogue.frame_pair` does not admit, `frame_invalid`. A
`show` naming no value refuses `show_empty`, and an empty `title` `title_empty`. A
`show` that names a value no select can name (empty, or over 200 characters) refuses
`show_not_in_frame`. A `show` value the frame does not hold is read as a label, as a
`run_steps` step reads one (`harness.public_mcp.tools.steps.labels.LabelResolver`):
the one value whose label it is replaces it, and a label of two values refuses
`entity_label_ambiguous`. A value that is neither one of the dimension's values nor any
one's label refuses `show_not_in_frame`, and a label read that fails
`service_unavailable`. A dimension the frame's view lists only in part is read whole
first; one no read lists whole sends the value as given. A value `show` repeats is drawn once
(`harness.cards.charts.facts.ChartRequest`), and a list of more values than the recipe draws
refuses `show_over_cap`, each before the write.

A refusal of a child call is the chart's own (`harness.public_mcp.ops.answers.public_refusal`):
it names `chart`, the tool or the `run_steps` op, and its arguments, with `fix.argument`
the chart argument whose value the child refused, where one did. A write the platform
refuses `schema_invalid` is read against the intent it sent (`_Run.sent`): a pointer
at a value the call's arguments set refuses `request_invalid`, names that argument
(`_sent`), and keeps the platform's retry mode. Any other pointer, at a value DFO derived
or into the card the platform built, refuses `internal_error`, not to retry, as DFO's
fault. The `chart` tool's refusal says when the write it sent was stored or may have been,
and what a repeated call does then (`_Run.stored_note`).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

from analysis_mcp.derive.left_out import left_out_text
from common.apis.components import COMPONENT_ID, VERSION_ID
from common.apis.derive import DerivedWarning
from common.materialisation.records.record_verdict import (
    RecordVerdict,
    Verdict,
    frame_verdict,
    lookups_for_call,
)
from common.materialisation.stores.holder import stored_derivation
from common.mcp.echoed_text import truncate_value
from common.mcp.meta_keys import COMPONENT_REPLY_META_KEY, RESOLVED_PAYLOAD_META_KEY
from common.mcp.refusal import RetryMode
from common.mcp.tool_annotations import STORES_NEW_PUBLIC_COPIES, STORES_PUBLIC_COPIES
from common.mcp.warning_audience import for_model, stated_warnings, warning_code
from common.reading.lists import joined
from common.reading.role_nouns import role_nouns
from common.service.call_limit import CallDeadline, current_call_deadline, use_call_deadline
from fastmcp.tools.base import Tool, ToolResult
from mcp.types import ImageContent, TextContent
from presentation_mcp.assembler.contract import FRAME_NOTE_KEY
from presentation_mcp.projection.card_facts import Caveat, card_facts, model_caveats
from presentation_mcp.server import app_meta
from presentation_mcp.settings import settings as presentation_settings
from presentation_mcp.tools import ViewSupport, current_view_support
from pydantic import PrivateAttr

from harness.cards.charts import limits as model_facing_limits
from harness.cards.charts.binding import frame_span
from harness.cards.charts.facts import (
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    Order,
    Placement,
)
from harness.cards.charts.intent import window_of
from harness.cards.charts.read_protocol import decide_with_reads
from harness.cards.charts.revise import (
    change_refused,
    new_headline_change,
    pointer_root,
    stored_compare,
)
from harness.cards.charts.rows import (
    KindAsk,
    KindsUnread,
    PlacementFacts,
    PlacementQuery,
    frame_reads_once,
    kinds_known,
    member_kinds,
    placement_facts,
    reads_kinds,
)
from harness.cards.rolling.cards import (
    WINDOW_RETRY_S,
    AdmittedWrite,
    CardWithheld,
    DrawnPeriods,
    RollingCards,
    WindowUnread,
    drawn_period_window,
    recipe_pending,
    resolved_basis,
)
from harness.public_mcp.catalogue import (
    CHART,
    CHART_DESCRIPTION,
    MAYBE_STORED,
    MAYBE_STORED_FINAL,
    NATIVE_CHART_DESCRIPTION,
    STORED,
    Catalogue,
    chart_schema,
    frame_pair,
)
from harness.public_mcp.ops.answers import (
    REFUSING_VERDICTS,
    as_tool_result,
    public_refusal,
    record_refusal,
    refused_op,
)
from harness.public_mcp.ops.executor import OpExecutor, OpHandler, OpResult, OpWarning
from harness.public_mcp.ops.refusals import (
    CHART_WINDOW,
    LISTED_MOST,
    WINDOW_UNREAD_CODES,
    ChildRefusal,
    narrowed,
)
from harness.public_mcp.tools.chart.readers import (
    WRITE,
    ReadOnce,
    in_time,
    reads_out_of_time,
    retry_after,
    withheld,
    within_reserve,
)
from harness.public_mcp.tools.chart.reply import reply_text
from harness.public_mcp.tools.chart.revise import (
    ChildRefusedError,
    Drawn,
    bind,
    check_window,
    checked_pair,
    component_of,
    component_reply,
    decide_refused,
    frame_view,
    intent_of,
    named_by_select,
    note,
    one_series,
    placed_or_fault,
    require_resolved,
    stored_pair,
    without_write_token,
)
from harness.public_mcp.tools.chart.words import (
    MEMBER,
    READS_RETRY_S,
    ChartRefusalError,
    FrameView,
)
from harness.public_mcp.tools.steps.labels import (
    UNMATCHED,
    LabelResolver,
    ReadLabels,
    graph_labels,
)
from harness.public_mcp.tools.steps.run import (
    DEFAULT_DEADLINE_S,
    PRE_WRITE_CODES,
    CatalogueSource,
    argument_problems,
)

logger = logging.getLogger(__name__)

DEFAULT_RECIPE = "trend"
# The most characters of a component's own warning `chart` states. The sentence names the
# places it concerns before it says what is wrong with them, so a shorter cap can cut that.
_COMPONENT_DETAIL_CHARS = 500
# The chart argument that can set each top-level key of a `write_component` intent, and
# whether the value a write sends is the one that argument, as the call gave it, set
# (`_sent`). `order` and `change` are DFO's alone.
_SET_BY: dict[str, tuple[str, Callable[[Any, Any], bool]]] = {
    "type": ("recipe", lambda sent, given: MEMBER.get(given) == sent),
    "frame_ref": ("frame_ref", lambda sent, given: frame_pair(given) == stored_pair(sent)),
    "select": ("show", lambda sent, given: True),
    "window": ("window", lambda sent, given: True),
    "title": ("title", lambda sent, given: sent == given),
}


def _sent(intent: Mapping[str, Any], arguments: Mapping[str, Any]) -> dict[str, str]:
    """The keys of `intent`, as a write sends it, whose value the call's `arguments` set,
    each with the argument that set it (`_SET_BY`). A key DFO set, such as a select it
    picked with no `show` or a derived `order`, is left out."""
    sent = {}
    for key, value in intent.items():
        argument, set_by = _SET_BY.get(key, (None, None))
        if argument is None or set_by is None:
            continue
        given = arguments.get(argument)
        if given is not None and set_by(value, given):
            sent[key] = argument
    return sent


# The child calls that bind a chart, which its expansion leaves out.
_READS = frozenset({"describe_frame"})


# ----------------------------------------------------------------------------
# Running


def answer_text(
    result: OpResult,
    *,
    views: ViewSupport,
    component: Mapping[str, str] | None = None,
    image: bool = False,
    notes: tuple[str, ...] = (),
    step: bool = False,
) -> str:
    """The text `chart` answers a successful child `result` with (`reply.reply_text`),
    built from the resolved revision and the reply payload its `_meta` carries, and the
    payload's `frame_note` (`FRAME_NOTE_KEY`), the version of a frame presentation-mcp
    built again in place of the one asked for. `component` is the handle to name when
    the payload names none."""
    body = component_reply(result)
    envelope = (result.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
    envelope = envelope if isinstance(envelope, Mapping) else None
    revision = body.get("revision")
    if not isinstance(revision, int) and envelope is not None:
        revision = envelope.get("revision")
    component_id = body.get("component_id") or (component or {}).get("component_id")
    frame_note = body.get(FRAME_NOTE_KEY)
    if isinstance(component_id, str) and COMPONENT_ID.fullmatch(component_id):
        notes = (*notes, *_native_notes(body))
    notes = (*notes, *(w.detail or w.code for w in component_warnings(result.meta)))
    return reply_text(
        envelope=envelope,
        views=views,
        component_id=component_id if isinstance(component_id, str) else None,
        revision=revision if isinstance(revision, int) else None,
        image=image,
        notes=notes,
        step=step,
        frame_note=frame_note if isinstance(frame_note, str) else None,
    )


def _native_notes(body: Mapping[str, Any]) -> tuple[str, ...]:
    notes = []
    if body.get("tokenless") is True:
        notes.append("To change this chart, call chart again: it draws a new one.")
    warnings = body.get("warnings")
    if not isinstance(warnings, list):
        return tuple(notes)
    for warning in warnings:
        if not isinstance(warning, Mapping) or warning.get("code") != "not_kept":
            continue
        params = warning.get("params")
        expires = params.get("expires_at") if isinstance(params, Mapping) else None
        version = params.get("version") if isinstance(params, Mapping) else None
        if isinstance(version, str) and VERSION_ID.fullmatch(version) and isinstance(expires, str):
            notes.append(f"Version {version} expires at {truncate_value(expires)}.")
    return tuple(notes)


@dataclass
class _Run:
    """The child calls one chart sends."""

    executor: OpExecutor
    # Whether the chart runs as a `run_steps` step, whose answer is text alone.
    step: bool = False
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
    # The reply to the last write sent, `None` before any write.
    written: OpResult | None = None
    # How the labels of a dimension's values are read, for a `show` naming one by label.
    read_labels: ReadLabels = graph_labels

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool not in _READS:
            self.expansion.append(tool)
        if tool == WRITE:
            self.sent = _sent(arguments.get("intent") or {}, self.arguments)
        result = await self.executor.call(tool, arguments)
        if tool == WRITE:
            self.written = result
        return result

    def stored_note(self, refusal: Mapping[str, Any]) -> str | None:
        """What `refusal`, the call's answer, says of the chart the call may have stored:
        `STORED` after a write that succeeded, `MAYBE_STORED` after one refused with a code
        other than those answered before a write is stored (`PRE_WRITE_CODES`), such as a
        lost reply's, or `MAYBE_STORED_FINAL` where `refusal` asks for no repeat. `None`
        with no write sent or stored, for `component_stored_unread`, whose own row says it,
        and for a `run_steps` step, whose entry says it (`StepResult.may_have_written`)."""
        if self.step or self.written is None:
            return None
        if self.written.ok:
            return STORED
        if self.written.code in PRE_WRITE_CODES | {"component_stored_unread"}:
            return None
        final = refusal.get("retry_mode") == RetryMode.DO_NOT_RETRY
        return MAYBE_STORED_FINAL if final else MAYBE_STORED

    async def write(self, arguments: Mapping[str, Any]) -> OpResult:
        """Send the `write_component` call `arguments` after the rules for a card whose
        period follows the latest data (`RollingCards.admit`), when `rolling` is set.

        Raises:
            ChildRefusedError: A rule withheld the card (`withheld`), `describe_frame`
                refused the frame a rule reads the view of, or the window a rule reads
                could not be read (`_window_unread`).
            _RecordRefusedError: The record of the frame whose window a rule reads
                refuses, as the chart refuses a record it reads before the write.
        """
        written = await self._written(arguments)
        require_resolved(written, arguments)
        return written

    async def _written(self, arguments: Mapping[str, Any]) -> OpResult:
        """The reply to the `write_component` call `arguments`, sent through the rules for a
        card whose period follows the latest data when `rolling` is set."""
        rolling = self.rolling
        if rolling is None:
            return await self.call(WRITE, arguments)
        sent: list[OpResult] = []

        async def send(admitted: AdmittedWrite) -> OpResult:
            sent.append(await self.call(WRITE, admitted.args))
            return sent[-1]

        try:
            return await rolling.written(
                arguments,
                read_view=self._view_of,
                read_stored=_no_stored,
                send=send,
                drawn=_drawn_periods,
            )
        except WindowUnread as unread:
            raise _window_unread(unread) from unread
        except CardWithheld as card_withheld:
            # A card refused after its write stays stored, as the refusal says
            # (`stored_note`): a call with another title draws another chart.
            refused = withheld(card_withheld)
            assert refused.child is not None
            raise ChildRefusedError(refused, argument=refused.child.argument) from card_withheld

    async def _view_of(self, frame: Mapping[str, Any]) -> dict[str, Any] | None:
        """The `describe_frame` view of `frame`, its reply's `structuredContent`, `None`
        for a reply carrying none.

        Raises:
            ChildRefusedError: `describe_frame` refused.
        """
        read = await self.executor.call("describe_frame", {"frame_ref": dict(frame)})
        if not read.ok:
            raise ChildRefusedError(read, argument="frame_ref")
        view = read.structured_content
        return dict(view) if isinstance(view, Mapping) else None

    async def answer(
        self,
        result: OpResult,
        *,
        component: Mapping[str, str] | None = None,
        notes: tuple[str, ...] = (),
    ) -> OpResult:
        """The chart's answer, or `result`'s refusal as the chart's own.

        A success answers with one text block (`reply.reply_text`) built from the
        resolved revision `result`'s `_meta` carries, for the client the request came
        from (`presentation_mcp.tools.current_view_support`), then the chart's PNG where
        `write_component` attached one, except on a `run_steps` step, whose answer is
        text. `notes` say how the values were chosen. `result`'s `_meta` passes
        through without the write token (`without_write_token`), since `chart` declares
        the view `write_component` does (`app_meta`) and the view reads its shell, its
        values and its pin there; so does `structuredContent`, which presentation-mcp
        leaves empty (`presentation_mcp.tools.SHELL_IN_STRUCTURED_CONTENT`). The caveats
        of the card it wrote are its warnings (`card_warnings`), then the component's
        own (`component_warnings`), in the words an analysis answer gives them
        (`in_readers_words`), and `component` is the
        handle of the component it wrote."""
        if not result.ok:
            return self.child_refused(result)
        result = dataclasses.replace(result, meta=await in_readers_words(result.meta))
        images = [] if self.step else [b for b in result.content if isinstance(b, ImageContent)]
        text = answer_text(
            result,
            views=current_view_support(),
            component=component,
            image=bool(images),
            notes=notes,
            step=self.step,
        )
        return OpResult(
            op=CHART,
            content=[TextContent(type="text", text=text), *images],
            meta=without_write_token(result.meta),
            structured_content=without_write_token(result.structured_content),
            expansion=tuple(self.expansion),
            warnings=(*card_warnings(result.meta), *component_warnings(result.meta)),
            component=component,
        )

    def child_refused(self, result: OpResult, *, argument: str | None = None) -> OpResult:
        """`result`, a child call's refusal, as the chart's own, concerning its
        `argument` when one is named. A write's refusal is read against the intent it
        sent (`sent`), so one pointing into that intent names the argument that set it."""
        child = result.child
        sent = self.sent if child is not None and child.tool == WRITE else None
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
        child = narrowed(WRITE, envelope, upstream_code=None)
        return ChildRefusedError(OpResult(op=WRITE, content=[], child=child))
    if (verdict := _RECORD_REFUSALS.get(code)) is not None and frame is not None:
        return _RecordRefusedError(record_refusal(CHART, frame, RecordVerdict(verdict=verdict)))
    if code not in WINDOW_UNREAD_CODES | {
        "frame_unavailable",
        "frame_integrity_failed",
        "recipe_not_found",
    }:
        logger.error("dfo-apis did not serve %s: unknown code %r", frame, code)
        child = narrowed(
            WRITE,
            {"code": "internal_error", "retry_mode": RetryMode.DO_NOT_RETRY.value, "fix": {}},
            upstream_code=None,
        )
        return ChildRefusedError(OpResult(op=WRITE, content=[], child=child))
    envelope = {"code": code, "retry_mode": RetryMode.CORRECT_AND_RETRY.value, "fix": {}}
    child = narrowed(CHART_WINDOW, envelope, upstream_code=None)
    return ChildRefusedError(OpResult(op=WRITE, content=[], child=child), argument="window")


def _drawn_periods(written: OpResult) -> DrawnPeriods | None:
    """The periods the platform drew of the card `written` stored, which its title is held
    to (`RollingCards.written`): the resolved window of its fact summary, and the title and
    the `change.basis` labels of its resolved payload. `None` for a refused write."""
    if not written.ok:
        return None
    body = component_reply(written)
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


async def _no_stored(component_id: str) -> dict[str, Any] | None:
    """The stored-component read `RollingCards` makes only for a revise, a write naming
    a `component_id`, which `chart` never sends: every chart it writes is a create."""
    raise AssertionError(f"chart sent a revise of {component_id!r}")


async def run_chart(
    arguments: Mapping[str, Any],
    executor: OpExecutor,
    *,
    step: bool = False,
    rolling: RollingCards | None = None,
    deadline_s: float = DEFAULT_DEADLINE_S,
    read_labels: ReadLabels = graph_labels,
) -> OpResult:
    """Create the chart `arguments` describe.

    `step` marks a `run_steps` chart step, whose answer is text alone.
    `rolling`, when set, holds every write to the rules for a card whose period follows
    the latest data. A call with no deadline runs under `deadline_s`.
    `read_labels` reads the labels a `show` value is matched against (`_shown`).
    """
    run = _Run(
        executor=executor if rolling is None else ReadOnce(executor),
        step=step,
        rolling=rolling,
        arguments=arguments,
        read_labels=read_labels,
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
            result = await _create(arguments, checked_pair(arguments.get("frame_ref")), run)
        except ChartRefusalError as refusal:
            result = run.refused(refusal)
        except ChildRefusedError as refused:
            result = run.child_refused(refused.result, argument=refused.argument)
        except _RecordRefusedError as refused:
            result = dataclasses.replace(refused.result, expansion=tuple(run.expansion))
    if result.refusal is not None and (stored := run.stored_note(result.refusal)) is not None:
        refusal = {**result.refusal, "message": f"{result.refusal['message']} {stored}"}
        result = dataclasses.replace(result, refusal=refusal)
    return result


def _check_ids(arguments: Mapping[str, Any]) -> None:
    """Refuse, before any child call, a frame that is no `{spec_id, content_version}`
    pair a result returned (`checked_pair`), as `frame_ref` or as `show`.

    Raises:
        ChartRefusalError: The first such argument.
    """
    checked_pair(arguments.get("frame_ref"))
    if isinstance(arguments.get("show"), Mapping):
        checked_pair(arguments["show"], argument="show")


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
    `_meta` carries the resolved revision of (`RESOLVED_PAYLOAD_META_KEY`) that a model
    reads (`model_caveats`), each its warning code, else its kind, as the code and its
    sentence, capped, as the detail: the caveats the reply's summary lists. None for a
    reply that carries no revision, or one in a shape presentation-mcp's projection cannot
    read, which presentation-mcp logs as it answers."""
    return tuple(
        OpWarning(code=caveat.code or caveat.kind, detail=truncate_value(caveat.detail))
        for caveat in _card_caveats(meta)
    )


def _card_caveats(meta: Mapping[str, Any] | None) -> tuple[Caveat, ...]:
    """The caveats `card_warnings` states, their sentences whole."""
    envelope = (meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
    if not isinstance(envelope, Mapping):
        return ()
    try:
        return model_caveats(card_facts(envelope))
    except (KeyError, TypeError, ValueError, AttributeError):
        return ()


async def in_readers_words(meta: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """A write reply's `_meta` with the warnings of a calculated frame as the analysis answer
    words them, both the component's own and the card's.

    dfo-apis writes a warning of a calculation for the author of its definition, whose inputs
    and steps it names. The sentence a reader gets is stored with the frame, beside the values
    the warning states (`common.materialisation.stores.holder.stored_derivation`). Where the
    store holds no such frame, the sentence is written from those values alone
    (`analysis_mcp.derive.left_out.left_out_text`), and a warning it has no words for stays."""
    body = (meta or {}).get(COMPONENT_REPLY_META_KEY)
    if meta is None or not isinstance(body, Mapping):
        return meta
    if not (own := stated_warnings(body.get("warnings"))):
        return meta
    envelope = meta.get(RESOLVED_PAYLOAD_META_KEY)
    provenance = envelope.get("provenance") if isinstance(envelope, Mapping) else None
    kept = await _stored_sentences(provenance)
    said: dict[tuple[Any, Any], str] = {}
    worded = []
    for warning in own:
        code, detail, params = (warning.get(name) for name in ("code", "detail", "params"))
        params = params if isinstance(params, Mapping) else {}
        if stored := kept.get(_stated(warning)):
            sentence = stored.pop(0)
        else:
            unworded = DerivedWarning(
                code=str(code),
                severity=None,
                detail=detail,
                params=params,
                inputs=tuple(map(str, warning.get("inputs") or ())),
            )
            sentence = left_out_text(unworded, words=None)
        if sentence:
            said[code, detail] = sentence
        worded.append({**warning, "detail": sentence} if sentence else warning)
    changed = {**meta, COMPONENT_REPLY_META_KEY: {**body, "warnings": worded}}
    if isinstance(envelope, Mapping) and isinstance(provenance, Mapping):
        card = [
            {**warning, "detail": said.get(key, warning.get("detail"))}
            if (key := (warning.get("code"), warning.get("detail"))) in said
            else warning
            for warning in stated_warnings(provenance.get("warnings"))
        ]
        if card:
            changed[RESOLVED_PAYLOAD_META_KEY] = {
                **envelope,
                "provenance": {**provenance, "warnings": card},
            }
    return changed


async def _stored_sentences(provenance: object) -> dict[tuple[str, str], list[str]]:
    """The sentences stored for the warnings of the frame a card draws, in the warnings' order,
    by what each warning states (`_stated`). Empty for a card that names no frame."""
    inputs = provenance.get("inputs") if isinstance(provenance, Mapping) else None
    pair = stored_pair(inputs[0]) if isinstance(inputs, list) and inputs else None
    if pair is None:
        return {}
    derivation = await stored_derivation(**pair, logger=logger)
    sentences: dict[tuple[str, str], list[str]] = {}
    for warning in stated_warnings(derivation.get("warnings")):
        sentences.setdefault(_stated(warning), []).append(str(warning.get("detail") or ""))
    return sentences


def _stated(warning: Mapping[str, Any]) -> tuple[str, str]:
    """What `warning` states, whatever its words: its code and its values."""
    return str(warning.get("code")), json.dumps(warning.get("params") or {}, sort_keys=True)


def component_warnings(meta: Mapping[str, Any] | None) -> tuple[OpWarning, ...]:
    """The warnings of the component itself, as a write or describe reply's `_meta`
    carries it (`COMPONENT_REPLY_META_KEY`), that a model reads (`for_model`), each
    detail capped at `_COMPONENT_DETAIL_CHARS`. Left out: a warning the card gives in the
    same words, one with no words under a code the card gives, and `not_kept`, which
    `_native_notes` words."""
    body = (meta or {}).get(COMPONENT_REPLY_META_KEY)
    if not isinstance(body, Mapping):
        return ()
    card = _card_caveats(meta)
    stated: set[tuple[str, str | None]] = {
        (caveat.code or caveat.kind, said) for caveat in card for said in (caveat.detail, None)
    }
    warnings = []
    for warning in for_model(stated_warnings(body.get("warnings"))):
        code, detail = warning_code(warning), warning.get("detail")
        said = detail if isinstance(detail, str) and detail else None
        if code and code != "not_kept" and (code, said) not in stated:
            stated |= {(code, said), (code, None)}
            text = None if said is None else truncate_value(said, limit=_COMPONENT_DETAIL_CHARS)
            warnings.append(OpWarning(code=code, detail=text))
    return tuple(warnings)


async def _create(arguments: Mapping[str, Any], frame: Mapping[str, str], run: _Run) -> OpResult:
    """Bind, pick the values to draw, compile and write. A frame whose record read
    refuses refuses before any child call (`_frame_refused`)."""
    if (refused := await _frame_refused(frame, run)) is not None:
        return refused
    view = await _held_view(frame, run)
    recipe = arguments.get("recipe") or _default_recipe(view)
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


def _default_recipe(view: FrameView) -> str:
    """The recipe a create with none draws `view` in: `ranked_bar` for a frame of one
    period and more than one series, as a ranking is, else `DEFAULT_RECIPE`."""
    one_period = view.coverage is not None and view.coverage[0] == view.coverage[1]
    several = (view.series_count or 0) > 1 or bool(view.plural_dims())
    return "ranked_bar" if one_period and several else DEFAULT_RECIPE


async def _held_view(frame: Mapping[str, str], run: _Run) -> FrameView:
    """The view of `frame`, refused `frame_empty` when it holds no rows.

    Raises:
        ChartRefusalError: `frame_empty`.
    """
    view = await in_time(frame_view(frame, run.executor, argument="frame_ref"))
    if view.series_count == 0:
        raise ChartRefusalError(
            "frame_empty",
            f"The frame {frame.get('spec_id')}, {frame.get('content_version')} holds 0 "
            "series, so there is nothing to draw. An operation that matched nothing "
            "returns an empty frame. Chart a frame that holds rows.",
            {"frame_ref": dict(frame), "series_count": 0},
        )
    return view


async def _write_new(
    drawn: Drawn, *, recipe: str, run: _Run, notes: tuple[str, ...] = ()
) -> OpResult:
    """Write `drawn` as a component keyed on its content and answer with its handle,
    `notes` and its own note. A headline whose change the platform refuses
    (`harness.cards.charts.revise.change_refused`) is written once more without it
    (`Drawn.unchanged_intent`), as Studio's `make_charts` writes it."""
    try:
        written = await run.write({"intent": drawn.intent})
        refusal = written.child
    except ChildRefusedError as refused:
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
    return await run.answer(
        written,
        component=component_of(written),
        notes=(*notes, drawn.note),
    )


async def _drawn(
    view: FrameView,
    *,
    recipe: str,
    compare: str | None,
    window: Mapping[str, Any] | None,
    show: Any,
    title: str | None,
    run: _Run,
) -> Drawn:
    """The intent a create of `recipe` draws of the frame `view` describes (`Drawn`).

    `window` and `show` are the call's. The select bound from the compare and `show`,
    the cut to the largest values, the window, the order and a headline's change are
    decided as Studio decides them (`harness.cards.charts.intent.decide`), from the frame's
    rows (`_decided`)."""
    bound = bind(view, recipe=recipe, compare=compare)
    listed = None if bound is None else await _shown(view, bound, show=show, run=run)
    request = ChartRequest(
        type=MEMBER[recipe],
        select=one_series(view) if bound is None else {},
        compare=bound,
        show=None if listed is None else tuple(listed),
        window=None if window is None else dict(window),
        order=Order("descending") if recipe == "ranked_bar" and bound is not None else None,
    )
    return await _drawn_of(request, view, recipe=recipe, title=title, run=run)


async def _drawn_of(
    request: ChartRequest,
    view: FrameView,
    *,
    recipe: str,
    title: str | None,
    run: _Run,
) -> Drawn:
    """The intent `request` draws of the frame `view` describes, decided from the
    frame's rows (`_decided`), a headline asking for the default change
    (`harness.cards.charts.revise.new_headline_change`)."""
    check_window(request.window)
    if recipe == "headline":
        request = dataclasses.replace(request, change=new_headline_change(None))
    facts = ChartFacts(
        rolls=True if view.rolling else (False if run.rolling is None else None),
        # Else asked for only when a rule needs it (`_McpReader.reads_kinds`).
        reads_kinds=kinds_known(view.frame, view.raw),
    )
    decided = await placed_or_fault(_decided(request, view, facts, run), view=view)
    if isinstance(decided, ChartRefusal):
        raise decide_refused(decided, recipe=recipe, view=view)
    assert decided is not None  # decide gives every request a card or a refusal
    # A chart whose select leaves its series unbound is cut by the dimension its
    # written select lists.
    named = request.compare or stored_compare(
        {"type": request.type, "select": decided.select}, view.raw
    )
    unchanged = dataclasses.replace(decided, change=None, window=decided.unchanged_window)
    return Drawn(
        intent=intent_of(request, view, decided, title=title),
        unchanged_intent=(
            None if decided.change is None else intent_of(request, view, unchanged, title=title)
        ),
        compare=request.compare,
        note=note(
            decided,
            compare=named,
            span=frame_span(view.raw),
            window_named=True,
        ),
        asked_change=decided.asked_change,
        change_dropped=decided.change_dropped,
        span=frame_span(view.raw),
    )


def _refuses_change(drawn: Drawn, refusal: ChildRefusal | None) -> bool:
    """Whether `refusal`, of the write of `drawn`, refuses the change `drawn` asked
    for, so it is written once more without it (`harness.cards.charts.revise.change_refused`)."""
    return (
        refusal is not None
        and refusal.tool == WRITE
        and drawn.unchanged_intent is not None
        and change_refused(
            code=refusal.code,
            pointer_root=pointer_root(refusal.diagnostics.get("pointer")),
            window=drawn.intent.get("window"),
        )
    )


def whole_list(values: Sequence[str]) -> bool:
    """Whether a refusal names `values` whole: at most `LISTED_MOST` of them. A longer
    list is stated as its count."""
    return len(values) <= LISTED_MOST


def _not_in_frame(missing: Sequence[str], held: Sequence[str], compare: str) -> str:
    """The message of a `show` naming `missing`, values of `compare` the frame lacks:
    the missing ones by name when there are at most 3, else their count, then the
    frame's own values when they are a whole list (`whole_list`), else their count."""
    singular, plural = role_nouns(compare)
    names = [truncate_value(value) for value in missing]
    if len(names) == 1:
        absent = f"The frame holds no {singular} {names[0]}."
    elif len(names) <= 3:
        absent = f"The frame holds none of the {plural} {joined(names)}."
    else:
        absent = f"{len(names):,} of the {plural} show names are not in the frame."
    holds = (
        f"It holds {joined(list(held))}."
        if whole_list(held)
        else f"It holds {len(held):,} {plural}; describe the frame for them."
    )
    return f"{absent} Name in show only {plural} the frame holds. {holds}"


async def _listed(view: FrameView, compare: str, values: list[str], run: _Run) -> list[str]:
    """`values` with each the frame does not hold of `compare` replaced by the value
    whose label it is (`LabelResolver`), read against the view's listing when it is whole.

    Raises:
        ChartRefusalError: a value neither among the dimension's values nor any one's
            label.
        ChildRefusedError: a label two values hold, a label read that failed, or
            `describe_frame`'s refusal of the read of the dimension's values.
    """
    dim = view.dimensions[compare]
    held = set(dim.values)
    if all(value in held for value in values):
        return values
    resolver = LabelResolver(CHART, run.executor, run.read_labels)
    if not dim.truncated:
        resolver.hold(view.frame, compare, dim.values)
    resolved: list[str] = []
    missing: list[str] = []
    for value in values:
        if value in held:
            resolved.append(value)
            continue
        found = await in_time(resolver.value(view.frame, compare, value))
        if isinstance(found, OpResult):
            if found.code != UNMATCHED:
                raise ChildRefusedError(found, argument="frame_ref")
            missing.append(value)
            continue
        resolved.append(found)
    if missing:
        listing = await resolver.listing(view.frame, compare) or tuple(dim.values)
        raise ChartRefusalError(
            "show_not_in_frame",
            _not_in_frame(missing, listing, compare),
            {"argument": "show"} | ({"values": list(listing)} if whole_list(listing) else {}),
        )
    return resolved


async def _shown(view: FrameView, compare: str, *, show: Any, run: _Run) -> list[str] | None:
    """The values of `compare` the call's `show` names: a list, each value one the
    frame holds or the label of one (`_listed`), or a ranked frame's values of it;
    `None` for no `show`. Each must be one a select can name (`named_by_select`).

    Raises:
        ChartRefusalError: `show` names a value no select can name, or one neither the
            frame's full listing nor any listed value's label holds; a frame with no
            `compare` column; or neither a list nor a frame.
        ChildRefusedError: a value's label could not be matched to one value
            (`_listed`), or `describe_frame` refused the frame `show` names.
    """
    if isinstance(show, list):
        if not show:
            raise ChartRefusalError(
                "show_empty",
                f"show names no value of {compare}. Name at least one, or leave show out.",
                {"argument": "show"},
            )
        values = named_by_select([str(v) for v in show], compare)
        return await _listed(view, compare, values, run)
    if isinstance(show, dict):
        ranked = await in_time(
            frame_view(checked_pair(show, argument="show"), run.executor, argument="show")
        )
        if compare not in ranked.dimensions:
            raise ChartRefusalError(
                "show_frame_lacks_compare",
                f"The show frame has no {compare} column. Its columns are "
                f"{joined(list(ranked.dimensions))}.",
                {"columns": list(ranked.dimensions)},
            )
        if not (members := list(ranked.dimensions[compare].values)):
            raise ChartRefusalError(
                "show_empty",
                f"The show frame holds no value of {compare}. Pass a frame that lists some, "
                "or leave show out.",
                {"argument": "show"},
            )
        return named_by_select(members, compare)
    if show is not None:
        raise ChartRefusalError(
            "show_invalid",
            "show lists the values of compare to draw, such as the members a ranked result lists.",
            {"argument": "show"},
        )
    return None


async def _decided(
    request: ChartRequest,
    view: FrameView,
    facts: ChartFacts,
    run: _Run,
) -> ChartIntent | ChartRefusal | None:
    """`decide` of `request` on the frame `view` describes, its reads run by the
    driver Studio's `make_charts` shares (`harness.cards.charts.read_protocol.decide_with_reads`)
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
    (`harness.cards.charts.rows.placement_facts`), run no later than the call's deadline less
    `WRITE_RESERVE_S`, so the write keeps its time, a read that runs out, fails or is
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
        (`harness.cards.charts.rows.reads_kinds`), read no later than the call's deadline less
        `WRITE_RESERVE_S` (`in_time`).

        Raises:
            ChartRefusalError: `service_unavailable`, to repeat, for a read still
                running then.
        """
        return await in_time(reads_kinds(self.view.frame, self.view.raw))

    async def rolls(self) -> bool:
        """Whether the frame rolls: its view says so, or `RollingCards.frame` finds
        that its recipe does, read no later than the call's deadline less
        `WRITE_RESERVE_S` (`in_time`). A recipe read still running then leaves
        whether the frame rolls unknown, as a retryable read does, and refuses
        `rolling_replay_pending` (`harness.cards.rolling.cards.recipe_pending`).

        Raises:
            ChildRefusedError: Whether the frame rolls is not known yet.
        """
        rolling = self.run.rolling
        if self.view.rolling or rolling is None:
            return self.view.rolling
        frame = dict(self.view.frame)
        try:
            late = functools.partial(recipe_pending, frame)
            return (await in_time(rolling.frame(frame), late=late)) is not None
        except CardWithheld as card_withheld:
            refused = withheld(card_withheld)
            assert refused.child is not None
            raise ChildRefusedError(refused, argument=refused.child.argument) from card_withheld

    @property
    def refusals(self) -> tuple[type[Exception], ...]:
        return (ChartRefusalError, ChildRefusedError)

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None:
        return await within_reserve(placement_facts(self.frame, query))

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None:
        """The members' kinds of a dataset frame whose rows carry none, its own
        retrieval minted again with them through `get_data`
        (`harness.cards.charts.rows.member_kinds`), read no later than the call's deadline less
        `WRITE_RESERVE_S` (`in_time`). A `get_data` call already sent when the time
        runs out goes on to its end, since the read is shielded; a read still waiting
        on the frame's mint record then sends none, since the call's record reads end
        with it (`common.materialisation.records.record_verdict.lookups_for_call`).

        Raises:
            ChartRefusalError: `service_unavailable`, to repeat, when the read runs out
                of time or fails for now (`harness.cards.charts.rows.KindsUnread`), after the
                wait a `get_data` refusal states, else `READS_RETRY_S`.
        """
        read = functools.partial(_served_pairs, self.run)
        try:
            return await in_time(member_kinds(self.frame, read))
        except KindsUnread as unread:
            logger.warning("chart: the kinds of %s were not read: %s", self.frame, unread)
            raise reads_out_of_time(unread.retry_after_s or READS_RETRY_S) from None


async def _served_pairs(run: _Run, ask: KindAsk) -> list[dict[str, Any]] | None:
    """The store pair of the frame a kinds read's call `ask` served
    (`harness.cards.charts.rows.KindRead`), None when the call was refused for good.

    Raises:
        KindsUnread: The read was refused for now, such as a version still building
            or no slot free, with the wait it states (`retry_after`).
    """
    arguments = ask.arguments
    read = await run.executor.call(ask.tool, arguments)
    if (retry_after_s := retry_after(read)) is not None:
        raise KindsUnread(
            f"{ask.tool} refused the kinds read {arguments} for now", retry_after_s=retry_after_s
        )
    served = frame_pair((read.structured_content or {}).get("frame_ref")) if read.ok else None
    if served is None:
        logger.warning("chart: the kind read of %s was refused", arguments)
        return None
    return [served]


async def _frame_refused(frame: Mapping[str, str], run: _Run) -> OpResult | None:
    """The chart's refusal of the `spec_` frame `frame` whose mint record read refuses
    (`common.materialisation.records.record_verdict.frame_verdict`, read once per frame), as the macros refuse
    it (`harness.public_mcp.ops.answers.record_refusal`); `None` for any other frame or verdict.
    The verdict is read once per call, no later than the call's deadline less
    `WRITE_RESERVE_S` (`in_time`)."""
    if not frame["spec_id"].startswith("spec_"):
        return None
    pair = (frame["spec_id"], frame["content_version"])
    if pair not in run.verdicts:
        run.verdicts[pair] = await in_time(frame_verdict(*pair, logger=logger))
    read = run.verdicts[pair]
    if read.verdict not in REFUSING_VERDICTS:
        return None
    return dataclasses.replace(record_refusal(CHART, frame, read), expansion=tuple(run.expansion))


# ----------------------------------------------------------------------------
# The op and the tool


def chart_handler(
    *,
    rolling: RollingCards | None = None,
    deadline_s: float = DEFAULT_DEADLINE_S,
) -> OpHandler:
    """The handler of a `chart` step, holding its writes to `rolling`'s rules when given,
    under a deadline of `deadline_s` when the call has none. A step answers with the
    chart's text alone (`run_chart`'s `step`), since a `run_steps` answer carries
    text."""

    async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        return await run_chart(
            arguments,
            executor,
            step=True,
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
        release's limits (`harness.cards.charts.limits.limits`), which raises
        `RuntimeError` when no release is admitted."""
        native = presentation_settings().v2_components_enabled
        annotations = STORES_NEW_PUBLIC_COPIES if native else STORES_PUBLIC_COPIES
        tool = cls(
            name=CHART,
            title="Chart a frame",
            description=NATIVE_CHART_DESCRIPTION if native else CHART_DESCRIPTION,
            parameters=(
                schema if schema is not None else chart_schema(model_facing_limits.limits())
            ),
            annotations=annotations.model_copy(update={"title": "Chart a frame"}),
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
