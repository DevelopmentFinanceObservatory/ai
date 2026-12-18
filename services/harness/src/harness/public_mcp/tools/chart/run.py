"""`chart`: draw a frame from a recipe, or revise a chart drawn before.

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
the frame's one StatVar (`one_series`). The chart writes one `write_component` intent.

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
none is not cut by that role. A create and a revise each write once, except a headline
built new, by a create or by a revise to the headline recipe, whose change the
platform refuses, which writes twice. A cut bar chart
is drawn at the period it was cut at, inside a stated window too. A window is read at each end's own
grain, so a year holds each month or day of it (`harness.cards.charts.binding.period_inside`). A
headline built new, by a create or by a revise to the headline recipe, states the percent
change (`harness.cards.charts.revise.new_headline_change`), or on a series in a percent unit
the difference in percentage points (`harness.cards.charts.facts.stated_change`), from the
period before the one it draws, between a stated window's ends read at the frame's grain, or, on a frame that
rolls, from the period before the latest to the latest, counted from the latest. A revise
of a headline keeps the change stored, its basis worked out again over a new window, on
another frame drawn under any window but the stored one, or over a frame whose coverage
may not hold a period the stored chart states
(`harness.cards.charts.revise.frame_moves_periods`), and
adds none to a headline stored without one (`harness.cards.charts.revise.revised_change`), as
Studio's Edit Card does. A revise of a headline on a series in a percent unit states
the difference in place of a stored percent change: `decide` judges the unit by the rows it
reads, else by the frame's view (`harness.cards.charts.facts.series_unit`), and a stored
change kept over rows that went unread keeps that derivation
(`harness.cards.charts.revise.revise_patch`). A revise naming nothing the chart draws, such as
a title alone, reads no frame, so it judges the unit by the unit the stored select
names, else by the one series the stored chart's `fact_summary` lists, and leaves the
change as stored when neither names one
(`harness.cards.charts.facts.stored_stated_change`), as Studio's Edit Card does. A fixed basis of a
percent change needs a positive value at its first end; otherwise the headline states its
value alone, and says why only when that value is not positive. A chart with no compare that asks for every
series refuses `service_unavailable`, to repeat after a wait, when the frame's rows
cannot be read, and `chart_dimension_unbound` when no dimension names every series.
Each of `decide`'s refusals is worded by the rule that refused it (`_REFUSAL_WORDS`).

The `/mcp` parent keeps no chart state, so any instance can serve a revise. A revise reads
the stored component through `describe_component` and works from its stored intent: the
call is an edit of it (`harness.cards.charts.revise.Edit`), and
`harness.cards.charts.revise.revised_request` states what the chart draws. In place, a revise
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
  members that came out different (`harness.cards.charts.revise.revise_patch`), each whole,
  since the platform puts each top-level member a patch names in place of the stored
  one. A stored member the chart does not write, such as a `scale`, is left as it is,
  and so is a headline's change when only an unread row kept it from being checked.
- A new `frame_ref`, or a recipe whose type differs from the stored one, cannot be
  patched: `write_component` takes neither in a revise. The chart creates a new
  component from the call, keeping only the stored compare and title: a window or show
  the call does not send is worked out as on a create. The answer names the new
  component_id and write_token and says the old one is unchanged.

An answer is one text block (`harness.public_mcp.tools.chart.reply.reply_text`): its
first line names the chart's kind, its component_id and revision, a create's
write_token, and what it shows, so a `run_steps` step line carries the handles; notes
on how the values were chosen, and a summary of the values, follow. `OpResult.expansion` names the writes a chart sent, in order:
`("write_component",)`, or `("write_component", "write_component")` for a headline
written once more without its refused change. The
`describe_frame`, `describe_component` and `get_data` reads that bind and place it are
left out, and a `run_steps` step lists the analysis verbs alone
(`harness.public_mcp.tools.steps.run.StepResult.account`).

`chart_handler` runs it as a `run_steps` op, and `ChartTool` as the `chart` tool;
both run their child calls through an `harness.public_mcp.ops.executor.OpExecutor`. The tool
declares the MCP App view `write_component` declares (`app_meta`), and its answer
carries the write's `_meta`, where the view finds its shell, its values and its pin, so a
host that draws views draws the chart. A client that draws no view gets the chart as a
PNG after the text, from the `chart` tool; a `run_steps` step answers with text alone.

A frame whose recipe states a period against the latest data (a rolling `ops_` frame) is
drawn as Studio draws it. With a `harness.cards.rolling.cards.RollingCards` given, every write, a
create's and a revise's patch, passes `RollingCards.admit` (`_Run.write`), which writes the
card on the frame of the series it draws and refuses a title naming a period the card will
move past. A revise's stored intent is read through the `describe_component` the revise has
already sent (`ReadOnce`, `stored_body`). The window a card's frame was fetched with is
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
so the revise names another frame than the card's and creates a new component, saying so.
The second and third are in placement: a headline a create draws asks for its change,
which a stat card Studio's `make_charts` draws does not, and `/mcp` reads a frame's recipe
to judge whether it rolls, where Studio reads the view alone (`_McpReader.rolls`).
`run_chart` starts the call's deadline before any read. Every read before the write, the
frame's view and record, a stored chart, the frame's recipe and its rows, ends no later than it
less `WRITE_RESERVE_S`,
and the rules wait on a replay no later than that. A read before the write still running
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
refuse in its own words (`_check_ids`): a `frame_ref` `catalogue.frame_pair` does not
admit, and a `component_id` or `write_token` outside presentation-mcp's patterns. A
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
at a value the call's arguments set names that argument (`_sent`) and keeps the
platform's retry mode, and any other pointer, at a value DFO derived or into the card
the platform built, refuses `do_not_retry` as DFO's fault.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

from common.apis.components import COMPONENT_ID, VERSION_ID
from common.materialisation.records.record_verdict import (
    RecordVerdict,
    Verdict,
    frame_verdict,
    lookups_for_call,
)
from common.mcp.echoed_text import fenced_value, truncate_value
from common.mcp.meta_keys import RESOLVED_PAYLOAD_META_KEY
from common.mcp.refusal import RetryMode
from common.reading.lists import joined
from common.reading.role_nouns import role_nouns
from common.service.call_limit import CallDeadline, current_call_deadline, use_call_deadline
from fastmcp.tools.base import Tool, ToolResult
from mcp.types import ImageContent, TextContent, ToolAnnotations
from presentation_mcp.assembler.contract import FRAME_NOTE_KEY
from presentation_mcp.assembler.refusals import COMPONENT_ID_PATTERN, WRITE_TOKEN_PATTERN
from presentation_mcp.projection.card_facts import card_facts, model_caveats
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
    stored_stated_change,
)
from harness.cards.charts.intent import window_of
from harness.cards.charts.read_protocol import decide_with_reads
from harness.cards.charts.revise import (
    CLEARED,
    Edit,
    Named,
    change_refused,
    frame_moves_periods,
    members_order,
    new_headline_change,
    pointer_root,
    revise_patch,
    revised_change,
    revised_request,
    same_select,
    shown_select,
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
    DESCRIBE_COMPONENT,
    WRITE,
    WRITE_RESERVE_S,
    ReadOnce,
    in_time,
    reads_out_of_time,
    retry_after,
    withheld,
    within_reserve,
)
from harness.public_mcp.tools.chart.reply import Action, reply_text
from harness.public_mcp.tools.chart.revise import (
    RECREATED,
    ChildRefusedError,
    Drawn,
    bind,
    check_window,
    checked_pair,
    component_of,
    component_reply,
    decide_refused,
    edit_of,
    frame_view,
    intent_of,
    named_by_select,
    note,
    one_series,
    placed_or_fault,
    require_resolved,
    require_shown,
    stored_body,
    stored_intent,
    stored_pair,
    stored_revision,
)
from harness.public_mcp.tools.chart.words import (
    MEMBER,
    READS_RETRY_S,
    RECIPE_OF,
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
    CatalogueSource,
    argument_problems,
)

logger = logging.getLogger(__name__)

DEFAULT_RECIPE = "trend"
# The chart argument that can set each top-level key of a `write_component` intent, and
# whether the value a write sends is the one that argument, as the call gave it, set
# (`_sent`). `order` and `change` are DFO's alone.
_SET_BY: dict[str, tuple[str, Callable[[Any, Any], bool]]] = {
    "type": ("recipe", lambda sent, given: MEMBER.get(given) == sent),
    # A card on a rolling frame may be written on its replay, a frame DFO picked.
    "frame_ref": ("frame_ref", lambda sent, given: frame_pair(given) == stored_pair(sent)),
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


# The child calls that bind a chart, which its expansion leaves out.
_READS = frozenset({"describe_frame", "describe_component"})


# ----------------------------------------------------------------------------
# Running


def answer_text(
    result: OpResult,
    *,
    action: Action,
    views: ViewSupport,
    component: Mapping[str, str] | None = None,
    image: bool = False,
    notes: tuple[str, ...] = (),
    step: bool = False,
) -> str:
    """The text `chart` answers a successful child `result` with (`reply.reply_text`),
    built from the resolved revision and the reply payload its `_meta` carries; a create
    names its write token, and the payload's `frame_note` (`FRAME_NOTE_KEY`), the
    version of a frame presentation-mcp built again in place of the one asked for.
    `component` is the handle to name when the payload names none."""
    body = component_reply(result)
    envelope = (result.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
    envelope = envelope if isinstance(envelope, Mapping) else None
    revision = body.get("revision")
    if not isinstance(revision, int) and envelope is not None:
        revision = envelope.get("revision")
    component_id = body.get("component_id") or (component or {}).get("component_id")
    changed = body.get("changed")
    frame_note = body.get(FRAME_NOTE_KEY)
    if isinstance(component_id, str) and COMPONENT_ID.fullmatch(component_id):
        notes = (*notes, *_native_notes(body)) if action == "create" else notes
        if isinstance(changed, list):
            changed = [
                {
                    key: fenced_value(value)
                    if key in {"prior", "new"} and isinstance(value, str)
                    else value
                    for key, value in item.items()
                }
                if item.get("field") in {"title", "text"}
                else item
                for item in changed
            ]
    return reply_text(
        envelope=envelope,
        action=action,
        views=views,
        component_id=component_id if isinstance(component_id, str) else None,
        revision=revision if isinstance(revision, int) else None,
        write_token=(component_of(result) or {}).get("write_token") if action == "create" else None,
        image=image,
        notes=notes,
        changed=changed if isinstance(changed, list) else (),
        step=step,
        frame_note=frame_note if isinstance(frame_note, str) else None,
    )


def _native_notes(body: Mapping[str, Any]) -> tuple[str, ...]:
    notes = []
    if body.get("tokenless") is True:
        notes.append("This component has no owner and cannot be revised.")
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
    # How the labels of a dimension's values are read, for a `show` naming one by label.
    read_labels: ReadLabels = graph_labels

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool not in _READS:
            self.expansion.append(tool)
        if tool == WRITE:
            self.sent = _sent(arguments.get("intent") or {}, self.arguments)
        return await self.executor.call(tool, arguments)

    async def write(self, arguments: Mapping[str, Any]) -> OpResult:
        """Send the `write_component` call `arguments` after the rules for a card whose
        period follows the latest data (`RollingCards.admit`), when `rolling` is set. The
        card is written on the frame of the series it draws, which may be a replay of the
        frame the intent named.

        The rules wait on a replay no later than the call's deadline less
        `WRITE_RESERVE_S`, so what the call already spent reading counts against it.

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
        current = current_call_deadline()
        deadline = None if current is None else current.reserving(WRITE_RESERVE_S)
        sent: list[OpResult] = []

        async def send(admitted: AdmittedWrite) -> OpResult:
            sent.append(await self.call(WRITE, admitted.args))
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
        except CardWithheld as card_withheld:
            # A card refused after its write is stored. Its handle is handed back, so the
            # caller can patch the title of the card it now holds. Each key is the reply's,
            # else the call's own.
            stored: dict[str, str] = {}
            if sent:
                stored = dict(component_of(sent[-1]) or {})
                for key in ("component_id", "write_token"):
                    if key not in stored and arguments.get(key):
                        stored[key] = str(arguments[key])
            refused = withheld(card_withheld, stored=stored)
            assert refused.child is not None
            raise ChildRefusedError(refused, argument=refused.child.argument) from card_withheld

    async def _stored_of(self, component_id: str) -> dict[str, Any] | None:
        """The head revision of `component_id` as `RollingCards.admit` reads it: the
        `describe_component` body, with the revision's resolved payload under
        `resolved_payload`. `None` for a read the platform refuses."""
        read = await self.executor.call(
            DESCRIBE_COMPONENT, {"component_id": component_id, "include_projection": "none"}
        )
        body = stored_body(read) if read.ok else None
        if body is None:
            return None
        envelope = (read.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
        return {**body, "resolved_payload": envelope if isinstance(envelope, dict) else None}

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

    def answer(
        self,
        result: OpResult,
        *,
        action: Action,
        component: Mapping[str, str] | None = None,
        notes: tuple[str, ...] = (),
    ) -> OpResult:
        """The chart's answer, or `result`'s refusal as the chart's own.

        A success answers with one text block (`reply.reply_text`) built from the
        resolved revision `result`'s `_meta` carries, for the client the request came
        from (`presentation_mcp.tools.current_view_support`), then the chart's PNG where
        `write_component` attached one, except on a `run_steps` step, whose answer is
        text. A create names its write token. `notes` say how the values were chosen.
        `result`'s `_meta` passes through, since `chart` declares the view
        `write_component` does (`app_meta`) and the view reads its shell, its values and
        its pin there; so does `structuredContent`, which presentation-mcp leaves empty
        (`presentation_mcp.tools.SHELL_IN_STRUCTURED_CONTENT`). The caveats of the card
        it wrote are its warnings (`card_warnings`), and `component` is the handle of the
        component it wrote or left as it was."""
        if not result.ok:
            return self.child_refused(result)
        images = [] if self.step else [b for b in result.content if isinstance(b, ImageContent)]
        text = answer_text(
            result,
            action=action,
            views=current_view_support(),
            component=component,
            image=bool(images),
            notes=notes,
            step=self.step,
        )
        return OpResult(
            op=CHART,
            content=[TextContent(type="text", text=text), *images],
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


async def run_chart(
    arguments: Mapping[str, Any],
    executor: OpExecutor,
    *,
    step: bool = False,
    rolling: RollingCards | None = None,
    deadline_s: float = DEFAULT_DEADLINE_S,
    read_labels: ReadLabels = graph_labels,
) -> OpResult:
    """Create the chart `arguments` describe, or revise `component_id` with them.

    `step` marks a `run_steps` chart step, whose answer is text alone.
    `rolling`, when set, holds every write, a create's and a revise's, to the rules for a card
    whose period follows the latest data. A call with no deadline runs under `deadline_s`.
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
            if arguments.get("component_id"):
                result = await _revise(arguments, run)
            else:
                result = await _create(arguments, checked_pair(arguments.get("frame_ref")), run)
        except ChartRefusalError as refusal:
            result = run.refused(refusal)
        except ChildRefusedError as refused:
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
        checked_pair(arguments.get("frame_ref"))
    if isinstance(arguments.get("show"), Mapping):
        checked_pair(arguments["show"], argument="show")
    if not component_id:
        return
    if presentation_settings().v2_components_enabled and COMPONENT_ID.fullmatch(component_id):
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
    `_meta` carries the resolved revision of (`RESOLVED_PAYLOAD_META_KEY`) that a model
    reads (`model_caveats`), each its warning code, else its kind, as the code and its
    sentence, capped, as the detail: the caveats the reply's summary lists. None for a reply that carries no revision, or one
    in a shape presentation-mcp's projection cannot read, which presentation-mcp
    logs as it answers."""
    envelope = (meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
    if not isinstance(envelope, Mapping):
        return ()
    try:
        caveats = model_caveats(card_facts(envelope))
    except (KeyError, TypeError, ValueError, AttributeError):
        return ()
    return tuple(
        OpWarning(code=caveat.code or caveat.kind, detail=truncate_value(caveat.detail))
        for caveat in caveats
    )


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
    """Write `drawn` as a new component and answer with its handles, `notes` and its
    own note. A headline whose change the platform refuses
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
    return run.answer(
        written,
        action="create",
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
) -> Drawn:
    """The intent `request` draws of the frame `view` describes, decided from the
    frame's rows (`_decided`), a headline asking for `change`: on a create or a revise
    to the headline recipe the default (`harness.cards.charts.revise.new_headline_change`), and
    on any other revise, to another frame included, the stored one
    (`harness.cards.charts.revise.revised_change`), as Studio's Edit Card asks, so a headline
    stored with no change gains none; on another frame drawn under any window but the
    stored one, or on a frame whose coverage may not hold its basis or window
    (`harness.cards.charts.revise.frame_moves_periods`), its basis is worked out again.
    `kept` marks an in-place revise, True when its list is the stored one, which its
    refusal of a list over the cap words as a revise (`decide_refused`); None for a
    create. `window_named` says the call named a window, which a revise's request
    carries from the stored chart otherwise (`note`)."""
    check_window(request.window)
    if recipe == "headline":
        request = dataclasses.replace(request, change=None if change is None else dict(change))
    facts = ChartFacts(
        rolls=True if view.rolling else (False if run.rolling is None else None),
        # Else asked for only when a rule needs it (`_McpReader.reads_kinds`).
        reads_kinds=kinds_known(view.frame, view.raw),
    )
    decided = await placed_or_fault(_decided(request, view, facts, run), view=view)
    if isinstance(decided, ChartRefusal):
        raise decide_refused(decided, recipe=recipe, view=view, kept=kept)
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
            window_named=window_named,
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


def _label_refused(result: OpResult) -> ChartRefusalError:
    """The chart's refusal of a `show` value the label read refused
    (`LabelResolver.value`): its code, message, `fix`, retry mode and wait."""
    refusal = result.refusal or {}
    wait = refusal.get("retry_after_s")
    return ChartRefusalError(
        result.code or "internal_error",
        str(refusal.get("message", "")),
        dict(refusal.get("fix") or {}),
        retry_mode=RetryMode(refusal.get("retry_mode", RetryMode.DO_NOT_RETRY.value)),
        retry_after_s=float(wait) if isinstance(wait, (int, float)) else None,
    )


async def _listed(view: FrameView, compare: str, values: list[str], run: _Run) -> list[str]:
    """`values` with each the frame does not hold of `compare` replaced by the value
    whose label it is (`LabelResolver`), read against the view's listing when it is whole.

    Raises:
        ChartRefusalError: a label two values hold, a label read that failed, or a value
            neither among the dimension's values nor any one's label.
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
                raise _label_refused(found)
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
            frame's full listing nor any listed value's label holds; a label of two
            values; a label read that failed; a frame with no `compare` column; or
            neither a list nor a frame.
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


async def _revise(arguments: Mapping[str, Any], run: _Run) -> OpResult:
    """Read the stored component and patch it, or create a new one when the frame or the
    type changes. The call's arguments are an `harness.cards.charts.revise.Edit` of the stored
    intent (`edit_of`), and `harness.cards.charts.revise.revised_request` states what the
    chart draws. A revise naming nothing the chart draws, such as a new title alone,
    reads no frame and checks none; any other checks the frame first
    (`_frame_refused`)."""
    component_id = str(arguments["component_id"])
    handle = {"component_id": component_id}
    if write_token := arguments.get("write_token"):
        handle["write_token"] = str(write_token)
    read = await in_time(
        run.call("describe_component", {"component_id": component_id, "include_projection": "none"})
    )
    if not read.ok:
        return run.child_refused(read)
    stored = stored_intent(read)
    stored_recipe = RECIPE_OF.get(str(stored.get("type"))) if stored else None
    stored_frame = stored_pair(stored.get("frame_ref")) if stored else None
    if stored is None or stored_recipe is None or stored_frame is None:
        raise ChartRefusalError(
            "component_not_a_chart",
            f"{component_id} holds no chart a recipe drew; create one with frame_ref and recipe.",
            {"component_id": component_id},
        )
    frame = frame_pair(arguments.get("frame_ref")) or stored_frame
    recipe = arguments.get("recipe") or stored_recipe
    title = arguments.get("title", stored.get("title"))
    edit = edit_of(arguments, stored, recipe=recipe, new_frame=frame != stored_frame)
    creates = edit.type is not None or edit.new_frame
    drawn = None
    if edit.draws:
        if (refused := await _frame_refused(frame, run)) is not None:
            return refused
        if creates:
            view = await _held_view(frame, run)
        else:
            view = await in_time(frame_view(frame, run.executor, argument="frame_ref"))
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
        recreated = (
            f"This is a new chart, since {RECREATED[why]}; {component_id} is unchanged. "
            "Use the new component_id and write_token from here on."
        )
        return await _write_new(drawn, recipe=recipe, run=run, notes=(recreated,))
    if drawn is None:
        # Nothing the chart draws is named, so its select and window stay as stored.
        patch = {"title": title} if title != stored.get("title") else {}
        summary = (stored_body(read) or {}).get("fact_summary")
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
        # The stored chart read as a write answers: its summary, and its payload, view
        # layout and bound values, so a view draws it and can read it again by its
        # component_id and revision.
        revision = stored_revision(read)
        pinned = {} if revision is None else {"revision": revision}
        # A client that draws no views gets the stored chart as a PNG, as a create
        # attaches one; a step's answer is text, so it asks for none.
        image = {} if run.step else {"attach_image": True}
        stored_chart = await run.call(
            "describe_component", {"component_id": component_id, **pinned, **image}
        )
        require_shown(stored_chart, component_id)
        return run.answer(
            stored_chart,
            action="unchanged",
            component=handle,
            notes=("The call matches the stored chart, so nothing was written.",),
        )
    note = "" if drawn is None else drawn.note
    written = await run.write({"intent": patch, **handle})
    return run.answer(written, action="revise", component=handle, notes=(note,))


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
    (`harness.cards.charts.revise.stored_compare`), bound as a create binds it (`bind`), and
    `show` is resolved to the values it names (`_shown`). A compare that binds no
    dimension, such as the years, draws the frame's one series (`one_series`), named
    as the edit's select. In place with neither named, the stored select stands and
    nothing is bound.

    `/mcp` names no order, so every order it writes is derived. A create names the
    order a create of its members takes, largest first on a ranked bar and none on any
    other chart. In place, an edit naming other members names the order
    `harness.cards.charts.revise.members_order` gives, as Studio's Edit Card does; one whose
    `show` selects what is stored (`harness.cards.charts.revise.shown_select`), or naming no
    members, leaves the stored order to `harness.cards.charts.revise.revised_request`'s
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
            edit, select=one_series(view), compare=None, show=None, order=CLEARED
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
