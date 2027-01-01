"""`chart`: draw a frame from a recipe, as a component keyed on its content.

Studio's compiler decides the chart from the frame's rows. The same call returns the same component,
since the create's token comes from its body. The native route replays one for 24 hours to the same
caller only, so the tool then lists `idempotentHint` false.

A chart whose period moves with the data is refused over a limit and never cut. One whose rows
cannot be read is written as asked, and the platform decides. Unlike Studio, a headline asks for its
change, and the frame's recipe is read to judge whether it rolls.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

from common.apis.components import COMPONENT_ID, VERSION_ID
from common.apis.frame_reference import OPS_ID, certified_saved_frame
from common.materialisation.records.record_verdict import (
    RecordVerdict,
    frame_verdict,
    lookups_for_call,
)
from common.mcp.echoed_text import capped_text, truncate_value
from common.mcp.meta_keys import COMPONENT_REPLY_META_KEY, RESOLVED_PAYLOAD_META_KEY
from common.mcp.refusal import RetryMode
from common.mcp.tool_annotations import STORES_NEW_PUBLIC_COPIES
from common.mcp.warning_audience import for_model, stated_warnings, warning_code
from common.mcp.warning_text import model_detail
from common.reading.lists import joined
from common.reading.role_nouns import role_nouns
from common.service.call_limit import CallDeadline, current_call_deadline, use_call_deadline
from fastmcp.tools.base import Tool, ToolResult
from mcp.types import ImageContent, TextContent
from presentation_mcp.assembler.contract import FRAME_NOTE_KEY
from presentation_mcp.projection.card_facts import Caveat, card_facts, model_caveats
from presentation_mcp.server import app_meta
from presentation_mcp.tools import ViewSupport, current_view_support
from pydantic import PrivateAttr

from harness.cards.charts import limits as model_facing_limits
from harness.cards.charts.binding import frame_span
from harness.cards.charts.cuts import RankedMembers, cut_title
from harness.cards.charts.facts import (
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    Placement,
)
from harness.cards.charts.intent import window_of
from harness.cards.charts.read_protocol import decide_with_reads
from harness.cards.charts.revise import (
    BAR_ORDER,
    change_refused,
    new_headline_change,
    stored_compare,
)
from harness.cards.charts.rows import (
    FrameUnread,
    KindAsk,
    KindsUnread,
    PlacementFacts,
    PlacementQuery,
    frame_ranking,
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
# The sentence names its places before it says what is wrong with them, so a shorter cap can cut
# that.
_COMPONENT_DETAIL_CHARS = 500

_READS = frozenset({"describe_frame"})


def answer_text(
    result: OpResult,
    *,
    views: ViewSupport,
    component: Mapping[str, str] | None = None,
    image: bool = False,
    notes: tuple[str, ...] = (),
    step: bool = False,
) -> str:
    """The text `chart` answers a successful child `result` with.

    `component` is the handle to name when the payload names none.
    """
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
    executor: OpExecutor
    step: bool = False
    expansion: list[str] = dataclasses.field(default_factory=list)
    verdicts: dict[tuple[str, str], RecordVerdict] = dataclasses.field(default_factory=dict)

    # The rules for a card whose period follows the latest data, `None` to write as sent.
    rolling: RollingCards | None = None
    written: OpResult | None = None
    read_labels: ReadLabels = graph_labels

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool not in _READS:
            self.expansion.append(tool)
        result = await self.executor.call(tool, arguments)
        if tool == WRITE:
            self.written = result
        return result

    def stored_note(self, refusal: Mapping[str, Any]) -> str | None:
        """What `refusal` says of the chart the call may have stored, `None` when it stored none.

        Also `None` for `component_stored_unread`, whose row says it, and for a `run_steps` step,
        whose entry says it. A code outside `PRE_WRITE_CODES`, such as a lost reply's, leaves the
        outcome unknown.
        """
        if self.step or self.written is None:
            return None
        if self.written.ok:
            return STORED
        if self.written.code in PRE_WRITE_CODES | {"component_stored_unread"}:
            return None
        final = refusal.get("retry_mode") == RetryMode.DO_NOT_RETRY
        return MAYBE_STORED_FINAL if final else MAYBE_STORED

    async def write(self, arguments: Mapping[str, Any]) -> OpResult:
        """Send the `write_component` call, held to the rolling rules when they are set.

        Raises:
            ChildRefusedError: A rule withheld the card, or a read a rule makes was refused.
            _RecordRefusedError: The mint record of the frame whose window a rule reads refuses.
        """
        written = await self._written(arguments)
        require_resolved(written, arguments)
        return written

    async def _written(self, arguments: Mapping[str, Any]) -> OpResult:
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
                read_stored=_no_stored,
                send=send,
                drawn=_drawn_periods,
            )
        except WindowUnread as unread:
            raise _window_unread(unread) from unread
        except CardWithheld as card_withheld:
            # A card refused after its write stays stored, as the refusal says.
            refused = withheld(card_withheld)
            assert refused.child is not None
            raise ChildRefusedError(refused, argument=refused.child.argument) from card_withheld

    async def answer(
        self,
        result: OpResult,
        *,
        component: Mapping[str, str] | None = None,
        notes: tuple[str, ...] = (),
    ) -> OpResult:
        """The chart's answer, or `result`'s refusal as the chart's.

        `_meta` and `structuredContent` pass through without the write token, since the view reads
        its shell, values and pin there. A `run_steps` step answers with text alone.
        """
        if not result.ok:
            return self.child_refused(result)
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
        return dataclasses.replace(
            result, expansion=tuple(self.expansion), upstream_code=refusal.upstream_code
        )


class _RecordRefusedError(Exception):
    def __init__(self, result: OpResult) -> None:
        super().__init__(result.code)
        self.result = result


def _window_unread(unread: WindowUnread) -> Exception:
    """The refusal of a write whose frame's window is unknown or unread.

    `service_unavailable` is repeated. Every other code is corrected by stating the window's years,
    since stated years are read from the call.
    """
    code = unread.code
    if code == "service_unavailable":
        envelope = {
            "code": code,
            "retry_mode": RetryMode.RETRY_AFTER_DELAY.value,
            "retry_after_s": WINDOW_RETRY_S,
            "fix": {},
        }
        child = narrowed(WRITE, envelope, upstream_code=None)
        return ChildRefusedError(OpResult(op=WRITE, content=[], child=child))
    envelope = {"code": code, "retry_mode": RetryMode.CORRECT_AND_RETRY.value, "fix": {}}
    child = narrowed(CHART_WINDOW, envelope, upstream_code=None)
    return ChildRefusedError(OpResult(op=WRITE, content=[], child=child), argument="window")


def _drawn_periods(written: OpResult) -> DrawnPeriods | None:
    """The periods the platform drew, which the card's title is held to, `None` for a refused write."""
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
    """`RollingCards` reads a stored component only for a revise, which `chart` never sends."""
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

    `deadline_s` applies to a call with no deadline.
    """
    run = _Run(
        executor=executor if rolling is None else ReadOnce(executor),
        step=step,
        rolling=rolling,
        read_labels=read_labels,
    )
    # The deadline starts before the reads, so they count against it. A frame's rows and mint record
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
    """Refuse, before any child call, a `frame_ref` or `show` frame that is no whole pair."""
    checked_pair(arguments.get("frame_ref"))
    if isinstance(arguments.get("show"), Mapping):
        checked_pair(arguments["show"], argument="show")


def _check_title(arguments: Mapping[str, Any]) -> None:
    if arguments.get("title") == "":
        raise ChartRefusalError(
            "title_empty",
            "title names what the chart shows in 1 to 120 characters. Send words, or "
            "leave title out.",
            {"argument": "title"},
        )


def card_warnings(meta: Mapping[str, Any] | None) -> tuple[OpWarning, ...]:
    """The caveats of the written card that a model reads, each sentence capped.

    None when presentation-mcp cannot read the revision, which it logs as it answers.
    """
    return tuple(
        OpWarning(code=caveat.code or caveat.kind, detail=truncate_value(caveat.detail))
        for caveat in _card_caveats(meta)
    )


def _card_caveats(meta: Mapping[str, Any] | None) -> tuple[Caveat, ...]:
    envelope = (meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
    if not isinstance(envelope, Mapping):
        return ()
    try:
        return model_caveats(card_facts(envelope))
    except (KeyError, TypeError, ValueError, AttributeError):
        return ()


def component_warnings(meta: Mapping[str, Any] | None) -> tuple[OpWarning, ...]:
    """The component's warnings that a model reads, each capped.

    Left out are one the card already gives, and `not_kept`, which `_native_notes` words.
    """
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
            text = model_detail(warning)
            capped = None if text is None else capped_text(text, limit=_COMPONENT_DETAIL_CHARS)
            warnings.append(OpWarning(code=code, detail=capped))
    return tuple(warnings)


async def _create(arguments: Mapping[str, Any], frame: Mapping[str, str], run: _Run) -> OpResult:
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
    """`ranked_bar` for a frame of one period and several series, as a ranking is."""
    one_period = view.coverage is not None and view.coverage[0] == view.coverage[1]
    several = (view.series_count or 0) > 1 or bool(view.plural_dims())
    return "ranked_bar" if one_period and several else DEFAULT_RECIPE


async def _held_view(frame: Mapping[str, str], run: _Run) -> FrameView:
    """The view of `frame`, refused `frame_empty` when it has no rows."""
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
    """Write `drawn` and answer with its handle.

    A headline whose change the platform refuses is written once more without it, as in Studio.
    """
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
    bound = bind(view, recipe=recipe, compare=compare)
    listed = None if bound is None else await _shown(view, bound, show=show, run=run)
    request = ChartRequest(
        type=MEMBER[recipe],
        select=one_series(view) if bound is None else {},
        compare=bound,
        show=None if listed is None else tuple(listed),
        window=None if window is None else dict(window),
        order=(BAR_ORDER if recipe == "ranked_bar" and bound is not None else None),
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
    check_window(request.window)
    if recipe == "headline":
        request = dataclasses.replace(request, change=new_headline_change(None))
    facts = ChartFacts(
        rolls=True if view.rolling else (False if run.rolling is None else None),
        # Otherwise asked for only when a rule needs it.
        reads_kinds=kinds_known(view.frame, view.raw),
        follows_plan=True,
    )
    decided = await placed_or_fault(_decided(request, view, facts, run), view=view)
    if isinstance(decided, ChartRefusal):
        raise decide_refused(decided, recipe=recipe, view=view)
    assert decided is not None  # decide gives every request a card or a refusal
    # A chart whose select leaves its series unbound is cut by the dimension its written select
    # lists.
    named = request.compare or stored_compare(
        {"type": request.type, "select": decided.select}, view.raw
    )
    unchanged = dataclasses.replace(decided, change=None, window=decided.unchanged_window)
    if decided.cut is not None:
        # An untitled cut chart is named by what it compares, so that its title states the cut.
        title = cut_title(title or role_nouns(named)[1].capitalize(), decided.cut.cut).text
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
    return (
        refusal is not None
        and refusal.tool == WRITE
        and drawn.unchanged_intent is not None
        and change_refused(
            code=refusal.code,
            pointer=refusal.diagnostics.get("pointer"),
            window=drawn.intent.get("window"),
        )
    )


def whole_list(values: Sequence[str]) -> bool:
    """Whether a refusal names `values` whole. A longer list is stated as its count."""
    return len(values) <= LISTED_MOST


def _not_in_frame(missing: Sequence[str], held: Sequence[str], compare: str) -> str:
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
    """`values`, with each the frame lacks replaced by the one value whose label it is.

    Raises:
        ChartRefusalError: A value is neither held nor any value's label.
        ChildRefusedError: Two values share a label, or a read failed.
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
    """The values of `compare` the call's `show` names, by value, label or ranked frame.

    `None` for no `show`.

    Raises:
        ChartRefusalError: No select can name a value, or the frame lacks it.
        ChildRefusedError: A label matches no single value, or the `show` frame was refused.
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
    """The chart's reads of its frame for `decide`.

    A row read that runs out of time, fails or is cut short gives `None`.
    """

    view: FrameView
    run: _Run

    @property
    def frame(self) -> Mapping[str, str]:
        return self.view.frame

    async def ranking(self) -> RankedMembers | FrameUnread | None:
        """How the plan behind the frame ranks its members."""
        return await in_time(frame_ranking(self.view.frame))

    async def reads_kinds(self) -> bool:
        """Whether a cut of the frame's typed roles can read its members' kinds."""
        return await in_time(reads_kinds(self.view.frame, self.view.raw))

    async def rolls(self) -> bool:
        """Whether the frame rolls, by its view or its recipe.

        Raises:
            ChildRefusedError: It is not known yet, as when the recipe read is still running.
        """
        rolling = self.run.rolling
        if self.view.rolling or rolling is None:
            return self.view.rolling
        frame = dict(self.view.frame)
        try:
            late = functools.partial(recipe_pending, frame)
            return (await in_time(rolling.frame(frame), late=late)) is not None
        except WindowUnread as unread:
            raise _window_unread(unread) from unread
        except CardWithheld as card_withheld:
            refused = withheld(card_withheld)
            assert refused.child is not None
            raise ChildRefusedError(refused, argument=refused.child.argument) from card_withheld

    @property
    def refusals(self) -> tuple[type[Exception], ...]:
        return (ChartRefusalError, ChildRefusedError)

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None:
        dataset, version = self.frame["spec_id"], self.frame["content_version"]
        saved = certified_saved_frame(dataset, version) is not None
        pending = placement_facts(self.frame, query)
        if not saved and not OPS_ID.fullmatch(dataset):
            return await within_reserve(pending)
        read = await in_time(pending)
        if isinstance(read, FrameUnread):
            if read.passes:
                raise reads_out_of_time()
            raise ChartRefusalError(
                "frame_not_held",
                f"The saved frame {dataset}, {version} could not be read.",
                {"frame_ref": dict(self.frame)},
                upstream_code=read.upstream_code,
            )
        return read

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None:
        """The members' kinds of a dataset frame whose rows have none, read again through
        `get_data`.

        A call already sent when time runs out goes on to its end. One still waiting on the mint
        record is never sent, since the call's record reads end with it.

        Raises:
            ChartRefusalError: The read ran out of time or failed for now.
        """
        read = functools.partial(_served_pairs, self.run)
        try:
            return await in_time(member_kinds(self.frame, read))
        except KindsUnread as unread:
            logger.warning("chart: the kinds of %s were not read: %s", self.frame, unread)
            raise reads_out_of_time(unread.retry_after_s or READS_RETRY_S) from None


async def _served_pairs(run: _Run, ask: KindAsk) -> list[dict[str, Any]] | None:
    """The store pair `ask` served, `None` when it was refused for good.

    Raises:
        KindsUnread: It was refused for now, such as for a version still building.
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
    """The chart's refusal of a `spec_` frame whose mint record read refuses, else `None`."""
    if not frame["spec_id"].startswith("spec_"):
        return None
    pair = (frame["spec_id"], frame["content_version"])
    if pair not in run.verdicts:
        pending = frame_verdict(*pair, logger=logger)
        run.verdicts[pair] = await in_time(pending)
    read = run.verdicts[pair]
    if read.verdict not in REFUSING_VERDICTS or read.needs_saved_reference:
        return None
    return dataclasses.replace(record_refusal(CHART, frame, read), expansion=tuple(run.expansion))


def chart_handler(
    *,
    rolling: RollingCards | None = None,
    deadline_s: float = DEFAULT_DEADLINE_S,
) -> OpHandler:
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
    """The `chart` tool, whose arguments are checked first against the catalogue's `chart` schema."""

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
        """The tool listing `schema`, or one over the admitted release's limits.

        Raises:
            RuntimeError: `schema` is `None` and no release is admitted.
        """
        tool = cls(
            name=CHART,
            title="Chart a frame",
            description=CHART_DESCRIPTION,
            parameters=(
                schema if schema is not None else chart_schema(model_facing_limits.limits())
            ),
            annotations=STORES_NEW_PUBLIC_COPIES.model_copy(update={"title": "Chart a frame"}),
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
