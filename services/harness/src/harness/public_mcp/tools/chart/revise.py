"""`chart`'s frame view, series binding and the reading of a stored chart that a revision starts from."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
from common.mcp.echoed_text import quoted_value, truncate_value
from common.mcp.meta_keys import COMPONENT_REPLY_META_KEY, RESOLVED_PAYLOAD_META_KEY
from common.mcp.refusal import RetryMode
from common.reading.lists import joined
from common.reading.periods import span_words
from common.reading.role_nouns import role_nouns
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY
from presentation_mcp.assembler.refusals import COMPONENT_ID_PATTERN, WRITE_TOKEN_PATTERN

from harness.cards.charts.binding import ANOTHER_MEASURE
from harness.cards.charts.facts import ChangeDropped, ChartIntent, ChartRefusal, ChartRequest
from harness.cards.charts.intent import window_of
from harness.cards.charts.read_protocol import PLACEMENT_FAULT
from harness.cards.charts.revise import CLEARED, DERIVED_SUFFIXES, Edit, Named
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.public_mcp.catalogue import frame_pair
from harness.public_mcp.ops.executor import OpExecutor, OpResult
from harness.public_mcp.ops.stated import PickRefusal, resolve
from harness.public_mcp.tools.chart.words import (
    MEMBER,
    ChartRefusalError,
    FrameView,
    exhausted_words,
    listed_words,
    moving_words,
    one_span_words,
    transient_words,
    unbindable_words,
    unbound_fix,
    unbound_sentences,
    uncovered_words,
    unread_words,
    unshown_words,
)

logger = logging.getLogger(__name__)

# Words for the period axis, which no column names.
_TIME_WORDS = frozenset({"time_period", "time", "period", "periods", "year", "years", "date"})
# The most values of a dimension a refusal lists.
LISTED_VALUES = 10
# The longest value a chart's select names, the write grammar's bound on a select value
# (`intent.v0.json`, 1 to 200 characters). A value outside it fails the platform's schema
# check, which the chart reads as DFO's fault, so `_shown` refuses it as the caller's.
_SELECT_VALUE_CHARS = 200
RECREATED = {
    "frame": "a revise cannot change a chart's frame_ref",
    "type": "a revise cannot change a chart's type",
}


class ChildRefusedError(Exception):
    """A child call the chart sent refused: `result` is its answer, and `argument` the
    chart's argument the call read, `None` for none."""

    def __init__(self, result: OpResult, *, argument: str | None = None) -> None:
        super().__init__(result.code)
        self.result = result
        self.argument = argument


async def frame_view(
    frame: Mapping[str, str], executor: OpExecutor, *, argument: str | None = None
) -> FrameView:
    """The view `describe_frame` gives of `frame`, which the chart's `argument` names,
    `None` for a frame no argument names, such as a ranked one.

    Raises:
        ChildRefusedError: `describe_frame` refused.
        ChartRefusalError: `describe_frame` answered in a shape it cannot read.
    """
    read = await executor.call("describe_frame", {"frame_ref": dict(frame)})
    if not read.ok:
        raise ChildRefusedError(read, argument=argument)
    try:
        return FrameView.parse(frame, read.structured_content or {})
    except (KeyError, TypeError, ValueError, IndexError):
        pass
    raise ChartRefusalError(
        "frame_unreadable",
        f"The frame {frame.get('spec_id')}, {frame.get('content_version')} could not be "
        "read. Pass a frame a get_data or analysis result returned.",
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
        f"{quoted_value(word)} names no column of this frame. Its columns are {joined(columns)}.",
        {"columns": columns},
    )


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
            "A chart draws one dimension as its series. Narrow each other one with filter, "
            "or chart it as compare. " + unbound_sentences(unbound),
            unbound_fix(unbound),
        )
    return compare


def one_series(view: FrameView) -> dict[str, Any]:
    """The select of a chart naming no compare: the frame's one StatVar, else `{}`,
    which asks `harness.cards.charts.intent.decide` for every series."""
    stat_var = view.dimensions.get("stat_var")
    return {"stat_var": stat_var.values[0]} if stat_var and stat_var.values else {}


def check_window(window: Mapping[str, Any] | None) -> None:
    """Refuse a window end counted from the latest whose offset is no whole number.

    Raises:
        ChartRefusalError: `window_invalid`.
    """
    for end in (window or {}).values():
        if not (isinstance(end, Mapping) and end.get("anchor") == "latest"):
            continue
        offset = end.get("offset", 0)
        if not isinstance(offset, int) or isinstance(offset, bool):
            # Quoted as the caller sent it, a string in quotes (`quoted_value`) and any
            # other value as JSON, each capped; `fix` holds what the message states.
            if isinstance(offset, str):
                sent = quoted_value(offset)
                stated = sent[1:-1]
            else:
                sent = stated = truncate_value(json.dumps(offset))
            raise ChartRefusalError(
                "window_invalid",
                f"A window's offset counts whole years back from the latest; {sent} is "
                'not one. Send an integer such as -1, or a year such as "2020".',
                {
                    "argument": "window",
                    "offset": offset if stated in (offset, json.dumps(offset)) else stated,
                },
            )


@dataclass(frozen=True, kw_only=True)
class Drawn:
    """What a chart draws: the `write_component` `intent`, the `compare` it binds, the
    `note` on how its values were chosen, and the change it asked for, in the
    derivation the series' unit states it in (`asked_change`,
    `harness.cards.charts.facts.ChartIntent.asked_change`), with why `decide` dropped it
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


def intent_of(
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


async def placed_or_fault(
    deciding: Awaitable[ChartIntent | ChartRefusal | None], *, view: FrameView
) -> ChartIntent | ChartRefusal | None:
    """What `deciding` gives, or for a fault raised placing the chart, logged with its
    trace, the refusal `placement_fault`, which the table words `chart_not_drawn`, not
    to repeat, as Studio's `make_charts` refuses that chart alone. A fault a later
    attempt may not meet (`_TRANSIENT`), memory running short included, is
    `placement_transient`, worded `service_unavailable`, to repeat after a wait."""
    try:
        return await deciding
    except (ChartRefusalError, ChildRefusedError):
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


def note(
    decided: ChartIntent,
    *,
    compare: str | None,
    span: str | None,
    window_named: bool,
) -> str:
    """How a chart's values were chosen, when that is not every value it was asked for:
    a cut names which members it kept (`harness.cards.charts.cuts.Ranking`), how many of
    how many it drew, by the role noun of the dimension it cut
    (`common.reading.role_nouns.role_nouns`), and the period it ranked them at, and a
    headline whose change was dropped for a value that is not positive says so; any
    other dropped change is DFO's own default left out, as the caller asked for none. A
    window left out on a frame of the one `span` (`ChartIntent.window_dropped`) is said
    after it, only when the call named that window (`window_named`; a revise's stored
    one is no call's)."""
    dropped = decided.window_dropped is not None and window_named
    lead = ""
    if decided.cut is not None:
        cut = decided.cut
        plural = role_nouns(compare)[1]
        among = f"of the {cut.holding} {plural} with a value in {cut.period}"
        lead = (
            f"It shows the {len(cut.members)} {cut.ranking} {among}."
            if cut.by_own_value
            else f"It shows {len(cut.members)} {among}, {ANOTHER_MEASURE}."
        )
    elif decided.change_dropped == "not_positive":
        lead = (
            "It shows the value with no change: the data holds no positive value at the "
            "period it would be compared against."
        )
    if not dropped:
        return lead
    start, _, end = (span or "").partition("/")
    left_out = (
        f"The data holds the one period {span_words(start, end or start)}, so the window "
        "was left out."
    )
    return f"{lead} {left_out}".strip()


def named_by_select(values: list[str], compare: str) -> list[str]:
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


def decide_refused(
    decided: ChartRefusal, *, recipe: str, view: FrameView, kept: bool | None = None
) -> ChartRefusalError:
    """`decide`'s refusal in the chart's words, by the rule that refused it
    (`_REFUSAL_WORDS`); a rule the table holds no words for refuses with decide's own
    code, message, fix and retry mode. A list over the cap on an in-place revise
    (`kept` not None) is worded as a revise (`_shown_over_cap`)."""
    if decided.rule == "listed_over_cap" and kept is not None and recipe != "headline":
        return listed_words(decided, recipe, view, kept=kept)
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


# `decide`'s refusals in the chart's words, by the rule that refused
# (`harness.cards.charts.facts.RefusalRule`), from the facts the refusal carries: a list over
# the cap as `show_over_cap`, offering to leave `show` out only where `decide` found a cut
# would follow (`ChartRefusal.cuts_without_show`); a moving chart over the cap, and a
# compare past it with nothing to bind beside it, as `show_over_cap`, naming `show`; a
# headline naming no one value as `headline_needs_one_series`; an empty select no select
# names every series of as `chart_dimension_unbound`, with `fix.dimensions` mapping each
# plural dimension to its first values as `bind` gives it; an empty select whose rows
# could not be read as `service_unavailable`, to repeat after `words.READS_RETRY_S`; a decision
# past its reads as `chart_not_drawn`, not to repeat; a type a frame of one span cannot
# draw as `frame_holds_one_span`, naming `recipe` and the recipes that draw it. A shape
# the platform refuses (`select_shape`) keeps decide's own words, as does a window a
# frame of one span holds nothing of, which names `window`.
_REFUSAL_WORDS: dict[str, Callable[[ChartRefusal, str, FrameView], ChartRefusalError]] = {
    "headline_unshown": unshown_words,
    "compare_unbindable": unbindable_words,
    "reads_exhausted": exhausted_words,
    "placement_fault": exhausted_words,
    "placement_transient": transient_words,
    "listed_over_cap": listed_words,
    "moving_over_cap": moving_words,
    "no_covering_select": uncovered_words,
    "rows_unread": unread_words,
    "one_span": one_span_words,
}


def edit_of(
    arguments: Mapping[str, Any], stored: Mapping[str, Any], *, recipe: str, new_frame: bool
) -> Edit:
    """The `harness.cards.charts.revise.Edit` a revise's `arguments` name of the `stored` intent,
    read before any frame: a type only when `recipe`'s differs from the stored one, the
    call's compare and raw `show`, and its window (`_window_edit`). `/mcp` names no
    order: `_bound_edit` gives a chart drawn anew its own."""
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
    any other, set, its null ends dropped (`harness.cards.charts.intent.window_of`)."""
    if window is None:
        return None
    return window_of(window) or CLEARED


def component_reply(result: OpResult) -> dict[str, Any]:
    """The payload a `write_component` or `describe_component` reply carries in `_meta`
    (`COMPONENT_REPLY_META_KEY`), empty for a refusal or a reply carrying none."""
    reply = (result.meta or {}).get(COMPONENT_REPLY_META_KEY)
    return dict(reply) if result.ok and isinstance(reply, Mapping) else {}


def stored_revision(read: OpResult) -> int | None:
    """The revision a `describe_component` reply names."""
    revision = component_reply(read).get("revision")
    return revision if isinstance(revision, int) else None


def stored_body(read: OpResult) -> dict[str, Any] | None:
    """The body a `describe_component` reply carries, holding the stored intent."""
    body = component_reply(read)
    return body if isinstance(body.get("stored_intent"), dict) else None


def stored_intent(read: OpResult) -> dict[str, Any] | None:
    """The stored intent a `describe_component` reply carries."""
    body = stored_body(read)
    return body["stored_intent"] if body is not None else None


def stored_pair(value: Any) -> dict[str, str] | None:
    """The `{spec_id, content_version}` pair a stored intent's `frame_ref` names, `None`
    when it names none."""
    if not isinstance(value, Mapping):
        return None
    return frame_pair({key: value.get(key) for key in ("spec_id", "content_version")})


def checked_pair(value: Any, *, argument: str = "frame_ref") -> dict[str, str]:
    if (pair := frame_pair(value)) is None:
        raise ChartRefusalError(
            "frame_invalid",
            f"{argument} is the {{spec_id, content_version}} pair a get_data or analysis "
            "result returned.",
            {"argument": argument},
        )
    return pair


def require_resolved(written: OpResult, arguments: Mapping[str, Any]) -> None:
    """Withhold a reply that stored a card but carries no resolved revision to draw it from,
    as Studio does (`harness.studio.clients.executor.McpExecutor`).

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
    handle = dict(component_of(written) or {})
    for key in ("component_id", "write_token"):
        if key not in handle and arguments.get(key):
            handle[key] = str(arguments[key])
    intent = arguments.get("intent")
    logger.warning(
        "write_component returned no resolved revision for component_id=%r, frame_ref=%r",
        handle.get("component_id"),
        intent.get("frame_ref") if isinstance(intent, Mapping) else None,
    )
    if "component_id" not in handle:
        # A token with no component revises nothing.
        handle = {}
    raise ChartRefusalError(
        HarnessCode.RESOLVED_REVISION_UNAVAILABLE, _withheld_message(handle), handle
    )


def require_shown(read: OpResult, component_id: str) -> None:
    """Refuse the show of a stored chart whose `describe_component` reply carries no
    resolved revision to draw it from. The call that was refused is the only one that
    shows a stored chart, so the refusal names none and says repeating it will not help.

    Raises:
        ChartRefusalError: `resolved_revision_unavailable`, not to be retried.
    """
    envelope = (read.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
    if not read.ok or (isinstance(envelope, dict) and isinstance(envelope.get("component"), dict)):
        return
    logger.warning("describe_component returned no resolved revision for %r", component_id)
    raise ChartRefusalError(
        HarnessCode.RESOLVED_REVISION_UNAVAILABLE,
        f"The platform could not resolve the stored chart {component_id}, so it cannot be "
        "shown, and calling chart again with it will not help.",
        {"component_id": component_id},
        retry_mode=RetryMode.DO_NOT_RETRY,
    )


def _withheld_message(handle: Mapping[str, str]) -> str:
    """The message of a stored card withheld for want of a resolved revision, naming the
    handles in `handle` that the caller revises it with, since `/mcp` shows a model the
    message alone. A token is named with the instruction to keep it out of replies, as
    a create's first line names it (`harness.public_mcp.tools.chart.reply.TOKEN_CLAUSE`)."""
    withheld = "The platform returned no resolved revision, so the chart was withheld."
    component_id, token = handle.get("component_id"), handle.get("write_token")
    if component_id is None:
        return withheld
    stored = (
        "The platform stored the card but returned no resolved revision, so the chart "
        "was withheld; do not create it again."
    )
    if token is None:
        return f"{stored} Its component_id is {component_id}."
    return (
        f"{stored} To draw it, call chart with component_id={component_id} and "
        f"write_token={token} and nothing else, and keep the token out of replies."
    )


def component_of(written: OpResult) -> dict[str, str] | None:
    """The `{component_id, write_token}` a `write_component` reply names, with the keys it
    names, `None` for a refusal or a reply naming neither, read from the payload
    presentation-mcp carries in `_meta` (`component_reply`)."""
    reply = component_reply(written)
    component_id = reply.get("component_id")
    token = reply.get(WRITE_TOKEN_KEY)
    handle = {}
    if isinstance(component_id, str) and COMPONENT_ID_PATTERN.fullmatch(component_id):
        handle["component_id"] = component_id
    if isinstance(token, str) and WRITE_TOKEN_PATTERN.fullmatch(token):
        handle["write_token"] = token
    return handle or None
