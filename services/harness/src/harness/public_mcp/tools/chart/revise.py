"""`chart`'s frame view, series binding, and the reading of a `write_component` reply."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
from common.apis.components import COMPONENT_ID
from common.mcp.echoed_text import quoted_value, truncate_value
from common.mcp.meta_keys import COMPONENT_REPLY_META_KEY, RESOLVED_PAYLOAD_META_KEY
from common.reading.lists import joined
from common.reading.periods import span_words
from common.reading.role_nouns import role_nouns
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY
from presentation_mcp.assembler.refusals import COMPONENT_ID_PATTERN

from harness.cards.charts.cuts import ANOTHER_MEASURE
from harness.cards.charts.facts import ChangeDropped, ChartIntent, ChartRefusal, ChartRequest
from harness.cards.charts.read_protocol import PLACEMENT_FAULT
from harness.cards.charts.revise import DERIVED_SUFFIXES
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.public_mcp.catalogue import SPEC_ID, frame_pair
from harness.public_mcp.ops.executor import OpExecutor, OpResult
from harness.public_mcp.ops.stated import PickRefusal, resolve
from harness.public_mcp.tools.chart.words import (
    ChartRefusalError,
    FrameView,
    decided_words,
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


class ChildRefusedError(Exception):
    """A call the chart made refused: `result` is its answer, a child's refusal or one a
    reader the chart shares with `run_steps` words for it
    (`harness.public_mcp.tools.steps.labels.LabelResolver`), and `argument` the chart's
    argument a child call read, `None` for none."""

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
            f"It shows the {len(cut.members)} {cut.ranking.words} {among}."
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


def decide_refused(decided: ChartRefusal, *, recipe: str, view: FrameView) -> ChartRefusalError:
    """`decide`'s refusal in the chart's words, by the rule that refused it
    (`_REFUSAL_WORDS`); a rule the table holds no words for refuses with decide's own
    code, message, fix and retry mode."""
    words = _REFUSAL_WORDS.get(decided.rule)
    if words is not None:
        return words(decided, recipe, view)
    return decided_words(decided.refusal)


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
    "ranking_unread": transient_words,
    "one_span": one_span_words,
}


def component_reply(result: OpResult) -> dict[str, Any]:
    """The payload a `write_component` or `describe_component` reply carries in `_meta`
    (`COMPONENT_REPLY_META_KEY`), empty for a refusal or a reply carrying none."""
    reply = (result.meta or {}).get(COMPONENT_REPLY_META_KEY)
    return dict(reply) if result.ok and isinstance(reply, Mapping) else {}


def stored_pair(value: Any) -> dict[str, str] | None:
    """The `{spec_id, content_version}` pair a stored intent's `frame_ref` names, `None`
    when it names none."""
    if not isinstance(value, Mapping):
        return None
    return frame_pair({key: value.get(key) for key in ("spec_id", "content_version")})


def checked_pair(value: Any, *, argument: str = "frame_ref") -> dict[str, str]:
    """`value` as the `{spec_id, content_version}` pair a result returned.

    Raises:
        ChartRefusalError: `frame_ref_incomplete` for a spec_id with no content_version,
            which would draw whichever version is newest when the chart is drawn, so the
            same call could return another chart; `frame_invalid` for anything else.
    """
    if (pair := frame_pair(value)) is not None:
        return pair
    if _spec_id_alone(value):
        raise ChartRefusalError(
            "frame_ref_incomplete",
            f"{argument} needs the content_version beside the spec_id. Call get_data "
            "with the spec_id and pass the {spec_id, content_version} pair it returns.",
            {"argument": argument, "tool": "get_data"},
        )
    raise ChartRefusalError(
        "frame_invalid",
        f"{argument} is the {{spec_id, content_version}} pair a get_data or analysis "
        "result returned.",
        {"argument": argument},
    )


def _spec_id_alone(value: Any) -> bool:
    """Whether `value` names a frame by its spec_id alone: the bare id, or a pair whose
    content_version is missing or null."""
    if isinstance(value, Mapping):
        if value.get("content_version") is not None or set(value) - {"spec_id", "content_version"}:
            return False
        value = value.get("spec_id")
    return isinstance(value, str) and SPEC_ID.match(value) is not None


def require_resolved(written: OpResult, arguments: Mapping[str, Any]) -> None:
    """Withhold a reply that stored a card but carries no resolved revision to draw it from,
    as Studio does (`harness.studio.clients.executor.McpExecutor`).

    The stored card's `component_id` goes back in `fix`, where the reply names one, which
    `describe` reads. The log names the component and the intent's frame.

    Raises:
        ChartRefusalError: `resolved_revision_unavailable`.
    """
    envelope = (written.meta or {}).get(RESOLVED_PAYLOAD_META_KEY)
    if not written.ok or (
        isinstance(envelope, dict) and isinstance(envelope.get("component"), dict)
    ):
        return
    handle = dict(component_of(written) or {})
    intent = arguments.get("intent")
    logger.warning(
        "write_component returned no resolved revision for component_id=%r, frame_ref=%r",
        handle.get("component_id"),
        intent.get("frame_ref") if isinstance(intent, Mapping) else None,
    )
    raise ChartRefusalError(
        HarnessCode.RESOLVED_REVISION_UNAVAILABLE.value, _withheld_message(handle), handle
    )


def _withheld_message(handle: Mapping[str, str]) -> str:
    """The message of a stored card withheld for want of a resolved revision, naming its
    `component_id` where `handle` holds one, since `/mcp` shows a model the message
    alone."""
    withheld = "The platform returned no resolved revision, so the chart was withheld."
    component_id = handle.get("component_id")
    if component_id is None:
        return withheld
    return (
        "The platform stored the card but returned no resolved revision, so the chart was "
        f"withheld. Its component_id is {component_id}; describe it for its values."
    )


def component_of(written: OpResult) -> dict[str, str] | None:
    """The `{component_id}` a `write_component` reply names, `None` for a refusal or a
    reply naming none, read from the payload presentation-mcp carries in `_meta`
    (`component_reply`). The write token stays out: `/mcp` hands none out."""
    component_id = component_reply(written).get("component_id")
    if isinstance(component_id, str) and (
        COMPONENT_ID_PATTERN.fullmatch(component_id) or COMPONENT_ID.fullmatch(component_id)
    ):
        return {"component_id": component_id}
    return None


def without_write_token(value: Any) -> Any:
    """`value`, a reply's `_meta` or `structuredContent`, with every `write_token` entry
    dropped at any depth (`WRITE_TOKEN_KEY`), so no `/mcp` answer carries the token of a
    chart it wrote."""
    if isinstance(value, Mapping):
        return {
            key: without_write_token(item) for key, item in value.items() if key != WRITE_TOKEN_KEY
        }
    if isinstance(value, list):
        return [without_write_token(item) for item in value]
    return value
