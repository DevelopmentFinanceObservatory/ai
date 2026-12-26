"""The words `chart` refuses a recipe in, and the frame view and refusal error they read."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from common.mcp.refusal import RetryMode
from common.reading.lists import joined
from common.reading.role_nouns import role_nouns
from common.reading.waits import wait_words

from harness.cards.charts.facts import ChartRefusal, ChartType
from harness.cards.charts.revise import DERIVED_SUFFIXES, NON_SERIES
from harness.pipeline.contracts import HarnessCode
from harness.public_mcp.ops.refusals import LISTED_MOST, retry_sentence

# Each recipe's presentation-mcp member type, one to one.
MEMBER: dict[str, ChartType] = {
    "trend": "line_chart",
    "ranked_bar": "bar_chart",
    "headline": "stat_card",
    "table": "table",
}
RECIPE_OF = {member: recipe for recipe, member in MEMBER.items()}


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
    # The `describe_frame` view as it was read, which `harness.cards.charts.intent.decide` takes.
    raw: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def parse(cls, frame: Mapping[str, str], data: Mapping[str, Any]) -> FrameView:
        """The view `data`, a `describe_frame` reply's `structuredContent`, gives of
        `frame`."""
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
            raw=dict(data),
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


# ----------------------------------------------------------------------------
# Binding and compiling


def unbound_fix(dimensions: Iterable[Dimension]) -> dict[str, Any]:
    """The `fix` of `chart_dimension_unbound`: each dimension's name mapped to its values
    when the frame lists them whole and they number at most `LISTED_MOST`, else to an
    empty list, as `unbound_sentences` states them."""
    return {"dimensions": {d.name: _whole(d) for d in dimensions}}


def _whole(dimension: Dimension) -> list[str]:
    """`dimension`'s values when a refusal names them whole, else none."""
    whole = not dimension.truncated and len(dimension.values) <= LISTED_MOST
    return list(dimension.values) if whole else []


def unbound_sentences(dimensions: Iterable[Dimension]) -> str:
    """Each dimension of `unbound_fix` in words: its count of values, and the values
    themselves where `unbound_fix` holds them."""
    return " ".join(
        f"{d.name} holds {d.total_count:,} values"
        + (f": {joined(values)}." if (values := _whole(d)) else ".")
        for d in dimensions
    )


# The members a chart past its cap draws when the call names none.
_FIRST = "the first by the frame's ranking, or the largest where it has none"


def _shown_over_cap(
    *, recipe: str, compare: str, count: int, cap: int, cuts: bool, kept: bool | None = None
) -> ChartRefusalError:
    """The refusal of a list naming `count` values of `compare`, more than `recipe`
    draws, offering a cut only where `decide` found the chart would then
    be cut (`cuts`, `harness.cards.charts.facts.ChartRefusal.cuts_without_show`). On a create
    the list is the call's `show`, and leaving it out cuts. On an in-place revise
    (`kept` not None) leaving `show` out keeps the stored list, so the cut is asked
    for by `compare` alone; a list the call did not send (`kept`) is the stored
    chart's."""
    plural = role_nouns(compare)[1]
    if kept is None:
        leave = f", or leave show out to draw {_FIRST}" if cuts else ""
        message = f"A {recipe} draws at most {cap} {plural}, and show names {count}. "
        message += f"Name fewer{leave}."
    else:
        alone = f", or send compare alone to draw {_FIRST}" if cuts else ""
        if kept:
            message = (
                f"The stored chart lists {count} {plural}, more than the {cap} a "
                f"{recipe} draws. Send show with at most {cap} of them{alone}."
            )
        else:
            message = (
                f"A {recipe} draws at most {cap} {plural}, and show names "
                f"{count}. Name fewer{alone}."
            )
    return ChartRefusalError("show_over_cap", message, {"argument": "show", "cap": cap})


# The recipe drawing each type a frame of one span draws, in `decide`'s order.
_SPAN_RECIPES = {
    "bar_chart": "ranked_bar with a compare",
    "table": "table",
    "stat_card": "headline",
}


def one_span_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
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
        f"{drawn}. Set recipe to {shown}.",
        {"argument": "recipe", "span": span, "recipes": recipes},
    )


def listed_words(
    decided: ChartRefusal, recipe: str, view: FrameView, *, kept: bool | None = None
) -> ChartRefusalError:
    if recipe == "headline":
        # A headline's list over its one series is a headline naming no one value.
        return unshown_words(decided, recipe, view)
    fix = decided.refusal.get("fix") or {}
    return _shown_over_cap(
        recipe=recipe,
        compare=str(fix.get("dimension")),
        count=int(fix.get("listed") or 0),
        cap=int(fix.get("cap") or 0),
        cuts=decided.cuts_without_show,
        kept=kept,
    )


def unshown_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    compare = str((decided.refusal.get("fix") or {}).get("dimension"))
    return ChartRefusalError(
        "headline_needs_one_series",
        f'A headline draws one series of compare "{compare}"; show one {role_nouns(compare)[0]}.',
        {"compare": compare},
    )


def unbindable_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    fix = decided.refusal.get("fix") or {}
    compare, cap = str(fix.get("dimension")), int(fix.get("cap") or 0)
    count = view.dimensions[compare].total_count if compare in view.dimensions else 0
    plural = role_nouns(compare)[1]
    return ChartRefusalError(
        "show_over_cap",
        f"The frame holds {count} {plural}, more than a {recipe} draws, and no other column "
        f"of this frame holds one value to draw them beside. Pass show with at most {cap} "
        f"{plural}.",
        {"argument": "show", "cap": cap},
    )


def moving_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    cap = int((decided.refusal.get("fix") or {}).get("cap") or 0)
    return ChartRefusalError(
        "show_over_cap",
        f"This chart's period moves with the latest data, so a list of members "
        f"ranked today would not follow it. Pass show with at most {cap} values.",
        {"argument": "show", "cap": cap},
    )


def uncovered_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    plural = view.plural_dims()
    return ChartRefusalError(
        "chart_dimension_unbound",
        "No one dimension of this frame names each of its series, so a chart of it draws "
        "none by itself. Name one as compare. " + unbound_sentences(plural),
        unbound_fix(plural),
    )


def unread_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    if decided.refusal.get("code") == HarnessCode.TRANSIENT_UNAVAILABLE:
        # The ranking went unread, which naming a compare does not mend.
        return transient_words(decided, recipe, view)
    return ChartRefusalError(
        "service_unavailable",
        "The frame's rows could not be read just now to find the series to draw. Name "
        f"compare, or wait {wait_words(READS_RETRY_S)} and repeat the call.",
        {},
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        retry_after_s=READS_RETRY_S,
    )


def transient_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    return ChartRefusalError(
        "service_unavailable",
        "The chart could not read its frame just now. "
        + retry_sentence(RetryMode.RETRY_AFTER_DELAY, READS_RETRY_S),
        {},
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        retry_after_s=READS_RETRY_S,
    )


def exhausted_words(decided: ChartRefusal, recipe: str, view: FrameView) -> ChartRefusalError:
    return ChartRefusalError(
        HarnessCode.CHART_NOT_DRAWN,
        "DFO could not place this chart on its frame. This is a fault inside DFO, not in "
        "the call's arguments: the same call meets the same fault.",
        retry_mode=RetryMode.DO_NOT_RETRY,
    )


# How long a caller waits before repeating a call whose reads ran out of time.
READS_RETRY_S = 5.0
