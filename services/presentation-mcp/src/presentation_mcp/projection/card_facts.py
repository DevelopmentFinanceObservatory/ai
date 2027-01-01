"""The wording of units and numbers, and the facts a card shows."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal
from typing import Any, Literal

from common.mcp.warning_audience import for_model

# Wide enough to round any finite float's exact expansion to one decimal.
_EXACT = Context(prec=400)


# The unit the analysis engine writes on a relative growth: a fraction of the start value, so 0.3158
# is a rise of 31.58 per cent.
RELATIVE_CHANGE_UNIT = "RelativeChange"

# As dfo-apis labels it.
_UNIT_LABELS: Mapping[str, str] = {RELATIVE_CHANGE_UNIT: "Relative change"}

# The units whose values a difference reads in percentage points, with the places a value moves to
# read as per cent. A card's unit is dfo-apis' label, else the ref. Each ref
# `harness.cards.charts.facts.ratio_unit` states must be here, with and without `dcid:`.
_PER_CENT_KINDS: Mapping[str, int] = {
    RELATIVE_CHANGE_UNIT: 2,
    f"dcid:{RELATIVE_CHANGE_UNIT}": 2,
    "Percent": 0,
    "dcid:Percent": 0,
    "SDG_PERCENT": 0,
    "dcid:SDG_PERCENT": 0,
    "Percentage": 0,
}
_VALUE_KEEPING_OPS = frozenset({"select", "filter", "aggregate", "rank"})
_DIFFERENCE_OPS = frozenset({"compare", "growth"})


def unit_text(unit: Any) -> str:
    """A unit slot as words on one line. A constant price basis ends with its deflation basis, as ",
    donor prices".
    """
    if unit is None:
        return ""
    if isinstance(unit, str):
        return _UNIT_LABELS.get(unit) or one_line(unit)
    if "numerator" in unit:
        return f"{_unit_part_text(unit['numerator'])} per {_unit_part_text(unit['denominator'])}"
    parts = [unit.get("currency", "")]
    if unit.get("magnitude") not in (None, "units"):
        parts.append(unit["magnitude"])
    words = " ".join(part for part in parts if part)
    match unit.get("prices"), unit.get("base_year"):
        case "constant", int(year):
            prices = f"constant {year} prices"
        case "constant", _:
            prices = "constant prices"
        case "current", _:
            prices = "current prices"
        case _:
            prices = ""
    deflator = unit.get("deflation_basis")
    deflated_by = f"{deflator} prices" if prices and deflator else ""
    return ", ".join(part for part in (words, prices, deflated_by) if part)


def _unit_part_text(part: Any) -> str:
    if not isinstance(part, str) and "stat_var" in part:
        return one_line(part["label"])
    return unit_text(part)


def number_text(value: float) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return f"{value:,}"


def per_cent_text(value: float, *, places: int = 0, grouped: bool = True, decimals: int = 1) -> str:
    """`value` with its decimal point moved `places` places on its shortest decimal form, then
    rounded half away from zero. A value that rounds to zero gives an unsigned "0".
    """
    exact = Decimal(repr(float(value))).scaleb(places)
    text = f"{half_up(exact, decimals):{',' if grouped else ''}f}"
    if "." in text:
        text = text.rstrip("0").removesuffix(".")
    return "0" if text == "-0" else text


def half_up(value: Decimal, places: int) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP, context=_EXACT)


def signed_text(value: float, *, number: Callable[[float], str] = number_text) -> str:
    """No sign on a value whose written figure is zero."""
    text = number(value)
    return f"+{text}" if value > 0 and text.strip("0.,") else text


@dataclass(frozen=True)
class Reading:
    """How a card's values read: the one rule the text projection, the app view and the chart image
    share.

    `plain` values read as stored. `per_cent` values are relative growths and read as signed per
    cents, so 0.3158 is "+31.6%". `points` values are differences of two values of a per-cent kind
    and read in percentage points. `places` is how far the decimal point moves: two for a fraction,
    none for a value already in per cent.
    """

    kind: Literal["plain", "per_cent", "points"]
    places: int = 0

    def scaled(self, value: float) -> float:
        """Exact in the shortest decimal form, so 0.0115 gives 1.15."""
        if not self.places:
            return value
        return float(Decimal(repr(float(value))).scaleb(self.places))

    def rounded(self, value: float) -> float:
        """`value` as its figure reads it, as a number: in its stored scale for a per cent, and in
        points for points.
        """
        if self.kind == "plain":
            return value
        figure = Decimal(per_cent_text(value, places=self.places, grouped=False))
        return float(figure.scaleb(-self.places) if self.kind == "per_cent" else figure)

    def figure(self, value: float, *, signed: bool = False) -> str:
        """A per cent is always signed. Points are signed where `signed` asks."""
        if self.kind == "plain":
            return signed_text(value) if signed else number_text(value)
        if self.kind == "per_cent":
            return f"{signed_text(value, number=self._per_cent)}%"
        return signed_text(value, number=self._per_cent) if signed else self._per_cent(value)

    def _per_cent(self, value: float) -> str:
        return per_cent_text(value, places=self.places)

    def text(self, value: float, *, signed: bool = False) -> str:
        figure = self.figure(value, signed=signed)
        return f"{figure} percentage points" if self.kind == "points" else figure

    def unit_label(self, unit: Any) -> str:
        return "percentage points" if self.kind == "points" else unit_text(unit)


PLAIN = Reading("plain")


def value_reading(unit: Any, points_of: str | None) -> Reading:
    if points_of is not None and unit == points_of:
        return Reading("points", _PER_CENT_KINDS[points_of])
    if unit == RELATIVE_CHANGE_UNIT:
        return Reading("per_cent", 2)
    return PLAIN


def difference_reading(unit: Any) -> Reading:
    places = _PER_CENT_KINDS.get(unit) if isinstance(unit, str) else None
    return PLAIN if places is None else Reading("points", places)


def change_text(
    change: Mapping[str, Any], unit: Any, *, number: Callable[[float], str] = number_text
) -> str:
    """A stat card's change under a headline in `unit`.

    A `percent_change` is in per cent already. A difference in percentage points reads to two
    decimals, as on Studio's card, since a share's yearly move is often below a tenth of a point.
    """
    start, end = change["basis"]
    if change["derivation"] == "percent_change":
        value = signed_text(change["value"], number=per_cent_text)
        return f"{value}% (percent change, {start} to {end})"
    reading = difference_reading(unit)
    if reading.kind == "plain":
        value = signed_text(change["value"], number=number)
    else:

        def points(figure: float) -> str:
            return per_cent_text(figure, places=reading.places, decimals=2)

        value = f"{signed_text(change['value'], number=points)} percentage points"
    return f"{value} (difference, {start} to {end})"


def unit_words(unit: Any, *, points_of: str | None = None) -> str:
    return value_reading(unit, points_of).unit_label(unit)


def shared_unit(units: Sequence[Any], *, points_of: str | None = None) -> str | None:
    """The one unit every entry shares, as words, or `None`. Units are compared by their words,
    since the payload can spell one unit in two ways.
    """
    texts = {unit_words(unit, points_of=points_of) for unit in units}
    return texts.pop() if len(texts) == 1 else None


@dataclass(frozen=True)
class Source:
    """A source a card names. `key` is what a component's `source_ref` or
    `source_refs` entry points at: a `provenance.sources` id, or a description
    source's `ref`, which is `None` for an input whose id is unknown."""

    key: str | None
    name: str
    licence: str | None
    retrieved: str | None
    url: str | None


@dataclass(frozen=True)
class Freshness:
    """How current a card's data is, each date `None` where the card states none.

    `partial_marks` words each (period, source) the description marks partial; a card
    that states only the envelope boolean has none.
    `newer_download` is a source download after `last_refreshed` that the card's data
    does not hold.
    """

    data_through: str | None
    partial_period: bool
    partial_marks: tuple[str, ...]
    last_refreshed: str | None
    next_expected: str | None
    newer_download: str | None


@dataclass(frozen=True)
class Caveat:
    """`code` is the warning code dfo-apis translated it from, when the envelope states one."""

    kind: str
    detail: str
    code: str | None = None


@dataclass(frozen=True)
class CardFacts:
    """What a card says about its data. `points_of` is the per-cent-kind unit of a card whose values
    are a difference of two values in it.
    """

    sources: tuple[Source, ...]
    freshness: Freshness | None
    caveats: tuple[Caveat, ...]
    citation: str | None
    points_of: str | None = None


def card_facts(envelope: Mapping[str, Any]) -> CardFacts:
    """The card's sources, freshness, caveats and citation. A card with a `description` keeps only
    lineage in `provenance`, so they come from the description.
    """
    description = envelope.get("description")
    if description is not None:
        return _described_facts(description)
    provenance = envelope["provenance"]
    freshness = provenance.get("freshness")
    return CardFacts(
        sources=tuple(
            Source(
                key=source["id"],
                name=source["name"],
                licence=source["licence"],
                retrieved=source.get("retrieved"),
                url=source["url"],
            )
            for source in provenance.get("sources", ())
        ),
        freshness=None
        if freshness is None
        else Freshness(
            data_through=freshness["data_through"],
            partial_period=freshness["partial_period"],
            partial_marks=(),
            last_refreshed=freshness["last_refreshed"],
            next_expected=freshness["next_expected"],
            newer_download=None,
        ),
        caveats=tuple(
            Caveat(kind=warning["kind"], detail=warning["detail"], code=warning.get("code"))
            for warning in provenance.get("warnings", ())
        ),
        citation=provenance.get("citation"),
    )


def _described_facts(description: Mapping[str, Any]) -> CardFacts:
    cite = description["cite"]
    freshness = description["freshness"]
    labels = {source["ref"]: source["label"] for source in description["sources"]}
    partial_marks = tuple(
        f"{mark['period']} is partial for {labels.get(mark['source'], mark['source'])}"
        for mark in freshness.get("partial_periods") or ()
    )
    return CardFacts(
        sources=tuple(
            Source(
                key=source["ref"],
                name=source["label"],
                licence=source.get("licence"),
                retrieved=cite.get("retrieved"),
                url=None,
            )
            for source in description["sources"]
        ),
        freshness=Freshness(
            data_through=freshness.get("latest_period"),
            partial_period=bool(partial_marks),
            partial_marks=partial_marks,
            last_refreshed=freshness.get("source_downloaded_at_mint"),
            next_expected=freshness.get("next_release"),
            newer_download=freshness.get("source_downloaded_since"),
        ),
        caveats=tuple(
            Caveat(kind=caveat["kind"], detail=caveat["text"], code=caveat.get("code"))
            for caveat in description["caveats"]
        ),
        citation=cite["text"],
        points_of=_points_of(description.get("steps") or ()),
    )


def _points_of(steps: Sequence[Mapping[str, Any]]) -> str | None:
    """The per-cent-kind unit of the difference a card's values are, or `None`. It walks back from
    the last step through those that keep their input's values, to a `compare` or an absolute
    `growth`.
    """
    if not steps:
        return None
    by_id = {step["id"]: step for step in steps}
    step = steps[-1]
    unit = (step.get("unit") or {}).get("ref")
    while step["op"] in _VALUE_KEEPING_OPS and isinstance(step.get("input"), str):
        held = by_id.get(step["input"])
        if held is None or (held.get("unit") or {}).get("ref") != unit:
            return None
        step = held
    if step["op"] not in _DIFFERENCE_OPS or unit not in _PER_CENT_KINDS:
        return None
    if step["op"] == "growth" and (step.get("params") or {}).get("change") != "absolute":
        return None
    return unit


def one_line(text: str) -> str:
    return " ".join(text.split())


def model_caveats(facts: CardFacts) -> tuple[Caveat, ...]:
    """The caveats `warning_audience` shows a model, and those with no code, which dfo-apis does not
    state for a translated manifest warning.
    """
    return tuple(for_model(facts.caveats))
