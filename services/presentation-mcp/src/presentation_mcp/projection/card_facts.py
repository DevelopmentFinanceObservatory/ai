"""The unit and number wording, and the facts a card shows, read from a resolved revision."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal
from typing import Any, Literal

# Wide enough to round any finite float's exact expansion to one decimal.
_EXACT = Context(prec=400)


# The unit the analysis engine writes on a relative growth: a fraction of the window's
# start value, so a stored 0.3158 is a rise of 31.58 per cent (`value_reading`).
RELATIVE_CHANGE_UNIT = "RelativeChange"

# The words a unit ref the analysis engine writes reads as, as dfo-apis labels it.
_UNIT_LABELS: Mapping[str, str] = {RELATIVE_CHANGE_UNIT: "Relative change"}

# The units whose values a difference reads in percentage points, each with the
# places a value moves to read as per cent: a fraction two, a value in per cent none.
# A card's unit is dfo-apis' label for the unit ref, else the ref: `Percent` has no
# graph label, and `SDG_PERCENT` is labelled "Percentage". Each ref the harness states
# a difference for (`harness.cards.charts.intent.ratio_unit`) is listed, with and without its
# `dcid:` prefix, so a payload carrying the ref reads in points whatever the graph
# labels.
_PER_CENT_KINDS: Mapping[str, int] = {
    RELATIVE_CHANGE_UNIT: 2,
    f"dcid:{RELATIVE_CHANGE_UNIT}": 2,
    "Percent": 0,
    "dcid:Percent": 0,
    "SDG_PERCENT": 0,
    "dcid:SDG_PERCENT": 0,
    "Percentage": 0,
}
# Description step ops that keep their input's values (`same_as_input`), and those
# that compute a difference of two values in one unit.
_VALUE_KEEPING_OPS = frozenset({"select", "filter", "aggregate", "rank"})
_DIFFERENCE_OPS = frozenset({"compare", "growth"})


def unit_text(unit: Any) -> str:
    """A unit slot as words on one line, whole: `""` for null, a string as
    given or by its label (`_UNIT_LABELS`), a structured unit as currency, magnitude,
    and price basis (a constant basis ends with its deflation basis, ", donor prices"),
    and a composed unit as `<numerator> per <denominator>`, each side worded the
    same way and a StatVar side by its label."""
    if unit is None:
        return ""
    if isinstance(unit, str):
        return _UNIT_LABELS.get(unit) or _one_line(unit)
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
    """One side of a composed unit: a StatVar part's label, else `unit_text`."""
    if not isinstance(part, str) and "stat_var" in part:
        return _one_line(part["label"])
    return unit_text(part)


def number_text(value: float) -> str:
    """A value as digits with thousands separators, integral values without a decimal."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return f"{value:,}"


def per_cent_text(value: float, *, places: int = 0, grouped: bool = True, decimals: int = 1) -> str:
    """A per cent or a count of percentage points: `value` with its decimal point moved
    `places` places on its shortest decimal form, then rounded half away from zero to
    `decimals` decimals, trailing zeros after the point dropped, with thousands
    separators where `grouped`. 0.0035 moved two places gives "0.4", 25 moved two
    places "2,500", and a value that rounds to zero, such as 0.0004 moved two places or
    float noise, gives an unsigned "0"."""
    exact = Decimal(repr(float(value))).scaleb(places)
    text = f"{half_up(exact, decimals):{',' if grouped else ''}f}"
    if "." in text:
        text = text.rstrip("0").removesuffix(".")
    return "0" if text == "-0" else text


def half_up(value: Decimal, places: int) -> Decimal:
    """`value` rounded half away from zero to `places` decimals."""
    return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP, context=_EXACT)


def signed_text(value: float, *, number: Callable[[float], str] = number_text) -> str:
    """`value` written by `number`, with a leading `+` on a positive value whose written
    figure is not zero, so a value that `number` rounds to "0" takes no sign."""
    text = number(value)
    return f"+{text}" if value > 0 and text.strip("0.,") else text


@dataclass(frozen=True)
class Reading:
    """How a card's values read, the one rule the text projection, the app view and the
    chart image share.

    Each value reads by its own unit (`value_reading`), so a card mixing units reads
    each row or series in its own terms.

    `plain` values read as stored, in their unit. `per_cent` values are relative growths
    (`RELATIVE_CHANGE_UNIT`), fractions of the start value read as signed per cents:
    0.3158 is "+31.6%". `points` values are differences of two values of a per-cent
    kind (`CardFacts.points_of`) and read in percentage points: 0.40 between two
    relative growths is "40 percentage points", 5 between two values in `Percent` is
    "5 percentage points". `places` is how far a stored value's decimal point moves to
    read so: two for a fraction, none for a value already in per cent. Per cents and
    points read to one decimal (`per_cent_text`), as the analysis digest, the app view's
    tables (which bind `rounded` values) and the chart image's ticks do, so 0.0035 is
    "+0.4%" and 0.0004 is "0%". The sign comes from the rounded figure."""

    kind: Literal["plain", "per_cent", "points"]
    places: int = 0

    def scaled(self, value: float) -> float:
        """`value` with its decimal point moved `places` places, exactly in its shortest
        decimal form, so 0.0115 gives 1.15."""
        if not self.places:
            return value
        return float(Decimal(repr(float(value))).scaleb(self.places))

    def rounded(self, value: float) -> float:
        """`value` as its figure reads it, as a number in its stored scale for a per
        cent and in points for points: 0.0015 gives 0.002 as a per cent, and -0.00004
        between two relative growths gives 0.0. A plain value is as stored."""
        if self.kind == "plain":
            return value
        figure = Decimal(per_cent_text(value, places=self.places, grouped=False))
        return float(figure.scaleb(-self.places) if self.kind == "per_cent" else figure)

    def figure(self, value: float, *, signed: bool = False) -> str:
        """`value`'s number in this reading: `number_text` for a plain value; for a per
        cent, the scaled value rounded, signed, with "%"; for points, the scaled value
        rounded, signed where `signed` asks."""
        if self.kind == "plain":
            return signed_text(value) if signed else number_text(value)
        if self.kind == "per_cent":
            return f"{signed_text(value, number=self._per_cent)}%"
        return signed_text(value, number=self._per_cent) if signed else self._per_cent(value)

    def _per_cent(self, value: float) -> str:
        return per_cent_text(value, places=self.places)

    def text(self, value: float, *, signed: bool = False) -> str:
        """`figure`, followed by "percentage points" for points."""
        figure = self.figure(value, signed=signed)
        return f"{figure} percentage points" if self.kind == "points" else figure

    def unit_label(self, unit: Any) -> str:
        """The words a view writes for the unit of values in this reading:
        "percentage points" for points, else `unit_text`."""
        return "percentage points" if self.kind == "points" else unit_text(unit)


PLAIN = Reading("plain")


def value_reading(unit: Any, points_of: str | None) -> Reading:
    """How one value in `unit` reads on a card whose `CardFacts.points_of` is
    `points_of`: in percentage points where its unit is the card's per-cent kind, as a
    per cent where it is `RELATIVE_CHANGE_UNIT`, else plain."""
    if points_of is not None and unit == points_of:
        return Reading("points", _PER_CENT_KINDS[points_of])
    if unit == RELATIVE_CHANGE_UNIT:
        return Reading("per_cent", 2)
    return PLAIN


def difference_reading(unit: Any) -> Reading:
    """How a difference of two values in `unit` reads: in percentage points for a
    per-cent kind (`_PER_CENT_KINDS`), else plain."""
    places = _PER_CENT_KINDS.get(unit) if isinstance(unit, str) else None
    return PLAIN if places is None else Reading("points", places)


def value_text(value: float, unit: Any, *, points_of: str | None = None) -> str:
    """`value`, in `unit`, as its `value_reading` writes it."""
    return value_reading(unit, points_of).text(value)


def cell_text(entry: Mapping[str, Any], unit: Any, *, points_of: str | None = None) -> str:
    """A point or row's value in `unit` as its `value_reading`'s `figure`, whose unit
    words the table names beside it, or its status where it carries no value."""
    if "value" in entry:
        return value_reading(unit, points_of).figure(entry["value"])
    return entry.get("status", "")


def change_text(
    change: Mapping[str, Any], unit: Any, *, number: Callable[[float], str] = number_text
) -> str:
    """A stat card's change under a headline in `unit`: its signed value, its
    derivation, and its basis periods.

    A `percent_change` is in per cent already, so it reads to one decimal as every
    per cent does (`per_cent_text`) and takes "%". A `difference` of two values of a
    per-cent kind reads in percentage points (`difference_reading`) to two decimals,
    as Studio's card reads it, since a share's yearly move is often below a tenth of
    a point: 0.04 under `Percent` gives "+0.04 percentage points" and 0.004 under a
    relative growth "+0.4 percentage points". Any other difference is written by
    `number`."""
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
    """The words a view writes beside a value in `unit` on a card whose
    `CardFacts.points_of` is `points_of`: its `value_reading`'s `unit_label`."""
    return value_reading(unit, points_of).unit_label(unit)


def shared_unit(units: Sequence[Any], *, points_of: str | None = None) -> str | None:
    """The one unit every entry shares, as words (`unit_words`), or `None` when
    they differ or there is no entry. Units are compared by their words, so two
    the payload spells differently that read alike are one unit."""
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
    """A warning or caveat: its kind, and the sentence saying what it covers."""

    kind: str
    detail: str


@dataclass(frozen=True)
class CardFacts:
    """What a card says about its data: its sources, freshness, caveats, and
    citation. A narration note, which draws no data, states none of them.

    `points_of` is the per-cent-kind unit, `RelativeChange` or `Percent`, of a card
    whose values are a difference of two values in it (`_points_of`), so they read in
    percentage points; `None` for any other card, and for one with no description."""

    sources: tuple[Source, ...]
    freshness: Freshness | None
    caveats: tuple[Caveat, ...]
    citation: str | None
    points_of: str | None = None


def card_facts(envelope: Mapping[str, Any]) -> CardFacts:
    """The card's sources, freshness, caveats, and citation.

    A card with a `description` keeps lineage alone in `provenance`, so they
    come from the description: its `sources`, each retrieved on the `cite`
    date and linked to no URL; its `freshness`, whose latest period is the
    data-through period, whose source download at mint is the last refresh,
    whose later download is a newer download the card does not hold, and whose
    next release is the next update; its `caveats` with their
    `text`; and `cite.text`. A card without one reads them from `provenance`,
    where a narration note carries none.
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
                retrieved=source["retrieved"],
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
            Caveat(kind=warning["kind"], detail=warning["detail"])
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
            Caveat(kind=caveat["kind"], detail=caveat["text"]) for caveat in description["caveats"]
        ),
        citation=cite["text"],
        points_of=_points_of(description.get("steps") or ()),
    )


def _points_of(steps: Sequence[Mapping[str, Any]]) -> str | None:
    """The per-cent-kind unit of the difference a card's values are, or `None`.

    The card's values are those of its last step. Walking back through steps that keep
    their input's values and unit, the first step that computes them is a difference
    when it is a `compare` or an absolute `growth`. Its unit, which every step after
    it keeps, is the unit of the two values it subtracts, and a difference in a unit
    `_PER_CENT_KINDS` lists, `SDG_PERCENT` and `dcid:` refs included, reads in
    percentage points."""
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


def _one_line(text: str) -> str:
    """`text` with every run of whitespace, line breaks included, as one space."""
    return " ".join(text.split())
