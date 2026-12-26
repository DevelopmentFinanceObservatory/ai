"""The one way a number reaches a model.

A figure prints three significant figures with a scale word (`US$845.5 million`,
`4.97%`), and a value prints one way wherever it appears, so two values that differ
past their third figure can print alike. Exact values enter only through the printing
layer (`printed`, `printed_operands`, `change_operands`), and a figure computed from
others enters only through the derivation layer (`difference`, `total`,
`relative_change`, `annual_rate`, `share`), which takes `Printed` figures and nothing
else. So every derived figure is
computed from the printed figures beside it, and may be one unit off the exact value in
its last digit. A change over time agrees with it: `change_operands` widens the endpoints
until their change, and any rate stated, round to what the exact ones print as alone. So
a digest and a card that prints the exact change state one figure.
A share below 100% that would round to 100% widens until it reads below it (99.994%
reads `99.99%`), so a part smaller than its whole never reads as all of it.

Two private functions choose every precision. `_own` gives a figure its own three
figures. `_lay_out` gives a set of operands one: operands within ten times of the
largest share its scale word and the finest exponent among them, and widen, by at most
`MAX_WIDENING` digits, until their difference or sum shows its third figure; an
operand ten or more times below the largest prints at `_own`. Operands at one exponent
give a derived figure with every digit at that exponent; operands at different
exponents give one rounded once to its own three figures and no finer than the coarsest
operand, and a ratio one rounded once to its own three figures. A change of
a per-cent unit reads in percentage points. Exact values come from `download_data`;
chart images and app views keep their own rules.

Units read through `unit_reading`, which builds on `dfo_spec_kit.units`.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal
from typing import Any, Literal, NamedTuple

from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitRequest
from dfo_spec_kit.units import (
    Count,
    Money,
    Percent,
    Rate,
    RelativeChange,
    Unit,
    UnpricedMoney,
    parse_unit,
)

from common.reading.price_basis import price_basis_reading

_LOG = logging.getLogger(__name__)

# The most series a reply gives figures for, one line each. Past it, get_data's digest
# prints the line that says how the series split, and a chart's summary their count with
# the highest and lowest. A frame of dozens of series has no single summary, and a model
# holding forty sets of figures is likelier to quote the wrong one than to reason across
# them.
SERIES_LINE_CAP = 8

# Wide enough to round any finite float's exact expansion.
_CONTEXT = Context(prec=400)
# A root of a ratio of printed figures, which has no exact expansion: forty digits
# round a per cent to three figures far past any tie.
_ROOT_CONTEXT = Context(prec=40)

# Decimals a mantissa below one takes, so float noise such as 7e-15 reads "0".
_MAX_DECIMALS = 9
# The most digits a set of operands adds so their difference or sum shows its third
# figure. Past it nothing widens, and operands that print alike differ by zero.
MAX_WIDENING = 6
# How many times the largest operand an operand must be below it to print at its own
# three figures.
_APART_RATIO = 10

type UnitKind = Literal["money", "percent", "relative_change", "count", "rate", "other", "none"]
type UnitInput = str | UnitRequest | ComposedUnit | Mapping[str, Any] | None

_SYMBOLS = {"USD": "US$", "EUR": "€", "GBP": "£"}
_MAGNITUDE_SCALES = {"K": 1e3, "M": 1e6, "B": 1e9}
# The `magnitude` values the spec-kit structured unit schema accepts (`structured_unit`
# in the component schemas), each with the factor that takes a stored value to base units.
_MAGNITUDE_WORD_SCALES = {
    "units": 1.0,
    "thousands": 1e3,
    "millions": 1e6,
    "billions": 1e9,
    "trillions": 1e12,
}

# `SDG_CU_USD_M`, `SDG_CON_1999_EUR`: current or constant prices, a currency and an
# optional magnitude suffix.
_SDG_PRICE_BASIS_RE = re.compile(
    r"^SDG_(?P<prices>CU|CON)(?:_(?P<year>\d{4}))?_(?P<currency>[A-Z]{3})"
    r"(?:_(?P<magnitude>K|M|B))?$"
)
# `ConstantUSD_2015`: a currency at constant prices in a base year.
_CONSTANT_RE = re.compile(r"^Constant(?P<currency>[A-Z]{3})_(?P<year>\d{4})$")

# Scale words, smallest first: each word's power of ten, then the word.
_SCALES: tuple[tuple[int, str], ...] = ((0, ""), (6, "million"), (9, "billion"), (12, "trillion"))
# Kinds whose values print with scale words.
_WORDED_KINDS = frozenset({"money", "count", "other", "none"})
# Kinds whose change states a relative change.
RELATIVE_KINDS = frozenset({"money", "count", "rate"})
# Kinds that print as a per cent, whose change reads in percentage points.
_PER_CENT_KINDS = frozenset({"percent", "relative_change"})


@dataclass(frozen=True, kw_only=True)
class UnitReading:
    """How one unit reads and prints.

    `label` names the unit once, such as "current prices, US dollars" or "per cent".
    `symbol` prefixes a money figure ("US$"). `scale` multiplies a stored value to
    its base unit (1e6 for `SDG_CU_USD_M`). `currency_noun` names the currency a
    money figure with no symbol follows ("Kenyan shillings").
    """

    kind: UnitKind
    label: str
    symbol: str | None = None
    scale: float = 1.0
    currency_noun: str | None = None


# What a value that is no finite number prints as.
NO_VALUE = "no value"


class SeriesPoint(NamedTuple):
    """One observation of a series: its period label and value."""

    period: str
    value: float


_PERCENT = UnitReading(kind="percent", label="per cent")
# What a change of a per-cent unit reads in: unworded, with the noun after the number.
_POINTS = UnitReading(kind="rate", label="percentage points")


def currency_noun(code: str) -> str:
    """The plural noun for currency `code` ("US dollars").

    The seam for currency nouns. A currency without a name reads as its code. When
    `dfo_spec_kit.units` publishes nouns, read them here.
    """
    reading = price_basis_reading(currency=code, prices="current", base_year=None)
    return reading.removeprefix("current prices, ")


def _log_unlabelled(ref: str) -> None:
    """Note a unit ref the registry names no kind for and no label came with, which
    reads as itself. Every reading notes it, at info: a once-per-process warning made
    what a caller logged depend on what ran before it in the process."""
    _LOG.info("unit_unlabelled", extra={"unit": ref})


def _money(*, currency: str, label: str, scale: float = 1.0) -> UnitReading:
    return UnitReading(
        kind="money",
        label=label,
        symbol=_SYMBOLS.get(currency),
        scale=scale,
        currency_noun=currency_noun(currency),
    )


def _priced(
    *, currency: str, prices: str, base_year: int | None, deflation_basis: str | None
) -> str:
    return price_basis_reading(
        currency=currency,
        prices=prices,
        base_year=base_year,
        deflation_basis=deflation_basis,
    )


def _part_label(part: Any) -> str:
    if isinstance(part, StatVarPart):
        return part.stat_var.removeprefix("dcid:")
    if isinstance(part, Mapping) and "stat_var" in part:
        return str(part.get("label") or part["stat_var"]).removeprefix("dcid:")
    return unit_reading(part).label


def _read_priced_ref(ref: str) -> UnitReading | None:
    """The reading of an SDG or constant-price ref the kit parses as `Other`."""
    if (found := _SDG_PRICE_BASIS_RE.match(ref)) is not None:
        currency = found["currency"]
        current = found["prices"] == "CU"
        words = _priced(
            currency=currency,
            prices="current" if current else "constant",
            base_year=None if current or not found["year"] else int(found["year"]),
            deflation_basis=None,
        )
        scale = _MAGNITUDE_SCALES.get(found["magnitude"] or "", 1.0)
        return _money(currency=currency, label=words, scale=scale)
    if (found := _CONSTANT_RE.match(ref)) is not None:
        currency = found["currency"]
        words = _priced(
            currency=currency,
            prices="constant",
            base_year=int(found["year"]),
            deflation_basis=None,
        )
        return _money(currency=currency, label=words)
    return None


def _read_parsed(parsed: Unit, *, ref: str, label: str | None) -> UnitReading:
    """The reading of a kit unit that is not money."""
    match parsed:
        case Percent():
            return UnitReading(kind="percent", label="per cent")
        case RelativeChange():
            return UnitReading(kind="relative_change", label="relative change")
        case Count():
            return UnitReading(kind="count", label=label or "count")
        case Rate(count_base=base, counted=counted):
            per = f"per {base:,}"
            return UnitReading(kind="rate", label=f"{counted} {per}" if counted else per)
        case _:
            if label is None:
                _log_unlabelled(ref)
            return UnitReading(kind="other", label=label or ref)


def _read_ref(ref: str, *, label: str | None) -> UnitReading:
    ref = ref.removeprefix("dcid:")
    if (priced := _read_priced_ref(ref)) is not None:
        return priced
    match parse_unit(ref):
        case UnpricedMoney(currency=currency):
            return _money(currency=currency, label=currency_noun(currency))
        case Money(currency=currency, prices=prices, base_year=year):
            words = _priced(currency=currency, prices=prices, base_year=year, deflation_basis=None)
            return _money(currency=currency, label=words)
        case parsed:
            return _read_parsed(parsed, ref=ref, label=label)


def _read_mapping(unit: Mapping[str, Any]) -> UnitReading:
    """A structured unit: a ratio of two parts, money in a currency, or a bare scale
    (`{"magnitude": "millions"}`), which reads as a plain number at that scale."""
    magnitude = unit.get("magnitude") or None
    word = magnitude.casefold() if isinstance(magnitude, str) else None
    if magnitude is not None and word not in _MAGNITUDE_WORD_SCALES:
        # A scale this module cannot read: keep the unit's own words, so the figure
        # is never taken for a plain number.
        words = " ".join(str(part) for part in (unit.get("currency"), magnitude) if part)
        return UnitReading(kind="other", label=words)
    scale = _MAGNITUDE_WORD_SCALES[word] if word else 1.0
    if "numerator" in unit:
        numerator, denominator = unit["numerator"], unit.get("denominator")
        label = _part_label(numerator)
        if denominator is not None:
            label = f"{label} per {_part_label(denominator)}"
        return UnitReading(kind="other", label=label)
    if not unit.get("currency"):
        return UnitReading(kind="none", label="", scale=scale)
    currency = str(unit["currency"])
    words = _priced(
        currency=currency,
        prices=str(unit.get("prices") or "current"),
        base_year=unit.get("base_year"),
        deflation_basis=unit.get("deflation_basis"),
    )
    return _money(currency=currency, label=words, scale=scale)


def unit_reading(unit: UnitInput, *, label: str | None = None) -> UnitReading:
    """How `unit` reads: a unit ref, a converted unit, a composed unit, a structured
    unit mapping (`currency`, `magnitude`, `prices`, `base_year`) or None.

    `label` names a ref the registry does not know; without one that ref reads as
    itself and is logged at info as `unit_unlabelled`.
    """
    match unit:
        case None:
            return UnitReading(kind="none", label=label or "")
        case str():
            return _read_ref(unit, label=label)
        case UnitRequest():
            words = _priced(
                currency=unit.currency,
                prices=unit.prices,
                base_year=unit.base_year,
                deflation_basis=unit.deflation_basis,
            )
            return _money(currency=unit.currency, label=words)
        case ComposedUnit():
            text = f"{_part_label(unit.numerator)} per {_part_label(unit.denominator)}"
            return UnitReading(kind="other", label=text)
        case Mapping():
            return _read_mapping(unit)
    raise TypeError(f"not a unit: {unit!r}")


# A value the layers read: a float or int from a frame. The printing layer refuses a
# Decimal, which is a printed figure's amount.
type Number = float | Decimal


@dataclass(frozen=True, slots=True, init=False)
class Printed:
    """A figure as printed.

    `amount` is the number the text reads, in the unit's base units (US dollars for
    `SDG_CU_USD_M`, per cent for a relative change), or None for `NO_VALUE`.
    `exponent` is the power of ten of the last printed digit, in base units, and `word`
    indexes the scale word. The text is rendered from these four, so it and `amount`
    cannot drift.

    Only this module builds one, through the printing and derivation layers.
    """

    amount: Decimal | None
    unit: UnitReading
    exponent: int
    word: int

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("Printed is built by common.reading.figures")

    @property
    def text(self) -> str:
        """The figure, unsigned: `US$5.1 million`, `4.97%`, `no value`."""
        return _render(self, signed=False)

    @property
    def signed(self) -> str:
        """The figure with its sign: `+US$5.1 million`; a zero takes none."""
        return _render(self, signed=True)

    @property
    def sign(self) -> int | None:
        """-1, 0 or 1 as the figure reads; None for no value."""
        if self.amount is None:
            return None
        return (self.amount > 0) - (self.amount < 0)


def _sealed(amount: Decimal | None, *, unit: UnitReading, exponent: int, word: int) -> Printed:
    """A `Printed` from the layers; `amount` is already a multiple of `10**exponent`."""
    figure = object.__new__(Printed)
    for name, held in (
        ("amount", amount),
        ("unit", unit),
        ("exponent", exponent),
        ("word", word),
    ):
        object.__setattr__(figure, name, held)
    return figure


class Operands(NamedTuple):
    """`printed_operands`' figures: the operands, then the values printed beside them."""

    operands: tuple[Printed, ...]
    beside: tuple[Printed, ...]


# Numbers.


def _finite(value: Number) -> bool:
    if isinstance(value, Decimal):
        return value.is_finite()
    return isinstance(value, int) or math.isfinite(value)


def _decimal(value: Number) -> Decimal:
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"a figure needs a finite value: {value!r}")
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return Decimal(value)
    if not math.isfinite(value):
        raise ValueError(f"a figure needs a finite value: {value!r}")
    return Decimal(repr(float(value)))


def _factor(unit: UnitReading) -> Decimal:
    """What a value in `unit` is multiplied by to read in base units."""
    factor = _decimal(unit.scale)
    return _CONTEXT.multiply(factor, Decimal(100)) if unit.kind == "relative_change" else factor


def _effective(value: Number, unit: UnitReading) -> Decimal:
    return _CONTEXT.multiply(_decimal(value), _factor(unit))


def _round_at(value: Decimal, exponent: int) -> Decimal:
    """`value` rounded half away from zero to a multiple of `10**exponent`."""
    return value.quantize(Decimal(1).scaleb(exponent), rounding=ROUND_HALF_UP, context=_CONTEXT)


def _last_digit(value: Decimal) -> int:
    """The power of ten of `value`'s last non-zero digit: the finest exponent at which
    it prints exactly."""
    exponent = value.normalize(_CONTEXT).as_tuple().exponent
    assert isinstance(exponent, int)
    return exponent


# Precision.


def _word_of(magnitude: Decimal, kind: UnitKind) -> int:
    """The scale word `magnitude` reads at: the largest whose power of ten it reaches."""
    if kind not in _WORDED_KINDS:
        return 0
    return max(i for i, (power, _) in enumerate(_SCALES) if i == 0 or magnitude >= 10**power)


def _three(magnitude: Decimal, word: int, kind: UnitKind) -> int:
    """The exponent that gives `magnitude` three significant figures at scale `word`.

    A mantissa of 100 or more at a scale word keeps one decimal (`US$845.5 million`), a
    value below a million keeps every integer digit (`US$12,346`), and a per cent of
    1,000 or more rounds its integer digits (`56,200%`), since it has no scale word.
    """
    power = _SCALES[word][0]
    mantissa = magnitude.scaleb(-power)
    digits = mantissa.adjusted()
    if mantissa < 1:
        decimals = min(2 - digits, _MAX_DECIMALS)
    elif kind in _PER_CENT_KINDS and digits >= 3:
        decimals = 2 - digits
    else:
        decimals = max(1 if word else 0, 2 - digits)
    return power - decimals


def _own(amount: Decimal, kind: UnitKind) -> tuple[int, int]:
    """One figure's own scale word and exponent: three figures, re-picked once from the
    rounded value so a carry reads at its own precision (99.96 reads `100%`, 999,999.6
    reads `US$1.00 million`)."""
    magnitude = abs(amount)
    if magnitude == 0:
        return 0, 0
    word = _word_of(magnitude, kind)
    exponent = _three(magnitude, word, kind)
    rounded = _round_at(magnitude, exponent)
    if rounded == 0:
        return 0, exponent
    word = _word_of(rounded, kind)
    return word, max(exponent, _three(rounded, word, kind))


type Place = tuple[int, int]


def _lay_out(
    exact: Sequence[Decimal],
    *,
    kind: UnitKind,
    toward: Literal["difference", "sum"] | None,
    beside: Sequence[Decimal],
    widening: int = 0,
) -> tuple[list[Place], list[Place]]:
    """The scale word and exponent of each operand and each value beside them.

    The anchor is the largest operand. Operands within `_APART_RATIO` times of it,
    zeros included, print at its word and the finest three-figure exponent among them;
    an operand `_APART_RATIO` times or more below it prints at `_own`. With `toward`,
    the shared exponent moves to the exact result's third figure, or to the finest at
    which the operands print exactly if that is coarser, when that is at most
    `MAX_WIDENING` digits finer; past the cap nothing widens. With `widening`, the
    shared exponent is also at least `widening` digits finer than the unwidened one, and
    so is the exponent of an operand printed at `_own` unless it reads zero there, each no
    finer than the finest at which its operands print exactly. A value `beside` within
    `_APART_RATIO` times of the anchor and at its word prints there, at the finer of its
    own exponent and the shared one; one further below the anchor prints as an operand
    there does, and any other at `_own`. Beside values never move the operands.
    """
    magnitudes = [abs(value) for value in exact]
    anchor = max(magnitudes, default=Decimal(0))
    if anchor == 0:
        return [(0, 0)] * len(exact), [_own(value, kind) for value in beside]
    anchor_word, _ = _own(anchor, kind)

    def at_anchor(magnitude: Decimal) -> int:
        word, exponent = _own(magnitude, kind)
        return exponent if word == anchor_word else _three(magnitude, anchor_word, kind)

    def banded(magnitude: Decimal) -> bool:
        return magnitude == 0 or magnitude * _APART_RATIO > anchor

    band = [magnitude for magnitude in magnitudes if magnitude and banded(magnitude)]
    shared = min(at_anchor(magnitude) for magnitude in band)
    if toward is not None:
        unwidened = shared
        exactly = min(_last_digit(magnitude) for magnitude in band)
        result = sum(exact, Decimal(0)) if toward == "sum" else exact[-1] - exact[0]
        if result:
            target = max(result.adjusted() - 2, exactly)
            if shared - MAX_WIDENING <= target < shared:
                shared = target
        if widening:
            shared = min(shared, max(unwidened - widening, exactly))

    def apart(magnitude: Decimal) -> Place:
        word, exponent = _own(magnitude, kind)
        if toward is None or not widening or not _round_at(magnitude, exponent):
            return word, exponent
        return word, min(exponent, max(exponent - widening, _last_digit(magnitude)))

    operands = [
        (anchor_word, shared) if banded(magnitude) else apart(magnitude) for magnitude in magnitudes
    ]

    def placed(value: Decimal) -> Place:
        magnitude = abs(value)
        own_word, own_exponent = _own(magnitude, kind)
        if magnitude == 0:
            return own_word, own_exponent
        if magnitude <= anchor and banded(magnitude):
            return anchor_word, min(at_anchor(magnitude), shared)
        if magnitude <= anchor:
            return apart(magnitude)
        if magnitude < anchor * _APART_RATIO and own_word == anchor_word:
            return anchor_word, min(own_exponent, shared)
        return own_word, own_exponent

    return operands, [placed(value) for value in beside]


# The printing layer.


def _no_value(unit: UnitReading) -> Printed:
    return _sealed(None, unit=unit, exponent=0, word=0)


def _at(exact: Decimal, place: Place, unit: UnitReading) -> Printed:
    word, exponent = place
    return _sealed(_round_at(exact, exponent), unit=unit, exponent=exponent, word=word)


def _lone(value: Number, unit: UnitReading) -> Printed:
    """`value` at its own three figures; a value that is no finite number reads
    `NO_VALUE`."""
    if not _finite(value):
        return _no_value(unit)
    exact = _effective(value, unit)
    return _at(exact, _own(exact, unit.kind), unit)


def _refuse_decimal(values: Sequence[object]) -> None:
    if any(isinstance(value, Decimal) for value in values):
        raise TypeError(
            "the printing layer takes exact values as floats; a Decimal is a printed "
            "figure's amount, so derive from the Printed instead"
        )


def printed(value: float, *, unit: UnitReading) -> Printed:
    """`value` printed at its own three figures in `unit`.

    A value that is no finite number reads `NO_VALUE`. A `Decimal` raises `TypeError`:
    it is a printed figure's amount, and a figure computed from printed figures comes
    from the derivation layer.
    """
    _refuse_decimal([value])
    return _lone(value, unit)


def _operands(
    values: Sequence[Number],
    *,
    unit: UnitReading,
    toward: Literal["difference", "sum"] | None,
    beside: Sequence[Number],
    widening: int = 0,
) -> Operands:
    finite = [_effective(value, unit) for value in values if _finite(value)]
    near = [_effective(value, unit) for value in beside if _finite(value)]
    whole = len(finite) == len(values)
    places, beside_places = _lay_out(
        finite,
        kind=unit.kind,
        toward=toward if whole else None,
        beside=near,
        widening=widening,
    )
    exact_places = iter(zip(finite, places, strict=True))
    near_places = iter(zip(near, beside_places, strict=True))
    return Operands(
        tuple(_at(*next(exact_places), unit) if _finite(v) else _no_value(unit) for v in values),
        tuple(_at(*next(near_places), unit) if _finite(v) else _no_value(unit) for v in beside),
    )


def printed_operands(
    values: Sequence[float],
    *,
    unit: UnitReading,
    toward: Literal["difference", "sum"] | None = None,
    beside: Sequence[float] = (),
    widening: int = 0,
) -> Operands:
    """`values` printed as operands of one figure, and `beside` printed with them.

    Precision comes from `_lay_out`: operands within ten times of the largest share its
    scale word and exponent, and with `toward` widen until the difference (the last
    less the first) or the sum shows its third figure, by at most `MAX_WIDENING`
    digits. With `toward`, `widening` (0 to `MAX_WIDENING`) widens them by at least that
    many digits, stopping where they print exactly, so a caller ordering several such
    figures can print them finer. Pass the result to `difference` or `total`. A value
    that is no finite number reads `NO_VALUE` and stops the widening. A `Decimal`
    raises `TypeError`, and a `widening` outside 0 to `MAX_WIDENING` `ValueError`.
    """
    if toward == "difference" and len(values) != 2:
        raise ValueError("a difference needs two operands")
    if not 0 <= widening <= MAX_WIDENING:
        raise ValueError(f"widening runs from 0 to {MAX_WIDENING}: {widening}")
    _refuse_decimal([*values, *beside])
    return _operands(values, unit=unit, toward=toward, beside=beside, widening=widening)


def change_operands(
    first: float,
    latest: float,
    *,
    unit: UnitReading,
    relative: bool,
    beside: Sequence[float] = (),
    widening: int = 0,
) -> Operands:
    """The endpoints of a change over time printed as the operands of their difference
    (`printed_operands`), at the least widening from `widening` up for which their
    `difference` rounds to the figure the exact change prints as (`printed`), and with
    `relative` their `relative_change` is the exact rate as printed. So US$16.126
    billion to US$11.673 billion, where three figures would give a change of US$4.46
    billion beside a card's US$4.45 billion. Where no widening within `MAX_WIDENING`
    does, they print at `widening`."""

    def laid(digits: int) -> Operands:
        return printed_operands(
            [first, latest], unit=unit, toward="difference", beside=beside, widening=digits
        )

    if not (_finite(first) and _finite(latest)):
        return laid(widening)
    exact = _effective(first, unit), _effective(latest, unit)
    for digits in range(widening, MAX_WIDENING + 1):
        operands = laid(digits)
        if _reads_as(*operands.operands, exact=exact, relative=relative):
            return operands
    return laid(widening)


def _reads_as(
    first: Printed, latest: Printed, *, exact: tuple[Decimal, Decimal], relative: bool
) -> bool:
    """Whether the change of two printed figures rounds to the `exact` one's own three
    figures, and with `relative` their rate is the exact one's."""
    start, end = exact
    change = difference(first, latest)
    assert change.amount is not None
    _, place = _own(end - start, change.unit.kind)
    if _round_at(change.amount, place) != _round_at(end - start, place):
        return False
    if not relative or not first.sign:
        return True
    rate = _ratio(_CONTEXT.divide((end - start) * 100, start))
    return relative_change(first, latest).amount == rate.amount


# The derivation layer.


def adds_up(parts: Sequence[Printed], whole: Printed) -> bool:
    """Whether the printed `parts` sum to the printed `whole` at its last digit, as a
    reader adding them finds. False when any figure reads no value."""
    _checked(*parts, whole)
    _one_unit((*parts, whole))
    amounts = [part.amount for part in parts]
    if whole.amount is None or any(amount is None for amount in amounts):
        return False
    summed = sum((amount for amount in amounts if amount is not None), Decimal(0))
    return _round_at(summed, whole.exponent) == whole.amount


def _checked(*figures: object) -> None:
    for figure in figures:
        if not isinstance(figure, Printed):
            raise TypeError(f"the derivation layer takes Printed figures: {figure!r}")


def _one_unit(figures: Sequence[Printed]) -> UnitReading:
    units = {figure.unit for figure in figures}
    if len(units) != 1:
        raise ValueError("a derived figure needs operands in one unit")
    return figures[0].unit


def _derived(amount: Decimal, operands: Sequence[Printed], *, unit: UnitReading) -> Printed:
    """`amount`, computed from `operands`' amounts, printed in `unit`.

    Operands at one exponent give every digit at it, so the figure agrees exactly and
    alike operands give zero. Operands at different exponents give `amount` rounded
    once to its own three figures, never finer than the coarsest operand. A zero operand
    states no precision and is left out of the comparison. The figure reads at the
    scale word of its own magnitude.
    """
    exponents = {figure.exponent for figure in operands if figure.amount}
    if len(exponents) <= 1:
        exponent = exponents.pop() if exponents else 0
    else:
        exponent = max(_own(amount, unit.kind)[1], *exponents)
        amount = _round_at(amount, exponent)
    return _sealed(amount, unit=unit, exponent=exponent, word=_word_of(abs(amount), unit.kind))


def _ratio(amount: Decimal) -> Printed:
    """A per cent computed from printed figures, rounded once to its own three figures."""
    word, exponent = _own(amount, _PERCENT.kind)
    return _sealed(_round_at(amount, exponent), unit=_PERCENT, exponent=exponent, word=word)


def change_reading(unit: UnitReading) -> tuple[UnitReading, float]:
    """The unit a difference of two values in `unit` reads in, with the factor that
    turns a stated difference in `unit` into it: percentage points for a per cent or a
    relative change, else `unit` itself and 1."""
    if unit.kind in _PER_CENT_KINDS:
        return _POINTS, float(_factor(unit))
    return unit, 1.0


def difference(first: Printed, latest: Printed) -> Printed:
    """`latest` less `first`, from the printed figures; in percentage points for a
    per-cent unit. No value when either reads no value."""
    _checked(first, latest)
    unit = _one_unit((first, latest))
    out = change_reading(unit)[0]
    if first.amount is None or latest.amount is None:
        return _no_value(out)
    return _derived(latest.amount - first.amount, (first, latest), unit=out)


def total(parts: Sequence[Printed]) -> Printed:
    """The sum of the printed `parts`. No value when any part reads no value."""
    if not parts:
        raise ValueError("a sum needs at least one part")
    _checked(*parts)
    unit = _one_unit(parts)
    amounts = [part.amount for part in parts]
    if any(amount is None for amount in amounts):
        return _no_value(unit)
    return _derived(sum((a for a in amounts if a is not None), Decimal(0)), parts, unit=unit)


def relative_change(first: Printed, latest: Printed) -> Printed:
    """The change from `first` to `latest` as a per cent of `first`, from the printed
    figures, rounded once to three figures. No value when `first` reads zero or either
    reads no value."""
    _checked(first, latest)
    _one_unit((first, latest))
    if not first.amount or latest.amount is None:
        return _no_value(_PERCENT)
    return _ratio(_CONTEXT.divide((latest.amount - first.amount) * 100, first.amount))


def annual_rate(first: Printed, latest: Printed, *, years: int) -> Printed:
    """The rate a year that, compounded over `years` years, takes `first` to `latest`,
    as a per cent, from the printed figures, rounded once to three figures: US$7.16
    million to US$129.0 million over 19 years is `+16.4%`. No value when either reads
    no value or reads zero or below, or `years` is below one."""
    _checked(first, latest)
    _one_unit((first, latest))
    if years < 1 or first.amount is None or latest.amount is None:
        return _no_value(_PERCENT)
    if first.amount <= 0 or latest.amount <= 0:
        return _no_value(_PERCENT)
    growth = _ROOT_CONTEXT.power(
        _ROOT_CONTEXT.divide(latest.amount, first.amount), _ROOT_CONTEXT.divide(1, years)
    )
    return _ratio((growth - 1) * 100)


def share(part: Printed, whole: Printed) -> Printed:
    """`part` as a per cent of `whole`, from the printed figures, rounded once to three
    figures. A ratio below 100% in magnitude that rounds to 100% widens a digit at a
    time until it reads below it (18.007 of 18.008 reads `99.99%`), by at most
    `MAX_WIDENING` digits; past the cap it reads no value. No value when `whole` reads
    zero or either reads no value."""
    _checked(part, whole)
    if part.amount is None or not whole.amount:
        return _no_value(_PERCENT)
    exact = _CONTEXT.divide(part.amount * 100, whole.amount)
    figure = _ratio(exact)
    hundred = Decimal(100)
    if figure.amount is None or not abs(exact) < hundred <= abs(figure.amount):
        return figure
    three = _three(abs(exact), 0, _PERCENT.kind)
    for exponent in range(three - 1, three - MAX_WIDENING - 1, -1):
        if abs(amount := _round_at(exact, exponent)) < hundred:
            return _sealed(amount, unit=_PERCENT, exponent=exponent, word=0)
    return _no_value(_PERCENT)


# Text.


def _render(figure: Printed, *, signed: bool) -> str:
    amount, unit = figure.amount, figure.unit
    if amount is None:
        return NO_VALUE
    power, word = _SCALES[figure.word]
    decimals = max(0, power - figure.exponent)
    if amount == 0:
        body, sign = "0", ""
    else:
        mantissa = abs(amount).scaleb(-power)
        number = f"{mantissa:,.{decimals}f}"
        body = f"{number} {word}" if word else number
        sign = "-" if amount < 0 else "+" if signed else ""
    if unit == _POINTS:
        noun = "percentage point" if body == "1" else "percentage points"
        return f"{sign}{body} {noun}"
    match unit.kind:
        case "money" if unit.symbol:
            return f"{sign}{unit.symbol}{body}"
        case "money":
            return f"{sign}{body} {unit.currency_noun or unit.label}"
        case "percent" | "relative_change":
            return f"{sign}{body}%"
        case _:
            return f"{sign}{body}"


def series_summary(
    *,
    first: SeriesPoint,
    latest: SeriesPoint,
    lowest: SeriesPoint,
    highest: SeriesPoint,
    unit: UnitReading,
    label: str | None = None,
    relative: bool = True,
) -> str:
    """One series as a line, such as "Kenya: first 4.968% (2015), latest 4.860% (2022),
    lowest -0.273% (2020), highest 7.590% (2021); change -0.108 percentage points".

    The endpoints print as the operands of their change and the extremes beside them
    (`change_operands`), so the change is their `difference`. With `relative`, a
    money, count or rate unit whose first figure reads above zero adds their
    `relative_change` in brackets ("change +US$851 (+77.9%)"); a series of differences
    passes `relative=False`, since a change of a negative gap reads as a rise. A series
    of one valued period, whose first and latest are the same point, reads as that
    value alone ("Kenya: US$412.3 million (2015)"). `label` names the series and is
    left out for a chart of one.
    """
    head = f"{label}: " if label else ""
    if first.period == latest.period:
        return f"{head}{printed(first.value, unit=unit).text} ({first.period})"
    (start, end), (low, high) = change_operands(
        first.value,
        latest.value,
        unit=unit,
        relative=relative and unit.kind in RELATIVE_KINDS,
        beside=(lowest.value, highest.value),
    )
    parts = (
        f"first {start.text} ({first.period})",
        f"latest {end.text} ({latest.period})",
        f"lowest {low.text} ({lowest.period})",
        f"highest {high.text} ({highest.period})",
    )
    change = difference(start, end)
    if change.amount is None:
        return f"{head}{', '.join(parts)}"
    moved = change.signed
    if relative and unit.kind in RELATIVE_KINDS and start.amount is not None and start.amount > 0:
        moved = f"{moved} ({relative_change(start, end).signed})"
    return f"{head}{', '.join(parts)}; change {moved}"
