"""The one way a number reaches a model.

A figure prints three significant figures with a scale word (`US$845.5 million`,
`4.97%`), and a value prints one way wherever it appears, so two values that differ
past their third figure can print alike. Exact values enter only through the printing
layer (`printed`, `printed_operands`), and a figure computed from others enters only
through the derivation layer (`difference`, `total`, `relative_change`, `share`), which
takes `Printed` figures and nothing else. So every derived figure is computed from the
printed figures beside it, and may be one unit off the exact value in its last digit.

Two private functions choose every precision. `_own` gives a figure its own three
figures. `_lay_out` gives a set of operands one: operands within ten times of the
largest share its scale word and the finest exponent among them, and widen, by at most
`_MAX_WIDENING` digits, until their difference or sum shows its third figure; an
operand ten or more times below the largest prints at `_own`. Operands at one exponent
give a derived figure with every digit at that exponent; operands at different
exponents give one rounded once to its own three figures and no finer than the coarsest
operand, and a ratio one rounded once to its own three figures. A change of
a per-cent unit reads in percentage points. Exact values come from `export_data`;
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

# Decimals a mantissa below one takes, so float noise such as 7e-15 reads "0".
_MAX_DECIMALS = 9
# The most digits a set of operands adds so their difference or sum shows its third
# figure. Past it nothing widens, and operands that print alike differ by zero.
_MAX_WIDENING = 6
# How many times the largest operand an operand must be below it to print at its own
# three figures.
_APART_RATIO = 10

type UnitKind = Literal["money", "percent", "relative_change", "count", "rate", "other", "none"]
type UnitInput = str | UnitRequest | ComposedUnit | Mapping[str, Any] | None

_SYMBOLS = {"USD": "US$", "EUR": "€", "GBP": "£"}
_MAGNITUDE_SCALES = {"K": 1e3, "M": 1e6, "B": 1e9}
_MAGNITUDE_WORD_SCALES = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}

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
_PERCENT_KINDS = frozenset({"money", "count", "rate"})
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
_FRACTION = UnitReading(kind="relative_change", label="relative change")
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
    scale = _MAGNITUDE_WORD_SCALES.get(str(unit.get("magnitude")), 1.0)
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


# A value the legacy wrappers print: a float or int from a frame, or a Decimal one of
# them printed. The printing layer refuses a Decimal.
type Number = float | Decimal


@dataclass(frozen=True, slots=True, init=False)
class Printed:
    """A figure as printed.

    `amount` is the number the text reads, in the unit's base units (US dollars for
    `SDG_CU_USD_M`, per cent for a relative change), or None for `NO_VALUE`.
    `exponent` is the power of ten of the last printed digit, in base units, and `word`
    indexes the scale word. The text is rendered from these four, so it and `amount`
    cannot drift.

    Only this module builds one, through the printing and derivation layers. The
    positional `Printed(text, value)` form is a legacy figure for callers that have not
    moved to the layers; the derivation layer refuses it.
    """

    amount: Decimal | None
    unit: UnitReading
    exponent: int
    word: int
    _legacy: tuple[str, Decimal | None] | None

    def __init__(self, text: str, value: Decimal | None, /) -> None:
        if not isinstance(text, str):
            raise TypeError("Printed is built by common.reading.figures")
        for name, held in (
            ("amount", None),
            ("unit", _LEGACY_UNIT),
            ("exponent", 0),
            ("word", 0),
            ("_legacy", (text, value)),
        ):
            object.__setattr__(self, name, held)

    @property
    def text(self) -> str:
        """The figure, unsigned: `US$5.1 million`, `4.97%`, `no value`."""
        if self._legacy is not None:
            return self._legacy[0]
        return _render(self, signed=False)

    @property
    def signed(self) -> str:
        """The figure with its sign: `+US$5.1 million`; a zero takes none."""
        if self._legacy is not None:
            return self._legacy[0]
        return _render(self, signed=True)

    @property
    def sign(self) -> int | None:
        """-1, 0 or 1 as the figure reads; None for no value."""
        amount = self.amount if self._legacy is None else self._legacy[1]
        if amount is None:
            return None
        return (amount > 0) - (amount < 0)

    @property
    def value(self) -> Decimal | None:
        """`amount` in the units the caller passed, for callers not yet on the
        derivation layer; None for no value."""
        if self._legacy is not None:
            return self._legacy[1]
        if self.amount is None:
            return None
        return _CONTEXT.divide(self.amount, _factor(self.unit))


_LEGACY_UNIT = UnitReading(kind="none", label="")


def _sealed(amount: Decimal | None, *, unit: UnitReading, exponent: int, word: int) -> Printed:
    """A `Printed` from the layers; `amount` is already a multiple of `10**exponent`."""
    figure = object.__new__(Printed)
    for name, held in (
        ("amount", amount),
        ("unit", unit),
        ("exponent", exponent),
        ("word", word),
        ("_legacy", None),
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
) -> tuple[list[Place], list[Place]]:
    """The scale word and exponent of each operand and each value beside them.

    The anchor is the largest operand. Operands within `_APART_RATIO` times of it,
    zeros included, print at its word and the finest three-figure exponent among them;
    an operand `_APART_RATIO` times or more below it prints at `_own`. With `toward`,
    the shared exponent moves to the exact result's third figure, or to the finest at
    which the operands print exactly if that is coarser, when that is at most
    `_MAX_WIDENING` digits finer; past the cap nothing widens. A value `beside` within
    `_APART_RATIO` times of the anchor and at its word prints there, at the finer of
    its own exponent and the shared one; any other prints at `_own`. Beside values
    never move the operands.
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
        result = sum(exact, Decimal(0)) if toward == "sum" else exact[-1] - exact[0]
        if result:
            third = result.adjusted() - 2
            exactly = min(_last_digit(magnitude) for magnitude in band)
            target = max(third, exactly)
            if shared - _MAX_WIDENING <= target < shared:
                shared = target
    operands = [
        (anchor_word, shared) if banded(magnitude) else _own(magnitude, kind)
        for magnitude in magnitudes
    ]

    def placed(value: Decimal) -> Place:
        magnitude = abs(value)
        own_word, own_exponent = _own(magnitude, kind)
        if magnitude == 0:
            return own_word, own_exponent
        if magnitude <= anchor and banded(magnitude):
            return anchor_word, min(at_anchor(magnitude), shared)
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
) -> Operands:
    finite = [_effective(value, unit) for value in values if _finite(value)]
    near = [_effective(value, unit) for value in beside if _finite(value)]
    whole = len(finite) == len(values)
    places, beside_places = _lay_out(
        finite, kind=unit.kind, toward=toward if whole else None, beside=near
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
) -> Operands:
    """`values` printed as operands of one figure, and `beside` printed with them.

    Precision comes from `_lay_out`: operands within ten times of the largest share its
    scale word and exponent, and with `toward` widen until the difference (the last
    less the first) or the sum shows its third figure, by at most `_MAX_WIDENING`
    digits. Pass the result to `difference` or `total`. A value that is no finite
    number reads `NO_VALUE` and stops the widening. A `Decimal` raises `TypeError`.
    """
    if toward == "difference" and len(values) != 2:
        raise ValueError("a difference needs two operands")
    _refuse_decimal([*values, *beside])
    return _operands(values, unit=unit, toward=toward, beside=beside)


# The derivation layer.


def _checked(*figures: object) -> None:
    for figure in figures:
        if not isinstance(figure, Printed) or figure._legacy is not None:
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


def difference(first: Printed, latest: Printed) -> Printed:
    """`latest` less `first`, from the printed figures; in percentage points for a
    per-cent unit. No value when either reads no value."""
    _checked(first, latest)
    unit = _one_unit((first, latest))
    out = _POINTS if unit.kind in _PER_CENT_KINDS else unit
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


def share(part: Printed, whole: Printed) -> Printed:
    """`part` as a per cent of `whole`, from the printed figures, rounded once to three
    figures. No value when `whole` reads zero or either reads no value."""
    _checked(part, whole)
    if part.amount is None or not whole.amount:
        return _no_value(_PERCENT)
    return _ratio(_CONTEXT.divide(part.amount * 100, whole.amount))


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


def figure(value: Number, *, unit: UnitReading, signed: bool = False) -> str:
    """One value as text at its own three figures; `NO_VALUE` for a value that is no
    finite number."""
    shown = _lone(value, unit)
    return shown.signed if signed else shown.text


def figures(
    values: Sequence[Number], *, unit: UnitReading, signed: bool = False
) -> tuple[str, ...]:
    """Each of `values` as `figure` prints it. A value prints one way everywhere, so
    two values that differ past their third figure print alike."""
    return tuple(figure(value, unit=unit, signed=signed) for value in values)


def percent(fraction: float) -> str:
    """A fraction as per cent: 0.0412 reads "4.12%"."""
    return figure(fraction, unit=_FRACTION)


# Legacy wrappers over the two layers, for callers that have not moved to them.


@dataclass(frozen=True, kw_only=True)
class ChangeFigures:
    """`change_figures`' texts and the numbers they read, in the caller's units.

    `absolute` is `difference` of the printed endpoints; `percent` is their
    `relative_change`, or None where `change_figures` states none. `others` are the
    values printed beside the endpoints, in order. The `*_value` fields are None where
    the text is `NO_VALUE`.
    """

    first: str
    latest: str
    absolute: str
    percent: str | None
    others: tuple[str, ...] = ()
    first_value: Decimal | None = None
    latest_value: Decimal | None = None
    absolute_value: Decimal | None = None


@dataclass(frozen=True, kw_only=True)
class SumFigures:
    """`sum_figures`' texts: `total` is `total` of the printed `parts`. `part_values` and
    `total_value` are the numbers they read, in the caller's units; None where the
    text is `NO_VALUE`."""

    parts: tuple[str, ...]
    total: str
    part_values: tuple[Decimal | None, ...] = ()
    total_value: Decimal | None = None


def _in_units(amount: Decimal | None, unit: UnitReading) -> Decimal | None:
    return None if amount is None else _CONTEXT.divide(amount, _factor(unit))


def printed_figures(values: Sequence[Number], *, unit: UnitReading) -> tuple[Printed, ...]:
    """Each of `values` as `printed` prints it; a Decimal is accepted until every caller
    derives through the layers."""
    return tuple(_lone(value, unit) for value in values)


def percent_change(fraction: Number) -> str:
    """A relative change stored as a fraction, signed and rounded once to three figures
    as `relative_change` is: 0.78 reads "+78.0%", and 561.81 reads "+56,200%"."""
    return _ratio(_CONTEXT.multiply(_decimal(fraction), Decimal(100))).signed


def share_figures(values: Sequence[Number], *, total: Number) -> tuple[str, ...]:
    """Each of `values` as a per cent of `total`, rounded once to three figures as
    `share` is."""
    whole = _decimal(total)
    if whole == 0:
        raise ValueError("a share needs a non-zero total")
    return tuple(_ratio(_CONTEXT.divide(_decimal(value) * 100, whole)).text for value in values)


def change_figures(
    *,
    first: Number,
    latest: Number,
    unit: UnitReading,
    others: Sequence[Number] = (),
    relative: bool = True,
) -> ChangeFigures:
    """`printed_operands([first, latest], toward="difference", beside=others)`, their
    `difference`, and their `relative_change` for a money, count or rate unit with a
    positive `first` when `relative` is set."""
    (start, end), beside = _operands([first, latest], unit=unit, toward="difference", beside=others)
    change = difference(start, end)
    stated = (
        relative
        and unit.kind in _PERCENT_KINDS
        and _finite(first)
        and _decimal(first) > 0
        and bool(start.amount)
        and change.amount is not None
    )
    return ChangeFigures(
        first=start.text,
        latest=end.text,
        absolute=change.signed,
        percent=relative_change(start, end).signed if stated else None,
        others=tuple(figure.text for figure in beside),
        first_value=start.value,
        latest_value=end.value,
        absolute_value=_in_units(change.amount, unit),
    )


def sum_figures(parts: Sequence[Number], *, unit: UnitReading) -> SumFigures:
    """`printed_operands(parts, toward="sum")` and their `total`."""
    if not parts:
        raise ValueError("a sum needs at least one part")
    printed_parts, _ = _operands(parts, unit=unit, toward="sum", beside=())
    summed = total(printed_parts)
    return SumFigures(
        parts=tuple(part.text for part in printed_parts),
        total=summed.text,
        part_values=tuple(part.value for part in printed_parts),
        total_value=summed.value,
    )


def _from_value(value: Decimal, unit: UnitReading) -> Printed:
    """A figure a caller printed, from the number it reads in `unit`, at its own three
    figures or the finest digit it holds, whichever is finer."""
    amount = _effective(value, unit)
    if not amount:
        return _sealed(amount, unit=unit, exponent=0, word=0)
    exponent = min(_last_digit(amount), _own(amount, unit.kind)[1])
    return _sealed(amount, unit=unit, exponent=exponent, word=_word_of(abs(amount), unit.kind))


def printed_change(first: Decimal, latest: Decimal, *, unit: UnitReading) -> Printed:
    """`difference` of two figures a caller printed, given as the numbers they read in
    `unit`; its `text` is signed, as the change line prints it."""
    change = difference(_from_value(first, unit), _from_value(latest, unit))
    return Printed(change.signed, _in_units(change.amount, unit))


def series_summary(
    *,
    first: SeriesPoint,
    latest: SeriesPoint,
    lowest: SeriesPoint,
    highest: SeriesPoint,
    unit: UnitReading,
    label: str | None = None,
) -> str:
    """One series as a line, such as "Kenya: first 4.968% (2015), latest 4.860% (2022),
    lowest -0.273% (2020), highest 7.590% (2021); change -0.108 percentage points".

    The endpoints print as the operands of their change and the extremes beside them
    (`printed_operands`), so the change is their `difference`. A money, count or rate
    unit whose first figure reads above zero adds their `relative_change` in brackets
    ("change +US$851 (+77.9%)"). A series of one valued period, whose first and latest
    are the same point, reads as that value alone ("Kenya: US$412.3 million (2015)").
    `label` names the series and is left out for a chart of one.
    """
    head = f"{label}: " if label else ""
    if first.period == latest.period:
        return f"{head}{figure(first.value, unit=unit)} ({first.period})"
    (start, end), (low, high) = _operands(
        [first.value, latest.value],
        unit=unit,
        toward="difference",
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
    if unit.kind in _PERCENT_KINDS and start.amount is not None and start.amount > 0:
        moved = f"{moved} ({relative_change(start, end).signed})"
    return f"{head}{', '.join(parts)}; change {moved}"
