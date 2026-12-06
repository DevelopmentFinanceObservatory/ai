"""`UnitReading` and the unit reads."""

from __future__ import annotations

import re
from typing import Literal, NamedTuple

from common.apis.dcid import bare_dcid
from common.reading.price_basis import price_basis_reading
from dfo_frame_grammar.grammar import DEFLATION_BASES

from harness.pipeline.evidence.entities import RetrievalEvidence, StatedUnit
from harness.plan.model.requirements import DatasetRequirement, Unit
from harness.plan.model.text import truncate

# `Severity`, `EvidenceIssueCode` and `EvidenceIssue` live in `harness.plan.terms.records`
# so a `Workflow` can carry its findings; they are re-exported here so the
# compiler and executor keep importing them from this module.
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, Severity

# The longest stretch of an unreadable unit's JSON quoted in an issue.
_UNREADABLE_UNIT_CHARS = 200


# --- Unit ---------------------------------------------------------------------

# Common currency symbols mapped to their ISO-4217 code before the currency
# search runs. Longest symbol first, so "US$" is consumed whole and does not
# leave a stray "$" for the single-character mapping to double-substitute.
_CURRENCY_SYMBOLS: dict[str, str] = {"US$": "USD", "$": "USD", "€": "EUR", "£": "GBP"}

# The ISO-4217 codes a source's unit may name. A closed set rather than any
# three-letter word, so the "per" in "US dollars per capita" is not read as a
# currency; extend it when a source reports in another.
_KNOWN_CURRENCIES = frozenset({"USD", "EUR", "GBP", "JPY", "CNY", "CHF", "CAD", "AUD", "XDR"})

# The unit ids that name a currency structurally, read before any text
# heuristic: Data Commons' `Currency<ISO>` (any ISO-4217 code, so the closed
# set above does not apply), its `USDollar`, this deployment's
# constant-price `Constant<ISO>_<year>`, and the SDG/OECD
# `SDG_CU_<ISO>`/`SDG_CON[_<year>]_<ISO>` family with an optional magnitude
# suffix. The first three are one letter run each, so the letter scan below
# cannot see the code inside them, and the scan reads no basis from `CU` or
# `CON`.
_CURRENCY_DCID = re.compile(r"Currency(?P<currency>[A-Z]{3})")
_CONSTANT_PRICE_DCID = re.compile(r"Constant(?P<currency>[A-Z]{3})_(?P<year>\d{4})")
_SDG_PRICE_BASIS_ID = re.compile(
    r"SDG_(?:(?P<current>CU)|CON(?:_(?P<year>\d{4}))?)_(?P<currency>[A-Z]{3})(?:_[KMB])?"
)
_NAMED_CURRENCY_DCIDS = {"USDollar": "USD"}

# What a unit in international dollars reads as. Purchasing-power-parity
# dollars carry no ISO-4217 code and are not US dollars, though the UN's id
# for them names USD (`undata/UNIT_MEASURE-CR_USD_PPP`), so a `PPP` segment
# of a unit id, or Data Commons' `InternationalDollar`, reads as this rather
# than as the currency beside it. A unit's text reads the same way when it
# says "PPP", "purchasing power parity" or "international dollars", whatever
# symbol it carries, before any symbol maps to a currency.
_PPP = "PPP"
_PPP_DCIDS = frozenset({"InternationalDollar"})
_PPP_TEXT = re.compile(
    r"\bPPP\b|purchasing[\s-]+power[\s-]+parity|international\s+(?:dollars?|\$)", re.IGNORECASE
)

# A run of letters, in either case. Not `\b`-delimited words: `_` is a word
# character, so a word boundary cannot see the "USD" in "SDG_CU_USD_M". The
# closed currency set above is what keeps a bare letter scan safe.
_LETTER_RUNS = re.compile(r"[A-Za-z]+")

# The words a unit's text uses for each price basis, and the shape of a base
# year. `PriceBasis` is `Unit.prices`' own vocabulary.
PriceBasis = Literal["current", "constant"]
_CONSTANT_WORDS = frozenset({"constant", "real", "deflated"})
_CURRENT_WORDS = frozenset({"current", "nominal"})
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


class UnitReading(NamedTuple):
    """What a source's unit states: a currency, a price basis, and a base year,
    each `None` when the unit does not state it."""

    currency: str | None = None
    prices: PriceBasis | None = None
    base_year: int | None = None


def _read_unit(evidence: RetrievalEvidence, described: str) -> UnitReading:
    """Read the unit `evidence` states: what `_structured_reading` reads, and
    whatever that leaves unstated from the unit's text."""
    structured = _structured_reading(evidence)
    if evidence.stated_unit is not None:
        return structured
    prices, base_year = (
        (structured.prices, structured.base_year)
        if structured.prices is not None
        else _detect_price_basis(described)
    )
    currency = structured.currency or (
        _PPP
        if _PPP_TEXT.search(described)
        else _detect_currency(evidence.unit_ref, evidence.unit_label)
    )
    return UnitReading(currency, prices, base_year)


def _structured_reading(evidence: RetrievalEvidence) -> UnitReading:
    """What `evidence`'s unit states outside its text: a field-by-field unit as it
    stands, else a unit dcid by its structure.

    A retrieved series states its unit in these two forms alone, a request
    object or a ref, and no label, so this is the reading a discovered source
    and the manifest that later retrieves it share.
    """
    if (stated := evidence.stated_unit) is not None:
        return UnitReading(stated.currency, stated.prices, stated.base_year)
    return read_unit_dcid(evidence.unit_ref)


def read_unit_dcid(ref: str | None) -> UnitReading:
    """The currency and price basis a unit id's own structure names."""
    if ref is None:
        return UnitReading()
    dcid = bare_dcid(ref)
    if dcid in _PPP_DCIDS or _PPP in _LETTER_RUNS.findall(dcid):
        return UnitReading(currency=_PPP)
    if match := _CURRENCY_DCID.fullmatch(dcid):
        return UnitReading(currency=match["currency"])
    if match := _CONSTANT_PRICE_DCID.fullmatch(dcid):
        return UnitReading(match["currency"], "constant", int(match["year"]))
    if match := _SDG_PRICE_BASIS_ID.fullmatch(dcid):
        return _sdg_unit_reading(match)
    return UnitReading(currency=_NAMED_CURRENCY_DCIDS.get(dcid))


def read_unit_currency(ref: str | None, label: str | None) -> str | None:
    """The currency a unit names, `None` when it names none.

    Read the way `check_evidence` reads a source's currency: by the unit id's
    structure (`read_unit_dcid`), then `PPP` when `label` says purchasing
    power parity, then the first known ISO-4217 code in the id or `label`.
    """
    return read_unit_dcid(ref).currency or (
        _PPP if label and _PPP_TEXT.search(label) else _detect_currency(ref, label)
    )


def _sdg_unit_reading(match: re.Match[str]) -> UnitReading:
    """The currency and price basis an `_SDG_PRICE_BASIS_ID` match names."""
    if match["current"]:
        return UnitReading(match["currency"], "current")
    year = match["year"]
    return UnitReading(match["currency"], "constant", int(year) if year else None)


def _detect_currency(*parts: str | None) -> str | None:
    """The first known ISO-4217 currency code named in `parts`, if any."""
    text = " ".join(part for part in parts if part)
    for symbol in sorted(_CURRENCY_SYMBOLS, key=len, reverse=True):
        text = text.replace(symbol, f" {_CURRENCY_SYMBOLS[symbol]} ")
    for token in _LETTER_RUNS.findall(text):
        if token.upper() in _KNOWN_CURRENCIES:
            return token.upper()
    return None


def _detect_price_basis(text: str) -> tuple[PriceBasis | None, int | None]:
    """The price basis and base year a unit's text states, either `None` when it does not.

    A text heuristic over the unit's words: a text naming both bases states
    neither. The base year is missing from the search surface entirely
    (issue #193), so it is read here only when the text happens to carry it.
    """
    words = {token.casefold() for token in _LETTER_RUNS.findall(text)}
    constant, current = bool(words & _CONSTANT_WORDS), bool(words & _CURRENT_WORDS)
    basis: PriceBasis | None = None
    if constant != current:
        basis = "constant" if constant else "current"
    years = _YEAR.findall(text)
    return basis, int(years[0]) if len(years) == 1 else None


def _unit_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence
) -> list[EvidenceIssue]:
    """The findings on whether the unit `evidence` states is the one `requirement` asks for,
    checking its currency, then its price basis. Empty when the requirement states no unit."""
    unit = requirement.unit
    if unit is None:
        return []
    described = _describe_unit(evidence)
    currency, basis, base_year = _read_unit(evidence, described)
    issues: list[EvidenceIssue] = []
    if currency == unit.currency:
        stated = f" in {basis} prices" if basis is not None else ""
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.UNIT_MATCHES,
                severity=Severity.INFO,
                requirement_id=requirement.id,
                detail=f"the source's unit {described!r} names {unit.currency}{stated}",
                found=described,
                required=unit.model_dump(),
            )
        )
    elif currency is not None:
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.UNIT_MISMATCH,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail=(
                    f"the source's unit {described!r} names {currency}, "
                    f"the requirement asks for {unit.currency}"
                ),
                found=currency,
                required=unit.currency,
            )
        )
    else:
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.UNIT_UNVERIFIED,
                # At manifest origin the manifest is the record of what was
                # actually retrieved, so an unrecognisable or absent unit there
                # is not merely unconfirmed; at discovery it is only a note for
                # the approval summary.
                severity=Severity.ERROR if evidence.origin == "manifest" else Severity.WARNING,
                requirement_id=requirement.id,
                detail=_unverified_detail(evidence, described),
                found=described
                or truncate("; ".join(evidence.disagreeing_units), _UNREADABLE_UNIT_CHARS)
                or None,
                required=unit.model_dump(),
            )
        )
        if evidence.unit_disagreement or evidence.unreadable_unit:
            # UNIT_UNVERIFIED names the cause; a price-basis finding would contradict it.
            return issues
    issues.extend(
        _price_basis_issues(
            requirement,
            unit,
            described,
            UnitReading(currency, basis, base_year),
            structured=_structured_reading(evidence),
        )
    )
    return issues


def _unverified_detail(evidence: RetrievalEvidence, described: str) -> str:
    """Why `evidence`'s unit could not be checked against a currency."""
    if described:
        return f"the source's unit {described!r} names no recognisable currency"
    reasons = []
    if evidence.unit_disagreement:
        reasons.append("the source's series state different units")
    if evidence.unreadable_unit:
        reasons.append(f"the source's unit {evidence.unreadable_unit} could not be read")
    return " and ".join(reasons) or "the source states no unit"


def _unit_wording(unit: str | StatedUnit) -> str:
    """A unit as the issues quote it, without a basis the frame grammar does not name."""
    if isinstance(unit, str):
        return unit
    return price_basis_reading(
        currency=unit.currency,
        prices=unit.prices,
        base_year=unit.base_year,
        deflation_basis=unit.deflation_basis if unit.deflation_basis in DEFLATION_BASES else None,
    )


def _describe_unit(evidence: RetrievalEvidence) -> str:
    """The unit `evidence` states, as the issues quote it. The wording omits a
    basis the frame grammar does not name, and says so when series were deflated
    by different parties' prices."""
    if (stated := evidence.stated_unit) is not None:
        reading = _unit_wording(stated)
        return (
            f"{reading}, deflated by different parties' prices"
            if evidence.mixed_deflation
            else reading
        )
    return " ".join(part for part in (evidence.unit_ref, evidence.unit_label) if part)


def _price_basis_issues(
    requirement: DatasetRequirement,
    unit: Unit,
    described: str,
    reading: UnitReading,
    *,
    structured: UnitReading,
) -> list[EvidenceIssue]:
    """Whether the price basis the source's unit states is the one required.

    `reading` is the unit as `_read_unit` reads it, its text included, and
    `structured` the part a retrieved series repeats (`_structured_reading`).
    A unit stating the other basis, or constant prices of another base
    year, is an error however it states it.

    A current-price requirement is met by a unit stating current prices, and
    one stating no basis is a warning: a bare currency ref such as
    `CurrencyUSD` names none, and an error would block every plan over one.

    No operation restates a series in other prices, so a constant-price
    requirement is met only by a unit that states constant prices of its
    base year outside its text, by a request object or a unit id such as
    `ConstantUSD_2024`. A unit stating no basis, no base year, or constant
    prices in its label alone is an error. The manifest carries no label, so
    a source accepted on its label would be refused once retrieved, and an
    answer over a source of unknown base year could claim a year it does not
    have.
    """
    basis, base_year = reading.prices, reading.base_year
    required = unit.model_dump()
    severity = Severity.ERROR if unit.prices == "constant" else Severity.WARNING

    def unverified(why: str) -> list[EvidenceIssue]:
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.UNIT_PRICE_BASIS_UNVERIFIED,
                severity=severity,
                requirement_id=requirement.id,
                detail=f"the source's unit {described!r} {why}",
                found=described or None,
                required=required,
            )
        ]

    def mismatch(
        found: str, stated: PriceBasis | int, asked: PriceBasis | int | None
    ) -> list[EvidenceIssue]:
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.UNIT_PRICE_BASIS_MISMATCH,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail=f"the source's unit {described!r} states {found}",
                found=stated,
                required=asked,
            )
        ]

    asked = f"the requirement asks for {_prices_words(unit)}"
    if basis is None:
        return unverified(f"does not state whether its prices are current or constant; {asked}")
    if basis != unit.prices:
        return mismatch(f"{basis} prices, {asked}", basis, unit.prices)
    if unit.prices == "current":
        return []
    if base_year is not None and base_year != unit.base_year:
        return mismatch(f"constant {base_year} prices, {asked}", base_year, unit.base_year)
    if base_year is None or structured.prices != "constant":
        stated = (
            "states constant prices but no base year"
            if base_year is None
            else f"states constant {base_year} prices only in its label, which a retrieved "
            "series does not carry"
        )
        return unverified(f"{stated}; {asked}")
    return []


def _prices_words(unit: Unit) -> str:
    """The prices `unit` asks for, in words for an issue's detail."""
    if unit.prices == "current":
        return "current prices"
    return f"constant {unit.base_year} prices"


# --- Source -------------------------------------------------------------------


_WORD_CHAR = re.compile(r"[^\W_]", re.UNICODE)
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z0-9])(?=[A-Z][a-z])")

# Unicode general categories for a combining mark: nonspacing (Mn), spacing
# combining (Mc), and enclosing (Me). Python's `re` has no `\p{M}` class, so
# `_words` below scans `unicodedata.category` directly rather than folding
# marks into a regex.
_COMBINING_CATEGORIES = frozenset({"Mn", "Mc", "Me"})
