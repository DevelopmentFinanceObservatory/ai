from __future__ import annotations

import re
from typing import Any, Literal, NamedTuple

from common.apis.dcid import bare_dcid
from common.reading.price_basis import price_basis_reading
from dfo_frame_grammar.grammar import DEFLATION_BASES

from harness.pipeline.evidence.entities import RetrievalEvidence, StatedUnit
from harness.plan.model.requirements import DatasetRequirement, Unit
from harness.plan.model.text import truncate
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, Severity

UNREADABLE_UNIT_CHARS = 200


# Longest symbol first, so "US$" is consumed whole and does not leave a stray "$".
_CURRENCY_SYMBOLS: dict[str, str] = {"US$": "USD", "$": "USD", "€": "EUR", "£": "GBP"}

# A closed set rather than any three-letter word, so the "per" in "US dollars per capita" is not
# read as a currency.
_KNOWN_CURRENCIES = frozenset({"USD", "EUR", "GBP", "JPY", "CNY", "CHF", "CAD", "AUD", "XDR"})

# The letter scan below cannot see the currency inside `Currency<ISO>`, `USDollar` and
# `Constant<ISO>_<year>`, and reads no price basis from the `CU` or `CON` of an SDG unit id.
_CURRENCY_DCID = re.compile(r"Currency(?P<currency>[A-Z]{3})")
_CONSTANT_PRICE_DCID = re.compile(r"Constant(?P<currency>[A-Z]{3})_(?P<year>\d{4})")
_SDG_PRICE_BASIS_ID = re.compile(
    r"SDG_(?:(?P<current>CU)|CON(?:_(?P<year>\d{4}))?)_(?P<currency>[A-Z]{3})(?:_[KMB])?"
)
_NAMED_CURRENCY_DCIDS = {"USDollar": "USD"}

# What a unit in international dollars reads as. They have no ISO-4217 code and are not US dollars,
# though the UN's id for them names USD (`undata/UNIT_MEASURE-CR_USD_PPP`), so PPP is read before
# any symbol or code beside it.
PPP = "PPP"
_PPP_DCIDS = frozenset({"InternationalDollar"})
PPP_TEXT = re.compile(
    r"\bPPP\b|purchasing[\s-]+power[\s-]+parity|international\s+(?:dollars?|\$)", re.IGNORECASE
)

# A run of letters, in either case. Not `\b`-delimited words: `_` is a word
# character, so a word boundary cannot see the "USD" in "SDG_CU_USD_M". The
# closed currency set above is what keeps a bare letter scan safe.
_LETTER_RUNS = re.compile(r"[A-Za-z]+")

PriceBasis = Literal["current", "constant"]
_CONSTANT_WORDS = frozenset({"constant", "real", "deflated"})
_CURRENT_WORDS = frozenset({"current", "nominal"})
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


class UnitReading(NamedTuple):
    currency: str | None = None
    prices: PriceBasis | None = None
    base_year: int | None = None


def read_unit(evidence: RetrievalEvidence, described: str) -> UnitReading:
    structured = _structured_reading(evidence)
    if evidence.stated_unit is not None:
        return structured
    prices, base_year = (
        (structured.prices, structured.base_year)
        if structured.prices is not None
        else _detect_price_basis(described)
    )
    currency = structured.currency or (
        PPP
        if PPP_TEXT.search(described)
        else _detect_currency(evidence.unit_ref, evidence.unit_label)
    )
    return UnitReading(currency, prices, base_year)


def _structured_reading(evidence: RetrievalEvidence) -> UnitReading:
    """What `evidence`'s unit states outside its text.

    A retrieved series states its unit in these forms alone, with no label, so this is the reading a
    discovered source and the manifest that later retrieves it share.
    """
    if (stated := evidence.stated_unit) is not None:
        return UnitReading(stated.currency, stated.prices, stated.base_year)
    return read_unit_dcid(evidence.unit_ref)


def read_unit_dcid(ref: str | None) -> UnitReading:
    if ref is None:
        return UnitReading()
    dcid = bare_dcid(ref)
    if dcid in _PPP_DCIDS or PPP in _LETTER_RUNS.findall(dcid):
        return UnitReading(currency=PPP)
    if match := _CURRENCY_DCID.fullmatch(dcid):
        return UnitReading(currency=match["currency"])
    if match := _CONSTANT_PRICE_DCID.fullmatch(dcid):
        return UnitReading(match["currency"], "constant", int(match["year"]))
    if match := _SDG_PRICE_BASIS_ID.fullmatch(dcid):
        return _sdg_unit_reading(match)
    return UnitReading(currency=_NAMED_CURRENCY_DCIDS.get(dcid))


def read_unit_currency(ref: str | None, label: str | None) -> str | None:
    """The currency a unit names, read the way `check_evidence` reads a source's: by the id's
    structure, then PPP in `label`, then the first known code in either.
    """
    return read_unit_dcid(ref).currency or (
        PPP if label and PPP_TEXT.search(label) else _detect_currency(ref, label)
    )


def _sdg_unit_reading(match: re.Match[str]) -> UnitReading:
    if match["current"]:
        return UnitReading(match["currency"], "current")
    year = match["year"]
    return UnitReading(match["currency"], "constant", int(year) if year else None)


def _detect_currency(*parts: str | None) -> str | None:
    text = " ".join(part for part in parts if part)
    for symbol in sorted(_CURRENCY_SYMBOLS, key=len, reverse=True):
        text = text.replace(symbol, f" {_CURRENCY_SYMBOLS[symbol]} ")
    for token in _LETTER_RUNS.findall(text):
        if token.upper() in _KNOWN_CURRENCIES:
            return token.upper()
    return None


def _detect_price_basis(text: str) -> tuple[PriceBasis | None, int | None]:
    """The price basis and base year a unit's text states. A text naming both bases states neither."""
    words = {token.casefold() for token in _LETTER_RUNS.findall(text)}
    constant, current = bool(words & _CONSTANT_WORDS), bool(words & _CURRENT_WORDS)
    basis: PriceBasis | None = None
    if constant != current:
        basis = "constant" if constant else "current"
    years = _YEAR.findall(text)
    return basis, int(years[0]) if len(years) == 1 else None


def unit_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence
) -> list[EvidenceIssue]:
    unit = requirement.unit
    stated_or_searched = unit or requirement.search_unit
    if stated_or_searched is None:
        return []
    asked = stated_or_searched.currency
    required: str | dict[str, Any] = unit.model_dump() if unit is not None else asked
    described = describe_unit(evidence)
    currency, basis, base_year = read_unit(evidence, described)
    issues: list[EvidenceIssue] = []
    if currency == asked:
        stated = f" in {basis} prices" if basis is not None else ""
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.UNIT_MATCHES,
                severity=Severity.INFO,
                requirement_id=requirement.id,
                detail=f"the source's unit {described!r} names {asked}{stated}",
                found=described,
                required=required,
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
                    f"the requirement asks for {asked}"
                ),
                found=currency,
                required=asked,
            )
        )
    else:
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.UNIT_UNVERIFIED,
                # The manifest is the record of what was retrieved, so an unrecognisable or absent
                # unit there is not merely unconfirmed; at discovery it is a note for the approval
                # summary.
                severity=Severity.ERROR if evidence.origin == "manifest" else Severity.WARNING,
                requirement_id=requirement.id,
                detail=_unverified_detail(evidence, described),
                found=described
                or truncate("; ".join(evidence.disagreeing_units), UNREADABLE_UNIT_CHARS)
                or None,
                required=required,
            )
        )
        if evidence.unit_disagreement or evidence.unreadable_unit:
            # UNIT_UNVERIFIED names the cause; a price-basis finding would contradict it.
            return issues
    if unit is None:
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
    if described:
        return f"the source's unit {described!r} names no recognisable currency"
    reasons = []
    if evidence.unit_disagreement:
        reasons.append("the source's series state different units")
    if evidence.unreadable_unit:
        reasons.append(f"the source's unit {evidence.unreadable_unit} could not be read")
    return " and ".join(reasons) or "the source states no unit"


def unit_wording(unit: str | StatedUnit) -> str:
    if isinstance(unit, str):
        return unit
    return price_basis_reading(
        currency=unit.currency,
        prices=unit.prices,
        base_year=unit.base_year,
        deflation_basis=unit.deflation_basis if unit.deflation_basis in DEFLATION_BASES else None,
    )


def describe_unit(evidence: RetrievalEvidence) -> str:
    if (stated := evidence.stated_unit) is not None:
        reading = unit_wording(stated)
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

    For current prices a unit stating no basis is a warning: a bare `CurrencyUSD` names none, and an
    error would block every plan over one.

    No operation restates a series in other prices, so constant prices are met only by a unit that
    states them and their base year outside its text (`structured`). The manifest has no label, so a
    source accepted on its label would be refused once retrieved.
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
    if unit.prices == "current":
        return "current prices"
    return f"constant {unit.base_year} prices"


WORD_CHAR = re.compile(r"[^\W_]", re.UNICODE)
CAMEL_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z0-9])(?=[A-Z][a-z])")

# Python's `re` has no class for combining marks, so `_words` reads `unicodedata.category`.
COMBINING_CATEGORIES = frozenset({"Mn", "Mc", "Me"})
