"""What the reader is told where an accepted plan is in other prices than the user asked for."""

from __future__ import annotations

from collections.abc import Collection

from harness.cards.units.offer import offered_unit_refusal, unit_offer, unit_phrase
from harness.pipeline.evidence.spoken import PricesSaid
from harness.pipeline.prices import shares_of_money
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import upstream
from harness.plan.state.slot import SessionState
from harness.turn.price_gate import plan_money, prices_asked
from harness.turn.slots.units import PartMoney, held_currency_offers
from harness.wire.units import UnitChoice, UnitOffer, UnitPrices


def _offers(offer: UnitOffer, currency: str, said: PricesSaid) -> bool:
    """Whether `offer` holds money in `currency` in one of the prices `said`."""
    if said.current:
        units = [UnitChoice(currency=currency, prices=UnitPrices.CURRENT)]
    elif said.years:
        units = [
            UnitChoice(currency=currency, prices=UnitPrices.CONSTANT, base_year=year)
            for year in said.years
        ]
    else:
        return any(
            each.code == currency and UnitPrices.CONSTANT in each.prices
            for each in offer.currencies
        )
    return any(offered_unit_refusal(offer, unit) is None for unit in units)


def share_prices(
    state: SessionState, plan: Plan, stopped: Collection[str] = (), *, only_why: bool = False
) -> tuple[str, ...]:
    """A sentence on the prices the shares of money in `plan` are calculated in, less those of
    the answering steps `stopped`: current ones, with why where the user asked for constant
    prices or an amount beside them is in constant ones, else the prices their amounts have.
    With `only_why`, nothing where there is no reason to give."""
    if plan.translation is None:
        return ()
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    ran = {
        each
        for operation in plan.translation.operations
        if operation.id in plan.translation.terminal and operation.id not in stopped
        for each in upstream(operation.requirement_id, by_id)
    }
    shares = [units for share, units in shares_of_money(plan).items() if share in ran]
    if not shares:
        return ()
    opening = "The share is" if len(shares) == 1 else "The shares are"
    apart = {
        unit_phrase(
            UnitChoice(currency=unit.currency, prices=unit.prices, base_year=unit.base_year)
        )
        for units in shares
        for unit in units
        if unit.currency is not None and unit.prices == "constant" and unit.base_year is not None
    }
    if apart:
        return (
            f"{opening} calculated in {' and '.join(sorted(apart))}, because not all of the "
            f"amounts are published in {CURRENT_PRICES}.",
        )
    if any(unit.prices != "current" for units in shares for unit in units):
        return ()
    asked = prices_asked(state)
    beside = plan_money(state, plan, stopped)
    if (asked is not None and asked.names("constant")) or any(
        each.shown.unit.prices is UnitPrices.CONSTANT for each in beside
    ):
        return (
            f"{opening} calculated in {CURRENT_PRICES}, because each donor's constant prices "
            "use their own price index.",
        )
    return () if only_why else (f"{opening} calculated in {CURRENT_PRICES}.",)


def prices_not_as_asked(state: SessionState, plan: Plan) -> tuple[str, ...]:
    """A sentence on the money of `plan` that is in other prices than this turn's message asks
    for (`prices_asked`), with why; amounts in a unit the user picked later aside. Read off the
    plan accepted, so it holds whatever the planner stated."""
    asked = prices_asked(state)
    if asked is None or not asked.now:
        return ()
    years = asked.said.years

    def is_asked(prices: UnitPrices, base_year: int | None) -> bool:
        return asked.names(prices.value, base_year if years else None)

    currencies = held_currency_offers(state)
    money = plan_money(state, plan, ())
    # A later pick for one amount is the unit of every amount the plan reads with it.
    picked = [each.shown.unit for each in money if prices_asked(state, each.part) is None]
    apart: dict[str, None] = {}
    lacking = False
    off: list[PartMoney] = []
    for each in money:
        unit, block = each.shown.unit, each.part.block
        if unit in picked or is_asked(unit.prices, unit.base_year):
            continue
        off.append(each)
        offer = unit_offer([block], currencies=currencies) if block else None
        apart[unit_phrase(unit, offer)] = None
        lacking = lacking or offer is None or not _offers(offer, unit.currency, asked.said)
    if not off:
        return ()
    if asked.said.current:
        wanted = CURRENT_PRICES
    elif years:
        wanted = f"constant {' or '.join(map(str, sorted(years)))} prices"
    else:
        wanted = CONSTANT_PRICES
    whole = len(off) == len(money)
    if all(each.shown.taken for each in off):
        figures = f"{'The' if whole else 'Some of the'} amounts this was worked out from are"
    else:
        figures = "The figures are" if whole else "Some of the figures are"
    why = (
        f"not all of this data is published in {wanted}"
        if lacking
        else "the plan could not read its amounts together in them"
    )
    return (f"{figures} in {' and '.join(apart)}, not in the {wanted} you asked for: {why}.",)
