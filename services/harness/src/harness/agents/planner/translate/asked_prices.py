"""What the reader is told where an accepted plan is in other prices than the user asked for."""

from __future__ import annotations

from harness.cards.units.offer import offered_unit_refusal, unit_offer, unit_phrase
from harness.pipeline.evidence.spoken import PricesSaid
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import Plan
from harness.plan.state.slot import SessionState
from harness.turn.price_gate import _words_for_all as asked_prices
from harness.turn.price_gate import plan_money
from harness.turn.slots.units import held_currency_offers, price_decision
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


def prices_not_as_asked(state: SessionState, plan: Plan) -> tuple[str, ...]:
    """A sentence on the money of `plan` that is in other prices than this turn's message asks
    for, by the one reading of the user's words pricing takes, with why; a unit the user picked
    aside. Read off the plan accepted, so it holds whatever the planner stated."""
    asked = asked_prices(state)
    if asked is None or not asked.now:
        return ()
    years = asked.said.years

    def is_asked(prices: UnitPrices, base_year: int | None) -> bool:
        return asked.names(prices.value, base_year if years else None)

    currencies = held_currency_offers(state)
    money = plan_money(state, plan, ())
    apart: dict[str, None] = {}
    lacking = False
    count = 0
    for each in money:
        unit, block = each.shown.unit, each.part.block
        held = price_decision(state, each.part.key, each.part.spec_id) or {}
        picked = held.get("source") == "user" and held.get("unit") == unit.model_dump(
            mode="json", exclude_none=True
        )
        if picked or is_asked(unit.prices, unit.base_year):
            continue
        count += 1
        offer = unit_offer([block], currencies=currencies) if block else None
        apart[unit_phrase(unit, offer)] = None
        lacking = lacking or offer is None or not _offers(offer, unit.currency, asked.said)
    if not count:
        return ()
    if asked.said.current:
        wanted = CURRENT_PRICES
    elif years:
        wanted = f"constant {' or '.join(map(str, sorted(years)))} prices"
    else:
        wanted = CONSTANT_PRICES
    figures = "The figures are" if count == len(money) else "Some of the figures are"
    why = (
        f"not all of this data is published in {wanted}"
        if lacking
        else "the plan could not read its amounts together in them"
    )
    return (f"{figures} in {' and '.join(apart)}, not in the {wanted} you asked for: {why}.",)
