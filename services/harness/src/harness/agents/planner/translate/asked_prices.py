"""What the reader is told where an accepted plan is in other prices than the user asked for."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from harness.cards.units.offer import offered_unit_refusal, unit_offer, unit_phrase
from harness.pipeline.evidence.named_prices import named_prices
from harness.pipeline.evidence.spoken import PricesSaid
from harness.pipeline.evidence.units import UnitReading
from harness.pipeline.prices import shares_of_money
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import Plan, share_ids
from harness.plan.model.requirements import QuotientRequirement, upstream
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


def _opening(shares: Collection[str], ratios: Collection[str], *, of_change: bool) -> str:
    """How a sentence on `shares`, those of them in `ratios` ratios, starts. `of_change` says
    they divide changes over time."""
    of = " based on changes over time" if of_change else ""
    if len(shares) == 1:
        return f"The ratio{of} is" if ratios else f"The share{of} is"
    if len(ratios) == len(shares):
        return f"The ratios{of} are"
    return f"The shares and ratios{of} are" if ratios else f"The shares{of} are"


def _shares_shown(plan: Plan, stopped: Collection[str]) -> dict[str, frozenset[UnitReading]]:
    """The units of the shares and ratios of money in `plan`
    (`harness.pipeline.prices.shares_of_money`) that its answers show or are calculated from,
    less those of the answering steps `stopped`."""
    if plan.translation is None:
        return {}
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    ran = {
        each
        for operation in plan.translation.operations
        if operation.id in plan.translation.terminal and operation.id not in stopped
        for each in upstream(operation.requirement_id, by_id)
    }
    return {share: units for share, units in shares_of_money(plan).items() if share in ran}


def share_prices(state: SessionState, plan: Plan, stopped: Collection[str] = ()) -> tuple[str, ...]:
    """What the reader is told of the prices the shares and ratios of money in `plan` are
    calculated in, less those of the answering steps `stopped`: a sentence on those in the prices
    of a share (`harness.plan.model.plan.share_ids`), and one on those of changes over time, in
    the prices of the changes.

    The first says current prices, with why where the user asked for
    constant prices or an amount beside them is in constant ones, else the prices their amounts
    have, with why where pricing found that not all of these have current ones
    (`harness.plan.model.requirements.MoneyShare`)."""
    shown = _shares_shown(plan, stopped)
    of_levels = share_ids(plan)
    levels = {share: units for share, units in shown.items() if share in of_levels}
    changes = {share: units for share, units in shown.items() if share not in of_levels}
    return (
        *_prices_said(state, plan, stopped, levels, of_change=False),
        *_prices_said(state, plan, stopped, changes, of_change=True),
    )


def _prices_said(
    state: SessionState,
    plan: Plan,
    stopped: Collection[str],
    shares: Mapping[str, frozenset[UnitReading]],
    *,
    of_change: bool,
) -> tuple[str, ...]:
    """`share_prices` for `shares`, shares and ratios with the units of their amounts. Those
    `of_change` take the prices of the changes they divide, which need no reason."""
    units = {unit for each in shares.values() for unit in each}
    constant = {
        unit_phrase(
            UnitChoice(currency=unit.currency, prices=unit.prices, base_year=unit.base_year)
        )
        for unit in units
        if unit.currency is not None and unit.prices == "constant" and unit.base_year is not None
    }
    if not shares or (not constant and any(unit.prices != "current" for unit in units)):
        return ()
    ratios = {each for each in shares if isinstance(plan.requirement(each), QuotientRequirement)}
    why = None
    if constant and not of_change:
        if any(not each.in_current and each.requirement_id in shares for each in plan.money_shares):
            why = f"not all of the amounts are published in {CURRENT_PRICES}"
    elif not of_change:
        # The user's words, whichever amount they are bound to: a share follows them for none.
        named = named_prices()
        if (named is not None and named.names("constant")) or any(
            each.shown.unit.prices is UnitPrices.CONSTANT
            for each in plan_money(state, plan, stopped)
        ):
            why = (
                "the constant prices of each amount can use a price index of their own"
                if ratios
                else "each donor's constant prices use their own price index"
            )
    said = f"{_opening(shares, ratios, of_change=of_change)} calculated in "
    said += " and ".join(sorted(constant)) or CURRENT_PRICES
    return (f"{said}, because {why}." if why else f"{said}.",)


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
