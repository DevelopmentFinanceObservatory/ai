"""Turn unit slots: the unit reads, served units, price decisions, unit defaults and card unit offers a turn keeps."""

from __future__ import annotations

import logging
import operator
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Final, Literal, NamedTuple

from common.apis.identity_view import is_version_2
from pydantic import BaseModel, Field, ValidationError

from harness.cards.records.text import SearchReading
from harness.cards.units.offer import offered_unit_refusal, served_unit, unit_offer
from harness.cards.units.price_decisions import (
    PRICES_BEFORE_DECISIONS,
    HeldUnit,
    Part,
    decided,
    decision_keys,
    merged_decisions,
    merged_links,
    part_key,
    read_decision,
    replaces,
    user_priced_parts,
)
from harness.cards.units.prices import open_prices
from harness.pipeline.prices import UNIT_SLOT_PREFIX, USER_PRICES_SLOT_PREFIXES, plan_unit
from harness.pipeline.surface.context import current_user_message
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.requirements import DatasetRequirement, Unit
from harness.plan.search.dataset_definition import (
    HeldCurrencies,
    PartRecords,
    held_currency_map,
)
from harness.plan.search.part_reads import count_block, prices_bound
from harness.plan.state.plan_slots import (
    aligned_pins,
    earlier_block,
    earlier_blocks,
    recorded_identity,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import held_sources
from harness.plan.terms.workflow import SelectedSource
from harness.turn.events import APPROVE_UNIT_OFFERS_SLOT
from harness.turn.slots.keys import (
    ORCHESTRATOR_CURRENCIES_SLOT,
    ORCHESTRATOR_DEFINITIONS_SLOT,
    ORCHESTRATOR_MONEY_CHOSEN_SLOT,
    ORCHESTRATOR_MONEY_SHOWN_SLOT,
    ORCHESTRATOR_PRICE_DECISIONS_SLOT,
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
    ORCHESTRATOR_SEARCHES_SLOT,
    ORCHESTRATOR_SPECS_SLOT,
    ORCHESTRATOR_UNIT_DEFAULTS_SLOT,
    ORCHESTRATOR_UNIT_READ_SLOT,
    ORCHESTRATOR_UNIT_REREAD_SLOT,
    ORCHESTRATOR_UNIT_SERVED_SLOT,
    ORCHESTRATOR_UNIT_SETTLED_SLOT,
    ORCHESTRATOR_UNSHOWN_PRICES_SLOT,
)
from harness.wire.units import UnitChoice, UnitOffer, UnitPrices

logger = logging.getLogger(__name__)


def _turn_readings(state: SessionState) -> list[tuple[SearchReading, Mapping[str, Any]]]:
    """Each reading of the turn with a spec_id, with its stored spec block, oldest first."""
    specs = ORCHESTRATOR_SPECS_SLOT.read(state)
    found = []
    for stored in ORCHESTRATOR_SEARCHES_SLOT.read(state):
        reading = SearchReading.model_validate(stored)
        block = specs.get(reading.spec_id) if reading.spec_id is not None else None
        if block is not None:
            found.append((reading, block))
    return found


def unit_settled(state: SessionState) -> frozenset[str]:
    """The spec_ids whose unit the user settled this turn (`ORCHESTRATOR_UNIT_SETTLED_KEY`)."""
    return frozenset(ORCHESTRATOR_UNIT_SETTLED_SLOT.read(state))


def settle_unit(state: SessionState, *spec_ids: str) -> None:
    """Record `spec_ids` as settled in the unit the user chose: their prices are closed
    from here, so no reading lists `open_prices` for them and a second unit question
    on them is refused."""
    ORCHESTRATOR_UNIT_SETTLED_SLOT.write(state, sorted({*unit_settled(state), *spec_ids}))


def unit_reads(state: SessionState) -> dict[str, list[str]]:
    """The spec_ids each part a unit question covered was re-read in this turn
    (`ORCHESTRATOR_UNIT_READ_KEY`), by the part."""
    return {
        str(part): [str(spec_id) for spec_id in spec_ids]
        for part, spec_ids in ORCHESTRATOR_UNIT_READ_SLOT.read(state).items()
        if isinstance(spec_ids, list)
    }


def record_unit_read(state: SessionState, part: str, spec_id: str) -> None:
    """Record that `part`, which a unit question covered, was re-read as `spec_id`."""
    reads = unit_reads(state)
    reads[part] = list(dict.fromkeys([*reads.get(part, ()), spec_id]))
    ORCHESTRATOR_UNIT_READ_SLOT.write(state, reads)


class ServedUnit(BaseModel):
    """What a part a unit question covered is fetched as after the answer:
    `spec_id`, the series the agent was told to fetch, and `unit`, the unit
    that series is served in, `None` when its unit cannot be read as one a
    plan states (`stated_unit`). `group` is the lead part of the unit
    question that covered the part (`UnitAsk.parts[0]`), which every part
    that question covered shares, and `chosen` the unit that question's
    answer asked the part to be read in (`stated_unit`); each is `None` on a
    record that names none."""

    spec_id: str
    unit: Unit | None
    group: str | None = None
    chosen: Unit | None = None

    @property
    def row(self) -> str | None:
        """The lead part of the unit row the part sits on
        (`harness.pipeline.prices.unit_slot`): `group`, when the part is
        served in the unit `chosen` names. `None` for a part Search refused
        to read in that unit, which keeps a prices row of its own, and for a
        record naming no group or no chosen unit."""
        if self.group is None or self.chosen is None or self.unit != self.chosen:
            return None
        return self.group


def units_served(state: SessionState) -> dict[str, ServedUnit]:
    """The series and unit each part a unit question covered this turn is
    fetched as (`ORCHESTRATOR_UNIT_SERVED_KEY`), by the part."""
    return {
        str(part): ServedUnit.model_validate(served)
        for part, served in ORCHESTRATOR_UNIT_SERVED_SLOT.read(state).items()
    }


def units_reread(state: SessionState) -> dict[str, ServedUnit]:
    """The series and unit a switch of each part's unit row read each part
    the plan did not read as (`ORCHESTRATOR_UNIT_REREAD_KEY`), by the part."""
    return {
        str(part): ServedUnit.model_validate(read)
        for part, read in ORCHESTRATOR_UNIT_REREAD_SLOT.read(state).items()
    }


def record_units_reread(state: SessionState, reads: Mapping[str, tuple[str, Unit]]) -> None:
    """Record each part of `reads` as read as its series in its unit, by
    the part, in place of what an earlier switch read it as. Nothing to
    record writes nothing."""
    if not reads:
        return
    stored = {part: read.model_dump(mode="json") for part, read in units_reread(state).items()}
    for part, (spec_id, unit) in reads.items():
        stored[part] = ServedUnit(spec_id=spec_id, unit=unit).model_dump(mode="json")
    ORCHESTRATOR_UNIT_REREAD_SLOT.write(state, stored)


def stated_unit(unit: UnitChoice) -> Unit | None:
    """`unit` as a plan states it (`harness.plan.model.requirements.Unit`), `None` when no plan can
    state it, such as a currency code that is not three capital letters."""
    try:
        return Unit.model_validate(unit.model_dump(mode="json"))
    except ValidationError:
        logger.warning("served unit %r is no unit a plan states", unit)
        return None


def record_unit_served(
    state: SessionState,
    part: str,
    spec_id: str,
    unit: UnitChoice | None,
    *,
    group: str,
    chosen: UnitChoice,
) -> None:
    """Record that `part`, which the unit question led by `group` covered, is
    fetched as `spec_id`, served in `unit`, the question's answer having
    chosen `chosen`. A unit no plan can state is recorded as none
    (`stated_unit`)."""
    stated = stated_unit(unit) if unit is not None else None
    served = {name: one.model_dump(mode="json") for name, one in units_served(state).items()}
    served[part] = ServedUnit(
        spec_id=spec_id, unit=stated, group=group, chosen=stated_unit(chosen)
    ).model_dump(mode="json")
    ORCHESTRATOR_UNIT_SERVED_SLOT.write(state, served)


def price_decision(
    state: SessionState, part: str, spec_id: str | None = None
) -> dict[str, Any] | None:
    """The decision on the prices of the part whose key is `part`, read by
    `spec_id` too (`read_price_decision`); `None` when none is held."""
    held = read_price_decision(state, [key for key in (part, spec_id) if key is not None])
    return held[0] if held is not None else None


def read_price_decision(
    state: SessionState, keys: Iterable[str], *, before_turn: bool = False
) -> tuple[dict[str, Any], str] | None:
    """The decision on the prices of the part `keys` name, and the key it is
    held under, read by the one read rule
    (`harness.cards.units.price_decisions.read_decision`) over this turn's decisions and
    the earlier turns' (the prior ledger's `price_decisions`), or the earlier turns' alone
    (`before_turn`), each raw spec_id key resolved as `resolve_part` resolves it."""
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("price_decisions") or {}
    on_record: dict[str, Mapping[str, Any]] | None = None
    definitions = definitions_on_record(state)

    def key_of(spec_id: str) -> str:
        # The blocks on record are read once a call, on the first raw key.
        nonlocal on_record
        if on_record is None:
            on_record = _blocks_on_record(state)
        return part_key(spec_id, block=_block_in(on_record, spec_id), definition_of=definitions)

    this_turn = {} if before_turn else ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state)
    return read_decision(this_turn, earlier, keys=keys, key_of=key_of)


def keep_price_decision(state: SessionState, key: str, decision: Mapping[str, Any]) -> None:
    """Hold `decision` under `key`, a part's key, where it was read under
    another of the part's keys, or where a plan made it: a `user` decision replaces the one
    held under `key`, and a `default` one a `default_refused`; any other is written only
    where none is."""
    held = ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state)
    turn_or_earlier = held.get(key) or (
        ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("price_decisions") or {}
    ).get(key)
    if turn_or_earlier is None or replaces(decision, turn_or_earlier):
        others = {part: each for part, each in held.items() if part != key}
        ORCHESTRATOR_PRICE_DECISIONS_SLOT.write(state, {**others, key: dict(decision)})


def price_decision_order(state: SessionState) -> list[str]:
    """The keys the conversation's price decisions are held under, in the order they were
    made: the earlier turns', then this turn's."""
    turn = ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state)
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("price_decisions") or {}
    return [*(key for key in earlier if key not in turn), *turn]


def resolve_part(
    state: SessionState,
    spec_id: str,
    *,
    block: Mapping[str, Any] | None = None,
    source: SelectedSource | None = None,
) -> Part:
    """The part `spec_id` is read as, for its decision on prices: keyed
    (`harness.cards.units.price_decisions.part_key`) by `block` when given, else the
    block on record for it (`pin_block`), else `source`, a block keeping a `/v2` part
    read with its dataset's definition on record (`definitions_on_record`)."""
    held = block or pin_block(state, spec_id)
    key = part_key(spec_id, block=held, source=source, definition_of=definitions_on_record(state))
    return Part(key, spec_id, held)


def prices_before_decisions(state: SessionState) -> bool:
    """Whether the conversation holds a turn record with no `price_decisions`
    (the prior ledger's `PRICES_BEFORE_DECISIONS`): no part of it is served in
    a default unit."""
    return ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get(PRICES_BEFORE_DECISIONS) is True


def spec_price_decision(state: SessionState, spec_id: str) -> dict[str, Any] | None:
    """The decision on the prices of the part `spec_id` stands for
    (`price_keys`), each key read with `spec_id` beside it (`price_decision`)."""
    for key in price_keys(state, [spec_id]):
        if (held := price_decision(state, key, spec_id)) is not None:
            return held
    return None


def decide_price(
    state: SessionState, part: str, decision: Mapping[str, Any], spec_id: str | None = None
) -> dict[str, Any]:
    """Write `decision` on the prices of the part whose key is `part`,
    unless the conversation holds one on it (`price_decision`, by `spec_id`
    too): a part's first read decides it once. Returns the decision held
    after the call, so a writer that lost the write reads the winner."""
    held = price_decision(state, part, spec_id)
    if held is not None:
        return held
    ORCHESTRATOR_PRICE_DECISIONS_SLOT.write(
        state,
        {
            **ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state),
            part: dict(decision),
        },
    )
    return dict(decision)


def price_keys(state: SessionState, spec_ids: Iterable[str]) -> list[str]:
    """The part identities `spec_ids` stand for, each resolved as every
    reader of a decision resolves it (`resolve_part`), and the parts the
    series among them were linked to (`harness.cards.units.price_decisions.decision_keys`)."""
    return decision_keys(
        spec_ids,
        lambda spec_id: pin_block(state, spec_id),
        unit_defaults(state),
        definition_of=definitions_on_record(state),
    )


def user_prices(
    state: SessionState,
    spec_ids: Iterable[str],
    unit: HeldUnit,
    *,
    source: Literal["user", "default"] = "user",
) -> None:
    """Write that the user picked `unit` for the parts `spec_ids` stand for (`price_keys`),
    replacing any decision on them; with `source` `default`, that the user
    left the choice to the harness and the parts go on in `unit`, unless a
    decision on them is held or the conversation's parts take no default
    (`prices_before_decisions`)."""
    keys = price_keys(state, spec_ids)
    if source == "default":
        if prices_before_decisions(state):
            return
        for key in keys:
            decide_price(state, key, decided(unit, source="default"))
        return
    ORCHESTRATOR_PRICE_DECISIONS_SLOT.write(
        state,
        merged_decisions(
            ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state),
            {key: decided(unit, source="user") for key in keys},
        ),
    )


# What a message prices with a basis or a base year, less a currency's own name.
_CURRENCY_WORDS: Final = ("dollar", "euro", "pound", "yen")
_SIGN: Final = r"(?:u\.?s\.? ?)?[$\u20ac\u00a3]"

# The words that name current prices and those that name constant ones, alone; and the words
# that do so before what they price, as "current" in "current dollars" and "real" in "real GDP".
# "Current GDP" and "today's value" may ask for the newest figure, so they name no prices.
_NOT_ADJUSTED: Final = (
    r"\b(?:unadjusted|(?:not|non|no|without)[ -]"
    r"(?:adjust\w* for inflation|inflation[ -]adjust\w+|deflat\w+))\b"
)
_CURRENT_ALONE: Final = rf"\bnominal\b|{_NOT_ADJUSTED}"
_CURRENT_BEFORE: Final = (r"(?:current|today['\u2019]s)", r"prices?|money|terms")
_CONSTANT_ALONE: Final = (
    r"\b(?:constant|deflat\w+|inflation[ -]adjusted|adjust\w* for inflation"
    r"|(?:without|net of|excluding) inflation)\b"
)
_CONSTANT_BEFORE: Final = (r"(?:constant|real)", r"prices?|money|terms|values?|gdp")
# A base year, or several, as in "2015 dollars", "at 2015 or 2020 prices", "prices of 2015" and
# "base year 2015".
_YEARS: Final = r"(\d{4}(?:(?:, \d{4})*,? (?:or|and) \d{4})?)"
_YEAR_ALONE: Final = rf"\b(?:prices? (?:of|from|in)|base years?(?: of)?) {_YEARS}\b"
_YEAR_BEFORE: Final = (_YEARS, r"prices?|money")


def _names_prices(state: SessionState, message: str, unit: UnitChoice) -> bool:
    """Whether `message`, the user's own, names the prices of `unit`: current ones, as "in
    current U.S. dollars" does, or constant ones, as "real GDP" does, at the base year of
    `unit` where the message names any, as "in 2015 dollars" does. A currency is one of
    `_CURRENCY_WORDS`, a noun or code dfo-apis lists for a dataset of the conversation
    (`held_currency_offers`), or "USD", "EUR" or "GBP"."""
    held = [each for of in held_currency_offers(state).values() for each in of.values()]
    nouns = {*_CURRENCY_WORDS, *(option.label.split()[-1].rstrip("s") for option in held)}
    codes = {"USD", "EUR", "GBP", *(option.id for option in held)}
    named = "|".join(map(re.escape, sorted(noun for noun in nouns if noun)))
    coded = "|".join(map(re.escape, sorted(codes)))

    def said(alone: str | None, before: tuple[str, str]) -> list[re.Match[str]]:
        basis, priced = before
        # One or two words may stand between, as in "current Canadian dollars", though
        # "2020 in dollars" gives a year and a currency, and another year is its own base year.
        between = r"(?:(?!in\b|\d{4}\b)[\w.]+[ -]){0,2}"
        patterns = [
            rf"\b(?i:{basis})[ -](?i:(?:{priced})\b|{between}(?:{named})s?\b)",
            rf"\b(?i:{basis})[ -](?:{coded})\b",
            rf"\b(?i:{basis}) (?i:{_SIGN})",
            *([f"(?i:{alone})"] if alone else []),
        ]
        return [found for pattern in patterns for found in re.finditer(pattern, message)]

    if unit.prices is UnitPrices.CURRENT:
        return bool(said(_CURRENT_ALONE, _CURRENT_BEFORE))
    named_years = [found[1] for found in said(_YEAR_ALONE, _YEAR_BEFORE)]
    if years := {int(year) for each in named_years for year in re.findall(r"\d{4}", each)}:
        return unit.base_year in years
    message = re.sub(f"(?i:{_NOT_ADJUSTED})", " ", message)
    return bool(said(_CONSTANT_ALONE, _CONSTANT_BEFORE))


def prices_in_words(state: SessionState, spec_id: str, block: Mapping[str, Any]) -> None:
    """Hold the part `spec_id`, whose block a search just answered, in the prices the words of
    that search fixed (`prices_bound`), as the user's choice where their own message names
    those prices (`_names_prices`), whatever the conversation held it in. The model writes a
    search, so prices the message does not name are a default: they replace a default held, and
    give way to the user's earlier choice, which is logged."""
    if not prices_bound(block) or (unit := served_unit(block)) is None:
        return
    held = spec_price_decision(state, spec_id) or {}
    wanted = unit.model_dump(mode="json", exclude_none=True)
    source = held.get("source")
    if _names_prices(state, current_user_message.get() or "", unit):
        if source != "user" or held["unit"] != wanted:
            user_prices(state, [spec_id], wanted)
        return
    if source == "user" and held["unit"] != wanted:
        logger.info(
            "the prices of a search of %s are set aside for the user's earlier choice",
            spec_id,
            extra={"spec_id": spec_id, "asked": wanted, "kept": held["unit"]},
        )
    elif source == "default" and held["unit"] != wanted:
        for key in price_keys(state, [spec_id]):
            _replace_default(state, key, wanted)


def _replace_default(state: SessionState, key: str, unit: HeldUnit) -> None:
    """Hold the part `key` in `unit` by default, in place of the default held."""
    held = ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state)
    others = {part: each for part, each in held.items() if part != key}
    ORCHESTRATOR_PRICE_DECISIONS_SLOT.write(state, {**others, key: decided(unit, source="default")})


def user_priced(
    plan: PlannerPlan, block_of: Callable[[str], Mapping[str, Any] | None] | None = None
) -> dict[str, Unit]:
    """The unit `plan` holds each part the user priced to, by the part's
    spec_id, over its prices and unit rows (`USER_PRICES_SLOT_PREFIXES`):
    each series a requirement citing a row pins, the sibling a pick of
    constant prices moved it to among them, in the unit the requirement
    states, and the part the row names in the one unit every requirement
    citing it states (`plan_unit`). Where the requirements state no single
    unit, the unit the row's decision fixes stands, else the one unit the
    blocks of the pins (`block_of`) are served in
    (`harness.cards.units.offer.served_unit`). A part stated in more than one unit,
    or in none readable, is left out."""
    stated: dict[str, dict[str, Unit]] = {}
    for decision in plan.decisions:
        slot = decision.slot
        if not slot.startswith(USER_PRICES_SLOT_PREFIXES):
            continue
        fixed = decision.fixes.unit if decision.fixes is not None else None
        citing = [
            requirement
            for requirement in plan.evidence_requirements
            if isinstance(requirement, DatasetRequirement)
            and requirement.source_spec_id
            and slot in requirement.decision_ids
        ]
        held = [
            (
                part,
                plan_unit(plan, slot)
                or fixed
                or _served_in([r.source_spec_id for r in citing], block_of),
            )
            for part in user_priced_parts([slot])
        ]
        held += [
            (
                requirement.source_spec_id,
                requirement.unit or fixed or _served_in([requirement.source_spec_id], block_of),
            )
            for requirement in citing
            if requirement.source_spec_id
        ]
        for part, unit in held:
            if unit is not None:
                stated.setdefault(part, {})[unit.model_dump_json()] = unit
    return {
        part: unit for part, units in stated.items() if len(units) == 1 for unit in units.values()
    }


def _served_in(
    pins: Iterable[str | None], block_of: Callable[[str], Mapping[str, Any] | None] | None
) -> Unit | None:
    """The one unit the blocks of `pins` are served in (`served_unit`), as a
    plan states it; `None` when a block is not on record, a unit cannot be
    read, or they differ."""
    units: set[str] = set()
    for pin in pins:
        block = block_of(pin) if block_of is not None and pin is not None else None
        served = served_unit(block) if block is not None else None
        if served is None:
            return None
        units.add(served.model_dump_json(exclude_none=True))
    if len(units) != 1:
        return None
    try:
        return Unit.model_validate_json(units.pop())
    except ValidationError:
        return None


def record_user_priced(state: SessionState, plan: PlannerPlan) -> None:
    """Decide `user` each part `plan` holds to the prices the user chose, in
    the unit it holds it to (`user_priced`), the plan's pick replacing an
    earlier one in another unit; a `user` decision naming that unit is kept."""
    for part, unit in user_priced(plan, lambda pin: pin_block(state, pin)).items():
        wanted = unit.model_dump(mode="json", exclude_none=True)
        held = spec_price_decision(state, part)
        if held is not None and held.get("source") == "user" and held.get("unit") == wanted:
            continue
        user_prices(state, [part], wanted)


class ShownMoney(BaseModel):
    """A unit a turn showed money in. `by_default` marks current prices that were only the
    default for a single year, or that stood in where Search served no constant ones, which
    bind no later answer over several years. `taken` marks the unit a calculation took its
    amounts in, as a ratio does, in a turn that showed no money."""

    unit: UnitChoice
    by_default: bool = False
    taken: bool = Field(default=False, exclude_if=operator.not_)


def with_money(shown: Iterable[Any], money: Iterable[ShownMoney]) -> list[dict[str, Any]]:
    """`shown`, the money a turn showed as JSON, with `money` after it, each unit held once
    at its newest place, and `by_default` only where each showing of it was. The units its
    calculations took amounts in (`ShownMoney.taken`) are held only while it shows none."""
    held = [*map(ShownMoney.model_validate, shown), *money]
    only_taken = all(each.taken for each in held)
    kept: dict[str, ShownMoney] = {}
    for each in (each for each in held if only_taken or not each.taken):
        key = each.unit.model_dump_json()
        before = kept.pop(key, each)
        by_default = each.by_default and before.by_default
        kept[key] = ShownMoney(unit=each.unit, by_default=by_default, taken=each.taken)
    return [each.model_dump(mode="json", exclude_none=True) for each in kept.values()]


class PartMoney(NamedTuple):
    """The money an answer showed a part in; `stated` where the read named its unit, so its
    prices were no default; `trend` where the part is read over several years, for which
    constant prices are the default; and `divided` where a ratio of money reads it too."""

    part: Part
    shown: ShownMoney
    stated: bool = False
    trend: bool = False
    divided: bool = False


def money_items(money: Iterable[PartMoney]) -> list[dict[str, Any]]:
    """`money` as JSON, each with the key of its part, for `items_money`."""
    return [
        {
            "part": {"key": part.key, "spec_id": part.spec_id},
            "shown": shown.model_dump(mode="json", exclude_none=True),
            "stated": stated,
        }
        for part, shown, stated, *_ in money
    ]


def items_money(items: Iterable[Mapping[str, Any]]) -> list[PartMoney]:
    """The money `items` (`money_items`) hold, its parts with no block."""
    return [
        PartMoney(
            Part(**each["part"], block=None),
            ShownMoney.model_validate(each["shown"]),
            stated=each.get("stated") is True,
        )
        for each in items
    ]


def show_money(state: SessionState, money: Sequence[PartMoney]) -> None:
    """Record `money` as shown this turn (`ORCHESTRATOR_MONEY_SHOWN_KEY`), and its parts as
    no longer unshown (`hold_unshown`)."""
    shown = ORCHESTRATOR_MONEY_SHOWN_SLOT.read(state)
    if (kept := with_money(shown, [each.shown for each in money])) != list(shown):
        ORCHESTRATOR_MONEY_SHOWN_SLOT.write(state, kept)
    unshown = ORCHESTRATOR_UNSHOWN_PRICES_SLOT.read(state)
    seen = {each.part.key for each in money if not each.shown.taken}
    if seen.intersection(unshown):
        ORCHESTRATOR_UNSHOWN_PRICES_SLOT.write(state, [key for key in unshown if key not in seen])


def keep_shown_defaults(state: SessionState, money: Iterable[PartMoney]) -> None:
    """Hold each part of `money`, that of a run an earlier turn's plan left unfinished, in the
    unit shown, by default where no decision is held: that turn showed no figures of the plan
    and kept none of its defaults (`hold_unshown`). A unit the plan stated is no default."""
    for part, shown, stated, *_ in money:
        if not (shown.by_default or shown.taken or stated):
            decide_price(state, part.key, decided(shown.unit, source="default"), part.spec_id)


def hold_unshown(state: SessionState, parts: Sequence[str]) -> None:
    """Record `parts`, the keys of the parts whose prices a plan just decided `default`: no later
    turn reads the decisions until an answer shows money of the part (`show_money`)."""
    if parts:
        unshown = ORCHESTRATOR_UNSHOWN_PRICES_SLOT.read(state)
        ORCHESTRATOR_UNSHOWN_PRICES_SLOT.write(state, list(dict.fromkeys([*unshown, *parts])))


def last_seen(state: SessionState) -> list[ShownMoney]:
    """The money the reader last saw: that of the last earlier turn that showed any, oldest
    first. This turn's answer is still to reach them."""
    shown = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("money_shown") or ()
    return [ShownMoney.model_validate(each) for each in shown]


def shown_this_turn(state: SessionState) -> list[ShownMoney]:
    """The money this turn's answers show so far, oldest first."""
    return [ShownMoney.model_validate(each) for each in ORCHESTRATOR_MONEY_SHOWN_SLOT.read(state)]


def last_shown(state: SessionState) -> list[ShownMoney]:
    """The money this turn's answers showed (`shown_this_turn`), or before any, `last_seen`."""
    return shown_this_turn(state) or last_seen(state)


def last_money(state: SessionState) -> list[ShownMoney]:
    """The money a new answer follows: `last_shown`, or this turn's with what its fetches
    chose and may still be reading (`choosing_money`)."""
    if not (chosen := ORCHESTRATOR_MONEY_CHOSEN_SLOT.read(state)):
        return last_shown(state)
    shown = map(ShownMoney.model_validate, ORCHESTRATOR_MONEY_SHOWN_SLOT.read(state))
    return [ShownMoney.model_validate(each) for each in with_money(chosen, shown)]


def choosing_money(state: SessionState, unit: UnitChoice) -> Callable[[], None]:
    """Record `unit` as chosen by a fetch before Search serves it, and return the call that
    withdraws it where Search does not."""
    each = ShownMoney(unit=unit).model_dump(mode="json", exclude_none=True)
    ORCHESTRATOR_MONEY_CHOSEN_SLOT.write(state, [*ORCHESTRATOR_MONEY_CHOSEN_SLOT.read(state), each])

    def withdraw() -> None:
        chosen = list(ORCHESTRATOR_MONEY_CHOSEN_SLOT.read(state))
        chosen.remove(each)
        ORCHESTRATOR_MONEY_CHOSEN_SLOT.write(state, chosen)

    return withdraw


def unit_defaults(state: SessionState) -> dict[str, list[dict[str, Any]]]:
    """The links of each series a `fetch` or a card change served by default,
    over the conversation: the earlier turns' (the prior ledger's
    `unit_defaults`), then this turn's (`ORCHESTRATOR_UNIT_DEFAULTS_KEY`)."""
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("unit_defaults") or {}
    return merged_links(earlier, ORCHESTRATOR_UNIT_DEFAULTS_SLOT.read(state))


def record_unit_default(state: SessionState, *, series: str, link: Mapping[str, Any]) -> None:
    """Keep that `series` served the part `link` names in constant prices by
    default (`ORCHESTRATOR_UNIT_DEFAULTS_KEY`)."""
    ORCHESTRATOR_UNIT_DEFAULTS_SLOT.write(
        state, merged_links(ORCHESTRATOR_UNIT_DEFAULTS_SLOT.read(state), {series: [link]})
    )


def _blocks_on_record(state: SessionState) -> dict[str, Mapping[str, Any]]:
    """Every spec block on record, by spec_id: this turn's searches'
    (`ORCHESTRATOR_SPECS_KEY`), then the planner's held sources'
    (`harness.plan.state.standing.held_sources`)."""
    blocks: dict[str, Mapping[str, Any]] = dict(ORCHESTRATOR_SPECS_SLOT.read(state))
    earlier = earlier_blocks()
    for spec_id, source in held_sources(state).items():
        if spec_id not in blocks and (block := source.spec_block(spec_id, earlier)) is not None:
            blocks[spec_id] = block
    return blocks


def held_currency_offers(state: SessionState) -> HeldCurrencies:
    """The conversation's one copy of route 7's currencies of each dataset it read
    them for (`harness.plan.search.dataset_definition.read_currency_offer`), by dataset
    id: the earlier turns' (the prior ledger's `currencies`), then this turn's
    (`ORCHESTRATOR_CURRENCIES_KEY`). The unit offers read it beside the blocks
    (`harness.cards.units.offer.unit_offer`); no block holds it."""
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("currencies") or {}
    return held_currency_map({**earlier, **ORCHESTRATOR_CURRENCIES_SLOT.read(state)})


def held_part_records(state: SessionState) -> PartRecords:
    """The currencies the conversation holds (`held_currency_offers`) as the `PartRecords`
    a search's digest reads beside (`harness.pipeline.answer_digest.recorded_answer_digest`),
    so a held dataset's route 7 is not read again."""
    return PartRecords(
        currencies={
            dataset_id: tuple(options.values())
            for dataset_id, options in held_currency_offers(state).items()
        }
    )


def hold_currencies(state: SessionState, read: Mapping[str, Any] | None) -> None:
    """Hold `read`, route 7's currency items as JSON by dataset id, in this turn's
    `ORCHESTRATOR_CURRENCIES_KEY`, each dataset the conversation holds none for
    (`held_currency_offers`), so the conversation keeps one copy of each. An entry that
    does not read is not held, and `read`'s stands in its place."""
    if not read:
        return
    held = held_currency_offers(state)
    if new := {key: items for key, items in read.items() if key not in held}:
        ORCHESTRATOR_CURRENCIES_SLOT.write(
            state, {**ORCHESTRATOR_CURRENCIES_SLOT.read(state), **new}
        )


def definitions_on_record(state: SessionState) -> Callable[[str], Mapping[str, Any] | None]:
    """A lookup of the identity version 2 definition on record for a dataset, which a
    part's decisions on prices are keyed by (`part_key`): the one dfo-apis stores for
    a `/v2` dataset that a fetch or search this turn read (`ORCHESTRATOR_DEFINITIONS_KEY`)
    or a source the planner holds read (`PinSource.definition`, `held_sources`), else a
    version 2 definition a search or plan in the conversation recorded for it
    (`recorded_identity`), the one a stored version 1 dataset was converted to among
    them (`harness.turn.conversation.store.convert`). The held sources are read once,
    at the first lookup; the lookup answers `None` when nothing on record states the
    dataset's version 2 definition."""
    held: dict[str, Mapping[str, Any]] | None = None

    def lookup(spec_id: str) -> Mapping[str, Any] | None:
        nonlocal held
        if held is None:
            held = {
                **{
                    one: source.definition
                    for one, source in held_sources(state).items()
                    if source.definition is not None
                },
                **ORCHESTRATOR_DEFINITIONS_SLOT.read(state),
            }
        if (definition := held.get(spec_id)) is not None:
            return definition
        recorded = recorded_identity(spec_id)
        if recorded is not None and is_version_2(recorded.identity):
            return recorded.identity
        return None

    return lookup


def compiled_counts(state: SessionState) -> Callable[[str], tuple[str, ...]]:
    """A lookup of the datasets the planner compiled from a `/v2` part on other scope
    options (`aligned_pins`), by the part's dataset id: each dataset the ready edit
    `{base, options}` the part's alternative carries stored when the planner posted it.
    A declared whole moves no option and is none of them."""
    by_origin: dict[str, list[str]] = {}
    for pin in aligned_pins(state):
        if pin.option_ids and pin.whole_axis is None:
            by_origin.setdefault(pin.origin, []).append(pin.spec_id)
    return lambda spec_id: tuple(by_origin.get(spec_id, ()))


def counted_from(state: SessionState, pin: str) -> str | None:
    """The series whose block on record offers `pin` as another count of it
    (`count_block`), as a count switch of the plan card
    pins; `None` when no block on record does."""
    return next(
        (
            spec_id
            for spec_id, block in _blocks_on_record(state).items()
            if spec_id != pin and count_block(block, pin) is not None
        ),
        None,
    )


def own_block(state: SessionState, pin: str) -> Mapping[str, Any] | None:
    """The spec block on record for the series `pin` itself
    (`_blocks_on_record`, else an earlier turn's, `harness.plan.state.plan_slots.earlier_block`)."""
    return _blocks_on_record(state).get(pin) or earlier_block(pin)


def pin_block(state: SessionState, pin: str) -> Mapping[str, Any] | None:
    """The spec block of the series `pin`: its own (`own_block`), else, for
    another count a block on record offers (`counted_from`), which a count
    switch may pin with no block of its own, that block with the count's
    definition (`count_block`). `None` when nothing on record states it."""
    return _block_in(_blocks_on_record(state), pin)


def _block_in(on_record: Mapping[str, Mapping[str, Any]], pin: str) -> Mapping[str, Any] | None:
    """`pin_block` of `pin`, `on_record` holding the blocks on record
    (`_blocks_on_record`)."""
    if (block := on_record.get(pin) or earlier_block(pin)) is not None:
        return block
    source = next(
        (
            spec_id
            for spec_id, block in on_record.items()
            if spec_id != pin and count_block(block, pin) is not None
        ),
        None,
    )
    return count_block(on_record[source], pin) if source is not None else None


def unit_rows(plan: PlannerPlan) -> dict[str, list[str]]:
    """The series each unit row of `plan` covers, by the row's decision slot
    (`harness.pipeline.prices.unit_slot`): the distinct pins of the dataset
    requirements citing it, in plan order. `plan` is read as the planner
    states it (`harness.agents.planner.submit.pins.statement`)."""
    rows: dict[str, list[str]] = {}
    for decision in plan.decisions:
        if not decision.slot.startswith(UNIT_SLOT_PREFIX):
            continue
        rows[decision.slot] = list(
            dict.fromkeys(
                requirement.source_spec_id
                for requirement in plan.evidence_requirements
                if isinstance(requirement, DatasetRequirement)
                and decision.slot in requirement.decision_ids
                and requirement.source_spec_id is not None
            )
        )
    return rows


def unit_row_offers(state: SessionState, plan: PlannerPlan) -> dict[str, UnitOffer]:
    """The units the plan card's row for each unit question's whole unit offers,
    by the row's decision slot (`harness.pipeline.prices.unit_slot`).

    `plan` is read as the planner states it (`harness.agents.planner.submit.pins.statement`).
    A row's series are the pins of the requirements citing it (`unit_rows`),
    and its offer is what the block of each converts into (`pin_block`,
    `unit_offer`). It starts on the unit the plan holds the row to
    (`harness.pipeline.prices.plan_unit`). A row with a series whose block
    is not on record, whose requirements state no one unit, or whose blocks
    share no unit both bases serve or leave that unit out, offers none.
    """
    offers: dict[str, UnitOffer] = {}
    for slot, pins in unit_rows(plan).items():
        blocks = [pin_block(state, pin) for pin in pins]
        unit = plan_unit(plan, slot)
        if not blocks or unit is None:
            continue
        offer = unit_offer(
            [block for block in blocks if block is not None],
            currencies=held_currency_offers(state),
        )
        if offer is None or None in blocks:
            continue
        start = UnitChoice.model_validate(unit.model_dump(mode="json"))
        if (refusal := offered_unit_refusal(offer, start)) is not None:
            logger.warning("unit row %s offers no switch: %s", slot, refusal)
            continue
        offers[slot] = offer.model_copy(update={"start": start})
    return offers


def save_card_unit_offers(
    state: SessionState, revision: object, offers: Mapping[str, UnitOffer]
) -> None:
    """Record `offers` as the units the rows of the plan card of `revision`
    offer (`harness.turn.events.APPROVE_UNIT_OFFERS_KEY`), or clear the
    record when none does. They sit beside the pause, since a pause's
    payload is read back as a plan, and its report carries a copy
    (`harness.turn.events.Paused.state`)."""
    if not offers:
        if APPROVE_UNIT_OFFERS_SLOT.read(state) is not None:
            APPROVE_UNIT_OFFERS_SLOT.write(state, None)
        return
    APPROVE_UNIT_OFFERS_SLOT.write(
        state,
        {
            "revision": revision,
            "offers": {slot: offer.model_dump(mode="json") for slot, offer in offers.items()},
        },
    )


def card_unit_offers(state: Mapping[str, Any], revision: object) -> dict[str, UnitOffer]:
    """The units the rows of the plan card of `revision` offer, by the row's
    slot, as the `approve` node recorded them in `state`; none for a card of
    another revision or a state that records none."""
    stored = APPROVE_UNIT_OFFERS_SLOT.read(state)
    if not isinstance(stored, Mapping) or stored.get("revision") != revision:
        return {}
    return {
        str(slot): UnitOffer.model_validate(offer)
        for slot, offer in (stored.get("offers") or {}).items()
    }


def _reading_window(reading: SearchReading) -> dict[str, Any] | None:
    """The window `harness.cards.units.prices.open_prices` reads off `reading`."""
    return reading.window.model_dump() if reading.window is not None else None


def open_parts(state: SessionState) -> dict[str, list[dict[str, Any]]]:
    """The `open_prices` entries of each reading of the turn whose prices are open,
    by its spec_id (`harness.cards.units.prices.open_prices`): each such part is asked
    its unit.

    Read over the readings of `ORCHESTRATOR_SEARCHES_KEY` and the blocks of
    `ORCHESTRATOR_SPECS_KEY`, leaving out the parts whose unit the user settled.
    """
    parts: dict[str, list[dict[str, Any]]] = {}
    settled = unit_settled(state)
    currencies = held_currency_offers(state)
    for reading, block in _turn_readings(state):
        assert reading.spec_id is not None
        if reading.spec_id in settled:
            continue
        window = _reading_window(reading)
        if entries := open_prices(block, window=window, currencies=currencies):
            parts[reading.spec_id] = entries
    return parts
