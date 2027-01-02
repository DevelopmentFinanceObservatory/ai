"""The unit reads, served units, price decisions and unit offers a turn keeps."""

from __future__ import annotations

import logging
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal, NamedTuple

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
from harness.pipeline.evidence.named_prices import prices_for_data
from harness.pipeline.prices import UNIT_SLOT_PREFIX, USER_PRICES_SLOT_PREFIXES, plan_unit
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
from harness.wire.units import UnitChoice, UnitOffer

logger = logging.getLogger(__name__)


def _turn_readings(state: SessionState) -> list[tuple[SearchReading, Mapping[str, Any]]]:
    specs = ORCHESTRATOR_SPECS_SLOT.read(state)
    found = []
    for stored in ORCHESTRATOR_SEARCHES_SLOT.read(state):
        reading = SearchReading.model_validate(stored)
        block = specs.get(reading.spec_id) if reading.spec_id is not None else None
        if block is not None:
            found.append((reading, block))
    return found


def unit_settled(state: SessionState) -> frozenset[str]:
    return frozenset(ORCHESTRATOR_UNIT_SETTLED_SLOT.read(state))


def settle_unit(state: SessionState, *spec_ids: str) -> None:
    """Close the prices of `spec_ids`: a second unit question on them is refused."""
    ORCHESTRATOR_UNIT_SETTLED_SLOT.write(state, sorted({*unit_settled(state), *spec_ids}))


def unit_reads(state: SessionState) -> dict[str, list[str]]:
    return {
        str(part): [str(spec_id) for spec_id in spec_ids]
        for part, spec_ids in ORCHESTRATOR_UNIT_READ_SLOT.read(state).items()
        if isinstance(spec_ids, list)
    }


def record_unit_read(state: SessionState, part: str, spec_id: str) -> None:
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
        """The lead part of the part's unit row. A part Search refused to read in the chosen unit
        keeps a separate row.
        """
        if self.group is None or self.chosen is None or self.unit != self.chosen:
            return None
        return self.group


def units_served(state: SessionState) -> dict[str, ServedUnit]:
    return {
        str(part): ServedUnit.model_validate(served)
        for part, served in ORCHESTRATOR_UNIT_SERVED_SLOT.read(state).items()
    }


def units_reread(state: SessionState) -> dict[str, ServedUnit]:
    return {
        str(part): ServedUnit.model_validate(read)
        for part, read in ORCHESTRATOR_UNIT_REREAD_SLOT.read(state).items()
    }


def record_units_reread(state: SessionState, reads: Mapping[str, tuple[str, Unit]]) -> None:
    if not reads:
        return
    stored = {part: read.model_dump(mode="json") for part, read in units_reread(state).items()}
    for part, (spec_id, unit) in reads.items():
        stored[part] = ServedUnit(spec_id=spec_id, unit=unit).model_dump(mode="json")
    ORCHESTRATOR_UNIT_REREAD_SLOT.write(state, stored)


def stated_unit(unit: UnitChoice) -> Unit | None:
    """`None` when no plan can state `unit`, as for a currency code that is not three capital
    letters.
    """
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
    stated = stated_unit(unit) if unit is not None else None
    served = {name: one.model_dump(mode="json") for name, one in units_served(state).items()}
    served[part] = ServedUnit(
        spec_id=spec_id, unit=stated, group=group, chosen=stated_unit(chosen)
    ).model_dump(mode="json")
    ORCHESTRATOR_UNIT_SERVED_SLOT.write(state, served)


def price_decision(
    state: SessionState, part: str, spec_id: str | None = None
) -> dict[str, Any] | None:
    held = read_price_decision(state, [key for key in (part, spec_id) if key is not None])
    return held[0] if held is not None else None


def read_price_decision(
    state: SessionState, keys: Iterable[str]
) -> tuple[dict[str, Any], str] | None:
    """The decision on the prices of the part `keys` name, and the key it is under."""
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("price_decisions") or {}
    on_record: dict[str, Mapping[str, Any]] | None = None
    definitions = definitions_on_record(state)

    def key_of(spec_id: str) -> str:
        # The blocks on record are read once a call, on the first raw key.
        nonlocal on_record
        if on_record is None:
            on_record = _blocks_on_record(state)
        return part_key(spec_id, block=_block_in(on_record, spec_id), definition_of=definitions)

    return read_decision(
        ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state), earlier, keys=keys, key_of=key_of
    )


def keep_price_decision(state: SessionState, key: str, decision: Mapping[str, Any]) -> None:
    """A `user` decision replaces any, and a `default` one replaces a `default_refused`."""
    held = ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state)
    turn_or_earlier = held.get(key) or (
        ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("price_decisions") or {}
    ).get(key)
    if turn_or_earlier is None or replaces(decision, turn_or_earlier):
        others = {part: each for part, each in held.items() if part != key}
        ORCHESTRATOR_PRICE_DECISIONS_SLOT.write(state, {**others, key: dict(decision)})


def price_decision_order(state: SessionState) -> list[str]:
    """The keys of the conversation's price decisions, in the order they were made."""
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
    """The part `spec_id` is read as, keyed by `block`, else the block on record, else `source`."""
    held = block or pin_block(state, spec_id)
    key = part_key(spec_id, block=held, source=source, definition_of=definitions_on_record(state))
    return Part(key, spec_id, held)


def prices_before_decisions(state: SessionState) -> bool:
    """Whether an earlier turn's record has no `price_decisions`: no part then takes a default unit."""
    return ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get(PRICES_BEFORE_DECISIONS) is True


def spec_price_decision(state: SessionState, spec_id: str) -> dict[str, Any] | None:
    for key in price_keys(state, [spec_id]):
        if (held := price_decision(state, key, spec_id)) is not None:
            return held
    return None


def decide_price(
    state: SessionState, part: str, decision: Mapping[str, Any], spec_id: str | None = None
) -> dict[str, Any]:
    """Write `decision` unless the part has one. Returns the one on record, so that a writer that
    lost reads the winner.
    """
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
    """The part identities `spec_ids` stand for, and the parts their series were linked to."""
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
    """Write that the user picked `unit`, replacing any decision. With `source` `default` they left
    the choice to the harness, which writes only where no decision is on record.
    """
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


def prices_in_words(state: SessionState, spec_id: str, block: Mapping[str, Any]) -> None:
    """Keep the part in the prices the words of its search fixed, as the user's choice where they
    named those prices. A later pick stays. Prices at another base year than the one named are a
    default.
    """
    if not prices_bound(block) or (unit := served_unit(block)) is None:
        return
    held = spec_price_decision(state, spec_id) or {}
    wanted = unit.model_dump(mode="json", exclude_none=True)
    source = held.get("source")
    named = prices_for_data()
    year = unit.base_year if named is not None and named.said.years else None
    if (
        named is not None
        and named.names(unit.prices.value, year)
        and (source != "user" or named.later_than(held) or held["unit"] == wanted)
    ):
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
    held = ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state)
    others = {part: each for part, each in held.items() if part != key}
    ORCHESTRATOR_PRICE_DECISIONS_SLOT.write(state, {**others, key: decided(unit, source="default")})


def user_priced(
    plan: PlannerPlan, block_of: Callable[[str], Mapping[str, Any] | None] | None = None
) -> dict[str, Unit]:
    """The unit `plan` reads each part the user priced in, by spec_id. A part with no one readable
    unit is left out.
    """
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
    """`shown` with `money` after it, each unit once at its newest place, and `by_default` only
    where each showing was. Units only a calculation took amounts in count while nothing else is
    shown.
    """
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
    """`stated` says that the read named the unit, so that its prices were no default."""

    part: Part
    shown: ShownMoney
    stated: bool = False
    trend: bool = False


def money_items(money: Iterable[PartMoney]) -> list[dict[str, Any]]:
    return [
        {
            "part": {"key": part.key, "spec_id": part.spec_id},
            "shown": shown.model_dump(mode="json", exclude_none=True),
            "stated": stated,
        }
        for part, shown, stated, *_ in money
    ]


def items_money(items: Iterable[Mapping[str, Any]]) -> list[PartMoney]:
    return [
        PartMoney(
            Part(**each["part"], block=None),
            ShownMoney.model_validate(each["shown"]),
            stated=each.get("stated") is True,
        )
        for each in items
    ]


def show_money(state: SessionState, money: Sequence[PartMoney]) -> None:
    """Record `money` as shown this turn."""
    shown = ORCHESTRATOR_MONEY_SHOWN_SLOT.read(state)
    if (kept := with_money(shown, [each.shown for each in money])) != list(shown):
        ORCHESTRATOR_MONEY_SHOWN_SLOT.write(state, kept)
    unshown = ORCHESTRATOR_UNSHOWN_PRICES_SLOT.read(state)
    seen = {each.part.key for each in money if not each.shown.taken}
    if seen.intersection(unshown):
        ORCHESTRATOR_UNSHOWN_PRICES_SLOT.write(state, [key for key in unshown if key not in seen])


def keep_shown_defaults(state: SessionState, money: Iterable[PartMoney]) -> None:
    """Keep each part of a run an earlier turn left unfinished in the unit shown, since that turn
    kept none of the plan's defaults.
    """
    for part, shown, stated, *_ in money:
        if not (shown.by_default or shown.taken or stated):
            decide_price(state, part.key, decided(shown.unit, source="default"), part.spec_id)


def hold_unshown(state: SessionState, parts: Sequence[str]) -> None:
    if parts:
        unshown = ORCHESTRATOR_UNSHOWN_PRICES_SLOT.read(state)
        ORCHESTRATOR_UNSHOWN_PRICES_SLOT.write(state, list(dict.fromkeys([*unshown, *parts])))


def last_seen(state: SessionState) -> list[ShownMoney]:
    """The money of the last earlier turn that showed any. This turn's answer has not reached the
    reader.
    """
    shown = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("money_shown") or ()
    return [ShownMoney.model_validate(each) for each in shown]


def last_shown(state: SessionState) -> list[ShownMoney]:
    shown = ORCHESTRATOR_MONEY_SHOWN_SLOT.read(state)
    return [ShownMoney.model_validate(each) for each in shown] or last_seen(state)


def last_money(state: SessionState) -> list[ShownMoney]:
    """The money a new answer follows, with what this turn's fetches chose and may still be reading."""
    if not (chosen := ORCHESTRATOR_MONEY_CHOSEN_SLOT.read(state)):
        return last_shown(state)
    shown = map(ShownMoney.model_validate, ORCHESTRATOR_MONEY_SHOWN_SLOT.read(state))
    return [ShownMoney.model_validate(each) for each in with_money(chosen, shown)]


def choosing_money(state: SessionState, unit: UnitChoice) -> Callable[[], None]:
    """Record `unit` before Search serves it. Call the result to withdraw it where Search does not."""
    each = ShownMoney(unit=unit).model_dump(mode="json", exclude_none=True)
    ORCHESTRATOR_MONEY_CHOSEN_SLOT.write(state, [*ORCHESTRATOR_MONEY_CHOSEN_SLOT.read(state), each])

    def withdraw() -> None:
        chosen = list(ORCHESTRATOR_MONEY_CHOSEN_SLOT.read(state))
        chosen.remove(each)
        ORCHESTRATOR_MONEY_CHOSEN_SLOT.write(state, chosen)

    return withdraw


def unit_defaults(state: SessionState) -> dict[str, list[dict[str, Any]]]:
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("unit_defaults") or {}
    return merged_links(earlier, ORCHESTRATOR_UNIT_DEFAULTS_SLOT.read(state))


def record_unit_default(state: SessionState, *, series: str, link: Mapping[str, Any]) -> None:
    ORCHESTRATOR_UNIT_DEFAULTS_SLOT.write(
        state, merged_links(ORCHESTRATOR_UNIT_DEFAULTS_SLOT.read(state), {series: [link]})
    )


def _blocks_on_record(state: SessionState) -> dict[str, Mapping[str, Any]]:
    blocks: dict[str, Mapping[str, Any]] = dict(ORCHESTRATOR_SPECS_SLOT.read(state))
    earlier = earlier_blocks()
    for spec_id, source in held_sources(state).items():
        if spec_id not in blocks and (block := source.spec_block(spec_id, earlier)) is not None:
            blocks[spec_id] = block
    return blocks


def held_currency_offers(state: SessionState) -> HeldCurrencies:
    """The conversation's one copy of each dataset's currencies, by dataset id. No block has it."""
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("currencies") or {}
    return held_currency_map({**earlier, **ORCHESTRATOR_CURRENCIES_SLOT.read(state)})


def held_part_records(state: SessionState) -> PartRecords:
    """The currencies on record, so that a search's digest does not read route 7 again."""
    return PartRecords(
        currencies={
            dataset_id: tuple(options.values())
            for dataset_id, options in held_currency_offers(state).items()
        }
    )


def hold_currencies(state: SessionState, read: Mapping[str, Any] | None) -> None:
    """Keep `read`, currency items by dataset id, for each dataset the conversation has none for. An
    entry on record that does not read is replaced.
    """
    if not read:
        return
    held = held_currency_offers(state)
    if new := {key: items for key, items in read.items() if key not in held}:
        ORCHESTRATOR_CURRENCIES_SLOT.write(
            state, {**ORCHESTRATOR_CURRENCIES_SLOT.read(state), **new}
        )


def definitions_on_record(state: SessionState) -> Callable[[str], Mapping[str, Any] | None]:
    """A lookup of a dataset's version 2 definition on record, which a part's price decisions are
    keyed by.
    """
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
    """A lookup of the datasets the planner compiled from a part on other scope options."""
    by_origin: dict[str, list[str]] = {}
    for pin in aligned_pins(state):
        if pin.option_ids and pin.whole_axis is None:
            by_origin.setdefault(pin.origin, []).append(pin.spec_id)
    return lambda spec_id: tuple(by_origin.get(spec_id, ()))


def counted_from(state: SessionState, pin: str) -> str | None:
    return next(
        (
            spec_id
            for spec_id, block in _blocks_on_record(state).items()
            if spec_id != pin and count_block(block, pin) is not None
        ),
        None,
    )


def own_block(state: SessionState, pin: str) -> Mapping[str, Any] | None:
    return _blocks_on_record(state).get(pin) or earlier_block(pin)


def pin_block(state: SessionState, pin: str) -> Mapping[str, Any] | None:
    """The spec block of `pin`. A count another block offers may be pinned with no block, and then
    takes that block with the count's definition.
    """
    return _block_in(_blocks_on_record(state), pin)


def _block_in(on_record: Mapping[str, Mapping[str, Any]], pin: str) -> Mapping[str, Any] | None:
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
    """The distinct pins of each unit row of `plan`, by decision slot, in plan order."""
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
    """The units each unit row of the plan card offers, by decision slot. A row offers none when a
    block is missing, its requirements state no one unit, or the blocks do not share it.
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
    """These are beside the pause, since a pause's payload is read back as a plan."""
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
    stored = APPROVE_UNIT_OFFERS_SLOT.read(state)
    if not isinstance(stored, Mapping) or stored.get("revision") != revision:
        return {}
    return {
        str(slot): UnitOffer.model_validate(offer)
        for slot, offer in (stored.get("offers") or {}).items()
    }


def _reading_window(reading: SearchReading) -> dict[str, Any] | None:
    return reading.window.model_dump() if reading.window is not None else None


def open_parts(state: SessionState) -> dict[str, list[dict[str, Any]]]:
    """The `open_prices` of each part of the turn, by spec_id, less those whose unit the user
    settled.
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
