"""The prices the user chose for a part answering an ask, recorded on the plan as their decision.

A prices answer fixes the price basis alone, so each requirement keeps its currency and base year. A
unit question's answer names a whole unit, which a requirement states whole. A plan that leaves the
unit out, states other prices or pins a series in others is refused, and the refusal names the unit
to state. With no series in the constant prices the user kept, the planner's entry ends, so the
orchestrator can search for one.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import Any, Final, Literal, NamedTuple

from common.apis.identity_view import engine_view, is_version_2
from pydantic import ValidationError

from harness.pipeline.evidence.series import requested_unit as requested_unit_of
from harness.pipeline.evidence.series import source_stated_unit
from harness.pipeline.evidence.units import (
    PriceBasis,
    UnitReading,
    read_unit_currency,
    read_unit_dcid,
)
from harness.pipeline.results import Action, Outcome, ProblemCode, problem
from harness.plan.model.decisions import Decision, DecisionFixes, ResolvedBy
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import Plan, share_ids
from harness.plan.model.requirements import (
    BaseYearUnstatedError,
    DatasetRequirement,
    EvidenceRequirement,
    QuotientRequirement,
    ShareOfRequirement,
    Unit,
    dataset_roots,
    divides_change,
    inputs_of,
)
from harness.plan.search.alternatives import answered_part
from harness.plan.search.answer import dataset_id, source_of_answer
from harness.plan.state.held_plan import stored_source
from harness.plan.state.plan_slots import PinSource
from harness.plan.state.slot import SessionState, Slot
from harness.plan.terms.workflow import SelectedSource
from harness.plan.texts import ASK_USER_NAME, PLANNER_ASK

_LABELS: dict[PriceBasis, str] = {"current": CURRENT_PRICES, "constant": CONSTANT_PRICES}
BASES: dict[str, PriceBasis] = {"Nominal": "current", "RealValue": "constant"}

PRICES_SLOT_PREFIX = "user_prices_"
UNIT_SLOT_PREFIX = "user_unit_"
USER_PRICES_SLOT_PREFIXES = (PRICES_SLOT_PREFIX, UNIT_SLOT_PREFIX)

PRICES_OPTIONS: tuple[dict[str, str], ...] = tuple(
    {"id": f"prices:{basis}", "label": f"{label[:1].upper()}{label[1:]}"}
    for basis, label in _LABELS.items()
)
PRICES_PICKS: dict[str, PriceBasis] = {f"prices:{basis}": basis for basis in _LABELS}
PRICES_BY_LABEL: dict[str, PriceBasis] = {label: basis for basis, label in _LABELS.items()}


def prices_slot(part: str) -> str:
    return f"{PRICES_SLOT_PREFIX}{part}"


def unit_slot(group: str) -> str:
    return f"{UNIT_SLOT_PREFIX}{group}"


def decision_slots(choices: Mapping[str, PricesChoice]) -> dict[str, str]:
    """The slot of the decision recording each part's choice.

    The parts on one unit row, served in the whole unit its question chose, share one decision. Any
    other choice, such as a part Search refused to read in that unit, keeps a decision under
    `prices_slot`.
    """
    return {
        part: (
            unit_slot(choice.group)
            if choice.group is not None and choice.unit is not None
            else prices_slot(part)
        )
        for part, choice in choices.items()
    }


def whole_unit_slots(choices: Mapping[str, PricesChoice]) -> frozenset[str]:
    """The slots of the unit rows recording a whole unit the user chose. A bare prices answer names
    no unit, and a part Search refused to read in the chosen unit keeps a prices row.
    """
    slots = decision_slots(choices)
    return frozenset(
        slots[part]
        for part, choice in choices.items()
        if choice.unit is not None and choice.group is not None
    )


def plan_unit(plan: Plan, slot: str) -> Unit | None:
    """The one `unit` every dataset requirement citing `slot` states. `None` when none cites it, one
    states no unit, or they differ.
    """
    units = {
        requirement.unit
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement) and slot in requirement.decision_ids
    }
    if len(units) != 1:
        return None
    (unit,) = units
    return unit


# The parts each unit row has absorbed, by the row's slot, each with the ids of the requirements
# that read it when admission wrote the row.
#
# Admission alone writes it: an amendment adds to the record of the plan it amends, and a fresh plan
# starts a new one, so ids from an earlier plan never count. A switch of the card keeps requirement
# ids, so what a row absorbed stays true across switches.
UNIT_ROWS_STATE_KEY = "planner:unit_rows"
UNIT_ROWS_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(UNIT_ROWS_STATE_KEY)

type AbsorbedRows = Mapping[str, Mapping[str, tuple[str, ...]]]


def absorbed_rows(state: SessionState) -> dict[str, dict[str, tuple[str, ...]]]:
    stored = UNIT_ROWS_SLOT.read(state)
    rows: dict[str, dict[str, tuple[str, ...]]] = {}
    for slot, parts in (stored or {}).items() if isinstance(stored, Mapping) else ():
        if not isinstance(parts, Mapping):
            continue
        rows[str(slot)] = {
            str(part): tuple(str(rid) for rid in ids)
            for part, ids in parts.items()
            if isinstance(ids, list | tuple)
        }
    return rows


def save_absorbed_rows(state: SessionState, rows: AbsorbedRows) -> None:
    UNIT_ROWS_SLOT.write(
        state,
        {slot: {part: list(ids) for part, ids in parts.items()} for slot, parts in rows.items()},
    )


def absorbed(
    rows: AbsorbedRows,
    answered: Mapping[str, PricesChoice],
    readings: Mapping[str, tuple[str, ...]],
) -> dict[str, dict[str, tuple[str, ...]]]:
    """`rows` with each part of a unit question's answer that some requirement reads absorbed by its
    row. A part read again is recorded with this reading's ids, and no part leaves its row.
    """
    merged = {slot: dict(parts) for slot, parts in rows.items()}
    for part, ids in readings.items():
        choice = answered.get(part)
        if not ids or choice is None or choice.group is None or choice.unit is None:
            continue
        merged.setdefault(unit_slot(choice.group), {})[part] = ids
    return merged


class PricesAnswers(NamedTuple):
    """What the user answered on prices: `chosen`, the choices by part; `fresh`, the parts set since
    the plan on record was recorded; and `released`, whether the user typed a message or amended
    the plan card since then, which releases its unit rows.
    """

    chosen: Mapping[str, PricesChoice]
    fresh: frozenset[str] = frozenset()
    released: bool = False


class AnsweredPart(NamedTuple):
    """A part a unit question's answer put on the unit row led by `group`, with the series `spec_id`
    fetched for it and the `unit` that series is served in. `reread` is the series and unit a
    switch of the row read the part as while the plan did not read it.
    """

    group: str
    spec_id: str
    unit: Unit | None
    reread: tuple[str, Unit | None] | None = None


def unabsorbed_parts(
    plan: Plan,
    slot: str,
    members: Collection[str],
    *,
    rows: AbsorbedRows,
) -> list[str]:
    """The `members` of the unit row under `slot` that the row has not absorbed. An absorbed part's
    requirements still cite the row, and their pins stand for it. A row with no entry in `rows`
    is state recorded before rows were, and has absorbed every part.
    """
    recorded = rows.get(slot)
    if recorded is None:
        return []
    cited = {
        requirement.id
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement) and slot in requirement.decision_ids
    }
    return [part for part in members if not cited.intersection(recorded.get(part, ()))]


def plan_held_choices(
    choices: Mapping[str, PricesChoice],
    plan: Plan,
    *,
    units: Mapping[str, Unit],
    answered: Mapping[str, AnsweredPart] = MappingProxyType({}),
    rows: AbsorbedRows = MappingProxyType({}),
    fresh: Collection[str] = (),
) -> dict[str, PricesChoice]:
    """`choices` with every unit row `plan` states holding its members to the row's unit: the one in
    `units`, which a switch of the row picked, else the one its citing requirements state.

    Each pin of those requirements holds the unit, and so does each answered part the row has not
    absorbed, as its series served in that unit, whether or not `choices` still has a choice for it.
    Two answers stand over the row: a member answered since the plan was recorded (`fresh`) takes
    that answer and leaves the row, and a pin that a choice outside the row prices keeps that
    choice.
    """
    held = dict(choices)
    for decision in plan.decisions:
        slot = decision.slot
        if not slot.startswith(UNIT_SLOT_PREFIX):
            continue
        group = slot.removeprefix(UNIT_SLOT_PREFIX)
        left = _members_left(choices, slot, answered=answered, rows=rows, fresh=fresh)
        if left is None:
            continue
        unit = units.get(slot) or plan_unit(plan, slot)
        if unit is None:
            continue
        unheld = {rid for part in left for rid in rows[slot].get(part, ())}
        pins = dict.fromkeys(
            requirement.source_spec_id
            for requirement in plan.evidence_requirements
            if isinstance(requirement, DatasetRequirement)
            and slot in requirement.decision_ids
            and requirement.id not in unheld
            and requirement.source_spec_id is not None
        )
        held = {
            part: choice for part, choice in held.items() if choice.group != group or part in left
        }
        holds = [(pin, pin, None) for pin in pins]
        members = [part for part, answer in answered.items() if answer.group == group]
        for part in unabsorbed_parts(plan, slot, members, rows=rows):
            if part in left:
                continue
            answer = answered[part]
            if answer.unit == unit:
                holds.append((part, answer.spec_id, None))
            elif answer.reread is not None and answer.reread[1] == unit:
                holds.append((part, answer.reread[0], answer.spec_id))
        for key, spec_id, former in holds:
            if key not in held:
                held[key] = PricesChoice(
                    unit.prices, spec_id, unit=unit, group=group, former=former
                )
    return held


def row_members_left(
    choices: Mapping[str, PricesChoice],
    plan: Plan,
    *,
    answered: Mapping[str, AnsweredPart] = MappingProxyType({}),
    rows: AbsorbedRows = MappingProxyType({}),
    fresh: Collection[str] = (),
) -> dict[str, frozenset[str]]:
    """The unit row slots each requirement of `plan` stops citing, by its id, where it read a member
    that an answer since the plan was recorded took off the row. The row stays switchable on its
    other requirements.
    """
    left: dict[str, set[str]] = {}
    for decision in plan.decisions:
        slot = decision.slot
        if not slot.startswith(UNIT_SLOT_PREFIX):
            continue
        parts = _members_left(choices, slot, answered=answered, rows=rows, fresh=fresh) or ()
        for part in parts:
            for rid in rows[slot].get(part, ()):
                left.setdefault(rid, set()).add(slot)
    return {rid: frozenset(slots) for rid, slots in left.items()}


def _members_left(
    choices: Mapping[str, PricesChoice],
    slot: str,
    *,
    answered: Mapping[str, AnsweredPart],
    rows: AbsorbedRows,
    fresh: Collection[str],
) -> frozenset[str] | None:
    """The members an answer since the plan was recorded took off the unit row, or `None` when an
    answer holds the whole row as answered: one that puts a member on the row, or one on a row
    whose members `rows` does not record.
    """
    group = slot.removeprefix(UNIT_SLOT_PREFIX)
    live = [part for part, choice in choices.items() if choice.group == group]
    members = [part for part, answer in answered.items() if answer.group == group]
    answers = {part for part in (*live, *members) if part in fresh}
    if not answers:
        return frozenset()
    if slot not in rows or any(
        (choice := choices.get(part)) is not None and choice.group == group for part in answers
    ):
        return None
    return frozenset(answers)


class PricesChoice(NamedTuple):
    """The prices the user picked for a part, with the series `spec_id` fetched for it, and whether
    they answered the planner's prices question on it (`asked`), which is not asked twice.

    A unit question's answer also names the whole `unit` that series is served in, and the `group`,
    the lead part of its unit row. `former` is the series fetched for a part the plan does not read,
    once a switch of its row read the part as `spec_id`: still a series of the part.
    """

    prices: PriceBasis
    spec_id: str | None = None
    asked: bool = False
    unit: Unit | None = None
    group: str | None = None
    former: str | None = None

    @property
    def label(self) -> str:
        return _LABELS[self.prices]

    @property
    def held_currency(self) -> str | None:
        return self.unit.currency if self.unit is not None else None

    @property
    def words(self) -> str:
        """What the user chose in words, as in "constant 2020 prices in EUR"."""
        if self.unit is None:
            return self.label
        year = f" {self.unit.base_year}" if self.unit.base_year is not None else ""
        return f"{self.unit.prices}{year} prices in {self.unit.currency}"


@dataclass(frozen=True)
class Parts:
    """What the prices rules read of the datasets on record.

    A part's series are the part, each series `fetched` for it, each other count it offers in its
    place, and each shown series measuring what one of those measures in the part's currency, or in
    the currency of the user's whole unit (`held`), in any prices, less any another reading owns.

    `searched` are the shown series a search settled on, not fetched as another count of one.
    Without it every shown series is a reading.
    """

    source_of: Callable[[str], SelectedSource | None]
    block_of: Callable[[str], Mapping[str, Any] | None]
    shown: Collection[str] = ()
    searched: Collection[str] | None = None
    priced: Collection[str] = ()
    fetched: Mapping[str, str] = field(default_factory=dict)
    held: Mapping[str, str] = field(default_factory=dict)
    definitions: Callable[[str], Mapping[str, Any] | None] | None = None
    compiled: Callable[[str], Sequence[str]] | None = None

    @classmethod
    def of_shown(
        cls,
        shown: Mapping[str, PinSource],
        source_of: Callable[[str], SelectedSource | None],
        block_of: Callable[[str], Mapping[str, Any] | None],
        *,
        pinned: Collection[str] = (),
        definitions: Callable[[str], Mapping[str, Any] | None] | None = None,
        compiled: Callable[[str], Sequence[str]] | None = None,
    ) -> Parts:
        """The parts of the datasets `shown` to the planner.

        A dataset a requirement pins that the planner was not shown is a reading too, so the user's
        prices choice on its measure holds it. A pin compiled from a shown part on other scope
        options is that part's other count, so the choice on the part holds it.
        """
        pinned_only = [
            spec_id
            for spec_id in dict.fromkeys(pinned)
            if spec_id not in shown and block_of(spec_id) is not None
        ]
        counts = (
            {count for part in shown for count in compiled(part)} if compiled is not None else set()
        )
        return cls(
            source_of,
            block_of,
            shown=[*shown.keys(), *pinned_only],
            searched=[
                *(
                    spec_id
                    for spec_id, source in shown.items()
                    if source.settled and source.other_count_of is None
                ),
                *(spec_id for spec_id in pinned_only if spec_id not in counts),
            ],
            definitions=definitions,
            compiled=compiled,
        )

    def priced_by(self, choices: Mapping[str, PricesChoice]) -> Parts:
        """These parts with those `choices` prices marked, and the currency each choice holds its
        fetched series to. A fetched series that is itself a priced part stays that part's alone,
        so no series belongs to two parts.
        """
        return replace(
            self,
            priced=frozenset(choices),
            held={
                part: choice.held_currency
                for part, choice in choices.items()
                if choice.held_currency is not None
            },
            fetched={
                series: part
                for part, choice in choices.items()
                if choice.held_currency is not None
                for series in (choice.spec_id, choice.former)
                if series is not None and series not in choices
            },
        )

    def unit_of(self, spec_id: str) -> UnitReading:
        source = self.source_of(spec_id)
        return source_unit(source) if source is not None else UnitReading()

    def offers(self, part: str) -> tuple[str, ...]:
        """The series a `/v2` `part` offers in its place as another count: the dataset of each
        alternative, and the one each scope option's ready edit stored. A unit option's edit
        stores the same count in other prices, which `same_measure` reads among the shown series.
        """
        answer = answered_part(self.block_of(part))
        if answer is None:
            return ()
        listed = [
            one
            for alt in answer.get("alternatives") or ()
            if isinstance(alt, Mapping)
            and alt.get("relation") in ("measure", "scope")
            and (one := dataset_id(alt)) is not None
        ]
        compiled = self.compiled(part) if self.compiled is not None else ()
        return tuple(one for one in dict.fromkeys((*listed, *compiled)) if one != part)

    def offered(self, part: str) -> list[str]:
        return [part, *self.offers(part)]

    def series(self, part: str) -> frozenset[str]:
        return frozenset(
            {
                part,
                *(one for one, owner in self.fetched.items() if owner == part),
                *(one for one in self._reached(part) if self.owner_of(one) in (part, None)),
            }
        )

    def _reached(self, reading: str) -> list[str]:
        currencies = [self.unit_of(reading).currency]
        if (held := self.held.get(reading)) is not None and held not in currencies:
            currencies.append(held)
        offered = self.offered(reading)
        return [
            *offered,
            *(
                found
                for currency in currencies
                for one in offered
                for found in self.same_measure(one, currency)
            ),
        ]

    def _measures(self, reading: str) -> list[str]:
        return self.same_measure(reading, self.unit_of(reading).currency)

    @cached_property
    def _readings(self) -> tuple[str, ...]:
        """The series a search settled on that are not in constant prices. A constant series is one
        found for a reading's prices.
        """
        searched = self.shown if self.searched is None else self.searched
        return tuple(one for one in searched if self.unit_of(one).prices != "constant")

    def _part_of(self, reading: str) -> str:
        """The reading whose part `reading` is: the first priced reading measuring what it measures,
        whatever the shown order, else the first such reading. Readings differing only in window
        are one part. Another count or currency is another measure, save the currency the user's
        whole unit holds a part to.
        """
        holder = next(
            (
                one
                for one, currency in self.held.items()
                if one != reading and reading in self.same_measure(one, currency)
            ),
            None,
        )
        if holder is not None:
            return holder
        same = [reading, *(one for one in self._measures(reading) if one in self._readings)]
        ordered = [one for one in self._readings if one in same]
        return next((one for one in ordered if one in self.priced), ordered[0])

    def owner_of(self, spec_id: str) -> str | None:
        """The one reading whose part `spec_id` belongs to, `None` when none reaches it: the
        readings measuring what it measures come before those reaching it through another count,
        each time a priced one first.

        So a gross and a net part of one flow pair never claim each other's series, and a constant
        series goes to the reading the user priced.
        """
        if spec_id in self.fetched:
            return self.fetched[spec_id]
        if spec_id in self._readings:
            return spec_id if spec_id in self.priced else self._part_of(spec_id)
        for claims in (self._measures, self._reached):
            claimants = [one for one in self._readings if spec_id in claims(one)]
            if claimants:
                return next(
                    (one for one in claimants if one in self.priced), self._part_of(claimants[0])
                )
        return None

    def current_of(self, part: str, pin: str) -> str | None:
        wanted = self.measure(pin)
        if wanted is None:
            return None
        return next(
            (
                one
                for one in self.offered(part)
                if one != pin and self.owner_of(one) in (part, None) and self.measure(one) == wanted
            ),
            None,
        )

    def measures_alike(self, one: str, other: str) -> bool:
        """Whether `one` and `other` measure the same thing, window, unit and prices left out. Two
        unknown measures are not alike.
        """
        measure = self.measure(one)
        return measure is not None and measure == self.measure(other)

    def measure(self, spec_id: str) -> dict[str, Any] | None:
        return measure_of(self.definitions(spec_id) if self.definitions is not None else None)

    def same_measure(self, series: str, currency: str | None) -> list[str]:
        """Each other shown series measuring what `series` measures, in `currency` and any prices.
        Provenance and measurement method match too.
        """
        wanted = self.measure(series)
        if wanted is None:
            return []
        return [
            spec_id
            for spec_id, identity in self._identities.items()
            if spec_id != series
            and identity == wanted
            and self.unit_of(spec_id).currency == currency
        ]

    @cached_property
    def _identities(self) -> dict[str, dict[str, Any] | None]:
        return {spec_id: self.measure(spec_id) for spec_id in self.shown}

    def constant_found(
        self, series: str, currency: str | None, *, part: str
    ) -> tuple[str, UnitReading] | None:
        held = self.series(part)
        for spec_id in self.same_measure(series, currency):
            if spec_id not in held:
                continue
            reading = self.unit_of(spec_id)
            if reading.prices == "constant" and reading.base_year is not None:
                return spec_id, reading
        return None


def answer_measure_key(part: Mapping[str, Any], definition: Mapping[str, Any] | None) -> str | None:
    """What the `/v2` `part` measures, its window and prices left out, with its currency, as a
    comparable key. Parts with equal keys take one prices choice, as `Parts.same_measure` reads
    them. `None` when no definition was read.
    """
    if definition is None:
        return None
    try:
        source = source_of_answer(part, definition=definition)
    except ValueError:
        source = None
    return identity_measure_key(definition, source)


def source_measure_key(source: SelectedSource) -> str | None:
    return identity_measure_key(source.identity, source)


def identity_measure_key(identity: object, source: SelectedSource | None) -> str | None:
    """The measure key of an identity version 2 definition, with the currency `source_unit` reads,
    or with no source the currency the definition's `unit` requests. `None` for any other
    identity.
    """
    measure = measure_of(identity)
    if measure is None:
        return None
    if source is not None:
        currency = source_unit(source).currency
    else:
        requested = requested_unit_of(identity) if isinstance(identity, Mapping) else None
        currency = requested.currency if requested is not None else None
    return json.dumps([measure, currency], sort_keys=True)


# The members of a version 2 definition that state no part of its measure.
_NOT_MEASURE = frozenset({"identity_version", "window", "unit", "family"})


def measure_of(definition: object) -> dict[str, Any] | None:
    """What an identity version 2 definition measures, in a form where two definitions stating one
    measure in another order read as one. Its window, prices and taxonomy family are left out.

    `None` for any other definition: dfo-apis' import gives the version 2 definition a version 1
    identity measures as, which the harness does not restate.
    """
    if not isinstance(definition, Mapping) or not is_version_2(definition):
        return None
    measure = {k: v for k, v in definition.items() if k not in _NOT_MEASURE}
    shape = measure.get("shape")
    if isinstance(shape, Mapping):
        measure["shape"] = _v2_shape(shape)
    facets = measure.pop("facets", None)
    if isinstance(facets, Mapping):
        kept = {axis: _sorted_binding(value) for axis, value in facets.items() if axis != "unit"}
        if kept := {axis: value for axis, value in kept.items() if _names(value)}:
            measure["facets"] = kept
    roles = measure.pop("roles", None)
    if isinstance(roles, Mapping) and roles:
        measure["roles"] = {
            role: sorted(refs) if isinstance(refs, list) else refs for role, refs in roles.items()
        }
    if isinstance(open_roles := measure.get("open_roles"), list):
        measure["open_roles"] = sorted(open_roles)
    return measure


def _v2_shape(shape: Mapping[str, Any]) -> dict[str, Any]:
    kept = {k: v for k, v in shape.items() if k not in ("measurement_qualifier", "slots")}
    slots = shape.get("slots")
    if isinstance(slots, Mapping) and (
        bound := {
            prop: _sorted_binding(binding) for prop, binding in slots.items() if _names(binding)
        }
    ):
        kept["slots"] = bound
    return kept


def _names(binding: object) -> bool:
    return binding is not None and binding != {"absent": True}


def _sorted_binding(binding: object) -> object:
    if isinstance(binding, Mapping) and isinstance(refs := binding.get("set"), list):
        return {**binding, "set": sorted(refs)}
    return binding


def source_unit(source: SelectedSource) -> UnitReading:
    """What `source`'s unit states: the whole unit it is served in, else its unit id's structure,
    then its measure's `measurement_qualifier` for the prices and its unit's label for the
    currency.
    """
    stated = source_stated_unit(source)
    if stated is not None:
        return UnitReading(stated.currency, stated.prices, stated.base_year)
    reading = read_unit_dcid(source.unit_ref)
    if reading.prices is None:
        shape = engine_view(source.identity or {}).get("shape")
        qualifier = shape.get("measurement_qualifier") if isinstance(shape, dict) else None
        reading = reading._replace(
            prices=BASES.get(qualifier) if isinstance(qualifier, str) else None
        )
    if reading.currency is None:
        reading = reading._replace(currency=read_unit_currency(source.unit_ref, source.unit_label))
    return reading


def shares_of_money(plan: Plan) -> dict[str, frozenset[UnitReading]]:
    """The units of the amounts each share of money in `plan` is worked out from, by requirement id.
    A quotient counts where pricing recorded it as a share or it divides a change over time.
    """
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    recorded = share_ids(plan)

    def money(side: str) -> frozenset[UnitReading]:
        units = {
            source_unit(source)
            for each in dataset_roots(by_id, side)
            if (source := stored_source(plan, each)) is not None
        }
        return frozenset(unit for unit in units if unit.currency is not None)

    shares: dict[str, frozenset[UnitReading]] = {}
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, ShareOfRequirement | QuotientRequirement):
            continue
        top, bottom = (money(side) for side in inputs_of(requirement))
        divided = (
            isinstance(requirement, ShareOfRequirement)
            or requirement.id in recorded
            or (top and bottom and divides_change(by_id, requirement.id))
        )
        if divided and (units := top | bottom):
            shares[requirement.id] = units
    return shares


class _Wanted(NamedTuple):
    """What a requirement reading a priced part states to honour the user's choice: `unit`, and
    `pin` when it moves to another series of the part. `unit` is `None` when no series shown
    serves those prices. `exact` when the requirement states `unit` whole.
    """

    unit: Unit | None
    pin: str | None = None
    exact: bool = False


def wanted(
    pin: str | None, currency: str | None, part: str, choice: PricesChoice, parts: Parts
) -> _Wanted:
    """The unit, and the series, a requirement pinning `pin` states in `choice`'s prices.

    For constant prices a pin not in them moves: to the series the user picked when the pin is the
    part itself, else to one a search found measuring the same in that currency, with that series'
    base year. For current prices a constant pin moves to the series of the part measuring the same.
    """
    whole = _whole_unit(pin, part, choice, parts)
    return whole if whole is not None else _prices_wanted(pin, currency, part, choice, parts)


def _prices_wanted(
    pin: str | None, currency: str | None, part: str, choice: PricesChoice, parts: Parts
) -> _Wanted:
    own = parts.unit_of(pin) if pin is not None else UnitReading()
    currency = choice.held_currency or currency or own.currency or parts.unit_of(part).currency
    if currency is None:
        return _Wanted(None)
    if choice.prices == "current":
        if own.prices != "constant":
            return _Wanted(Unit(currency=currency, prices="current"))
        moved = parts.current_of(part, pin) if pin is not None else None
        return _Wanted(Unit(currency=currency, prices="current"), moved) if moved else _Wanted(None)
    if own.prices == "constant" and own.base_year is not None:
        return _Wanted(Unit(currency=currency, prices="constant", base_year=own.base_year))
    found = _constant_series(pin, part, choice, parts, currency) if pin is not None else None
    if found is None:
        return _Wanted(None)
    return _Wanted(Unit(currency=currency, prices="constant", base_year=found[1]), found[0])


def _whole_unit(pin: str | None, part: str, choice: PricesChoice, parts: Parts) -> _Wanted | None:
    """What a requirement states for a choice naming a whole unit. `None` when the choice names
    none, or `pin` is none of the part's series and does not measure what the series fetched for
    it measures.

    The pin stands when it is served in the unit, and moves to the fetched series when it is the
    part or measures what that series measures. Another of the part's series stands, held to the
    unit.
    """
    if choice.unit is None or choice.spec_id is None or pin is None:
        return None
    if pin == choice.spec_id or _served_in(parts.unit_of(pin), choice.unit):
        return _Wanted(choice.unit, exact=True)
    if pin == part or parts.measures_alike(pin, choice.spec_id):
        return _Wanted(choice.unit, choice.spec_id, exact=True)
    if pin in parts.series(part):
        return _Wanted(choice.unit, exact=True)
    return None


def _served_in(reading: UnitReading, unit: Unit) -> bool:
    return (reading.currency, reading.prices, reading.base_year) == (
        unit.currency,
        unit.prices,
        unit.base_year,
    )


def _constant_series(
    pin: str, part: str, choice: PricesChoice, parts: Parts, currency: str
) -> tuple[str, int] | None:
    """The series in constant prices a requirement moves to, with its base year: the one the user
    picked, when `pin` is the part itself, else one a search found measuring what `pin` measures
    in `currency`.
    """
    reading = parts.unit_of(choice.spec_id) if choice.spec_id is not None else UnitReading()
    if (
        pin == part
        and choice.spec_id is not None
        and reading.prices == "constant"
        and reading.base_year is not None
    ):
        return choice.spec_id, reading.base_year
    found = parts.constant_found(pin, currency, part=part)
    if found is None or found[1].base_year is None:
        return None
    return found[0], found[1].base_year


def _refusal(
    code: ProblemCode,
    lead: str,
    *,
    slot: str,
    part: str,
    reading: object,
    choice: PricesChoice,
    requirement_id: object,
    wanted: _Wanted,
    propose: str,
    outcome: Literal[Outcome.REFUSED, Outcome.INVALID_INPUT],
) -> dict[str, object]:
    """The refusal naming what a requirement reading `part` states to honour `choice`.

    With no unit to state, the planner asks the user which prices to go on in. Once the user has
    answered that and kept constant prices, only a search can find a series in them, and the planner
    has none: `PRICES_UNSERVED` ends its entry.
    """
    detail: dict[str, Any] = {
        "slot": slot,
        "chosen": choice.label,
        "part": part,
        "requirement_id": requirement_id,
    }
    if wanted.unit is None and choice.asked and choice.prices == "constant":
        return problem(
            ProblemCode.PRICES_UNSERVED,
            f"{lead} No series shown serves it in {choice.label}, and the user kept them "
            "when asked, so a search for them has to find one first.",
            outcome=Outcome.REFUSED,
            detail={**detail, "reading": reading if isinstance(reading, str) else part},
        )
    if wanted.unit is None:
        return problem(
            code,
            f"{lead} No series shown serves it in {choice.label}. Ask the user through "
            f"`{ASK_USER_NAME}`, with the action's `options`, which prices "
            "to go on in; once they pick, a patch states those.",
            outcome=outcome,
            action=Action(
                call=PLANNER_ASK,
                arguments={"options": [dict(option) for option in PRICES_OPTIONS]},
                needs=("message",),
            ),
            detail=detail,
        )
    detail["unit"] = wanted.unit.model_dump(mode="json", exclude_none=True)
    moved = ""
    if wanted.pin is not None:
        detail["pin"] = wanted.pin
        moved = f" and pin {wanted.pin}, the series of this part in {choice.words}"
    return problem(
        code,
        f"{lead} State `unit` {detail['unit']} on it{moved}.",
        outcome=outcome,
        action=Action(call=propose, needs=("evidence_requirements",)),
        detail=detail,
    )


def prices_decisions(
    choices: Mapping[str, PricesChoice],
    patch: Sequence[EvidenceRequirement],
    requirements: Sequence[EvidenceRequirement],
    *,
    parts: Parts,
    propose: str,
) -> tuple[list[Decision], list[EvidenceRequirement]] | dict[str, object]:
    """The user's `choices` as their decisions, with `patch` citing them, or the refusal of the
    plan.

    A requirement reads a part when its pin, or the pin of the part a declared whole is compiled
    from, is one of the part's series. The parts on one unit row state one decision between them. A
    requirement that cites one and is not in `patch` is appended, so `Plan.amend` replaces it. A
    part no requirement reads states nothing.
    """
    parts = parts.priced_by(choices)
    slot_of = decision_slots(choices)
    read = _Readings.of(choices, requirements, parts=parts)
    decisions: dict[str, Decision] = {}
    slots: dict[str, list[str]] = {}
    for part, choice in choices.items():
        slot = slot_of[part]
        reading = read.by_part[part]
        for requirement in reading:
            unit = requirement.unit
            want = wanted(
                read.pin(requirement),
                unit.currency if unit is not None else None,
                part,
                choice,
                parts,
            )
            if read.row_of.get(requirement.id) == (part, True) and not want.exact:
                # It cites the row: the plan holds its pin to the row's unit.
                assert choice.unit is not None
                want = _Wanted(choice.unit, exact=True)
            if unit is None:
                code, opening = ProblemCode.USER_DECISION_DROPPED, "states no `unit`"
            elif unit.prices != choice.prices:
                code = ProblemCode.USER_DECISION_CONTRADICTED
                opening = f"states `unit` in {unit.prices} prices"
            elif choice.held_currency not in (None, unit.currency):
                code = ProblemCode.USER_DECISION_CONTRADICTED
                opening = f"states `unit` in {unit.currency}"
            elif want.exact and unit != want.unit:
                code = ProblemCode.USER_DECISION_CONTRADICTED
                opening = f"states `unit` {unit.model_dump(mode='json', exclude_none=True)}"
            elif want.unit is None or want.pin is not None:
                code = ProblemCode.USER_DECISION_CONTRADICTED
                other = "another unit" if want.exact else "other prices"
                opening = f"pins {requirement.source_spec_id}, a series in {other}"
            else:
                continue
            return _refusal(
                code,
                f"The user chose {choice.words} for part {part} answering an ask, and "
                f"{requirement.id!r} {opening}.",
                slot=slot,
                part=part,
                reading=read.pin(requirement),
                choice=choice,
                requirement_id=requirement.id,
                wanted=want,
                propose=propose,
                outcome=Outcome.REFUSED,
            )
        if not reading:
            continue
        decisions.setdefault(
            slot,
            Decision(
                slot=slot,
                description="Which prices the figures are in.",
                options=tuple(
                    choice.words if label == choice.label else label
                    for label in (CURRENT_PRICES, CONSTANT_PRICES)
                ),
                chosen=choice.words,
                resolved_by=ResolvedBy.USER,
                rationale=f"The user chose {choice.words}.",
                fixes=DecisionFixes(prices=choice.prices),
            ),
        )
        for requirement in reading:
            if slot not in (*requirement.decision_ids, *slots.get(requirement.id, ())):
                slots.setdefault(requirement.id, []).append(slot)
    citing = {
        requirement.id: requirement.model_copy(
            update={"decision_ids": (*requirement.decision_ids, *slots[requirement.id])}
        )
        for requirement in requirements
        if requirement.id in slots
    }
    stated = {requirement.id for requirement in patch}
    return list(decisions.values()), [
        *(citing.get(requirement.id, requirement) for requirement in patch),
        *(requirement for rid, requirement in citing.items() if rid not in stated),
    ]


@dataclass(frozen=True)
class _Readings:
    """Which dataset requirements read each part `prices_decisions` prices.

    `pin` is the series a requirement reads: its pin, or for a declared whole its part's, whose
    dataset the whole is compiled from. `row_of` has the unit row part read by each requirement that
    no part reads by its series.
    """

    pin: Callable[[DatasetRequirement], str | None]
    row_of: Mapping[str, tuple[str, bool]]
    by_part: Mapping[str, list[DatasetRequirement]]

    @classmethod
    def of(
        cls,
        choices: Mapping[str, PricesChoice],
        requirements: Sequence[EvidenceRequirement],
        *,
        parts: Parts,
    ) -> _Readings:
        by_id = {requirement.id: requirement for requirement in requirements}

        def read_pin(requirement: DatasetRequirement) -> str | None:
            whole = (
                by_id.get(requirement.whole_of.part) if requirement.whole_of is not None else None
            )
            return (
                whole.source_spec_id
                if isinstance(whole, DatasetRequirement)
                else requirement.source_spec_id
            )

        datasets = [r for r in requirements if isinstance(r, DatasetRequirement)]
        series_of = {part: parts.series(part) for part in choices}
        row_of = _row_readers(
            datasets,
            choices,
            read_pin=read_pin,
            series_of=series_of,
            slot_of=decision_slots(choices),
            parts=parts,
        )
        return cls(
            pin=read_pin,
            row_of=row_of,
            by_part={
                part: [
                    requirement
                    for requirement in datasets
                    if read_pin(requirement) in series_of[part]
                    or row_of.get(requirement.id, ("",))[0] == part
                ]
                for part in choices
            },
        )


def part_readings(
    choices: Mapping[str, PricesChoice],
    requirements: Sequence[EvidenceRequirement],
    *,
    parts: Parts,
) -> dict[str, tuple[str, ...]]:
    read = _Readings.of(choices, requirements, parts=parts.priced_by(choices))
    return {
        part: tuple(requirement.id for requirement in reading)
        for part, reading in read.by_part.items()
    }


class UnreadMeasure(NamedTuple):
    requirement_id: str
    pin: str
    slot: str


def unread_measures(
    choices: Mapping[str, PricesChoice],
    requirements: Sequence[EvidenceRequirement],
    *,
    parts: Parts,
) -> list[UnreadMeasure]:
    """Each dataset requirement no priced part reads and whose pin's measure is unknown, since no
    definition of its dataset is on record. It reads as unread and never as measuring something
    else, which would drop the user's prices from it.
    """
    if not choices:
        return []
    parts = parts.priced_by(choices)
    read = _Readings.of(choices, requirements, parts=parts)
    reading = {requirement.id for held in read.by_part.values() for requirement in held}
    slot = next(iter(decision_slots(choices).values()))
    unread: dict[str, UnreadMeasure] = {}
    for requirement in requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.id in reading:
            continue
        pin = read.pin(requirement)
        if (
            pin is not None
            and parts.measure(pin) is None
            and answered_part(parts.block_of(pin)) is not None
        ):
            unread.setdefault(requirement.id, UnreadMeasure(requirement.id, pin, slot))
    return list(unread.values())


def _row_readers(
    requirements: Sequence[DatasetRequirement],
    choices: Mapping[str, PricesChoice],
    *,
    read_pin: Callable[[DatasetRequirement], str | None],
    series_of: Mapping[str, Collection[str]],
    slot_of: Mapping[str, str],
    parts: Parts,
) -> dict[str, tuple[str, bool]]:
    """The unit row part read by each requirement that no part reads by its series, and whether it
    cites the row.

    One citing the row reads its first part, whatever series a switch of the card moved it to, and
    states the row's unit whole. One citing none reads the first part whose series measures what its
    pin measures, such as the part pinned again in the unit it is served in.
    """
    rows = {
        part: choice
        for part, choice in choices.items()
        if choice.group is not None and choice.unit is not None
    }
    readers: dict[str, tuple[str, bool]] = {}
    for requirement in requirements:
        pin = read_pin(requirement)
        if any(pin in series for series in series_of.values()):
            continue
        cited = next((part for part in rows if slot_of[part] in requirement.decision_ids), None)
        if cited is not None:
            readers[requirement.id] = (cited, True)
            continue
        part = next(
            (
                part
                for part, choice in rows.items()
                if pin is not None
                and choice.spec_id is not None
                and parts.measures_alike(pin, choice.spec_id)
            ),
            None,
        )
        if part is not None:
            readers[requirement.id] = (part, False)
    return readers


def base_year_refusal(
    exc: ValidationError,
    requirements: Sequence[Any],
    *,
    choices: Mapping[str, PricesChoice],
    parts: Parts,
    propose: str,
) -> dict[str, object] | None:
    """The refusal of a requirement reading a part the user priced whose `unit` states constant
    prices with no base year, or `None`. It names what `prices_decisions` would.
    """
    parts = parts.priced_by(choices)
    for error in exc.errors(include_url=False, include_input=False):
        if not isinstance(error.get("ctx", {}).get("error"), BaseYearUnstatedError):
            continue
        loc = error["loc"]
        if len(loc) < 2 or loc[0] != "evidence_requirements" or not isinstance(loc[1], int):
            continue
        if loc[1] >= len(requirements) or not isinstance(raw := requirements[loc[1]], dict):
            continue
        pin = raw.get("source_spec_id")
        if not isinstance(pin, str):
            continue
        part = next((part for part in choices if pin in parts.series(part)), None)
        if part is None:
            continue
        choice = choices[part]
        unit = raw.get("unit")
        currency = unit.get("currency") if isinstance(unit, dict) else None
        return _refusal(
            ProblemCode.INVALID_PLAN,
            f"The user chose {choice.words} for part {part} answering an ask, and "
            f"{raw.get('id')!r} states constant prices with no `base_year`.",
            slot=decision_slots(choices)[part],
            part=part,
            reading=pin,
            choice=choice,
            requirement_id=raw.get("id"),
            wanted=wanted(
                pin, currency if isinstance(currency, str) else None, part, choice, parts
            ),
            propose=propose,
            outcome=Outcome.INVALID_INPUT,
        )
    return None
