"""`UnitChecks`: whether the units of a step's sides agree."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, NamedTuple

from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from pydantic import JsonValue

from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.compilation.readings import (
    SINGLE_INPUT,
    ComposedUnit,
    FrameUnit,
    Ratio,
    StatVarPart,
    _PerRowUnit,
    denoted_unit,
    frame_unit,
)
from harness.pipeline.compilation.state import BuildBase
from harness.pipeline.compilation.unit_pairs import (
    Carried,
    Composed,
    ComposedShape,
    DerivedUnit,
    Retrieved,
    frame_unit_source,
    unit_shape,
)
from harness.pipeline.evidence.series import read_source_unit
from harness.pipeline.evidence.units import UnitReading
from harness.plan.model.requirements import DatasetRequirement, Unit
from harness.plan.search.families import pinned_stat_var
from harness.plan.shapes.rules import ValueKind
from harness.plan.terms.operations import (
    QuotientOfOperation,
    ShareOfOperation,
    Side,
    SumOfOperation,
)
from harness.plan.terms.workflow import SelectedSource

if TYPE_CHECKING:
    from harness.pipeline.compilation.compile import Build


class UnitChecks(BuildBase):
    def _check_frame_units(self: Build, op_id: str, left: Side, right: Side) -> None:
        """Report two sides whose frames declare their units differently.

        Sides pair when their units denote one currency, price basis and base year, whatever form
        states it, and two unit-less sides pair. A side whose unit cannot be known ahead is left to
        analysis-mcp. dfo-apis refuses constant-price amounts deflated by different prices, which no
        request states.

        The issue names a requirement only where a change to it clears the pair. A share reports
        `SHARE_UNITS_DIFFER`, since `quotient_of` divides the same sides, but not for a composed
        side or a ratio, which it does not divide.
        """
        shares = isinstance(self.operations[op_id], ShareOfOperation)
        if shares and any(
            self._ratio_held(side.input) in (Ratio.SHARE, Ratio.CHANGE) for side in (left, right)
        ):
            # `_check_ratio_sides` reports a share of a ratio.
            return
        units: list[JsonValue | ComposedUnit] = []
        ratios: list[Ratio | None] = []
        for side in (left, right):
            resolved = self.shapes.get(side.input)
            if resolved is None:
                return
            ratio = self._ratio_held(side.input)
            ratios.append(ratio)
            if ratio is Ratio.UNITLESS:
                units.append(None)
                continue
            if (
                ratio is None
                and resolved.shape.value not in (ValueKind.MEASURED, ValueKind.DIFFERENCE)
            ) or (unit := self._side_unit(side.input)) is _PerRowUnit.PER_ROW:
                return
            units.append(unit)
        if self._one_unit((left.input, units[0]), (right.input, units[1])):
            return
        if any(ratio is not None for ratio in ratios):
            self._report_ratio_side_units(
                op_id, list(zip((left, right), ratios, units, strict=True))
            )
            return
        held = [
            self._source_held(side.input, unit)
            for side, unit in zip((left, right), units, strict=True)
        ]
        if all(held):
            self._report_source_units(op_id, left, right, shares=shares)
            return
        self._report_derived_units(op_id, (left, right), units, held, shares=shares)

    def _source_held(self, op_id: str, unit: JsonValue | ComposedUnit) -> bool:
        """Whether `unit` is the one the frame's single upstream source declares, so a change to
        that source's requirement changes it.
        """
        source = self._source_upstream(op_id)
        return (
            source is not None and not isinstance(unit, ComposedUnit) and frame_unit(source) == unit
        )

    def _report_derived_units(
        self: Build,
        op_id: str,
        sides: tuple[Side, Side],
        units: list[JsonValue | ComposedUnit],
        held: list[bool],
        *,
        shares: bool,
    ) -> None:
        """Report two sides in different `units` when one is composed or rests on more than one
        source, as `held` says.

        Only a source-held unit-less side names its requirement as one a source in the other side's
        unit would clear, since no one source states another side's unit.
        """
        left, right = sides
        left_words, right_words = (
            self._unit_words(side.input, unit) for side, unit in zip(sides, units, strict=True)
        )
        if not any(isinstance(unit, ComposedUnit) for unit in units):
            if None in units and not shares:
                (unbound, unbound_held), (bound, bound_unit) = (
                    ((left, held[0]), (right, units[1]))
                    if units[0] is None
                    else ((right, held[1]), (left, units[0]))
                )
                assert not isinstance(bound_unit, ComposedUnit)
                bound_denoted = self._side_denoted(bound.input)
                self._report_unit_unbound(
                    op_id,
                    unbound=self._requirement_upstream(unbound.input) if unbound_held else None,
                    bound=self._requirement_upstream(bound.input),
                    # A unit requested by role is named as one, and any other exactly.
                    bound_unit=(
                        _unit_cell(bound_unit, bound_denoted)
                        if isinstance(bound_unit, dict)
                        else _bound_unit_words(bound_unit, bound_denoted)
                    ),
                )
                return
            if shares:
                self._report_share_units(op_id, left_words, right_words)
                return
        self._issue(
            CompileIssueCode.FRAME_UNITS_DIFFER,
            f"operation {op_id!r} pairs a side in {left_words} with one in {right_words}, "
            "and two frames in different units cannot be set against each other",
            operation_id=op_id,
        )

    def _one_unit(
        self,
        one: tuple[str, FrameUnit | ComposedUnit],
        other: tuple[str, FrameUnit | ComposedUnit],
    ) -> bool:
        """Whether two frames are in the same unit cell, or in units that denote one currency, price
        basis and base year. Composed units are compared part by part.
        """
        (one_id, one_unit), (other_id, other_unit) = one, other
        if one_unit == other_unit:
            return True
        if any(unit is None or isinstance(unit, _PerRowUnit) for unit in (one_unit, other_unit)):
            return False
        shapes = unit_shape(self.operations, one_id), unit_shape(self.operations, other_id)
        if isinstance(one_unit, ComposedUnit) and isinstance(other_unit, ComposedUnit):
            first, second = shapes
            if not isinstance(first, ComposedShape) or not isinstance(second, ComposedShape):
                return False
            return (
                one_unit.numerator == other_unit.numerator
                or self._denote_one(first.numerator, second.numerator)
            ) and (
                one_unit.denominator == other_unit.denominator
                or self._denote_one(first.denominator, second.denominator)
            )
        first, second = shapes
        return (
            isinstance(first, frozenset)
            and isinstance(second, frozenset)
            and self._denote_one(first, second)
        )

    def _denote_one(self, one: Iterable[str], other: Iterable[str]) -> bool:
        denoted = self._denoted_by(one)
        return denoted is not None and denoted == self._denoted_by(other)

    def _denoted_by(self, requirement_ids: Iterable[str]) -> Unit | None:
        """The one unit the sources for `requirement_ids` denote, or `None` when they denote
        several, one denotes none, or there is none.
        """
        sources = [self._source_of(requirement_id) for requirement_id in requirement_ids]
        denoted = {None if source is None else denoted_unit(source) for source in sources}
        return denoted.pop() if len(denoted) == 1 else None

    def _side_denoted(self, op_id: str) -> Unit | None:
        """What the unit of the frame at `op_id` denotes, or `None` for a unit an operation writes
        or composes.
        """
        carried = unit_shape(self.operations, op_id)
        return self._denoted_by(carried) if isinstance(carried, frozenset) else None

    def _report_ratio_side_units(
        self, op_id: str, sides: list[tuple[Side, Ratio | None, JsonValue | ComposedUnit]]
    ) -> None:
        """Report `FRAME_UNIT_UNBOUND` for two sides in different units, one a ratio.

        The issue names the other side's requirement where a source in the ratio's unit would pair,
        such as a published share against a computed one. Only `growth` writes
        `RELATIVE_CHANGE_UNIT`, so no source clears a pair with one.
        """
        (ratio_side, ratio, ratio_unit), (other, other_ratio, other_unit) = (
            sides if sides[0][1] is not None else sides[::-1]
        )
        held = (
            "a rank position, which has no unit"
            if ratio is Ratio.UNITLESS
            else f"in {self._unit_words(ratio_side.input, ratio_unit)}"
        )
        tool = self.operations[op_id].kind.value
        requirement = (
            self._requirement_upstream(other.input)
            if other_ratio is None and ratio is not Ratio.CHANGE
            else None
        )
        other_side = (
            f"requirement {requirement.id!r}" if requirement is not None else repr(other.input)
        )
        clears = (
            f"; a source for {other_side} that declares "
            f"{'no unit' if ratio is Ratio.UNITLESS else ratio_unit} would also clear it"
            if requirement is not None
            else ""
        )
        self._issue(
            CompileIssueCode.FRAME_UNIT_UNBOUND,
            f"operation {op_id!r} sets {other_side}, in "
            f"{self._unit_words(other.input, other_unit)}, against {ratio_side.input!r}, "
            f"{held}. {tool} pairs two sides in one unit or two with none, and quotient_of "
            f"divides no share, growth rate or rank position, so no operation computes "
            f"this from these sources{clears}",
            operation_id=op_id,
            requirement_id=requirement.id if requirement is not None else None,
        )

    def _ratio_held(self, op_id: str) -> Ratio | None:
        """The ratio the frame at `op_id` is, or `None`.

        `Ratio.CHANGE` is a relative growth or an absolute change of one. `Ratio.SHARE` needs a
        `share_of` behind it, since a source may publish its values in per cent.
        """
        resolved = self.shapes.get(op_id)
        if resolved is None:
            return None
        if resolved.shape.value is ValueKind.ORDINAL:
            return Ratio.UNITLESS
        unit = self._side_unit(op_id)
        if unit == RELATIVE_CHANGE_UNIT:
            return Ratio.CHANGE
        if unit == PERCENT_UNIT and self._reads_share(op_id, seen=frozenset()):
            return Ratio.SHARE
        return None

    def _reads_share(self, op_id: str, *, seen: frozenset[str]) -> bool:
        """Whether the frame at `op_id` reads a `share_of` result, through single-input operations
        and either side of a `sum_of`.

        analysis-mcp marks a share's result as a ratio and keeps the mark through every later verb,
        and `quotient_of` refuses a side so marked.
        """
        while op_id not in seen:
            seen |= {op_id}
            operation = self.operations.get(op_id)
            if isinstance(operation, ShareOfOperation):
                return True
            if isinstance(operation, SumOfOperation):
                return any(
                    self._reads_share(side.input, seen=seen)
                    for side in (operation.left, operation.right)
                )
            if not isinstance(operation, SINGLE_INPUT):
                return False
            op_id = operation.input
        return False

    def _report_source_units(
        self: Build, op_id: str, left: Side, right: Side, *, shares: bool
    ) -> None:
        """Report two sides, each reading one retrieval, whose sources declare different units."""
        read: list[_SideUnit] = []
        for side in (left, right):
            source = self._source_upstream(side.input)
            assert source is not None
            unit = frame_unit(source)
            assert unit is not _PerRowUnit.PER_ROW
            denoted = denoted_unit(source)
            read.append(
                _SideUnit(
                    source=source,
                    unit=unit,
                    denoted=denoted,
                    reading=_unit_reading(source, denoted),
                    requirement=self._requirement_upstream(side.input),
                )
            )
        left_unit, left_denoted, left_req = read[0].unit, read[0].denoted, read[0].requirement
        right_unit, right_denoted, right_req = read[1].unit, read[1].denoted, read[1].requirement
        if shares and (left_unit is None or right_unit is None):
            self._report_share_units(
                op_id,
                *(
                    "no unit" if unit is None else _bound_unit_words(unit, denoted)
                    for unit, denoted in ((left_unit, left_denoted), (right_unit, right_denoted))
                ),
            )
            return
        if left_unit is None or right_unit is None:
            unbound, bound, bound_unit, bound_denoted = (
                (left_req, right_req, right_unit, right_denoted)
                if left_unit is None
                else (right_req, left_req, left_unit, left_denoted)
            )
            self._report_unit_unbound(
                op_id,
                unbound=unbound,
                bound=bound,
                bound_unit=_bound_unit_words(bound_unit, bound_denoted),
            )
            return
        if shares:
            self._report_share_units(
                op_id,
                _unit_cell(left_unit, left_denoted),
                _unit_cell(right_unit, right_denoted),
            )
            return
        if self._report_irreconcilable_units(op_id, read[0], read[1]):
            return
        constant = any(side.reading.prices == "constant" for side in read)
        self._issue(
            CompileIssueCode.FRAME_PRICE_BASES_DIFFER
            if constant
            else CompileIssueCode.FRAME_UNITS_DIFFER,
            f"operation {op_id!r} pairs a side in {read[0].words()} with one in "
            f"{read[1].words()}, and two frames in different units cannot be set against "
            "each other",
            operation_id=op_id,
        )

    def _report_irreconcilable_units(self, op_id: str, left: _SideUnit, right: _SideUnit) -> bool:
        """Report `FRAME_UNITS_IRRECONCILABLE` for a pinned side in constant prices no other side
        can match. Returns whether it reported.

        A pinned requirement is always served in its source's unit, and constant prices cannot be
        restated in current ones, so the other side has to be retrieved in that unit. That is
        impossible when the pinned unit states no base year a requirement may ask for, or when the
        other side is pinned too.
        """
        for pinned, other in ((left, right), (right, left)):
            requirement = pinned.requirement
            if (
                requirement is None
                or requirement.source_spec_id is None
                or pinned.reading.prices != "constant"
            ):
                continue
            other_pin = other.requirement
            if other_pin is not None and other_pin.source_spec_id is not None:
                why = f"requirement {other_pin.id!r} pins its source too"
            elif pinned.denoted is None:
                why = (
                    "its unit states no base year by unit id or by request, so no "
                    "requirement can ask for those prices"
                )
            else:
                continue
            self._issue(
                CompileIssueCode.FRAME_UNITS_IRRECONCILABLE,
                f"operation {op_id!r} pairs requirement {requirement.id!r}, whose pinned source "
                f"{pinned.source.spec_id} serves {pinned.words()}, with a side in "
                f"{other.words()}. No operation restates a series in other prices and "
                f"{why}, so the two sides can never be stated in one unit",
                operation_id=op_id,
                requirement_id=requirement.id,
            )
            return True
        return False

    def _side_unit(  # noqa: PLR0911 -- one branch per operation kind
        self, op_id: str, *, seen: frozenset[str] = frozenset()
    ) -> FrameUnit | ComposedUnit:
        """The unit the frame at `op_id` declares in its `unit` cells, as far as it is known ahead.

        `_PerRowUnit.PER_ROW` when no reading applies, as for a cycle (`seen`), or when a part of a
        composed unit cannot be named. A `compare` or `join` result is also `PER_ROW`: each is
        terminal, so no reader pairs or divides its unit.
        """
        operation = None if op_id in seen else self.operations.get(op_id)
        if operation is None:
            return _PerRowUnit.PER_ROW
        walked = seen | {op_id}
        source = frame_unit_source(operation)
        if isinstance(source, Retrieved):
            upstream = self._source_upstream(op_id)
            return frame_unit(upstream) if upstream is not None else _PerRowUnit.PER_ROW
        if isinstance(source, Carried):
            if isinstance(operation, SumOfOperation):
                return self._summed_unit(operation, seen=walked)
            (input_id,) = source.inputs
            return self._side_unit(input_id, seen=walked)
        if source is DerivedUnit.PERCENT:
            return PERCENT_UNIT
        if source is DerivedUnit.RELATIVE_CHANGE:
            return RELATIVE_CHANGE_UNIT
        if isinstance(source, Composed):
            assert isinstance(operation, QuotientOfOperation)
            return self._quotient_unit(operation)
        return _PerRowUnit.PER_ROW

    def _summed_unit(
        self, operation: SumOfOperation, *, seen: frozenset[str]
    ) -> FrameUnit | ComposedUnit:
        """`sum_of` writes its left side's unit, so two sides in one unit give it in the left side's
        form. Otherwise `_PerRowUnit.PER_ROW`.
        """
        left, right = (
            (side.input, self._side_unit(side.input, seen=seen))
            for side in (operation.left, operation.right)
        )
        return left[1] if self._one_unit(left, right) else _PerRowUnit.PER_ROW

    def _quotient_unit(self, operation: QuotientOfOperation) -> ComposedUnit | _PerRowUnit:
        numerator = self._composed_part(operation.numerator.input)
        denominator = self._composed_part(operation.denominator.input)
        if numerator is None or denominator is None:
            return _PerRowUnit.PER_ROW
        return ComposedUnit(numerator=numerator, denominator=denominator)

    def _composed_part(self, op_id: str) -> JsonValue | StatVarPart:
        """What a quotient names a side by: its unit, or its `StatVar` when it declares none. `None`
        leaves the side to analysis-mcp, as when its unit is composed or its source pins no one
        `StatVar`.
        """
        if op_id not in self.shapes:
            return None
        unit = self._side_unit(op_id)
        if unit is _PerRowUnit.PER_ROW or isinstance(unit, ComposedUnit):
            return None
        if unit is not None:
            return unit
        source = self._source_upstream(op_id)
        stat_var = pinned_stat_var(source.identity) if source is not None else None
        return StatVarPart(stat_var) if stat_var is not None else None

    def _unit_words(self, op_id: str, unit: JsonValue | ComposedUnit) -> str:
        if isinstance(unit, ComposedUnit):
            return f"{_part_words(unit.numerator)} per {_part_words(unit.denominator)}"
        if unit is None:
            return "no unit"
        if unit == RELATIVE_CHANGE_UNIT:
            resolved = self.shapes.get(op_id)
            if resolved is not None and resolved.shape.value is ValueKind.DIFFERENCE:
                return (
                    "a difference of two growth rates, each a fraction of the start value, "
                    "read in percentage points"
                )
            return "a fraction of the start value, as a relative growth"
        if self._ratio_held(op_id) is Ratio.SHARE:
            return "per cent, as a share"
        return _unit_cell(unit, self._side_denoted(op_id))

    def _derived_whole_of(self, part: Mapping[str, object], whole: Mapping[str, object]) -> bool:
        """Whether a requirement of `whole` is the declared whole of one of `part`'s.

        A plan reads a whole only as the denominator of a division that rests on that whole alone
        and whose numerator rests on its part alone, so one such requirement settles both operands.
        """
        return any(
            isinstance(stated := self.plan_requirements.get(requirement_id), DatasetRequirement)
            and stated.whole_of is not None
            and stated.whole_of.part in part
            for requirement_id in whole
        )


def _part_words(part: JsonValue | StatVarPart) -> str:
    if isinstance(part, StatVarPart):
        return f"StatVar {part.stat_var!r}"
    return f"unit {part!r}"


class _SideUnit(NamedTuple):
    source: SelectedSource
    unit: JsonValue
    denoted: Unit | None
    reading: UnitReading
    requirement: DatasetRequirement | None

    def words(self) -> str:
        """What the unit denotes, else what the source's unit states, else the unit cell in words."""
        if self.denoted is None and self.reading.prices is not None:
            return _reading_words(self.reading)
        return _unit_cell(self.unit, self.denoted)


def _unit_reading(source: SelectedSource, denoted: Unit | None) -> UnitReading:
    if denoted is not None:
        return UnitReading(denoted.currency, denoted.prices, denoted.base_year)
    return read_source_unit(source)


def _reading_words(reading: UnitReading) -> str:
    currency = reading.currency or "an unstated currency"
    if reading.prices == "current":
        return f"{currency} at current prices"
    if reading.base_year is not None:
        return f"{currency} at constant {reading.base_year} prices"
    return f"{currency} at constant prices of an unstated base year"


def _denoted_words(unit: Unit) -> str:
    if unit.base_year is not None:
        return f"{unit.currency} at constant {unit.base_year} prices"
    return f"{unit.currency} at {unit.prices} prices"


def _bound_unit_words(unit: JsonValue, denoted: Unit | None) -> str:
    return _denoted_words(denoted) if denoted is not None else f"unit {unit!r}"


def _unit_cell(unit: JsonValue, denoted: Unit | None) -> str:
    if denoted is not None:
        return _denoted_words(denoted)
    if isinstance(unit, dict):
        return "a unit requested by role"
    return "its source's own unit, whose price basis the source does not state"
