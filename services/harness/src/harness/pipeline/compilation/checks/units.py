"""`UnitChecks`: whether the units of a step's sides agree."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from common.apis.identity_view import engine_view
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from pydantic import JsonValue, ValidationError

from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.compilation.readings import (
    SINGLE_INPUT,
    ComposedUnit,
    FrameUnit,
    Ratio,
    StatVarPart,
    _PerRowUnit,
    frame_unit,
)
from harness.pipeline.compilation.state import BuildBase
from harness.pipeline.compilation.unit_pairs import (
    Carried,
    Composed,
    DerivedUnit,
    Retrieved,
    frame_unit_source,
)
from harness.pipeline.evidence.series import read_source_unit
from harness.pipeline.evidence.units import UnitReading, read_unit_dcid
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

        analysis-mcp pairs two slices only when their `unit` cells are equal
        (`cross_frame_unit_mismatch`), and each side's unit is read ahead as
        its source declares it (`frame_unit`): the request object for a
        definition bound to a unit by request, the source's unit ref for any
        other. A converted frame's cells add whose prices deflated a
        constant-price amount (`deflation_basis`), which no request states, so
        two sides bound to one request compile and analysis-mcp refuses them
        at run time when their bases differ.
        A frame downstream of a `quotient_of` declares the composed pair of
        its two sides' units, one holding a `share_of` result declares
        `PERCENT_UNIT`, a relative `growth` declares `RELATIVE_CHANGE_UNIT`, and a
        `sum_of` its sides' one unit (`_side_unit`). A side whose unit cannot be
        known ahead is left to analysis-mcp.

        A pair of sides each holding the unit of its one upstream source
        (`_source_held`) is reported by what those sources declare
        (`_report_source_units`), and its repairs name the requirement whose
        source to change. Any other pair (`_report_derived_units`) names a
        requirement only where a change to it clears the pair.

        `FRAME_UNIT_UNBOUND` when exactly one side's source declares no unit:
        `compare`, `share_of` and `sum_of` each refuse that pair
        (`cross_frame_unit_unbound`), and neither `compare` nor `sum_of` has
        another operation that sets a unit-less count against a value in a
        unit. Two unit-less sides pair.

        `FRAME_UNIT_FORMS_DIFFER` when both denote one currency and price
        basis (`_denoted_unit`) and only the form differs, a ref against a
        request: every requirement behind a side in a ref is named, with what
        to change so it is retrieved by request too (`_report_unit_forms`).

        A requirement may ask for current prices or for constant prices of
        one base year, and a pinned side is always served in its source's own
        unit. `FRAME_UNITS_IRRECONCILABLE` when a side's requirement pins a
        source in constant prices and no requirement change states the other
        side in that unit, because the pinned unit states no base year by
        request or unit id or the other side is pinned too
        (`_report_irreconcilable_units`); the issue names the pinned side's
        requirement. `FRAME_PRICE_BASES_DIFFER` when either side states
        constant prices otherwise, whose repair is one unit on both sides,
        in current prices or in constant prices of one base year. Both read
        a pair of source-held sides only.
        `FRAME_UNITS_DIFFER` for any other pair.

        A `share_of` reports `SHARE_UNITS_DIFFER` in place of
        `FRAME_UNIT_UNBOUND` and `FRAME_UNITS_DIFFER`: `quotient_of` divides
        the same two sides and states the result in a composed unit. A pair
        with a composed side is `FRAME_UNITS_DIFFER` for every verb, a share
        included, since a quotient is not divided again by `quotient_of`.

        A side holding a ratio (`_ratio_held`) is read too. A share is in
        `PERCENT_UNIT`, a relative growth in `RELATIVE_CHANGE_UNIT`, an absolute
        change of either in its input's unit, and a rank position has no
        unit. A pair holding a ratio whose two units differ, a growth rate
        against a share among them, is `FRAME_UNIT_UNBOUND` for every verb
        (`_report_ratio_side_units`). analysis-mcp refuses it
        (`cross_frame_unit_unbound`, `cross_frame_unit_mismatch`), and
        `quotient_of` divides no ratio, so no operation computes it.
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
        if units[0] == units[1]:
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
        """Whether `unit`, the frame unit at `op_id` (`_side_unit`), is the one its single
        upstream source declares (`frame_unit`), so a change to that source's
        requirement changes it."""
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
        """Report two sides in different `units`, for `_check_frame_units`, when a side's
        unit is not its one source's (`_source_held`, which `held` gives for each):
        it is in a composed unit, or rests on more than one source, as a `sum_of`
        of two requirements does.

        A composed side is `FRAME_UNITS_DIFFER` for every verb. Two units that
        denote one currency and price basis (`_side_denoted`) are
        `FRAME_UNIT_FORMS_DIFFER` (`_report_unit_forms`). Otherwise a share reports
        `SHARE_UNITS_DIFFER`, a unit-less side against one in a unit
        `FRAME_UNIT_UNBOUND`, and any other pair `FRAME_UNITS_DIFFER`. Only a
        source-held unit-less side names its requirement as one a source in the
        other side's unit would clear; no one source states another side's unit.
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
                bound_denoted = self._side_denoted(bound.input, bound_unit)
                self._report_unit_unbound(
                    op_id,
                    unbound=self._requirement_upstream(unbound.input) if unbound_held else None,
                    bound=self._requirement_upstream(bound.input),
                    # A unit requested by role is named as one; any other exactly.
                    bound_unit=(
                        _unit_cell(bound_unit, bound_denoted)
                        if isinstance(bound_unit, dict)
                        else _bound_unit_words(bound_unit, bound_denoted)
                    ),
                )
                return
            denoted = [
                self._side_denoted(side.input, unit)
                for side, unit in zip(sides, units, strict=True)
            ]
            if (
                denoted[0] is not None
                and denoted[0] == denoted[1]
                and self._report_unit_forms(op_id, denoted[0], sides, units)
            ):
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

    def _side_denoted(self, op_id: str, unit: JsonValue | ComposedUnit) -> Unit | None:
        """What `unit`, the frame unit at `op_id` (`_side_unit`), denotes (`_denoted_unit`),
        read through every source the frame rests on; `None` for a composed unit, or
        when the sources read it differently or none is known."""
        if isinstance(unit, ComposedUnit):
            return None
        readings = [
            _denoted_unit(source, unit)
            for root in self._root_requirement_ids(op_id)
            if (source := self._source_of(root)) is not None
        ]
        if not readings or any(reading != readings[0] for reading in readings):
            return None
        return readings[0]

    def _report_unit_forms(
        self,
        op_id: str,
        denoted: Unit,
        sides: tuple[Side, Side],
        units: Sequence[JsonValue | ComposedUnit],
    ) -> bool:
        """Report `FRAME_UNIT_FORMS_DIFFER` for two sides whose units both denote
        `denoted` in different forms, a ref against a request.

        Names every dataset requirement behind a side in a ref, whose source
        binds no unit by request, with what to change so it is retrieved by
        request too: stating `denoted` on each turns its frame, and a sum of
        them, into the request object. apis writes a natively satisfied request
        as the request object and an unbound definition as its ref. Returns
        whether it reported, which it does not when no side holds a ref.
        """
        unbound = [
            requirement
            for side, unit in zip(sides, units, strict=True)
            if not isinstance(unit, dict)
            for root in self._root_requirement_ids(side.input)
            if isinstance(requirement := self.requirements.get(root), DatasetRequirement)
        ]
        if not unbound:
            return False
        subject = (
            f"requirement {unbound[0].id!r}"
            if len(unbound) == 1
            else "requirements " + " and ".join(repr(req.id) for req in unbound)
        )
        self._issue(
            CompileIssueCode.FRAME_UNIT_FORMS_DIFFER,
            f"operation {op_id!r} pairs two sides in {_denoted_words(denoted)}, but "
            f"the unit of {subject} is not bound by request, so the frames state it "
            "differently and the two are not paired; state unit "
            f"{denoted.model_dump_json(exclude_none=True)} on {subject} and leave "
            "source_spec_id unset, so the search runs again and retrieves the data bound "
            "to that unit",
            operation_id=op_id,
            requirement_id=unbound[0].id,
        )
        return True

    def _report_ratio_side_units(
        self, op_id: str, sides: list[tuple[Side, Ratio | None, JsonValue | ComposedUnit]]
    ) -> None:
        """Report `FRAME_UNIT_UNBOUND` for two sides in different units, one holding a ratio.

        `sides` holds each side with the ratio it holds (`_ratio_held`) and
        its unit. The issue is about the side holding no ratio, when there is
        one. Against a share or a rank position, a source for that side's
        requirement in the ratio side's unit would pair, such as a published
        share in `PERCENT_UNIT` against a computed share, so the issue names
        the requirement. A relative growth's `RELATIVE_CHANGE_UNIT` is one only
        `growth` writes, so no source clears a pair with one and the issue
        names no requirement.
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
        """The ratio the frame at `op_id` holds, or `None` when it holds none.

        `Ratio.UNITLESS` for a rank position. `Ratio.CHANGE` for a frame in
        `RELATIVE_CHANGE_UNIT`, a relative growth or an absolute change of one, and
        `Ratio.SHARE` for one in `PERCENT_UNIT` that reads a `share_of`
        (`_reads_share`).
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
        """Whether the frame at `op_id` reads a `share_of` result, through single-input
        operations and either side of a `sum_of`.

        analysis-mcp marks a share's result as a ratio already and carries the
        mark through every later verb, a sum taking it from either side
        (`dfo_analysis_engine.run.calls`), and `quotient_of` refuses a side so marked
        (`quotient_of_side_unit_unsupported`).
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
        """Report two sides whose sources declare different units, for `_check_frame_units`.

        Each side reads one retrieval through single-input operations, and
        the two units differ.
        """
        read: list[_SideUnit] = []
        for side in (left, right):
            source = self._source_upstream(side.input)
            assert source is not None
            unit = frame_unit(source)
            assert unit is not _PerRowUnit.PER_ROW
            denoted = _denoted_unit(source, unit)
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
        if (
            left_denoted is not None
            and left_denoted == right_denoted
            and self._report_unit_forms(op_id, left_denoted, (left, right), (left_unit, right_unit))
        ):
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
        """Report `FRAME_UNITS_IRRECONCILABLE` for a pinned side in constant prices no other side can match.

        A pinned requirement is always served in its source's own unit: the
        request object when its definition binds one by request, else its
        unit ref. A side in constant prices (`_SideUnit.reading`) cannot be
        restated in current prices, so the other side has to be retrieved in
        that same unit. A requirement may ask for constant prices only of a
        base year the source's unit id or request states (`check_evidence`),
        which `_SideUnit.denoted` reads. So the pair is irreconcilable when
        the pinned side denotes no such unit, or when the other side is
        pinned too and keeps a unit of its own. Returns whether it reported.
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

        Where the unit comes from is `harness.pipeline.compilation.unit_pairs.frame_unit_source`'s,
        which plan pricing reads too (`harness.pipeline.compilation.unit_pairs.unit_groups`). A
        retrieval declares its source's unit (`frame_unit`), and an aggregate,
        a filter or a rank keeps its input's. A `share_of` result declares
        `PERCENT_UNIT`. A relative `growth` declares `RELATIVE_CHANGE_UNIT`, a
        fraction of the start value, and an absolute one its input's unit, as the
        runner writes them. A `quotient_of` result declares the composed pair of its
        two sides' units (`_composed_part`), and a `sum_of` result its two sides'
        one unit (`_summed_unit`).
        `_PerRowUnit.PER_ROW` when no reading applies, as for a cycle (`seen`), or a
        part of the pair cannot be named. So is a `compare` or `join` result: each
        is terminal, as plan validation refuses a calculation over either
        (`UnsupportedOperation.CALCULATION_OVER_COMBINED`) and `_check_graph` an
        operation reading one (`INPUT_IS_TERMINAL`), so no reader pairs or divides
        its unit.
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
        """The unit of `operation`'s result, read from its two sides' units.

        `sum_of` writes its left side's unit and refuses two sides whose units
        differ (`cross_frame_unit_mismatch`), so two sides in one unit give the
        result that unit. Two sides in different units, or a side whose unit
        cannot be known ahead, give `_PerRowUnit.PER_ROW`.
        """
        left, right = (
            self._side_unit(side.input, seen=seen) for side in (operation.left, operation.right)
        )
        return left if left == right else _PerRowUnit.PER_ROW

    def _quotient_unit(self, operation: QuotientOfOperation) -> ComposedUnit | _PerRowUnit:
        """The composed unit of `operation`'s result, `_PerRowUnit.PER_ROW` when a part of
        it cannot be named (`_composed_part`)."""
        numerator = self._composed_part(operation.numerator.input)
        denominator = self._composed_part(operation.denominator.input)
        if numerator is None or denominator is None:
            return _PerRowUnit.PER_ROW
        return ComposedUnit(numerator=numerator, denominator=denominator)

    def _composed_part(self, op_id: str) -> JsonValue | StatVarPart:
        """What a quotient names the side read from `op_id` by: its unit, or its StatVar when it declares none.

        `None` when the side has no shape, its unit cannot be known ahead, it
        is itself in a composed unit, or it declares no unit and its source
        pins no one StatVar. analysis-mcp decides each of those.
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
        """`unit`, the unit of the frame at `op_id`, in words for an issue's reason."""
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
        return _unit_cell(unit, self._side_denoted(op_id, unit))

    def _derived_whole_of(self, part: Mapping[str, object], whole: Mapping[str, object]) -> bool:
        """Whether a requirement of `whole`, the requirement ids a denominator rests
        on, is the declared whole (`harness.plan.model.requirements.WholeOf`) of one of `part`'s,
        the requirement ids its numerator rests on. A plan reads a whole only as the
        denominator of a share or quotient whose denominator rests on that whole
        alone and whose numerator rests on its part alone
        (`harness.plan.model.requirements._whole_read_fault`),
        so one such requirement settles both operands."""
        return any(
            isinstance(stated := self.plan_requirements.get(requirement_id), DatasetRequirement)
            and stated.whole_of is not None
            and stated.whole_of.part in part
            for requirement_id in whole
        )


def _part_words(part: JsonValue | StatVarPart) -> str:
    """One part of a composed unit, in words for an issue's reason."""
    if isinstance(part, StatVarPart):
        return f"StatVar {part.stat_var!r}"
    return f"unit {part!r}"


def _denoted_unit(source: SelectedSource, unit: JsonValue) -> Unit | None:
    """The currency and price basis a frame unit `frame_unit` returns denotes; `None` when unknown.

    A request object states both. A unit ref states its currency by its
    structure (`harness.pipeline.evidence.units.read_unit_dcid`), and its price basis
    either the same way or, for a bare currency such as `CurrencyUSD`,
    through the StatVar shape's `measurement_qualifier`: `Nominal` is
    current prices, which is how apis decides a request for current
    prices is natively satisfied.
    """
    if isinstance(unit, dict):
        try:
            return Unit.model_validate(unit)
        except ValidationError:
            return None
    if not isinstance(unit, str):
        return None
    reading = read_unit_dcid(unit)
    prices, base_year = reading.prices, reading.base_year
    if prices is None:
        shape = engine_view(source.identity or {}).get("shape")
        qualifier = shape.get("measurement_qualifier") if isinstance(shape, dict) else None
        prices = "current" if qualifier == "Nominal" else None
    if reading.currency is None or prices is None:
        return None
    try:
        return Unit(currency=reading.currency, prices=prices, base_year=base_year)
    except ValidationError:
        return None


class _SideUnit(NamedTuple):
    """One side of a pair, as `_report_source_units` reads its unit."""

    source: SelectedSource
    unit: JsonValue
    denoted: Unit | None
    reading: UnitReading
    requirement: DatasetRequirement | None

    def words(self) -> str:
        """The side's unit in words for an issue's reason: what it denotes, else
        what its source's unit states, else `_unit_cell`'s words for it."""
        if self.denoted is None and self.reading.prices is not None:
            return _reading_words(self.reading)
        return _unit_cell(self.unit, self.denoted)


def _unit_reading(source: SelectedSource, denoted: Unit | None) -> UnitReading:
    """What a side's frame unit states: what it denotes (`_denoted_unit`), else what
    `source`'s own unit states, as `check_evidence` reads it."""
    if denoted is not None:
        return UnitReading(denoted.currency, denoted.prices, denoted.base_year)
    return read_source_unit(source)


def _reading_words(reading: UnitReading) -> str:
    """A unit reading that states a price basis, in words for an issue's reason."""
    currency = reading.currency or "an unstated currency"
    if reading.prices == "current":
        return f"{currency} at current prices"
    if reading.base_year is not None:
        return f"{currency} at constant {reading.base_year} prices"
    return f"{currency} at constant prices of an unstated base year"


def _denoted_words(unit: Unit) -> str:
    """`unit` in words for an issue's reason."""
    if unit.base_year is not None:
        return f"{unit.currency} at constant {unit.base_year} prices"
    return f"{unit.currency} at {unit.prices} prices"


def _bound_unit_words(unit: JsonValue, denoted: Unit | None) -> str:
    """A bound frame unit `frame_unit` returns, named exactly, for an issue's reason."""
    return _denoted_words(denoted) if denoted is not None else f"unit {unit!r}"


def _unit_cell(unit: JsonValue, denoted: Unit | None) -> str:
    """A frame unit `frame_unit` returns, in words for an issue's reason."""
    if denoted is not None:
        return _denoted_words(denoted)
    if isinstance(unit, dict):
        return "a unit requested by role"
    return "its source's own unit, whose price basis the source does not state"
