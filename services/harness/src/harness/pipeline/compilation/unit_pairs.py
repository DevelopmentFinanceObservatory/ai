"""Which dataset requirements a translation's operations read in one unit.

dfo-apis pairs the two sides of a `compare`, a `sum_of` or a `share_of` only when
their frames are in one unit, in whatever form each states it
(`cross_frame_unit_mismatch`). A
frame's unit comes from the operation that writes it
(`frame_unit_source`): a retrieval declares its source's unit, an aggregate,
a filter, a rank or an absolute growth keeps its input's, and a `sum_of`
keeps its two sides' one unit. A `quotient_of` writes the composed pair of
its numerator's and denominator's units, so two quotients pair numerator
with numerator and denominator with denominator. A `share_of` writes per
cent and a relative growth a fraction of the start value, so each ends what
the frame carries from the retrievals behind it. `harness.pipeline.compilation.compile` reads a
side's unit through `frame_unit_source`, and `unit_groups` names the
retrievals each pairing operation needs in one unit, and `quotient_sides` those on
each side of a division, for `harness.turn.price_gate.price_plan_reads`.
"""

from __future__ import annotations

from collections.abc import Container, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import cast

from harness.pipeline.compilation.shapes import operation_inputs
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    FilterOperation,
    GrowthOperation,
    JoinOperation,
    Operation,
    QuotientOfOperation,
    RankOperation,
    RetrieveOperation,
    ShareOfOperation,
    SumOfOperation,
)
from harness.plan.terms.records import GrowthChange


class DerivedUnit(Enum):
    """A frame unit an operation writes itself rather than carries from a retrieval."""

    PERCENT = "percent"
    RELATIVE_CHANGE = "relative_change"
    # A `compare` or `join` result, or an operation no reader pairs or divides.
    NONE = "none"


@dataclass(frozen=True)
class Retrieved:
    """A frame in the unit the source retrieved for `requirement_id` declares."""

    requirement_id: str


@dataclass(frozen=True)
class Carried:
    """A frame in the one unit of the frames at `inputs`."""

    inputs: tuple[str, ...]


@dataclass(frozen=True)
class Composed:
    """A frame in the unit of the frame at `numerator` per the unit of the frame at `denominator`."""

    numerator: str
    denominator: str


@dataclass(frozen=True)
class ComposedShape:
    """The requirements whose units a frame in a composed unit carries: those
    its numerator's unit carries and those its denominator's does."""

    numerator: frozenset[str]
    denominator: frozenset[str]


# The requirements whose retrieved unit a frame carries: a set, empty for a
# unit an operation writes; a pair of sets for a composed unit; `None` for a
# frame whose unit no reader pairs (two sides in different shapes, a composed
# unit inside a quotient, a cycle).
type UnitShape = frozenset[str] | ComposedShape | None


# The operations whose two sides dfo-apis pairs only in one unit.
# `quotient_of` divides sides in any two units, and `join` sets none against
# another.
UNIT_PAIRING = (CompareOperation, SumOfOperation, ShareOfOperation)


def frame_unit_source(  # noqa: PLR0911 -- one branch per operation kind
    operation: Operation,
) -> Retrieved | Carried | Composed | DerivedUnit:
    """Where the unit of `operation`'s frame comes from."""
    if isinstance(operation, RetrieveOperation):
        return Retrieved(operation.requirement_id)
    if isinstance(operation, GrowthOperation):
        if operation.change is GrowthChange.RELATIVE:
            return DerivedUnit.RELATIVE_CHANGE
        return Carried((operation.input,))
    if isinstance(operation, AggregateOperation | FilterOperation | RankOperation):
        return Carried((operation.input,))
    if isinstance(operation, ShareOfOperation):
        return DerivedUnit.PERCENT
    if isinstance(operation, QuotientOfOperation):
        return Composed(operation.numerator.input, operation.denominator.input)
    if isinstance(operation, SumOfOperation):
        return Carried((operation.left.input, operation.right.input))
    return DerivedUnit.NONE


def paired_sides(operation: Operation) -> tuple[str, str] | None:
    """The inputs of the two sides `operation` pairs in one unit (`UNIT_PAIRING`); `None`
    for an operation that pairs none."""
    if isinstance(operation, CompareOperation | SumOfOperation):
        return operation.left.input, operation.right.input
    if isinstance(operation, ShareOfOperation):
        return operation.numerator.input, operation.denominator.input
    return None


def unit_shape(
    operations: Mapping[str, Operation], op_id: str, *, seen: frozenset[str] = frozenset()
) -> UnitShape:
    """The requirements whose retrieved unit the frame at `op_id` carries
    (`frame_unit_source`, `UnitShape`), as `harness.pipeline.compilation.compile`'s `_side_unit`
    composes the unit itself: a sum carries its two sides' one shape, and a
    quotient pairs its numerator's set with its denominator's."""
    operation = None if op_id in seen else operations.get(op_id)
    if operation is None:
        return None
    walked = seen | {op_id}
    source = frame_unit_source(operation)
    if isinstance(source, Retrieved):
        return frozenset({source.requirement_id})
    if isinstance(source, Carried):
        shapes = [unit_shape(operations, input_id, seen=walked) for input_id in source.inputs]
        return _joined(shapes)
    if isinstance(source, Composed):
        numerator = unit_shape(operations, source.numerator, seen=walked)
        denominator = unit_shape(operations, source.denominator, seen=walked)
        if isinstance(numerator, ComposedShape | None) or isinstance(
            denominator, ComposedShape | None
        ):
            return None
        return ComposedShape(numerator, denominator)
    return frozenset()


def _joined(shapes: list[UnitShape]) -> UnitShape:
    """The one shape of frames in `shapes` read as one unit: the union of
    sets, or of composed shapes part by part; `None` for any other mix."""
    if all(isinstance(shape, frozenset) for shape in shapes):
        return frozenset().union(*cast("list[frozenset[str]]", shapes))
    if all(isinstance(shape, ComposedShape) for shape in shapes):
        composed = cast("list[ComposedShape]", shapes)
        return ComposedShape(
            frozenset().union(*(shape.numerator for shape in composed)),
            frozenset().union(*(shape.denominator for shape in composed)),
        )
    return None


def unit_groups(operations: Mapping[str, Operation]) -> tuple[frozenset[str], ...]:
    """The dataset requirements each pairing operation (`UNIT_PAIRING`) reads in one
    unit, where there are two or more: those both its sides carry
    (`unit_shape`) when each side carries a set, and those both numerators,
    and both denominators, carry when each side is in a composed unit. Sides
    of two shapes pair nothing, as the compiler refuses them."""
    groups: list[frozenset[str]] = []
    for operation in operations.values():
        sides = paired_sides(operation)
        if sides is None:
            continue
        joined = _joined([unit_shape(operations, side) for side in sides])
        parts = (
            (joined.numerator, joined.denominator)
            if isinstance(joined, ComposedShape)
            else (joined,)
            if joined is not None
            else ()
        )
        groups.extend(group for group in parts if len(group) > 1)
    return tuple(groups)


def money_read(
    operations: Mapping[str, Operation], op_id: str, *, money: Container[str]
) -> frozenset[str]:
    """The requirements of `money`, those whose retrieved unit is one of money, in whose unit
    the figures at `op_id` are: those the frame carries (`unit_shape`), or both sides' of a
    comparison or a join. A quotient's figures are in its numerator's unit where nothing below
    is money, as aid per person, and in none where both are. A share has none."""
    operation = operations.get(op_id)
    if isinstance(operation, CompareOperation):
        sides = (operation.left.input, operation.right.input)
    elif isinstance(operation, JoinOperation):
        sides = (operation.left, operation.right)
    else:
        shape = unit_shape(operations, op_id)
        if shape is None:
            return frozenset()
        if isinstance(shape, ComposedShape):
            if any(each in money for each in shape.denominator):
                return frozenset()
            shape = shape.numerator
        return frozenset(each for each in shape if each in money)
    return frozenset().union(*(money_read(operations, side, money=money) for side in sides))


def money_taken(
    operations: Mapping[str, Operation], op_id: str, *, money: Container[str]
) -> frozenset[str]:
    """The requirements of `money` that the figures at `op_id` are worked out from, whatever
    unit the figures are in: both amounts of a ratio, whose own unit is none (`money_read`)."""
    operation = operations.get(op_id)
    if operation is None:
        return frozenset()
    if isinstance(operation, RetrieveOperation):
        read = operation.requirement_id
        return frozenset({read}) if read in money else frozenset()
    return frozenset().union(
        *(money_taken(operations, each, money=money) for each in operation_inputs(operation))
    )


def quotient_sides(
    operations: Mapping[str, Operation],
) -> dict[str, tuple[frozenset[str], frozenset[str]]]:
    """The dataset requirements whose units the numerator and the denominator of each
    `quotient_of` carry (`unit_shape`), by its requirement, where each side carries some. A side in a unit an
    operation writes, or in a composed one, carries none to hold to the other's."""
    sides = {}
    for operation in operations.values():
        if not isinstance(operation, QuotientOfOperation):
            continue
        numerator, denominator = (
            unit_shape(operations, side.input)
            for side in (operation.numerator, operation.denominator)
        )
        if (
            isinstance(numerator, frozenset)
            and isinstance(denominator, frozenset)
            and numerator
            and denominator
        ):
            sides[operation.requirement_id] = (numerator, denominator)
    return sides
