"""Which dataset requirements a translation's operations read in one unit. dfo-apis pairs the two
sides of a `compare`, a `sum_of` or a `share_of` only when their frames are in one unit.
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
    inputs: tuple[str, ...]


@dataclass(frozen=True)
class Composed:
    numerator: str
    denominator: str


@dataclass(frozen=True)
class ComposedShape:
    numerator: frozenset[str]
    denominator: frozenset[str]


# The requirements whose retrieved unit a frame is in: a set, empty for a unit an operation writes,
# a pair of sets for a composed unit, or `None` for a frame whose unit no reader pairs.
type UnitShape = frozenset[str] | ComposedShape | None


# `quotient_of` divides sides in any two units, and `join` sets none against another.
UNIT_PAIRING = (CompareOperation, SumOfOperation, ShareOfOperation)


def frame_unit_source(  # noqa: PLR0911 -- one branch per operation kind
    operation: Operation,
) -> Retrieved | Carried | Composed | DerivedUnit:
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
    if isinstance(operation, CompareOperation | SumOfOperation):
        return operation.left.input, operation.right.input
    if isinstance(operation, ShareOfOperation):
        return operation.numerator.input, operation.denominator.input
    return None


def unit_shape(
    operations: Mapping[str, Operation], op_id: str, *, seen: frozenset[str] = frozenset()
) -> UnitShape:
    """The requirements whose retrieved unit the frame at `op_id` is in. It must follow `_side_unit`
    in the checks, which composes the unit itself.
    """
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
    """The union of sets, or of composed shapes part by part, or `None` for any other mix."""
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
    """The dataset requirements each pairing operation reads in one unit, where there are two or
    more. Two composed sides pair numerator with numerator and denominator with denominator.
    """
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
    """The requirements of `money` in whose unit the figures at `op_id` are. A quotient's are in its
    numerator's unit where nothing below is money, as aid per person, and in none where both are.
    A share has none.
    """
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
    """The requirements of `money` the figures at `op_id` are worked out from, whatever unit the
    figures are in.
    """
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
    """The dataset requirements whose units each side of a `quotient_of` has, by its requirement. A
    side in a unit an operation writes, or in a composed one, has none to hold to the other's.
    """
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
