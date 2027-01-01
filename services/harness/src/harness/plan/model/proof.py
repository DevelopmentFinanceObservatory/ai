"""Check that an operation carries out the requirement it names, field by field."""

from __future__ import annotations

from collections.abc import Mapping

from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
)
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    FilterOperation,
    GrowthOperation,
    JoinOperation,
    Operation,
    OperationKind,
    QuotientOfOperation,
    RankOperation,
    ShareOfOperation,
    Side,
    SumOfOperation,
)

# Compilation maps a translation's operations by this same table, so the two cannot drift apart.
KIND_OF_REQUIREMENT: Mapping[type, OperationKind] = {
    DatasetRequirement: OperationKind.RETRIEVE,
    AggregateRequirement: OperationKind.AGGREGATE,
    GrowthRequirement: OperationKind.GROWTH,
    ComparisonRequirement: OperationKind.COMPARE,
    SumOfRequirement: OperationKind.SUM_OF,
    RankRequirement: OperationKind.RANK,
    ShareOfRequirement: OperationKind.SHARE_OF,
    QuotientRequirement: OperationKind.QUOTIENT_OF,
    JoinRequirement: OperationKind.JOIN,
    FilterRequirement: OperationKind.FILTER,
}


def mismatches(
    requirement: EvidenceRequirement, operation: Operation, satisfied_by: Mapping[str, str]
) -> list[str]:
    """Return the names of the fields on which `operation` disagrees with `requirement`.

    An input agrees when it is the operation `satisfied_by` gives for the requirement's input. A
    comparison's `minuend` is its operation's `right`, since analysis-mcp's `compare` takes the
    right side minus the left.
    """
    expected_kind = KIND_OF_REQUIREMENT[type(requirement)]
    if operation.kind is not expected_kind:
        return ["kind"]

    found: list[str] = []

    def _bad_input(field: str, requirement_input_id: str, operation_input: str) -> None:
        if satisfied_by.get(requirement_input_id) != operation_input:
            found.append(field)

    def _bad_side(field: str, requirement_side: RequirementSide, operation_side: Side) -> None:
        resolved = satisfied_by.get(requirement_side.input_id)
        if resolved != operation_side.input or requirement_side.entity != operation_side.entity:
            found.append(field)

    if isinstance(requirement, DatasetRequirement):
        # It has no calculation field. What a source can offer for it is checked in
        # `evidence.check`.
        pass
    elif isinstance(requirement, AggregateRequirement):
        assert isinstance(operation, AggregateOperation)
        if requirement.reduction != operation.reduction:
            found.append("reduction")
        if requirement.group_by != operation.group_by:
            found.append("group_by")
        if requirement.by != operation.by:
            found.append("by")
        if requirement.without != operation.without:
            found.append("without")
        _bad_input("input", requirement.input_id, operation.input)
    elif isinstance(requirement, GrowthRequirement):
        assert isinstance(operation, GrowthOperation)
        if requirement.window_start != operation.window_start:
            found.append("window_start")
        if requirement.window_end != operation.window_end:
            found.append("window_end")
        if requirement.change != operation.change:
            found.append("change")
        if requirement.rolling != operation.rolling:
            found.append("rolling")
        _bad_input("input", requirement.input_id, operation.input)
    elif isinstance(requirement, RankRequirement):
        assert isinstance(operation, RankOperation)
        if requirement.direction != operation.direction:
            found.append("direction")
        if requirement.among != operation.among:
            found.append("among")
        if requirement.axis != operation.axis:
            found.append("axis")
        if requirement.reduction != operation.reduction:
            found.append("reduction")
        if requirement.window_start != operation.window_start:
            found.append("window_start")
        if requirement.window_end != operation.window_end:
            found.append("window_end")
        if requirement.per_period != operation.per_period:
            found.append("per_period")
        if requirement.limit != operation.limit:
            found.append("limit")
        if requirement.rolling != operation.rolling:
            found.append("rolling")
        _bad_input("input", requirement.input_id, operation.input)
    elif isinstance(requirement, FilterRequirement):
        assert isinstance(operation, FilterOperation)
        if requirement.predicates != operation.predicates:
            found.append("predicates")
        _bad_input("input", requirement.input_id, operation.input)
    elif isinstance(requirement, ComparisonRequirement):
        assert isinstance(operation, CompareOperation)
        _bad_side("minuend", requirement.minuend, operation.right)
        _bad_side("subtrahend", requirement.subtrahend, operation.left)
    elif isinstance(requirement, SumOfRequirement):
        assert isinstance(operation, SumOfOperation)
        _bad_side("left", requirement.left, operation.left)
        _bad_side("right", requirement.right, operation.right)
    elif isinstance(requirement, ShareOfRequirement):
        assert isinstance(operation, ShareOfOperation)
        _bad_side("numerator", requirement.numerator, operation.numerator)
        _bad_side("denominator", requirement.denominator, operation.denominator)
        if requirement.axis != operation.axis:
            found.append("axis")
        if requirement.denominator_scope != operation.denominator_scope:
            found.append("denominator_scope")
        if requirement.denominator_axis != operation.denominator_axis:
            found.append("denominator_axis")
    elif isinstance(requirement, QuotientRequirement):
        assert isinstance(operation, QuotientOfOperation)
        _bad_side("numerator", requirement.numerator, operation.numerator)
        _bad_side("denominator", requirement.denominator, operation.denominator)
        if requirement.axis != operation.axis:
            found.append("axis")
        if requirement.denominator_axis != operation.denominator_axis:
            found.append("denominator_axis")
    else:
        assert isinstance(requirement, JoinRequirement)
        assert isinstance(operation, JoinOperation)
        _bad_input("left", requirement.left_id, operation.left)
        _bad_input("right", requirement.right_id, operation.right)

    return found
