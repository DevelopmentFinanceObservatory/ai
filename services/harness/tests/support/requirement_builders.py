"""Builders for derived evidence requirements citing the `measure` decision.

Each takes the fields that vary from test to test as arguments; `overrides`
replaces any field, `decision_ids=()` among them for a requirement citing no
decision. A side given as a requirement id reads that requirement whole.
"""

from __future__ import annotations

from typing import Any

from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    FilterRequirement,
    GrowthRequirement,
    QuotientRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
)
from harness.plan.terms.records import GroupBy, Reduction


def _side(side: str | RequirementSide) -> RequirementSide:
    return side if isinstance(side, RequirementSide) else RequirementSide(input_id=side)


def aggregate_of(
    step_id: str, input_id: str, *group_by: GroupBy, **overrides: Any
) -> AggregateRequirement:
    """A sum over `input_id` grouped by `group_by`, unless `overrides` states the reduction."""
    fields: dict[str, Any] = {
        "id": step_id,
        "decision_ids": ["measure"],
        "input_id": input_id,
        "reduction": Reduction.SUM,
        "group_by": group_by,
    }
    return AggregateRequirement(**(fields | overrides))


def filter_of(step_id: str, input_id: str, *predicates: Any, **overrides: Any) -> FilterRequirement:
    fields: dict[str, Any] = {
        "id": step_id,
        "decision_ids": ["measure"],
        "input_id": input_id,
        "predicates": predicates,
    }
    return FilterRequirement(**(fields | overrides))


def growth_of(
    step_id: str, input_id: str, window_start: int, window_end: int, **overrides: Any
) -> GrowthRequirement:
    fields: dict[str, Any] = {
        "id": step_id,
        "decision_ids": ["measure"],
        "input_id": input_id,
        "window_start": window_start,
        "window_end": window_end,
    }
    return GrowthRequirement(**(fields | overrides))


def share_of(
    step_id: str,
    numerator: str | RequirementSide,
    denominator: str | RequirementSide,
    **overrides: Any,
) -> ShareOfRequirement:
    fields: dict[str, Any] = {
        "id": step_id,
        "decision_ids": ["measure"],
        "numerator": _side(numerator),
        "denominator": _side(denominator),
    }
    return ShareOfRequirement(**(fields | overrides))


def quotient_of(
    step_id: str,
    numerator: str | RequirementSide,
    denominator: str | RequirementSide,
    **overrides: Any,
) -> QuotientRequirement:
    fields: dict[str, Any] = {
        "id": step_id,
        "decision_ids": ["measure"],
        "numerator": _side(numerator),
        "denominator": _side(denominator),
    }
    return QuotientRequirement(**(fields | overrides))


def sum_of(
    step_id: str, left: str | RequirementSide, right: str | RequirementSide, **overrides: Any
) -> SumOfRequirement:
    fields: dict[str, Any] = {
        "id": step_id,
        "decision_ids": ["measure"],
        "left": _side(left),
        "right": _side(right),
    }
    return SumOfRequirement(**(fields | overrides))


def comparison_of(
    step_id: str,
    minuend: str | RequirementSide,
    subtrahend: str | RequirementSide,
    **overrides: Any,
) -> ComparisonRequirement:
    fields: dict[str, Any] = {
        "id": step_id,
        "decision_ids": ["measure"],
        "minuend": _side(minuend),
        "subtrahend": _side(subtrahend),
    }
    return ComparisonRequirement(**(fields | overrides))
