"""The readings compile checks and writes: arguments, upstream sources, parties, ratios and units."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal, NamedTuple

from pydantic import JsonValue, ValidationError

from harness.pipeline.compilation.shapes import ResolvedRole
from harness.pipeline.prices import source_unit
from harness.plan.model.requirements import DatasetRequirement, Unit
from harness.plan.shapes.rules import PLACE_PHRASE, role_named
from harness.plan.state.plan_slots import definition_unit_request
from harness.plan.terms.operations import (
    AggregateOperation,
    FilterOperation,
    GrowthOperation,
    Operation,
    RankOperation,
)
from harness.plan.terms.workflow import Binding, SelectedSource

# One step's literal arguments and its bindings.
Arguments = tuple[dict[str, JsonValue], dict[str, Binding]]

# What a single-input chain rests on.
Upstream = tuple[SelectedSource, DatasetRequirement]

# Operations that read exactly one other, and so can be walked through to what a chain rests on.
SINGLE_INPUT = (AggregateOperation, GrowthOperation, RankOperation, FilterOperation)


class Parties(NamedTuple):
    """The parties a frame still has on the donor and recipient columns. `sources` is by requirement
    id, and `kept` by requirement and column.
    """

    sources: Mapping[str, SelectedSource]
    kept: Mapping[tuple[str, str], frozenset[str]]


class Ratio(Enum):
    """The ratio a frame holds (`Build._ratio_held`): a share, in `PERCENT_UNIT`; a
    relative growth, a fraction in `RELATIVE_CHANGE_UNIT`, or a change of one; or a rank
    position, which has no unit."""

    SHARE = "share"
    CHANGE = "change"
    UNITLESS = "unitless"


class _PerRowUnit(Enum):
    """A frame whose unit `frame_unit` cannot know ahead: one per row or per series."""

    PER_ROW = "per_row"


@dataclass(frozen=True, slots=True)
class StatVarPart:
    """What a side declaring no unit gives a composed unit: its `StatVar`."""

    stat_var: str


@dataclass(frozen=True, slots=True)
class ComposedUnit:
    """The unit of a `quotient_of` result. A part is never `None`."""

    numerator: JsonValue | StatVarPart
    denominator: JsonValue | StatVarPart


# A frame's unit cells: one value, `None` when its source declares no unit, or a unit per row.
type FrameUnit = JsonValue | Literal[_PerRowUnit.PER_ROW]


def axis_phrases(columns: Sequence[ResolvedRole]) -> list[str]:
    """The phrase the plan writes to name each of `columns`, sorted. A place column whose entities
    state no role reads as `PLACE_PHRASE`, since `Plan` refuses its literal column as an axis.
    """
    return sorted(
        {
            PLACE_PHRASE if column.place and column.role == column.column else column.role
            for column in columns
            if column.role is not None
        }
    )


def frame_unit(source: SelectedSource) -> FrameUnit:
    """The unit a frame fetched from `source` declares, as far as it is known ahead.

    A unit bound by request is the request object, though at constant prices the cells add whose
    prices deflated the amount, so it pins no side. `_PerRowUnit.PER_ROW` when the request names its
    currency by entity role or the unit varies per series, since no single pin covers the rows.
    """
    request = definition_unit_request(source.identity)
    if request is None:
        return _PerRowUnit.PER_ROW if source.unit_per_series else source.unit_ref
    try:
        converted = Unit.model_validate(request)
    except ValidationError:
        return _PerRowUnit.PER_ROW
    return converted.model_dump(exclude_none=True)


def denoted_unit(source: SelectedSource) -> Unit | None:
    """The currency, price basis and base year `source`'s unit denotes, or `None` when it has
    several, states none, or one of these is not known. A ref such as `USDollar` names its
    currency alone, and its prices are those the part or measure states.
    """
    unit = frame_unit(source)
    try:
        if isinstance(unit, dict):
            return Unit.model_validate(unit)
        if not isinstance(unit, str):
            return None
        reading = source_unit(source)
        return Unit.model_validate(reading._asdict())
    except ValidationError:
        return None


def canonical_key(operation: Operation) -> tuple[str, str]:
    """By requirement, then by id, which is unique once indexed."""
    return operation.requirement_id, operation.id


def axis_column(columns: Sequence[ResolvedRole], axis: str | None) -> ResolvedRole | None:
    """The column `axis` names, or the lone one when `axis` is `None`. It must match
    `harness.plan.shapes.rules.select_role`.

    `None` when `axis` does not resolve, which every caller reads as already reported.
    """
    if axis is None:
        return columns[0] if len(columns) == 1 else None
    return role_named(columns, axis)
