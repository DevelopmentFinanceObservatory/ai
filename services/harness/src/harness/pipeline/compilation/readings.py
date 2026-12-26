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
    QuotientOfOperation,
    RankOperation,
    ShareOfOperation,
)
from harness.plan.terms.records import DenominatorScope
from harness.plan.terms.workflow import Binding, SelectedSource

# What `Build` writes for one step: its literal arguments and its bindings.
Arguments = tuple[dict[str, JsonValue], dict[str, Binding]]

# What a single-input chain rests on: the source discovery selected for its
# retrieval, and the dataset requirement that retrieval carries out.
Upstream = tuple[SelectedSource, DatasetRequirement]

# Operations that read exactly one other operation, and so can be walked
# through to find the dataset requirement (or source) a chain rests on.
SINGLE_INPUT = (AggregateOperation, GrowthOperation, RankOperation, FilterOperation)


class Parties(NamedTuple):
    """The parties a frame still holds on the donor and recipient columns
    (`Build._parties_behind`).

    `sources` is the source of each dataset requirement the frame rests on, by its
    id. `kept` holds, for each such requirement and donor or recipient column its
    source resolves entities on, the refs of those entities still on the frame.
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
    """The part of a composed unit a side declaring no unit gives: its StatVar."""

    stat_var: str


@dataclass(frozen=True, slots=True)
class ComposedUnit:
    """The unit of a `quotient_of` result: each side's unit, or its StatVar when it declares none.

    A part is never `None`.
    """

    numerator: JsonValue | StatVarPart
    denominator: JsonValue | StatVarPart


# The unit cells of a frame, as `frame_unit` reads them ahead of the fetch:
# one value, `None` when its source declares no unit, or a unit per row.
type FrameUnit = JsonValue | Literal[_PerRowUnit.PER_ROW]


def axis_phrases(columns: Sequence[ResolvedRole]) -> list[str]:
    """The phrase the plan writes to name each of `columns`, sorted, for an issue's reason.

    A column's phrase is its role. A place column whose entities state no
    role carries its literal column as `role`, which `Plan` refuses as an
    axis, so it reads as `PLACE_PHRASE`.
    """
    return sorted(
        {
            PLACE_PHRASE if column.place and column.role == column.column else column.role
            for column in columns
            if column.role is not None
        }
    )


def keyed_axes(
    operation: ShareOfOperation | QuotientOfOperation,
) -> tuple[str | None, str | None]:
    """The role phrase each side of a dividing verb is keyed by: the numerator's, then the denominator's.

    A keyed side holds one series per member of the column its phrase names
    and divides member by member, so it reads every member of that column and
    pools none of them: several named entities there, an open axis, or
    members the requirement does not name are each one row of the result. On
    every other column the side is a whole side like any other. `None` is a
    side read whole on every column, which has to be one series.

    Both verbs key the numerator by `axis`. A quotient keys its denominator
    by `denominator_axis`, the denominator's own phrase for the same
    entities; without one, every key divides by the denominator's one total.
    A share keys its denominator by `axis` when it divides `per_axis`; a
    `pooled` share divides every key by one total.
    """
    if isinstance(operation, QuotientOfOperation):
        return operation.axis, operation.denominator_axis
    per_axis = operation.denominator_scope is DenominatorScope.PER_AXIS
    return operation.axis, operation.axis if per_axis else None


def frame_unit(source: SelectedSource) -> FrameUnit:
    """The unit a frame fetched from `source` declares, as far as it is known ahead.

    A definition that binds its unit by request (`definition_unit_request`: a `/v2`
    definition's `unit`, a resolve identity's `facets.unit.request`) is converted on
    fetch, so its frame denotes that request object; its cells extend it at constant
    prices with whose prices deflated the amount (`deflation_basis`), so it pins no
    side (`_unit_pins`). A
    definition whose request names its currency by entity role resolves a
    currency per row, which no single pin covers, so it is
    `_PerRowUnit.PER_ROW`, as is a source whose unit varies per series
    (`unit_per_series`): analysis-mcp reads each side's unit from its own rows
    once sliced. Any other definition serves its source's own unit ref, `None`
    when the source declares no unit.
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
    """The currency, price basis and base year the one unit of a frame fetched from `source`
    (`frame_unit`) denotes, whether the frame states it as a request object or as a unit ref;
    `None` when it holds several, states none, or one of these is not known.

    A ref such as `USDollar` names its currency alone. Its prices are those the source's part
    or its measure states (`harness.pipeline.prices.source_unit`).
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
    """The order operations compile in: by requirement, then by id, which is unique once indexed."""
    return operation.requirement_id, operation.id


def axis_column(columns: Sequence[ResolvedRole], axis: str | None) -> ResolvedRole | None:
    """The literal column `axis` names among `columns`, or the lone one when `axis` is `None`.

    A column-for-column mirror of `harness.plan.shapes.rules.select_role` over the
    compiler's own `ResolvedRole`s, by the same `harness.plan.shapes.rules.role_named`:
    `None` when `axis` does not resolve,
    which every caller reads as "already reported" -- `_check_rank`'s
    `RANK_AXIS_REQUIRED` when several columns and none named, or
    `harness.plan.shapes.rules.rejects`'s own `INPUT_SHAPE_UNSUPPORTED` when `axis`
    names nothing the input carries.
    """
    if axis is None:
        return columns[0] if len(columns) == 1 else None
    return role_named(columns, axis)
