"""How a unit reads in model-facing text and in stored JSON, for the digest, each trace and each
unit refusal.
"""

from __future__ import annotations

from common.reading.price_basis import price_basis_reading
from dfo_frame_grammar.grammar import (
    ComposedUnit,
    UnitCell,
    UnitPart,
    UnitRequest,
    unit_cell_to_json,
)
from dfo_spec_kit.identity import canonicalize


def _price_basis(unit: UnitRequest) -> str:
    return price_basis_reading(
        currency=unit.currency,
        prices=unit.prices,
        base_year=unit.base_year,
        deflation_basis=unit.deflation_basis,
    )


def converted_unit_label(unit: UnitRequest) -> str:
    """The price-basis words `get_data`'s digest uses, such as "converted to constant 2020 prices,
    euros".
    """
    return f"converted to {_price_basis(unit)}"


def _part_name(part: UnitPart) -> str:
    """A side that declares no unit goes by the id of the StatVar it counts, without the `dcid:`
    prefix.
    """
    if isinstance(part, str):
        return part
    if isinstance(part, UnitRequest):
        return _price_basis(part)
    return part.stat_var.removeprefix("dcid:")


def unit_name(unit: UnitCell) -> str:
    if isinstance(unit, str):
        return unit
    if isinstance(unit, ComposedUnit):
        return f"{_part_name(unit.numerator)} per {_part_name(unit.denominator)}"
    return converted_unit_label(unit)


def unit_json(unit: UnitCell | None) -> str | dict[str, object] | None:
    """The frame grammar's form: a refusal's candidate has a converted unit as this object."""
    return unit_cell_to_json(unit)


def coordinate_text(cell: str | UnitCell | None) -> str | None:
    """Must match the form `apis`' assembler groups a series under:
    `currency/prices[/base_year][/deflation_basis]` for a converted unit, and RFC 8785 text for a
    composed one.
    """
    if isinstance(cell, UnitRequest):
        parts = (cell.currency, cell.prices, cell.base_year, cell.deflation_basis)
        return "/".join(str(part) for part in parts if part is not None)
    if isinstance(cell, ComposedUnit):
        return canonicalize(cell.as_json()).decode()
    return cell
