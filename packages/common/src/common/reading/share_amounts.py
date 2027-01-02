"""The two amounts each row of a share was divided from, as a `/v2` version states them.

The preview and the Parquet and CSV files have them in `AMOUNT_COLUMNS`. The canonical frame leaves
them out. They are amounts, and no dimension of a row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from common.reading.figures import UnitReading, printed_operands, unit_reading

AMOUNT_COLUMNS = ("part_value", "whole_value")

_AMOUNTS_UNIT = "amounts_unit"

type Amounts = tuple[float, float]


@dataclass(frozen=True)
class ShareRow:
    """The amounts are `None` where no division gave the row."""

    period: str
    value: float | None
    amounts: Amounts | None


@dataclass(frozen=True)
class ShareAmounts:
    """`rows` are in the frame's order, and are only the first ones where `whole` is false."""

    unit: UnitReading | None
    rows: tuple[ShareRow, ...]
    whole: bool

    @property
    def unit_note(self) -> str | None:
        if self.unit is None:
            return "The data names no unit for the two amounts of each share."
        if self.unit.kind == "money" and self.unit.label == self.unit.currency_noun:
            return None
        return (
            f"The two amounts of each share are in {self.unit.label}." if self.unit.label else None
        )

    def text(self, amounts: Amounts) -> str:
        unit = self.unit or unit_reading(None)
        part, whole = printed_operands(list(amounts), unit=unit, toward="difference").operands
        return f"{part.text} of {whole.text}"

    def at(self, period: str, value: float) -> Amounts | None:
        """`None` also where two rows with that share have other amounts."""
        found = self._by_point.get((period, value), frozenset()) if self.whole else frozenset()
        return next(iter(found)) if len(found) == 1 else None

    @cached_property
    def _by_point(self) -> Mapping[tuple[str, float | None], set[Amounts | None]]:
        points: dict[tuple[str, float | None], set[Amounts | None]] = {}
        for row in self.rows:
            points.setdefault((row.period, row.value), set()).add(row.amounts)
        return points


def stated_amounts(facts: Mapping[str, Any]) -> ShareAmounts | None:
    """`None` for a version whose rows are not those of a share."""
    if _AMOUNTS_UNIT not in facts:
        return None
    preview = facts.get("preview") or ()
    rows = tuple(
        ShareRow(
            row["period"], row["value"], amounts_of([row.get(name) for name in AMOUNT_COLUMNS])
        )
        for row in preview
    )
    count = (facts.get("coverage") or {}).get("rows")
    return ShareAmounts(unit=stated_unit(facts[_AMOUNTS_UNIT]), rows=rows, whole=count == len(rows))


def amounts_of(cells: Sequence[float | None]) -> Amounts | None:
    part, whole = cells
    return None if part is None or whole is None else (float(part), float(whole))


def stated_unit(stated: Mapping[str, Any] | None) -> UnitReading | None:
    """How the unit a version's facts state prints, `None` where they state none."""
    if not stated:
        return None
    if isinstance(ref := stated.get("ref"), str):
        return unit_reading(ref, label=stated.get("label"))
    return unit_reading(stated)
