"""The two amounts each row of a share was divided from, as a `/v2` version states them.

A version whose rows are those of a share has `amounts_unit` in its facts, and the rows of its
preview and of its Parquet and CSV files have the columns of `AMOUNT_COLUMNS`. Its canonical
frame leaves them out. They are amounts, and no dimension of a row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from common.reading.figures import UnitReading, printed_operands, unit_reading

# The amount a share divides, and the amount it divides by.
AMOUNT_COLUMNS = ("part_value", "whole_value")

_AMOUNTS_UNIT = "amounts_unit"

type Amounts = tuple[float, float]


@dataclass(frozen=True)
class ShareRow:
    """One row's period, share and amounts, `None` where no division gave the row."""

    period: str
    value: float | None
    amounts: Amounts | None


@dataclass(frozen=True)
class ShareAmounts:
    """The amounts of a version's rows, in the order of its frame. `rows` are the first rows
    alone where `whole` is false. `unit` is `None` where the data names none for them."""

    unit: UnitReading | None
    rows: tuple[ShareRow, ...]
    whole: bool

    @property
    def unit_note(self) -> str | None:
        """What the printed amounts leave out of their unit, such as its price basis."""
        if self.unit is None:
            return "The data names no unit for the two amounts of each share."
        if self.unit.kind == "money" and self.unit.label == self.unit.currency_noun:
            return None
        return (
            f"The two amounts of each share are in {self.unit.label}." if self.unit.label else None
        )

    def text(self, amounts: Amounts) -> str:
        """The two `amounts`, such as "US$590 million of US$2.64 billion"."""
        unit = self.unit or unit_reading(None)
        part, whole = printed_operands(list(amounts), unit=unit, toward="difference").operands
        return f"{part.text} of {whole.text}"

    def at(self, period: str, value: float) -> Amounts | None:
        """The amounts behind the share `value` in `period`. `None` where rows are missing, and
        where two rows with that share have other amounts."""
        found = self._by_point.get((period, value), frozenset()) if self.whole else frozenset()
        return next(iter(found)) if len(found) == 1 else None

    @cached_property
    def _by_point(self) -> Mapping[tuple[str, float | None], set[Amounts | None]]:
        points: dict[tuple[str, float | None], set[Amounts | None]] = {}
        for row in self.rows:
            points.setdefault((row.period, row.value), set()).add(row.amounts)
        return points


def stated_amounts(facts: Mapping[str, Any]) -> ShareAmounts | None:
    """The amounts that the preview in a version's `facts` states. `None` for a version whose
    rows are not those of a share."""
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
    """The amounts in a row's `AMOUNT_COLUMNS` cells, `None` where either is null."""
    part, whole = cells
    return None if part is None or whole is None else (float(part), float(whole))


def stated_unit(stated: Mapping[str, Any] | None) -> UnitReading | None:
    """How the unit a version's facts state prints, `None` where they state none."""
    if not stated:
        return None
    if isinstance(ref := stated.get("ref"), str):
        return unit_reading(ref, label=stated.get("label"))
    return unit_reading(stated)
