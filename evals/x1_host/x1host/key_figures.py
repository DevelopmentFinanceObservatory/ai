"""A task's key figures: the numbers a correct reply must state, read from the
tables its reference plans computed on dev (`evals/planner_entry/reference.py`).

A task's key is one or more groups of figures, one group per set of asks the
question states (`evals/x1_host/cases/question_asks.json`); a reply passes on any
one group. For each step the reference payload's `answered` names for the group's
asks, in order, and at most `MAX_FIGURES` in all:

- a rank gives its first member and that member's value at the last period, the
  largest value or, for `lowest_first`, the smallest;
- a table of one row gives its value;
- one member over several periods gives the first and the last period's values,
  or, where the question names no period (`either_end`), one figure that either
  end's value meets, the last period's first;
- several members give the largest value at the last period.

Each value carries the period it sits at (`time_period`, a year or a span such as
`2015/2022`) and the unit of the row it comes from (`UNITS`). Every
figure of a task whose question names no period is marked `open_period`, and the
first-period value of an `either_end` series is marked `series_start`; the rule
scorer ignores both marks, and the judge (`x1host.judge`) counts every other value
the reply gives with no period. A table whose unit is `Percent` is a percentage as stored; a relative
growth is a percentage after multiplying by 100. Each other labelled reference (an
alternative payload, or a payload computed under another reading of an open
convention) gives the figure in the same place, whose value, period and member
become alternatives.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

MAX_FIGURES = 3
# The units a key figure's table may name: US dollars, US dollars per person, a ratio
# of two US-dollar amounts, a percentage, a relative change, and a count of people.
UNITS = ("usd", "usd_per_person", "usd_ratio", "percent", "relative_change", "people")
REFERENCE_LABEL = "reference"
_META = frozenset({"stat_var", "unit", "measurementMethod", "provenance", "time_period"})
_PARTY_SUFFIXES = ("_party_class", "_party_kind", "_party_whole")


class NoReferenceError(ValueError):
    """The task's reference plan holds no result to read figures from."""


@dataclass(frozen=True)
class KeyFigure:
    """One figure a reply must state: the step it comes from, the values that count
    (the reference's first), whether it is a percentage, the members a reply may
    name for a rank (empty where none must be named), the period each value sits
    at, in the order of `values` (`None`, or no entry, where it has none), whether
    the task's question names no period, the indexes of `values` that are a series'
    first period's value (`series_start`), and the unit of the row each value comes
    from, in the order of `values` (one of `UNITS`, `None` where the row names none
    of them, or no entry)."""

    step: str
    values: tuple[float, ...]
    percent: bool
    members: tuple[str, ...] = ()
    periods: tuple[str | None, ...] = ()
    open_period: bool = False
    units: tuple[str | None, ...] = ()
    series_start: tuple[int, ...] = ()

    def period(self, index: int) -> str | None:
        """The period of `values[index]`, `None` where the figure holds none."""
        return self.periods[index] if index < len(self.periods) else None

    def unit(self, index: int) -> str | None:
        """The unit of `values[index]`, `None` where the figure holds none."""
        return self.units[index] if index < len(self.units) else None

    @property
    def unitless(self) -> bool:
        """Whether a value of the figure holds no unit."""
        return any(self.unit(i) is None for i in range(len(self.values)))


# A task's key: the groups of figures, any one of which a reply must state.
type Key = tuple[tuple[KeyFigure, ...], ...]


@dataclass(frozen=True)
class _Found:
    """A figure as one result gives it: its step, its values, each with its period,
    whether it is a series' first period's value, and the unit of its row (the first
    is the one a reply is held to; any other also counts), whether it is a
    percentage, and its member."""

    step: str
    readings: tuple[tuple[float, str | None, bool, str | None], ...]
    percent: bool
    member: str | None


def _rows(
    table: Mapping[str, Any],
) -> tuple[list[tuple[tuple[str, ...], str, float, str | None]], list[str]]:
    """Each row as (its key on the non-meta columns, its period, value, unit), and the
    names of the columns that identify a member."""
    columns = list(table["columns"])
    keep = [
        i
        for i, name in enumerate(columns)
        if name not in _META and not name.endswith(_PARTY_SUFFIXES)
    ]
    at = columns.index("time_period") if "time_period" in columns else None
    unit_at = columns.index("unit") if "unit" in columns else None
    stat_at = columns.index("stat_var") if "stat_var" in columns else None
    rows = []
    for row in table["rows"]:
        key = row["key"]
        dims = tuple(str(key[i]) for i in keep)
        if stat_at is not None:
            dims = (str(key[stat_at]), *dims)
        rows.append(
            (
                dims,
                str(key[at]) if at is not None else "",
                float(row["value"]),
                key[unit_at] if unit_at is not None else None,
            )
        )
    return rows, [columns[i] for i in keep]


def _percent(requirement: Mapping[str, Any], units: set[Any]) -> tuple[bool, float]:
    """Whether the step's values are percentages, and the factor that makes them so."""
    if "Percent" in units:
        return True, 1.0
    if requirement.get("kind") == "growth" and requirement.get("change", "relative") != "absolute":
        return True, 100.0
    return False, 1.0


def _unit(raw: Any, stat_var: str) -> str | None:
    text = str(raw)
    dollars = "USD" in text or "USDollar" in text
    rules = (
        ("usd_per_person", "Count_Person" in text and dollars),
        ("usd_ratio", "ComposedUnit(numerator='CurrencyUSD', denominator='USDollar')" in text),
        ("percent", text == "Percent"),
        ("relative_change", text == "RelativeChange"),
        ("usd", dollars),
        ("people", "Count_Person" in stat_var),
    )
    return next((unit for unit, holds in rules if holds), None)


def _table_figures(
    table: Mapping[str, Any], requirement: Mapping[str, Any], *, either_end: bool = False
) -> list[_Found]:
    rows, _ = _rows(table)
    if not rows:
        return []
    step = str(table["step"])
    percent, factor = _percent(requirement, {unit for *_, unit in rows})
    found = partial(_Found, step, percent=percent)
    stated = "stat_var" in table["columns"]

    def unit(row: tuple[tuple[str, ...], str, float, Any]) -> str | None:
        return _unit(row[3], row[0][0] if stated else "")

    periods = sorted({period for _, period, _, _ in rows})
    final = periods[-1] or None
    last = [row for row in rows if row[1] == periods[-1]]
    members = {dims for dims, *_ in rows}
    if requirement.get("kind") == "rank":
        pick = min if requirement.get("direction") == "lowest_first" else max
        top = pick(last, key=lambda row: row[2])
        dims, _, value, _ = top
        # The member is the first identifying column whose value differs among the
        # ranked rows; the leading stat_var only identifies a measure.
        varying = [i for i in range(1, len(dims)) if len({row[0][i] for row in last}) > 1]
        member = dims[varying[0]] if varying else None
        return [found(((value * factor, final, False, unit(top)),), member=member)]
    if len(rows) == 1:
        return [found(((rows[0][2] * factor, final, False, unit(rows[0])),), member=None)]
    if len(members) == 1:
        by_period = {row[1]: row for row in rows}
        start, end = by_period[periods[0]], by_period[periods[-1]]
        first = (start[2] * factor, periods[0] or None, either_end, unit(start))
        latest = (end[2] * factor, final, False, unit(end))
        if either_end:
            return [found((latest, first), member=None)]
        return [found((first,), member=None), found((latest,), member=None)]
    top = max(last, key=lambda row: row[2])
    return [found(((top[2] * factor, final, False, unit(top)),), member=None)]


def _found(
    payload: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    asks: Collection[int] | None = None,
    either_end: bool = False,
) -> list[_Found]:
    requirements = {r["id"]: r for r in payload.get("evidence_requirements", [])}
    tables = {t["step"]: t for t in result.get("tables", [])}
    outputs: list[str] = []
    for answer in payload.get("answered", []):
        if asks is None or answer["ask"] in asks:
            outputs += [o for o in answer.get("outputs", []) if o not in outputs]
    found: list[_Found] = []
    for output in outputs:
        if output in tables:
            found += _table_figures(
                tables[output], requirements.get(output, {}), either_end=either_end
            )
    return found[:MAX_FIGURES]


def _results(reference_file: Mapping[str, Any]) -> dict[str, Mapping[str, Any] | None]:
    return {r["label"]: r.get("result") for r in reference_file.get("references", [])}


def extract(
    payloads: Mapping[str, Mapping[str, Any]],
    reference_file: Mapping[str, Any],
    *,
    asks: Collection[int] | None = None,
    either_end: bool = False,
) -> list[KeyFigure]:
    """The key figures of a task from its labelled payloads and their reference
    results, for the steps that answer `asks` (every ask where `None`). `payloads`
    holds `reference` and any other labels to take alternatives from; a label with
    no result on file adds none. `either_end`, set where the question names no
    period, gives a one-member series one figure that its last or its first
    period's value meets, and marks every figure `open_period`.

    Raises:
        NoReferenceError: The reference payload has no result, or gives no figure.
    """
    results = _results(reference_file)
    base_result = results.get(REFERENCE_LABEL)
    if base_result is None:
        raise NoReferenceError(f"{reference_file.get('task_id')}: the reference plan has no result")
    base = _found(payloads[REFERENCE_LABEL], base_result, asks=asks, either_end=either_end)
    if not base:
        raise NoReferenceError(f"{reference_file.get('task_id')}: no answered step has a table")
    values: list[list[tuple[float, str | None, bool, str | None]]] = [
        list(f.readings) for f in base
    ]
    members: list[list[str]] = [[f.member] if f.member else [] for f in base]
    for label, payload in payloads.items():
        result = results.get(label)
        if label == REFERENCE_LABEL or result is None:
            continue
        others = _found(payload, result, asks=asks, either_end=either_end)
        for i, other in enumerate(others[: len(base)]):
            values[i] += [r for r in other.readings if r not in values[i]]
            if members[i] and other.member and other.member not in members[i]:
                members[i].append(other.member)
    return [
        KeyFigure(
            step=f.step,
            values=tuple(value for value, *_ in v),
            percent=f.percent,
            members=tuple(m),
            periods=tuple(period for _, period, _, _ in v),
            open_period=either_end,
            units=tuple(unit for *_, unit in v),
            series_start=tuple(i for i, (_, _, start, _) in enumerate(v) if start),
        )
        for f, v, m in zip(base, values, members, strict=True)
    ]


def to_json(figures: Sequence[KeyFigure]) -> list[dict[str, Any]]:
    """One group of figures as `key_figures.json` holds it."""
    return [
        {
            "step": f.step,
            "values": list(f.values),
            "percent": f.percent,
            "members": list(f.members),
            **({"periods": list(f.periods)} if f.periods else {}),
            **({"open_period": True} if f.open_period else {}),
            **({"units": list(f.units)} if f.units else {}),
            **({"series_start": list(f.series_start)} if f.series_start else {}),
        }
        for f in figures
    ]


def from_json(items: Sequence[Mapping[str, Any]]) -> list[KeyFigure]:
    """One group of figures from `to_json`'s form.

    Raises:
        ValueError: `items` is a whole key of groups (`key_to_json`'s form), which
            `key_from_json` reads.
    """
    if isinstance(items, Mapping):
        raise ValueError("a key of groups: read it with key_from_json")
    return [
        KeyFigure(
            step=i["step"],
            values=tuple(i["values"]),
            percent=bool(i["percent"]),
            members=tuple(i.get("members") or ()),
            periods=tuple(i.get("periods") or ()),
            open_period=bool(i.get("open_period")),
            units=tuple(i.get("units") or ()),
            series_start=tuple(i.get("series_start") or ()),
        )
        for i in items
    ]


def key_to_json(key: Key) -> dict[str, Any]:
    """A task's key as `key_figures.json` holds it: `{"groups": [group, ...]}`."""
    return {"groups": [to_json(group) for group in key]}


def key_from_json(item: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> Key:
    """A task's key from `key_to_json`'s form, or from a single list of figures (the
    form before groups), which is one group."""
    if isinstance(item, Mapping):
        return tuple(tuple(from_json(group)) for group in item["groups"])
    return (tuple(from_json(item)),)


def file_sha256(path: Path) -> str:
    """The sha256 of a key figures file, which every scorer identity names
    (`x1host.judge.identity`)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
