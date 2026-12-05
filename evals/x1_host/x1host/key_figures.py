"""A task's key figures: the numbers a correct reply must state, read from the
tables its reference plans computed on dev (`evals/planner_entry/reference.py`).

For each step the reference payload's `answered` names, in order, and at most
`MAX_FIGURES` in all:

- a rank gives its first member and that member's value at the last period, the
  largest value or, for `lowest_first`, the smallest;
- a table of one row gives its value;
- one member over several periods gives the first and the last period's values;
- several members give the largest value at the last period.

A table whose unit is `Percent` is a percentage as stored; a relative growth is a
percentage after multiplying by 100. Each other labelled reference (an alternative
payload, or a payload computed under another reading of an open convention) gives
the figure in the same place, whose value and member become alternatives.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MAX_FIGURES = 3
REFERENCE_LABEL = "reference"
_META = frozenset({"stat_var", "unit", "measurementMethod", "provenance", "time_period"})
_PARTY_SUFFIXES = ("_party_class", "_party_kind", "_party_whole")


class NoReferenceError(ValueError):
    """The task's reference plan holds no result to read figures from."""


@dataclass(frozen=True)
class KeyFigure:
    """One figure a reply must state: the step it comes from, the values that count
    (the reference's first), whether it is a percentage, and the members a reply may
    name for a rank (empty where none must be named)."""

    step: str
    values: tuple[float, ...]
    percent: bool
    members: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Found:
    step: str
    value: float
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


def _table_figures(table: Mapping[str, Any], requirement: Mapping[str, Any]) -> list[_Found]:
    rows, _ = _rows(table)
    if not rows:
        return []
    step = str(table["step"])
    percent, factor = _percent(requirement, {unit for *_, unit in rows})
    periods = sorted({period for _, period, _, _ in rows})
    last = [row for row in rows if row[1] == periods[-1]]
    members = {dims for dims, *_ in rows}
    if requirement.get("kind") == "rank":
        pick = min if requirement.get("direction") == "lowest_first" else max
        dims, _, value, _ = pick(last, key=lambda row: row[2])
        # The member is the first identifying column whose value differs among the
        # ranked rows; the leading stat_var only identifies a measure.
        varying = [i for i in range(1, len(dims)) if len({row[0][i] for row in last}) > 1]
        member = dims[varying[0]] if varying else None
        return [_Found(step, value * factor, percent, member)]
    if len(rows) == 1:
        return [_Found(step, rows[0][2] * factor, percent, None)]
    if len(members) == 1:
        by_period = {period: value for _, period, value, _ in rows}
        return [
            _Found(step, by_period[periods[0]] * factor, percent, None),
            _Found(step, by_period[periods[-1]] * factor, percent, None),
        ]
    return [_Found(step, max(row[2] for row in last) * factor, percent, None)]


def _found(payload: Mapping[str, Any], result: Mapping[str, Any]) -> list[_Found]:
    requirements = {r["id"]: r for r in payload.get("evidence_requirements", [])}
    tables = {t["step"]: t for t in result.get("tables", [])}
    outputs: list[str] = []
    for answer in payload.get("answered", []):
        outputs += [o for o in answer.get("outputs", []) if o not in outputs]
    found: list[_Found] = []
    for output in outputs:
        if output in tables:
            found += _table_figures(tables[output], requirements.get(output, {}))
    return found[:MAX_FIGURES]


def _results(reference_file: Mapping[str, Any]) -> dict[str, Mapping[str, Any] | None]:
    return {r["label"]: r.get("result") for r in reference_file.get("references", [])}


def extract(
    payloads: Mapping[str, Mapping[str, Any]], reference_file: Mapping[str, Any]
) -> list[KeyFigure]:
    """The key figures of a task from its labelled payloads and their reference
    results. `payloads` holds `reference` and any other labels to take
    alternatives from; a label with no result on file adds none.

    Raises:
        NoReferenceError: The reference payload has no result, or gives no figure.
    """
    results = _results(reference_file)
    base_result = results.get(REFERENCE_LABEL)
    if base_result is None:
        raise NoReferenceError(f"{reference_file.get('task_id')}: the reference plan has no result")
    base = _found(payloads[REFERENCE_LABEL], base_result)
    if not base:
        raise NoReferenceError(f"{reference_file.get('task_id')}: no answered step has a table")
    values: list[list[float]] = [[f.value] for f in base]
    members: list[list[str]] = [[f.member] if f.member else [] for f in base]
    for label, payload in payloads.items():
        result = results.get(label)
        if label == REFERENCE_LABEL or result is None:
            continue
        for i, other in enumerate(_found(payload, result)[: len(base)]):
            if other.value not in values[i]:
                values[i].append(other.value)
            if members[i] and other.member and other.member not in members[i]:
                members[i].append(other.member)
    return [
        KeyFigure(step=f.step, values=tuple(v), percent=f.percent, members=tuple(m))
        for f, v, m in zip(base, values, members, strict=True)
    ]


def to_json(figures: Sequence[KeyFigure]) -> list[dict[str, Any]]:
    return [
        {"step": f.step, "values": list(f.values), "percent": f.percent, "members": list(f.members)}
        for f in figures
    ]


def from_json(items: Sequence[Mapping[str, Any]]) -> list[KeyFigure]:
    return [
        KeyFigure(
            step=i["step"],
            values=tuple(i["values"]),
            percent=bool(i["percent"]),
            members=tuple(i.get("members") or ()),
        )
        for i in items
    ]
