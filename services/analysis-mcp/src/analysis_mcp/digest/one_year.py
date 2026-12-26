"""Which changes between two years rest on members with a figure in one of them alone
(`one_year_warning`), and what each change is with them and without, from the answer's
`one_year_members`. `common.reading.one_year` words them.

A total adds whichever members have a figure, so a provider with none for the end year
lowers it by its whole amount, and the change reads as a cut. For one role of one
change, the net amount is what the members with an end figure alone add less what those
with a start figure alone add. It is stated when it is at least `SHARE_OF_CHANGE` of the
change and at least `SHARE_OF_START` of the start total (`_passes`), so a small gap
beside a change near zero is not.

A member that has a figure in both years and reports fewer of its series in one of them
is not a one-year member, and no statement covers it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import NamedTuple

from common.apis.dcid import bare_dcid, is_dcid
from common.mcp.echoed_text import truncate_value
from common.mcp.warning_audience import ONE_YEAR_MEMBERS
from common.reading.breakdown_labels import Cell, entity_role_columns
from common.reading.figures import (
    Printed,
    change_reading,
    difference,
    printed_operands,
    relative_change,
    total,
)
from common.reading.one_year import (
    OneYearChange,
    OneYearEntities,
    OneYearMember,
    OneYearMissing,
    OneYearRole,
    one_year_lines,
)
from dfo_analysis_engine.vocabulary.place_type import enrichment_role

from analysis_mcp.digest.shared import cell_label, column_nouns, separated, unit_of
from analysis_mcp.summary.one_year import OneYearGroup, OneYearMembers
from analysis_mcp.summary.result import AnalysisWarning

SHARE_OF_CHANGE = 0.10
"""The least share of a change the net amount has when it is stated."""

SHARE_OF_START = 0.01
"""The least share of the start total the net amount has when it is stated."""

_NAMED_ENTITIES = 5
"""The most entities a statement over several names; it counts more than these."""

_NAMED_MEMBERS = 3
"""The most members a statement over several entities names."""


class _Passing(NamedTuple):
    """One role of one change, and its groups that pass."""

    entry: OneYearMembers
    groups: list[OneYearGroup]


def _over_share_of_change(group: OneYearGroup) -> bool:
    net = abs(group.end_only.amount - group.start_only.amount)
    return 0 < net >= SHARE_OF_CHANGE * abs(group.value_end - group.value_start)


def _passes(group: OneYearGroup) -> bool:
    net = abs(group.end_only.amount - group.start_only.amount)
    return _over_share_of_change(group) and net >= SHARE_OF_START * abs(group.value_start)


def _all_counted(entry: OneYearMembers) -> bool:
    """Whether every group of `entry` that passes is listed: none was omitted, or the last
    one listed is under `SHARE_OF_CHANGE`, as is then every group omitted."""
    return not entry.groups_omitted or not _over_share_of_change(entry.groups[-1])


def _passing(entries: Iterable[OneYearMembers]) -> list[list[_Passing]]:
    """The roles of each change of `entries` with a group that passes."""
    changes: dict[tuple[str, str, str, str], list[_Passing]] = {}
    for entry in entries:
        if groups := [group for group in entry.groups if _passes(group)]:
            frame = entry.frame
            change = (frame.spec_id, frame.content_version, entry.window_start, entry.window_end)
            changes.setdefault(change, []).append(_Passing(entry, groups))
    return list(changes.values())


def one_year_cells(entries: Iterable[OneYearMembers]) -> list[Cell]:
    """The `(column, value)` cells whose labels the statement of `entries` names."""
    cells: list[Cell] = []
    for entry, groups in (role for roles in _passing(entries) for role in roles):
        if len(groups) <= _NAMED_ENTITIES:
            cells.extend((column, g.key[column]) for g in groups for column in _entity(g))
        members = [member for member, _ in _chief(entry, groups)]
        if len(groups) == 1:
            figures = (groups[0].start_only, groups[0].end_only)
            members.extend(one.member for year in figures for one in year.largest)
        cells.extend((entry.role, member) for member in members)
    return cells


def one_year_warning(
    entries: Iterable[OneYearMembers], *, role_keys: Sequence[str] | None
) -> AnalysisWarning | None:
    """The one warning stating every change of `entries` that passes, `None` when none
    does. `role_keys` are those of the answer's own frame, which say whether a change's
    entities are among its rows. A member or entity reads by its label (`cell_label`), and
    one with none is counted. Changes over several frames are told apart by them."""
    changes = [_change(roles, role_keys=role_keys) for roles in _passing(entries)]
    if not changes:
        return None
    frames = {change.frame.spec_id for change in changes}
    names = {spec_id: f"frame {spec_id}" for spec_id in frames} if len(frames) > 1 else {}
    return AnalysisWarning(
        code=ONE_YEAR_MEMBERS,
        severity="warn",
        message=" ".join(one_year_lines(changes, names=names)),
        changes=tuple(changes),
    )


def _change(roles: Sequence[_Passing], *, role_keys: Sequence[str] | None) -> OneYearChange:
    """One change's facts: with and without its one-year members when one total or one
    named entity alone passes, else how many entities' changes do, role by role."""
    first, groups = roles[0]
    group = groups[0]
    entity = _entity_name(group)
    single = (
        len({tuple(one.key.items()) for _, groups in roles for one in groups}) == 1
        and all(_all_counted(entry) for entry, _ in roles)
        and (entity is not None or not group.key)
    )
    stated = [
        _one_total(entry, groups[0]) if single else _several(entry, groups, role_keys=role_keys)
        for entry, groups in roles
    ]
    return OneYearChange(
        frame=first.frame,
        window_start=first.window_start,
        window_end=first.window_end,
        entity=entity if single else None,
        change=_change_text(*_totals(first, group)) if single else None,
        roles=tuple(stated),
        unpublished=first.end_is_latest
        and any(
            missing.year == first.window_end and missing.members
            for role in stated
            for missing in role.missing
        ),
    )


def _one_total(entry: OneYearMembers, group: OneYearGroup) -> OneYearRole:
    """The one-year members of one role behind one change, and the change without them.

    Every amount prints beside the totals it is part of, and the change without them
    comes from the figures printed, so a reader who subtracts gets the same."""
    missing: list[OneYearMissing] = []
    left: list[Printed] = []
    for lacked, figures, whole in (
        (entry.window_end, group.start_only, 0),
        (entry.window_start, group.end_only, 1),
    ):
        named = [(name, one) for one in figures.largest if (name := _name(entry.role, one.member))]
        operands, (less, *amounts) = printed_operands(
            [group.value_start, group.value_end],
            unit=unit_of(entry.unit),
            toward="difference",
            beside=[-figures.amount, *(one.amount for _, one in named)],
        )
        left.append(total([operands[whole], less]))
        if figures.count:
            missing.append(
                OneYearMissing(
                    year=lacked,
                    members=tuple(
                        OneYearMember(name=name, amount=amount.text)
                        for (name, _), amount in zip(named, amounts, strict=True)
                    ),
                    others=figures.count - len(named),
                )
            )
    return OneYearRole(
        role=entry.role,
        nouns=column_nouns(entry.role),
        missing=tuple(missing),
        set_aside=_change_text(*left),
    )


def _several(
    entry: OneYearMembers, groups: Sequence[OneYearGroup], *, role_keys: Sequence[str] | None
) -> OneYearRole:
    """How many entities' changes pass for one role, naming them when they are few, all
    listed and all labelled, with the largest one-year members by the year they lack."""
    columns = _entity(groups[0])
    complete = _all_counted(entry)
    names = (
        [_entity_name(group) for group in groups]
        if complete and len(groups) <= _NAMED_ENTITIES
        else []
    )
    chief = [(_name(entry.role, member), year) for member, year in _chief(entry, groups)]
    return OneYearRole(
        role=entry.role,
        nouns=column_nouns(entry.role),
        missing=tuple(
            OneYearMissing(
                year=lacked,
                members=tuple(
                    OneYearMember(name=name) for name, year in chief if name and year == lacked
                ),
            )
            for lacked, counts in (
                (entry.window_end, [group.start_only.count for group in groups]),
                (entry.window_start, [group.end_only.count for group in groups]),
            )
            if any(counts)
        ),
        entities=OneYearEntities(
            count=len(groups),
            at_least=not complete,
            of=entry.groups_compared,
            nouns=column_nouns(columns[0]) if len(columns) == 1 else ("entity", "entities"),
            names=tuple(name for name in names if name) if all(names) else (),
            in_result=role_keys is not None and set(entity_role_columns(columns)) <= set(role_keys),
            share_of_change=f"{SHARE_OF_CHANGE:.0%}",
            share_of_start=f"{SHARE_OF_START:.0%}",
        ),
    )


def _chief(entry: OneYearMembers, groups: Sequence[OneYearGroup]) -> list[tuple[str, str]]:
    """The largest one-year member of each of `groups` with the year it lacks, each once
    and the first `_NAMED_MEMBERS` of them."""
    largest = [
        max(
            [
                *((one, entry.window_end) for one in group.start_only.largest),
                *((one, entry.window_start) for one in group.end_only.largest),
            ],
            key=lambda held: abs(held[0].amount),
        )
        for group in groups
    ]
    return list(dict.fromkeys((one.member, year) for one, year in largest))[:_NAMED_MEMBERS]


def _entity(group: OneYearGroup) -> list[str]:
    """The key columns that say whose change `group` is, those describing another left out."""
    return [column for column in group.key if enrichment_role(column, roles=group.key) is None]


def _entity_name(group: OneYearGroup) -> str | None:
    """The entity whose change `group` is, `None` where a cell of it has no name."""
    names = [_name(column, group.key[column]) for column in _entity(group)]
    named = [name for name in names if name]
    return separated(named) if named and len(named) == len(names) else None


def _name(column: str, value: str) -> str | None:
    """The cell's label, else the cell itself where it is text, `None` for a bare id."""
    label = cell_label.get()(column, value)
    if label is None and is_dcid(bare_dcid(value)):
        return None
    return truncate_value(value if label is None else label)


def _totals(entry: OneYearMembers, group: OneYearGroup) -> tuple[Printed, ...]:
    return printed_operands(
        [group.value_start, group.value_end], unit=unit_of(entry.unit), toward="difference"
    ).operands


def _change_text(first: Printed, latest: Printed) -> str:
    """The change from `first` to `latest`, with its rate where a `growth` gives one:
    `-US$5.07 billion (-33.0%), from US$15.36 billion to US$10.29 billion`. Endpoints of
    differing sign or at zero have none, and a per-cent unit moves in points alone."""
    rated = first.sign and first.sign == latest.sign and change_reading(first.unit)[0] == first.unit
    rate = f" ({relative_change(first, latest).signed})" if rated else ""
    return f"{difference(first, latest).signed}{rate}, from {first.text} to {latest.text}"
