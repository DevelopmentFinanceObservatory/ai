"""The statement that a change between two years rests on members with a figure in one
of them alone (`one_year_warning`), from the answer's `one_year_members`.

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

import math
from collections.abc import Iterable, Sequence

from common.mcp.warning_audience import ONE_YEAR_MEMBERS
from common.reading.breakdown_labels import entity_role_columns
from common.reading.figures import difference, printed, printed_operands, relative_change

from analysis_mcp.digest.shared import cell_name, column_nouns, counted, key_text, listed, unit_of
from analysis_mcp.summary.one_year import MemberFigure, OneYearGroup, OneYearMembers
from analysis_mcp.summary.result import AnalysisWarning, OneYearSeries

SHARE_OF_CHANGE = 0.10
"""The least share of a change the net amount has when it is stated."""

SHARE_OF_START = 0.01
"""The least share of the start total the net amount has when it is stated."""

_NAMED_ENTITIES = 5
"""The most entities a statement over several names; it counts more than these."""

_NAMED_MEMBERS = 3
"""The most members a statement over several entities names."""

type _Passing = tuple[OneYearMembers, list[OneYearGroup]]
type _Statement = tuple[str, list[OneYearSeries]]


def _passes(group: OneYearGroup) -> bool:
    net = abs(group.end_only.amount - group.start_only.amount)
    change = abs(group.value_end - group.value_start)
    return (
        net > 0
        and net >= SHARE_OF_CHANGE * change
        and net >= SHARE_OF_START * abs(group.value_start)
    )


def _all_counted(entry: OneYearMembers) -> bool:
    """Whether every group of `entry` that passes is listed: none was omitted, or the last
    one listed is under `SHARE_OF_CHANGE`, as is then every group omitted."""
    if not entry.groups_omitted:
        return True
    last = entry.groups[-1]
    net = abs(last.end_only.amount - last.start_only.amount)
    return net < SHARE_OF_CHANGE * abs(last.value_end - last.value_start)


def one_year_warning(
    entries: Iterable[OneYearMembers], *, role_keys: Sequence[str] | None
) -> AnalysisWarning | None:
    """The one warning stating every change of `entries` that passes, `None` when none
    does. `role_keys` are those of the answer's own frame, which say whether a change's
    entities are among its rows. Members and entities read as the digest's cells do
    (`cell_name`)."""
    changes: dict[tuple[str, str, str, str], list[_Passing]] = {}
    for entry in entries:
        if passing := [group for group in entry.groups if _passes(group)]:
            frame = entry.frame
            change = (frame.spec_id, frame.content_version, entry.window_start, entry.window_end)
            changes.setdefault(change, []).append((entry, passing))
    if not changes:
        return None
    statements: list[_Statement] = []
    for roles in changes.values():
        keys = {tuple(group.key.items()) for _, groups in roles for group in groups}
        if len(keys) == 1 and all(_all_counted(entry) for entry, _ in roles):
            statements.append(_one_change([(entry, group) for entry, [group] in roles]))
        else:
            statements.extend(
                _several_changes(entry, groups, role_keys=role_keys) for entry, groups in roles
            )
    return AnalysisWarning(
        code=ONE_YEAR_MEMBERS,
        severity="warn",
        message=" ".join(text for text, _ in statements),
        series=tuple(one for _, series in statements for one in series),
    )


def _one_change(roles: Sequence[tuple[OneYearMembers, OneYearGroup]]) -> _Statement:
    """One change with every figure counted, then, role by role, its one-year members and
    the change with them set aside in both years."""
    entry, group = roles[0]
    whole = _change_text(entry, group.value_start, group.value_end)
    of = f"For {key_text(tuple(group.key.items()))}, the" if group.key else "The"
    sentences = [
        f"{of} change from {entry.window_start} to {entry.window_end} is {whole}, "
        "with every figure counted."
    ]
    series: list[OneYearSeries] = []
    for one, held in roles:
        sentences.extend(_role_sentences(one, held))
        series.extend(
            _series(one, held, figure, missing=missing)
            for figures, missing in (
                (held.start_only, one.window_end),
                (held.end_only, one.window_start),
            )
            for figure in figures.largest
        )
    if entry.end_is_latest and any(held.start_only.count for _, held in roles):
        sentences.append(_unpublished(entry))
    if len(roles) > 1:
        nouns = " and the ".join(column_nouns(one.role)[1] for one, _ in roles)
        sentences.append(f"The {nouns} count the same rows, so their amounts do not add up.")
    return " ".join(sentences), series


def _role_sentences(entry: OneYearMembers, group: OneYearGroup) -> list[str]:
    nouns = column_nouns(entry.role)
    unit = unit_of(entry.unit)
    sentences: list[str] = []
    for figures, held, missing in (
        (group.start_only, entry.window_start, entry.window_end),
        (group.end_only, entry.window_end, entry.window_start),
    ):
        if not figures.count:
            continue
        names = [
            f"{cell_name(entry.role, one.member)} ({printed(one.amount, unit=unit).text} in {held})"
            for one in figures.largest
        ]
        if rest := figures.count - len(names):
            names.append(counted(rest, nouns, qualifier="other "))
        verb = "has" if figures.count == 1 else "have"
        sentences.append(f"{listed(names)} {verb} no figure for {missing}.")
    count = group.start_only.count + group.end_only.count
    who = (
        cell_name(entry.role, _largest(entry, group)[0].member)
        if count == 1
        else f"these {counted(count, nouns)}"
    )
    left = _change_text(
        entry,
        _less(group.value_start, group.start_only.amount),
        _less(group.value_end, group.end_only.amount),
    )
    sentences.append(f"With {who} set aside in both years, the change is {left}.")
    return sentences


def _several_changes(
    entry: OneYearMembers, groups: Sequence[OneYearGroup], *, role_keys: Sequence[str] | None
) -> _Statement:
    """How many entities' changes pass for one role, naming them when they are few and all
    listed, with the largest one-year member of each."""
    columns = tuple(groups[0].key)
    shown = role_keys is not None and set(entity_role_columns(columns)) <= set(role_keys)
    nouns = column_nouns(columns[0]) if len(columns) == 1 else ("entity", "entities")
    complete = _all_counted(entry)
    named = complete and len(groups) <= _NAMED_ENTITIES
    names = listed([key_text(tuple(group.key.items())) for group in groups]) if named else ""
    largest = [_largest(entry, group) for group in groups]
    chief = list(dict.fromkeys(figure.member for figure, _ in largest))[:_NAMED_MEMBERS]
    subject = (
        f"For {'' if complete else 'at least '}{len(groups):,} of the {nouns[1]} "
        f"{'shown' if shown else 'compared'}{f' ({names})' if named else ''}"
    )
    text = (
        f"{subject}, setting aside the {column_nouns(entry.role)[1]} with a figure for only one "
        f"of {entry.window_start} and {entry.window_end}, chiefly "
        f"{listed([cell_name(entry.role, member) for member in chief])}, would alter the change "
        f"by {SHARE_OF_CHANGE:.0%} or more."
    )
    if entry.end_is_latest and any(group.start_only.count for group in groups):
        text += f" {_unpublished(entry)}"
    series = [
        _series(entry, group, figure, missing=missing)
        for group, (figure, missing) in zip(groups, largest, strict=True)
        if named and figure.member in chief
    ]
    return text, series


def _largest(entry: OneYearMembers, group: OneYearGroup) -> tuple[MemberFigure, str]:
    """The one-year member of `group` with the largest amount, and the year it lacks."""
    figures = [
        *((figure, entry.window_end) for figure in group.start_only.largest),
        *((figure, entry.window_start) for figure in group.end_only.largest),
    ]
    return max(figures, key=lambda one: abs(one[0].amount))


def _series(
    entry: OneYearMembers, group: OneYearGroup, figure: MemberFigure, *, missing: str
) -> OneYearSeries:
    return OneYearSeries(entities={**group.key, entry.role: figure.member}, missing=missing)


def _unpublished(entry: OneYearMembers) -> str:
    return f"A figure missing for {entry.window_end} may not be published yet."


def _less(total: float, amount: float) -> float:
    """`total` less `amount`, zero where they are one sum but for float noise."""
    return 0.0 if math.isclose(total, amount, rel_tol=1e-9) else total - amount


def _change_text(entry: OneYearMembers, start: float, end: float) -> str:
    """The change from `start` to `end` and its rate, from the endpoints as printed:
    `-US$5.07 billion (-33.0%), from US$15.36 billion to US$10.29 billion`."""
    first, latest = printed_operands(
        [start, end], unit=unit_of(entry.unit), toward="difference"
    ).operands
    rate = f" ({relative_change(first, latest).signed})" if first.sign else ""
    return f"{difference(first, latest).signed}{rate}, from {first.text} to {latest.text}"
