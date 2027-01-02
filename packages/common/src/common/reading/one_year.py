"""A change between two years that rests on members with a figure in one of them alone:
its facts (`OneYearChange`), and the words for them (`one_year_lines`).

`analysis_mcp.digest.one_year` decides which changes are stated and computes every
figure, and an analysis warning carries the facts. The analysis digest and the harness
each word them here, naming a change by what its own reader knows it by.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from common.materialisation.frame_ref import FrameRef
from common.reading.lists import listed

MAX_STATED = 3
"""The most changes `one_year_lines` words; it counts the rest."""


class _Facts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OneYearMember(_Facts):
    """A member by name, and its `amount` in the one year it has a figure for, None
    where a role is stated over several entities."""

    name: str
    amount: str | None = None


class OneYearMissing(_Facts):
    """The members with no figure for `year`: those named, and how many others there are.
    A role stated over several `entities` names its chief members and counts none."""

    year: str
    members: tuple[OneYearMember, ...] = ()
    others: int = Field(default=0, ge=0)


class OneYearEntities(_Facts):
    """How many entities' changes pass the two limits, of how many (`of`, None when
    unknown): `at_least` where more may, `names` where they are few, and `in_result` when
    they are among the result's own rows."""

    count: int = Field(ge=1)
    at_least: bool
    of: int | None
    nouns: tuple[str, str]
    names: tuple[str, ...]
    in_result: bool
    share_of_change: str
    share_of_start: str


class OneYearRole(_Facts):
    """The one-year members in the column `role`, by the year they lack: the change with
    them `set_aside` in both years, or the `entities` whose changes they alter."""

    role: str
    nouns: tuple[str, str]
    missing: tuple[OneYearMissing, ...]
    set_aside: str | None = None
    entities: OneYearEntities | None = None


class OneYearChange(_Facts):
    """One change over the totals in `frame`: of the one total, of `entity`, or of the
    several entities each role counts, where `change` is None. `unpublished` when a figure
    missing for `window_end` may not be published yet."""

    frame: FrameRef
    window_start: str
    window_end: str
    entity: str | None = None
    change: str | None = None
    roles: tuple[OneYearRole, ...]
    unpublished: bool


def one_year_lines(
    changes: Sequence[OneYearChange], *, names: Mapping[str, str] | None = None
) -> list[str]:
    """The words for each of the first `MAX_STATED` of `changes`, named by its frame's name
    in `names`, by `spec_id`, where it has one, then one line counting the rest."""
    lines = [
        _text(change, of=f" in {name}" if (name := (names or {}).get(change.frame.spec_id)) else "")
        for change in changes[:MAX_STATED]
    ]
    if rest := len(changes) - len(lines):
        subject = "1 more change here rests" if rest == 1 else f"{rest} more changes here rest"
        lines.append(f"{subject} on members with a figure in only one of the two years compared.")
    return lines


def _text(change: OneYearChange, *, of: str) -> str:
    sentences: list[str] = []
    if change.change is not None:
        opening = f"For {change.entity}, the" if change.entity else "The"
        sentences.append(
            f"{opening} change from {change.window_start} to {change.window_end}{of} is "
            f"{change.change}, with every figure counted."
        )
    for role in change.roles:
        if role.entities is None:
            sentences.extend(_set_aside(role, change=change))
        else:
            sentences.append(_altered(role, role.entities, change=change, of=of))
    if change.unpublished:
        sentences.append(f"A figure missing for {change.window_end} may not be published yet.")
    if len(change.roles) > 1:
        nouns = " and the ".join(role.nouns[1] for role in change.roles)
        sentences.append(f"The {nouns} count the same rows, so their amounts do not add up.")
    return " ".join(sentences)


def _set_aside(role: OneYearRole, *, change: OneYearChange) -> list[str]:
    sentences: list[str] = []
    count = 0
    for missing in role.missing:
        ends = {change.window_start: change.window_end, change.window_end: change.window_start}
        who = [f"{one.name} ({one.amount} in {ends[missing.year]})" for one in missing.members]
        if missing.others:
            who.append(_counted(missing.others, role.nouns, "other " if who else ""))
        held = len(missing.members) + missing.others
        verb = "has" if held == 1 else "have"
        sentences.append(f"{listed(who)} {verb} no figure for {missing.year}.")
        count += held
    names = [one.name for missing in role.missing for one in missing.members]
    if count > 1:
        who_aside = f"these {_counted(count, role.nouns)}"
    else:
        who_aside = names[0] if names else f"this {role.nouns[0]}"
    sentences.append(f"With {who_aside} set aside in both years, the change is {role.set_aside}.")
    return sentences


def _altered(
    role: OneYearRole, entities: OneYearEntities, *, change: OneYearChange, of: str
) -> str:
    whole = f"{entities.of:,} " if entities.of is not None else ""
    subject = (
        f"For {'at least ' if entities.at_least else ''}{entities.count:,} of the {whole}"
        f"{entities.nouns[1]} {'in this result' if entities.in_result else 'compared'}"
    )
    if entities.names:
        subject += f" ({listed(entities.names)})"
    chief = [
        f"{one.name} (no figure for {missing.year})"
        for missing in role.missing
        for one in missing.members
    ]
    return (
        f"{subject}, setting aside the {role.nouns[1]} with a figure for only one of "
        f"{change.window_start} and {change.window_end}"
        f"{f', chiefly {listed(chief)},' if chief else ''} would alter the change{of} by "
        f"{entities.share_of_change} or more, and by at least {entities.share_of_start} of the "
        f"{change.window_start} total."
    )


def _counted(count: int, nouns: tuple[str, str], qualifier: str = "") -> str:
    return f"{count:,} {qualifier}{nouns[count != 1]}"
