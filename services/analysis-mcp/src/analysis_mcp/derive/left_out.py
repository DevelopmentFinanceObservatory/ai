"""What a derived version left out, in a reader's words.

dfo-apis states in the version's warnings the members, rows and years a calculation left out,
by a `kind`, and writes them for the author of a definition, whose inputs and steps it names.
`left_out_text` writes one sentence for each kind from the values the warning states, and
`in_readers_words` puts it in the place of the author's. The digest, the step's record and the
card all read it there.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from common.apis.derive import MEMBERS_LEFT_OUT, DerivedVersion, DerivedWarning

from analysis_mcp.derive.refusals import SIDES, CallWords
from analysis_mcp.digest.shared import counted, listed

YEARS_LACKING = "date_coverage_partial"
"""The warning of one value made of several years, some of which have no figure."""

SCOPE_LACKING = "coverage_below_scope"
"""The warning that data has less than its definition asks for."""

# The most members a sentence names.
_NAMED = 5

_MEMBERS = ("member", "members")
_COMBINATIONS = ("combination of members", "combinations of members")
_ROWS = ("row", "rows")
_YEARS = ("year", "years")

# Why members or rows were left out. `{other}` is the side their input is paired with.
_REASONS: Mapping[str, str] = {
    "unmatched": "{other} has no figures for them",
    "period_unmatched": "{other} has no figures for them in the same years",
    "zero_denominator": "the value they would be divided by is zero",
    "some_periods_unmatched": "{other} has no figures for those years",
    "some_zero_denominators": "the value they would be divided by is zero in those years",
    "first_year_missing": "they have no figure for the first year",
    "last_year_missing": "they have no figure for the last year",
    "no_rate": (
        "no change can be stated for them, as where a value is zero or the values change sign"
    ),
    "no_figure_in_period": "they have no figure for the years ranked",
    "unit_missing": "they state no unit, and other rows do",
}


def in_readers_words(version: DerivedVersion, *, words: CallWords) -> DerivedVersion:
    """`version` with the `detail` of each warning, and of its facts' warnings, as a reader of
    the call's result can follow it."""
    warnings = tuple(
        replace(
            warning,
            detail=left_out_text(warning, words=words)
            or words.text(warning.detail or warning.code, params=warning.params),
        )
        for warning in version.warnings
    )
    if not warnings:
        return version
    stated = [
        {**entry, "detail": warning.detail}
        for entry, warning in zip(version.facts["warnings"], warnings, strict=True)
    ]
    return replace(version, warnings=warnings, facts={**version.facts, "warnings": stated})


def left_out_text(warning: DerivedWarning, *, words: CallWords | None) -> str | None:
    """What `warning` says was left out, or `None` where it is no such warning, is of a kind
    this module has no words for, or lacks a value the sentence needs. Without the `words` of a
    call the sentence names no side of it. A warning that the call's inputs pass on is worded by
    the side they are read for."""
    if warning.inputs:
        return _passed_on_text(warning, words=words)
    if warning.code == YEARS_LACKING:
        return _years_text(warning.params)
    if warning.code != MEMBERS_LEFT_OUT:
        return None
    kind = warning.params.get("kind")
    if (write := _PARTIES.get(str(kind))) is not None:
        return write(warning.params, words=words)
    reason = _REASONS.get(str(kind))
    return None if reason is None else _reason_text(warning.params, reason, words=words)


def _total_text(params: Mapping[str, Any], *, words: CallWords | None) -> str | None:
    if (rows := params.get("rows")) is None:
        return None
    side = "the data" if words is None else _read_as(str(params.get("input")), words=words)
    text = (
        f"{side[0].upper()}{side[1:]} lists group totals{_such_as(params).removesuffix(',')}. "
        "They are left out, because a group total can include amounts of the other parties: "
        f"{counted(rows, _ROWS)} of all the rows it holds."
    )
    # A call whose steps are not known gets the caution too.
    if words is None or any(map(_adds, words.derive.steps)):
        text += " A sum of the other rows can come to less than a published total."
    if periods := params.get("periods_without_rows"):
        text += f" Series with only group totals for {listed(periods)} have no row there."
    return text


def _adds(step: Mapping[str, Any]) -> bool:
    """Whether `step` adds values of its inputs, a ranking of several years included."""
    period = step.get("period")
    years = period == "all" or (isinstance(period, Mapping) and "latest" not in period)
    return (
        step["op"] in ("aggregate", "share")
        or (step["op"] == "compare" and step.get("operation") == "sum")
        or (step["op"] == "rank" and years and not step.get("per_period"))
    )


def _residual_text(params: Mapping[str, Any], *, words: CallWords | None) -> str | None:
    if (rows := params.get("rows")) is None:
        return None
    return (
        f"{counted(rows, _ROWS)} of unallocated amounts{_such_as(params)} "
        f"{_are(rows)} left out, because they name no single member."
    )


_PARTIES: Mapping[str, Callable[..., str | None]] = {
    "total": _total_text,
    "residual": _residual_text,
}


def _reason_text(params: Mapping[str, Any], reason: str, *, words: CallWords | None) -> str | None:
    rows, members = params.get("rows"), _members(params)
    side, other = _sides(params.get("input"), words=words)
    of_side = f" of {side}" if side else ""
    if rows is not None:
        what = f"{counted(rows, _ROWS)}{of_side}"
        if members is not None:
            what += f", for {members[0]},"
        size = rows
    elif members is not None:
        what, size = f"{members[0]}{of_side}", members[1]
    else:
        return None
    named = "" if members is None else f": {members[2]}"
    return f"{what} {_are(size)} left out, because {reason.format(other=other)}{named}."


def _passed_on_text(warning: DerivedWarning, *, words: CallWords | None) -> str | None:
    """The sentence of a warning that inputs of the call pass on. The step and the input its
    `params` name are of another definition, so only `inputs` says which side it is about."""
    read, one = _reads(warning.inputs, words=words)
    if warning.code == SCOPE_LACKING and (reasons := warning.params.get("reasons")):
        said = [_scope_text(reason, warning.params, read=read, one=one) for reason in reasons]
        if None not in said:
            return " ".join(map(str, said))
    text = left_out_text(replace(warning, inputs=()), words=None)
    if text is not None:
        return f"In the calculation of {read}: {text}"
    if warning.detail is None:
        return None
    detail = warning.detail.removeprefix(f"In {' and '.join(warning.inputs)}: ")
    return f"In {read}: {_FROM_BELOW.sub('', detail)}"


# How the text of a warning starts that an input's own inputs passed on to it.
_FROM_BELOW = re.compile(r"^(?:In in\d+(?: and in\d+)*: )+")


def _scope_text(reason: object, params: Mapping[str, Any], *, read: str, one: bool) -> str | None:
    """Why the data behind `read` has less than was asked for, or `None` for a `reason` with
    no words here."""
    side, has = f"{read[0].upper()}{read[1:]}", "has" if one else "have"
    match reason:
        case "countries_with_data":
            covers = "covers" if one else "cover"
            return f"{side} {covers} only the countries that have figures, not all countries."
        case "years_without_data":
            return f"{side} {has} figures for fewer years than were asked for."
        case "places_without_data":
            return f"{side} {has} no figures for {_places_text(params)}."
        case "series_without_data":
            return f"{side} {has} no figures for some of the series asked for."
    return None


def _places_text(params: Mapping[str, Any]) -> str:
    names = [_label(place) for place in params.get("places") or ()]
    if not names:
        return "some of the places asked for"
    count = int(params.get("count") or len(names))
    if count <= len(names):
        return listed(names)
    return f"{count:,} of the places asked for, such as {listed(names)}"


def _reads(inputs: Sequence[str], *, words: CallWords | None) -> tuple[str, bool]:
    """The sides of the call that `inputs` are read for, and whether they are one."""
    sides = {} if words is None else {_read_as(name, words=words): None for name in inputs}
    if not sides or "the data" in sides:
        return "the data", True
    return " and ".join(sides), len(sides) == 1


def _read_as(name: str, *, words: CallWords) -> str:
    """The side of the call that the input `name` is read for, or the data of a call that
    reads one input, or one for both of its sides."""
    steps, sides = {step["as"]: step for step in words.derive.steps}, SIDES.get(words.op_spec.verb)
    last = words.derive.steps[-1]

    def inputs(source: str) -> set[str]:
        step = steps.get(source)
        if step is None:
            return {source}
        return {found for key in ("input", "of") if key in step for found in inputs(step[key])}

    if sides is not None:
        read = [
            side
            for key, side in zip(("input", "of"), sides, strict=True)
            if name in inputs(last[key])
        ]
        if len(read) == 1:
            return f"the {read[0]}"
    return "the data"


def _years_text(params: Mapping[str, Any]) -> str | None:
    years, present = params.get("years"), params.get("years_present")
    if years is None or present is None:
        return None
    text = f"One value is made of {counted(years, _YEARS)}"
    text += "." if present >= years else f", and only {present:,} of them have figures."
    if (members := _members(params)) is not None:
        size, count, names = members
        have = "has" if count == 1 else "have"
        text += (
            f" {size} {have} figures for only some of those {counted(present, _YEARS)}: {names}."
        )
    return text


def _members(params: Mapping[str, Any]) -> tuple[str, int, str] | None:
    """How many members or combinations `params` counts, in words and as a number, and the
    first of them by name, or `None` where it names none."""
    keys: Sequence[Sequence[Mapping[str, Any]]] = params.get("combinations") or ()
    nouns = _COMBINATIONS
    if not keys:
        keys, nouns = [[member] for member in params.get("members") or ()], _MEMBERS
    if not keys:
        return None
    count = int(params.get("count") or len(keys))
    names = [" with ".join(map(_label, key)) for key in keys[:_NAMED]]
    if more := count - len(names):
        names.append(f"{more:,} more")
    return counted(count, nouns), count, listed(names)


def _such_as(params: Mapping[str, Any]) -> str:
    names = [_label(member) for member in (params.get("members") or ())[:_NAMED]]
    return f", such as {listed(names)}," if names else ""


def _label(member: Mapping[str, Any]) -> str:
    return str(member.get("label") or member["id"])


def _are(count: int) -> str:
    return "is" if count == 1 else "are"


def _sides(name: object, *, words: CallWords | None) -> tuple[str | None, str]:
    """The side of the call's last step that reads `name`, and the side it is paired with."""
    if words is None:
        return None, "the other side"
    last, sides = words.derive.steps[-1], SIDES.get(words.op_spec.verb)
    if sides is not None and last["input"] != last["of"]:
        if name == last["input"]:
            return f"the {sides[0]}", f"the {sides[1]}"
        if name == last["of"]:
            return f"the {sides[1]}", f"the {sides[0]}"
    return None, "the other side"
