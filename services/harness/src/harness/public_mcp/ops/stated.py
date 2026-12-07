"""The one reader of move facts on `/mcp`: the calls they state, and the one a
`run_steps` macro or `chart` sends.

dfo-apis states over a frame (`common.apis.move_facts.MoveFacts`) the `rank` and `growth`
calls the engine checked, each with every argument but its frame and the refusal code
that exact call gives, and the refusal code of each `aggregate` sum: `sum_all` for
`group_by=["time_period"]` and a role's `MoveRole.sum_over` for
`group_by=[role, "time_period"]`, both with `aggregation="sum"`. Every stated thing is a
whole call.

- `menu` lists those calls (`StatedEntry`), refused ones included: each stated `rank`
  and `growth` in stated order, then, when the engine checked the facts and they say
  the values add up, the sum per period, the sum per period of each role, and a
  `share_of` with no key, which pools every role into one total per period, the sum
  `sum_all` states. This is the only place a sum's `group_by` is written. Values add up
  when the frame holds one measure (one StatVar in one unit with uniform facets), no
  composed unit, no rank positions and no shares, and they are stated additive across
  entities. A menu with no sums says why (`Menu.no_sums`).
- `resolve` turns a word into a column, and is the only reader of
  `harness.public_mcp.ops.roles.ROLE_WORDS`: a word equal to a column is that column, a role
  word is its first candidate among the columns, and any other word refuses
  `role_unresolved`, listing the columns.
- `choose` selects one entry of a verb with the caller's words and returns its
  arguments verbatim (`PickedCall`), or the refusal (`PickRefusal`).

Model input selects an entry. It supplies no argument value but three: a window inside
the stated one, each bound a calendar year, a bound left out taking the stated one and a
growth's first year before its last; `place_level`; and a `rank`'s `limit`, which
`top_n` adds. A growth over a narrower window is one the engine did not check, and the
engine judges it when it runs. A stated call with no window runs with none, and a window
named over it matches nothing. `place_level` filters the input to one level of place, so
the facts over the whole frame do not describe the call that runs: with it, a stated
`place_levels_mixed`, the refusal that level settles, is left to the engine
(`PickedCall.left_to_engine`) and the call runs with `place_level` added. Any other
stated refusal stands.

The refusals: `facts_unavailable` with no facts; `role_unresolved` for a word that names
none of the columns the verb's entries are over; `move_unstated` for no stated `rank` or
`growth` matching the choices, a caller window outside the stated one included;
`sum_unstated` for a sum over unchecked facts, facts leaving unknown whether the values
add up, or a grouping no fact states; `sum_not_additive` for values stated not to add
up; and a matching entry's own stated code. `facts_unavailable`, `move_unstated` and
`sum_unstated` name the verb to call directly (`fix.verb`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from common.apis.move_facts import UNREAD_CODE, MoveFacts
from common.mcp.echoed_text import truncate_value
from pydantic import JsonValue

from harness.public_mcp.ops.roles import ROLE_WORDS

type Verb = Literal["rank", "growth", "aggregate", "share_of"]

TIME_PERIOD = "time_period"
ROLE_UNRESOLVED = "role_unresolved"
MOVE_UNSTATED = "move_unstated"
SUM_UNSTATED = "sum_unstated"
SUM_NOT_ADDITIVE = "sum_not_additive"
# The stated refusal a `place_level` filter can settle.
PLACE_LEVELS_MIXED = "place_levels_mixed"

_WINDOW = ("window_start", "window_end")
# The argument naming the columns a stated call of each verb is over.
_COLUMNS_ARGUMENT = {"rank": "rank_by", "growth": "entity_by"}
_YEAR = re.compile(r"[0-9]{4}")


@dataclass(frozen=True, kw_only=True)
class StatedEntry:
    """One call the facts state over the frame.

    Attributes:
        verb: The analysis verb.
        arguments: Every argument but the frame, as stated.
        code: The stated refusal, `None` when the call runs.
        columns: The columns the call is over (`columns_of`), and a sum's `group_by`
            less `time_period`.
    """

    verb: Verb
    arguments: Mapping[str, JsonValue]
    code: str | None
    columns: tuple[str, ...] | None


@dataclass(frozen=True, kw_only=True)
class PickedCall:
    """The call a macro sends.

    Attributes:
        verb: The analysis verb.
        arguments: Every argument but the frame: a stated entry's, with the caller's
            window and `place_level`, and a `top_n`'s `limit`.
        left_to_engine: The stated refusal code the caller's `place_level` takes out of
            the facts' reach, so the engine decides; `None` when the stated call runs.
    """

    verb: Verb
    arguments: dict[str, Any]
    left_to_engine: str | None = None


@dataclass(frozen=True, kw_only=True)
class PickRefusal:
    """Why no stated call runs: the refusal `code`, a `message` and its `fix`."""

    code: str
    message: str
    fix: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Menu:
    """The calls the facts over one frame state (`menu`).

    Attributes:
        entries: The stated calls, refused ones included, in `menu`'s order.
        no_sums: Why the menu holds no sum: `sum_not_additive` for values stated not to
            add up, `sum_unstated` for facts leaving that unknown or unchecked. `None`
            when it holds them.
    """

    entries: tuple[StatedEntry, ...]
    no_sums: PickRefusal | None = None


def menu(facts: MoveFacts) -> Menu:
    """The calls `facts` state over the frame. See the module docstring."""
    entries = [
        StatedEntry(
            verb=call.verb,
            arguments=dict(call.arguments),
            code=call.code,
            columns=columns_of(call.verb, call.arguments),
        )
        for call in facts.stated_calls
    ]
    no_sums = _values_refusal(facts)
    if no_sums is None and facts.checked is not True:
        no_sums = PickRefusal(
            code=SUM_UNSTATED, message="dfo-apis did not check which sums run over this frame."
        )
    if no_sums is None:
        entries.append(_sum("aggregate", (), facts.sum_all))
        entries.extend(
            _sum("aggregate", (role.column,), role.sum_over) for role in facts.roles or ()
        )
        entries.append(_sum("share_of", (), facts.sum_all))
    return Menu(entries=tuple(entries), no_sums=no_sums)


def resolve(word: str, columns: Sequence[str]) -> str | PickRefusal:
    """The one of `columns` `word` names: itself when it is one, else a role word's first
    candidate among them (`ROLE_WORDS`), else the `role_unresolved` refusal listing
    `columns`."""
    if word in columns:
        return word
    for column in ROLE_WORDS.get(word.strip().lower(), ()):
        if column in columns:
            return column
    listed = ", ".join(columns) if columns else "none"
    return PickRefusal(
        code=ROLE_UNRESOLVED,
        message=f"{truncate_value(word)!r} names none of the columns this frame's facts state a call over: "
        f"{listed}.",
        fix={"columns": list(columns)},
    )


def choose(
    stated: Menu,
    *,
    verb: Verb,
    by: Sequence[str] = (),
    change: str | None = None,
    window_start: Any = None,
    window_end: Any = None,
    place_level: str | None = None,
) -> PickedCall | PickRefusal:
    """The entry of `verb` in `stated` the caller's words select, as the call to send,
    or the refusal.

    Args:
        stated: The menu of the frame the call is over; for `share_of`, of the frame
            whose sum is pooled.
        verb: `rank`, `growth`, `aggregate` or `share_of`.
        by: The words naming the columns the call is over, each resolved (`resolve`)
            against the distinct columns of the menu's entries of `verb` that run, then
            of every entry of `verb`, and, for `aggregate`, `time_period`, which is then
            dropped, duplicates collapsing.
            A `rank` keeps the entries over the one column named, a `growth` every
            growth when none is named and those over the columns named otherwise, and
            an `aggregate` the sum over the columns named, none or one. `share_of`
            reads none.
        change: The `growth` change the caller asks for.
        window_start: A calendar year narrowing the stated window's start.
        window_end: A calendar year narrowing the stated window's end.
        place_level: The level of place the call keeps.
    """
    of_verb = [entry for entry in stated.entries if entry.verb == verb]
    if not of_verb:
        if stated.no_sums is not None and verb in ("aggregate", "share_of"):
            return _no_sums(stated.no_sums, verb)
        return _unstated(MOVE_UNSTATED, verb, f"dfo-apis states no {verb} for this frame.")
    columns = _resolved(by, of_verb, verb=verb, place_level=place_level)
    if isinstance(columns, PickRefusal):
        return columns
    over = f"{verb} over {', '.join(columns)}" if columns else verb
    if verb == "aggregate":
        over = f"sum grouped by {', '.join([*columns, TIME_PERIOD])}"
        if len(columns) > 1:
            return _unstated(
                SUM_UNSTATED, verb, f"dfo-apis states no fact on whether a {over} runs."
            )
    kept = [
        entry
        for entry in of_verb
        if (verb == "share_of" or (verb == "growth" and not columns) or entry.columns == columns)
        and (change is None or entry.arguments.get("change") == change)
    ]
    return _picked(
        kept, verb=verb, over=over, window=(window_start, window_end), place_level=place_level
    )


def facts_unavailable(verb: Verb) -> PickRefusal:
    """The refusal over a frame whose move facts cannot be read, naming `verb`."""
    return _unstated(
        "facts_unavailable",
        verb,
        "No move facts can be read for this frame, so no stated call can be picked.",
    )


def columns_of(verb: str, arguments: Mapping[str, object]) -> tuple[str, ...] | None:
    """The columns a stated `rank` or `growth` is over: its `rank_by` or `entity_by`, a
    single column name counting as one column. `None` for any other verb or value.

    A call stating its column as a string is still sent with the string, as stated."""
    key = _COLUMNS_ARGUMENT.get(verb)
    value = None if key is None else arguments.get(key)
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    return tuple(str(item) for item in value)


def _sum(verb: Verb, columns: tuple[str, ...], code: str | None) -> StatedEntry:
    """The sum grouped by `columns` and the period as a menu entry; a `share_of` pools
    with no argument of its own."""
    arguments: dict[str, JsonValue] = {}
    if verb == "aggregate":
        arguments = {"aggregation": "sum", "group_by": [*columns, TIME_PERIOD]}
    return StatedEntry(verb=verb, arguments=arguments, code=code, columns=columns)


def _resolved(
    by: Sequence[str], entries: Sequence[StatedEntry], *, verb: Verb, place_level: str | None
) -> tuple[str, ...] | PickRefusal:
    """`by` resolved against the distinct columns of `entries` (`choose`): first those of
    the entries that run (`_runs`), so a role word whose first candidate only a refused
    call is over still reaches a runnable call over another, then those of every entry,
    so a word naming only a refused call gets that call's own refusal."""
    if verb == "share_of" or not by:
        return ()
    runnable = _columns([entry for entry in entries if _runs(entry, place_level)], verb=verb)
    every = _columns(entries, verb=verb)
    resolved: list[str] = []
    for word in by:
        column = resolve(word, runnable)
        if isinstance(column, PickRefusal):
            column = resolve(word, every)
        if isinstance(column, PickRefusal):
            return column
        resolved.append(column)
    if verb == "aggregate":
        resolved = [column for column in resolved if column != TIME_PERIOD]
    return tuple(dict.fromkeys(resolved))


def _columns(entries: Sequence[StatedEntry], *, verb: Verb) -> list[str]:
    """The distinct columns `entries` are over, and the period for an `aggregate`."""
    columns = list(dict.fromkeys(column for entry in entries for column in entry.columns or ()))
    if verb == "aggregate":
        columns.append(TIME_PERIOD)
    return columns


def _runs(entry: StatedEntry, place_level: str | None) -> bool:
    """Whether `entry` runs, or runs once `place_level` settles its stated refusal."""
    return entry.code is None or (place_level is not None and entry.code == PLACE_LEVELS_MIXED)


def _picked(
    kept: Sequence[StatedEntry],
    *,
    verb: Verb,
    over: str,
    window: tuple[object, object],
    place_level: str | None,
) -> PickedCall | PickRefusal:
    """The first of `kept` that runs, or that runs once `place_level` settles its stated
    refusal, narrowed to the caller's `window`; or the refusal."""
    runnable = [entry for entry in kept if _runs(entry, place_level)]
    for entry in sorted(runnable, key=lambda entry: entry.code is not None):
        narrowed = _narrowed(entry.arguments, *window, strict=verb == "growth")
        if narrowed is not None:
            arguments: dict[str, Any] = {**entry.arguments, **narrowed}
            if place_level is not None:
                arguments["place_level"] = place_level
            return PickedCall(verb=verb, arguments=arguments, left_to_engine=entry.code)
    if runnable:
        stated = runnable[0].arguments
        bounds = {key: stated[key] for key in _WINDOW if key in stated}
        span = f"{bounds['window_start']} to {bounds['window_end']}" if bounds else "no window"
        order = " with its first year before its last" if verb == "growth" else ""
        return PickRefusal(
            code=MOVE_UNSTATED,
            message=(
                f"The {over} the frame's facts state runs over {span}, and the window named "
                f"is not inside it{order}. Name calendar years inside it{order}, leave the "
                f"window out, or call {verb} directly."
            ),
            fix={"verb": verb, **bounds},
        )
    if not kept:
        if verb in ("rank", "growth"):
            return _unstated(MOVE_UNSTATED, verb, f"dfo-apis states no {over} for this frame.")
        return _unstated(SUM_UNSTATED, verb, f"dfo-apis states no fact on whether a {over} runs.")
    code = kept[0].code or UNREAD_CODE
    if code == UNREAD_CODE and verb in ("aggregate", "share_of"):
        return _unstated(
            SUM_UNSTATED, verb, f"dfo-apis states no fact on whether a {over} runs over this frame."
        )
    return _stated_refusal(code, verb=verb, over=over)


def _narrowed(
    stated: Mapping[str, JsonValue], start: object, end: object, *, strict: bool
) -> dict[str, JsonValue] | None:
    """The window the call runs over: the stated one, or the caller's inside it, a bound
    left out taking the stated one. `None` when the caller's window is not inside it,
    the stated call has none to narrow, or, `strict`, its first year is not before its
    last."""
    if start is None and end is None:
        return {key: stated[key] for key in _WINDOW if key in stated}
    if not all(key in stated for key in _WINDOW):
        return None
    low, high = _calendar_year(stated["window_start"]), _calendar_year(stated["window_end"])
    first = low if start is None else _calendar_year(start)
    last = high if end is None else _calendar_year(end)
    if low is None or high is None or first is None or last is None:
        return None
    if not low <= first <= last <= high or (strict and first == last):
        return None
    return {"window_start": str(first), "window_end": str(last)}


def _calendar_year(bound: object) -> int | None:
    """`bound` as a calendar year, `None` for anything else, such as a year relative to
    the latest, which the facts cannot place."""
    if isinstance(bound, int) and not isinstance(bound, bool):
        return bound
    if isinstance(bound, str) and _YEAR.fullmatch(bound):
        return int(bound)
    return None


def _values_refusal(facts: MoveFacts) -> PickRefusal | None:
    """Why no sum runs over values that do not add up, or whose facts leave it unknown;
    `None` when they add up."""
    if facts.additive_across_entities is None:
        return PickRefusal(
            code=SUM_UNSTATED,
            message="dfo-apis states no fact on whether this frame's values add up across "
            "entities.",
        )
    measure = (
        facts.stat_vars,
        facts.units,
        facts.facets_uniform,
        facts.composed_unit,
        facts.ordinal,
        facts.dimensionless,
    )
    checks = (
        (
            facts.additive_across_entities is not True,
            "This frame's values do not add up across entities, such as rates or shares, "
            "so a total of them means nothing.",
        ),
        (any(fact is None for fact in measure), None),
        (
            facts.stat_vars != 1,
            f"This frame holds {facts.stat_vars} StatVars, so a total across them adds "
            "different measures.",
        ),
        (
            facts.units != 1,
            f"This frame holds values in {facts.units} declared units, so a total of them "
            "adds different units.",
        ),
        (
            facts.facets_uniform is not True,
            "This frame mixes the values of a facet, so a total of them adds different measures.",
        ),
        (
            facts.composed_unit is not False,
            "This frame's values are in a composed unit, such as a ratio, so a total of them "
            "means nothing.",
        ),
        (
            facts.ordinal is not False,
            "This frame's values are rank positions, so a total of them means nothing.",
        ),
        (
            facts.dimensionless is not False,
            "This frame's values are shares or rates, so a total of them means nothing.",
        ),
    )
    for fails, reason in checks:
        if not fails:
            continue
        if reason is None:
            return PickRefusal(
                code=SUM_UNSTATED,
                message="dfo-apis states no fact on whether this frame holds one measure "
                "whose values add up.",
            )
        return PickRefusal(code=SUM_NOT_ADDITIVE, message=reason)
    return None


def _no_sums(refusal: PickRefusal, verb: Verb) -> PickRefusal:
    """The menu's `no_sums` refusal for `verb`: `sum_unstated` names the verb to call
    directly, and `sum_not_additive` names none, since no verb sums such values."""
    if refusal.code == SUM_NOT_ADDITIVE:
        return refusal
    return _unstated(refusal.code, verb, refusal.message)


def _stated_refusal(code: str, *, verb: Verb, over: str) -> PickRefusal:
    """A stated entry's own refusal `code`."""
    fix: dict[str, Any] = {"verb": verb}
    message = f"dfo-apis states that the {over} over this frame refuses {code}."
    if code == PLACE_LEVELS_MIXED and verb in ("rank", "aggregate"):
        fix["argument"] = "place_level"
        message += " Set place_level to keep one level of place."
    return PickRefusal(code=code, message=message, fix=fix)


def _unstated(code: str, verb: Verb, reason: str) -> PickRefusal:
    return PickRefusal(
        code=code,
        message=f"{reason} Call {verb} directly, where the call states what it computes.",
        fix={"verb": verb},
    )
