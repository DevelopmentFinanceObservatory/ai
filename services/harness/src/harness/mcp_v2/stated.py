"""The stated call a `run_steps` macro runs over a frame (`pick_stated`).

dfo-apis states over a frame (`common.move_facts.MoveFacts`) the `rank` and `growth`
calls the engine checked, each with every argument but its frame and the refusal code
that exact call gives, and the refusal code of each `aggregate` sum: `sum_all` for
`group_by=["time_period"]` and a role's `MoveRole.sum_over` for
`group_by=[role, "time_period"]`, both with `aggregation="sum"`. `pick_stated` takes the
facts, an analysis verb and the caller's choices, and returns the stated call that runs
(`PickedCall`) or the refusal that says why none does (`PickRefusal`). The macros
(`harness.mcp_v2.macros`) send only the call it picks, and the `Next:` line on `/mcp/v2/`
(`harness.mcp_v2.next_projection`) offers a macro step only when it picks the call the
line's move states.

- `rank`: the stated rank whose `rank_by` is the one side.
- `growth`: the stated growth whose `entity_by` is the side alone, or the stated growth
  whatever its `entity_by` when no side is named; a `change` named keeps only stated
  growths of that change. The engine states one growth, over every role holding more
  than one value.
- `aggregate`: a sum grouped by at most one side and the period, which `sum_all` states
  with no side and the side's `sum_over` with one.
- `share_of`: the sum of the side grouped by every other role of the frame and the
  period, which `sum_all` states when the frame holds no other role and the other
  role's `sum_over` when it holds one. The call keys both sides by that role
  (`numerator_by`, `denominator_by`), since a `share_of` with no key sums each side into
  one total per period. The facts read are those of the frame whose sum divides.

`aggregate` and `share_of` sum across entities, so they also need facts stating the
values add up (`additive_across_entities`) and checked (`checked`).

The caller narrows only what a stated call leaves open: a window inside the stated
call's own, each bound a calendar year, with a bound left out taking the stated one. A
stated call with no window runs with none, and a window named over it matches nothing.
`place_level` filters the input to one level of place, so the facts over the whole frame
do not describe the call that runs: with it, a stated `place_levels_mixed`, the refusal
that level settles, is left to the engine (`PickedCall.left_to_engine`) and the call
runs with `place_level` added. Any other stated refusal stands.

The refusals: `facts_unavailable` with no facts; `sum_unstated` for unchecked facts,
additivity left unstated, or no stated call or sum matching the choices;
`sum_not_additive` for values stated not to add up; and a matching call's or sum's own
stated code. `facts_unavailable` and `sum_unstated` name the verb to call directly
(`fix.op`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from common.move_facts import UNREAD_CODE, MoveFacts, StatedCall

type Verb = Literal["rank", "growth", "aggregate", "share_of"]

# The refusal a `place_level` filter can settle.
PLACE_LEVELS_MIXED = "place_levels_mixed"
# The aggregation the facts' sum codes are stated for.
STATED_SUM = "sum"
TIME_PERIOD = "time_period"
WINDOW = ("window_start", "window_end")
_YEAR = re.compile(r"[0-9]{4}")


@dataclass(frozen=True, kw_only=True)
class PickedCall:
    """The call a macro sends.

    Attributes:
        verb: The analysis verb.
        arguments: Every argument but the frame, as stated with the caller's narrowing.
            A `rank` takes its `limit` from the caller on top of these.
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


def pick_stated(
    facts: MoveFacts | None,
    *,
    verb: Verb,
    sides: Sequence[str] = (),
    window_start: Any = None,
    window_end: Any = None,
    change: str | None = None,
    place_level: str | None = None,
) -> PickedCall | PickRefusal:
    """The stated call of `verb` that runs over the frame `facts` describe, for the
    caller's choices, or the refusal.

    Args:
        facts: The move facts over the frame; for `share_of`, the frame whose sum
            divides. `None` when none can be read.
        verb: `rank`, `growth`, `aggregate` or `share_of`.
        sides: The role columns the call is over: one for `rank` and `share_of`, none
            or one for `growth` and `aggregate`.
        window_start: A calendar year narrowing the stated window's start.
        window_end: A calendar year narrowing the stated window's end.
        change: The `growth` change the caller asks for.
        place_level: The level of place the call keeps.
    """
    if facts is None:
        return facts_unavailable(verb)
    if verb in ("rank", "growth"):
        side = sides[0] if sides else None
        calls = [
            call
            for call in facts.stated_calls
            if call.verb == verb and _over(call, side, change=change)
        ]
        return _pick_call(
            calls,
            verb=verb,
            over=_over_text(verb, side),
            window=(window_start, window_end),
            place_level=place_level,
        )
    if (refused := _adds_up(facts, verb)) is not None:
        return refused
    if verb == "aggregate":
        code = _sum_code(facts, sides)
        grouping = [*sides, TIME_PERIOD]
        arguments: dict[str, Any] = {"aggregation": STATED_SUM, "group_by": grouping}
    else:
        others = [role.column for role in facts.roles or () if role.column not in sides]
        code = UNREAD_CODE if facts.roles is None else _sum_code(facts, others)
        arguments = {}
        if len(others) == 1:
            arguments = {"numerator_by": others, "denominator_by": {others[0]: others[0]}}
        grouping = [*others, TIME_PERIOD]
    return _pick_sum(code, arguments, verb=verb, grouping=grouping, place_level=place_level)


def facts_unavailable(verb: Verb) -> PickRefusal:
    """The refusal over a frame whose move facts cannot be read, naming `verb`."""
    return _unstated(
        "facts_unavailable",
        verb,
        "No move facts can be read for this frame, so no stated call can be picked.",
    )


def _over(call: StatedCall, side: str | None, *, change: str | None) -> bool:
    """Whether the stated `call` is over `side` and of `change` when named: a rank's
    `rank_by` is that column alone, a growth's `entity_by` is that column alone, and any
    growth is over no side."""
    if change is not None and call.arguments.get("change") != change:
        return False
    key = "rank_by" if call.verb == "rank" else "entity_by"
    stated = call.arguments.get(key)
    columns = [stated] if isinstance(stated, str) else stated
    if side is None:
        return call.verb == "growth"
    return columns == [side]


def _over_text(verb: str, side: str | None) -> str:
    return f"{verb} over {side}" if side is not None else verb


def _pick_call(
    calls: Sequence[StatedCall],
    *,
    verb: Verb,
    over: str,
    window: tuple[Any, Any],
    place_level: str | None,
) -> PickedCall | PickRefusal:
    """The first of the matching stated `calls` that runs, or that runs once
    `place_level` settles its stated refusal, narrowed to the caller's `window`."""
    runnable = [
        call
        for call in calls
        if call.code is None or (place_level is not None and call.code == PLACE_LEVELS_MIXED)
    ]
    for call in sorted(runnable, key=lambda call: call.code is not None):
        narrowed = _narrowed(call.arguments, *window)
        if narrowed is not None:
            arguments = {**call.arguments, **narrowed}
            if place_level is not None:
                arguments["place_level"] = place_level
            return PickedCall(verb=verb, arguments=arguments, left_to_engine=call.code)
    if runnable:
        stated = runnable[0].arguments
        bounds = {key: stated[key] for key in WINDOW if key in stated}
        span = f"{bounds['window_start']} to {bounds['window_end']}" if bounds else "no window"
        return PickRefusal(
            code="sum_unstated",
            message=(
                f"The {over} the frame's facts state runs over {span}, and the window named "
                "is not inside it. Name calendar years inside it, or leave the window out."
            ),
            fix={"op": verb, **bounds},
        )
    if calls:
        return _stated_refusal(calls[0].code or UNREAD_CODE, verb=verb, over=over)
    return _unstated("sum_unstated", verb, f"dfo-apis states no {over} for this frame.")


def _narrowed(stated: Mapping[str, Any], start: Any, end: Any) -> dict[str, Any] | None:
    """The window the call runs over: the stated one, or the caller's inside it, a bound
    left out taking the stated one. `None` when the caller's window is not inside it or
    the stated call has none to narrow."""
    if start is None and end is None:
        return {key: stated[key] for key in WINDOW if key in stated}
    if not all(key in stated for key in WINDOW):
        return None
    low, high = _year(stated["window_start"]), _year(stated["window_end"])
    first = low if start is None else _year(start)
    last = high if end is None else _year(end)
    if low is None or high is None or first is None or last is None:
        return None
    if not low <= first <= last <= high:
        return None
    return {"window_start": str(first), "window_end": str(last)}


def _year(bound: Any) -> int | None:
    """`bound` as a calendar year, `None` for anything else, such as a year relative to
    the latest, which the facts cannot place."""
    if isinstance(bound, int) and not isinstance(bound, bool):
        return bound
    if isinstance(bound, str) and _YEAR.fullmatch(bound):
        return int(bound)
    return None


def _adds_up(facts: MoveFacts, verb: Verb) -> PickRefusal | None:
    """The refusal of a sum across entities over facts that do not state the values add
    up and were checked, `None` when they do."""
    if facts.additive_across_entities is None:
        return _unstated(
            "sum_unstated",
            verb,
            "dfo-apis states no fact on whether this frame's values add up across entities.",
        )
    if facts.additive_across_entities is not True:
        return PickRefusal(
            code="sum_not_additive",
            message=(
                "This frame's values do not add up across entities, such as rates or shares, "
                "so a total of them means nothing."
            ),
        )
    if facts.checked is not True:
        return _unstated(
            "sum_unstated", verb, "dfo-apis did not check which sums run over this frame."
        )
    return None


def _sum_code(facts: MoveFacts, sides: Sequence[str]) -> str | None:
    """The stated code of the sum grouped by `sides` and the period: `sum_all` with no
    side, the side's `sum_over` with one, and `UNREAD_CODE` for a grouping no fact
    states."""
    if not sides:
        return facts.sum_all
    if len(sides) > 1:
        return UNREAD_CODE
    role = next((role for role in facts.roles or () if role.column == sides[0]), None)
    return UNREAD_CODE if role is None else role.sum_over


def _pick_sum(
    code: str | None,
    arguments: dict[str, Any],
    *,
    verb: Verb,
    grouping: Sequence[str],
    place_level: str | None,
) -> PickedCall | PickRefusal:
    """The sum the stated `code` lets run, with `place_level` settling a stated
    `place_levels_mixed`, or the refusal."""
    if code == UNREAD_CODE:
        return _unstated(
            "sum_unstated",
            verb,
            f"dfo-apis states no fact on whether a sum grouped by {', '.join(grouping)} "
            "runs over this frame.",
        )
    if code is not None and not (place_level is not None and code == PLACE_LEVELS_MIXED):
        return _stated_refusal(code, verb=verb, over=f"sum grouped by {', '.join(grouping)}")
    if place_level is not None:
        arguments = {**arguments, "place_level": place_level}
    return PickedCall(verb=verb, arguments=arguments, left_to_engine=code)


def _stated_refusal(code: str, *, verb: Verb, over: str) -> PickRefusal:
    """A stated call's or sum's own refusal `code`."""
    fix: dict[str, Any] = {"op": verb}
    message = f"dfo-apis states that the {over} over this frame refuses {code}."
    if code == PLACE_LEVELS_MIXED and verb in ("rank", "aggregate"):
        fix["parameter"] = "place_level"
        message += " Set place_level to keep one level of place."
    return PickRefusal(code=code, message=message, fix=fix)


def _unstated(code: str, verb: Verb, reason: str) -> PickRefusal:
    return PickRefusal(
        code=code,
        message=f"{reason} Call {verb} directly, where the call states what it computes.",
        fix={"op": verb},
    )
