"""The stated call a `run_steps` macro or `chart` sends over a frame (`pick_stated`).

dfo-apis states over a frame (`common.move_facts.MoveFacts`) the `rank` and `growth`
calls the engine checked, each with every argument but its frame and the refusal code
that exact call gives, and the refusal code of each `aggregate` sum: `sum_all` for
`group_by=["time_period"]` and a role's `MoveRole.sum_over` for
`group_by=[role, "time_period"]`, both with `aggregation="sum"`. `pick_stated` takes the
facts, an analysis verb and the caller's choices, and returns the stated call that runs
(`PickedCall`) or the refusal that says why none does (`PickRefusal`). Whether a call
runs is read through `common.move_verdicts`, which `common.next_moves.valid_moves` reads
too, so a macro and the frame's `Next:` line read the same facts the same way. The
macros (`harness.mcp_v2.macros`) and `chart` (`harness.mcp_v2.chart`) send only the call
it picks, and the `Next:` line on `/mcp/v2/` (`harness.mcp_v2.next_projection`) offers a
macro only when it picks a call the macro sends.

- `rank`: the stated rank whose `rank_by` is the one side (`rank_call`).
- `growth`: the stated growth whose `entity_by` is the side alone, or the stated growth
  whatever its `entity_by` when no side is named; a `change` named keeps only stated
  growths of that change (`growth_call`). The engine states one growth, over every
  role holding more than one value.
- `aggregate`: a sum grouped by at most one side and the period (`sum_verdict`), which
  `sum_all` states with no side and the side's `sum_over` with one.
- `share_of`: a `share_of` with no key (`numerator_by`) sums each side into one total
  per period, pooling every role, which is the sum `sum_all` states (`share_verdict`).
  The facts state no `share_of` call of their own (`StatedCall.verb`), so `sum_all` is
  the fact read, over the frame being pooled.

`aggregate` and `share_of` sum across entities, so they also need facts stating the
values add up (one measure, no composed unit, rank positions or shares, and values
additive across entities) and checked.

The caller narrows only what a stated call leaves open: a window inside the stated
call's own, each bound a calendar year, with a bound left out taking the stated one and
a growth's first year before its last. A stated call with no window runs with none,
and a window named over it matches nothing. `place_level` filters the input to one
level of place, so the facts over the whole frame do not describe the call that runs:
with it, a stated `place_levels_mixed`, the refusal that level settles, is left to the
engine (`PickedCall.left_to_engine`) and the call runs with `place_level` added. Any
other stated refusal stands.

The refusals: `facts_unavailable` with no facts; `move_unstated` for no stated `rank` or
`growth` matching the choices, a caller window outside the stated one included;
`sum_unstated` for a sum over unchecked facts, facts leaving unknown whether the values
add up, or a grouping no fact states; `sum_not_additive` for values stated not to add
up; and a matching call's or sum's own stated code. `facts_unavailable`, `move_unstated`
and `sum_unstated` name the verb to call directly (`fix.op`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from common.move_facts import UNREAD_CODE, MoveFacts
from common.move_verdicts import (
    MOVE_UNSTATED,
    PLACE_LEVELS_MIXED,
    SUM_NOT_ADDITIVE,
    SUM_UNSTATED,
    TIME_PERIOD,
    CallVerdict,
    SumVerdict,
    growth_call,
    rank_call,
    share_verdict,
    sum_verdict,
)

type Verb = Literal["rank", "growth", "aggregate", "share_of"]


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
        facts: The move facts over the frame; for `share_of`, the frame whose sum is
            pooled. `None` when none can be read.
        verb: `rank`, `growth`, `aggregate` or `share_of`.
        sides: The role columns the call is over: one for `rank`, none or one for
            `growth` and `aggregate`. `share_of` pools every role and reads none.
        window_start: A calendar year narrowing the stated window's start.
        window_end: A calendar year narrowing the stated window's end.
        change: The `growth` change the caller asks for.
        place_level: The level of place the call keeps.
    """
    if facts is None:
        return facts_unavailable(verb)
    window = {"window_start": window_start, "window_end": window_end}
    if verb == "rank":
        verdict = rank_call(facts, rank_by=list(sides), place_level=place_level, **window)
        return _picked_call(
            verdict, verb=verb, side=sides[0] if sides else None, place_level=place_level
        )
    if verb == "growth":
        verdict = growth_call(
            facts,
            entity_by=list(sides) or None,
            change=change,
            place_level=place_level,
            **window,
        )
        return _picked_call(
            verdict, verb=verb, side=sides[0] if sides else None, place_level=place_level
        )
    if verb == "aggregate":
        grouping = [*sides, TIME_PERIOD]
        arguments: dict[str, Any] = {"aggregation": "sum", "group_by": grouping}
        summed = sum_verdict(facts, group_by=grouping)
    else:
        grouping, arguments, summed = [TIME_PERIOD], {}, share_verdict(facts)
    return _picked_sum(summed, arguments, verb=verb, grouping=grouping, place_level=place_level)


def facts_unavailable(verb: Verb) -> PickRefusal:
    """The refusal over a frame whose move facts cannot be read, naming `verb`."""
    return _unstated(
        "facts_unavailable",
        verb,
        "No move facts can be read for this frame, so no stated call can be picked.",
    )


def _picked_call(
    verdict: CallVerdict, *, verb: Verb, side: str | None, place_level: str | None
) -> PickedCall | PickRefusal:
    """The stated `rank` or `growth` `verdict` names, with `place_level` added, or the
    refusal."""
    over = f"{verb} over {side}" if side is not None else verb
    if verdict.arguments is not None:
        arguments: dict[str, Any] = dict(verdict.arguments)
        if place_level is not None:
            arguments["place_level"] = place_level
        return PickedCall(verb=verb, arguments=arguments, left_to_engine=verdict.code)
    if verdict.stated_window is not None:
        bounds = verdict.stated_window
        span = f"{bounds['window_start']} to {bounds['window_end']}" if bounds else "no window"
        order = " with its first year before its last" if verb == "growth" else ""
        return PickRefusal(
            code=MOVE_UNSTATED,
            message=(
                f"The {over} the frame's facts state runs over {span}, and the window named "
                f"is not inside it{order}. Name calendar years inside it{order}, leave the "
                f"window out, or call {verb} directly."
            ),
            fix={"op": verb, **bounds},
        )
    if verdict.code == MOVE_UNSTATED:
        return _unstated(MOVE_UNSTATED, verb, f"dfo-apis states no {over} for this frame.")
    return _stated_refusal(verdict.code or UNREAD_CODE, verb=verb, over=over)


def _picked_sum(
    verdict: SumVerdict,
    arguments: dict[str, Any],
    *,
    verb: Verb,
    grouping: Sequence[str],
    place_level: str | None,
) -> PickedCall | PickRefusal:
    """The sum `verdict` lets run, with `place_level` settling a stated
    `place_levels_mixed`, or the refusal."""
    code = verdict.code
    if code == SUM_NOT_ADDITIVE:
        return PickRefusal(code=code, message=verdict.reason or code)
    if code in (SUM_UNSTATED, UNREAD_CODE) or not verdict.checked:
        return _unstated(SUM_UNSTATED, verb, verdict.reason or SUM_UNSTATED)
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
