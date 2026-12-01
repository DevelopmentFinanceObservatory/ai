"""Whether a call runs over a frame, read from the move facts dfo-apis states over it.

One set of predicates reads `common.move_facts.MoveFacts` for every reader that decides
what runs: `common.next_moves.valid_moves`, which offers the moves of a frame's `Next:`
line, and `harness.mcp_v2.stated.pick_stated`, which picks the call a `run_steps`
macro or `chart` sends. Each answers for one call, so the two read the same facts.

- `sum_verdict`: an `aggregate` sum grouped by `group_by`.
- `share_verdict`: a `share_of` with no key, which pools every role into one total per
  period, the sum `sum_all` states.
- `rank_call`: the stated `rank` over `rank_by`, narrowed to a caller's window.
- `growth_call`: the stated `growth` over `entity_by`, of a named `change`, narrowed to
  a caller's window.

A sum runs when its values add up and the engine checked it. Values add up when the
frame holds one measure (`one_measure`: one StatVar in one unit with uniform facets),
no composed unit, no rank positions (`ordinal`), no shares (`dimensionless`), and
values stated additive across entities. A fact left unknown blocks the sum as one stated
against it does. Checked facts then state the sum's own code: `sum_all` for
`group_by=["time_period"]`, a role's `sum_over` for `group_by=[role, "time_period"]`,
and no code for any other grouping, which reads as `UNREAD_CODE`. A sum that leaves out
`time_period` over a frame of more than one period sums across periods, which no code
states; over at most one period it is the per-period sum. A sum no checked code
states, over values that add up, is unchecked (`SumVerdict.checked` false): nothing the
facts state refuses it, and nothing says it runs.

dfo-apis already folds most of the measure facts into the codes. At 183d7286b, the
revision `uv.lock` pins, `src/datasets_api/move_facts.py` states the facts through the
engine's `calls.move_facts`, which states `sum_all` and each `sum_over` as the refusal
`checked_call` gives that `aggregate` before it computes. That check refuses several
StatVars (`stat_var_unresolved`), several units (`unit_heterogeneous`), mixed facet
values (`facet_heterogeneous`) and a sum over a composed unit. It does not read
`ordinal`, `dimensionless` or `additive_across_entities`, which are stated beside the
codes. Unchecked facts state no code at all. The predicates read every measure fact
over checked and unchecked facts alike, so a frame's verdict does not depend on which
checks the codes hold.

A stated `rank` or `growth` runs when its code is `None`. A caller's `place_level`
filters the input to one level of place, so a stated `place_levels_mixed` is left to
the engine (`CallVerdict.code`). A caller's window narrows the stated one: each bound a
calendar year inside the stated window, a bound left out taking the stated one, and a
growth's first year before its last. A stated call with no window runs with none, and a
window named over it matches nothing.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import JsonValue

from common.move_facts import UNREAD_CODE, MoveFacts, StatedCall

TIME_PERIOD = "time_period"
WINDOW = ("window_start", "window_end")
# Why a sum does not run, when no stated code says: the facts leave whether the values
# add up unknown, or state that they do not.
SUM_UNSTATED = "sum_unstated"
SUM_NOT_ADDITIVE = "sum_not_additive"
# Why no stated `rank` or `growth` runs, when none matches the caller's choices.
MOVE_UNSTATED = "move_unstated"
# The stated refusal a `place_level` filter can settle.
PLACE_LEVELS_MIXED = "place_levels_mixed"

_YEAR = re.compile(r"[0-9]{4}")
_UNSTATED_MEASURE = (
    "dfo-apis states no fact on whether this frame holds one measure whose values add up."
)


@dataclass(frozen=True, kw_only=True)
class SumVerdict:
    """Whether an `aggregate` sum runs over a frame.

    Attributes:
        code: Why the sum does not run: a code the facts state, `UNREAD_CODE`,
            `SUM_UNSTATED` or `SUM_NOT_ADDITIVE`. `None` when nothing the facts state
            refuses it.
        checked: Whether a code the engine checked states the verdict. A sum the facts
            do not refuse runs only when it is checked.
        reason: Why the sum does not run or is unchecked, as one sentence; `None` when
            it runs.
    """

    code: str | None
    checked: bool
    reason: str | None = None

    @property
    def runs(self) -> bool:
        """Whether the engine checked the sum and it runs."""
        return self.code is None and self.checked

    @property
    def admitted(self) -> bool:
        """Whether nothing the facts state refuses the sum, checked or not."""
        return self.code is None


@dataclass(frozen=True, kw_only=True)
class CallVerdict:
    """Whether a stated `rank` or `growth` runs for a caller's choices.

    Attributes:
        arguments: Every argument of the stated call but the frame, its window narrowed
            to the caller's; `None` when no stated call runs.
        code: With `arguments`, the stated refusal the caller's `place_level` leaves to
            the engine, `None` when the call runs. Without, why none runs:
            `MOVE_UNSTATED`, or the code of the first stated call matching the choices.
        stated_window: For `MOVE_UNSTATED` over a caller's window outside the matching
            stated call's, that call's window bounds, empty when it states none; `None`
            otherwise.
    """

    arguments: dict[str, JsonValue] | None
    code: str | None
    stated_window: dict[str, JsonValue] | None = None

    @property
    def runs(self) -> bool:
        """Whether a stated call runs as the caller asks, with nothing left to the
        engine."""
        return self.arguments is not None and self.code is None


def one_measure(facts: MoveFacts) -> bool:
    """Whether the frame holds one StatVar in one unit with uniform facets."""
    return facts.units == 1 and facts.stat_vars == 1 and facts.facets_uniform is True


def sum_verdict(facts: MoveFacts, *, group_by: Sequence[str]) -> SumVerdict:
    """Whether `aggregate` with `aggregation="sum"` and `group_by` runs over the frame
    `facts` describe."""
    if (refused := _values_refusal(facts)) is not None:
        return refused
    grouping = list(group_by)
    if TIME_PERIOD not in grouping:
        if facts.periods.count is not None and facts.periods.count > 1:
            return SumVerdict(
                code=None,
                checked=False,
                reason="dfo-apis states no check of a sum across periods over this frame.",
            )
        grouping.append(TIME_PERIOD)
    if facts.checked is not True:
        return SumVerdict(
            code=None,
            checked=False,
            reason="dfo-apis did not check which sums run over this frame.",
        )
    code = _sum_code(facts, [column for column in grouping if column != TIME_PERIOD])
    if code is None:
        return SumVerdict(code=None, checked=True)
    if code == UNREAD_CODE:
        reason = (
            f"dfo-apis states no fact on whether a sum grouped by {', '.join(grouping)} "
            "runs over this frame."
        )
    else:
        reason = f"dfo-apis states that the sum grouped by {', '.join(grouping)} refuses {code}."
    return SumVerdict(code=code, checked=True, reason=reason)


def share_verdict(facts: MoveFacts) -> SumVerdict:
    """Whether a `share_of` with no key runs over the frame `facts` describe: the sum
    that pools every role into one total per period, which `sum_all` states."""
    return sum_verdict(facts, group_by=[TIME_PERIOD])


def rank_call(
    facts: MoveFacts,
    *,
    rank_by: Sequence[str],
    window_start: object = None,
    window_end: object = None,
    place_level: str | None = None,
) -> CallVerdict:
    """The stated `rank` whose `rank_by` is `rank_by`, in order, narrowed to the
    caller's window, and whether it runs."""
    calls = [
        call
        for call in facts.stated_calls
        if call.verb == "rank" and columns_of(call) == list(rank_by)
    ]
    return _pick(calls, window=(window_start, window_end), place_level=place_level, strict=False)


def growth_call(
    facts: MoveFacts,
    *,
    entity_by: Sequence[str] | None,
    change: str | None = None,
    window_start: object = None,
    window_end: object = None,
    place_level: str | None = None,
) -> CallVerdict:
    """The stated `growth` whose `entity_by` is `entity_by`, any when `None`, of
    `change` when named, narrowed to the caller's window, and whether it runs."""
    calls = [
        call
        for call in facts.stated_calls
        if call.verb == "growth"
        and (entity_by is None or columns_of(call) == list(entity_by))
        and (change is None or call.arguments.get("change") == change)
    ]
    return _pick(calls, window=(window_start, window_end), place_level=place_level, strict=True)


def columns_of(call: StatedCall) -> list[str] | None:
    """The columns a stated call is over: a rank's `rank_by` and a growth's `entity_by`,
    one column or a list of them; `None` for any other value."""
    stated = call.arguments.get("rank_by" if call.verb == "rank" else "entity_by")
    columns = [stated] if isinstance(stated, str) else stated
    if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
        return None
    return [str(column) for column in columns]


def calendar_year(bound: object) -> int | None:
    """`bound` as a calendar year, `None` for anything else, such as a year relative to
    the latest, which the facts cannot place."""
    if isinstance(bound, int) and not isinstance(bound, bool):
        return bound
    if isinstance(bound, str) and _YEAR.fullmatch(bound):
        return int(bound)
    return None


def _values_refusal(facts: MoveFacts) -> SumVerdict | None:
    """The verdict of a sum over values that do not add up, or whose facts leave it
    unknown; `None` when they add up."""
    if facts.additive_across_entities is None:
        return _refused(
            SUM_UNSTATED,
            "dfo-apis states no fact on whether this frame's values add up across entities.",
        )
    measure = (
        facts.stat_vars,
        facts.units,
        facts.facets_uniform,
        facts.composed_unit,
        facts.ordinal,
        facts.dimensionless,
    )
    unknown = any(fact is None for fact in measure)
    checks = (
        (
            facts.additive_across_entities is not True,
            "This frame's values do not add up across entities, such as rates or shares, "
            "so a total of them means nothing.",
        ),
        (unknown, None),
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
        if fails:
            if reason is None:
                return _refused(SUM_UNSTATED, _UNSTATED_MEASURE)
            return _refused(SUM_NOT_ADDITIVE, reason)
    return None


def _refused(code: str, reason: str) -> SumVerdict:
    return SumVerdict(code=code, checked=False, reason=reason)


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


def _pick(
    calls: Sequence[StatedCall],
    *,
    window: tuple[object, object],
    place_level: str | None,
    strict: bool,
) -> CallVerdict:
    """The first of the matching stated `calls` that runs, or that runs once
    `place_level` settles its stated refusal, narrowed to the caller's `window`; a
    `strict` window's first year comes before its last."""
    runnable = [
        call
        for call in calls
        if call.code is None or (place_level is not None and call.code == PLACE_LEVELS_MIXED)
    ]
    for call in sorted(runnable, key=lambda call: call.code is not None):
        narrowed = _narrowed(call.arguments, *window, strict=strict)
        if narrowed is not None:
            return CallVerdict(arguments={**call.arguments, **narrowed}, code=call.code)
    if runnable:
        stated = runnable[0].arguments
        bounds = {key: stated[key] for key in WINDOW if key in stated}
        return CallVerdict(arguments=None, code=MOVE_UNSTATED, stated_window=bounds)
    if calls:
        return CallVerdict(arguments=None, code=calls[0].code or UNREAD_CODE)
    return CallVerdict(arguments=None, code=MOVE_UNSTATED)


def _narrowed(
    stated: Mapping[str, JsonValue], start: object, end: object, *, strict: bool
) -> dict[str, JsonValue] | None:
    """The window the call runs over: the stated one, or the caller's inside it, a bound
    left out taking the stated one. `None` when the caller's window is not inside it,
    the stated call has none to narrow, or, `strict`, its first year is not before its
    last."""
    if start is None and end is None:
        return {key: stated[key] for key in WINDOW if key in stated}
    if not all(key in stated for key in WINDOW):
        return None
    low, high = calendar_year(stated["window_start"]), calendar_year(stated["window_end"])
    first = low if start is None else calendar_year(start)
    last = high if end is None else calendar_year(end)
    if low is None or high is None or first is None or last is None:
        return None
    if not low <= first <= last <= high or (strict and first == last):
        return None
    return {"window_start": str(first), "window_end": str(last)}
