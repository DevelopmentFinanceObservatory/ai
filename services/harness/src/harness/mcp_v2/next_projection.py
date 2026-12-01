"""The `Next:` line on `/mcp/v2/`: a frame's moves offered as `run_steps` operations.

A child's result carries the moves its frame admits under `common.next_moves.MOVES_META_KEY`,
keyed by analysis verb (`common.next_moves.valid_moves`). `v2_moves` offers each as the
`/mcp/v2/` operation that runs it:

- `rank` as `top_n`, its stated `rank_by` column as `by` and its `limit` as `n`;
- `growth` as `change_over` when exactly one role of the frame holds more than one value
  and the stated call groups by it (`by`), otherwise as `growth` with the stated arguments;
- `aggregate`, the sums, as `total_by`;
- `write_component` as `chart`;
- `compare`, `share_of` and `filter` under their own names.

A move is offered as its macro only when the macro runs a call over the frame: the
stated call the macro picks from the same facts (`harness.mcp_v2.stated.choose`)
runs as the macro would send it. A complete call renders as a ready `run_steps` step,
`{"op":…,"args":{…}}`, so a model pastes it into a plan with an `id`, and is offered as
its macro only when the call the macro picks is the call the move states, so the step
runs that call. A named move is offered as its macro only when the macro, given some
side, picks a call that runs: `total_by` over no side or one role, `top_n` over one
role or the one column a stated rank names, `change_over` over the one plural role. A move whose macro picks none is offered under its own
verb, `aggregate`, `rank` or `growth`, which states what it computes when called.
Each complete call is checked as a one-step plan (`validate_plan`) before it is
offered; one that fails is dropped with one warning and its operation is named in its
place. A call whose arguments the operation cannot state, such as a rank over two
columns, is named too. Named operations follow the complete calls in the order
`valid_moves` names verbs (`_NAMED_ORDER`).

Jev reads each move by its analysis verb, so its question about `top_n` is the question
about `rank`. `get_data`'s line renders through `harness.next_line.NextLine` with
`v2_offer`, and `run_steps` renders one line per returned frame through `step_line`, so
Jev runs once per returned frame.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

from common.move_facts import MoveFacts
from common.next_moves import FrameMoves, Move

from harness.mcp_v2.catalogue import CHART, Catalogue
from harness.mcp_v2.stated import (
    PickedCall,
    PickRefusal,
    Verb,
    choose,
    facts_unavailable,
    menu,
)
from harness.mcp_v2.steps import RUN_STEPS, CatalogueSource, StepLine, validate_plan
from harness.next_line import Offer, offered_line

logger = logging.getLogger(__name__)

# The parent's name in the `next_line` log.
SURFACE = "v2"
# The id a complete call is checked under as a one-step plan.
_CHECK_ID = "next"

# The `/mcp/v2/` operation each other verb is offered as. `rank`, `growth` and
# `aggregate` are offered as their macro or under their own name (`_projected`).
_V2_OP = {
    "write_component": CHART,
    "compare": "compare",
    "share_of": "share_of",
    "filter": "filter",
}
# The arguments of a stated `rank` that `top_n` restates.
_RANK_ARGUMENTS = frozenset(
    {"frame_ref", "rank_by", "aggregation", "window_start", "window_end", "limit"}
)
# The arguments of a stated `growth` that `change_over` restates.
_GROWTH_ARGUMENTS = frozenset({"frame_ref", "window_start", "window_end", "entity_by", "change"})
_WINDOW = ("window_start", "window_end")
# The macro each analysis verb with one is offered as, where the macro runs a call.
_MACRO: dict[Verb, str] = {"rank": "top_n", "growth": "change_over", "aggregate": "total_by"}
# The order named operations follow, by verb: the order `valid_moves` names them in.
_NAMED_ORDER = ("aggregate", "compare", "growth", "rank", "share_of", "filter", "write_component")


@dataclass(frozen=True)
class ReadyStep(Move):
    """A move offered on `/mcp/v2/`: a complete call renders as the `run_steps` step
    `{"op":…,"args":{…}}` in compact JSON, a named move as its operation's name."""

    @override
    def render(self) -> str:
        if self.arguments is None:
            return self.label
        step = {"op": self.label, "args": dict(self.arguments)}
        return json.dumps(step, separators=(",", ":"), ensure_ascii=False)


def v2_moves(carried: FrameMoves, *, catalogue: Catalogue) -> tuple[Move, ...]:
    """The moves `carried` holds, offered as `/mcp/v2/` operations: the complete calls that pass
    as a one-step plan, in the order given, then every other operation by name."""
    complete: list[Move] = []
    named: dict[str, Move] = {}
    for move in carried.offered():
        projected = _projected(move, carried.facts, catalogue=catalogue)
        if projected is None:
            continue
        op, arguments = projected
        if arguments is not None:
            problems = _plan_problems(op, arguments, catalogue=catalogue)
            if not problems:
                complete.append(ReadyStep(move.verb, arguments, name=op))
                continue
            logger.warning(
                "a stated %s call fails as a %s step (%s); named",
                move.verb,
                op,
                problems[0]["path"],
            )
        named.setdefault(move.verb, ReadyStep(move.verb, name=op))
    return (*complete, *(named[verb] for verb in _NAMED_ORDER if verb in named))


def v2_offer(catalogue: CatalogueSource) -> Offer:
    """The `Offer` of `/mcp/v2/`: `v2_moves` over its catalogue
    (`harness.mcp_v2.catalogue`)."""

    async def offer(carried: FrameMoves) -> Sequence[Move]:
        return v2_moves(carried, catalogue=await catalogue())

    return offer


def step_line(catalogue: CatalogueSource) -> StepLine:
    """The `Next:` line `run_steps` ends a returned frame's digest with: the line
    `NextLine` renders for `get_data`, offered by `v2_offer`."""
    offer = v2_offer(catalogue)

    async def line(meta: Mapping[str, Any] | None, goal: object, body: str) -> str | None:
        return await offered_line(
            meta, offer=offer, goal=goal, body=body, tool=RUN_STEPS, surface=SURFACE
        )

    return line


def _projected(
    move: Move, facts: MoveFacts | None, *, catalogue: Catalogue
) -> tuple[str, dict[str, Any] | None] | None:
    """The `/mcp/v2/` operation `move` is offered as, with its arguments when it can be
    stated as a call of it; `None` for an operation `/mcp/v2/` does not run."""
    arguments = None if move.arguments is None else dict(move.arguments)
    if move.verb == "rank":
        top_n = None if arguments is None else _top_n(arguments, facts)
        return ("top_n", top_n) if top_n is not None else _named("rank", facts, catalogue=catalogue)
    if move.verb == "growth":
        return _growth(arguments, facts, catalogue=catalogue)
    if move.verb == "aggregate":
        return _named("aggregate", facts, catalogue=catalogue)
    op = _V2_OP.get(move.verb)
    return None if op is None or op not in catalogue.ops else (op, arguments)


def _growth(
    arguments: dict[str, Any] | None, facts: MoveFacts | None, *, catalogue: Catalogue
) -> tuple[str, dict[str, Any] | None]:
    """A `growth` move offered as `change_over` over the one plural role, its stated
    call restated, or named when its macro runs; otherwise as `growth`."""
    if arguments is None:
        return _named("growth", facts, catalogue=catalogue)
    by = _one_plural_role(facts)
    if by is not None and (change_over := _change_over(arguments, by, facts)) is not None:
        return "change_over", change_over
    return "growth", arguments


def _named(verb: Verb, facts: MoveFacts | None, *, catalogue: Catalogue) -> tuple[str, None]:
    """The operation a move of `verb` offered by name is offered as: its macro when the
    macro picks a call that runs over some side it takes (`_macro_runs`), else `verb`."""
    macro = _MACRO[verb]
    if macro in catalogue.ops and _macro_runs(verb, facts):
        return macro, None
    return verb, None


def _macro_runs(verb: Verb, facts: MoveFacts | None) -> bool:
    """Whether the macro of `verb` picks a call that runs over the frame `facts`
    describe, over a side it takes: `total_by` over no side or one role, `top_n` over
    one role or the one column a stated rank names, and `change_over` over the one role
    holding more than one value."""
    if facts is None:
        return False
    roles = [role.column for role in facts.roles or ()]
    if verb == "aggregate":
        sides: list[list[str]] = [[], *([column] for column in roles)]
    elif verb == "rank":
        stated = [entry.columns for entry in menu(facts).entries if entry.verb == "rank"]
        sides = [*([column] for column in roles), *(list(c) for c in stated if c and len(c) == 1)]
    else:
        by = _one_plural_role(facts)
        sides = [] if by is None else [[by]]
    return any(_runs(_choose(facts, verb=verb, sides=side)) for side in sides)


def _choose(
    facts: MoveFacts | None, *, verb: Verb, sides: Sequence[str] = (), **choices: Any
) -> PickedCall | PickRefusal:
    """The call `choose` selects over the frame `facts` describe, `sides` as its `by`
    words, or the refusal."""
    if facts is None:
        return facts_unavailable(verb)
    return choose(menu(facts), verb=verb, by=sides, **choices)


def _runs(picked: PickedCall | PickRefusal) -> bool:
    return isinstance(picked, PickedCall) and picked.left_to_engine is None


def _top_n(rank: Mapping[str, Any], facts: MoveFacts | None) -> dict[str, Any] | None:
    """The `top_n` call restating the stated `rank`: its one ranked column as `by`, its
    `limit` as `n`, and its window. `None` when the call ranks other than one column,
    holds an argument `top_n` does not state, or is not the rank `top_n` picks from
    `facts` (`_picks`)."""
    rank_by = rank.get("rank_by")
    columns = [rank_by] if isinstance(rank_by, str) else rank_by
    if not rank.keys() <= _RANK_ARGUMENTS or not isinstance(columns, list) or len(columns) != 1:
        return None
    top_n: dict[str, Any] = {"frame_ref": rank["frame_ref"], "by": columns[0]}
    if "limit" in rank:
        top_n["n"] = rank["limit"]
    top_n.update({key: rank[key] for key in _WINDOW if key in rank})
    picked = _choose(facts, verb="rank", sides=columns, **_window(top_n))
    return top_n if _picks(picked, rank, verb="rank") else None


def _change_over(
    growth: Mapping[str, Any], by: str, facts: MoveFacts | None
) -> dict[str, Any] | None:
    """The `change_over` call restating the stated `growth` grouped by `by` alone, or
    `None` when it groups otherwise, holds an argument `change_over` does not state, or
    is not the growth `change_over` picks from `facts` (`_picks`)."""
    if not growth.keys() <= _GROWTH_ARGUMENTS or growth.get("entity_by") != [by]:
        return None
    change_over: dict[str, Any] = {
        key: growth[key] for key in ("frame_ref", *_WINDOW) if key in growth
    }
    change_over["by"] = by
    if "change" in growth:
        change_over["change"] = growth["change"]
    picked = _choose(
        facts,
        verb="growth",
        sides=[by],
        change=change_over.get("change"),
        **_window(change_over),
    )
    return change_over if _picks(picked, growth, verb="growth") else None


def _window(step: Mapping[str, Any]) -> dict[str, Any]:
    return {key: step[key] for key in _WINDOW if key in step}


def _picks(picked: PickedCall | PickRefusal, call: Mapping[str, Any], *, verb: Verb) -> bool:
    """Whether `picked` is the stated `verb` call `call` states, its frame and `limit`
    aside: the call the macro sends for the step that restates `call`."""
    stated = {key: value for key, value in call.items() if key not in ("frame_ref", "limit")}
    return (
        isinstance(picked, PickedCall)
        and picked.verb == verb
        and picked.left_to_engine is None
        and picked.arguments == stated
    )


def _one_plural_role(facts: MoveFacts | None) -> str | None:
    """The column of the one role holding more than one value, `None` when the roles are
    unknown or not exactly one holds several."""
    if facts is None or facts.roles is None:
        return None
    plural = [role.column for role in facts.roles if role.count > 1]
    return plural[0] if len(plural) == 1 else None


def _plan_problems(
    op: str, arguments: Mapping[str, Any], *, catalogue: Catalogue
) -> list[dict[str, Any]]:
    """The problems `validate_plan` finds in the one-step plan running `op` with
    `arguments`, read as JSON as a model pastes the step back."""
    step = json.loads(json.dumps({"id": _CHECK_ID, "op": op, "args": dict(arguments)}))
    _, problems = validate_plan({"steps": [step]}, catalogue=catalogue, ops=catalogue.ops)
    return problems
