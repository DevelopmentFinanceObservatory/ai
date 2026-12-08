"""The `Next:` line on `/mcp`: a frame's moves offered as `run_steps` operations.

A child's result carries the moves its frame admits under `common.mcp.meta_keys.MOVES_META_KEY`,
keyed by analysis verb (`common.moves.rules.valid_moves`). `offered_moves` offers each, over
the frame's move facts, as the operation that runs it: `rank`, `growth` and `aggregate` as their macros,
`top_n`, `change_over` and `total_by`, where the macro sends the call, otherwise under
their own verb; `write_component` as `chart`; and `compare`, `share_of` and `filter`
under their own names.

`restate` turns a stated call into the macro arguments that restate it. The projection
runs the macro's own expansion (`harness.public_mcp.tools.steps.macros.expand`) on exactly those
arguments and compares the call it returns with the stated one:

- A complete `rank` or `growth` renders as a ready `run_steps` step of its macro,
  `top_n(by="financingProvider", n=10)`, only when the expansion of the step's arguments is the move's
  own call, frame aside, and runs. Otherwise a complete `growth` is offered as a
  `growth` step with its stated arguments, and a `rank` is named.
- A named `rank`, `growth` or `aggregate` is offered under its macro's name only when
  some entry of that verb on the frame's menu (`harness.public_mcp.ops.stated.menu`) runs,
  restates, and expands to its own arguments, a rank's with the default `limit`.
  Otherwise it is named under its own verb, which states what it computes when called.

A call over other than one column, or one no column argument names, restates as no
macro. Each complete call is checked as a one-step plan (`validate_plan`) before it is
offered; one that fails is dropped with one warning and its operation is named in its
place. Named operations follow the complete calls in the order `valid_moves` names
verbs (`_NAMED_ORDER`).

The facts a line reads are the facts the macro it offers reads, through the macros' own
`FactsOf` (`harness.public_mcp.tools.steps.macros.stated_facts`), with `fetched_offer`. `get_data`'s
line renders through `harness.public_mcp.server.next_line.NextLine`, since the facts the mint
response
carried can differ from the file's. `run_steps` renders one line per returned frame
through `step_line`, once the plan has ended and outside its step facts
(`harness.public_mcp.tools.steps.run.step_facts`), so the line reads the facts dfo-apis states over
the frame, as a macro over it in a later call does, and never the facts the step's
result carried. The read starts when the frame's pair is known and runs beside the Jev
exchange; the line waits for it at most `FACTS_WAIT_S` from its start. Without facts,
from a read that fails, times out or finds none, every move is offered under its own
verb and no macro step is offered. Each line asks Jev once.

Jev reads each move by its analysis verb, so its question about `top_n` is the question
about `rank`. The facts change how a move is offered and never which verbs the line
names, so Jev ranks the moves while the facts are read.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

from common.apis.move_facts import MoveFacts
from common.moves.rules import FrameMoves, Move

from harness.public_mcp.catalogue import CHART, Catalogue, TopN
from harness.public_mcp.ops.stated import PickedCall, StatedEntry, columns_of, menu
from harness.public_mcp.server.next_line import Offer, Projecting, offered_line
from harness.public_mcp.tools.steps.macros import expand
from harness.public_mcp.tools.steps.run import CatalogueSource, FactsOf, StepLine, plan_reads
from harness.public_mcp.tools.steps.validate import RUN_STEPS, validate_plan

logger = logging.getLogger(__name__)

# The id a complete call is checked under as a one-step plan.
_CHECK_ID = "next"
# The longest `get_data`'s line waits for the frame's move facts, from the read's start.
FACTS_WAIT_S = 1.0

# The operation each other verb is offered as. `rank`, `growth` and
# `aggregate` are offered as their macro or under their own name (`_offered`).
_OFFERED_OP = {
    "write_component": CHART,
    "compare": "compare",
    "share_of": "share_of",
    "filter": "filter",
}
_WINDOW = ("window_start", "window_end")
# The macro each analysis verb with one is offered as, where the macro sends its call.
_MACRO: dict[str, str] = {"rank": "top_n", "growth": "change_over", "aggregate": "total_by"}
# The `limit` `top_n` sends when its step names no `n`.
_TOP_N_LIMIT = TopN.model_fields["n"].default
# The order named operations follow, by verb: the order `valid_moves` names them in.
_NAMED_ORDER = ("aggregate", "compare", "growth", "rank", "share_of", "filter", "write_component")


@dataclass(frozen=True)
class ReadyStep(Move):
    """A move offered on `/mcp`: a complete call renders as its operation and arguments,
    `top_n(by="financingProvider", n=10)`, each value compact JSON and the frame left
    out, since the result's frame line names it once; a named move renders as its
    operation's name. The arguments, frame included, are what `_plan_problems` checks."""

    @override
    def render(self) -> str:
        if self.arguments is None:
            return self.label
        shown = {key: value for key, value in self.arguments.items() if key != "frame_ref"}
        return Move(self.verb, shown, name=self.label).render()


def offered_moves(
    carried: FrameMoves, *, facts: MoveFacts | None, catalogue: Catalogue
) -> tuple[Move, ...]:
    """The moves `carried` holds, offered as `run_steps` operations over the frame's move
    `facts`: the complete calls that pass as a one-step plan, in the order given, then
    every other operation by name. A macro is offered only as `facts` let it run."""
    complete: list[Move] = []
    named: dict[str, Move] = {}
    for move in carried.offered():
        projected = _offered(move, facts, catalogue=catalogue)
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
                problems[0]["field"],
            )
        named.setdefault(move.verb, ReadyStep(move.verb, name=op))
    return (*complete, *(named[verb] for verb in _NAMED_ORDER if verb in named))


def fetched_offer(catalogue: CatalogueSource, *, facts_of: FactsOf) -> Offer:
    """The `Offer` of a frame whose facts `facts_of` reads: Jev ranks `offered_moves`
    without facts while the frame's facts are read, and the line offers `offered_moves`
    over what the read returns (`harness.public_mcp.server.next_line.Projecting`)."""

    async def offer(carried: FrameMoves) -> Projecting:
        listed = await catalogue()
        frame = carried.frame_ref.model_dump(mode="json")

        async def projected() -> Sequence[Move]:
            facts = await _facts_within(facts_of, frame)
            return offered_moves(carried, facts=facts, catalogue=listed)

        return Projecting(
            asked=offered_moves(carried, facts=None, catalogue=listed),
            projected=asyncio.create_task(projected()),
        )

    return offer


async def _facts_within(facts_of: FactsOf, frame: Mapping[str, str]) -> MoveFacts | None:
    """The move facts `facts_of` reads over `frame` within `FACTS_WAIT_S`, `None` with
    one warning when the read fails or runs past it."""
    try:
        async with asyncio.timeout(FACTS_WAIT_S):
            read = await facts_of(frame)
    except Exception as exc:
        logger.warning(
            "move facts of %s/%s unread for the line: %s",
            frame.get("spec_id"),
            frame.get("content_version"),
            type(exc).__name__,
        )
        return None
    # A frame whose record read refuses offers the moves a frame of no facts does.
    return read if isinstance(read, MoveFacts) else None


def step_line(catalogue: CatalogueSource, *, facts_of: FactsOf) -> StepLine:
    """The `Next:` line `run_steps` ends a returned frame's digest with:
    `fetched_offer` over the facts `facts_of` reads for the frame, once per frame and
    at most two at a time for the plan (`harness.public_mcp.tools.steps.run.plan_reads`). `run_steps` renders
    its lines once the plan has ended, outside the plan's step facts, so
    `harness.public_mcp.tools.steps.macros.stated_facts` reads the frame's facts from dfo-apis, the
    facts a macro over the frame in a later call reads."""
    offer = fetched_offer(catalogue, facts_of=plan_reads(facts_of))

    async def line(meta: Mapping[str, Any] | None, goal: object, body: str) -> str | None:
        return await offered_line(meta, offer=offer, goal=goal, body=body, tool=RUN_STEPS)

    return line


def restate(
    verb: str, arguments: Mapping[str, Any], columns: Sequence[str] | None
) -> tuple[str, dict[str, Any]] | None:
    """The macro and its arguments, frame aside, that restate the stated `verb` call
    with `arguments` over `columns`: a `rank` over one column as `top_n`, its `limit` as
    `n`; a `growth` over one column as `change_over`, its `change` kept; each with the
    window it states; and an `aggregate` sum as `total_by` over its columns. `None` for
    any other call, `columns` of `None` included."""
    if columns is None:
        return None
    if verb == "aggregate":
        return "total_by", {"by": list(columns)}
    if len(columns) != 1:
        return None
    window = {key: arguments[key] for key in _WINDOW if key in arguments}
    if verb == "rank":
        n = {"n": arguments["limit"]} if "limit" in arguments else {}
        return "top_n", {"by": columns[0], **n, **window}
    if verb == "growth":
        change = {"change": arguments["change"]} if "change" in arguments else {}
        return "change_over", {"by": columns[0], **change, **window}
    return None


def _offered(
    move: Move, facts: MoveFacts | None, *, catalogue: Catalogue
) -> tuple[str, dict[str, Any] | None] | None:
    """The operation `move` is offered as, with its arguments when it is offered as a
    call of it; `None` for an operation `run_steps` does not run."""
    if move.verb not in _MACRO:
        op = _OFFERED_OP.get(move.verb)
        if op is None or op not in catalogue.ops:
            return None
        return op, None if move.arguments is None else dict(move.arguments)
    if move.arguments is not None:
        step = _macro_step(move.verb, move.arguments, facts, catalogue=catalogue)
        if step is not None:
            return step
        if move.verb == "growth":
            return "growth", dict(move.arguments)
    return _named(move.verb, facts, catalogue=catalogue)


def _macro_step(
    verb: str, arguments: Mapping[str, Any], facts: MoveFacts | None, *, catalogue: Catalogue
) -> tuple[str, dict[str, Any]] | None:
    """The macro step that restates the complete call `arguments`, when the macro's
    expansion of that step sends the call; `None` otherwise."""
    restated = restate(verb, arguments, columns_of(verb, arguments))
    if restated is None or "frame_ref" not in arguments:
        return None
    op, macro_arguments = restated
    if op not in catalogue.ops:
        return None
    step = {"frame_ref": arguments["frame_ref"], **macro_arguments}
    call = {key: value for key, value in arguments.items() if key != "frame_ref"}
    return (op, step) if _sends(op, step, facts, call) else None


def _named(verb: str, facts: MoveFacts | None, *, catalogue: Catalogue) -> tuple[str, None]:
    """The operation a move of `verb` offered by name is offered as: its macro when some
    menu entry of `verb` runs and the macro sends it from its restated arguments, else
    `verb`."""
    macro = _MACRO[verb]
    if macro in catalogue.ops and facts is not None:
        entries = (e for e in menu(facts).entries if e.verb == verb and e.code is None)
        if any(_restates(entry, facts) for entry in entries):
            return macro, None
    return verb, None


def _restates(entry: StatedEntry, facts: MoveFacts) -> bool:
    """Whether the macro sends `entry`'s call, a rank's with the default `limit`, from
    the arguments that restate it."""
    restated = restate(entry.verb, entry.arguments, entry.columns)
    if restated is None:
        return False
    op, arguments = restated
    call = dict(entry.arguments)
    if op == "top_n":
        call.setdefault("limit", _TOP_N_LIMIT)
    return _sends(op, arguments, facts, call)


def _sends(
    op: str, arguments: Mapping[str, Any], facts: MoveFacts | None, call: Mapping[str, Any]
) -> bool:
    """Whether the macro `op` expands `arguments`, read as JSON as a model pastes them,
    to `call`, frame aside, with no stated refusal left to the engine."""
    pasted = json.loads(json.dumps(dict(arguments)))
    picked = expand(op, pasted, facts)
    return (
        isinstance(picked, PickedCall)
        and picked.left_to_engine is None
        and picked.arguments == call
    )


def _plan_problems(
    op: str, arguments: Mapping[str, Any], *, catalogue: Catalogue
) -> list[dict[str, Any]]:
    """The problems `validate_plan` finds in the one-step plan running `op` with
    `arguments`, read as JSON as a model pastes the step back."""
    step = json.loads(json.dumps({"id": _CHECK_ID, "op": op, "args": dict(arguments)}))
    _, problems = validate_plan({"steps": [step]}, catalogue=catalogue, ops=catalogue.ops)
    return problems
