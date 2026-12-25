"""The years each answer of a draft holds where its steps bring reads of different years together.

The drafts are generated: two or three reads, each counting its latest years, running over its
reading's own years, or fixed since no reading serves it, under each step over two results.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
from harness.agents.planner.carried import lower_settling
from harness.agents.planner.draft.lower import lower, lowered
from harness.agents.planner.draft.lower_ops import requirement_inputs
from harness.agents.planner.draft.model import (
    Ask,
    Draft,
    DraftError,
    Party,
    Problem,
    Reading,
    Readings,
    Step,
    inputs,
)
from harness.agents.planner.submit.chain import Proposal

_NEWEST = 2024
# What a read holds: a count of latest years, the first year of its reading, or fixed years.
_COUNTS = {"latest-3": 3, "latest-5": 5}
_STARTS = {"since-2000": 2000, "since-2022": 2022, "newest-alone": None}
_FIXED = "fixed"
_KINDS = (*_COUNTS, *_STARTS, _FIXED)
_OPS: dict[str, dict[str, Any]] = {
    "share_of": {"op": "share_of", "how": "ratio", "over": "none"},
    "compare": {"op": "compare", "how": "difference"},
    "join": {"op": "join"},
}
_SECOND = {"share_of": "per", "compare": "with", "join": "with"}


@dataclass(frozen=True)
class _Shape:
    """One generated draft: each read's kind, whether an ask is answered from it and the
    newest year of its source, the steps' op, which sides are summed, and, over three reads,
    whether the step over the first two answers an ask."""

    kinds: tuple[str, ...]
    alone: tuple[bool, ...]
    newest: tuple[int, ...]
    op: str
    summed: int
    inner_asked: bool

    def readings(self) -> Readings:
        readings = {}
        for index, (kind, newest) in enumerate(zip(self.kinds, self.newest, strict=True)):
            if kind == _FIXED:
                continue
            start = _STARTS.get(kind, 2000) or newest
            readings[_spec(index)] = Reading(
                spec_id=_spec(index),
                text=f"series {index}",
                window=(start, newest),
                open_end=index % 2 == 0,
                parties=_PARTIES,
            )
        asks = tuple(Ask(text=f"ask {n}") for n in range(len(self.kinds) + 2))
        return Readings(question="q", asks=asks, readings=readings)

    def draft(self) -> Draft:
        steps: list[dict[str, Any]] = []
        for index, (kind, alone, newest) in enumerate(
            zip(self.kinds, self.alone, self.newest, strict=True)
        ):
            read: dict[str, Any] = {"id": f"r{index}", "op": "read", "ask": [index] * alone}
            if kind == _FIXED:
                who = [party.model_dump() for party in _PARTIES]
                read |= {"measure": "people", "who": who, "from": "2000", "to": str(newest)}
            else:
                read |= {"spec": _spec(index)}
            steps.append(read | ({"last": _COUNTS[kind]} if kind in _COUNTS else {}))
        sides = []
        for index in range(len(self.kinds)):
            sides.append(f"r{index}")
            if index < self.summed:
                sides[-1] = f"s{index}"
                steps.append(
                    {"id": f"s{index}", "op": "aggregate", "of": f"r{index}", "over": "years"}
                )
        left, asks = sides[0], len(self.kinds)
        for index, side in enumerate(sides[1:], 1):
            last = index == len(sides) - 1
            pair = {"id": f"p{index}", "of": left, _SECOND[self.op]: side, **_OPS[self.op]}
            asked = [asks + 1] if last else [asks] * self.inner_asked
            steps.append(pair | {"ask": asked})
            left = f"p{index}"
        return Draft.model_validate({"steps": steps})


_PARTIES = (Party(name="Kenya", role="recipient"), Party(name="United States", role="donor"))


def _spec(index: int) -> str:
    return f"spec_{index:032d}"


def _shapes(reads: int) -> Iterator[_Shape]:
    newest = [(_NEWEST,) * reads]
    newest += [
        tuple(_NEWEST - (index == early) for index in range(reads)) for early in range(reads)
    ]
    for kinds, alone, ends, op, summed, inner in itertools.product(
        itertools.product(_KINDS, repeat=reads),
        itertools.product((False, True), repeat=reads),
        newest,
        _OPS,
        (0, 1, reads),
        (False, True) if reads > 2 else (False,),
    ):
        yield _Shape(kinds, alone, ends, op, summed, inner)


def _years_of(proposal: Proposal, ask: int) -> set[tuple[str, int, int]]:
    """The measure, first and last year of each read the answer to `ask` rests on, as the
    filters after it keep them."""
    by_id = {r["id"]: r for r in proposal.evidence_requirements}
    [answer] = [answer for answer in proposal.answered if answer["ask"] == ask]
    found = set()

    def follow(requirement_id: str, kept: tuple[int, int] | None) -> None:
        requirement = by_id[requirement_id]
        if requirement["kind"] == "dataset":
            years = kept or (requirement["period"]["start"], requirement["period"]["end"])
            found.add((requirement["measure"], *years))
            return
        if requirement["kind"] == "filter":
            bounds = {p["op"]: p["year"] for p in requirement["predicates"]}
            kept = (bounds["gte"], bounds["lte"])
        elif requirement["kind"] != "aggregate":
            kept = None
        for ref in requirement_inputs(requirement):
            follow(ref, kept)

    [output] = answer["outputs"]
    follow(output, None)
    return found


def _expected(shape: _Shape, reads: Sequence[int]) -> set[tuple[str, int, int]]:
    """The years an answer over `reads` holds of each, by what the draft states and the
    problems say: its own; the count of the read beside it, to the newest year they share;
    or, beside a fixed read, as many fixed years to the last year they share."""
    shared = min(shape.newest[index] for index in reads)
    counts = {
        index: _COUNTS[shape.kinds[index]] for index in reads if shape.kinds[index] in _COUNTS
    }
    fixed = any(shape.kinds[index] == _FIXED for index in reads)
    found = set()
    for index in reads:
        kind, name = shape.kinds[index], f"series {index}"
        last = counts.get(index)
        if last is None and counts and not fixed:
            # The first pairing step with a count under it gives its largest.
            under = [i for i in counts if i <= max(index, 1)] or list(counts)
            last = max(counts[i] for i in under)
        if last is not None:
            found.add((name, shared - last + 1, shared))
        elif kind == _FIXED:
            found.add(("people", 2000, shape.newest[index]))
        else:
            start = _STARTS[kind] or shape.newest[index]
            found.add((name, start, shape.newest[index]))
    return found


def _taken(draft: Draft, problems: Sequence[Problem]) -> Draft:
    """`draft` with every fix of `problems` taken in order, each step after those it reads."""
    steps = {step.id: step for step in draft.steps}
    for problem in problems:
        steps |= {str(fix["id"]): Step.model_validate(fix) for fix in problem.fix}
    placed: dict[str, Step] = {}

    def place(step: Step) -> None:
        for ref in inputs(step):
            place(steps[ref])
        placed.setdefault(step.id, step)

    for step in steps.values():
        place(step)
    return draft.model_copy(update={"steps": tuple(placed.values())})


def _fault(shape: _Shape) -> str | None:
    """What is wrong with how the draft of `shape` is lowered, `None` where nothing is."""
    draft, readings = shape.draft(), shape.readings()
    found, settled, left = lower_settling(draft, readings)
    if settled or left != draft:
        return f"the server changed the program: {settled}"
    if isinstance(found, list):
        try:
            lowered(draft, readings)
        except DraftError as exc:
            problems = exc.problems
        if any(p.code != "last_not_shared" or not p.fix for p in problems):
            return f"other problems: {problems}"
        try:
            proposal = lower(_taken(draft, problems), readings)
        except DraftError as exc:
            return f"a second round: {exc}"
    else:
        proposal = found.proposal
    reads = len(shape.kinds)
    answers = {index: [index] for index in range(reads) if shape.alone[index]}
    answers[reads + 1] = list(range(reads))
    if shape.inner_asked:
        answers[reads] = [0, 1]
    for ask, rests_on in answers.items():
        held, expected = _years_of(proposal, ask), _expected(shape, rests_on)
        if held != expected:
            return f"ask {ask} holds {sorted(held)}, not {sorted(expected)}"
    return None


@pytest.mark.parametrize(("reads", "stride", "covered"), [(2, 1, 3888), (3, 5, 24884)])
def test_one_round_of_fixes_gives_each_answer_the_years_it_states(
    reads: int, stride: int, covered: int
) -> None:
    """Taking every fix a draft is offered lowers it, and each ask then holds the years its own
    reads state, counted from the newest year those reads share. The server changes nothing in
    the program.

    Over three reads every fifth draft is taken, for time: five divides no number of values, so
    each value meets every other."""
    shapes = list(itertools.islice(_shapes(reads), 0, None, stride))
    faults = [(shape, fault) for shape in shapes if (fault := _fault(shape)) is not None]

    assert len(shapes) == covered
    assert not faults, f"{len(faults)} of {len(shapes)}, the first: {faults[:3]}"
