"""Gives the reads two-sided steps bring together one count of latest years.

A step over two results matches them on their years. Where one side reads its latest years
(`Step.last`) and the other does not, the first year of one moves with the data and the
other's stays, so admission refuses the step. The count is settled on the draft before it
is lowered, where the read to change is known.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harness.agents.planner.draft.lower_reads import counted_last
from harness.agents.planner.draft.model import (
    THRESHOLD,
    Draft,
    Op,
    Problem,
    Reading,
    Readings,
    Step,
    inputs,
    year_of,
)

_TWO_SIDED = (Op.SHARE_OF, Op.COMPARE, Op.JOIN)


def with_paired_years(draft: Draft, readings: Readings) -> tuple[Draft, list[Problem]]:
    """`draft` with each read that a two-sided step pairs with a read of its latest years
    counting as many, and a problem for each such read, whose fix is the read as changed.

    A read that states no years and that only such steps read takes the count from the
    server (`last_shared`). One that states years of its own, or that the user also sees
    with no such step between, is the model's to settle (`last_not_shared`), as is the
    counted read where the other has no reading, since that one's years are fixed.
    """
    steps = {step.id: step for step in draft.steps}
    held = {
        step.id: readings.readings.get(str(step.spec)) for step in draft.steps if step.op is Op.READ
    }
    lasts = {
        read: last
        for read, reading in held.items()
        if reading is not None and (last := counted_last(steps[read], reading)) is not None
    }
    # The step and the counted read each read is paired by, and the steps that pair one.
    given: dict[str, tuple[str, str]] = {}
    fixed: dict[str, tuple[str, str]] = {}
    pairing: set[str] = set()
    while True:
        before = len(lasts), len(pairing)
        for step in draft.steps:
            reads = _reads(steps, step) if step.op in _TWO_SIDED else []
            counted = [read for read in reads if read in lasts]
            if not counted:
                continue
            pairing.add(step.id)
            for read in reads:
                if read in lasts:
                    continue
                reading = held[read]
                if reading is None or reading.window is None:
                    fixed.setdefault(counted[0], (step.id, read))
                    continue
                given[read] = (step.id, counted[0])
                lasts[read] = min(lasts[other] for other in counted)
        if before == (len(lasts), len(pairing)):
            break
    consumers: dict[str, list[str]] = {}
    for step in draft.steps:
        for ref in dict.fromkeys(inputs(step)):
            consumers.setdefault(ref, []).append(step.id)

    def seen_alone(step_id: str) -> bool:
        return bool(steps[step_id].ask) or any(
            seen_alone(reader) for reader in consumers.get(step_id, ()) if reader not in pairing
        )

    changed: dict[str, Step] = {}
    problems: list[Problem] = []
    for read, (pair, other) in given.items():
        step, last = steps[read], lasts[read]
        changed[read] = step.model_copy(update={"last": last, "from_": None, "to": None})
        own = step.from_ is not None or step.to is not None
        code = "last_not_shared" if own or seen_alone(read) else "last_shared"
        say = (
            f"{pair} pairs {read} with {other}, which holds its latest {last} years; "
            f"state last {last} here too, and no from or to"
        )
        problems.append(Problem(read, "last", code, say, fix=(_wire(changed[read]),)))
    problems += [
        _fixed_problem(steps, held, read=read, pair=pair, other=other, last=lasts[read])
        for read, (pair, other) in fixed.items()
    ]
    if not changed:
        return draft, problems
    kept = tuple(changed.get(step.id, step) for step in draft.steps)
    return draft.model_copy(update={"steps": kept}), problems


def _fixed_problem(
    steps: Mapping[str, Step],
    held: Mapping[str, Reading | None],
    *,
    read: str,
    pair: str,
    other: str,
    last: int,
) -> Problem:
    """The problem of counted `read`, which `pair` pairs with `other`, a read whose years are
    fixed: its fix states the same number of years as years, to the last both hold."""
    reading = held[read]
    end = year_of(steps[other].to or "", latest=None)
    fix: tuple[Mapping[str, Any], ...] = ()
    if end is not None and reading is not None and reading.window is not None:
        end = min(end, reading.window[1])
        years = {"last": None, "from_": str(end - last + 1), "to": str(end)}
        fix = (_wire(steps[read].model_copy(update=years)),)
    say = (
        f"{pair} pairs {read} with {other}, whose years are fixed; state from and to here too. "
        "The result will not move with new data"
    )
    return Problem(read, "last", "last_not_shared", say, fix=fix)


def _reads(steps: Mapping[str, Step], step: Step) -> list[str]:
    """The reads whose own years `step`'s input holds, less those under a step that states
    the years it takes: a ranking or a change with years, or a filter on the year."""
    found: list[str] = []
    for ref in inputs(step):
        source = steps[ref]
        if source.op is Op.READ:
            reads = [ref]
        elif _states_years(source):
            reads = []
        else:
            reads = _reads(steps, source)
        found += [read for read in reads if read not in found]
    return found


def _states_years(step: Step) -> bool:
    return (step.last, step.from_, step.to) != (None, None, None) or any(
        (match := THRESHOLD.match(item)) is not None and match.group(1) for item in step.keep
    )


def _wire(step: Step) -> dict[str, Any]:
    return step.model_dump(mode="json", by_alias=True, exclude_defaults=True)
