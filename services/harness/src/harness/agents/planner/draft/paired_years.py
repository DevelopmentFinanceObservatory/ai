"""Gives the reads two-sided steps bring together one count of latest years.

A step over two results matches them on their years. Where one side reads its latest years
(`Step.last`) and the other does not, the first year of one moves with the data and the
other's stays, so admission refuses the step. The count is settled on the draft before it
is lowered, where the read to change is known.

Whether the two sides mean the same years is for the question to say, so every such read is
the model's to settle (`last_not_shared`), and the server sets no years on it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from harness.agents.planner.draft.lower_ops import Lowering, free_id
from harness.agents.planner.draft.lower_reads import collapses_years, counted_last, newest_years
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
# No plan matches two spans of different years.
_OTHER_MEANING = "If it compares different years, decline the ask"


def with_paired_years(draft: Draft, readings: Readings) -> tuple[Draft, list[Problem]]:
    """`draft` with each read that a two-sided step pairs with a read of its latest years
    counting as many, so that lowering finds its other problems, and a problem for each such
    read, whose fix is the steps as changed.

    A read an ask is answered from besides takes a second read for the step. The counted
    read is the one to change where the other has no reading, since that one's years are
    fixed. A read paired more than once takes the largest count, or one read per count where
    a step pairing it puts years to one figure.
    """
    steps = {step.id: step for step in draft.steps}
    held = {
        step.id: readings.readings.get(str(step.spec)) for step in draft.steps if step.op is Op.READ
    }
    counts = {
        read: last
        for read, reading in held.items()
        if reading is not None and (last := counted_last(steps[read], reading)) is not None
    }
    # The counted read, of the most years, that each step pairing an uncounted one has.
    pairings: dict[str, dict[str, str]] = {}
    fixed: dict[str, tuple[str, str]] = {}
    for step in draft.steps:
        reads = _reads(steps, step) if step.op in _TWO_SIDED else []
        counted = [read for read in reads if read in counts]
        if not counted:
            continue
        for read in reads:
            if read in counts:
                continue
            reading = held[read]
            if reading is None or reading.window is None:
                fixed.setdefault(counted[0], (step.id, read))
            else:
                pairings.setdefault(read, {})[step.id] = max(counted, key=counts.__getitem__)

    paired = draft
    problems: list[Problem] = []
    for read, others in pairings.items():
        state = Lowering.of(paired, readings)
        pairs, elsewhere = _uses(state, read, others)
        groups = _by_count(state, {pair: counts[others[pair]] for pair in pairs})
        for index, (last, group) in enumerate(groups.items()):
            pair = max(group, key=lambda step_id: counts[others[step_id]])
            counting = {"last": last, "from_": None, "to": None}
            if elsewhere or index:
                paired, fix = _second_read(
                    Lowering.of(paired, readings), read, pairs=group, counting=counting
                )
                change = f"add a second read with last {last}, as in fix"
            else:
                fix = [steps[read].model_copy(update=counting)]
                paired = _replaced(paired, {read: fix})
                change = f"state last {last} here and no from or to"
            newest = newest_years(Lowering.of(paired, readings)).get(fix[0].id)
            years, added = _years_held(steps[read], held[read], last=last, newest=newest)
            say = (
                f"{pair} pairs this read{years} with the latest {last} years of {others[pair]}. "
                f"If the question means the same years for both, {change}{added}. {_OTHER_MEANING}"
            )
            problems.append(
                Problem(read, "last", "last_not_shared", say, fix=tuple(map(_wire, fix)))
            )
    problems += [
        _fixed_problem(steps, held, read=read, pair=pair, other=other, last=counts[read])
        for read, (pair, other) in fixed.items()
    ]
    return paired, problems


def _years_held(
    step: Step, reading: Reading | None, *, last: int, newest: int | None
) -> tuple[str, str]:
    """The years read `step` of `reading` holds, in words, and those that counting the `last`
    years to `newest` adds before them; each empty where there is none to say."""
    if reading is None or reading.window is None:
        return "", ""
    start, end = reading.window
    start = year_of(step.from_ or "", latest=end) or start
    held = f" ({start} to {year_of(step.to or '', latest=end) or end})"
    widened = newest is not None and newest - last + 1 < start
    return held, f"; that adds years before {start}" if widened else ""


def _uses(state: Lowering, read: str, pairs: Collection[str]) -> tuple[list[str], bool]:
    """Those of `pairs`, the steps pairing `read` with a counted read, that its rows reach with
    no other of them between; and whether they reach an ask with none between."""
    reached: list[str] = []
    asked = bool(state.steps[read].ask)
    pending = [read]
    while pending:
        for step in state.consumers.get(pending.pop(0), ()):
            if step.id not in pairs:
                asked = asked or bool(step.ask)
                pending.append(step.id)
            elif step.id not in reached:
                reached.append(step.id)
    return reached, asked


def _one_figure(state: Lowering, step: Step) -> bool:
    """Whether a side of `step` reaches it with its years put to one figure, which lowering
    then does to the other side too (`harness.agents.planner.draft.lower_ops.same_years`)."""
    sources = [state.steps[ref] for ref in inputs(step)]
    return any(_joins_years(state, source) or _one_figure(state, source) for source in sources)


def _joins_years(state: Lowering, step: Step) -> bool:
    """Whether `step` puts the years of its input to one figure: an aggregate over the years,
    a ranking of the years together, or a change."""
    if step.op is Op.AGGREGATE:
        return collapses_years(state, step)
    return step.op is Op.CHANGE_OVER or (step.op is Op.TOP_N and not step.per_period)


def _by_count(state: Lowering, counts: Mapping[str, int]) -> dict[int, list[str]]:
    """The steps pairing a read by the count of years it takes for them: the largest for all,
    since each step matches years; or each step's own where one takes years as one figure."""
    if not any(_one_figure(state, state.steps[pair]) for pair in counts):
        return {max(counts.values()): list(counts)}
    groups: dict[int, list[str]] = {}
    for pair, last in counts.items():
        groups.setdefault(last, []).append(pair)
    return groups


def _second_read(
    state: Lowering, read: str, *, pairs: Sequence[str], counting: Mapping[str, Any]
) -> tuple[Draft, list[Step]]:
    """The draft with a second read of `read`'s reading, holding the years of `counting`, that
    the steps `pairs` rest on in its place, and the steps added or changed. A step between
    is changed where only they read it, and copied where its result is read besides."""
    steps = state.steps
    second = steps[read].model_copy(
        update={**counting, "id": free_id(state, f"{read}_latest"), "ask": (), "picked": None}
    )
    moved = {read: second.id}
    placed: dict[str, list[Step]] = {read: [steps[read], second]}

    def turned(step: Step) -> Step:
        refs = {name: getattr(step, name) for name in ("of", "with_", "per")}
        return step.model_copy(update={name: to(ref) for name, ref in refs.items() if ref})

    def to(ref: str) -> str:
        """The step to read in the place of `ref`: itself where `read` is not under it."""
        if ref in moved:
            return moved[ref]
        step = steps[ref]
        if ref in pairs or read not in _reads(steps, step) or _states_years(step):
            return ref
        only = not step.ask and _only_read_by(state, ref, pairs)
        moved[ref] = ref if only else free_id(state, f"{ref}_latest", also=moved.values())
        changed = turned(step)
        if only:
            placed[ref] = [changed]
        else:
            copy = {"id": moved[ref], "ask": (), "picked": None}
            placed[ref] = [step, changed.model_copy(update=copy)]
        return moved[ref]

    for pair in pairs:
        placed[pair] = [turned(steps[pair])]
    draft = _replaced(state.draft, placed)
    fix = [step for step in draft.steps if step.id not in steps or step != steps[step.id]]
    return draft, fix


def _only_read_by(state: Lowering, ref: str, pairs: Sequence[str]) -> bool:
    """Whether every step reading `ref` is one of `pairs`, or answers nothing and is read
    only by them."""
    return all(
        step.id in pairs or (not step.ask and _only_read_by(state, step.id, pairs))
        for step in state.consumers.get(ref, ())
    )


def _replaced(draft: Draft, placed: Mapping[str, Sequence[Step]]) -> Draft:
    """`draft` with the steps `placed` names each in the place of the step of that id."""
    steps = tuple(new for step in draft.steps for new in placed.get(step.id, (step,)))
    return draft.model_copy(update={"steps": steps})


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
        f"{pair} pairs this read with {other}, whose years are fixed. If the question means the "
        "same years for both, state from and to here, and the result will not move with new "
        f"data. {_OTHER_MEANING}"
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
