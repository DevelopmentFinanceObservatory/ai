"""Gives the reads two-sided steps bring together one count of latest years.

Such a step matches its sides on their years. Where only one side reads its latest years, its first
year moves with the data and the other's stays, so admission refuses the step. Whether both sides
mean the same years is for the question to say, so each such read is the model's to settle
(`last_not_shared`).

A year of a draft is fixed only where the user's words name it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from common.reading.periods import span_words

from harness.agents.planner.draft.lower_ops import Lowering, free_id
from harness.agents.planner.draft.lower_reads import (
    collapses_years,
    counted_last,
    named_years,
    newest_years,
    own_newest_years,
    runs_to_newest,
)
from harness.agents.planner.draft.model import (
    LATEST,
    THRESHOLD,
    Draft,
    DraftError,
    Op,
    Problem,
    Reading,
    Readings,
    Step,
    before_latest,
    check,
    inputs,
    year_of,
)

_TWO_SIDED = (Op.SHARE_OF, Op.COMPARE, Op.JOIN)
LAST_NOT_SHARED = "last_not_shared"
# No plan matches two spans of different years.
_OTHER_MEANING = "If it compares different years, decline the ask"


def with_unnamed_years_moving(
    draft: Draft, readings: Readings, named: Collection[int], prior: Draft | None = None
) -> Draft:
    """`draft` with each period that ends at the newest year of data that moves, written as a year
    outside `named` (the years the user's words name), following the newest year. Counted years
    of `prior`, the draft this one changes, stay counted.

    A read keeps its years where a step over it names a year or reads it beside data of fixed years,
    since the two would part as the data moves. A malformed draft stays for lowering to refuse.
    """
    try:
        check(draft)
    except DraftError:
        return draft
    state = Lowering.of(draft, readings)
    held = {
        step.id: readings.readings.get(str(step.spec)) for step in draft.steps if step.op is Op.READ
    }
    under = {step.id: [read.id for read in state.reads_of(step.id)] for step in draft.steps}
    counted = _counted_before_newest(prior)
    moved: dict[str, Step] = {}
    follows: set[str] = set()
    for step in draft.steps:
        windows = {_window(held[read]) for read in under[step.id]}
        window = windows.pop() if len(windows) == 1 else None
        if not _names_year(step):
            if (reading := held.get(step.id)) is None or _moves(step, reading):
                follows.add(step.id)
        elif (
            window is not None
            and all((r := held[read]) and (r.open_end or r.latest_year) for read in under[step.id])
            and (following := _following(step, window, named, counted)) is not None
        ):
            moved[step.id] = following
    # A step that keeps its years fixes every read under it, which fixes the other steps over that
    # read.
    keeps = {step.id for step in draft.steps} - moved.keys() - follows
    keeps |= {read for read, reading in held.items() if reading is None}
    while True:
        more = {
            each
            for step, reads in under.items()
            if keeps & {step, *reads}
            for each in (step, *reads)
        }
        if more <= keeps:
            break
        keeps |= more
    return _replaced(draft, {step: [new] for step, new in moved.items() if step not in keeps})


def _moves(step: Step, reading: Reading) -> bool:
    return reading.latest_year or runs_to_newest(step, reading)


def _counted_before_newest(draft: Draft | None) -> frozenset[int]:
    steps = () if draft is None else draft.steps
    lasts = {step.last - 1 for step in steps if step.last is not None}
    starts = {
        -year
        for step in steps
        if step.from_ is not None
        and not step.from_.isdigit()
        and (year := year_of(step.from_, latest=0)) is not None
    }
    return frozenset(lasts | starts)


def _following(
    step: Step, window: tuple[int, int], named: Collection[int], counted: Collection[int]
) -> Step | None:
    """`step`, which names a year over data of `window`, with its period following the newest year,
    or `None` where it stays.

    A first year as far back as a period of the changed draft was counted is counted back again,
    unless the user names it. Any other first year stays, as 2020 does for "since the pandemic", and
    only the end moves. A newest year alone is stated as no year where the data has just one.
    """
    start, end = window
    # A ranking stating `to` alone reads that one year.
    stated = step.from_ or (step.to if step.op is Op.TOP_N else None)
    first = int(stated) if stated is not None and stated.isdigit() else None
    if (
        _keeps_named_years(step)
        or step.to not in (None, "latest", str(end))
        or (end in named and (step.to == str(end) or first == end))
        or (first is not None and first > end)
    ):
        return None
    years: dict[str, Any] = {"from_": None, "to": None}
    if first == start == end:
        pass
    elif first is None or first in named or (first != end and end - first not in counted):
        years = {"from_": step.from_, "to": "latest"}
    elif step.op is Op.CHANGE_OVER:
        years = {"from_": before_latest(end - first), "to": "latest"}
    else:
        years["last"] = end - first + 1
    return step.model_copy(update=years)


def with_latest_year_settled(draft: Draft, readings: Readings) -> Draft:
    """`draft` with each read of a latest reading stating how it keeps that year: by name where the
    draft names years for it, as `last` where a step matches it with another read (whose newest
    year can differ) or counts years from the newest, and else with no years, which reads
    Search's dataset of the latest year.
    """
    state = Lowering.of(draft, readings)
    held = {
        step.id: readings.readings.get(str(step.spec)) for step in draft.steps if step.op is Op.READ
    }
    latest = {
        read: reading.window
        for read, reading in held.items()
        if reading is not None
        and reading.latest_year
        and reading.window is not None
        and _states_only_latest(state.steps[read])
    }
    named: set[str] = set()
    counted: set[str] = set()
    for step in draft.steps:
        if step.op is Op.READ:
            continue
        if _names_year(step):
            named |= {read.id for read in state.reads_of(step.id)}
        elif step.op in _TWO_SIDED:
            reads = _reads(state.steps, step)
            years = [named_years(state.steps[r], held[r]) for r in reads if r not in latest]
            named |= {read for read in reads if read in latest and latest[read] in years}
            counted |= set(reads) if len(reads) > 1 else set()
        elif step.op is Op.SHARE_OF_TOTAL or _states_years(step):
            counted |= {read.id for read in state.reads_of(step.id)}
    settled: dict[str, list[Step]] = {}
    for read, (start, end) in latest.items():
        step = state.steps[read]
        years: dict[str, Any] = {"last": None, "from_": None, "to": None}
        if read in named:
            if _states_years(step):
                continue
            years |= {"from_": str(start), "to": str(end)}
        elif read in counted:
            years["last"] = 1
        settled[read] = [step.model_copy(update=years)]
    return _replaced(draft, settled)


def with_paired_years(draft: Draft, readings: Readings) -> tuple[Draft, list[Problem]]:
    """`draft` with each read paired with a read of latest years counting as many, so that lowering
    finds its other problems, and a problem for each such read, whose fix is the changed steps.

    Beside a read whose years are fixed the counted reads change instead. A read that also answers
    an ask directly takes a second read for the step. A read paired more than once takes the largest
    count, or one read per count where a pairing step puts years to one figure.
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
    # The count and last year each read takes for the steps pairing it, and its pair.
    fixing: dict[str, dict[str, tuple[int, int | None, str]]] = {}
    counting: dict[str, dict[str, tuple[int, int | None, str]]] = {}
    for step in draft.steps:
        reads = _reads(steps, step) if step.op in _TWO_SIDED else []
        counted = [read for read in reads if read in counts]
        if not counted:
            continue
        if fixed := [read for read in reads if _window(held[read]) is None]:
            end = _shared_end(steps, held, reads)
            for read in counted:
                fixing.setdefault(read, {})[step.id] = (counts[read], end, fixed[0])
            continue
        most = max(counted, key=counts.__getitem__)
        for read in reads:
            if read not in counts:
                counting.setdefault(read, {})[step.id] = (counts[most], None, most)
    # A step that answers asks only through a later one beside a fixed read is settled with it.
    state = Lowering.of(draft, readings)
    beside_fixed = {pair for pairs in fixing.values() for pair in pairs}

    def settled_here(pair: str) -> bool:
        return _uses(state, pair, beside_fixed - {pair})[1]

    fixing, counting = (
        {read: {pair: pairs[pair] for pair in pairs if settled_here(pair)} for read, pairs in w}
        for w in (fixing.items(), counting.items())
    )

    paired = draft
    problems: list[Problem] = []
    for read, wants in [*fixing.items(), *counting.items()]:
        state = Lowering.of(paired, readings)
        pairs, elsewhere = _uses(state, read, wants)
        if read in counts:
            # A later step first, since it takes a copy of an earlier one that ends in another year.
            pairs = list(reversed(wants))
        groups = _by_years(state, {pair: wants[pair][:2] for pair in pairs})
        for index, ((last, end), group) in enumerate(groups.items()):
            pair = max(group, key=lambda step_id: wants[step_id][0])
            other = wants[pair][2]
            if read in counts and end is None:
                problems.append(_fixed_problem(read, pair=pair, other=other, fix=(), second=False))
                continue
            years: dict[str, Any] = {"last": last, "from_": None, "to": None}
            if end is not None:
                years = {"last": None, "from_": str(end - last + 1), "to": str(end)}
            second = elsewhere or index < len(groups) - 1
            if second:
                state = Lowering.of(paired, readings)
                paired, fix = _second_read(state, read, pairs=group, years=years)
            else:
                fix = [steps[read].model_copy(update=years)]
                paired = _replaced(paired, {read: fix})
            if end is not None:
                problems.append(
                    _fixed_problem(read, pair=pair, other=other, fix=fix, second=second)
                )
                continue
            newest = newest_years(Lowering.of(paired, readings)).get(fix[0].id)
            stated, added = _years_held(steps[read], held[read], last=last, newest=newest)
            change = (
                f"add a second read with last {last}, as in fix"
                if second
                else f"state last {last} here and no from or to"
            )
            say = (
                f"{pair} pairs this read{stated} with the latest {last} years of {other}. "
                f"If the question means the same years for both, {change}{added}. {_OTHER_MEANING}"
            )
            problems.append(Problem(read, "last", LAST_NOT_SHARED, say, fix=tuple(map(_wire, fix))))
    return paired, problems


def with_own_newest_years(draft: Draft, readings: Readings) -> tuple[Draft, dict[str, str]]:
    """`draft` with each answer's latest years counted from the newest year its reads share, and the
    step each added step copies.

    Reads a step brings together count from one year, so a read two answers rest on, one beside a
    source that ends earlier, is read once for each year. The copies are lowered and are no part of
    the program, whose steps keep the user's picks.
    """
    state = Lowering.of(draft, readings)
    own = own_newest_years(state)

    def shared(step: Step) -> int | None:
        return min((own[r.id] for r in state.reads_of(step.id) if r.id in own), default=None)

    wanted: dict[str, set[int]] = {}

    def want(step_id: str, year: int) -> None:
        if year not in wanted.setdefault(step_id, set()):
            wanted[step_id].add(year)
            for ref in inputs(state.steps[step_id]):
                want(ref, year)

    for step in draft.steps:
        if _answers(state, step) and (year := shared(step)) is not None:
            want(step.id, year)
    if not any(len(wanted.get(read, ())) > 1 and _counts_back(state, read) for read in own):
        return draft, {}

    names: dict[tuple[str, int], str] = {}
    copies: dict[str, str] = {}
    steps: list[Step] = []
    for step in draft.steps:
        years = sorted(wanted.get(step.id, ()), reverse=True)
        if not years or shared(step) is None:
            steps.append(step)
            names |= {(step.id, year): step.id for year in years}
            continue
        for index, year in enumerate(years):
            refs = {name: getattr(step, name) for name in ("of", "with_", "per")}
            update: dict[str, Any] = {name: names[ref, year] for name, ref in refs.items() if ref}
            names[step.id, year] = step.id
            if index:
                # The first, of the newest year, is the step an ask is answered from.
                copy = free_id(state, f"{step.id}_latest", also=copies)
                names[step.id, year], copies[copy] = copy, step.id
                picked = step.picked and step.picked.model_copy(update={"years": None})
                update |= {"id": copy, "ask": (), "picked": picked}
            steps.append(step.model_copy(update=update))
    return draft.model_copy(update={"steps": tuple(steps)}), copies


def shares_apart(draft: Draft, readings: Readings) -> list[str]:
    steps = {step.id: step for step in draft.steps}
    apart: list[str] = []
    for step in draft.steps:
        if step.op is not Op.SHARE_OF:
            continue
        counted: set[bool] = set()
        years: set[tuple[int | None, int | None]] = set()
        for read in map(steps.__getitem__, _reads(steps, step)):
            reading = readings.readings.get(str(read.spec))
            start, end = _window(reading) or (None, None)
            last = counted_last(read, reading) if reading is not None else None
            end = year_of(read.to or "", latest=end) or end
            start = year_of(read.from_ or "", latest=end) or start
            if last is not None and end is not None:
                start = end - last + 1
            counted.add(last is not None)
            years.add((start, end))
        known = all(None not in span for span in years)
        if known and len(counted) > 1 and len(years) > 1:
            apart.append(step.id)
    return apart


def _counts_back(state: Lowering, read: str) -> bool:
    step = state.steps[read]
    reading = state.readings.readings[str(step.spec)]
    return counted_last(step, reading) is not None or any(
        other.op is not Op.READ
        and (other.last or any(LATEST.match(year or "") for year in (other.from_, other.to)))
        and step in state.reads_of(other.id)
        for other in state.draft.steps
    )


def _window(reading: Reading | None) -> tuple[int, int] | None:
    return reading.window if reading is not None else None


def _shared_end(
    steps: Mapping[str, Step], held: Mapping[str, Reading | None], reads: Sequence[str]
) -> int | None:
    ends = []
    for read in reads:
        window = _window(held[read])
        newest = window[1] if window is not None else None
        ends.append(year_of(steps[read].to or "", latest=newest) or newest)
    known = [end for end in ends if end is not None]
    return min(known) if len(known) == len(ends) else None


def _years_held(
    step: Step, reading: Reading | None, *, last: int, newest: int | None
) -> tuple[str, str]:
    if reading is None or reading.window is None:
        return "", ""
    start, end = reading.window
    start = year_of(step.from_ or "", latest=end) or start
    held = f" ({span_words(start, year_of(step.to or '', latest=end) or end)})"
    widened = newest is not None and newest - last + 1 < start
    return held, f"; that adds years before {start}" if widened else ""


def _uses(state: Lowering, step_id: str, pairs: Collection[str]) -> tuple[list[str], bool]:
    reached: list[str] = []
    asked = _answers(state, state.steps[step_id])
    pending = [step_id]
    while pending:
        for step in state.consumers.get(pending.pop(0), ()):
            if step.id not in pairs:
                asked = asked or _answers(state, step)
                pending.append(step.id)
            elif step.id not in reached:
                reached.append(step.id)
    return reached, asked


def _answers(state: Lowering, step: Step) -> bool:
    return bool(step.ask) or not state.consumers.get(step.id)


def _one_figure(state: Lowering, step: Step) -> bool:
    """Whether a side of `step` has its years as one figure, which lowering gives both sides."""
    sources = [state.steps[ref] for ref in inputs(step)]
    return any(_joins_years(state, source) or _one_figure(state, source) for source in sources)


def _joins_years(state: Lowering, step: Step) -> bool:
    if step.op is Op.AGGREGATE:
        return collapses_years(state, step)
    return step.op is Op.CHANGE_OVER or (step.op is Op.TOP_N and not step.per_period)


def _by_years(
    state: Lowering, wants: Mapping[str, tuple[int, int | None]]
) -> dict[tuple[int, int | None], list[str]]:
    """The steps pairing a read by the years it takes: the largest count, or each step's."""
    groups: dict[tuple[int, int | None], list[str]] = {}
    one_figure = any(_one_figure(state, state.steps[pair]) for pair in wants)
    for pair, (last, end) in wants.items():
        largest = last if one_figure else max(count for count, _ in wants.values())
        groups.setdefault((largest, end), []).append(pair)
    return groups


def _second_read(
    state: Lowering, read: str, *, pairs: Sequence[str], years: Mapping[str, Any]
) -> tuple[Draft, list[Step]]:
    """The draft with a second read of `read`'s reading under the steps `pairs`."""
    steps = state.steps
    second = steps[read].model_copy(
        update={**years, "id": free_id(state, f"{read}_latest"), "ask": (), "picked": None}
    )
    moved = {read: second.id}
    placed: dict[str, list[Step]] = {read: [steps[read], second]}

    def turned(step: Step) -> Step:
        refs = {name: getattr(step, name) for name in ("of", "with_", "per")}
        return step.model_copy(update={name: to(ref) for name, ref in refs.items() if ref})

    def to(ref: str) -> str:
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
    return all(
        step.id in pairs or (not step.ask and _only_read_by(state, step.id, pairs))
        for step in state.consumers.get(ref, ())
    )


def _replaced(draft: Draft, placed: Mapping[str, Sequence[Step]]) -> Draft:
    steps = tuple(new for step in draft.steps for new in placed.get(step.id, (step,)))
    return draft.model_copy(update={"steps": steps})


def _fixed_problem(
    read: str, *, pair: str, other: str, fix: Sequence[Step], second: bool
) -> Problem:
    change = "add a second read with from and to" if second else "state from and to here"
    say = (
        f"{pair} pairs this read with {other}, whose years are fixed. If the question means the "
        f"same years for both, {change}, and the result will not move with new data. "
        f"{_OTHER_MEANING}"
    )
    return Problem(read, "last", LAST_NOT_SHARED, say, fix=tuple(map(_wire, fix)))


def _reads(steps: Mapping[str, Step], step: Step) -> list[str]:
    """The reads whose years `step`'s input has, less those under a step that states its years."""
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
    return (step.last, step.from_, step.to) != (None, None, None) or _keeps_named_years(step)


def _states_only_latest(step: Step) -> bool:
    return step.last in (None, 1) and {step.from_, step.to} <= {None, "latest"}


def _names_year(step: Step) -> bool:
    return _keeps_named_years(step) or any(
        year is not None and year.isdigit() for year in (step.from_, step.to)
    )


def _keeps_named_years(step: Step) -> bool:
    return any(
        (match := THRESHOLD.match(item)) is not None and match.group(1) for item in step.keep
    )


def _wire(step: Step) -> dict[str, Any]:
    return step.model_dump(mode="json", by_alias=True, exclude_defaults=True)
